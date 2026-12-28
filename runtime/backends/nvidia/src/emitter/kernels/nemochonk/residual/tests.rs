// =============================================================================
// File: tests.rs
// Description: The residual and latent programs against the schedule's own functions, interpreted on the host.
// Example: cargo test -p tenta-backend-nvidia --features nvidia --lib nemochonk::residual
// =============================================================================

use super::super::int8::tests::definition::coded;
use super::*;
use std::collections::HashMap;
use tenta_schedule::nemochonk as schedule;

const TARGETS: [Target; 3] = [Target::Sm86, Target::Sm89, Target::Sm121a];
const ROW: usize = 4 * WIDTH;
const LATENT_ROW: usize = 4 * LATENT as usize;

fn residual_views(tokens: usize, reads: u32) -> [usize; 7] {
    let rows = tokens * ROW;
    [3 * rows, rows, rows, 48, reads as usize * 12304, rows, rows]
}

/// [`residual_views`] over streams that lie so.
fn lying_views(lie: ResidualRows, tokens: usize, reads: u32) -> [usize; 7] {
    let mut views = residual_views(tokens, reads);
    views[0] = tokens * lie.bytes();
    views
}

fn latent_views(tokens: usize) -> [usize; 4] {
    [30800 * tokens, 30720 * tokens, 3072, 3072 * tokens]
}

#[test]
fn residual_and_latent_views_are_exact() {
    for tokens in [1, 2, 63, MOST_TOKENS] {
        let grid = [tokens as u32, 1, 1];
        for (reads, lie) in
            (0..=2).flat_map(|n| [ResidualRows::F32, ResidualRows::Bf16].map(|lie| (n, lie)))
        {
            let views = lying_views(lie, tokens, reads);
            // No turn neither writes the streams nor reads them.
            let (turns, never) = if reads == 0 {
                (1..=2, [0, NANO_KEEP])
            } else {
                (0..=NANO_KEEP, [NANO_KEEP + 1, u32::MAX])
            };
            for terms in turns {
                let shape = nano_residual_grid(lie, views, terms, reads).unwrap();
                assert_eq!([shape.grid, shape.block], [grid, [512, 1, 1]]);
                for (i, &size) in views.iter().enumerate() {
                    let below = size.wrapping_sub(1);
                    for wrong in [0, below, size + 1, size + ROW, usize::MAX] {
                        let mut bad = views;
                        bad[i] = wrong;
                        assert!(
                            wrong == size || nano_residual_grid(lie, bad, terms, reads).is_none()
                        );
                    }
                }
            }
            for terms in never {
                assert!(nano_residual_grid(lie, views, terms, reads).is_none());
            }
            for wrong in [0, 1, 2, 3, u32::MAX] {
                assert!(wrong == reads || nano_residual_grid(lie, views, 1, wrong).is_none());
            }
        }
        let views = latent_views(tokens);
        let shape = nano_latent_grid(views).unwrap();
        assert_eq!([shape.grid, shape.block], [grid, [256, 1, 1]]);
        for (i, &size) in views.iter().enumerate() {
            for wrong in [0, size - 1, size + 1, size + LATENT_ROW, usize::MAX] {
                let mut bad = views;
                bad[i] = wrong;
                assert!(nano_latent_grid(bad).is_none());
            }
        }
    }
    for tokens in [0, MOST_TOKENS + 1] {
        assert!(nano_residual_grid(ResidualRows::F32, residual_views(tokens, 1), 1, 1).is_none());
        assert!(nano_latent_grid(latent_views(tokens)).is_none());
    }
}

// The host rounds every product and every sum on its own and adds the
// energy in index order.
#[test]
fn residual_and_latent_keep_the_host_operations() {
    for target in TARGETS {
        for (module, lanes, stores) in [
            (
                nano_residual(target, TurnRows::Whole(ResidualRows::F32)).unwrap(),
                512,
                31,
            ),
            (nano_latent(target).unwrap(), 256, 3),
        ] {
            let text = module.image.text();
            assert!(!text.contains("fma.") && !text.contains(".ftz"));
            assert_eq!(text.matches("bar.sync 0;").count(), 2);
            // A lane reads its run once, or twice where no lines tell about it, and the first lane may read any run again.
            let runs = (if lanes == 512 { 2 } else { 3 }) * lanes_of(lanes) / 4;
            assert_eq!(text.matches("ld.shared.v4.f32").count(), runs);
            assert_eq!(text.matches("sqrt.rn.f32").count(), 1);
            assert_eq!(text.matches("st.global.f32").count(), stores);
            assert_eq!(module.descriptor.bounds.exact_block, Some([lanes, 1, 1]));
            assert_eq!(module.descriptor.bounds.max_local_bytes, 0);
        }
    }
}

/// The squares of one lane's run in the program of `lanes` lanes.
fn lanes_of(lanes: u32) -> usize {
    (if lanes == 512 { HIDDEN } else { LATENT }) as usize / 32
}

/// Memory of the interpreter. An access must lie whole in one buffer and on its own alignment. Shared memory is
/// the first buffer.
pub(in super::super) struct Memory(Vec<(u64, Vec<u8>)>);

impl Memory {
    pub(in super::super) fn new(shared: usize) -> Self {
        Self(vec![(1 << 32, vec![0xaa; shared])])
    }

    pub(in super::super) fn add(&mut self, data: Vec<u8>) -> u64 {
        let base = (self.0.len() as u64 + 1) << 32;
        self.0.push((base, data));
        base
    }

    fn at(&mut self, address: u64, bytes: u64) -> &mut [u8] {
        assert_eq!(address % bytes, 0, "unaligned access of {bytes} bytes");
        let hit = self.0.iter_mut().find_map(|(base, data)| {
            let start = usize::try_from(address.checked_sub(*base)?).ok()?;
            data.get_mut(start..start + bytes as usize)
        });
        hit.unwrap_or_else(|| panic!("{bytes} bytes at {address:#x} are in no buffer"))
    }

    pub(in super::super) fn row(&mut self, address: u64, count: usize) -> Vec<f32> {
        (0..count as u64)
            .map(|i| f32::from_le_bytes(self.at(address + 4 * i, 4).try_into().unwrap()))
            .collect()
    }

    fn write(&mut self, address: u64, row: &[f32]) {
        for (i, v) in row.iter().enumerate() {
            let word = self.at(address + 4 * i as u64, 4);
            word.copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// One result from raw bits. Only the instruction forms of the interpreted programs exist here.
fn compute(op: &str, a: [u64; 3]) -> u64 {
    let [x, y] = [a[0], a[1]].map(|v| f32::from_bits(v as u32));
    let [p, q] = [a[0], a[1]].map(|v| v & 0xffff_ffff);
    let bits = |v: f32| u64::from(v.to_bits());
    match op {
        "mov.u32" | "mov.b32" | "mov.u64" | "mov.f32" => a[0],
        "add.u64" => a[0].wrapping_add(a[1]),
        "add.s32" => (p + q) & 0xffff_ffff,
        "sub.s32" => p.wrapping_sub(q) & 0xffff_ffff,
        "abs.s32" => u64::from((p as i32).unsigned_abs()),
        "min.s32" => u64::from((p as i32).min(q as i32) as u32),
        "setp.gt.s32" => u64::from(p as i32 > q as i32),
        "add.u32" => (p + q) & 0xffff_ffff,
        "sub.u32" => p.wrapping_sub(q) & 0xffff_ffff,
        "shr.u32" => p >> q,
        "and.b32" => p & q,
        "or.b32" => p | q,
        "mad.wide.u32" => (p * q).wrapping_add(a[2]),
        "selp.b32" | "selp.b64" | "selp.f32" => a[usize::from(a[2] == 0)],
        "setp.eq.u32" => u64::from(p == q),
        "setp.eq.u64" => u64::from(a[0] == a[1]),
        "setp.ne.u32" => u64::from(p != q),
        "setp.gt.u32" => u64::from(p > q),
        "setp.lt.u32" => u64::from(p < q),
        "setp.lt.and.u32" => u64::from(p < q) & a[2],
        "setp.ge.u32" => u64::from(p >= q),
        "and.pred" => a[0] & a[1],
        "testp.finite.f32" => u64::from(x.is_finite()),
        "setp.lt.f32" => u64::from(x < y),
        "setp.lt.f32.and" => u64::from(x < y) & a[2],
        "setp.geu.f32" => u64::from(x >= y || x.is_nan() || y.is_nan()),
        "max.NaN.f32" if x.is_nan() || y.is_nan() => bits(f32::NAN),
        "max.NaN.f32" => bits(x.max(y)),
        "abs.f32" => bits(x.abs()),
        "fma.rn.f32" => bits(x.mul_add(y, f32::from_bits(a[2] as u32))),
        "cvt.rn.bf16.f32" => u64::from(rounded(x)),
        "cvt.u32.u16" => a[0] & 0xffff,
        "shl.b32" => (p << q) & 0xffff_ffff,
        "cvt.rn.f16.f32" => u64::from(tenta_quant::f32_to_fp16(x)),
        "bfe.u32" => p >> q & ((1 << a[2]) - 1),
        "mad.lo.u32" => (p * q + a[2]) & 0xffff_ffff,
        "add.rn.f32" => bits(x + y),
        "sub.rn.f32" => bits(x - y),
        "mul.rn.f32" => bits(x * y),
        "div.rn.f32" => bits(x / y),
        "sqrt.rn.f32" => bits(x.sqrt()),
        _ => panic!("no such instruction form: {op}"),
    }
}

/// Where a lane waits: for its group, or with the line before its place for its warp.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stop {
    Runs,
    Group,
    Warp,
    Ended,
}

struct Lane<'a> {
    held: HashMap<&'a str, u64>,
    at: usize,
    stop: Stop,
}

impl<'a> Lane<'a> {
    fn value(&self, name: &str) -> u64 {
        if name.starts_with('%') || name == "smem" {
            return self.held[name];
        }
        match name.strip_prefix("0f").or_else(|| name.strip_prefix("0x")) {
            Some(digits) => u64::from_str_radix(digits, 16).unwrap(),
            None => name.parse().unwrap(),
        }
    }

    /// Run to the next place where other lanes are waited for, or to the return.
    fn run(&mut self, lines: &[&'a str], args: &HashMap<&str, u64>, memory: &mut Memory) -> Stop {
        loop {
            let line = lines[self.at];
            self.at += 1;
            if line.ends_with(':') {
                continue;
            }
            let mut code = line.trim_end_matches(';');
            if let Some(guarded) = code.strip_prefix('@') {
                let (name, rest) = guarded.split_once(' ').unwrap();
                let (name, wanted) = name.strip_prefix('!').map_or((name, 1), |name| (name, 0));
                if self.held[name] != wanted {
                    continue;
                }
                code = rest;
            }
            let (op, rest) = code.split_once(' ').unwrap_or((code, ""));
            match op {
                "ret" => return Stop::Ended,
                "bar.sync" => return Stop::Group,
                "bar.warp.sync" | "shfl.sync.up.b32" | "shfl.sync.bfly.b32" => return Stop::Warp,
                "bra" => {
                    let label = |line: &&str| line.strip_suffix(':') == Some(rest);
                    self.at = lines.iter().position(label).unwrap();
                    continue;
                }
                _ => {}
            }
            let names: Vec<&str> = rest
                .split(|c: char| c == ',' || c.is_whitespace())
                .map(|name| name.trim_matches(['{', '}', '[', ']']))
                .filter(|name| !name.is_empty())
                .collect();
            let reach = |lane: &Self, name: &str| {
                let (base, offset) = name.split_once('+').unwrap_or((name, "0"));
                lane.value(base) + offset.parse::<u64>().unwrap()
            };
            if op.starts_with("ld.param") {
                self.held.insert(names[0], args[names[1]]);
            } else if op.starts_with("st.") {
                let (to, words) = (reach(self, names[0]), &names[1..]);
                assert_eq!(to >> 32 == 1, op.starts_with("st.shared"), "{line}");
                let words = words
                    .iter()
                    .flat_map(|name| (self.value(name) as u32).to_le_bytes());
                let mut words: Vec<u8> = words.collect();
                // A narrow store takes the low bits of its register.
                words.truncate(match op.rsplit('.').next() {
                    Some("b8") => 1,
                    Some("b16" | "u16") => 2,
                    _ => words.len(),
                });
                memory.at(to, words.len() as u64).copy_from_slice(&words);
            } else if op.starts_with("ld.") {
                let (&from, to) = names.split_last().unwrap();
                let from = reach(self, from);
                assert_eq!(from >> 32 == 1, op.starts_with("ld.shared"), "{line}");
                if let (true, &[name]) = (op.ends_with(".u64"), to) {
                    let word = memory.at(from, 8).try_into().unwrap();
                    self.held.insert(name, u64::from_le_bytes(word));
                    continue;
                }
                if let (true, &[name]) = (op.ends_with(".u16"), to) {
                    let word = memory.at(from, 2).try_into().unwrap();
                    self.held.insert(name, u64::from(u16::from_le_bytes(word)));
                    continue;
                }
                let words = memory.at(from, 4 * to.len() as u64).as_chunks::<4>().0;
                for (&name, word) in to.iter().zip(words) {
                    self.held.insert(name, u64::from(u32::from_le_bytes(*word)));
                }
            } else {
                let mut taken = [0; 3];
                for (to, name) in taken.iter_mut().zip(&names[1..]) {
                    *to = self.value(name);
                }
                self.held.insert(names[0], compute(op, taken));
            }
        }
    }
}

/// Let the lanes of a warp, of which each stopped at one line, go on: past a warp barrier, or with what a shuffle brings
/// from `n` lanes below. A lane with no such neighbour gets its own value back.
fn meet<'a>(warp: &mut [Lane<'a>], lines: &[&'a str]) {
    let at = warp[0].at;
    assert!(
        warp.iter()
            .all(|lane| (lane.stop, lane.at) == (Stop::Warp, at))
    );
    let line = lines[at - 1].trim_end_matches(';');
    if let Some((form, rest)) = line
        .strip_prefix("shfl.sync.")
        .and_then(|l| l.split_once(".b32 "))
    {
        let names: Vec<&'a str> = rest.split(", ").collect();
        let distance: usize = names[2].parse().unwrap();
        let up = form == "up";
        assert_eq!(names[3..], [if up { "0" } else { "0x1f" }, "0xffffffff"]);
        let values: Vec<u64> = warp.iter().map(|lane| lane.value(names[1])).collect();
        for (i, lane) in warp.iter_mut().enumerate() {
            let from = if up {
                i.checked_sub(distance).unwrap_or(i)
            } else {
                i ^ distance
            };
            lane.held.insert(names[0], values[from]);
        }
    }
    for lane in warp {
        lane.stop = Stop::Runs;
    }
}

/// Interpret every workgroup. Between two barriers the lanes run one after another, in either order, so a program
/// that needs an order inside a phase answers differently for the two. The workgroups run whole and in the same
/// order as the lanes, each with shared memory of its own.
pub(in super::super) fn interpret(
    kernel: &PtxKernel,
    launch: &LaunchConfig,
    args: &[u64],
    memory: &mut Memory,
    backwards: bool,
) {
    let packet = kernel.descriptor.layout().1;
    launch.check(&kernel.descriptor, packet).unwrap();
    let [groups, 1, 1] = launch.grid.map(u64::from) else {
        panic!("workgroups on another axis than the tokens");
    };
    let text = kernel.image.text();
    let (_, body) = text.split_once("\n{\n").unwrap();
    let lines: Vec<&str> = body
        .lines()
        .map(str::trim)
        .take_while(|line| *line != "}")
        .filter(|line| !line.is_empty() && !line.starts_with('.'))
        .collect();
    let names = kernel.descriptor.args.iter().map(|arg| arg.name.as_str());
    assert_eq!(names.len(), args.len());
    let args: HashMap<&str, u64> = names.zip(args.iter().copied()).collect();
    for step in 0..groups {
        let group = if backwards { groups - 1 - step } else { step };
        let (smem, shared) = &mut memory.0[0];
        shared.fill(0xaa);
        let special = [("%ctaid.x", group), ("%nctaid.x", groups), ("smem", *smem)];
        let mut lanes: Vec<Lane<'_>> = (0..u64::from(launch.block[0]))
            .map(|lane| Lane {
                held: special.into_iter().chain([("%tid.x", lane)]).collect(),
                at: 0,
                stop: Stop::Runs,
            })
            .collect();
        loop {
            for step in 0..lanes.len() {
                let last = lanes.len() - 1;
                let lane = &mut lanes[if backwards { last - step } else { step }];
                if lane.stop == Stop::Runs {
                    lane.stop = lane.run(&lines, &args, memory);
                }
            }
            let mut met = false;
            for warp in lanes.chunks_mut(32) {
                if warp.iter().any(|lane| lane.stop == Stop::Warp) {
                    meet(warp, &lines);
                    met = true;
                }
            }
            if met {
                continue;
            }
            if lanes.iter().all(|lane| lane.stop == Stop::Ended) {
                break;
            }
            for lane in &mut lanes {
                let stop = std::mem::replace(&mut lane.stop, Stop::Runs);
                assert_eq!(stop, Stop::Group, "a barrier some lanes never reach");
            }
        }
    }
}

struct Noise(u32);

impl Noise {
    fn row(&mut self, count: usize, range: f32) -> Vec<f32> {
        (0..count)
            .map(|_| {
                self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((self.0 >> 8) as f32 / (1 << 23) as f32 - 1.) * range
            })
            .collect()
    }
}

fn bytes(row: &[f32]) -> Vec<u8> {
    row.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn assert_same(actual: &[f32], expected: &[f32], case: &str) {
    assert_eq!(actual.len(), expected.len(), "{case}");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{case} value {i}: {a:e} for {b:e}"
        );
    }
}

/// The BF16 bits next to a value, a tie's even.
fn rounded(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7fff;
    }
    let bits = v.to_bits();
    let up = (bits & 0xffff) + ((bits >> 16) & 1) > 0x8000;
    ((bits >> 16) + u32::from(up)) as u16
}

/// Streams as they lie, and back.
fn laid(lie: ResidualRows, streams: &[f32]) -> Vec<u8> {
    match lie {
        ResidualRows::F32 => bytes(streams),
        ResidualRows::Bf16 => streams
            .iter()
            .flat_map(|v| rounded(*v).to_le_bytes())
            .collect(),
    }
}

/// What a turn leaves of streams, before it reads its rows of them.
fn left(lie: ResidualRows, streams: &mut [f32]) {
    if lie == ResidualRows::Bf16 {
        for v in streams {
            *v = f32::from_bits(u32::from(rounded(*v)) << 16);
        }
    }
}

/// One residual turn over one scratch buffer, as the operators leave it: the updates lie at `places`, the first
/// rows go to the scratch start and the second ones behind every update. A block multiplies the places of one row by
/// its token count. The streams give that count.
struct Turn {
    memory: Memory,
    lie: ResidualRows,
    args: [u64; 9],
    tokens: usize,
}

const KEPT: usize = 96 * 1024;

impl Turn {
    fn new(streams: &[f32], constants: [&[f32]; 2], places: [usize; 2], shape: [u32; 2]) -> Self {
        Self::lying(ResidualRows::F32, streams, constants, places, shape)
    }

    fn lying(
        lie: ResidualRows,
        streams: &[f32],
        constants: [&[f32]; 2],
        places: [usize; 2],
        shape: [u32; 2],
    ) -> Self {
        let [write, read] = constants;
        let tokens = streams.len() / (3 * WIDTH);
        let mut memory = Memory::new((LINES_AT + 2 * LINES) as usize);
        let streams = memory.add(laid(lie, streams));
        let scratch = memory.add(vec![0xaa; tokens * (KEPT + ROW)]);
        let write = memory.add(bytes(write));
        let read = memory.add(bytes(read));
        let [update, extra] = places.map(|at| scratch + (tokens * at) as u64);
        let [terms, reads] = shape.map(u64::from);
        Self {
            memory,
            lie,
            tokens,
            args: [
                streams,
                update,
                extra,
                write,
                read,
                scratch,
                scratch + (tokens * KEPT) as u64,
                terms,
                reads,
            ],
        }
    }

    fn run(&mut self, target: Target, backwards: bool) {
        let [terms, reads] = [self.args[7], self.args[8]].map(|n| n as u32);
        let views = lying_views(self.lie, self.tokens, reads);
        let grid = nano_residual_grid(self.lie, views, terms, reads).unwrap();
        let kernel = nano_residual(target, TurnRows::Whole(self.lie)).unwrap();
        interpret(&kernel, &grid, &self.args, &mut self.memory, backwards);
    }

    /// The first `count` values of the streams.
    fn streams(&mut self, count: usize) -> Vec<f32> {
        let at = self.args[0];
        if self.lie == ResidualRows::F32 {
            return self.memory.row(at, count);
        }
        let value = |i: u64| {
            let raw = self.memory.at(at + 2 * i, 2).try_into().unwrap();
            f32::from_bits(u32::from(u16::from_le_bytes(raw)) << 16)
        };
        (0..count as u64).map(value).collect()
    }
}

/// Read records for the program: three coefficients, a word the program never reads, the gain.
fn read_records(reads: &[(Vec<f32>, Vec<f32>)]) -> Vec<f32> {
    let record = |(c, gain): &(Vec<f32>, Vec<f32>)| [c.as_slice(), &[f32::NAN], gain].concat();
    reads.iter().flat_map(record).collect()
}

/// Every count of terms and reads, over the places where the dense, GDP, sparse and routed operators leave their
/// updates (the GDP and routed updates of one row overlap the first row), over ordinary and subnormal values. Each
/// row of a block has the bits that the schedule gives it alone.
#[test]
fn a_residual_turn_has_the_schedules_bits() {
    let mut noise = Noise(176);
    for (case, (lie, (tokens, terms, reads, places, range))) in [
        (1, 0, 1, [0; 2], 3.),
        (1, 0, 2, [20_480; 2], 3.),
        (1, 1, 1, [61_440; 2], 3.),
        (1, 1, 2, [6_144; 2], 3.),
        (1, 1, 2, [16_384; 2], 1e-39),
        (1, 2, 1, [46_080, 3_072], 1e-39),
        (1, 2, 2, [46_080, 3_072], 1e12),
        (3, 0, 2, [0; 2], 3.),
        (2, 1, 1, [61_440; 2], 1e-39),
        (3, 1, 2, [0; 2], 3.),
        (2, 1, 2, [16_384; 2], 1e12),
        (5, 2, 1, [33_792, 49_152], 3.),
        (2, 2, 2, [33_792, 49_152], 1e-39),
    ]
    .into_iter()
    .flat_map(|case| [ResidualRows::F32, ResidualRows::Bf16].map(|lie| (lie, case)))
    .enumerate()
    {
        let mut old = noise.row(tokens * 3 * WIDTH, range);
        left(lie, &mut old);
        let mix = noise.row(9, 0.75);
        let gain = noise.row(3, 0.75);
        let records: Vec<_> = (0..reads)
            .map(|_| (noise.row(3, 0.75), noise.row(WIDTH, 0.75)))
            .collect();
        let updates = places.map(|_| noise.row(tokens * WIDTH, range));
        // One place holds what was written there last.
        let mut update = updates[usize::from(places[0] == places[1])].clone();
        if terms == 2 {
            for (a, b) in update.iter_mut().zip(&updates[1]) {
                *a += b;
            }
        }
        let mut expected = Vec::new();
        let mut rows = vec![Vec::new(); records.len()];
        for (old, update) in old.chunks(3 * WIDTH).zip(update.chunks(WIDTH)) {
            let mut streams = if terms == 0 {
                [update.try_into().unwrap(); 3]
            } else {
                let old = std::array::from_fn(|s| &old[s * WIDTH..][..WIDTH]);
                schedule::write_streams(old, &mix, &gain, update).unwrap()
            };
            left(lie, streams.as_flattened_mut());
            let now = streams.each_ref().map(|row| row.as_slice());
            for (rows, (c, gain)) in rows.iter_mut().zip(&records) {
                rows.extend(schedule::read_streams(now, c, gain).unwrap());
            }
            expected.extend_from_slice(streams.as_flattened());
        }
        let constants = [[mix, gain].concat(), read_records(&records)];
        for backwards in [false, true] {
            let constants = constants.each_ref().map(Vec::as_slice);
            let mut turn = Turn::lying(lie, &old, constants, places, [terms, reads]);
            for (at, update) in [turn.args[1], turn.args[2]].into_iter().zip(&updates) {
                turn.memory.write(at, update);
            }
            turn.run(TARGETS[case % 3], backwards);
            let [_, _, _, _, _, first, second, ..] = turn.args;
            let found = turn.streams(expected.len());
            assert_same(&found, &expected, &format!("streams {case}"));
            for (at, row) in [first, second].into_iter().zip(&rows) {
                let found = turn.memory.row(at, row.len());
                assert_same(&found, row, &format!("row {case}"));
            }
            if reads == 1 {
                let kept = turn.memory.at(second, 4);
                assert_eq!(kept, [0xaa; 4], "one read writes one row");
            }
            if terms == 0 {
                continue;
            }
            // Two stages of a span share the turn: one writes the streams and the next reads them.
            let mut stage = Turn::lying(lie, &old, [constants[0], &[]], places, [terms, 0]);
            for (at, update) in [stage.args[1], stage.args[2]].into_iter().zip(&updates) {
                stage.memory.write(at, update);
            }
            let before = stage.memory.row(stage.args[5], WIDTH);
            stage.run(TARGETS[case % 3], backwards);
            let handed = stage.streams(expected.len());
            assert_same(&handed, &expected, &format!("handed streams {case}"));
            let after = stage.memory.row(stage.args[5], WIDTH);
            assert_same(&after, &before, &format!("a turn without reads {case}"));
            let mut stage = Turn::lying(lie, &handed, constants, places, [NANO_KEEP, reads]);
            stage.run(TARGETS[case % 3], backwards);
            let found = stage.streams(expected.len());
            assert_same(&found, &expected, &format!("kept streams {case}"));
            for (at, row) in [stage.args[5], stage.args[6]].into_iter().zip(&rows) {
                let found = stage.memory.row(at, row.len());
                assert_same(&found, row, &format!("row of the next stage {case}"));
            }
        }
    }
}

/// A turn that leaves codes has the streams and the first row of the other one over streams in BF16, codes of either row as `int8_rows` makes them
/// of its FP32 values, and the second row rounded to FP16. A value that no code or no FP16 stands for raises its token's word.
#[test]
fn a_coded_turn_has_the_codes_of_its_rows() {
    let mut noise = Noise(143);
    for (case, (tokens, terms, reads, whole, range)) in [
        (1, 0, 1, 1, 3.),
        (2, 1, 2, 1, 3.),
        (3, 2, 2, 0, 1e-39),
        (2, 1, 1, 0, 1e12),
        (2, NANO_KEEP, 2, 1, 3.),
    ]
    .into_iter()
    .enumerate()
    {
        let old = noise.row(tokens * 3 * WIDTH, range);
        let write = [noise.row(9, 0.75), noise.row(3, 0.75)].concat();
        let mut records: Vec<_> = (0..reads)
            .map(|_| (noise.row(3, 0.75), noise.row(WIDTH, 0.75)))
            .collect();
        // A block of zeros, and in one case a second row that FP16 cannot hold in one of its tokens.
        records[0].1[64..96].fill(0.);
        let wide = case == 4;
        if wide {
            records[1].1[700] = 1e9;
        }
        let reads_of = read_records(&records);
        let places = [16_384; 2];
        let update = noise.row(tokens * WIDTH, range);
        let turn = || {
            let mut turn = Turn::lying(
                ResidualRows::Bf16,
                &old,
                [&write, &reads_of],
                places,
                [terms, reads],
            );
            turn.memory.write(turn.args[1], &update);
            turn
        };
        for backwards in [false, true] {
            let target = TARGETS[case % 3];
            let mut plain = turn();
            plain.run(target, backwards);
            let mut own = turn();
            let blank = |bytes: usize| vec![0xaa; tokens * bytes];
            let [halves, codes, kept_codes] =
                [HALF_ROW, CODE_ROW, CODE_ROW].map(|bytes| own.memory.add(blank(bytes)));
            let raised = own.memory.add(vec![0; 4 * tokens]);
            let views = lying_views(ResidualRows::Bf16, tokens, reads);
            let views = views[..6].to_vec();
            let behind = [HALF_ROW, CODE_ROW, CODE_ROW, 4].map(|bytes| tokens * bytes);
            let views: [usize; 10] = [views, behind.to_vec()].concat().try_into().unwrap();
            let grid = nano_coded_residual_grid(views, terms, reads).unwrap();
            for i in 0..views.len() {
                let mut short = views;
                short[i] -= 1;
                assert!(nano_coded_residual_grid(short, terms, reads).is_none());
            }
            let mut args = own.args.to_vec();
            args[6] = halves;
            args.splice(7..7, [codes, kept_codes, raised]);
            args.push(whole);
            let kernel = nano_residual(target, TurnRows::Coded).unwrap();
            interpret(&kernel, &grid, &args, &mut own.memory, backwards);

            let raw = |memory: &mut Memory, at: u64, bytes: usize| -> Vec<u8> {
                (0..bytes as u64).map(|i| memory.at(at + i, 1)[0]).collect()
            };
            let streams = [&mut plain, &mut own].map(|turn| {
                let at = turn.args[0];
                raw(&mut turn.memory, at, tokens * ResidualRows::Bf16.bytes())
            });
            let refused = raw(&mut own.memory, raised, 4 * tokens);
            let refused: Vec<_> = refused
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| w[0] != 0)
                .collect();
            assert_eq!(refused, vec![wide; tokens]);
            assert_eq!(streams[0] == streams[1], !wide, "streams {case}");
            let first = plain.memory.row(plain.args[5], tokens * WIDTH);
            if whole == 1 {
                assert_same(&own.memory.row(own.args[5], tokens * WIDTH), &first, "row");
            } else {
                let left = raw(&mut own.memory, own.args[5], 64);
                assert!(
                    left == raw(&mut turn().memory, turn().args[5], 64),
                    "row {case}"
                );
            }
            let found = raw(&mut own.memory, codes, tokens * CODE_ROW);
            assert!(found == coded(&first, WIDTH), "codes {case}");
            if reads == 1 {
                let untouched = raw(&mut own.memory, kept_codes, 64);
                assert_eq!(untouched, [0xaa; 64], "one read writes one row");
                continue;
            }
            let second = plain.memory.row(plain.args[6], tokens * WIDTH);
            let found = raw(&mut own.memory, kept_codes, tokens * CODE_ROW);
            assert!(found == coded(&second, WIDTH), "kept codes {case}");
            let found = raw(&mut own.memory, halves, tokens * HALF_ROW);
            let half = |v: &f32| tenta_quant::f32_to_fp16(*v).to_le_bytes();
            let expected: Vec<u8> = second.iter().flat_map(half).collect();
            assert!(found == expected, "halves {case}");
        }
    }
}

/// The runs of a row's squares join to the host's serial sum where it is hardest: squares that lie half way between two
/// sums, whose choice is the parity of the sum before, and sums that change their binade inside a run or skip many.
#[test]
fn the_runs_of_a_row_join_to_the_serial_sum() {
    let mut noise = Noise(31);
    let mut odd = |count: usize| -> Vec<f32> {
        let row = noise.row(count, 3.);
        row.iter().map(|v| 2. * v.floor() + 1.).collect()
    };
    // From 2^24 on a sum is even, so each of these squares is a tie or next to one.
    let ties = [vec![4096.], odd(WIDTH - 1)].concat();
    let mut late = odd(WIDTH);
    late[..1000].fill(0.);
    late[1700] = 4096.;
    late[1701] = 5000.;
    let mut steps = odd(WIDTH);
    for (i, v) in steps.iter_mut().enumerate() {
        *v *= [1., 64., 1., 4096.][i * 4 / WIDTH];
    }
    let mut thirds = odd(WIDTH);
    for (i, v) in thirds.iter_mut().enumerate() {
        *v /= (3 + i % 5) as f32;
    }
    let ones = vec![1.; WIDTH];
    for (case, row) in [ties, late, steps, thirds, vec![0.; WIDTH], ones.clone()]
        .iter()
        .enumerate()
    {
        let record = (vec![1., 0., 0.], ones.clone());
        let expected = schedule::read_streams([row.as_slice(); 3], &record.0, &record.1).unwrap();
        let constants = read_records(&[record]);
        let mut turn = Turn::new(&[0.; 3 * WIDTH], [&[0.; 12], &constants], [0; 2], [0, 1]);
        turn.memory.write(turn.args[1], row);
        turn.run(TARGETS[case % 3], case % 2 == 1);
        let found = turn.memory.row(turn.args[5], WIDTH);
        assert_same(&found, &expected, &format!("sum {case}"));
    }
}

/// Where the schedule refuses a row's energy, every lane marks the streams, and the next turn of
/// ordinary values keeps every stream and every row it reads refusable.
#[test]
fn a_refused_row_stays_refused() {
    let ones = vec![1.; WIDTH];
    let write = vec![0.5; 12];
    let good = (vec![0.5, 0.25, 0.125], ones.clone());
    let update = vec![0.25; WIDTH];
    for (at, value) in [
        (0, 1e30),
        (511, f32::MAX),
        (512, f32::INFINITY),
        (WIDTH - 1, f32::NAN),
    ] {
        for (refused, lie) in [
            (0, ResidualRows::F32),
            (1, ResidualRows::F32),
            (0, ResidualRows::Bf16),
            (1, ResidualRows::Bf16),
        ] {
            // Only one of the two reads sees the value, and only through its own coefficients.
            let mut records = [good.clone(), good.clone()];
            records[1 - refused].0 = vec![0.; 3];
            let mut bad = update.clone();
            bad[at] = value;
            let finite = value.is_finite();
            let streams = [bad.as_slice(); 3];
            let host = |r: usize| schedule::read_streams(streams, &records[r].0, &records[r].1);
            assert!(host(refused).is_none());
            assert_eq!(host(1 - refused).is_some(), finite);
            let constants = read_records(&records);
            let none = [0.; 3 * WIDTH];
            let mut turn = Turn::lying(lie, &none, [&write, &constants], [0; 2], [0, 2]);
            let scratch = turn.args[5];
            turn.memory.write(scratch, &bad);
            turn.run(Target::Sm86, false);
            let left = turn.streams(3 * WIDTH);
            assert!(left[0].is_nan(), "{value} {at}");

            let next = [good.clone(), good.clone()];
            let constants = read_records(&next);
            let mut turn = Turn::lying(lie, &left, [&write, &constants], [0; 2], [1, 2]);
            turn.memory.write(turn.args[5], &update);
            turn.run(Target::Sm86, false);
            let streams = turn.streams(3 * WIDTH);
            for s in 0..3 {
                assert!(
                    streams[s * WIDTH].is_nan(),
                    "{value} {at}: stream {s} forgot it"
                );
            }
            for row in [turn.args[5], turn.args[6]] {
                assert!(!turn.memory.row(row, 1)[0].is_finite(), "{value} {at}");
            }
        }
    }
}

/// A refused row of a block marks its own streams and leaves its neighbours the schedule's bits.
#[test]
fn a_refused_row_leaves_the_rest_of_its_block() {
    let records = [(vec![0.5, 0.25, 0.125], vec![1.; WIDTH])];
    let constants = read_records(&records);
    let mut updates = Noise(9).row(3 * WIDTH, 1.);
    updates[WIDTH + 700] = f32::NAN;
    let mut turn = Turn::new(&[0.; 9 * WIDTH], [&[0.5; 12], &constants], [0; 2], [0, 1]);
    let [streams, scratch] = [turn.args[0], turn.args[5]];
    turn.memory.write(scratch, &updates);
    turn.run(Target::Sm121a, false);
    for (token, update) in updates.chunks(WIDTH).enumerate() {
        let found = turn.memory.row(scratch + (token * ROW) as u64, WIDTH);
        let left = turn
            .memory
            .row(streams + (token * 3 * ROW) as u64, 3 * WIDTH);
        match schedule::read_streams([update; 3], &records[0].0, &records[0].1) {
            Some(row) => {
                assert_same(&found, &row, &format!("row {token}"));
                assert_same(&left, &update.repeat(3), &format!("streams {token}"));
            }
            None => {
                assert_eq!(token, 1);
                assert!(left[0].is_nan() && found.iter().all(|v| !v.is_finite()));
            }
        }
    }
}

/// The energy is finite and only one gain overflows. Each lane checks six values of each row and marks its own
/// word of the streams. A later turn of ordinary values spreads the mark over the whole next row.
#[test]
fn a_gain_that_overflows_is_refused_in_every_column() {
    let write = vec![0.5; 12];
    for column in 0..6 {
        for refused in [0, 1] {
            let at = 512 * column + 85 * column + refused;
            let mut records = [0, 1].map(|_| (vec![0.5, 0.25, 0.125], vec![1.; WIDTH]));
            records[refused].1[at] = f32::MAX;
            let mut update = vec![0.25; WIDTH];
            update[at] = 8.;
            let streams = [update.as_slice(); 3];
            let host = |r: usize| schedule::read_streams(streams, &records[r].0, &records[r].1);
            assert!(host(refused).is_none() && host(1 - refused).is_some());
            let constants = read_records(&records);
            let mut turn = Turn::new(&[0.; 3 * WIDTH], [&write, &constants], [0; 2], [0, 2]);
            let [streams, scratch] = [turn.args[0], turn.args[5]];
            turn.memory.write(scratch, &update);
            turn.run(Target::Sm121a, false);
            let left = turn.memory.row(streams, 3 * WIDTH);
            let marks: Vec<usize> = (0..left.len()).filter(|&i| left[i].is_nan()).collect();
            assert_eq!(marks, [at % 512], "{refused} {at}");

            let constants = read_records(&[(vec![0.5; 3], vec![1.; WIDTH])]);
            let mut turn = Turn::new(&left, [&write, &constants], [0; 2], [1, 1]);
            turn.memory.write(turn.args[5], &[0.25; WIDTH]);
            turn.run(Target::Sm121a, false);
            let next = turn.memory.row(turn.args[5], WIDTH);
            assert!(next.iter().all(|v| !v.is_finite()), "{refused} {at}");
        }
    }
}

/// Ten expert rows in gate order.
type Picks = [Vec<f32>; 10];

/// The reduced rows of a block. The bits of `own` split the expert rows between the packet and the coordinator's own
/// rows. Both sides hold the last gates first and mix the tokens, as rows sorted by their expert do.
fn latent(rows: &[Picks], weights: &[[f32; 10]], gain: &[f32], own: u32) -> Vec<f32> {
    let tokens = rows.len();
    let [mut local, mut peers] = [const { Vec::new() }; 2];
    let mut slots = vec![[0_u32; 10]; tokens];
    for gate in (0..10).rev() {
        for (token, (rows, slots)) in rows.iter().zip(&mut slots).enumerate() {
            let (side, base) = if (own >> ((gate + token) % 10)) & 1 == 1 {
                (&mut local, NANO_LOCAL_ROW)
            } else {
                (&mut peers, 0)
            };
            slots[gate] = base + (side.len() / LATENT_ROW) as u32;
            side.extend(bytes(&rows[gate]));
        }
    }
    let head = |(weights, slots): (&[f32; 10], &[u32; 10])| {
        [
            bytes(weights),
            slots.iter().flat_map(|s| s.to_le_bytes()).collect(),
        ]
        .concat()
    };
    let mut packet: Vec<u8> = weights.iter().zip(&slots).flat_map(head).collect();
    packet.extend(peers);
    // Rows that no index names hold NaNs.
    packet.resize(tokens * NANO_PACKET_BYTES, 0xff);
    local.resize(tokens * 10 * LATENT_ROW, 0xff);
    let grid = nano_latent_grid(latent_views(tokens)).unwrap();
    let mut answers = [false, true].map(|backwards| {
        let mut memory = Memory::new(LATENT_ROW + PARTS as usize);
        let args = [&packet, &local, &bytes(gain)].map(|data| memory.add(data.clone()));
        let out = memory.add(vec![0xaa; tokens * LATENT_ROW]);
        let args = [args[0], args[1], args[2], out];
        let kernel = nano_latent(Target::Sm121a).unwrap();
        interpret(&kernel, &grid, &args, &mut memory, backwards);
        memory.row(out, tokens * LATENT as usize)
    });
    if answers[0].iter().all(|v| v.is_finite()) {
        assert_same(&answers[0], &answers[1], "lane order");
    }
    std::mem::take(&mut answers[0])
}

fn reduced(rows: &Picks, weights: &[f32; 10], gain: &[f32]) -> Option<Vec<f32>> {
    let mut answer = None;
    let ordered = rows.each_ref().map(Vec::as_slice);
    let run = schedule::routed_output(
        weights,
        &ordered,
        gain,
        &[0.; WIDTH],
        |x| {
            answer = Some(x.to_vec());
            Ok(vec![0.; WIDTH])
        },
        || "refused",
    );
    run.ok().and(answer)
}

/// Every split between a coordinator that owns no row and one that owns all of them, for one row and for blocks.
#[test]
fn a_reduction_has_the_schedules_bits_for_any_owner() {
    let mut noise = Noise(28);
    for (tokens, own, range) in [
        (1, 0, 2.),
        (1, 0x3ff, 2.),
        (1, 0x155, 1e-39),
        (1, 0x0f3, 1e10),
        (4, 0, 2.),
        (3, 0x3ff, 2.),
        (5, 0x0f3, 1e-39),
    ] {
        let gain = noise.row(LATENT as usize, 2.);
        let mut rows: Vec<Picks> = Vec::new();
        let mut weights: Vec<[f32; 10]> = Vec::new();
        let mut expected = Vec::new();
        for token in 0..tokens {
            let picks = std::array::from_fn(|_| noise.row(LATENT as usize, range));
            let mut gates: [f32; 10] = noise.row(10, 0.4).try_into().unwrap();
            gates = gates.map(f32::abs);
            gates[(own as usize + token) % 10] = 0.;
            expected.extend(reduced(&picks, &gates, &gain).unwrap());
            rows.push(picks);
            weights.push(gates);
        }
        let found = latent(&rows, &weights, &gain, own);
        assert_same(&found, &expected, &format!("{tokens} rows, owner {own:x}"));
    }
}

/// A share's rows are weighted and added in gate order and nothing else, and [`nano_latent`] takes the shares of a token for
/// its expert rows.
#[test]
fn shares_of_the_hidden_units_are_added_before_the_norm() {
    let mut noise = Noise(31);
    const SHARES: usize = 4;
    for tokens in [1, 3] {
        let gain = noise.row(LATENT as usize, 2.);
        let gates: Vec<Vec<f32>> = (0..tokens).map(|_| noise.row(10, 0.4)).collect();
        let heads = gates.iter().enumerate().flat_map(|(token, gates)| {
            let slots = (0..10).map(move |gate| NANO_LOCAL_ROW + (10 * token + gate) as u32);
            [bytes(gates), slots.flat_map(u32::to_le_bytes).collect()].concat()
        });
        let packet: Vec<u8> = heads.collect();
        let mut sums: Vec<Vec<f32>> = Vec::new();
        for _ in 0..SHARES {
            let lines = noise.row(10 * tokens * LATENT as usize, 2.);
            let mut memory = Memory::new(0);
            let packet = memory.add(packet.clone());
            let lines_at = memory.add(bytes(&lines));
            let out = memory.add(vec![0xaa; tokens * LATENT_ROW]);
            let views = [
                tokens * NANO_PACKET_HEAD,
                10 * tokens * LATENT_ROW,
                tokens * LATENT_ROW,
            ];
            let grid = nano_latent_share_grid(views).unwrap();
            let kernel = nano_latent_share(Target::Sm86).unwrap();
            interpret(&kernel, &grid, &[packet, lines_at, out], &mut memory, false);
            let found = memory.row(out, tokens * LATENT as usize);
            let line = |token: usize, gate: usize, i: usize| lines[(10 * token + gate) * 768 + i];
            let expected: Vec<f32> = (0..tokens * 768)
                .map(|at| {
                    let (token, i) = (at / 768, at % 768);
                    (0..10).fold(0., |sum, gate| {
                        sum + line(token, gate, i) * gates[token][gate]
                    })
                })
                .collect();
            assert_same(&found, &expected, &format!("{tokens} rows"));
            sums.push(found);
        }
        let ones = std::array::from_fn(|i| if i < SHARES { 1. } else { 0. });
        let rows: Vec<Picks> = (0..tokens)
            .map(|token| std::array::from_fn(|i| sums[i % SHARES][768 * token..][..768].to_vec()))
            .collect();
        let expected: Vec<f32> = { rows.iter() }
            .flat_map(|rows| reduced(rows, &ones, &gain).unwrap())
            .collect();
        let found = latent(&rows, &vec![ones; tokens], &gain, 0x3ff);
        assert_same(&found, &expected, &format!("the shares of {tokens} rows"));
    }
}

/// One nonfinite value or an energy past FP32 makes the whole row nonfinite, so its expansion cannot hide it.
#[test]
fn a_refused_reduction_leaves_no_finite_value() {
    let gain = vec![0.5; LATENT as usize];
    for (gate, at, value) in [(0, 0, f32::NAN), (4, 255, f32::INFINITY), (9, 767, 1e30)] {
        let good: Picks = std::array::from_fn(|_| vec![0.5; LATENT as usize]);
        let mut bad = good.clone();
        bad[gate][at] = value;
        assert!(reduced(&bad, &[0.1; 10], &gain).is_none());
        let expected = reduced(&good, &[0.1; 10], &gain).unwrap();
        for own in [0, 0x3ff] {
            let found = latent(std::slice::from_ref(&bad), &[[0.1; 10]], &gain, own);
            assert!(found.iter().all(|v| !v.is_finite()), "{value} {gate} {at}");
            // A block refuses that row alone.
            let block = [good.clone(), bad.clone(), good.clone()];
            let found = latent(&block, &[[0.1; 10]; 3], &gain, own);
            for (token, found) in found.chunks(LATENT as usize).enumerate() {
                if token == 1 {
                    assert!(found.iter().all(|v| !v.is_finite()), "{value} {gate} {at}");
                } else {
                    assert_same(found, &expected, &format!("{value} beside {token}"));
                }
            }
        }
    }
}
