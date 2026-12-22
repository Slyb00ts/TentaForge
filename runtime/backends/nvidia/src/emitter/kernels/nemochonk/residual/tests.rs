// =============================================================================
// File: tests.rs
// Description: The residual and latent programs against the schedule's own functions, interpreted on the host.
// Example: cargo test -p tenta-backend-nvidia --features nvidia --lib nemochonk::residual
// =============================================================================

use super::*;
use std::collections::HashMap;
use tenta_schedule::nemochonk as schedule;

const TARGETS: [Target; 3] = [Target::Sm86, Target::Sm89, Target::Sm121a];
const WIDTH: usize = HIDDEN as usize;
const ROW: usize = 4 * WIDTH;
const LATENT_ROW: usize = 4 * LATENT as usize;

#[test]
fn residual_and_latent_views_are_exact() {
    for reads in [1, 2] {
        let views = [3 * ROW, ROW, ROW, 48, reads as usize * 12304, ROW, ROW];
        for terms in 0..=2 {
            let shape = nano_residual_grid(views, terms, reads).unwrap();
            assert_eq!([shape.grid, shape.block], [[1, 1, 1], [512, 1, 1]]);
            for (i, &size) in views.iter().enumerate() {
                for wrong in [0, size - 1, size + 1, usize::MAX] {
                    let mut bad = views;
                    bad[i] = wrong;
                    assert!(nano_residual_grid(bad, terms, reads).is_none());
                }
            }
        }
        assert!(nano_residual_grid(views, 3, reads).is_none());
        for wrong in [0, 3 - reads, 3, u32::MAX] {
            assert!(nano_residual_grid(views, 1, wrong).is_none());
        }
    }
    let views = [30800, 30720, 3072, 3072];
    let shape = nano_latent_grid(views).unwrap();
    assert_eq!([shape.grid, shape.block], [[1, 1, 1], [256, 1, 1]]);
    for (i, &size) in views.iter().enumerate() {
        for wrong in [0, size - 1, size + 1, usize::MAX] {
            let mut bad = views;
            bad[i] = wrong;
            assert!(nano_latent_grid(bad).is_none());
        }
    }
}

// The host rounds every product and every sum on its own and adds the
// energy in index order.
#[test]
fn residual_and_latent_keep_the_host_operations() {
    for target in TARGETS {
        for (module, lanes, stores) in [
            (nano_residual(target).unwrap(), 512, 31),
            (nano_latent(target).unwrap(), 256, 3),
        ] {
            let text = module.image.text();
            assert!(!text.contains("fma.") && !text.contains(".ftz"));
            assert_eq!(text.matches("bar.sync 0;").count(), 2);
            assert_eq!(text.matches("ld.shared.v4.f32").count(), 16);
            assert_eq!(text.matches("sqrt.rn.f32").count(), 1);
            assert_eq!(text.matches("st.global.f32").count(), stores);
            assert_eq!(module.descriptor.bounds.exact_block, Some([lanes, 1, 1]));
            assert_eq!(module.descriptor.bounds.max_local_bytes, 0);
        }
    }
}

/// Memory of the interpreter. An access must lie whole in one buffer and on its own alignment. Shared memory is
/// the first buffer.
struct Memory(Vec<(u64, Vec<u8>)>);

impl Memory {
    fn new(shared: usize) -> Self {
        Self(vec![(1 << 32, vec![0xaa; shared])])
    }

    fn add(&mut self, data: Vec<u8>) -> u64 {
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

    fn row(&mut self, address: u64, count: usize) -> Vec<f32> {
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

/// One result from raw bits. Only the instruction forms of the two programs exist here.
fn compute(op: &str, a: [u64; 3]) -> u64 {
    let [x, y] = [a[0], a[1]].map(|v| f32::from_bits(v as u32));
    let [p, q] = [a[0], a[1]].map(|v| v & 0xffff_ffff);
    let bits = |v: f32| u64::from(v.to_bits());
    match op {
        "mov.u32" | "mov.u64" | "mov.f32" => a[0],
        "add.u64" => a[0].wrapping_add(a[1]),
        "sub.u32" => p.wrapping_sub(q) & 0xffff_ffff,
        "mad.wide.u32" => (p * q).wrapping_add(a[2]),
        "selp.b64" => a[usize::from(a[2] == 0)],
        "setp.eq.u32" => u64::from(p == q),
        "setp.ne.u32" => u64::from(p != q),
        "setp.lt.u32" => u64::from(p < q),
        "setp.ge.u32" => u64::from(p >= q),
        "and.pred" => a[0] & a[1],
        "testp.finite.f32" => u64::from(x.is_finite()),
        "add.rn.f32" => bits(x + y),
        "mul.rn.f32" => bits(x * y),
        "div.rn.f32" => bits(x / y),
        "sqrt.rn.f32" => bits(x.sqrt()),
        _ => panic!("no such instruction form: {op}"),
    }
}

struct Lane<'a> {
    held: HashMap<&'a str, u64>,
    at: usize,
}

impl<'a> Lane<'a> {
    fn value(&self, name: &str) -> u64 {
        if name.starts_with('%') || name == "smem" {
            return self.held[name];
        }
        match name.strip_prefix("0f") {
            Some(digits) => u64::from_str_radix(digits, 16).unwrap(),
            None => name.parse().unwrap(),
        }
    }

    /// Run to the next barrier (true) or to the return (false).
    fn run(&mut self, lines: &[&'a str], args: &HashMap<&str, u64>, memory: &mut Memory) -> bool {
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
                "ret" => return false,
                "bar.sync" => return true,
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
            } else if matches!(op, "st.global.f32" | "st.shared.f32") {
                let (to, value) = (reach(self, names[0]), self.value(names[1]) as u32);
                assert_eq!(to >> 32 == 1, op == "st.shared.f32", "{line}");
                memory.at(to, 4).copy_from_slice(&value.to_le_bytes());
            } else if op.starts_with("ld.") {
                let (&from, to) = names.split_last().unwrap();
                let from = reach(self, from);
                assert_eq!(from >> 32 == 1, op.starts_with("ld.shared"), "{line}");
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

/// Interpret one block. Between two barriers the lanes run one after another, in either order, so a program that
/// needs an order inside a phase answers differently for the two.
fn interpret(
    kernel: &PtxKernel,
    launch: &LaunchConfig,
    args: &[u64],
    memory: &mut Memory,
    backwards: bool,
) {
    let packet = kernel.descriptor.layout().1;
    launch.check(&kernel.descriptor, packet).unwrap();
    assert_eq!(launch.grid, [1; 3]);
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
    let mut lanes: Vec<Lane<'_>> = (0..u64::from(launch.block[0]))
        .map(|lane| Lane {
            held: HashMap::from([("%tid.x", lane), ("smem", memory.0[0].0)]),
            at: 0,
        })
        .collect();
    if backwards {
        lanes.reverse();
    }
    loop {
        let waiting = lanes
            .iter_mut()
            .filter_map(|lane| lane.run(&lines, &args, memory).then_some(()))
            .count();
        if waiting == 0 {
            return;
        }
        assert_eq!(waiting, lanes.len(), "a barrier some lanes never reach");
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

/// One residual turn over one scratch buffer, as the operators leave it: the updates lie at `places`, the first
/// row goes to the scratch start and the second behind every update.
struct Turn {
    memory: Memory,
    args: [u64; 9],
}

const KEPT: usize = 96 * 1024;

impl Turn {
    fn new(streams: &[f32], constants: [&[f32]; 2], places: [usize; 2], shape: [u32; 2]) -> Self {
        let [write, read] = constants;
        let mut memory = Memory::new(2 * ROW);
        let streams = memory.add(bytes(streams));
        let scratch = memory.add(vec![0xaa; KEPT + ROW]);
        let write = memory.add(bytes(write));
        let read = memory.add(bytes(read));
        let [update, extra] = places.map(|at| scratch + at as u64);
        let [terms, reads] = shape.map(u64::from);
        Self {
            memory,
            args: [
                streams,
                update,
                extra,
                write,
                read,
                scratch,
                scratch + KEPT as u64,
                terms,
                reads,
            ],
        }
    }

    fn run(&mut self, target: Target, backwards: bool) {
        let reads = self.args[8] as usize;
        let views = [
            3 * ROW,
            ROW,
            ROW,
            NANO_WRITE_BYTES,
            reads * NANO_READ_BYTES,
            ROW,
            ROW,
        ];
        let grid = nano_residual_grid(views, self.args[7] as u32, reads as u32).unwrap();
        let kernel = nano_residual(target).unwrap();
        interpret(&kernel, &grid, &self.args, &mut self.memory, backwards);
    }
}

/// Read records for the program: three coefficients, a word the program never reads, the gain.
fn read_records(reads: &[(Vec<f32>, Vec<f32>)]) -> Vec<f32> {
    let record = |(c, gain): &(Vec<f32>, Vec<f32>)| [c.as_slice(), &[f32::NAN], gain].concat();
    reads.iter().flat_map(record).collect()
}

/// Every count of terms and reads, over the places where the dense, GDP, sparse and routed operators leave their
/// updates (GDP and routed updates overlap the first row), over ordinary and subnormal values.
#[test]
fn a_residual_turn_has_the_schedules_bits() {
    let mut noise = Noise(176);
    for (case, (terms, reads, places, range)) in [
        (0, 1, [0; 2], 3.),
        (0, 2, [20_480; 2], 3.),
        (1, 1, [61_440; 2], 3.),
        (1, 2, [6_144; 2], 3.),
        (1, 2, [16_384; 2], 1e-39),
        (2, 1, [46_080, 3_072], 1e-39),
        (2, 2, [46_080, 3_072], 1e12),
    ]
    .into_iter()
    .enumerate()
    {
        let old: Vec<Vec<f32>> = (0..3).map(|_| noise.row(WIDTH, range)).collect();
        let mix = noise.row(9, 0.75);
        let gain = noise.row(3, 0.75);
        let records: Vec<_> = (0..reads)
            .map(|_| (noise.row(3, 0.75), noise.row(WIDTH, 0.75)))
            .collect();
        let updates = places.map(|_| noise.row(WIDTH, range));
        // One place holds what was written there last.
        let mut update = updates[usize::from(places[0] == places[1])].clone();
        let expected = if terms == 0 {
            [update.as_slice().try_into().unwrap(); 3]
        } else {
            if terms == 2 {
                for (a, b) in update.iter_mut().zip(&updates[1]) {
                    *a += b;
                }
            }
            let old = std::array::from_fn(|s| old[s].as_slice());
            schedule::write_streams(old, &mix, &gain, &update).unwrap()
        };
        let now = expected.each_ref().map(|row| row.as_slice());
        let rows: Vec<_> = records
            .iter()
            .map(|(c, gain)| schedule::read_streams(now, c, gain).unwrap())
            .collect();
        let constants = [[mix, gain].concat(), read_records(&records)];
        for backwards in [false, true] {
            let constants = constants.each_ref().map(Vec::as_slice);
            let mut turn = Turn::new(&old.concat(), constants, places, [terms, reads]);
            for (at, update) in places.iter().zip(&updates) {
                let scratch = turn.args[5];
                turn.memory.write(scratch + *at as u64, update);
            }
            turn.run(TARGETS[case % 3], backwards);
            let [streams, _, _, _, _, first, second, ..] = turn.args;
            let found = turn.memory.row(streams, 3 * WIDTH);
            assert_same(&found, expected.as_flattened(), &format!("streams {case}"));
            for (at, row) in [first, second].into_iter().zip(&rows) {
                let found = turn.memory.row(at, WIDTH);
                assert_same(&found, row, &format!("row {case}"));
            }
            if reads == 1 {
                let kept = turn.memory.at(second, 4);
                assert_eq!(kept, [0xaa; 4], "one read writes one row");
            }
        }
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
        for refused in [0, 1] {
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
            let mut turn = Turn::new(&[0.; 3 * WIDTH], [&write, &constants], [0; 2], [0, 2]);
            let [streams, scratch] = [turn.args[0], turn.args[5]];
            turn.memory.write(scratch, &bad);
            turn.run(Target::Sm86, false);
            assert!(turn.memory.row(streams, 1)[0].is_nan(), "{value} {at}");

            let left = turn.memory.row(streams, 3 * WIDTH);
            let next = [good.clone(), good.clone()];
            let constants = read_records(&next);
            let mut turn = Turn::new(&left, [&write, &constants], [0; 2], [1, 2]);
            turn.memory.write(turn.args[5], &update);
            turn.run(Target::Sm86, false);
            for s in 0..3 {
                let first = turn.memory.row(streams + (s * ROW) as u64, 1)[0];
                assert!(first.is_nan(), "{value} {at}: stream {s} forgot it");
            }
            for row in [turn.args[5], turn.args[6]] {
                assert!(!turn.memory.row(row, 1)[0].is_finite(), "{value} {at}");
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

/// Expert rows in gate order, split between the packet and the coordinator's own rows by the bits of `own`.
fn latent(rows: &[Vec<f32>; 10], weights: &[f32; 10], gain: &[f32], own: u32) -> Vec<f32> {
    let [mut local, mut peers, mut slots] = [const { Vec::new() }; 3];
    for (gate, row) in rows.iter().enumerate() {
        let (side, base) = if (own >> gate) & 1 == 1 {
            (&mut local, NANO_LOCAL_ROW)
        } else {
            (&mut peers, 0)
        };
        slots.extend((base + (side.len() / LATENT_ROW) as u32).to_le_bytes());
        side.extend(bytes(row));
    }
    // Rows that no index names hold NaNs.
    let mut packet = [bytes(weights), slots, peers].concat();
    packet.resize(NANO_PACKET_BYTES, 0xff);
    local.resize(10 * LATENT_ROW, 0xff);
    let views = [packet.len(), local.len(), 4 * gain.len(), LATENT_ROW];
    let grid = nano_latent_grid(views).unwrap();
    let mut answers = [false, true].map(|backwards| {
        let mut memory = Memory::new(LATENT_ROW);
        let args = [&packet, &local, &bytes(gain)].map(|data| memory.add(data.clone()));
        let out = memory.add(vec![0xaa; LATENT_ROW]);
        let args = [args[0], args[1], args[2], out];
        let kernel = nano_latent(Target::Sm121a).unwrap();
        interpret(&kernel, &grid, &args, &mut memory, backwards);
        memory.row(out, LATENT as usize)
    });
    if answers[0].iter().all(|v| v.is_finite()) {
        assert_same(&answers[0], &answers[1], "lane order");
    }
    std::mem::take(&mut answers[0])
}

fn reduced(rows: &[Vec<f32>; 10], weights: &[f32; 10], gain: &[f32]) -> Option<Vec<f32>> {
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

/// Every split between a coordinator that owns no row and one that owns all ten.
#[test]
fn a_reduction_has_the_schedules_bits_for_any_owner() {
    let mut noise = Noise(28);
    for (own, range) in [(0, 2.), (0x3ff, 2.), (0x155, 1e-39), (0x0f3, 1e10)] {
        let rows: [Vec<f32>; 10] = std::array::from_fn(|_| noise.row(LATENT as usize, range));
        let mut weights: [f32; 10] = noise.row(10, 0.4).try_into().unwrap();
        weights = weights.map(f32::abs);
        weights[own as usize % 10] = 0.;
        let gain = noise.row(LATENT as usize, 2.);
        let expected = reduced(&rows, &weights, &gain).unwrap();
        let found = latent(&rows, &weights, &gain, own);
        assert_same(&found, &expected, &format!("owner {own:x}"));
    }
}

/// One nonfinite value or an energy past FP32 makes the whole row nonfinite, so its expansion cannot hide it.
#[test]
fn a_refused_reduction_leaves_no_finite_value() {
    let gain = vec![0.5; LATENT as usize];
    for (gate, at, value) in [(0, 0, f32::NAN), (4, 255, f32::INFINITY), (9, 767, 1e30)] {
        let mut rows: [Vec<f32>; 10] = std::array::from_fn(|_| vec![0.5; LATENT as usize]);
        rows[gate][at] = value;
        assert!(reduced(&rows, &[0.1; 10], &gain).is_none());
        for own in [0, 0x3ff] {
            let found = latent(&rows, &[0.1; 10], &gain, own);
            assert!(found.iter().all(|v| !v.is_finite()), "{value} {gate} {at}");
        }
    }
}
