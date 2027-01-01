// =============================================================================
// File: plan_tests.rs
// Description: The packets of a NemoChonk block over a checked memory, against the layers' definitions. No card is opened.
// Example: cargo test -p tenta-backend-amd --features amd --lib kernels::nemochonk::plan_tests
// =============================================================================

use super::host::{Decays, IndexNorm, Landed};
use super::plan::*;
use super::rows::{POWERS, VISIT_WORDS};
use super::seats::{BLOCK_POSITIONS, CacheBlock, ENTRY_BYTES};
use super::single;
use super::sparse::{
    HEADS, INDEX_WORDS, LedPlanes, NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS,
    NANO_SUM_RUN, SCORE_TILE, SCORED_POSITIONS, listed_at, scored_words,
};
use super::sparse_tests::{self, COLUMNS};
use super::{BLOCK_ROWS, GATES, LATENT_WORDS, PAIR_WORDS, QUERY_WORDS, STREAM_WORDS};
use crate::aql::FenceScope;
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::orders_of;
use crate::kernels::schedule::CHAIN_SOURCE_NONE;
use std::ops::Range;
use tenta_execution_artifact::{NEMOCHONK_EXPERT_SCALE, NEMOCHONK_EXPERTS};
use tenta_schedule::nemochonk::{
    expert_route, normalized_latent, read_streams, route_rows, write_streams,
};
use tenta_schedule::routed::{RoutedOrder, routed_order};
use tenta_tensor_parallel::nemochonk::{NanoSeatState, seat_state};
use tenta_tensor_parallel::partition::{
    GRID_BLOCK_POSITIONS, block_slice, slice_compact_row, slice_positions,
};

/// A repeatable source of made-up values.
pub(super) struct Noise(pub(super) u64);

impl Noise {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
    /// Values in `[-size, size)`.
    pub(super) fn row(&mut self, words: usize, size: f32) -> Vec<f32> {
        (0..words)
            .map(|_| (self.next() as f32 / (1u64 << 31) as f32 - 0.5) * 2. * size)
            .collect()
    }
}

/// Equal bits, all of them numbers.
pub(super) fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
}

fn logistic(v: f32) -> f32 {
    1. / (1. + (-v).exp())
}

/// One word of a made-up matrix over `x`: four nonzero columns a row, all of them taken from its address.
fn made_word(key: usize, row: usize, x: &[f32], activated: bool) -> f32 {
    let mut sum = 0f32;
    for j in 0..4 {
        let scale = ((key + row * 3 + j) % 13) as f32 * 0.17 - 0.9;
        sum = scale.mul_add(x[(key + row * 31 + j * 977) % x.len()], sum);
    }
    if activated {
        (16. * (sum.max(0.) / 16.).tanh()).powi(2)
    } else {
        sum
    }
}

pub(super) fn made(matrix: &ProductMatrix, x: &[f32], activated: bool) -> Vec<f32> {
    let key = (matrix.weights / 4) as usize;
    (0..matrix.rows)
        .map(|row| made_word(key, row, x, activated))
        .collect()
}

pub(super) fn made_pair(pair: &ProductPair, x: &[f32]) -> Vec<f32> {
    made(&pair.down, &made(&pair.up, x, true), false)
}

/// The nearest BF16 values, of two as near the one whose last bit is even. They are as FP32 words.
fn halved(row: &[f32]) -> Vec<f32> {
    let near = |v: &f32| {
        let bits = v.to_bits();
        let up = u32::from(bits & 0xffff > 0x8000 - (bits >> 16 & 1));
        f32::from_bits(((bits >> 16) + up) << 16)
    };
    row.iter().map(near).collect()
}

/// [`made`] over the rounded row.
fn made_in_half(matrix: &ProductMatrix, x: &[f32], activated: bool) -> Vec<f32> {
    made(matrix, &halved(x), activated)
}

fn made_pair_in_half(pair: &ProductPair, x: &[f32]) -> Vec<f32> {
    made_in_half(&pair.down, &made_in_half(&pair.up, x, true), false)
}

/// The same in BF16, whose program it does not name.
fn in_half(matrix: ProductMatrix) -> ProductMatrix {
    let storage = TileStorage::of(30).unwrap();
    ProductMatrix { storage, ..matrix }
}

/// Words of one head's state matrix.
pub(super) const HEAD_STATE: usize = HEAD_WORDS * 128;

/// One channel of the causal convolution, the oldest lag first, behind its activation.
fn convolved(lags: [f32; 3], now: f32, taps: &[f32]) -> f32 {
    let mut z = lags[0] * taps[0];
    z = lags[1].mul_add(taps[1], z);
    z = lags[2].mul_add(taps[2], z);
    z = now.mul_add(taps[3], z);
    z * logistic(z)
}

fn normalized(row: &[f32], inverse: f32, epsilon: f32) -> Vec<f32> {
    let squares = row.iter().map(|v| v * v).sum::<f32>();
    let scale = (squares * inverse + epsilon).sqrt().recip();
    row.iter().map(|v| v * scale).collect()
}

/// One row of the delta rule: heads of 64 rows of 128, each decayed, moved towards three values and read once.
/// `mixed` holds the query heads, three key heads for each of them, then the values. `rates` holds the exponents,
/// then three strengths a head.
fn stepped(held: &mut [f32], mixed: &[f32], rates: &[f32]) -> Vec<f32> {
    let heads = rates.len() / 4;
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    let head_row = |of: usize, head: usize| &mixed[(of * heads + head) * 128..][..128];
    let mut answer = Vec::with_capacity(heads * HEAD_WORDS);
    for (wave, row) in held.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        let head = wave / 64;
        let decay = rates[head].exp();
        row.iter_mut().for_each(|v| *v *= decay);
        for c in 0..3 {
            let key = head_row(c + 1, head);
            let value = mixed[4 * heads * 128 + c * heads * HEAD_WORDS + wave];
            let error = rates[(c + 1) * heads + head] * (value - dot(row, key));
            for (v, key) in row.iter_mut().zip(key) {
                *v = error.mul_add(*key, *v);
            }
        }
        answer.push(dot(row, head_row(0, head)) * 128f32.sqrt().recip());
    }
    answer
}

/// The first address of a checked memory. Every buffer starts four gigabytes behind the one before it.
const FIRST: u64 = 1 << 44;

struct Space {
    name: &'static str,
    values: Vec<u32>,
    /// The last packet that read a word, and the last that wrote it. Zero is none.
    read: Vec<u32>,
    wrote: Vec<u32>,
}

/// Plays a launch packet by packet. The addressing of each program is its assembly's. The arithmetic is a plain
/// form of it, which the definitions below share, so equal bits prove the addresses and not the kernels. Refused:
/// an address outside a buffer, a word read before anything wrote it, two packets of one stage that touch a word
/// one of them writes, a 64-byte line that two packets of one stage write, and any use but a copy of what a BF16 product wrote
/// before the host has read its fault words and found none ([`confirmed`]).
#[derive(Default)]
pub(super) struct Memory {
    spaces: Vec<Space>,
    packet: u32,
    /// The first packet of the running stage.
    stage: u32,
    /// The packets whose words nobody may use: BF16 products whose fault words the host has not read, or has found set, and the
    /// copies of what they wrote.
    doubted: Vec<u32>,
    copying: bool,
}

impl Memory {
    pub(super) fn space(&mut self, name: &'static str, words: usize) -> u64 {
        let base = FIRST + ((self.spaces.len() as u64) << 32);
        self.spaces.push(Space {
            name,
            values: vec![0; words],
            read: vec![0; words],
            wrote: vec![0; words],
        });
        base
    }
    fn find(&mut self, address: u64) -> (&mut Space, usize) {
        assert!(
            address >= FIRST && address.is_multiple_of(4),
            "{address:#x}"
        );
        let (index, byte) = ((address - FIRST) >> 32, (address - FIRST) & 0xffff_ffff);
        let space = &mut self.spaces[index as usize];
        let word = (byte / 4) as usize;
        assert!(
            word < space.values.len(),
            "{} word {word} is past its {}",
            space.name,
            space.values.len()
        );
        (space, word)
    }
    fn bits(&mut self, address: u64) -> u32 {
        let (packet, stage) = (self.packet, self.stage);
        let (space, word) = self.find(address);
        let wrote = space.wrote[word];
        assert!(wrote != 0, "{} word {word} is read unwritten", space.name);
        assert!(
            wrote < stage || wrote == packet,
            "{} word {word} is read beside its writer",
            space.name
        );
        space.read[word] = packet;
        let (name, value) = (space.name, space.values[word]);
        if self.doubted.contains(&wrote) {
            assert!(
                self.copying,
                "{name} word {word} is used before its fault words are read"
            );
            if !self.doubted.contains(&packet) {
                self.doubted.push(packet);
            }
        }
        value
    }
    fn get(&mut self, address: u64) -> f32 {
        f32::from_bits(self.bits(address))
    }
    fn row(&mut self, address: u64, words: usize) -> Vec<f32> {
        (0..words).map(|i| self.get(past(address, i))).collect()
    }
    fn put_row(&mut self, address: u64, row: &[f32]) {
        for (i, &value) in row.iter().enumerate() {
            self.put(past(address, i), value);
        }
    }
    /// Whether the table of the powers of two lies at an address.
    fn table(&mut self, address: u64) -> bool {
        let mut words = POWERS
            .iter()
            .flat_map(|&word| [word as u32, (word >> 32) as u32]);
        (0..2 * POWERS.len()).all(|i| Some(self.bits(past(address, i))) == words.next())
    }
    fn long(&mut self, address: u64) -> u64 {
        let [low, high] = [0, 1].map(|i| u64::from(self.bits(past(address, i))));
        low | (high << 32)
    }
    /// Where a list of cache blocks names the first of a card's positions from `row` on, `places` of them a block.
    fn slot(&mut self, list: u64, row: usize, (places, units): (usize, usize)) -> u32 {
        let block = self.bits(past(list, row / places)) as usize;
        (block * units + row % places) as u32
    }
    /// Stored codes, four a word.
    fn codes(&mut self, address: u64, count: usize) -> Vec<u8> {
        (0..count / 4)
            .flat_map(|i| self.bits(past(address, i)).to_le_bytes())
            .collect()
    }
    /// The positions of a row in `lists`, whose rows are `stride` bytes apart.
    fn list(&mut self, (lists, stride, counts): (u64, usize, u64), row: usize) -> Vec<u32> {
        let count = self.bits(past(counts, row)) as usize;
        let list = lists + (row * stride) as u64;
        (0..count).map(|i| self.bits(past(list, i))).collect()
    }
    /// The keys or the values of listed positions.
    fn stored(&mut self, plane: u64, list: &[u32]) -> Vec<u8> {
        let rows = list
            .iter()
            .map(|&at| plane + u64::from(at) * COLUMNS as u64);
        rows.flat_map(|row| self.codes(row, COLUMNS)).collect()
    }
    fn put_bits(&mut self, address: u64, value: u32) {
        let (packet, stage) = (self.packet, self.stage);
        let (space, word) = self.find(address);
        let beside = |seen: u32| seen >= stage && seen != packet;
        assert!(
            !beside(space.read[word]),
            "{} word {word} is written beside its reader",
            space.name
        );
        let line = word / 16 * 16..(word / 16 * 16 + 16).min(space.wrote.len());
        assert!(
            !space.wrote[line].iter().any(|&seen| beside(seen)),
            "the line of {} word {word} has two writers",
            space.name
        );
        space.wrote[word] = packet;
        space.values[word] = value;
    }
    fn put(&mut self, address: u64, value: f32) {
        self.put_bits(address, value.to_bits());
    }
    /// A host access, between two launches.
    fn alone(&mut self) {
        self.packet += 1;
        self.stage = self.packet;
        self.copying = false;
    }
    pub(super) fn host(&mut self, address: u64, values: &[f32]) {
        self.alone();
        for (i, &value) in values.iter().enumerate() {
            self.put(past(address, i), value);
        }
    }
    pub(super) fn host_bits(&mut self, address: u64, values: impl IntoIterator<Item = u32>) {
        self.alone();
        for (i, value) in values.into_iter().enumerate() {
            self.put_bits(past(address, i), value);
        }
    }
    /// Codes the host stores, four a word.
    pub(super) fn host_codes(&mut self, address: u64, codes: &[u8]) {
        let words = codes.as_chunks::<4>().0.iter();
        self.host_bits(address, words.map(|&word| u32::from_le_bytes(word)));
    }
    pub(super) fn load(&mut self, address: u64, words: usize) -> Vec<f32> {
        self.alone();
        self.row(address, words)
    }
    /// Whether nothing has read or written any of the words.
    fn untouched(&self, address: u64, words: usize) -> bool {
        let space = &self.spaces[((address - FIRST) >> 32) as usize];
        let first = ((address - FIRST) & 0xffff_ffff) as usize / 4;
        (first..first + words).all(|word| space.read[word] == 0 && space.wrote[word] == 0)
    }
    /// Words of a buffer that something wrote.
    fn written(&self, base: u64) -> usize {
        let space = &self.spaces[((base - FIRST) >> 32) as usize];
        space.wrote.iter().filter(|&&packet| packet != 0).count()
    }
    pub(super) fn run(&mut self, plan: &[Dispatch]) {
        assert!(
            plan.last().is_some_and(|packet| packet.barrier),
            "the completion does not wait for the launch"
        );
        self.play(plan);
    }
    /// Packets behind all that ran before them: a launch, or a part of one between two turns. As the runner publishes
    /// them, one that waits acquires for those beside it, which acquire nothing (this account holds that they read
    /// nothing the others write).
    pub(super) fn play(&mut self, plan: &[Dispatch]) {
        for order in orders_of(plan, &vec![None; plan.len()]) {
            assert_eq!(order.waits, order.acquire != FenceScope::None);
        }
        self.alone();
        for packet in plan {
            self.packet += 1;
            if packet.barrier {
                self.stage = self.packet;
            }
            self.step(packet);
        }
    }
    /// Notes a row with a value that is no number.
    fn note(&mut self, fault: u64, row: &[f32]) {
        if row.iter().any(|value| !value.is_finite()) {
            self.put_bits(fault, 1);
        }
    }
    /// The convolution of `rows` behind the past rows at `history`, and the unit norm of their first vectors.
    fn mix(
        &mut self,
        [out, input, history, taps]: [u64; 4],
        (channels, rows): (usize, usize),
        normed: usize,
    ) {
        assert!(channels.is_multiple_of(128) && normed <= channels / 128);
        for c in 0..channels {
            let taps = self.row(past(taps, 4 * c), 4);
            let mut lags: [f32; 3] =
                std::array::from_fn(|i| self.get(past(history, i * channels + c)));
            for row in 0..rows {
                let now = self.get(past(input, row * channels + c));
                self.put(past(out, row * channels + c), convolved(lags, now, &taps));
                lags = [lags[1], lags[2], now];
            }
            for (i, lag) in lags.into_iter().enumerate() {
                self.put(past(history, i * channels + c), lag);
            }
        }
        for at in (0..rows).flat_map(|row| (0..normed).map(move |v| row * channels + v * 128)) {
            let row = self.row(past(out, at), 128);
            for (i, v) in normalized(&row, 1., 1e-6).into_iter().enumerate() {
                self.put(past(out, at + i), v);
            }
        }
    }
    /// The delta rule of `rows` over the matrices at `state`. A row holds the card's own heads alone, in every plane.
    fn delta(&mut self, [mixed, rates, state, out]: [u64; 4], heads: usize, rows: usize) {
        assert!((1..=DECAYS).contains(&heads));
        let lanes = heads * HEAD_LANES;
        let mut held = self.row(state, heads * HEAD_STATE);
        for row in 0..rows {
            let mixed = self.row(past(mixed, row * lanes), lanes);
            let rates = self.row(past(rates, row * 4 * heads), 4 * heads);
            let answer = stepped(&mut held, &mixed, &rates);
            self.put_row(past(out, row * heads * HEAD_WORDS), &answer);
        }
        self.put_row(state, &held);
    }
    fn step(&mut self, packet: &Dispatch) {
        let mut block = [0u8; 256];
        for &(at, value) in &packet.arguments {
            block[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        let long = |at: usize| u64::from_le_bytes(block[at..at + 8].try_into().unwrap());
        let word = |at: usize| u32::from_le_bytes(block[at..at + 4].try_into().unwrap()) as usize;
        let single = |at: usize| f32::from_bits(word(at) as u32);
        let groups = packet.workgroups as usize;
        self.copying = packet.program == Program::CopyFlat;
        if single::activations(packet, 0).is_some() {
            self.doubted.push(self.packet);
        }
        match packet.program {
            Program::NanoProductTiles | Program::NanoExpertTiles | Program::NanoWideTiles => {
                let grouped = packet.program == Program::NanoProductTiles;
                let (weights, x, out, table) = (long(0), long(8), long(16), long(40));
                let (turns, tiles, magic) = (word(24), word(48), word(52));
                let activated = word(28) >> 31 == 1;
                let storage = TileStorage::of(word(28) as u32 & 0x7fff_ffff).unwrap();
                assert!(turns > 0 && !storage.indexed());
                assert_eq!(
                    storage.tiles().map(|(program, _)| program),
                    Some(packet.program)
                );
                let rows = if grouped {
                    long(32) as usize
                } else {
                    assert_eq!(long(32), 0);
                    groups / tiles * 4
                };
                assert!(!grouped || groups / tiles == rows.div_ceil(32));
                assert!(groups.is_multiple_of(tiles));
                assert!((0..groups).all(|g| divided(g, tiles, magic) == g / tiles));
                for tile in 0..tiles {
                    let record: [u64; TILE_RECORD] = std::array::from_fn(|i| {
                        u64::from(self.bits(past(table, tile * TILE_RECORD + i)))
                    });
                    let inputs = wide_inputs(&record);
                    assert!((1..=inputs.len() as u64).contains(&record[2]));
                    assert!(record[3] == 0 && record[12..] == [0; 4]);
                    let key = ((weights + record[0]) / 4) as usize;
                    for (slot, input) in inputs.into_iter().enumerate() {
                        // A slot past the live rows is read like the others and stores nothing.
                        let row = self.row(x + input, turns * 256);
                        if slot as u64 >= record[2] {
                            continue;
                        }
                        let to = out + record[1] + slot as u64 * long(56);
                        for r in 0..rows {
                            self.put(past(to, r), made_word(key, r, &row, activated));
                        }
                    }
                }
            }
            Program::NanoBf16Grouped | Program::NanoBf16GroupedUp => {
                let (weights, x, out, faults) = (long(0), long(8), long(16), long(0x38));
                let (columns, rows, height) = (word(0x18), word(0x20), word(0x24));
                let (from, to, parts) = (word(0x28), word(0x2c), word(0x30));
                assert!(word(0x1c) == 0 && parts == rows.div_ceil(128));
                assert_eq!(groups, height / 128 * parts);
                assert!((0..groups).all(|g| divided(g, parts, word(0x34)) == g / parts));
                let activated = packet.program == Program::NanoBf16GroupedUp;
                for row in 0..rows {
                    let values = halved(&self.row(x + (row * from) as u64, columns));
                    self.note(past(faults, row), &values);
                    for r in 0..height {
                        let value = made_word((weights / 4) as usize, r, &values, activated);
                        self.put(past(out + (row * to) as u64, r), value);
                    }
                }
            }
            Program::NanoBf16Expert | Program::NanoBf16ExpertUp => {
                let (weights, x, out, records) = (long(0), long(8), long(16), long(0x18));
                let (parts, columns, from, to) = (word(0x20), word(0x28), word(0x30), word(0x34));
                let (list, faults) = (long(0x38), long(0x40));
                assert!(groups.is_multiple_of(parts));
                assert!((0..groups).all(|g| divided(g, parts, word(0x24)) == g / parts));
                let up = packet.program == Program::NanoBf16ExpertUp;
                for record in 0..groups / parts {
                    let record = records + (record * 32) as u64;
                    let [far, place] = [0, 8].map(|at| self.long(record + at));
                    let [tile, rows] = [4, 5].map(|i| self.bits(past(record, i)) as usize);
                    assert!((1..=single::RECORD_ROWS).contains(&rows));
                    let key = ((weights + far) / 4) as usize;
                    for i in 0..rows {
                        let slot = tile * 16 + i;
                        let source = self.bits(past(list, slot)) as usize;
                        assert!(source < BLOCK_ROWS, "slot {slot} has no row");
                        let values = if up {
                            halved(&self.row(x + (source * from) as u64, columns))
                        } else {
                            let pairs = self.row(x + (slot * from) as u64, columns / 2);
                            let pairs = pairs.into_iter().map(f32::to_bits);
                            let halves = pairs.flat_map(|two| [two << 16, two >> 16 << 16]);
                            halves.map(f32::from_bits).collect()
                        };
                        self.note(past(faults, source), &values);
                        let values = (0..parts * 256).map(|r| made_word(key, r, &values, up));
                        let values = values.collect::<Vec<_>>();
                        let to = out + place + (i * to) as u64;
                        if up {
                            let halves = halved(&values);
                            for (at, two) in halves.as_chunks::<2>().0.iter().enumerate() {
                                let bits = two[0].to_bits() >> 16 | two[1].to_bits();
                                self.put_bits(past(to, at), bits);
                            }
                        } else {
                            self.put_row(to, &values);
                        }
                    }
                }
            }
            Program::NanoProduct if word(40) == u32::MAX as usize => {
                let (list, out, turns) = (long(0), long(16), word(24));
                let (code, activated) = (word(28) & 0x7fff_ffff, word(28) >> 31 == 1);
                let storage = TileStorage::of(code as u32).unwrap();
                assert!(storage.lone() == packet.program && storage.indexed() == (long(32) != 0));
                let own = word(44);
                assert!(groups.is_multiple_of(own));
                for place in 0..groups / own {
                    let [weights, x] = [0, 1].map(|i| {
                        let half = |i: usize| past(list, place * LISTED_BYTES / 4 + i);
                        let low = u64::from(self.bits(half(2 * i)));
                        low | (u64::from(self.bits(half(2 * i + 1))) << 32)
                    });
                    if weights == 0 {
                        continue;
                    }
                    let row = self.row(x, turns * 256);
                    for r in 0..own * 4 {
                        let value = made_word((weights / 4) as usize, r, &row, activated);
                        self.put(past(out, place * own * 4 + r), value);
                    }
                }
            }
            Program::NanoProduct => {
                let (weights, x, out) = (long(0), long(8), long(16));
                let code = (word(28) & 0x7fff_ffff) as u32;
                let storage = TileStorage::of(code).unwrap();
                assert!(storage.lone() == packet.program && storage.indexed() == (long(32) != 0));
                let row = self.row(x, word(24) * 256);
                let stride = word(24) * 256 / storage.elements * storage.bytes;
                let (skip, run) = (word(40), word(44));
                let own = if run == 0 { groups } else { run };
                assert!(groups.is_multiple_of(own) && (run > 0 || skip == 0));
                for group in 0..groups {
                    let from = weights + (group / own * (own * 4 * stride + skip)) as u64;
                    for r in 0..4 {
                        let place = (from / 4) as usize;
                        let value =
                            made_word(place, group % own * 4 + r, &row, word(28) >> 31 == 1);
                        self.put(past(out, group * 4 + r), value);
                    }
                }
            }
            Program::NanoRowsMix => {
                let (channels, rows, slices) = (word(32), word(36), word(44));
                assert!(groups == (channels / 128) << slices && rows <= 32 << slices);
                let history = self.long(long(16)) + long(0x30);
                self.mix(
                    [long(0), long(8), history, long(24)],
                    (channels, rows),
                    word(40),
                );
            }
            Program::NanoStepMix => {
                let vectors = word(0x20);
                assert!(groups == vectors);
                let history = self.long(long(16)) + word(0x2c) as u64;
                self.mix(
                    [long(0), long(8), history, long(24)],
                    (vectors * 128, 1),
                    word(0x28),
                );
            }
            Program::Elementwise => {
                let (out, a, b) = (long(0), long(8), long(16));
                let (count, op, width) = (word(24), word(28), word(40));
                assert!(op < 2 && word(64) == 0 && long(72) == 0);
                for g in 0..groups {
                    for v in (0..width.min(256)).filter(|v| g * width + v < count) {
                        let x = self.get(past(a, g * word(48) + v));
                        let y = self.get(past(b, g * word(52) + v));
                        let gate = if op == 1 {
                            y * logistic(y)
                        } else {
                            logistic(y)
                        };
                        self.put(past(out, g * word(44) + v), x * gate);
                    }
                }
            }
            Program::NanoDelta => {
                let heads = word(32);
                assert!(groups == heads * HEAD_WORDS / 8);
                let state = self.long(long(16)) + long(40);
                self.delta([long(0), long(8), state, long(24)], heads, word(36));
            }
            Program::NanoStepDelta => {
                let (heads, waves) = (word(0x20), word(0x24));
                assert!(waves == 16 * heads && groups == waves);
                let state = self.long(long(16)) + word(0x2c) as u64;
                self.delta([long(0), long(8), state, long(24)], heads, 1);
            }
            Program::NanoStepNorm => {
                let [answers, gates, gains, to] = [0, 8, 16, 24].map(long);
                let (stride, heads) = (word(0x20) / 4, word(0x24));
                assert!(groups.is_multiple_of(heads) && long(0x30) == 0);
                for g in 0..groups {
                    let (row, head) = (divided(g, heads, word(0x28)), g % heads);
                    let answer = self.row(past(answers, g * HEAD_WORDS), HEAD_WORDS);
                    let gate = self.row(past(gates, g * HEAD_WORDS), HEAD_WORDS);
                    let gain = self.row(past(gains, head * HEAD_WORDS), HEAD_WORDS);
                    let gated = answer.iter().zip(gate);
                    let gated = gated.map(|(v, gate)| v * (gate * logistic(gate)));
                    let normed = normalized(&gated.collect::<Vec<_>>(), 1. / 64., 1e-5);
                    let normed = normed.iter().zip(gain).map(|(v, gain)| v * gain);
                    let to = past(to, row * stride + head * HEAD_WORDS);
                    self.put_row(to, &normed.collect::<Vec<_>>());
                }
            }
            Program::StreamNorm => {
                let (out, input, gain, width) = (long(0), long(8), long(16), word(24));
                let heads = word(28);
                assert!(word(48) != 1 && [64, 72, 80, 88, 96].iter().all(|&at| long(at) == 0));
                for g in 0..groups {
                    let (row, head) = (g / heads, g % heads);
                    let from = row * word(32) + head * word(36);
                    let values = self.row(past(input, from), width);
                    let gain = self.row(past(gain, head * width), width);
                    let values = normalized(&values, single(56), single(52));
                    let to = row * word(40) + head * word(44);
                    for (i, (v, gain)) in values.into_iter().zip(gain).enumerate() {
                        self.put(past(out, to + i), v * gain);
                    }
                }
            }
            Program::NanoSparseScores => {
                let [index, queries, weights, scores] = [0, 8, 16, 24].map(long);
                let (rows, stride, pairs) = (word(32), word(36), word(40));
                assert!(pairs == rows.div_ceil(2) && groups.is_multiple_of(pairs));
                assert!((0..groups).all(|g| divided(g, pairs, word(44)) == g / pairs));
                let positions = groups / pairs * 128;
                assert!(positions <= stride);
                let list = self.long(long(0x30) + 8);
                for row in 0..rows {
                    let query = self.row(past(queries, row * INDEX_WORDS), INDEX_WORDS);
                    // turned back
                    let query = sparse_tests::turned(&query, NANO_INDEX_COLUMNS);
                    let weights = self.row(past(weights, row * NANO_INDEX_HEADS), NANO_INDEX_HEADS);
                    let own = past(scores, row * scored_words(stride));
                    let mut top = f32::NEG_INFINITY;
                    for at in 0..positions {
                        let block = u64::from(self.bits(past(list, at / BLOCK_POSITIONS)));
                        let within = at % BLOCK_POSITIONS * NANO_INDEX_COLUMNS;
                        let key = index + block * long(0x38) + within as u64;
                        let key = self.codes(key, NANO_INDEX_COLUMNS);
                        let score = sparse_tests::score(&query, &weights, &key);
                        self.put(past(own, at), score);
                        top = top.max(score);
                        if at % SCORE_TILE == SCORE_TILE - 1 {
                            self.put(past(own, stride + at / SCORE_TILE), top);
                            top = f32::NEG_INFINITY;
                        }
                    }
                }
            }
            Program::NanoSparseSelect => {
                let [scores, visible, near, far, less, more, fault] =
                    [0, 8, 16, 24, 32, 40, 48].map(long);
                let (stride, units) = (word(56), [word(60) & 0xffff, word(60) >> 16]);
                for row in 0..groups {
                    let blocks = self.long(long(0x40) + row as u64 * long(0x48) + 8);
                    let seen = self.bits(past(visible, row)) as usize;
                    assert!(seen <= stride);
                    let own = past(scores, row * scored_words(stride));
                    let scores = self.row(own, seen);
                    if scores.iter().any(|score| !score.is_finite()) {
                        self.put_bits(past(fault, row), 1);
                    }
                    for (tile, scores) in scores.as_chunks::<SCORE_TILE>().0.iter().enumerate() {
                        let top = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                        assert_eq!(self.get(past(own, stride + tile)).to_bits(), top.to_bits());
                    }
                    let cards = [(near, less), (far, more)].into_iter().zip(units);
                    for (((lists, counts), units), list) in cards.zip(sparse_tests::choice(&scores))
                    {
                        self.put_bits(past(counts, row), list.len() as u32);
                        for (i, at) in list.into_iter().enumerate() {
                            let slot =
                                self.slot(blocks, at as usize, (GRID_BLOCK_POSITIONS, units));
                            self.put_bits(past(lists, row * NANO_CHOSEN_POSITIONS + i), slot);
                        }
                    }
                }
            }
            Program::NanoStepOrder => {
                assert!(groups == 1);
                let blocks = self.long(long(0) + 8);
                for at in 0..NANO_CHOSEN_POSITIONS {
                    let slot = self.slot(blocks, at, (1 << word(16), word(20)));
                    self.put_bits(past(long(8), at), slot);
                }
            }
            Program::NanoSparseDots => {
                let [queries, keys, lists, counts, dots] = [0, 8, 16, 24, 32].map(long);
                let (stride, waves) = (word(40), 1 << word(44));
                assert!(groups.is_multiple_of(waves));
                for row in 0..groups / waves {
                    let list = self.list((lists, stride, counts), row);
                    assert!(list.len() <= waves * 64);
                    let query = self.row(past(queries, row * QUERY_WORDS), QUERY_WORDS);
                    let query = sparse_tests::turned(&query, COLUMNS);
                    let keys = self.stored(keys, &list);
                    for (head, query) in query.chunks(COLUMNS).enumerate() {
                        let dots_of = sparse_tests::dots(query, keys.chunks(COLUMNS));
                        for (i, dot) in dots_of.into_iter().enumerate() {
                            self.put(
                                past(dots, (row * NANO_CHOSEN_POSITIONS + i) * HEADS + head),
                                dot,
                            );
                        }
                    }
                }
            }
            Program::NanoSparseShares => {
                let [dots, counts, marks] = [0, 8, 16].map(long);
                assert!(groups.is_multiple_of(HEADS / 2));
                for row in 0..groups * 2 / HEADS {
                    let count = self.bits(past(counts, row)) as usize;
                    for head in 0..HEADS {
                        let place =
                            |i: usize| past(dots, (row * NANO_CHOSEN_POSITIONS + i) * HEADS + head);
                        let own = (0..count).map(|i| self.get(place(i))).collect::<Vec<_>>();
                        let (shares, peak_and_mass) = sparse_tests::shares(&own);
                        for (i, share) in shares.into_iter().enumerate() {
                            self.put(place(i), share);
                        }
                        for (i, mark) in peak_and_mass.into_iter().enumerate() {
                            self.put(past(marks, (row * HEADS + head) * 2 + i), mark);
                        }
                    }
                }
            }
            Program::NanoSparseSums => {
                let [values, lists, counts, shares, sums] = [0, 8, 16, 24, 32].map(long);
                let (stride, parts) = (word(40), 1 << word(44));
                assert!(groups.is_multiple_of(2 * parts));
                for row in 0..groups / (2 * parts) {
                    let list = self.list((lists, stride, counts), row);
                    assert!(parts == 1 || list.len() <= parts * NANO_SUM_RUN);
                    let values = self.stored(values, &list);
                    for head in 0..HEADS {
                        let own = (0..list.len()).map(|i| {
                            self.get(past(
                                shares,
                                (row * NANO_CHOSEN_POSITIONS + i) * HEADS + head,
                            ))
                        });
                        let own = own.collect::<Vec<_>>();
                        let mut runs = vec![vec![0f32; COLUMNS]; parts];
                        let all = own
                            .chunks(NANO_SUM_RUN)
                            .zip(values.chunks(NANO_SUM_RUN * COLUMNS));
                        for (i, (shares, values)) in all.enumerate() {
                            let run = sparse_tests::run_sum(shares, values.chunks(COLUMNS));
                            for (sum, run) in runs[i % parts].iter_mut().zip(run) {
                                *sum += run;
                            }
                        }
                        for (part, run) in runs.into_iter().enumerate() {
                            let to = (row * parts + part) * QUERY_WORDS + head * COLUMNS;
                            for (i, sum) in run.into_iter().enumerate() {
                                self.put(past(sums, to + i), sum);
                            }
                        }
                    }
                }
            }
            Program::NanoSparseJoin => {
                let (sums, parts, to) = (long(0), word(8), long(16));
                assert!(groups.is_multiple_of(HEADS) && parts.is_power_of_two() && parts <= 16);
                for row in 0..groups / HEADS {
                    let mut whole = vec![0f32; QUERY_WORDS];
                    for part in row * parts..(row + 1) * parts {
                        let run = self.row(past(sums, part * QUERY_WORDS), QUERY_WORDS);
                        whole.iter_mut().zip(run).for_each(|(sum, run)| *sum += run);
                    }
                    self.put_row(past(to, row * QUERY_WORDS), &whole);
                }
            }
            Program::NanoSparseNorm => {
                let [from, gain, bias, to] = [0, 8, 16, 24].map(long);
                assert!(groups == 1);
                let [x, gain, bias] = [from, gain, bias].map(|at| self.row(at, STREAM_WORDS));
                self.put_row(to, &sparse_tests::normed(&x, &gain, &bias));
            }
            Program::NanoSparseTurn => {
                let (heads, columns) = (1usize << word(16), 1usize << word(20));
                assert!(groups == (heads * columns).div_ceil(1024));
                let row = self.row(long(0), heads * columns);
                self.put_row(long(8), &sparse_tests::turned(&row, heads));
            }
            Program::NanoStepVisit | Program::NanoLoneVisit => {
                let [streams, update, second, read, shortcut, constants] =
                    [0, 8, 16, 24, 32, 40].map(long);
                assert!(groups == 1 && word(72) == 1);
                // Only products over codes have token tiles and a third addend. The copy goes to the second card. A visit
                // without a shortcut leaves the place of its tiles alone.
                assert!([0x50, 0x58, 0x68].iter().all(|&at| long(at) == 0));
                assert!(shortcut == 0 || long(0x60) == 0);
                let copy = long(0x70);
                let place = |stream: usize, column: usize| {
                    past(streams, (column / 16 * 3 + stream) * 16 + column % 16)
                };
                let mut row = self.row(update, STREAM_WORDS);
                if second != 0 {
                    let second = self.row(second, STREAM_WORDS);
                    row.iter_mut().zip(second).for_each(|(a, b)| *a += b);
                }
                let words = self.row(constants, VISIT_WORDS);
                let held: [Vec<f32>; 3] = if word(76) == 1 {
                    std::array::from_fn(|_| row.clone())
                } else {
                    let old: [Vec<f32>; 3] = std::array::from_fn(|stream| {
                        (0..STREAM_WORDS)
                            .map(|i| self.get(place(stream, i)))
                            .collect()
                    });
                    let old = old.each_ref().map(Vec::as_slice);
                    write_streams(old, &words[..9], &words[9..12], &row)
                        .unwrap()
                        .map(Vec::from)
                };
                for (stream, row) in held.iter().enumerate() {
                    for (i, &value) in row.iter().enumerate() {
                        self.put(place(stream, i), value);
                    }
                }
                let held = held.each_ref().map(Vec::as_slice);
                for (places, mix, gain) in [([read, copy], 12, 48), ([shortcut, 0], 15, 56)] {
                    if places[0] != 0 {
                        let gain = self.row(long(gain), STREAM_WORDS);
                        let row = read_streams(held, &words[mix..mix + 3], &gain).unwrap();
                        for to in places.into_iter().filter(|&to| to != 0) {
                            self.put_row(to, &row);
                        }
                    }
                }
            }
            Program::NanoStepCombine | Program::NanoLoneCombine => {
                let [picks, places, weights, output, gain] = [0, 8, 16, 24, 32].map(long);
                assert!(groups == 1 && word(48) == 1 && long(0x38) == 0);
                let rows: [Vec<f32>; GATES] = std::array::from_fn(|gate| {
                    let place = self.bits(past(places, gate)) as usize;
                    self.row(past(picks, place * LATENT_WORDS), LATENT_WORDS)
                });
                let weights = self.row(weights, GATES).try_into().unwrap();
                let gain = self.row(gain, LATENT_WORDS);
                let rows = rows.each_ref().map(Vec::as_slice);
                self.put_row(output, &normalized_latent(&weights, &rows, &gain).unwrap());
            }
            Program::NanoRowsFold => {
                let [first, marks, second, others, heads, powers] =
                    [0, 8, 16, 24, 32, 40].map(long);
                assert!(groups == HEADS && long(0x30) == 0 && self.table(powers));
                let mut parts = vec![(first, marks)];
                parts.extend((second != 0).then_some((second, others)));
                let parts = parts.into_iter().map(|(values, marks)| {
                    (self.row(values, QUERY_WORDS), self.row(marks, 2 * HEADS))
                });
                let parts = parts.collect::<Vec<_>>();
                self.put_row(heads, &sparse_tests::folded(&parts));
            }
            Program::NanoStepRoute => {
                let [scores, bias, places, near, far, weights, _, powers] =
                    [0, 8, 16, 24, 32, 40, 48, 56].map(long);
                assert!(groups == 1 && self.table(powers) && single(64) == NEMOCHONK_EXPERT_SCALE);
                let [scores, bias] = [scores, bias].map(|at| self.row(at, NEMOCHONK_EXPERTS));
                let (experts, shares) = expert_route(&scores, &bias).unwrap();
                self.put_row(weights, &shares);
                for (gate, &expert) in experts.iter().enumerate() {
                    self.put_bits(past(long(0x48), gate), expert as u32);
                }
                for (gate, expert) in experts.into_iter().enumerate() {
                    for (rank, list) in [near, far].into_iter().enumerate() {
                        for (half, first) in [0, GATES].into_iter().enumerate() {
                            for i in (0..2).filter(|_| list != 0) {
                                let word = expert * 8 + rank * 4 + half * 2 + i;
                                let word = self.bits(past(places, word));
                                let to = (first + gate) * LISTED_BYTES / 4 + i;
                                self.put_bits(past(list, to), word);
                            }
                        }
                    }
                }
            }
            Program::NanoStepRates => {
                let [x, weights, bias, decay, to] = [0, 8, 16, 24, 32].map(long);
                assert!(groups == word(0x28));
                let heads = groups * HEAD_UNIT;
                let x = self.row(x, STREAM_WORDS);
                let mut own = |at: u64, words: usize| {
                    let mut own = self.row(at, heads * words);
                    own.resize(DECAYS * words, 0.);
                    own
                };
                let decays =
                    Decays::checked(own(weights, STREAM_WORDS), own(bias, 1), own(decay, 1));
                self.put_row(to, &decays.unwrap().exponents(&x)[..heads]);
            }
            Program::NanoStepStore => {
                assert!(groups == 1);
                let [key, value, index] = [0, 8, 16].map(long);
                let rows = [
                    (key, COLUMNS),
                    (value, COLUMNS),
                    (index, NANO_INDEX_COLUMNS),
                ];
                let rows = rows.map(|(at, words)| self.row(at, words));
                let [gain, bias] = [24, 32].map(|at| self.row(long(at), NANO_INDEX_COLUMNS));
                let norm = IndexNorm::checked(gain, bias).unwrap();
                let codes = norm.stored_row(&rows[0], &rows[1], &rows[2]).unwrap();
                let (cache, index) = codes.split_at(2 * COLUMNS);
                let (keys, values) = cache.split_at(COLUMNS);
                let [own, sought] = [0x10, 0x18].map(|at| self.long(long(0x28) + at));
                let places = [
                    (own + word(0x30) as u64, keys),
                    (own + word(0x34) as u64, values),
                    (sought + long(0x38), index),
                ];
                for (to, codes) in places {
                    for (i, &word) in codes.as_chunks::<4>().0.iter().enumerate() {
                        self.put_bits(past(to, i), u32::from_le_bytes(word));
                    }
                }
            }
            Program::ChainIds => {
                let (ids, sources, rows) = (long(0), long(8), word(0x20));
                assert!(groups == 1 && rows == 1 && word(0x28) == rows);
                assert!(self.bits(sources) == CHAIN_SOURCE_NONE);
                self.bits(ids);
                self.put_bits(long(24), u32::MAX);
            }
            Program::CopyFlat => {
                let quads = long(16) as usize;
                assert_eq!(groups, quads.div_ceil(512));
                for i in 0..4 * quads {
                    let value = self.bits(past(long(8), i));
                    self.put_bits(past(long(0), i), value);
                }
            }
            other => panic!("{other:?} is not in a block"),
        }
    }
}

/// The sixteen inputs of an expert tile's record: 16-bit counts of 1,024 bytes, the lower half of a word first.
fn wide_inputs(record: &[u64; TILE_RECORD]) -> Vec<u64> {
    let halves = record[4..12]
        .iter()
        .flat_map(|two| [two & 0xffff, two >> 16]);
    halves.map(|units| units * 1024).collect()
}

/// What a card keeps of a made-up seat, as the pool of the seats lays it out.
#[derive(Clone, Debug)]
pub(super) struct Kept {
    pub(super) shape: CacheBlock,
    pub(super) record: u64,
    /// The first block of the pool. The seat's own ones lie behind it, the last one first.
    pub(super) pool: u64,
    list: u64,
    blocks: Vec<u32>,
    card: (usize, usize),
}

impl Kept {
    /// A seat of `positions` stored ones on the card `rank` of `cards`, whose codes are `codes`, over a record of so many
    /// words. The block that is another one's holds codes too: a card scores whole waves of positions.
    pub(super) fn of(
        m: &mut Memory,
        card: (usize, usize),
        (positions, record): (usize, usize),
        mut codes: impl FnMut(usize) -> Vec<u8>,
    ) -> Self {
        let shape = CacheBlock::of(card.0, card.1);
        let own = positions.div_ceil(BLOCK_POSITIONS);
        let blocks = (1..=own as u32).rev().collect::<Vec<_>>();
        let bytes = (own + 1) * shape.bytes();
        let pool = m.space("pool", bytes / 4);
        m.host_codes(pool, &codes(bytes));
        // A program reads the words of a whole short list, and of a whole wave of scores.
        let words = own.max(NANO_CHOSEN_POSITIONS / GRID_BLOCK_POSITIONS);
        let words = words.next_multiple_of(SCORED_POSITIONS / BLOCK_POSITIONS);
        let list = m.space("list", words);
        let named = blocks.iter().copied().chain(std::iter::repeat(0));
        m.host_bits(list, named.take(words));
        Self {
            shape,
            record: m.space("record", record),
            pool,
            list,
            blocks,
            card,
        }
    }
    /// The entry of a row at `position`, whose places are `scrap` where the card does not keep them.
    pub(super) fn entry(&self, position: usize, scrap: u64) -> Vec<u32> {
        let (rank, cards) = self.card;
        let own = block_slice(position / GRID_BLOCK_POSITIONS, cards) == rank;
        let row = slice_compact_row(position % BLOCK_POSITIONS, cards);
        let block = u64::from(self.blocks[position / BLOCK_POSITIONS]);
        let first = self.pool + block * self.shape.bytes() as u64;
        let within = position % BLOCK_POSITIONS * NANO_INDEX_COLUMNS;
        let codes = if own {
            first + (row * COLUMNS) as u64
        } else {
            scrap
        };
        let sought = if rank + 1 == cards {
            first + within as u64
        } else {
            scrap
        };
        let entry = [self.record, self.list, codes, sought];
        assert_eq!(size_of_val(&entry), ENTRY_BYTES);
        let halves = entry.into_iter().flat_map(|word| [word, word >> 32]);
        halves.map(|half| half as u32).collect()
    }
    /// The numbers by which a list names the card's own positions `rows`.
    pub(super) fn slots(&self, rows: impl IntoIterator<Item = u32>) -> Vec<u32> {
        let slot = |row| self.shape.slot(&self.blocks, row as usize).unwrap();
        rows.into_iter().map(slot).collect()
    }
    /// Where the keys and the values of the sparse layer `ordinal` begin.
    pub(super) fn home(&self, ordinal: usize) -> SparseHome {
        let [keys, values] = [self.shape.keys(ordinal), self.shape.values(ordinal)]
            .map(|first| self.pool + first as u64);
        SparseHome { keys, values }
    }
    /// Its keys and its values, the card's own positions in their order.
    pub(super) fn codes(&self, m: &mut Memory, ordinal: usize) -> [Vec<u8>; 2] {
        let (rank, cards) = self.card;
        let rows = slice_positions(self.blocks.len() * BLOCK_POSITIONS, rank, cards);
        let slots = self.slots(0..rows as u32);
        let SparseHome { keys, values } = self.home(ordinal);
        m.alone();
        [keys, values].map(|plane| m.stored(plane, &slots))
    }
    /// Its index rows, on the last card.
    pub(super) fn sought(&self, m: &mut Memory, ordinal: usize) -> Vec<u8> {
        let first = self.pool + self.shape.index(ordinal) as u64;
        m.alone();
        let rows = self.blocks.iter().map(|&block| {
            let row = first + u64::from(block) * self.shape.bytes() as u64;
            m.codes(row, BLOCK_POSITIONS * NANO_INDEX_COLUMNS)
        });
        rows.collect::<Vec<_>>().concat()
    }
}

/// The tile program's division of a workgroup by the tiles of its packet.
fn divided(group: usize, tiles: usize, magic: usize) -> usize {
    if tiles == 1 {
        group
    } else {
        ((group as u64 * magic as u64) >> 32) as usize
    }
}

/// An FP32 matrix whose words follow from `key`, which stands for its address.
pub(super) fn matrix(rank: usize, rows: usize, columns: usize, key: usize) -> ProductMatrix {
    ProductMatrix {
        rank,
        rows,
        columns,
        weights: 4 * key as u64,
        map: 0,
        storage: TileStorage::of(0).unwrap(),
        skipped: 0,
    }
    .checked()
    .unwrap()
}

/// The matrix in `Q8_0`, whose tiles take sixteen rows. Its first word still names it to the made-up products.
pub(super) fn wide(matrix: ProductMatrix) -> ProductMatrix {
    let storage = TileStorage::of(8).unwrap();
    ProductMatrix { storage, ..matrix }
}

/// The buffers of one card at the sizes the engine gives them, and its results in host memory.
#[derive(Clone, Copy)]
struct Side {
    buffers: BlockBuffers,
    table: u64,
    host: u64,
}

fn side(m: &mut Memory) -> Side {
    Side {
        buffers: BlockBuffers {
            input: m.space("input", INPUT_BYTES / 4),
            hidden: m.space("hidden", HIDDEN_WORDS),
            results: m.space("staged", RESULT_WORDS),
        },
        table: m.space("table", TILE_LIMIT * TILE_RECORD),
        host: m.space("host", LANDED_WORDS),
    }
}

impl Side {
    /// The fault words of the next launch, which the host clears.
    fn faults(&self, m: &mut Memory) -> u64 {
        let faults = past(self.host, FAULT);
        m.host_bits(faults, [0; BLOCK_ROWS]);
        faults
    }
    /// The rows that the last launch, of this card alone, noted.
    fn noted(&self, m: &mut Memory) -> Vec<usize> {
        confirmed(m, std::slice::from_ref(self))
    }
    /// Where a launch finds word `first` of its rows.
    fn rows(&self, first: usize) -> u64 {
        past(self.buffers.input, NANO_CHOSEN_POSITIONS + first)
    }
    /// Runs a launch as the engine does and reads what it left in host memory.
    fn launch(
        &self,
        m: &mut Memory,
        sheet: Option<&Sheet>,
        stages: Stages,
        used: usize,
    ) -> Vec<f32> {
        if let Some(sheet) = sheet {
            assert_eq!(sheet.bytes().len(), sheet.words().len() * 4);
            m.host_bits(self.table, sheet.words().iter().copied());
        }
        let plan = landed(stages, self.host, self.buffers.results, used).unwrap();
        m.run(&plan);
        if !m.doubted.is_empty() {
            assert!(self.noted(m).is_empty(), "a launch noted a row");
        }
        m.load(self.host, used)
    }
}

/// The rows that the last launch noted on any of its cards. Where there are none, what its products wrote may be used from now on.
/// Otherwise nobody may, until something else is written there.
fn confirmed(m: &mut Memory, sides: &[Side]) -> Vec<usize> {
    let doubted = std::mem::take(&mut m.doubted);
    let mut rows = Vec::new();
    for side in sides {
        let words = m.load(past(side.host, FAULT), BLOCK_ROWS);
        let own = words.iter().enumerate();
        rows.extend(own.filter_map(|(row, word)| (word.to_bits() != 0).then_some(row)));
    }
    if !rows.is_empty() {
        m.doubted = doubted;
    }
    rows
}

/// Runs the turns of BF16 products as the engine does, and answers the launches that ran and the rows the last one noted.
fn in_turns(
    m: &mut Memory,
    sides: &[Side],
    cards: Vec<(usize, single::ProductTurns, usize)>,
) -> (usize, Vec<usize>) {
    for (rank, ..) in &cards {
        // A turn that leaves no answers copies a quad all the same.
        m.host(sides[*rank].buffers.results, &[0.; 4]);
    }
    let mut ran = 0;
    for launch in single::launches(cards) {
        for (rank, stages, words) in launch {
            let side = &sides[rank];
            let plan = landed(stages, side.host, side.buffers.results, words).unwrap();
            single::checked(&plan, side.buffers.hidden).unwrap();
            m.run(&plan);
        }
        ran += 1;
        let noted = confirmed(m, sides);
        if !noted.is_empty() {
            return (ran, noted);
        }
    }
    (ran, Vec::new())
}

/// The recurrent layer row by row, from its definition.
pub(super) struct Recurrence {
    history: [Vec<f32>; 3],
    held: Vec<f32>,
    /// Whether all products but the strengths read BF16 rows.
    single: bool,
}

impl Recurrence {
    /// An empty seat.
    pub(super) fn empty() -> Self {
        Self {
            history: std::array::from_fn(|_| vec![0.; MIXED_WORDS]),
            held: vec![0.; DECAYS * HEAD_STATE],
            single: false,
        }
    }
    /// Whether a card holds its part of the past rows and of the state.
    pub(super) fn lies_in(&self, m: &mut Memory, record: u64, home: &RecurrentHome) -> bool {
        let held = &self.held[home.heads.start * HEAD_STATE..home.heads.end * HEAD_STATE];
        let runs = channel_runs(&home.heads);
        let lags = self.history.iter().flat_map(|row| {
            let runs = runs.iter().cloned();
            runs.flat_map(move |run| row[run].iter().copied())
        });
        let lags = lags.collect::<Vec<_>>();
        let [state, history] = [home.state, home.history].map(|at| record + at as u64);
        same(&m.load(state, held.len()), held) && same(&m.load(history, lags.len()), &lags)
    }
    pub(super) fn step(
        &mut self,
        [query, key, value, beta, gate, output]: &[ProductMatrix; 6],
        (taps, gain): (&[f32], &[f32]),
        decays: &[f32],
        x: &[f32],
    ) -> Vec<f32> {
        let product = if self.single { made_in_half } else { made };
        let now = [query, key, value]
            .map(|matrix| product(matrix, x, false))
            .concat();
        let [a, b, c] = &self.history;
        let mut mixed = (0..MIXED_WORDS)
            .map(|i| convolved([a[i], b[i], c[i]], now[i], &taps[4 * i..][..4]))
            .collect::<Vec<_>>();
        self.history.rotate_left(1);
        self.history[2] = now;
        for head in mixed[..4 * DECAYS * 128]
            .as_chunks_mut::<128>()
            .0
            .iter_mut()
        {
            let unit = normalized(head, 1., 1e-6);
            head.copy_from_slice(&unit);
        }
        let strengths = made(beta, x, false).into_iter().map(logistic);
        let rates = decays.iter().copied().chain(strengths).collect::<Vec<_>>();
        let delta = stepped(&mut self.held, &mixed, &rates);
        let gated = delta
            .iter()
            .zip(product(gate, x, false))
            .map(|(v, gate)| v * (gate * logistic(gate)))
            .collect::<Vec<_>>();
        let normed = gated
            .as_chunks::<64>()
            .0
            .iter()
            .flat_map(|head| normalized(head, 1. / 64., 1e-5))
            .zip(gain)
            .map(|(v, gain)| v * gain)
            .collect::<Vec<_>>();
        product(output, &normed, false)
    }
}

/// The `run` of a made-up matrix on the card `rank`. Its address gives each row the words the whole matrix has there, and
/// runs evenly apart have addresses evenly apart, with room for each run's bytes.
pub(super) fn run_of(whole: &ProductMatrix, rank: usize, run: Range<usize>) -> ProductMatrix {
    let turns = (1..=13).find(|turns| (28 + turns * whole.columns).is_multiple_of(13));
    let row = 31 + turns.unwrap() * whole.columns;
    let key = (whole.weights / 4) as usize + run.start * row;
    ProductMatrix {
        storage: whole.storage,
        map: whole.map,
        ..matrix(rank, run.len(), whole.columns, key)
    }
}

/// Words a recurrent layer takes of a card's part of a record.
pub(super) const fn recurrent_words(heads: usize) -> usize {
    heads * (HEAD_STATE + 3 * HEAD_LANES)
}

/// The parts of a made-up recurrent layer on the cards that hold `records`, in which it is empty and lies behind `before`
/// others. Their planes have no address yet.
pub(super) fn homes(
    m: &mut Memory,
    matrices: &[ProductMatrix; 6],
    (taps, gain): (&[f32], &[f32]),
    records: &[u64],
    before: usize,
) -> Vec<RecurrentHome> {
    let shares = seat_state(1, records.len()).unwrap().into_iter();
    let homes = shares
        .zip(records)
        .enumerate()
        .map(|(rank, (share, &record))| {
            let heads = share.heads;
            let own = share.channels.iter().flat_map(|run| {
                taps[run.start * NANO_TAPS..run.end * NANO_TAPS]
                    .iter()
                    .copied()
            });
            let own = own.collect::<Vec<_>>();
            let words = recurrent_words(heads.len());
            let state = before * words * 4;
            m.host(record + state as u64, &vec![0.; words]);
            let (conv, scale) = (m.space("taps", own.len()), m.space("gain", gain.len()));
            m.host(conv, &own);
            m.host(scale, gain);
            let mut inputs: [Vec<ProductMatrix>; 5] = Default::default();
            for ((runs, whole), (bands, width)) in inputs.iter_mut().zip(matrices).zip(HEAD_BANDS) {
                let own = head_runs(bands, width, &heads).into_iter();
                runs.extend(own.map(|run| run_of(whole, rank, run)));
            }
            RecurrentHome {
                ordinal: 0,
                inputs,
                planes: 0,
                history: state + heads.len() * HEAD_STATE * 4,
                state,
                conv,
                gain: past(scale, heads.start * HEAD_WORDS),
                heads,
            }
        });
    homes.collect()
}

/// Every cut of `total` rows against the definition, with the heads on `cards` cards. The launches and the host's
/// writes between them are the engine's.
fn recurrent_rows(total: usize, cuts: &[&[usize]], cards: usize, single: bool) {
    let mut noise = Noise(7);
    let xs = noise.row(total * STREAM_WORDS, 2.);
    let decays = noise.row(total * DECAYS, 0.5);
    let decays = decays.into_iter().map(|v| -v.abs()).collect::<Vec<_>>();
    let taps = noise.row(NANO_TAPS * MIXED_WORDS, 0.6);
    let gain = noise.row(DELTA_WORDS, 1.);
    let mut keys = [11, 23, 37, 41, 59, 73].into_iter();
    let matrices =
        RECURRENT_MATRICES.map(|(_, rows, columns)| matrix(0, rows, columns, keys.next().unwrap()));
    // As in the files: only the strengths are in a type no wide tile reads.
    let matrices = matrices.map(|of| match of.rows {
        _ if single => in_half(of),
        72 => of,
        _ => wide(of),
    });
    let mut known = Recurrence {
        single,
        ..Recurrence::empty()
    };
    let want = xs
        .as_chunks::<STREAM_WORDS>()
        .0
        .iter()
        .zip(decays.as_chunks::<DECAYS>().0.iter())
        .flat_map(|(x, decays)| known.step(&matrices, (&taps[..], &gain[..]), decays, x))
        .collect::<Vec<_>>();
    for cuts in cuts {
        assert_eq!(cuts.iter().sum::<usize>(), total);
        let mut m = Memory::default();
        let shares = seat_state(1, cards).unwrap().into_iter();
        let records = shares.map(|share| m.space("record", recurrent_words(share.heads.len())));
        let records = records.collect::<Vec<_>>();
        let homes = homes(&mut m, &matrices, (&taps, &gain), &records, 0);
        let mut parts = homes
            .into_iter()
            .map(|home| (side(&mut m), home))
            .collect::<Vec<_>>();
        for ((side, _), record) in parts.iter().zip(&records) {
            m.host_bits(
                side.buffers.entry(),
                [*record as u32, (record >> 32) as u32],
            );
        }
        let mut first = 0;
        for &rows in *cuts {
            let used = rows * STREAM_WORDS;
            let xs = &xs[first * STREAM_WORDS..][..used];
            let mut outputs = Vec::new();
            let mut second = Vec::new();
            for (rank, (side, home)) in parts.iter_mut().enumerate() {
                // New planes for each block: a word that no packet of the block wrote is then refused.
                let planes = HeadPlanes::of(&home.heads);
                home.planes = m.space("planes", planes.words());
                m.host(past(home.planes, planes.ones), &[1.; 256]);
                m.host(side.rows(0), xs);
                let mut sheet = Sheet::at(side.table);
                let noted = single.then(|| side.faults(&mut m));
                let stages = recurrent_stages(rows, side.buffers, home, &mut sheet, noted).unwrap();
                if rank == 0 {
                    let output = matrices[5];
                    outputs = recurrent_output(rows, side.buffers, home, output, &mut sheet, noted)
                        .unwrap();
                }
                m.host_bits(side.table, sheet.words().iter().copied());
                if single {
                    // The products alone: nothing of the seat is written yet.
                    m.host(side.buffers.results, &[0.; 4]);
                    side.launch(&mut m, None, stages.mixed, 4);
                    assert!(side.noted(&mut m).is_empty());
                    assert!(m.untouched(past(home.planes, planes.convolved.first), 1));
                } else {
                    m.run(&kept(stages.mixed).unwrap());
                }
                // The host writes the exponents beside that launch, so none of its packets may touch a rate.
                let rates = planes.rates;
                let words = rates.end() - rates.first;
                assert!(m.untouched(past(home.planes, rates.first), words));
                for row in 0..rows {
                    let decays = &decays[(first + row) * DECAYS..][..DECAYS];
                    m.host(
                        past(home.planes, rates.row(row)),
                        &decays[home.heads.clone()],
                    );
                }
                second.push(stages.stepped);
            }
            let (side, home) = &parts[0];
            let mut second = second.into_iter();
            let mut own = second.next().unwrap();
            if cards == 1 {
                own.push(std::mem::take(&mut outputs));
            } else {
                m.run(&kept(std::mem::take(&mut own)).unwrap());
                let normed = HeadPlanes::of(&home.heads).normed;
                for ((side, other), stages) in parts[1..].iter().zip(second) {
                    let width = other.heads.len() * HEAD_WORDS;
                    let left = side.launch(&mut m, None, stages, rows * width);
                    for (row, words) in left.chunks(width).enumerate() {
                        let place = normed.row(row) + other.heads.start * HEAD_WORDS;
                        m.host(past(home.planes, place), words);
                    }
                }
                own.push(outputs);
            }
            let got = side.launch(&mut m, None, own, used);
            assert!(
                same(&got, &want[first * STREAM_WORDS..][..used]),
                "{cuts:?} on {cards}"
            );
            // Mixed rows twice, strengths and rates, then gate and delta. The first card has all normed heads.
            for (rank, (_, home)) in parts.iter().enumerate() {
                let normed = if rank == 0 { DELTA_WORDS } else { 0 };
                let row = home.heads.len() * (2 * 704 + 3 + 4 + 2 * HEAD_WORDS) + normed;
                assert_eq!(
                    m.written(home.planes),
                    256 + rows * row,
                    "a block of {rows}"
                );
            }
            first += rows;
        }
        for ((_, home), record) in parts.iter().zip(records) {
            assert!(known.lies_in(&mut m, record, home));
        }
    }
}

/// Blocks of any cut leave the rows, the past rows and the state that the definition gives row by row.
#[test]
fn recurrent_blocks_follow_the_definition() {
    for single in [false, true] {
        recurrent_rows(12, &[&[12], &[1, 9, 2]], 1, single);
    }
}

/// The same with the heads on several cards.
#[test]
fn the_heads_of_a_recurrent_block_may_lie_on_any_cards() {
    for cards in [2, 3, 6] {
        for single in [false, true] {
            recurrent_rows(9, &[&[9], &[1, 8]], cards, single);
        }
    }
}

/// The same for a whole block of 256 rows, and for one cut where no tile is full.
#[test]
#[ignore = "256 rows through the packet interpreter: run it in release"]
fn a_full_recurrent_block_follows_the_definition() {
    for (cards, single) in [(1, false), (2, false), (1, true), (2, true)] {
        recurrent_rows(
            BLOCK_ROWS,
            &[&[256], &[200, 56], &[5, 128, 1, 77, 45]],
            cards,
            single,
        );
    }
}

/// The runs of a card's heads are the channels the shared seat layout gives it, and all cards together have every
/// row of every matrix once. Four and five cards would divide a unit of heads, which no program here steps
/// ([`a_part_of_no_whole_heads_is_refused`]).
#[test]
fn head_runs_are_the_shared_layouts_channels() {
    let rows = |runs: &[Range<usize>]| runs.iter().cloned().flatten().collect::<Vec<_>>();
    for (&(_, whole, _), (bands, width)) in RECURRENT_MATRICES.iter().zip(HEAD_BANDS) {
        assert_eq!(whole, bands * DECAYS * width);
    }
    let whole = |cards: &usize| {
        let shares = seat_state(1, *cards).unwrap();
        let unit = |share: &NanoSeatState| share.heads.len().is_multiple_of(HEAD_UNIT);
        shares.iter().all(unit)
    };
    let counts = (1..=DECAYS / HEAD_UNIT).filter(whole).collect::<Vec<_>>();
    assert_eq!(counts, [1, 2, 3, 6]);
    for cards in counts {
        let shares = seat_state(1, cards).unwrap();
        for share in &shares {
            assert!(!share.heads.is_empty());
            assert_eq!(rows(&channel_runs(&share.heads)), rows(&share.channels));
        }
        for (bands, width) in HEAD_BANDS {
            let mut all = shares
                .iter()
                .flat_map(|share| rows(&head_runs(bands, width, &share.heads)))
                .collect::<Vec<_>>();
            all.sort_unstable();
            assert!(all.into_iter().eq(0..bands * DECAYS * width));
        }
    }
    assert_eq!(channel_runs(&(0..DECAYS)).len(), 3);
}

/// A card's part of a layer that is no whole part, and a launch that would complete before its last packet, are
/// refused.
#[test]
fn a_part_of_no_whole_heads_is_refused() {
    let buffers = BlockBuffers {
        input: 0,
        hidden: 0,
        results: 0,
    };
    let home = |heads: Range<usize>| {
        let mut inputs: [Vec<ProductMatrix>; 5] = Default::default();
        for ((runs, (_, _, columns)), (bands, width)) in
            inputs.iter_mut().zip(RECURRENT_MATRICES).zip(HEAD_BANDS)
        {
            let own = head_runs(bands, width, &heads).into_iter();
            runs.extend(own.map(|run| matrix(0, run.len().max(4), columns, 1 + run.start)));
        }
        RecurrentHome {
            heads,
            ordinal: 0,
            inputs,
            planes: 0,
            history: 0,
            state: 0,
            conv: 0,
            gain: 0,
        }
    };
    let taken = |home: &RecurrentHome, rows: usize| {
        recurrent_stages(rows, buffers, home, &mut Sheet::at(0), None).is_ok()
    };
    assert!(taken(&home(0..24), 1) && taken(&home(0..12), 256) && taken(&home(20..24), 7));
    assert!(!taken(&home(0..12), 0) && !taken(&home(0..12), 257));
    assert!(!taken(&home(0..0), 1) && !taken(&home(24..28), 1));
    // the heads of the second of four cards, and of the first
    for heads in [6..12, 0..6] {
        let mut broken = home(0..12);
        broken.heads = heads;
        assert!(!taken(&broken, 1));
    }
    let mut short = home(12..24);
    short.inputs[1].pop();
    assert!(!taken(&short, 1));
    let output = matrix(0, STREAM_WORDS, DELTA_WORDS, 1);
    let ends = |heads: Range<usize>| {
        recurrent_output(1, buffers, &home(heads), output, &mut Sheet::at(0), None).is_ok()
    };
    assert!(ends(0..12) && !ends(12..24));
    let stages = recurrent_stages(1, buffers, &home(0..12), &mut Sheet::at(0), None).unwrap();
    assert!(stages.mixed[0].len() == 5 && kept(stages.mixed[..1].to_vec()).is_err());
    assert!(
        kept(stages.mixed).is_ok() && kept(stages.stepped).is_ok() && kept(Vec::new()).is_err()
    );
}

/// Words between a shared matrix and its copy on the next card. A made-up matrix follows from its address, and
/// addresses this far apart make the same one.
const COPY_APART: usize = 13 * 12_288;

pub(super) fn shared_pair(rank: usize) -> ProductPair {
    let key = 5 + rank * COPY_APART;
    ProductPair {
        up: wide(matrix(rank, PAIR_WORDS, STREAM_WORDS, key)),
        down: wide(matrix(rank, STREAM_WORDS, PAIR_WORDS, key + 1)),
    }
}

pub(super) fn expert_pair(rank: usize, expert: usize) -> ProductPair {
    ProductPair {
        up: matrix(rank, PAIR_WORDS, LATENT_WORDS, 1000 + expert),
        down: matrix(rank, LATENT_WORDS, PAIR_WORDS, 9000 + expert),
    }
}

/// 512 experts in equal runs over the cards.
fn spread(ranks: usize) -> Vec<ProductPair> {
    (0..NEMOCHONK_EXPERTS)
        .map(|expert| expert_pair(expert * ranks / NEMOCHONK_EXPERTS, expert))
        .collect()
}

/// The same experts in MXFP4, whose tiles take sixteen rows.
fn wide_spread(ranks: usize) -> Vec<ProductPair> {
    let storage = TileStorage::of(39).unwrap();
    let wide = |matrix: ProductMatrix| ProductMatrix { storage, ..matrix };
    let pairs = spread(ranks).into_iter();
    pairs
        .map(|pair| ProductPair {
            up: wide(pair.up),
            down: wide(pair.down),
        })
        .collect()
}

/// Every pick runs its own expert over its own latent on the expert's card, and every shared row runs once. `among`
/// experts share all picks, so few of them make full tiles. With `single` the pairs read BF16 rows.
fn routed_blocks(
    cases: &[(usize, usize)],
    among: usize,
    spread: fn(usize) -> Vec<ProductPair>,
    single: bool,
) {
    let mut noise = Noise(99);
    let mut bias = noise.row(NEMOCHONK_EXPERTS, 0.1);
    let apart = NEMOCHONK_EXPERTS / among;
    // A probability is below one, so this much lifts an expert above all others.
    bias.iter_mut().step_by(apart).for_each(|v| *v += 2.);
    for &(rows, ranks) in cases {
        let scores = noise.row(rows * NEMOCHONK_EXPERTS, 4.);
        let (_, order) = route_rows(&scores, &bias, TILE_TOKENS).unwrap();
        let chosen = scores.chunks(NEMOCHONK_EXPERTS);
        let chosen = chosen.flat_map(|scores| expert_route(scores, &bias).unwrap().0);
        let chosen = chosen.collect::<Vec<_>>();
        routed_block(&mut noise, (rows, ranks), (&order, &chosen), spread, single);
    }
}

/// The turns of a block's picks in BF16, with every card's table and fault words in place.
fn turns_of(
    m: &mut Memory,
    sides: &[Side],
    picks: &[Picks],
) -> Vec<(usize, single::ProductTurns, usize)> {
    let mut all = Vec::new();
    for (rank, (side, picks)) in sides.iter().zip(picks).enumerate() {
        let (mut sheet, faults) = (Sheet::at(side.table), side.faults(m));
        if picks.used > 0 {
            let turns = single::routed_turns(picks, side.buffers, &mut sheet, faults).unwrap();
            m.host_bits(side.table, sheet.words().iter().copied());
            all.push((rank, turns, picks.used));
        }
    }
    all
}

/// One block whose slots, ten a row, have the experts `chosen`.
fn routed_block(
    noise: &mut Noise,
    (rows, ranks): (usize, usize),
    (order, chosen): (&RoutedOrder, &[usize]),
    spread: fn(usize) -> Vec<ProductPair>,
    single: bool,
) {
    let latents = noise.row(rows * LATENT_WORDS, 2.);
    let y = noise.row(rows * STREAM_WORDS, 2.);
    let experts = spread(ranks);
    let shared = (0..ranks).map(shared_pair);
    let shared = shared.map(|pair| match single {
        true => ProductPair {
            up: in_half(pair.up),
            down: in_half(pair.down),
        },
        false => pair,
    });
    let shared = shared.collect::<Vec<_>>();
    let level = if single {
        single::level_shares
    } else {
        level_shares
    };
    let pair_of = if single { made_pair_in_half } else { made_pair };
    let shares = level(rows, order, &shared, &experts).unwrap();
    let mut m = Memory::default();
    let sides = (0..ranks).map(|_| side(&mut m)).collect::<Vec<_>>();
    for (side, share) in sides.iter().zip(&shares) {
        let own = share.rows.start * STREAM_WORDS..share.rows.end * STREAM_WORDS;
        m.host(side.rows(0), &latents);
        m.host(side.rows(latents.len()), &y[own]);
    }
    let buffers = sides.iter().map(|side| side.buffers).collect::<Vec<_>>();
    let picks = routed_picks(rows, order, &shares, &experts, &buffers).unwrap();
    let left = if single {
        let turns = turns_of(&mut m, &sides, &picks);
        assert!(in_turns(&mut m, &sides, turns).1.is_empty());
        let all = sides.iter().zip(&picks);
        all.map(|(side, picks)| m.load(side.host, picks.used))
            .collect()
    } else {
        let all = sides.iter().zip(&picks);
        let left = all.map(|(side, picks)| {
            if picks.used == 0 {
                return Vec::new();
            }
            let mut sheet = Sheet::at(side.table);
            let stages = picks.stages(&mut sheet).unwrap();
            side.launch(&mut m, Some(&sheet), stages, picks.used)
        });
        left.collect::<Vec<_>>()
    };
    let raw = left.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let found = Landed::find(&picks, &raw, rows, order).unwrap();
    for row in 0..rows {
        for (gate, &expert) in chosen[row * GATES..][..GATES].iter().enumerate() {
            let latent = &latents[row * LATENT_WORDS..][..LATENT_WORDS];
            let want = pair_of(&experts[expert], latent);
            assert!(
                same(found.picks[row * GATES + gate], &want),
                "row {row} gate {gate} of {rows} on {ranks}"
            );
        }
        let want = pair_of(&shared[0], &y[row * STREAM_WORDS..][..STREAM_WORDS]);
        assert!(
            same(found.shared[row], &want),
            "shared row {row} of {rows} on {ranks}"
        );
    }
}

#[test]
fn routed_blocks_run_every_pick_once() {
    routed_blocks(&[(1, 1), (5, 2), (19, 3)], NEMOCHONK_EXPERTS, spread, false);
}

/// The same with tiles of sixteen rows: full ones, ones with a rest of either width, and single picks.
#[test]
fn routed_blocks_run_every_pick_once_in_wide_tiles() {
    routed_blocks(&[(1, 1), (19, 3)], NEMOCHONK_EXPERTS, wide_spread, false);
    routed_blocks(&[(16, 1), (29, 2), (41, 3)], 16, wide_spread, false);
}

/// The same over BF16 rows, whose experts start tiles of their own between the two products and leave their answers packed.
#[test]
fn routed_blocks_in_bf16_run_every_pick_once() {
    routed_blocks(&[(1, 1), (19, 3)], NEMOCHONK_EXPERTS, wide_spread, true);
    routed_blocks(&[(16, 1), (29, 2), (70, 2)], 16, wide_spread, true);
}

#[test]
#[ignore = "256 rows through the packet interpreter: run it in release"]
fn full_routed_blocks_run_every_pick_once() {
    let cases = [(256, 1), (256, 2), (200, 2), (77, 3)];
    routed_blocks(&cases, NEMOCHONK_EXPERTS, spread, false);
    for single in [false, true] {
        routed_blocks(&cases, NEMOCHONK_EXPERTS, wide_spread, single);
        routed_blocks(&cases, 16, wide_spread, single);
    }
    // The experts' rows of the first card go in two parts here.
    let order = worst();
    let mut chosen = vec![0; BLOCK_ROWS * GATES];
    for (expert, span) in order.offsets.windows(2).enumerate() {
        for &slot in &order.order[span[0] as usize..span[1] as usize] {
            chosen[slot as usize] = expert;
        }
    }
    let of = (&order, chosen.as_slice());
    for ranks in [1, 2] {
        routed_block(&mut Noise(5), (BLOCK_ROWS, ranks), of, wide_spread, true);
    }
}

/// Rows of a block led by the host, on two cards: which positions each attends to, and what each card leaves of it. A row
/// alone leaves its runs apart.
#[test]
fn a_led_attention_follows_the_definition() {
    let mut noise = Noise(0x1ed);
    // the first position of the block, its rows, and whether the index is asked
    let cases = [
        (0_usize, 3, false),
        (300, 1, false),
        (2047, 2, true),
        (2100, 1, true),
    ];
    for (first, rows, chosen) in cases {
        let mut m = Memory::default();
        let sides = [(); 2].map(|()| side(&mut m));
        let seen = first + rows;
        // the sixth sparse layer of a seat with another one's block in front
        let seat = [0, 1].map(|rank| {
            let codes = |bytes| sparse_tests::codes(&mut noise, bytes);
            Kept::of(&mut m, (rank, 2), (seen, 1), codes)
        });
        for (side, seat) in sides.iter().zip(&seat) {
            m.host_bits(side.buffers.entry(), seat.entry(0, 0));
        }
        let codes = seat.each_ref().map(|seat| seat.codes(&mut m, 5));
        let own = seat[1].sought(&mut m, 5);
        let index = seat[1].pool + seat[1].shape.index(5) as u64;
        let queries = noise.row(rows * QUERY_WORDS, 1.);
        // without the index a row sees the positions up to its own
        let mut lists = (0..rows)
            .map(|row| sparse_tests::choice(&vec![0.; first + row + 1]))
            .collect::<Vec<_>>();
        if chosen {
            let led = LedPlanes(sides[1].buffers);
            let [visible, weights, sought] =
                LedPlanes::asked(0).map(|word| past(led.0.hidden, word));
            let asked = noise.row(rows * INDEX_WORDS, 1.);
            let shares = noise.row(rows * NANO_INDEX_HEADS, 1.);
            m.host_bits(visible, (0..rows).map(|row| (first + row + 1) as u32));
            m.host(weights, &shares);
            for (row, asked) in asked.chunks(INDEX_WORDS).enumerate() {
                m.host(
                    past(sought, row * INDEX_WORDS),
                    &sparse_tests::turned(asked, NANO_INDEX_HEADS),
                );
            }
            let fault = past(sides[1].host, FAULT);
            m.host_bits(fault, [0]);
            let (stages, used) = led.choice(index, 0..rows, seen, fault).unwrap();
            // a copy leaves the rest of a list unwritten, and the engine's buffers start zeroed
            m.host(led.0.results, &vec![0.; used]);
            let left = sides[1].launch(&mut m, None, stages, used);
            assert_eq!(m.load(fault, 1)[0].to_bits(), 0);
            for (row, lists) in lists.iter_mut().enumerate() {
                let scores = (0..first + row + 1).map(|at| {
                    let key = &own[at * NANO_INDEX_COLUMNS..][..NANO_INDEX_COLUMNS];
                    let asked = &asked[row * INDEX_WORDS..][..INDEX_WORDS];
                    sparse_tests::score(
                        asked,
                        &shares[row * NANO_INDEX_HEADS..][..NANO_INDEX_HEADS],
                        key,
                    )
                });
                *lists = sparse_tests::choice(&scores.collect::<Vec<_>>());
                let near = &left[listed_at(rows) + row * NANO_CHOSEN_POSITIONS..][..lists[0].len()];
                assert_eq!(left[row].to_bits() as usize, near.len());
                let named = seat[0].slots(lists[0].iter().copied());
                assert!(near.iter().map(|at| at.to_bits()).eq(named.iter().copied()));
                let [list, count] =
                    LedPlanes::lists(row).map(|word| past(sides[0].buffers.hidden, word));
                m.host_bits(list, named);
                m.host_bits(count, [lists[0].len() as u32]);
            }
        }
        for (card, side) in sides.iter().enumerate() {
            let led = LedPlanes(side.buffers);
            if !chosen {
                let count = slice_positions(seen, card, 2) as u32;
                m.host_bits(led.0.input, seat[card].slots(0..count));
                let [_, counts] = LedPlanes::lists(0);
                let own = lists.iter().map(|lists| lists[card].len() as u32);
                m.host_bits(past(led.0.hidden, counts), own);
            }
            for (row, query) in queries.chunks(QUERY_WORDS).enumerate() {
                m.host(
                    side.rows(row * QUERY_WORDS),
                    &sparse_tests::turned(query, HEADS),
                );
            }
            let longest = lists
                .iter()
                .map(|lists| lists[card].len())
                .max()
                .unwrap()
                .max(1);
            let (stages, used) = led
                .attention(seat[card].home(5), rows, longest, chosen)
                .unwrap();
            let left = side.launch(&mut m, None, stages, used);
            let (marks, sums) = left.split_at(rows * 2 * HEADS);
            for (row, query) in queries.chunks(QUERY_WORDS).enumerate() {
                let list = &lists[row][card];
                let [keys, values] = &codes[card];
                let want = sparse_tests::attended(query, keys, values, list);
                let sum = &sums[row * QUERY_WORDS..][..QUERY_WORDS];
                let marks = &marks[row * 2 * HEADS..][..2 * HEADS];
                assert!(
                    same(sum, &want.0),
                    "row {row} behind {first} on card {card}"
                );
                let bits = |row: &[f32]| row.iter().map(|word| word.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(marks),
                    bits(&want.1),
                    "row {row} behind {first} on card {card}"
                );
            }
        }
    }
    let led = LedPlanes(BlockBuffers {
        input: 0,
        hidden: 0,
        results: 0,
    });
    let home = SparseHome { keys: 0, values: 0 };
    assert!(
        led.attention(home, BLOCK_ROWS, NANO_CHOSEN_POSITIONS, true)
            .is_ok()
    );
    assert!(
        led.attention(home, BLOCK_ROWS + 1, NANO_CHOSEN_POSITIONS, true)
            .is_err()
    );
    assert!(
        led.attention(home, 1, NANO_CHOSEN_POSITIONS + 1, true)
            .is_err()
            && led.attention(home, 0, 1, true).is_err()
    );
    assert!(
        led.choice(0, 0..BLOCK_ROWS + 1, 4096, 0).is_err() && led.choice(0, 0..0, 4096, 0).is_err()
    );
    let most = LedPlanes::chosen_at_once(1 << 20);
    assert!(
        led.choice(0, 0..most, 1 << 20, 0).is_ok()
            && led.choice(0, 0..most + 1, 1 << 20, 0).is_err()
    );
}

/// Dense pairs and plain products answer each row as the row alone, whatever the block.
#[test]
fn dense_pairs_and_products_follow_the_definition() {
    let mut noise = Noise(21);
    let pair = ProductPair {
        up: wide(matrix(0, 12_288, STREAM_WORDS, 77)),
        down: wide(matrix(0, STREAM_WORDS, 12_288, 78)),
    };
    let matrices = [
        matrix(0, NEMOCHONK_EXPERTS, STREAM_WORDS, 80),
        wide(matrix(0, LATENT_WORDS, STREAM_WORDS, 81)),
    ];
    let mut m = Memory::default();
    let side = side(&mut m);
    for rows in [1, 8, 13, 21] {
        let x = noise.row(rows * STREAM_WORDS, 2.);
        m.host(side.rows(0), &x);
        let mut sheet = Sheet::at(side.table);
        let stages = pair_stages(rows, side.buffers, &pair, &mut sheet).unwrap();
        let dense = side.launch(&mut m, Some(&sheet), stages, rows * STREAM_WORDS);
        let mut sheet = Sheet::at(side.table);
        let (stage, used) = product_stage(rows, side.buffers, &matrices, &mut sheet, None).unwrap();
        assert_eq!(used, rows * (NEMOCHONK_EXPERTS + LATENT_WORDS));
        let plain = side.launch(&mut m, Some(&sheet), vec![stage], used);
        let (scores, latents) = plain.split_at(rows * NEMOCHONK_EXPERTS);
        for (row, x) in x.as_chunks::<STREAM_WORDS>().0.iter().enumerate() {
            let of = |all: &[f32], width: usize| all[row * width..][..width].to_vec();
            assert!(same(&of(&dense, STREAM_WORDS), &made_pair(&pair, x)));
            assert!(same(
                &of(scores, NEMOCHONK_EXPERTS),
                &made(&matrices[0], x, false)
            ));
            assert!(same(
                &of(latents, LATENT_WORDS),
                &made(&matrices[1], x, false)
            ));
        }
    }
}

/// What a packet of tiles names: equal weights share tiles, and results keep their places.
#[test]
fn tiles_name_every_row_once() {
    let one = |weights: usize| ProductMatrix {
        rank: 0,
        rows: 768,
        columns: 4096,
        weights: 4096 * weights as u64,
        map: 0,
        storage: TileStorage::of(30).unwrap(),
        skipped: 0,
    };
    let picks = [
        (3, 5),
        (3, 1),
        (3, 5),
        (4, 0),
        (9, 2),
        (9, 3),
        (9, 4),
        (9, 6),
        (9, 7),
        (9, 8),
        (9, 9),
        (9, 10),
        (9, 11),
    ];
    let list = picks
        .iter()
        .enumerate()
        .map(|(i, &(weights, x))| Product {
            matrix: one(weights),
            input: (1 << 20) | (x << 12),
            output: (2 << 20) + 3072 * i as u64,
        })
        .collect::<Vec<_>>();
    let mut sheet = Sheet::at(1 << 30);
    assert!(products(&mut sheet, &[], true).unwrap().is_none());
    products(&mut sheet, &list[..1], false).unwrap().unwrap();
    let packet = products(&mut sheet, &list, true).unwrap().unwrap();
    assert_eq!(
        (packet.program, packet.workgroups),
        (Program::NanoProductTiles, 3 * 24)
    );
    let third = (1u64 << 32).div_ceil(3) << 32;
    assert_eq!(
        packet.arguments,
        [
            (0, 3 << 12),
            (8, 1 << 20),
            (16, 2 << 20),
            (24, 16 | (30 << 32) | (1 << 63)),
            (32, 768),
            (40, (1 << 30) + 64),
            (48, 3 | third),
            (56, 3072),
        ]
    );
    let records = sheet.words()[TILE_RECORD..]
        .as_chunks::<TILE_RECORD>()
        .0
        .iter()
        .map(|r| {
            let inputs = wide_inputs(&r.map(u64::from));
            let inputs = inputs.iter().map(|x| x >> 12).collect::<Vec<_>>();
            (r[0] >> 12, r[1] / 3072, r[2], inputs)
        })
        .collect::<Vec<_>>();
    let expected = [
        (0, 0, 3, [&[5, 1][..], &[5; 14]].concat()),
        (1, 3, 1, vec![0; 16]),
        (6, 4, 9, [&[2, 3, 4, 6, 7, 8, 9, 10][..], &[11; 8]].concat()),
    ];
    assert_eq!(records, expected);
}

/// A record names sixteen inputs in 1,024 bytes, and one no record can name is refused. A group of the F32 and BF16
/// program takes 32 matrix rows, or the last ones.
#[test]
fn a_tile_takes_sixteen_rows() {
    let list = |code: u32, inputs: &[u64]| {
        let one = |(i, input): (usize, &u64)| Product {
            matrix: ProductMatrix {
                map: 0,
                storage: TileStorage::of(code).unwrap(),
                ..matrix(0, 8, 768, 5)
            },
            input: (1 << 20) + *input,
            output: (2 << 20) + 32 * i as u64,
        };
        inputs.iter().enumerate().map(one).collect::<Vec<_>>()
    };
    let rows = (0..21).map(|i| i * 3072).collect::<Vec<_>>();
    for (code, program) in [
        (39, Program::NanoExpertTiles),
        (21, Program::NanoExpertTiles),
        (18, Program::NanoExpertTiles),
        (14, Program::NanoWideTiles),
        (8, Program::NanoWideTiles),
        (0, Program::NanoProductTiles),
        (30, Program::NanoProductTiles),
    ] {
        let turn = u64::from(code) << 32;
        let mut sheet = Sheet::at(1 << 30);
        let packet = products(&mut sheet, &list(code, &rows), true);
        let packet = packet.unwrap().unwrap();
        assert_eq!(packet.program, program);
        let grouped = program == Program::NanoProductTiles;
        assert_eq!(packet.workgroups, if grouped { 2 } else { 2 * 2 });
        assert_eq!(packet.arguments[3], (24, 3 | turn | (1 << 63)));
        assert_eq!(packet.arguments[4], (32, if grouped { 8 } else { 0 }));
        let records = sheet.words().as_chunks::<TILE_RECORD>().0;
        let records = records.iter().map(|r| r.map(u64::from));
        let records = records
            .map(|r| (r[1], r[2], wide_inputs(&r)))
            .collect::<Vec<_>>();
        let rest = (16..32).map(|i| rows[i.min(20)]).collect::<Vec<_>>();
        assert_eq!(records, [(0, 16, rows[..16].to_vec()), (16 * 32, 5, rest)]);
    }
    let taken =
        |code: u32, inputs: &[u64]| products(&mut Sheet::at(0), &list(code, inputs), false).is_ok();
    for (inputs, wide) in [
        ([0, 1024 * 0xffff], true),
        ([0, 1024 * 0x1_0000], false),
        ([0, 512], false),
    ] {
        assert!([30, 39].iter().all(|&code| taken(code, &inputs) == wide));
    }
}

/// The cost of a matrix steps where its tiles do, and a wide tile costs less than two of the others.
#[test]
fn a_cost_follows_its_tiles() {
    for code in [0, 30, 39, 21, 18, 14, 8] {
        let storage = TileStorage::of(code).unwrap();
        let of = ProductMatrix {
            storage,
            ..matrix(0, 768, 4096, 1)
        };
        let costs = [0, 1, 8, 9, 16, 17, 24, 25, 32].map(|picks| of.cost(picks));
        let [none, one, eight, nine, wide, more, mixed, last, double] = costs;
        assert_eq!((none, one, nine), (0, eight, wide));
        assert_eq!(
            (more, mixed, last, double),
            (wide + one, wide + one, 2 * wide, 2 * wide)
        );
        assert!(one < wide && wide < 2 * one);
    }
}

/// Runs of one matrix share a packet, and their answers lie side by side in a row. Uneven rows are refused.
#[test]
fn runs_of_a_matrix_share_a_packet() {
    let packet = |places: [usize; 5]| {
        let list = [1, 1, 1, 9, 9].into_iter().zip(places);
        let list = list
            .map(|(key, place)| Product {
                matrix: matrix(0, 8, 256, key),
                input: 0,
                output: past(1 << 20, place),
            })
            .collect::<Vec<_>>();
        let mut sheet = Sheet::at(0);
        let packet = products(&mut sheet, &list, false).ok()??;
        let records = sheet.words().as_chunks::<TILE_RECORD>().0;
        let tiles = records.iter().map(|r| (r[1] / 4, r[2])).collect::<Vec<_>>();
        Some((packet.arguments[2], packet.arguments[7], tiles))
    };
    let side_by_side = Some(((16, 1 << 20), (56, 256), vec![(0, 3), (8, 2)]));
    assert_eq!(packet([0, 64, 128, 8, 72]), side_by_side);
    assert!(packet([0, 64, 130, 8, 72]).is_none() && packet([0, 64, 128, 8, 80]).is_none());
    assert!(packet([8, 72, 136, 0, 64]).is_none());
}

/// The program divides by a multiplication. Every launch `products` accepts lies where that is exact.
#[test]
fn a_launch_past_the_exact_division_is_refused() {
    let wide = ProductMatrix {
        storage: TileStorage::of(8).unwrap(),
        ..matrix(0, 12_288, 256, 1)
    };
    let many = |count: usize| {
        (0..count)
            .map(|i| Product {
                matrix: ProductMatrix {
                    weights: wide.weights + 4 * i as u64,
                    ..wide
                },
                input: 0,
                output: 4 * 12_288 * i as u64,
            })
            .collect::<Vec<_>>()
    };
    let taken = |count: usize| products(&mut Sheet::at(0), &many(count), false).is_ok();
    // 1,182 tiles of 3,072 workgroups are the last whose product with the tiles fits 32 bits.
    assert!(taken(1182) && !taken(1183));
    let small = ProductMatrix { rows: 4, ..wide };
    let list = many(TILE_LIMIT + 1)
        .into_iter()
        .map(|p| Product {
            matrix: ProductMatrix {
                rows: 4,
                ..p.matrix
            },
            ..p
        })
        .collect::<Vec<_>>();
    assert!(products(&mut Sheet::at(0), &list, false).is_err());
    assert!(products(&mut Sheet::at(0), &list[1..], false).is_ok());
    assert_eq!(small.cost(8) * 3072, wide.cost(8));
    for tiles in 1..=TILE_LIMIT {
        let magic = tile_magic(tiles) as usize;
        for quad in (0..3072).take_while(|quad| tiles * tiles * (quad + 1) <= u32::MAX as usize) {
            assert_eq!(divided(quad * tiles, tiles, magic), quad);
            assert_eq!(divided(quad * tiles + tiles - 1, tiles, magic), quad);
        }
    }
}

/// Every way to give `tiles` tiles to `ranks` cards.
fn deals(tiles: usize, ranks: usize) -> Vec<Vec<usize>> {
    if ranks == 1 {
        return vec![vec![tiles]];
    }
    (0..=tiles)
        .flat_map(|own| {
            deals(tiles - own, ranks - 1)
                .into_iter()
                .map(move |mut rest| {
                    rest.push(own);
                    rest
                })
        })
        .collect()
}

/// No other cut of whole tiles lets the fullest card finish earlier, and no cut adds a tile.
#[test]
fn the_shared_rows_are_levelled() {
    let mut noise = Noise(0x1e7e1);
    for round in 0..600 {
        let ranks = round % 3 + 1;
        let bound = if ranks == 3 { 64 } else { BLOCK_ROWS };
        let rows = noise.next() as usize % bound + 1;
        let tile = noise.next() % 500 + 1;
        let loads = (0..ranks).map(|_| noise.next() % 4000).collect::<Vec<_>>();
        let most = if round % 2 == 0 {
            TILE_TOKENS
        } else {
            2 * TILE_TOKENS
        };
        let cut = level(rows, &loads, tile, most);
        assert_eq!((cut.len(), cut[0].start), (ranks, 0));
        assert!(cut.windows(2).all(|two| two[0].end == two[1].start));
        assert_eq!(cut[ranks - 1].end, rows);
        let own = cut
            .iter()
            .map(|rows| rows.len().div_ceil(most))
            .collect::<Vec<_>>();
        assert_eq!(own.iter().sum::<usize>(), rows.div_ceil(most));
        let peak = |own: &[usize]| {
            let ends = own.iter().zip(&loads);
            ends.map(|(&tiles, load)| load + tiles as u64 * tile).max()
        };
        let best = deals(rows.div_ceil(most), ranks)
            .iter()
            .map(|own| peak(own))
            .min();
        assert_eq!(Some(peak(&own)), best, "{rows} rows on {loads:?} by {tile}");
    }
    for most in [8, 16] {
        assert_eq!(level(256, &[0, 1 << 40], 9, most), [0..256, 256..256]);
        assert_eq!(level(256, &[1 << 40, 0], 9, most), [0..0, 0..256]);
    }
}

/// The experts' tiles count where they run: a card that runs all of them leaves the shared rows to the other.
#[test]
fn the_shared_rows_avoid_the_experts_card() {
    let mut noise = Noise(0xb42d);
    let bias = noise.row(NEMOCHONK_EXPERTS, 0.1);
    let (_, order) =
        route_rows(&noise.row(64 * NEMOCHONK_EXPERTS, 4.), &bias, TILE_TOKENS).unwrap();
    let shared = [shared_pair(0), shared_pair(1)];
    for busy in 0..2 {
        let experts = (0..NEMOCHONK_EXPERTS)
            .map(|expert| expert_pair(busy, expert))
            .collect::<Vec<_>>();
        let shares = level_shares(64, &order, &shared, &experts).unwrap();
        assert_eq!(
            (shares[busy].rows.len(), shares[1 - busy].rows.len()),
            (0, 64)
        );
        assert!(shares.iter().map(|share| share.pair).eq(shared));
    }
}

/// 256 rows that scatter their picks as badly as they can, all on one card, fill the table and the results to
/// their last word and no further.
#[test]
fn the_worst_block_fills_its_buffers() {
    let experts = (0..NEMOCHONK_EXPERTS)
        .map(|expert| expert_pair(0, expert))
        .collect::<Vec<_>>();
    let narrow = ProductPair {
        up: matrix(0, PAIR_WORDS, STREAM_WORDS, 5),
        down: matrix(0, STREAM_WORDS, PAIR_WORDS, 6),
    };
    let share = Share {
        rows: 0..BLOCK_ROWS,
        pair: narrow,
    };
    let buffers = BlockBuffers {
        input: 0,
        hidden: 1 << 30,
        results: 1 << 40,
    };
    let picks = routed_picks(BLOCK_ROWS, &worst(), &[share], &experts, &[buffers]).unwrap();
    let mut sheet = Sheet::at(1 << 50);
    let stages = picks[0].stages(&mut sheet).unwrap();
    assert_eq!(sheet.words().len(), TILE_LIMIT * TILE_RECORD);
    assert_eq!(picks[0].used, RESULT_WORDS);
    assert!(landed(stages, 1 << 41, 1 << 40, picks[0].used).is_ok());
}

/// The same block in BF16, on one card and on a pair: the results are full, the records and the lists fit where the tiles'
/// records lie, and experts whose rows do not fit between their two products beside the others' go behind them.
#[test]
fn the_worst_block_in_bf16_fits_the_same_buffers() {
    let half = |rank: usize| ProductPair {
        up: in_half(matrix(rank, PAIR_WORDS, STREAM_WORDS, 5)),
        down: in_half(matrix(rank, STREAM_WORDS, PAIR_WORDS, 6)),
    };
    let buffers = BlockBuffers {
        input: 0,
        hidden: 1 << 30,
        results: 1 << 40,
    };
    for ranks in [1, 2] {
        let experts = wide_spread(ranks);
        let mut shares = vec![Share {
            rows: 0..BLOCK_ROWS,
            pair: half(0),
        }];
        shares.extend((1..ranks).map(|rank| Share {
            rows: BLOCK_ROWS..BLOCK_ROWS,
            pair: half(rank),
        }));
        let order = worst();
        let picks = routed_picks(BLOCK_ROWS, &order, &shares, &experts, &vec![buffers; ranks]);
        let mut count = Vec::new();
        for picks in picks.unwrap() {
            let mut sheet = Sheet::at(1 << 50);
            let turns = single::routed_turns(&picks, buffers, &mut sheet, 1 << 42).unwrap();
            assert!(sheet.words().len() <= TILE_LIMIT * TILE_RECORD);
            count.push(turns.len());
            for launch in single::launches(vec![(0, turns, picks.used)]) {
                for (_, stages, words) in launch {
                    let plan = landed(stages, 1 << 41, 1 << 40, words).unwrap();
                    single::checked(&plan, buffers.hidden).unwrap();
                }
            }
        }
        // Behind 256 shared rows is room for 5,120 slots: all experts need twice that, and those of the first card 6,144. Two waves
        // are an up, a down beside the next up, and a down.
        assert_eq!(count, [vec![3], vec![3, 2]][ranks - 1]);
    }
}

/// A value that is no number in a latent row, or in one of the shared pair, sets the word of its row of the block and no
/// other one, whichever card meets it. No down runs on any card then, and the next block over the same buffers reads nothing that
/// the noted one left.
#[test]
fn a_bf16_block_notes_the_row_of_the_block() {
    let mut noise = Noise(0xfa17);
    let bias = noise.row(NEMOCHONK_EXPERTS, 0.1);
    let (rows, ranks) = (140, 2);
    let scores = noise.row(rows * NEMOCHONK_EXPERTS, 4.);
    let (_, order) = route_rows(&scores, &bias, TILE_TOKENS).unwrap();
    let experts = wide_spread(ranks);
    let shared = [0, 1].map(|rank| ProductPair {
        up: in_half(shared_pair(rank).up),
        down: in_half(shared_pair(rank).down),
    });
    let shares = single::level_shares(rows, &order, &shared, &experts).unwrap();
    assert!(shares.iter().all(|share| !share.rows.is_empty()));
    for (row, latent) in [(3, true), (139, true), (3, false), (139, false)] {
        let mut latents = noise.row(rows * LATENT_WORDS, 2.);
        let mut y = noise.row(rows * STREAM_WORDS, 2.);
        if latent {
            latents[row * LATENT_WORDS + 7] = f32::INFINITY;
        } else {
            // the largest number, which rounds to an infinity
            y[row * STREAM_WORDS + 7] = -f32::MAX;
        }
        let mut m = Memory::default();
        let sides = [side(&mut m), side(&mut m)];
        let buffers = sides.map(|side| side.buffers);
        let picks = routed_picks(rows, &order, &shares, &experts, &buffers).unwrap();
        let give = |m: &mut Memory, latents: &[f32], y: &[f32]| {
            for (side, share) in sides.iter().zip(&shares) {
                let own = share.rows.start * STREAM_WORDS..share.rows.end * STREAM_WORDS;
                m.host(side.rows(0), latents);
                m.host(side.rows(latents.len()), &y[own]);
            }
        };
        give(&mut m, &latents, &y);
        let turns = turns_of(&mut m, &sides, &picks);
        let (ran, mut all) = in_turns(&mut m, &sides, turns);
        all.dedup();
        assert_eq!((ran, all), (1, vec![row]), "latent {latent}");
        for side in &sides {
            // The quad the host put there, and nothing behind it.
            assert!(m.untouched(past(side.buffers.results, 4), RESULT_WORDS - 4));
        }
        // No row of the next block is ill.
        latents[row * LATENT_WORDS + 7] = 1.;
        y[row * STREAM_WORDS + 7] = 1.;
        give(&mut m, &latents, &y);
        let turns = turns_of(&mut m, &sides, &picks);
        assert_eq!(in_turns(&mut m, &sides, turns), (2, Vec::new()));
        for (side, picks) in sides.iter().zip(&picks) {
            m.load(side.host, picks.used);
        }
    }
}

/// Products and pairs over BF16 rows answer each row as the row alone beside a router that stays exact, and a release
/// gets none with a matrix whose error is not bounded.
#[test]
fn dense_pairs_in_bf16_follow_the_definition() {
    let mut noise = Noise(0xd6);
    let pair = ProductPair {
        up: in_half(matrix(0, 12_288, STREAM_WORDS, 77)),
        down: in_half(matrix(0, STREAM_WORDS, 12_288, 78)),
    };
    let matrices = [
        in_half(matrix(0, NEMOCHONK_EXPERTS, STREAM_WORDS, 80)),
        in_half(matrix(0, LATENT_WORDS, STREAM_WORDS, 81)),
    ];
    let mut m = Memory::default();
    let side = side(&mut m);
    for rows in [1, 21, 129] {
        let x = noise.row(rows * STREAM_WORDS, 2.);
        m.host(side.rows(0), &x);
        let faults = side.faults(&mut m);
        let turns = single::pair_turns(rows, side.buffers, &pair, faults).unwrap();
        let sides = std::slice::from_ref(&side);
        let cards = vec![(0, turns, rows * STREAM_WORDS)];
        assert_eq!(in_turns(&mut m, sides, cards), (2, Vec::new()));
        let dense = m.load(side.host, rows * STREAM_WORDS);
        let mut sheet = Sheet::at(side.table);
        let noted = Some((1, side.faults(&mut m)));
        let (stage, used) =
            product_stage(rows, side.buffers, &matrices, &mut sheet, noted).unwrap();
        let plain = side.launch(&mut m, Some(&sheet), vec![stage], used);
        assert!(side.noted(&mut m).is_empty());
        let (scores, latents) = plain.split_at(rows * NEMOCHONK_EXPERTS);
        for (row, x) in x.as_chunks::<STREAM_WORDS>().0.iter().enumerate() {
            let of = |all: &[f32], width: usize| all[row * width..][..width].to_vec();
            let scores = of(scores, NEMOCHONK_EXPERTS);
            let latents = of(latents, LATENT_WORDS);
            assert!(same(
                &of(&dense, STREAM_WORDS),
                &made_pair_in_half(&pair, x)
            ));
            assert!(same(&scores, &made(&matrices[0], x, false)));
            assert!(same(&latents, &made_in_half(&matrices[1], x, false)));
        }
    }
    let good = in_half(matrix(0, 256, 256, 1));
    let lines = Lines {
        first: 1 << 20,
        stride: 256,
    };
    let taken = |matrix: ProductMatrix, rows: usize, faults: u64| {
        single::grouped_rows(matrix, rows, lines, lines, false, faults).is_ok()
    };
    let narrow = |columns: usize| ProductMatrix { columns, ..good };
    assert!(taken(good, 256, 64) && taken(narrow(128), 1, 64));
    assert!(!taken(narrow(0), 1, 64) && !taken(narrow(160), 1, 64));
    // The program runs over 64 columns, but no release with a matrix that narrow gets a BF16 prompt.
    assert!(taken(narrow(64), 1, 64) && !single::takes_grouped(30, 256, 64));
    assert!(single::takes_grouped(30, 256, 128) && !single::takes_grouped(30, 256, 160));
    assert!(!taken(ProductMatrix { rows: 64, ..good }, 1, 64));
    assert!(!taken(
        ProductMatrix {
            skipped: 64,
            ..good
        },
        1,
        64
    ));
    assert!(!taken(wide(good), 1, 64) && !taken(matrix(0, 256, 256, 1), 1, 64));
    assert!(!taken(good, 0, 64) && !taken(good, 1, 0) && !taken(good, 1, 2));
}

/// A fault in any turn ends the block there, whichever card noted it: also where only one card has another wave of experts.
#[test]
#[ignore = "256 rows through the packet interpreter: run it in release"]
fn no_turn_starts_behind_a_noted_row_of_either_card() {
    let (ranks, order) = (2, worst());
    let experts = wide_spread(ranks);
    let pair = |rank: usize| ProductPair {
        up: in_half(shared_pair(rank).up),
        down: in_half(shared_pair(rank).down),
    };
    let half = BLOCK_ROWS / 2;
    let shares = [0..half, half..BLOCK_ROWS].into_iter().enumerate();
    let shares = shares.map(|(rank, rows)| Share {
        rows,
        pair: pair(rank),
    });
    let shares = shares.collect::<Vec<_>>();
    let mut noise = Noise(0x2a);
    let rows = noise.row(BLOCK_ROWS * (LATENT_WORDS + STREAM_WORDS), 2.);
    for (rank, turn) in [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)] {
        let mut m = Memory::default();
        let sides = [side(&mut m), side(&mut m)];
        for side in &sides {
            m.host(side.rows(0), &rows);
            m.host(side.buffers.results, &[0.; 4]);
        }
        let buffers = sides.each_ref().map(|side| side.buffers);
        let picks = routed_picks(BLOCK_ROWS, &order, &shares, &experts, &buffers).unwrap();
        let turns = turns_of(&mut m, &sides, &picks);
        let count = [0, 1].map(|rank: usize| turns[rank].1.len());
        assert_eq!(count, [3, 2]);
        let mut ran = 0;
        for (at, launch) in single::launches(turns).into_iter().enumerate() {
            for (rank, stages, words) in launch {
                let side = &sides[rank];
                let plan = landed(stages, side.host, side.buffers.results, words).unwrap();
                m.run(&plan);
            }
            if at == turn {
                m.host_bits(past(sides[rank].host, FAULT + 200), [1]);
            }
            ran += 1;
            let noted = confirmed(&mut m, &sides);
            if !noted.is_empty() {
                assert_eq!(noted, [200]);
                break;
            }
        }
        assert_eq!(ran, turn + 1);
        // The last answers of each card come from its last turn.
        for (rank, (side, picks)) in sides.iter().zip(&picks).enumerate() {
            let last = past(side.buffers.results, picks.used - LATENT_WORDS);
            let untouched = m.untouched(last, LATENT_WORDS);
            assert_eq!(
                untouched,
                turn + 1 < count[rank],
                "card {rank}, turn {turn}"
            );
        }
    }
}

/// A launch that would use what one of its BF16 products wrote is refused before any card sees it.
#[test]
fn a_launch_that_does_not_wait_for_its_fault_words_is_refused() {
    let pair = ProductPair {
        up: in_half(matrix(0, 12_288, STREAM_WORDS, 77)),
        down: in_half(matrix(0, STREAM_WORDS, 12_288, 78)),
    };
    let buffers = BlockBuffers {
        input: 0,
        hidden: 1 << 30,
        results: 1 << 40,
    };
    let turns = single::pair_turns(9, buffers, &pair, 1 << 42).unwrap();
    let [up, down] = [0, 1].map(|turn: usize| turns[turn].concat());
    let of = |stages: Stages| {
        let plan = landed(stages, 1 << 41, 1 << 40, 4).unwrap();
        single::checked(&plan, buffers.hidden)
    };
    for stages in [
        vec![up.clone()],
        vec![down.clone()],
        vec![down.clone(), up.clone()],
    ] {
        assert!(of(stages).is_ok());
    }
    assert!(of(vec![up.clone(), down.clone()]).is_err());
    assert!(of(vec![[up.clone(), down].concat()]).is_err());
    // Another program behind it, which might read anything.
    let exact = ProductPair {
        up: wide(pair.up),
        down: wide(pair.down),
    };
    let mut sheet = Sheet::at(1 << 43);
    let other = pair_stages(9, buffers, &exact, &mut sheet).unwrap();
    assert!(of(other.clone()).is_ok());
    assert!(of([other.clone(), vec![up.clone()]].concat()).is_ok());
    assert!(of([vec![up], other].concat()).is_err());
}

/// 128 experts have 17 rows each and the other 384 have one: no order has more tiles of sixteen rows.
fn worst() -> RoutedOrder {
    let (mut shared, mut lone) = (0..17 * 128_u32, 128..NEMOCHONK_EXPERTS as u32);
    let ids = (0..BLOCK_ROWS)
        .flat_map(|row| {
            let own = 1 + usize::from(row < 128);
            let ids = lone.by_ref().take(own).collect::<Vec<_>>();
            let shared = shared.by_ref().take(GATES - own).map(|at| at % 128);
            let mut ids = shared.chain(ids).collect::<Vec<_>>();
            ids.sort_unstable();
            ids
        })
        .collect::<Vec<_>>();
    assert!(shared.next().is_none() && lone.next().is_none());
    routed_order(&ids, GATES, NEMOCHONK_EXPERTS, TILE_TOKENS).unwrap()
}

/// A plan that would read another matrix, or leave a row out, is refused before any packet exists.
#[test]
fn a_wrong_copy_and_a_lost_row_are_refused() {
    let mut noise = Noise(0x4e0);
    let bias = noise.row(NEMOCHONK_EXPERTS, 0.1);
    let (_, order) =
        route_rows(&noise.row(16 * NEMOCHONK_EXPERTS, 4.), &bias, TILE_TOKENS).unwrap();
    let buffers = [BlockBuffers {
        input: 0,
        hidden: 0,
        results: 0,
    }; 2];
    let experts = spread(2);
    let taken = |cuts: &[(Range<usize>, usize)]| {
        let shares = cuts
            .iter()
            .map(|(rows, rank)| Share {
                rows: rows.clone(),
                pair: shared_pair(*rank),
            })
            .collect::<Vec<_>>();
        routed_picks(16, &order, &shares, &experts, &buffers).is_ok()
    };
    assert!(
        taken(&[(0..16, 0)]) && taken(&[(0..8, 0), (8..16, 1)]) && taken(&[(0..0, 0), (0..16, 1)])
    );
    assert!(!taken(&[]) && !taken(&[(0..15, 0)]) && !taken(&[(0..8, 0), (9..16, 1)]));
    assert!(!taken(&[(0..9, 0), (8..16, 1)]) && !taken(&[(0..8, 1), (8..16, 0)]));
    assert!(!taken(&[(0..8, 0), (8..16, 1), (16..16, 2)]));
    assert!(routed_picks(16, &order, &[], &experts[1..], &buffers).is_err());
    assert!(level_shares(16, &order, &[], &experts).is_err());
    assert!(level_shares(16, &order, &[shared_pair(0)], &experts).is_err());
    // A tile reads four matrix rows and 256 columns at a time, and its table belongs to an indexed type.
    let good = matrix(0, 8, 256, 1);
    for bad in [
        ProductMatrix { rows: 6, ..good },
        ProductMatrix {
            columns: 128,
            ..good
        },
        ProductMatrix { map: 4, ..good },
        ProductMatrix {
            storage: TileStorage::of(14).unwrap(),
            ..good
        },
    ] {
        assert!(bad.checked().is_err(), "{bad:?}");
    }
    assert!(TileStorage::of(2).is_none());
    let (up, down) = (matrix(0, 8, 256, 1), matrix(0, 256, 512, 2));
    assert!(ProductPair { up, down }.checked().is_err());
    let down = matrix(1, 256, 256, 2);
    assert!(
        ProductPair {
            up: matrix(0, 256, 256, 1),
            down
        }
        .checked()
        .is_err()
    );
}

/// Stored rows of any whole number of words reach the host, each on a line of its own.
#[test]
fn stored_rows_are_fetched_whole() {
    let mut noise = Noise(0x1a4d);
    let mut m = Memory::default();
    let side = side(&mut m);
    // The last quad of a copy may read behind its row, so the arena is priced with one more.
    let arena = m.space("arena", 20_000 + QUAD_BYTES / 4);
    let stored = noise.row(20_000 + QUAD_BYTES / 4, 1.);
    m.host(arena, &stored);
    let ranges = [(0, 12), (17, 2520), (3000, 16), (19_999, 4), (4001, 8192)];
    let ranges = ranges.map(|(word, bytes)| (past(arena, word), bytes));
    let Fetch {
        stage,
        places,
        words,
    } = fetch(&ranges, side.buffers.results).unwrap();
    assert_eq!(places, [0, 64, 2624, 2688, 2752]);
    // A copy leaves the rest of its line unwritten, and the engine's buffers start zeroed.
    m.host(side.buffers.results, &vec![0.; words]);
    let got = side.launch(&mut m, None, vec![stage], words);
    for (&(from, bytes), place) in ranges.iter().zip(places) {
        let word = ((from - arena) / 4) as usize;
        assert!(same(
            &got[place / 4..][..bytes / 4],
            &stored[word..][..bytes / 4]
        ));
    }
    let results = side.buffers.results;
    assert!(fetch(&[(arena + 2, 16)], results).is_err() && fetch(&[(arena, 0)], results).is_err());
    assert!(fetch(&[], results).is_err());
    assert!(fetch(&[(arena, RESULT_WORDS * 4 + 4)], results).is_err());
    // What does not fit one launch is left for the next one.
    let half = (arena, RESULT_WORDS * 2);
    assert_eq!(fetch(&[half; 3], results).unwrap().places.len(), 2);
    for words in [0, 6, RESULT_WORDS + 4] {
        assert!(landed(Vec::new(), side.host, results, words).is_err());
    }
}

/// Each plane starts where the one before it ends, on a line of its own.
#[test]
fn the_planes_of_a_block_do_not_touch() {
    for heads in [0..24, 0..12, 12..24, 8..16, 20..24] {
        let all = HeadPlanes::of(&heads);
        let planes = [
            all.projected,
            all.beta,
            all.gate,
            all.convolved,
            all.rates,
            all.delta,
            all.normed,
        ];
        assert_eq!((all.ones, all.projected.first), (0, 256));
        assert!(planes.windows(2).all(|two| two[0].end() == two[1].first));
        assert!(
            planes
                .iter()
                .all(|p| p.first % 16 == 0 && p.stride % 16 == 0)
        );
        assert_eq!(all.normed.end(), all.words());
        assert!(all.beta.stride >= 3 * heads.len());
        assert_eq!(all.normed.stride > 0, heads.start == 0);
    }
    // All heads on one card: two mixed rows, the strengths' 128 words, 96 rates and three rows of 1,536.
    let row = 2 * MIXED_WORDS + 128 + 96 + 3 * DELTA_WORDS;
    assert_eq!(HeadPlanes::of(&(0..DECAYS)).words(), 256 + BLOCK_ROWS * row);
}

/// **A block's rows are convolved and stepped once each, in parts, and no part writes over convolved rows that are still
/// read**: the delta rule of a part reads what the convolution of the stage before wrote, beside the convolution of the next.
/// Of a run whose state is kept, the past rows and the matrices are copied behind the packets of its rows in front of that
/// point, and never beside a packet that writes them.
#[test]
fn a_recurrence_walks_its_rows_in_parts() {
    let long = 2 * PART_ROWS + 88;
    walks_in_parts([(1, None), (long, None), (PART_ROWS, None)]);
    for kept in [
        1,
        88,
        PART_ROWS - 1,
        PART_ROWS,
        PART_ROWS + 1,
        2 * PART_ROWS,
        long - 1,
        long,
    ] {
        walks_in_parts([(1, None), (long, Some(kept)), (PART_ROWS, None)]);
        walks_in_parts([
            (1, Some(1)),
            (long, Some(kept)),
            (PART_ROWS, Some(PART_ROWS / 2)),
        ]);
    }
}

fn walks_in_parts(asked: [(usize, Option<usize>); 3]) {
    let runs = asked.map(|(rows, _)| rows);
    let total = runs.iter().sum::<usize>();
    let heads = 0..12;
    let planes = HeadPlanes::stepped(&heads, total);
    let home = RecurrentHome {
        heads: heads.clone(),
        ordinal: 0,
        inputs: Default::default(),
        planes: 1 << 40,
        history: 1 << 20,
        state: 0,
        conv: 4096,
        gain: 8192,
    };
    let (mut end, mut run) = (0, 0);
    let seats = asked.map(|(rows, kept)| {
        end += rows;
        run += 1;
        SeatRows {
            rows: end - rows..end,
            entry: end as u64,
            kept: kept.map(|rows| KeptState { rows, run: run - 1 }),
        }
    });
    let to = Lines {
        first: past(home.planes, planes.normed.first),
        stride: planes.normed.stride,
    };
    let mut stages = vec![home.mixing(&seats, &planes).unwrap()];
    stages.extend(
        home.stepping(&seats, &planes, to, |_| Ok(Vec::new()))
            .unwrap(),
    );
    let word = |packet: &Dispatch, at: usize| {
        let found = packet.arguments.iter().find(|(own, _)| *own == at);
        found.expect("an argument").1
    };
    // of each packet: the seat, the convolved rows, and the row of the seat it starts at
    let walked = |packet: &Dispatch| {
        let (own, rows, source, plane) = match packet.program {
            Program::NanoRowsMix => (0x00, word(packet, 0x20) >> 32, 0x08, planes.projected),
            Program::NanoDelta => (0, word(packet, 32) >> 32, 24, planes.delta),
            _ => return None,
        };
        let row = |at: usize, plane: RowPlane| {
            let words = (word(packet, at) - past(home.planes, plane.first)) as usize / 4;
            assert!(words.is_multiple_of(plane.stride));
            words / plane.stride
        };
        let first = row(own, planes.convolved);
        Some((
            word(packet, 0x10),
            first..first + rows as usize,
            row(source, plane),
        ))
    };
    let mut convolved = vec![None; total];
    let (mut mixed, mut stepped) = (vec![0; total], vec![0; total]);
    let mut copied = 0;
    for stage in &stages {
        // Of each seat with a kept state: how many of its rows the past ones and the matrices have, and what this stage does.
        for seat in seats.iter().filter(|seat| seat.kept.is_some()) {
            let kept = seat.kept.unwrap();
            let done = |rows: &[usize]| rows[seat.rows.clone()].iter().sum::<usize>();
            let copies = stage
                .iter()
                .filter(|packet| packet.program == Program::CopyFlat);
            for packet in copies {
                let [to, from] = [0, 8].map(|at| RecordPoint::of(word(packet, at)).unwrap());
                if from.run != kept.run {
                    continue;
                }
                assert_eq!((to.run, to.kept, from.kept), (kept.run, true, false));
                assert_eq!(to.offset, from.offset);
                copied += 1;
                let (program, rows) = if from.offset == home.history {
                    (Program::NanoRowsMix, done(&mixed))
                } else {
                    (Program::NanoDelta, done(&stepped))
                };
                assert_eq!(rows, kept.rows, "the rows in the copy");
                let mut beside = stage.iter().filter(|packet| packet.program == program);
                assert!(beside.all(|packet| word(packet, 0x10) != seat.entry));
            }
        }
        let of = |program: Program| {
            stage
                .iter()
                .filter(move |packet| packet.program == program)
                .filter_map(walked)
        };
        for (seat, rows, first) in of(Program::NanoDelta) {
            for (at, row) in rows.zip(first..) {
                assert_eq!(
                    convolved[at],
                    Some((seat, row)),
                    "row {row} reads its own words"
                );
                stepped[row] += 1;
            }
        }
        let reads = of(Program::NanoDelta)
            .flat_map(|(_, rows, _)| rows)
            .collect::<Vec<_>>();
        for (seat, rows, first) in of(Program::NanoRowsMix) {
            for (at, row) in rows.zip(first..) {
                assert!(
                    !reads.contains(&at),
                    "row {row} is written over a row that is read"
                );
                convolved[at] = Some((seat, row));
                mixed[row] += 1;
            }
        }
    }
    assert!(mixed.iter().chain(&stepped).all(|times| *times == 1));
    let kept = asked.iter().filter(|(_, kept)| kept.is_some()).count();
    assert_eq!(copied, 2 * kept);
    // a kept state costs a part more at most, and the stage in which the matrices are copied
    assert!(stages.len() <= 2 + 3 + 1 + 2 * usize::from(kept > 0));
}

#[test]
fn a_readout_without_a_tile_program_reads_only_the_final_hidden_row() {
    let buffers = BlockBuffers {
        input: 4096,
        hidden: 8192,
        results: 12288,
    };
    let mut sheet = Sheet::at(16384);
    let head = ProductMatrix {
        rank: 0,
        rows: super::NANO.vocabulary,
        columns: super::STREAM_WORDS,
        weights: 65536,
        map: 0,
        storage: TileStorage::of(13).unwrap(),
        skipped: 0,
    };
    assert!(!head.storage.tiled());
    let (stage, used) = product_stage(1, buffers, &[head], &mut sheet, None).unwrap();
    assert_eq!(used, head.rows);
    assert_eq!(stage.len(), 1);
    assert!(sheet.bytes().is_empty());
    assert_eq!(stage[0].arguments[3], (24, (13u64 << 32) | 12));
    // Several rows have a packet each.
    let (stage, used) = product_stage(2, buffers, &[head], &mut sheet, None).unwrap();
    assert_eq!((stage.len(), used), (2, 2 * head.rows));
    assert!(sheet.bytes().is_empty());
}
