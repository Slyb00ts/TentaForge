// =============================================================================
// File: decode_tests.rs
// Description: Exact steps of a made-up NemoChonk target over checked memories, against the layers' definitions. No card is opened.
// Example: cargo test -p tenta-backend-amd --features amd --lib kernels::nemochonk::decode_tests
// =============================================================================

use super::block::ExpertBank;
use super::decode::{
    EXACT_ROWS, FAULT_LINE, QUEUES, StepBench, StepForm, StepHost, StepPlanes, StepProducts,
    WrittenStep, constants,
};
use super::host::{Decays, IndexNorm, QueryNorm, StoredRowDecoder};
use super::plan::{
    DECAYS, DELTA_WORDS, MIXED_WORDS, NANO_TAPS, ONES, Product, ProductMatrix, ProductPair,
    RECURRENT_MATRICES, STORAGES, TileStorage, copied_quads, listed_products, lone_product,
    lone_runs,
};
use super::plan_tests::{
    Kept, Memory, Noise, Recurrence, expert_pair, homes, made, made_pair, matrix, recurrent_words,
    run_of, same, shared_pair,
};
use super::price::{DENSE_PAIR, ROUTED_MATRICES, SPARSE_MATRICES, index_room, residual_vectors};
use super::round::SCRIPT_BYTES;
use super::script::{Room, Script};
use super::sparse::{INDEX_WORDS, NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS};
use super::sparse_tests::{self, COLUMNS};
use super::step::MOST_STEP_ROWS;
use super::tables::CardTables;
use super::target::{
    EmbeddingRows, ExpertLayer, Forward, RecurrentLayer, SparseLayer, TargetLayer, TokenMixer,
    Vectors,
};
use super::{LATENT_WORDS, NANO, PAIR_EXPERTS, STREAM_WORDS};
use crate::kernels::schedule::CHAIN_SOURCE_NONE;
use std::io;
use std::ops::Range;
use tenta_execution_artifact::{NEMOCHONK_EXPERTS, nemochonk_branches};
use tenta_schedule::nemochonk::{expert_route, read_streams, routed_output, write_streams};
use tenta_tensor_parallel::nemochonk::seat_state;
use tenta_tensor_parallel::partition::{block_slice, slice_compact_row, slice_positions};

/// The address of a lane table. No program of the checked memory reads one.
const MAP: u64 = 1 << 20;
/// Rows of the made-up embeddings.
const TOKENS: usize = 4;

/// Where the made-up signals start. No packet reads one.
const SIGNALS: u64 = 1 << 60;

/// How far a queue is in its script.
struct Walk<'a> {
    script: &'a Script,
    packet: usize,
    turns: std::vec::IntoIter<(usize, u64, u64)>,
    /// The signal the next packet waits for, or zero.
    waits: u64,
}

impl Walk<'_> {
    /// Runs the queue to its next turn, its packets in the memory where there is one. False where it is at its end, or waits for
    /// a signal that still stands.
    fn on(&mut self, memory: &mut Option<&mut Memory>, lowered: &mut Vec<u64>) -> bool {
        let plan = &self.script.plan;
        if self.packet == plan.len() || self.waits != 0 && !lowered.contains(&self.waits) {
            return false;
        }
        let turn = self.turns.next();
        let (after, posted, waits) = turn.unwrap_or((plan.len() - 1, 0, 0));
        if self.packet <= after {
            assert!(plan[self.packet].barrier, "a turn within a stage");
            if let Some(memory) = memory {
                memory.play(&plan[self.packet..=after]);
            }
            self.packet = after + 1;
        }
        if posted != 0 {
            assert!(!lowered.contains(&posted), "a signal lowered twice");
            lowered.push(posted);
        }
        self.waits = waits;
        true
    }
}

/// Runs the queues of a step to their ends, each card's behind the ones of the card before. The queue `ahead` runs whenever
/// it can, and another one moves only while all between the two wait. So of two packets that no signal orders either one is the
/// first for some choice of it.
fn walked(scripts: &[Script], ahead: usize, mut memory: Option<&mut Memory>) {
    let mut lowered = Vec::new();
    let walks = scripts.iter().map(|script| Walk {
        script,
        packet: 0,
        turns: script.step_turns().into_iter(),
        waits: script.gate.unwrap_or(0),
    });
    let mut walks = walks.collect::<Vec<_>>();
    let moved = |walks: &mut Vec<Walk<'_>>, memory: &mut Option<&mut Memory>, lowered: &mut _| {
        let queues = walks.len();
        (0..queues).any(|behind| walks[(ahead + behind) % queues].on(memory, lowered))
    };
    while moved(&mut walks, &mut memory, &mut lowered) {}
    for (queue, walk) in walks.iter().enumerate() {
        let plan = &walk.script.plan;
        assert_eq!(walk.packet, plan.len(), "queue {queue} waits for ever");
        assert!(plan.last().unwrap().barrier && walk.waits == 0);
    }
    let turns = scripts.iter().flat_map(|script| &script.turns);
    let gates = scripts.iter().filter_map(|script| script.gate);
    let awaited = turns.map(|turn| turn.2).chain(gates).collect::<Vec<_>>();
    lowered.retain(|signal| !awaited.contains(signal));
    assert!(lowered.is_empty(), "signals nobody waits for");
}

/// Cards over one checked memory.
struct Bench {
    memory: Memory,
    planes: Vec<StepPlanes>,
    /// What each card keeps of the seat.
    seat: Vec<Kept>,
    host: StepHost,
    /// Where the first card leaves the vocabulary row.
    row: u64,
    heads: Vec<Range<usize>>,
}

/// What lies where on the cards.
#[derive(Clone, Copy)]
struct Spread {
    cards: usize,
    /// The cards that step recurrent heads.
    stepping: usize,
    /// The card of each expert.
    owner: fn(usize) -> usize,
    /// Whether two cards share the readout.
    halves: bool,
    /// The GGUF type of the matrices. The readout is `Q5_K` where they are `Q6_K`, and the experts are MXFP4 where they are
    /// BF16.
    code: u32,
    /// Whether the steps may read codes.
    coded: bool,
    /// The seats whose rows an exact step may take at once.
    seats: usize,
    /// Whether the routed layers have their second branch.
    routed: bool,
}

impl Spread {
    fn products(self) -> StepProducts {
        match (self.coded, self.code) {
            (false, _) => StepProducts::exact(self.seats),
            (true, 30) => StepProducts::Mixed,
            (true, _) => StepProducts::Codes,
        }
    }
}

/// The room of a row's scores where its positions are chosen.
fn scored(chosen: bool) -> Option<usize> {
    chosen.then(|| index_room(NANO_CHOSEN_POSITIONS + 1))
}

/// One row whose products read FP32.
fn exact(chosen: bool) -> StepForm {
    StepForm {
        bank: 0,
        rows: 1,
        chosen: scored(chosen),
        coded: false,
        peaks: false,
        unsure: None,
    }
}

const ALONE: Spread = Spread {
    cards: 1,
    stepping: 1,
    owner: |_| 0,
    halves: false,
    code: 0,
    coded: false,
    seats: 1,
    routed: true,
};

/// What the definition of a layer keeps.
enum Known {
    Recurrent(Box<Recurring>),
    /// The codes of the keys and the values on each card, then those of the index.
    Sparse(Vec<[Vec<u8>; 2]>, Vec<u8>),
}

/// The whole matrices, the taps and the gain of a recurrent layer, and its seat.
struct Recurring {
    matrices: [ProductMatrix; 6],
    taps: Vec<f32>,
    gain: Vec<f32>,
    seat: Recurrence,
}

/// A made-up target over some of the layers, and its definition beside it.
struct World {
    bench: Bench,
    layers: Vec<TargetLayer>,
    vectors: Vec<Vectors>,
    embeddings: Vec<f32>,
    embedding: EmbeddingRows,
    readout: Vec<ProductMatrix>,
    tables: CardTables,
    known: Vec<Known>,
}

/// A matrix in another storage. Its made-up words stay the same.
fn stored_as(matrix: ProductMatrix, code: u32) -> ProductMatrix {
    let storage = TileStorage::of(code).unwrap();
    let map = if storage.indexed() { MAP } else { 0 };
    ProductMatrix {
        storage,
        map,
        ..matrix
    }
    .checked()
    .unwrap()
}

type Row = [f32; STREAM_WORDS];

fn slices(streams: &[Row; 3]) -> [&[f32]; 3] {
    streams.each_ref().map(|row| row.as_slice())
}

fn read(held: &Vectors, streams: &[Row; 3], mix: &str, gain: &str) -> Row {
    read_streams(slices(streams), &held[mix], &held[gain]).unwrap()
}

fn written(held: &Vectors, streams: &[Row; 3], keys: [&str; 2], update: &[f32]) -> [Row; 3] {
    let [mix, gain] = keys.map(|key| held[key].as_slice());
    write_streams(slices(streams), mix, gain, update).unwrap()
}

impl World {
    /// The layers `ids` of the target, spread over the cards. No head has a state yet, and every sparse position of the
    /// seat of `window` holds made-up codes.
    fn of(ids: &[usize], spread: Spread, window: usize) -> Self {
        let mut noise = Noise(0x142);
        let mut memory = Memory::default();
        let shares = seat_state(1, spread.stepping).unwrap().into_iter();
        let mut heads = shares.map(|share| share.heads).collect::<Vec<_>>();
        heads.resize(spread.cards, 0..0);
        let of = |id: &usize| nemochonk_branches(*id).unwrap();
        let recurrent = ids.iter().filter(|id| !of(id).0).count();
        let seat = heads.iter().enumerate().map(|(rank, heads)| {
            // Small numbers, so that no position has the whole weight of a row.
            let codes = |bytes: usize| {
                let codes = sparse_tests::codes(&mut noise, bytes).into_iter();
                codes.map(|code| code & 0xbf).collect::<Vec<_>>()
            };
            let record = recurrent.max(1) * recurrent_words(heads.len().max(1));
            Kept::of(&mut memory, (rank, spread.cards), (window, record), codes)
        });
        let seat = seat.collect::<Vec<_>>();
        let records = seat.iter().take(spread.stepping).map(|seat| seat.record);
        let records = records.collect::<Vec<_>>();
        let mut ordinals = 0..;
        let mut before = 0..;
        let mut key = 0;
        let mut whole = |rows: usize, columns: usize| {
            key += 7919;
            stored_as(matrix(0, rows, columns, key), spread.code)
        };
        let coded = |pair: ProductPair, code: u32| {
            let [up, down] = [pair.up, pair.down].map(|matrix| stored_as(matrix, code));
            ProductPair { up, down }.checked().unwrap()
        };
        let own = if spread.code == 30 { 39 } else { spread.code };
        let mut vectors = vec![Vectors::new(); NANO.layers + 1];
        let mut layers = Vec::new();
        let mut known = Vec::new();
        for (place, &id) in ids.iter().enumerate() {
            let (sparse, forward) = nemochonk_branches(id).unwrap();
            let forward = if spread.routed { forward } else { forward % 2 };
            for (key, words) in residual_vectors(forward) {
                vectors[place].insert(key.to_owned(), noise.row(words, 1.));
            }
            let attention = if sparse {
                let [query, keys, values, index, output, asked, weights] =
                    SPARSE_MATRICES.map(|(_, rows, columns)| whole(rows, columns));
                let ordinal = ordinals.next().unwrap();
                let stored = seat.iter().map(|seat| seat.codes(&mut memory, ordinal));
                let stored = stored.collect();
                let last = seat.last().unwrap();
                let own = last.sought(&mut memory, ordinal);
                known.push(Known::Sparse(stored, own));
                let asking =
                    QueryNorm::checked(noise.row(STREAM_WORDS, 1.), noise.row(STREAM_WORDS, 0.1));
                TokenMixer::Sparse(Box::new(SparseLayer {
                    ordinal,
                    inputs: [query, keys, values, index],
                    output,
                    norm: IndexNorm::checked(noise.row(128, 1.), noise.row(128, 0.1)).unwrap(),
                    homes: seat.iter().map(|seat| seat.home(ordinal)).collect(),
                    asking: asking.unwrap(),
                    asked,
                    weights,
                    index: last.pool + last.shape.index(ordinal) as u64,
                }))
            } else {
                let mut matrices =
                    RECURRENT_MATRICES.map(|(_, rows, columns)| whole(rows, columns));
                // The checked memory runs tiles over binary32, and split strengths are tiles.
                matrices[3] = stored_as(matrices[3], 0);
                let taps = noise.row(NANO_TAPS * MIXED_WORDS, 0.6);
                let gain = noise.row(DELTA_WORDS, 1.);
                let vectors = (&taps[..], &gain[..]);
                let homes = homes(
                    &mut memory,
                    &matrices,
                    vectors,
                    &records,
                    before.next().unwrap(),
                );
                let decay = noise.row(DECAYS, 0.5).into_iter().map(|v| -v.abs());
                let decays = Decays::checked(
                    noise.row(DECAYS * STREAM_WORDS, 0.01),
                    noise.row(DECAYS, 1.),
                    decay.collect(),
                );
                let outputs = (0..spread.cards).map(|rank| ProductMatrix {
                    rank,
                    ..matrices[5]
                });
                let outputs = outputs.collect();
                known.push(Known::Recurrent(Box::new(Recurring {
                    matrices,
                    taps,
                    gain,
                    seat: Recurrence::empty(),
                })));
                TokenMixer::Recurrent(Box::new(RecurrentLayer {
                    homes,
                    outputs,
                    decays: decays.unwrap(),
                }))
            };
            let forward = match forward {
                0 => Forward::None,
                1 => {
                    let [up, down] = DENSE_PAIR.map(|(_, rows, columns)| whole(rows, columns));
                    let pairs = (0..spread.cards).map(|rank| ProductPair {
                        up: ProductMatrix { rank, ..up },
                        down: ProductMatrix { rank, ..down },
                    });
                    Forward::Dense(pairs.collect())
                }
                _ => {
                    let [router, narrow, widen] =
                        ROUTED_MATRICES.map(|(_, rows, columns)| whole(rows, columns));
                    let experts = (0..NEMOCHONK_EXPERTS)
                        .map(|expert| coded(expert_pair((spread.owner)(expert), expert), own));
                    let experts = experts.collect::<Vec<_>>();
                    // An exact step reads no table of a bank, and only the halves of a pair are one.
                    let banks = (0..spread.cards).map(|rank| ExpertBank::of(rank, &experts));
                    let banks = banks.collect::<io::Result<Vec<_>>>();
                    let shared =
                        (0..spread.cards).map(|rank| coded(shared_pair(rank), spread.code));
                    Forward::Routed(Box::new(ExpertLayer {
                        inputs: [router, narrow],
                        widen,
                        bias: noise.row(NEMOCHONK_EXPERTS, 0.1),
                        gain: noise.row(LATENT_WORDS, 1.),
                        shared: shared.collect(),
                        experts,
                        banks: banks.unwrap_or_default(),
                    }))
                }
            };
            layers.push(TargetLayer { attention, forward });
        }
        let head = &mut vectors[NANO.layers];
        head.insert("hc_head_read.weight".to_owned(), noise.row(3, 1.));
        head.insert("output_norm.weight".to_owned(), noise.row(STREAM_WORDS, 1.));
        let mut output = matrix(0, NANO.vocabulary, STREAM_WORDS, 4099);
        if spread.code == 14 {
            output = ProductMatrix {
                storage: TileStorage::of(13).unwrap(),
                map: 0,
                ..output
            };
        }
        let half = NANO.vocabulary / 2;
        let readout = if spread.halves {
            vec![
                run_of(&output, 0, 0..half),
                run_of(&output, 1, half..NANO.vocabulary),
            ]
        } else {
            vec![output]
        };
        let embeddings = noise.row(TOKENS * STREAM_WORDS, 2.);
        let embedding = EmbeddingRows {
            address: 0,
            stride: STREAM_WORDS * 4,
            decoder: StoredRowDecoder::of(0).unwrap().unwrap(),
            program: None,
        };
        let mut planes = Vec::new();
        for (rank, heads) in heads.iter().enumerate() {
            let at = |base: Room| {
                StepPlanes::at(base, (rank, spread.cards), heads, window, spread.products())
            };
            let Room { kept, scratch } = at(Room::default()).bytes;
            // Words a step over codes has. Nothing here plays its packets.
            let unplayed = spread.products() == StepProducts::Codes;
            let room = |bytes: u64| if unplayed { 0 } else { bytes as usize / 4 };
            let base = Room {
                kept: memory.space("planes", kept as usize / 4),
                scratch: memory.space("scratch", room(scratch).max(ONES)),
            };
            let own = at(base);
            memory.host(base.scratch, &[1.; ONES]);
            for (address, bytes) in constants(&own) {
                memory.host_codes(address, &bytes);
            }
            planes.push(own);
        }
        let mut next = planes.iter().map(StepPlanes::tables).collect::<Vec<_>>();
        let tables = CardTables::of(&layers, &vectors, &heads, &mut |rank, bytes| {
            let Range { start, end } = next[rank].clone();
            memory.host_codes(start, bytes);
            next[rank].start = (start + bytes.len() as u64).next_multiple_of(256);
            assert!(next[rank].start <= end, "tables past their room");
            Ok(start)
        });
        let row = memory.space("row", NANO.vocabulary);
        let host = StepHost {
            fault: memory.space("fault", MOST_STEP_ROWS),
            routed: matches!(spread.products(), StepProducts::Several { .. })
                .then(|| memory.space("routed", EXACT_ROWS * FAULT_LINE / 4)),
            page: memory.space("page", 1),
            before: 0,
        };
        Self {
            bench: Bench {
                memory,
                planes,
                seat,
                host,
                row,
                heads,
            },
            layers,
            vectors,
            embeddings,
            embedding,
            readout,
            tables: tables.unwrap(),
            known,
        }
    }

    fn scripts(&self, slot: usize, kind: StepForm) -> io::Result<Vec<WrittenStep>> {
        StepBench {
            layers: &self.layers,
            tables: &self.tables,
            embedding: &self.embedding,
            readout: &self.readout,
            planes: &self.bench.planes,
            heads: &self.bench.heads,
            unsure: &[],
            host: self.bench.host,
            signals: SIGNALS,
            slot,
            kind,
        }
        .scripts()
    }

    /// The scripts of a step of one row, whose records lie on the cards.
    fn laid(&mut self, chosen: bool, coded: bool) -> Vec<Script> {
        let kind = StepForm {
            coded,
            ..exact(chosen)
        };
        let written = self.scripts(usize::from(chosen), kind).unwrap();
        let scripts = written
            .into_iter()
            .flat_map(|WrittenStep { scripts, records }| {
                for (address, bytes) in records {
                    self.bench.memory.host_codes(address, &bytes);
                }
                scripts
            });
        scripts.collect()
    }

    /// A step over scripts that may have run before, with the queue `ahead` in front of the others.
    fn step(
        &mut self,
        scripts: &mut [Script],
        token: usize,
        position: usize,
        ahead: usize,
    ) -> Vec<f32> {
        let Bench {
            memory,
            planes,
            seat,
            host,
            row,
            ..
        } = &mut self.bench;
        let (cards, visible) = (planes.len(), position + 1);
        for (rank, (planes, seat)) in planes.iter().zip(seat.iter()).enumerate() {
            let round = planes.rounds[0];
            memory.host_bits(round.entries, seat.entry(position, planes.own.scrap));
            if visible <= NANO_CHOSEN_POSITIONS {
                let count = slice_positions(visible, rank, cards) as u32;
                memory.host_bits(round.counts, [count]);
            } else if planes.choice.is_some() {
                memory.host_bits(round.visible, [visible as u32]);
            }
        }
        let near = planes[0];
        memory.host_bits(near.rounds[0].ids, [token as u32]);
        memory.host_bits(near.rounds[0].sources, [CHAIN_SOURCE_NONE]);
        memory.host_bits(host.fault, [0]);
        let embedding = &self.embeddings[token * STREAM_WORDS..][..STREAM_WORDS];
        memory.host(near.near.update, embedding);
        for script in scripts.iter_mut() {
            script.set(|_| visible).unwrap();
        }
        let asked = copied_quads(*row, near.near.logits, NANO.vocabulary / 4).unwrap();
        scripts[0].ask([vec![asked]]);
        walked(scripts, ahead, Some(&mut *memory));
        assert!(memory.load(host.fault, 1)[0].to_bits() == 0);
        memory.load(*row, NANO.vocabulary)
    }

    /// The same step from the definitions, one operator behind the other.
    fn defined(&mut self, token: usize, position: usize) -> Vec<f32> {
        let ranks = self.bench.planes.len();
        let row = &self.embeddings[token * STREAM_WORDS..][..STREAM_WORDS];
        let mut streams = [Row::try_from(row).unwrap(); 3];
        for (place, layer) in self.layers.iter().enumerate() {
            let held = &self.vectors[place];
            let before = streams;
            let x = read(held, &before, "hc_attn_read.weight", "attn_norm.weight");
            let update = match (&layer.attention, &mut self.known[place]) {
                (TokenMixer::Recurrent(layer), Known::Recurrent(known)) => {
                    let made_up = (known.taps.as_slice(), known.gain.as_slice());
                    let decays = layer.decays.exponents(&x);
                    known.seat.step(&known.matrices, made_up, &decays, &x)
                }
                (TokenMixer::Sparse(layer), Known::Sparse(stored, index)) => {
                    let rows = layer.inputs.map(|matrix| made(&matrix, &x, false));
                    let [query, key, value, sought] = rows;
                    let codes = layer.norm.stored_row(&key, &value, &sought).unwrap();
                    let (rank, row) = (
                        block_slice(position / 16, ranks),
                        slice_compact_row(position, ranks),
                    );
                    for (plane, codes) in stored[rank].iter_mut().zip(codes.chunks(COLUMNS)) {
                        plane[row * COLUMNS..][..COLUMNS].copy_from_slice(codes);
                    }
                    index[position * NANO_INDEX_COLUMNS..][..NANO_INDEX_COLUMNS]
                        .copy_from_slice(&codes[2 * COLUMNS..]);
                    let visible = position + 1;
                    let lists = if visible > NANO_CHOSEN_POSITIONS {
                        let row = sparse_tests::normed(&x, &layer.asking.gain, &layer.asking.bias);
                        let query = made(&layer.asked, &row, false);
                        let weights = made(&layer.weights, &x, false);
                        assert_eq!(
                            (query.len(), weights.len()),
                            (INDEX_WORDS, NANO_INDEX_HEADS)
                        );
                        let keys = index.chunks(NANO_INDEX_COLUMNS).take(visible);
                        let scores = keys.map(|key| sparse_tests::score(&query, &weights, key));
                        sparse_tests::choice(&scores.collect::<Vec<_>>()).to_vec()
                    } else {
                        let counts = (0..ranks).map(|rank| slice_positions(visible, rank, ranks));
                        counts.map(|count| (0..count as u32).collect()).collect()
                    };
                    let parts = stored.iter().zip(&lists).map(|([keys, values], list)| {
                        sparse_tests::attended(&query, keys, values, list)
                    });
                    let heads = sparse_tests::folded(&parts.collect::<Vec<_>>());
                    made(&layer.output, &heads, false)
                }
                _ => panic!("a layer with another one's definition"),
            };
            let keys = ["hc_attn_mix.weight", "hc_attn_write.weight"];
            streams = written(held, &before, keys, &update);
            let y = || read(held, &streams, "hc_ffn_read.weight", "ffn_norm.weight");
            let update = match &layer.forward {
                Forward::None => continue,
                Forward::Dense(pairs) => made_pair(&pairs[0], &y()),
                Forward::Routed(layer) => {
                    let gain = "ffn_pre_exp_norm.weight";
                    let shortcut = read(held, &before, "hc_moe_read.weight", gain);
                    let [scores, latent] =
                        layer.inputs.map(|matrix| made(&matrix, &shortcut, false));
                    let (experts, weights) = expert_route(&scores, &layer.bias).unwrap();
                    let picks = experts.map(|expert| made_pair(&layer.experts[expert], &latent));
                    let sum = routed_output(
                        &weights,
                        &picks.each_ref().map(|row| row.as_slice()),
                        &layer.gain,
                        &made_pair(&layer.shared[0], &y()),
                        |latent| Ok::<_, ()>(made(&layer.widen, latent, false)),
                        || (),
                    );
                    sum.unwrap().to_vec()
                }
            };
            let keys = ["hc_ffn_mix.weight", "hc_ffn_write.weight"];
            streams = written(held, &streams, keys, &update);
        }
        let held = &self.vectors[NANO.layers];
        let hidden = read(held, &streams, "hc_head_read.weight", "output_norm.weight");
        let parts = self.readout.iter();
        parts.flat_map(|part| made(part, &hidden, false)).collect()
    }

    /// What the steps left behind: the states, the past rows and the stored positions.
    fn check(&mut self) {
        for (layer, known) in self.layers.iter().zip(&self.known) {
            match (&layer.attention, known) {
                (TokenMixer::Recurrent(layer), Known::Recurrent(known)) => {
                    for (home, seat) in layer.homes.iter().zip(&self.bench.seat) {
                        let held = known
                            .seat
                            .lies_in(&mut self.bench.memory, seat.record, home);
                        assert!(held, "heads {:?} hold another state", home.heads);
                    }
                }
                (TokenMixer::Sparse(layer), Known::Sparse(stored, index)) => {
                    let ordinal = layer.ordinal;
                    for (seat, stored) in self.bench.seat.iter().zip(stored) {
                        let held = seat.codes(&mut self.bench.memory, ordinal);
                        assert!(held == *stored, "layer {ordinal} holds another position");
                    }
                    let last = self.bench.seat.last().unwrap();
                    let held = last.sought(&mut self.bench.memory, ordinal);
                    assert!(held == *index, "layer {ordinal} holds another key");
                }
                _ => panic!("a layer with another one's definition"),
            }
        }
    }
}

/// One layer of every kind, and routed layers behind each other: a dense, an unrouted, a sparse, two recurrent routed
/// ones and another sparse one.
const LAYERS: [usize; 6] = [0, 2, 3, 4, 5, 7];

/// A step for each queue from `first` on, which is ahead of the others in it.
fn steps(spread: Spread, first: usize) {
    let queues = spread.cards * QUEUES;
    let mut world = World::of(&LAYERS, spread, first + queues);
    let mut scripts = [None, None];
    for turn in 0..queues {
        let (token, position) = (3 - turn, first + turn);
        let chosen = position + 1 > NANO_CHOSEN_POSITIONS;
        let own = &mut scripts[usize::from(chosen)];
        let scripts = own.get_or_insert_with(|| world.laid(chosen, spread.coded));
        let row = world.step(scripts, token, position, turn);
        let want = world.defined(token, position);
        assert!(same(&row, &want), "position {position}, queue {turn} ahead");
        world.check();
    }
}

#[test]
fn a_step_on_one_card_follows_the_definition() {
    steps(ALONE, 0);
}

/// The engine's usual start: each card has its share of the experts, and half of the heads and of the readout.
const HALVED: Spread = Spread {
    cards: 2,
    stepping: 2,
    owner: |expert| usize::from(expert >= PAIR_EXPERTS[0]),
    halves: true,
    code: 14,
    coded: false,
    seats: 1,
    routed: true,
};

/// The first step still attends to every position, and the others ask the index for as many.
#[test]
fn a_step_on_two_cards_follows_the_definition() {
    steps(HALVED, NANO_CHOSEN_POSITIONS - 1);
}

/// All steps choose their positions, or none does and those behind the first one have the other card's.
#[test]
fn steps_over_the_same_packets_follow_the_definition() {
    steps(HALVED, NANO_CHOSEN_POSITIONS + 14);
    steps(HALVED, 15);
}

/// A pair whose matrices are BF16 beside MXFP4 experts.
const HALF: Spread = Spread {
    code: 30,
    coded: true,
    ..HALVED
};

/// A step over codes multiplies by BF16 matrices as an exact one does: in the layers without experts nothing is rounded, so
/// it follows the definition to the bit, whichever queue is ahead, with the readout on both cards and on the first alone.
#[test]
fn bf16_layers_of_a_step_over_codes_follow_the_definition() {
    for halves in [true, false] {
        let spread = Spread {
            halves,
            routed: false,
            ..HALF
        };
        // The last of these rows choose among their positions, with the query as the exact step asks it.
        steps(spread, NANO_CHOSEN_POSITIONS - 1);
    }
}

/// The same pair, whose exact steps take several rows.
const SEVERAL: Spread = Spread {
    coded: false,
    seats: EXACT_ROWS,
    ..HALF
};

/// A lone row in the planes of many follows the definition as in its own, whichever queue is ahead.
#[test]
fn a_lone_row_among_the_planes_of_several_follows_the_definition() {
    steps(SEVERAL, NANO_CHOSEN_POSITIONS - 1);
}

/// The experts of each row of an exact step are a lone row's: what they answer follows the definition, and the reduction finds
/// the ten of each row. Rows that picked the same expert each have its answer to their own latent row.
#[test]
fn each_row_of_an_exact_step_has_its_own_experts() {
    use crate::kernels::program::{Dispatch, Program};

    const ROWS: usize = 5;
    // Rows three apart share no cache line, so they are routed beside each other.
    const ROUTED: [usize; ROWS] = [0, 3, 1, 4, 2];
    let routed = (0..NANO.layers)
        .find(|&id| nemochonk_branches(id).unwrap().1 == 2)
        .unwrap();
    let mut world = World::of(&[routed], SEVERAL, NANO_CHOSEN_POSITIONS + 16);
    let kind = StepForm {
        rows: ROWS,
        ..exact(false)
    };
    let written = world.scripts(1, kind).unwrap();
    let mut plans = written.into_iter().map(|step| {
        let [_, aside] = step.scripts;
        aside.plan
    });
    let [near, far] = [(); 2].map(|()| plans.next().unwrap());
    let word = |packet: &Dispatch, at: usize| {
        let mut words = packet.arguments.iter();
        words.find(|(offset, _)| *offset == at).unwrap().1
    };
    let Forward::Routed(layer) = &world.layers[0].forward else {
        unreachable!()
    };
    let memory = &mut world.bench.memory;
    // The second row routes as the first one does.
    let mut noise = Noise(0x31);
    let other = noise.row(NEMOCHONK_EXPERTS, 1.);
    let mut scores = vec![other.clone(), other];
    scores.resize_with(ROWS, || noise.row(NEMOCHONK_EXPERTS, 1.));
    let latents = [(); ROWS].map(|()| noise.row(LATENT_WORDS, 1.));
    let copy = &far[0];
    assert_eq!(copy.program, Program::CopyFlat);
    assert_eq!(word(copy, 16) * 4, (ROWS * LATENT_WORDS) as u64);
    memory.host(word(copy, 8), &latents.concat());
    for (packet, row) in near.iter().zip(ROUTED) {
        assert_eq!(packet.program, Program::NanoStepRoute);
        memory.host(word(packet, 0), &scores[row]);
    }
    // The ups of all rows and then their downs run beside each other.
    let waits = near[..ROWS].iter().map(|packet| packet.barrier);
    assert!(waits.eq([true, false, true, false, true]));
    for (plan, first) in [
        (&near, ROWS),
        (&near, 2 * ROWS),
        (&far, 1),
        (&far, 1 + ROWS),
    ] {
        let stage = &plan[first..first + ROWS];
        assert!(stage[0].barrier && stage[1..].iter().all(|packet| !packet.barrier));
    }
    memory.play(&near[..3 * ROWS]);
    memory.play(&far[..1 + 2 * ROWS]);
    let reduction = &near[3 * ROWS];
    assert!(reduction.barrier);
    assert!(matches!(
        reduction.program,
        Program::NanoStepCombine | Program::NanoLoneCombine
    ));
    assert_eq!(word(reduction, 0x30), ROWS as u64);
    let places = memory.load(word(reduction, 8), ROWS * 10);
    for (row, (scores, latent)) in scores.iter().zip(&latents).enumerate() {
        let (experts, shares) = expert_route(scores, &layer.bias).unwrap();
        let weights = word(reduction, 0x10) + (row * 10 * 4) as u64;
        assert!(same(&memory.load(weights, 10), &shares), "row {row}");
        for (gate, &expert) in experts.iter().enumerate() {
            let place = u64::from(places[row * 10 + gate].to_bits());
            assert_eq!(place, (row * 10 + gate) as u64);
            let own = word(reduction, 0) + place * (LATENT_WORDS * 4) as u64;
            let want = made_pair(&layer.experts[expert], latent);
            assert!(
                same(&memory.load(own, LATENT_WORDS), &want),
                "row {row}, gate {gate}"
            );
        }
    }
}

/// At the most rows an exact step has, no two packets of a stage write to the same place.
#[test]
fn the_rows_of_an_exact_step_write_apart() {
    use crate::kernels::program::Program;

    let routed = (0..NANO.layers)
        .find(|&id| nemochonk_branches(id).unwrap().1 == 2)
        .unwrap();
    let world = World::of(&[routed], SEVERAL, NANO_CHOSEN_POSITIONS + 16);
    let kind = StepForm {
        rows: EXACT_ROWS,
        ..exact(false)
    };
    for step in world.scripts(1, kind).unwrap() {
        let plan = &step.scripts[1].plan;
        let spans = |program: Program, at: usize, bytes: fn(u32) -> u64| {
            let own = plan.iter().filter(move |packet| packet.program == program);
            own.map(move |packet| {
                let first = packet.arguments[at].1;
                first..first + bytes(packet.workgroups)
            })
            .collect::<Vec<_>>()
        };
        let products = spans(Program::NanoProduct, 2, |waves| u64::from(waves) * 16);
        let lists = [3, 4].map(|at| spans(Program::NanoStepRoute, at, |_| 320));
        let picks = [5, 9].map(|at| spans(Program::NanoStepRoute, at, |_| 40));
        let faults = spans(Program::NanoStepRoute, 6, |_| 4);
        assert_eq!(products.len(), 2 * EXACT_ROWS);
        // No two launches beside each other write to one cache line, which a card may lose.
        let routes = plan
            .iter()
            .filter(|packet| packet.program == Program::NanoStepRoute);
        let routes = routes.collect::<Vec<_>>();
        for stage in routes.chunk_by(|_, next| !next.barrier) {
            let lines = stage.iter().flat_map(|packet| {
                let wrote = [(3, 320), (4, 320), (5, 40), (6, 4), (9, 40)];
                wrote.into_iter().flat_map(|(at, bytes)| {
                    let first = packet.arguments[at].1;
                    first / 64..(first + bytes).div_ceil(64)
                })
            });
            let mut lines = lines.collect::<Vec<_>>();
            let count = lines.len();
            lines.sort_unstable();
            lines.dedup();
            assert_eq!(lines.len(), count, "a line of two rows");
        }
        for mut spans in lists.into_iter().chain(picks).chain([faults, products]) {
            spans.sort_unstable_by_key(|span| span.start);
            assert!(spans.windows(2).all(|two| two[0].end <= two[1].start));
        }
    }
}

/// The heads stay on the first card, which has no room for a second part of them either.
#[test]
fn a_step_with_the_heads_on_one_card_follows_the_definition() {
    let spread = Spread {
        stepping: 1,
        owner: |expert| expert % 2,
        code: 0,
        ..HALVED
    };
    steps(spread, 15);
}

/// One card has a single expert, so that the other one has every pick or nearly so, and the readout is the first one's.
#[test]
fn a_step_with_the_picks_on_one_card_follows_the_definition() {
    for owner in [
        |expert| usize::from(expert == 7),
        |expert| usize::from(expert != 7),
    ] {
        let spread = Spread {
            owner,
            halves: false,
            code: 0,
            ..HALVED
        };
        steps(spread, 31);
    }
}

/// One card alone has no choice of positions.
#[test]
fn a_choice_off_a_pair_is_refused() {
    let world = World::of(&[3], ALONE, NANO_CHOSEN_POSITIONS + 16);
    assert!(world.scripts(0, exact(false)).is_ok());
    let error = world.scripts(0, exact(true)).err().unwrap().to_string();
    assert!(error.contains("a choice of positions"), "{error}");
}

/// A step's single packet may signal its answer even when its queue waits for another at
/// the same place. Neighbouring packets that run beside each other need a common barrier.
#[test]
fn the_signals_of_single_packets_and_of_a_whole_stage() {
    let packet = || copied_quads(0, 0, 1).unwrap();
    let mut script = Script::default();
    assert!(script.step_post(8).is_err());
    script.stage([packet()]);
    script.step_post(8).unwrap();
    script.wait(16).unwrap();
    script.stage([packet(), packet()]);
    script.step_post(24).unwrap();
    script.stage([packet()]);
    script.wait(32).unwrap();
    script.step_post(40).unwrap();
    script.stage([packet()]);
    assert_eq!(
        script.turns,
        [(0, 0, 16), (2, 24, 0), (3, 0, 32), (3, 40, 0)]
    );
    assert_eq!(
        script.step_turns(),
        [(0, 8, 16), (2, 24, 0), (3, 0, 32), (3, 40, 0)]
    );
}

/// Over the whole target every signal of a step is lowered once and awaited, no queue waits for ever, and the packets end
/// behind all others, however many rows there are and whichever queue is ahead.
#[test]
fn the_queues_of_a_step_never_wait_for_ever() {
    let ids = (0..NANO.layers).collect::<Vec<_>>();
    let coded = Spread {
        coded: true,
        ..HALVED
    };
    for spread in [coded, HALF, SEVERAL] {
        queues_end(&World::of(&ids, spread, NANO_CHOSEN_POSITIONS + 16), spread);
    }
}

fn queues_end(world: &World, spread: Spread) {
    let most = spread.products().rows();
    let own = [1, 2, 3, 8, 9, 16, 17, 31, most].map(|rows| (rows, spread.coded));
    for (rows, coded) in [(1, false)].into_iter().chain(own) {
        for (chosen, bank) in [(false, 0), (true, 1)] {
            let kind = StepForm {
                bank,
                rows,
                chosen: scored(chosen),
                coded,
                peaks: false,
                unsure: None,
            };
            let written = world.scripts(1, kind).unwrap().into_iter();
            let mut scripts = written.flat_map(|step| step.scripts).collect::<Vec<_>>();
            let bytes = scripts.iter().map(Script::bytes).max().unwrap();
            let packets = scripts
                .iter()
                .map(|script| script.plan.len())
                .max()
                .unwrap();
            assert!(
                bytes <= SCRIPT_BYTES,
                "{rows} rows: {bytes} bytes, {packets} packets"
            );
            // What is asked of the rows, which waits for both halves of the readout.
            scripts[0].ask([vec![copied_quads(0, 0, 1).unwrap()]]);
            for ahead in 0..scripts.len() {
                walked(&scripts, ahead, None);
            }
        }
    }
    let refused = |rows, coded| {
        let kind = StepForm {
            rows,
            coded,
            ..exact(false)
        };
        world.scripts(0, kind).is_err()
    };
    assert!(refused(0, spread.coded) && refused(most + 1, spread.coded));
    assert!(refused(2, !spread.coded));
}

/// A lone row runs one program over every type, and the runs of a matrix are one packet where they are evenly apart.
#[test]
fn a_lone_row_is_one_packet() {
    for storage in STORAGES {
        let map = if storage.indexed() { MAP } else { 0 };
        let matrix = ProductMatrix {
            storage,
            map,
            ..matrix(0, 256, 4096, 12)
        };
        for activated in [false, true] {
            let kind = 16 | (u64::from(storage.code) << 32) | (u64::from(activated) << 63);
            let places = |runs: u64| {
                let list = [48, 1 << 30, 1 << 31, kind, map, runs];
                (0..).step_by(8).zip(list).collect::<Vec<_>>()
            };
            let product = Product {
                matrix,
                input: 1 << 30,
                output: 1 << 31,
            };
            let packet = lone_product(product, activated).unwrap();
            assert_eq!((packet.program, packet.workgroups), (storage.lone(), 64));
            assert_eq!(packet.arguments, places(0));
            let run = |at: usize| ProductMatrix {
                weights: 48 + (at * matrix.stride()) as u64,
                ..matrix
            };
            let runs = |ats: &[usize]| {
                let runs = ats.iter().map(|&at| run(at)).collect::<Vec<_>>();
                lone_runs(&runs, 1 << 30, 1 << 31, activated)
            };
            let packet = runs(&[0, 512, 1024]).unwrap();
            assert_eq!(packet.workgroups, 3 * 64);
            let skip = (256 * matrix.stride()) as u64;
            assert_eq!(packet.arguments, places(skip | (64 << 32)));
            let packet = listed_products(matrix, 1 << 20, 1 << 31, activated).unwrap();
            assert_eq!((packet.program, packet.workgroups), (storage.lone(), 640));
            let list = [
                1 << 20,
                0,
                1 << 31,
                kind,
                map,
                u64::from(u32::MAX) | (64 << 32),
            ];
            assert_eq!(
                packet.arguments,
                (0..).step_by(8).zip(list).collect::<Vec<_>>()
            );
            for odd in [&[0, 512, 1025][..], &[0, 255], &[512, 0], &[]] {
                assert!(runs(odd).is_err(), "{odd:?}");
            }
        }
    }
}

/// A picked up projection uses the same token tiles on all queues, including the zeros of a partial tile.
#[test]
fn picked_experts_share_the_tiles_in_step_order() {
    use super::decode::SHARED_LATENT_ROWS;
    use super::matrix::{CodeWidth, TILE_ROWS};
    use crate::kernels::program::Program;

    let routed = (0..NANO.layers)
        .find(|&id| nemochonk_branches(id).unwrap().1 == 2)
        .unwrap();
    let spread = Spread {
        coded: true,
        code: 39,
        ..HALVED
    };
    let world = World::of(&[routed], spread, NANO_CHOSEN_POSITIONS + 16);
    for rows in [
        1,
        SHARED_LATENT_ROWS - 1,
        SHARED_LATENT_ROWS,
        SHARED_LATENT_ROWS + 1,
        MOST_STEP_ROWS,
    ] {
        let kind = StepForm {
            rows,
            coded: true,
            ..exact(false)
        };
        let written = world.scripts(1, kind).unwrap();
        let scripts = written
            .into_iter()
            .flat_map(|step| step.scripts)
            .collect::<Vec<_>>();
        let local = &scripts[1].plan;
        let codes = &local[1];
        assert_eq!(local[0].program, Program::NanoStepRoute);
        assert!(local[0].barrier);
        if rows < SHARED_LATENT_ROWS {
            assert_eq!(local[1].program, Program::NanoStepGather);
            assert!(local[1].barrier);
            let peer = &scripts[3].plan;
            assert_eq!(peer[0].program, Program::CopyFlat);
            assert_eq!(peer[0].arguments[2].1 * 4, (rows * LATENT_WORDS) as u64);
            for packets in [local, peer] {
                assert_eq!(packets[2].program, Program::NanoInt16Quantize);
                assert!(packets[2].barrier);
                assert_eq!(packets[3].program, Program::NanoInt16Mxfp4Picked);
                assert_eq!(packets[3].arguments[1].1, packets[2].arguments[1].1);
            }
            continue;
        }
        assert!(!codes.barrier);
        assert_eq!(codes.program, Program::NanoInt16Quantize);
        // The peer must wait for both packets of the first stage.
        let turns = &scripts[1].turns;
        assert!(turns.iter().any(|&(at, post, _)| at == 1 && post != 0));
        let source = codes.arguments[1].1;
        let peer = &scripts[3].plan[0];
        assert_eq!(peer.program, Program::CopyFlat);
        assert_eq!(peer.arguments[1].1, source);
        let bytes = rows.div_ceil(TILE_ROWS) * CodeWidth::Int16.tile_bytes(LATENT_WORDS);
        assert_eq!(peer.arguments[2].1 * 16, bytes as u64);
        for (rank, address) in [source, peer.arguments[0].1].into_iter().enumerate() {
            let packets = &scripts[2 * rank + 1].plan;
            let at = if rank == 0 { 2 } else { 1 };
            let gather = &packets[at];
            assert_eq!(gather.program, Program::NanoStepGather);
            assert_eq!(gather.barrier, rank == 0);
            let up = &packets[at + 1];
            assert_eq!(up.program, Program::NanoInt16Mxfp4Picked);
            assert!(up.barrier);
            assert_eq!(up.arguments[1].1, address);
        }
        let mut scripts = scripts;
        scripts[0].ask([vec![copied_quads(0, 0, 1).unwrap()]]);
        for ahead in 0..scripts.len() {
            walked(&scripts, ahead, None);
        }
    }
}

/// A single bank that needs the gather's slot order rules out copying token tiles in either direction.
#[test]
fn one_reordered_bank_keeps_both_quantizers_behind_their_gathers() {
    use super::decode::SHARED_LATENT_ROWS;
    use crate::kernels::program::Program;

    let routed = (0..NANO.layers)
        .find(|&id| nemochonk_branches(id).unwrap().1 == 2)
        .unwrap();
    let spread = Spread {
        coded: true,
        code: 39,
        ..HALVED
    };
    let rows = SHARED_LATENT_ROWS + 1;
    let kind = StepForm {
        rows,
        coded: true,
        ..exact(false)
    };
    for ordered in 0..2 {
        let mut world = World::of(&[routed], spread, NANO_CHOSEN_POSITIONS + 16);
        let Forward::Routed(layer) = &mut world.layers[0].forward else {
            unreachable!()
        };
        // Change just this bank's up product in the packet plan. No matrix is read.
        let up = &mut layer.banks[ordered].base.up;
        *up = stored_as(*up, 8);
        let scripts = world
            .scripts(1, kind)
            .unwrap()
            .into_iter()
            .flat_map(|step| step.scripts)
            .collect::<Vec<_>>();
        let first = &scripts[1].plan;
        let second = &scripts[3].plan;
        assert_eq!(first[0].program, Program::NanoStepRoute);
        let copy = &second[0];
        assert_eq!(copy.program, Program::CopyFlat);
        assert_eq!(copy.arguments[2].1 * 4, (rows * LATENT_WORDS) as u64);
        assert_eq!(copy.arguments[1].1, first[2].arguments[0].1);
        assert_eq!(copy.arguments[0].1, second[2].arguments[0].1);
        for (rank, packets) in [first, second].into_iter().enumerate() {
            assert_eq!(packets[1].program, Program::NanoStepGather);
            assert_eq!(packets[1].barrier, rank == 0);
            let codes = &packets[2];
            assert_eq!(codes.program, Program::NanoInt16Quantize);
            assert!(codes.barrier);
            assert_eq!(codes.arguments[2].1 != 0, rank == ordered);
            let up = &packets[3];
            assert_eq!(
                up.program,
                if rank == ordered {
                    Program::NanoInt16Q8Up
                } else {
                    Program::NanoInt16Mxfp4Picked
                }
            );
            assert!(up.barrier);
            assert_eq!(up.arguments[1].1, codes.arguments[1].1);
        }
    }
}

/// Both local scans follow the readouts and precede the same join. Reuse the scripts under two
/// different sets of requests, with the second card's scratch occupied by position scores or free.
#[test]
fn the_readout_scans_have_room_and_reuse_the_script() {
    use super::pick::{HALF, PickRows, greedy};
    use crate::kernels::program::Program;

    let spread = Spread {
        coded: true,
        code: 39,
        ..HALVED
    };
    for chosen in [false, true] {
        let window = if chosen {
            NANO_CHOSEN_POSITIONS + 16
        } else {
            NANO_CHOSEN_POSITIONS
        };
        let world = World::of(&[0], spread, window);
        let planes = &world.bench.planes;
        for (rank, step) in planes.iter().enumerate() {
            let width = if rank == 0 { NANO.vocabulary } else { HALF };
            let end = step.near.logits + (MOST_STEP_ROWS * width * 4) as u64;
            let bytes = super::sample::room(MOST_STEP_ROWS, planes.len()) as u64;
            assert!(end <= step.sampling && step.sampling + bytes <= step.hidden(0));
            let [first, second] = step.rounds;
            let params = (MOST_STEP_ROWS * super::sample::PARAM_BYTES) as u64;
            assert!(first.sampling + params <= second.sampling);
        }
        let first = planes[0].near.logits;
        for rows in [1, 64, 96, MOST_STEP_ROWS] {
            let kind = StepForm {
                rows,
                coded: true,
                peaks: true,
                ..exact(chosen)
            };
            let steps = world.scripts(1, kind).unwrap();
            let mut scripts = steps
                .into_iter()
                .flat_map(|step| step.scripts)
                .collect::<Vec<_>>();
            for at in [0, rows - 1] {
                let mask = PickRows::over((0..rows).map(|row| row == at));
                let packet = greedy(rows, planes[0].near.shares, 0, 0, mask).unwrap();
                scripts.iter_mut().for_each(|script| script.select(mask));
                for (rank, step) in planes.iter().enumerate() {
                    let script = &scripts[rank * 2];
                    let index = script
                        .plan
                        .iter()
                        .position(|p| p.program == Program::NanoPickPeaks)
                        .unwrap();
                    let peak = &script.plan[index];
                    assert!(peak.barrier);
                    assert_eq!(peak.workgroups as usize, rows * 64);
                    assert_eq!(peak.arguments[0].1, step.near.logits);
                    assert_eq!(peak.arguments[1].1, planes[0].near.shares);
                    assert_eq!(peak.arguments[3].1, first + (HALF * 4) as u64);
                    assert_eq!(&peak.arguments[4..], &packet.arguments[3..]);
                    assert_eq!(peak.arguments[4 + at / 64].1, 1u64 << (at % 64));
                }
                scripts[0].ask([vec![packet]]);
                for ahead in 0..scripts.len() {
                    walked(&scripts, ahead, None);
                }
            }
        }
    }
}

/// Every order of service has a way forward, including beyond a pair. Replacing the
/// draws by other requests on the same saved scripts leaves no old waits or signals.
#[test]
fn the_draw_queues_join_and_can_forget_their_waits() {
    use super::pick::PickRows;
    use super::sample::{DrawGroup, DrawRank};
    for count in [1, 2, 4] {
        let ranks = (0..count)
            .map(|r| DrawRank {
                logits: 1 << 20,
                params: (r as u64 + 1) << 30,
                work: (r as u64 + 1) << 35,
                stride: NANO.vocabulary / count,
            })
            .collect::<Vec<_>>();
        let mut scripts = (0..count * QUEUES)
            .map(|_| {
                let mut script = Script::default();
                script.stage([copied_quads(0, 0, 1).unwrap()]);
                script
            })
            .collect::<Vec<_>>();
        for draws in [true, false, true] {
            for script in scripts.iter_mut().step_by(QUEUES) {
                script.ask([]);
            }
            if draws {
                DrawGroup {
                    ranks: &ranks,
                    rows: 1,
                    mask: PickRows::over([true].into_iter()),
                    peaks: MAP,
                    words: MAP + 4096,
                    records: MAP + 8192,
                }
                .append(&mut scripts, SIGNALS)
                .unwrap();
            } else {
                for script in &scripts {
                    assert_eq!(script.plan.len(), 1);
                    assert!(script.step_turns().is_empty());
                }
            }
            for ahead in 0..scripts.len() {
                walked(&scripts, ahead, None);
            }
        }
    }
}
