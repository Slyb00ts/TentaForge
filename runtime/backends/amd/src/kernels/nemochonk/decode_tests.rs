// =============================================================================
// File: decode_tests.rs
// Description: One-token steps of a made-up NemoChonk target over checked memories, against the layers' definitions. No card is opened.
// Example: cargo test -p tenta-backend-amd --features amd --lib kernels::nemochonk::decode_tests
// =============================================================================

use super::decode::{
    PLAN_BYTES, StepBench, StepEvent, StepPlanes, StepScript, constants, positioned,
};
use super::host::{Decays, IndexNorm, QueryNorm};
use super::plan::{
    DECAYS, DELTA_WORDS, FAULT, LANDED_WORDS, MIXED_WORDS, NANO_TAPS, Product, ProductMatrix,
    ProductPair, RECURRENT_MATRICES, STORAGES, SparseHome, TileStorage, listed_products,
    lone_product, lone_runs, past,
};
use super::plan_tests::{
    Memory, Noise, Recurrence, expert_pair, homes, made, made_pair, matrix, run_of, same,
    shared_pair,
};
use super::price::{DENSE_PAIR, ROUTED_MATRICES, SPARSE_MATRICES, residual_vectors};
use super::script::signal_at;
use super::sparse::{INDEX_WORDS, NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS};
use super::sparse_tests::{self, COLUMNS};
use super::tables::CardTables;
use super::target::{
    ExpertLayer, Forward, RecurrentLayer, SparseLayer, TargetLayer, TokenMixer, Vectors,
};
use super::{LATENT_WORDS, NANO, STREAM_WORDS};
use std::io;
use std::ops::Range;
use tenta_execution_artifact::{NEMOCHONK_EXPERTS, nemochonk_branches};
use tenta_schedule::nemochonk::{expert_route, read_streams, routed_output, write_streams};
use tenta_tensor_parallel::nemochonk::{seat_state, target_sparse_row};
use tenta_tensor_parallel::partition::{block_slice, slice_compact_row, slice_positions};

/// The address of a lane table. No program of the checked memory reads one.
const MAP: u64 = 1 << 20;
/// Rows of the made-up embeddings.
const TOKENS: usize = 4;

/// Where the made-up signals start. No packet reads one.
const SIGNALS: u64 = 1 << 60;

/// How far a card is in its script.
struct Walk<'a> {
    script: &'a StepScript,
    packet: usize,
    turn: usize,
    /// The signal the next packet waits for, or zero.
    waits: u64,
}

impl Walk<'_> {
    /// Runs the card to its next turn. False where it is at its end, or waits for a signal that still stands.
    fn on(&mut self, memory: &mut Memory, lowered: &mut Vec<u64>) -> bool {
        let plan = &self.script.script.plan;
        if self.packet == plan.len() || self.waits != 0 && !lowered.contains(&self.waits) {
            return false;
        }
        let turn = self.script.script.turns.get(self.turn).copied();
        let (after, posted, waits) = turn.unwrap_or((plan.len() - 1, 0, 0));
        if self.packet <= after {
            assert!(plan[self.packet].barrier, "a turn within a stage");
            memory.play(&plan[self.packet..=after]);
            self.packet = after + 1;
        }
        if posted != 0 {
            assert!(!lowered.contains(&posted), "a signal lowered twice");
            lowered.push(posted);
        }
        self.waits = waits;
        self.turn += 1;
        true
    }
}

/// Cards over one checked memory.
struct Bench {
    memory: Memory,
    planes: Vec<StepPlanes>,
    host: Vec<u64>,
    heads: Vec<Range<usize>>,
    /// The card that runs whenever it can. The other one moves only while that one waits, so of two packets that no
    /// signal orders either one is the first for one choice of this.
    ahead: usize,
}

impl Bench {
    /// Runs a step whose scripts are set, with the host's part of it: the embedding of the token.
    fn run(&mut self, scripts: &[StepScript], row: &[f32]) {
        let mut lowered = Vec::new();
        let walks = scripts.iter().map(|script| Walk {
            script,
            packet: 0,
            turn: 0,
            waits: script.script.gate.unwrap_or(0),
        });
        let mut walks = walks.collect::<Vec<_>>();
        let [stored, embedded] =
            [StepEvent::Stored, StepEvent::Embedded].map(|event| signal_at(SIGNALS, event.slot(0)));
        loop {
            let mut order = [self.ahead, 1 - self.ahead].into_iter();
            let moved = order.any(|rank| {
                let walk = walks.get_mut(rank);
                walk.is_some_and(|walk| walk.on(&mut self.memory, &mut lowered))
            });
            if moved {
                continue;
            }
            if lowered.contains(&stored) && !lowered.contains(&embedded) {
                let copy = self
                    .memory
                    .load(self.planes[0].stored(&self.host), STREAM_WORDS);
                assert!(same(&copy, row), "the host has another embedding");
                self.memory.host(self.planes[0].embedded(), row);
                lowered.push(embedded);
                continue;
            }
            break;
        }
        for (rank, walk) in walks.iter().enumerate() {
            let plan = &walk.script.script.plan;
            assert_eq!(walk.packet, plan.len(), "card {rank} waits for ever");
            assert!(plan.last().unwrap().barrier && walk.waits == 0);
        }
        let turns = scripts.iter().flat_map(|script| &script.script.turns);
        let gates = scripts.iter().filter_map(|script| script.script.gate);
        let mut awaited = turns.map(|turn| turn.2).chain(gates).collect::<Vec<_>>();
        awaited.push(stored);
        lowered.retain(|signal| !awaited.contains(signal));
        assert!(lowered.is_empty(), "signals nobody waits for");
    }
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
    /// The GGUF type of the matrices. The readout is `Q5_K` where they are `Q6_K`.
    code: u32,
}

const ALONE: Spread = Spread {
    cards: 1,
    stepping: 1,
    owner: |_| 0,
    halves: false,
    code: 0,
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
    /// Where they lie on the first card.
    embedding: u64,
    output: ProductMatrix,
    readout: Vec<ProductMatrix>,
    tables: CardTables,
    known: Vec<Known>,
    /// The seat's window.
    window: usize,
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
        // The keys and the values of all sparse layers on each card.
        let seats = (0..spread.cards).map(|rank| {
            let rows = 8 * slice_positions(window, rank, spread.cards);
            [(); 2].map(|()| memory.space("seat", rows * COLUMNS / 4))
        });
        let seats = seats.collect::<Vec<_>>();
        let mut key = 0;
        let mut whole = |rows: usize, columns: usize| {
            key += 7919;
            stored_as(matrix(0, rows, columns, key), spread.code)
        };
        let coded = |pair: ProductPair| {
            let [up, down] = [pair.up, pair.down].map(|matrix| stored_as(matrix, spread.code));
            ProductPair { up, down }.checked().unwrap()
        };
        let mut vectors = vec![Vectors::new(); NANO.layers + 1];
        let mut layers = Vec::new();
        let mut known = Vec::new();
        for (place, &id) in ids.iter().enumerate() {
            let (sparse, forward) = nemochonk_branches(id).unwrap();
            for (key, words) in residual_vectors(forward) {
                vectors[place].insert(key.to_owned(), noise.row(words, 1.));
            }
            let attention = if sparse {
                let [query, keys, values, index, output, asked, weights] =
                    SPARSE_MATRICES.map(|(_, rows, columns)| whole(rows, columns));
                // Small numbers, so that no position has the whole weight of a row.
                let mut codes = |bytes: usize| {
                    let codes = sparse_tests::codes(&mut noise, bytes).into_iter();
                    codes.map(|code| code & 0xbf).collect::<Vec<_>>()
                };
                let (mut homes, mut stored) = (Vec::new(), Vec::new());
                for (rank, seat) in seats.iter().enumerate() {
                    let (owner, first) =
                        target_sparse_row(id, rank * 16, window, spread.cards).unwrap();
                    assert_eq!(owner, rank);
                    let own = [(); 2]
                        .map(|()| codes(slice_positions(window, rank, spread.cards) * COLUMNS));
                    let [keys, values] = seat.map(|plane| plane + (first * COLUMNS) as u64);
                    memory.host_codes(keys, &own[0]);
                    memory.host_codes(values, &own[1]);
                    homes.push(Some(SparseHome { keys, values }));
                    stored.push(own);
                }
                let own = codes(window.next_multiple_of(128) * NANO_INDEX_COLUMNS);
                let address = memory.space("index", own.len() / 4);
                memory.host_codes(address, &own);
                known.push(Known::Sparse(stored, own));
                let asking =
                    QueryNorm::checked(noise.row(STREAM_WORDS, 1.), noise.row(STREAM_WORDS, 0.1));
                TokenMixer::Sparse(Box::new(SparseLayer {
                    id,
                    inputs: [query, keys, values, index],
                    output,
                    norm: IndexNorm::checked(noise.row(128, 1.), noise.row(128, 0.1)).unwrap(),
                    homes,
                    asking: asking.unwrap(),
                    asked,
                    weights,
                    index: address,
                    index_row: 0,
                }))
            } else {
                let mut matrices =
                    RECURRENT_MATRICES.map(|(_, rows, columns)| whole(rows, columns));
                // The checked memory runs tiles over binary32, and split strengths are tiles.
                matrices[3] = stored_as(matrices[3], 0);
                let taps = noise.row(NANO_TAPS * MIXED_WORDS, 0.6);
                let gain = noise.row(DELTA_WORDS, 1.);
                let homes = homes(&mut memory, &matrices, (&taps, &gain), spread.stepping);
                let decay = noise.row(DECAYS, 0.5).into_iter().map(|v| -v.abs());
                let decays = Decays::checked(
                    noise.row(DECAYS * STREAM_WORDS, 0.01),
                    noise.row(DECAYS, 1.),
                    decay.collect(),
                );
                let output = matrices[5];
                known.push(Known::Recurrent(Box::new(Recurring {
                    matrices,
                    taps,
                    gain,
                    seat: Recurrence::empty(),
                })));
                TokenMixer::Recurrent(Box::new(RecurrentLayer {
                    homes,
                    output,
                    decays: decays.unwrap(),
                }))
            };
            let forward = match forward {
                0 => Forward::None,
                1 => {
                    let [up, down] = DENSE_PAIR.map(|(_, rows, columns)| whole(rows, columns));
                    Forward::Dense(Box::new(ProductPair { up, down }))
                }
                _ => {
                    let [router, narrow, widen] =
                        ROUTED_MATRICES.map(|(_, rows, columns)| whole(rows, columns));
                    let experts = (0..NEMOCHONK_EXPERTS)
                        .map(|expert| coded(expert_pair((spread.owner)(expert), expert)));
                    let shared = (0..spread.cards).map(|rank| coded(shared_pair(rank)));
                    Forward::Routed(Box::new(ExpertLayer {
                        inputs: [router, narrow],
                        widen,
                        bias: noise.row(NEMOCHONK_EXPERTS, 0.1),
                        gain: noise.row(LATENT_WORDS, 1.),
                        shared: shared.collect(),
                        experts: experts.collect(),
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
        let embedding = memory.space("embeddings", embeddings.len());
        memory.host(embedding, &embeddings);
        let shares = seat_state(1, spread.stepping).unwrap().into_iter();
        let mut heads = shares.map(|share| share.heads).collect::<Vec<_>>();
        heads.resize(spread.cards, 0..0);
        let mut planes = Vec::new();
        for (rank, heads) in heads.iter().enumerate() {
            let card = (rank, spread.cards);
            let bytes = StepPlanes::at(0, card, heads, window).bytes as usize;
            let own = StepPlanes::at(memory.space("planes", bytes / 4), card, heads, window);
            for (address, bytes) in constants(&own, heads) {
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
        let host = (0..spread.cards).map(|_| memory.space("host", LANDED_WORDS));
        let host = host.collect::<Vec<_>>();
        for &host in &host {
            memory.host_bits(past(host, FAULT), [0]);
        }
        Self {
            bench: Bench {
                memory,
                planes,
                host,
                heads,
                ahead: 0,
            },
            layers,
            vectors,
            embeddings,
            embedding,
            output,
            readout,
            tables: tables.unwrap(),
            known,
            window,
        }
    }

    fn scripts(&self, chosen: bool) -> io::Result<Vec<StepScript>> {
        StepBench {
            layers: &self.layers,
            tables: &self.tables,
            readout: &self.readout,
            planes: &self.bench.planes,
            heads: &self.bench.heads,
            host: &self.bench.host,
            signals: SIGNALS,
            chosen,
        }
        .scripts()
    }

    /// A step over scripts that may have run before.
    fn step(&mut self, scripts: &mut [StepScript], token: usize, position: usize) -> Vec<f32> {
        let bench = &mut self.bench;
        let from = self.embedding + (token * STREAM_WORDS * 4) as u64;
        let stored = (from, STREAM_WORDS * 4, bench.planes[0].stored(&bench.host));
        let seat = (position, self.window);
        let words = positioned(scripts, &bench.planes, &self.layers, stored, seat).unwrap();
        for (_, address, word) in words {
            bench.memory.host_bits(address, [word]);
        }
        bench.run(
            scripts,
            &self.embeddings[token * STREAM_WORDS..][..STREAM_WORDS],
        );
        let mut row = Vec::with_capacity(NANO.vocabulary);
        for (rank, &host) in bench.host.iter().enumerate() {
            assert!(bench.memory.load(past(host, FAULT), 1)[0].to_bits() == 0);
            if let Some(matrix) = self.readout.get(rank) {
                row.extend(bench.memory.load(host, matrix.rows));
            }
        }
        row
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
                        let words = keys.map(|key| sparse_tests::score(&query, &weights, key));
                        sparse_tests::choice(&words.collect::<Vec<_>>()).to_vec()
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
                Forward::Dense(pair) => made_pair(pair, &y()),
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
        made(&self.output, &hidden, false)
    }

    /// What the steps left behind: the states, the past rows and the stored positions.
    fn check(&mut self) {
        for (layer, known) in self.layers.iter().zip(&self.known) {
            match (&layer.attention, known) {
                (TokenMixer::Recurrent(layer), Known::Recurrent(known)) => {
                    for home in &layer.homes {
                        let held = known.seat.lies_in(&mut self.bench.memory, home);
                        assert!(held, "heads {:?} hold another state", home.heads);
                    }
                }
                (TokenMixer::Sparse(layer), Known::Sparse(stored, index)) => {
                    for (home, stored) in layer.homes.iter().zip(stored) {
                        let SparseHome { keys, values } = home.unwrap();
                        for (plane, codes) in [keys, values].into_iter().zip(stored) {
                            let held = self.bench.memory.load_codes(plane, codes.len());
                            assert!(held == *codes, "layer {} holds another position", layer.id);
                        }
                    }
                    let held = self.bench.memory.load_codes(layer.index, index.len());
                    assert!(held == *index, "layer {} holds another key", layer.id);
                }
                _ => panic!("a layer with another one's definition"),
            }
        }
    }
}

/// One layer of every kind, and routed layers behind each other: a dense, an unrouted, a sparse, two recurrent routed
/// ones and another sparse one.
const LAYERS: [usize; 6] = [0, 2, 3, 4, 5, 7];

/// Two steps from `first` on: the first with the first card ahead of the other one, the second the other way round.
fn steps(spread: Spread, first: usize) {
    let window = (first + 2).next_multiple_of(48);
    let mut world = World::of(&LAYERS, spread, window);
    let mut scripts = [None, None];
    for turn in 0..2 {
        let (token, position) = (3 - turn, first + turn);
        let chosen = position + 1 > NANO_CHOSEN_POSITIONS;
        let own = &mut scripts[usize::from(chosen)];
        let scripts = own.get_or_insert_with(|| world.scripts(chosen).unwrap());
        world.bench.ahead = turn;
        let row = world.step(scripts, token, position);
        let want = world.defined(token, position);
        assert_eq!(row.len(), NANO.vocabulary);
        assert!(same(&row, &want), "position {position}, card {turn} ahead");
        world.check();
    }
}

#[test]
fn a_step_on_one_card_follows_the_definition() {
    steps(ALONE, 0);
}

/// The engine's usual start: both cards have half of the experts, of the heads and of the readout.
const HALVED: Spread = Spread {
    cards: 2,
    stepping: 2,
    owner: |expert| expert / 256,
    halves: true,
    code: 14,
};

/// The first step still attends to every position, and the second asks the index for as many.
#[test]
fn a_step_on_two_cards_follows_the_definition() {
    steps(HALVED, NANO_CHOSEN_POSITIONS - 1);
}

/// Both steps choose their positions, or neither does and the second one's position is the other card's.
#[test]
fn steps_over_the_same_packets_follow_the_definition() {
    steps(HALVED, NANO_CHOSEN_POSITIONS + 14);
    steps(HALVED, 15);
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
    assert!(world.scripts(false).is_ok());
    let error = world.scripts(true).err().unwrap().to_string();
    assert!(error.contains("a choice of positions"), "{error}");
}

/// The packets of the whole target stay below the host memory they are priced at.
#[test]
fn the_packets_of_every_layer_stay_below_their_price() {
    let ids = (0..NANO.layers).collect::<Vec<_>>();
    for (spread, both) in [(ALONE, false), (HALVED, true)] {
        let world = World::of(&ids, spread, NANO_CHOSEN_POSITIONS + 16);
        let mut bytes = vec![0; spread.cards];
        for chosen in [false, true].into_iter().filter(|chosen| both || !chosen) {
            let scripts = world.scripts(chosen).unwrap();
            for (bytes, script) in bytes.iter_mut().zip(&scripts) {
                *bytes += script.bytes();
            }
        }
        assert!(
            bytes.iter().all(|bytes| (1..=PLAN_BYTES).contains(bytes)),
            "{bytes:?}"
        );
    }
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
