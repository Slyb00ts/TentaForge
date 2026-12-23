// =============================================================================
// File: decode_tests.rs
// Description: One-token steps of a made-up NemoChonk target over checked memories, against the layers' definitions. No card is opened.
// Example: cargo test -p tenta-backend-amd --features amd --lib kernels::nemochonk::decode_tests
// =============================================================================

use super::decode::{Cards, Desk, Lone, Model, PLAN_BYTES, STEP_INPUT, STEP_RESULTS, step};
use super::host::{Decays, IndexNorm, QueryNorm, StoredRowDecoder};
use super::plan::{
    BlockBuffers, DECAYS, DELTA_WORDS, FAULT, HIDDEN_WORDS, HeadPlanes, LANDED_WORDS, LONE_RECORD,
    MIXED_WORDS, NANO_TAPS, Product, ProductMatrix, ProductPair, Q5_HEAD, RECURRENT_MATRICES,
    Sheet, SparseHome, TILE_RECORD, TILE_STORAGES, TileStorage, lone_product, narrow_products,
    past,
};
use super::plan_tests::{
    Memory, Noise, Recurrence, expert_pair, homes, made, made_pair, matrix, run_of, same,
    shared_pair,
};
use super::price::{DENSE_PAIR, ROUTED_MATRICES, SPARSE_MATRICES, residual_vectors};
use super::sparse::{INDEX_WORDS, NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS};
use super::sparse_tests::{self, COLUMNS};
use super::target::{
    EmbeddingRows, ExpertLayer, Forward, RecurrentLayer, SparseLayer, TargetLayer, TokenMixer,
    Vectors,
};
use super::{LATENT_WORDS, NANO, STREAM_WORDS, refused};
use crate::kernels::program::{Dispatch, Program};
use std::io;
use std::ops::Range;
use tenta_execution_artifact::{NEMOCHONK_EXPERTS, nemochonk_branches};
use tenta_schedule::nemochonk::{expert_route, read_streams, routed_output, write_streams};
use tenta_tensor_parallel::nemochonk::target_sparse_row;
use tenta_tensor_parallel::partition::{block_slice, slice_compact_row, slice_positions};

/// The address of a lane table. No program of the checked memory reads one.
const MAP: u64 = 1 << 20;
/// Rows of the made-up embeddings.
const TOKENS: usize = 4;
/// Tile records of a card's table.
const RECORDS: usize = 128;

struct Card {
    desk: Desk,
    /// The recurrent planes, where the card steps heads.
    planes: u64,
    /// The keys and the values of all sparse layers.
    seat: [u64; 2],
    flight: Option<Vec<Dispatch>>,
}

/// Cards over one checked memory. A plan runs as soon as it is submitted or only once it is waited for, so a step that
/// needs either is found out. The host may touch no input of a card with a plan in flight.
struct Bench {
    memory: Memory,
    cards: Vec<Card>,
    late: bool,
    /// The words the last call of [`Cards::results`] answered with.
    left: Vec<Vec<f32>>,
    /// How many submissions, and how many waits, succeed before one fails.
    submits: usize,
    waits: usize,
}

impl Bench {
    fn over(cards: usize) -> Self {
        let mut memory = Memory::default();
        let cards = (0..cards).map(|_| {
            let input = memory.space("input", NANO_CHOSEN_POSITIONS + STEP_INPUT);
            memory.host_bits(input, 0..NANO_CHOSEN_POSITIONS as u32);
            let buffers = BlockBuffers {
                input,
                hidden: memory.space("hidden", HIDDEN_WORDS),
                results: memory.space("staged", STEP_RESULTS),
            };
            let host = memory.space("host", LANDED_WORDS);
            memory.host_bits(past(host, FAULT), [0]);
            Card {
                desk: Desk {
                    buffers,
                    host,
                    table: memory.space("table", RECORDS * TILE_RECORD),
                },
                planes: 0,
                seat: [0; 2],
                flight: None,
            }
        });
        let cards = cards.collect();
        Self {
            memory,
            cards,
            late: false,
            left: Vec::new(),
            submits: usize::MAX,
            waits: usize::MAX,
        }
    }
    fn idle(&self) -> bool {
        self.cards.iter().all(|card| card.flight.is_none())
    }
    /// A card the host may write to.
    fn at_rest(&self, rank: usize) -> &Card {
        let card = &self.cards[rank];
        assert!(card.flight.is_none(), "card {rank} runs a plan");
        card
    }
}

/// Counts one call down. The call that finds nothing left fails.
fn counted(left: &mut usize, what: &str) -> io::Result<()> {
    *left = left.checked_sub(1).ok_or_else(|| refused(what))?;
    Ok(())
}

impl Cards for Bench {
    fn record(&mut self, rank: usize, records: &[u8]) -> io::Result<()> {
        let table = self.at_rest(rank).desk.table;
        let words = records.as_chunks::<4>().0.iter();
        let words = words.map(|&word| u32::from_le_bytes(word));
        self.memory.host_bits(table, words);
        Ok(())
    }
    fn write(&mut self, rank: usize, word: usize, row: &[f32]) -> io::Result<()> {
        let input = self.at_rest(rank).desk.buffers.input;
        self.memory
            .host(past(input, NANO_CHOSEN_POSITIONS + word), row);
        Ok(())
    }
    fn plane(&mut self, rank: usize, word: usize, row: &[f32]) -> io::Result<()> {
        let planes = self.at_rest(rank).planes;
        self.memory.host(past(planes, word), row);
        Ok(())
    }
    fn note(&mut self, rank: usize, word: usize, words: &[u32]) -> io::Result<()> {
        let hidden = self.at_rest(rank).desk.buffers.hidden;
        self.memory
            .host_bits(past(hidden, word), words.iter().copied());
        Ok(())
    }
    fn keep(
        &mut self,
        layer: &SparseLayer,
        (position, window): (usize, usize),
        codes: &[u8; 640],
    ) -> io::Result<()> {
        let (rank, row) = layer.place(position, window)?;
        let planes = self.at_rest(rank).seat;
        for (plane, codes) in planes.into_iter().zip(codes.chunks(COLUMNS)) {
            self.memory
                .host_codes(plane + (row * COLUMNS) as u64, codes);
        }
        self.at_rest(self.cards.len() - 1);
        let row = layer.index + (position * NANO_INDEX_COLUMNS) as u64;
        self.memory.host_codes(row, &codes[2 * COLUMNS..]);
        Ok(())
    }
    fn faulted(&mut self, rank: usize) -> io::Result<bool> {
        let fault = past(self.at_rest(rank).desk.host, FAULT);
        Ok(self.memory.load(fault, 1)[0].to_bits() != 0)
    }
    fn submit(&mut self, rank: usize, plan: &[Dispatch]) -> io::Result<()> {
        self.at_rest(rank);
        counted(&mut self.submits, "a made-up refusal")?;
        if !self.late {
            self.memory.run(plan);
        }
        self.cards[rank].flight = Some(plan.to_vec());
        Ok(())
    }
    fn land(&mut self, rank: usize, plan: &[Dispatch]) -> io::Result<()> {
        let flight = self.cards[rank].flight.take();
        assert_eq!(flight.map(|flight| flight.len()), Some(plan.len()));
        if self.late {
            self.memory.run(plan);
        }
        counted(&mut self.waits, "a made-up fault")
    }
    fn results(&mut self, spans: &[Range<usize>]) -> io::Result<Vec<&[f32]>> {
        assert_eq!(spans.len(), self.cards.len());
        self.left.clear();
        for (card, span) in self.cards.iter().zip(spans) {
            assert!(span.is_empty() || card.flight.is_none());
            self.left.push(if span.is_empty() {
                Vec::new()
            } else {
                self.memory
                    .load(past(card.desk.host, span.start), span.len())
            });
        }
        Ok(self.left.iter().map(Vec::as_slice).collect())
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
    embedding: EmbeddingRows,
    output: ProductMatrix,
    lone: Lone,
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
        let mut bench = Bench::over(spread.cards);
        for (rank, card) in bench.cards.iter_mut().enumerate() {
            let rows = 8 * slice_positions(window, rank, spread.cards);
            card.seat = [(); 2].map(|()| bench.memory.space("seat", rows * COLUMNS / 4));
        }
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
                for (rank, card) in bench.cards.iter().enumerate() {
                    let (owner, first) =
                        target_sparse_row(id, rank * 16, window, spread.cards).unwrap();
                    assert_eq!(owner, rank);
                    let own = [(); 2]
                        .map(|()| codes(slice_positions(window, rank, spread.cards) * COLUMNS));
                    let [keys, values] = card.seat.map(|plane| plane + (first * COLUMNS) as u64);
                    bench.memory.host_codes(keys, &own[0]);
                    bench.memory.host_codes(values, &own[1]);
                    homes.push(Some(SparseHome { keys, values }));
                    stored.push(own);
                }
                let own = codes(window.next_multiple_of(128) * NANO_INDEX_COLUMNS);
                let address = bench.memory.space("index", own.len() / 4);
                bench.memory.host_codes(address, &own);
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
                let homes = homes(
                    &mut bench.memory,
                    &matrices,
                    (&taps, &gain),
                    spread.stepping,
                );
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
        // The planes of a card serve all its layers.
        let heads = layers.iter().find_map(|layer| match &layer.attention {
            TokenMixer::Recurrent(layer) => {
                let heads = layer.homes.iter().map(|home| home.heads.clone());
                Some(heads.collect::<Vec<_>>())
            }
            TokenMixer::Sparse(_) => None,
        });
        for (card, heads) in bench.cards.iter_mut().zip(heads.unwrap_or_default()) {
            let planes = HeadPlanes::of(&heads);
            card.planes = bench.memory.space("planes", planes.words());
            bench
                .memory
                .host(past(card.planes, planes.ones), &[1.; 256]);
        }
        for layer in &mut layers {
            if let TokenMixer::Recurrent(layer) = &mut layer.attention {
                for (home, card) in layer.homes.iter_mut().zip(&bench.cards) {
                    home.planes = card.planes;
                }
            }
        }
        let head = &mut vectors[NANO.layers];
        head.insert("hc_head_read.weight".to_owned(), noise.row(3, 1.));
        head.insert("output_norm.weight".to_owned(), noise.row(STREAM_WORDS, 1.));
        let mut output = matrix(0, NANO.vocabulary, STREAM_WORDS, 4099);
        if spread.code == 14 {
            output = ProductMatrix {
                storage: Q5_HEAD,
                map: MAP,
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
        let address = bench.memory.space("embeddings", embeddings.len());
        bench.memory.host(address, &embeddings);
        let desks = bench.cards.iter().map(|card| card.desk).collect();
        let lone = Lone::of(&layers, desks, &readout).unwrap();
        Self {
            bench,
            layers,
            vectors,
            embeddings,
            embedding: EmbeddingRows {
                address,
                stride: STREAM_WORDS * 4,
                decoder: StoredRowDecoder::of(0).unwrap().unwrap(),
            },
            output,
            lone,
            known,
            window,
        }
    }

    fn step(&mut self, token: usize, position: usize) -> io::Result<Vec<f32>> {
        let model = Model {
            layers: &self.layers,
            vectors: &self.vectors,
            embedding: &self.embedding,
            lone: &self.lone,
        };
        step(
            &mut self.bench,
            model,
            token as u32,
            (position, self.window),
        )
    }

    /// The same step from the definitions, one operator behind the other.
    fn defined(&mut self, token: usize, position: usize) -> Vec<f32> {
        let ranks = self.bench.cards.len();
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
        assert!(self.bench.idle());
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

/// Two steps from `first` on, the first over eager cards and the second over late ones.
fn steps(spread: Spread, first: usize) {
    let window = (first + 2).next_multiple_of(48);
    let mut world = World::of(&LAYERS, spread, window);
    for (turn, late) in [false, true].into_iter().enumerate() {
        world.bench.late = late;
        let (token, position) = (3 - turn, first + turn);
        let row = world.step(token, position).unwrap();
        let want = world.defined(token, position);
        assert_eq!(row.len(), NANO.vocabulary);
        assert!(same(&row, &want), "position {position}, late {late}");
        world.check();
    }
}

#[test]
fn a_step_on_one_card_follows_the_definition() {
    steps(ALONE, 0);
}

/// The engine's usual start: both cards have half of the experts, of the heads and of the readout. The first step still
/// attends to every position, and the second asks the index for as many.
#[test]
fn a_step_on_two_cards_follows_the_definition() {
    let spread = Spread {
        cards: 2,
        stepping: 2,
        owner: |expert| expert / 256,
        halves: true,
        code: 14,
    };
    steps(spread, NANO_CHOSEN_POSITIONS - 1);
}

/// The heads stay on the first card, which has no room for a second part of them either.
#[test]
fn a_step_with_the_heads_on_one_card_follows_the_definition() {
    let spread = Spread {
        cards: 2,
        stepping: 1,
        owner: |expert| expert % 2,
        halves: true,
        code: 0,
    };
    steps(spread, 15);
}

/// Every pick lies on one card, which is not the first, and the heads lie on all three.
#[test]
fn a_step_with_all_picks_on_the_last_card_follows_the_definition() {
    let spread = Spread {
        cards: 3,
        stepping: 3,
        owner: |_| 2,
        halves: false,
        code: 0,
    };
    steps(spread, 31);
}

/// The first card runs every pick, so another card takes the shared pair and has nothing else.
#[test]
fn a_step_with_all_picks_on_the_first_card_follows_the_definition() {
    let spread = Spread {
        cards: 3,
        stepping: 1,
        owner: |_| 0,
        halves: true,
        code: 14,
    };
    steps(spread, 47);
}

/// Whichever submission or wait fails, the step answers with that failure and leaves no plan in flight.
#[test]
fn a_failed_step_leaves_no_plan_in_flight() {
    let spread = Spread {
        cards: 2,
        stepping: 2,
        owner: |expert| expert % 2,
        halves: true,
        code: 0,
    };
    for left in [0, 1, 4, 8, 13] {
        for fault in [false, true] {
            let mut world = World::of(&[0, 3], spread, 48);
            world.bench.late = fault;
            let (failing, reason) = if fault {
                (&mut world.bench.waits, "a made-up fault")
            } else {
                (&mut world.bench.submits, "a made-up refusal")
            };
            *failing = left;
            let error = world.step(1, 16).unwrap_err().to_string();
            assert!(error.contains(reason), "{left}: {error}");
            assert!(world.bench.idle(), "{left}: {error}");
        }
    }
}

/// A choice that met a score with no number answers no step, and off a pair of cards there is none.
#[test]
fn a_choice_of_no_number_is_refused() {
    let spread = |cards: usize| Spread {
        cards,
        stepping: cards,
        owner: |_| 0,
        halves: true,
        code: 0,
    };
    let mut world = World::of(&[3], spread(2), NANO_CHOSEN_POSITIONS + 16);
    let far = world.bench.cards[1].desk;
    world.bench.memory.host_bits(past(far.host, FAULT), [1]);
    // A list is copied to the end of its room, and the engine's buffers start zeroed.
    let zeros = vec![0.; STEP_RESULTS];
    world.bench.memory.host(far.buffers.results, &zeros);
    let error = world
        .step(1, NANO_CHOSEN_POSITIONS)
        .unwrap_err()
        .to_string();
    assert!(error.contains("no number") && world.bench.idle(), "{error}");
    let mut world = World::of(&[3], spread(3), NANO_CHOSEN_POSITIONS + 16);
    let error = world
        .step(1, NANO_CHOSEN_POSITIONS)
        .unwrap_err()
        .to_string();
    assert!(error.contains("pair of cards"), "{error}");
}

/// The packets of the whole target stay below the host memory they are priced at, on any cards.
#[test]
fn the_packets_of_every_layer_stay_below_their_price() {
    let ids = (0..NANO.layers).collect::<Vec<_>>();
    for cards in 1..=3 {
        let spread = Spread {
            cards,
            stepping: cards,
            owner: |_| 0,
            halves: cards > 1,
            code: 14,
        };
        let world = World::of(&ids, spread, 48);
        let bytes = world.lone.bytes();
        assert!((1..=PLAN_BYTES * cards as u64).contains(&bytes), "{bytes}");
    }
}

/// A lone row takes tiles where its type is faster in them, all of them over the same record, and the one-row program
/// elsewhere.
#[test]
fn a_lone_row_names_one_record() {
    for storage in TILE_STORAGES.into_iter().chain([Q5_HEAD]) {
        let matrix = ProductMatrix {
            storage,
            map: if storage.indexed() { MAP } else { 0 },
            ..matrix(0, 256, 4096, 12)
        };
        let product = Product {
            matrix,
            input: 1 << 30,
            output: 1 << 31,
        };
        for activated in [false, true] {
            let packet = lone_product(1 << 29, product, activated).unwrap();
            if matches!(storage.code, 13 | 14) {
                assert_eq!(packet.program, Program::NanoProduct);
                assert_eq!(packet.workgroups, 256);
                let kind = 16 | (u64::from(storage.code) << 32) | (u64::from(activated) << 63);
                let places = [(0, 48), (8, 1 << 30), (16, 1 << 31), (24, kind), (32, MAP)];
                assert_eq!(packet.arguments, places);
                continue;
            }
            let mut sheet = Sheet::at(1 << 29);
            let tile = narrow_products(&mut sheet, &[product], activated)
                .unwrap()
                .unwrap();
            assert_eq!(packet.program, tile.program);
            assert_eq!(packet.workgroups, tile.workgroups);
            assert_eq!(packet.arguments, tile.arguments);
            assert_eq!(sheet.words(), LONE_RECORD);
        }
    }
    assert_eq!(Sheet::lone(0).words(), LONE_RECORD);
}
