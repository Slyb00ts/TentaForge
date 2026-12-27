// =============================================================================
// File: head_device_tests.rs
// Description: The programs of NemoChonk's own prediction head against their host definitions bit for bit, a published head against the head's definition, and how long a draft takes.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::head_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::coarse::{COPY_BYTES, Vocabulary};
use super::head::{
    HEAD_ENTRY_BYTES, HeadBench, HeadForm, HeadLayer, HeadPlanes, MOST_ANSWERED, MOST_READ,
    RING_BYTES, RingAttention, TURNS, head_entry, joined_rows, stored_rows,
};
use super::host::StoredRowDecoder;
use super::matrix_device_tests::{activations, floats, read, runner};
use super::plan::{ProductMatrix, TileStorage, copied_quads};
use super::plan_tests::Noise;
use super::rows::{ExpertSums, READ_BEHIND};
use super::script::Room;
use super::sparse::{DOT_BYTES, HEADS, NANO_CHOSEN_POSITIONS, NANO_SUM_RUN};
use super::sparse_tests::{COLUMNS, folded, shares, wide};
use super::step::embeds;
use super::target::EmbeddingRows;
use super::{LATENT_WORDS, NANO, PAIR_WORDS, QUERY_WORDS, STREAM_WORDS};
use crate::kernels::program::Dispatch;
use crate::kernels::qwen::DispatchRunner;
use crate::kernels::schedule::CHAIN_SOURCE_NONE;
use crate::kernels::selection::{SELECTION_PAGE_BYTES, SELECTION_PAGES, SelectionBuffer};
use crate::memory::MemoryBuffer;
use std::cell::RefCell;
use std::time::Instant;
use tenta_execution_artifact::{
    NANO_MTP_TENSORS, NEMOCHONK_EXPERTS, NanoMtpHead, nano_mtp_tensor_name,
};
use tenta_numerics::nano_cache::{mtp_row, read_mtp};
use tenta_pool_runtime::head_drafts::AHEAD_ROWS;
use tenta_quant::coarse_rows;
use tenta_reference::gguf::ReferenceGguf;
use tenta_schedule::nemochonk::{expert_route, mtp_hidden, routed_output};

/// The published head beside the MXFP4 file, which also carries the embedding and the vocabulary matrix.
const HEAD: &str = "whole/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf";

fn on_card(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = plane(runner, bytes.len());
    buffer.write(0, bytes).unwrap();
    buffer
}

fn plane(runner: &DispatchRunner, bytes: usize) -> MemoryBuffer {
    let bytes = (bytes + READ_BEHIND) as u64;
    runner.allocate_device(bytes).unwrap()
}

fn bytes_of(words: &[f32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn words_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn same(what: &str, card: &[f32], host: &[f32]) {
    assert_eq!(card.len(), host.len(), "{what}");
    for (i, (a, b)) in card.iter().zip(host).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{what}: word {i} is {a}, not {b}");
    }
}

/// The bytes of a key or a value in the ring.
const HALVES: usize = 2 * COLUMNS;

/// What the ring keeps of a row, by the encoding of a whole position of the head.
fn halved(row: &[f32]) -> Vec<f32> {
    let mut position = [0.; 640];
    position[..COLUMNS].copy_from_slice(row);
    widened(&mtp_row(&position).unwrap()[..HALVES])
}

fn widened(halves: &[u8]) -> Vec<f32> {
    let mut position = [0; 1152];
    position[..HALVES].copy_from_slice(halves);
    read_mtp(&position).unwrap()[..COLUMNS].to_vec()
}

/// The definition of the attention over a ring: the sums, the peaks and the masses of the sixteen heads.
fn attended(
    query: &[f32],
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    own: usize,
) -> (Vec<f32>, Vec<f32>) {
    let ahead = |place: usize| (place + NANO_CHOSEN_POSITIONS - own - 1) % NANO_CHOSEN_POSITIONS;
    let (mut sums, mut marks) = (Vec::new(), Vec::new());
    for query in query.chunks(COLUMNS) {
        let chain = |(place, key): (usize, &Vec<f32>)| {
            if ahead(place) < AHEAD_ROWS {
                return -1e30;
            }
            let both = query.iter().zip(key);
            both.fold(0_f32, |sum, (q, k)| q.mul_add(*k, sum)) * 0.0625
        };
        let (shares, peak_and_mass) =
            shares(&keys.iter().enumerate().map(chain).collect::<Vec<_>>());
        marks.extend(peak_and_mass);
        let mut row = vec![0_f32; COLUMNS];
        for (values, shares) in values.chunks(NANO_SUM_RUN).zip(shares.chunks(NANO_SUM_RUN)) {
            let mut run = vec![0_f32; COLUMNS];
            for (value, share) in values.iter().zip(shares) {
                for (sum, value) in run.iter_mut().zip(value) {
                    *sum = share.mul_add(*value, *sum);
                }
            }
            row.iter_mut().zip(run).for_each(|(sum, run)| *sum += run);
        }
        sums.extend(row);
    }
    (sums, marks)
}

/// A ring takes the halves of its rows, and a row over the places it sees has the bits of the definition, alone and beside
/// rows of other rings that are filled further or less. It does not see the [`AHEAD_ROWS`] places after its own, where a draft that
/// was not taken has left its rows.
#[test]
#[ignore = "runs on a card"]
fn a_rings_programs_have_the_bits_of_the_host() {
    const FILLED: [usize; 9] = [1, 2, 63, 64, 65, 129, 1000, 2047, 2048];
    /// The place each row takes; the last one's ring has gone round.
    const OWN: [usize; 9] = [0, 1, 62, 63, 64, 128, 999, 2046, 2045];
    let mut runner = runner();
    let mut noise = Noise(0x51ed);
    let rings = plane(&runner, FILLED.len() * RING_BYTES);
    let ring = |seat: usize| rings.va() + (seat * RING_BYTES) as u64;
    let mut held = Vec::new();
    for (seat, filled) in FILLED.into_iter().enumerate() {
        let rows = [(); 2].map(|()| wide(&mut noise, filled * COLUMNS));
        let from = rows
            .each_ref()
            .map(|rows| on_card(&runner, &bytes_of(rows)));
        for first in (0..filled).step_by(MOST_READ) {
            let count = (filled - first).min(MOST_READ);
            let entries =
                (first..first + count).map(|place| head_entry(0, ring(seat), place).unwrap());
            let entries = on_card(&runner, &entries.flatten().collect::<Vec<_>>());
            let from = from
                .each_ref()
                .map(|from| from.va() + (first * COLUMNS * 4) as u64);
            let packet = stored_rows(from, entries.va(), count).unwrap();
            runner.submit(&[packet]).unwrap();
        }
        let halves = rows.map(|rows| rows.chunks(COLUMNS).map(halved).collect::<Vec<_>>());
        held.push(halves);
    }
    let bytes = read(&mut runner, &rings, FILLED.len() * RING_BYTES);
    for (seat, halves) in held.iter().enumerate() {
        for (side, rows) in halves.iter().enumerate() {
            for (place, row) in rows.iter().enumerate() {
                let at = seat * RING_BYTES + side * RING_BYTES / 2 + place * HALVES;
                let card = widened(&bytes[at..][..HALVES]);
                same(
                    &format!("seat {seat}, side {side}, place {place}"),
                    &card,
                    row,
                );
            }
        }
    }
    let queries = wide(&mut noise, FILLED.len() * QUERY_WORDS);
    let from = on_card(&runner, &bytes_of(&queries));
    let every = (0..FILLED.len()).collect::<Vec<_>>();
    let mut cases = every.iter().map(|&seat| vec![seat]).collect::<Vec<_>>();
    cases.extend([every, vec![3, 0, 8]]);
    for case in cases {
        let rows = case.len();
        let own = case
            .iter()
            .flat_map(|&seat| &queries[seat * QUERY_WORDS..][..QUERY_WORDS]);
        from_write(&mut runner, &from, &own.copied().collect::<Vec<_>>());
        let turned = plane(&runner, rows * QUERY_WORDS * 4);
        let entries = case
            .iter()
            .flat_map(|&seat| head_entry(0, ring(seat), OWN[seat]).unwrap());
        let entries = on_card(&runner, &entries.collect::<Vec<_>>());
        let counts = case
            .iter()
            .map(|&seat| FILLED[seat] as u32)
            .collect::<Vec<_>>();
        let seen = *counts.iter().max().unwrap() as usize;
        let counts = on_card(&runner, &words_of(&counts));
        let dots = plane(&runner, rows * DOT_BYTES);
        let runs = plane(
            &runner,
            rows * NANO_CHOSEN_POSITIONS / NANO_SUM_RUN * QUERY_WORDS * 4,
        );
        let values = plane(&runner, rows * ExpertSums::ROW_BYTES);
        let marks = plane(&runner, rows * ExpertSums::MARK_BYTES);
        let ring = RingAttention {
            queries: turned.va(),
            entries: entries.va(),
            counts: counts.va(),
            dots: dots.va(),
            runs: runs.va(),
            to: ExpertSums {
                values: values.va(),
                marks: marks.va(),
            },
            rows,
            seen,
        };
        let turn = super::sparse::turned(from.va(), turned.va(), (HEADS, COLUMNS), rows).unwrap();
        let mut plan = vec![turn];
        plan.extend(ring.packets().unwrap());
        runner.submit(&plan).unwrap();
        let sums = floats(&read(&mut runner, &values, rows * ExpertSums::ROW_BYTES));
        let peaks = floats(&read(&mut runner, &marks, rows * ExpertSums::MARK_BYTES));
        for (row, &seat) in case.iter().enumerate() {
            let query = &queries[seat * QUERY_WORDS..][..QUERY_WORDS];
            let [keys, values] = &held[seat];
            let host = attended(query, keys, values, OWN[seat]);
            let what = format!("row {row} of {case:?} over {} places", FILLED[seat]);
            same(&what, &peaks[row * 2 * HEADS..][..2 * HEADS], &host.1);
            same(&what, &sums[row * QUERY_WORDS..][..QUERY_WORDS], &host.0);
        }
    }
}

/// Writes rows of FP32 over a card buffer, through a copy.
fn from_write(runner: &mut DispatchRunner, to: &MemoryBuffer, words: &[f32]) {
    let from = on_card(runner, &bytes_of(words));
    let copy = copied_quads(to.va(), from.va(), words.len() / 4).unwrap();
    runner.submit(&[copy]).unwrap();
}

/// The normed embedding and the normed row before it, side by side. The card's root and reciprocal are not rounded the way
/// the host's are, so a word may be a few units in its last place off, but a row has the same bits in any launch.
#[test]
#[ignore = "runs on a card"]
fn joined_rows_are_the_normed_ones() {
    let mut runner = runner();
    let mut noise = Noise(0x10fe);
    let rows = 5;
    let gains = wide(&mut noise, 2 * STREAM_WORDS);
    let sides = [(); 2].map(|()| wide(&mut noise, rows * STREAM_WORDS));
    let on = sides
        .each_ref()
        .map(|side| on_card(&runner, &bytes_of(side)));
    let none = on_card(&runner, &vec![0; STREAM_WORDS * 4]);
    let gain = on_card(&runner, &bytes_of(&gains));
    let before = |row: usize| match row {
        2 => none.va(),
        _ => on[1].va() + (row * STREAM_WORDS * 4) as u64,
    };
    let entries = (0..rows).flat_map(|row| head_entry(before(row), 0, 0).unwrap());
    let entries = on_card(&runner, &entries.collect::<Vec<_>>());
    let to = plane(&runner, rows * 2 * STREAM_WORDS * 4);
    let packet = |first: usize, count: usize| {
        let embeddings = on[0].va() + (first * STREAM_WORDS * 4) as u64;
        let entries = entries.va() + (first * HEAD_ENTRY_BYTES) as u64;
        joined_rows(embeddings, entries, gain.va(), to.va(), count).unwrap()
    };
    let bytes = 2 * STREAM_WORDS * 4;
    runner.submit(&[packet(0, rows)]).unwrap();
    let together = floats(&read(&mut runner, &to, rows * bytes));
    for row in 0..rows {
        runner.submit(&[packet(row, 1)]).unwrap();
        let alone = floats(&read(&mut runner, &to, bytes));
        let card = &together[row * 2 * STREAM_WORDS..][..2 * STREAM_WORDS];
        same(&format!("row {row} alone"), &alone, card);
        for (side, card) in card.chunks(STREAM_WORDS).enumerate() {
            let zeros = vec![0.; STREAM_WORDS];
            let from = match (side, row) {
                (1, 2) => &zeros[..],
                _ => &sides[side][row * STREAM_WORDS..][..STREAM_WORDS],
            };
            let energy = from.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>();
            let scale = (energy / STREAM_WORDS as f64 + 1e-5).sqrt().recip();
            let gains = &gains[side * STREAM_WORDS..][..STREAM_WORDS];
            for (i, ((card, x), gain)) in card.iter().zip(from).zip(gains).enumerate() {
                let host = f64::from(*x) * scale * f64::from(*gain);
                let far = (f64::from(*card) - host).abs();
                assert!(
                    far <= host.abs() * 1e-6,
                    "row {row}, side {side}, word {i}: {card} for {host}"
                );
            }
        }
    }
}

/// The type of a tensor of the published head's file.
fn type_of(file: &ReferenceGguf, name: &str) -> u32 {
    let tensor = file.tensor(name).unwrap_or_else(|_| panic!("no {name}"));
    let own = tensor.byte_len / tensor.rows().unwrap() as u64;
    let columns = tensor.columns().unwrap() as u64;
    // the types a published head has
    let types = [(0, 4 * 32), (30, 2 * 32), (8, 34), (39, 17)];
    let own = types
        .into_iter()
        .find(|&(_, block)| columns / 32 * block == own);
    own.map(|(code, _)| code)
        .expect("a type of the published files")
}

fn whole(file: &ReferenceGguf, name: &str) -> Vec<u8> {
    let tensor = file.tensor(name).unwrap_or_else(|_| panic!("no {name}"));
    file.read_rows(tensor, 0, tensor.rows().unwrap()).unwrap()
}

/// The published head, its image in the memory of a card, and its file.
pub(super) fn published(runner: &DispatchRunner) -> (NanoMtpHead, MemoryBuffer, ReferenceGguf) {
    let file = ReferenceGguf::open(tenta_test_models::path(HEAD)).expect("the head's file");
    let types = NANO_MTP_TENSORS.map(|(name, _)| type_of(&file, &nano_mtp_tensor_name(name)));
    let own = NanoMtpHead::of(types).unwrap();
    let mut image = runner.allocate_device(own.image_bytes()).unwrap();
    for (name, offset, _) in own.tensors() {
        image
            .write(offset as usize, &whole(&file, &nano_mtp_tensor_name(name)))
            .unwrap();
    }
    (own, image, file)
}

/// A published head on the first card, with the embedding and the vocabulary matrix its file carries.
struct Rig {
    runner: DispatchRunner,
    head: HeadLayer,
    embedding: EmbeddingRows,
    vocabulary: Vocabulary,
    planes: HeadPlanes,
    kept: MemoryBuffer,
    rings: MemoryBuffer,
    faults: MemoryBuffer,
    picks: SelectionBuffer,
    /// How many rows each ring has taken.
    taken: Vec<usize>,
    _held: Vec<MemoryBuffer>,
}

/// A row of a pass: its seat, its token (or the row of the pass before whose pick it is), and the address of the row before.
#[derive(Clone, Copy)]
struct Asked {
    seat: usize,
    token: Result<u32, usize>,
    before: u64,
}

impl Rig {
    fn open(seats: usize) -> Self {
        let runner = runner();
        let (own, image, file) = published(&runner);
        let whole = |name: &str| whole(&file, name);
        let code = |name: &str| type_of(&file, name);
        let head = HeadLayer::of(&own, image.va(), 0).unwrap();
        let table = on_card(&runner, &whole("token_embd.weight"));
        let output = whole("output.weight");
        let vocabulary = on_card(&runner, &output);
        let stored_as = code("output.weight");
        let decoder = StoredRowDecoder::of(stored_as).unwrap().unwrap();
        let mut copy = vec![0; COPY_BYTES];
        let stride = output.len() / NANO.vocabulary;
        let decode =
            |row: usize, out: &mut [f32]| decoder.decode(&output[row * stride..][..stride], out);
        let began = Instant::now();
        coarse_rows::lay([NANO.vocabulary, STREAM_WORDS], decode, &mut copy).unwrap();
        println!(
            "the coarse copy took {:.2} s",
            began.elapsed().as_secs_f64()
        );
        let copy = on_card(&runner, &copy);
        let stored = code("token_embd.weight");
        let embedding = EmbeddingRows {
            address: table.va(),
            stride: file.tensor("token_embd.weight").unwrap().byte_len as usize / NANO.vocabulary,
            decoder: StoredRowDecoder::of(stored).unwrap().unwrap(),
            program: embeds(stored),
        };
        let readout = ProductMatrix {
            rank: 0,
            rows: NANO.vocabulary,
            columns: STREAM_WORDS,
            weights: vocabulary.va(),
            map: 0,
            storage: TileStorage::of(stored_as).unwrap(),
            skipped: 0,
        };
        let table_of = Vocabulary::of(&[readout], copy.va()).unwrap();
        let Room { kept, scratch } = HeadPlanes::at(Room::default()).bytes;
        println!("a pass keeps {kept} bytes and takes {scratch} of the scratch");
        let kept = runner.allocate_device(kept).unwrap();
        let scratch = runner.allocate_device(scratch).unwrap();
        let planes = HeadPlanes::at(Room {
            kept: kept.va(),
            scratch: scratch.va(),
        });
        let pages = (SELECTION_PAGES * SELECTION_PAGE_BYTES) as u64;
        let mut rig = Self {
            rings: plane(&runner, seats * RING_BYTES),
            faults: runner.allocate((MOST_READ * 4) as u64).unwrap(),
            picks: SelectionBuffer::new(runner.allocate(pages).unwrap()).unwrap(),
            taken: vec![0; seats],
            runner,
            embedding,
            vocabulary: table_of,
            planes,
            kept,
            _held: vec![image, table, vocabulary, copy, scratch],
            head,
        };
        for (address, bytes) in rig.planes.constants(&rig.head) {
            rig.keep(address, &bytes);
        }
        rig
    }
    fn keep(&mut self, address: u64, bytes: &[u8]) {
        let at = (address - self.kept.va()) as usize;
        self.kept.write(at, bytes).unwrap();
    }
    /// The packets of one pass of a draft, whose rows take the next places of their rings.
    fn pass(&mut self, turn: usize, rows: &[Asked], answered: usize) -> Vec<Dispatch> {
        let mut entries = Vec::new();
        let mut places = vec![0; rows.len()];
        // The answered rows lie in front, but each is the last one of its seat.
        for at in (answered..rows.len()).chain(0..answered) {
            places[at] = self.taken[rows[at].seat];
            self.taken[rows[at].seat] += 1;
        }
        for (row, place) in rows.iter().zip(&places) {
            let ring = self.rings.va() + (row.seat * RING_BYTES) as u64;
            entries.extend(head_entry(row.before, ring, place % NANO_CHOSEN_POSITIONS).unwrap());
        }
        let seen = places
            .iter()
            .map(|place| (place + 1).min(NANO_CHOSEN_POSITIONS) as u32);
        let seen = seen.collect::<Vec<_>>();
        let own = self.planes.turns[turn];
        let given = rows.iter().map(|row| match row.token {
            Ok(token) => (token, CHAIN_SOURCE_NONE),
            Err(source) => (0, source as u32),
        });
        let (ids, sources) = given.unzip::<_, _, Vec<_>, Vec<_>>();
        self.keep(own.entries, &entries);
        self.keep(own.counts, &words_of(&seen));
        self.keep(own.ids, &words_of(&ids));
        self.keep(own.sources, &words_of(&sources));
        let page = turn % SELECTION_PAGES;
        self.picks.set_page(page).unwrap();
        let bench = HeadBench {
            head: &self.head,
            planes: &self.planes,
            embedding: &self.embedding,
            vocabulary: &self.vocabulary,
            page: self.picks.page_va(page),
            before: self.picks.page_va(1 - page),
            fault: self.faults.va(),
            slot: turn,
            form: HeadForm {
                turn,
                rows: rows.len(),
                answered,
                seen: *seen[..answered].iter().max().unwrap() as usize,
            },
        };
        let written = bench.script().unwrap();
        let plan = written.script.plan;
        for (address, bytes) in written.records {
            self.keep(address, &bytes);
        }
        plan
    }
    /// The words at an address of the card.
    fn words(&mut self, from: u64, words: usize) -> Vec<f32> {
        let host = self.runner.allocate((words * 4) as u64).unwrap();
        let copy = copied_quads(host.va(), from, words / 4).unwrap();
        self.runner.submit(&[copy]).unwrap();
        host.read_f32(0, words).unwrap()
    }
    /// The pick of a row of the last pass.
    fn picked(&self, row: usize) -> u32 {
        self.picks.pick(row).unwrap().token
    }
}

/// The head by its definition, over the file's own rows in FP32.
struct Definition<'a> {
    file: &'a ReferenceGguf,
    /// What the ring of the seat holds.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl Definition<'_> {
    fn rows(&self, name: &str, first: usize, count: usize) -> Vec<f32> {
        let tensor = self.file.tensor(name).unwrap();
        let columns = tensor.columns().unwrap();
        let bytes = self.file.read_rows(tensor, first, count).unwrap();
        let mut out = vec![0.; count * columns];
        let stride = bytes.len() / count;
        for (stored, row) in bytes.chunks(stride).zip(out.chunks_mut(columns)) {
            tensor.quantization.decode_row(stored, row).unwrap();
        }
        out
    }
    fn own(&self, name: &str) -> Vec<f32> {
        let name = nano_mtp_tensor_name(name);
        let count = self.file.tensor(&name).unwrap().rows().unwrap();
        self.rows(&name, 0, count)
    }
    fn times(weights: &[f32], x: &[f32]) -> Vec<f32> {
        let rows = weights.chunks(x.len());
        rows.map(|row| {
            let mut lanes = [0_f32; 16];
            for (w, x) in row.chunks(16).zip(x.chunks(16)) {
                for ((lane, w), x) in lanes.iter_mut().zip(w).zip(x) {
                    *lane = w.mul_add(*x, *lane);
                }
            }
            lanes.iter().sum()
        })
        .collect()
    }
    /// The answer of the next row of the seat.
    fn answer(&mut self, runner: &mut DispatchRunner, token: u32, before: &[f32]) -> Vec<f32> {
        let gains = [
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "attn_norm.weight",
            "ffn_pre_exp_norm.weight",
            "ffn_norm.weight",
            "nextn.shared_head_norm.weight",
        ]
        .map(|name| (name, self.own(name)));
        let gain = |name: &'static str| {
            let own = gains.iter().find(|own| own.0 == name);
            own.map(|own| own.1.as_slice()).ok_or("a gain")
        };
        let embedding = self.rows("token_embd.weight", token as usize, 1);
        let enter = self.own("nextn.eh_proj.weight");
        let [query, key, value, output] = ["attn_q", "attn_k", "attn_v", "attn_output"]
            .map(|name| self.own(&format!("{name}.weight")));
        let project = |joined: &[f32]| -> Result<[f32; STREAM_WORDS], &str> {
            Ok(Self::times(&enter, joined).try_into().unwrap())
        };
        let kept = RefCell::new((&mut self.keys, &mut self.values));
        let attend = |row: &[f32; STREAM_WORDS]| {
            let mut kept = kept.borrow_mut();
            let (keys, values) = &mut *kept;
            keys.push(halved(&Self::times(&key, row)));
            values.push(halved(&Self::times(&value, row)));
            let heads = folded(&[attended(
                &Self::times(&query, row),
                keys,
                values,
                keys.len() - 1,
            )]);
            Ok::<[f32; STREAM_WORDS], &str>(Self::times(&output, &heads).try_into().unwrap())
        };
        let file = self.file;
        let reader = Definition {
            file,
            keys: Vec::new(),
            values: Vec::new(),
        };
        let experts = |shared: &[f32; STREAM_WORDS], shortcut: &[f32; STREAM_WORDS]| {
            let scores = Self::times(&reader.own("ffn_gate_inp.weight"), shortcut);
            let (picks, weights) = expert_route(&scores, &reader.own("exp_probs_b.bias")).unwrap();
            let latent = Self::times(&reader.own("ffn_latent_down.weight"), shortcut);
            let mut through = |up: &[f32], down: &[f32], x: &[f32]| {
                Self::times(down, &activations(runner, &Self::times(up, x)))
            };
            let [up, down] =
                ["ffn_up_exps.weight", "ffn_down_exps.weight"].map(nano_mtp_tensor_name);
            let rows = picks.map(|expert| {
                let up = reader.rows(&up, expert * PAIR_WORDS, PAIR_WORDS);
                let down = reader.rows(&down, expert * LATENT_WORDS, LATENT_WORDS);
                through(&up, &down, &latent)
            });
            let shared = through(
                &reader.own("ffn_up_shexp.weight"),
                &reader.own("ffn_down_shexp.weight"),
                shared,
            );
            routed_output(
                &weights,
                &rows.each_ref().map(Vec::as_slice),
                &reader.own("ffn_routed_norm.weight"),
                &shared,
                |latent| Ok(Self::times(&reader.own("ffn_latent_up.weight"), latent)),
                || "a row",
            )
        };
        mtp_hidden(
            &embedding,
            before,
            gain,
            project,
            attend,
            experts,
            || "a word",
        )
        .unwrap()
        .to_vec()
    }
}

/// How far two rows lie apart, over the length of the second.
fn apart(card: &[f32], host: &[f32]) -> f64 {
    let far = card.iter().zip(host).map(|(a, b)| f64::from(a - b).powi(2));
    let long = host.iter().map(|b| f64::from(*b).powi(2));
    (far.sum::<f64>() / long.sum::<f64>()).sqrt()
}

/// The answers of a published head for a row behind a row, each over what the last one left, against the definition.
#[test]
#[ignore = "runs on a card, over a published head"]
fn a_published_head_answers_as_its_definition() {
    assert_eq!(NEMOCHONK_EXPERTS, 512);
    let mut rig = Rig::open(1);
    let file = ReferenceGguf::open(tenta_test_models::path(HEAD)).unwrap();
    let mut host = Definition {
        file: &file,
        keys: Vec::new(),
        values: Vec::new(),
    };
    let mut before = vec![0.; STREAM_WORDS];
    for (step, token) in [1_u32, 36, 3745, 69_242, 1322, 7435]
        .into_iter()
        .enumerate()
    {
        let from = if step == 0 {
            rig.planes.none
        } else {
            rig.planes.answer(0)
        };
        let row = Asked {
            seat: 0,
            token: Ok(token),
            before: from,
        };
        let plan = rig.pass(0, &[row], 1);
        rig.runner.submit(&plan).unwrap();
        let answer = rig.words(rig.planes.row, STREAM_WORDS);
        let own = host.answer(&mut rig.runner, token, &before);
        let far = apart(&answer, &own);
        println!("step {step}: {far:.2e} apart, the pick {}", rig.picked(0));
        assert!(far < 2e-2, "step {step}: {far}");
        // The definition goes on from the card's row, so that no step adds to the distance of the one before it.
        before = answer;
    }
}

/// How long a pass and a draft of three take, for rows that see as many places as a ring has.
#[test]
#[ignore = "a rate: runs on a card, over a published head"]
fn draft_rates() {
    let mut rig = Rig::open(MOST_ANSWERED);
    let mut noise = Noise(0x7a5e);
    for filled in [64, NANO_CHOSEN_POSITIONS] {
        for rows in [1, 2, 4, 8, 16, 32] {
            for depth in [1, TURNS] {
                rig.taken.fill(filled);
                let mut plan = Vec::new();
                for turn in 0..depth {
                    let asked = (0..rows).map(|seat| Asked {
                        seat,
                        token: if turn == 0 {
                            Ok((noise.next() % 100_000) as u32)
                        } else {
                            Err(seat)
                        },
                        before: if turn == 0 {
                            rig.planes.none
                        } else {
                            rig.planes.answer(seat)
                        },
                    });
                    let asked = asked.collect::<Vec<_>>();
                    plan.extend(rig.pass(turn, &asked, rows));
                }
                let mut took = (0..40)
                    .map(|_| {
                        let began = Instant::now();
                        rig.runner.submit(&plan).unwrap();
                        began.elapsed().as_secs_f64() * 1e3
                    })
                    .collect::<Vec<_>>();
                took.sort_by(f64::total_cmp);
                println!(
                    "{rows} rows over {filled} places, {depth} deep: {:.3} ms, the least {:.3}, {} packets",
                    took[took.len() / 2],
                    took[0],
                    plan.len()
                );
            }
        }
    }
}

/// How long a pass takes up to the end of each of its stages, for a lone seat and for several.
#[test]
#[ignore = "a rate: runs on a card, over a published head"]
fn stage_rates() {
    for seats in [1, 8, 32] {
        let mut rig = Rig::open(seats);
        rig.taken.fill(NANO_CHOSEN_POSITIONS);
        let rows = (0..seats).map(|seat| Asked {
            seat,
            token: Ok(4711),
            before: rig.planes.none,
        });
        let rows = rows.collect::<Vec<_>>();
        let plan = rig.pass(0, &rows, seats);
        println!("{seats} seats");
        let ends = (1..=plan.len()).filter(|&end| plan.get(end).is_none_or(|next| next.barrier));
        let mut before = 0.;
        for end in ends {
            let mut took = (0..40)
                .map(|_| {
                    let began = Instant::now();
                    rig.runner.submit(&plan[..end]).unwrap();
                    began.elapsed().as_secs_f64() * 1e6
                })
                .collect::<Vec<_>>();
            took.sort_by(f64::total_cmp);
            let middle = took[took.len() / 2];
            let last = plan[..end]
                .iter()
                .rposition(|packet| packet.barrier)
                .unwrap();
            let names = plan[last..end]
                .iter()
                .map(|packet| format!("{:?}", packet.program));
            let names = names.collect::<Vec<_>>().join(" ");
            println!("{middle:8.1} us, {:6.1} more: {names}", middle - before);
            before = middle;
        }
    }
}
