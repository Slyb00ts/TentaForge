// =============================================================================
// File: head_device_tests.rs
// Description: The programs of NemoChonk's own prediction head against their host definitions bit for bit, a published head against the head's definition, and how long a draft takes.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::head_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::coarse::{COPY_BYTES, Vocabulary};
use super::drafts::{PassRow, form_of, halves, sight};
use super::head::{
    HeadBench, HeadLayer, HeadPlanes, MOST_ANSWERED, MOST_READ, PASSES, READS, TURNS, joined_rows,
};
use super::host::{IndexNorm, StoredRowDecoder};
use super::matrix_device_tests::{activations, floats, read, runner};
use super::plan::{ProductMatrix, TileStorage, copied_quads};
use super::plan_tests::Noise;
use super::rows::READ_BEHIND;
use super::script::Room;
use super::seats::{BLOCK_POSITIONS, CacheBlock, ENTRY_BYTES, HeadHomes};
use super::sparse::{INDEX_WORDS, NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS};
use super::sparse_tests::{COLUMNS, attended, choice, folded, normed, score, wide};
use super::step::embeds;
use super::target::EmbeddingRows;
use super::{LATENT_WORDS, NANO, PAIR_WORDS, STREAM_WORDS};
use crate::kernels::program::Dispatch;
use crate::kernels::qwen::DispatchRunner;
use crate::kernels::schedule::CHAIN_SOURCE_NONE;
use crate::kernels::selection::{SELECTION_PAGE_BYTES, SELECTION_PAGES, SelectionBuffer};
use crate::memory::MemoryBuffer;
use std::cell::Cell;
use std::time::Instant;
use tenta_execution_artifact::{
    NANO_MTP_TENSORS, NEMOCHONK_EXPERTS, NanoMtpHead, nano_mtp_tensor_name,
};
use tenta_numerics::nano_cache::read_target;
use tenta_quant::coarse_rows;
use tenta_reference::gguf::ReferenceGguf;
use tenta_schedule::nemochonk::{expert_route, mtp_hidden, routed_output};
use tenta_tensor_parallel::partition::GRID_BLOCK_POSITIONS;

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

/// An entry of a row, of which the head's own program reads the first word.
fn entry_of(words: [u64; ENTRY_BYTES / 8]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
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
    let entries = (0..rows).flat_map(|row| entry_of([before(row), 0, 0, 0]));
    let entries = on_card(&runner, &entries.collect::<Vec<_>>());
    let to = plane(&runner, rows * 2 * STREAM_WORDS * 4);
    let packet = |first: usize, count: usize| {
        let embeddings = on[0].va() + (first * STREAM_WORDS * 4) as u64;
        let entries = entries.va() + (first * ENTRY_BYTES) as u64;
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
    /// The head's part of the blocks, and how many of them each seat has: its first ones, every seat's behind each other but
    /// in falling order.
    blocks: MemoryBuffer,
    each: usize,
    lists: MemoryBuffer,
    faults: MemoryBuffer,
    picks: SelectionBuffer,
    /// How many rows of each seat the head has stored.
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
    fn open(seats: usize, window: usize) -> Self {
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
        let Room { kept, scratch } = HeadPlanes::at(Room::default(), window).bytes;
        println!("a pass keeps {kept} bytes and takes {scratch} of the scratch");
        let kept = runner.allocate_device(kept).unwrap();
        let scratch = runner.allocate_device(scratch).unwrap();
        let room = Room {
            kept: kept.va(),
            scratch: scratch.va(),
        };
        let planes = HeadPlanes::at(room, window);
        assert!(window.is_multiple_of(4096), "whole words of the scores");
        let each = window / BLOCK_POSITIONS;
        let list = |seat: usize| (0..each).map(move |at| ((seat + 1) * each - 1 - at) as u32);
        let lists = (0..seats).flat_map(list).collect::<Vec<_>>();
        let pages = (SELECTION_PAGES * SELECTION_PAGE_BYTES) as u64;
        let mut rig = Self {
            blocks: plane(&runner, seats * each * CacheBlock::HEAD.bytes()),
            each,
            lists: on_card(&runner, &words_of(&lists)),
            faults: runner.allocate((PASSES * MOST_READ * 4) as u64).unwrap(),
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
    fn homes(&self) -> HeadHomes {
        let own = CacheBlock::HEAD;
        let at = |place: usize| self.blocks.va() + place as u64;
        HeadHomes {
            runs: [0, 1].map(|run| (at(own.keys(run)), at(own.values(run)))),
            index: at(own.index(0)),
        }
    }
    /// The entry of a row at a position of its seat.
    fn entry(&self, row: &PassRow) -> Vec<u8> {
        let homes = self.homes();
        let block = (row.seat + 1) * self.each - 1 - row.position / BLOCK_POSITIONS;
        let behind = (block * CacheBlock::HEAD.bytes()) as u64;
        let within = row.position % BLOCK_POSITIONS;
        let (run, place) = (within / GRID_BLOCK_POSITIONS, within % GRID_BLOCK_POSITIONS);
        entry_of([
            row.before,
            self.lists.va() + (row.seat * self.each * 4) as u64,
            homes.runs[run].0 + behind + (place * COLUMNS) as u64,
            homes.runs[0].0 + behind + (within * NANO_INDEX_COLUMNS) as u64,
        ])
    }
    /// The codes that the head has of the first `rows` positions of a seat, a row of 640 each.
    fn codes(&mut self, seat: usize, rows: usize) -> Vec<[u8; 640]> {
        let part = CacheBlock::HEAD;
        let all = read(
            &mut self.runner,
            &self.blocks,
            (seat + 1) * self.each * part.bytes(),
        );
        let row = |position: usize| {
            let block = (seat + 1) * self.each - 1 - position / BLOCK_POSITIONS;
            let within = position % BLOCK_POSITIONS;
            let (run, place) = (within / GRID_BLOCK_POSITIONS, within % GRID_BLOCK_POSITIONS);
            let mut row = [0; 640];
            let mut to = 0;
            for (first, bytes) in [
                (part.keys(run) + place * COLUMNS, COLUMNS),
                (part.values(run) + place * COLUMNS, COLUMNS),
                (
                    part.index(0) + within * NANO_INDEX_COLUMNS,
                    NANO_INDEX_COLUMNS,
                ),
            ] {
                let from = block * part.bytes() + first;
                row[to..to + bytes].copy_from_slice(&all[from..from + bytes]);
                to += bytes;
            }
            row
        };
        (0..rows).map(row).collect()
    }
    /// The packets of one pass, whose rows take the next positions of their seats.
    fn pass(&mut self, pass: usize, rows: &[Asked], answered: usize) -> Vec<Dispatch> {
        let mut places = vec![0; rows.len()];
        // The answered rows lie in front, but each is the last one of its seat.
        for at in (answered..rows.len()).chain(0..answered) {
            places[at] = self.taken[rows[at].seat];
            self.taken[rows[at].seat] += 1;
        }
        let rows = rows.iter().zip(places).map(|(row, position)| PassRow {
            seat: row.seat,
            position,
            token: row.token,
            before: row.before,
        });
        let rows = rows.collect::<Vec<_>>();
        let entries = rows.iter().flat_map(|row| self.entry(row));
        let entries = entries.collect::<Vec<_>>();
        let own = self.planes.turns[pass];
        let given = rows.iter().map(|row| match row.token {
            Ok(token) => (token, CHAIN_SOURCE_NONE),
            Err(source) => (0, source as u32),
        });
        let (ids, sources) = given.unzip::<_, _, Vec<_>, Vec<_>>();
        let words = |word: &dyn Fn(&PassRow) -> usize| {
            let words = rows[..answered].iter().map(|row| word(row) as u32);
            words_of(&words.collect::<Vec<_>>())
        };
        let visible = words(&|row| row.position + 1);
        let counts = [0, 1].map(|run| words(&|row| halves(row.position + 1)[run]));
        self.keep(own.entries, &entries);
        self.keep(own.visible, &visible);
        self.keep(own.counts[0], &counts[0]);
        self.keep(own.counts[1], &counts[1]);
        self.keep(own.ids, &words_of(&ids));
        self.keep(own.sources, &words_of(&sources));
        let page = pass % SELECTION_PAGES;
        if answered > 0 {
            self.picks.set_page(page).unwrap();
        }
        let bench = HeadBench {
            head: &self.head,
            planes: &self.planes,
            embedding: &self.embedding,
            vocabulary: &self.vocabulary,
            homes: self.homes(),
            page: self.picks.page_va(page),
            before: self.picks.page_va(1 - page),
            fault: self.faults.va() + (pass * MOST_READ * 4) as u64,
            slot: pass,
            form: form_of(pass, &rows, answered),
        };
        let mut written = bench.script().unwrap();
        for (address, bytes) in written.records {
            self.keep(address, &bytes);
        }
        let sight = |row| sight(&rows[..answered], row);
        written.script.set(sight).unwrap();
        written.script.plan
    }
    /// Stores rows of many seats, as a prompt's block does.
    fn store(&mut self, rows: &[Asked]) {
        for rows in rows.chunks(READS * MOST_READ) {
            let mut plan = Vec::new();
            for (pass, rows) in (TURNS..).zip(rows.chunks(MOST_READ)) {
                plan.extend(self.pass(pass, rows, 0));
            }
            self.runner.submit(&plan).unwrap();
        }
    }
    /// The words at an address of the card.
    fn words(&mut self, from: u64, words: usize) -> Vec<f32> {
        let host = self.runner.allocate((words * 4) as u64).unwrap();
        let copy = copied_quads(host.va(), from, words / 4).unwrap();
        self.runner.submit(&[copy]).unwrap();
        host.read_f32(0, words).unwrap()
    }
    /// The positions that the index chose for the first row of the last pass, which is one of `seat`, numbered in either run
    /// as [`choice`] numbers them. The card names the place of their keys behind those of the run in the first block.
    fn chosen(&mut self, seat: usize) -> [Vec<u32>; 2] {
        let last = (seat + 1) * self.each - 1;
        let place = |place: f32| {
            let place = place.to_bits() as usize;
            let of = CacheBlock::HEAD.bytes() / COLUMNS;
            let (block, within) = (last - place / of, place % of);
            assert!(within < GRID_BLOCK_POSITIONS, "{place} is no key");
            (block * GRID_BLOCK_POSITIONS + within) as u32
        };
        let lists = self.planes.chosen().expect("a window with an index");
        lists.map(|(list, count)| {
            let count = self.words(count, 4)[0].to_bits() as usize;
            let mut own = self.words(list, count.next_multiple_of(4));
            own.truncate(count);
            own.into_iter().map(place).collect()
        })
    }
    /// The pick of a row of the last pass.
    fn picked(&self, row: usize) -> u32 {
        self.picks.pick(row).unwrap().token
    }
}

/// The head by its definition, over the file's own rows in FP32 and the codes the card has of a seat.
struct Definition<'a> {
    file: &'a ReferenceGguf,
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
    /// The answer of the last of the rows that the card has these codes of, over the positions the card chose where it chose
    /// any. Beside it, how far the row's own codes lie from the definition's, and how far behind the last position of the
    /// definition's own choice the score of a chosen one lies at the most, over that score.
    fn answer(
        &self,
        runner: &mut DispatchRunner,
        codes: &[[u8; 640]],
        token: u32,
        before: &[f32],
        chosen: Option<&[Vec<u32>; 2]>,
    ) -> (Vec<f32>, f64, f64) {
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
        let index = ["indexer.attn_k", "indexer.attn_q_b", "indexer.proj"]
            .map(|name| self.own(&format!("{name}.weight")));
        let asking = ["weight", "bias"].map(|side| self.own(&format!("indexer.q_norm.{side}")));
        let [gains, bias] =
            ["weight", "bias"].map(|side| self.own(&format!("indexer.k_norm.{side}")));
        let stored = IndexNorm::checked(gains, bias).unwrap();
        // The positions of either run of the blocks behind each other.
        let run = |run: usize, from: usize| {
            let own = codes
                .chunks(GRID_BLOCK_POSITIONS)
                .skip(run)
                .step_by(2)
                .flatten();
            own.flat_map(|row| row[from..from + COLUMNS].to_vec())
                .collect::<Vec<_>>()
        };
        let runs = [0, 1].map(|own| [run(own, 0), run(own, COLUMNS)]);
        let (away, behind) = (Cell::new(0.), Cell::new(0.));
        let attend = |row: &[f32; STREAM_WORDS]| {
            let [own_index, asked, leaning] = &index;
            let [key, value, own] =
                [&key, &value, own_index].map(|weights| Self::times(weights, row));
            let host = stored.stored_row(&key, &value, &own).unwrap();
            let [card, host] = [codes.last().unwrap(), &host].map(|row| read_target(row).unwrap());
            away.set(apart(&card, &host));
            let question = Self::times(asked, &normed(row, &asking[0], &asking[1]));
            assert_eq!(question.len(), INDEX_WORDS);
            let leaning = Self::times(leaning, row);
            let scores =
                { codes.iter() }.map(|row| score(&question, &leaning, &row[2 * COLUMNS..]));
            let scores = scores.collect::<Vec<_>>();
            let own = choice(&scores);
            let lists = chosen.unwrap_or(&own);
            let score = |run: usize, at: u32| {
                let at = at as usize;
                f64::from(scores[at / 16 * 32 + run * 16 + at % 16])
            };
            let least = |lists: &[Vec<u32>; 2]| {
                let all = { [0, 1].iter() }
                    .flat_map(|&run| lists[run].iter().map(move |&at| score(run, at)));
                all.fold(f64::INFINITY, f64::min)
            };
            assert_eq!(
                [&own, lists].map(|lists| lists.iter().map(Vec::len).sum::<usize>()),
                [codes.len().min(NANO_CHOSEN_POSITIONS); 2]
            );
            behind.set((least(&own) - least(lists)) / least(&own).abs());
            let query = Self::times(&query, row);
            let sums = [0, 1].map(|own| {
                let [keys, values] = &runs[own];
                attended(&query, keys, values, &lists[own])
            });
            // A run of which the row sees nothing has no peak.
            let heads = folded(&sums[..if lists[1].is_empty() { 1 } else { 2 }]);
            Ok::<[f32; STREAM_WORDS], &str>(Self::times(&output, &heads).try_into().unwrap())
        };
        let reader = self;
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
        let answer = mtp_hidden(
            &embedding,
            before,
            gain,
            project,
            attend,
            experts,
            || "a word",
        )
        .unwrap()
        .to_vec();
        (answer, away.get(), behind.get())
    }
}

/// How far two rows lie apart, over the length of the second.
fn apart(card: &[f32], host: &[f32]) -> f64 {
    let far = card.iter().zip(host).map(|(a, b)| f64::from(a - b).powi(2));
    let long = host.iter().map(|b| f64::from(*b).powi(2));
    (far.sum::<f64>() / long.sum::<f64>()).sqrt()
}

/// The answers of a published head for a row behind a row, each over what the last one left, against the definition: behind
/// nothing, and behind more positions than a row attends to, where the head's index chooses.
#[test]
#[ignore = "runs on a card, over a published head"]
fn a_published_head_answers_as_its_definition() {
    assert_eq!(NEMOCHONK_EXPERTS, 512);
    let mut rig = Rig::open(2, 8192);
    let file = ReferenceGguf::open(tenta_test_models::path(HEAD)).unwrap();
    let host = Definition { file: &file };
    let mut noise = Noise(0x3a7e);
    for (seat, behind) in [(0, 0), (1, 5003)] {
        let none = rig.planes.none;
        let row = |noise: &mut Noise| Asked {
            seat,
            token: Ok((noise.next() % 100_000) as u32),
            before: none,
        };
        let rows = (0..behind).map(|_| row(&mut noise)).collect::<Vec<_>>();
        rig.store(&rows);
        let mut before = vec![0.; STREAM_WORDS];
        for (step, token) in [1_u32, 36, 3745, 69_242, 1322, 7435]
            .into_iter()
            .enumerate()
        {
            let from = if step == 0 {
                none
            } else {
                rig.planes.answer(0)
            };
            let row = Asked {
                seat,
                token: Ok(token),
                before: from,
            };
            let plan = rig.pass(0, &[row], 1);
            rig.runner.submit(&plan).unwrap();
            let answer = rig.words(rig.planes.row, STREAM_WORDS);
            let codes = rig.codes(seat, rig.taken[seat]);
            let chosen = (codes.len() > NANO_CHOSEN_POSITIONS).then(|| rig.chosen(seat));
            let (own, stored, late) =
                host.answer(&mut rig.runner, &codes, token, &before, chosen.as_ref());
            let far = apart(&answer, &own);
            println!(
                "behind {behind}, step {step}: {far:.2e} apart, its codes {stored:.2e}, its last choice {late:.2e} late, the pick {}",
                rig.picked(0)
            );
            // The index's coarse score orders the positions, so a late one may stand in for one the exact score names.
            assert!(
                far < 2e-2 && stored < 2e-2 && late < 0.25,
                "behind {behind}, step {step}: {far}, {stored}, {late}"
            );
            // The definition goes on from the card's row, so that no step adds to the distance of the one before it.
            before = answer;
        }
    }
}

/// Rows that a prompt's block stores have the codes they have alone, wherever they stand in it.
#[test]
#[ignore = "runs on a card, over a published head"]
fn stored_rows_have_the_codes_they_have_alone() {
    let mut rig = Rig::open(3, 4096);
    let mut noise = Noise(0x57e0);
    let rows = |seat: usize, noise: &mut Noise| {
        let none = rig.planes.none;
        let rows = (0..1100).map(|_| Asked {
            seat,
            token: Ok((noise.next() % 100_000) as u32),
            before: none,
        });
        rows.collect::<Vec<_>>()
    };
    let one = rows(0, &mut noise);
    let other = rows(1, &mut noise);
    let both = { one.iter().zip(&other) }.flat_map(|(one, other)| [*other, *one]);
    let both = both.collect::<Vec<_>>();
    rig.store(&both);
    for piece in one.chunks(37) {
        let alone = piece.iter().map(|row| Asked { seat: 2, ..*row });
        rig.store(&alone.collect::<Vec<_>>());
    }
    let [first, alone] = [0, 2].map(|seat| rig.codes(seat, one.len()));
    assert!(first == alone, "a row's codes follow from its neighbours");
}

/// How long a pass and a draft take, for rows that see so many positions.
#[test]
#[ignore = "a rate: runs on a card, over a published head"]
fn draft_rates() {
    let mut rig = Rig::open(MOST_ANSWERED, 1 << 15);
    let mut noise = Noise(0x7a5e);
    for filled in [64, NANO_CHOSEN_POSITIONS - TURNS, 8000, 32_000] {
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
                    "{rows} rows over {filled} positions, {depth} deep: {:.3} ms, the least {:.3}, {} packets",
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
        let mut rig = Rig::open(seats, 1 << 15);
        rig.taken.fill(29_000);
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

/// How long the head takes to store the rows of a prompt's blocks, in one submission each.
#[test]
#[ignore = "a rate: runs on a card, over a published head"]
fn store_rates() {
    let mut rig = Rig::open(1, 8192);
    for rows in [512, 1024, 2048, 4096] {
        let none = rig.planes.none;
        let block = vec![
            Asked {
                seat: 0,
                token: Ok(4711),
                before: none,
            };
            rows
        ];
        rig.taken.fill(0);
        let mut plan = Vec::new();
        for (pass, rows) in (TURNS..).zip(block.chunks(MOST_READ)) {
            plan.extend(rig.pass(pass, rows, 0));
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
            "{rows} rows stored: {:.3} ms, the least {:.3}, {} packets",
            took[took.len() / 2],
            took[0],
            plan.len()
        );
    }
}
