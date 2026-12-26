// =============================================================================
// File: coarse_device_tests.rs
// Description: The coarse pick of NemoChonk's own prediction head on a card: the candidates against their definition word for word, their scores and the pick against the stored rows, and how many tokens of the whole matrix it keeps.
// Example: cargo test --release -p tenta-backend-amd nemochonk::coarse_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::coarse::{CANDIDATES, COPY_BYTES, CoarsePick, CoarsePlanes, Vocabulary};
use super::host::StoredRowDecoder;
use super::matrix_device_tests::{floats, read, runner};
use super::plan::{ProductMatrix, TileStorage};
use super::plan_tests::Noise;
use super::rows::READ_BEHIND;
use super::script::Shelf;
use super::{NANO, STREAM_WORDS};
use crate::kernels::qwen::DispatchRunner;
use crate::kernels::selection::{PICK_RECORDS_OFFSET, SELECTION_PAGE_BYTES};
use crate::memory::MemoryBuffer;
use tenta_device::plugin::repr::GreedyPickRepr;
use tenta_quant::coarse_rows;

/// The first rows of the matrix's second and third part.
const CUTS: [usize; 2] = [128 * 500, 128 * 1500];

fn on_card(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let size = (bytes.len() + READ_BEHIND) as u64;
    let mut buffer = runner.allocate_device(size).unwrap();
    buffer.write(0, bytes).unwrap();
    buffer
}

/// An output matrix of a storage whose rows are noise.
struct Rig {
    runner: DispatchRunner,
    decoder: StoredRowDecoder,
    stored: Vec<u8>,
    stride: usize,
    copy: Vec<u8>,
    vocabulary: Vocabulary,
    planes: CoarsePlanes,
    first: u64,
    scratch: MemoryBuffer,
    page: MemoryBuffer,
    _held: [MemoryBuffer; 4],
}

impl Rig {
    fn open(code: u32) -> Self {
        let runner = runner();
        let storage = TileStorage::of(code).unwrap();
        let matrix = ProductMatrix {
            rank: 0,
            rows: 0,
            columns: STREAM_WORDS,
            weights: 0,
            map: 0,
            storage,
            skipped: 0,
        };
        let stride = matrix.stride();
        let mut noise = Noise(0xc0a5 + u64::from(code));
        let mut stored = Vec::with_capacity(NANO.vocabulary * stride + 8);
        while stored.len() < NANO.vocabulary * stride {
            stored.extend(noise.next().to_le_bytes());
        }
        stored.truncate(NANO.vocabulary * stride);
        // Steps near one, so that no row is far greater than the others.
        let (block, places): (usize, &[usize]) = match code {
            8 => (34, &[0]),
            13 => (176, &[0, 2]),
            _ => (210, &[208]),
        };
        for block in stored.chunks_exact_mut(block) {
            for &at in places {
                block[at + 1] = 0x38 | (block[at + 1] & 3);
            }
        }
        let decoder = StoredRowDecoder::of(code).unwrap().unwrap();
        let mut copy = vec![0; COPY_BYTES];
        let decode =
            |row: usize, out: &mut [f32]| decoder.decode(&stored[row * stride..][..stride], out);
        coarse_rows::lay([NANO.vocabulary, STREAM_WORDS], decode, &mut copy).unwrap();
        // The parts lie in memory in another order than their rows.
        let ranges = [0..CUTS[0], CUTS[0]..CUTS[1], CUTS[1]..NANO.vocabulary];
        let place = |at: usize| {
            let rows = ranges[at].clone();
            let buffer = on_card(&runner, &stored[rows.start * stride..rows.end * stride]);
            let part = ProductMatrix {
                rows: rows.len(),
                weights: buffer.va(),
                ..matrix
            };
            (part, buffer)
        };
        let [(third, c), (first, a), (second, b)] = [2, 0, 1].map(place);
        let on = on_card(&runner, &copy);
        let vocabulary = Vocabulary::of(&[first, second, third], on.va()).unwrap();
        let mut shelf = Shelf(0);
        CoarsePlanes::at(&mut shelf);
        let scratch = runner.allocate_device(shelf.0).unwrap();
        let page = runner.allocate(SELECTION_PAGE_BYTES as u64).unwrap();
        Self {
            planes: CoarsePlanes::at(&mut Shelf(scratch.va())),
            first: scratch.va(),
            runner,
            decoder,
            stored,
            stride,
            copy,
            vocabulary,
            scratch,
            page,
            _held: [a, b, c, on],
        }
    }
    fn weights(&self, row: usize) -> Vec<f32> {
        let mut out = vec![0.; STREAM_WORDS];
        let stored = &self.stored[row * self.stride..][..self.stride];
        self.decoder.decode(stored, &mut out).unwrap();
        out
    }
    /// The candidates, the scores and the record of every readout.
    fn picked(&mut self, readouts: &[Vec<f32>]) -> Vec<(Vec<u32>, Vec<f32>, GreedyPickRepr)> {
        let rows = readouts.len();
        let bytes = readouts
            .iter()
            .flatten()
            .flat_map(|word| word.to_le_bytes());
        let from = on_card(&self.runner, &bytes.collect::<Vec<_>>());
        let pick = CoarsePick {
            vocabulary: &self.vocabulary,
            planes: self.planes,
            readouts: from.va(),
            page: self.page.va(),
            rows,
        };
        self.runner.submit(&pick.stages().unwrap()).unwrap();
        let all = read(&mut self.runner, &self.scratch, self.scratch.size());
        let words = |plane: u64, row: usize| {
            let at = (plane - self.first) as usize + row * CANDIDATES * 4;
            all[at..][..CANDIDATES * 4].to_vec()
        };
        let own = (0..rows).map(|row| {
            let candidates = words(self.planes.candidates, row);
            let candidates = candidates.as_chunks::<4>().0.iter();
            let word = |at: usize| {
                self.page
                    .read_u32_volatile(PICK_RECORDS_OFFSET + row * 16 + at * 4)
                    .unwrap()
            };
            let record = GreedyPickRepr {
                token: word(0),
                candidates: word(1),
                value: word(2),
                reserved: word(3),
            };
            assert_eq!(self.page.read_u32_volatile(row * 4).unwrap(), record.token);
            (
                candidates.map(|word| u32::from_le_bytes(*word)).collect(),
                floats(&words(self.planes.scores, row)),
                record,
            )
        });
        own.collect()
    }
}

/// Over every storage a readout has the candidates of the definition, the scores of its stored rows, the best of them and its share,
/// alone and beside others, and from every part of the matrix.
#[test]
#[ignore = "runs on a card"]
fn a_pick_is_its_definitions() {
    for code in [8, 13, 14] {
        let mut rig = Rig::open(code);
        let mut noise = Noise(0x9e11);
        // More than one tile of readouts, the second one not full.
        let mut readouts = (0..21)
            .map(|_| noise.row(STREAM_WORDS, 1.))
            .collect::<Vec<_>>();
        // Four along a row of the matrix, in every part and at both sides of a cut, and one of which most codes are zero.
        let along = [7, CUTS[0] + 130, CUTS[1] - 1, CUTS[1]];
        for (readout, row) in readouts.iter_mut().zip(along) {
            let weights = rig.weights(row);
            let most = weights.iter().fold(0_f32, |most, own| most.max(own.abs()));
            for (own, weight) in readout.iter_mut().zip(weights) {
                *own = 0.05 * *own + weight / most;
            }
        }
        readouts[4].iter_mut().skip(1).for_each(|own| *own *= 1e-3);
        let together = rig.picked(&readouts);
        let known = std::thread::scope(|scope| {
            let copy = &rig.copy;
            let runs = readouts
                .iter()
                .map(|own| scope.spawn(|| coarse_rows::short_list(copy, STREAM_WORDS, own)));
            let runs = runs.collect::<Vec<_>>().into_iter();
            runs.map(|own| own.join().unwrap()).collect::<Vec<_>>()
        });
        for (row, ((candidates, scores, record), readout)) in
            together.iter().zip(&readouts).enumerate()
        {
            assert_eq!(*candidates, known[row], "type {code}, readout {row}");
            let mut far = 0_f64;
            let mut best = (f64::NEG_INFINITY, 0);
            for (&token, &score) in candidates.iter().zip(scores) {
                let weights = rig.weights(token as usize);
                let products = weights
                    .iter()
                    .zip(readout)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b));
                let (sum, size) = products.fold((0., 0.), |(sum, size): (f64, f64), own| {
                    (sum + own, size + own.abs())
                });
                far = far.max((sum - f64::from(score)).abs() / size);
                if sum > best.0 {
                    best = (sum, token);
                }
            }
            assert!(far < 1e-5, "type {code}, readout {row}: {far}");
            let most = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let place = scores.iter().position(|own| *own == most).unwrap();
            assert_eq!(
                (record.token, record.value),
                (candidates[place], most.to_bits())
            );
            assert_eq!(record.candidates, 1);
            let share = f64::from(f32::from_bits(record.reserved));
            let known = coarse_rows::share(scores);
            assert!(
                (share / known - 1.).abs() < coarse_rows::SHARE_BOUND,
                "type {code}, readout {row}: a share of {share}, {known} by its definition"
            );
            println!(
                "type {code}, readout {row}: {far:.1e} off, token {} for {}",
                record.token, best.1
            );
            if (6..=15).contains(&row) {
                continue;
            }
            let alone = rig.picked(&readouts[row..=row]);
            assert_eq!(alone[0].0, *candidates);
            assert!(
                alone[0]
                    .1
                    .iter()
                    .zip(scores)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert_eq!(alone[0].2, *record);
        }
        // Noise of `Q5_K` has hardly a negative weight, so its signs name no row.
        for (own, token) in together.iter().zip(along).filter(|_| code != 13) {
            assert_eq!(own.2.token as usize, token, "type {code}");
        }
        // Equal readouts name the lower ones of equal rows: of a readout of zeros every row is equal.
        let zeros = rig.picked(&[vec![0.; STREAM_WORDS]]);
        let first = (0..CANDIDATES as u32).map(|run| run * coarse_rows::RANKED as u32);
        assert!(zeros[0].0.iter().copied().eq(first));
        let none = rig.picked(&[vec![f32::NAN; STREAM_WORDS]]);
        assert_eq!(
            (none[0].2.token, none[0].2.candidates, none[0].2.reserved),
            (GreedyPickRepr::NONE_TOKEN, 0, 0)
        );
    }
}
