// =============================================================================
// File: device_tests.rs
// Description: The NemoChonk prompt engine on real cards: its tiles against the one-row product, and a loaded target's answer under every cut.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::host::{Blocks, StoredRowDecoder};
use super::matrix::lane_table;
use super::plan::{
    Product, ProductMatrix, STORAGES, Sheet, TileStorage, landed, lone_product, lone_runs, past,
    products,
};
use super::plan_tests::Noise;
use super::price::{NemochonkAllowance, NemochonkQuote, NemochonkSeats};
use super::target::{NemochonkTarget, NemochonkUpload};
use super::{BLOCK_ROWS, NANO};
use crate::discovery::Device;
use crate::kernels::program::Dispatch;
use crate::kernels::qwen::DispatchRunner;
use crate::memory::{MemoryBuffer, PoolLedger};
use crate::submit::NativeContext;
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};
use tenta_core_types::encoding_code::PLAN_FP8_E4M3;
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_device::plugin::repr::precision_role::{KV_CACHE_KEY, KV_CACHE_VALUE};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, COMPONENT_METADATA, NEMOCHONK_PROFILE_NAME,
    ResidentMetadataContext, resident_profiles,
};

fn runner(card: Device) -> DispatchRunner {
    let context = NativeContext::open(card).expect("a card");
    DispatchRunner::open_unprobed_on(context).expect("its queue")
}

/// A queue on every card.
pub(super) fn cards() -> Vec<DispatchRunner> {
    Device::present().into_iter().map(runner).collect()
}

/// What the cards have free, and two gibibytes of the host, whose token embeddings may be BF16.
pub(super) fn allowance(cards: &[DispatchRunner]) -> NemochonkAllowance {
    let free = cards.iter().map(|card| {
        let memory = card.context().device_memory().expect("the card's memory");
        let free = memory.card_free.unwrap_or(memory.kfd_available);
        free.min(memory.kfd_available)
    });
    NemochonkAllowance {
        cards: free.collect(),
        weights: None,
        host: 2 << 30,
    }
}

/// Rows of one made-up matrix, how many of them there are, and the token rows they are multiplied with.
const HEIGHT: usize = 36;
const MATRICES: usize = 3;
const SOURCES: usize = 16;

/// Any code bits, with scales and values that keep every sum a number. The smallest scales of MXFP4 make sums that
/// are no normal FP32 numbers.
pub(super) fn made_blocks(
    noise: &mut Noise,
    storage: TileStorage,
    bytes: usize,
    smallest: bool,
) -> Vec<u8> {
    let mut stored = (0..bytes).map(|_| noise.next() as u8).collect::<Vec<_>>();
    let small = |byte: &mut u8, size: u8| *byte = (*byte & 0x80) | size;
    for block in stored.chunks_exact_mut(storage.bytes) {
        match storage.code {
            0 => block
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .for_each(|v| small(&mut v[3], 0x3c)),
            30 => block
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .for_each(|v| small(&mut v[1], 0x3c)),
            39 if smallest => block[0] %= 3,
            39 => block[0] = 112 + block[0] % 16,
            14 => small(&mut block[209], 0x14),
            12 | 13 => [1, 3]
                .into_iter()
                .for_each(|at| small(&mut block[at], 0x14)),
            _ => small(&mut block[1], 0x14),
        }
    }
    stored
}

/// A tile of any program gives each of its rows the bits `NanoProduct` gives that row alone, for every type, and
/// writes nothing else.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_tile_has_the_bits_of_its_rows_alone() {
    let mut runner = runner(Device::First);
    let mut noise = Noise(0x9e37_79b9);
    let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
    let mut weights = runner.allocate_device(1 << 21).unwrap();
    let mut input = runner.allocate_device(1 << 20).unwrap();
    let mut staged = runner.allocate_device(1 << 16).unwrap();
    let mut table = runner.allocate_device(1 << 16).unwrap();
    let results = runner.allocate(1 << 16).unwrap();
    for storage in STORAGES.into_iter().filter(|storage| storage.tiled()) {
        let map = storage.indexed().then(|| {
            let lanes = tenta_quant::packed_lanes::compile(&registry, storage.code).unwrap();
            let mut map = runner.allocate_device(lanes.len() as u64).unwrap();
            map.write(0, &lanes).unwrap();
            map
        });
        for columns in [256, 768, 4096] {
            let matrix = |index: usize| {
                let one = ProductMatrix {
                    rank: 0,
                    rows: HEIGHT,
                    columns,
                    weights: 0,
                    map: map.as_ref().map_or(0, MemoryBuffer::va),
                    storage,
                    skipped: 0,
                };
                ProductMatrix {
                    weights: weights.va() + (index * HEIGHT * one.stride()) as u64,
                    ..one
                }
                .checked()
                .unwrap()
            };
            let all = std::array::from_fn::<_, MATRICES, _>(matrix);
            let smallest = storage.code == 39 && columns == 256;
            let bytes = MATRICES * HEIGHT * all[0].stride();
            weights
                .write(0, &made_blocks(&mut noise, storage, bytes, smallest))
                .unwrap();
            let x = (0..SOURCES * columns)
                .map(|_| (noise.next() % 4096) as f32 / 512. - 4.)
                .collect::<Vec<_>>();
            input.write_f32(0, &x).unwrap();
            // The matrices leave their rows one behind the other, or side by side as the runs of a card's heads do.
            for (counts, apart, beside) in [
                ([1, 8, 11], HEIGHT, false),
                ([5, 2, 7], HEIGHT + 8, false),
                ([3, 12, 6], HEIGHT, false),
                ([11, 9, 3], MATRICES * HEIGHT, true),
                ([16, 33, 24], HEIGHT, false),
                ([10, 13, 15], HEIGHT + 8, false),
            ] {
                let picks = (0..MATRICES)
                    .flat_map(|index| std::iter::repeat_n(index, counts[index]))
                    .map(|index| (index, noise.next() as usize % SOURCES))
                    .collect::<Vec<_>>();
                let mut places = (0..picks.len()).map(|i| i * apart).collect::<Vec<_>>();
                if beside {
                    let rows = counts.iter().enumerate();
                    places = rows
                        .flat_map(|(index, &count)| {
                            (0..count).map(move |row| row * apart + index * HEIGHT)
                        })
                        .collect();
                }
                let span = (picks.len() * apart).next_multiple_of(16);
                let (from, to) = (input.va(), staged.va());
                let list = |first: usize| {
                    picks
                        .iter()
                        .zip(&places)
                        .map(|(&(index, source), place)| Product {
                            matrix: all[index],
                            input: past(from, source * columns),
                            output: past(to, first + place),
                        })
                        .collect::<Vec<_>>()
                };
                for activated in [false, true] {
                    // A word nothing writes stays no number.
                    staged.write_f32(0, &vec![f32::NAN; 3 * span]).unwrap();
                    let single = list(0)
                        .into_iter()
                        .map(|product| lone_product(product, activated).unwrap())
                        .collect();
                    let mut sheet = Sheet::at(table.va());
                    let tiled = products(&mut sheet, &list(span), activated).unwrap();
                    table.write(0, &sheet.bytes()).unwrap();
                    let stages = vec![single, tiled.into_iter().collect()];
                    let plan = landed(stages, results.va(), to, 3 * span).unwrap();
                    runner.submit(&plan).unwrap();
                    let raw = results.read_f32(0, 3 * span).unwrap();
                    let (rows, rest) = raw.split_at(span);
                    let (tiles, behind) = rest.split_at(span);
                    for (i, (row, tile)) in rows.iter().zip(tiles).enumerate() {
                        let live = places.iter().any(|&at| (at..at + HEIGHT).contains(&i));
                        let place = format!("type {}, {columns} columns, word {i}", storage.code);
                        assert_eq!(row.to_bits(), tile.to_bits(), "{place}");
                        assert_eq!(row.is_finite(), live, "{place}");
                    }
                    // The activation squares the sums of the smallest scales to zero.
                    let some = rows.iter().any(|v| v.is_finite() && *v != 0.);
                    assert!(some || (smallest && activated));
                    assert!(
                        behind.iter().all(|v| v.is_nan()),
                        "a tile wrote past its rows"
                    );
                }
            }
        }
    }
}

/// The definition of a result over a decoded matrix row: 32 fused chains, then five additions of neighbours.
fn defined(weights: &[f32], x: &[f32]) -> f32 {
    let mut sums = [0_f32; 32];
    for (weights, x) in weights.chunks(32).zip(x.chunks(32)) {
        for ((sum, w), x) in sums.iter_mut().zip(weights).zip(x) {
            *sum = w.mul_add(*x, *sum);
        }
    }
    for distance in [16, 8, 4, 2, 1] {
        sums = std::array::from_fn(|lane| sums[lane] + sums[lane ^ distance]);
    }
    sums[0]
}

/// The registered definition of a type of 256 columns that no host row has.
pub(super) fn blocks_of(code: u32) -> Blocks {
    let name = match code {
        16 => "gguf-iq2-xxs",
        17 => "gguf-iq2-xs",
        18 => "gguf-iq3-xxs",
        19 => "gguf-iq1-s",
        21 => "gguf-iq3-s",
        22 => "gguf-iq2-s",
        12 => "gguf-q4-k",
        13 => "gguf-q5-k",
        14 => "gguf-q6-k",
        _ => "gguf-iq4-xs",
    };
    Blocks::of(name, 256, TileStorage::of(code).unwrap().bytes).unwrap()
}

/// The weights of whole stored rows of any type a program reads.
fn weights_of(code: u32, stored: &[u8], out: &mut [f32]) {
    match code {
        16..=19 | 21 | 22 => blocks_of(code).decode(stored, out).unwrap(),
        39 => {
            for (block, out) in stored
                .as_chunks::<17>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0)
            {
                let scale = (f64::from(block[0]) - 127.).exp2() as f32;
                for (i, value) in out.iter_mut().enumerate() {
                    let digit = usize::from(block[1 + i % 16] >> (i / 16 * 4) & 15);
                    let size = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][digit % 8];
                    *value = scale * if digit < 8 { size } else { -size };
                }
            }
        }
        _ => StoredRowDecoder::of(code)
            .unwrap()
            .unwrap()
            .decode(stored, out)
            .unwrap(),
    }
}

/// A lane table on the card, where a program reads the type by one.
pub(super) fn table_of(runner: &mut DispatchRunner, storage: TileStorage) -> Option<MemoryBuffer> {
    let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
    storage.indexed().then(|| {
        let table = lane_table(&registry, storage.code).unwrap();
        let mut map = runner.allocate_device(table.len() as u64).unwrap();
        map.write(0, &table).unwrap();
        map
    })
}

/// Every row of a matrix over one token row has the bits of the host's definition, for every type, for rows shorter than
/// the loads a wave keeps in flight and longer ones, and for runs of a matrix in one packet.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_lone_row_holds_the_definition() {
    let mut runner = runner(Device::First);
    let mut noise = Noise(0x51ed_270b);
    for storage in STORAGES {
        let map = table_of(&mut runner, storage);
        for (columns, rows) in [
            (256, 8),
            (512, 4),
            (768, 36),
            (1024, 8),
            (1280, 12),
            (3072, 24),
            (4096, 20),
        ] {
            let one = ProductMatrix {
                rank: 0,
                rows,
                columns,
                weights: 0,
                map: map.as_ref().map_or(0, MemoryBuffer::va),
                storage,
                skipped: 0,
            };
            // Three runs of the rows with two rows between them.
            let apart = (rows + 2) * one.stride();
            let smallest = storage.code == 39 && columns == 1024;
            let bytes = made_blocks(&mut noise, storage, 3 * apart, smallest);
            let mut weights = runner.allocate_device(bytes.len() as u64).unwrap();
            weights.write(0, &bytes).unwrap();
            let x = noise.row(columns, 4.);
            let mut input = runner.allocate_device((columns * 4) as u64).unwrap();
            input.write_f32(0, &x).unwrap();
            let results = runner.allocate(1 << 16).unwrap();
            let mut staged = runner.allocate_device(1 << 16).unwrap();
            staged.write_f32(0, &vec![f32::NAN; 3 * rows + 4]).unwrap();
            let runs = [0, 1, 2].map(|run| ProductMatrix {
                weights: weights.va() + (run * apart) as u64,
                ..one
            });
            let stage = vec![lone_runs(&runs, input.va(), staged.va(), false).unwrap()];
            let words = (3 * rows + 4).next_multiple_of(4);
            let plan = landed(vec![stage], results.va(), staged.va(), words).unwrap();
            runner.submit(&plan).unwrap();
            let got = results.read_f32(0, words).unwrap();
            let mut row = vec![0_f32; columns];
            for (i, got) in got.iter().enumerate() {
                let place = format!("type {}, {columns} columns, row {i}", storage.code);
                if i >= 3 * rows {
                    assert!(got.is_nan(), "{place}: written past the runs");
                    continue;
                }
                let at = i / rows * apart + i % rows * one.stride();
                weights_of(storage.code, &bytes[at..][..one.stride()], &mut row);
                let want = defined(&row, &x);
                assert!(want.is_finite(), "{place}: {want}");
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{place}: {got:e} for {want:e}"
                );
            }
        }
        eprintln!("type {}: the definition's bits", storage.code);
    }
}

/// Rates of the products of a one-token step, each over a matrix of its shape.
#[test]
#[ignore = "a rate: opens /dev/kfd, the R9700, under the card's lock"]
fn lone_row_rates() {
    let mut runner = runner(Device::First);
    let mut noise = Noise(11);
    for (name, code, rows, columns, count, activated) in [
        ("expert ups", 39, 4096, 768, 5, true),
        ("expert downs", 39, 768, 4096, 5, false),
        ("expert downs", 21, 768, 4096, 5, false),
        ("expert downs", 18, 768, 4096, 5, false),
        ("expert ups", 16, 4096, 768, 5, true),
        ("expert ups", 17, 4096, 768, 5, true),
        ("expert downs", 16, 768, 4096, 5, false),
        ("expert downs", 17, 768, 4096, 5, false),
        ("expert downs", 19, 768, 4096, 5, false),
        ("expert downs", 22, 768, 4096, 5, false),
        ("keys of half the heads", 12, 4608, 3072, 1, false),
        ("shared up", 13, 4096, 3072, 1, true),
        ("half a dense up", 23, 6144, 3072, 1, true),
        ("one expert's down", 39, 768, 4096, 1, false),
        ("keys of half the heads", 8, 4608, 3072, 1, false),
        ("keys of half the heads", 14, 4608, 3072, 1, false),
        ("shared up", 8, 4096, 3072, 1, true),
        ("shared up", 14, 4096, 3072, 1, true),
        ("output", 8, 3072, 1536, 1, false),
        ("strengths", 30, 36, 3072, 1, false),
        ("router", 0, 512, 3072, 1, false),
        ("readout", 8, 131_072, 3072, 1, false),
        ("readout", 13, 131_072, 3072, 1, false),
    ] {
        let storage = TileStorage::of(code).unwrap();
        let map = table_of(&mut runner, storage);
        let one = ProductMatrix {
            rank: 0,
            rows,
            columns,
            weights: 0,
            map: map.as_ref().map_or(0, MemoryBuffer::va),
            storage,
            skipped: 0,
        };
        // Sixteen sets of matrices in turn, so none is in the card's caches.
        let sets = (16 / count).max(2);
        let bytes = rows * one.stride();
        let sets = if bytes > 1 << 26 { 1 } else { sets };
        let part = made_blocks(&mut noise, storage, bytes, false);
        let mut weights = runner
            .allocate_device((sets * count * bytes) as u64)
            .unwrap();
        for index in 0..sets * count {
            weights.write(index * bytes, &part).unwrap();
        }
        let mut input = runner.allocate_device((columns * 4) as u64).unwrap();
        input.write_f32(0, &noise.row(columns, 4.)).unwrap();
        let output = runner.allocate_device((count * rows * 4) as u64).unwrap();
        const TURNS: usize = 32;
        let plan = (0..TURNS * count)
            .map(|index| {
                let at = index % (sets * count) * bytes;
                let product = Product {
                    matrix: ProductMatrix {
                        weights: weights.va() + at as u64,
                        ..one
                    },
                    input: input.va(),
                    output: past(output.va(), index % count * rows),
                };
                Dispatch {
                    barrier: index % count == 0,
                    ..lone_product(product, activated).unwrap()
                }
            })
            .collect::<Vec<_>>();
        let mut times = (0..8)
            .map(|_| runner.submit(&plan).unwrap())
            .collect::<Vec<_>>();
        times.sort();
        let turn = times[times.len() / 2].as_secs_f64() / TURNS as f64;
        eprintln!(
            "{name}, type {code}, {count} of {rows} x {columns}: {:.1} us, {:.0} GB/s",
            turn * 1e6,
            (count * bytes) as f64 / turn / 1e9
        );
    }
}

/// The window of the tests over a whole seat: a prompt fills it in a second, and every row sees all of its positions.
pub(crate) const SEAT: usize = 2048;

/// The target of a file over every card this machine has, through the producer and the engine's own upload. Every card
/// has to step its part of the recurrent heads.
pub(super) fn loaded(file: &str) -> NemochonkTarget {
    let (target, cards) = loaded_over(file, usize::MAX, false, (1, SEAT));
    assert_eq!(target.stepping(), cards, "a card has no room for its heads");
    target
}

/// [`loaded`] with the recurrent heads on at most `most` cards, so many seats of so many positions and, where `units` asks for it, the
/// prompt on the integer matrix unit; and the cards the target lies on.
pub(super) fn loaded_over(
    file: &str,
    most: usize,
    units: bool,
    shape: (usize, usize),
) -> (NemochonkTarget, usize) {
    loaded_under(file, most, units, shape, None)
}

/// [`loaded_over`] with seats that take their memory from a budget of so many bytes a card, if one is named.
pub(super) fn loaded_under(
    file: &str,
    most: usize,
    units: bool,
    (seats, positions): (usize, usize),
    budget: Option<u64>,
) -> (NemochonkTarget, usize) {
    let (upload, count) = uploaded(file, most, units, (seats, positions), budget);
    (upload.finish().expect("a bound target"), count)
}

/// The whole file of [`loaded_under`] on its cards, with nothing bound yet, and the cards.
fn uploaded(
    file: &str,
    most: usize,
    units: bool,
    (seats, positions): (usize, usize),
    budget: Option<u64>,
) -> (NemochonkUpload, usize) {
    use tenta_serving::ManifestProducer;
    use tenta_serving::producer::{OriginalModelProduction, WeightBridges};
    let path = std::path::Path::new(tenta_test_models::path(file));
    assert!(path.exists(), "{} is not on this machine", path.display());
    let schema = ManifestProducer::decoder_binding_schema().expect("the schema");
    let mut original = OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Declared,
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::AMD_REALIZATION_ID,
            WeightBridges::NONE,
        ),
    );
    assert!(
        ManifestProducer::admit_and_produce(&mut original, path, &schema),
        "{:?}",
        original.refusal().map(|cause| cause.to_string())
    );
    let model = original.model().expect("the admitted model");
    let produced = original.produced().expect("its manifest");
    let manifest = produced.manifest();
    let source = AdmittedSourceDescriptor {
        identity: model.source_artifact_hash().expect("the file's hash"),
        length: model.source_artifact_length(),
    };
    let binding = BindingSchemaExpectation {
        id: manifest.binding_schema_id.clone(),
        version: manifest.binding_schema_version,
        hash: manifest.binding_schema_hash.clone(),
    };
    let context = ResidentMetadataContext {
        profile: resident_profiles()
            .expect("the profiles")
            .iter()
            .find(|profile| profile.name == NEMOCHONK_PROFILE_NAME)
            .expect("the target's profile"),
        manifest: Some(manifest),
        admitted_source: &source,
        expected_model_snapshot: &manifest.model_snapshot_hash,
        expected_binding_schema: &binding,
    };
    let cards = cards();
    let plan = [KV_CACHE_KEY, KV_CACHE_VALUE].map(|role| {
        PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, PLAN_FP8_E4M3, [0; 4])
    });
    let seat = NemochonkSeats {
        count: seats,
        whole: if budget.is_some() { 1 } else { seats },
        positions,
        units,
        coded: units,
        tries: units,
        single: false,
        requested: &plan,
        effective: &plan,
    };
    let count = cards.len();
    // the driver wipes what the test before this one held, and gives it back behind that test's end
    let asked = Instant::now();
    let quote = loop {
        match NemochonkQuote::over(manifest, &allowance(&cards), &seat, most) {
            Err(_) if asked.elapsed() < Duration::from_secs(10) => {
                std::thread::sleep(Duration::from_millis(100));
            }
            quote => break quote.expect("room for the target"),
        }
    };
    let mut upload = NemochonkUpload::open(
        cards,
        &context,
        produced.content_address(),
        produced.metadata(),
        quote,
        &(0..count)
            .map(|_| budget.map(|bytes| PoolLedger::alone(bytes, 2 << 20)))
            .collect::<Vec<_>>(),
    )
    .expect("an open upload");
    produced
        .upload(model, |part| -> Result<(), tenta_serving::ServingRefusal> {
            // The upload took the metadata when it opened.
            if part.component != COMPONENT_METADATA {
                upload
                    .put(part.component, part.offset, part.bytes, &part.hash)
                    .expect("a chunk in its place");
            }
            Ok(())
        })
        .expect("the whole file");
    (upload, count)
}

/// The 39 tokens of the story prompt the engine was measured with.
const STORY: [u32; 39] = [
    1, 36, 3745, 69_242, 1322, 7435, 1719, 1449, 1557, 1418, 34_037, 23_665, 37, 3, 19_089, 1263,
    3779, 18_798, 64_674, 16_702, 3309, 1263, 7356, 7301, 69_481, 1327, 101_021, 1670, 1398, 1263,
    72_541, 45_493, 1413, 168_563, 1263, 23_650, 78_986, 1046, 4,
];

/// The story prompt with its middle repeated, `length` tokens in all.
pub(crate) fn story(length: usize) -> Vec<u32> {
    let mut ids = STORY[..14].to_vec();
    ids.extend(STORY[14..38].iter().cycle().take(length - STORY.len()));
    ids.extend_from_slice(&STORY[14..]);
    ids
}

/// SHA-256 over the row's binary32 words in little-endian order.
pub(crate) fn digest(row: &[f32]) -> String {
    let bytes = row.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The last row's logits on two R9700s by prompt length, retained since the attention reads a list of positions
/// (TF-P02-142).
pub(crate) const ANSWERS: [(usize, &str); 4] = [
    (
        39,
        "c57de2d866e011bff18d24d6c8dca6c99213f5b30d62998d80f9c3510f03e86f",
    ),
    (
        256,
        "278c3199fdc7c89cf06756eb8f8e3a126a062696cfbecedb3bcbd4807e021b01",
    ),
    (
        1024,
        "0500f210e62283e51be682d70f8d752700633fedcf9415cb3e31c10fe3ece9cd",
    ),
    (
        1792,
        "244fb21c103f1afd81d75c004794bdc6afd7e2d776c70abd3a4ba0605829ef20",
    ),
];

/// The rate of the 1,792-token prompt with its last row, over eleven rounds behind two that warm the cards and the
/// host's threads up. No clock runs inside the engine. A diagnostic rate, not a benchmark: no server is involved.
#[test]
#[ignore = "opens /dev/kfd on every RDNA4 card and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn a_long_prompts_diagnostic_rate() {
    let (length, known) = ANSWERS[3];
    let ids = story(length);
    let mut target = loaded("whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf");
    let mut taken = Vec::new();
    for round in 0..13 {
        target.reset(0).unwrap();
        let clock = Instant::now();
        let row = target.prompt_block(0, &ids, true).unwrap().unwrap();
        let ms = clock.elapsed().as_secs_f64() * 1e3;
        assert_eq!(digest(&row), known, "round {round}");
        if round >= 2 {
            eprintln!("diagnostic rate: round={} ms={ms:.3}", round - 2);
            taken.push(ms);
        }
    }
    taken.sort_by(f64::total_cmp);
    let median = taken[taken.len() / 2];
    let rate = length as f64 / median * 1e3;
    eprintln!("diagnostic rate: tokens={length} median_ms={median:.3} tokens_a_second={rate:.1}");
}

/// What a full seat leaves on the cards: the state matrices, the past rows, then each card's keys, values and index.
#[test]
#[ignore = "opens /dev/kfd on every RDNA4 card and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn a_full_seats_state() {
    let mut target = loaded("whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf");
    target.reset(0).unwrap();
    let ids = story(SEAT);
    let row = target.prompt_block(0, &ids, true).unwrap().unwrap();
    eprintln!("retained state: scores {}", digest(&row));
    for (i, plane) in target.state_digests(0).unwrap().iter().enumerate() {
        let hex = plane.iter().map(|byte| format!("{byte:02x}"));
        eprintln!("retained state: plane {i} {}", hex.collect::<String>());
    }
}

/// A loaded target answers a prompt with the retained bits whatever the cut, refuses what it cannot take without
/// losing its seat, and starts again from an empty one.
#[test]
#[ignore = "opens /dev/kfd on every RDNA4 card and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn a_prompts_answer_does_not_depend_on_its_cut() {
    let mut target = loaded("whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf");
    let mut answers = Vec::new();
    for (length, _) in ANSWERS {
        let ids = story(length);
        // The first pass of a length warms the cards up. The rates are diagnostic, not a benchmark.
        for pass in 0..2 {
            target.reset(0).unwrap();
            let clock = Instant::now();
            let row = target.prompt_block(0, &ids, true).unwrap().unwrap();
            let best = row
                .iter()
                .enumerate()
                .rev()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let rate = length as f64 / clock.elapsed().as_secs_f64();
            eprintln!(
                "diagnostic: {length} tokens, pass {pass}, pick {best}: {rate:.1} tokens a second"
            );
            assert_eq!((row.len(), target.position(0)), (NANO.vocabulary, length));
            answers.push((length, digest(&row)));
        }
    }
    let answers = answers.iter().map(|(length, row)| (*length, row.as_str()));
    let known = ANSWERS.iter().flat_map(|&known| [known; 2]);
    assert_eq!(answers.collect::<Vec<_>>(), known.collect::<Vec<_>>());
    let ids = story(600);
    let mut known = None;
    for (most, ends) in [
        (BLOCK_ROWS, vec![600]),
        (200, vec![600]),
        (77, vec![600]),
        (5, vec![600]),
        (BLOCK_ROWS, vec![19, 311, 600]),
        (BLOCK_ROWS, vec![599, 600]),
    ] {
        target.reset(0).unwrap();
        let mut first = 0;
        let mut row = None;
        for end in &ends {
            let last = *end == ids.len();
            row = target
                .prompt_blocks_of(0, &ids[first..*end], last, most)
                .unwrap();
            assert_eq!((row.is_some(), target.position(0)), (last, *end));
            first = *end;
        }
        let answer = digest(&row.unwrap());
        assert_eq!(
            *known.get_or_insert_with(|| answer.clone()),
            answer,
            "{most}: {ends:?}"
        );
    }
    // One token at a time against the retained answer of the shortest prompt.
    target.reset(0).unwrap();
    let row = target.prompt_blocks_of(0, &story(39), true, 1).unwrap();
    assert_eq!(digest(&row.unwrap()), ANSWERS[0].1);
    // Refusals before anything is submitted leave the seat where it was.
    target.reset(0).unwrap();
    let ids = story(39);
    assert!(target.prompt_block(0, &ids[..20], false).unwrap().is_none());
    assert!(target.prompt_block(0, &[], true).is_err());
    assert!(
        target
            .prompt_block(0, &[1, NANO.vocabulary as u32], true)
            .is_err()
    );
    assert!(target.prompt_block(0, &[1; SEAT - 19], true).is_err());
    assert!(target.prompt_blocks_of(0, &ids[20..], true, 0).is_err());
    assert!(
        target
            .prompt_blocks_of(0, &ids[20..], true, BLOCK_ROWS + 1)
            .is_err()
    );
    assert_eq!(target.position(0), 20);
    let row = target.prompt_block(0, &ids[20..], true).unwrap().unwrap();
    assert_eq!(digest(&row), ANSWERS[0].1);
}

/// Every row that a card's heads read lies in that card's own arena, and all cards together hold no more of them than the file has.
/// A card asked to step another card's heads is refused by the matrix's name and reads nothing.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the Q3_K_XL and the MXFP4 file of NemoChonk-Nano-95B-A7B-Preview"]
fn a_card_holds_the_rows_of_its_own_heads() {
    let file = "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf";
    let release = "whole/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf";
    let mut arenas = Vec::new();
    for (file, most) in [(release, 2), (file, 1), (file, 2)] {
        let (target, _) = loaded_over(file, most, false, (1, SEAT));
        assert_eq!(target.stepping(), most);
        let reads = target.head_reads();
        for (rank, bytes, arena) in &reads {
            assert!(
                arena.start <= bytes.start && bytes.end <= arena.end,
                "card {rank} of {file}"
            );
        }
        // eight runs of q, k, v and the gate, and one of the convolution; a card with every head has each matrix in one
        assert_eq!(reads.len(), 32 * [5, 2 * 9][most - 1]);
        let taps = reads
            .iter()
            .skip([4, 8][most - 1])
            .step_by([5, 9][most - 1]);
        let taps = taps.map(|(_, bytes, _)| bytes.end - bytes.start);
        assert_eq!(taps.sum::<u64>(), 32 * 24 * 704 * 16);
        arenas.push(target.arena_bytes());
    }
    let [_, alone, shared] = arenas.as_slice() else {
        unreachable!("three loads")
    };
    // what the first card no longer holds the second one does, but for the ends of matrices on a multiple of 256
    let gone = alone[0] - shared[0];
    eprintln!("the first card holds {gone} bytes less with half of the heads");
    assert!(gone > 100 << 20 && gone.abs_diff(shared[1] - alone[1]) < 1 << 20);
    let (upload, _) = uploaded(file, 2, false, (1, SEAT), None);
    let foreign = upload.finish_over(|cards| cards[0].heads = cards[1].heads.clone());
    let refusal = foreign.map(|_| ()).unwrap_err().to_string();
    assert!(
        refusal.contains("blk.0.attn_q.weight") && refusal.contains("on card 1 alone"),
        "{refusal}"
    );
}

/// With all recurrent heads on the first card, as where the others have no room, the answers are the same.
#[test]
#[ignore = "opens /dev/kfd on every RDNA4 card and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn heads_on_one_card_answer_alike() {
    let file = "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf";
    let (mut target, _) = loaded_over(file, 1, false, (1, SEAT));
    assert_eq!(target.stepping(), 1);
    for (length, known) in ANSWERS {
        target.reset(0).unwrap();
        let row = target
            .prompt_block(0, &story(length), true)
            .unwrap()
            .unwrap();
        assert_eq!(digest(&row), known, "{length} tokens");
    }
}

/// Overwrite every sparse position before comparing. The 2,049th row must fail without mutation. The planes are the state
/// matrices, the past rows, each card's keys and values, and the index, which only the last card has.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the Nano Q3 fixture"]
fn a_full_seat_preserves_every_plane_across_cuts() {
    let mut target = loaded("whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf");
    let ids = story(SEAT);
    assert_eq!(ids.len(), 2048);
    let mut expected = None;
    for (cut, width) in [(0, 256), (2047, 256), (511, 77)] {
        target.reset(0).unwrap();
        if cut > 0 {
            assert!(
                target
                    .prompt_blocks_of(0, &ids[..cut], false, width)
                    .unwrap()
                    .is_none()
            );
        }
        let logits = target
            .prompt_blocks_of(0, &ids[cut..], true, width)
            .unwrap()
            .unwrap();
        assert_eq!(target.position(0), 2048);
        let planes = target.state_digests(0).unwrap();
        assert_eq!(planes.len(), 7);
        assert!(target.prompt_block(0, &ids[..1], true).is_err());
        assert_eq!(target.position(0), 2048);
        assert_eq!(target.state_digests(0).unwrap(), planes);
        let observed = (digest(&logits), planes);
        eprintln!(
            "full seat cut={cut} width={width} scores={} planes={}",
            observed.0,
            observed.1.len()
        );
        assert_eq!(*expected.get_or_insert_with(|| observed.clone()), observed);
    }
}
