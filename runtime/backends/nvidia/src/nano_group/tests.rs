// =============================================================================
// File: tests.rs
// Description: A Nano tensor group on real cards: its words along a text and the time of its passes.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nano_group::tests -- --ignored
// =============================================================================

use super::wide::{Seen, WideRun};
use super::*;
use crate::driver::Driver;
use crate::emitter::kernels::nano_chain::{TILE, TileKind};
use crate::nano_arena::{
    NanoCopies, NanoSeatPlan, NanoTargetUpload, RowToken, SeatRows, SpanRow, SpanRun, SpanToken,
};
use std::ops::Range;
use std::sync::atomic::Ordering;
use std::time::Instant;
use tenta_device::plugin::repr::{SampledPickRepr, SamplingParamsRepr};
use tenta_execution_artifact as artifact;
use tenta_execution_artifact::nemochonk_branches;
use tenta_pool_runtime::transfer::CopyDirection;
use tenta_serving::producer::{ManifestProducer, OriginalModelProduction, WeightBridges};

/// The byte of the first tile of a part of a BF16 matrix, and the bytes from its tiles of 16 rows to the next ones, as the chain of a group
/// finds them. The prompt's products over the same tiles are tested with these places. How many rows follow the part moves no tile.
pub(crate) fn bf16_part(
    at: u64,
    columns: usize,
    own_rows: Range<usize>,
    own_columns: Range<usize>,
) -> (u64, usize) {
    let shape = [own_rows.end, columns / TILE];
    let part = places::Matrix::new(at, shape, TileKind::Bf16).part(own_rows, own_columns);
    (part.at, part.unit)
}

/// A part of a BF16 matrix begins, goes on and ends with its own tiles. The places that it should have are counted tile by tile as the load
/// lays them: 1,024 bytes each, those of 16 rows behind one another. The parts are single tiles at every corner, rows and columns at both ends,
/// the shares of two and four ranks, and the quarters of the divided matrices, whole and as a group stores them: 384 columns of `wo` in
/// 512, before the padding or behind it.
#[test]
fn a_part_of_a_bf16_matrix_begins_and_ends_with_its_own_tiles() {
    use tenta_tensor_parallel::nemochonk::group::part_columns;
    const AT: u64 = 0x7000_0040;
    let (mut before, mut behind) = (0, 0);
    let check = |[rows, columns]: [usize; 2], own_rows: Range<usize>, own: Range<usize>| {
        let mut places = BTreeMap::new();
        let mut next = AT;
        for row in (0..rows).step_by(16) {
            for column in (0..columns).step_by(32) {
                places.insert((row, column), next);
                next += 1024;
            }
        }
        let case = format!("{own_rows:?} by {own:?} of {rows} by {columns}");
        let (at, unit) = bf16_part(AT, columns, own_rows.clone(), own.clone());
        assert_eq!(at, places[&(own_rows.start, own.start)], "{case}");
        let below = places.get(&(own_rows.start + 16, own.start));
        assert!(
            below.is_none_or(|&below| below == at + unit as u64),
            "{case}"
        );
        let whole = places::Matrix::new(AT, [rows, columns / 32], TileKind::Bf16);
        let part = whole.part(own_rows.clone(), own.clone());
        assert_eq!((part.at, part.unit), (at, unit), "{case}");
        assert_eq!(
            [part.rows, 32 * part.tiles],
            [own_rows.len(), own.len()],
            "{case}"
        );
        for (down, row) in own_rows.clone().step_by(16).enumerate() {
            for (across, column) in own.clone().step_by(32).enumerate() {
                let found = at + (down * unit + across * 1024) as u64;
                assert_eq!(found, places[&(row, column)], "{case}: {row}, {column}");
                if down % 2 == 0 {
                    assert_eq!(part.job(down / 2, across), found, "{case}: {row}, {column}");
                }
            }
        }
        // the last tile ends where the next one would begin, and that of the whole matrix with its last byte
        let last = at + ((own_rows.len() / 16 - 1) * unit + own.len() / 32 * 1024) as u64;
        assert_eq!(
            last,
            places[&(own_rows.end - 16, own.end - 32)] + 1024,
            "{case}"
        );
        if own_rows.end == rows && own.end == columns {
            assert_eq!(last, AT + 2 * (rows * columns) as u64, "{case}");
        }
    };
    for shape in [
        [64, 768],
        [768, 3072],
        [3072, 1536],
        [3072, 4096],
        [3072, 12_288],
    ] {
        let [rows, columns] = shape;
        for own_rows in [0..rows, 0..16, 16..48, rows - 16..rows] {
            for own in [0..columns, 0..32, 32..96, columns - 32..columns] {
                check(shape, own_rows.clone(), own);
            }
        }
        for ranks in [2, 4] {
            for rank in 0..ranks {
                let share = rows / ranks;
                check(shape, rank * share..(rank + 1) * share, 0..columns);
            }
        }
    }
    for columns in [1536, 4096, 12_288] {
        for part in part_columns(columns).unwrap() {
            check([3072, columns], 0..3072, part.own.clone());
            let inside = part.own.start - part.stored.start..part.own.end - part.stored.start;
            if columns == 1536 {
                assert_eq!((inside.len(), part.stored.len()), (384, 512));
                before += usize::from(inside == (128..512));
                behind += usize::from(inside == (0..384));
            }
            check([3072, part.stored.len()], 0..3072, inside);
        }
    }
    assert_eq!(
        [before, behind],
        [2, 2],
        "the padding before and behind the quarters of `wo`"
    );
}

/// A load that takes the model's bytes.
trait Upload: Sized {
    fn chunk(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: &tenta_core_types::ContentHash,
    ) -> Result<(), EngineError>;
}

impl Upload for GroupLoad {
    fn chunk(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: &tenta_core_types::ContentHash,
    ) -> Result<(), EngineError> {
        self.put(component, offset, bytes, hash)
    }
}

impl Upload for NanoTargetUpload {
    fn chunk(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: &tenta_core_types::ContentHash,
    ) -> Result<(), EngineError> {
        self.put(component, offset, bytes, hash)
    }
}

/// Bring the model to the first `count` cards by `open`, and answer what `then` makes of the load. The rows of the output matrix
/// go to `output` too, where there is one.
fn loaded<L: Upload, T>(
    count: usize,
    output: Option<&mut Vec<u8>>,
    open: impl FnOnce(
        &artifact::ResidentMetadataContext<'_>,
        &tenta_core_types::ContentHash,
        &[u8],
        &[Arc<Card>],
    ) -> Result<L, EngineError>,
    then: impl FnOnce(L, &artifact::ExecutionManifest, &[Arc<Card>]) -> T,
) -> T {
    let path = tenta_test_models::path("whole/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf");
    loaded_from(path, count, output, open, then)
}

/// [`loaded`] of the file or the release at `path`.
fn loaded_from<L: Upload, T>(
    path: &str,
    count: usize,
    mut output: Option<&mut Vec<u8>>,
    open: impl FnOnce(
        &artifact::ResidentMetadataContext<'_>,
        &tenta_core_types::ContentHash,
        &[u8],
        &[Arc<Card>],
    ) -> Result<L, EngineError>,
    then: impl FnOnce(L, &artifact::ExecutionManifest, &[Arc<Card>]) -> T,
) -> T {
    let path = std::path::Path::new(path);
    let schema = ManifestProducer::decoder_binding_schema().unwrap();
    let mut original = OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Declared,
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::NVIDIA_REALIZATION_ID,
            WeightBridges::NONE,
        ),
    );
    assert!(ManifestProducer::admit_and_produce(
        &mut original,
        path,
        &schema
    ));
    let (model, produced) = (original.model().unwrap(), original.produced().unwrap());
    let manifest = produced.manifest();
    let source = artifact::AdmittedSourceDescriptor {
        identity: model.source_artifact_hash().unwrap(),
        length: model.source_artifact_length(),
    };
    let profiles = artifact::resident_profiles().unwrap();
    let context = artifact::ResidentMetadataContext {
        profile: profiles
            .iter()
            .find(|profile| profile.name == artifact::NEMOCHONK_PROFILE_NAME)
            .unwrap(),
        manifest: Some(manifest),
        admitted_source: &source,
        expected_model_snapshot: &manifest.model_snapshot_hash,
        expected_binding_schema: &artifact::BindingSchemaExpectation {
            id: manifest.binding_schema_id.clone(),
            version: manifest.binding_schema_version,
            hash: manifest.binding_schema_hash.clone(),
        },
    };
    let driver = Driver::load().unwrap();
    let cards: Vec<_> = (0..count).map(|n| driver.open(n as u32).unwrap()).collect();
    let address = manifest.content_address().unwrap();
    let began = Instant::now();
    let mut load = open(&context, &address, produced.metadata(), &cards).unwrap();
    produced
        .upload::<tenta_serving::ServingRefusal>(model, |chunk| {
            if let Some(output) = &mut output
                && chunk.component == artifact::COMPONENT_WEIGHTS
            {
                let own = manifest
                    .tensors
                    .iter()
                    .find(|own| own.name == "output.weight")
                    .unwrap();
                let end = own.offset + own.length;
                let from = own.offset.max(chunk.offset);
                let to = end.min(chunk.offset + chunk.bytes.len() as u64);
                output.resize(own.length as usize, 0);
                if from < to {
                    let own = (from - own.offset) as usize;
                    let bytes = (from - chunk.offset) as usize..(to - chunk.offset) as usize;
                    output[own..own + bytes.len()].copy_from_slice(&chunk.bytes[bytes]);
                }
            }
            if chunk.component != artifact::COMPONENT_METADATA {
                load.chunk(chunk.component, chunk.offset, chunk.bytes, &chunk.hash)
                    .unwrap();
            }
            Ok(())
        })
        .unwrap();
    let made = then(load, manifest, &cards);
    eprintln!(
        "{count} cards loaded in {:.1} s",
        began.elapsed().as_secs_f32()
    );
    for card in &cards {
        eprintln!(
            "card {}: {} MB free",
            card.info().ordinal,
            card.free_memory().unwrap() >> 20
        );
    }
    made
}

/// The positions of the window that a server gives a seat of this model.
const SERVED_WINDOW: usize = 1 << 20;

/// Seats of so many positions over a group of `ranks` cards, or over cards that have a whole cache each for one.
pub(crate) fn seats_of(ranks: usize, seats: usize, positions: usize) -> NanoSeatPlaces {
    let window = positions.div_ceil(block_positions(ranks));
    NanoSeatPlaces {
        seats,
        window,
        blocks: seats * window,
        copies: 2,
        grows: false,
    }
}

/// The blocks of a seat, which lie apart, as they do behind a server.
fn blocks_of(places: &NanoSeatPlaces, seat: usize) -> Vec<u32> {
    let blocks = (0..places.window).map(|block| (block * places.seats + seat) as u32);
    blocks.collect()
}

/// The model over the first `count` cards, whose seats nobody has taken.
pub(crate) fn sealed(count: usize, places: NanoSeatPlaces) -> NanoGroup {
    loaded(count, None, GroupLoad::open, |load, manifest, _| {
        NanoGroup::new(load, manifest, places, true).unwrap()
    })
}

/// The model over the first `count` cards, with seats of so many positions.
fn group(count: usize, seats: usize, positions: usize) -> NanoGroup {
    let places = seats_of(count, seats, positions);
    with_seats(sealed(count, places), places)
}

/// A group of so many cards and seats of so many positions, over one of the two files.
type Open = fn(usize, usize, usize) -> NanoGroup;

/// [`group`] over the original release.
fn release(count: usize, seats: usize, positions: usize) -> NanoGroup {
    let places = seats_of(count, seats, positions);
    let path = tenta_test_models::path("whole/release");
    let group = loaded_from(path, count, None, GroupLoad::open, |load, manifest, _| {
        NanoGroup::new(load, manifest, places, false).unwrap()
    });
    with_seats(group, places)
}

fn with_seats(mut group: NanoGroup, places: NanoSeatPlaces) -> NanoGroup {
    for seat in 0..places.seats {
        group.take(seat).unwrap();
        group.place_seat(seat, &blocks_of(&places, seat)).unwrap();
    }
    group
}

/// What a server asks of a group, over the rows of numbers that the original release has.
mod over_the_release {
    use super::*;

    #[test]
    #[ignore = "opens the first four cards and reads the whole original release"]
    fn a_seat_goes_on_from_a_state_that_a_prompt_kept() {
        super::a_seat_goes_on_from_a_state_that_a_prompt_kept_over(release);
    }

    #[test]
    #[ignore = "opens the first four cards and reads the whole original release"]
    fn a_seat_comes_back_from_host_memory_as_it_left() {
        super::a_seat_comes_back_from_host_memory_as_it_left_over(release);
    }

    #[test]
    #[ignore = "opens the first four cards and reads the whole original release"]
    fn long_prompts_of_one_call_have_the_bits_of_prompts_alone() {
        super::long_prompts_of_one_call_have_the_bits_of_prompts_alone_over(release);
    }

    #[test]
    #[ignore = "opens the first four cards and reads the whole original release"]
    fn rows_that_choose_their_positions_have_the_same_bits_alone_and_together() {
        super::rows_that_choose_their_positions_have_the_same_bits_alone_and_together_over(release);
    }

    #[test]
    #[ignore = "opens the first four cards and reads the whole original release"]
    fn rounds_behind_one_another_have_the_picks_of_rounds_alone() {
        super::rounds_behind_one_another_have_the_picks_of_rounds_alone_over(release);
    }

    /// A diagnostic. The widest pass is that of a prompt.
    #[test]
    #[ignore = "opens the first four cards and reads the whole original release"]
    fn a_pass_behind_a_long_text_is_timed_by_its_stages() {
        let runs = [1, MOST_ROWS];
        super::a_pass_behind_a_long_text_is_timed_by_its_stages_over(release, &[1024, 7168], &runs);
    }
}

/// The original release over four cards, whose projections are BF16 and whose rows are `f32`, has the words of an independent
/// reference on the CPU that multiplies the same weights with `f32` activations, and its rows have the same bits decoded alone,
/// beside others and as a prompt in any cut, on both sides of the first choice of positions.
#[test]
#[ignore = "opens the first four cards and reads the whole original release"]
fn the_original_release_has_the_words_of_the_reference() {
    const TOKENS: [u32; 16] = [
        1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 4,
    ];
    /// The reference's best word behind each of them.
    const BEST: [u32; 16] = [
        1035, 1032, 4803, 1322, 1058, 1294, 1482, 1058, 1418, 1913, 4784, 1073, 1327, 32909, 1044,
        34,
    ];
    /// Its words behind the text.
    const GREEDY: [u32; 3] = [34, 1073, 2731];
    /// Rows, and the logarithm of the sum of the powers of all scores behind them, in `f64` with an FP8 E4M3 cache.
    const POWERS: [(usize, f64); 3] = [
        (1, 13.314_647_150),
        (3, 15.123_044_550),
        (16, 35.517_476_213),
    ];
    /// What the second token costs behind the first.
    const COST: f64 = 16.449_569_456;
    /// `f32` sums in another order. The reference's own `f32` lies up to 0.000003 beside its `f64`.
    const APART: f64 = 0.01;
    const SEATS: usize = 4;
    const LONG: usize = 2600;
    let places = seats_of(4, SEATS, 4096);
    let release = tenta_test_models::path("whole/release");
    let mut before = Vec::new();
    let mut priced = 0;
    let mut registered = Vec::new();
    let locked = crate::driver::pinned_live_bytes();
    let mut group = loaded_from(
        release,
        4,
        None,
        |context, address, metadata, cards| {
            before.extend(cards.iter().map(|card| card.free_memory().unwrap()));
            let target = target_of(&cards[0]).unwrap();
            let mut price = |ranks| {
                let places = seats_of(ranks, SEATS, 4096);
                let price = GroupPrice::of(context.manifest.unwrap(), &places, ranks, target);
                let price = price.unwrap();
                let cache = (places.blocks * RANK_BLOCK_BYTES) as u64;
                let rest = [price.names, price.states, price.room, cache];
                let every = price.weights.iter().chain(&price.passes).chain(&rest);
                let held = crate::engine::held_allocations(every.copied(), false);
                let weights: u64 = price.weights.iter().sum();
                registered = price.registered(ranks);
                (weights, held.iter().sum::<u64>())
            };
            // the weights alone are more than one card or either of two has, and the price says so before any memory is taken
            for ranks in [1, 2] {
                let (weights, all) = price(ranks);
                eprintln!("{ranks} cards: {weights} bytes of weights on each, {all} in all");
                assert!(weights > cards[0].info().total_memory);
            }
            let (weights, all) = price(4);
            eprintln!("4 cards: {weights} bytes of weights on each, {all} in all");
            priced = all;
            GroupLoad::open(context, address, metadata, cards)
        },
        |load, manifest, _| NanoGroup::new(load, manifest, places, false).unwrap(),
    );
    assert!(group.wide.is_none());
    // the host gave what the price says, and a registration with one card takes its page tables of every other
    let locked = crate::driver::pinned_live_bytes() - locked;
    eprintln!("{} registrations of {locked} bytes", registered.len());
    assert_eq!(locked, registered.iter().sum::<u64>());
    let cards = group.ranks.iter().map(|rank| Arc::clone(rank.work.card()));
    let cards: Vec<_> = cards.collect();
    let free = || {
        cards
            .iter()
            .map(|card| card.measured_free_memory().unwrap())
    };
    let without: Vec<_> = free().collect();
    let more = cards[0].alloc_pinned(2 << 30).unwrap();
    let tables: Vec<_> = without
        .iter()
        .zip(free())
        .map(|(own, left)| own - left)
        .collect();
    drop(more);
    eprintln!("page tables of 2 GiB more: {tables:?}");
    assert!(
        tables.iter().all(|own| [4 << 20, 6 << 20].contains(own)),
        "{tables:?}"
    );
    for seat in 0..SEATS {
        group.take(seat).unwrap();
        group.place_seat(seat, &blocks_of(&places, seat)).unwrap();
    }
    let powers = |scores: &[f32]| {
        let sum: f64 = scores.iter().map(|&score| f64::from(score).exp()).sum();
        sum.ln()
    };
    let bits = |scores: &[f32]| scores.iter().map(|own| own.to_bits()).collect::<Vec<_>>();
    let mut wrong = Vec::new();
    let (mut picks, mut last) = (Vec::new(), Vec::new());
    for (at, &token) in TOKENS.iter().enumerate() {
        let own = next(&mut group, 0, token);
        last = group.scores(0).unwrap();
        let all = powers(&last);
        eprintln!("{at}: {} for {}, {all:.9}", own[0], BEST[at]);
        if own[0] != BEST[at] {
            wrong.push(format!("word {at} is {}", own[0]));
        }
        if let Some((_, equal)) = POWERS.iter().find(|(rows, _)| *rows == at + 1) {
            eprintln!("  the reference has {equal:.9}, {:+.9}", all - equal);
            if (all - equal).abs().is_nan() || (all - equal).abs() > APART {
                wrong.push(format!("the scores behind {} rows have {all}", at + 1));
            }
        }
        if at == 0 {
            let cost = loss_of(&last, TOKENS[1]);
            eprintln!("  token {} costs {cost:.9} for {COST:.9}", TOKENS[1]);
            if (cost - COST).abs().is_nan() || (cost - COST).abs() > APART {
                wrong.push(format!("the second token costs {cost}"));
            }
        }
        picks.push(own);
    }
    let mut greedy = vec![picks[15][0]];
    while greedy.len() < GREEDY.len() {
        let token = *greedy.last().unwrap();
        greedy.push(next(&mut group, 0, token)[0]);
    }
    eprintln!("behind the text {greedy:?} for {GREEDY:?}");
    if greedy != GREEDY {
        wrong.push(format!("the words behind the text are {greedy:?}"));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");

    // the same rows beside three other seats
    for seat in 0..SEATS {
        group.reset(seat).unwrap();
    }
    for (&token, own) in TOKENS.iter().zip(&picks) {
        let rows: Vec<_> = (0..SEATS)
            .map(|seat| decode_row(&group, seat, token + 7 * seat as u32))
            .collect();
        assert_eq!(group.step(&rows).unwrap()[0], *own, "beside other seats");
    }
    // the same rows of a prompt
    let ids = TOKENS.map(RowToken::Id);
    for end in 1..=ids.len() {
        let own = read(&mut group, 1, &[&ids[..end]], None);
        assert_eq!(own, picks[end - 1..end], "a prompt of {end}");
    }
    assert_eq!(bits(&group.scores(0).unwrap()), bits(&last));
    let cut = read(&mut group, 1, &[&ids[..1], &ids[1..3], &ids[3..]], None);
    assert_eq!(cut, [picks[0], picks[2], picks[15]]);
    // the same rows of guesses beside another seat's, whose wrong end is taken back
    let runs = [&[1322, 7435, 1719, 1449, 9, 9][..], &[1322, 9]];
    for seat in [2, 3] {
        group.reset(seat).unwrap();
        for (&token, own) in TOKENS[..4].iter().zip(&picks) {
            assert_eq!(next(&mut group, seat, token), *own);
        }
    }
    let run = |seat: usize| SpanRun {
        seat,
        position: 4,
        tokens: runs[seat - 2],
    };
    let tried = group.verify(&[run(2), run(3)]).unwrap();
    assert_eq!(tried[..4], picks[4..8]);
    assert_eq!(tried[6], picks[4]);
    group.keep(&[(2, 4), (3, 1)]).unwrap();
    for (seat, from) in [(2, 8), (3, 5)] {
        for (&token, own) in TOKENS[from..].iter().zip(&picks[from..]) {
            assert_eq!(next(&mut group, seat, token), *own, "behind a guess");
        }
    }

    let words: Vec<_> = TOKENS.iter().copied().cycle().take(LONG).collect();
    group.reset(0).unwrap();
    let began = Instant::now();
    let decoded: Vec<_> = words
        .iter()
        .map(|&word| next(&mut group, 0, word))
        .collect();
    let spent = began.elapsed().as_secs_f32();
    let scores = bits(&group.scores(0).unwrap());
    eprintln!("{LONG} decode rows in {spent:.2} s");
    let ids: Vec<_> = words.iter().map(|&word| RowToken::Id(word)).collect();
    for cuts in [&[][..], &[1], &[2047], &[2048], &[2049], &[700, 1500, 2599]] {
        let mut chunks = Vec::new();
        let mut first = 0;
        for &end in cuts.iter().chain([&LONG]) {
            chunks.push(&ids[first..end]);
            first = end;
        }
        let began = Instant::now();
        let own = read(&mut group, 2, &chunks, None);
        let spent = began.elapsed().as_secs_f32();
        let ends = cuts.iter().chain([&LONG]);
        let equal: Vec<_> = ends.map(|&end| decoded[end - 1]).collect();
        assert_eq!(own, equal, "cuts {cuts:?}");
        assert_eq!(bits(&group.scores(0).unwrap()), scores, "cuts {cuts:?}");
        eprintln!("cuts {cuts:?}: {spent:.2} s");
    }
    // what the cards gave behind all of these rows is what the price said, but for what the driver takes for itself
    let mut over = Vec::new();
    // the states of guesses are lent from memory that nobody was promised, which a server counts for itself
    let lent = usize::MAX - group.seats().unwrap().lent();
    let priced = priced + (lent * records::slot_bytes(places::HEADS / 4)) as u64;
    eprintln!("{lent} slots of guesses");
    for (rank, before) in group.ranks.iter().zip(before) {
        let card = rank.work.card();
        let taken = before - card.free_memory().unwrap();
        let apart = taken as i64 - priced as i64;
        let ordinal = card.info().ordinal;
        eprintln!("card {ordinal}: {taken} bytes taken for {priced}, {apart:+}");
        over.push(apart);
    }
    assert!(over.iter().all(|own| own.abs() <= 8 << 20), "{over:?}");
}

/// The share of a card reads rows of the whole matrices even when the prompt path has never opened.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model twice"]
fn decode_keeps_the_same_matrices_without_a_wide_pass() {
    let (words, _) = text();
    let places = seats_of(4, 1, 4 * block_positions(4));
    let answer = |wide| {
        let mut group = loaded(4, None, GroupLoad::open, |load, manifest, _| {
            NanoGroup::new(load, manifest, places, wide).unwrap()
        });
        assert_eq!(group.wide.is_some(), wide);
        group.take(0).unwrap();
        group.place_seat(0, &blocks_of(&places, 0)).unwrap();
        let mut bits = Vec::new();
        for &word in &words[..16] {
            bits.push(next(&mut group, 0, word));
        }
        bits
    };
    let with = answer(true);
    assert_eq!(answer(false), with);
}

/// The words of a text that another engine wrote, and where its own begin.
pub(crate) fn text() -> (Vec<u32>, usize) {
    text_of(tenta_test_models::path("whole/nano-group-words.txt"))
}

fn text_of(path: &str) -> (Vec<u32>, usize) {
    let words = std::fs::read_to_string(path).unwrap();
    let mut words = words
        .split_whitespace()
        .map(|word| word.parse::<u32>().unwrap());
    let begins = words.next().unwrap() as usize;
    (words.collect(), begins)
}

/// One row of a seat, which keeps it: the word and the bits of its score.
fn next(group: &mut NanoGroup, seat: usize, token: u32) -> [u32; 4] {
    let row = decode_row(group, seat, token);
    group.step(&[row]).unwrap()[0]
}

fn decode_row(group: &NanoGroup, seat: usize, token: u32) -> SpanRow {
    SpanRow {
        seat,
        position: group.position(seat),
        token: SpanToken::Id(token),
    }
}

/// The picks behind the chunks of a prompt that a seat reads from its start.
fn read(
    group: &mut NanoGroup,
    seat: usize,
    chunks: &[&[RowToken]],
    budget: Option<std::time::Duration>,
) -> Vec<[u32; 4]> {
    group.reset(seat).unwrap();
    let mut picks = Vec::new();
    for tokens in chunks {
        let chunk = [SeatRows { seat, tokens }];
        while group.prompt(&chunk, &[0], budget).unwrap() {}
        picks.extend(group.prompt_picks().unwrap());
    }
    picks
}

/// A prompt's words agree with those of decode rows, and its rows have the same bits in any cut, beside any other prompt and
/// behind any budget, on both sides of the first choice of positions.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_wide_prompt_has_the_words_of_decode_rows_and_its_own_bits_in_any_cut() {
    let (words, _) = text();
    let window = 32_768;
    let mut group = group(4, 6, window);
    assert!(group.wide.is_some());
    let ids: Vec<_> = words.iter().map(|&token| RowToken::Id(token)).collect();
    let ids: Vec<_> = ids.iter().copied().cycle().take(window - 64).collect();
    // a chunk of any length ends in a decode row, which reads the states and the cache that the rows before it left
    let ends: Vec<_> = (1..=words.len() / 16).map(|n| n * 16).collect();
    let chunks: Vec<_> = ends.iter().map(|&end| &ids[end - 16..end]).collect();
    let picks = read(&mut group, 0, &chunks, None);
    let wide = group.wide.take();
    let exact = read(&mut group, 1, &chunks, None);
    let own = picks.iter().zip(&exact);
    let agree = own
        .clone()
        .filter(|(own, exact)| own[0] == exact[0])
        .count();
    let apart = own.map(|(own, exact)| f32::from_bits(own[2]) - f32::from_bits(exact[2]));
    let apart = apart.map(f32::abs).sum::<f32>() / exact.len() as f32;
    eprintln!(
        "{agree} of {} words agree, best scores {apart:.3} apart",
        exact.len()
    );
    let long = &ids[..5000];
    let decoded = read(&mut group, 1, &[long], None).pop().unwrap();
    group.wide = wide;
    let pick = |group: &mut NanoGroup, seat, chunks: &[&[RowToken]], budget| {
        read(group, seat, chunks, budget).pop().unwrap()
    };
    let whole = pick(&mut group, 0, &[long], None);
    let scores = [decoded, whole].map(|own| f32::from_bits(own[2]));
    eprintln!(
        "behind {} rows {decoded:?} and {whole:?}, scores {scores:?}",
        long.len()
    );
    assert_eq!(whole, pick(&mut group, 0, &[long], None), "once more");
    for cuts in [
        &[1][..],
        &[2047],
        &[2048],
        &[2049],
        &[700, 1500, 4100],
        &[4999],
    ] {
        let mut chunks = Vec::new();
        let mut first = 0;
        for &end in cuts.iter().chain([&long.len()]) {
            chunks.push(&long[first..end]);
            first = end;
        }
        let own = pick(&mut group, 2, &chunks[chunks.len() - 1..], None);
        assert_ne!(own, whole, "a text without its beginning");
        // the chunks before the last have no word, so all of their rows are wide
        group.reset(2).unwrap();
        for tokens in &chunks[..chunks.len() - 1] {
            let chunk = SeatRows { seat: 2, tokens };
            assert!(!group.prompt(&[chunk], &[], None).unwrap());
            group.prompt_picks().unwrap();
        }
        let last = SeatRows {
            seat: 2,
            tokens: chunks[chunks.len() - 1],
        };
        assert!(!group.prompt(&[last], &[0], None).unwrap());
        assert_eq!(group.prompt_picks().unwrap(), [whole], "cuts {cuts:?}");
    }
    let budget = Some(std::time::Duration::from_millis(30));
    assert_eq!(whole, pick(&mut group, 3, &[long], budget), "a budget");
    // a writer's rows between the layers of a pass that stopped, and a pass that nobody goes on with
    let write = |group: &mut NanoGroup, position: usize| {
        let token = SpanToken::Id(words[position]);
        let row = SpanRow {
            seat: 5,
            token,
            position,
        };
        group.step(&[row]).unwrap()[0]
    };
    group.reset(5).unwrap();
    let alone: Vec<_> = (0..places::LAYERS)
        .map(|at| write(&mut group, at))
        .collect();
    group.reset(5).unwrap();
    group.reset(3).unwrap();
    let chunk = SeatRows {
        seat: 3,
        tokens: long,
    };
    let over = Some(std::time::Duration::ZERO);
    for _ in 0..places::LAYERS / 2 {
        assert!(group.prompt(&[chunk], &[0], over).unwrap());
    }
    group.reset(3).unwrap();
    let mut beside = Vec::new();
    while group.prompt(&[chunk], &[0], over).unwrap() {
        beside.push(write(&mut group, beside.len()));
    }
    assert_eq!(beside, alone, "a writer between the layers of a prompt");
    assert_eq!(group.prompt_picks().unwrap(), [whole], "beside a writer");
    for seat in 0..6 {
        group.reset(seat).unwrap();
    }
    let several: Vec<_> = (0..6)
        .map(|seat| SeatRows {
            seat,
            tokens: &long[..if seat == 4 {
                long.len()
            } else {
                300 * seat + 9
            }],
        })
        .collect();
    assert!(!group.prompt(&several, &[4], None).unwrap());
    assert_eq!(group.prompt_picks().unwrap(), [whole], "among others");
    assert!(agree * 100 >= 90 * exact.len());
}

/// **The state that a prompt keeps on its way is that of a prompt which ends there**, inside a lane, at a lane's and a pass's end,
/// in one walk and stopped in front of every layer, and the prompt's word is what it is where nothing is kept. A seat that goes
/// on from it behind the same cache rows has the words of the seat that read everything, prompts and decode rows alike.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_seat_goes_on_from_a_state_that_a_prompt_kept() {
    a_seat_goes_on_from_a_state_that_a_prompt_kept_over(group);
}

fn a_seat_goes_on_from_a_state_that_a_prompt_kept_over(open: Open) {
    let (words, _) = text();
    let window = 32_768;
    let mut group = open(4, 4, window);
    let places = seats_of(4, 4, window);
    let ids: Vec<_> = words.iter().map(|&token| RowToken::Id(token)).collect();
    let ids: Vec<_> = ids.iter().copied().cycle().take(20_000).collect();
    let budgets = [None, Some(std::time::Duration::ZERO)];
    for (rows, at) in [
        (49, 32),
        (1_100, 1_056),
        (5_000, 32),
        (5_000, 2_048),
        (5_000, 4_096),
        (5_000, 4_960),
        (8_225, 8_192),
        (17_000, 16_960),
    ] {
        let own = &ids[..rows];
        group.keeps_at(0, None);
        let whole = read(&mut group, 0, &[own], None);
        assert!(!group.has_kept(0, at));
        // the last row of a wide prompt is a decode row, and where none is wide a decode row is a prompt's
        assert_eq!(group.stands_in_a_prompt(0), group.wide.is_none());
        // the rows up to there, none of which is a decode row
        group.reset(1).unwrap();
        let chunk = SeatRows {
            seat: 1,
            tokens: &own[..at],
        };
        assert!(!group.prompt(&[chunk], &[], None).unwrap());
        assert!(group.stands_in_a_prompt(1));
        let ended = group.page(1).unwrap();
        for budget in budgets {
            let case = format!("{at} of {rows} rows, {budget:?}");
            group.keeps_at(2, Some(at));
            assert_eq!(read(&mut group, 2, &[own], budget), whole, "{case}");
            assert!(group.has_kept(2, at), "{case}");
            assert!(group.kept_page(2, at).unwrap() == ended, "{case}");
        }
        // a page that nobody waits for, into a seat on the blocks that the prompt wrote
        let card = Arc::clone(group.card(0).unwrap());
        let page = Arc::new(card.alloc_pinned(group.page_bytes()).unwrap());
        let out = group.read_kept_page((2, at), &page).unwrap();
        group.place_seat(3, &blocks_of(&places, 2)).unwrap();
        group.start_at(3, at).unwrap();
        let back = group.write_page(3, &page).unwrap();
        let rest = SeatRows {
            seat: 3,
            tokens: &own[at..],
        };
        assert!(!group.prompt(&[rest], &[0], None).unwrap());
        assert_eq!(group.prompt_picks().unwrap(), whole, "{at} of {rows} rows");
        out.wait().unwrap();
        back.wait().unwrap();
        assert!(out.is_complete() && page.as_slice() == ended);
        for (step, &token) in words.iter().enumerate().take(8) {
            let own = [0, 3].map(|seat| next(&mut group, seat, token));
            assert_eq!(own[0], own[1], "row {step} behind {at} of {rows} rows");
        }
        // what is given up keeps nothing
        group.reset(2).unwrap();
        assert!(!group.has_kept(2, at));
    }
    // what it costs, in turns
    for rows in [1_024, 7_168] {
        let mut took = [const { Vec::new() }; 2];
        for turn in 0..12 {
            let at = (turn % 2 == 1).then_some(rows - 32);
            group.keeps_at(0, at);
            let began = Instant::now();
            read(&mut group, 0, &[&ids[..rows]], None);
            took[turn % 2].push(began.elapsed().as_secs_f64() * 1e3);
        }
        took.iter_mut()
            .for_each(|took| took.sort_by(f64::total_cmp));
        eprintln!(
            "{rows} rows: {:.2?} ms with nothing kept, {:.2?} ms with a state",
            took[0], took[1]
        );
    }
}

/// **A seat that waited in host memory is the seat that never moved**: behind a prompt and decode rows, on other blocks and in
/// another seat's place, after somebody else wrote its own. Every card has its own pieces of the blocks, those of the store. A
/// place past the store has no effect, and the group goes on.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_seat_comes_back_from_host_memory_as_it_left() {
    a_seat_comes_back_from_host_memory_as_it_left_over(group);
}

fn a_seat_comes_back_from_host_memory_as_it_left_over(open: Open) {
    let (words, _) = text();
    let window = 32_768;
    let mut group = open(4, 4, window);
    let places = seats_of(4, 4, window);
    let ids: Vec<_> = words.iter().map(|&token| RowToken::Id(token)).collect();
    let ids: Vec<_> = ids.iter().copied().cycle().take(17_000).collect();
    let card = Arc::clone(group.card(0).unwrap());
    for (case, (rows, steps)) in [(5, 0), (1_100, 3), (17_000, 9)].into_iter().enumerate() {
        for seat in [0, 1] {
            read(&mut group, seat, &[&ids[..rows]], None);
            for &token in &words[..steps] {
                next(&mut group, seat, token);
            }
        }
        let blocks = (rows + steps).div_ceil(block_positions(4));
        let (own, mut other) = (blocks_of(&places, 1), blocks_of(&places, 3));
        other.reverse();
        let state = group.page_bytes();
        let bytes = state + 4 * blocks * BLOCK;
        let store = Arc::new(card.alloc_pinned(4096 + bytes).unwrap());
        let out = CopyDirection::Out;
        let before = store.as_slice().to_vec();
        let past = group.move_seat(1, &own[..blocks], (&store, 4097), out);
        assert!(past.is_err() && store.as_slice() == before);
        let began = Instant::now();
        group
            .move_seat(1, &own[..blocks], (&store, 4096), out)
            .unwrap();
        let left = began.elapsed();
        assert!(store.as_slice()[4096..4096 + state] == group.page(1).unwrap());
        let pieces = store.as_slice()[4096 + state..].chunks(blocks * BLOCK);
        for (rank, pieces) in group.ranks.iter().zip(pieces) {
            for (&id, image) in own.iter().zip(pieces.chunks(BLOCK)) {
                let mut held = vec![0; BLOCK];
                let own = rank.cache.view(id as usize * BLOCK, BLOCK).unwrap();
                own.read(&mut held).unwrap();
                assert!(held == image, "block {id} behind {rows} rows");
            }
        }
        // somebody else has the seat's blocks before it comes back
        read(&mut group, 1, &[&ids[7..][..rows.min(9_000)]], None);
        group.place_seat(3, &other).unwrap();
        group.start_at(3, rows + steps).unwrap();
        let began = Instant::now();
        group
            .move_seat(3, &other[..blocks], (&store, 4096), CopyDirection::In)
            .unwrap();
        let back = began.elapsed();
        eprintln!("{rows} rows, {bytes} bytes: out {left:.2?}, back {back:.2?}");
        for (step, &token) in words[steps..].iter().enumerate().take(16) {
            let own = [0, 3].map(|seat| next(&mut group, seat, token));
            assert_eq!(own[0], own[1], "row {step} of case {case}");
        }
    }
    // two seats wait at once beside a prompt call that stands, and each comes back in the other's place
    let texts = [&ids[..1_100], &ids[500..3_700]];
    let goes_on = |group: &mut NanoGroup, seat: usize| {
        let rows = words[..8].iter().map(|&token| next(group, seat, token));
        rows.collect::<Vec<_>>()
    };
    let alone = [0, 1].map(|n| {
        read(&mut group, n + 1, &[texts[n]], None);
        goes_on(&mut group, n + 1)
    });
    let whole = read(&mut group, 3, &[&ids[9..6_009]], None);
    for (n, text) in texts.iter().enumerate() {
        read(&mut group, n + 1, &[text], None);
    }
    group.reset(3).unwrap();
    let call = [SeatRows {
        seat: 3,
        tokens: &ids[9..6_009],
    }];
    let budget = Some(std::time::Duration::ZERO);
    assert!(group.prompt(&call, &[0], budget).unwrap());
    let room = group.page_bytes() + 200 * BLOCK;
    let store = Arc::new(card.alloc_pinned(2 * room).unwrap());
    let blocks = texts.map(|text| text.len().div_ceil(block_positions(4)));
    for n in [0, 1] {
        let own = &blocks_of(&places, n + 1)[..blocks[n]];
        let out = CopyDirection::Out;
        group
            .move_seat(n + 1, own, (&store, n * room), out)
            .unwrap();
        group.give_back(n + 1).unwrap();
    }
    for n in [1, 0] {
        let (seat, own) = (2 - n, blocks_of(&places, 2 - n));
        group.place_seat(seat, &own).unwrap();
        group.start_at(seat, texts[n].len()).unwrap();
        let back = CopyDirection::In;
        group
            .move_seat(seat, &own[..blocks[n]], (&store, n * room), back)
            .unwrap();
    }
    assert!(group.goes_on(&call, &[0]), "the call was given up");
    while group.prompt(&call, &[0], budget).unwrap() {}
    assert_eq!(group.prompt_picks().unwrap(), whole);
    for n in [0, 1] {
        assert_eq!(goes_on(&mut group, 2 - n), alone[n], "text {n}");
    }
}

/// The times of wide passes, a diagnostic. The turns of the last pass of each length stand beside them, in nanoseconds of the
/// clock that a trace has.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_wide_prompt_is_timed() {
    let (words, _) = text();
    let window = 32_768;
    let mut group = group(4, 1, window);
    let ids: Vec<_> = words.iter().map(|&token| RowToken::Id(token)).collect();
    let ids: Vec<_> = ids.iter().copied().cycle().take(window).collect();
    for rows in [
        32, 64, 128, 256, 512, 1024, 1536, 2048, 4096, 7168, 8192, 32_768,
    ] {
        let mut times = Vec::new();
        for _ in 0..4 {
            group.reset(0).unwrap();
            let chunk = SeatRows {
                seat: 0,
                tokens: &ids[..rows],
            };
            let began = Instant::now();
            assert!(!group.prompt(&[chunk], &[], None).unwrap());
            times.push(began.elapsed().as_secs_f64() * 1e3);
            group.prompt_picks().unwrap();
        }
        let least = times.iter().copied().fold(f64::MAX, f64::min);
        eprintln!(
            "{rows} rows: {times:.2?} ms, {:.0} rows/s",
            rows as f64 / least * 1e3
        );
        let turns = group.wide.as_ref().unwrap().turns.iter();
        let turns = turns.map(|turn| turn.duration_since(std::time::UNIX_EPOCH).unwrap());
        eprintln!(
            "turns {rows} {:?}",
            turns.map(|turn| turn.as_nanos()).collect::<Vec<_>>()
        );
    }
}

/// **Long prompts side by side in one call have their own words and bits**, and so has a prompt that begins in one call and ends
/// in the next: three whole prompts of some 5,000 rows beside the beginning of a fourth, then its rest beside a fifth.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn long_prompts_of_one_call_have_the_bits_of_prompts_alone() {
    long_prompts_of_one_call_have_the_bits_of_prompts_alone_over(group);
}

fn long_prompts_of_one_call_have_the_bits_of_prompts_alone_over(open: Open) {
    const LENGTHS: [usize; 5] = [5000, 5117, 4933, 4801, 5043];
    const BEGUN: usize = 1024;
    let (words, _) = text();
    let mut group = open(4, LENGTHS.len(), 8192);
    let ids = words.iter().map(|&token| RowToken::Id(token));
    let ids: Vec<_> = ids.cycle().take(9000).collect();
    let prompt = |seat: usize| &ids[701 * seat..][..LENGTHS[seat]];
    let alone: Vec<_> = (0..LENGTHS.len())
        .map(|seat| read(&mut group, seat, &[prompt(seat)], None)[0])
        .collect();
    let distinct = alone.iter().collect::<std::collections::BTreeSet<_>>();
    assert_eq!(distinct.len(), alone.len(), "prompts with other words");
    let part = |seat, rows: Range<usize>| SeatRows {
        seat,
        tokens: &prompt(seat)[rows],
    };
    let calls = [
        vec![
            part(0, 0..LENGTHS[0]),
            part(1, 0..LENGTHS[1]),
            part(2, 0..LENGTHS[2]),
            part(3, 0..BEGUN),
        ],
        vec![part(3, BEGUN..LENGTHS[3]), part(4, 0..LENGTHS[4])],
    ];
    for budget in [None, Some(std::time::Duration::ZERO)] {
        (0..LENGTHS.len()).for_each(|seat| group.reset(seat).unwrap());
        let mut picks = Vec::new();
        for (call, scored) in calls.iter().zip([&[0, 1, 2][..], &[0, 1]]) {
            let mut stops = 0;
            while group.prompt(call, scored, budget).unwrap() {
                stops += 1;
            }
            assert!(budget.is_none() == (stops == 0), "{stops} stops");
            picks.extend(group.prompt_picks().unwrap());
        }
        assert_eq!(picks, alone, "{budget:?}");
    }
}

/// The times of a call's rows as one client's run and as chunks of many clients, by turns, a diagnostic: with no row scored
/// and with every client's last.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_pass_of_one_client_is_timed_beside_one_of_many() {
    let (words, _) = text();
    let mut group = group(4, 32, 16_384);
    let ids = words.iter().map(|&token| RowToken::Id(token));
    let ids: Vec<_> = ids.cycle().take(3 * 16_384).collect();
    for rows in [4096, 8192, 16_384] {
        let clients = [1, 2, rows / 1024, rows / 512];
        let mut times = vec![[Vec::new(), Vec::new()]; clients.len()];
        for _ in 0..7 {
            for (&clients, times) in clients.iter().zip(&mut times) {
                for (scored, times) in [vec![], (0..clients).collect()].iter().zip(times) {
                    (0..clients).for_each(|seat| group.reset(seat).unwrap());
                    let chunks: Vec<_> = (0..clients)
                        .map(|seat| SeatRows {
                            seat,
                            tokens: &ids[1021 * seat..][..rows / clients],
                        })
                        .collect();
                    let began = Instant::now();
                    assert!(!group.prompt(&chunks, scored, None).unwrap());
                    group.prompt_picks().unwrap();
                    times.push(began.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        for (clients, times) in clients.iter().zip(&mut times) {
            for (times, name) in times.iter_mut().zip(["none", "every last"]) {
                times.sort_by(f64::total_cmp);
                let middle = times[times.len() / 2];
                eprintln!(
                    "{rows} rows of {clients} clients, {name} scored: {middle:.1} ms, {:.0} rows/s, all {times:.1?}",
                    rows as f64 / middle * 1e3
                );
            }
        }
    }
}

/// The numbers of a seat's record in slot `slot`, layer by layer and head by head, from cards of so many heads whose slots lie so
/// many bytes apart.
fn states(cards: &[(&DeviceBuffer, usize, usize)], slot: usize) -> Vec<f32> {
    let records: Vec<_> = cards
        .iter()
        .map(|&(records, heads, stride)| {
            let mut bytes = vec![0; record_bytes(heads)];
            let own = records.view(slot * stride, bytes.len()).unwrap();
            own.read(&mut bytes).unwrap();
            bytes
        })
        .collect();
    let layers = 0..places::LAYERS - places::SPARSE;
    let rows = layers.flat_map(|layer| {
        let cards = records.iter().zip(cards);
        cards.flat_map(move |(bytes, (_, heads, _))| {
            let row = heads * record_bytes(1) / (places::LAYERS - places::SPARSE);
            bytes[layer * row..][..row].as_chunks().0
        })
    });
    rows.map(|&bytes| f32::from_le_bytes(bytes)).collect()
}

/// The best word of each readout by the rows of the output matrix, and how far ahead of the next one it is.
fn words_of(readouts: &[f32], output: &Embeddings) -> Vec<(u32, f32)> {
    const WORDS: usize = places::VOCABULARY;
    let rows: Vec<_> = readouts.as_chunks::<WIDTH>().0.iter().collect();
    let threads = 16;
    let parts: Vec<Vec<[(u32, f32); 2]>> = std::thread::scope(|scope| {
        let work = (0..threads).map(|part| {
            let rows = &rows;
            scope.spawn(move || {
                let mut best = vec![[(u32::MAX, f32::MIN); 2]; rows.len()];
                let mut own = vec![0_f32; WIDTH];
                for word in part * WORDS / threads..(part + 1) * WORDS / threads {
                    output.row(word as u32, &mut own).unwrap();
                    for (best, row) in best.iter_mut().zip(rows) {
                        let mut sums = [0_f32; 16];
                        let lines = own.as_chunks::<16>().0.iter().zip(row.as_chunks::<16>().0);
                        for (a, b) in lines {
                            for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
                                *sum += a * b;
                            }
                        }
                        let score = sums.iter().sum::<f32>();
                        if score > best[0].1 {
                            *best = [(word as u32, score), best[0]];
                        } else if score > best[1].1 {
                            best[1] = (word as u32, score);
                        }
                    }
                }
                best
            })
        });
        let work: Vec<_> = work.collect();
        work.into_iter().map(|own| own.join().unwrap()).collect()
    });
    (0..rows.len())
        .map(|row| {
            let mut all: Vec<_> = parts.iter().flat_map(|part| part[row]).collect();
            all.sort_by(|a, b| b.1.total_cmp(&a.1));
            (all[0].0, all[0].1 - all[1].1)
        })
        .collect()
}

/// How far the rows of `own` lie from those of `equal`, each by its norm.
fn rows_apart(own: &[f32], equal: &[f32], width: usize) -> Vec<f64> {
    let square = |x: f32| f64::from(x) * f64::from(x);
    let rows = own.chunks_exact(width).zip(equal.chunks_exact(width));
    let rows = rows.map(|(own, equal)| {
        let apart = own.iter().zip(equal).map(|(a, b)| square(a - b));
        (apart.sum::<f64>() / equal.iter().map(|&x| square(x)).sum::<f64>()).sqrt()
    });
    rows.collect()
}

/// How far the rows of each routed layer lie from those of `equal`, with the most of the first such layer. Prints a line a layer.
fn sums_apart(own: &Seen, equal: &Seen) -> (f64, Vec<(usize, Vec<f64>)>) {
    // where the rows part: the sums of each routed layer by row, and the rows that pick other experts there
    let mut first = f64::MAX;
    let mut traces = Vec::new();
    for (id, sums) in &own.sums {
        let trace = rows_apart(sums, &equal.sums[id], places::LATENT);
        let mut rows = trace.clone();
        rows.sort_by(f64::total_cmp);
        traces.push((*id, trace));
        let picks = own.picks[id].iter().zip(&equal.picks[id]);
        let others = picks.filter(|(own, other)| {
            let sorted = |picks: &[usize; 10]| {
                let mut picks = *picks;
                picks.sort_unstable();
                picks
            };
            sorted(own) != sorted(other)
        });
        let [middle, most] = [rows[rows.len() / 2], rows[rows.len() - 1]];
        if first == f64::MAX {
            first = most;
        }
        let far = rows.iter().filter(|&&apart| apart > 0.01).count();
        let others = others.count();
        eprintln!(
            "layer {id}: sums {middle:.1e} apart in the middle row, {most:.1e} at most, {far} rows past 1 %, {others} with other picks"
        );
    }
    (first, traces)
}

/// Three cards, and four of which one has fewer heads and fewer hidden units, leave the states of four equal ones behind a
/// prompt: the same bits in front of the first experts, whose sums they round otherwise and no more than that. They leave the
/// same bits in any cut of the prompt. How the rounding grows from layer to layer, and the words that it changes, stand beside
/// those of decode rows.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model three times"]
fn cards_with_uneven_shares_leave_the_states_of_equal_ones() {
    const ROWS: usize = 3000;
    /// The rows whose words are compared.
    const LAST: usize = 400;
    let (words, _) = text();
    let words: Vec<_> = words.iter().copied().cycle().take(ROWS).collect();
    let positions = ROWS.next_multiple_of(BLOCK_POSITIONS);
    let mut kept = None;
    // the words behind the last rows as decode rows have them
    let mut slow = Vec::new();
    let [equal, decoded] = {
        let mut group = group(4, 1, positions);
        let ids: Vec<_> = words.iter().map(|&token| RowToken::Id(token)).collect();
        let mut run = |wide: bool| {
            match &mut group.wide {
                Some(own) if wide => own.seen = Some(Seen::default()),
                _ => group.wide = None,
            }
            group.reset(0).unwrap();
            let chunk = SeatRows {
                seat: 0,
                tokens: &ids,
            };
            assert!(!group.prompt(&[chunk], &[], None).unwrap());
            group.prompt_picks().unwrap();
            if let Some(own) = &mut group.wide {
                kept = own.seen.take();
            }
            let slot = group.seats().unwrap().slot(0).unwrap();
            let cards = group.ranks.iter();
            let cards: Vec<_> = cards.map(|rank| (&rank.records, 6, rank.slot)).collect();
            let behind = states(&cards, slot);
            if !wide {
                group.reset(0).unwrap();
                let first = SeatRows {
                    seat: 0,
                    tokens: &ids[..ROWS - LAST],
                };
                assert!(!group.prompt(&[first], &[], None).unwrap());
                group.prompt_picks().unwrap();
                for tokens in words[ROWS - LAST..].chunks(MOST_ROWS) {
                    let position = group.position(0);
                    let run = SpanRun {
                        seat: 0,
                        position,
                        tokens,
                    };
                    let picks = group.verify(&[run]).unwrap();
                    slow.extend(picks.iter().map(|pick| pick[0]));
                    group.keep(&[(0, tokens.len())]).unwrap();
                }
            }
            behind
        };
        [run(true), run(false)]
    };
    let kept = kept.unwrap();
    let layer = equal.len() / (places::LAYERS - places::SPARSE);
    // how far the states of each layer lie from those of four equal cards, by their norm
    let apart = |own: &[f32]| {
        let norm = |numbers: &mut dyn Iterator<Item = f32>| {
            let squares = numbers.map(|x| f64::from(x) * f64::from(x));
            squares.sum::<f64>().sqrt()
        };
        let layers = own.chunks(layer).zip(equal.chunks(layer));
        let layers = layers.map(|(own, equal)| {
            norm(&mut own.iter().zip(equal).map(|(a, b)| a - b)) / norm(&mut equal.iter().copied())
        });
        layers.collect::<Vec<_>>()
    };
    let decoded = apart(&decoded);
    eprintln!("decode rows: {decoded:.4?} of the norm apart");
    let routed = (0..places::LAYERS).position(|id| nemochonk_branches(id).unwrap().1 == 2);
    let before = (0..=routed.unwrap()).filter(|&id| !nemochonk_branches(id).unwrap().0);
    let before = before.count();
    for shares in [
        NanoPassShares::equal(3).unwrap(),
        NanoPassShares::of(&[7, 7, 7, 3], &[1152, 1152, 1152, 640]).unwrap(),
    ] {
        let count = shares.ranks().len();
        let heads: Vec<_> = shares.ranks().iter().map(|own| own.heads.len()).collect();
        let mut alone = WideAlone::open(&shares, 2, positions);
        let mut seen = None;
        for (seat, cuts) in [(0, &[0, ROWS][..]), (1, &[0, 1, 700, 2300, ROWS])] {
            for cut in cuts.windows(2) {
                let whole = cut[1] - cut[0] == ROWS;
                seen = alone
                    .pass(seat, cut[0], &words[cut[0]..cut[1]], whole)
                    .or(seen);
            }
        }
        let seen = seen.unwrap();
        let (first, traces) = sums_apart(&seen, &kept);
        let last = (ROWS - LAST) * WIDTH;
        let [met, equal_words] =
            [&seen, &kept].map(|seen| words_of(&seen.readouts[last..], &alone.output));
        let slow: Vec<_> = slow.iter().map(|&word| (word, 0.)).collect();
        for (name, met) in [
            (format!("{count} cards"), &met),
            ("decode rows".into(), &slow),
        ] {
            let pairs = met.iter().zip(&equal_words).enumerate();
            let others = pairs.filter(|(_, (a, b))| a.0 != b.0);
            let others: Vec<_> = others.map(|(row, (_, b))| (row, b.1)).collect();
            eprintln!(
                "{name}: {} of {LAST} words differ, the row and how far the best was ahead: {others:.2?}",
                others.len()
            );
            // the way of each such row through the layers of these cards, beside the row in the middle
            for (row, _) in others {
                let way = traces.iter().map(|(id, rows)| {
                    let own = rows[ROWS - LAST + row];
                    let below = rows.iter().filter(|&&other| other < own).count();
                    format!(
                        "{id}: {own:.1e} ({:.0} %)",
                        below as f64 * 100. / ROWS as f64
                    )
                });
                eprintln!("  row {row}: {}", way.collect::<Vec<_>>().join(", "));
            }
        }
        assert!(
            first < 1e-6,
            "the first experts have another share: {first}"
        );
        let records: Vec<_> = alone
            .own
            .iter()
            .zip(&heads)
            .map(|(own, &n)| (&own.0, n, record_bytes(n)))
            .collect();
        let [whole, cut] = [0, 1].map(|slot| states(&records, slot));
        let same = whole
            .iter()
            .zip(&cut)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "{heads:?} heads: other bits in other cuts");
        assert_eq!(whole.len(), equal.len());
        let own = apart(&whole);
        eprintln!("{heads:?} heads: {own:.4?} of the norm apart");
        assert!(
            own[..before].iter().all(|&apart| apart == 0.0),
            "{heads:?} heads"
        );
    }
}

/// **A prompt whose passes stop leaves the bits of one that never stops**, in front of every layer of some passes and wherever a
/// budget ends in the others, over four cards and over three, as deep as 200,000 positions. Printed with it: what the times of
/// the passes before foretold of a pass at three depths and what it took, and how far a call ran past its budget.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model twice"]
fn passes_that_stop_leave_the_bits_of_whole_ones_at_any_depth() {
    use std::time::Duration;
    const PASSES: usize = 25;
    const PASS: usize = 8192;
    /// The passes that are timed: they end at 8K, 32K and 200K.
    const TIMED: [usize; 3] = [0, 3, PASSES - 1];
    let (words, _) = text();
    let words: Vec<_> = words.iter().copied().cycle().take(PASSES * PASS).collect();
    let ms = |time: Duration| time.as_secs_f64() * 1e3;
    for count in [4, 3] {
        let shares = NanoPassShares::equal(count).unwrap();
        let heads: Vec<_> = shares.ranks().iter().map(|own| own.heads.len()).collect();
        let mut alone = WideAlone::open(&shares, 2, words.len());
        // three cards take two rows fewer
        let most = alone.wide.most().min(PASS) / 16 * 16;
        let same = |alone: &WideAlone| {
            let own = alone.own.iter().zip(&heads);
            let records: Vec<_> = own.map(|(own, &n)| (&own.0, n, record_bytes(n))).collect();
            let [whole, cut] = [0, 1].map(|slot| states(&records, slot));
            let mut both = whole.iter().zip(&cut);
            assert!(whole.iter().any(|x| *x != 0.0) && whole.iter().all(|x| x.is_finite()));
            both.all(|(a, b)| a.to_bits() == b.to_bits())
        };
        // passes of two depths that share a time: what is foretold of the longest layer must not run away
        let mut longest = Vec::new();
        for turn in 0..20 {
            let first = [3076, 7076][turn % 2];
            alone.walk([0, 2], first, &words[first..first + 1024], None);
            let layers = alone.wide.foretold.iter();
            let told = layers.filter_map(|&(_, told, took)| Some((ms(told?), ms(took))));
            longest.extend(told.max_by(|a, b| a.0.total_cmp(&b.0)));
        }
        eprintln!(
            "{count} cards, 1,024 rows that end at 4,100 and at 8,100 in turn, the longest foretold and what it took: {longest:.1?}"
        );
        let (mut stops, mut over) = (0, Vec::new());
        for (pass, tokens) in words.chunks(most).take(PASSES).enumerate() {
            let first = pass * most;
            if TIMED.contains(&pass) {
                for turn in ["first", "second", "third"] {
                    let took = alone.walk([0, 2], first, tokens, None);
                    let layers = &alone.wide.foretold;
                    let told: Vec<_> = layers
                        .iter()
                        .filter_map(|&(id, told, took)| Some((id, ms(told?), ms(took))))
                        .collect();
                    let sum = |of: fn(&(usize, f64, f64)) -> f64| told.iter().map(of).sum::<f64>();
                    let apart = |a: &(usize, f64, f64)| a.2 - a.1;
                    let late = told.iter().max_by(|a, b| apart(a).total_cmp(&apart(b)));
                    let early = told.iter().min_by(|a, b| apart(a).total_cmp(&apart(b)));
                    eprintln!(
                        "{count} cards, {turn} pass of {most} rows behind {first}: {:.1} ms, {} of {} layers foretold, {:.1} ms of them \
                         and {:.1} taken; latest {late:.1?}, earliest {early:.1?}",
                        ms(took[0]),
                        told.len(),
                        layers.len(),
                        sum(|own| own.1),
                        sum(|own| own.2),
                    );
                }
            }
            // how the longest layer behind a long text follows the rows of the pass
            if pass == PASSES - 1 {
                for rows in [2048, 4096, most, 2048, 4096, most] {
                    alone.walk([0, 2], first, &tokens[..rows], None);
                    let layers = alone.wide.foretold.iter();
                    let lone = layers.map(|&(id, _, took)| (id, ms(took)));
                    let lone = lone.max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                    eprintln!(
                        "{count} cards, {rows} rows behind {first}: the longest layer {:.1} ms (layer {})",
                        lone.1, lone.0
                    );
                }
            }
            alone.walk([0, 0], first, tokens, None);
            let budget = if TIMED.contains(&pass) {
                Duration::ZERO
            } else {
                Duration::from_millis([40, 75, 110, 160][pass % 4])
            };
            let calls = alone.walk([1, 1], first, tokens, Some(budget));
            stops += calls.len() - 1;
            if budget > Duration::ZERO {
                // a call runs a layer at least, also one that lasts longer than the budget
                let lone = alone.wide.foretold.iter().map(|&(_, _, took)| took);
                let lone = ms(lone.max().unwrap());
                over.extend(
                    calls
                        .iter()
                        .map(|&took| (ms(took) - ms(budget), pass, ms(budget), lone)),
                );
            }
            if TIMED.contains(&pass) {
                // in front of every layer but the first
                assert_eq!(calls.len(), places::LAYERS);
                assert!(same(&alone), "{count} cards: other bits behind {first}");
            }
        }
        assert!(same(&alone));
        over.sort_by(|a, b| b.0.total_cmp(&a.0));
        eprintln!(
            "{count} cards: {stops} stops, the same bits; past the budget by, ms, in pass, of budget, the pass's longest layer: {:.1?} of {} calls",
            &over[..6],
            over.len()
        );
    }
}

/// What the times of the passes before foretell of the first layer, of the last and of what follows it, and what each takes: of
/// passes whose rows leave readouts for the head and of passes that leave none, at three depths. A diagnostic.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model and the pinned drafter"]
fn the_ends_of_a_pass_take_what_is_foretold() {
    use tenta_pool_runtime::head_drafts::HeadSeat;
    use tenta_serving::dflash::{CATALOGUE, SERVING_NEMOCHONK_MTP, drafter_by_id};
    const ROWS: usize = 2048;
    const DEPTHS: [usize; 3] = [0, 28 * 1024, 196 * 1024];
    let entry = drafter_by_id(CATALOGUE, SERVING_NEMOCHONK_MTP).unwrap();
    let place = format!("drafters/{SERVING_NEMOCHONK_MTP}");
    let place = std::path::Path::new(tenta_test_models::cached(&place));
    let image = tenta_serving::mtp::NanoMtpImage::load_pinned(entry, place).unwrap();
    let window = DEPTHS[2] + 9 * ROWS;
    let (words, _) = text();
    let ids = words.iter().copied().cycle().take(window);
    let ids: Vec<_> = ids.map(RowToken::Id).collect();
    let mut group = group(4, 1, window);
    group.attach_head(&image.head, &image.bytes).unwrap();
    let joined = group.drafts_mut().unwrap();
    assert!(joined.joins(0, &mut HeadSeat::default()));
    let pass = |group: &mut NanoGroup, rows: usize, leaves: bool| {
        let drafts = group.drafts_mut().unwrap();
        let places = drafts.readouts(if leaves { 64 } else { 0 }, 0);
        drafts.leave(0, places);
        let first = group.position(0);
        let chunk = SeatRows {
            seat: 0,
            tokens: &ids[first..first + rows],
        };
        assert!(!group.prompt(&[chunk], &[], None).unwrap());
    };
    for depth in DEPTHS {
        if depth < group.position(0) {
            group.reset(0).unwrap();
        }
        while group.position(0) < depth {
            let rows = (depth - group.position(0)).min(8192);
            pass(&mut group, rows, false);
        }
        for turn in 0..8 {
            let leaves = turn % 2 == 1;
            if depth == 0 {
                group.reset(0).unwrap();
            }
            pass(&mut group, ROWS, leaves);
            let layers = &group.wide.as_ref().unwrap().foretold;
            let ms = |time: std::time::Duration| time.as_secs_f64() * 1e3;
            let both = layers
                .iter()
                .filter_map(|&(_, told, took)| Some((ms(told?), ms(took))));
            let all = both.fold((0., 0.), |sum, own| (sum.0 + own.0, sum.1 + own.1));
            let ends = [0, places::LAYERS - 1, places::LAYERS].map(|id| {
                let own = layers.iter().find(|own| own.0 == id);
                own.map(|&(_, told, took)| (told.map(ms), ms(took)))
            });
            eprintln!(
                "{ROWS} rows behind {depth}, turn {turn}, readouts {leaves}: foretold and taken, ms, first layer {:.2?}, last {:.2?}, \
                 behind it {:.2?}, all that was foretold {all:.1?}",
                ends[0], ends[1], ends[2]
            );
        }
    }
    group.prompt_picks().unwrap();
}

/// The wide pass of a prompt over shares of any size, with nothing that runs decode rows beside it.
struct WideAlone {
    wide: Wide,
    held: Vec<(Arc<[wide::WideLayer]>, [DeviceBuffer; 2])>,
    embeddings: Arc<Embeddings>,
    /// The rows of the output matrix.
    output: Embeddings,
    /// The records and the cache of each card, and the bytes of a record there.
    own: Vec<(DeviceBuffer, DeviceBuffer, usize)>,
    places: NanoSeatPlaces,
}

impl WideAlone {
    fn open(shares: &NanoPassShares, seats: usize, positions: usize) -> Self {
        let ranks = shares.ranks().len();
        let places = seats_of(ranks, seats, positions);
        // the room for the scores of a row goes by the window, which on a server is longer than any seat's blocks
        let bound = NanoSeatPlaces {
            window: SERVED_WINDOW / block_positions(ranks),
            ..places
        };
        let mut output = Vec::new();
        let (wide, held, embeddings, cards) = loaded(
            shares.ranks().len(),
            Some(&mut output),
            |context, address, metadata, cards| {
                GroupLoad::open_shares(context, address, metadata, cards, shares)
            },
            |load, manifest, cards| {
                let (held, embeddings, rows) = load.finish_shares(manifest, shares).unwrap();
                for (card, peer) in cards.iter().flat_map(|a| cards.iter().map(move |b| (a, b))) {
                    if !Arc::ptr_eq(card, peer) {
                        card.enable_peer_access(peer).unwrap();
                    }
                }
                let tensors = &manifest.tensors;
                let work = Wide::work(ranks, &bound).iter().sum();
                let works = cards.iter().map(|card| card.alloc(work).unwrap());
                let works = works.collect();
                let wide = Wide::bind(cards, works, shares.clone(), rows, tensors, &bound);
                let wide = wide.unwrap();
                (wide, held, embeddings, cards.to_vec())
            },
        );
        let zeroed = |card: &Arc<Card>, bytes: usize| {
            let buffer = card.alloc(bytes).unwrap();
            buffer.fill(0).unwrap();
            buffer
        };
        let own = cards.iter().zip(shares.ranks()).map(|(card, share)| {
            (
                // one more, for a pass whose state nobody goes on from
                zeroed(card, (seats + 1) * record_bytes(share.heads.len())),
                zeroed(card, places.blocks * BLOCK),
                record_bytes(share.heads.len()),
            )
        });
        let own = own.collect();
        let held = held.into_iter();
        let held = held.map(|(layers, buffers)| (layers.into(), buffers));
        Self {
            wide,
            held: held.collect(),
            embeddings: Arc::new(embeddings),
            output: Embeddings::of_rows(output, 34 * WIDTH / 32),
            own,
            places,
        }
    }

    /// One pass of a seat's rows from position `first` on, and what was seen inside it where that is asked for.
    fn pass(&mut self, seat: usize, first: usize, tokens: &[u32], look: bool) -> Option<Seen> {
        self.wide.seen = look.then(Seen::default);
        self.walk([seat, seat], first, tokens, None);
        self.wide.seen.take()
    }

    /// One pass from the state of the first of `slots` to the second. Each of its calls may take `budget`; the answer is how long
    /// each took.
    fn walk(
        &mut self,
        slots: [usize; 2],
        first: usize,
        tokens: &[u32],
        budget: Option<std::time::Duration>,
    ) -> Vec<std::time::Duration> {
        let mut calls = Vec::new();
        loop {
            let cards = self.held.iter().zip(&self.own);
            let cards = cards.map(|((layers, _), (records, cache, slot))| WideCard {
                layers: Arc::clone(layers),
                records: records.alias(0, records.len()).unwrap(),
                slot: *slot,
                cache: cache.alias(0, cache.len()).unwrap(),
            });
            let cards: Vec<_> = cards.collect();
            let run = WideRun {
                keeps: None,
                seat: slots[0],
                first,
                tokens: tokens.to_vec(),
                blocks: blocks_of(&self.places, slots[0]),
                from: slots[0],
                to: slots[1],
                left: Vec::new(),
            };
            let began = Instant::now();
            let until = budget.map(|budget| began + budget);
            let given = (cards, &self.embeddings, None);
            let ended = self.wide.pass(given, vec![run], until);
            calls.push(began.elapsed());
            if ended.unwrap() {
                return calls;
            }
        }
    }
}

/// What a text's next word costs behind each row: the negative logarithm of its chance by the rows of the output matrix.
fn losses_of(readouts: &[f32], next: &[u32], output: &Embeddings) -> Vec<f64> {
    const WORDS: usize = places::VOCABULARY;
    let rows: Vec<_> = readouts.as_chunks::<WIDTH>().0.iter().collect();
    assert_eq!(rows.len(), next.len());
    let threads = 32;
    // by thread and row, the sum of the powers of its words' scores and the score of the text's word where it is one of them
    let parts: Vec<Vec<(f64, f64)>> = std::thread::scope(|scope| {
        let work = (0..threads).map(|part| {
            let rows = &rows;
            scope.spawn(move || {
                let mut sums = vec![(0., 0.); rows.len()];
                let mut own = vec![0_f32; WIDTH];
                for word in part * WORDS / threads..(part + 1) * WORDS / threads {
                    output.row(word as u32, &mut own).unwrap();
                    for (index, row) in rows.iter().enumerate() {
                        let mut lanes = [0_f32; 16];
                        let lines = own.as_chunks::<16>().0.iter().zip(row.as_chunks::<16>().0);
                        for (a, b) in lines {
                            for ((sum, a), b) in lanes.iter_mut().zip(a).zip(b) {
                                *sum += a * b;
                            }
                        }
                        let score = f64::from(lanes.iter().sum::<f32>());
                        sums[index].0 += score.exp();
                        if next[index] as usize == word {
                            sums[index].1 = score;
                        }
                    }
                }
                sums
            })
        });
        let work: Vec<_> = work.collect();
        work.into_iter().map(|own| own.join().unwrap()).collect()
    });
    let row = |row: usize| {
        let sums = parts.iter().map(|part| part[row]);
        let (all, own) = sums.fold((0., 0.), |(all, own), next| (all + next.0, own + next.1));
        all.ln() - own
    };
    (0..rows.len()).map(row).collect()
}

/// [`losses_of`] a row whose scores a card has.
fn loss_of(scores: &[f32], next: u32) -> f64 {
    let all: f64 = scores.iter().map(|&score| f64::from(score).exp()).sum();
    all.ln() - f64::from(scores[next as usize])
}

/// What the texts' own words cost behind the rows of a prompt pass and behind decode rows after a prompt, over equal shares,
/// uneven ones and a span, each against rows that decode the same text one by one with `f32` activations.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model four times"]
fn the_loss_of_a_prompt_pass_stays_near_that_of_exact_rows() {
    const ROWS: usize = 2560;
    /// The rows of the prompt in front of decode rows.
    const PROMPT: usize = 2048;
    /// The rows of a prompt pass whose words are weighed.
    const EVERY: usize = 3;
    let kinds = [("usual", 5), ("code", 3)];
    let texts = kinds.iter().flat_map(|&(kind, count)| {
        (1..=count).map(move |index| {
            let path = tenta_test_models::path(&format!("whole/nano-loss-{kind}-{index}.txt"));
            let (words, _) = text_of(path);
            assert!(words.len() > ROWS, "{path}");
            (kind, words)
        })
    });
    let texts: Vec<_> = texts.collect();
    let next: Vec<Vec<u32>> = texts
        .iter()
        .map(|(_, words)| (0..ROWS).step_by(EVERY).map(|row| words[row + 1]).collect())
        .collect();
    let weighed = |seen: &Seen| -> Vec<f32> {
        let rows = seen.readouts.as_chunks::<WIDTH>().0.iter().step_by(EVERY);
        rows.flatten().copied().collect()
    };
    let positions = ROWS.next_multiple_of(BLOCK_POSITIONS);
    // the exact rows, and equal shares: behind each row of the pass, and behind decode rows after a prompt
    let mut output = Vec::new();
    let mut group = loaded(
        4,
        Some(&mut output),
        GroupLoad::open,
        |load, manifest, _| {
            let places = seats_of(4, 1, positions);
            let mut group = NanoGroup::new(load, manifest, places, true).unwrap();
            group.take(0).unwrap();
            group.place_seat(0, &blocks_of(&places, 0)).unwrap();
            group
        },
    );
    let output = Embeddings::of_rows(output, 34 * WIDTH / 32);
    let (mut exact, mut equal, mut behind) = (Vec::new(), Vec::new(), Vec::new());
    for ((_, words), next) in texts.iter().zip(&next) {
        let rows = |group: &mut NanoGroup, from: usize| -> Vec<f64> {
            let rows = (from..ROWS).map(|row| {
                let own = decode_row(group, 0, words[row]);
                group.step(&[own]).unwrap();
                loss_of(&group.scores(0).unwrap(), words[row + 1])
            });
            rows.collect()
        };
        group.reset(0).unwrap();
        exact.push(rows(&mut group, 0));
        let ids: Vec<_> = words.iter().map(|&token| RowToken::Id(token)).collect();
        let prompt = |group: &mut NanoGroup, tokens: &[RowToken]| {
            group.reset(0).unwrap();
            let chunk = SeatRows { seat: 0, tokens };
            assert!(!group.prompt(&[chunk], &[], None).unwrap());
            group.prompt_picks().unwrap();
        };
        group.wide.as_mut().unwrap().seen = Some(Seen::default());
        prompt(&mut group, &ids[..ROWS]);
        let seen = group.wide.as_mut().unwrap().seen.take().unwrap();
        equal.push(losses_of(&weighed(&seen), next, &output));
        prompt(&mut group, &ids[..PROMPT]);
        behind.push(rows(&mut group, PROMPT));
    }
    drop(group);
    let told = |name: &str, own: &[Vec<f64>], from: usize, every: usize| -> f64 {
        let mut most = f64::MIN;
        for (kind, _) in kinds {
            let mut sums = [0.; 2];
            let mut count = 0;
            for (((of, _), own), exact) in texts.iter().zip(own).zip(&exact) {
                if *of != kind {
                    continue;
                }
                let exact: Vec<_> = exact[from..].iter().step_by(every).collect();
                assert_eq!(own.len(), exact.len());
                let own = own.iter().sum::<f64>();
                let exact = exact.into_iter().sum::<f64>();
                eprintln!("  {name}, {kind}: {own:.2} nats against {exact:.2}");
                sums = [sums[0] + own, sums[1] + exact];
                count += 1;
            }
            let more = (sums[0] / sums[1] - 1.) * 100.;
            eprintln!(
                "{name}, {kind}, {count} texts: {:.2} nats against {:.2}, {more:+.3} %",
                sums[0], sums[1]
            );
            most = most.max(more);
        }
        most
    };
    let mut most = told("equal shares, rows of the pass", &equal, 0, EVERY);
    most = most.max(told("equal shares, decode rows behind", &behind, PROMPT, 1));
    for (name, shares) in [
        ("three cards", NanoPassShares::equal(3).unwrap()),
        (
            "7, 7, 7 and 3 heads",
            NanoPassShares::of(&[7, 7, 7, 3], &[1152, 1152, 1152, 640]).unwrap(),
        ),
    ] {
        // a seat for each text: nothing gives a record back here
        let mut alone = WideAlone::open(&shares, texts.len(), positions);
        let own = texts.iter().zip(&next).enumerate();
        let own = own.map(|(seat, ((_, words), next))| {
            let seen = alone.pass(seat, 0, &words[..ROWS], true).unwrap();
            losses_of(&weighed(&seen), next, &alone.output)
        });
        let own: Vec<_> = own.collect();
        most = most.max(told(name, &own, 0, EVERY));
    }
    let given: Vec<_> = texts
        .iter()
        .map(|(_, words)| words[..ROWS].to_vec())
        .collect();
    let mut span = Vec::new();
    rows_of_a_span(&given, ROWS - PROMPT, |text, row, _, scores| {
        span.resize_with(text + 1, Vec::new);
        span[text].push(loss_of(&scores, texts[text].1[PROMPT + row + 1]));
    });
    told("the span, decode rows behind", &span, PROMPT, 1);
    assert!(most < 0.5, "{most} % over the exact rows");
}

/// Decode rows of a span by layers over four cards, the last `last` of each text behind a prompt of the others. `then` takes the
/// text, the row, its best word and its scores.
fn rows_of_a_span(
    texts: &[Vec<u32>],
    last: usize,
    mut then: impl FnMut(usize, usize, u32, Vec<f32>),
) {
    let rows = texts.iter().map(Vec::len).max().unwrap();
    let places = seats_of(1, 1, rows.next_multiple_of(BLOCK_POSITIONS));
    let mut span = loaded(
        4,
        None,
        |context, address, metadata, cards| {
            let free: Vec<_> = cards
                .iter()
                .map(|card| card.free_memory().unwrap())
                .collect();
            let plan = NanoSeatPlan {
                places,
                coded_prompt: true,
                coded_turns: false,
                copies: NanoCopies::default(),
                tries: false,
                ends: Some(vec![10, 20, 30, 40]),
                slices: 1,
            };
            NanoTargetUpload::open(context, address, metadata, cards, &free, u64::MAX, plan)
        },
        |load, manifest, _| load.finish(manifest).unwrap(),
    );
    span.take(0).unwrap();
    span.place_seat(0, &blocks_of(&places, 0)).unwrap();
    for (index, text) in texts.iter().enumerate() {
        span.reset(0).unwrap();
        let (first, rest) = text.split_at(text.len() - last);
        let tokens: Vec<_> = first.iter().map(|&token| RowToken::Id(token)).collect();
        let chunk = SeatRows {
            seat: 0,
            tokens: &tokens,
        };
        assert!(!span.prompt(&[chunk], &[], None).unwrap());
        for (row, &token) in rest.iter().enumerate() {
            let own = SpanRow {
                seat: 0,
                position: span.position(0),
                token: SpanToken::Id(token),
            };
            let word = span.step(&[own]).unwrap()[0][0];
            then(index, row, word, span.scores(0).unwrap());
        }
    }
}

/// The best word behind each of the last `last` rows of the texts, and how far it is ahead, from [`rows_of_a_span`].
fn words_of_a_span(texts: &[Vec<u32>], last: usize) -> Vec<Vec<(u32, f32)>> {
    let mut words = vec![Vec::new(); texts.len()];
    rows_of_a_span(texts, last, |text, _, word, scores| {
        let others = scores.iter().enumerate();
        let others = others.filter(|&(other, _)| other != word as usize);
        let next = others.map(|(_, &score)| score).fold(f32::MIN, f32::max);
        words[text].push((word, scores[word as usize] - next));
    });
    words
}

/// Four equal shares whose parts an owner adds in another order differ from the same shares in the order of the layout by
/// rounding alone. How far that carries the rows of two texts, and which words it changes, is the measure of what shares of
/// other sizes may move.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn another_order_of_equal_shares_moves_rows_by_rounding_alone() {
    const ROWS: usize = 3000;
    const LAST: usize = 400;
    let paths = ["whole/nano-group-words.txt", "whole/nano-group-page.txt"];
    let texts = paths.map(|path| {
        let (words, _) = text_of(tenta_test_models::path(path));
        words.into_iter().cycle().take(ROWS).collect::<Vec<_>>()
    });
    let judge = words_of_a_span(&texts, LAST);
    let positions = ROWS.next_multiple_of(BLOCK_POSITIONS);
    let mut output = Vec::new();
    let open = GroupLoad::open;
    let mut group = loaded(4, Some(&mut output), open, |load, manifest, _| {
        let places = seats_of(4, 1, positions);
        let mut group = NanoGroup::new(load, manifest, places, true).unwrap();
        group.take(0).unwrap();
        group.place_seat(0, &blocks_of(&places, 0)).unwrap();
        group
    });
    let output = Embeddings::of_rows(output, 34 * WIDTH / 32);
    for ((path, text), judge) in paths.iter().zip(&texts).zip(&judge) {
        let ids: Vec<_> = text.iter().map(|&token| RowToken::Id(token)).collect();
        // the three ways to add four numbers two and two
        let mut runs = [[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 2, 1]].map(|order| {
            let wide = group.wide.as_mut().unwrap();
            (wide.order, wide.seen) = (order, Some(Seen::default()));
            group.reset(0).unwrap();
            let chunk = SeatRows {
                seat: 0,
                tokens: &ids,
            };
            assert!(!group.prompt(&[chunk], &[], None).unwrap());
            group.prompt_picks().unwrap();
            let seen = group.wide.as_mut().unwrap().seen.take().unwrap();
            let words = words_of(&seen.readouts[(ROWS - LAST) * WIDTH..], &output);
            (order, seen, words)
        });
        let (layout, others) = runs.split_first_mut().unwrap();
        let pairs = layout.2.iter().zip(judge).enumerate();
        let moved: Vec<_> = pairs.filter(|(_, (own, span))| own.0 != span.0).collect();
        eprintln!("{path}: {} of {LAST} words are not the span's", moved.len());
        for (row, (own, span)) in moved {
            eprintln!("  row {row}: {own:.2?} here, {span:.2?} on the span");
        }
        for (order, seen, words) in others {
            eprintln!("{path}, order {order:?}:");
            let (first, _) = sums_apart(seen, &layout.1);
            assert!(
                first < 1e-6,
                "another order moved more than rounding: {first}"
            );
            let pairs = layout.2.iter().zip(&*words).enumerate();
            let moved: Vec<_> = pairs.filter(|(_, (a, b))| a.0 != b.0).collect();
            eprintln!("{} of {LAST} words differ", moved.len());
            for (row, (own, other)) in moved {
                let span = judge[row];
                eprintln!(
                    "  row {row}: {own:.2?} in the layout's order, {other:.2?} here, {span:.2?} on the span"
                );
            }
        }
        group.wide.as_mut().unwrap().order = [0, 1, 2, 3];
    }
}

/// The group's words along a text that a span of the same file wrote: decode rows, rows that a seat tries and keeps some of, and
/// prompts have the same bits. Then the times of its passes, a diagnostic.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_group_agrees_with_the_text_of_a_span_and_is_timed() {
    let (words, begins) = text();
    let words = &words[..words.len().min(places::ATTENDED)];
    let given = &words[..words.len() - 1];
    let mut group = group(4, MOST_ROWS, places::ATTENDED);
    eprintln!("{:?} registers", group.registers());
    let began = Instant::now();
    let alone: Vec<_> = given
        .iter()
        .map(|&token| next(&mut group, 0, token))
        .collect();
    let each = began.elapsed().as_secs_f64() * 1e3 / alone.len() as f64;
    let own = alone[begins - 1..].iter().zip(&words[begins..]);
    let agree = own.filter(|(best, word)| best[0] == **word).count();
    let of = words.len() - begins;
    eprintln!("one row: {each:.3} ms a pass, {agree} of {of} words agree");
    // the same text in rows that may be taken back: every third run keeps only its first rows
    let mut tried = Vec::new();
    for turn in 0.. {
        let left = &given[tried.len()..];
        if left.is_empty() {
            break;
        }
        let run = &left[..left.len().min([1, 4, 32][turn % 3])];
        let position = group.position(1);
        let best = group
            .verify(&[SpanRun {
                seat: 1,
                position,
                tokens: run,
            }])
            .unwrap();
        let kept = if turn % 3 == 2 {
            run.len().div_ceil(2)
        } else {
            run.len()
        };
        group.keep(&[(1, kept)]).unwrap();
        tried.extend_from_slice(&best[..kept]);
    }
    assert_eq!(tried, alone, "tried rows");
    // as a prompt of two chunks, the first of which stops behind every pass and has a neighbour
    let ids: Vec<_> = given.iter().map(|&token| RowToken::Id(token)).collect();
    let (first, second) = ids.split_at(ids.len() / 2);
    let chunks = [
        SeatRows {
            seat: 2,
            tokens: first,
        },
        SeatRows {
            seat: 3,
            tokens: &ids[..37],
        },
    ];
    let whole =
        [first, &ids[..37]].map(|tokens| read(&mut group, 4, &[tokens], None).pop().unwrap());
    // a scored chunk ends in a decode row, so the rows behind it are compared with those behind another such chunk
    let last = read(&mut group, 4, &[first, second], None).pop().unwrap();
    let mut stops = 0;
    while group
        .prompt(&chunks, &[0, 1], Some(std::time::Duration::ZERO))
        .unwrap()
    {
        assert_eq!(group.position(2), 0);
        stops += 1;
    }
    let picks = group.prompt_picks().unwrap();
    assert_eq!(picks, whole, "a prompt");
    // the prompts' first rows are one wide pass, and their last ones a pass of decode rows
    assert_eq!(
        stops,
        places::LAYERS,
        "a budget that is over stops behind each layer of the wide pass"
    );
    let chunk = SeatRows {
        seat: 2,
        tokens: second,
    };
    assert!(!group.prompt(&[chunk], &[0], None).unwrap());
    assert_eq!(group.prompt_picks().unwrap(), [last]);
    let scores = group.scores(0).unwrap();
    assert_eq!(scores[last[0] as usize].to_bits(), last[2]);
    // the cards draw what the host draws from the same scores
    let params: Vec<_> = (0..8)
        .map(|n| SamplingParamsRepr {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 0,
            soft_cap: 0.,
            seed: 5 + n,
            position: 9,
        })
        .collect();
    let own: Vec<_> = params.iter().map(|&params| (0, params)).collect();
    for (drawn, params) in group.sampled(&own).unwrap().iter().zip(&params) {
        assert_eq!(drawn[0], SampledPickRepr::of_row(&scores, params).token);
    }
    for rows in [1, 2, 4, 8, 16, 32] {
        for seat in 0..rows {
            group.reset(seat).unwrap();
        }
        let line = |group: &NanoGroup| -> Vec<_> {
            (0..rows)
                .map(|seat| decode_row(group, seat, words[seat]))
                .collect()
        };
        let mut began = Instant::now();
        for turn in 0..108 {
            if turn == 8 {
                began = Instant::now();
            }
            let rows = line(&group);
            group.step(&rows).unwrap();
        }
        let each = began.elapsed().as_secs_f64() * 10.;
        eprintln!("{rows} seats: {each:.3} ms a pass");
    }
    assert!(agree * 100 >= 90 * of);
}

/// **Every row leaves the head what its definition reads** (`tenta_schedule::nemochonk::mtp_hidden`): the row that the output
/// matrix reads, normed and under its gains. So the matrix gives the score of the row's own pick again behind a decode row and
/// behind a guess of the head itself, and every card holds the same numbers. A prompt has a road of its own, where the middle row
/// leaves nearly what a decode row does; a single row may pick other experts by rounding alone
/// ([`another_order_of_equal_shares_moves_rows_by_rounding_alone`]) and lie far off.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn every_row_leaves_the_head_what_the_output_matrix_reads() {
    use tenta_pool_runtime::head_drafts::HeadSeat;
    use tenta_serving::dflash::{CATALOGUE, SERVING_NEMOCHONK_MTP, drafter_by_id};
    const ROWS: usize = 1024;
    const STEPS: usize = 33;
    let entry = drafter_by_id(CATALOGUE, SERVING_NEMOCHONK_MTP).unwrap();
    let place = format!("drafters/{SERVING_NEMOCHONK_MTP}");
    let place = std::path::Path::new(tenta_test_models::cached(&place));
    let image = tenta_serving::mtp::NanoMtpImage::load_pinned(entry, place).unwrap();
    let words: Vec<_> = text().0.into_iter().cycle().take(ROWS).collect();
    let ids: Vec<_> = words.iter().map(|&token| RowToken::Id(token)).collect();
    let mut output = Vec::new();
    let mut group = loaded(
        4,
        Some(&mut output),
        GroupLoad::open,
        |load, manifest, _| {
            let places = seats_of(4, 2, places::ATTENDED);
            let mut group = NanoGroup::new(load, manifest, places, true).unwrap();
            for seat in 0..2 {
                group.take(seat).unwrap();
                group.place_seat(seat, &blocks_of(&places, seat)).unwrap();
            }
            group
        },
    );
    let output = Embeddings::of_rows(output, 34 * WIDTH / 32);
    group.attach_head(&image.head, &image.bytes).unwrap();
    let dot = |a: &[f32], b: &[f32]| {
        let products = a.iter().zip(b).map(|(a, b)| f64::from(*a) * f64::from(*b));
        products.sum::<f64>()
    };
    let numbers = |group: &NanoGroup, at: &crate::nano_arena::Readout| {
        let head = group.head.as_ref().unwrap();
        let cards = (0..4).map(|rank| {
            let mut bytes = vec![0; WIDTH * 4];
            let place = head.places(rank, at.at(), 1).unwrap();
            place.read(&mut bytes).unwrap();
            bytes
        });
        let cards: Vec<_> = cards.collect();
        assert!(cards.iter().all(|own| *own == cards[0]));
        let own = cards[0].as_chunks::<4>().0.iter();
        own.map(|own| f32::from_le_bytes(*own)).collect::<Vec<_>>()
    };
    let scored = |row: &[f32], pick: [u32; 4], of: &str| {
        let mut own = vec![0_f32; WIDTH];
        output.row(pick[0], &mut own).unwrap();
        let (again, score) = (dot(row, &own), f64::from(f32::from_bits(pick[2])));
        eprintln!("{of}: score {score:.3}, from its readout {again:.3}");
        assert!((again / score - 1.).abs() < 0.03, "{of}");
    };
    let mut left = Vec::new();
    for (seat, rows) in [(0, ROWS), (1, ROWS - STEPS)] {
        let drafts = group.drafts_mut().unwrap();
        assert!(drafts.joins(seat, &mut HeadSeat::default()));
        let given = drafts.readouts(rows, 0);
        assert_eq!(given.len(), rows);
        drafts.leave(seat, given.clone());
        let tokens = &ids[..rows];
        let chunk = [SeatRows { seat, tokens }];
        while group.prompt(&chunk, &[0], None).unwrap() {}
        left.push(given);
    }
    let rows = (0..ROWS - STEPS).map(|row| {
        let before = row.checked_sub(1).map(|own| &left[1][own]);
        (words[row], before)
    });
    group.run_head(&[(1, 0, rows.collect())], false).unwrap();
    let mut before = left[1][ROWS - STEPS - 1].clone();
    let mut alike = Vec::new();
    for row in ROWS - STEPS..ROWS - 1 {
        let (mut token, mut reads) = (words[row], before);
        for ahead in 0..3 {
            let asked = (1, row + ahead, vec![(token, Some(&reads))]);
            let (pick, own) = group.run_head(&[asked], true).unwrap().remove(0);
            let of = format!("guess {ahead} behind row {row}");
            scored(&numbers(&group, &own), pick.record, &of);
            (token, reads) = (pick.record[0], own);
        }
        let drafts = group.drafts_mut().unwrap();
        let place = drafts.readouts(1, 0);
        drafts.leave(1, place.clone());
        before = place[0].clone();
        let pick = next(&mut group, 1, words[row]);
        let step = numbers(&group, &before);
        scored(&step, pick, &format!("row {row}"));
        let prompt = numbers(&group, &left[0][row]);
        let [own, other] = [&prompt, &step].map(|row| dot(row, row).sqrt());
        let near = dot(&prompt, &step) / (own * other);
        eprintln!("row {row}: lengths {own:.2} and {other:.2}, cosine {near:.5}");
        alike.push(near);
    }
    alike.sort_by(f64::total_cmp);
    let middle = alike[alike.len() / 2];
    eprintln!("the middle row has a cosine of {middle:.5}");
    assert!(middle > 0.99, "{alike:.3?}");
}

/// The prediction head guesses the next word of a text that the model wrote, and the one after it from its own readout. A guess
/// says nothing of the words, so the bar is one that a head of wrong rows is far from.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn the_head_guesses_the_words_of_a_text() {
    use tenta_pool_runtime::head_drafts::HeadSeat;
    use tenta_serving::dflash::{CATALOGUE, SERVING_NEMOCHONK_MTP, drafter_by_id};
    let entry = drafter_by_id(CATALOGUE, SERVING_NEMOCHONK_MTP).unwrap();
    let place = format!("drafters/{SERVING_NEMOCHONK_MTP}");
    let place = std::path::Path::new(tenta_test_models::cached(&place));
    let image = tenta_serving::mtp::NanoMtpImage::load_pinned(entry, place).unwrap();
    let (words, begins) = text();
    let mut group = group(4, 2, places::ATTENDED);
    group.attach_head(&image.head, &image.bytes).unwrap();
    let drafts = group.drafts_mut().unwrap();
    assert!(drafts.joins(0, &mut HeadSeat::default()));
    let given = drafts.readouts(begins, 0);
    drafts.leave(0, given.clone());
    let ids: Vec<_> = words.iter().map(|&token| RowToken::Id(token)).collect();
    let chunk = SeatRows {
        seat: 0,
        tokens: &ids[..begins],
    };
    assert!(!group.prompt(&[chunk], &[0], None).unwrap());
    let rows = (0..begins).map(|row| (words[row], row.checked_sub(1).map(|own| &given[own])));
    let began = Instant::now();
    group.run_head(&[(0, 0, rows.collect())], false).unwrap();
    let read = began.elapsed().as_secs_f64() * 1e3;
    let mut last = given[begins - 1].clone();
    let (mut right, mut both, mut shares) = (0, 0, [0.; 2]);
    let mut each = std::time::Duration::ZERO;
    let end = words.len() - 2;
    for at in begins..end {
        let mut asks = |group: &mut NanoGroup, at: usize, token: u32, before: &_| {
            let began = Instant::now();
            let row = (0, at, vec![(token, Some(before))]);
            let (pick, own) = group.run_head(&[row], true).unwrap().remove(0);
            each += began.elapsed();
            (pick, own)
        };
        let (first, own) = asks(&mut group, at, words[at], &last);
        let (second, _) = asks(&mut group, at + 1, first.record[0], &own);
        let holds = first.record[0] == words[at + 1];
        right += usize::from(holds);
        both += usize::from(holds && second.record[0] == words[at + 2]);
        shares[usize::from(holds)] += f64::from(first.share.unwrap());
        let drafts = group.drafts_mut().unwrap();
        let place = drafts.readouts(1, 0);
        drafts.leave(0, place.clone());
        last = place[0].clone();
        next(&mut group, 0, words[at]);
    }
    let of = end - begins;
    eprintln!(
        "{right} of {of} next words are right, {both} with the one after; the head is {:.3} sure where it is right and {:.3} where not",
        shares[1] / right as f64,
        shares[0] / (of - right) as f64
    );
    eprintln!(
        "a pass of one row {:.3} ms, {begins} rows read in {read:.3} ms",
        each.as_secs_f64() * 1e3 / (2 * of) as f64
    );
    assert!(right * 10 > of * 4);
}

/// A diagnostic: what a pass takes once its rows choose their positions, and that a row has the same bits alone and among
/// others there. The text is one over and over, which says nothing of the words.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn rows_that_choose_their_positions_have_the_same_bits_alone_and_together() {
    rows_that_choose_their_positions_have_the_same_bits_alone_and_together_over(group);
}

fn rows_that_choose_their_positions_have_the_same_bits_alone_and_together_over(open: Open) {
    let (words, _) = text();
    let window = 12_288;
    let mut group = open(4, 9, window);
    let ids: Vec<_> = words
        .iter()
        .cycle()
        .map(|&token| RowToken::Id(token))
        .take(window)
        .collect();
    let word = |position: usize| words[position % words.len()];
    for length in [2030, 2100, 5000, 12_000] {
        let began = Instant::now();
        for seat in [0, 1] {
            group.reset(seat).unwrap();
            let chunk = SeatRows {
                seat,
                tokens: &ids[..length],
            };
            assert!(!group.prompt(&[chunk], &[0], None).unwrap());
            group.prompt_picks().unwrap();
        }
        let prompt = 2. * length as f64 / began.elapsed().as_secs_f64();
        let began = Instant::now();
        let alone: Vec<_> = (length..length + 32)
            .map(|at| next(&mut group, 0, word(at)))
            .collect();
        let each = began.elapsed().as_secs_f64() * 1e3 / 32.;
        let run: Vec<_> = (length..length + 32).map(word).collect();
        let together = group
            .verify(&[SpanRun {
                seat: 1,
                position: length,
                tokens: &run,
            }])
            .unwrap();
        eprintln!(
            "behind {length} positions: {each:.3} ms a row, prompts at {prompt:.0} rows a second"
        );
        assert_eq!(alone, together, "behind {length} positions");
        assert!(alone.iter().all(|best| best[0] != u32::MAX));
    }
}

/// A narrow pass keeps the bits of the full product, including every vocabulary score, the recurrent
/// page and the continuation after verification keeps none, some or all of its rows.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn pairs_of_byte_planes_leave_the_bits_of_separate_products() {
    let (words, _) = text();
    let mut group = group(4, 2, 8_192);
    let ids: Vec<_> = words
        .iter()
        .copied()
        .cycle()
        .take(2_093)
        .map(RowToken::Id)
        .collect();
    let narrow: Vec<_> = group
        .ranks
        .iter()
        .map(|rank| Arc::clone(&rank.few))
        .collect();
    for seat in 0..2 {
        let _ = read(&mut group, seat, &[&ids], None);
    }
    for (round, (rows, keep)) in [(4, 2), (1, 1), (3, 3), (2, 1), (5, 5), (4, 0), (2, 0)]
        .into_iter()
        .enumerate()
    {
        let run = &words[round..round + rows];
        let mut results = Vec::new();
        for seat in 0..2 {
            for (rank, paired) in group.ranks.iter_mut().zip(&narrow) {
                rank.few = Arc::clone(if seat == 0 { &rank.chain } else { paired });
            }
            let at = group.position(seat);
            let best = group
                .verify(&[SpanRun {
                    seat,
                    position: at,
                    tokens: run,
                }])
                .unwrap();
            assert_eq!(best.len(), rows);
            let bits: Vec<_> = (0..rows)
                .map(|row| {
                    let scores = group.scores(row).unwrap();
                    assert!(!scores.is_empty());
                    scores.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                })
                .collect();
            if rows == 1 {
                // A single row advances the seat immediately, without a pending run.
                assert_eq!(keep, 1);
            } else if keep == 0 {
                group.drop_run(seat);
            } else {
                group.keep(&[(seat, keep)]).unwrap();
            }
            assert_eq!(group.position(seat), at + keep);
            let next_pick = next(&mut group, seat, words[round + rows]);
            group.idle().unwrap();
            let page = group.page(seat).unwrap();
            results.push((best, bits, next_pick, page));
        }
        let [(a, b, c, d), (e, f, g, h)] = results.as_slice() else {
            unreachable!()
        };
        assert_eq!(a, e, "picks of {rows} rows");
        assert!(b == f, "vocabulary scores of {rows} rows");
        assert_eq!(c, g, "next pick after {keep} of {rows} rows");
        assert!(d == h, "state after {keep} of {rows} rows");
    }
}

/// Rows whose scores do not fit together have the same bits in passes behind one another: runs of a verify, which are cut inside,
/// rounds that are queued and rows of a prompt that takes a decode row's jobs.
#[test]
#[ignore = "opens as many cards as a group has here and reads the whole MXFP4 model"]
fn rows_whose_scores_take_turns_have_the_same_bits() {
    const LENGTH: usize = 5000;
    const RUNS: [usize; 4] = [1, 7, 3, 5];
    let driver = Driver::load().unwrap();
    let count = [4, 2, 1]
        .into_iter()
        .find(|&count| driver.open(count as u32 - 1).is_ok());
    let (words, _) = text();
    let mut group = group(count.unwrap(), RUNS.len(), 12_288);
    let word = |position: usize| words[position % words.len()];
    let ids: Vec<_> = (0..LENGTH).map(|at| RowToken::Id(word(at))).collect();
    let more: Vec<_> = (0..40).map(|at| RowToken::Id(word(at))).collect();
    let run: Vec<_> = (LENGTH..LENGTH + 8).map(word).collect();
    let whole = group.places.seen.lines;
    // room for two rows, then for one
    let two = 2 * places::score_lines(LENGTH + 64);
    let mut answers = Vec::new();
    for (lines, replay) in [
        (whole, false),
        (two, false),
        (two - 1, false),
        (two - 1, true),
    ] {
        group.places.seen.lines = lines;
        let mut own = Vec::new();
        for seat in 0..RUNS.len() {
            own.extend(read(&mut group, seat, &[&ids], None));
        }
        let runs = RUNS.iter().enumerate();
        let runs = runs.map(|(seat, &rows)| SpanRun {
            seat,
            position: LENGTH,
            tokens: &run[..rows],
        });
        // Force cuts inside both a verification and its replay when no optional slots fit.
        if replay {
            group.lends(0);
            group.trim().unwrap();
        }
        let before = group.again.rows;
        own.extend(group.verify(&runs.collect::<Vec<_>>()).unwrap());
        let keeps: Vec<_> = RUNS.into_iter().enumerate().collect();
        group.keep(&keeps).unwrap();
        if replay {
            assert_eq!(group.again.rows - before, 7 + 3 + 5);
        }
        // two passes are as many as a round of this window has room for in host memory
        if lines >= two && group.chains() {
            for round in 0..2 {
                let rows = (0..RUNS.len()).map(|seat| SpanRow {
                    seat,
                    position: group.position(seat),
                    token: match round {
                        0 => SpanToken::Id(word(seat)),
                        _ => SpanToken::Picked(seat as u32),
                    },
                });
                let rows: Vec<_> = rows.collect();
                group.submit(&rows, &[], round).unwrap();
            }
            for round in 0..2 {
                own.extend(group.collect(round).unwrap());
            }
        } else {
            let rows = (0..RUNS.len()).map(|seat| decode_row(&group, seat, word(seat)));
            let rows: Vec<_> = rows.collect();
            let picks = group.step(&rows).unwrap();
            let rows = picks.iter().enumerate();
            let rows = rows.map(|(seat, pick)| decode_row(&group, seat, pick[0]));
            let rows: Vec<_> = rows.collect();
            own.extend(picks);
            own.extend(group.step(&rows).unwrap());
        }
        let wide = group.wide.take();
        let chunks = [1, 2].map(|seat| SeatRows {
            seat,
            tokens: &more,
        });
        while group.prompt(&chunks, &[0, 1], None).unwrap() {}
        own.extend(group.prompt_picks().unwrap());
        group.wide = wide;
        assert!(own.iter().all(|pick| pick[0] != u32::MAX));
        answers.push(own);
    }
    assert_eq!(answers[0], answers[1], "two rows a pass");
    assert_eq!(answers[0], answers[2], "a row a pass");
    assert_eq!(answers[0], answers[3], "a row a pass without spare slots");
}

/// A diagnostic for a look at a pass's inside: what every card's work holds behind the stages that `nano-group-stages.txt`
/// names, each from a run of its own of the position it names, and the times of every job of a pass, as files in the
/// folder of temporary files.
#[test]
#[ignore = "opens the first four cards, reads the whole MXFP4 model and writes what a pass left"]
fn the_inside_of_a_pass_is_written() {
    use crate::emitter::kernels::nano_chain::{TIMES, nano_chain_timed};
    let folder = std::env::temp_dir();
    let (words, _) = text();
    let mut group = group(4, MOST_ROWS, places::ATTENDED);
    eprintln!("{:?}", group.places);
    eprintln!("{} jobs", group.ranks[0].passes[&1].count);
    for (n, rank) in group.ranks.iter().enumerate() {
        eprintln!("card {n}: work at {}", rank.work.address());
    }
    let wanted = std::fs::read_to_string(folder.join("nano-group-stages.txt")).unwrap();
    for line in wanted.lines() {
        let mut numbers = line.split_whitespace().map(|n| n.parse::<usize>().unwrap());
        let (position, stage) = (numbers.next().unwrap(), numbers.next().unwrap());
        // the rows of the pass: the words from the position on, one behind another in one seat
        let rows = numbers.next().unwrap_or(1);
        group.reset(0).unwrap();
        for &token in &words[..position] {
            next(&mut group, 0, token);
        }
        group.last_stage = Some(stage);
        let line = SpanRun {
            seat: 0,
            position,
            tokens: &words[position..position + rows],
        };
        group.verify(&[line]).unwrap();
        group.last_stage = None;
        for (n, rank) in group.ranks.iter().enumerate() {
            for (name, from) in [("work", &rank.work), ("records", &rank.records)] {
                let bytes = if name == "work" {
                    group.places.bytes
                } else {
                    record_bytes(HEADS / group.ranks.len())
                };
                let mut to = vec![0; bytes];
                from.view(0, bytes).unwrap().read(&mut to).unwrap();
                let file = if rows == 1 {
                    format!("group-{name}-{position}-{stage}-{n}.bin")
                } else {
                    format!("group-{name}-{position}-{stage}-{n}-of-{rows}.bin")
                };
                std::fs::write(folder.join(file), to).unwrap();
            }
        }
    }
    let modules = ModuleMap::new();
    for rows in [1, 8, 32] {
        let count = group.ranks[0].passes[&rows].count;
        // the first card's jobs, and where its stages end
        let pass = &group.ranks[0].passes[&rows];
        let jobs = pass.jobs();
        std::fs::write(folder.join(format!("group-jobs-{rows}.bin")), jobs).unwrap();
        let ends: Vec<_> = pass.ends.iter().map(usize::to_string).collect();
        std::fs::write(
            folder.join(format!("group-ends-{rows}.txt")),
            ends.join(" "),
        )
        .unwrap();
        for rank in &mut group.ranks {
            let card = Arc::clone(rank.work.card());
            let target = target_of(&card).unwrap();
            let kernel = if rows <= GROUP / 2 {
                nano_chain_few(target, true).unwrap()
            } else {
                nano_chain_timed(target, RowForm::Codes).unwrap()
            };
            let chain = modules.load(&card, &kernel.descriptor, &kernel.image);
            rank.timed = Some((chain.unwrap(), card.alloc(count * TIMES).unwrap()));
        }
        for seat in 0..rows {
            group.reset(seat).unwrap();
        }
        let began = Instant::now();
        for _ in 0..50 {
            let line: Vec<_> = (0..rows)
                .map(|seat| decode_row(&group, seat, words[seat]))
                .collect();
            group.step(&line).unwrap();
        }
        let each = began.elapsed().as_secs_f64() * 20.;
        eprintln!("{rows} rows, with their times noted: {each:.3} ms a pass");
        for (n, rank) in group.ranks.iter_mut().enumerate() {
            let (_, buffer) = rank.timed.take().unwrap();
            let mut times = vec![0; count * TIMES];
            buffer.read(&mut times).unwrap();
            std::fs::write(folder.join(format!("group-times-{rows}-{n}.bin")), times).unwrap();
        }
    }
}

/// Print what a pass of `rows` rows of each of `seats` seats takes behind a prompt of `length`, and by what its jobs do: how
/// much later the last job of each stage ends than everything before it, and what the blocks were busy with.
fn time_stages(group: &mut NanoGroup, words: &[u32], seats: usize, length: usize, rows: usize) {
    use crate::emitter::kernels::nano_chain::JOB;
    use crate::emitter::kernels::nano_chain::{TIMES, nano_chain_timed};
    const TURNS: usize = 40;
    let modules = ModuleMap::new();
    let all = seats * rows;
    let mut each = [0.; 2];
    for (timed, each) in each.iter_mut().enumerate() {
        let count = group.ranks[0].passes[&all].count;
        for rank in group.ranks.iter_mut().filter(|_| timed == 1) {
            let card = Arc::clone(rank.work.card());
            let target = target_of(&card).unwrap();
            let form = rank.held.share.form();
            let kernel = if form == RowForm::Codes && all <= GROUP / 2 {
                nano_chain_few(target, true).unwrap()
            } else {
                nano_chain_timed(target, form).unwrap()
            };
            let chain = modules.load(&card, &kernel.descriptor, &kernel.image);
            rank.timed = Some((chain.unwrap(), card.alloc(count * TIMES).unwrap()));
        }
        let began = Instant::now();
        for _ in 0..TURNS {
            let runs = (0..seats).map(|seat| SpanRun {
                seat,
                position: group.position(seat),
                tokens: &words[seat..seat + rows],
            });
            let runs: Vec<_> = runs.collect();
            group.verify(&runs).unwrap();
            for seat in 0..seats {
                group.drop_run(seat);
            }
        }
        *each = began.elapsed().as_secs_f64() * 1e3 / TURNS as f64;
    }
    eprintln!(
        "{seats} seats of {rows} rows behind {length}: {each:.3?} ms a pass, plain and timed"
    );
    let pass = &group.ranks[0].passes[&all];
    let jobs = pass.jobs();
    let (count, ends) = (pass.count, pass.ends.clone());
    for (index, rank) in group.ranks.iter_mut().enumerate() {
        let (_, buffer) = rank.timed.take().unwrap();
        let mut times = vec![0; count * TIMES];
        buffer.read(&mut times).unwrap();
        let times: Vec<[u64; 4]> = times
            .as_chunks::<TIMES>()
            .0
            .iter()
            .map(|own| [0, 1, 2, 3].map(|n| u64::from_le_bytes(own.as_chunks().0[n])))
            .collect();
        // by kind: how much the pass grew behind its stages, and its blocks' busy time
        let mut kinds = [[0_u64; 2]; 32];
        let mut order = Vec::with_capacity(ends.len());
        let mut first = 0;
        // jobs that a pass leaves out have no times
        let begins = times.iter().map(|own| own[0]).filter(|&at| at > 0);
        let mut ended = begins.min().unwrap();
        for &end in &ends {
            let kind = usize::from(jobs[first * JOB]);
            let last = times[first..end].iter().map(|own| own[2]).max();
            let last = last.unwrap_or(0);
            kinds[kind][0] += last.saturating_sub(ended);
            let grew = last.saturating_sub(ended) / 1000;
            order.push(format!("{kind}x{} {grew}", end - first));
            ended = ended.max(last);
            for own in &times[first..end] {
                kinds[kind][1] += own[2].saturating_sub(own[1]);
            }
            first = end;
        }
        let kinds = kinds.iter().enumerate().filter(|(_, own)| own[1] > 0);
        let kinds = kinds
            .map(|(kind, own)| format!("{kind}: {} us, busy {} us", own[0] / 1000, own[1] / 1000));
        eprintln!("  {}", kinds.collect::<Vec<_>>().join("; "));
        // the stages of the first card in their order, by kind and jobs
        if index == 0 {
            eprintln!("  {}", order.join(", "));
        }
    }
}

/// The times of a pass of rows behind texts of several lengths, by stage. A diagnostic.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_pass_behind_a_long_text_is_timed_by_its_stages() {
    a_pass_behind_a_long_text_is_timed_by_its_stages_over(group, &[1024, 7168, 28_672], &[1, 3]);
}

fn a_pass_behind_a_long_text_is_timed_by_its_stages_over(
    open: Open,
    lengths: &[usize],
    runs: &[usize],
) {
    let (words, _) = text();
    let mut group = open(4, 1, 32_768);
    let ids: Vec<_> = words.iter().map(|&token| RowToken::Id(token)).collect();
    for &length in lengths {
        let prompt: Vec<_> = ids.iter().copied().cycle().take(length).collect();
        read(&mut group, 0, &[&prompt], None);
        for &rows in runs {
            time_stages(&mut group, &words, 1, length, rows);
        }
    }
}

/// The same of a pass of many seats.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_pass_of_many_seats_is_timed_by_its_stages() {
    const LENGTH: usize = 1024;
    let (words, _) = text();
    let mut group = group(4, 32, 2048);
    let ids: Vec<_> = words.iter().map(|&token| RowToken::Id(token)).collect();
    for seat in 0..32 {
        let prompt: Vec<_> = ids
            .iter()
            .copied()
            .cycle()
            .skip(17 * seat)
            .take(LENGTH)
            .collect();
        read(&mut group, seat, &[&prompt], None);
    }
    for (seats, rows) in [(8, 1), (16, 1), (32, 1), (8, 4)] {
        time_stages(&mut group, &words, seats, LENGTH, rows);
    }
}

/// The driver takes the programs of a group.
#[test]
#[ignore = "opens card 0"]
fn a_card_builds_the_programs_of_a_group() {
    use crate::emitter::kernels::nano_chain::{
        nano_chain_arrange, nano_chain_arrange_bf16, nano_chain_numbers,
    };
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(&card).unwrap();
    let modules = ModuleMap::new();
    let kernels = [
        nano_chain(target).unwrap(),
        nano_chain_few(target, false).unwrap(),
        nano_chain_arrange(target, RowForm::Codes).unwrap(),
        nano_chain_numbers(target).unwrap(),
        nano_chain_arrange(target, RowForm::Numbers).unwrap(),
        nano_chain_arrange_bf16(target).unwrap(),
    ];
    for kernel in &kernels {
        let text = std::env::temp_dir().join(format!("{}.ptx", kernel.descriptor.name));
        std::fs::write(text, kernel.image.text()).unwrap();
        let program = modules
            .load(&card, &kernel.descriptor, &kernel.image)
            .unwrap();
        println!("{:?}", program.attributes());
    }
}

/// Rounds that are queued behind one another have the picks of rounds that the host reads one by one, greedy rows and drawn
/// ones, in one pass and in two. Then the time between two rounds of either kind, a diagnostic.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn rounds_behind_one_another_have_the_picks_of_rounds_alone() {
    rounds_behind_one_another_have_the_picks_of_rounds_alone_over(group);
}

fn rounds_behind_one_another_have_the_picks_of_rounds_alone_over(open: Open) {
    const SEATS: usize = 40;
    const TURNS: usize = 12;
    let (words, _) = text();
    let mut group = open(4, SEATS, 4 * block_positions(4));
    assert!(group.chains(), "the cards wait for no word of the host");
    let begins = |group: &mut NanoGroup| {
        for seat in 0..SEATS {
            group.reset(seat).unwrap();
        }
    };
    let draw = |seat: usize, turn: usize| SamplingParamsRepr {
        temperature: 0.7,
        top_p: 0.95,
        top_k: 20,
        soft_cap: 0.,
        seed: 11 + seat as u64,
        position: turn as u64,
    };
    // one seat of `each` draws
    let draws = |seats: usize, turn: usize, each: usize| -> Vec<_> {
        let drawn = (0..seats).filter(|seat| seat % each == each / 2);
        drawn.map(|seat| (seat as u32, draw(seat, turn))).collect()
    };
    let round = |group: &NanoGroup, tokens: &[SpanToken]| -> Vec<_> {
        let rows = tokens.iter().enumerate();
        rows.map(|(seat, &token)| SpanRow {
            seat,
            position: group.position(seat),
            token,
        })
        .collect()
    };
    let each = |turn: usize| if turn.is_multiple_of(2) { 3 } else { 1 };
    for seats in [1, 5, 32, SEATS] {
        let first: Vec<_> = words[..seats]
            .iter()
            .map(|&word| SpanToken::Id(word))
            .collect();
        begins(&mut group);
        let mut alone = Vec::new();
        let mut tokens = first.clone();
        for turn in 0..TURNS {
            let rows = round(&group, &tokens);
            let mut picks = group.step(&rows).unwrap();
            let asked = draws(seats, turn, each(turn));
            let drawn = group.sampled(&asked).unwrap();
            for ((seat, _), drawn) in asked.iter().zip(drawn) {
                picks[*seat as usize] = drawn;
            }
            tokens = picks.iter().map(|pick| SpanToken::Id(pick[0])).collect();
            alone.push(picks);
        }
        begins(&mut group);
        let picked: Vec<_> = (0..seats as u32).map(SpanToken::Picked).collect();
        let mut behind = Vec::new();
        for turn in 0..TURNS {
            let tokens = if turn == 0 { &first } else { &picked };
            let rows = round(&group, tokens);
            group
                .submit(&rows, &draws(seats, turn, each(turn)), turn % 2)
                .unwrap();
            if turn > 0 {
                behind.push(group.collect((turn + 1) % 2).unwrap());
            }
        }
        behind.push(group.collect((TURNS + 1) % 2).unwrap());
        assert!(group.all_done().unwrap());
        for (turn, (alone, behind)) in alone.iter().zip(&behind).enumerate() {
            assert_eq!(alone, behind, "{seats} seats, round {turn}");
        }
        // the time of a round: read by the host, then behind one another
        const TIMED: usize = 60;
        for drawn in [None, Some(3), Some(1)] {
            let asked = |turn| drawn.map_or_else(Vec::new, |each| draws(seats, turn, each));
            begins(&mut group);
            let mut tokens = first.clone();
            let began = Instant::now();
            for turn in 0..TIMED {
                let rows = round(&group, &tokens);
                let picks = group.step(&rows).unwrap();
                group.sampled(&asked(turn)).unwrap();
                tokens = picks.iter().map(|pick| SpanToken::Id(pick[0])).collect();
            }
            let alone = began.elapsed().as_secs_f64() * 1e3 / TIMED as f64;
            begins(&mut group);
            let began = Instant::now();
            for turn in 0..TIMED {
                let tokens = if turn == 0 { &first } else { &picked };
                let rows = round(&group, tokens);
                group.submit(&rows, &asked(turn), turn % 2).unwrap();
                if turn > 0 {
                    group.collect((turn + 1) % 2).unwrap();
                }
            }
            group.collect((TIMED + 1) % 2).unwrap();
            let behind = began.elapsed().as_secs_f64() * 1e3 / TIMED as f64;
            eprintln!(
                "{seats} seats, one of {drawn:?} draws: {alone:.3} ms a round alone, {behind:.3} behind one another"
            );
        }
    }
    // blocks that are named while the round before runs: the host waits for no card, and the rounds have the same picks
    const NAMED: usize = 32;
    const BLOCK: usize = block_positions(4);
    const LONG: usize = 2 * BLOCK + 2;
    let places = seats_of(4, SEATS, 4 * BLOCK);
    let first: Vec<_> = words[..NAMED]
        .iter()
        .map(|&word| SpanToken::Id(word))
        .collect();
    let picked: Vec<_> = (0..NAMED as u32).map(SpanToken::Picked).collect();
    let mut picks = [Vec::new(), Vec::new()];
    for (late, picks) in picks.iter_mut().enumerate() {
        begins(&mut group);
        for seat in 0..NAMED {
            let own = blocks_of(&places, seat);
            // the names that lie behind the first one are of no use until they are written
            let other: Vec<_> = own.iter().rev().copied().collect();
            group.place_seat(seat, &other).unwrap();
            let named = if late == 1 { &own[..1] } else { &own };
            group.place_seat(seat, named).unwrap();
        }
        for turn in 0..LONG {
            if late == 1 && turn > 0 && turn.is_multiple_of(BLOCK) {
                for seat in 0..NAMED {
                    let own = blocks_of(&places, seat);
                    let named = &own[..=turn / BLOCK];
                    group.place_seat(seat, named).unwrap();
                }
                assert!(!group.all_done().unwrap(), "a name waited for a round");
            }
            let rows = round(&group, if turn == 0 { &first } else { &picked });
            group.submit(&rows, &[], turn % 2).unwrap();
            if turn > 0 {
                picks.push(group.collect((turn + 1) % 2).unwrap());
            }
        }
        picks.push(group.collect((LONG + 1) % 2).unwrap());
    }
    assert_eq!(picks[0], picks[1]);
}

/// A group that is loaded, used and dropped several times in one process leaves the cards and the host the same memory every time, though
/// their contexts stay ([`Card`]'s drop): what stays is the contexts' own, once.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model six times"]
fn a_group_that_is_loaded_again_leaves_the_cards_the_same_memory() {
    const SEATS: usize = 4;
    /// What the driver may keep more or less of a context between two loads.
    const APART: u64 = 32 << 20;
    const LOADS: usize = 6;
    /// What the process may grow by at the load where it grows least. A leak grows at every load. The system's allocator does not:
    /// it keeps freed memory in many areas, and a load that falls into others added 98, 145 and 193 MB, at one load in each of
    /// three runs. Three runs of eight loads were flat to 2 MB from the third load on, or, with one area alone, ended below
    /// the first.
    /// A leak of less than this a load passes.
    const EVERY: u64 = 8 << 20;
    let (words, _) = text();
    let at: Vec<_> = {
        let driver = Driver::load().unwrap();
        let cards = (0..4).map(|n| driver.open(n).unwrap());
        let at = cards.map(|card| {
            let info = card.info();
            (info.pci_domain, info.pci_bus, info.pci_device)
        });
        at.collect()
    };
    let free = || -> Vec<u64> {
        let free = at.iter().map(|&(domain, bus, device)| {
            crate::driver::ffi::nvml_free_memory(domain, bus, device).unwrap()
        });
        free.collect()
    };
    let resident = || -> u64 {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let line = status.lines().find_map(|line| line.strip_prefix("VmRSS:"));
        let number = line.and_then(|line| line.split_whitespace().next());
        number.unwrap().parse::<u64>().unwrap() << 10
    };
    let before = free();
    let (mut left, mut own) = (Vec::new(), Vec::new());
    for turn in 0..LOADS {
        let mut group = group(4, SEATS, 4096);
        let prompt = words.iter().cycle().take(2048);
        let prompt = prompt.map(|&word| RowToken::Id(word));
        let prompt: Vec<_> = prompt.collect();
        read(&mut group, 0, &[&prompt], None);
        for &word in &words[..32] {
            let rows: Vec<_> = (0..SEATS)
                .map(|seat| decode_row(&group, seat, word))
                .collect();
            group.step(&rows).unwrap();
        }
        let held = free();
        drop(group);
        left.push(free());
        own.push(resident());
        eprintln!("load {turn}: the process has {} MB", own[turn] >> 20);
        for card in 0..4 {
            eprintln!(
                "load {turn}, card {card}: {} MB free before the first, {} with the group, {} behind it",
                before[card] >> 20,
                held[card] >> 20,
                left[turn][card] >> 20
            );
        }
    }
    for own in &left[1..] {
        for (own, first) in own.iter().zip(&left[0]) {
            assert!(own.abs_diff(*first) <= APART, "{left:?}");
        }
    }
    let grown = own.windows(2).map(|own| own[1].saturating_sub(own[0]));
    assert!(grown.min() <= Some(EVERY), "{own:?}");
}

/// A prompt call that stands between two passes keeps the sums of its chunks, whatever the seats beside it run: a round and a
/// verify of more rows than a pass has, whose own sums stay as well.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_call_that_stands_answers_its_own_scores_behind_rounds_and_verifies() {
    const BESIDE: usize = 33;
    let (words, _) = text();
    let places = seats_of(4, BESIDE + 2, 4 * block_positions(4));
    let mut group = group(4, BESIDE + 2, 4 * block_positions(4));
    a_cut_seat_leaves_its_prompt(&mut group, &blocks_of(&places, 0), &words);
    // every row of the prompt is a decode row, so that a pass ends with a chunk
    group.wide = None;
    let chunks: [Vec<_>; 2] = [0, 40].map(|at| {
        let own = words[at..at + MOST_ROWS].iter();
        own.map(|&word| RowToken::Id(word)).collect()
    });
    // the scores behind both chunks, and those of the rows that ran beside them
    let mut answers = Vec::new();
    for beside in [None, Some(false), Some(true)] {
        for seat in 0..BESIDE + 2 {
            group.reset(seat).unwrap();
        }
        let call = chunks.iter().zip(BESIDE..);
        let call = call.map(|(tokens, seat)| SeatRows { seat, tokens });
        let call: Vec<_> = call.collect();
        let budget = std::time::Duration::from_nanos(1);
        assert!(group.prompt(&call, &[0, 1], Some(budget)).unwrap());
        if let Some(verify) = beside {
            let picks = if verify {
                let runs = words[..2 * BESIDE].chunks(2).enumerate();
                let runs = runs.map(|(seat, tokens)| SpanRun {
                    seat,
                    position: 0,
                    tokens,
                });
                let runs: Vec<_> = runs.collect();
                group.verify(&runs).unwrap()
            } else {
                let rows = (0..BESIDE).map(|seat| decode_row(&group, seat, words[seat]));
                let rows: Vec<_> = rows.collect();
                group.step(&rows).unwrap()
            };
            // every row's sums are its own still: their greatest is its pick
            for (row, pick) in picks.iter().enumerate() {
                let scores = group.scores(row).unwrap();
                assert_eq!(scores[pick[0] as usize].to_bits(), pick[2], "row {row}");
                assert!(scores.iter().all(|&score| score <= f32::from_bits(pick[2])));
            }
        }
        while group.prompt(&call, &[0, 1], Some(budget)).unwrap() {}
        let picks = group.prompt_picks().unwrap();
        answers.push((picks, [0, 1].map(|row| group.scores(row).unwrap())));
    }
    for beside in &answers[1..] {
        assert_eq!(answers[0].0, beside.0);
        assert!(answers[0].1 == beside.1, "the scores are another request's");
    }
}

/// **A run whose states found no memory is the run that had a slot a row.** Seats verify in rounds, more of them than passes
/// have slots for, and keep none, some or all of their rows, neighbours in one commit and in the next: once with a slot behind
/// every row, and once with none, where the kept rows run again. The picks, the scores, the states, the cache rows and what the
/// rows leave for the head are the same bits round by round, and so are the rows and a prompt that the seats go on with.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model and the pinned drafter"]
fn rows_that_run_again_leave_the_bits_of_rows_with_slots() {
    use tenta_pool_runtime::head_drafts::HeadSeat;
    use tenta_serving::dflash::{CATALOGUE, SERVING_NEMOCHONK_MTP, drafter_by_id};
    const SEATS: usize = 20;
    const ROUNDS: usize = 12;
    /// The seat whose rows leave something for the head.
    const DRAFTS: usize = 3;
    let entry = drafter_by_id(CATALOGUE, SERVING_NEMOCHONK_MTP).unwrap();
    let place = format!("drafters/{SERVING_NEMOCHONK_MTP}");
    let place = std::path::Path::new(tenta_test_models::cached(&place));
    let image = tenta_serving::mtp::NanoMtpImage::load_pinned(entry, place).unwrap();
    let (words, _) = text();
    let window = 2 * block_positions(4);
    let places = seats_of(4, SEATS, window);
    let mut group = group(4, SEATS, window);
    group.attach_head(&image.head, &image.bytes).unwrap();
    let joined = group.drafts_mut().unwrap();
    assert!(joined.joins(DRAFTS, &mut HeadSeat::default()));
    let word = |seat: usize, position: usize| words[(97 * seat + position) % words.len()];
    // a run has one to five rows, of which the seat keeps none, some or all
    let tries = |seat: usize, round: usize| 1 + (seat + round) % 5;
    let keeps = |seat: usize, round: usize| match (tries(seat, round), (2 * seat + round) % 3) {
        (1, _) => 1,
        (_, 0) => 0,
        (rows, 1) => rows - 1,
        (rows, _) => rows,
    };
    let round_of = |group: &mut NanoGroup, round: usize| {
        let given = group.drafts_mut().unwrap();
        let given_rows = given.readouts(tries(DRAFTS, round), 0);
        assert_eq!(given_rows.len(), tries(DRAFTS, round));
        given.leave(DRAFTS, given_rows.clone());
        let tokens: Vec<Vec<_>> = (0..SEATS)
            .map(|seat| {
                let first = group.position(seat);
                let rows = first..first + tries(seat, round);
                rows.map(|position| word(seat, position)).collect()
            })
            .collect();
        let runs = tokens.iter().enumerate().map(|(seat, tokens)| SpanRun {
            seat,
            position: group.position(seat),
            tokens,
        });
        let runs: Vec<_> = runs.collect();
        (group.verify(&runs).unwrap(), given_rows)
    };
    let left = |group: &NanoGroup, given: &[crate::nano_arena::Readout]| {
        let head = group.head.as_ref().unwrap();
        let mut all = Vec::new();
        for (rank, given) in (0..4).flat_map(|rank| given.iter().map(move |own| (rank, own))) {
            let mut bytes = vec![0; WIDTH * 4];
            let place = head.places(rank, given.at(), 1).unwrap();
            place.read(&mut bytes).unwrap();
            all.push(bytes);
        }
        all
    };
    // what a round leaves of each seat: its position, its state and the rows of its cache on every card
    let stands = |group: &NanoGroup| {
        group.idle().unwrap();
        let seats = (0..SEATS).map(|seat| {
            let position = group.position(seat);
            let mut bytes = Vec::new();
            let blocks = blocks_of(&places, seat);
            for rank in &group.ranks {
                for &block in &blocks[..position.div_ceil(block_positions(4))] {
                    let mut own = vec![0; BLOCK];
                    let place = rank.cache.view(block as usize * BLOCK, BLOCK).unwrap();
                    place.read(&mut own).unwrap();
                    bytes.extend(own);
                }
            }
            (position, group.page(seat).unwrap(), bytes)
        });
        seats.collect::<Vec<_>>()
    };
    let mut sides = Vec::new();
    for slots in [true, false] {
        for seat in 0..SEATS {
            group.reset(seat).unwrap();
        }
        // a call gives few slots memory, so that a round has them all behind some calls
        group.lends(if slots { u64::MAX } else { 0 });
        if slots {
            for _ in 0..8 {
                round_of(&mut group, 4);
                (0..SEATS).for_each(|seat| group.drop_run(seat));
                (0..SEATS).for_each(|seat| group.reset(seat).unwrap());
            }
        } else {
            group.trim().unwrap();
        }
        // whole blocks are compared, so the rows that nobody has written are alike on both sides
        group.idle().unwrap();
        for rank in &group.ranks {
            let all = places.blocks * BLOCK;
            rank.cache.view(0, all).unwrap().fill(0).unwrap();
        }
        let before = group.again.rows;
        let (mut answers, mut owed, mut took) = (Vec::new(), 0, 0.);
        for round in 0..ROUNDS {
            let began = Instant::now();
            let (picks, given) = round_of(&mut group, round);
            took += began.elapsed().as_secs_f64() * 1e3;
            let scores = [0, picks.len() - 1].map(|row| group.scores(row).unwrap());
            let of_head = left(&group, &given);
            let commits = (0..SEATS).map(|seat| (seat, keeps(seat, round)));
            let commits: Vec<_> = commits
                .filter(|&(seat, _)| tries(seat, round) > 1)
                .collect();
            let kept = commits.iter().map(|own| own.1 as u64);
            owed += if slots { 0 } else { kept.sum::<u64>() };
            // half of the seats in a commit of their own, neighbours in both
            let (even, odd): (Vec<_>, Vec<_>) = commits.into_iter().partition(|own| own.0 % 2 == 0);
            let began = Instant::now();
            group.keep(&even).unwrap();
            group.keep(&odd).unwrap();
            took += began.elapsed().as_secs_f64() * 1e3;
            assert_eq!(
                of_head,
                left(&group, &given),
                "round {round}: rows for the head"
            );
            answers.push((picks, scores, of_head, stands(&group)));
        }
        assert_eq!(group.again.rows - before, owed, "rows that ran again");
        eprintln!(
            "slots {slots}: {owed} rows again, {:.2} ms a round with its commits",
            took / ROUNDS as f64
        );
        // the seats go on: a row each, then a prompt
        let rows =
            (0..SEATS).map(|seat| decode_row(&group, seat, word(seat, group.position(seat))));
        let rows: Vec<_> = rows.collect();
        let steps = group.step(&rows).unwrap();
        let ids: Vec<_> = words[..20]
            .iter()
            .map(|&token| RowToken::Id(token))
            .collect();
        let chunks = [4, 5].map(|seat| SeatRows { seat, tokens: &ids });
        assert!(!group.prompt(&chunks, &[0, 1], None).unwrap());
        let prompts = group.prompt_picks().unwrap();
        sides.push((answers, steps, prompts, stands(&group)));
    }
    let [slots, again] = [&sides[0], &sides[1]];
    for (round, (slots, again)) in slots.0.iter().zip(&again.0).enumerate() {
        assert_eq!(slots.0, again.0, "round {round}: picks");
        assert!(slots.1 == again.1, "round {round}: scores");
        assert!(slots.2 == again.2, "round {round}: rows for the head");
        for (seat, (slots, again)) in slots.3.iter().zip(&again.3).enumerate() {
            let same = (slots.0 == again.0, slots.1 == again.1, slots.2 == again.2);
            assert_eq!(same, (true, true, true), "round {round}, seat {seat}");
        }
    }
    assert_eq!(
        (&slots.1, &slots.2),
        (&again.1, &again.2),
        "rows behind the rounds"
    );
    assert!(slots.3 == again.3, "states behind the rounds");
}

/// **Prompts in a room that holds few of them have the bits of prompts in a whole one**: three of them behind texts of their own in
/// one call, which run as one pass, as passes of the seats that fit, and in a room that grows while a pass stands in it.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_small_room_leaves_the_bits_of_a_whole_one() {
    const BEHIND: [usize; 3] = [4096, 9000, 2048];
    const ROWS: [usize; 3] = [2100, 1900, 700];
    let (words, _) = text();
    let ids = words.iter().map(|&token| RowToken::Id(token));
    let ids: Vec<_> = ids.cycle().take(16_384).collect();
    // The full room is capped at one seat's window. Leave room for all three
    // prefixes after rounding both sizes to whole device granules.
    let mut group = group(4, BEHIND.len(), 24_576);
    let whole = group.prompt_room()[0];
    let part = |seat: usize, rows: Range<usize>| SeatRows {
        seat,
        tokens: &ids[701 * seat..][rows],
    };
    let call: Vec<_> = (0..BEHIND.len())
        .map(|seat| part(seat, BEHIND[seat]..BEHIND[seat] + ROWS[seat]))
        .collect();
    let scored = [0, 1, 2];
    let lengths = scored.map(|seat| BEHIND[seat] + ROWS[seat]);
    let longest = group.prompt_room_bytes(&[lengths[1]]);
    let together = group.prompt_room_bytes(&lengths);
    assert!(0 < longest && longest < together && together <= whole);
    let mut answers = Vec::new();
    for (room, lent) in [(whole, u64::MAX), (longest, 0), (longest, u64::MAX), (0, 0)] {
        for (seat, &behind) in BEHIND.iter().enumerate() {
            group.reset(seat).unwrap();
            assert!(!group.prompt(&[part(seat, 0..behind)], &[], None).unwrap());
            group.prompt_picks().unwrap();
        }
        assert!(group.size_prompt_room(room).unwrap());
        assert_eq!(group.prompt_room(), [room, 0]);
        group.lends(lent);
        let began = Instant::now();
        let budget = Some(std::time::Duration::ZERO);
        let mut stops = 0;
        while group.prompt(&call, &scored, budget).unwrap() {
            stops += 1;
            let [mapped, stands] = group.prompt_room();
            assert!(stands == 0 || stands == mapped);
            // a promise that comes meanwhile may ask for more of it, and none for less than the pass has
            if stands > 0 && lent == 0 {
                assert!(group.size_prompt_room(0).is_err());
                assert!(
                    group
                        .size_prompt_room(whole.min(mapped + (2 << 20)))
                        .unwrap()
                );
            }
        }
        eprintln!(
            "room {room}, lent {}: {stops} stops, {:?}",
            lent > 0,
            began.elapsed()
        );
        let picks = group.prompt_picks().unwrap();
        let scores = scored.map(|row| group.scores(row).unwrap());
        let pages = scored.map(|seat| group.page(seat).unwrap());
        answers.push((picks, scores, pages));
    }
    for (index, other) in answers.iter().enumerate().skip(1) {
        assert_eq!(answers[0].0, other.0, "picks of way {index}");
        assert!(answers[0].1 == other.1, "scores of way {index}");
        assert!(answers[0].2 == other.2, "states of way {index}");
    }
}

/// **A copy between ranges that were mapped in pieces has the bits and the rate of one between allocations**: every card sends its
/// quarter to the others over the edges of the pieces, one pair both ways and all twelve ways at once, while a range grows.
#[test]
#[ignore = "opens the first four cards"]
fn cards_copy_into_ranges_mapped_in_pieces() {
    const REGION: usize = 32 << 20;
    const PIECE: usize = 22 << 20;
    const ROUNDS: usize = 8;
    let driver = Driver::load().unwrap();
    let cards: Vec<_> = (0..4).map(|own| driver.open(own).unwrap()).collect();
    for (own, card) in cards.iter().enumerate() {
        for (_, peer) in cards.iter().enumerate().filter(|(other, _)| *other != own) {
            card.enable_peer_access(peer).unwrap();
        }
    }
    let bytes = cards.len() * REGION;
    let open = |card: &Arc<Card>| {
        let mut map = card.reserve_growable(bytes + PIECE, 2 << 20).unwrap();
        map.open_to(&cards);
        for at in (0..bytes).step_by(PIECE) {
            map.map(at, PIECE.min(bytes - at)).unwrap();
        }
        map
    };
    let mut maps: Vec<_> = cards.iter().map(open).collect();
    let ranges: Vec<_> = maps.iter().map(|map| map.buffer()).collect();
    let plain: Vec<_> = cards
        .iter()
        .map(|card| card.alloc(bytes).unwrap())
        .collect();
    let text = |card: usize| -> Vec<u8> {
        let words = 0..REGION as u32 / 4;
        let words = words.map(|word| word.wrapping_mul(0x9e37_79b9) ^ card as u32);
        words.flat_map(u32::to_le_bytes).collect()
    };
    let texts: Vec<_> = (0..cards.len()).map(text).collect();
    let all = (0..4).flat_map(|from| (0..4).map(move |to| (from, to)));
    let all: Vec<_> = all.filter(|(from, to)| from != to).collect();
    for (name, rooms) in [("range", &ranges), ("allocation", &plain)] {
        for ways in [
            &[(0, 1)][..],
            &[(0, 1), (1, 0)],
            &[(2, 3), (3, 2)],
            &all[..],
        ] {
            for (own, room) in rooms.iter().enumerate() {
                room.view(0, bytes).unwrap().fill(0).unwrap();
                let region = room.view(own * REGION, REGION).unwrap();
                region.write(&texts[own]).unwrap();
                cards[own].synchronize().unwrap();
            }
            let stream = |&(from, _): &(usize, usize)| wide::exchange_stream(&cards[from]).unwrap();
            let streams: Vec<_> = ways.iter().map(stream).collect();
            let began = Instant::now();
            for _ in 0..ROUNDS {
                for (&(from, to), stream) in ways.iter().zip(&streams) {
                    let part = |room: &DeviceBuffer| room.alias(from * REGION, REGION).unwrap();
                    let (source, target) = (part(&rooms[from]), part(&rooms[to]));
                    target.copy_from_async(&source, REGION, stream).unwrap();
                }
            }
            let grows = name == "range" && ways.len() == all.len();
            if grows {
                for map in &mut maps {
                    map.map(bytes, PIECE).unwrap();
                }
            }
            for stream in &streams {
                stream.synchronize().unwrap();
            }
            let rate = (ROUNDS * ways.len() * REGION) as f64 / began.elapsed().as_secs_f64() / 1e9;
            let grew = if grows { ", growing" } else { "" };
            eprintln!("{name}, {} ways{grew}: {rate:.1} GB/s together", ways.len());
            for &(from, to) in ways {
                let mut own = vec![0; REGION];
                let region = rooms[to].view(from * REGION, REGION).unwrap();
                region.read(&mut own).unwrap();
                assert!(own == texts[from], "{name}, card {from} to {to}");
            }
        }
    }
}

/// A slot gets memory on every card or on none, whichever card has no room for it, and a slot that went and came back leaves its
/// neighbours as they were.
#[test]
#[ignore = "opens the first four cards"]
fn a_slot_has_memory_on_every_card_or_on_none() {
    use tenta_pool_runtime::state_slots::SlotMemory;
    const SLOTS: usize = 6;
    let driver = Driver::load().unwrap();
    for count in [1, 2, 4] {
        let cards: Vec<_> = (0..count).map(|n| driver.open(n).unwrap()).collect();
        for short in 0..cards.len() {
            let mut records = records::SlotRanges::open(&cards, SLOTS).unwrap();
            let slot = records.slot();
            let ledgers = cards
                .iter()
                .map(|_| tenta_cache::device_ledger::DeviceLedger::new());
            let ledgers: Vec<_> = ledgers.collect();
            let accounts = ledgers.iter().enumerate().map(|(card, ledger)| {
                let slots = if card == short { 3 } else { SLOTS };
                let granule = cards[card].growable_granule().unwrap();
                Arc::new(
                    ledger
                        .account((slots * slot) as u64, granule as u64)
                        .unwrap(),
                )
            });
            records.attach(&accounts.collect::<Vec<_>>()).unwrap();
            let maps = |records: &mut records::SlotRanges, own| records.map_slot(own).unwrap();
            assert!([0, 2, 5].into_iter().all(|own| maps(&mut records, own)));
            assert!(
                !maps(&mut records, 1),
                "{count} cards, card {short} is full"
            );
            for ledger in &ledgers {
                assert_eq!(ledger.backed(), 3 * slot as u64);
            }
            let write = |records: &records::SlotRanges, own: usize, byte| {
                for rank in 0..cards.len() {
                    let all = records.buffer(rank).unwrap();
                    all.view(own * slot, slot).unwrap().fill(byte).unwrap();
                }
            };
            for (own, byte) in [(0, 1), (2, 2), (5, 5)] {
                write(&records, own, byte);
            }
            records.unmap_slot(2).unwrap();
            assert!(maps(&mut records, 1));
            write(&records, 1, 9);
            for rank in 0..cards.len() {
                let all = records.buffer(rank).unwrap();
                for (own, byte) in [(0, 1), (1, 9), (5, 5)] {
                    let mut bytes = vec![0; slot];
                    all.view(own * slot, slot)
                        .unwrap()
                        .read(&mut bytes)
                        .unwrap();
                    assert!(bytes.iter().all(|&own| own == byte), "slot {own}");
                }
            }
        }
    }
}

/// A seat that loses blocks while its own wide pass stands leaves the call, whose layers have gathered what lay in them: with the
/// blocks back the prompt begins anew and has the picks of one that never stopped.
fn a_cut_seat_leaves_its_prompt(group: &mut NanoGroup, blocks: &[u32], words: &[u32]) {
    let ids = words.iter().cycle().take(3 * block_positions(4));
    let ids: Vec<_> = ids.map(|&word| RowToken::Id(word)).collect();
    let whole = read(group, 0, &[&ids], None);
    group.reset(0).unwrap();
    let call = [SeatRows {
        seat: 0,
        tokens: &ids,
    }];
    let budget = std::time::Duration::from_nanos(1);
    assert!(group.wide.is_some() && group.prompt(&call, &[0], Some(budget)).unwrap());
    group.place_seat(0, blocks).unwrap();
    assert!(group.reads(0), "the same blocks ended the call");
    group.place_seat(0, &blocks[..1]).unwrap();
    assert!(
        !group.reads(0),
        "the call went on over blocks that are gone"
    );
    group.place_seat(0, blocks).unwrap();
    assert_eq!(whole, read(group, 0, &[&ids], Some(budget)));
}

/// A pass that fails ends the group: nobody goes on with its prompt, its round or a page of its states, no card has work on its way
/// then, and what waits for the host's word got it.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_pass_that_fails_ends_the_group() {
    let (words, _) = text();
    let places = seats_of(4, 3, 4 * block_positions(4));
    let mut group = group(4, 3, 4 * block_positions(4));
    // a wide pass with layers of it on their way
    let tokens: Vec<_> = words[..40].iter().map(|&word| RowToken::Id(word)).collect();
    let call = [SeatRows {
        seat: 0,
        tokens: &tokens,
    }];
    group.wide.as_mut().unwrap().fails = Some(9);
    assert!(group.prompt(&call, &[0], None).is_err());
    assert_eq!(group.wide.as_ref().unwrap().fails, None);
    group.idle().unwrap();
    assert!(group.prompt(&call, &[0], None).is_err());
    let row = [decode_row(&group, 1, words[0])];
    assert!(group.step(&row).is_err() && group.submit(&row, &[], 0).is_err());
    assert!(group.page(0).is_err());
    assert_eq!(group.position(0), 0);
    group.wide = None;
    let again = |group: &mut NanoGroup| {
        group.lost.store(false, Ordering::Release);
        for rank in &group.ranks {
            let lost = rank.work.view(group.places.lost, 4).unwrap();
            lost.fill(0).unwrap();
        }
        // the cards may have flags of the pass that failed
        group.stamp += 1000;
        for seat in 0..3 {
            group.reset(seat).unwrap();
        }
    };
    again(&mut group);
    for card in 0..4 {
        group.ranks[card].refused.set(true);
        assert!(group.prompt(&call, &[0], None).is_err());
        assert!(group.prompt(&call, &[0], None).is_err(), "card {card}");
        assert_eq!(group.position(0), 0);
        assert!(group.page(0).is_err());
        again(&mut group);
        let first = [decode_row(&group, 1, words[0])];
        group.submit(&first, &[], 0).unwrap();
        let next = [SpanRow {
            seat: 1,
            position: 1,
            token: SpanToken::Picked(0),
        }];
        group.ranks[card].refused.set(true);
        assert!(group.submit(&next, &[], 1).is_err());
        // the word that the cards waited for came, or this would not return
        group.idle().unwrap();
        assert!(group.submit(&next, &[], 1).is_err() && group.step(&first).is_err());
        again(&mut group);
        // a card that has not got a seat's new names would write to another seat's blocks
        let own = blocks_of(&places, 1);
        let other: Vec<_> = own.iter().rev().copied().collect();
        group.ranks[card].refused.set(true);
        assert!(group.place_seat(1, &other).is_err());
        assert!(group.place_seat(1, &other).is_err() && group.step(&first).is_err());
        again(&mut group);
        group.place_seat(1, &own).unwrap();
        // a seat that only some cards brought back is no seat
        let bytes = group.page_bytes() + own.len() * group.ranks.len() * BLOCK;
        let store = Arc::new(group.card(0).unwrap().alloc_pinned(bytes).unwrap());
        for way in [CopyDirection::Out, CopyDirection::In] {
            group.ranks[card].refused.set(true);
            assert!(group.move_seat(1, &own, (&store, 0), way).is_err());
            assert!(group.move_seat(1, &own, (&store, 0), way).is_err());
            assert!(group.step(&first).is_err());
            again(&mut group);
        }
    }
    // the cards themselves are whole
    let picks = read(&mut group, 0, &[&tokens], None);
    assert_eq!(picks, read(&mut group, 2, &[&tokens], None));
}

/// A wide pass that fails on one card ends the group, and whoever asks it hears that it is lost: a request that comes behind the
/// failure is not taken. No card has work on its way then, so the same cards run the prompt again once they are mended.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_wide_pass_that_fails_is_told_as_a_lost_group() {
    let (words, _) = text();
    let ids: Vec<_> = words.iter().map(|&word| RowToken::Id(word)).collect();
    let ids: Vec<_> = ids.iter().copied().cycle().take(5000).collect();
    let mut group = group(4, 2, 2 * 4096);
    let whole = read(&mut group, 0, &[&ids], None);
    for (card, layer) in [(0, 0), (1, 1), (2, 17), (3, places::LAYERS - 1)] {
        // a pass of many rows, and one whose rows are the first card's alone
        for rows in [5000, 1] {
            let call = [SeatRows {
                seat: 0,
                tokens: &ids[..rows],
            }];
            group.reset(0).unwrap();
            assert!(group.lost().is_none());
            group.wide.as_mut().unwrap().refused = Some([card, layer]);
            let failed = group.prompt(&call, &[], None).unwrap_err().0;
            assert!(failed.contains("a test refused"), "{failed}");
            assert!(
                group.lost().is_some(),
                "card {card} layer {layer} rows {rows}"
            );
            let next = [SeatRows {
                seat: 1,
                tokens: &ids[..rows],
            }];
            assert!(group.prompt(&next, &[], None).is_err());
            assert!(group.step(&[decode_row(&group, 1, words[0])]).is_err());
            // a reset clears the seat's record and brings nothing back
            group.reset(1).unwrap();
            assert!(group.lost().is_some());
            group.lost.store(false, Ordering::Release);
            group.wide.as_mut().unwrap().mend();
            group.stamp += 1000;
        }
    }
    assert_eq!(whole, read(&mut group, 1, &[&ids], None));
}

/// A pass of one to three rows, which most cards have no row of, reads its own tables on every card right behind a pass of all
/// rows for other seats: its states are those of the same rows in one pass.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_pass_of_few_rows_reads_its_own_tables_behind_a_wide_one() {
    const ROWS: usize = 48;
    const ROUNDS: usize = 300;
    let (words, _) = text();
    let ids: Vec<_> = words.iter().map(|&word| RowToken::Id(word)).collect();
    let ids: Vec<_> = ids.iter().copied().cycle().take(1024).collect();
    let mut group = group(4, 6, 2 * 4096);
    let page = |group: &mut NanoGroup, seat: usize| {
        group.idle().unwrap();
        group.page(seat).unwrap()
    };
    let unscored = |group: &mut NanoGroup, call: &[SeatRows<'_>]| {
        assert!(!group.prompt(call, &[], None).unwrap());
    };
    let few = &ids[7..7 + ROWS];
    unscored(
        &mut group,
        &[SeatRows {
            seat: 5,
            tokens: few,
        }],
    );
    let alone = page(&mut group, 5);
    let mut stands = 0;
    for round in 0..ROUNDS {
        if stands == 0 {
            group.reset(0).unwrap();
        }
        for seat in 1..5 {
            group.reset(seat).unwrap();
        }
        let wide: Vec<_> = (1..5)
            .map(|seat| SeatRows {
                seat,
                tokens: &ids[round % 7..700 + 60 * seat],
            })
            .collect();
        unscored(&mut group, &wide);
        let rows = (1 + round % 3).min(ROWS - stands);
        let tokens = &few[stands..stands + rows];
        unscored(&mut group, &[SeatRows { seat: 0, tokens }]);
        stands += rows;
        if stands == ROWS {
            assert!(page(&mut group, 0) == alone, "round {round}");
            stands = 0;
        }
    }
}

/// The numbers of the exchanges begin again before they come round, and every row has the bits that it has in a new group. Behind a
/// number of zero a row that chooses its positions would find the word of a row that met no number.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn the_exchanges_are_counted_anew_before_they_come_round() {
    const LONG: usize = 2100;
    let (words, _) = text();
    let mut group = group(4, 2, 4096);
    let tokens = words.iter().cycle().take(LONG);
    let tokens: Vec<_> = tokens.map(|&word| RowToken::Id(word)).collect();
    let mut texts = Vec::new();
    let exchanges = group.ranks[0].passes[&1].exchanges as u32;
    // the third pass behind the last of these would have the number zero
    let late = [LAST_STAMP, 0_u32.wrapping_sub(2 * exchanges)];
    for stamp in [None, Some(late[0]), Some(late[1])] {
        read(&mut group, 0, &[&tokens], None);
        if let Some(stamp) = stamp {
            group.stamp = stamp;
        }
        let mut picks: Vec<_> = (0..8).map(|at| next(&mut group, 0, words[at])).collect();
        for (turn, &word) in words[..8].iter().enumerate() {
            let row = [decode_row(&group, 0, word)];
            group.submit(&row, &[], turn % 2).unwrap();
            picks.extend(group.collect(turn % 2).unwrap());
        }
        assert!(picks.iter().all(|pick| pick[0] != u32::MAX), "{stamp:?}");
        assert!(group.stamp < LAST_STAMP);
        texts.push(picks);
    }
    assert!(texts.iter().all(|own| *own == texts[0]));
}
