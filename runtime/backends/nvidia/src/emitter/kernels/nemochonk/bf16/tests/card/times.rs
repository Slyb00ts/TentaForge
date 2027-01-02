// =============================================================================
// File: times.rs
// Description: The times of Nano's BF16 products and experts under the power limit of a card: launches in turning order, with clock and power.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia bf16::tests::card::times -- --ignored --nocapture
// =============================================================================

//! A card reaches its power limit within some milliseconds of these products, and its clock falls. So a form that is measured behind another one
//! looks slower than it is. Here the forms take turns: every round begins with another one, and every other round goes backwards.
//! Each is launched for a while without a break, and its clock and power are read beside it. The test changes no limit and no clock.

use super::*;
use crate::emitter::kernels::nano_prefill::columns::column_tiles;
use crate::emitter::kernels::nano_prefill::experts::{
    Matrices, TILE, TILE_TOKENS, expert_tiles, tile_descriptors, turned_descriptors,
};
use crate::emitter::kernels::nemochonk::bf16::columns::*;
use crate::emitter::kernels::nemochonk::bf16::experts::*;
use std::io::{BufRead as _, BufReader};
use std::ops::Range;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::Duration;
use tenta_execution_artifact::{LineOrder, turn_mxfp4_tiles};

/// How long a form is launched at a time, and the card before the first one of a line.
const WINDOW: Duration = Duration::from_millis(60);
const WARM: Duration = Duration::from_millis(600);
/// Milliseconds between two readings of the card.
const READING: &str = "20";

/// When a reading came, its clock in MHz and its power in watts.
type Reading = (Instant, [f64; 2]);

/// The clock and the power of card 0, read by a process of their own until this is dropped.
pub(super) struct Recorder {
    child: Child,
    readings: Arc<Mutex<Vec<Reading>>>,
    reader: Option<JoinHandle<()>>,
}

impl Recorder {
    pub(super) fn new() -> Self {
        let card = Driver::load().unwrap().pci_address(0).unwrap();
        let mut child = Command::new("nvidia-smi")
            .args(["-i", &card, "-lms", READING])
            .args(["--query-gpu=clocks.sm,power.draw.instant"])
            .arg("--format=csv,noheader,nounits")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let readings = Arc::new(Mutex::new(Vec::new()));
        let all = Arc::clone(&readings);
        let reader = std::thread::spawn(move || {
            for line in lines.map_while(Result::ok) {
                let mut numbers = line.split(",").map(|n| n.trim().parse::<f64>());
                if let (Some(Ok(clock)), Some(Ok(power))) = (numbers.next(), numbers.next()) {
                    all.lock().unwrap().push((Instant::now(), [clock, power]));
                }
            }
        });
        Self {
            child,
            readings,
            reader: Some(reader),
        }
    }

    /// The readings so far. None is an error of the recorder, and the times beside it say nothing.
    fn readings(&self) -> Vec<Reading> {
        let all = self.readings.lock().unwrap().clone();
        assert!(!all.is_empty(), "no clock and no power was read");
        all
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

/// The middle value, or the mean of the two in the middle.
pub(super) fn median(mut values: Vec<f64>) -> f64 {
    assert!(!values.is_empty());
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    if values.len() % 2 == 1 {
        values[half]
    } else {
        f64::midpoint(values[half - 1], values[half])
    }
}

#[test]
fn the_median_of_an_even_count_is_between_its_middle_values() {
    assert_eq!(median(vec![5., 1., 3.]), 3.);
    assert_eq!(median(vec![7., 1., 3., 4.]), 3.5);
    assert_eq!(median(vec![2.]), 2.);
}

/// The forms of a round, from another first one each time. Two rounds begin with the same, and the second goes backwards.
fn order(round: usize, forms: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..forms).map(|i| (round / 2 + i) % forms).collect();
    if round % 2 == 1 {
        order[1..].reverse();
    }
    order
}

/// In `2 * forms` rounds each form is at every place twice, once each way, and behind every other one as often as before it.
#[test]
fn every_form_has_every_place_in_both_orders() {
    for forms in 2..8 {
        let rounds: Vec<_> = (0..2 * forms).map(|round| order(round, forms)).collect();
        for form in 0..forms {
            let at = |round: &Vec<usize>| round.iter().position(|&own| own == form).unwrap();
            for way in 0..2 {
                let mut places: Vec<_> = rounds.iter().skip(way).step_by(2).map(at).collect();
                places.sort_unstable();
                assert_eq!(places, (0..forms).collect::<Vec<_>>());
            }
            for other in (0..forms).filter(|&other| other != form) {
                let before = |round: &&Vec<usize>| {
                    round.iter().position(|&own| own == form)
                        < round.iter().position(|&own| own == other)
                };
                assert_eq!(rounds.iter().filter(before).count(), forms);
            }
        }
    }
}

/// A form of a line: its name, its products and its launch.
pub(super) type Form<'a> = (String, f64, Box<dyn Fn() + 'a>);

/// Launches the forms of a line in turn and prints for each the time of a launch over all rounds, over those forwards and over those
/// backwards, and the clock and the power while it ran. Twice as many rounds as forms, or a multiple, give each every place.
pub(super) fn in_turn(
    bench: &Bench,
    recorder: &Recorder,
    line: &str,
    forms: &[Form<'_>],
    rounds: usize,
) {
    assert!(rounds > 0 && rounds.is_multiple_of(2 * forms.len()));
    // launches one behind another until the time is over, and when they ran
    let run = |form: usize, least: Duration| {
        bench.card.synchronize().unwrap();
        let (from, mut count) = (Instant::now(), 0);
        while from.elapsed() < least {
            for _ in 0..4 {
                forms[form].2();
            }
            bench.card.synchronize().unwrap();
            count += 4;
        }
        let to = Instant::now();
        let each = (to - from).as_secs_f64() * 1e3 / f64::from(count);
        (each, from..to)
    };
    for form in 0..forms.len() {
        run(form, WARM / forms.len() as u32);
    }
    let mut runs = vec![[Vec::new(), Vec::new()]; forms.len()];
    for round in 0..rounds {
        for form in order(round, forms.len()) {
            runs[form][round % 2].push(run(form, WINDOW));
        }
    }
    let readings = recorder.readings();
    println!("{line}:");
    for ((name, work, _), ways) in forms.iter().zip(&runs) {
        let times = |ways: &[Vec<(f64, Range<Instant>)>]| {
            median(ways.iter().flatten().map(|run| run.0).collect())
        };
        let beside: Vec<_> = readings
            .iter()
            .filter(|(at, _)| ways.iter().flatten().any(|run| run.1.contains(at)))
            .collect();
        assert!(!beside.is_empty(), "no reading beside a form");
        let [clock, power] = [0, 1].map(|i| median(beside.iter().map(|(_, own)| own[i]).collect()));
        let all = times(ways);
        println!(
            "  {name}: {all:.3} ms ({:.1} T), forwards {:.3}, backwards {:.3}, {clock:.0} MHz, {power:.0} W, {} readings",
            work / all / 1e9,
            times(&ways[..1]),
            times(&ways[1..]),
            beside.len()
        );
    }
}

/// Stripes that are tried beside the one of the plan.
fn stripes(own: u32, tokens: usize) -> Vec<u32> {
    let blocks = (tokens as u32).div_ceil(TOKENS_A_BLOCK);
    let all: BTreeSet<u32> = [2, 4, 8, 16, own].into_iter().collect();
    all.into_iter().filter(|&stripe| stripe <= blocks).collect()
}

fn striped(own: LaunchConfig, stripe: u32, tokens: usize) -> LaunchConfig {
    let blocks = (tokens as u32).div_ceil(TOKENS_A_BLOCK);
    LaunchConfig {
        grid: [stripe, own.grid[1], blocks.div_ceil(stripe)],
        ..own
    }
}

/// **Diagnostic**: the stripes of every product and the exact plan, in turning order under the power limit.
#[test]
#[ignore = "opens card 0 for two minutes and reads its clock and power"]
fn the_time_of_the_products_in_turn() {
    let bench = Bench::new();
    let recorder = Recorder::new();
    let mut seed = 7;
    for shape in SHAPES {
        let matrix = matrix(shape);
        let [rows, columns] = shape.map(|n| n as usize);
        let weights: Vec<u16> = (0..rows * columns)
            .map(|_| f32_to_bf16_bits(0.02 * noise(&mut seed)))
            .collect();
        let bank = bench.given(&halves(&weights));
        for tokens in [512_usize, 2048] {
            let given: Vec<f32> = (0..tokens * columns).map(|_| noise(&mut seed)).collect();
            let coded: Vec<u16> = given.iter().map(|v| f32_to_bf16_bits(*v)).collect();
            let wide: Vec<u8> = given.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (wide, input) = (bench.given(&wide), bench.given(&halves(&coded)));
            let out = bench.card.alloc(4 * tokens * rows).unwrap();
            let sizes = [bank.len(), input.len(), out.len()];
            let own = nano_bf16_grid(matrix, tokens, sizes, Stored::Sums).unwrap();
            let words = nano_bf16_words(matrix, tokens as u32).unwrap();
            let product = [Arg::Ptr(&bank), Arg::Ptr(&input), Arg::Ptr(&out)];
            let product: Vec<Arg<'_>> = product.into_iter().chain(words.map(Arg::U32)).collect();
            let sizes = [bank.len() as u64, wide.len() as u64, out.len() as u64];
            let axes = [rows as u32, tokens as u32];
            let (kernel, exact_grid) =
                prefill_product(bench.target, 30, columns as u32, axes, sizes, false).unwrap();
            let exact = bench
                .modules
                .load(&bench.card, &kernel.descriptor, &kernel.image)
                .unwrap();
            let exact_args = [
                Arg::Ptr(&bank),
                Arg::Ptr(&wide),
                Arg::Ptr(&out),
                Arg::U32(axes[0]),
                Arg::U32(axes[1]),
            ];
            let work = (rows * columns * tokens) as f64;
            let mut forms: Vec<Form<'_>> = Vec::new();
            for stripe in stripes(own.grid[0], tokens) {
                let grid = striped(own, stripe, tokens);
                let (kernel, args) = (&bench.products[1], &product);
                let launch = move || kernel.launch(&grid, args, None).unwrap();
                forms.push((format!("stripe {stripe}"), work, Box::new(launch)));
            }
            let launch = || exact.launch(&exact_grid, &exact_args, None).unwrap();
            forms.push(("exact".to_owned(), work, Box::new(launch)));
            let line = format!("{shape:?} {tokens} tokens, own stripe {}", own.grid[0]);
            in_turn(&bench, &recorder, &line, &forms, 2 * forms.len());
        }
    }
}

/// **Diagnostic**: a quarter of each divided matrix as one of four cards stores it, over 2,048 rows, beside the whole sum and the owner's
/// sum of four quarters for all those rows and for the quarter of them that it owns.
#[test]
#[ignore = "opens card 0 for half a minute and reads its clock and power"]
fn the_time_of_the_quarters_in_turn() {
    const TOKENS: usize = 2048;
    let bench = Bench::new();
    let recorder = Recorder::new();
    let load = |kernel: PtxKernel| {
        let loaded = bench
            .modules
            .load(&bench.card, &kernel.descriptor, &kernel.image);
        loaded.unwrap()
    };
    let product = load(nano_bf16_product(bench.target, Stored::Sums, Lift::Kept).unwrap());
    let sum = load(nano_bf16_quarters(bench.target).unwrap());
    let mut seed = 7;
    for shape in [[3072, 1536], [3072, 4096], [3072, 12_288]] {
        let [rows, columns] = shape.map(|n| n as usize);
        let halves_of = |count: usize, size: f32, seed: &mut u32| -> DeviceBuffer {
            let values: Vec<u16> = (0..count)
                .map(|_| f32_to_bf16_bits(size * noise(seed)))
                .collect();
            bench.given(&halves(&values))
        };
        let bank = halves_of(rows * columns, 0.02, &mut seed);
        let input = halves_of(TOKENS * columns, 1., &mut seed);
        let bytes = 4 * TOKENS * rows;
        let out = bench.card.alloc(bytes).unwrap();
        let quarters: Vec<DeviceBuffer> = (0..4)
            .map(|_| {
                let values: Vec<u8> = (0..TOKENS * rows)
                    .flat_map(|_| noise(&mut seed).to_le_bytes())
                    .collect();
                bench.given(&values)
            })
            .collect();
        let whole = matrix(shape);
        let sizes = [bank.len(), input.len(), bytes];
        let whole_grid = nano_bf16_grid(whole, TOKENS, sizes, Stored::Sums).unwrap();
        let words = nano_bf16_words(whole, TOKENS as u32).unwrap();
        let args = [Arg::Ptr(&bank), Arg::Ptr(&input), Arg::Ptr(&out)];
        let args: Vec<Arg<'_>> = args.into_iter().chain(words.map(Arg::U32)).collect();
        let work = (rows * columns * TOKENS) as f64;
        let launch = || bench.products[1].launch(&whole_grid, &args, None).unwrap();

        let own = Quarter {
            whole,
            cards: 4,
            from: 0,
        };
        let stride = (columns / 4).next_multiple_of(256);
        let lines = [Lines { at: 0, stride }; 2];
        let quarter = own.launch(TOKENS, lines, sizes).unwrap();
        let [on, given] = quarter.views;
        let on = bank.view(on[0], on[1]).unwrap();
        let given = input.view(given[0], given[1]).unwrap();
        let args = [Arg::View(&on), Arg::View(&given), Arg::Ptr(&out)];
        let args: Vec<Arg<'_>> = args
            .into_iter()
            .chain(quarter.words.map(Arg::U32))
            .collect();
        let mut owned = Vec::new();
        for share in [1, 4] {
            let sums = TOKENS / share * rows;
            let places = std::array::from_fn(|i| [0, quarters[i].len()]);
            let grid = nano_bf16_quarters_grid(sums, places, bytes).unwrap();
            let args: Vec<Arg<'_>> = quarters
                .iter()
                .chain([&out])
                .map(Arg::Ptr)
                .chain([Arg::U32(sums as u32)])
                .collect();
            owned.push((share, grid, args, 4. * sums as f64));
        }
        let mut forms: Vec<Form<'_>> = vec![("whole".to_owned(), work, Box::new(launch))];
        for stripe in stripes(quarter.grid.grid[0], TOKENS) {
            let grid = striped(quarter.grid, stripe, TOKENS);
            let (kernel, args) = (&product, &args);
            let launch = move || kernel.launch(&grid, args, None).unwrap();
            forms.push((
                format!("a quarter, stripe {stripe}"),
                work / 4.,
                Box::new(launch),
            ));
        }
        for (share, grid, args, work) in &owned {
            let launch = || sum.launch(grid, args, None).unwrap();
            let name = format!("the owner's sum for 1/{share} of the rows");
            forms.push((name, *work, Box::new(launch)));
        }
        let line = format!(
            "{shape:?} {TOKENS} tokens, own stripe {}",
            quarter.grid.grid[0]
        );
        in_turn(&bench, &recorder, &line, &forms, 2 * forms.len());
    }
}

/// Experts in a layout, with digits and scales from nowhere in particular.
fn experts_of(expert: ExpertMatrix, lay: Lay, seed: &mut u32) -> Vec<u8> {
    let mut next = || {
        noise(seed);
        *seed >> 16
    };
    let rows: Vec<u8> = (0..expert.bytes())
        .map(|i| if i % 17 == 0 { 90 + next() % 31 } else { next() } as u8)
        .collect();
    if lay == Lay::Rows {
        return rows;
    }
    let mut turned = vec![0; rows.len()];
    let columns = expert.shape()[1] as usize;
    turn_mxfp4_tiles(LineOrder::Plain, &rows, columns, &mut turned).unwrap();
    turned
}

/// **Diagnostic**: 256 experts by the rows that picked each, in both layouts of a down bank and with the exact program of each, in
/// turning order. Up experts are a line of their own.
#[test]
#[ignore = "opens card 0 for a minute and reads its clock and power"]
fn the_time_of_the_experts_in_turn() {
    const COUNT: usize = 256;
    let bench = Bench::new();
    let recorder = Recorder::new();
    for (expert, lays) in [
        (ExpertMatrix::Up, &[Lay::Rows][..]),
        (ExpertMatrix::Down, &[Lay::Rows, Lay::Columns]),
    ] {
        let [rows, columns] = expert.shape().map(|n| n as usize);
        let banks: Vec<_> = lays
            .iter()
            .map(|&lay| {
                let load = |kernel: PtxKernel| {
                    let loaded = bench
                        .modules
                        .load(&bench.card, &kernel.descriptor, &kernel.image);
                    loaded.unwrap()
                };
                let exact = if lay == Lay::Columns {
                    column_tiles(bench.target, columns as u32)
                } else {
                    expert_tiles(bench.target, 39, columns as u32, expert == ExpertMatrix::Up)
                };
                let bank = bench.given(&experts_of(expert, lay, &mut 5).repeat(COUNT));
                let own = nano_bf16_experts(bench.target, expert, lay).unwrap();
                (lay, bank, load(own), load(exact.unwrap()))
            })
            .collect();
        for each in [1, 2, 4, 8, 16, 32, 64] {
            let jobs: Vec<_> = (0..COUNT * each).map(|i| (i / each, i)).collect();
            let mut seed = 3;
            // the down rows have a fifth of their values other than zero, as behind the model's function
            let plain: Vec<f32> = (0..jobs.len() * columns)
                .map(|i| match expert {
                    ExpertMatrix::Up => noise(&mut seed),
                    ExpertMatrix::Down if i % 5 == 0 => noise(&mut seed).abs(),
                    ExpertMatrix::Down => 0.,
                })
                .collect();
            let coded: Vec<u16> = plain.iter().map(|x| f32_to_bf16_bits(*x)).collect();
            let wide: Vec<u8> = plain.iter().flat_map(|x| x.to_le_bytes()).collect();
            let given = bench.given(&halves(&coded));
            let out = bench.card.alloc(jobs.len() * 4 * rows).unwrap();
            let work = (jobs.len() * rows * columns) as f64;
            let made: Vec<_> = banks
                .iter()
                .map(|(lay, bank, own, exact)| {
                    let mut tiles = vec![0; tile_count(&jobs) * TILE_BYTES];
                    let sizes = [bank.len(), given.len(), out.len()];
                    let grid = expert.address(&jobs, sizes, &mut tiles).unwrap();
                    let mut packet = vec![0; COUNT * each.div_ceil(TILE_TOKENS) * TILE];
                    let from = Matrices {
                        ggml: 39,
                        columns: columns as u32,
                        rows: rows as u32,
                        bytes: bank.len() as u64,
                    };
                    let sizes = [jobs.len() * 4 * columns, jobs.len() * 4 * rows];
                    let address = if *lay == Lay::Columns {
                        turned_descriptors
                    } else {
                        tile_descriptors
                    };
                    let exact_grid = address(from, &jobs, sizes, &mut packet).unwrap();
                    packet.extend(&wide);
                    let on = (bench.given(&tiles), bench.given(&packet));
                    (*lay, bank, (own, grid), (exact, exact_grid), on)
                })
                .collect();
            let mut forms: Vec<Form<'_>> = Vec::new();
            for (lay, bank, (own, grid), (exact, exact_grid), (tiles, packet)) in &made {
                let (given, out) = (&given, &out);
                let launch = move || {
                    let args = [bank, tiles, given, out].map(Arg::Ptr);
                    own.launch(grid, &args, None).unwrap();
                };
                forms.push((format!("{lay:?}"), work, Box::new(launch)));
                let launch = move || {
                    let args = [bank, packet, out].map(Arg::Ptr);
                    let [a, b, c] = args;
                    let args = [a, b, c, Arg::U32(rows as u32)];
                    exact.launch(exact_grid, &args, None).unwrap();
                };
                forms.push((format!("{lay:?}, exact"), work, Box::new(launch)));
            }
            let line = format!("{expert:?} {COUNT} by {each}");
            in_turn(&bench, &recorder, &line, &forms, 2 * forms.len());
        }
    }
}
