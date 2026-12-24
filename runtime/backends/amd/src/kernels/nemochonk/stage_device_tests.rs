// =============================================================================
// File: stage_device_tests.rs
// Description: The first products of a recurrent layer side by side on both cards, over and over beside a second busy queue, each plane against its own first answer: a launch that drops the caches of its neighbours shows here first.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::stage_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::matrix::{CodeWidth, ProductParts, SourceRows, TokenTiles, quantized};
use super::plan::{Lines, ProductMatrix, Sheet, TileStorage, copied_quads, over_rows};
use super::plan_tests::Noise;
use super::script::{Joint, Script, signal_at};
use crate::discovery::Device;
use crate::kernels::group::{SIGNAL_KIND_USER, SIGNAL_STRIDE};
use crate::kernels::qwen::DispatchRunner;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

const COLUMNS: usize = 3072;
const ROWS: usize = 1024;
const PATTERNS: usize = 3;
const ROUNDS: usize = 24;
const TILES: usize = 2 * ROWS / 16 * CodeWidth::Int8.tile_bytes(COLUMNS);
const HALF: usize = TILES / 2;
const READ: usize = ROWS * COLUMNS * 4;
const BETA: usize = 2 * ROWS * 512;
const SCORES: usize = ROWS * 512 * 4;
const NARROW: usize = 2 * ROWS * 768 * 4;
const DOTS: usize = ROWS * 24 * 4;
/// The planes of a card: the tiles, the strengths, the router's scores and the experts' rows.
const ALL: usize = TILES + BETA + SCORES + NARROW;
/// What a round leaves for the host: the tiles of the other card's rows, the strengths, and the dots.
const PLANES: [(&str, usize, usize); 3] = [
    ("tiles", HALF, 576),
    ("beta", BETA, 512),
    ("dots", DOTS, 96),
];
const KEPT: usize = HALF + BETA + DOTS;
const TABLES: usize = 1 << 17;
/// A launch of the second queue, and how many run beside the rounds.
const SMALL: usize = 1 << 17;
const LAUNCHES: usize = 2048;

/// Host memory no card writes any more, for several readers.
struct Seen<'a>(&'a MemoryBuffer);
// SAFETY: the plan that wrote it has retired, and each thread copies a part of its own.
unsafe impl Send for Seen<'_> {}
impl Seen<'_> {
    fn read(&self, at: usize, to: &mut [u8]) {
        self.0.read(at, to).unwrap();
    }
}

/// One card's memory of the loop.
struct Card {
    /// The rows of every pattern, then the plane the products read and the one the router reads.
    rows: Joint,
    planes: Joint,
    /// Held while the products read them.
    _weights: Joint,
    tables: Joint,
    kept: Joint,
    /// What the second queue copies.
    small: Joint,
}

/// **How many of the stages run in `long` left another answer than the first**, and how many ran. Each round of a card
/// codes the rows it owns, then runs in one stage what a recurrent layer's first products are: the codes' other copy
/// into the second card, the decays, the strengths of both cards' heads, the router's scores and the experts' rows.
/// `beside` are a second queue a card, kept busy with small launches that acquire one by one.
fn count(
    contexts: &[NativeContext; 2],
    [runners, beside]: [&mut [DispatchRunner; 2]; 2],
    busy: bool,
    long: Duration,
) -> io::Result<(usize, usize)> {
    let peer = |card: usize| Some(&contexts[1 - card]);
    let open = |card: usize, bytes: usize, kind| {
        Joint::of(
            MemoryBuffer::allocate(&contexts[card], bytes as u64, kind)?,
            peer(card),
        )
    };
    let mut noise = Noise(0x51a6);
    let coded = |noise: &mut Noise, rows: usize| {
        let values = noise.row(rows * COLUMNS, 40.);
        let blocks = values.as_chunks::<32>().0.iter().flat_map(|block| {
            // A scale of 1/1024 in 16 bits, and the codes.
            let codes = block
                .iter()
                .map(|v| (v.clamp(-127., 127.) as i8).cast_unsigned());
            0x1400_u16
                .to_le_bytes()
                .into_iter()
                .chain(codes)
                .collect::<Vec<_>>()
        });
        blocks.collect::<Vec<u8>>()
    };
    let storage = |code| TileStorage::of(code).ok_or_else(|| io::Error::other("no tiles"));
    let mut cards = Vec::new();
    let mut matrices = Vec::new();
    for card in 0..2 {
        let mut rows = open(card, (PATTERNS + 1) * 2 * READ, MemoryKind::DeviceData)?;
        for pattern in 0..PATTERNS * 2 {
            let values = noise.row(ROWS * COLUMNS, 1.);
            let bytes = values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>();
            rows.buffer.write((2 + pattern) * READ, &bytes)?;
        }
        let parts = [
            coded(&mut noise, 24),
            coded(&mut noise, 72),
            coded(&mut noise, 768),
        ];
        let router = noise
            .row(512 * COLUMNS, 0.02)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let mut weights = open(card, 64 << 20, MemoryKind::DeviceData)?;
        let mut places = Vec::new();
        let mut at = 0;
        for bytes in parts.iter().chain([&router]) {
            weights.buffer.write(at, bytes)?;
            places.push(weights.buffer.va() + at as u64);
            at = (at + bytes.len()).next_multiple_of(1 << 16);
        }
        let matrix = |code, rows, weights| {
            Ok::<_, io::Error>(ProductMatrix {
                rank: card,
                rows,
                columns: COLUMNS,
                weights,
                map: 0,
                skipped: 0,
                storage: storage(code)?,
            })
        };
        let row = (COLUMNS / 32 * 34) as u64;
        let band = |home: usize| {
            (0..3)
                .map(|band| matrix(8, 12, places[1] + (band * 24 + home * 12) as u64 * row))
                .collect::<io::Result<Vec<_>>>()
        };
        matrices.push((
            matrix(8, 24, places[0])?,
            [band(0)?, band(1)?],
            matrix(0, 512, places[3])?,
            matrix(8, 768, places[2])?,
        ));
        cards.push(Card {
            rows,
            planes: open(card, ALL + HALF, MemoryKind::DeviceData)?,
            _weights: weights,
            tables: open(card, ROUNDS * TABLES, MemoryKind::DeviceData)?,
            kept: open(card, ROUNDS * KEPT, MemoryKind::HostData)?,
            small: open(card, 2 * SMALL, MemoryKind::DeviceData)?,
        });
    }
    for card in &mut cards {
        card.planes.buffer.zero()?;
        card.kept.buffer.zero()?;
        card.small.buffer.zero()?;
    }
    let mut signals = open(0, ROUNDS * 4 * SIGNAL_STRIDE, MemoryKind::HostData)?;
    signals.buffer.zero()?;
    for slot in 0..ROUNDS * 4 {
        signals
            .buffer
            .write_u64_volatile(slot * SIGNAL_STRIDE, SIGNAL_KIND_USER)?;
    }
    let first = signals.buffer.va();
    let at = |card: usize, round: usize, read: usize| signal_at(first, round * 4 + card * 2 + read);
    let mut scripts = [Script::default(), Script::default()];
    for (card, script) in scripts.iter_mut().enumerate() {
        let (decays, betas, router, narrow) = &matrices[card];
        let rows = cards[card].rows.buffer.va();
        let (read, shortcut) = (rows, rows + READ as u64);
        let own = cards[card].planes.buffer.va();
        let small = own + ALL as u64;
        let share = (card * ROWS) as u64;
        for round in 0..ROUNDS {
            let from = rows + (2 * (1 + round % PATTERNS) * READ) as u64;
            script.stage([
                copied_quads(read, from, READ / 16)?,
                copied_quads(shortcut, from + READ as u64, READ / 16)?,
            ]);
            let lines = |address| SourceRows {
                address,
                stride: COLUMNS,
                list: None,
                slots: ROWS,
            };
            let tiles = |address| TokenTiles {
                address,
                columns: COLUMNS,
                width: CodeWidth::Int8,
            };
            script.stage([
                quantized(&lines(read), tiles(own + (card * HALF) as u64))?,
                quantized(&lines(shortcut), tiles(small))?,
            ]);
            let table = cards[card].tables.buffer.va() + (round * TABLES) as u64;
            let mut sheet = Sheet::at(table);
            let mut records = ProductParts::at(table + (TABLES / 2) as u64, 1024, CodeWidth::Int8);
            let close = |first, stride| Lines { first, stride };
            let kept = cards[card].kept.buffer.va() + (round * KEPT) as u64;
            let there = cards[1 - card].planes.buffer.va();
            let mut stage = vec![quantized(
                &lines(read),
                tiles(there + (card * HALF) as u64),
            )?];
            let dots = close(kept + (KEPT - DOTS) as u64, 24);
            stage.extend(over_rows(
                &mut sheet,
                &[*decays],
                ROWS,
                close(read, COLUMNS),
                dots,
                false,
            )?);
            for (home, betas) in cards.iter().zip(betas) {
                let to = home.planes.buffer.va() + TILES as u64 + share * 512;
                let from = close(read, COLUMNS);
                stage.extend(over_rows(
                    &mut sheet,
                    betas,
                    ROWS,
                    from,
                    close(to, 128),
                    false,
                )?);
            }
            let scores = close(own + (TILES + BETA) as u64, 512);
            stage.extend(over_rows(
                &mut sheet,
                &[*router],
                ROWS,
                close(shortcut, COLUMNS),
                scores,
                false,
            )?);
            for home in &cards {
                let to = home.planes.buffer.va() + (TILES + BETA + SCORES) as u64 + share * 768 * 4;
                stage.extend(records.over(&[*narrow], small, ROWS, close(to, 768))?);
            }
            script.stage(stage);
            let (sheet, records) = (sheet.bytes(), records.bytes());
            assert!(sheet.len() <= TABLES / 2 && records.len() <= TABLES / 2);
            cards[card].tables.buffer.write(round * TABLES, &sheet)?;
            cards[card]
                .tables
                .buffer
                .write(round * TABLES + TABLES / 2, &records)?;
            script.post(at(card, round, 0))?;
            script.wait(at(1 - card, round, 0))?;
            script.stage([
                copied_quads(kept, own + ((1 - card) * HALF) as u64, HALF / 16)?,
                copied_quads(kept + HALF as u64, own + TILES as u64, BETA / 16)?,
            ]);
            script.post(at(card, round, 1))?;
            script.wait(at(1 - card, round, 1))?;
        }
        script.stage([copied_quads(read, read, 1)?]);
    }
    let small = cards
        .iter()
        .map(|card| {
            let from = card.small.buffer.va();
            let mut script = Script::default();
            for _ in 0..if busy { LAUNCHES } else { 0 } {
                script.stage([copied_quads(from + SMALL as u64, from, SMALL / 16)?]);
            }
            Ok(script.plan)
        })
        .collect::<io::Result<Vec<_>>>()?;
    let mut known = vec![vec![0_u8; PATTERNS * KEPT]; 2];
    let mut read = vec![vec![0_u8; ROUNDS * KEPT]; 2];
    let (mut wrong, mut of, mut shown, mut spent) = (0, 0, 0, [Duration::ZERO; 2]);
    let began = Instant::now();
    while began.elapsed() < long {
        for slot in 0..ROUNDS * 4 {
            signals
                .buffer
                .write_u64_volatile(slot * SIGNAL_STRIDE + 8, 1)?;
        }
        fence(Ordering::SeqCst);
        let started = Instant::now();
        let mut others = Vec::new();
        for (runner, plan) in beside.iter_mut().zip(&small).filter(|_| busy) {
            others.push(runner.submit_deferred(plan)?);
        }
        let mut tickets = Vec::new();
        for (runner, script) in runners.iter_mut().zip(&scripts) {
            for &(after, post, wait) in &script.turns {
                runner.turn_to_host_after(after, post, wait)?;
            }
            tickets.push(runner.submit_deferred(&script.plan)?);
        }
        for ((runner, script), ticket) in runners.iter_mut().zip(&scripts).zip(&tickets) {
            runner.wait_deferred(ticket, &script.plan)?;
        }
        let stages = started.elapsed();
        for ((runner, plan), ticket) in beside.iter_mut().zip(&small).zip(&others) {
            runner.wait_deferred(ticket, plan)?;
        }
        spent = [spent[0] + stages, spent[1] + started.elapsed()];
        std::thread::scope(|scope| {
            for (card, read) in cards.iter().zip(&mut read) {
                for (round, read) in read
                    .as_chunks_mut::<{ 3 * KEPT }>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    let kept = Seen(&card.kept.buffer);
                    scope.spawn(move || kept.read(round * 3 * KEPT, read));
                }
            }
        });
        if of == 0 {
            for (known, read) in known.iter_mut().zip(&read) {
                // The second time each pattern ran.
                known.copy_from_slice(&read[PATTERNS * KEPT..2 * PATTERNS * KEPT]);
            }
        }
        let held = std::thread::scope(|scope| {
            let (read, known) = (&read, &known);
            let all = (0..2)
                .map(|card| {
                    (0..ROUNDS / 3)
                        .map(|third| {
                            scope.spawn(move || {
                                (0..3)
                                    .map(|pattern| {
                                        read[card][(third * 3 + pattern) * KEPT..][..KEPT]
                                            == known[card][pattern * KEPT..][..KEPT]
                                    })
                                    .collect::<Vec<_>>()
                            })
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            all.into_iter()
                .map(|card| {
                    card.into_iter()
                        .flat_map(|third| third.join().unwrap())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        });
        for (card, held) in held.iter().enumerate() {
            for round in (0..ROUNDS).filter(|&round| !held[round]) {
                wrong += 1;
                if shown == 8 {
                    continue;
                }
                shown += 1;
                println!(
                    "  {:.1} s, card {card} round {round} (pattern {}):",
                    began.elapsed().as_secs_f32(),
                    round % PATTERNS
                );
                let now = &read[card][round * KEPT..][..KEPT];
                let then = |pattern: usize| &known[card][pattern % PATTERNS * KEPT..][..KEPT];
                let mut from = 0;
                for (what, bytes, stride) in PLANES {
                    let word = |all: &[u8], at: usize| {
                        u32::from_le_bytes(all[from + at * 4..][..4].try_into().unwrap())
                    };
                    let off = (0..bytes / 4)
                        .filter(|&at| word(now, at) != word(then(round), at))
                        .collect::<Vec<_>>();
                    if let Some(&at) = off.first() {
                        let places = off
                            .iter()
                            .map(|at| (at / (stride / 4), at % (stride / 4)))
                            .collect::<Vec<_>>();
                        println!(
                            "    {what}: {} words, {:?} to {:?}",
                            off.len(),
                            &places[..places.len().min(20)],
                            places.last()
                        );
                        let values = off
                            .iter()
                            .take(6)
                            .map(|&at| [word(now, at), word(then(round), at)].map(f32::from_bits));
                        println!(
                            "      now, known: {:?} at {:#x}",
                            values.collect::<Vec<_>>(),
                            from + at * 4
                        );
                    }
                    from += bytes;
                }
            }
        }
        of += 2 * ROUNDS;
    }
    let runs = (of / (2 * ROUNDS)).max(1) as f64;
    let [stages, all] = spent.map(|spent| spent.as_secs_f64() * 1e3 / runs);
    println!("  a run of {ROUNDS} rounds {stages:.1} ms, with the second queue {all:.1}");
    Ok((wrong, of))
}

fn holds(arms: &[(&str, bool, u64)]) -> io::Result<()> {
    let contexts = [
        NativeContext::open(Device::First)?,
        NativeContext::open(Device::Second)?,
    ];
    let open = || {
        Ok::<_, io::Error>([
            DispatchRunner::open_unprobed_on(contexts[0].clone())?,
            DispatchRunner::open_unprobed_on(contexts[1].clone())?,
        ])
    };
    let (mut runners, mut beside) = (open()?, open()?);
    let mut all = 0;
    for &(what, busy, seconds) in arms {
        let (wrong, of) = count(
            &contexts,
            [&mut runners, &mut beside],
            busy,
            Duration::from_secs(seconds),
        )?;
        println!("stage {what}: {wrong} of {of} wrong in {seconds} s");
        all += wrong;
    }
    assert_eq!(all, 0, "a stage left another answer than its first");
    Ok(())
}

/// **A stage's launches leave one another's answers alone.** Where the launches beside the first acquired, as they did
/// until 2026-12-24, about 1 stage in 30,000 lost a 64-byte line: two in a minute here.
#[test]
#[ignore = "runs both RDNA4 cards"]
fn a_stage_repeats_its_answer() -> io::Result<()> {
    holds(&[("alone", false, 25), ("beside a second queue", true, 25)])
}

/// The same for the bench: ten minutes.
#[test]
#[ignore = "runs both RDNA4 cards for ten minutes"]
fn a_stage_repeats_its_answer_for_ten_minutes() -> io::Result<()> {
    holds(&[("alone", false, 300), ("beside a second queue", true, 300)])
}
