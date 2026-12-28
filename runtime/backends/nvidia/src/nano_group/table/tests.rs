// =============================================================================
// File: tests.rs
// Description: The jobs of a Nano group's pass: nobody waits for a later one, every flag is raised once, and no pass forgets a matrix.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nano_group::table
// =============================================================================

use super::*;
use crate::emitter::kernels::nano_chain::{Op, field, leave};
use std::collections::{BTreeMap, BTreeSet};
use tenta_execution_artifact::nemochonk_branches;

const GROUPS: [usize; 3] = [1, 2, 4];
const BASE: u64 = 1 << 40;

/// A card's share of a model whose matrices lie one behind another.
fn share(ranks: usize, rank: usize) -> Share {
    let next = std::cell::Cell::new(1_u64 << 44);
    let place = |bytes: usize| next.replace(next.get() + bytes as u64);
    let matrix = |rows: usize, columns: usize, fp4: bool| {
        let mut matrix = Matrix {
            at: 0,
            rows,
            tiles: columns / TILE,
            fp4,
        };
        matrix.at = place(matrix.bytes());
        matrix
    };
    let parts = |rows: usize, columns: usize, fp4: bool| {
        let stored = part_columns(columns).unwrap()[0].stored.len();
        (0..SUM_PARTS / ranks)
            .map(|_| matrix(rows, stored, fp4))
            .collect::<Vec<_>>()
    };
    let mut kinds = [0, 0];
    let layers = (0..LAYERS).map(|index| {
        let (sparse, branch) = nemochonk_branches(index).unwrap();
        let number = kinds[usize::from(sparse)];
        kinds[usize::from(sparse)] += 1;
        let heads = HEADS / ranks;
        let mixer = if sparse {
            Mixer::Sparse {
                inputs: [256, 256, 128, QUERY_HEADS / ranks * CHANNELS]
                    .map(|n| matrix(n, WIDTH, false)),
                output: parts(WIDTH, QUERY_HEADS * CHANNELS, false),
                norm: place(1024),
                queries: matrix(ASKED, WIDTH, false),
                asks: place(6 * 4 * WIDTH),
                number,
            }
        } else {
            let rows = [
                heads * KEY,
                3 * heads * KEY,
                3 * heads * VALUE,
                heads * VALUE,
                4 * HEADS,
            ];
            Mixer::Heads {
                inputs: rows.map(|n| matrix(n, WIDTH, false)),
                output: parts(WIDTH, HEADS * VALUE, false),
                constants: place(heads * CONSTANTS),
                record: number * heads * HEAD,
            }
        };
        let hidden = if branch == 1 { DENSE } else { HIDDEN };
        Layer {
            mixer,
            feed: (branch > 0).then(|| Feed {
                up: matrix(hidden / ranks, WIDTH, false),
                down: parts(WIDTH, hidden, false),
                routed: (branch == 2).then(|| Routed {
                    router: place(EXPERTS * WIDTH * 2),
                    biases: place(4 * EXPERTS),
                    down: matrix(LATENT, WIDTH, false),
                    up: matrix(WIDTH, LATENT, false),
                    gains: place(4 * LATENT),
                    units: matrix(EXPERTS * HIDDEN / ranks, LATENT, true),
                    answers: parts(EXPERTS * LATENT, HIDDEN, true),
                }),
            }),
            turns: [place(TURN), place(TURN)],
        }
    });
    Share {
        ranks,
        rank,
        layers: layers.collect(),
        first: place(TURN),
        output: matrix(VOCABULARY / ranks, WIDTH, false),
    }
}

fn tables(ranks: usize, rows: usize) -> Vec<Table> {
    let work = Work::new(ranks, 1 << 14).unwrap();
    (0..ranks)
        .map(|rank| Table::new(&share(ranks, rank), &work, BASE, rows).unwrap())
        .collect()
}

fn op(job: &Job) -> u32 {
    job.word(field::OP) & 255
}

/// The flag that a job helps to raise, with the counter of the jobs that do and how many they are, and the flags that it waits for.
fn raised(job: &Job) -> Option<[u32; 3]> {
    if op(job) == Op::Weigh as u32 {
        return Some([field::A[3], field::N[2], field::N[3]].map(|at| job.word(at)));
    }
    let product = [Op::ProductQ8 as u32, Op::ProductFp4 as u32].contains(&op(job));
    (product && job.word(field::N[4]) == leave::SENT)
        .then(|| [field::A[5], field::N[8], field::N[9]].map(|at| job.word(at)))
}

fn awaited(job: &Job) -> Vec<u32> {
    let parts = if job.word(field::OP) & field::HEARS == 0 {
        0
    } else {
        SUM_PARTS as u32
    };
    let (at, apart) = (job.word(field::FLAGS), job.word(field::N[11]));
    (0..parts).map(|part| at + part * apart).collect()
}

/// The cards run their tables together, each in order: whoever is next must find what it waits for there.
#[test]
fn no_job_waits_for_a_later_one_of_its_card_and_all_cards_come_to_the_end() {
    for ranks in GROUPS {
        for rows in [1, 5, 32] {
            let tables = tables(ranks, rows);
            assert!(tables.iter().all(|t| t.exchanges == tables[0].exchanges));
            let mut flags = BTreeSet::new();
            let mut next = vec![0; ranks];
            let mut counters: Vec<_> = tables.iter().map(|t| vec![0_u32; t.counters]).collect();
            loop {
                let before = next.clone();
                for (rank, table) in tables.iter().enumerate() {
                    while let Some(job) = table.jobs.get(next[rank]) {
                        for wait in field::WAITS {
                            let (at, need) = (job.word(wait) as usize, job.word(wait + 4));
                            assert!(need == 0 || counters[rank][at] == need, "{ranks} {next:?}");
                        }
                        let exchange = job.word(field::EXCHANGE);
                        if !awaited(job)
                            .into_iter()
                            .all(|flag| flags.contains(&(exchange, flag)))
                        {
                            break;
                        }
                        if let Some([flag, counter, jobs]) = raised(job) {
                            let count = &mut counters[rank][counter as usize];
                            *count += 1;
                            assert!(*count <= jobs, "a job of another part");
                            if *count == jobs {
                                assert!(flags.insert((exchange, flag)), "a flag raised twice");
                            }
                        }
                        counters[rank][job.word(field::DONE) as usize] += 1;
                        next[rank] += 1;
                    }
                }
                if next == before {
                    break;
                }
            }
            for (table, next) in tables.iter().zip(next) {
                assert_eq!(next, table.jobs.len(), "{ranks} cards, {rows} rows");
            }
        }
    }
}

/// The prediction head's passes are chains of their own: one that answers has a layer's exchanges and no jobs of a choice, and one
/// whose rows only go into their rings tells nobody.
#[test]
fn a_head_has_a_layer_and_waits_for_nobody_where_it_only_reads() {
    for ranks in GROUPS {
        let model = share(ranks, 0);
        let sparse = |layer: &&Layer| {
            let routed = layer.feed.as_ref().and_then(|feed| feed.routed.as_ref());
            matches!(layer.mixer, Mixer::Sparse { .. }) && routed.is_some()
        };
        let own = Share {
            layers: vec![model.layers.iter().find(sparse).unwrap().clone()],
            ..model
        };
        let matrix = Matrix {
            at: 1 << 50,
            rows: WIDTH,
            tiles: 2 * WIDTH / TILE,
            fp4: false,
        };
        let join = Join {
            gains: [1 << 51, 1 << 52],
            matrix,
        };
        let work = Work::new(ranks, 1 << 14).unwrap();
        for (answers, exchanges) in [(true, 3), (false, 0)] {
            let table = Table::head(&own, &join, &work, BASE, 5, answers).unwrap();
            assert_eq!(table.exchanges, exchanges);
            assert_eq!(table.cut > 0, answers);
            assert_eq!(table.cuts[1], table.jobs.len());
            let count = |kind: Op| {
                let jobs = table.jobs.iter();
                jobs.filter(|job| op(job) == kind as u32).count()
            };
            assert_eq!([count(Op::Join), count(Op::Keep)], [10, 5]);
            let left = if answers { 5 } else { 0 };
            assert_eq!([count(Op::Leave), count(Op::Best)], [left, left]);
        }
    }
}

/// Every tile of a matrix is multiplied once a pass, whoever has it: 40 layers and the output matrix, by columns and rows.
#[test]
fn a_pass_multiplies_every_matrix_once() {
    for ranks in GROUPS {
        for (rank, table) in tables(ranks, 3).iter().enumerate() {
            let share = share(ranks, rank);
            let mut seen: BTreeMap<u64, u32> = BTreeMap::new();
            for job in table
                .jobs
                .iter()
                .filter(|job| op(job) == Op::ProductQ8 as u32)
            {
                let at =
                    u64::from(job.word(field::A[0])) | u64::from(job.word(field::A[0] + 4)) << 32;
                let spans = job.word(field::N[1]);
                *seen.entry(at).or_default() += spans * 4;
                assert!(spans > 0);
            }
            let tiles: u32 = seen.values().sum();
            let mut want = 0;
            let mut add = |matrix: &Matrix, tiles: usize| want += matrix.jobs() * tiles;
            for layer in &share.layers {
                let (inputs, output, width): (&[Matrix], _, _) = match &layer.mixer {
                    Mixer::Heads { inputs, output, .. } => (inputs, output, HEADS * VALUE),
                    Mixer::Sparse { inputs, output, .. } => {
                        (inputs, output, QUERY_HEADS * CHANNELS)
                    }
                };
                inputs.iter().for_each(|m| add(m, m.tiles));
                output.iter().for_each(|m| add(m, width / SUM_PARTS / TILE));
                if let Mixer::Sparse { queries, .. } = &layer.mixer {
                    add(queries, queries.tiles);
                }
                let Some(feed) = &layer.feed else { continue };
                add(&feed.up, feed.up.tiles);
                feed.down.iter().for_each(|m| add(m, m.tiles));
                if let Some(routed) = &feed.routed {
                    add(&routed.down, routed.down.tiles);
                    add(&routed.up, routed.up.tiles);
                }
            }
            add(&share.output, share.output.tiles);
            assert_eq!(tiles as usize, want, "rank {rank} of {ranks}");
        }
    }
}

/// What a pass costs in jobs: it is what the launch pays for whether a row is there or not.
#[test]
fn a_row_of_experts_is_most_of_a_pass() {
    for (ranks, rows, most) in [(4, 1, 70_000), (4, 32, 700_000), (2, 1, 120_000)] {
        let jobs = tables(ranks, rows)[0].jobs.len();
        assert!(
            jobs < most,
            "{jobs} jobs on one of {ranks} cards for {rows} rows"
        );
    }
}

/// A job of one row divides by that row's root mean square: two rows never read the same energies.
#[test]
fn every_row_is_divided_by_its_own_energies() {
    let address = |job: &Job, at: usize| {
        u64::from(job.word(field::A[at])) | u64::from(job.word(field::A[at] + 4)) << 32
    };
    for table in tables(4, 3) {
        for (kind, row) in [
            (Op::Pick, field::N[0]),
            (Op::Keep, field::N[0]),
            (Op::Attend, field::N[0]),
            (Op::Best, field::N[1]),
        ] {
            let mut rows: BTreeMap<u64, BTreeSet<u32>> = BTreeMap::new();
            for job in table.jobs.iter().filter(|job| op(job) == kind as u32) {
                let own = rows.entry(address(job, 1)).or_default();
                own.insert(job.word(row));
            }
            assert_eq!(rows.len(), 3, "{kind:?}");
            assert!(rows.values().all(|rows| rows.len() == 1), "{kind:?}");
        }
    }
}

/// A pass without a choice leaves its jobs out, and nobody else waits for them without saying so.
#[test]
fn a_pass_without_a_choice_has_all_that_its_jobs_wait_for() {
    for table in tables(4, 3) {
        let chosen = |index: usize| {
            let mut cuts = table.cuts.iter();
            cuts.any(|&first| (first..first + table.cut).contains(&index))
        };
        assert!(table.cut > 0 && table.cuts.is_sorted());
        let mut counters = vec![0_u32; table.counters];
        for (index, job) in table.jobs.iter().enumerate() {
            let choice = [Op::Ask, Op::Scan, Op::Mark, Op::Settle, Op::List];
            let kind = choice.iter().any(|&kind| op(job) == kind as u32);
            assert!(!kind || chosen(index));
            if chosen(index) {
                continue;
            }
            let left_out = job.word(field::OP) & field::CHOOSES != 0;
            for (i, wait) in field::WAITS.into_iter().enumerate() {
                let (at, need) = (job.word(wait) as usize, job.word(wait + 4));
                let there = need == 0 || counters[at] == need;
                assert_eq!(there, !(left_out && i == 1), "job {index}");
            }
            counters[job.word(field::DONE) as usize] += 1;
        }
    }
}
