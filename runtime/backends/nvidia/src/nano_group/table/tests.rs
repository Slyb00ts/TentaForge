// =============================================================================
// File: tests.rs
// Description: The jobs of a Nano group's pass: nobody waits for a later one, every flag is raised once, and no pass forgets a matrix.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nano_group::table
// =============================================================================

use super::*;
use crate::emitter::kernels::nano_chain::{Op, RowForm, TileKind, field, leave};
use std::collections::{BTreeMap, BTreeSet};
use tenta_execution_artifact::nemochonk_branches;

const GROUPS: [usize; 3] = [1, 2, 4];
const BASE: u64 = 1 << 40;
const FORMS: [RowForm; 2] = [RowForm::Codes, RowForm::Numbers];

/// A card's share of a model whose matrices lie one behind another.
fn share(form: RowForm, ranks: usize, rank: usize) -> Share {
    let own = match form {
        RowForm::Codes => TileKind::Q8,
        RowForm::Numbers => TileKind::Bf16,
    };
    let next = std::cell::Cell::new(1_u64 << 44);
    let place = |bytes: usize| next.replace(next.get() + bytes as u64);
    let matrix = |rows: usize, columns: usize, kind: TileKind| {
        let mut matrix = Matrix::new(0, [rows, columns / TILE], kind);
        matrix.at = place(matrix.bytes());
        matrix
    };
    let parts = |rows: usize, columns: usize, kind: TileKind| {
        let stored = part_columns(columns).unwrap()[0].stored.len();
        (0..SUM_PARTS / ranks)
            .map(|_| matrix(rows, stored, kind))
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
                inputs: [256, 256, 128, QUERY_HEADS * CHANNELS].map(|n| matrix(n, WIDTH, own)),
                output: parts(WIDTH, QUERY_HEADS * CHANNELS, own),
                norm: place(1024),
                queries: matrix(ASKED, WIDTH, own),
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
                inputs: rows.map(|n| matrix(n, WIDTH, own)),
                output: parts(WIDTH, HEADS * VALUE, own),
                constants: place(heads * CONSTANTS),
                record: number * heads * HEAD,
            }
        };
        let hidden = if branch == 1 { DENSE } else { HIDDEN };
        Layer {
            mixer,
            feed: (branch > 0).then(|| Feed {
                up: matrix(hidden / ranks, WIDTH, own),
                down: parts(WIDTH, hidden, own),
                routed: (branch == 2).then(|| Routed {
                    router: place(EXPERTS * WIDTH * 2),
                    biases: place(4 * EXPERTS),
                    down: matrix(LATENT, WIDTH, own),
                    up: matrix(WIDTH, LATENT, own),
                    gains: place(4 * LATENT),
                    units: matrix(EXPERTS * HIDDEN / ranks, LATENT, TileKind::Fp4),
                    answers: parts(EXPERTS * LATENT, HIDDEN, TileKind::Fp4),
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
        output: matrix(VOCABULARY / ranks, WIDTH, own),
    }
}

fn tables(form: RowForm, ranks: usize, rows: usize) -> Vec<Table> {
    let work = Work::new(form, ranks, 1 << 14, [0; 2]).unwrap();
    (0..ranks)
        .map(|rank| Table::new(&share(form, ranks, rank), &work, BASE, rows).unwrap())
        .collect()
}

fn is_product(job: &Job) -> bool {
    let products = [Op::ProductQ8, Op::ProductFp4, Op::ProductBf16];
    products.iter().any(|&own| own as u32 == op(job))
}

fn op(job: &Job) -> u32 {
    job.word(field::OP) & 255
}

/// The flags that a job helps to raise, each with the card that sees it, and the counter of the jobs that do with how many they are,
/// where it is not the job alone.
type Raised = (Vec<(usize, u32)>, Option<[u32; 2]>);

fn raised(job: &Job, ranks: usize) -> Option<Raised> {
    let everywhere = |flag: u32| (0..ranks).map(|card| (card, flag)).collect();
    if op(job) == Op::Tell as u32 {
        // a card's lines lie in a region of its own, and the flag goes with them
        let (part, regions) = (job.word(field::A[1]), job.word(field::N[0]));
        let flags = (0..ranks).map(|card| (card, part + card as u32 * regions));
        return Some((flags.collect(), None));
    }
    if op(job) == Op::Weigh as u32 {
        let [flag, counter, jobs] = [field::A[3], field::N[2], field::N[3]].map(|at| job.word(at));
        return Some((everywhere(flag), Some([counter, jobs])));
    }
    let product = is_product(job);
    (product && job.word(field::N[4]) == leave::SENT).then(|| {
        let [flag, counter, jobs] = [field::A[5], field::N[8], field::N[9]].map(|at| job.word(at));
        (everywhere(flag), Some([counter, jobs]))
    })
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
    for (ranks, form) in GROUPS.into_iter().flat_map(|n| FORMS.map(|form| (n, form))) {
        for rows in [1, 5, 32] {
            let tables = tables(form, ranks, rows);
            assert!(tables.iter().all(|t| t.exchanges == tables[0].exchanges));
            let mut flags = BTreeSet::new();
            let mut next = vec![0; ranks];
            let mut counters: Vec<_> = tables.iter().map(|t| t.counters.clone()).collect();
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
                            .all(|flag| flags.contains(&(rank, exchange, flag)))
                        {
                            break;
                        }
                        if let Some((raises, counts)) = raised(job, ranks) {
                            let last = counts.is_none_or(|[counter, jobs]| {
                                let count = &mut counters[rank][counter as usize];
                                *count += 1;
                                assert!(*count <= jobs, "a job of another part");
                                *count == jobs
                            });
                            for (card, flag) in raises.into_iter().filter(|_| last) {
                                let new = flags.insert((card, exchange, flag));
                                assert!(new, "a flag raised twice");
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

/// The prediction head's passes are chains of their own: one that answers has a layer's exchanges, that of a choice's scores among
/// them and none of slices, for its cache lies whole on every card, and one whose rows only go into their rings tells nobody.
#[test]
fn a_head_has_a_layer_and_waits_for_nobody_where_it_only_reads() {
    for (ranks, form) in GROUPS.into_iter().flat_map(|n| FORMS.map(|form| (n, form))) {
        let model = share(form, ranks, 0);
        let sparse = |layer: &&Layer| {
            let routed = layer.feed.as_ref().and_then(|feed| feed.routed.as_ref());
            matches!(layer.mixer, Mixer::Sparse { .. }) && routed.is_some()
        };
        let mut layer = model.layers.iter().find(sparse).unwrap().clone();
        if let Mixer::Sparse { inputs, .. } = &mut layer.mixer {
            // a card of the head attends with its own heads
            inputs[3].rows /= ranks;
        }
        let matrix = Matrix::new(1 << 50, [WIDTH, 2 * WIDTH / TILE], model.output.kind);
        let own = Share {
            layers: vec![layer],
            ..model
        };
        let join = Join {
            gains: [1 << 51, 1 << 52],
            matrix,
        };
        let work = Work::new(form, ranks, 1 << 14, [0; 2]).unwrap();
        for (answers, exchanges) in [(true, 4), (false, 0)] {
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
    for (ranks, form) in GROUPS.into_iter().flat_map(|n| FORMS.map(|form| (n, form))) {
        for (rank, table) in tables(form, ranks, 3).iter().enumerate() {
            let share = share(form, ranks, rank);
            let own = match form {
                RowForm::Codes => Op::ProductQ8,
                RowForm::Numbers => Op::ProductBf16,
            };
            let mut seen: BTreeMap<u64, u32> = BTreeMap::new();
            for job in table.jobs.iter().filter(|job| op(job) == own as u32) {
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
    for (ranks, rows, most) in [(4, 1, 75_000), (4, 32, 750_000), (2, 1, 125_000)] {
        let jobs = tables(RowForm::Codes, ranks, rows)[0].jobs.len();
        assert!(
            jobs < most,
            "{jobs} jobs on one of {ranks} cards for {rows} rows"
        );
    }
}

/// The passes of a card share their jobs: together they have hardly more than the widest one, and each has its own in their order.
#[test]
fn the_passes_of_a_card_have_their_jobs_once() {
    let work = Work::new(RowForm::Codes, 4, 1 << 20, [0; 2]).unwrap();
    let share = share(RowForm::Codes, 4, 1);
    let tables: Vec<_> = crate::nano_group::PASSES
        .iter()
        .map(|&rows| Table::new(&share, &work, BASE, rows).unwrap())
        .collect();
    let mut book = JobBook::default();
    let lists: Vec<_> = tables.iter().map(|table| book.take(table)).collect();
    for (table, list) in tables.iter().zip(&lists) {
        let own = list.iter().map(|&number| &book.jobs[number as usize]);
        assert!(own.eq(&table.jobs), "{} jobs", table.jobs.len());
    }
    let widest = tables.last().unwrap().jobs.len();
    let apart = tables.iter().map(|table| table.jobs.len() * JOB);
    let lists = tables.iter().map(JobBook::list_bytes).sum::<usize>();
    eprintln!(
        "{} jobs, {widest} in the widest pass: {} MB and lists of {} MB, each pass for itself {} MB",
        book.jobs.len(),
        book.bytes() / 1_000_000,
        lists / 1_000_000,
        apart.sum::<usize>() / 1_000_000
    );
    assert!(book.jobs.len() < widest * 11 / 10);
    assert!(book.bytes() + lists < 110_000_000);
}

/// Rows whose scores do not fit together go to passes of their own, in their order, and one row has room at any depth.
#[test]
fn the_scores_of_every_pass_have_room() {
    for (window, prompt) in [(1 << 20, 0), (1 << 20, 60 << 20), (200_000, 0), (4096, 0)] {
        let work = Work::new(RowForm::Codes, 4, window, [512, prompt]).unwrap();
        let seen = work.seen;
        let lines = |rows: &[usize]| rows.iter().map(|&n| score_lines(n)).sum::<usize>();
        assert!(seen.lines >= score_lines(window) && seen.rows > 0);
        assert!(seen.slice(0)[0] >= work.prompt + 512);
        assert!(seen.slice(SLICES - 1)[0] + seen.apart() <= work.bytes);
        assert!(SLICES * seen.apart() <= SCORE_ROOM.max(prompt));
        let deep = |row: usize| match row % 3 {
            0 => window,
            1 => 2048,
            _ => window / 2 + row,
        };
        for sees in [vec![window; 64], (0..64).map(deep).collect::<Vec<_>>()] {
            let passes = work.passes(sees.iter().copied());
            assert!(passes.len() <= work.most_passes(64), "{passes:?}");
            assert_eq!(passes.iter().map(Range::len).sum::<usize>(), 64);
            assert!(passes.is_sorted_by(|a, b| a.end == b.start));
            for pass in passes {
                assert!(pass.len() <= MOST_ROWS && lines(&sees[pass]) <= seen.lines);
            }
        }
        // a round of clients that all have short texts is cut by its rows alone
        assert_eq!(work.passes([2000; 40]), [0..32, 32..40]);
    }
    let served = Work::new(RowForm::Codes, 4, 1 << 20, [0; 2]).unwrap().seen;
    assert_eq!((served.rows, SLICES * served.apart()), (16, SCORE_ROOM));
}

/// A job of one row divides by that row's root mean square: two rows never read the same energies.
#[test]
fn every_row_is_divided_by_its_own_energies() {
    let address = |job: &Job, at: usize| {
        u64::from(job.word(field::A[at])) | u64::from(job.word(field::A[at] + 4)) << 32
    };
    for table in FORMS.into_iter().flat_map(|form| tables(form, 4, 3)) {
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
    for table in FORMS.into_iter().flat_map(|form| tables(form, 4, 3)) {
        let chosen = |index: usize| {
            let mut cuts = table.cuts.iter();
            cuts.any(|&first| (first..first + table.cut).contains(&index))
        };
        assert!(table.cut > 0 && table.cuts.is_sorted());
        let mut counters = table.counters.clone();
        for (index, job) in table.jobs.iter().enumerate() {
            let choice = [
                Op::Ask,
                Op::Scan,
                Op::Count,
                Op::Mark,
                Op::Settle,
                Op::List,
                Op::Deal,
            ];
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
