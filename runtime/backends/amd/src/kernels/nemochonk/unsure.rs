// =============================================================================
// File: unsure.rs
// Description: The recurrent layers of a NemoChonk step over rows that may be taken back: the runs of rows a seat has in a pass, and the packets that step them beside the seats' records or take them into those.
// Example: script.stage([UnsureDelta { runs, count, kept: false, .. }.packet()?]);
// =============================================================================

//! A verify gives a seat several rows, and only the host says how many of them stay. A recurrent state cannot give a row
//! back. So the pass leaves every record as it is, and the inputs of its recurrent layers stay on their card. Then the same
//! programs take the rows that stay into the records.
//!
//! A seat's rows lie behind each other in a pass, as a *run*. The packets have as many runs as the pass has rows, so that they
//! do not follow from how the rows are shared out, and a run past the last one has no rows.

use super::decode::BANKS;
use super::matrix::low_high;
use super::plan::{HEAD_LANES, HeadPlanes, KEY_WORDS, RecurrentHome, past, tile_magic};
use super::refused;
use super::script::{Script, Shelf};
use super::step::{HEAD_WAVES, MOST_STEP_ROWS, divided};
use super::target::{TargetLayer, TokenMixer};
use crate::kernels::program::{Dispatch, Program};
use std::io;
use std::ops::Range;

/// The rows of a layer that wait for what stays of them at the most: those of one full pass.
pub(crate) const UNSURE_ROWS: usize = MOST_STEP_ROWS;
/// The most rows of one run.
pub(super) const RUN_ROWS: usize = 32;
/// The rows that a card has room for whatever its seats hold: a whole draft of one seat, or the three
/// tokens that each of four seats drafts at the most, as many as gain by them.
pub(crate) const FEW_ROWS: usize = 16;
/// The rows of the rooms a budget may lend, the wide one first. A row keeps 2.4 MB a card, so a crowd whose seats leave no room
/// for a full pass still has some for half of one: each of 32 seats and as many tokens beside them.
pub(crate) const LENT_ROWS: [usize; 2] = [UNSURE_ROWS, UNSURE_ROWS / 2];

/// Bytes of a run as the programs read it: the address of the seat's record, and two words.
pub(super) const RUN_BYTES: usize = 16;

/// The rows of one seat in a pass: the address of its record, the first of them and how many they are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Run {
    pub(super) record: u64,
    pub(super) first: usize,
    pub(super) rows: usize,
}

fn entry(record: u64, words: [usize; 2]) -> [u8; RUN_BYTES] {
    let [low, high] = words.map(|word| word as u32);
    let mut bytes = [0; RUN_BYTES];
    bytes[..8].copy_from_slice(&record.to_le_bytes());
    bytes[8..12].copy_from_slice(&low.to_le_bytes());
    bytes[12..].copy_from_slice(&high.to_le_bytes());
    bytes
}

impl Run {
    /// What [`UnsureDelta`] reads of `runs`, with empty ones up to `count`.
    pub(super) fn walked(runs: &[Self], count: usize) -> Vec<u8> {
        let runs = runs
            .iter()
            .map(|run| entry(run.record, [run.first, run.rows]));
        let none = std::iter::repeat(entry(0, [0; 2]));
        runs.chain(none).take(count).flatten().collect()
    }
    /// What [`UnsureMix`] reads for each row of `runs`: its number, and how many rows of the run lie before it.
    pub(super) fn mixed(runs: &[Self]) -> Vec<u8> {
        let rows = runs.iter().flat_map(|run| {
            (0..run.rows).map(|place| entry(run.record, [run.first + place, place]))
        });
        rows.flatten().collect()
    }
    /// What [`UnsureMix`] reads to leave the history behind the last row of each of `runs`.
    pub(super) fn ends(runs: &[Self]) -> Vec<u8> {
        let last = runs.iter().filter(|run| run.rows > 0);
        let last = last.map(|run| {
            let place = run.rows - 1;
            entry(run.record, [run.first + place, place])
        });
        last.flatten().collect()
    }
}

/// What a card holds for rows that may be taken back: for each recurrent layer what its rows read, and behind the layers
/// what only the pass under way reads.
#[derive(Clone, Copy, Debug)]
pub(super) struct UnsurePlanes {
    first: u64,
    /// How many rows of a layer may wait.
    rows: usize,
    /// The words of a layer, and how many layers there are.
    layer: usize,
    layers: usize,
    /// The runs of a pass in each bank, for the convolution and for the delta rule.
    pub(super) runs: [[u64; 2]; BANKS],
    /// The same of the rows that stay.
    kept: [[u64; 2]; BANKS],
    pub(super) bytes: u64,
}

impl UnsurePlanes {
    pub(super) fn at(base: u64, heads: &Range<usize>, layers: usize, rows: usize) -> Self {
        let layer = HeadPlanes::outlasting_words(heads, rows);
        let mut own = Self {
            first: base,
            rows,
            layer,
            layers,
            runs: [[0; 2]; BANKS],
            kept: [[0; 2]; BANKS],
            bytes: 0,
        };
        let mut shelf = Shelf(base);
        let words = layers * layer;
        let (_, last) = own.layer(heads, 0, 0);
        shelf.take(words.max(last.words()) * 4);
        let mut list = |runs: usize| [(); 2].map(|()| shelf.take(runs * RUN_BYTES));
        own.runs = [(); BANKS].map(|()| list(own.pass()));
        own.kept = [(); BANKS].map(|()| list(rows));
        own.bytes = shelf.0 - base;
        own
    }

    /// The most rows of a pass.
    fn pass(&self) -> usize {
        self.rows.min(MOST_STEP_ROWS)
    }

    /// The planes of a recurrent layer for a pass whose rows wait from `at` on, and the address they count from.
    pub(super) fn layer(
        &self,
        heads: &Range<usize>,
        ordinal: usize,
        at: usize,
    ) -> (u64, HeadPlanes) {
        let behind = (self.layers - ordinal) * self.layer;
        let base = past(self.first, ordinal * self.layer);
        let planes = HeadPlanes::outlasting(heads, (self.rows, at), (behind, self.pass()));
        (base, planes)
    }

    /// What the card reads of `runs`, whose rows stay, and where.
    pub(super) fn stays(&self, runs: &[Run], bank: usize) -> [(u64, Vec<u8>); 2] {
        let [mixed, walked] = self.kept[bank];
        [
            (mixed, Run::ends(runs)),
            (walked, Run::walked(runs, runs.len())),
        ]
    }

    /// The packets that take the rows of `count` runs into the records of their seats. No layer waits for another.
    pub(super) fn taken(
        &self,
        layers: &[TargetLayer],
        rank: usize,
        (count, bank): (usize, usize),
    ) -> io::Result<Script> {
        let [mixed, walked] = self.kept[bank];
        let mut stage = Vec::with_capacity(2 * self.layers);
        for layer in layers {
            let TokenMixer::Recurrent(layer) = &layer.attention else {
                continue;
            };
            let home = layer.homes.get(rank);
            let RecurrentHome {
                heads,
                ordinal,
                history,
                state,
                conv,
                ..
            } = home.ok_or_else(|| refused("a card without its heads"))?;
            let (base, planes) = self.layer(heads, *ordinal, 0);
            let convolved = past(base, planes.convolved.first);
            let mix = UnsureMix {
                mixed: convolved,
                projected: past(base, planes.projected.first),
                runs: mixed,
                taps: *conv,
                heads: heads.len(),
                history: *history,
                count,
                kept: true,
            };
            let delta = UnsureDelta {
                mixed: convolved,
                rates: past(base, planes.rates.first),
                runs: walked,
                to: past(base, planes.delta.first),
                heads: heads.len(),
                state: *state,
                count,
                kept: true,
            };
            stage.extend([mix.packet()?, delta.packet()?]);
        }
        let mut script = Script::default();
        script.stage(stage);
        Ok(script)
    }
}

/// Deals runs of so many rows into rounds of up to `most`, as few as the longest ones first need. The answer is the runs of
/// each round.
pub(super) fn dealt(rows: &[usize], most: usize) -> Vec<Vec<usize>> {
    let mut order = (0..rows.len()).collect::<Vec<_>>();
    order.sort_by_key(|&run| std::cmp::Reverse(rows[run]));
    let mut rounds: Vec<(usize, Vec<usize>)> = Vec::new();
    for run in order {
        let mut open = rounds.iter_mut();
        match open.find(|(held, _)| held + rows[run] <= most) {
            Some((held, round)) => {
                *held += rows[run];
                round.push(run);
            }
            None => rounds.push((rows[run], vec![run])),
        }
    }
    rounds.into_iter().map(|(_, round)| round).collect()
}

fn packet(
    program: Program,
    workgroups: usize,
    arguments: Vec<(usize, u64)>,
) -> io::Result<Dispatch> {
    if workgroups == 0 {
        return Err(refused("a pass over no runs"));
    }
    Ok(Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(workgroups).map_err(super::other)?,
        arguments,
    })
}

/// The convolution of rows behind the ones before them, and the unit norm of their queries and keys.
#[derive(Clone, Copy, Debug)]
pub(super) struct UnsureMix {
    pub(super) mixed: u64,
    pub(super) projected: u64,
    /// [`Run::mixed`], or [`Run::ends`] where the rows are `kept`.
    pub(super) runs: u64,
    pub(super) taps: u64,
    pub(super) heads: usize,
    /// Where the past rows of the layer begin in a record.
    pub(super) history: usize,
    pub(super) count: usize,
    /// Whether the records take the past rows behind these, in the place of the mixed ones.
    pub(super) kept: bool,
}

impl UnsureMix {
    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        let vectors = self.heads * HEAD_LANES / KEY_WORDS;
        packet(
            Program::NanoUnsureMix,
            self.count * vectors,
            vec![
                (0x00, self.mixed),
                (0x08, self.projected),
                (0x10, self.runs),
                (0x18, self.taps),
                (0x20, divided(vectors)),
                (0x28, low_high(4 * self.heads, self.history)?),
                (0x30, u64::from(self.kept)),
            ],
        )
    }
}

/// The delta rule over the rows of each run, from the state of its seat.
#[derive(Clone, Copy, Debug)]
pub(super) struct UnsureDelta {
    pub(super) mixed: u64,
    pub(super) rates: u64,
    /// [`Run::walked`].
    pub(super) runs: u64,
    pub(super) to: u64,
    pub(super) heads: usize,
    /// Where the matrices of the layer begin in a record.
    pub(super) state: usize,
    pub(super) count: usize,
    /// Whether the records take the states behind these rows, in the place of the answers.
    pub(super) kept: bool,
}

impl UnsureDelta {
    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        let waves = self.heads * HEAD_WAVES;
        packet(
            Program::NanoUnsureDelta,
            self.count * waves,
            vec![
                (0x00, self.mixed),
                (0x08, self.rates),
                (0x10, self.runs),
                (0x18, self.to),
                (0x20, low_high(self.heads, waves)?),
                (0x28, tile_magic(waves) | ((self.state as u64) << 32)),
                (0x30, u64::from(self.kept)),
            ],
        )
    }
}

#[test]
fn a_calls_runs_go_into_as_few_rounds_as_hold_them() {
    let rounds = dealt(&[3, 1, 4, 4, 2, 4, 4, 4, 4, 4, 2, 4], 32);
    let rows = |round: &Vec<usize>| {
        let own = [3, 1, 4, 4, 2, 4, 4, 4, 4, 4, 2, 4];
        round.iter().map(|&run| own[run]).sum::<usize>()
    };
    assert_eq!(rounds.iter().map(rows).collect::<Vec<_>>(), [32, 8]);
    let mut named = rounds.concat();
    named.sort_unstable();
    assert_eq!(named, (0..12).collect::<Vec<_>>());
    assert_eq!(dealt(&[4; 32], MOST_STEP_ROWS).len(), 1);
    assert_eq!(dealt(&[1], MOST_STEP_ROWS), [[0]]);
}

/// Every layer has its own inputs, the planes of a pass lie behind all of them, and no two passes share a row.
#[test]
fn the_inputs_of_waiting_rows_lie_apart() {
    for (heads, rows) in [
        (0..12, UNSURE_ROWS),
        (12..24, UNSURE_ROWS),
        (0..12, FEW_ROWS),
    ] {
        let own = UnsurePlanes::at(0x1000, &heads, 32, rows);
        let pass = own.pass();
        let mut kept = Vec::new();
        let mut shared = Vec::new();
        for ordinal in 0..32 {
            for at in (0..rows).step_by(pass) {
                let (base, planes) = own.layer(&heads, ordinal, at);
                for plane in [planes.projected, planes.convolved, planes.rates] {
                    let words = pass * plane.stride;
                    let first = past(base, plane.first);
                    kept.push(first..past(first, words));
                }
                let first = past(base, planes.beta.first);
                shared.push(first..past(base, planes.words()));
            }
        }
        shared.dedup();
        assert_eq!(shared.len(), 1);
        kept.push(shared[0].clone());
        kept.sort_by_key(|range| range.start);
        assert!(kept.windows(2).all(|pair| pair[0].end <= pair[1].start));
        let lists = own.runs.iter().chain(&own.kept).flatten().min().unwrap();
        assert!(shared[0].end <= *lists && *lists < 0x1000 + own.bytes);
    }
}

#[test]
fn a_run_names_each_of_its_rows_and_an_empty_one_none() {
    let run = |record, first, rows| Run {
        record,
        first,
        rows,
    };
    let runs = [
        run(0x1_0000, 0, 1),
        run(0x2_0000, 1, 3),
        run(0x3_0000, 4, 0),
    ];
    let words = |bytes: Vec<u8>| {
        let entries = bytes.as_chunks::<RUN_BYTES>().0.iter();
        let entries = entries.map(|entry| {
            let word = |at: usize| u32::from_le_bytes(entry[at..at + 4].try_into().unwrap());
            (word(0), word(8), word(12))
        });
        entries.collect::<Vec<_>>()
    };
    let mixed = words(Run::mixed(&runs));
    let rows = [
        (0x1_0000, 0, 0),
        (0x2_0000, 1, 0),
        (0x2_0000, 2, 1),
        (0x2_0000, 3, 2),
    ];
    assert_eq!(mixed, rows);
    assert_eq!(words(Run::ends(&runs)), [rows[0], rows[3]]);
    let walked = words(Run::walked(&runs, 4));
    assert_eq!(
        walked,
        [
            (0x1_0000, 0, 1),
            (0x2_0000, 1, 3),
            (0x3_0000, 4, 0),
            (0, 0, 0)
        ]
    );
}
