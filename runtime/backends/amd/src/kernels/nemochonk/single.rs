// =============================================================================
// File: single.rs
// Description: The packets of a prompt block whose activations are one BF16 term each, for the original release of NemoChonk Nano.
// Example: let turns = single::pair_turns(rows, buffers, &pair, faults)?;
// =============================================================================

//! The BF16 prompt of the original release (ADR-0050 amendment of 2027-01-01, "One BF16 term for the original Nano prompt").
//! The host leads the block as it leads an exact one, and the two share their buffers. Here are the packets that differ: the
//! five projections of a recurrent layer, the dense, the shared and the latent pairs, and the experts. All others stay exact.
//!
//! Every packet has the address of its launch's **fault words**, one a row of the block. A one says that the row had a value
//! that BF16 does not hold, or a sum that is not finite, also where an activation would have hidden it. The words are zero
//! before the launch, and the host reads them before it uses a result.
//!
//! A down product reads what an up product wrote, whose activation makes a number of an infinity. So the two are never in one
//! launch: the products of a pair come in **turns** ([`ProductTurns`]), and a turn starts once the words of all cards behind the one
//! before it were zero. [`checked`] refuses a launch that would not wait.

use super::matrix::{NO_ROW, PART_WORDS};
use super::plan::{
    self, BlockBuffers, HIDDEN_WORDS, Lines, Picks, ProductMatrix, ProductPair, Share, Sheet,
    Stages, past, tile_magic,
};
use super::price::{DENSE_PAIR, EXPERT_BANKS, ROUTED_MATRICES, SHARED_PAIR};
use super::{LATENT_WORDS, STREAM_WORDS, refused};
use crate::kernels::program::{Dispatch, NANO_BF16_EXPERT_ROWS, NANO_BF16_ROWS, Program};
use std::io;
use tenta_execution_artifact::nemochonk_branches;
use tenta_schedule::routed::RoutedOrder;

/// Columns of a run of `NanoBf16Grouped`, and the fewest a matrix of the release may have: the error of narrower ones is not
/// bounded.
const RUN_COLUMNS: usize = 64;
const LEAST_COLUMNS: usize = 128;
/// Token rows that start together in the list of `NanoBf16Expert`, and the most of one record.
const TILE_SLOTS: usize = 16;
pub(super) const RECORD_ROWS: usize = 64;
/// The bound of the programs' 24-bit products.
const FARTHEST: usize = 1 << 24;
/// What an expert costs beside its tiles, a tile of it, and 128 rows of the shared pair, by the times of 2027-01-01. They only
/// choose the card of a shared row, and no bit follows from them.
const EXPERT_COST: u64 = 1;
const TILE_COST: u64 = 1;
const SHARED_COST: u64 = 17;

/// How a BF16 prompt multiplies by a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SingleProduct {
    /// As the exact prompt does.
    Exact,
    Grouped,
    Expert,
}

/// How it multiplies by the matrix of this full name. The router, the strengths and the decays of a recurrent layer, every
/// matrix of a sparse attention and the readout stay exact.
pub(super) fn product_of(name: &str) -> io::Result<SingleProduct> {
    let (layer, key) = super::target::layer_key(name)?;
    let Some((sparse, _)) = nemochonk_branches(layer) else {
        return Ok(SingleProduct::Exact);
    };
    let key = key.strip_suffix(".weight").unwrap_or(key);
    if EXPERT_BANKS.iter().any(|(bank, ..)| *bank == key) {
        return Ok(SingleProduct::Expert);
    }
    let recurrent = ["attn_q", "attn_k", "attn_v", "attn_gate", "attn_output"];
    let pairs = DENSE_PAIR.iter().chain(&SHARED_PAIR);
    let mut pairs = pairs.chain(&ROUTED_MATRICES[1..]);
    let taken = !sparse && recurrent.contains(&key) || pairs.any(|(own, ..)| *own == key);
    Ok(if taken {
        SingleProduct::Grouped
    } else {
        SingleProduct::Exact
    })
}

/// Whether `NanoBf16Grouped` takes a matrix of this type and shape within its bound of the error. The price asks it of every
/// matrix of a release.
pub(super) const fn takes_grouped(code: u32, rows: usize, columns: usize) -> bool {
    columns >= LEAST_COLUMNS && runs_grouped(code, rows, columns)
}

/// Whether the program can run over one at all.
const fn runs_grouped(code: u32, rows: usize, columns: usize) -> bool {
    code == 30
        && rows > 0
        && rows.is_multiple_of(NANO_BF16_ROWS)
        && columns > 0
        && columns.is_multiple_of(RUN_COLUMNS)
}

/// Whether `NanoBf16Expert` takes one.
pub(super) const fn takes_expert(code: u32, rows: usize, columns: usize) -> bool {
    code == 39
        && rows > 0
        && rows.is_multiple_of(NANO_BF16_EXPERT_ROWS)
        && columns >= 2 * LEAST_COLUMNS
        && columns.is_multiple_of(LEAST_COLUMNS)
}

fn pair(low: usize, high: usize) -> io::Result<u64> {
    let word = |of: usize| u32::try_from(of).map(u64::from).map_err(super::other);
    Ok(word(low)? | word(high)? << 32)
}

/// The workgroups of `groups` parts of a matrix by `many` parts of the rows, where the program's division by `by` is exact.
fn workgroups(groups: usize, many: usize, by: usize) -> io::Result<u32> {
    let all = groups.checked_mul(many);
    let all = all.filter(|all| all.checked_mul(by).is_some_and(|n| n <= u32::MAX as usize));
    all.and_then(|all| u32::try_from(all).ok())
        .ok_or_else(|| refused("a BF16 product of too many workgroups"))
}

/// A BF16 matrix over `rows` FP32 rows, each rounded to BF16 on the card. `faults` has the word of the first row.
pub(super) fn grouped_rows(
    matrix: ProductMatrix,
    rows: usize,
    from: Lines,
    to: Lines,
    activated: bool,
    faults: u64,
) -> io::Result<Dispatch> {
    if !runs_grouped(matrix.storage.code, matrix.rows, matrix.columns)
        || matrix.skipped != 0
        || rows == 0
        || faults == 0
        || !faults.is_multiple_of(4)
        || from.stride.max(to.stride) * 4 >= FARTHEST
    {
        return Err(refused("a BF16 product its program does not take"));
    }
    let groups = rows.div_ceil(NANO_BF16_ROWS);
    Ok(Dispatch {
        program: match activated {
            false => Program::NanoBf16Grouped,
            true => Program::NanoBf16GroupedUp,
        },
        barrier: true,
        workgroups: workgroups(matrix.rows / NANO_BF16_ROWS, groups, groups)?,
        arguments: vec![
            (0x00, matrix.weights),
            (0x08, from.first),
            (0x10, to.first),
            (0x18, pair(matrix.columns, 0)?),
            (0x20, pair(rows, matrix.rows)?),
            (0x28, pair(from.stride * 4, to.stride * 4)?),
            (0x30, groups as u64 | tile_magic(groups) << 32),
            (0x38, faults),
        ],
    })
}

/// [`grouped_rows`] of several runs of one matrix, whose answers lie side by side in a row.
pub(super) fn grouped_runs(
    runs: &[ProductMatrix],
    rows: usize,
    from: Lines,
    to: Lines,
    faults: u64,
) -> io::Result<Vec<Dispatch>> {
    let mut column = 0;
    let own = runs.iter().map(|&run| {
        let to = Lines {
            first: past(to.first, column),
            ..to
        };
        column += run.rows;
        grouped_rows(run, rows, from, to, false, faults)
    });
    own.collect()
}

/// Where a product of experts finds its records, its token rows and its answers.
pub(super) struct ExpertRows {
    /// The records, and how many there are.
    pub(super) records: (u64, usize),
    /// FP32 source rows for the up product, BF16 rows slot behind slot for the down product, with the bytes between two.
    pub(super) from: (u64, usize),
    /// BF16 rows of the up product, FP32 rows of the down product.
    pub(super) to: (u64, usize),
    /// The source row of each slot.
    pub(super) list: u64,
    /// The fault word of the first source row.
    pub(super) faults: u64,
}

/// The experts of one bank over the rows their records name. `matrix` is the one the records count from.
pub(super) fn expert_rows(
    matrix: ProductMatrix,
    rows: &ExpertRows,
    up: bool,
) -> io::Result<Dispatch> {
    if !takes_expert(matrix.storage.code, matrix.rows, matrix.columns)
        || matrix.skipped != 0
        || rows.records.1 == 0
        || rows.list == 0
        || rows.faults == 0
        || rows.from.1.max(rows.to.1) >= FARTHEST
    {
        return Err(refused("a BF16 product its experts' program does not take"));
    }
    let groups = matrix.rows / NANO_BF16_EXPERT_ROWS;
    Ok(Dispatch {
        program: match up {
            false => Program::NanoBf16Expert,
            true => Program::NanoBf16ExpertUp,
        },
        barrier: true,
        workgroups: workgroups(groups, rows.records.1, groups)?,
        arguments: vec![
            (0x00, matrix.weights),
            (0x08, rows.from.0),
            (0x10, rows.to.0),
            (0x18, rows.records.0),
            (0x20, groups as u64 | tile_magic(groups) << 32),
            (0x28, pair(matrix.columns, matrix.stride())?),
            (0x30, pair(rows.from.1, rows.to.1)?),
            (0x38, rows.list),
            (0x40, rows.faults),
        ],
    })
}

/// The records of some experts, each the bytes its matrix lies behind the first one and its token rows. An expert's rows start
/// a tile of slots. Its answers lie `pitch` bytes apart at the places of its slots, or where they are `packed` without a gap
/// behind those of the expert before it.
pub(super) fn expert_records(experts: &[(u64, usize)], pitch: usize, packed: bool) -> Vec<u32> {
    let (mut words, mut tile, mut row) = (Vec::new(), 0, 0);
    for &(far, rows) in experts {
        for first in (0..rows).step_by(RECORD_ROWS) {
            let to = if packed { row } else { tile * TILE_SLOTS };
            let (to, some) = ((to * pitch) as u64, (rows - first).min(RECORD_ROWS));
            words.extend([far as u32, (far >> 32) as u32, to as u32, (to >> 32) as u32]);
            words.extend([tile as u32, some as u32, 0, 0]);
            tile += some.div_ceil(TILE_SLOTS);
            row += some;
        }
    }
    words
}

/// The launches of one card's pairs in order. Each waits for the fault words of every card behind the one before it.
pub(super) type ProductTurns = Vec<Stages>;

/// Stages of ups and downs in turn, cut behind the first one and behind every pair of a down and the next wave's up. That up
/// reads nothing the down wrote, and writes where the down has read.
fn apart(mut stages: Stages) -> ProductTurns {
    let behind = stages.split_off(stages.len().min(1));
    let mut turns = vec![stages];
    turns.extend(behind.chunks(2).map(<[_]>::to_vec));
    turns
}

/// A launch of several cards: of each its number, its packets, and the words of answers the host gets of it.
pub(super) type Launch = Vec<(usize, Stages, usize)>;

/// The launches of the turns of some cards, each with the words its products leave. The copy of the answers is behind a card's last
/// turn. Behind the others it is one quad that nobody reads, which waits for packets that end beside each other.
pub(super) fn launches(cards: Vec<(usize, ProductTurns, usize)>) -> Vec<Launch> {
    let count = cards.iter().map(|(_, turns, _)| turns.len()).max();
    let mut launches = vec![Vec::new(); count.unwrap_or(0)];
    for (rank, turns, words) in cards {
        let last = turns.len();
        for (turn, (launch, stages)) in launches.iter_mut().zip(turns).enumerate() {
            let words = if turn + 1 == last { words } else { 4 };
            launch.push((rank, stages, words));
        }
    }
    launches
}

/// Whether a packet of a BF16 product reads activations of the card, which start at `hidden`, and whether it writes some. None for
/// another program.
pub(super) fn activations(packet: &Dispatch, hidden: u64) -> Option<[bool; 2]> {
    use Program::{NanoBf16Expert, NanoBf16ExpertUp, NanoBf16Grouped, NanoBf16GroupedUp};
    let own = [
        NanoBf16Grouped,
        NanoBf16GroupedUp,
        NanoBf16Expert,
        NanoBf16ExpertUp,
    ];
    let all = hidden..past(hidden, HIDDEN_WORDS);
    let within = |at: usize| {
        let mut words = packet.arguments.iter();
        words.any(|(offset, value)| *offset == at && all.contains(value))
    };
    own.contains(&packet.program)
        .then(|| [within(0x08), within(0x10)])
}

/// Refuses a launch in which a packet would use what a BF16 product of it wrote, whose fault words nobody has read. A copy to the
/// host's own memory may take it there: the host drops it with the launch.
pub(super) fn checked(plan: &[Dispatch], hidden: u64) -> io::Result<()> {
    // Whether a BF16 product is in front of a packet, in an earlier stage or at all, and whether one wrote activations.
    let (mut before, mut any, mut wrote) = (false, false, false);
    for packet in plan {
        before |= packet.barrier && any;
        let astray = match activations(packet, hidden) {
            Some([reads, writes]) => {
                let astray = reads && wrote;
                (any, wrote) = (true, wrote || writes);
                astray
            }
            None => before && packet.program != Program::CopyFlat,
        };
        if astray {
            return Err(refused(
                "a packet that uses a row before its fault word is read",
            ));
        }
    }
    Ok(())
}

/// The up with its activation, then the down over the FP32 rows it wrote, each a turn.
pub(super) fn pair_turns(
    rows: usize,
    buffers: BlockBuffers,
    pair: &ProductPair,
    faults: u64,
) -> io::Result<ProductTurns> {
    let from = Lines {
        first: buffers.rows(),
        stride: pair.up.columns,
    };
    let to = Lines {
        first: buffers.results,
        stride: pair.down.rows,
    };
    let [up, down] = pair_packets(rows, (from, buffers.hidden, to), pair, faults)?;
    Ok(apart(vec![vec![up], vec![down]]))
}

fn pair_packets(
    rows: usize,
    (from, hidden, to): (Lines, u64, Lines),
    pair: &ProductPair,
    faults: u64,
) -> io::Result<[Dispatch; 2]> {
    if rows * pair.up.rows > HIDDEN_WORDS {
        return Err(refused("a block past its activations"));
    }
    let middle = Lines {
        first: hidden,
        stride: pair.up.rows,
    };
    Ok([
        grouped_rows(pair.up, rows, from, middle, true, faults)?,
        grouped_rows(pair.down, rows, middle, to, false, faults)?,
    ])
}

/// The rows of the shared pair on each card, cut at whole workgroups of its program.
pub(super) fn level_shares(
    rows: usize,
    order: &RoutedOrder,
    shared: &[ProductPair],
    experts: &[ProductPair],
) -> io::Result<Vec<Share>> {
    let mut loads = vec![0; shared.len()];
    for (span, pair) in order.offsets.windows(2).zip(experts) {
        let tiles = u64::from(span[1] - span[0]).div_ceil(TILE_SLOTS as u64);
        let load = loads.get_mut(pair.up.rank);
        *load.ok_or_else(|| refused("an expert on no card"))? +=
            tiles * TILE_COST + u64::from(tiles > 0) * EXPERT_COST;
    }
    let parts = plan::level(rows, &loads, SHARED_COST, NANO_BF16_ROWS).into_iter();
    let shares = parts.zip(shared);
    Ok(shares.map(|(rows, &pair)| Share { rows, pair }).collect())
}

/// An expert's pair and the source rows of its picks on one card, in order.
struct Chosen {
    pair: ProductPair,
    rows: Vec<u32>,
}

impl Chosen {
    fn slots(&self) -> usize {
        self.rows.len().next_multiple_of(TILE_SLOTS)
    }
}

/// The turns of one card's picks, with the answers in the places of [`Picks::stages`]. The BF16 rows between an expert's two
/// products lie by slots, up to fifteen of them empty. Where those of all experts pass the room behind the shared pair's, the
/// others go in another wave over the same words.
pub(super) fn routed_turns(
    picks: &Picks,
    buffers: BlockBuffers,
    sheet: &mut Sheet,
    faults: u64,
) -> io::Result<ProductTurns> {
    let [shared, experts] = &picks.ups;
    let mut stages = Vec::with_capacity(2);
    let mut hidden = 0;
    if let (Some(up), Some(down)) = (shared.first(), picks.downs[0].first()) {
        let rows = shared.len();
        let [from, to] = [
            (up.input, up.matrix.columns),
            (down.output, down.matrix.rows),
        ];
        let [from, to] = [from, to].map(|(first, stride)| Lines { first, stride });
        let pair = ProductPair {
            up: up.matrix,
            down: down.matrix,
        };
        let own = past(faults, picks.shared.start);
        let packets = pair_packets(rows, (from, buffers.hidden, to), &pair, own)?;
        stages.extend(packets.map(|packet| vec![packet]));
        hidden = rows * up.matrix.rows * 4;
    }
    let mut chosen: Vec<Chosen> = Vec::new();
    for (up, down) in experts.iter().zip(&picks.downs[1]) {
        let far = up.input.checked_sub(buffers.rows());
        let row = far.filter(|far| far.is_multiple_of((LATENT_WORDS * 4) as u64));
        let row = row.map(|far| far / (LATENT_WORDS * 4) as u64);
        let row = row.and_then(|row| u32::try_from(row).ok());
        let row = row.ok_or_else(|| refused("an expert's row that is no latent one"))?;
        match chosen.last_mut() {
            Some(last) if last.pair.up == up.matrix => last.rows.push(row),
            _ => chosen.push(Chosen {
                pair: ProductPair {
                    up: up.matrix,
                    down: down.matrix,
                },
                rows: vec![row],
            }),
        }
    }
    let Some(first) = chosen.first() else {
        return Ok(apart(stages));
    };
    let (up_rows, down_rows) = (first.pair.up.rows, first.pair.down.rows);
    let (half, full) = (up_rows * 2, down_rows * 4);
    let room = (HIDDEN_WORDS * 4 - hidden) / half;
    let mut to = match picks.downs[1].first() {
        Some(down) => down.output,
        None => return Err(refused("experts without their way down")),
    };
    let between = buffers.hidden + hidden as u64;
    let mut rest = chosen.as_slice();
    let mut wave = 0;
    while !rest.is_empty() {
        let mut slots = 0;
        let fit = rest.iter().take_while(|own| {
            slots += own.slots();
            slots <= room
        });
        let (now, later) = rest.split_at(fit.count());
        if now.is_empty() {
            return Err(refused("an expert's rows past their activations"));
        }
        rest = later;
        let mut list = Vec::new();
        for own in now {
            list.resize(list.len().next_multiple_of(TILE_SLOTS), NO_ROW);
            list.extend_from_slice(&own.rows);
        }
        let list = sheet.put(list)?;
        let latents = (buffers.rows(), LATENT_WORDS * 4);
        for (at, up) in [true, false].into_iter().enumerate() {
            let of = |own: &Chosen| if up { own.pair.up } else { own.pair.down };
            let base = now.iter().map(of).min_by_key(|matrix| matrix.weights);
            let base = base.ok_or_else(|| refused("a product of no experts"))?;
            let mut experts = Vec::with_capacity(now.len());
            for own in now {
                let matrix = of(own);
                let same = ProductMatrix {
                    weights: base.weights,
                    ..matrix
                };
                if same != base {
                    return Err(refused("experts of two banks in one packet"));
                }
                experts.push((matrix.weights - base.weights, own.rows.len()));
            }
            let records = expert_records(&experts, if up { half } else { full }, !up);
            let count = records.len() / PART_WORDS;
            let rows = ExpertRows {
                records: (sheet.put(records)?, count),
                from: if up { latents } else { (between, half) },
                to: if up { (between, half) } else { (to, full) },
                list,
                faults,
            };
            let packet = expert_rows(base, &rows, up)?;
            match stages.get_mut(2 * wave + at) {
                Some(stage) => stage.push(packet),
                None => stages.push(vec![packet]),
            }
        }
        to += (now.iter().map(|own| own.rows.len()).sum::<usize>() * full) as u64;
        wave += 1;
    }
    Ok(apart(stages))
}

/// What a unit of heads has of q, k, v and the gate is whole workgroups of the program, and so are the rows that no heads share.
const _: () = {
    assert!((plan::HEAD_UNIT * plan::HEAD_WORDS).is_multiple_of(NANO_BF16_ROWS));
    assert!((plan::HEAD_UNIT * plan::KEY_WORDS).is_multiple_of(NANO_BF16_ROWS));
    assert!(STREAM_WORDS.is_multiple_of(NANO_BF16_ROWS));
    assert!(LATENT_WORDS.is_multiple_of(NANO_BF16_ROWS));
};
