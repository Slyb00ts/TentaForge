//! **The sparse attention's indexer dispatches** (ADR-0068 §9, `tenta_schedule::qsa`): a sparse layer's turned
//! queries and closed block keys (`qsa_index_prep`), and, where a row of the pass sees more complete blocks than the
//! budget, every row's scores and mask (`qsa_index_scores`, `qsa_index_select`), which the layer's readers take.
//!
//! The rows come cut by `kernels/schedule.rs` (the one file that projects a pass's rows): runs of one seat's
//! consecutive positions, or a folded step of one row a seat. Every address here is a pass row's.

use tenta_schedule::qsa::{INDEX_HEADS, INDEX_WIDTH};

use super::stream_layer::{IndexLayout, SCORE_ROWS};
use crate::kernels::program::{Dispatch, Program};

/// Threads' blocks a score workgroup takes (`qsa_index_scores`: one block a thread).
const SCORE_CHUNK_BLOCKS: usize = 256;

/// Rows of one seat a score workgroup holds the queries of.
const SCORE_TILE_ROWS: usize = 16;

/// **One seat's consecutive rows of a pass**, as the indexer walks them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IndexRun {
    /// The pass row it starts at, its rows and its first row's position.
    pub(super) first_row: usize,
    pub(super) rows: usize,
    pub(super) first_position: usize,
    /// The seat's row of the block table and its record's history (the rings stand past it).
    pub(super) table_row: u64,
    pub(super) history: u64,
}

/// **A folded step's index entries** (`FoldStage::Index`): the table, its shift and its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IndexFold {
    pub(super) tables: u64,
    pub(super) shift: u32,
    pub(super) rows: usize,
}

/// **A pass as the indexer runs it**: its runs (a folded step's are its rows, row zero's carrying the arguments),
/// and whether any row selects.
#[derive(Clone, Debug)]
pub(super) struct IndexPass {
    pub(super) runs: Vec<IndexRun>,
    pub(super) fold: Option<IndexFold>,
    pub(super) selects: bool,
}

/// The indexer's buffers, as addresses.
#[derive(Clone, Copy, Debug)]
pub(super) struct IndexAddresses {
    pub(super) queries: u64,
    pub(super) keys: u64,
    pub(super) turned: u64,
    pub(super) scores: u64,
    pub(super) masks: u64,
    pub(super) turns: u64,
}

impl IndexAddresses {
    /// The addresses of `layout` in an allocation at `base`.
    pub(super) const fn of(layout: IndexLayout, base: u64) -> Self {
        Self {
            queries: base + layout.queries,
            keys: base + layout.keys,
            turned: base + layout.turned,
            scores: base + layout.scores,
            masks: base + layout.masks,
            turns: base + layout.turns,
        }
    }
}

/// **One sparse layer**: its key cache, its two norms' gains, the epsilon, its ring past a record's history, and the
/// key block's geometry (a block's bytes and where its block keys stand in it).
#[derive(Clone, Copy, Debug)]
pub(super) struct IndexLayer {
    pub(super) keys: u64,
    pub(super) query_norm: u64,
    pub(super) key_norm: u64,
    pub(super) epsilon: f32,
    pub(super) ring: u64,
    pub(super) block_bytes: u32,
    pub(super) block_keys_at: u32,
}

/// The index queries' elements a row (four heads of 128) and the raw key's.
const QUERY_ELEMENTS: u64 = (INDEX_HEADS * INDEX_WIDTH) as u64;
const KEY_ELEMENTS: u64 = INDEX_WIDTH as u64;

/// `qsa_index_prep`'s mode bits: the queries and the closing blocks' keys, then the ring.
const MODE_QUERIES: u64 = 1;
const MODE_RING: u64 = 2;

fn prep(
    at: IndexAddresses,
    layer: IndexLayer,
    run: IndexRun,
    mode: u64,
    fold: Option<IndexFold>,
) -> Dispatch {
    let row = run.first_row as u64;
    let mut arguments = vec![
        (0x00, at.queries + row * QUERY_ELEMENTS * 4),
        (0x08, at.keys + row * KEY_ELEMENTS * 4),
        (0x10, at.turned + row * QUERY_ELEMENTS * 4),
        (0x18, layer.query_norm),
        (0x20, layer.key_norm),
        (0x28, layer.keys),
        (0x30, run.table_row),
        (0x38, run.history + layer.ring),
        (0x40, run.first_position as u64 | (run.rows as u64) << 32),
        (
            0x48,
            u64::from(layer.epsilon.to_bits()) | u64::from(layer.block_keys_at) << 32,
        ),
        (0x50, at.turns),
        (0x58, mode | u64::from(layer.block_bytes) << 32),
    ];
    let mut workgroups = run.rows as u32;
    if let Some(fold) = fold {
        arguments.push((0x60, fold.tables));
        arguments.push((0x68, u64::from(fold.shift) | (fold.rows as u64) << 32));
        workgroups = 1 << fold.shift;
    }
    Dispatch {
        program: Program::QsaIndexPrep,
        barrier: false,
        workgroups,
        arguments,
    }
}

/// **The indexer's dispatches of one sparse layer**, after its two products wrote the pass's index queries and raw
/// keys: the prep, then (where a row selects) the scores and the masks in runs of [`SCORE_ROWS`] rows. The first
/// dispatch waits for the products; every later one for the one before it where it reads what that wrote.
pub(super) fn index_dispatches(
    at: IndexAddresses,
    layout: IndexLayout,
    pass: &IndexPass,
    layer: IndexLayer,
) -> Vec<Dispatch> {
    let mut plan = Vec::new();
    match pass.fold {
        Some(fold) => {
            let mut queries = prep(
                at,
                layer,
                pass.runs[0],
                MODE_QUERIES | MODE_RING,
                Some(fold),
            );
            queries.barrier = true;
            plan.push(queries);
        }
        None => {
            // every seat's queries and closing keys, then every seat's ring (a closing block reads the keys
            // before its run from the ring, which the second dispatch then moves on)
            for (index, run) in pass.runs.iter().enumerate() {
                let mut queries = prep(at, layer, *run, MODE_QUERIES, None);
                queries.barrier = index == 0;
                plan.push(queries);
            }
            for (index, run) in pass.runs.iter().enumerate() {
                let mut ring = prep(at, layer, *run, MODE_RING, None);
                ring.barrier = index == 0;
                plan.push(ring);
            }
        }
    }
    if !pass.selects {
        return plan;
    }
    let (stride, words) = (layout.stride, layout.words);
    match pass.fold {
        Some(fold) => {
            let run = pass.runs[0];
            let last = pass
                .runs
                .iter()
                .map(|run| run.first_position)
                .max()
                .unwrap_or(run.first_position);
            let chunks = tenta_schedule::qsa::visible_blocks(last)
                .div_ceil(SCORE_CHUNK_BLOCKS)
                .max(1);
            let folded = |offset: usize| {
                [
                    (offset, fold.tables),
                    (offset + 8, u64::from(fold.shift) | (fold.rows as u64) << 32),
                ]
            };
            let mut arguments = scores_arguments(at, layer, run, at.scores, stride, chunks);
            arguments.extend(folded(0x40));
            plan.push(Dispatch {
                program: Program::QsaIndexScores,
                barrier: true,
                workgroups: (chunks << fold.shift) as u32,
                arguments,
            });
            let mut arguments = select_arguments(run, at.scores, at.masks, stride, words);
            arguments.extend(folded(0x20));
            plan.push(Dispatch {
                program: Program::QsaIndexSelect,
                barrier: true,
                workgroups: 1 << fold.shift,
                arguments,
            });
        }
        None => {
            // pieces of the runs packed into the score rows, scored together and then selected together
            let mut pieces: Vec<(IndexRun, usize)> = Vec::new();
            let mut held = 0;
            let flush = |plan: &mut Vec<Dispatch>, pieces: &mut Vec<(IndexRun, usize)>| {
                for (index, (piece, score_row)) in pieces.iter().enumerate() {
                    let scores = at.scores + (score_row * stride * 4) as u64;
                    let last = piece.first_position + piece.rows - 1;
                    let chunks = tenta_schedule::qsa::visible_blocks(last)
                        .div_ceil(SCORE_CHUNK_BLOCKS)
                        .max(1);
                    plan.push(Dispatch {
                        program: Program::QsaIndexScores,
                        barrier: index == 0,
                        workgroups: (piece.rows.div_ceil(SCORE_TILE_ROWS) * chunks) as u32,
                        arguments: scores_arguments(at, layer, *piece, scores, stride, chunks),
                    });
                }
                for (index, (piece, score_row)) in pieces.iter().enumerate() {
                    let scores = at.scores + (score_row * stride * 4) as u64;
                    let masks = at.masks + (piece.first_row * words * 4) as u64;
                    plan.push(Dispatch {
                        program: Program::QsaIndexSelect,
                        barrier: index == 0,
                        workgroups: piece.rows as u32,
                        arguments: select_arguments(*piece, scores, masks, stride, words),
                    });
                }
                pieces.clear();
            };
            for run in &pass.runs {
                let mut done = 0;
                while done < run.rows {
                    if held == SCORE_ROWS {
                        flush(&mut plan, &mut pieces);
                        held = 0;
                    }
                    let rows = (run.rows - done).min(SCORE_ROWS - held);
                    pieces.push((
                        IndexRun {
                            first_row: run.first_row + done,
                            rows,
                            first_position: run.first_position + done,
                            ..*run
                        },
                        held,
                    ));
                    held += rows;
                    done += rows;
                }
            }
            flush(&mut plan, &mut pieces);
        }
    }
    plan
}

fn scores_arguments(
    at: IndexAddresses,
    layer: IndexLayer,
    run: IndexRun,
    scores: u64,
    stride: usize,
    chunks: usize,
) -> Vec<(usize, u64)> {
    vec![
        (0x00, at.turned + run.first_row as u64 * QUERY_ELEMENTS * 4),
        (0x08, layer.keys),
        (0x10, run.table_row),
        (0x18, scores),
        (0x20, run.first_position as u64 | (run.rows as u64) << 32),
        (0x28, stride as u64 | u64::from(layer.block_keys_at) << 32),
        (0x30, chunks as u64 | u64::from(layer.block_bytes) << 32),
    ]
}

fn select_arguments(
    run: IndexRun,
    scores: u64,
    masks: u64,
    stride: usize,
    words: usize,
) -> Vec<(usize, u64)> {
    vec![
        (0x00, scores),
        (0x08, masks),
        (0x10, run.first_position as u64 | (run.rows as u64) << 32),
        (0x18, stride as u64 | (words as u64) << 32),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> IndexLayout {
        IndexLayout {
            queries: 0,
            keys: 0x1000,
            turned: 0x2000,
            scores: 0x3000,
            stride: 1_024,
            masks: 0x10_0000,
            words: 32,
            turns: 0x20_0000,
        }
    }

    fn layer() -> IndexLayer {
        IndexLayer {
            keys: 0x4000_0000,
            query_norm: 0x10,
            key_norm: 0x20,
            epsilon: 1.0e-6,
            ring: 0x400,
            block_bytes: 17 * 1_024,
            block_keys_at: 16 * 1_024,
        }
    }

    /// **A prompt of 600 rows past the dense rows is scored and selected in pieces of 256**, each piece's masks at
    /// its own pass rows and its scores at its own score rows, and a pass whose rows do not select only preps.
    ///
    /// **Mutation caught:** a piece's masks written at its score row, or a run's second piece starting at the run's
    /// first position.
    #[test]
    fn a_long_run_is_scored_in_pieces_at_its_own_rows() {
        let run = IndexRun {
            first_row: 0,
            rows: 600,
            first_position: 3_000,
            table_row: 0x5000,
            history: 0x9000,
        };
        let at = IndexAddresses::of(layout(), 0);
        let quiet = IndexPass {
            runs: vec![run],
            fold: None,
            selects: false,
        };
        let plan = index_dispatches(at, layout(), &quiet, layer());
        assert_eq!(plan.len(), 2, "a pass that selects nothing only preps");
        let pass = IndexPass {
            selects: true,
            ..quiet
        };
        let plan = index_dispatches(at, layout(), &pass, layer());
        let selects: Vec<&Dispatch> = plan
            .iter()
            .filter(|dispatch| dispatch.program == Program::QsaIndexSelect)
            .collect();
        assert_eq!(selects.len(), 3);
        let word = |dispatch: &Dispatch, offset: usize| {
            dispatch
                .arguments
                .iter()
                .find(|(at, _)| *at == offset)
                .map(|(_, value)| *value)
                .expect("the argument")
        };
        assert_eq!(word(selects[1], 0x08), at.masks + 256 * 32 * 4);
        assert_eq!(word(selects[1], 0x10) & 0xffff_ffff, 3_256);
        assert_eq!(word(selects[2], 0x00), at.scores);
        assert_eq!(word(selects[2], 0x10) >> 32, 88);
    }
}
