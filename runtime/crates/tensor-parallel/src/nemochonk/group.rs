// =============================================================================
// File: group.rs
// Description: How a tensor group of any number of ranks divides Nano: its matrices, its sums and its cache.
// Example: let split = nano_split("blk.4.ffn_down_exps.weight", &geometry)?; let parts = group_parts(2)?;
// =============================================================================

//! Every rank runs every layer. The heads of the recurrence, the hidden units of every pair (routed, shared and dense) and the
//! rows of the output matrix are divided, and so are the positions of the sparse layers, whose keys, values and selection keys
//! no two ranks keep: a rank attends with every head to its own [`attention_slice`]s. The small matrices stand on every rank.
//! The router, the streams' weights, the norms, the rates and the taps are numbers that a load makes its constants of
//! ([`NanoSplit::Load`]).
//!
//! **The order of a sum is the model's, not the group's.** A product whose columns are divided is computed in
//! [`SUM_PARTS`] parts of fixed columns, each by one rank, and the parts are added as `(p0 + p1) + (p2 + p3)`. A rank adds
//! the parts it holds and sends one row, so groups of one, two and four ranks have equal bits on one architecture. The idea
//! of dividing every expert by its hidden units, instead of dividing the experts, is QEngine's.

use super::pass::PASS_HEADS;
use super::refuse;
use crate::TensorParallelResult;
use crate::partition::{STEP_COLUMNS, floor_partition, rank_tree_sum};
use std::ops::Range;
use tenta_core_types::ModelShape;
use tenta_execution_artifact::{NanoRowGeometry, nemochonk_branches};

/// The parts of every sum that crosses ranks.
pub const SUM_PARTS: usize = 4;
/// The width of the residual streams, and that of the experts' latent rows.
pub const WIDTH: usize = ModelShape::nemochonk_nano().hidden;
pub const LATENT: usize = 768;
/// The heads of the sparse attention.
pub const QUERY_HEADS: usize = 16;

/// The parts of a sum that each of `ranks` ranks computes, in rank order.
///
/// # Errors
/// A number of ranks that does not divide [`SUM_PARTS`]: its ranks would have unequal work.
pub fn group_parts(ranks: usize) -> TensorParallelResult<Vec<Range<usize>>> {
    if ranks == 0 || !SUM_PARTS.is_multiple_of(ranks) {
        return Err(refuse("a Nano group has one, two or four ranks"));
    }
    floor_partition(SUM_PARTS, ranks)
}

/// The columns of one part of a sum: its own, and the whole column steps around them that a rank stores and multiplies. A
/// value of the input outside its own columns counts as zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartColumns {
    pub own: Range<usize>,
    pub stored: Range<usize>,
}

/// The parts of a product over `columns` columns. All of them store equally many.
///
/// # Errors
/// Columns that are no whole steps, or parts whose stored columns differ in number.
pub fn part_columns(columns: usize) -> TensorParallelResult<Vec<PartColumns>> {
    if !columns.is_multiple_of(STEP_COLUMNS) {
        return Err(refuse("a Nano product of broken column steps"));
    }
    let parts = floor_partition(columns, SUM_PARTS)?.into_iter().map(|own| {
        let first = own.start / STEP_COLUMNS * STEP_COLUMNS;
        PartColumns {
            stored: first..own.end.next_multiple_of(STEP_COLUMNS),
            own,
        }
    });
    let parts = parts.collect::<Vec<_>>();
    let width = |part: &PartColumns| part.stored.len();
    if !parts
        .iter()
        .map(width)
        .eq(parts.iter().map(|_| parts.first().map_or(0, width)))
    {
        return Err(refuse("a Nano product of uneven parts"));
    }
    Ok(parts)
}

/// How a group holds one tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NanoSplit {
    /// Every rank all of it.
    Every,
    /// Every rank an equal run of each `of` rows: a plane of the recurrence by its heads, a pair or each of its experts by its
    /// hidden units, the output matrix by its words.
    Rows { of: u64 },
    /// Every rank the columns of its parts ([`part_columns`]), one part behind another.
    Columns,
    /// No rank: numbers that the load makes its constants of, in a form of the backend's own.
    Load,
}

/// How a group holds the tensor `name` of these rows.
///
/// # Errors
/// A tensor of a layer that the model does not have.
pub fn nano_split(name: &str, shape: &NanoRowGeometry) -> TensorParallelResult<NanoSplit> {
    let all = NanoSplit::Rows { of: shape.rows };
    Ok(match layer_of(name)? {
        Some((sparse, matrix)) => layer_split(matrix, sparse, shape),
        None if name == "output.weight" => all,
        None if name == "token_embd.weight" => NanoSplit::Every,
        None => NanoSplit::Load,
    })
}

/// Whether the layer of the tensor `name` is a sparse one, and what the tensor is called in it. None outside the layers.
fn layer_of(name: &str) -> TensorParallelResult<Option<(bool, &str)>> {
    let Some(rest) = name.strip_prefix("blk.") else {
        return Ok(None);
    };
    let (layer, matrix) = rest
        .split_once('.')
        .and_then(|(layer, matrix)| Some((layer.parse::<usize>().ok()?, matrix)))
        .ok_or_else(|| refuse("invalid Nano layer name"))?;
    let (sparse, _) =
        nemochonk_branches(layer).ok_or_else(|| refuse("a layer past the Nano model"))?;
    Ok(Some((sparse, matrix)))
}

/// Whether every rank holds the tensor `name` whole for the rows of a prompt that are its own ([`super::pass`]), so that its share
/// of the group's sums is a part of that one copy: the projections of a sparse layer, those of the experts' latent rows, the shared
/// and dense pairs, the recurrence's gate and every mixer's output. The rule is QEngine's: a matrix is whole on a card where a row of
/// the card's own goes in and its answer stays there. The recurrence's other inputs are not of these ([`nano_head_inputs`]).
///
/// # Errors
/// A tensor of a layer that the model does not have.
pub fn nano_shared_whole(name: &str) -> TensorParallelResult<bool> {
    let Some((sparse, matrix)) = layer_of(name)? else {
        return Ok(false);
    };
    Ok(match matrix {
        "attn_q.weight" | "attn_k.weight" | "attn_v.weight" => sparse,
        "attn_gate.weight" => !sparse,
        "attn_output.weight"
        | "ffn_up.weight"
        | "ffn_down.weight"
        | "ffn_up_shexp.weight"
        | "ffn_down_shexp.weight"
        | "ffn_latent_down.weight"
        | "ffn_latent_up.weight" => true,
        _ => false,
    })
}

/// Whether the tensor `name` is one of the queries, keys and values of the recurrence. A rank has the rows of its own heads and no
/// others: it multiplies them by the codes of every rank's rows, and nobody else reads the products.
///
/// # Errors
/// A tensor of a layer that the model does not have.
pub fn nano_head_inputs(name: &str) -> TensorParallelResult<bool> {
    let inputs = ["attn_q.weight", "attn_k.weight", "attn_v.weight"];
    Ok(layer_of(name)?.is_some_and(|(sparse, matrix)| !sparse && inputs.contains(&matrix)))
}

/// How a group holds the tensor `name` of the model's prediction head, which is one more sparse and routed layer.
#[must_use]
pub fn nano_head_split(name: &str, shape: &NanoRowGeometry) -> NanoSplit {
    match name {
        // the head's cache lies whole on every rank, which attends with its own heads alone
        "attn_q.weight" => NanoSplit::Rows {
            of: 256 * QUERY_HEADS as u64,
        },
        _ => layer_split(name, true, shape),
    }
}

/// The planes of a tensor whose rows belong to the heads of the recurrence and are read for them alone: how many bands of all
/// heads follow each other, and a head's rows in one of them. The convolution has the lanes of q, k and v behind one another.
/// None for any other tensor of a layer, the strengths too, which every rank reads for all heads.
fn head_planes(matrix: &str, sparse: bool) -> Option<&'static [(u64, u64)]> {
    match matrix {
        _ if sparse => None,
        "attn_q.weight" => Some(&[(1, 128)]),
        "attn_k.weight" => Some(&[(3, 128)]),
        "attn_v.weight" => Some(&[(3, 64)]),
        "attn_gate.weight" => Some(&[(1, 64)]),
        "ssm_conv1d.weight" => Some(&[(1, 128), (3, 128), (3, 64)]),
        _ => None,
    }
}

/// [`head_planes`] of the tensor `name`, which may lie outside the layers.
///
/// # Errors
/// A tensor of a layer that the model does not have.
pub(super) fn nano_head_planes(name: &str) -> TensorParallelResult<Option<&'static [(u64, u64)]>> {
    Ok(layer_of(name)?.and_then(|(sparse, matrix)| head_planes(matrix, sparse)))
}

fn layer_split(matrix: &str, sparse: bool, shape: &NanoRowGeometry) -> NanoSplit {
    let all = NanoSplit::Rows { of: shape.rows };
    if let Some(&[(_, width)]) = head_planes(matrix, sparse) {
        return NanoSplit::Rows {
            of: PASS_HEADS as u64 * width,
        };
    }
    match matrix {
        "ffn_up_exps.weight" => NanoSplit::Rows { of: 4096 },
        "ffn_up.weight" | "ffn_up_shexp.weight" => all,
        "ffn_down_exps.weight" | "ffn_down.weight" | "ffn_down_shexp.weight" => NanoSplit::Columns,
        "attn_output.weight" => NanoSplit::Columns,
        // a rank attends to its own positions with every head
        "attn_q.weight"
        | "attn_k.weight"
        | "attn_v.weight"
        | "indexer.attn_k.weight"
        | "indexer.attn_q_b.weight"
        | "ffn_latent_down.weight"
        | "ffn_latent_up.weight"
        | "nextn.eh_proj.weight" => NanoSplit::Every,
        _ => NanoSplit::Load,
    }
}

/// The sum of a value's parts in the model's order: `(p0 + p1) + (p2 + p3)`. The same function adds the parts that a rank
/// holds, and behind the exchange the ranks' sums.
#[must_use]
pub fn sum_of_parts(parts: &[f32]) -> f32 {
    rank_tree_sum(parts)
}

/// The slice of a sparse layer's attention that a position belongs to. A rank of a group holds whole slices, and the cache of
/// nothing else: rank `r` of `ranks` has those that are `r` modulo `ranks`.
#[must_use]
pub const fn attention_slice(position: usize) -> usize {
    position / crate::partition::GRID_BLOCK_POSITIONS % SUM_PARTS
}

/// The positions that a block of a group's cache names. Every rank keeps [`crate::partition::GRID_BLOCK_POSITIONS`] of them.
#[must_use]
pub const fn block_positions(ranks: usize) -> usize {
    ranks * crate::partition::GRID_BLOCK_POSITIONS
}

/// The slices that a rank holds.
///
/// # Errors
/// As [`group_parts`], or a rank outside the group.
pub fn rank_slices(rank: usize, ranks: usize) -> TensorParallelResult<Vec<usize>> {
    let own = group_parts(ranks)?;
    if rank >= own.len() {
        return Err(refuse("a rank outside its Nano group"));
    }
    Ok((rank..SUM_PARTS).step_by(ranks).collect())
}

/// How many of the first `positions` positions lie in `slice`.
#[must_use]
pub const fn slice_positions(positions: usize, slice: usize) -> usize {
    const PIECE: usize = crate::partition::GRID_BLOCK_POSITIONS;
    let turn = SUM_PARTS * PIECE;
    let rest = (positions % turn).saturating_sub(slice * PIECE);
    positions / turn * PIECE + if rest < PIECE { rest } else { PIECE }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::{NanoRankLayout, selected_positions};

    const GROUPS: [usize; 3] = [1, 2, 4];

    /// Values of many magnitudes, so that a sum in another order has other bits.
    fn noise(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            unit * f32::from_bits(0x3f80_0000 + (((state >> 8) % 24) as u32) * 0x0080_0000)
        };
        (0..count).map(|_| next()).collect()
    }

    #[test]
    fn a_group_has_whole_equal_parts_for_every_rank() {
        assert_eq!(group_parts(1).unwrap(), std::slice::from_ref(&(0..4)));
        assert_eq!(group_parts(2).unwrap(), [0..2, 2..4]);
        assert_eq!(group_parts(4).unwrap(), [0..1, 1..2, 2..3, 3..4]);
        for ranks in [0, 3, 5, 8] {
            assert!(group_parts(ranks).is_err(), "{ranks}");
        }
    }

    #[test]
    fn parts_cover_every_column_once_and_store_whole_steps_of_one_width() {
        for columns in [1536, 4096, 12_288] {
            let parts = part_columns(columns).unwrap();
            assert_eq!(parts.len(), SUM_PARTS);
            let mut next = 0;
            for part in &parts {
                assert_eq!(part.own.start, next);
                next = part.own.end;
                assert!(part.stored.start <= part.own.start && part.own.end <= part.stored.end);
                assert!(part.stored.start.is_multiple_of(256) && part.stored.end <= columns);
                assert_eq!(part.stored.len(), parts[0].stored.len());
            }
            assert_eq!(next, columns);
        }
        // six heads of 64 values end inside a step, which two ranks then store
        assert_eq!(part_columns(1536).unwrap()[1].stored, 256..768);
        assert!(part_columns(1500).is_err());
    }

    /// A matrix whose input and answer are a rank's own rows' lies whole on it, the recurrence's inputs lie there for its heads alone,
    /// and no matrix is of both kinds.
    #[test]
    fn a_rank_holds_whole_what_its_own_rows_go_through() {
        let heads = ["attn_q", "attn_k", "attn_v"];
        let whole = [
            "attn_output",
            "ffn_up",
            "ffn_down",
            "ffn_up_shexp",
            "ffn_down_shexp",
            "ffn_latent_down",
            "ffn_latent_up",
        ];
        let neither = ["ffn_up_exps", "ffn_down_exps", "ssm_beta", "ffn_gate_inp"];
        for (layer, sparse) in [(0, false), (3, true)] {
            assert_eq!(nemochonk_branches(layer).unwrap().0, sparse);
            let of = |name: &str| {
                let name = format!("blk.{layer}.{name}.weight");
                let kinds = [nano_shared_whole(&name), nano_head_inputs(&name)];
                kinds.map(Result::unwrap)
            };
            assert!(whole.iter().all(|name| of(name) == [true, false]));
            assert!(heads.iter().all(|name| of(name) == [sparse, !sparse]));
            assert_eq!(of("attn_gate"), [!sparse, false]);
            assert!(neither.iter().all(|name| of(name) == [false, false]));
        }
        assert!(!nano_shared_whole("output.weight").unwrap());
        assert!(!nano_head_inputs("output.weight").unwrap());
    }

    #[test]
    fn the_tensors_of_a_layer_are_divided_by_what_they_are() {
        let rows = |rows| NanoRowGeometry {
            ggml_type: 0,
            columns: 256,
            rows,
            stride: 1024,
        };
        for (name, count, split) in [
            ("token_embd.weight", 262_144, NanoSplit::Every),
            ("output.weight", 262_144, NanoSplit::Rows { of: 262_144 }),
            ("blk.0.attn_q.weight", 3072, NanoSplit::Rows { of: 3072 }),
            ("blk.0.attn_k.weight", 9216, NanoSplit::Rows { of: 3072 }),
            ("blk.0.attn_v.weight", 4608, NanoSplit::Rows { of: 1536 }),
            ("blk.0.attn_gate.weight", 1536, NanoSplit::Rows { of: 1536 }),
            ("blk.0.attn_output.weight", 3072, NanoSplit::Columns),
            (
                "blk.0.ffn_up.weight",
                12_288,
                NanoSplit::Rows { of: 12_288 },
            ),
            ("blk.0.ffn_down.weight", 3072, NanoSplit::Columns),
            ("blk.3.attn_q.weight", 4096, NanoSplit::Every),
            ("blk.3.attn_k.weight", 256, NanoSplit::Every),
            ("blk.3.attn_output.weight", 3072, NanoSplit::Columns),
            ("blk.3.indexer.attn_q_b.weight", 512, NanoSplit::Every),
            ("blk.3.ffn_latent_up.weight", 3072, NanoSplit::Every),
            ("blk.3.ffn_gate_inp.weight", 512, NanoSplit::Load),
            ("blk.0.ssm_alpha.weight", 24, NanoSplit::Load),
            ("blk.0.ssm_conv1d.weight", 16_896, NanoSplit::Load),
            ("output_norm.weight", 1, NanoSplit::Load),
            (
                "blk.3.ffn_up_exps.weight",
                2_097_152,
                NanoSplit::Rows { of: 4096 },
            ),
            ("blk.3.ffn_down_exps.weight", 393_216, NanoSplit::Columns),
            (
                "blk.3.ffn_up_shexp.weight",
                4096,
                NanoSplit::Rows { of: 4096 },
            ),
            ("blk.3.ffn_norm.weight", 1, NanoSplit::Load),
        ] {
            assert_eq!(nano_split(name, &rows(count)).unwrap(), split, "{name}");
        }
        for name in ["blk.40.attn_q.weight", "blk.x.attn_q.weight", "blk.3"] {
            assert!(nano_split(name, &rows(1)).is_err(), "{name}");
        }
    }

    /// A pair of matrices in F32 over a group: every rank multiplies what the layout gave it.
    #[test]
    fn a_divided_pair_has_equal_bits_over_one_two_and_four_ranks() {
        const INPUT: usize = 256;
        const HIDDEN: usize = 1536;
        const OUTPUT: usize = 24;
        let bytes = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let (up, down) = (noise(3, INPUT * HIDDEN), noise(5, HIDDEN * OUTPUT));
        let input = noise(7, INPUT);
        let matrix = |columns: usize, rows: usize| NanoRowGeometry {
            ggml_type: 0,
            columns: columns as u64,
            rows: rows as u64,
            stride: 4 * columns as u64,
        };
        let mut answers = Vec::new();
        for ranks in GROUPS {
            let mut layout = NanoRankLayout::group_fixture(ranks);
            let all = NanoSplit::Rows { of: HIDDEN as u64 };
            layout.divide((0, 0), matrix(INPUT, HIDDEN), all).unwrap();
            let behind = 4 * (INPUT * HIDDEN) as u64;
            layout
                .divide((0, behind), matrix(HIDDEN, OUTPUT), NanoSplit::Columns)
                .unwrap();
            let mut cards: Vec<_> = layout
                .arena_bytes()
                .iter()
                .map(|&bytes| vec![0u8; bytes as usize])
                .collect();
            // chunks that end inside a row, a run and a tensor
            let whole = [bytes(&up), bytes(&down)].concat();
            for (index, chunk) in whole.chunks(10_007).enumerate() {
                let at = (index * 10_007) as u64;
                let put = |rank: usize, at: u64, part: &[u8]| {
                    cards[rank][at as usize..][..part.len()].copy_from_slice(part);
                    Ok(())
                };
                layout.write_verified(0, at, chunk, put).unwrap();
            }
            let sums = (0..ranks).map(|rank| {
                let read = |at: u64, row: u64, shape: &NanoRowGeometry| {
                    let from = (at + row * shape.stride) as usize;
                    let row = &cards[rank][from..][..shape.stride as usize];
                    let words = row.as_chunks::<4>().0;
                    words
                        .iter()
                        .map(|w| f32::from_le_bytes(*w))
                        .collect::<Vec<_>>()
                };
                let dot = |row: Vec<f32>, input: &[f32]| {
                    let pairs = row.iter().zip(input);
                    pairs.fold(0f32, |sum, (a, b)| a.mul_add(*b, sum))
                };
                let own = layout.share(rank, 0, 0).unwrap();
                let hidden: Vec<_> = (0..own.shape.rows)
                    .map(|row| dot(read(own.at, row, &own.shape), &input).max(0.))
                    .collect();
                let first = rank * HIDDEN / ranks;
                assert_eq!(hidden.len(), HIDDEN / ranks);
                let own = layout.share(rank, 0, behind).unwrap();
                assert_eq!(own.blocks, SUM_PARTS / ranks);
                let columns = part_columns(HIDDEN).unwrap();
                let parts = group_parts(ranks).unwrap()[rank].clone();
                let products: Vec<Vec<f32>> = parts
                    .enumerate()
                    .map(|(block, part)| {
                        let PartColumns { own: mine, stored } = &columns[part];
                        let row: Vec<_> = stored
                            .clone()
                            .map(|c| {
                                if mine.contains(&c) {
                                    hidden[c - first]
                                } else {
                                    0.
                                }
                            })
                            .collect();
                        let at = own.at + block as u64 * own.shape.bytes();
                        (0..own.shape.rows)
                            .map(|r| dot(read(at, r, &own.shape), &row))
                            .collect()
                    })
                    .collect();
                (0..OUTPUT)
                    .map(|r| sum_of_parts(&products.iter().map(|p| p[r]).collect::<Vec<_>>()))
                    .collect::<Vec<_>>()
            });
            let sums: Vec<_> = sums.collect();
            let row: Vec<_> = (0..OUTPUT)
                .map(|r| sum_of_parts(&sums.iter().map(|s| s[r]).collect::<Vec<_>>()).to_bits())
                .collect();
            answers.push(row);
        }
        assert_eq!(answers[0], answers[1]);
        assert_eq!(answers[0], answers[2]);
    }

    /// Every position has one slice, one rank and one place on it, and a slice counts what lies in front of any position.
    #[test]
    fn the_cache_grid_gives_a_rank_whole_slices() {
        use crate::partition::{GRID_BLOCK_POSITIONS, block_slice};
        for ranks in GROUPS {
            let mut taken = vec![std::collections::BTreeSet::new(); ranks];
            for position in 0..512 {
                let piece = position / GRID_BLOCK_POSITIONS;
                let rank = block_slice(piece, ranks);
                let own = rank_slices(rank, ranks).unwrap();
                assert!(own.contains(&attention_slice(position)));
                let place = (
                    position / block_positions(ranks),
                    position % GRID_BLOCK_POSITIONS,
                );
                assert!(taken[rank].insert(place));
            }
            assert!(taken.iter().all(|own| own.len() == 512 / ranks));
            let mut every: Vec<_> = (0..ranks)
                .flat_map(|rank| rank_slices(rank, ranks).unwrap())
                .collect();
            every.sort_unstable();
            assert_eq!(every, [0, 1, 2, 3]);
        }
        for positions in 0..300 {
            let own = [0, 1, 2, 3].map(|slice| slice_positions(positions, slice));
            let want = [0, 1, 2, 3].map(|slice| {
                (0..positions)
                    .filter(|&at| attention_slice(at) == slice)
                    .count()
            });
            assert_eq!(own, want, "{positions}");
        }
        assert!(rank_slices(2, 2).is_err() && rank_slices(0, 3).is_err());
    }

    /// The choice of positions is the same set whoever scored them.
    #[test]
    fn a_choice_does_not_know_who_scored() {
        let scores = noise(17, 9000);
        let chosen = GROUPS.map(|ranks| {
            let mut own = vec![Vec::new(); ranks];
            for (position, &score) in scores.iter().enumerate() {
                own[position / 16 % ranks].push(score);
            }
            let views: Vec<_> = own.iter().map(Vec::as_slice).collect();
            selected_positions(&views, 8999).unwrap()
        });
        assert!(chosen[0] == chosen[1] && chosen[0] == chosen[2]);
    }
}
