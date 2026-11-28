// =============================================================================
// File: route.rs
// Description: The router of Flash-Next's routed feed-forward on the host (ADR-0066 §1, ADR-0068 §2): the top ten of 512 logits by value with ties to the lower expert, the renormalised softmax weights, the sigmoid shared gate, and each rank's expert table, row list, routes and weights for the W4A8 programs, experts owned by rank `e mod N`.
// Example: let routed = route_rows(&logits, rows, &RouterShape { .. }); let tables = routed.rank(0, 2, ..);
// =============================================================================

//! **The router runs where its logits land** (TF-P02-138 F3b): the card writes each row's 512
//! router logits and the shared gate's logit into host pages, the host chooses and weighs exactly
//! as ADR-0066 §1 defines it (selection on the raw logits, `m` the largest chosen logit,
//! `e_i = exp(f32(l_i − m))`, `p_i = e_i / Σ_chosen e` in ascending expert order), and writes each
//! rank's tables for the next segment. A row's choice and weights are its own; the tables only
//! group the rows by expert, which moves no bit (the products are a row's own, the combine adds a
//! row's experts in ascending order).

use super::ExpertPass;
use crate::kernels::w4a8::{ROWS_PER_PASS, TILE_PAIRS};

/// The router's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouterShape {
    pub experts: usize,
    pub top_k: usize,
}

/// **One row's choice**: the chosen experts in ascending index and their weights, and the shared
/// gate.
#[derive(Clone, Debug, PartialEq)]
pub struct RowRoute {
    pub experts: Vec<u32>,
    pub weights: Vec<f32>,
    pub shared_gate: f32,
}

/// `a` ranks above `b`: a number above every NaN, a larger value first, the lower index on ties.
fn ranks_above(a: (usize, f32), b: (usize, f32)) -> bool {
    match (a.1.is_nan(), b.1.is_nan()) {
        (false, true) => true,
        (true, false) => false,
        (true, true) => a.0 < b.0,
        (false, false) => a.1 > b.1 || (a.1 == b.1 && a.0 < b.0),
    }
}

/// **The route of one row** from its `experts` logits and the shared gate's logit.
#[must_use]
pub fn route_row(logits: &[f32], shared_logit: f32, shape: RouterShape) -> RowRoute {
    let mut chosen: Vec<(usize, f32)> = Vec::with_capacity(shape.top_k + 1);
    for (index, value) in logits.iter().copied().enumerate().take(shape.experts) {
        let candidate = (index, value);
        let at = chosen
            .iter()
            .position(|held| ranks_above(candidate, *held))
            .unwrap_or(chosen.len());
        if at < shape.top_k {
            chosen.insert(at, candidate);
            chosen.truncate(shape.top_k);
        }
    }
    let top = chosen
        .iter()
        .map(|(_, value)| *value)
        .fold(f32::NEG_INFINITY, |held, value| {
            if value.is_nan() || held.is_nan() {
                f32::NAN
            } else {
                held.max(value)
            }
        });
    chosen.sort_by_key(|(index, _)| *index);
    let exponentials: Vec<f32> = chosen
        .iter()
        .map(|(_, value)| f64::from(*value - top).exp() as f32)
        .collect();
    let total = exponentials.iter().fold(0.0_f32, |sum, value| sum + value);
    RowRoute {
        experts: chosen.iter().map(|(index, _)| *index as u32).collect(),
        weights: exponentials.iter().map(|value| value / total).collect(),
        shared_gate: (1.0 / (1.0 + (-f64::from(shared_logit)).exp())) as f32,
    }
}

/// **One class of a rank's slots**: the slots whose rows the same programs take
/// ([`ExpertPass::for_rows`] of each slot's own rows), with their own expert table (an entry a
/// slot: the unit's address, its first pair and its row count) and the most rows one of them holds.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotClass {
    pub pass: ExpertPass,
    pub table: Vec<u8>,
    pub slots: usize,
    pub most_rows: usize,
}

/// **One rank's share of a pass's routes**, in the W4A8 programs' layouts: its slots in classes by
/// their own rows (four-tile, one-tile, then vector slots, each class its own table and its own
/// dispatches, so a slot of ten rows is never padded to the four-tile programs' 64 because the
/// shared expert holds every row), the row list (the row of each pair, sixteen entries of slack),
/// the routes (sixteen words a row: the count and its pairs in ascending expert order) and the
/// weights (sixteen words a row: the shared gate, then each pair's weight). The W4A8 programs give
/// a pair the same bits whichever of them computes it, so the classes move no bit.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RankTables {
    /// The non-empty classes, four-tile first, then one-tile, then vector.
    pub classes: Vec<SlotClass>,
    pub row_list: Vec<u32>,
    pub routes: Vec<u32>,
    pub weights: Vec<f32>,
    /// Slots in the tables (the shared expert's included).
    pub slots: usize,
    /// The most rows any slot holds.
    pub most_rows: usize,
    /// The first pair of the shared expert's slot, when this rank runs it.
    pub shared_first: Option<usize>,
    /// The pairs the products cover: every slot's placed pairs, whole operand tiles under the
    /// matrix programs.
    pub pairs: usize,
    /// The pairs of the matrix classes in whole operand tiles, the operand layout's (zero where every
    /// slot is a vector one): each matrix class starts on a tile, its slots at multiples of their
    /// programs' pass width, and the vector slots follow the layout; the pairs between slots name
    /// row zero and are not written.
    pub layout_pairs: usize,
}

/// **Rank `rank` of `ranks`' tables**: its experts (`e mod ranks == rank`) of every row, grouped
/// by expert in ascending order with their rows ascending, and the shared expert's slot over every
/// row when `shared_unit` is given (rank zero), the slots in classes by their own rows.
/// `unit_of(e)` is the address of expert `e`'s unit.
#[must_use]
pub fn rank_tables(
    routes: &[RowRoute],
    rank: usize,
    ranks: usize,
    unit_of: impl Fn(u32) -> u64,
    shared_unit: Option<u64>,
    slot_bytes: usize,
    combine_slots: usize,
) -> RankTables {
    let mut by_expert: std::collections::BTreeMap<u32, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (row, route) in routes.iter().enumerate() {
        for expert in &route.experts {
            if *expert as usize % ranks == rank {
                by_expert.entry(*expert).or_default().push(row);
            }
        }
    }
    let all_rows: Vec<usize> = (0..routes.len()).collect();
    // every slot in placing order: the experts ascending, then the shared expert
    let mut slots: Vec<(Option<u32>, u64, &[usize])> = by_expert
        .iter()
        .map(|(expert, rows)| (Some(*expert), unit_of(*expert), rows.as_slice()))
        .collect();
    if let Some(unit) = shared_unit {
        slots.push((None, unit, all_rows.as_slice()));
    }
    let mut tables = RankTables {
        most_rows: slots.iter().map(|slot| slot.2.len()).max().unwrap_or(0),
        slots: slots.len(),
        ..RankTables::default()
    };
    // the pair of (row, expert), to name in the row's routes
    let mut pair_of: std::collections::HashMap<(usize, u32), usize> =
        std::collections::HashMap::new();
    for pass in [
        ExpertPass::FourTile,
        ExpertPass::OneTile,
        ExpertPass::Vector,
    ] {
        let mut class = SlotClass {
            pass,
            table: Vec::new(),
            slots: 0,
            most_rows: 0,
        };
        for (expert, unit, rows) in &slots {
            if ExpertPass::for_rows(rows.len()) != pass {
                continue;
            }
            if class.slots == 0 {
                // a class starts on a whole operand tile
                let start = tables.row_list.len().next_multiple_of(TILE_PAIRS);
                tables.row_list.resize(start, 0);
            }
            let first = tables.row_list.len().next_multiple_of(pass.slot_align());
            tables.row_list.resize(first, 0);
            for row in *rows {
                if let Some(expert) = expert {
                    pair_of.insert((*row, *expert), tables.row_list.len());
                }
                tables.row_list.push(*row as u32);
            }
            if expert.is_none() {
                tables.shared_first = Some(first);
            }
            push_slot(&mut class.table, *unit, first, rows.len(), slot_bytes);
            class.slots += 1;
            class.most_rows = class.most_rows.max(rows.len());
        }
        if pass != ExpertPass::Vector {
            tables.layout_pairs = tables.row_list.len().next_multiple_of(TILE_PAIRS);
        }
        if class.slots > 0 {
            tables.classes.push(class);
        }
    }
    tables.pairs = tables.layout_pairs.max(tables.row_list.len());
    // the products read whole passes of sixteen pairs past the covered ones
    tables.row_list.resize(tables.pairs + ROWS_PER_PASS, 0);
    for (row, route) in routes.iter().enumerate() {
        let mut words = vec![0_u32; combine_slots + 1];
        let mut weights = vec![0.0_f32; combine_slots + 1];
        weights[0] = route.shared_gate;
        let mut count = 0;
        for (expert, weight) in route.experts.iter().zip(&route.weights) {
            if *expert as usize % ranks == rank {
                words[1 + count] = pair_of[&(row, *expert)] as u32;
                weights[1 + count] = *weight;
                count += 1;
            }
        }
        words[0] = count as u32;
        tables.routes.extend(words);
        tables.weights.extend(weights);
    }
    tables
}

fn push_slot(table: &mut Vec<u8>, unit: u64, first: usize, count: usize, slot_bytes: usize) {
    let mut entry = vec![0_u8; slot_bytes];
    entry[..8].copy_from_slice(&unit.to_le_bytes());
    entry[8..12].copy_from_slice(&(first as u32).to_le_bytes());
    entry[12..16].copy_from_slice(&(count as u32).to_le_bytes());
    table.extend(entry);
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: RouterShape = RouterShape {
        experts: 8,
        top_k: 3,
    };

    #[test]
    fn the_largest_logits_are_chosen_ties_to_the_lower_expert() {
        let route = route_row(&[0.5, 2.0, 2.0, -1.0, f32::NAN, 2.0, 0.1, 1.9], 0.0, SHAPE);
        assert_eq!(route.experts, [1, 2, 5]);
        let third = 1.0_f32 / 3.0;
        assert!(
            route
                .weights
                .iter()
                .all(|weight| (*weight - third).abs() < 1e-7)
        );
        assert_eq!(route.shared_gate, 0.5);
        let route = route_row(
            &[f32::NAN, f32::NAN, 1.0, f32::NAN, 0.0, 0.0, 0.0, 0.0],
            0.0,
            RouterShape {
                experts: 8,
                top_k: 6,
            },
        );
        assert_eq!(route.experts, [0, 2, 4, 5, 6, 7]);
    }

    #[test]
    fn each_rank_takes_its_own_experts_in_ascending_order() {
        let routes = vec![
            RowRoute {
                experts: vec![1, 2, 5],
                weights: vec![0.5, 0.25, 0.25],
                shared_gate: 0.75,
            },
            RowRoute {
                experts: vec![2, 3, 4],
                weights: vec![0.2, 0.3, 0.5],
                shared_gate: 0.5,
            },
        ];
        let zero = rank_tables(
            &routes,
            0,
            2,
            |expert| 1000 + u64::from(expert),
            Some(7),
            16,
            15,
        );
        assert_eq!(zero.slots, 3);
        assert_eq!(zero.pairs, 5);
        assert_eq!(&zero.row_list[..5], [0, 1, 1, 0, 1]);
        assert_eq!(zero.shared_first, Some(3));
        assert_eq!(&zero.routes[..3], [1, 0, 0]);
        assert_eq!(&zero.routes[16..19], [2, 1, 2]);
        assert_eq!(zero.weights[0], 0.75);
        assert_eq!(&zero.weights[17..19], [0.2, 0.5]);
        let one = rank_tables(&routes, 1, 2, u64::from, None, 16, 15);
        assert_eq!(one.slots, 3);
        assert_eq!(&one.row_list[..3], [0, 1, 0]);
        assert_eq!(&one.routes[..3], [2, 0, 2]);
        assert_eq!(&one.routes[16..18], [1, 1]);
        assert_eq!(one.shared_first, None);
        assert_eq!(zero.classes.len(), 1);
        assert_eq!(zero.classes[0].pass, ExpertPass::Vector);
        assert_eq!(zero.layout_pairs, 0);
        assert_eq!(zero.row_list.len(), zero.pairs + ROWS_PER_PASS);
    }

    #[test]
    fn the_matrix_programs_slots_start_on_their_tiles() {
        // twenty rows, each to experts 0 and 2 (rank zero's) and 1: the shared slot holds twenty
        let routes: Vec<RowRoute> = (0..20)
            .map(|_| RowRoute {
                experts: vec![0, 1, 2],
                weights: vec![0.5, 0.25, 0.25],
                shared_gate: 0.5,
            })
            .collect();
        let zero = rank_tables(&routes, 0, 2, u64::from, Some(9), 16, 15);
        assert_eq!(zero.classes.len(), 1);
        assert_eq!(zero.classes[0].pass, ExpertPass::FourTile);
        let firsts: Vec<u32> = zero.classes[0]
            .table
            .chunks(16)
            .map(|entry| u32::from_le_bytes(entry[8..12].try_into().expect("first")))
            .collect();
        assert_eq!(firsts, [0, 64, 128]);
        assert_eq!(zero.shared_first, Some(128));
        assert_eq!(zero.pairs, 192);
        assert_eq!(&zero.row_list[60..68], [0, 0, 0, 0, 0, 1, 2, 3]);
        // row 5's routes name its pairs in the placed slots: expert 0's, then expert 2's
        assert_eq!(&zero.routes[5 * 16..5 * 16 + 3], [2, 5, 69]);
        // four rows to one expert of rank one: the one-tile programs, pairs in a whole tile
        let one = rank_tables(&routes[..4], 1, 2, u64::from, None, 16, 15);
        assert_eq!(one.classes[0].pass, ExpertPass::OneTile);
        assert_eq!((one.slots, one.pairs, one.layout_pairs), (1, 64, 64));
    }

    /// **Slots of each size take their own programs**: the shared expert and an expert of forty rows
    /// the four-tile ones, an expert of five rows the one-tile ones on the next tile, an expert of
    /// two rows the vector ones after the layout; every route names its pairs where they were placed.
    #[test]
    fn slots_take_the_programs_of_their_own_rows() {
        let routes: Vec<RowRoute> = (0..40)
            .map(|row| RowRoute {
                experts: if row < 2 {
                    vec![0, 2, 4]
                } else if row < 5 {
                    vec![0, 2, 1]
                } else {
                    vec![0, 1, 3]
                },
                weights: vec![0.5, 0.25, 0.25],
                shared_gate: 0.5,
            })
            .collect();
        let zero = rank_tables(&routes, 0, 2, |e| 100 + u64::from(e), Some(9), 16, 15);
        let passes: Vec<ExpertPass> = zero.classes.iter().map(|class| class.pass).collect();
        assert_eq!(
            passes,
            [
                ExpertPass::FourTile,
                ExpertPass::OneTile,
                ExpertPass::Vector
            ]
        );
        let entries = |class: &SlotClass| -> Vec<(u64, u32, u32)> {
            class
                .table
                .chunks(16)
                .map(|entry| {
                    (
                        u64::from_le_bytes(entry[..8].try_into().expect("unit")),
                        u32::from_le_bytes(entry[8..12].try_into().expect("first")),
                        u32::from_le_bytes(entry[12..16].try_into().expect("count")),
                    )
                })
                .collect()
        };
        // expert 0 (forty rows) at 0, the shared expert at 64; expert 2 (five rows) on the next
        // tile; expert 4 (two rows) after the layout's three tiles
        assert_eq!(entries(&zero.classes[0]), [(100, 0, 40), (9, 64, 40)]);
        assert_eq!(entries(&zero.classes[1]), [(102, 128, 5)]);
        assert_eq!(entries(&zero.classes[2]), [(104, 192, 2)]);
        assert_eq!((zero.layout_pairs, zero.pairs), (192, 194));
        assert_eq!(zero.shared_first, Some(64));
        assert_eq!((zero.classes[0].most_rows, zero.most_rows), (40, 40));
        // row 1: experts 0, 2 and 4, in ascending order, at their pairs
        assert_eq!(&zero.routes[16..20], [3, 1, 129, 193]);
        assert_eq!(zero.row_list[129], 1);
        assert_eq!(zero.row_list[193], 1);
        assert_eq!(zero.row_list.len(), zero.pairs + ROWS_PER_PASS);
    }
}
