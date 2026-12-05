// =============================================================================
// File: half_storage_cut.rs
// Description: `produced_from_conv`, device-free: the values a half storage from a Conv may store as
//              binary16 (the ADR-0050 amendment of 2026-12-04, half storage from a Conv), counted by
//              the program's Convs in order.
// Example: cargo test -p tenta-schedule --test half_storage_cut
// =============================================================================

use std::collections::{BTreeMap, BTreeSet};
use tenta_schedule::graph::{GraphNode, GraphOp, GraphProgram, produced_from_conv};

fn conv() -> GraphOp {
    GraphOp::Conv {
        group: 1,
        kernel: [1, 1],
        pads: [0; 4],
        strides: [1, 1],
        dilations: [1, 1],
    }
}

/// A program of `ops` in order, node `k` reading value `k` and writing value `k + 1`.
fn program_of(ops: Vec<GraphOp>) -> GraphProgram {
    let nodes: Vec<GraphNode> = ops
        .into_iter()
        .enumerate()
        .map(|(at, op)| GraphNode {
            op,
            dtype: 66,
            operands: vec![at as u32],
            result: at as u32 + 1,
        })
        .collect();
    let values = nodes.len() + 1;
    GraphProgram {
        input_count: 1,
        weight_count: 0,
        dtypes: vec![66; values],
        dims: vec![Vec::new(); values],
        expressions: Vec::new(),
        nodes,
        outputs: vec![values as u32 - 1],
        input_symbols: vec![Vec::new()],
        symbol_bounds: BTreeMap::new(),
        work_per_request: 0,
    }
}

/// **The cut is the program's own Conv count**: in a list of an Add, a Conv, a Relu, a
/// ConvTranspose, a Conv and a Sigmoid, a cut at the second Conv takes that Conv's result and every
/// later one (the ConvTranspose is no Conv); the first Conv takes everything from it; zero is the
/// whole graph; a third Conv the program does not have takes nothing.
///
/// **Mutation.** Count a ConvTranspose as a Conv: the second Conv's cut starts at the
/// ConvTranspose. Count from zero: the first cut starts at the second Conv. Answer the whole graph
/// past the last Conv: the third cut is not empty.
#[test]
fn the_cut_is_the_programs_own_conv_count() {
    let program = program_of(vec![
        GraphOp::Add,
        conv(),
        GraphOp::Relu,
        GraphOp::ConvTranspose { kernel: [2, 2] },
        conv(),
        GraphOp::Sigmoid,
    ]);
    assert_eq!(
        produced_from_conv(&program, 0),
        BTreeSet::from([1, 2, 3, 4, 5, 6])
    );
    assert_eq!(
        produced_from_conv(&program, 1),
        BTreeSet::from([2, 3, 4, 5, 6])
    );
    assert_eq!(produced_from_conv(&program, 2), BTreeSet::from([5, 6]));
    assert!(produced_from_conv(&program, 3).is_empty());
}
