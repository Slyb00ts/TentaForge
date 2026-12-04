// =============================================================================
// File: grouped_steps.rs
// Description: `group_steps`, device-free: which dispatches of a backend's list run as one (an
//              elementwise chain, a head with its epilogue), by the planner's one rule, and that the
//              grouped list over its plan computes every value the list computes (the ADR-0045
//              amendments of 2026-11-30, grouped steps, and of 2026-12-04, gathers read through).
// Example: cargo test -p tenta-schedule --test grouped_steps
// =============================================================================

use std::collections::BTreeMap;
use tenta_schedule::graph::{
    ArenaPlan, Dim, GraphProgram, GroupMember, GroupRole, GroupSource, GroupStep, PlacedCopy,
    PlacedStep, StepGrouping, ValueLocation, group_steps, plan_stated_steps,
};

/// A program of `f32` values with these dimensions: value 0 an input port, the last value the one
/// output port, the others arena values.
fn program_of(dims: &[&[u64]]) -> (GraphProgram, ArenaPlan) {
    let program = GraphProgram {
        input_count: 1,
        weight_count: 0,
        // 66 is the `f32` tensor dtype code
        dtypes: vec![66; dims.len()],
        dims: dims
            .iter()
            .map(|dims| dims.iter().map(|dim| Dim::Static(*dim)).collect())
            .collect(),
        expressions: Vec::new(),
        nodes: Vec::new(),
        outputs: vec![(dims.len() - 1) as u32],
        input_symbols: vec![vec![0; dims[0].len()]],
        symbol_bounds: BTreeMap::new(),
        work_per_request: 0,
    };
    let mut at = 0_u64;
    let locations = (0..dims.len())
        .map(|value| {
            if value == 0 {
                ValueLocation::Input(0)
            } else if value + 1 == dims.len() {
                ValueLocation::Output(0)
            } else {
                let place = ValueLocation::Arena(at);
                at += (dims[value].iter().product::<u64>() * 4).next_multiple_of(64);
                place
            }
        })
        .collect();
    let before = ArenaPlan {
        arena_bytes_per_seat: at,
        steps: 0,
        locations,
        copies: Vec::new(),
    };
    (program, before)
}

/// A dispatch that reads `reads` in this order and computes `result`, stored in the plan.
fn step(role: GroupRole, reads: &[u32], result: u32) -> GroupStep {
    GroupStep {
        step: PlacedStep {
            reads: reads.to_vec(),
            write: Some(result),
            copy: PlacedCopy::None,
            stored_width: None,
        },
        result: Some(result),
        role,
    }
}

/// The same, its result staged to the output port (outside the plan).
fn to_port(role: GroupRole, reads: &[u32], result: u32) -> GroupStep {
    GroupStep {
        step: PlacedStep {
            reads: reads.to_vec(),
            write: None,
            copy: PlacedCopy::None,
            stored_width: None,
        },
        result: Some(result),
        role,
    }
}

/// The plan of the list one dispatch a step: the tight plan a backend holds before it groups.
fn tight(program: &GraphProgram, loose: &ArenaPlan, steps: &[GroupStep]) -> ArenaPlan {
    let stated: Vec<PlacedStep> = steps.iter().map(|step| step.step.clone()).collect();
    plan_stated_steps(program, loose, &BTreeMap::new(), &stated)
        .unwrap()
        .unwrap()
}

fn members(grouping: &StepGrouping) -> Vec<Vec<usize>> {
    grouping
        .groups
        .iter()
        .map(|group| group.iter().map(|member| member.step).collect())
        .collect()
}

use GroupRole::{Elementwise, Gather, Head, Other};
use GroupSource::{Gathered, Member, Value};

const ROW: &[u64] = &[1, 16];

/// **A member's result may drop the stream's axes of one**: a head of one row (`[1, 16, 1, 8]`, a
/// speech model's pointwise Conv) read through the Squeeze of that row by two elementwise steps whose
/// results are `[1, 16, 8]` is one group of three; a step whose result holds the same count in
/// another order (`[1, 8, 16]`) ends the group before it. `same_elements` leaves out the axes of one
/// and nothing else.
///
/// **Mutation.** Compare the dimensions as written: the first group stops at the head. Leave out
/// every axis but the extents' product: the transposed step joins.
#[test]
fn a_member_may_drop_the_streams_axes_of_one() {
    let (program, loose) = program_of(&[
        &[1, 16, 1, 8],
        &[1, 16, 1, 8],
        &[1, 16, 8],
        &[1, 16, 8],
        &[1, 8, 16],
        &[1, 8, 16],
    ]);
    let steps = [
        step(Head, &[0], 1),
        step(Elementwise, &[1], 2),
        step(Elementwise, &[1, 2], 3),
        step(Elementwise, &[3], 4),
        to_port(Other, &[4], 5),
    ];
    let before = tight(&program, &loose, &steps);
    let grouping = group_steps(&program, &before, &BTreeMap::new(), &steps, 8, |_| true).unwrap();
    assert_eq!(members(&grouping), [[0, 1, 2]]);
    assert_eq!(grouping.groups[0][2].operands, [Member(0), Member(1)]);
    let s = |n| Dim::Static(n);
    assert!(tenta_schedule::graph::same_elements(
        &[s(1), s(16), s(1), s(8)],
        &[s(16), s(8)]
    ));
    assert!(!tenta_schedule::graph::same_elements(
        &[s(1), s(16), s(8)],
        &[s(1), s(8), s(16)]
    ));
    assert!(!tenta_schedule::graph::same_elements(
        &[s(2), s(8)],
        &[s(16)]
    ));
}

/// **A head takes the activation after it, and members need not be neighbours**: two convolutions,
/// then their two Sigmoids, then their two products (the order a detector's parallel branches come
/// in) are two groups of three, each product's operands named by position; the results the groups
/// no longer store have no place, and the plan is no larger.
///
/// **Mutation.** Take the next dispatch of the list instead of the stream's reader: the first group
/// stops at one member and nothing is grouped.
#[test]
fn a_head_takes_its_activation_across_other_dispatches() {
    let (program, loose) = program_of(&[ROW; 9]);
    let steps = [
        step(Head, &[0], 1),
        step(Head, &[0], 2),
        step(Elementwise, &[1], 3),
        step(Elementwise, &[2], 4),
        step(Elementwise, &[1, 3], 5),
        step(Elementwise, &[4, 2], 6),
        step(Other, &[5, 6], 7),
        to_port(Other, &[7], 8),
    ];
    let before = tight(&program, &loose, &steps);
    let grouping = group_steps(&program, &before, &BTreeMap::new(), &steps, 8, |_| true).unwrap();
    assert_eq!(members(&grouping), [[0, 2, 4], [1, 3, 5]]);
    assert_eq!(
        grouping.groups[0][2].operands,
        [Member(0), Member(1)],
        "the product names the convolution's result first"
    );
    assert_eq!(grouping.groups[1][2].operands, [Member(1), Member(0)]);
    assert_eq!(grouping.groups[0][0].operands, [Value(0)]);
    for absorbed in [1, 2, 3, 4] {
        assert_eq!(grouping.arena.locations[absorbed], ValueLocation::Absorbed);
    }
    assert!(grouping.arena.arena_bytes_per_seat <= before.arena_bytes_per_seat);
    check(&program, &steps, &grouping);
}

/// **The longest prefix that is whole and that the backend takes**: a convolution, its Sigmoid, the
/// product and an Add of the product with the convolution's result again. All four are one group
/// where the backend takes four. Where it takes three at most, the convolution's result is still
/// read by the Add, so no prefix from the convolution is whole: the convolution stays alone and the
/// three elementwise dispatches are a chain that reads the convolution's result from memory.
///
/// **Mutation.** Take a prefix whose results something outside it reads (drop the readers' rule):
/// the convolution takes its Sigmoid and product, the plan refuses a list whose Add reads a value
/// nothing stores, and nothing is grouped where the chain of three is expected.
#[test]
fn a_prefix_is_whole_or_not_taken() {
    let (program, loose) = program_of(&[ROW; 7]);
    let steps = [
        step(Head, &[0], 1),
        step(Elementwise, &[1], 2),
        step(Elementwise, &[1, 2], 3),
        step(Elementwise, &[3, 1], 4),
        step(Other, &[4], 5),
        to_port(Other, &[5], 6),
    ];
    let before = tight(&program, &loose, &steps);
    let all = group_steps(&program, &before, &BTreeMap::new(), &steps, 8, |_| true).unwrap();
    assert_eq!(members(&all), [[0, 1, 2, 3]]);
    assert_eq!(all.groups[0][3].operands, [Member(2), Member(0)]);
    check(&program, &steps, &all);

    let three = group_steps(&program, &before, &BTreeMap::new(), &steps, 8, |group| {
        group.len() <= 3
    })
    .unwrap();
    assert_eq!(members(&three), [[1, 2, 3]]);
    assert_eq!(three.groups[0][0].operands, [Value(1)]);
    assert_eq!(three.groups[0][1].operands, [Value(1), Member(0)]);
    assert_eq!(three.groups[0][2].operands, [Member(1), Value(1)]);
    check(&program, &steps, &three);

    // `most` bounds the growth as the backend's refusal does
    let most = group_steps(&program, &before, &BTreeMap::new(), &steps, 3, |_| true).unwrap();
    assert_eq!(members(&most), [[1, 2, 3]]);
}

/// **What keeps a result stored**: an output port, a second writer, a reader through a view outside
/// the group, a result of other dimensions, a dispatch that is no elementwise operation. A view
/// inside the group is the member's result all the same. A member is not moved past a dispatch that
/// writes a value it reads.
///
/// **Mutation.** Let a member move past a writer of its operand: the last list's group takes the
/// third operation, which would read the second writing of value 5.
#[test]
fn a_result_something_else_needs_stays_stored() {
    // the middle result is the output port
    let (mut program, loose) = program_of(&[ROW; 5]);
    let steps = [
        step(Elementwise, &[0], 1),
        step(Elementwise, &[1], 2),
        step(Elementwise, &[2], 3),
        to_port(Other, &[3], 4),
    ];
    let before = tight(&program, &loose, &steps);
    program.outputs = vec![2];
    let grouping = group_steps(&program, &before, &BTreeMap::new(), &steps, 8, |_| true).unwrap();
    assert_eq!(
        members(&grouping),
        [[0, 1]],
        "value 2 is a port and is stored"
    );
    program.outputs = vec![4];

    // a view of the first result read outside the group, then read inside it
    let (program, loose) = program_of(&[ROW; 6]);
    let views: BTreeMap<u32, u32> = [(4, 1)].into();
    let outside = [
        step(Elementwise, &[0], 1),
        step(Elementwise, &[1], 2),
        step(Other, &[4, 2], 3),
        to_port(Other, &[3], 5),
    ];
    let before = plan_stated_steps(
        &program,
        &loose,
        &views,
        &outside
            .iter()
            .map(|step| step.step.clone())
            .collect::<Vec<_>>(),
    )
    .unwrap()
    .unwrap();
    let grouping = group_steps(&program, &before, &views, &outside, 8, |_| true).unwrap();
    assert!(
        grouping.groups.is_empty(),
        "a view of value 1 is read later"
    );
    assert_eq!(grouping.arena, before);
    let inside = [
        step(Elementwise, &[0], 1),
        step(Elementwise, &[4], 2),
        step(Other, &[2], 3),
        to_port(Other, &[3], 5),
    ];
    let grouping = group_steps(&program, &before, &views, &inside, 8, |_| true).unwrap();
    assert_eq!(members(&grouping), [[0, 1]]);
    assert_eq!(grouping.groups[0][1].operands, [Member(0)]);

    // a second writer of the first result; a reader that is no elementwise operation; other
    // dimensions
    let (program, loose) = program_of(&[ROW, ROW, ROW, &[2, 16], ROW, ROW]);
    let twice = [
        step(Elementwise, &[0], 1),
        step(Other, &[0], 1),
        step(Elementwise, &[1], 2),
        to_port(Other, &[2], 5),
    ];
    let grouping = group_steps(&program, &loose, &BTreeMap::new(), &twice, 8, |_| true).unwrap();
    assert!(grouping.groups.is_empty());
    let other = [
        step(Elementwise, &[0], 1),
        step(Other, &[1], 2),
        to_port(Other, &[2], 5),
    ];
    let grouping = group_steps(&program, &loose, &BTreeMap::new(), &other, 8, |_| true).unwrap();
    assert!(grouping.groups.is_empty());
    let wider = [
        step(Elementwise, &[0], 1),
        step(Elementwise, &[1, 0], 3),
        to_port(Other, &[3], 5),
    ];
    let grouping = group_steps(&program, &loose, &BTreeMap::new(), &wider, 8, |_| true).unwrap();
    assert!(grouping.groups.is_empty(), "the result is broadcast wider");

    // a value written again between two members that would run after it
    let (program, loose) = program_of(&[ROW; 7]);
    let rewritten = [
        step(Other, &[0], 5),
        step(Elementwise, &[0], 1),
        step(Elementwise, &[1, 5], 2),
        step(Other, &[0], 5),
        step(Elementwise, &[2], 3),
        step(Other, &[3, 5], 4),
        to_port(Other, &[4], 6),
    ];
    let grouping =
        group_steps(&program, &loose, &BTreeMap::new(), &rewritten, 8, |_| true).unwrap();
    assert_eq!(members(&grouping), [[1, 2]], "value 5 is written again");
}

/// **A group that would grow the arena is not taken**: an Add of two rows that are read for the
/// last time, then a dispatch that writes a large value, then the Add's reader. As one dispatch at
/// the reader's place the pair keeps both rows through the large value's write, which the plan
/// before did not; the pair stays two dispatches and the plan is the one before. A second pair
/// that holds nothing longer is taken all the same.
///
/// **Mutation.** Drop the comparison with the plan before: both pairs are taken and the arena is
/// 64 bytes larger.
#[test]
fn a_group_never_grows_the_arena() {
    let big: &[u64] = &[1, 32];
    let (program, loose) = program_of(&[ROW, ROW, ROW, ROW, big, ROW, ROW, ROW, ROW, ROW]);
    let steps = [
        step(Other, &[0], 1),
        step(Other, &[0], 2),
        // the pair that holds values 1 and 2 through the write of value 4
        step(Elementwise, &[1, 2], 3),
        step(Other, &[0], 4),
        step(Elementwise, &[3], 5),
        step(Other, &[4, 5], 6),
        // the pair that holds nothing longer
        step(Elementwise, &[6], 7),
        step(Elementwise, &[7], 8),
        to_port(Other, &[8], 9),
    ];
    let before = tight(&program, &loose, &steps);
    let grouping = group_steps(&program, &before, &BTreeMap::new(), &steps, 8, |_| true).unwrap();
    assert_eq!(members(&grouping), [[6, 7]]);
    assert_eq!(before.arena_bytes_per_seat, 256);
    assert!(grouping.arena.arena_bytes_per_seat <= before.arena_bytes_per_seat);
    check(&program, &steps, &grouping);
}

/// Runs the grouped list over its plan, a tag a value: every dispatch that stays, and every member
/// of a group in its order, must find at each operand the tag the list computes for it (a member's
/// own earlier result from the group's registers, anything else from the plan's bytes).
fn check(program: &GraphProgram, steps: &[GroupStep], grouping: &StepGrouping) {
    // the tag the list computes for each value, one dispatch a step
    let mut truth: BTreeMap<u32, u64> = BTreeMap::new();
    truth.insert(0, 1);
    let tag = |index: usize, operands: &[u64]| -> u64 {
        operands.iter().fold(
            0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(index as u64 + 2),
            |seed, operand| {
                (seed ^ operand)
                    .wrapping_mul(0x0000_0100_0000_01b3)
                    .rotate_left(17)
            },
        )
    };
    for (index, step) in steps.iter().enumerate() {
        let operands: Vec<u64> = step.step.reads.iter().map(|read| truth[read]).collect();
        if let Some(result) = step.result {
            truth.insert(result, tag(index, &operands));
        }
    }
    let bytes = |value: u32| program.bytes_with(value, &program.symbol_bounds).unwrap();
    // the arena, a tag a 64-byte slot
    let mut arena: BTreeMap<u64, u64> = BTreeMap::new();
    let load = |arena: &BTreeMap<u64, u64>, value: u32| -> u64 {
        match grouping.arena.locations[value as usize] {
            ValueLocation::Input(_) => truth[&value],
            ValueLocation::Arena(at) => {
                let slots: Vec<u64> = (at..at + bytes(value))
                    .step_by(64)
                    .map(|slot| arena.get(&slot).copied().unwrap_or(0))
                    .collect();
                assert!(
                    slots.iter().all(|slot| *slot == slots[0]),
                    "value {value} is torn"
                );
                slots[0]
            }
            other => panic!("value {value} is read from {other:?}"),
        }
    };
    let store = |arena: &mut BTreeMap<u64, u64>, value: u32, tag: u64| {
        if let ValueLocation::Arena(at) = grouping.arena.locations[value as usize] {
            assert!(at + bytes(value) <= grouping.arena.arena_bytes_per_seat);
            for slot in (at..at + bytes(value)).step_by(64) {
                arena.insert(slot, tag);
            }
        }
    };
    let group_of = |index: usize| -> Option<&Vec<GroupMember>> {
        grouping
            .groups
            .iter()
            .find(|group| group.iter().any(|member| member.step == index))
    };
    // the copies a group reads through: no dispatch, their results never stored
    let read_through: Vec<usize> = grouping
        .groups
        .iter()
        .flatten()
        .flat_map(|member| &member.operands)
        .filter_map(|operand| match operand {
            Gathered(gather) => Some(*gather),
            _ => None,
        })
        .collect();
    for gather in &read_through {
        assert_eq!(steps[*gather].role, Gather, "dispatch {gather} is no copy");
        let result = steps[*gather].result.unwrap();
        assert!(
            !matches!(
                grouping.arena.locations[result as usize],
                ValueLocation::Arena(_)
            ),
            "the copy {gather}'s result is stored"
        );
    }
    for (index, step) in steps.iter().enumerate() {
        if read_through.contains(&index) {
            continue;
        }
        match group_of(index) {
            None => {
                let operands: Vec<u64> = step
                    .step
                    .reads
                    .iter()
                    .map(|read| load(&arena, *read))
                    .collect();
                let Some(result) = step.result else { continue };
                assert_eq!(tag(index, &operands), truth[&result], "dispatch {index}");
                if let Some(write) = step.step.write {
                    store(&mut arena, write, truth[&result]);
                }
            }
            Some(group) if group.last().unwrap().step == index => {
                let mut registers: Vec<u64> = Vec::new();
                for member in group {
                    let operands: Vec<u64> = member
                        .operands
                        .iter()
                        .map(|operand| match operand {
                            GroupSource::Member(at) => registers[*at],
                            GroupSource::Value(value) => load(&arena, *value),
                            // the copy's tag over its operand as the group's place finds it
                            GroupSource::Gathered(gather) => {
                                tag(*gather, &[load(&arena, steps[*gather].step.reads[0])])
                            }
                        })
                        .collect();
                    let result = steps[member.step].result.unwrap();
                    let computed = tag(member.step, &operands);
                    assert_eq!(computed, truth[&result], "member {}", member.step);
                    registers.push(computed);
                }
                if let Some(write) = step.step.write {
                    store(&mut arena, write, *registers.last().unwrap());
                }
            }
            Some(_) => {}
        }
    }
}

/// **A copy read through** (the ADR-0045 amendment of 2026-12-04): the top-down step of a feature
/// pyramid, a small map copied up to a wide one (a nearest Resize, [`GroupRole::Gather`]) and added
/// to the wide stream. The Add reads the copy's operand through the copy (`Gathered`); the copy is no
/// dispatch and its result has no place; a lone Add that reads a copy through is a group of one. The
/// copy stays a dispatch where its result is read twice, is an output port, or the backend does not
/// take the read; a copy whose operand is written again before the group's place is not read
/// through, and the list still computes its values.
///
/// One member may read the same copy twice; a head whose backend refuses a read through keeps its
/// member, which reads the copy's result from memory as before the rule.
///
/// **Mutation.** Let a copy whose result has a second reader be read through: the second reader finds
/// no stored result. Skip the operand's later writers: the last list reads the operand's second
/// writing. Drop the retry with a plain read: the headed list groups nothing.
#[test]
fn a_copy_is_read_through_where_one_member_reads_it() {
    const SMALL: &[u64] = &[1, 4];
    // 0 the input (wide), 1 the small map, 2 its copy, 3 and 4 the stream, 5 the port
    let (program, loose) = program_of(&[ROW, SMALL, ROW, ROW, ROW, ROW]);
    let steps = [
        step(Other, &[0], 1),
        step(Gather, &[1], 2),
        step(Elementwise, &[0], 3),
        step(Elementwise, &[3, 2], 4),
        to_port(Other, &[4], 5),
    ];
    let before = tight(&program, &loose, &steps);
    let grouping = group_steps(&program, &before, &BTreeMap::new(), &steps, 8, |_| true).unwrap();
    assert_eq!(members(&grouping), [[2, 3]]);
    assert_eq!(grouping.groups[0][1].operands, [Member(0), Gathered(1)]);
    assert!(grouping.arena.arena_bytes_per_seat <= before.arena_bytes_per_seat);
    check(&program, &steps, &grouping);

    // a lone Add that reads a copy through
    let lone = [
        step(Other, &[0], 1),
        step(Gather, &[1], 2),
        step(Elementwise, &[0, 2], 4),
        to_port(Other, &[4], 5),
    ];
    let before = tight(&program, &loose, &lone);
    let grouping = group_steps(&program, &before, &BTreeMap::new(), &lone, 8, |_| true).unwrap();
    assert_eq!(members(&grouping), [[2]]);
    assert_eq!(grouping.groups[0][0].operands, [Value(0), Gathered(1)]);
    check(&program, &lone, &grouping);

    // the backend does not take the read: no group of one
    let refused = group_steps(&program, &before, &BTreeMap::new(), &lone, 8, |group| {
        group
            .iter()
            .all(|member| member.operands.iter().all(|o| !matches!(o, Gathered(_))))
    })
    .unwrap();
    assert!(refused.groups.is_empty());

    // one member reads the copy twice (`Mul(r, r)`)
    let square = [
        step(Other, &[0], 1),
        step(Gather, &[1], 2),
        step(Elementwise, &[2, 2], 4),
        to_port(Other, &[4], 5),
    ];
    let before = tight(&program, &loose, &square);
    let grouping = group_steps(&program, &before, &BTreeMap::new(), &square, 8, |_| true).unwrap();
    assert_eq!(members(&grouping), [[2]]);
    assert_eq!(grouping.groups[0][0].operands, [Gathered(1), Gathered(1)]);
    check(&program, &square, &grouping);

    // a head whose epilogue the backend takes but not through a copy: the Add reads the copy's
    // result from memory, as before the rule, and the head keeps its epilogue
    let headed = [
        step(Other, &[0], 1),
        step(Gather, &[1], 2),
        step(Head, &[0], 3),
        step(Elementwise, &[3, 2], 4),
        to_port(Other, &[4], 5),
    ];
    let no_copy_behind_a_head = |group: &[GroupMember]| {
        !(headed[group[0].step].role == Head
            && group
                .iter()
                .any(|member| member.operands.iter().any(|o| matches!(o, Gathered(_)))))
    };
    let before = tight(&program, &loose, &headed);
    let grouping = group_steps(
        &program,
        &before,
        &BTreeMap::new(),
        &headed,
        8,
        no_copy_behind_a_head,
    )
    .unwrap();
    assert_eq!(members(&grouping), [[2, 3]]);
    assert_eq!(grouping.groups[0][1].operands, [Member(0), Value(2)]);
    check(&program, &headed, &grouping);

    // the copy's result read twice
    let twice = [
        step(Other, &[0], 1),
        step(Gather, &[1], 2),
        step(Elementwise, &[0], 3),
        step(Elementwise, &[3, 2], 4),
        step(Other, &[4, 2], 5),
    ];
    let (program6, loose6) = program_of(&[ROW, SMALL, ROW, ROW, ROW, ROW]);
    let before = tight(&program6, &loose6, &twice);
    let grouping = group_steps(&program6, &before, &BTreeMap::new(), &twice, 8, |_| true).unwrap();
    assert_eq!(members(&grouping), [[2, 3]]);
    assert_eq!(grouping.groups[0][1].operands, [Member(0), Value(2)]);
    check(&program6, &twice, &grouping);

    // the copy's result is an output port
    let (mut ported, loose) = program_of(&[ROW, SMALL, ROW, ROW, ROW, ROW]);
    let before = tight(&ported, &loose, &steps);
    ported.outputs = vec![2, 5];
    let grouping = group_steps(&ported, &before, &BTreeMap::new(), &steps, 8, |_| true).unwrap();
    assert!(
        grouping
            .groups
            .iter()
            .flatten()
            .all(|member| member.operands.iter().all(|o| !matches!(o, Gathered(_)))),
        "a port is stored"
    );

    // the copy's operand written again before the group's place
    let (program7, loose7) = program_of(&[ROW, SMALL, ROW, ROW, ROW, ROW, ROW]);
    let rewritten = [
        step(Other, &[0], 1),
        step(Gather, &[1], 2),
        step(Elementwise, &[0], 3),
        step(Other, &[0], 1),
        step(Elementwise, &[3, 2], 4),
        step(Other, &[4, 1], 5),
        to_port(Other, &[5], 6),
    ];
    let grouping = group_steps(&program7, &loose7, &BTreeMap::new(), &rewritten, 8, |_| {
        true
    })
    .unwrap();
    assert!(
        grouping
            .groups
            .iter()
            .flatten()
            .all(|member| member.operands.iter().all(|o| !matches!(o, Gathered(_)))),
        "value 1 is written again: {grouping:?}"
    );
}

/// A small generator (xorshift): the lists below are the same on every run.
struct Draw(u64);

impl Draw {
    fn next(&mut self, below: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % below
    }
}

/// **Every value of a random list survives its grouping**: 600 lists of heads, elementwise
/// operations and other dispatches over rows of two sizes, each reading one or two recent values,
/// grouped under a backend that takes groups of a drawn length and refuses some shapes, then run
/// by `check`. Most lists group something, and the plan never grows.
///
/// **Mutation.** Any of: an operand named by the wrong member, a group stated without its first
/// member's reads, the comparison with the plan before dropped.
#[test]
fn random_lists_compute_what_they_computed() {
    let mut draw = Draw(0x2026_1130_dead_beef);
    let (mut grouped, mut lists) = (0, 0);
    for _ in 0..600 {
        let count = 5 + draw.next(18) as usize;
        let wide: &[u64] = &[1, 48];
        let mut dims: Vec<&[u64]> = vec![ROW];
        for _ in 0..count {
            dims.push(if draw.next(5) == 0 { wide } else { ROW });
        }
        dims.push(ROW);
        let (program, loose) = program_of(&dims);
        let mut steps = Vec::new();
        for index in 0..count {
            let result = index as u32 + 1;
            let role = match draw.next(12) {
                0 => Head,
                1 | 2 => Other,
                3 => Gather,
                _ => Elementwise,
            };
            // an elementwise operation reads operands of its result's dimensions (or the input)
            let near = |draw: &mut Draw| -> u32 {
                let back = 1 + draw.next(4) as u32;
                let from = result.saturating_sub(back);
                if role == Elementwise && dims[from as usize] != dims[result as usize] {
                    (0..result)
                        .rev()
                        .find(|value| dims[*value as usize] == dims[result as usize])
                        .unwrap_or(0)
                } else {
                    from
                }
            };
            let mut reads = vec![near(&mut draw)];
            if role != Gather && draw.next(2) == 0 {
                reads.push(near(&mut draw));
            }
            steps.push(step(role, &reads, result));
        }
        steps.push(to_port(Other, &[count as u32], count as u32 + 1));
        let before = tight(&program, &loose, &steps);
        let longest = 2 + draw.next(5) as usize;
        let no_twice = draw.next(3) == 0;
        let grouping = group_steps(&program, &before, &BTreeMap::new(), &steps, 7, |group| {
            group.len() <= longest
                && !(no_twice
                    && group.iter().any(|member| {
                        member
                            .operands
                            .iter()
                            .filter(|operand| matches!(operand, Member(_)))
                            .count()
                            > 1
                    }))
        })
        .unwrap();
        assert!(grouping.arena.arena_bytes_per_seat <= before.arena_bytes_per_seat);
        for group in &grouping.groups {
            assert!((1..=longest).contains(&group.len()));
            assert!(
                group.len() >= 2
                    || group[0]
                        .operands
                        .iter()
                        .any(|operand| matches!(operand, Gathered(_))),
                "a group of one reads a copy through"
            );
            assert!(
                group[1..]
                    .iter()
                    .all(|member| steps[member.step].role == Elementwise)
            );
        }
        check(&program, &steps, &grouping);
        lists += 1;
        grouped += usize::from(!grouping.groups.is_empty());
    }
    assert!(grouped * 2 > lists, "{grouped} of {lists} lists grouped");
}

/// **A group whose result moves does not cost the list its plan**: a convolution and its Relu,
/// then two dispatches that each write a value twice as large. One dispatch a step, the Relu's
/// result lies beside the convolution's and the first large value behind both, so the second large
/// value takes the two slots before it. Grouped and planned by first fit, the Relu's result takes
/// the convolution's slot at the arena's start, the first large value lands one slot in, and the
/// second finds no run of its size within the plan before: the group was dropped (YuNet on the
/// Apple GPU lost five such pairs). Planned with each value first tried at the place the plan
/// before gave it, the group stands within that plan.
///
/// **Mutation.** Plan the grouped list by first fit alone (`Fit::First` twice in `within`): no
/// group is left.
#[test]
fn a_group_whose_result_moves_does_not_cost_the_list_its_plan() {
    const WIDE: &[u64] = &[1, 32];
    let (program, loose) = program_of(&[ROW, ROW, ROW, WIDE, WIDE, ROW]);
    let steps = [
        step(Head, &[0], 1),
        step(Elementwise, &[1], 2),
        step(Other, &[2], 3),
        step(Other, &[3], 4),
        to_port(Other, &[4], 5),
    ];
    let before = tight(&program, &loose, &steps);
    assert_eq!(before.arena_bytes_per_seat, 256);
    assert_eq!(
        before.locations[1..5],
        [
            ValueLocation::Arena(0),
            ValueLocation::Arena(64),
            ValueLocation::Arena(128),
            ValueLocation::Arena(0),
        ]
    );
    let grouping = group_steps(&program, &before, &BTreeMap::new(), &steps, 8, |_| true).unwrap();
    assert_eq!(members(&grouping), [[0, 1]]);
    assert_eq!(grouping.arena.arena_bytes_per_seat, 256);
    // the Relu's result where it was, the convolution's result nowhere
    assert_eq!(
        grouping.arena.locations[1..5],
        [
            ValueLocation::Absorbed,
            ValueLocation::Arena(64),
            ValueLocation::Arena(128),
            ValueLocation::Arena(0),
        ]
    );
    check(&program, &steps, &grouping);
}
