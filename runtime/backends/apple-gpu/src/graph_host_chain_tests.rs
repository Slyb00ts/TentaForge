// =============================================================================
// File: graph_host_chain_tests.rs
// Description: What the chain kernels of the Metal graph engine make of a group's operations, without a device: the one register a chain holds back, the operation limits and the operands a mode reads (`graph_host::chain_plan`, the predicate `plan_graph_list` hands the shared `group_steps`).
// Example: cargo test -p tenta-backend-apple-gpu graph_host::chain_plan_tests
// =============================================================================

use super::*;

const STREAM: Option<u32> = Some(SIDE_SAME);

fn unary(stream: GroupSource) -> ChainMember {
    ChainMember {
        kind: ChainOpKind::Unary,
        operands: vec![stream],
        modes: [STREAM, None],
    }
}

fn binary(a: GroupSource, b: GroupSource, modes: [Option<u32>; 2]) -> ChainMember {
    ChainMember {
        kind: ChainOpKind::Binary,
        operands: vec![a, b],
        modes,
    }
}

use GroupSource::{Member, Value};

fn sides(plan: &ChainLayout) -> Vec<(bool, ChainSide, bool)> {
    plan.steps
        .iter()
        .map(|step| (step.stream_is_a, step.side, step.save))
        .collect()
}

/// **Mutation.** `chain_plan` numbers a register by the member alone (no `+ 1 - first`): the SiLU
/// behind a convolution holds no head and the hard swish with no convolution holds the wrong one.
#[test]
fn a_member_read_again_is_the_one_value_held_back() {
    // behind a convolution (member 0): Sigmoid, then Mul by the convolution's own output
    let silu = [unary(Member(0)), binary(Member(0), Member(1), [STREAM; 2])];
    let plan = chain_plan(true, &silu).expect("SiLU");
    assert!(plan.save_head);
    assert_eq!(
        sides(&plan),
        [
            (true, ChainSide::None, false),
            (false, ChainSide::Held, false)
        ]
    );
    // with no convolution: Add, HardSigmoid, Mul by the sum (member 0 is the Add)
    let hard_swish = [
        binary(Value(7), Value(8), [STREAM, Some(SIDE_CHANNEL)]),
        unary(Member(0)),
        binary(Member(1), Member(0), [STREAM; 2]),
    ];
    let plan = chain_plan(false, &hard_swish).expect("hard swish");
    assert!(!plan.save_head);
    assert_eq!(
        sides(&plan),
        [
            (true, ChainSide::Memory, true),
            (true, ChainSide::None, false),
            (true, ChainSide::Held, false)
        ]
    );
    // a second value is held once the first has no reader left
    let two = [
        unary(Member(0)),
        binary(Member(0), Member(1), [STREAM; 2]),
        unary(Member(2)),
        binary(Member(3), Member(2), [STREAM; 2]),
    ];
    let plan = chain_plan(true, &two).expect("two holds in turn");
    assert!(plan.save_head);
    assert!(
        plan.steps[1].save,
        "the second hold is operation 1's result"
    );
    // but not while the first is still to be read
    let crossed = [
        unary(Member(0)),
        unary(Member(1)),
        binary(Member(2), Member(1), [STREAM; 2]),
        binary(Member(3), Member(0), [STREAM; 2]),
    ];
    assert_eq!(chain_plan(true, &crossed), None);
    // nor an earlier value after a later one was held and read
    let back = [
        unary(Member(0)),
        unary(Member(1)),
        binary(Member(2), Member(2), [STREAM; 2]),
        binary(Member(3), Member(1), [STREAM; 2]),
    ];
    assert_eq!(chain_plan(true, &back), None);
}

/// **Mutation.** `chain_plan` takes a side operand whose mode is `None`: the last case is a plan.
#[test]
fn a_stream_is_the_member_before_and_a_side_is_read_by_a_mode() {
    // the stream may be either operand
    let either = [
        binary(Value(3), Member(0), [Some(SIDE_SCALAR), STREAM]),
        binary(Member(1), Value(4), [STREAM, Some(SIDE_INNER)]),
    ];
    assert_eq!(
        sides(&chain_plan(true, &either).expect("either side")),
        [
            (false, ChainSide::Memory, false),
            (true, ChainSide::Memory, false)
        ]
    );
    // the first operation of a chain with no convolution streams the operand it reads element for element
    let head = [
        binary(Value(3), Value(4), [Some(SIDE_SCALAR), STREAM]),
        unary(Member(0)),
    ];
    assert_eq!(
        sides(&chain_plan(false, &head).expect("a head"))[0],
        (false, ChainSide::Memory, false)
    );
    assert_eq!(
        chain_plan(
            false,
            &[
                binary(Value(3), Value(4), [Some(SIDE_SCALAR); 2]),
                unary(Member(0))
            ]
        ),
        None,
        "no operand is the stream"
    );
    // a member that does not read the member before it is no chain
    assert_eq!(
        chain_plan(true, &[unary(Member(0)), unary(Member(0))]),
        None
    );
    assert_eq!(chain_plan(true, &[unary(Value(9))]), None);
    // the stream is read element for element, a held value too
    assert_eq!(
        chain_plan(
            true,
            &[binary(Member(0), Value(3), [Some(SIDE_CHANNEL), STREAM])]
        ),
        None
    );
    assert_eq!(
        chain_plan(
            true,
            &[
                unary(Member(0)),
                binary(Member(1), Member(0), [STREAM, Some(SIDE_CHANNEL)])
            ]
        ),
        None
    );
    // a member cannot read a later one, or itself
    assert_eq!(
        chain_plan(true, &[binary(Member(0), Member(1), [STREAM; 2])]),
        None
    );
    // a side no mode reads
    assert_eq!(
        chain_plan(true, &[binary(Member(0), Value(3), [STREAM, None])]),
        None
    );
}

/// **Mutation.** The epilogue's limit is the chain's: nine operations behind a convolution are a plan.
#[test]
fn a_stream_of_one_element_read_as_a_scalar_is_the_member_before() {
    // a classifier's head of one output (the hand landmarks' flag, `[1, 1]`): every operand of its bias Add reads as one
    // scalar, the stream among them, and a member's result holds the stream's elements, so that scalar is the stream
    const SCALAR: Option<u32> = Some(SIDE_SCALAR);
    let head = [binary(Member(0), Value(7), [SCALAR; 2]), unary(Member(1))];
    assert_eq!(
        sides(&chain_plan(true, &head).expect("a one-output head's bias and Sigmoid")),
        vec![
            (true, ChainSide::Memory, false),
            (true, ChainSide::None, false)
        ]
    );
    // the stream on the right
    assert_eq!(
        sides(
            &chain_plan(true, &[binary(Value(7), Member(0), [SCALAR; 2])]).expect("on the right")
        ),
        vec![(false, ChainSide::Memory, false)]
    );
    // a first operation that reads two values from memory still needs one read element for element: a scalar there is a
    // broadcast, not the stream
    assert_eq!(
        chain_plan(
            false,
            &[binary(Value(3), Value(7), [SCALAR; 2]), unary(Member(0))]
        ),
        None
    );
}

#[test]
fn the_operation_limits_are_the_words_a_dispatch_has() {
    let run = |first: usize, count: usize| -> Vec<ChainMember> {
        (0..count)
            .map(|k| match (k + first).checked_sub(1) {
                Some(before) => unary(Member(before)),
                None => unary(Value(1)),
            })
            .collect()
    };
    assert!(chain_plan(true, &run(1, EPILOGUE_OPS)).is_some());
    assert_eq!(chain_plan(true, &run(1, EPILOGUE_OPS + 1)), None);
    assert!(chain_plan(false, &run(0, CHAIN_OPS)).is_some());
    assert_eq!(chain_plan(false, &run(0, CHAIN_OPS + 1)), None);
    assert_eq!(chain_plan(true, &[]), None);
    assert_eq!(
        GROUP_MEMBERS,
        CHAIN_OPS.max(EPILOGUE_OPS + 1) + usize::from(CHAIN_OPS > EPILOGUE_OPS)
    );
}

/// The modes by dimensions; `graph_engine::chain`'s tests hold them to the engine's own reading.
#[test]
fn an_operand_is_read_by_its_dimensions() {
    assert_eq!(
        side_modes(&[1, 16, 20, 20], &[1, 16, 20, 20], &[1, 16, 1, 1]),
        Some([Some(SIDE_SAME), Some(SIDE_CHANNEL)])
    );
    assert_eq!(
        side_modes(&[1, 8400, 4], &[4], &[1, 8400, 4]),
        Some([Some(SIDE_INNER), Some(SIDE_SAME)])
    );
    assert_eq!(
        side_modes(&[2, 3], &[2, 3], &[]),
        Some([Some(SIDE_SAME), Some(SIDE_SCALAR)])
    );
    // an operand of higher rank than the result has no reading
    assert_eq!(side_modes(&[3], &[2, 3], &[3]), None);
}
