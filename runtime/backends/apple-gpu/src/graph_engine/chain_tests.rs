// =============================================================================
// File: chain_tests.rs
// Description: The elementwise-chain planner of the Metal graph engine without a device (what `plan`, `Grow::join`, `Grow::valid` and `operand` make of small step lists: second consumers, port reads, the held-back register, strict landing, results outside the arena, the operation limits, HardSigmoid, same-element recognition), and one device test that a chain cut at its limit runs, as two chains, the bits of the unfused steps.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_engine::chain::tests -- --test-threads=1
// =============================================================================

//! The step lists are built from the planner's own descriptions (`Elem`, `Access`), each value a
//! range of `N` floats in one of the four spaces (0 arena, 1 outputs, 2 weights, 3 inputs), so what
//! is asserted is the planner's decision, not a kernel's arithmetic. The last test builds the same
//! kind of list from real steps (`g_map`, `g_unary`, a convolution) and runs it on the device.

use super::*;

const N: u32 = 64;
const BYTES: u64 = N as u64 * 4;

fn value(space: u32, slot: u64) -> Range {
    Range {
        space,
        offset: slot * BYTES,
        bytes: BYTES,
    }
}

fn arena(slot: u64) -> Range {
    value(0, slot)
}

fn x() -> Range {
    value(3, 0)
}

fn out(slot: u64) -> Range {
    value(1, slot)
}

fn same(home: Range) -> Operand {
    Operand {
        home,
        mode: SAME,
        p1: 0,
        p2: 0,
    }
}

/// One float of the weights at element `at`.
fn scalar(at: u64) -> Operand {
    Operand {
        home: Range {
            space: 2,
            offset: at * 4,
            bytes: 4,
        },
        mode: SCALAR,
        p1: 0,
        p2: 0,
    }
}

/// The weights' same-shape value `slot` (slots from 1: element 0.. of slot 0 hold the scalars).
fn weight(slot: u64) -> Range {
    value(2, slot)
}

fn unary(code: u32, src: Range, dst: Range) -> Elem {
    Elem {
        dst,
        total: N,
        kind: Kind::Unary {
            code,
            src: same(src),
            params: [0, 0],
        },
    }
}

fn hard_sigmoid(alpha: f32, beta: f32, src: Range, dst: Range) -> Elem {
    Elem {
        dst,
        total: N,
        kind: Kind::Unary {
            code: HARD_SIGMOID,
            src: same(src),
            params: [alpha.to_bits(), beta.to_bits()],
        },
    }
}

fn binary(code: u32, a: Operand, b: Operand, dst: Range) -> Elem {
    Elem {
        dst,
        total: N,
        kind: Kind::Binary { code, a, b },
    }
}

const ADD: u32 = 21;
const MUL: u32 = 23;
const RELU_CODE: u32 = 1;

/// A step list as the planner sees it.
#[derive(Default)]
struct Program {
    classes: Vec<Option<Elem>>,
    convolutions: Vec<Option<u32>>,
    access: Vec<Access>,
}

impl Program {
    /// An elementwise step of one node: it reads its operands and writes its result, exactly.
    fn elem(&mut self, elem: Elem) -> &mut Self {
        let reads = match elem.kind {
            Kind::Unary { src, .. } => vec![src.home],
            Kind::Binary { a, b, .. } => vec![a.home, b.home],
        };
        self.access.push(Access {
            exact: true,
            reads,
            write: Some(elem.dst),
        });
        self.classes.push(Some(elem));
        self.convolutions.push(None);
        self
    }

    /// A convolution with an epilogue kernel, of `N` outputs.
    fn convolution(&mut self, reads: Vec<Range>, write: Range) -> &mut Self {
        self.access.push(Access {
            exact: true,
            reads,
            write: Some(write),
        });
        self.classes.push(None);
        self.convolutions.push(Some(N));
        self
    }

    /// A port copy of `value` to an output port, as `GraphEngine::run` describes one.
    fn port_copy(&mut self, value: Range) -> &mut Self {
        self.access.push(Access {
            exact: false,
            reads: vec![value],
            write: None,
        });
        self.classes.push(None);
        self.convolutions.push(None);
        self
    }

    /// A node of several dispatches, as `GraphEngine::run` describes each of them: it reads the
    /// node's operands and the node's result, and covers nothing.
    fn several_dispatches(&mut self, mut reads: Vec<Range>, write: Range) -> &mut Self {
        reads.push(write);
        self.access.push(Access {
            exact: false,
            reads,
            write: None,
        });
        self.classes.push(None);
        self.convolutions.push(None);
        self
    }

    fn planned(&self) -> Vec<(usize, Planned)> {
        plan(&self.classes, &self.convolutions, &self.access)
    }

    /// Each place the walk stops at and the length of the chain it makes there (`None`: kept).
    fn shape(&self) -> Vec<(usize, Option<usize>)> {
        self.planned()
            .into_iter()
            .map(|(at, planned)| match planned {
                Planned::Keep => (at, None),
                Planned::Chain(_, length) => (at, Some(length)),
            })
            .collect()
    }

    /// The chain made at `at`, with its length.
    fn chain_at(&self, at: usize) -> (Grow, usize) {
        self.planned()
            .into_iter()
            .find_map(|(i, planned)| match planned {
                Planned::Chain(g, length) if i == at => Some((g, length)),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no chain at step {at}"))
    }

    /// A chain grown from the elementwise step `at` by joining every step after it up to `upto`
    /// (exclusive), each join asserted to succeed.
    fn grown(&self, at: usize, upto: usize) -> Grow {
        let head = self.classes[at].as_ref().expect("an elementwise head");
        let mut g = elementwise_head(head, at).expect("a head with a same-element stream");
        assert!(
            upto <= self.classes.len(),
            "the chain ends inside the steps"
        );
        for (j, class) in self.classes.iter().enumerate().take(upto).skip(at + 1) {
            let elem = class.as_ref().expect("an elementwise step");
            let op = g
                .join(elem)
                .unwrap_or_else(|| panic!("step {j} does not join"));
            g.ops.push(op);
            g.regs.push(Some(elem.dst));
        }
        g
    }
}

fn side_mode(op: &Op) -> Option<u32> {
    op.side.map(|s| s.mode)
}

#[test]
fn a_chain_is_cut_before_an_intermediate_that_a_later_step_still_reads() {
    // 0: a0 = x + w; 1: a1 = relu a0; 2: out0 = a1 * s; 3: out1 = a0 + w (a second reader of a0).
    let mut p = Program::default();
    p.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(unary(RELU_CODE, arena(0), arena(1)))
        .elem(binary(MUL, same(arena(1)), scalar(0), out(0)))
        .elem(binary(ADD, same(arena(0)), same(weight(1)), out(1)));
    // a0 is an intermediate of every chain from step 0 of two or more operations, so step 0 stays
    // and writes a0; the chain starts at step 1.
    assert_eq!(p.shape(), [(0, None), (1, Some(2)), (3, None)]);
    assert_eq!(p.chain_at(1).0.regs[2], Some(out(0)));

    // Control: the same list whose last step overwrites a0 before reading it: a0 is dead.
    let mut q = Program::default();
    q.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(unary(RELU_CODE, arena(0), arena(1)))
        .elem(binary(MUL, same(arena(1)), scalar(0), out(0)))
        .elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(unary(RELU_CODE, arena(0), out(1)));
    assert_eq!(q.shape(), [(0, Some(3)), (3, Some(2))]);

    // A convolution whose output has a second reader keeps it: no epilogue.
    let mut c = Program::default();
    c.convolution(vec![x(), weight(1)], arena(0))
        .elem(unary(RELU_CODE, arena(0), out(0)))
        .elem(binary(ADD, same(arena(0)), same(weight(2)), out(1)));
    assert_eq!(c.shape(), [(0, None), (1, None), (2, None)]);
    // Control: without the second reader the relu is the convolution's epilogue.
    let mut d = Program::default();
    d.convolution(vec![x(), weight(1)], arena(0))
        .elem(unary(RELU_CODE, arena(0), out(0)));
    assert_eq!(d.shape(), [(0, Some(1))]);
}

#[test]
fn an_intermediate_an_output_port_reads_is_written() {
    // 0: a0 = x + w; 1: a1 = relu a0; 2: out0 = a1 * s; 3: the port copy of a1.
    let mut p = Program::default();
    p.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(unary(RELU_CODE, arena(0), arena(1)))
        .elem(binary(MUL, same(arena(1)), scalar(0), out(0)))
        .port_copy(arena(1));
    // The chain ends at a1, which it writes, and step 2 runs on its own after it.
    assert_eq!(p.shape(), [(0, Some(2)), (2, None), (3, None)]);
    assert_eq!(p.chain_at(0).0.regs[2], Some(arena(1)));

    // A port copy of the first intermediate keeps every chain from writing past it.
    let mut q = Program::default();
    q.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(unary(RELU_CODE, arena(0), arena(1)))
        .elem(binary(MUL, same(arena(1)), scalar(0), out(0)))
        .port_copy(arena(0));
    assert_eq!(q.shape(), [(0, None), (1, Some(2)), (3, None)]);

    // A node of several dispatches reads its operands and its own result, nothing else: an
    // intermediate it reads is written, one it does not read is dropped.
    let mut r = Program::default();
    r.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(unary(RELU_CODE, arena(0), arena(1)))
        .elem(binary(MUL, same(arena(1)), scalar(0), out(0)))
        .several_dispatches(vec![arena(1)], arena(2));
    assert_eq!(r.shape(), [(0, Some(2)), (2, None), (3, None)]);
    let mut t = Program::default();
    t.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(unary(RELU_CODE, arena(0), arena(1)))
        .elem(binary(MUL, same(arena(1)), scalar(0), out(0)))
        .several_dispatches(vec![arena(3)], arena(2));
    assert_eq!(t.shape(), [(0, Some(3)), (3, None)]);
    // Its result is held to be read too (one of its dispatches may read what another wrote), so
    // an intermediate under it is written.
    let mut u = Program::default();
    u.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(unary(RELU_CODE, arena(0), arena(1)))
        .elem(binary(MUL, same(arena(1)), scalar(0), out(0)))
        .several_dispatches(vec![arena(3)], arena(1));
    assert_eq!(u.shape(), [(0, Some(2)), (2, None), (3, None)]);
}

#[test]
fn an_intermediate_is_dead_once_later_steps_wrote_every_byte_a_reader_touches() {
    // The arena gives a dead value's bytes to later values piece by piece. a0 (slot 0) is an
    // intermediate; step 3 writes a value over its first half and step 4 reads that value: the
    // read touches bytes of slot 0, all of them written again, so a0 is dead and the chain is whole.
    let half = |slot: u64, second: bool| Range {
        space: 0,
        offset: slot * BYTES + if second { BYTES / 2 } else { 0 },
        bytes: BYTES / 2,
    };
    let narrow = |src: Range, dst: Range| Elem {
        dst,
        total: N / 2,
        kind: Kind::Unary {
            code: RELU_CODE,
            src: same(src),
            params: [0, 0],
        },
    };
    let mut p = Program::default();
    p.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(unary(RELU_CODE, arena(0), arena(1)))
        .elem(binary(MUL, same(arena(1)), scalar(0), out(0)))
        .elem(narrow(half(4, false), half(0, false)))
        .elem(narrow(half(0, false), half(5, false)));
    assert_eq!(p.shape()[0], (0, Some(3)));
    // Control: the later reader touches the half of slot 0 nothing wrote again, so a0 is written.
    let mut q = Program::default();
    q.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(unary(RELU_CODE, arena(0), arena(1)))
        .elem(binary(MUL, same(arena(1)), scalar(0), out(0)))
        .elem(narrow(half(4, false), half(0, false)))
        .elem(narrow(half(0, true), half(5, false)));
    assert_eq!(q.shape()[0], (0, None));
}

#[test]
fn a_new_hold_is_refused_while_the_held_value_still_has_a_reader() {
    // 0: a0 = x + w; 1: a1 = a0 * s; 2: a2 = a1 + a0 (holds a0, the result of operation 0);
    // 3: out0 = a2 * a1 (would hold a1, which operation 1 writes: operation 2 still reads a0 held).
    let mut p = Program::default();
    p.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(binary(MUL, same(arena(0)), scalar(0), arena(1)))
        .elem(binary(ADD, same(arena(1)), same(arena(0)), arena(2)))
        .elem(binary(MUL, same(arena(2)), same(arena(1)), out(0)));
    let mut g = p.grown(0, 3);
    assert!(g.ops[0].save, "a0 is held after operation 0");
    assert_eq!(side_mode(&g.ops[2]), Some(SAVED));
    assert!(
        g.join(p.classes[3].as_ref().expect("step 3")).is_none(),
        "a second hold while the first is still read"
    );
    // Cut there, the chain from step 0 leaves a1 read by step 3 and a0 by step 2: nothing from 0;
    // from step 1, a0 is a memory read and a1 the head's held value.
    assert_eq!(p.shape(), [(0, None), (1, Some(3))]);
    let (g, _) = p.chain_at(1);
    assert!(g.ops[0].save);
    assert_eq!(side_mode(&g.ops[1]), Some(SAME));
    assert_eq!(side_mode(&g.ops[2]), Some(SAVED));

    // A hold of an earlier register while a later one is held is refused too.
    // 0: a0 = x + w; 1: a1 = a0 * s; 2: a2 = relu a1; 3: a3 = a2 + a1 (holds a1);
    // 4: out0 = a3 * a0 (a0 is earlier than the held a1).
    let mut q = Program::default();
    q.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(binary(MUL, same(arena(0)), scalar(0), arena(1)))
        .elem(unary(RELU_CODE, arena(1), arena(2)))
        .elem(binary(ADD, same(arena(2)), same(arena(1)), arena(3)))
        .elem(binary(MUL, same(arena(3)), same(arena(0)), out(0)));
    let mut g = q.grown(0, 4);
    assert!(g.ops[1].save);
    assert!(g.join(q.classes[4].as_ref().expect("step 4")).is_none());

    // Control: once the held value has no reader left, a later register may be held.
    // 0: a0 = x + w; 1: a1 = a0 * s; 2: a2 = a1 + a0 (holds a0); 3: a3 = relu a2;
    // 4: out0 = a3 * a2 (holds a2).
    let mut r = Program::default();
    r.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(binary(MUL, same(arena(0)), scalar(0), arena(1)))
        .elem(binary(ADD, same(arena(1)), same(arena(0)), arena(2)))
        .elem(unary(RELU_CODE, arena(2), arena(3)))
        .elem(binary(MUL, same(arena(3)), same(arena(2)), out(0)));
    assert_eq!(r.shape(), [(0, Some(5))]);
    let (g, _) = r.chain_at(0);
    assert!(g.ops[0].save && g.ops[2].save);
    assert_eq!(side_mode(&g.ops[2]), Some(SAVED));
    assert_eq!(side_mode(&g.ops[4]), Some(SAVED));
}

#[test]
fn a_convolution_chain_result_lands_on_nothing_the_step_reads() {
    // A same-element side the chain overwrites with its result: an elementwise chain may (each
    // thread reads its own element before it writes it), a convolution's epilogue may not.
    let mut c = Program::default();
    c.convolution(vec![x(), weight(1)], arena(0)).elem(binary(
        ADD,
        same(arena(0)),
        same(arena(5)),
        arena(5),
    ));
    assert_eq!(c.shape(), [(0, None), (1, None)]);
    let mut e = Program::default();
    e.elem(binary(MUL, same(x()), scalar(0), arena(0)))
        .elem(binary(ADD, same(arena(0)), same(arena(5)), arena(5)));
    assert_eq!(e.shape(), [(0, Some(2))]);

    // Over the convolution's own input: never for the epilogue (other threads read it).
    let mut c = Program::default();
    c.convolution(vec![arena(7), weight(1)], arena(0))
        .elem(unary(RELU_CODE, arena(0), arena(7)));
    assert_eq!(c.shape(), [(0, None), (1, None)]);
    // The elementwise chain over its own stream source is the own-element case.
    let mut e = Program::default();
    e.elem(unary(RELU_CODE, arena(7), arena(0))).elem(binary(
        MUL,
        same(arena(0)),
        scalar(0),
        arena(7),
    ));
    assert_eq!(e.shape(), [(0, Some(2))]);
    // A periodic side is read by many threads: no chain may land on it.
    let periodic = Operand {
        home: Range {
            space: 0,
            offset: 7 * BYTES,
            bytes: 16,
        },
        mode: INNER,
        p1: 4,
        p2: 0,
    };
    let mut e = Program::default();
    e.elem(unary(RELU_CODE, x(), arena(0)))
        .elem(binary(ADD, same(arena(0)), periodic, arena(7)));
    assert_eq!(e.shape(), [(0, None), (1, None)]);

    // Control: a convolution epilogue landing elsewhere fuses.
    let mut c = Program::default();
    c.convolution(vec![x(), weight(1)], arena(0)).elem(binary(
        ADD,
        same(arena(0)),
        same(arena(5)),
        arena(6),
    ));
    assert_eq!(c.shape(), [(0, Some(1))]);
}

#[test]
fn a_result_outside_the_arena_ends_a_chain() {
    // 0: out0 = x + w; 1: a0 = relu out0; 2: out1 = a0 * s.
    let mut p = Program::default();
    p.elem(binary(ADD, same(x()), same(weight(1)), out(0)))
        .elem(unary(RELU_CODE, out(0), arena(0)))
        .elem(binary(MUL, same(arena(0)), scalar(0), out(1)));
    assert_eq!(p.shape(), [(0, None), (1, Some(2))]);

    // A chain may end in the outputs; the next one starts there.
    let mut q = Program::default();
    q.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(unary(RELU_CODE, arena(0), out(0)))
        .elem(binary(MUL, same(out(0)), scalar(0), arena(1)))
        .elem(unary(RELU_CODE, arena(1), out(1)));
    assert_eq!(q.shape(), [(0, Some(2)), (2, Some(2))]);

    // A convolution that writes the outputs has no epilogue.
    let mut c = Program::default();
    c.convolution(vec![x(), weight(1)], out(0))
        .elem(unary(RELU_CODE, out(0), out(1)));
    assert_eq!(c.shape(), [(0, None), (1, None)]);
}

/// Step `k` of a run of elementwise steps from `src` to `dst`, cycling through operations.
fn run_step(k: usize, src: Range, dst: Range) -> Elem {
    match k % 4 {
        0 => binary(ADD, same(src), same(weight(1)), dst),
        1 => binary(MUL, scalar(1), same(src), dst),
        2 => unary(RELU_CODE, src, dst),
        _ => hard_sigmoid(0.2, 0.5, src, dst),
    }
}

#[test]
fn the_operation_limits_cut_a_chain_and_the_rest_is_a_chain_of_its_own() {
    assert_eq!(CHAIN_OPS, 14);
    assert_eq!(EPILOGUE_OPS, 8);
    // Twenty elementwise steps: x, a0 .. a18, out0.
    let run = |count: usize| {
        let mut p = Program::default();
        for k in 0..count {
            let src = if k == 0 { x() } else { arena(k as u64 - 1) };
            let dst = if k + 1 == count {
                out(0)
            } else {
                arena(k as u64)
            };
            p.elem(run_step(k, src, dst));
        }
        p
    };
    let p = run(20);
    assert_eq!(p.shape(), [(0, Some(14)), (14, Some(6))]);
    // The first chain writes the value the second reads.
    assert_eq!(p.chain_at(0).0.regs[14], Some(arena(13)));
    assert_eq!(p.chain_at(14).0.reads[0].range, arena(13));
    // One past the limit: the rest is a single operation, not worth a chain.
    assert_eq!(run(15).shape(), [(0, Some(14)), (14, None)]);
    assert_eq!(run(14).shape(), [(0, Some(14))]);

    // A convolution and twelve steps: an epilogue of eight, then a chain of four.
    let mut c = Program::default();
    c.convolution(vec![x(), weight(1)], arena(0));
    for k in 1..=12_usize {
        let dst = if k == 12 { out(0) } else { arena(k as u64) };
        c.elem(run_step(k, arena(k as u64 - 1), dst));
    }
    assert_eq!(c.shape(), [(0, Some(8)), (9, Some(4))]);
    assert_eq!(c.chain_at(0).0.regs[8], Some(arena(8)));
    assert_eq!(c.chain_at(9).0.reads[0].range, arena(8));
}

#[test]
fn hard_sigmoid_joins_a_chain_with_its_alpha_and_beta() {
    let (alpha, beta) = (1.0_f32 / 6.0, 0.5_f32);
    // The hard swish after an add: 0: a0 = x + w; 1: a1 = HardSigmoid a0; 2: out0 = a1 * a0.
    let mut p = Program::default();
    p.elem(binary(ADD, same(x()), same(weight(1)), arena(0)))
        .elem(hard_sigmoid(alpha, beta, arena(0), arena(1)))
        .elem(binary(MUL, same(arena(1)), same(arena(0)), out(0)));
    assert_eq!(p.shape(), [(0, Some(3))]);
    let (g, _) = p.chain_at(0);
    assert_eq!(g.ops[1].code, HARD_SIGMOID);
    assert_eq!(g.ops[1].params, [alpha.to_bits(), beta.to_bits()]);
    assert_eq!(
        g.ops[1].words(),
        [HARD_SIGMOID | 1 << 8, 0, alpha.to_bits(), beta.to_bits()]
    );
    assert!(g.ops[0].save);
    assert_eq!(side_mode(&g.ops[2]), Some(SAVED));

    // As a head: 0: a0 = HardSigmoid x; 1: out0 = a0 * x (x read from memory).
    let mut q = Program::default();
    q.elem(hard_sigmoid(alpha, beta, x(), arena(0)))
        .elem(binary(MUL, same(arena(0)), same(x()), out(0)));
    assert_eq!(q.shape(), [(0, Some(2))]);
    let (g, _) = q.chain_at(0);
    assert_eq!(g.ops[0].params, [alpha.to_bits(), beta.to_bits()]);
    assert_eq!(side_mode(&g.ops[1]), Some(SAME));

    // In a convolution's epilogue, the hard swish of its output holds the output back.
    let mut c = Program::default();
    c.convolution(vec![x(), weight(1)], arena(0))
        .elem(hard_sigmoid(alpha, beta, arena(0), arena(1)))
        .elem(binary(MUL, same(arena(1)), same(arena(0)), out(0)));
    assert_eq!(c.shape(), [(0, Some(2))]);
    let (g, _) = c.chain_at(0);
    assert!(g.save_head);
    assert_eq!(g.ops[0].code, HARD_SIGMOID);
    assert_eq!(side_mode(&g.ops[1]), Some(SAVED));
}

/// `g_map` words for operand `a` (home words 2/3, strides from 17) over the result `extents`.
fn map_words(extents: &[u32], strides: &[u32]) -> [u32; WORDS] {
    let mut words = [0_u32; WORDS];
    words[2] = 2;
    words[3] = 64;
    words[6] = extents.len() as u32;
    words[9..9 + extents.len()].copy_from_slice(extents);
    words[17..17 + strides.len()].copy_from_slice(strides);
    words
}

fn mode_of(extents: &[u32], strides: &[u32], total: u32) -> Option<(u32, u32, u32, u64)> {
    operand(&map_words(extents, strides), 17, 2, total).map(|o| {
        assert_eq!((o.home.space, o.home.offset), (2, 64));
        (o.mode, o.p1, o.p2, o.home.bytes)
    })
}

#[test]
fn a_row_major_operand_of_the_results_total_is_the_same_element_at_any_merged_rank() {
    // Row-major over the result's own extents and the same total: the same element, at any rank.
    for (extents, strides) in [
        (&[24][..], &[1][..]),
        (&[6, 4][..], &[4, 1][..]),
        (&[2, 3, 4][..], &[12, 4, 1][..]),
        (&[1, 2, 3, 4][..], &[24, 12, 4, 1][..]),
        (&[2, 1, 3, 1, 4][..], &[12, 12, 4, 4, 1][..]),
    ] {
        assert_eq!(
            mode_of(extents, strides, 24),
            Some((SAME, 0, 0, 96)),
            "{extents:?} {strides:?}"
        );
    }
    // Row-major but another total: not the same element (and no other indexing either).
    assert_eq!(mode_of(&[6, 4], &[4, 1], 48), None);
    assert_eq!(mode_of(&[2, 3, 4], &[12, 4, 1], 12), None);
    // Broadcasts: the periodic and per-channel sides, a scalar, and none of the same element.
    assert_eq!(mode_of(&[6, 4], &[0, 1], 24), Some((INNER, 4, 0, 16)));
    assert_eq!(mode_of(&[6, 4], &[1, 0], 24), Some((CHANNEL, 4, 6, 24)));
    assert_eq!(
        mode_of(&[2, 3, 4], &[0, 1, 0], 24),
        Some((CHANNEL, 4, 3, 12))
    );
    assert_eq!(mode_of(&[2, 3, 4], &[0, 0, 0], 24), Some((SCALAR, 0, 0, 4)));
    assert_eq!(mode_of(&[2, 3, 4], &[0, 4, 1], 24), None);
    assert_eq!(mode_of(&[2, 3, 4, 5], &[0, 20, 5, 1], 120), None);
    // Transposed: not the same element.
    assert_eq!(mode_of(&[4, 6], &[1, 4], 24), None);

    // A step whose operand is the previous result through a broadcast is no stream; a step of
    // another total does not join.
    let mut p = Program::default();
    p.elem(binary(ADD, same(x()), same(weight(1)), arena(0)));
    let mut g = p.grown(0, 1);
    let broadcast = Operand {
        mode: INNER,
        p1: 4,
        ..same(arena(0))
    };
    assert!(
        g.join(&binary(MUL, broadcast, same(weight(2)), arena(1)))
            .is_none()
    );
    let mut other_total = unary(RELU_CODE, arena(0), arena(1));
    other_total.total = N / 2;
    assert!(g.join(&other_total).is_none());
    assert!(g.join(&unary(RELU_CODE, arena(0), arena(1))).is_some());
}

/// The device check of the limits: a run cut at its limit runs as two chains and gives the bits
/// of its steps one by one.
mod device {
    use super::super::*;
    use crate::device::MetalDevice;
    use crate::device_tests::DEVICE;
    use crate::graph_engine::{GROUP_THREADS, step_block, step_dispatch};
    use std::sync::PoisonError;

    /// Deterministic floats of magnitudes 0.05 to 4, both signs.
    fn fill(seed: u32, count: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(0x9e37_79b9);
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let unit = (state >> 8) as f32 / 16_777_216.0 * 2.0 - 1.0;
                let scale = [0.05_f32, 0.3, 1.0, 4.0][(state & 3) as usize];
                let value = unit * scale;
                if value.abs() < 1e-3 { 0.5 } else { value }
            })
            .collect()
    }

    fn bytes_of(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Where the values of a run live: the weights' scalars and two same-shape sides, the
    /// convolution's filter and bias, an arena slot a step.
    struct Layout {
        total: u32,
        side0: u32,
        side1: u32,
        scalars: u32,
    }

    fn range(space: u32, offset: u32, total: u32) -> Range {
        Range {
            space,
            offset: u64::from(offset),
            bytes: u64::from(total) * 4,
        }
    }

    /// Elementwise step `k` from `src` to `dst` (space, byte offset): fourteen kinds in turn, the
    /// unary operators run by the chain kernel's own expressions among them.
    fn elementwise<'e>(
        engine: &'e GraphEngine,
        layout: &Layout,
        k: usize,
        src: (u32, u32),
        dst: (u32, u32),
    ) -> (Step<'e>, Access) {
        let total = layout.total;
        let mut words = [0_u32; WORDS];
        words[0] = dst.0;
        words[1] = dst.1;
        // (code, side: Some((space, offset, stride)), stream is a) or a unary code.
        let binary = move |code: u32, side: (u32, u32, u32), stream_is_a: bool| {
            let mut words = words;
            let (a, b) = if stream_is_a {
                ((src.0, src.1, 1), side)
            } else {
                (side, (src.0, src.1, 1))
            };
            words[2] = a.0;
            words[3] = a.1;
            words[4] = b.0;
            words[5] = b.1;
            words[6] = 1;
            words[7] = total;
            words[8] = code - 20;
            words[9] = total;
            words[17] = a.2;
            words[25] = b.2;
            words[44] = 1;
            let reads = [a, b]
                .iter()
                .map(|(space, offset, stride)| {
                    range(*space, *offset, if *stride == 0 { 1 } else { total })
                })
                .collect();
            (
                Step {
                    pipeline: &engine.map,
                    words,
                    threads: total as usize,
                },
                Access {
                    exact: true,
                    reads,
                    write: Some(range(dst.0, dst.1, total)),
                },
            )
        };
        let unary = move |code: u32, params: [f32; 2]| {
            let mut words = words;
            words[2] = src.0;
            words[3] = src.1;
            words[4] = total;
            words[5] = code;
            words[6] = params[0].to_bits();
            words[7] = params[1].to_bits();
            (
                Step {
                    pipeline: &engine.unary,
                    words,
                    threads: total as usize,
                },
                Access {
                    exact: true,
                    reads: vec![range(src.0, src.1, total)],
                    write: Some(range(dst.0, dst.1, total)),
                },
            )
        };
        let scalar = |n: u32| (2, layout.scalars + 4 * n, 0);
        match k % 14 {
            0 => binary(21, (2, layout.side0, 1), true),
            1 => binary(23, scalar(0), true),
            2 => unary(1, [0.0, 0.0]),
            3 => binary(22, (2, layout.side1, 1), false),
            4 => unary(3, [1.0 / 6.0, 0.5]),
            5 => binary(24, scalar(1), true),
            6 => unary(2, [0.0, 0.0]),
            7 => unary(7, [0.0, 0.0]),
            8 => binary(23, (2, layout.side0, 1), true),
            9 => unary(6, [0.0, 0.0]),
            10 => binary(21, scalar(2), false),
            11 => unary(12, [0.0, 0.0]),
            12 => binary(23, scalar(3), false),
            _ => unary(5, [0.0, 0.0]),
        }
    }

    /// Runs `steps` in order over one set of buffers and answers the outputs' first `total` floats.
    fn execute(
        device: &MetalDevice,
        steps: Vec<Step<'_>>,
        arena_bytes: usize,
        weights: &[u8],
        inputs: &[u8],
        total: usize,
    ) -> Vec<u32> {
        let mut set = vec![
            device.allocate(arena_bytes.max(16)).expect("arena"),
            device.allocate(total * 4).expect("outputs"),
            device.allocate(weights.len().max(16)).expect("weights"),
            device.allocate(inputs.len().max(16)).expect("inputs"),
            device.allocate(16).expect("geometry"),
        ];
        set[0].as_bytes_mut().fill(0);
        set[1].as_bytes_mut().fill(0xa5);
        set[2].as_bytes_mut()[..weights.len()].copy_from_slice(weights);
        set[3].as_bytes_mut()[..inputs.len()].copy_from_slice(inputs);
        let mut batch = device.batch(&mut set).expect("batch");
        for step in steps {
            let block = step_block(&step.words);
            let groups = step.threads.div_ceil(GROUP_THREADS).max(1);
            let pipeline = step.pipeline;
            batch
                .encode(move |set| step_dispatch(set, pipeline, block, groups))
                .expect("encode");
        }
        batch.finish().expect("finish");
        set[1].as_bytes()[..total * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    }

    fn same_bits(a: &[u32], b: &[u32]) -> Option<usize> {
        a.iter().zip(b).position(|(x, y)| {
            x != y && !(f32::from_bits(*x).is_nan() && f32::from_bits(*y).is_nan())
        })
    }

    #[test]
    fn a_chain_cut_at_its_limit_runs_as_two_chains_with_the_bits_of_its_steps() {
        let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
        let Ok(device) = MetalDevice::open_default() else {
            eprintln!("SKIPPED: no Metal device");
            return;
        };
        let engine = match GraphEngine::new(&device) {
            Ok(engine) => engine,
            Err(error) => {
                eprintln!("SKIPPED: the graph kernels did not compile on this device: {error:?}");
                return;
            }
        };
        // (n, c, h, w, m, cg, k, pad, elementwise steps after it, the labels wanted); n 0: no
        // convolution, a run of elementwise steps over c * h * w inputs.
        let cases: [([usize; 8], usize, [&str; 2]); 3] = [
            ([0, 1, 40, 160, 0, 0, 0, 0], 20, ["Chain14", "Chain6"]),
            ([1, 16, 20, 20, 16, 1, 3, 1], 12, ["Conv+Chain8", "Chain4"]),
            ([1, 32, 16, 16, 64, 32, 1, 0], 12, ["Conv+Chain8", "Chain4"]),
        ];
        for (index, ([n, c, h, wd, m, cg, k, pad], count, wanted)) in cases.into_iter().enumerate()
        {
            let has_convolution = n != 0;
            let (ho, wo) = (h + 2 * pad - k.max(1) + 1, wd + 2 * pad - k.max(1) + 1);
            let total = if has_convolution {
                n * m * ho * wo
            } else {
                c * h * wd
            };
            let inputs_f = fill(
                10 + index as u32,
                if has_convolution {
                    n * c * h * wd
                } else {
                    total
                },
            );
            let filter = fill(20 + index as u32, m * cg * k * k);
            let mut weights_f = filter.clone();
            let bias_at = weights_f.len();
            weights_f.extend(fill(30 + index as u32, m));
            let side0 = weights_f.len();
            weights_f.extend(fill(40 + index as u32, total));
            let side1 = weights_f.len();
            weights_f.extend(fill(50 + index as u32, total));
            let scalars = weights_f.len();
            weights_f.extend([1.25_f32, -0.375, 0.625, -2.5]);
            let layout = Layout {
                total: total as u32,
                side0: (side0 * 4) as u32,
                side1: (side1 * 4) as u32,
                scalars: (scalars * 4) as u32,
            };
            let slot = |s: usize| (0_u32, (s * total * 4) as u32);
            let build = || {
                let mut steps = Vec::new();
                let mut access = Vec::new();
                let mut labels = Vec::new();
                let mut previous = (3_u32, 0_u32);
                if has_convolution {
                    let mut words = [0_u32; WORDS];
                    for (at, v) in [
                        (9, n),
                        (10, c),
                        (11, h),
                        (12, wd),
                        (13, m),
                        (14, cg),
                        (15, k),
                        (16, k),
                        (17, ho),
                        (18, wo),
                        (19, 1),
                        (20, 1),
                        (21, pad),
                        (22, pad),
                        (23, 1),
                        (24, 1),
                        (25, m / (c / cg)),
                        (26, total),
                    ] {
                        words[at] = v as u32;
                    }
                    (words[0], words[1]) = slot(0);
                    words[2] = 3;
                    words[4] = 2;
                    words[6] = 2;
                    words[7] = (bias_at * 4) as u32;
                    words[8] = 1;
                    let step = engine.conv_step(words).expect("a convolution step");
                    assert!(
                        engine.chained(step.pipeline).is_some(),
                        "case {index}: no epilogue kernel"
                    );
                    steps.push(step);
                    access.push(Access {
                        exact: true,
                        reads: vec![
                            range(3, 0, (n * c * h * wd) as u32),
                            range(2, 0, filter.len() as u32),
                            range(2, (bias_at * 4) as u32, m as u32),
                        ],
                        write: Some(range(0, slot(0).1, total as u32)),
                    });
                    labels.push("Conv".to_owned());
                    previous = slot(0);
                }
                for step in 0..count {
                    let dst = if step + 1 == count {
                        (1, 0)
                    } else {
                        slot(step + 1)
                    };
                    let (made, own) = elementwise(&engine, &layout, step, previous, dst);
                    steps.push(made);
                    access.push(own);
                    labels.push("Elementwise".to_owned());
                    previous = dst;
                }
                (steps, access, labels)
            };
            let arena_bytes = (count + 1) * total * 4;
            let weights = bytes_of(&weights_f);
            let inputs = bytes_of(&inputs_f);
            let (steps, _, _) = build();
            let plain = execute(&device, steps, arena_bytes, &weights, &inputs, total);
            let (steps, access, labels) = build();
            let (fused, fused_labels) = fuse_elementwise(&engine, steps, access, labels);
            assert_eq!(fused_labels, wanted, "case {index}");
            assert_eq!(fused.len(), 2, "case {index}");
            let got = execute(&device, fused, arena_bytes, &weights, &inputs, total);
            assert!(
                same_bits(&plain, &got).is_none(),
                "case {index}: the two chains differ from the steps one by one at {:?}",
                same_bits(&plain, &got).map(|at| (at, plain[at], got[at]))
            );
        }
        eprintln!(
            "graph chain limits: a run of 20 elementwise steps (Chain14 + Chain6) and two convolutions with 12 (Conv+Chain8 + Chain4) give the bits of their steps one by one"
        );
    }
}
