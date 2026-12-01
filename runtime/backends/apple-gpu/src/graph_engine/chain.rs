// =============================================================================
// File: chain.rs
// Description: The words of an elementwise chain of a Metal graph program in one dispatch: Add, Sub, Mul and Div with a stream operand and a scalar, same-shape or periodic one (or a result the chain held back), HardSigmoid, Clip and the parameterless unary operators; a chain that follows a convolution runs in that convolution's epilogue. Which dispatches run as one is the load's (the shared `group_steps`).
// Example: let made = chain::group_step(engine, &members, None).ok_or_else(|| invalid("a group the chain kernels do not run"))?;
// =============================================================================

//! **A chain is one thread an element running its operations in order**, each the expression the
//! operator's own kernel runs, so the result is bit for bit the one the dispatches gave. Which
//! dispatches run as one is decided once, at the load, by `tenta_schedule::graph::group_steps`
//! (`graph_host::plan_graph_list`): this module writes the words of a group the load decided, from
//! its members' own dispatches at the request's shape. A member's stream is the member before it
//! (the same elements, in order). Its other operand is read from memory, or, when it is the result
//! of an earlier member, from the one register a chain holds back (`SAVED`: the hard swish reads
//! its sum twice). The results between are never written, and the plan gives them no place.
//!
//! **A chain after a convolution is its epilogue** (the `_chained` kernels of `g_conv_tiled`,
//! `g_conv_row`, `g_conv_pw`, `g_conv_mu` and `g_conv_mu_s2`, chosen by the program alone; and so after the MatMul of
//! one row, `g_matmul_row`, a classifier's head with its bias and activation): the output value
//! the convolution holds, its bias added as before, is the chain's stream, and only the chain's
//! final result is stored. The convolution's sum is untouched, so its bits are the plain kernel's,
//! and every chain operation is the chain kernel's own. The tile a convolution takes follows its
//! total output count (`conv_tile`), so a batch can move a convolution from one tile to another, each
//! with its epilogue; the bits are equal either way
//! because every tile's sum is the same bits (the tile tests of `device_tests.rs`), every epilogue is
//! that sum then the chain's operations (`graph_chain_tests.rs`, each tile and each element of a
//! batch) and the separate chain kernel is those operations too (same file).

use super::{ChainShape, FIXED_CHAIN_WORDS, GraphEngine, Step, WORDS};
use crate::device::MetalPipeline;
use crate::graph_host::{
    CHAIN_OPS, ChainMember, ChainOpKind, ChainSide, EPILOGUE_OPS, SIDE_CHANNEL, SIDE_INNER,
    SIDE_SAME, SIDE_SCALAR, chain_plan,
};
use tenta_schedule::graph::GroupSource;

/// Where a value lies: one of the four spaces and the byte offset in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ValuePlace {
    pub(super) space: u32,
    pub(super) offset: u32,
}

/// The offset the run names a value by that its group never stores: no word of a dispatch carries it.
pub(super) const UNSTORED: u32 = u32::MAX;

impl ValuePlace {
    fn stored(self) -> bool {
        self.offset != UNSTORED
    }
}

/// The value the chain held back (no memory read): the mode after the load's four.
const SAVED: u32 = 4;

/// The unary code of HardSigmoid (its alpha and beta ride in the operation's two parameters).
const HARD_SIGMOID: u32 = 3;
/// The unary code of Clip: its bounds ride in the operation's two parameters, a missing one as an infinity (no value is
/// below minus infinity or above plus infinity, so the bound changes nothing, as `g_unary`'s absent bound).
const CLIP: u32 = 13;
/// Bit of an operation word: hold the result back after this operation.
const SAVE_AFTER: u32 = 1 << 15;
/// The bits of an operation word that name its operand's space.
const SIDE_SPACE: u32 = 3 << 12;
/// Bit of a chain's head word: hold the stream's first value back.
const SAVE_HEAD: u32 = 1 << 8;

/// The consecutive elements a thread of `g_chain` runs (the kernel's `CHAIN_RUN`, held to this one by `the_chain_kernel_runs_the_elements_a_thread_the_host_counts`).
pub(super) const CHAIN_RUN: usize = 4;
/// Where a chain's block of words starts in `g_chain` and in a convolution's words; each holds four
/// words an operation after the head word, as many operations as the load's predicate counts.
pub(super) const CHAIN_BASE: usize = 6;
pub(super) const EPILOGUE_BASE: usize = 31;
const _: () = assert!(CHAIN_OPS == (WORDS - CHAIN_BASE - 1) / 4);
const _: () = assert!(EPILOGUE_OPS == (WORDS - EPILOGUE_BASE - 1) / 4);

#[derive(Clone, Copy, Debug)]
struct Operand {
    home: ValuePlace,
    mode: u32,
    p1: u32,
    p2: u32,
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Unary {
        code: u32,
        src: Operand,
        params: [u32; 2],
    },
    Binary {
        code: u32,
        a: Operand,
        b: Operand,
    },
}

#[derive(Clone, Copy, Debug)]
struct Elem {
    dst: ValuePlace,
    total: u32,
    kind: Kind,
}

/// One operation of a chain once its stream is known.
#[derive(Clone, Copy, Debug)]
struct Op {
    code: u32,
    stream_is_a: bool,
    side: Option<Operand>,
    params: [u32; 2],
    save: bool,
}

impl Op {
    fn words(&self) -> [u32; 4] {
        let mut out = [0_u32; 4];
        out[0] =
            self.code | (u32::from(self.stream_is_a) << 8) | if self.save { SAVE_AFTER } else { 0 };
        match self.side {
            Some(side) => {
                out[0] |= (side.mode << 9) | (side.home.space << 12);
                out[1] = side.home.offset;
                out[2] = side.p1;
                out[3] = side.p2;
            }
            None => {
                out[2] = self.params[0];
                out[3] = self.params[1];
            }
        }
        out
    }
}

/// How a chain reads the operand of a `g_map` dispatch whose strides start at word `strides` and
/// whose home is at word `home`: the modes of `graph_host::side_modes`, with their periods.
fn operand(words: &[u32; WORDS], strides: usize, home: usize, total: u32) -> Option<Operand> {
    let rank = words[6] as usize;
    let extents = &words[9..9 + rank];
    let steps = &words[strides..strides + rank];
    let with = |mode, p1, p2| Operand {
        home: ValuePlace {
            space: words[home],
            offset: words[home + 1],
        },
        mode,
        p1,
        p2,
    };
    // Row-major over the result's own extents: the same element.
    let mut inner = 1_u64;
    let row_major = (0..rank).rev().all(|axis| {
        let same = u64::from(steps[axis]) == inner;
        inner *= u64::from(extents[axis]);
        same
    });
    if row_major && inner == u64::from(total) {
        return Some(with(SIDE_SAME, 0, 0));
    }
    match (rank, steps, extents) {
        (_, s, _) if s.iter().all(|s| *s == 0) => Some(with(SIDE_SCALAR, 0, 0)),
        (2, [0, 1], [_, e1]) => Some(with(SIDE_INNER, *e1, 0)),
        (2, [1, 0], [e0, e1]) => Some(with(SIDE_CHANNEL, *e1, *e0)),
        (3, [0, 1, 0], [_, e1, e2]) => Some(with(SIDE_CHANNEL, *e2, *e1)),
        _ => None,
    }
}

fn classify(engine: &GraphEngine, step: &Step<'_>) -> Option<Elem> {
    let words = &step.words;
    let dst = ValuePlace {
        space: words[0],
        offset: words[1],
    };
    if std::ptr::eq(step.pipeline, &engine.unary) {
        let code = words[5];
        if !matches!(code, 1..=13) {
            return None;
        }
        return Some(Elem {
            dst,
            total: words[4],
            kind: Kind::Unary {
                code,
                src: Operand {
                    home: ValuePlace {
                        space: words[2],
                        offset: words[3],
                    },
                    mode: SIDE_SAME,
                    p1: 0,
                    p2: 0,
                },
                params: match code {
                    HARD_SIGMOID => [words[6], words[7]],
                    CLIP => [
                        if words[8] & 1 != 0 {
                            words[6]
                        } else {
                            f32::NEG_INFINITY.to_bits()
                        },
                        if words[8] & 2 != 0 {
                            words[7]
                        } else {
                            f32::INFINITY.to_bits()
                        },
                    ],
                    _ => [0, 0],
                },
            },
        });
    }
    if std::ptr::eq(step.pipeline, &engine.map)
        && words[44] == 1
        && words[42] == 0
        && words[41] == 0
        && (1..=4).contains(&words[8])
    {
        let total = words[7];
        return Some(Elem {
            dst,
            total,
            kind: Kind::Binary {
                code: 20 + words[8],
                a: operand(words, 17, 2, total)?,
                b: operand(words, 25, 4, total)?,
            },
        });
    }
    None
}

/// A group as one dispatch, and what it is for a profile's label.
pub(super) struct GroupDispatch<'e> {
    pub(super) step: Step<'e>,
    /// The group's first member is a convolution and the rest is its epilogue.
    pub(super) epilogue: bool,
    /// The elementwise operations it runs.
    pub(super) operations: usize,
}

/// **The one dispatch of a group the load decided** (`graph_host::plan_graph_list`), from its
/// members' own dispatches at the request's shape, each with its operands as the load named them.
/// The dispatches name a value the group does not store by [`UNSTORED`]; none of that reaches the
/// answer's words. `None` where the chain kernels run no such group at this shape: the load judged
/// the group at the bounds of every symbol, so that is a request the load's plan does not hold,
/// and the caller's refusal.
pub(super) fn group_step<'e>(
    engine: &'e GraphEngine,
    members: &[(Step<'e>, &[GroupSource])],
    wanted: Option<&std::cell::RefCell<Vec<(&'e MetalPipeline, ChainShape)>>>,
) -> Option<GroupDispatch<'e>> {
    let (head, _) = members.first()?;
    let chained = engine.chained(head.pipeline);
    let first = usize::from(chained.is_some());
    let elems: Vec<Elem> = members[first..]
        .iter()
        .map(|(step, _)| classify(engine, step))
        .collect::<Option<_>>()?;
    let ops: Vec<ChainMember> = elems
        .iter()
        .zip(&members[first..])
        .map(|(elem, (_, operands))| match elem.kind {
            Kind::Unary { src, .. } => ChainMember {
                kind: ChainOpKind::Unary,
                operands: operands.to_vec(),
                modes: [Some(src.mode), None],
            },
            Kind::Binary { a, b, .. } => ChainMember {
                kind: ChainOpKind::Binary,
                operands: operands.to_vec(),
                modes: [Some(a.mode), Some(b.mode)],
            },
        })
        .collect();
    let plan = chain_plan(chained.is_some(), &ops)?;
    // the MatMul of one row names its output count at word 11 and reads its two operands at 2/3 and 4/5; a
    // convolution names its count at word 26 and reads its input, filter and bias at 2/3, 4/5 and 6/7 (8: a bias)
    let row_product = std::ptr::eq(head.pipeline, &engine.matmul_row);
    let total = match chained {
        Some(_) if row_product => head.words[11],
        Some(_) => head.words[26],
        None => elems.first()?.total,
    };
    let last = elems.last()?.dst;
    if !last.stored() || elems.iter().any(|elem| elem.total != total) {
        return None;
    }
    // a head's operands (a convolution's input, filter and bias; a MatMul's two) are values in memory: none is one a
    // group does not store
    if chained.is_some()
        && (head.words[3] == UNSTORED
            || head.words[5] == UNSTORED
            || (!row_product && head.words[8] == 1 && head.words[7] == UNSTORED))
    {
        return None;
    }
    let (mut step, base) = match chained {
        Some(chained) => (
            Step {
                pipeline: chained,
                words: head.words,
                threads: head.threads,
            },
            EPILOGUE_BASE,
        ),
        None => {
            // the stream of a chain with no convolution is read from memory, element for element
            let source = match elems.first()?.kind {
                Kind::Unary { src, .. } => src,
                Kind::Binary { a, b, .. } => {
                    if plan.steps.first()?.stream_is_a {
                        a
                    } else {
                        b
                    }
                }
            };
            if source.mode != SIDE_SAME || !source.home.stored() {
                return None;
            }
            let mut words = [0_u32; WORDS];
            words[2] = source.home.space;
            words[3] = source.home.offset;
            words[4] = total;
            (
                Step {
                    pipeline: &engine.chain,
                    words,
                    threads: (total as usize).div_ceil(CHAIN_RUN),
                },
                CHAIN_BASE,
            )
        }
    };
    step.words[0] = last.space;
    step.words[1] = last.offset;
    step.words[base] = elems.len() as u32 | if plan.save_head { SAVE_HEAD } else { 0 };
    for (k, (elem, planned)) in elems.iter().zip(&plan.steps).enumerate() {
        let (code, params, other) = match elem.kind {
            Kind::Unary { code, params, .. } => (code, params, None),
            Kind::Binary { code, a, b } => {
                (code, [0, 0], Some(if planned.stream_is_a { b } else { a }))
            }
        };
        let side = match (planned.side, other) {
            (ChainSide::None, None) => None,
            (ChainSide::Memory, Some(other)) if other.home.stored() => Some(other),
            (ChainSide::Held, Some(_)) => Some(Operand {
                home: ValuePlace {
                    space: 0,
                    offset: 0,
                },
                mode: SAVED,
                p1: 0,
                p2: 0,
            }),
            _ => return None,
        };
        let at = base + 1 + 4 * k;
        step.words[at..at + 4].copy_from_slice(
            &Op {
                code,
                stream_is_a: planned.stream_is_a,
                side,
                params,
                save: planned.save,
            }
            .words(),
        );
    }
    let mut shape: ChainShape = [0; FIXED_CHAIN_WORDS];
    shape[0] = step.words[base];
    for k in 0..elems.len() {
        shape[1 + k] = step.words[base + 1 + 4 * k] & !SIDE_SPACE;
    }
    if chain_runs_on_its_own_pipeline(elems.len(), chained.is_some()) {
        step.pipeline = engine.fixed_chain(step.pipeline, shape, wanted);
    }
    Some(GroupDispatch {
        step,
        epilogue: chained.is_some(),
        operations: elems.len(),
    })
}

#[cfg(test)]
#[path = "chain_tests.rs"]
mod tests;

/// **Which chains run on a pipeline built for them** (a measured row of this backend): an epilogue of
/// at most four operations. The load builds them ([`super::GraphEngine::prepare`]); a run builds
/// none. On the Apple M5 Max (three calm rounds, device time a request) such chains take 1.7 to 5.6 %
/// off the detectors and HSEmotion with the OCR graphs within 0.5 %, where one for every chain made
/// PP-OCR's detection 4.2 % and its recognition 2.6 % slower (evidence/TF-P02-104,
/// apple-graphs-against-coreml-20261130.md, step 19). A function of the chain's own shape, so a row's
/// bits never depend on it (both pipelines run the same expressions).
pub(crate) fn chain_runs_on_its_own_pipeline(
    operations: usize,
    behind_a_convolution: bool,
) -> bool {
    behind_a_convolution && operations <= 4
}
