// =============================================================================
// File: chain.rs
// Description: Elementwise chains of a Metal graph program in one dispatch: Add, Sub, Mul and Div with a stream operand and a scalar, same-shape or periodic one (or a result the chain held back), HardSigmoid and the parameterless unary operators; a chain that follows a register-tiled or matrix-unit convolution runs in that convolution's epilogue.
// Example: let (steps, labels) = chain::fuse_elementwise(engine, steps, access, labels);
// =============================================================================

//! **A chain is one thread an element running its operations in order**, each the expression the
//! operator's own kernel runs, so the result is bit for bit the one the dispatches gave. A step
//! joins the chain when it is an elementwise step of the shapes below and one of its operands is
//! the previous step's result (the same elements, in order). The other operand is read from memory,
//! or, when it is the result of an earlier step of the chain, from the one register a chain holds
//! back (`SAVED`: the hard swish reads its sum twice). A chain is grown as far as steps join it and
//! cut back to the longest prefix whose intermediate results nothing outside it reads and whose
//! final write lands on no byte a thread of the chain still reads (except the element it reads
//! itself). The intermediate results are never written.
//!
//! **A chain after a convolution is its epilogue** (the `_chained` kernels of `g_conv_tiled`,
//! `g_conv_pw`, `g_conv_mu` and `g_conv_mu_s2`, chosen by the program alone): the output value
//! the convolution holds, its bias added as before, is the chain's stream, and only the chain's
//! final result is stored. The convolution's sum is untouched, so its bits are the plain kernel's,
//! and every chain operation is the chain kernel's own. The tile a convolution takes follows its
//! total output count (`conv_tile`), so a batch can move a convolution from a tile with an epilogue to
//! the 32-value tile without one, whose chain then runs on its own; the bits are equal either way
//! because every tile's sum is the same bits (the tile tests of `device_tests.rs`), every epilogue is
//! that sum then the chain's operations (`graph_chain_tests.rs`, each tile and each element of a
//! batch) and the separate chain kernel is those operations too (same file).

use super::{GraphEngine, Step, WORDS};
use crate::device::MetalPipeline;

/// A byte range of one of the four spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Range {
    pub(super) space: u32,
    pub(super) offset: u64,
    pub(super) bytes: u64,
}

impl Range {
    fn overlaps(self, other: Self) -> bool {
        self.space == other.space
            && self.offset < other.offset + other.bytes
            && other.offset < self.offset + self.bytes
    }
    fn covers(self, other: Self) -> bool {
        self.space == other.space
            && self.offset <= other.offset
            && other.offset + other.bytes <= self.offset + self.bytes
    }
}

/// What a step reads and writes, by value.
#[derive(Clone, Debug, Default)]
pub(super) struct Access {
    /// The step is the only one of its node and the ranges are exactly its own.
    pub(super) exact: bool,
    pub(super) reads: Vec<Range>,
    pub(super) write: Option<Range>,
}

/// The ways a side operand is indexed by the element number `i` of the result.
const SAME: u32 = 0;
const SCALAR: u32 = 1;
/// `i % p1`.
const INNER: u32 = 2;
/// `(i / p1) % p2`.
const CHANNEL: u32 = 3;
/// The value the chain held back (no memory read).
const SAVED: u32 = 4;

/// The unary code of HardSigmoid (its alpha and beta ride in the operation's two parameters).
const HARD_SIGMOID: u32 = 3;
/// Bit of an operation word: hold the result back after this operation.
const SAVE_AFTER: u32 = 1 << 15;
/// Bit of a chain's head word: hold the stream's first value back.
const SAVE_HEAD: u32 = 1 << 8;

/// Where a chain's block of words starts in `g_chain` and in a convolution's words, and how many
/// operations each holds (four words an operation after the head word).
pub(super) const CHAIN_BASE: usize = 6;
pub(super) const EPILOGUE_BASE: usize = 31;
const CHAIN_OPS: usize = (WORDS - CHAIN_BASE - 1) / 4;
const EPILOGUE_OPS: usize = (WORDS - EPILOGUE_BASE - 1) / 4;
// The load states a convolution's input as read by as many steps after it as an epilogue holds.
const _: () = assert!(EPILOGUE_OPS == crate::graph_host::EPILOGUE_STEPS);

#[derive(Clone, Copy, Debug)]
struct Operand {
    home: Range,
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
    dst: Range,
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
                out[1] = side.home.offset as u32;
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

fn operand(words: &[u32; WORDS], strides: usize, home: usize, total: u32) -> Option<Operand> {
    let rank = words[6] as usize;
    let extents = &words[9..9 + rank];
    let steps = &words[strides..strides + rank];
    let at = Range {
        space: words[home],
        offset: u64::from(words[home + 1]),
        bytes: 0,
    };
    let with = |mode, p1, p2, elements: u32| Operand {
        home: Range {
            bytes: u64::from(elements) * 4,
            ..at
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
        return Some(with(SAME, 0, 0, total));
    }
    match (rank, steps, extents) {
        (_, s, _) if s.iter().all(|s| *s == 0) => Some(with(SCALAR, 0, 0, 1)),
        (2, [0, 1], [_, e1]) => Some(with(INNER, *e1, 0, *e1)),
        (2, [1, 0], [e0, e1]) => Some(with(CHANNEL, *e1, *e0, *e0)),
        (3, [0, 1, 0], [_, e1, e2]) => Some(with(CHANNEL, *e2, *e1, *e1)),
        _ => None,
    }
}

fn classify(engine: &GraphEngine, step: &Step<'_>) -> Option<Elem> {
    let words = &step.words;
    let dst = Range {
        space: words[0],
        offset: u64::from(words[1]),
        bytes: 0,
    };
    if std::ptr::eq(step.pipeline, &engine.unary) {
        let code = words[5];
        if !matches!(code, 1..=12) {
            return None;
        }
        let total = words[4];
        let bytes = u64::from(total) * 4;
        return Some(Elem {
            dst: Range { bytes, ..dst },
            total,
            kind: Kind::Unary {
                code,
                src: Operand {
                    home: Range {
                        space: words[2],
                        offset: u64::from(words[3]),
                        bytes,
                    },
                    mode: SAME,
                    p1: 0,
                    p2: 0,
                },
                params: if code == HARD_SIGMOID {
                    [words[6], words[7]]
                } else {
                    [0, 0]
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
            dst: Range {
                bytes: u64::from(total) * 4,
                ..dst
            },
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

/// A convolution step that has a kernel with an epilogue chain: its output count and that kernel.
fn convolution<'e>(engine: &'e GraphEngine, step: &Step<'e>) -> Option<(u32, &'e MetalPipeline)> {
    engine
        .chained(step.pipeline)
        .map(|chained| (step.words[26], chained))
}

/// A memory read of a chain: which operation adds it and whether a thread reads only its own
/// element there (so the chain's final write may land on it).
#[derive(Clone, Copy)]
struct Read {
    op: usize,
    range: Range,
    own_element: bool,
}

/// A chain being grown from the step at `start`.
struct Grow {
    ops: Vec<Op>,
    save_head: bool,
    /// `regs[0]` the stream's first value (a memory read for an elementwise head: `None`; the
    /// convolution's output for a convolution head), `regs[k + 1]` the result of operation `k`.
    regs: Vec<Option<Range>>,
    reads: Vec<Read>,
    /// The register the held-back value is, and the last operation that reads it.
    saved: Option<usize>,
    last_saved_read: Option<usize>,
    total: u32,
    /// The step of operation 0.
    first: usize,
    /// The final result may land on no byte the step reads, not even a thread's own element (a
    /// matrix-unit convolution stores its sums over the destination before its epilogue reads them).
    strict: bool,
}

impl Grow {
    /// The operation `elem` adds when its stream is the last result, or `None`.
    fn join(&mut self, elem: &Elem) -> Option<Op> {
        let previous = (*self.regs.last()?)?;
        if elem.total != self.total || previous.space != 0 {
            return None;
        }
        let is_previous = |o: &Operand| o.mode == SAME && o.home == previous;
        let (stream_is_a, side, code, params) = match elem.kind {
            Kind::Unary { code, src, params } => {
                if !is_previous(&src) {
                    return None;
                }
                (true, None, code, params)
            }
            Kind::Binary { code, a, b } => {
                if is_previous(&a) {
                    (true, Some(b), code, [0, 0])
                } else if is_previous(&b) {
                    (false, Some(a), code, [0, 0])
                } else {
                    return None;
                }
            }
        };
        let op_index = self.ops.len();
        let side = match side {
            None => None,
            Some(side) => {
                // The latest register whose bytes the side touches must be exactly the side.
                let latest = self
                    .regs
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, r)| r.is_some_and(|r| r.overlaps(side.home)));
                match latest {
                    Some((index, r)) => {
                        if side.mode != SAME || *r != Some(side.home) {
                            return None;
                        }
                        // Hold that register back, unless a later one is held for an operation
                        // still to come before it would be overwritten.
                        if self.saved != Some(index) {
                            if self.saved.is_some_and(|s| s > index)
                                || self.last_saved_read.is_some_and(|p| p >= index)
                            {
                                return None;
                            }
                            if index == 0 {
                                self.save_head = true;
                            } else {
                                self.ops[index - 1].save = true;
                            }
                            self.saved = Some(index);
                        }
                        self.last_saved_read = Some(op_index);
                        Some(Operand {
                            home: Range {
                                space: 0,
                                offset: 0,
                                bytes: 0,
                            },
                            mode: SAVED,
                            p1: 0,
                            p2: 0,
                        })
                    }
                    None => {
                        self.reads.push(Read {
                            op: op_index,
                            range: side.home,
                            own_element: side.mode == SAME,
                        });
                        Some(side)
                    }
                }
            }
        };
        Some(Op {
            code,
            stream_is_a,
            side,
            params,
            save: false,
        })
    }

    /// Whether the chain's first `length` operations may run as one step.
    fn valid(&self, length: usize, access: &[Access]) -> bool {
        let Some(last) = self.regs[length] else {
            return false;
        };
        let after = self.first + length;
        // A result is dead when no later step reads a byte of it that no step in between wrote
        // again: what is left of it shrinks by every later write (an arena gives a dead value's
        // bytes to the next ones piece by piece), and a read counts only on what is left.
        let dead = |range: Range| {
            let mut left = vec![(range.offset, range.offset + range.bytes)];
            for later in &access[after..] {
                let reads_what_is_left = later.reads.iter().any(|read| {
                    read.space == range.space
                        && left
                            .iter()
                            .any(|(from, to)| read.offset < *to && *from < read.offset + read.bytes)
                });
                if reads_what_is_left {
                    return false;
                }
                if let Some(write) = later.write.filter(|w| w.space == range.space) {
                    let (cut_from, cut_to) = (write.offset, write.offset + write.bytes);
                    left = left
                        .into_iter()
                        .flat_map(|(from, to)| [(from, to.min(cut_from)), (from.max(cut_to), to)])
                        .filter(|(from, to)| from < to)
                        .collect();
                    if left.is_empty() {
                        return true;
                    }
                }
            }
            true
        };
        let intermediates_dead = self.regs[..length]
            .iter()
            .flatten()
            .all(|r| last.covers(*r) || dead(*r));
        let lands_on_a_read = self.reads.iter().filter(|r| r.op < length).any(|read| {
            read.range.overlaps(last) && !(read.own_element && !self.strict && read.range == last)
        });
        intermediates_dead && !lands_on_a_read
    }
}

/// A chain grown after the convolution at step `at`: its output is the stream's first value, and
/// every thread reads beyond its own element of the convolution's operands.
fn convolution_head(total: u32, access: &Access, at: usize) -> Grow {
    Grow {
        ops: Vec::new(),
        save_head: false,
        regs: vec![access.write],
        reads: access
            .reads
            .iter()
            .map(|range| Read {
                op: 0,
                range: *range,
                own_element: false,
            })
            .collect(),
        saved: None,
        last_saved_read: None,
        total,
        first: at + 1,
        strict: true,
    }
}

/// A chain grown from the elementwise step `head` at step `at`, its stream read element for element.
fn elementwise_head(head: &Elem, at: usize) -> Option<Grow> {
    let (stream, op) = match head.kind {
        Kind::Unary { code, src, params } => (
            src,
            Op {
                code,
                stream_is_a: true,
                side: None,
                params,
                save: false,
            },
        ),
        Kind::Binary { code, a, b } => {
            let (stream, side, stream_is_a) = if a.mode == SAME {
                (a, b, true)
            } else if b.mode == SAME {
                (b, a, false)
            } else {
                return None;
            };
            (
                stream,
                Op {
                    code,
                    stream_is_a,
                    side: Some(side),
                    params: [0, 0],
                    save: false,
                },
            )
        }
    };
    let mut reads = vec![Read {
        op: 0,
        range: stream.home,
        own_element: true,
    }];
    reads.extend(op.side.map(|s| Read {
        op: 0,
        range: s.home,
        own_element: s.mode == SAME,
    }));
    Some(Grow {
        ops: vec![op],
        save_head: false,
        regs: vec![None, Some(head.dst)],
        reads,
        saved: None,
        last_saved_read: None,
        total: head.total,
        first: at,
        strict: false,
    })
}

/// What the planner makes of the step at an index: the step as it is, or a chain of `length`
/// operations grown from it (the convolution's epilogue when the step is a convolution; it then
/// consumes the convolution and `length` steps after it, otherwise `length` steps).
enum Planned {
    Keep,
    Chain(Grow, usize),
}

/// The chains of a step list, without a device: `classes` and `convolutions` (a convolution's output
/// count) are parallel to `access`. Answers each place the walk stops at and what it makes of it,
/// in order.
fn plan(
    classes: &[Option<Elem>],
    convolutions: &[Option<u32>],
    access: &[Access],
) -> Vec<(usize, Planned)> {
    let mut planned = Vec::new();
    let mut i = 0;
    while i < classes.len() {
        // A convolution head (its output a register) or an elementwise head (its stream read).
        let grow = match (convolutions[i], classes[i].as_ref()) {
            (Some(total), _) => Some(convolution_head(total, &access[i], i)),
            (None, Some(head)) => elementwise_head(head, i),
            (None, None) => None,
        };
        let is_convolution = convolutions[i].is_some();
        let mut chain: Option<(Grow, usize)> = None;
        if let Some(mut g) = grow {
            let limit = if is_convolution {
                EPILOGUE_OPS
            } else {
                CHAIN_OPS
            };
            while g.ops.len() < limit {
                let j = g.first + g.ops.len();
                let Some(next) = classes.get(j).and_then(Option::as_ref) else {
                    break;
                };
                let Some(op) = g.join(next) else {
                    break;
                };
                g.ops.push(op);
                g.regs.push(Some(next.dst));
            }
            // An elementwise chain is worth a step only past one operation.
            let shortest = if is_convolution { 1 } else { 2 };
            if let Some(length) = (shortest..=g.ops.len())
                .rev()
                .find(|length| g.valid(*length, access))
            {
                chain = Some((g, length));
            }
        }
        match chain {
            Some((g, length)) => {
                planned.push((i, Planned::Chain(g, length)));
                i += if is_convolution { 1 + length } else { length };
            }
            None => {
                planned.push((i, Planned::Keep));
                i += 1;
            }
        }
    }
    planned
}

/// Fuses the elementwise runs of `steps`, and runs a chain after a convolution in its epilogue.
/// `access` and `labels` are parallel to `steps` (`labels` empty when the run is not profiled); the
/// answers are parallel to the new list.
pub(super) fn fuse_elementwise<'e>(
    engine: &'e GraphEngine,
    steps: Vec<Step<'e>>,
    access: Vec<Access>,
    labels: Vec<String>,
) -> (Vec<Step<'e>>, Vec<String>) {
    let classes: Vec<Option<Elem>> = steps
        .iter()
        .zip(&access)
        .map(|(s, a)| if a.exact { classify(engine, s) } else { None })
        .collect();
    let convolutions: Vec<Option<(u32, &'e MetalPipeline)>> = steps
        .iter()
        .zip(&access)
        .map(|(s, a)| {
            if a.exact {
                convolution(engine, s)
            } else {
                None
            }
        })
        .collect();
    let totals: Vec<Option<u32>> = convolutions
        .iter()
        .map(|c| c.map(|(total, _)| total))
        .collect();
    let profiled = !labels.is_empty();
    let mut fused: Vec<Step<'e>> = Vec::with_capacity(steps.len());
    let mut fused_labels = Vec::with_capacity(labels.len());
    let mut slots: Vec<Option<Step<'e>>> = steps.into_iter().map(Some).collect();
    for (i, planned) in plan(&classes, &totals, &access) {
        match planned {
            Planned::Chain(g, length) => {
                let last = g.regs[length].unwrap_or(Range {
                    space: 0,
                    offset: 0,
                    bytes: 0,
                });
                let ops = &g.ops[..length];
                let head = ops.len() as u32 | if g.save_head { SAVE_HEAD } else { 0 };
                let (mut step, base, consumed) = if let Some((_, chained)) = convolutions[i] {
                    let Some(mut step) = slots[i].take() else {
                        continue;
                    };
                    step.pipeline = chained;
                    (step, EPILOGUE_BASE, 1 + length)
                } else {
                    let mut words = [0_u32; WORDS];
                    let source = g.reads[0].range;
                    words[2] = source.space;
                    words[3] = source.offset as u32;
                    words[4] = g.total;
                    let step = Step {
                        pipeline: &engine.chain,
                        words,
                        threads: g.total as usize,
                    };
                    (step, CHAIN_BASE, length)
                };
                step.words[0] = last.space;
                step.words[1] = last.offset as u32;
                step.words[base] = head;
                for (k, op) in ops.iter().enumerate() {
                    let at = base + 1 + 4 * k;
                    step.words[at..at + 4].copy_from_slice(&op.words());
                }
                for slot in &mut slots[i..i + consumed] {
                    *slot = None;
                }
                if profiled {
                    fused_labels.push(if convolutions[i].is_some() {
                        format!("{}+Chain{length}", labels[i])
                    } else {
                        format!("Chain{length}")
                    });
                }
                fused.push(step);
            }
            Planned::Keep => {
                if let Some(step) = slots[i].take() {
                    fused.push(step);
                }
                if profiled {
                    fused_labels.push(labels[i].clone());
                }
            }
        }
    }
    (fused, fused_labels)
}

#[cfg(test)]
#[path = "chain_tests.rs"]
mod tests;
