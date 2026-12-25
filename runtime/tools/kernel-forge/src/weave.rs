// =============================================================================
// File: weave.rs
// Description: Weaves a program's side work into the slots its main chain would wait in, such as the last sums of the row before, and keeps the loads in bundles.
// Example: weave.run(&mut out, main, vec![sums, decay]);
// =============================================================================

//! An instruction that needs the answer of another waits for it, so a chain of dependent steps leaves many of its slots
//! empty. The weaver walks the main chain and gives an empty slot to the first open side whose next instruction is ready.
//! Its clock only chooses the order: the hardware waits for a register by itself, so a wrong latency costs time and no
//! answer. The latencies are measured on an RDNA4 card with the wave's own clock ([`paid`]).
//!
//! A memory instruction is no filling for an empty slot. It leaves when every vector instruction before it is done, and the
//! vector instructions behind it wait again: 23 clocks for a lone one, 25 for sixteen in a row. So a program writes them as
//! an [`Item::Bundle`], best where its chain waits for an answer anyway.
//!
//! A side is open between the main chain's [`Item::Open`] and [`Item::Close`]. In between it shares no register with the
//! main chain or with another open side that either of them writes, which the weaver proves for every program it writes.

use crate::asm::{LoadQueue, Source};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Half clocks that an instruction takes from its wave, and that pass until its answer is there. A dual instruction reads up
/// to six registers and takes one and a half clocks at best, one that reads over the lanes two.
fn paid(line: &str) -> (u64, u64) {
    match line {
        _ if line.starts_with("s_") => (0, 0),
        _ if line.starts_with("v_exp") => (2, 20),
        _ if line.contains("_dpp ") => (4, 12),
        _ if line.starts_with("v_dual_") => (3, 10),
        _ => (2, 10),
    }
}

/// Half clocks of a bundle of `count` memory instructions, once the vector instructions before it are done.
fn bundled(count: usize) -> u64 {
    (3 * count as u64).max(28)
}

/// A memory instruction. A load has the name it is waited for by.
#[derive(Clone, Debug)]
pub(crate) enum MemoryLine {
    Load(String, String),
    Store(String),
}

impl MemoryLine {
    fn line(&self) -> &str {
        let (Self::Load(_, line) | Self::Store(line)) = self;
        line
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Item {
    Line(String),
    /// Scalar instructions that stay together, for they share `scc`.
    Block(Vec<String>),
    /// Memory instructions with nothing between them.
    Bundle(Vec<MemoryLine>),
    Wait(String),
    /// The side of this number may run from here on, and has run whole from there on.
    Open(usize),
    Close(usize),
}

/// The vector registers an instruction reads and writes.
#[derive(Clone, Debug, Default)]
struct Uses {
    reads: BTreeSet<u32>,
    writes: BTreeSet<u32>,
}

impl Uses {
    fn of(item: &Item) -> Self {
        let mut own = Self::default();
        match item {
            Item::Line(line) => own.add(line),
            Item::Bundle(all) => all.iter().for_each(|access| own.add(access.line())),
            Item::Block(lines) => lines.iter().for_each(|line| own.add(line)),
            _ => {}
        }
        own
    }

    fn add(&mut self, line: &str) {
        for half in line.split("::") {
            let half = half.trim();
            let (name, rest) = half.split_once(' ').unwrap_or((half, ""));
            let named: Vec<_> = rest.split(',').map(vectors).collect();
            let stores = name.starts_with("global_store");
            for (at, own) in named.into_iter().enumerate() {
                if at == 0 && !stores {
                    if name.contains("fmac") {
                        self.reads.extend(own.clone());
                    }
                    self.writes.extend(own);
                } else {
                    self.reads.extend(own);
                }
            }
        }
    }

    fn meets(&self, other: &Self) -> bool {
        !self.writes.is_disjoint(&other.reads)
            || !self.writes.is_disjoint(&other.writes)
            || !self.reads.is_disjoint(&other.writes)
    }
}

/// The vector registers an operand names: `v7`, or `v[8:11]` with what stands behind it.
fn vectors(operand: &str) -> std::ops::Range<u32> {
    let word = operand.split_whitespace().next().unwrap_or_default();
    let number = |own: &str| own.parse::<u32>().ok();
    let named = word.strip_prefix('v').and_then(|own| {
        if let Some(pair) = own.strip_prefix('[') {
            let (first, last) = pair.trim_end_matches(']').split_once(':')?;
            return Some(number(first)?..number(last)? + 1);
        }
        number(own).map(|own| own..own + 1)
    });
    named.unwrap_or(0..0)
}

/// The weaver's clock and the loads in flight, which outlive one row.
#[derive(Clone, Debug, Default)]
pub(crate) struct Weave {
    pub(crate) loads: LoadQueue,
    /// In half clocks.
    clock: u64,
    ready: BTreeMap<u32, u64>,
}

impl Weave {
    /// Writes the main chain with its sides woven in.
    ///
    /// # Panics
    /// Where a side shares a register with what it may run beside, a scalar or a memory instruction stands alone, or a side
    /// is left open.
    pub(crate) fn run(&mut self, out: &mut Source, main: Vec<Item>, sides: Vec<Vec<Item>>) {
        prove(&main, &sides);
        let mut main = VecDeque::from(main);
        let mut sides: Vec<_> = sides.into_iter().map(VecDeque::from).collect();
        let mut open: Vec<usize> = Vec::new();
        loop {
            while let Some(Item::Open(side)) = main.front() {
                open.push(*side);
                main.pop_front();
            }
            if let Some(Item::Close(side)) = main.front()
                && sides[*side].is_empty()
            {
                open.retain(|own| own != side);
                main.pop_front();
                continue;
            }
            let next = if main.front().is_some_and(|item| self.is_ready(item)) {
                main.pop_front()
            } else {
                let ready = |side: &&usize| {
                    sides[**side]
                        .front()
                        .is_some_and(|item| self.is_ready(item))
                };
                let side = open.iter().find(ready).copied();
                side.and_then(|side| sides[side].pop_front())
            };
            if let Some(item) = next {
                self.issue(out, item);
            } else if main.is_empty() && open.iter().all(|side| sides[*side].is_empty()) {
                break;
            } else {
                self.clock += 1;
            }
        }
        assert!(open.is_empty(), "a side is left open");
    }

    fn is_ready(&self, item: &Item) -> bool {
        if matches!(item, Item::Close(_)) {
            return false;
        }
        let uses = Uses::of(item);
        let mut all = uses.reads.iter().chain(&uses.writes);
        all.all(|own| self.ready.get(own).is_none_or(|at| *at <= self.clock))
    }

    fn issue(&mut self, out: &mut Source, item: Item) {
        let uses = Uses::of(&item);
        match item {
            Item::Line(line) => {
                out.line(&line);
                let (own, latency) = paid(&line);
                for register in uses.writes {
                    self.ready.insert(register, self.clock + latency);
                }
                self.clock += own;
            }
            Item::Block(lines) => lines.iter().for_each(|line| out.line(line)),
            Item::Bundle(all) => {
                for access in &all {
                    if let MemoryLine::Load(name, _) = access {
                        self.loads.issue(name, 1);
                    }
                    out.line(access.line());
                }
                let done = self.ready.values().copied().max().unwrap_or(0);
                self.clock = self.clock.max(done) + bundled(all.len());
            }
            Item::Wait(name) => self.loads.wait(out, &name),
            Item::Open(_) | Item::Close(_) => {
                unreachable!("the main chain's marks are taken before")
            }
        }
    }
}

/// Every side against what it may run beside.
fn prove(main: &[Item], sides: &[Vec<Item>]) {
    let astray = |item: &Item| match item {
        Item::Line(line) => !line.starts_with("v_"),
        Item::Block(lines) => lines.iter().any(|line| !line.starts_with("s_")),
        _ => false,
    };
    assert!(
        !main.iter().chain(sides.iter().flatten()).any(astray),
        "a scalar instruction stands outside a block, or a memory instruction outside a bundle"
    );
    let all = |items: &[Item]| {
        let mut own = Uses::default();
        for item in items {
            let uses = Uses::of(item);
            own.reads.extend(uses.reads);
            own.writes.extend(uses.writes);
        }
        own
    };
    let place = |mark: fn(&Item) -> Option<usize>, side: usize| {
        let found = main.iter().position(|item| mark(item) == Some(side));
        found.unwrap_or_else(|| panic!("side {side} is not opened and closed"))
    };
    let opened = |item: &Item| {
        if let Item::Open(side) = item {
            Some(*side)
        } else {
            None
        }
    };
    let closed = |item: &Item| {
        if let Item::Close(side) = item {
            Some(*side)
        } else {
            None
        }
    };
    let spans: Vec<_> = (0..sides.len())
        .map(|side| (place(opened, side), place(closed, side), all(&sides[side])))
        .collect();
    for (at, (open, close, uses)) in spans.iter().enumerate() {
        assert!(
            !uses.meets(&all(&main[*open..*close])),
            "side {at} meets the main chain"
        );
        for (other, (from, to, theirs)) in spans.iter().enumerate().skip(at + 1) {
            let apart = close <= from || to <= open;
            assert!(apart || !uses.meets(theirs), "sides {at} and {other} meet");
        }
    }
}
