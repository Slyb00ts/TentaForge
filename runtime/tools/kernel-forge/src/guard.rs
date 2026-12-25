// =============================================================================
// File: guard.rs
// Description: The scalar read guard of this target: `s_wait_alu` in front of every read of a scalar register that was
//              written again after a vector instruction had read its pair, inserted into every program as it is written.
// Example: let text = guard::guarded(&text);
// =============================================================================

//! AMD's "RDNA4" Instruction Set Architecture Reference Guide of 7 April 2025, section 5.7: once a vector instruction has
//! read any part of a pair of scalar registers (`s[0:1]`, `s[2:3]`, ..., `vcc`), a read of a value written later to any
//! part of that pair must be guarded. The guard depends on who wrote and who reads:
//!
//! | written by | read by | guard |
//! |---|---|---|
//! | the scalar unit | either unit | `s_wait_alu 0xfffe` |
//! | a vector instruction, `vcc` | a vector instruction | `s_wait_alu 0xfffd` |
//! | a vector instruction, any other | a vector instruction | `s_wait_alu 0xf1ff` |
//!
//! The pair stays watched to the end of the wave. The pass walks the program to a fixed point as LLVM's
//! `AMDGPUWaitSGPRHazards` does and puts one guard in front of the read; it takes none of that pass's shortcuts (a scalar
//! memory load counts as a guard there), because the guide names none. Whether a program is guarded is judged by another
//! walk, `tenta-backend-amd`'s `emitter::guard_tests`.
//!
//! The same walk refuses a program that names a register of a scalar load before an `s_wait_kmcnt 0x0` stands between the
//! two on every road: a read finds the old value there where the load has missed its cache, and a write is overwritten. A
//! load over a load is its author's own affair: a wave that has left a loop's work asks again for what it never reads.

use std::collections::BTreeMap;
use std::fmt::Write;

/// The scalar unit's writes have landed.
const SCALAR_WRITES: u32 = 0xfffe;
/// A vector instruction's writes to `vcc` have landed.
const VCC_WRITES: u32 = 0xfffd;
/// A vector instruction's writes to any other scalar register have landed.
const VECTOR_WRITES: u32 = 0xf1ff;
/// **The registers no vector instruction of the persistent program reads**, its driver and every body it calls: the
/// arguments' address, `s74` to `s89` and `s92` to `s105`. They stay unwatched where one goes over into the other.
pub const QUIET: Scalars = 0b11 | ((1 << 90) - (1 << 74)) | ((1 << 106) - (1 << 92));
/// `vcc_lo` as a bit of a [`Scalars`] set; `vcc_hi` is the next.
const VCC_LO: u32 = 106;
const VCC: Scalars = 0b11 << VCC_LO;
/// The scalar registers a program names and `vcc`, a bit each. `exec`, `m0` and `scc` need no guard.
type Scalars = u128;

/// What an instruction does to the scalar registers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Step {
    vector: bool,
    reads: Scalars,
    writes: Scalars,
    /// The counters an `s_wait_alu` waits for.
    waits: Option<u32>,
    /// The registers a scalar load writes when its answer comes, and whether every such answer is waited for.
    asks: Scalars,
    lands: bool,
    /// Every register the line names, a load's own destination left out.
    names: Scalars,
    flow: Flow,
}

/// Where the wave goes behind an instruction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum Flow {
    #[default]
    Next,
    Branch(String),
    Either(String),
    /// `s_call_b64`: to a label of this program, which comes back by `s_setpc_b64`.
    Call(String),
    /// `s_swappc_b64`: through another program's body.
    Through,
    /// `s_setpc_b64`: back to the caller.
    Return,
    End,
}

/// Which registers a wave has to be careful with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Watch {
    /// The pairs a vector instruction has read.
    read: Scalars,
    /// Their registers the scalar unit wrote since.
    scalar: Scalars,
    /// Their registers a vector instruction wrote since.
    vector: Scalars,
    /// The registers of scalar loads nobody has waited for.
    coming: Scalars,
}

impl Watch {
    fn join(self, other: Self) -> Self {
        Self {
            read: self.read | other.read,
            scalar: self.scalar | other.scalar,
            vector: self.vector | other.vector,
            coming: self.coming | other.coming,
        }
    }

    /// What lands behind an `s_wait_alu`.
    fn waited(&mut self, mask: u32) {
        if mask & !SCALAR_WRITES & 0xffff == 0 {
            self.scalar = 0;
        }
        if mask & !VCC_WRITES & 0xffff == 0 {
            self.vector &= !VCC;
        }
        if mask & !VECTOR_WRITES & 0xffff == 0 {
            self.vector &= VCC;
        }
    }

    /// The guard a read of `scalar` and `vector` needs, all counters set where none.
    fn guard(self, reads: Scalars, vector: bool) -> u32 {
        let mut mask = 0xffff;
        if reads & self.scalar != 0 {
            mask &= SCALAR_WRITES;
        }
        if vector && reads & self.vector & VCC != 0 {
            mask &= VCC_WRITES;
        }
        if vector && reads & self.vector & !VCC != 0 {
            mask &= VECTOR_WRITES;
        }
        mask
    }

    /// The guard in front of `step` and the state behind it.
    fn over(mut self, step: &Step) -> (u32, Self) {
        if let Some(mask) = step.waits {
            self.waited(mask);
            return (0xffff, self);
        }
        self.coming = if step.lands {
            0
        } else {
            self.coming | step.asks
        };
        // another program's body knows nothing of the writes still on their way, nor its caller of the body's
        let leaves = matches!(step.flow, Flow::Through | Flow::Return);
        let mask = if leaves {
            self.guard(Scalars::MAX, true)
        } else {
            self.guard(step.reads, step.vector)
        };
        self.waited(mask);
        if step.vector {
            self.read |= pairs(step.reads);
        }
        if step.flow == Flow::Through {
            self.read |= !QUIET;
        }
        let written = step.writes & self.read;
        let (own, other) = if step.vector {
            (&mut self.vector, &mut self.scalar)
        } else {
            (&mut self.scalar, &mut self.vector)
        };
        *own |= written;
        *other &= !step.writes;
        (mask, self)
    }
}

/// Both registers of every pair `registers` touches.
fn pairs(registers: Scalars) -> Scalars {
    const EVEN: Scalars = Scalars::MAX / 3;
    registers | (registers & EVEN) << 1 | registers >> 1 & EVEN
}

/// The scalar registers an operand names.
fn scalars(operand: &str) -> Scalars {
    let inner = operand.trim_matches(|own: char| "-|!() ".contains(own));
    let inner = ["abs(", "neg(", "sext("]
        .iter()
        .fold(inner, |own, sign| own.strip_prefix(sign).unwrap_or(own));
    match inner {
        "vcc" => return VCC,
        "vcc_lo" => return 1 << VCC_LO,
        "vcc_hi" => return 2 << VCC_LO,
        _ => {}
    }
    let Some(own) = inner.strip_prefix('s') else {
        return 0;
    };
    let range = own.strip_prefix('[').and_then(|own| own.strip_suffix(']'));
    let (first, last) = range.map_or((own, own), |own| own.split_once(':').unwrap_or((own, own)));
    let (Ok(first), Ok(last)) = (first.parse::<u32>(), last.parse::<u32>()) else {
        return 0;
    };
    (first..=last).fold(0, |all, own| all | 1 << own)
}

/// The operands of an instruction: split at the commas outside brackets, the modifiers behind the last one left out.
fn operands(rest: &str) -> Vec<&str> {
    let mut depth = 0;
    rest.split(|own| {
        match own {
            '[' | '(' => depth += 1,
            ']' | ')' => depth -= 1,
            _ => {}
        }
        own == ',' && depth == 0
    })
    .filter_map(|own| own.split_whitespace().next())
    .collect()
}

/// The scalar registers a line of a program reads by a vector instruction.
pub fn vector_reads(line: &str) -> Scalars {
    let code = code(line);
    if code.is_empty() || code.ends_with(':') || code.starts_with('.') {
        return 0;
    }
    let step = step(code);
    if step.vector { step.reads } else { 0 }
}

/// Every scalar register a line of a program names, `vcc` with them.
pub fn scalars_of(line: &str) -> Scalars {
    line.trim()
        .split_once(char::is_whitespace)
        .map_or(0, |(_, rest)| {
            operands(rest)
                .into_iter()
                .fold(0, |all, own| all | scalars(own))
        })
}

/// Scalar instructions that write no register, and those whose destination is read too.
const NO_DESTINATION: [&str; 18] = [
    "s_cmp",
    "s_bitcmp",
    "s_cbranch",
    "s_branch",
    "s_wait",
    "s_nop",
    "s_endpgm",
    "s_barrier",
    "s_clause",
    "s_delay",
    "s_sleep",
    "s_setreg",
    "s_denorm",
    "s_round",
    "s_setprio",
    "s_dcache",
    "s_icache",
    "s_code_end",
];
const READ_TOO: [&str; 5] = ["s_bitset", "s_cmov", "s_addk", "s_mulk", "s_bitreplicate"];
/// Vector instructions whose second operand is a scalar destination.
const CARRIES: [&str; 6] = [
    "v_add_co_",
    "v_sub_co_",
    "v_subrev_co_",
    "v_div_scale_",
    "v_mad_co_",
    "v_mad_u64",
];

/// What one half of a line does. A memory instruction reads its scalars by a road of its own: it is neither unit.
fn step(code: &str) -> Step {
    let (name, rest) = code.split_once(char::is_whitespace).unwrap_or((code, ""));
    let named = operands(rest);
    let all = |own: &[&str]| own.iter().fold(0, |all, own| all | scalars(own));
    let label = || named.last().copied().unwrap_or_default().to_owned();
    let mut step = Step::default();
    if matches!(name, "s_wait_alu" | "s_waitcnt_depctr") {
        let mask = named[0].trim_start_matches("0x");
        step.waits =
            Some(u32::from_str_radix(mask, 16).expect("a guard is written as hexadecimal"));
    } else if name.starts_with("v_") {
        step.vector = true;
        let split = if name.starts_with("v_cmpx") {
            0
        } else if CARRIES.iter().any(|own| name.starts_with(own)) {
            2
        } else {
            1
        };
        step.writes = all(&named[..split.min(named.len())]);
        step.reads = all(&named[split.min(named.len())..]);
        let takes_vcc = name.starts_with("v_div_fmas")
            || name.starts_with("v_dual_cndmask")
            || name.starts_with("v_cndmask") && named.len() == 3;
        if takes_vcc {
            step.reads |= VCC;
        }
    } else if name.starts_with("s_load") || name.starts_with("s_buffer_load") {
        // the memory's answer is waited for by its own counter
        step.asks = all(&named[..1]);
    } else if name.starts_with("s_prefetch") {
        // nothing comes back
    } else if name.starts_with("s_") {
        step.flow = match name {
            "s_branch" => Flow::Branch(label()),
            "s_call_b64" => Flow::Call(label()),
            "s_swappc_b64" => Flow::Through,
            "s_setpc_b64" => Flow::Return,
            "s_endpgm" => Flow::End,
            _ if name.starts_with("s_cbranch") => Flow::Either(label()),
            _ => Flow::Next,
        };
        if name.starts_with("s_cbranch_vcc") {
            step.reads = VCC;
        } else if !name.starts_with("s_cbranch") && name != "s_branch" {
            let none =
                name == "s_setpc_b64" || NO_DESTINATION.iter().any(|own| name.starts_with(own));
            let split = usize::from(!none).min(named.len());
            step.writes = all(&named[..split]);
            step.reads = all(&named[split..]);
            if READ_TOO.iter().any(|own| name.starts_with(own)) {
                step.reads |= step.writes;
            }
            if name.starts_with("s_movrels") {
                // the register is counted from the named one by `m0`
                step.reads = Scalars::MAX << step.reads.trailing_zeros();
            }
        }
    }
    step.lands = match name {
        "s_wait_kmcnt" => matches!(rest.trim(), "0" | "0x0"),
        "s_waitcnt" => rest.contains("lgkmcnt(0)"),
        _ => name == "s_wait_idle",
    };
    let own = usize::from(step.asks != 0);
    step.names = all(&named[own..]) | step.reads;
    step
}

/// The code of a line: what stands before its comment.
fn code(line: &str) -> &str {
    line.split("//").next().unwrap_or_default().trim()
}

/// A program's lines as the assembler reads them: every use of a macro is its body, whose lines keep their own numbers.
#[derive(Default)]
struct Unrolled<'t> {
    /// The macros by name: their parameters and the numbers of their bodies' lines.
    macros: BTreeMap<&'t str, (Vec<String>, Vec<usize>)>,
    lines: Vec<(usize, String)>,
}

impl<'t> Unrolled<'t> {
    fn of(text: &[&'t str]) -> Self {
        let mut own = Self::default();
        let mut at = 0;
        while at < text.len() {
            let line = code(text[at]);
            if let Some(head) = line.strip_prefix(".macro ") {
                let (name, rest) = head.split_once(' ').unwrap_or((head, ""));
                let mut named: Vec<_> = rest
                    .split(',')
                    .map(|own| format!("\\{}", own.trim()))
                    .collect();
                named.retain(|own| own.len() > 1);
                let body: Vec<_> = (at + 1..text.len())
                    .take_while(|&own| code(text[own]) != ".endm")
                    .collect();
                at += body.len() + 1;
                own.macros.insert(name, (named, body));
            } else {
                own.line(text, at, line);
            }
            at += 1;
        }
        own
    }

    fn line(&mut self, text: &[&'t str], at: usize, line: &str) {
        let (name, rest) = line.split_once(' ').unwrap_or((line, ""));
        let Some((named, body)) = self.macros.get(name).cloned() else {
            return self.lines.push((at, line.to_owned()));
        };
        // the longest name first, as one can begin another
        let mut given: Vec<_> = named.iter().zip(rest.split(',').map(str::trim)).collect();
        given.sort_by_key(|own| std::cmp::Reverse(own.0.len()));
        for own in body {
            let put =
                |line: String, (name, value): &(&String, &str)| line.replace(name.as_str(), value);
            self.line(
                text,
                own,
                &given.iter().fold(code(text[own]).to_owned(), put),
            );
        }
    }
}

/// `text` with a guard in front of every read that needs one. A program that is guarded already is answered as it is.
///
/// # Panics
///
/// Where a branch names a label the program does not have, or a line names a register of a scalar load that has not been
/// waited for.
pub fn guarded(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut labels = BTreeMap::new();
    let mut steps: Vec<(usize, Step)> = Vec::new();
    let mut repeats = Vec::new();
    for (at, code) in Unrolled::of(&lines).lines {
        if let Some(label) = code.strip_suffix(':') {
            labels.insert(label.to_owned(), steps.len());
        } else if code.starts_with(".rept") {
            repeats.push(at.to_string());
            labels.insert(at.to_string(), steps.len());
        } else if code == ".endr" {
            let again = Flow::Either(repeats.pop().expect("a repeat begins before it ends"));
            steps.push((
                at,
                Step {
                    flow: again,
                    ..Step::default()
                },
            ));
        } else if !code.is_empty() && !code.starts_with('.') {
            // a dual instruction reads and writes both halves at once
            let halves = code.split("::").map(|half| step(half.trim()));
            let both = halves.reduce(|own, other| Step {
                reads: own.reads | other.reads,
                writes: own.writes | other.writes,
                names: own.names | other.names,
                ..own
            });
            steps.push((at, both.expect("a line of code has a half")));
        }
    }
    let to = |label: &String| {
        *labels
            .get(label)
            .unwrap_or_else(|| panic!("no label {label}"))
    };
    let calls = |own: &(usize, (usize, Step))| matches!(own.1.1.flow, Flow::Call(_));
    let returns: Vec<usize> = steps
        .iter()
        .cloned()
        .enumerate()
        .filter(calls)
        .map(|own| own.0 + 1)
        .collect();
    let body = returns.is_empty() && steps.iter().any(|own| own.1.flow == Flow::Return);
    let through = steps.iter().any(|own| own.1.flow == Flow::Through);
    for (at, step) in steps.iter().filter(|own| own.1.vector) {
        assert!(
            !(body || through) || pairs(step.reads) & QUIET == 0,
            "a vector instruction reads a quiet register: {}",
            lines[*at]
        );
    }
    let mut watches: Vec<Option<Watch>> = vec![None; steps.len()];
    // a body another program calls is entered behind that program's vector reads
    let entry = Watch {
        read: if body { !QUIET } else { 0 },
        ..Watch::default()
    };
    // code no road reaches is walked too, as if it began the program
    let mut open: Vec<_> = (0..steps.len()).map(|at| (at, Watch::default())).collect();
    open.push((0, entry));
    while let Some((at, watch)) = open.pop() {
        let Some(own) = watches.get_mut(at) else {
            continue;
        };
        let joined = own.map_or(watch, |own| own.join(watch));
        if own.replace(joined) == Some(joined) {
            continue;
        }
        let step = &steps[at].1;
        let behind = joined.over(step).1;
        match &step.flow {
            Flow::Next | Flow::Through => open.push((at + 1, behind)),
            Flow::Branch(label) | Flow::Call(label) => open.push((to(label), behind)),
            Flow::Either(label) => open.extend([(to(label), behind), (at + 1, behind)]),
            Flow::Return => open.extend(returns.iter().map(|&own| (own, behind))),
            Flow::End => {}
        }
    }
    for ((at, step), watch) in steps.iter().zip(&watches) {
        let early = watch.map_or(0, |own| own.coming & step.names);
        assert!(
            early == 0,
            "a scalar load has not been waited for: line {}, {}, s{}",
            at + 1,
            lines[*at].trim(),
            early.trailing_zeros()
        );
    }
    // a macro's line is guarded for all its uses
    let mut guards = BTreeMap::new();
    for ((at, step), watch) in steps.iter().zip(&watches) {
        let mask = watch.map_or(0xffff, |own| own.over(step).0);
        if mask != 0xffff {
            *guards.entry(*at).or_insert(0xffff) &= mask;
        }
    }
    let mut out = String::with_capacity(text.len() + 32 * guards.len());
    for (at, line) in lines.iter().enumerate() {
        if let Some(mask) = guards.get(&at) {
            let _ = writeln!(out, "        s_wait_alu {mask:#x}");
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::guarded;

    /// The guards of `lines`, each with the line behind it.
    fn guards(lines: &[&str]) -> Vec<String> {
        let text = guarded(&(lines.join("\n") + "\n"));
        assert_eq!(guarded(&text), text, "a guarded program is left as it is");
        let lines: Vec<_> = text.lines().map(str::trim).collect();
        let guard = |own: &&[&str]| own[0].starts_with("s_wait_alu");
        lines
            .windows(2)
            .filter(guard)
            .map(|own| own.join(" | "))
            .collect()
    }

    /// **The guide's own example**, and the same program where no vector instruction read the pair.
    #[test]
    fn the_guides_example_is_guarded() {
        let own = [
            "v_mov_b32 v0, s1",
            "s_mov_b32 s0, 0x42",
            "s_mov_b32 s2, s0",
            "s_endpgm",
        ];
        assert_eq!(guards(&own), ["s_wait_alu 0xfffe | s_mov_b32 s2, s0"]);
        assert_eq!(guards(&own[1..]), [""; 0]);
    }

    /// **Who wrote and who reads decides the guard**: the scalar unit needs none behind a vector instruction's write.
    #[test]
    fn a_guard_names_the_writer() {
        let read = "v_cndmask_b32 v0, v1, v2, vcc_lo";
        let own = [read, "v_cmp_eq_u32 vcc_lo, v1, v2", read, "s_endpgm"];
        assert_eq!(guards(&own), [format!("s_wait_alu 0xfffd | {read}")]);
        let own = [
            "v_mov_b32 v0, s5",
            "v_readlane_b32 s4, v0, 1",
            "s_mov_b32 s9, s4",
            "v_mov_b32 v1, s4",
            "s_endpgm",
        ];
        assert_eq!(guards(&own), ["s_wait_alu 0xf1ff | v_mov_b32 v1, s4"]);
        // both at once are one guard
        let read = "v_cndmask_b32_e64 v0, 0, s4, vcc_lo";
        let own = [
            read,
            "s_mov_b32 s4, 1",
            "v_cmp_eq_u32 vcc_lo, v1, v2",
            read,
            "s_endpgm",
        ];
        assert_eq!(guards(&own), [format!("s_wait_alu 0xfffc | {read}")]);
    }

    /// **A scalar load is waited for on every road** before a line names one of its registers, by an index too.
    #[test]
    fn a_scalar_load_is_waited_for() {
        let load = "s_load_dwordx2 s[4:5], s[0:1], 0x0";
        let wait = "s_wait_kmcnt 0x0";
        for named in [
            "s_mov_b32 s5, 0",
            "v_mov_b32 v0, s4",
            "s_movrels_b32 s9, s2",
            "global_load_dword v1, v0, s[4:5]",
            "s_load_dword s6, s[4:5], 0x0",
        ] {
            let refused = |lines: &[&str]| {
                let text = lines.join("\n") + "\n";
                std::panic::catch_unwind(|| guarded(&text)).is_err()
            };
            assert!(refused(&[load, named, "s_endpgm"]), "{named}");
            assert!(!refused(&[load, wait, named, "s_endpgm"]), "{named}");
            let one_road = [
                load,
                "s_cbranch_scc1 .Lon",
                wait,
                ".Lon:",
                named,
                "s_endpgm",
            ];
            assert!(refused(&one_road), "{named} behind one road");
        }
        for free in ["s_mov_b32 s6, 0", "s_load_dword s5, s[0:1], 0x8"] {
            assert_eq!(guards(&[load, free, "s_endpgm"]), [""; 0], "{free}");
        }
    }

    /// **A pair stays watched around a loop**, and one guard serves the reads behind it.
    #[test]
    fn a_loops_counter_is_guarded_from_its_second_round_on() {
        let own = [
            "s_mov_b32 s4, 0",
            ".Lround:",
            "v_add_u32 v0, s4, v0",
            "s_add_u32 s4, s4, 1",
            "s_cmp_lt_u32 s4, 9",
            "s_cbranch_scc1 .Lround",
            "s_endpgm",
        ];
        assert_eq!(guards(&own), ["s_wait_alu 0xfffe | s_cmp_lt_u32 s4, 9"]);
    }

    /// **A macro's body is guarded for its second use**, where its first needs nothing.
    #[test]
    fn a_macro_is_guarded_for_every_use() {
        let own = [
            ".macro pick to, from",
            "v_cmp_lt_f32 vcc_lo, 0, \\from",
            "v_cndmask_b32 \\to, 0, \\from, vcc_lo",
            ".endm",
            "pick v0, v1",
            "pick v2, v3",
            "s_endpgm",
        ];
        let guard = "s_wait_alu 0xfffd | v_cndmask_b32 \\to, 0, \\from, vcc_lo";
        assert_eq!(guards(&own), [guard]);
        assert_eq!(guards(&[&own[..5], &own[6..]].concat()), [""; 0]);
    }

    /// **Nothing is on its way where another program's body begins or ends**, and a body is entered behind its caller's
    /// vector reads.
    #[test]
    fn a_body_takes_and_leaves_no_write_on_its_way() {
        let own = [
            "s_mov_b32 s4, 1",
            "s_mov_b32 s5, s4",
            "s_setpc_b64 s[102:103]",
        ];
        assert_eq!(
            guards(&own),
            [
                "s_wait_alu 0xfffe | s_mov_b32 s5, s4",
                "s_wait_alu 0xfffe | s_setpc_b64 s[102:103]"
            ]
        );
        let own = [
            "v_mov_b32 v0, s4",
            "s_mov_b32 s4, 1",
            "s_swappc_b64 s[102:103], s[86:87]",
            "s_mov_b32 s8, 1",
            "s_mov_b32 s9, s8",
            "s_endpgm",
        ];
        assert_eq!(
            guards(&own),
            [
                "s_wait_alu 0xfffe | s_swappc_b64 s[102:103], s[86:87]",
                "s_wait_alu 0xfffe | s_mov_b32 s9, s8"
            ]
        );
    }
}
