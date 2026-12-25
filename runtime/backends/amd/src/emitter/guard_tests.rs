// =============================================================================
// File: guard_tests.rs
// Description: No program reads a scalar register unguarded that was written again after a vector instruction had read its
//              pair (AMD's RDNA4 guide of 7 April 2025, section 5.7). The forge puts the guards in (`kernel-forge`'s
//              `guard`); this walk shares no code with it and goes the other way round, from each write to its reads.
// Example: cargo test -p tenta-backend-amd --features amd guard_tests
// =============================================================================

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

const VCC: usize = 106;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Unit {
    Scalar,
    Vector,
    Neither,
}

/// One instruction as the assembler reads it, with the numbers of those that can follow it.
struct Op {
    text: String,
    unit: Unit,
    reads: Vec<usize>,
    writes: Vec<usize>,
    follow: Vec<usize>,
    /// The wave leaves this program here, into or out of a body another program calls.
    leaves: bool,
}

/// The scalar registers of one operand: `s7`, `s[8:9]`, `vcc`, `vcc_lo`, a sign or bars around it.
fn named(operand: &str) -> Vec<usize> {
    let plain: String = operand.chars().filter(|own| !"-|".contains(*own)).collect();
    let digits = |own: &str| own.parse::<usize>().ok();
    match plain.as_str() {
        "vcc" => vec![VCC, VCC + 1],
        "vcc_lo" => vec![VCC],
        "vcc_hi" => vec![VCC + 1],
        own if own.starts_with("s[") => {
            let (first, last) = own[2..own.len() - 1].split_once(':').expect("a range");
            (digits(first).expect("a number")..=digits(last).expect("a number")).collect()
        }
        own => own.strip_prefix('s').and_then(digits).into_iter().collect(),
    }
}

/// An instruction's name and operands: brackets hold a comma, and what follows a blank behind the last is a modifier.
fn parts(text: &str) -> (String, Vec<String>) {
    let mut words = text.splitn(2, ' ');
    let name = words.next().unwrap_or_default().to_owned();
    let mut found = vec![String::new()];
    let mut inside = false;
    for own in words.next().unwrap_or_default().chars() {
        inside = own == '[' || inside && own != ']';
        if own == ',' && !inside {
            found.push(String::new());
        } else {
            found.last_mut().expect("one at least").push(own);
        }
    }
    let first = |own: &String| own.split_whitespace().next().unwrap_or_default().to_owned();
    (
        name,
        found
            .iter()
            .map(first)
            .filter(|own| !own.is_empty())
            .collect(),
    )
}

/// What the instruction `text` reads and writes.
fn op(text: &str) -> Op {
    let (name, operands) = parts(text);
    let unit = match name.as_str() {
        own if own.starts_with("v_") => Unit::Vector,
        own if own.starts_with("s_load") || own.starts_with("s_buffer") => Unit::Neither,
        own if own.starts_with("s_") => Unit::Scalar,
        _ => Unit::Neither,
    };
    let begins = |all: &[&str]| all.iter().any(|own| name.starts_with(own));
    let written = match unit {
        Unit::Neither => 0,
        // a compare, a lane read; a carry and a scaled divisor have theirs second
        Unit::Vector if begins(&["v_cmpx"]) => 0,
        Unit::Vector if name.contains("_co_") || begins(&["v_div_scale"]) => 2,
        Unit::Vector if begins(&["v_cmp", "v_readlane", "v_readfirstlane"]) => 1,
        Unit::Vector => {
            let own = operands.first().map(|own| named(own)).unwrap_or_default();
            assert!(
                own.is_empty(),
                "a vector instruction with a scalar answer nobody listed: {text}"
            );
            1
        }
        Unit::Scalar => usize::from(!begins(&[
            "s_cmp",
            "s_bitcmp",
            "s_cbranch",
            "s_branch",
            "s_wait",
            "s_barrier",
            "s_setpc",
            "s_setreg",
        ])),
    };
    let written = written.min(operands.len());
    let all = |own: &[String]| own.iter().flat_map(|own| named(own)).collect::<Vec<_>>();
    let (writes, mut reads) = (all(&operands[..written]), all(&operands[written..]));
    if begins(&["v_div_fmas", "s_cbranch_vcc"])
        || name.starts_with("v_cndmask") && operands.len() < 4
    {
        reads.extend([VCC, VCC + 1]);
    }
    if begins(&["s_bitset"]) {
        reads.extend(&writes);
    }
    if begins(&["s_movrel"]) {
        reads.extend(reads[0]..VCC);
    }
    let leaves = begins(&["s_swappc", "s_setpc"]);
    Op {
        text: text.to_owned(),
        unit,
        reads,
        writes,
        follow: Vec::new(),
        leaves,
    }
}

/// The lines the assembler sees: comments gone, macros put in.
fn assembled(source: &str) -> Vec<String> {
    let mut macros: HashMap<String, (Vec<String>, Vec<String>)> = HashMap::new();
    let mut open: Option<String> = None;
    let mut lines = Vec::new();
    // what is still to be read, the next line last
    let mut left: Vec<String> = source.lines().rev().map(str::to_owned).collect();
    while let Some(line) = left.pop() {
        let line = line
            .split("//")
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let (name, rest) = line.split_once(' ').unwrap_or((&line, ""));
        let given: Vec<String> = rest.split(',').map(|own| own.trim().to_owned()).collect();
        if name == ".macro" {
            let mut named = rest
                .split([' ', ','])
                .filter(|own| !own.is_empty())
                .map(str::to_owned);
            let own = named.next().expect("a macro has a name");
            macros.insert(own.clone(), (named.collect(), Vec::new()));
            open = Some(own);
        } else if name == ".endm" {
            open = None;
        } else if let Some(own) = &open {
            macros.get_mut(own).expect("it is open").1.push(line);
        } else if let Some((named, body)) = macros.get(name) {
            let put = |line: &String| {
                line.split_inclusive([' ', ',', '|', '[', ']', ':', '-'])
                    .map(|word| {
                        let own = word.trim_end_matches([' ', ',', '|', '[', ']', ':', '-']);
                        let at = own
                            .strip_prefix('\\')
                            .and_then(|own| named.iter().position(|named| named == own));
                        at.map_or(word.to_owned(), |at| word.replacen(own, &given[at], 1))
                    })
                    .collect::<String>()
            };
            left.extend(body.iter().rev().map(put));
        } else if !line.is_empty() {
            lines.push(line);
        }
    }
    lines
}

/// The instructions of `source` and the roads between them.
fn program(source: &str) -> Vec<Op> {
    let mut ops: Vec<Op> = Vec::new();
    let mut labels = HashMap::new();
    let mut repeats = Vec::new();
    let mut again = Vec::new();
    for line in assembled(source) {
        if let Some(label) = line.strip_suffix(':') {
            labels.insert(label.to_owned(), ops.len());
        } else if line.starts_with(".rept") {
            repeats.push(ops.len());
        } else if line == ".endr" {
            again.push((ops.len() - 1, repeats.pop().expect("a repeat is open")));
        } else if !line.starts_with('.') {
            let mut halves = line.split(" :: ").map(op);
            let mut whole = halves.next().expect("an instruction");
            for half in halves {
                whole.reads.extend(half.reads);
                whole.writes.extend(half.writes);
            }
            ops.push(whole);
        }
    }
    let count = ops.len();
    let is = |own: &Op, name: &str| own.text.starts_with(name);
    let returns: Vec<usize> = (0..count)
        .filter(|&at| is(&ops[at], "s_call_b64"))
        .map(|at| at + 1)
        .collect();
    for (at, own) in ops.iter_mut().enumerate() {
        let target = own
            .text
            .rsplit(' ')
            .next()
            .and_then(|own| labels.get(own))
            .copied();
        let onward = !["s_branch", "s_endpgm", "s_setpc", "s_call"]
            .iter()
            .any(|name| is(own, name));
        own.follow
            .extend(onward.then_some(at + 1).filter(|&next| next < count));
        own.follow.extend(target);
        assert!(
            target.is_some() || !is(own, "s_cbranch") && !is(own, "s_branch"),
            "no such label: {}",
            own.text
        );
        if is(own, "s_setpc") {
            own.follow.extend(&returns);
        }
        own.follow
            .extend(again.iter().filter(|own| own.0 == at).map(|own| own.1));
    }
    ops
}

/// Whether the guard `own` waits for what `unit` wrote to `register`.
fn waits(own: &Op, unit: Unit, register: usize) -> bool {
    let Some(mask) = own.text.strip_prefix("s_wait_alu ") else {
        return false;
    };
    let mask = u32::from_str_radix(mask.trim_start_matches("0x"), 16).expect("a guard is a number");
    let counter = match unit {
        Unit::Scalar => 0x0001,
        _ if register >= VCC => 0x0002,
        _ => 0x0e00,
    };
    mask & counter == 0
}

/// The instructions some road reaches from `from`, past none that `ends` says it ends at.
fn reached(ops: &[Op], from: &[usize], mut ends: impl FnMut(&Op) -> bool) {
    let mut seen = vec![false; ops.len()];
    let mut open = from.to_vec();
    while let Some(at) = open.pop() {
        if !std::mem::replace(&mut seen[at], true) && !ends(&ops[at]) {
            open.extend(&ops[at].follow);
        }
    }
}

/// Whether the wave leaves this program for another one's, or comes from one.
fn shares_its_wave(ops: &[Op]) -> bool {
    ops.iter().any(|own| own.leaves) && !ops.iter().any(|own| own.text.starts_with("s_call"))
}

/// The pairs a vector instruction reads in some program of those that run in one wave.
fn read_in_one_wave() -> BTreeSet<usize> {
    let sources = sources();
    let texts = sources
        .iter()
        .map(|own| std::fs::read_to_string(own).expect("a source"));
    texts
        .filter(|own| own.contains("s_setpc_b64") || own.contains("s_swappc_b64"))
        .map(|own| program(&own))
        .filter(|own| shares_its_wave(own))
        .flatten()
        .filter(|own| own.unit == Unit::Vector)
        .flat_map(|own| own.reads.into_iter().map(|own| own / 2))
        .collect()
}

/// Every read in `source` that needs a guard and has none, with the write it can miss; `others` are the pairs
/// another program of its wave reads.
fn unguarded(source: &str, others: &BTreeSet<usize>) -> Vec<String> {
    let ops = program(source);
    // a body begins behind its caller's vector reads, and a caller goes on behind its body's
    let body = shares_its_wave(&ops);
    let calls = ops.iter().any(|own| own.text.starts_with("s_swappc"));
    let mut found = Vec::new();
    for pair in 0..=VCC / 2 {
        let holds = |own: &usize| own / 2 == pair;
        if !ops.iter().any(|own| own.writes.iter().any(holds)) {
            continue;
        }
        // the writes behind a vector instruction that read the pair; one that reads and writes it is behind itself
        let other = others.contains(&pair);
        let mut behind = vec![body && !calls && other; ops.len()];
        for (at, own) in ops.iter().enumerate() {
            if own.unit == Unit::Vector && own.reads.iter().any(holds)
                || other && own.text.starts_with("s_swappc")
            {
                behind[at] |= own.unit == Unit::Vector;
                let mut open = own.follow.clone();
                while let Some(at) = open.pop() {
                    if !std::mem::replace(&mut behind[at], true) {
                        open.extend(&ops[at].follow);
                    }
                }
            }
        }
        for (_, write) in ops
            .iter()
            .enumerate()
            .filter(|own| behind[own.0] && own.1.unit != Unit::Neither)
        {
            for &register in write.writes.iter().filter(|own| holds(own)) {
                reached(&ops, &write.follow, |own| {
                    if waits(own, write.unit, register) {
                        return true;
                    }
                    let reads = own.reads.contains(&register)
                        && (own.unit == Unit::Vector
                            || own.unit == Unit::Scalar && write.unit == Unit::Scalar);
                    if reads || own.leaves {
                        found.push(format!("`{}` behind `{}`", own.text, write.text));
                    }
                    own.leaves || own.writes.contains(&register)
                });
            }
        }
    }
    found
}

fn sources() -> Vec<PathBuf> {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("asm");
    let files = std::fs::read_dir(directory)
        .expect("the sources")
        .map(|own| own.expect("a file").path());
    let mut sources: Vec<_> = files
        .filter(|own| own.extension().is_some_and(|own| own == "s"))
        .collect();
    sources.sort();
    sources
}

/// The programs of `sources` with an unguarded read and the first such read of each.
fn failing(change: fn(&str) -> String) -> Vec<String> {
    let others = read_in_one_wave();
    assert!(others.len() > 20, "the bodies are there");
    let judge = |path: &PathBuf| {
        let source = std::fs::read_to_string(path).expect("a source");
        let found = unguarded(&change(&source), &others);
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        found
            .first()
            .map(|first| format!("{name}: {} reads, first {first}", found.len()))
    };
    let sources = sources();
    let threads = std::thread::available_parallelism().map_or(4, |own| own.get().min(8));
    std::thread::scope(|scope| {
        let part = |own| {
            scope.spawn(move || {
                sources_of(own, threads)
                    .iter()
                    .filter_map(judge)
                    .collect::<Vec<_>>()
            })
        };
        let parts: Vec<_> = (0..threads).map(part).collect();
        assert!(sources.len() > 500, "the sources are there");
        parts
            .into_iter()
            .flat_map(|own| own.join().expect("a judge"))
            .collect()
    })
}

fn sources_of(part: usize, parts: usize) -> Vec<PathBuf> {
    sources().into_iter().skip(part).step_by(parts).collect()
}

/// **No program reads a scalar register that was written again behind a vector read of its pair without the guard the
/// guide names.**
#[test]
fn every_program_guards_its_scalar_reads() {
    let failing = failing(str::to_owned);
    assert!(
        failing.is_empty(),
        "{} programs:\n{}",
        failing.len(),
        failing.join("\n")
    );
}

/// **The walk sees what it judges**: with the guards taken out it names hundreds of the same programs.
#[test]
fn the_programs_fail_without_their_guards() {
    let failing = failing(|source| {
        let kept = source
            .lines()
            .filter(|own| !own.trim_start().starts_with("s_wait_alu"));
        kept.collect::<Vec<_>>().join("\n")
    });
    assert!(failing.len() > 400, "{} programs", failing.len());
}

/// **The guide's example, a mask, and a counter around a loop**, each found without its guard and passed with it.
#[test]
fn an_unguarded_read_is_found_and_a_guard_ends_it() {
    let alone = BTreeSet::new();
    let cases = [
        (
            "v_mov_b32 v0, s1\ns_mov_b32 s0, 0x42\n",
            "0xfffe",
            "s_mov_b32 s2, s0\ns_endpgm",
        ),
        (
            "v_cndmask_b32 v0, v1, v2, vcc_lo\nv_cmp_eq_u32 vcc_lo, v1, v2\n",
            "0xfffd",
            "v_cndmask_b32 v0, v1, v2, vcc_lo\ns_endpgm",
        ),
        (
            "v_mov_b32 v0, s4\nv_readlane_b32 s4, v0, 1\n",
            "0xf1ff",
            "v_mov_b32 v1, s4\ns_endpgm",
        ),
        (
            ".La:\nv_add_u32 v0, s4, v0\ns_add_u32 s4, s4, 1\n",
            "0xfffe",
            "s_cmp_lt_u32 s4, 9\ns_cbranch_scc1 .La\ns_endpgm",
        ),
        (
            ".macro m a\nv_cmp_lt_f32 vcc_lo, 0, \\a\n",
            "0xfffd",
            "v_cndmask_b32 \\a, 0, \\a, vcc_lo\n.endm\nm v0\nm v1\ns_endpgm",
        ),
    ];
    for (write, mask, read) in cases {
        assert!(
            !unguarded(&format!("{write}{read}"), &alone).is_empty(),
            "{read}"
        );
        assert_eq!(
            unguarded(&format!("{write}s_wait_alu {mask}\n{read}"), &alone),
            [""; 0]
        );
        assert!(
            !unguarded(&format!("{write}s_wait_alu 0xffff\n{read}"), &alone).is_empty(),
            "{read}"
        );
    }
    // a scalar read of a vector instruction's write waits by itself
    assert_eq!(
        unguarded(
            "v_mov_b32 v0, s4\nv_readlane_b32 s4, v0, 1\ns_mov_b32 s9, s4\ns_endpgm",
            &alone
        ),
        [""; 0]
    );
}
