// =============================================================================
// File: access.rs
// Description: Which argument words of a program name memory it reads, writes, reads through the scalar cache or
// touches with an atomic, derived from the program's source of record by following every argument word through
// the registers into the addresses of its memory instructions. The AMD backend's submission reads the table to
// decide where a dispatch may skip its agent-scope acquire (lever B, `amd-acquire-skip-design-20261210.md`).
// Example: kernel-forge access-table backends/amd/asm backends/amd/src/kernels/access_table.rs
// =============================================================================

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

/// **The programs whose table is derived**, by source file. A program not listed has no table, and its dispatches
/// keep their acquire. First the programs of a Qwen4-35B-A3B decode step, then the producers and MXFP4 products
/// the earlier rule (`reads_fresh_activations`) covered.
pub const ACCESS_PROGRAMS: &[&str] = &[
    "attention_wide_indexed_gfx1201_v1.s",
    "bf16_gemm_f16_t1_gfx1201_v1.s",
    "bf16_gemm_f16_t16_gfx1201_v1.s",
    "chain_ids_gfx1201_v1.s",
    "conv_causal_gfx1201_v1.s",
    "delta_rule_sigmoid_gfx1201_v1.s",
    "elementwise_gfx1201_v1.s",
    "embed_gather_q8_gfx1201_v1.s",
    "f32_argmax_pick_gfx1201_v1.s",
    "half_flat_gfx1201_v1.s",
    "half_flat_mx_gfx1201_v1.s",
    "kv_append_batched_512_indexed_gfx1201_v1.s",
    "moe_route_e256_shared_gfx1201_v1.s",
    "moe_route_partials_e256_gfx1201_v1.s",
    "mxfp4_gemm_f16_t1_gfx1201_v1.s",
    "mxfp4_gemm_f16_t16_gfx1201_v1.s",
    "mxfp4_gemm_f16_t16_glu_gfx1201_v1.s",
    "prefill_half_gfx1201_v1.s",
    "prefill_half_mx_gfx1201_v1.s",
    "q4_gemm_f16_experts_glu_t1_gfx1201_v1.s",
    "q4_gemm_f16_experts_t1_gfx1201_v1.s",
    "q8_gemm_f16_t1_ahead_gfx1201_v1.s",
    "q8_gemm_f16_t1_gfx1201_v1.s",
    "q8_gemm_f16_t16_gfx1201_v1.s",
    "qsa_index_prep_gfx1201_v1.s",
    "rms_row_gfx1201_v1.s",
    "rotary_partial_gfx1201_v1.s",
    "silu_half_gfx1201_v1.s",
    "silu_half_flat_gfx1201_v1.s",
    "silu_half_flat_mx_gfx1201_v1.s",
    "silu_half_mx_gfx1201_v1.s",
    "stream_norm_gfx1201_v1.s",
    "stream_ops_gfx1201_v1.s",
    "stream_ple_conv_gfx1201_v1.s",
    "stream_ple_gate_gfx1201_v1.s",
];

/// Argument dwords a table can name: the argument block is 192 bytes (`KERNARG_BLOCK`).
const DWORDS: u32 = 48;
const ALL_DWORDS: u64 = (1 << DWORDS) - 1;
/// The argument segment's own address, as the dispatch hands it over in `s[0:1]`.
const SEGMENT: u64 = 1 << 61;
/// An address computed from the argument segment's address: a load through it reads some argument word.
const SEGMENT_MOVED: u64 = 1 << 62;
/// A value read from memory other than the argument segment.
const LOADED: u64 = 1 << 63;

/// Register slots: `s0..s127`, `v0..v255`, then `vcc_lo`, `vcc_hi`, `exec_lo`, `exec_hi`, `m0`, `ttmp0..15`.
const SGPRS: usize = 128;
const VGPRS: usize = 256;
const VCC: usize = SGPRS + VGPRS;
const EXEC: usize = VCC + 2;
const M0: usize = EXEC + 2;
const TTMP: usize = M0 + 1;
const SLOTS: usize = TTMP + 16;

/// **What one program does with its argument words**: four masks over the 48 argument dwords, and whether some
/// memory instruction's address comes from no argument word at all (an address read from memory), which the
/// table cannot bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WordRoles {
    pub reads: u64,
    pub writes: u64,
    pub scalar_reads: u64,
    pub atomics: u64,
    /// The words whose address also carries a value read from memory (an index, a row table's delta, a block table's
    /// entry): such an address may leave the allocation the word points into.
    pub indexed: u64,
    pub untracked: bool,
}

#[derive(Clone, Debug)]
struct Instruction {
    mnemonic: String,
    operands: Vec<String>,
    modifiers: String,
}

#[derive(Clone, Debug)]
enum Line {
    Label(String),
    Instruction(Instruction),
}

fn parse(text: &str) -> Vec<Line> {
    let mut lines = Vec::new();
    for raw in text.lines() {
        let code = raw.split("//").next().unwrap_or("");
        let code = code.split(';').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        if let Some(label) = code.strip_suffix(':')
            && !label.contains(char::is_whitespace)
        {
            lines.push(Line::Label(label.to_owned()));
            continue;
        }
        if code.starts_with('.') {
            continue;
        }
        let (mnemonic, rest) = code
            .split_once(char::is_whitespace)
            .map_or((code, ""), |(m, r)| (m, r.trim()));
        // split on commas outside brackets and parentheses
        let mut parts = Vec::new();
        let (mut depth, mut start) = (0i32, 0usize);
        for (at, c) in rest.char_indices() {
            match c {
                '[' | '(' => depth += 1,
                ']' | ')' => depth -= 1,
                ',' if depth == 0 => {
                    parts.push(rest[start..at].trim().to_owned());
                    start = at + 1;
                }
                _ => {}
            }
        }
        if !rest.trim().is_empty() {
            parts.push(rest[start..].trim().to_owned());
        }
        // the last part carries the modifiers after its operand
        let mut modifiers = String::new();
        if let Some(last) = parts.last_mut()
            && let Some((operand, tail)) = last.split_once(char::is_whitespace)
        {
            modifiers = tail.trim().to_owned();
            *last = operand.to_owned();
        }
        let operands = parts
            .into_iter()
            .filter(|part| !part.contains(':') || part.contains('['))
            .collect();
        lines.push(Line::Instruction(Instruction {
            mnemonic: mnemonic.to_owned(),
            operands,
            modifiers,
        }));
    }
    lines
}

/// The register slots an operand names, empty for a constant, `off` or `null`.
fn slots(operand: &str) -> Vec<usize> {
    let trimmed = operand
        .trim_start_matches(['-', '|', '!'])
        .trim_end_matches('|');
    let trimmed = ["abs(", "neg(", "sext("]
        .iter()
        .find_map(|prefix| trimmed.strip_prefix(prefix))
        .map_or(trimmed, |inner| inner.trim_end_matches(')'));
    match trimmed {
        "vcc" => return vec![VCC, VCC + 1],
        "vcc_lo" => return vec![VCC],
        "vcc_hi" => return vec![VCC + 1],
        "exec" => return vec![EXEC, EXEC + 1],
        "exec_lo" => return vec![EXEC],
        "exec_hi" => return vec![EXEC + 1],
        "m0" => return vec![M0],
        _ => {}
    }
    let (bank, base, rest) = if let Some(rest) = trimmed.strip_prefix("ttmp") {
        (TTMP, 16, rest)
    } else if let Some(rest) = trimmed.strip_prefix('s') {
        (0, SGPRS, rest)
    } else if let Some(rest) = trimmed.strip_prefix('v') {
        (SGPRS, VGPRS, rest)
    } else {
        return Vec::new();
    };
    let range = if let Some(inner) = rest.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        inner
            .split_once(':')
            .and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)))
    } else {
        rest.parse::<usize>().ok().map(|n| (n, n))
    };
    match range {
        Some((first, last)) if first <= last && last < base => {
            (first..=last).map(|n| bank + n).collect()
        }
        _ => Vec::new(),
    }
}

fn immediate(operand: &str) -> Option<u64> {
    let text = operand.trim();
    if let Some(hex) = text.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).ok()
    } else {
        text.parse::<u64>().ok()
    }
}

const NO_DESTINATION: &[&str] = &[
    "s_cmp",
    "s_bitcmp",
    "s_cbranch",
    "s_branch",
    "s_wait",
    "s_barrier",
    "s_nop",
    "s_endpgm",
    "s_sleep",
    "s_setprio",
    "s_sendmsg",
    "s_delay_alu",
    "s_dcache",
    "s_icache",
    "s_set_inst_prefetch",
    "s_clause",
    "s_trap",
    "s_ttrace",
    "s_waitcnt",
    "global_store",
    "global_inv",
    "global_wb",
    "ds_store",
    "ds_write",
    "s_store",
    "buffer_store",
    "s_prefetch",
    "v_cmpx",
    "s_cmpk",
];
const TWO_DESTINATIONS: &[&str] = &[
    "v_add_co_u32",
    "v_sub_co_u32",
    "v_subrev_co_u32",
    "v_add_co_ci_u32",
    "v_sub_co_ci_u32",
    "v_subrev_co_ci_u32",
    "v_mad_u64_u32",
    "v_mad_i64_i32",
    "v_mad_co_u64_u32",
    "v_mad_co_i64_i32",
    "v_div_scale_f32",
    "v_div_scale_f64",
];

struct Analysis<'a> {
    lines: &'a [Line],
    labels: BTreeMap<&'a str, usize>,
    lds: u64,
    access: WordRoles,
    record: bool,
}

impl<'a> Analysis<'a> {
    fn union(state: &[u64], operands: &[String]) -> u64 {
        operands
            .iter()
            .flat_map(|operand| slots(operand))
            .fold(0, |taint, slot| taint | state[slot])
    }

    fn set(state: &mut [u64], slot: usize, taint: u64) {
        if (SGPRS..SGPRS + VGPRS).contains(&slot) {
            // a vector write is under the execution mask: lanes it leaves keep what they held
            state[slot] |= taint;
        } else {
            state[slot] = taint;
        }
    }

    fn address(&mut self, taint: u64, mask: fn(&mut WordRoles) -> &mut u64) {
        if !self.record {
            return;
        }
        if taint & ALL_DWORDS == 0 {
            if taint & (SEGMENT | SEGMENT_MOVED) == 0 {
                self.access.untracked = true;
            }
            return;
        }
        *mask(&mut self.access) |= taint & ALL_DWORDS;
        if taint & LOADED != 0 {
            self.access.indexed |= taint & ALL_DWORDS;
        }
    }

    /// Applies one instruction to `state`.
    fn step(&mut self, state: &mut [u64], instruction: &Instruction) {
        let Instruction {
            mnemonic,
            operands,
            modifiers,
        } = instruction;
        let m = mnemonic.as_str();
        if m.starts_with("s_load") || m.starts_with("s_buffer_load") {
            let destination = slots(&operands[0]);
            let base = Self::union(state, &operands[1..2]);
            let offset = operands.get(2).and_then(|o| immediate(o));
            let dynamic = operands
                .get(2)
                .map(|o| Self::union(state, std::slice::from_ref(o)))
                .unwrap_or(0);
            if base & (SEGMENT | SEGMENT_MOVED) != 0 {
                for (n, slot) in destination.iter().enumerate() {
                    let taint = match offset {
                        Some(offset) if base == SEGMENT && offset % 4 == 0 => {
                            let dword = offset / 4 + n as u64;
                            if dword < u64::from(DWORDS) {
                                1 << dword
                            } else {
                                0
                            }
                        }
                        _ => ALL_DWORDS,
                    };
                    state[*slot] = taint;
                }
                if base & !(SEGMENT | SEGMENT_MOVED) != 0 {
                    self.address(base | dynamic, |a| &mut a.scalar_reads);
                }
            } else {
                self.address(base | dynamic, |a| &mut a.scalar_reads);
                for slot in destination {
                    state[slot] = LOADED;
                }
            }
            return;
        }
        if m.starts_with("global_load")
            || m.starts_with("buffer_load")
            || m.starts_with("flat_load")
        {
            let address = Self::union(state, &operands[1..]);
            self.address(address, |a| &mut a.reads);
            let loaded = if address & (SEGMENT | SEGMENT_MOVED) != 0 {
                ALL_DWORDS | LOADED
            } else {
                LOADED
            };
            for slot in slots(&operands[0]) {
                Self::set(state, slot, loaded);
            }
            return;
        }
        if m.starts_with("global_store")
            || m.starts_with("buffer_store")
            || m.starts_with("flat_store")
        {
            let mut address_operands = vec![operands[0].clone()];
            address_operands.extend(operands.iter().skip(2).cloned());
            let address = Self::union(state, &address_operands);
            self.address(address, |a| &mut a.writes);
            return;
        }
        if m.starts_with("global_atomic")
            || m.starts_with("flat_atomic")
            || m.starts_with("buffer_atomic")
        {
            let returns =
                modifiers.contains("RETURN") || modifiers.contains("glc") || operands.len() == 4;
            let (destination, address_operands): (Option<&String>, Vec<String>) = if returns {
                (Some(&operands[0]), {
                    let mut a = vec![operands[1].clone()];
                    a.extend(operands.iter().skip(3).cloned());
                    a
                })
            } else {
                (None, {
                    let mut a = vec![operands[0].clone()];
                    a.extend(operands.iter().skip(2).cloned());
                    a
                })
            };
            let address = Self::union(state, &address_operands);
            self.address(address, |a| &mut a.atomics);
            if let Some(destination) = destination {
                for slot in slots(destination) {
                    Self::set(state, slot, LOADED);
                }
            }
            return;
        }
        if m.starts_with("scratch_")
            || m.starts_with("s_setpc")
            || m.starts_with("s_swappc")
            || m.starts_with("s_getpc")
        {
            if self.record {
                self.access.untracked = true;
            }
            return;
        }
        if m.starts_with("ds_") {
            let sources = Self::union(state, operands);
            let stores = m.starts_with("ds_store") || m.starts_with("ds_write");
            self.lds |= sources;
            if !stores && !operands.is_empty() {
                let taint = sources | self.lds;
                for slot in slots(&operands[0]) {
                    Self::set(state, slot, taint);
                }
            }
            return;
        }
        if NO_DESTINATION.iter().any(|prefix| m.starts_with(prefix)) {
            return;
        }
        if operands.is_empty() {
            return;
        }
        let destinations = if TWO_DESTINATIONS.contains(&m) { 2 } else { 1 }.min(operands.len());
        let mut taint = Self::union(state, &operands[destinations..]);
        let moves = matches!(m, "s_mov_b32" | "s_mov_b64");
        if !moves && taint & SEGMENT != 0 {
            taint = (taint & !SEGMENT) | SEGMENT_MOVED;
        }
        let partial = m.starts_with("s_cmov") || m.starts_with("v_writelane");
        for operand in &operands[..destinations] {
            for slot in slots(operand) {
                if partial {
                    state[slot] |= taint;
                } else {
                    Self::set(state, slot, taint);
                }
            }
        }
    }

    /// The successors of the instruction at `at` (a branch's target and its fall-through).
    fn successors(&self, at: usize) -> Vec<usize> {
        let Line::Instruction(instruction) = &self.lines[at] else {
            return vec![at + 1];
        };
        let m = instruction.mnemonic.as_str();
        let target = || {
            instruction
                .operands
                .first()
                .and_then(|label| self.labels.get(label.as_str()).copied())
                .expect("a branch names a label of its program")
        };
        if m == "s_endpgm" {
            Vec::new()
        } else if m == "s_branch" {
            vec![target()]
        } else if m.starts_with("s_cbranch") {
            vec![target(), at + 1]
        } else {
            vec![at + 1]
        }
    }

    /// Runs the forward data flow to its fixed point (the shared memory's taint included) and records every
    /// memory instruction's address in a last pass over the fixed point.
    fn run(&mut self) {
        let mut entry = vec![0u64; SLOTS];
        entry[0] = SEGMENT;
        entry[1] = SEGMENT;
        loop {
            let lds = self.lds;
            let mut states: Vec<Option<Vec<u64>>> = vec![None; self.lines.len() + 1];
            states[0] = Some(entry.clone());
            let mut work = vec![0usize];
            while let Some(at) = work.pop() {
                if at >= self.lines.len() {
                    continue;
                }
                let mut state = states[at].clone().expect("a queued line has a state");
                if let Line::Instruction(instruction) = &self.lines[at] {
                    let instruction = instruction.clone();
                    self.step(&mut state, &instruction);
                }
                for next in self.successors(at) {
                    let changed = match &mut states[next] {
                        Some(held) => {
                            let mut changed = false;
                            for (h, s) in held.iter_mut().zip(&state) {
                                if *h | s != *h {
                                    *h |= s;
                                    changed = true;
                                }
                            }
                            changed
                        }
                        slot @ None => {
                            *slot = Some(state.clone());
                            true
                        }
                    };
                    if changed {
                        work.push(next);
                    }
                }
            }
            if self.lds == lds {
                self.record = true;
                for (at, line) in self.lines.iter().enumerate() {
                    if let (Line::Instruction(instruction), Some(state)) = (line, &states[at]) {
                        let mut state = state.clone();
                        self.step(&mut state, &instruction.clone());
                    }
                }
                return;
            }
        }
    }
}

/// **The access of one program's source.**
#[must_use]
pub fn analyse(text: &str) -> WordRoles {
    let lines = parse(text);
    let labels = lines
        .iter()
        .enumerate()
        .filter_map(|(at, line)| match line {
            Line::Label(label) => Some((label.as_str(), at)),
            Line::Instruction(_) => None,
        })
        .collect();
    let mut analysis = Analysis {
        lines: &lines,
        labels,
        lds: 0,
        access: WordRoles::default(),
        record: false,
    };
    analysis.run();
    analysis.access
}

/// **The generated table**, as the Rust source `backends/amd/src/kernels/access_table.rs` holds.
pub fn table(directory: &Path) -> io::Result<String> {
    let mut out = String::from(
        "// =============================================================================\n\
         // File: access_table.rs\n\
         // Description: Generated by `kernel-forge access-table` from the programs' sources of record and compared by\n\
         // `kernel-forge --check`; do not edit. For each listed program, the argument dwords (bit n is the dword at byte\n\
         // 4n of the argument block) whose values reach the addresses of its reads, writes, scalar reads and atomics, and\n\
         // whether some address comes from no argument word.\n\
         // Example: kernel-forge access-table backends/amd/asm backends/amd/src/kernels/access_table.rs\n\
         // =============================================================================\n\n\
         use super::fresh_reads::Roles;\n\n\
         /// Every derived table, by the program's source file.\n\
         pub(crate) const ACCESS_TABLES: &[(&str, Roles)] = &[\n",
    );
    for name in ACCESS_PROGRAMS {
        let access = analyse(&std::fs::read_to_string(directory.join(name))?);
        out.push_str(&format!(
            "    (\n        \"{name}\",\n        Roles {{\n            reads: {:#014x},\n            writes: {:#014x},\n            scalar_reads: {:#014x},\n            atomics: {:#014x},\n            indexed: {:#014x},\n            untracked: {},\n        }},\n    ),\n",
            access.reads,
            access.writes,
            access.scalar_reads,
            access.atomics,
            access.indexed,
            access.untracked
        ));
    }
    out.push_str("];\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pointer_reaches_the_address_it_is_added_to() {
        let text = "
            s_load_dwordx4 s[4:7], s[0:1], 0x0
            s_load_dword s8, s[0:1], 0x10
            s_wait_kmcnt 0x0
            v_mul_u32_u24 v1, s8, v0
            global_load_dword v2, v1, s[6:7]
            global_store_dword v1, v2, s[4:5]
            s_endpgm
        ";
        let access = analyse(text);
        assert_eq!(access.reads, 0b1_1100, "{access:?}");
        assert_eq!(access.writes, 0b1_0011, "{access:?}");
        assert!(!access.untracked);
    }

    #[test]
    fn an_address_read_from_memory_is_untracked_and_a_moved_register_keeps_its_pointer() {
        let text = "
            s_load_dwordx2 s[4:5], s[0:1], 0x8
            s_wait_kmcnt 0x0
            s_mov_b64 s[10:11], s[4:5]
            s_load_dwordx2 s[12:13], s[10:11], 0x0
            s_wait_kmcnt 0x0
            v_mov_b32 v1, 0
            global_load_dword v2, v1, s[12:13]
            s_endpgm
        ";
        let access = analyse(text);
        assert_eq!(access.scalar_reads, 0b1100, "{access:?}");
        assert!(access.untracked, "{access:?}");
    }

    /// **An address offset by a value read from memory is indexed** (a row table's or a block table's entry): the
    /// pointer word keeps its role, and the table says the address may leave the word's own allocation.
    #[test]
    fn an_address_offset_by_a_loaded_index_is_indexed() {
        let text = "
            s_load_dwordx2 s[4:5], s[0:1], 0x0
            s_load_dwordx2 s[6:7], s[0:1], 0x8
            s_load_dwordx2 s[8:9], s[0:1], 0x10
            s_wait_kmcnt 0x0
            v_mov_b32 v1, 0
            global_load_dword v2, v1, s[4:5]
            s_wait_loadcnt 0x0
            v_lshlrev_b32 v3, 2, v2
            global_store_dword v3, v1, s[6:7]
            global_load_dword v4, v1, s[8:9]
            s_endpgm
        ";
        let access = analyse(text);
        assert_eq!(access.reads, 0b11_0011, "{access:?}");
        assert_eq!(access.writes, 0b1100, "{access:?}");
        assert_eq!(
            access.indexed, 0b1100,
            "the store through the loaded index: {access:?}"
        );
        assert!(!access.untracked, "{access:?}");
    }

    #[test]
    fn a_comparison_kills_nothing_and_a_loop_carries_its_taint_back() {
        let text = "
            s_load_dwordx2 s[4:5], s[0:1], 0x0
            s_load_dwordx2 s[6:7], s[0:1], 0x8
            s_wait_kmcnt 0x0
            s_mov_b32 s8, 0
        .Lloop:
            s_cmp_eq_u64 s[4:5], 0
            v_mov_b32 v1, s8
            global_store_dword v1, v1, s[6:7]
            s_add_u32 s8, s4, 4
            s_cbranch_scc0 .Lloop
            s_endpgm
        ";
        let access = analyse(text);
        // the stored address's offset came from the first pointer's low word on the way round
        assert_eq!(access.writes, 0b1101, "{access:?}");
    }

    #[test]
    fn shared_memory_carries_a_value_between_lanes() {
        let text = "
            s_load_dwordx2 s[4:5], s[0:1], 0x10
            s_wait_kmcnt 0x0
            v_mov_b32 v1, s4
            ds_store_b32 v0, v1
            ds_load_b32 v3, v0
            global_load_dword v2, v3, s[4:5]
            s_endpgm
        ";
        assert_eq!(analyse(text).reads, 0b11_0000);
    }
}
