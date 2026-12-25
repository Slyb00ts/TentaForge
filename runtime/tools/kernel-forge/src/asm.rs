// =============================================================================
// File: asm.rs
// Description: The line builder every kernel source is written with, and the two integer idioms this target needs: an unsigned division by a value that is not a constant, and the remainder that goes with it.
// Example: let mut out = Source::new("rms_row_gfx1201_v1.s", "..."); out.line("s_endpgm");
// =============================================================================

/// A gfx1201 assembly source under construction.
pub struct Source {
    lines: Vec<String>,
}

/// **A program's spare scalar registers**: `s%0`, `s%1`, ... in a text become scalar registers it names nowhere else,
/// aligned pairs with both halves free first. What only the scalar unit reads, or what a group of compares writes before
/// one guard, lies in them, so it stands beside no register a vector instruction reads (`guard`).
///
/// # Panics
/// Where the text names more spare registers than it leaves free.
fn with_spares(text: &str) -> String {
    let mark = |own: &str| {
        let digits = own.bytes().take_while(u8::is_ascii_digit).count();
        own[..digits].parse::<usize>().ok()
    };
    let Some(count) = text.split("s%").skip(1).filter_map(mark).max() else {
        return text.to_owned();
    };
    let named = text
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .fold(0u128, |all, line| all | crate::guard::scalars_of(line));
    let free = |register: &u32| named >> register & 1 == 0;
    let (paired, single): (Vec<u32>, Vec<u32>) = SPARE
        .filter(free)
        .partition(|register| free(&(register ^ 1)));
    let spare: Vec<u32> = paired.into_iter().chain(single).collect();
    assert!(
        spare.len() > count,
        "a program leaves {} scalar registers free",
        spare.len()
    );
    // the longest number first: `s%1` is the head of `s%10`
    (0..=count).rev().fold(text.to_owned(), |own, index| {
        own.replace(&format!("s%{index}"), &format!("s{}", spare[index]))
    })
}

/// The scalar registers a spare may be: past the arguments' address, before the ones a target keeps.
const SPARE: std::ops::Range<u32> = 2..104;

impl Source {
    pub fn new(file: &str, description: &str) -> Self {
        let mut source = Self { lines: Vec::new() };
        source.raw(
            "// =============================================================================",
        );
        source.raw(&format!("// File: {file}"));
        source.raw(&format!("// Description: {description}"));
        source.raw(&format!(
            "// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj {file}"
        ));
        source.raw(
            "// =============================================================================",
        );
        source.raw("");
        source.raw("        .text");
        source
    }

    /// A line exactly as written, for headers, labels and comments.
    pub fn raw(&mut self, text: &str) {
        self.lines.push(text.to_string());
    }

    /// One instruction, indented as every instruction in these sources is.
    pub fn line(&mut self, text: &str) {
        self.lines.push(format!("        {text}"));
    }

    pub fn label(&mut self, name: &str) {
        self.lines.push(format!("{name}:"));
    }

    pub fn comment(&mut self, text: &str) {
        self.lines.push(format!("        // {text}"));
    }

    /// **`destination = source × factor` on a scalar**, as a shift where the factor is a power of
    /// two and a multiply where it is not: a geometry multiplied into an address (ADR-0049 S24-7b,
    /// the dense engine's share programs, whose rows of three key heads are no power of two).
    pub fn scalar_times(&mut self, destination: &str, source: &str, factor: usize) {
        if factor.is_power_of_two() {
            self.line(&format!(
                "s_lshl_b32 {destination}, {source}, {}",
                factor.trailing_zeros()
            ));
        } else {
            self.line(&format!("s_mul_i32 {destination}, {source}, {factor}"));
        }
    }

    /// **`destination = source × factor` on a vector register**, the same choice as
    /// [`Self::scalar_times`].
    pub fn vector_times(&mut self, destination: &str, source: &str, factor: usize) {
        if factor.is_power_of_two() {
            self.line(&format!(
                "v_lshlrev_b32 {destination}, {}, {source}",
                factor.trailing_zeros()
            ));
        } else {
            self.line(&format!("v_mul_u32_u24 {destination}, {factor}, {source}"));
        }
    }

    /// An empty body without a header: code a program places out of line (after its `s_endpgm`) and
    /// [`Self::append`]s at its end.
    pub fn deferred() -> Self {
        Self { lines: Vec::new() }
    }

    /// Moves the lines of `other` (a [`Self::deferred`] body) to the end of this source.
    pub fn append(&mut self, other: Self) {
        self.lines.extend(other.lines);
    }

    pub fn finish(self) -> String {
        let mut text = native_waits(self.lines).join("\n");
        text.push('\n');
        with_spares(&text)
    }

    /// `quotient = value / divisor` for values a shift cannot cover. The reciprocal is biased low
    /// so it never overshoots, which leaves an exact multiple one short, so both the quotient and
    /// the remainder are corrected by one step.
    #[allow(clippy::too_many_arguments)]
    pub fn divide(
        &mut self,
        value: &str,
        divisor: &str,
        quotient: u32,
        remainder: u32,
        scratch: u32,
    ) {
        let (q, r, t) = (quotient, remainder, scratch);
        self.line(&format!("v_mov_b32 v{t}, {value}"));
        self.line(&format!("v_cvt_f32_u32 v{q}, {divisor}"));
        self.line(&format!("v_rcp_iflag_f32 v{q}, v{q}"));
        self.line("s_nop 1");
        self.line(&format!("v_mul_f32 v{q}, 0x3f7ffffc, v{q}"));
        self.line(&format!("v_cvt_f32_u32 v{r}, v{t}"));
        self.line(&format!("v_mul_f32 v{q}, v{r}, v{q}"));
        self.line(&format!("v_trunc_f32 v{q}, v{q}"));
        self.line(&format!("v_cvt_u32_f32 v{q}, v{q}"));
        self.line(&format!("v_mul_lo_u32 v{r}, {divisor}, v{q}"));
        self.line(&format!("v_sub_u32 v{r}, v{t}, v{r}"));
        self.line(&format!("v_cmp_ge_u32 vcc_lo, v{r}, {divisor}"));
        self.line(&format!("v_mov_b32 v{t}, {divisor}"));
        self.line(&format!("v_cndmask_b32 v{t}, 0, v{t}, vcc_lo"));
        self.line(&format!("v_sub_u32 v{r}, v{r}, v{t}"));
        self.line(&format!("v_mov_b32 v{t}, 1"));
        self.line(&format!("v_cndmask_b32 v{t}, 0, v{t}, vcc_lo"));
        self.line(&format!("v_add_u32 v{q}, v{q}, v{t}"));
    }
}

/// **A row fold: one dispatch of a per-row stage over every row of a batched step.**
///
/// A batched step's rows are different requests at different positions in different seats, and a
/// stage that walks one row's state was dispatched once a row: at eight rows that was `1280`
/// packets a step against `160` at one, and a packet costs the command processor `4–6 us` whether
/// the work behind it is a head or a whole layer. A folded dispatch carries the arguments of row
/// zero in its kernarg block as it always did, and names a *row table*: for every row, sixteen
/// 64-bit deltas that the program adds to the arguments it was told vary — a pointer that moves by
/// a row of a staging buffer or by a seat of the cache, a position, a reach. Row zero's entry is
/// all zeros, so a folded dispatch of one row is the dispatch it always was.
///
/// The workgroup identifier is `group << shift | row`: the low `shift` bits name the row and the
/// rest is the identifier the program used before, so the rows of a stage interleave and every
/// program past this prologue is unchanged. A row at or past `rows` retires at once — the grid is
/// a power of two wide and the step need not be — and a dispatch that names no rows at all is the
/// unfolded one: `group` is the identifier itself and the table is not read.
///
/// The kernarg block a folded program reads: `table` (8), `shift` (4), `rows` (4), at the offset
/// the caller names, sixteen bytes and aligned to sixteen. The table entry is `ROW_ENTRY_BYTES`.
///
/// Bytes one row's table entry holds: sixteen 64-bit deltas, in the order the program declares.
pub const ROW_ENTRY_BYTES: u32 = 128;
/// The scalar registers the fold's arguments land in; the entry follows at `ROW_ENTRY_SGPR`.
const ROW_FOLD_SGPR: u32 = 60;
const ROW_ENTRY_SGPR: u32 = 64;

impl Source {
    /// The fold's three arguments, issued with the program's other scalar loads so that one wait
    /// covers them all.
    pub fn row_fold_load(&mut self, offset: u32) {
        assert_eq!(
            offset % 16,
            0,
            "the fold's arguments are loaded as one aligned quad"
        );
        self.line(&format!(
            "s_load_dwordx4 s[{}:{}], s[0:1], {offset:#x}",
            ROW_FOLD_SGPR,
            ROW_FOLD_SGPR + 3
        ));
    }

    /// The fold's prologue, after the wait that made the arguments visible: `group` receives the
    /// identifier the rest of the program addresses by, and every `(slot, register)` named is
    /// moved by that slot of this row's entry — a `pointer` by the whole 64-bit delta, a `scalar`
    /// by its low word. Registers `s60` to `s97` belong to the fold.
    pub fn row_fold(&mut self, group: u32, pointers: &[(u32, u32)], scalars: &[(u32, u32)]) {
        let (table, shift, rows) = (ROW_FOLD_SGPR, ROW_FOLD_SGPR + 2, ROW_FOLD_SGPR + 3);
        let (mask, row) = (96, 97);
        self.comment("the row this workgroup serves and the identifier it serves it under");
        self.line(&format!("s_mov_b32 s{group}, ttmp9"));
        self.line(&format!("s_cmp_eq_u32 s{rows}, 0"));
        self.line("s_cbranch_scc1 .Lunfolded");
        self.line(&format!("s_lshl_b32 s{mask}, 1, s{shift}"));
        self.line(&format!("s_sub_u32 s{mask}, s{mask}, 1"));
        self.line(&format!("s_and_b32 s{row}, ttmp9, s{mask}"));
        self.line(&format!("s_lshr_b32 s{group}, ttmp9, s{shift}"));
        self.line(&format!("s_cmp_lt_u32 s{row}, s{rows}"));
        self.line("s_cbranch_scc1 .Lrow");
        self.line("s_endpgm");
        self.label(".Lrow");
        self.line(&format!(
            "s_lshl_b32 s{row}, s{row}, {}",
            ROW_ENTRY_BYTES.trailing_zeros()
        ));
        self.line(&format!("s_add_u32 s{table}, s{table}, s{row}"));
        self.line(&format!("s_addc_u32 s{}, s{}, 0", table + 1, table + 1));
        for half in 0..2 {
            let base = ROW_ENTRY_SGPR + half * 16;
            self.line(&format!(
                "s_load_dwordx16 s[{base}:{}], s[{table}:{}], {:#x}",
                base + 15,
                table + 1,
                half * 64
            ));
        }
        self.line("s_waitcnt lgkmcnt(0)");
        for (slot, register) in pointers {
            assert!(*slot < ROW_ENTRY_BYTES / 8, "an entry holds sixteen deltas");
            let delta = ROW_ENTRY_SGPR + slot * 2;
            self.line(&format!("s_add_u32 s{register}, s{register}, s{delta}"));
            self.line(&format!(
                "s_addc_u32 s{}, s{}, s{}",
                register + 1,
                register + 1,
                delta + 1
            ));
        }
        for (slot, register) in scalars {
            assert!(*slot < ROW_ENTRY_BYTES / 8, "an entry holds sixteen deltas");
            let delta = ROW_ENTRY_SGPR + slot * 2;
            self.line(&format!("s_add_u32 s{register}, s{register}, s{delta}"));
        }
        self.label(".Lunfolded");
    }
}

/// `log2(e)`, which turns a natural exponent into the base-two one the hardware computes.
pub const LOG2E: &str = "0x3fb8aa3b";
/// `ln(2)`, which turns the hardware's base-two logarithm into a natural one.
pub const LN2: &str = "0x3f317218";
/// The reciprocal of a full turn, which is the unit the hardware's sine and cosine take.
pub const INVERSE_TURN: &str = "0x3e22f983";

/// Rewrites the previous architecture's wait counters into the ones this target has.
///
/// **`vmcnt` and `lgkmcnt` do not exist on `gfx12`.** They were split into a load counter, a store
/// counter, a local-memory counter and a scalar counter, and the assembler still accepts the old
/// mnemonic with the old encoding — so a source written against the previous architecture assembles
/// without a word and runs on behaviour nobody documents. That is not a theoretical worry: this
/// backend ordered a published row ahead of the atomic that announces it with `vmcnt(0)`, which on
/// this target is the counter for *loads*.
///
/// Which counters a wait has to name depends on what is outstanding where it sits, so this reads the
/// instructions it has just been handed rather than trusting the caller. A label makes everything
/// outstanding again, because a backward edge can carry anything into it — that errs towards waiting
/// for more, which is the safe direction.
pub fn native_waits(lines: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(lines.len());
    let (mut stores, mut shared, mut scalar) = (false, false, false);
    for line in lines {
        let code = line.split("//").next().unwrap_or("").trim().to_string();
        if code.ends_with(':') && !code.starts_with('.') || code.starts_with(".L") {
            stores = true;
            shared = true;
            scalar = true;
            out.push(line);
            continue;
        }
        if let Some(body) = code.strip_prefix("s_waitcnt ") {
            let count = |name: &str| -> Option<u32> {
                let at = body.find(name)?;
                let rest = &body[at + name.len() + 1..];
                let end = rest.find(')')?;
                rest[..end].parse().ok()
            };
            if let Some(limit) = count("vmcnt") {
                out.push(format!("        s_wait_loadcnt {limit:#x}"));
                if limit == 0 && stores {
                    out.push("        s_wait_storecnt 0x0".to_string());
                    stores = false;
                }
            }
            if let Some(limit) = count("lgkmcnt") {
                if shared {
                    out.push(format!("        s_wait_dscnt {limit:#x}"));
                }
                if scalar || !shared {
                    out.push(format!("        s_wait_kmcnt {limit:#x}"));
                }
                if limit == 0 {
                    shared = false;
                    scalar = false;
                }
            }
            continue;
        }
        if code.starts_with("global_store")
            || code.starts_with("buffer_store")
            || code.starts_with("flat_store")
            || code.starts_with("global_atomic")
        {
            stores = true;
        }
        if code.starts_with("ds_") {
            shared = true;
        }
        if code.starts_with("s_load") {
            scalar = true;
        }
        out.push(line);
    }
    out
}

/// **The vector-memory loads a wave has in flight, in the order it issued them** (TF-P02-095 S16).
/// Loads complete in that order, so the wait for one is the count of loads issued after it, and a
/// load already waited for — or issued before one that was — needs no wait at all. A pipelined
/// loop compares what it leaves in flight with what it found, the next step's loads renamed to
/// its own, so a wait count in it cannot drift from the order the loop actually issues.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LoadQueue {
    loads: Vec<(String, usize)>,
}

impl LoadQueue {
    /// `count` loads, named `tag`, issued now. Those behind others of the same name are waited for with them.
    pub fn issue(&mut self, tag: &str, count: usize) {
        match self.loads.last_mut() {
            Some((last, own)) if last == tag => *own += count,
            _ => self.loads.push((tag.to_string(), count)),
        }
    }

    /// The loads that may still be in flight.
    pub fn count(&self) -> usize {
        self.loads.iter().map(|(_, count)| count).sum()
    }

    /// Whether these are the last of the loads of `found`: the others were waited for.
    pub fn ends(&self, found: &Self) -> bool {
        found.loads.ends_with(&self.loads)
    }

    /// The wait for the loads named `tag`, if they may still be in flight.
    pub fn wait(&mut self, out: &mut Source, tag: &str) {
        if let Some(at) = self.loads.iter().position(|(name, _)| name == tag) {
            let after: usize = self.loads[at + 1..].iter().map(|(_, count)| count).sum();
            out.line(&format!("s_waitcnt vmcnt({after})"));
            self.loads.drain(..=at);
        }
    }

    /// At a loop's back edge: the loads named `next …` become the next iteration's own.
    pub fn next_step(&mut self) {
        for (name, _) in &mut self.loads {
            if let Some(own) = name.strip_prefix("next ") {
                *name = own.to_string();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::with_spares;

    /// **A spare is a register the text names nowhere**: whole free pairs go first, then the free half of a named one.
    #[test]
    fn a_spare_register_is_named_nowhere_else() {
        let named: Vec<String> = (2..104)
            .filter(|own| ![7, 20, 21].contains(own))
            .map(|own| format!("s_mov_b32 s{own}, 0"))
            .collect();
        let text =
            named.join("\n") + "\n// s20 in a comment\nv_mov_b32 v0, s%0\ns_mov_b32 s%2, s%1";
        let filled = with_spares(&text);
        assert!(filled.ends_with("v_mov_b32 v0, s20\ns_mov_b32 s7, s21"));
        assert_eq!(with_spares("s_mov_b32 s4, 0"), "s_mov_b32 s4, 0");
        // `s%1` is no part of `s%10`
        let many: Vec<String> = (0..11).map(|own| format!("s%{own}")).collect();
        let filled = with_spares(&many.join(" "));
        assert_eq!(filled, "s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 s12");
    }

    #[test]
    #[should_panic(expected = "leaves 1 scalar registers free")]
    fn a_program_without_a_spare_register_is_refused() {
        let named: Vec<String> = (3..104).map(|own| format!("s_mov_b32 s{own}, 0")).collect();
        with_spares(&(named.join("\n") + "\ns_mov_b32 s%0, s%1"));
    }
}
