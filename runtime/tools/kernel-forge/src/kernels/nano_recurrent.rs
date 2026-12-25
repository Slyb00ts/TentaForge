// =============================================================================
// File: nano_recurrent.rs
// Description: The recurrent heads of a NemoChonk Nano block on gfx1201: the causal convolution of the projected rows with the unit norm of their queries and keys, and the delta rule of a value row across consecutive tokens.
// Example: kernel-forge nano-delta backends/amd/asm/nano_delta_gfx1201_v1.s
// =============================================================================

//! Both programs keep their loads ahead of their arithmetic, which otherwise waits for memory on every row. The order
//! of the arithmetic is the one of a row alone. What a seat keeps lies in its record, whose address the first word of the
//! seat's entry has ([`super::nano_step`]).

use super::nano_product::ops;
use crate::asm::Source;
use crate::weave::{Item, MemoryLine, Weave};

/// `x / sqrt(energy + eps)` needs the sum of 128 squares, four of them a lane: the balanced tree over the 32 lanes.
pub(super) fn over_lanes(out: &mut Source, sum: u32, scratch: u32) {
    for mask in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_f32_dpp v{sum}, v{sum}, v{sum} row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.line(&format!("v_permlanex16_b32 v{scratch}, v{sum}, s40, s41"));
    out.line(&format!("v_add_f32 v{sum}, v{scratch}, v{sum}"));
}

/// Rows one wave of the convolution walks. `rows.rs` cuts a block by the same number.
const SLICE_ROWS: u32 = 32;

/// A wave owns 128 channels of up to 32 rows. Vectors in front of the values are normalized.
pub fn mix() -> String {
    let mut out = Source::new(
        "nano_rows_mix_gfx1201_v1.s",
        "Nano's causal convolution of four taps with its SiLU over 128 channels of up to 32 rows a wave, and the unit norm of a query or a key.",
    );
    out.comment("mixed, projected, the seat's entry, taps");
    out.comment("channels, rows, vectors with a norm, log2 of the slices of a vector, where the history begins in the record");
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dword s42, s[0:1], 0x30
s_waitcnt lgkmcnt(0)
s_load_dwordx2 s[44:45], s[8:9], 0x0
s_waitcnt lgkmcnt(0)
s_add_u32 s8, s44, s42
s_addc_u32 s9, s45, 0
s_lshr_b32 s16, ttmp9, s15
s_bfm_b32 s17, s15, 0
s_and_b32 s17, ttmp9, s17
s_lshl_b32 s18, s17, 5
s_cmp_ge_u32 s18, s13
s_cbranch_scc1 .Ldone
s_lshl_b32 s19, s12, 2
s_sub_u32 s20, s13, s18
s_min_u32 s20, s20, 32
s_mov_b32 s40, 0x76543210
s_mov_b32 s41, 0xfedcba98
s_lshl_b32 s21, s16, 9
v_lshlrev_b32 v1, 4, v0
v_add_u32 v1, s21, v1
v_lshlrev_b32 v2, 2, v1",
    );
    out.comment("taps of the lane's four channels: v[16:31]");
    for channel in 0..4 {
        let v = 16 + 4 * channel;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v2, s[10:11] offset:{}",
            v + 3,
            16 * channel
        ));
    }
    out.comment("the slice's first row");
    ops(
        &mut out,
        "s_mul_i32 s22, s18, s19
s_add_u32 s6, s6, s22
s_addc_u32 s7, s7, 0
s_add_u32 s4, s4, s22
s_addc_u32 s5, s5, 0
s_mov_b32 s24, s6
s_mov_b32 s25, s7",
    );
    out.comment("the three rows before it: v[32:43], from the history or from the block");
    ops(
        &mut out,
        "s_cmp_eq_u32 s17, 0
s_cselect_b32 s26, s8, s6
s_cselect_b32 s27, s9, s7
s_cbranch_scc1 .Lbefore
s_mul_i32 s22, s19, 3
s_sub_u32 s26, s26, s22
s_subb_u32 s27, s27, 0",
    );
    out.label(".Lbefore");
    let advance = |out: &mut Source, pair: u32| {
        out.line(&format!("s_add_u32 s{pair}, s{pair}, s19"));
        out.line(&format!("s_addc_u32 s{0}, s{0}, 0", pair + 1));
    };
    for lag in 0..3 {
        let v = 32 + 4 * lag;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v1, s[26:27]",
            v + 3
        ));
        advance(&mut out, 26);
    }
    out.comment("every row of the slice: v[44:171]");
    out.line("s_mov_b32 s23, s20");
    let row = |i: u32| 44 + 4 * i;
    for i in 0..SLICE_ROWS {
        let v = row(i);
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v1, s[24:25]",
            v + 3
        ));
        advance(&mut out, 24);
        out.line(&format!("s_cmp_eq_u32 s23, {}", i + 1));
        out.line("s_cbranch_scc1 .Lissued");
    }
    out.label(".Lissued");
    out.comment("the first of several slices leaves the block's last three rows as the history, once it has read it");
    ops(
        &mut out,
        "s_cmp_eq_u32 s17, 0
s_cbranch_scc0 .Lkept
s_cmp_gt_u32 s13, 32
s_cbranch_scc0 .Lkept
s_sub_u32 s22, s13, 3
s_mul_i32 s22, s22, s19
s_add_u32 s26, s6, s22
s_addc_u32 s27, s7, 0",
    );
    for lag in 0..3 {
        let v = 172 + 4 * lag;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v1, s[26:27]",
            v + 3
        ));
        advance(&mut out, 26);
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 s26, s8");
    out.line("s_mov_b32 s27, s9");
    for lag in 0..3 {
        let v = 172 + 4 * lag;
        out.line(&format!(
            "global_store_dwordx4 v1, v[{v}:{}], s[26:27]",
            v + 3
        ));
        advance(&mut out, 26);
    }
    out.label(".Lkept");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_cmp_ge_u32 s16, s14");
    out.line("s_cselect_b32 s28, 1, 0");
    let window = |i: u32| if i < 3 { 32 + 4 * i } else { row(i - 3) };
    for i in 0..SLICE_ROWS {
        for c in 0..4 {
            let tap = 16 + 4 * c;
            let y = 3 + c;
            out.line(&format!("v_mul_f32 v{y}, v{}, v{tap}", window(i) + c));
            for lag in 1..4 {
                out.line(&format!(
                    "v_fma_f32 v{y}, v{}, v{}, v{y}",
                    window(i + lag) + c,
                    tap + lag
                ));
            }
        }
        for c in 0..4 {
            out.line(&format!("v_mul_f32 v{}, 0xbfb8aa3b, v{}", 7 + c, 3 + c));
        }
        for c in 0..4 {
            out.line(&format!("v_exp_f32 v{0}, v{0}", 7 + c));
        }
        for c in 0..4 {
            out.line(&format!("v_add_f32 v{0}, 1.0, v{0}", 7 + c));
        }
        for c in 0..4 {
            out.line(&format!("v_rcp_f32 v{0}, v{0}", 7 + c));
        }
        for c in 0..4 {
            out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", 3 + c, 7 + c));
        }
        out.line("s_cmp_eq_u32 s28, 1");
        out.line(&format!("s_cbranch_scc1 .Lplain{i}"));
        out.line("v_mul_f32 v11, v3, v3");
        for c in 1..4 {
            out.line(&format!("v_fma_f32 v11, v{0}, v{0}, v11", 3 + c));
        }
        over_lanes(&mut out, 11, 12);
        ops(
            &mut out,
            "v_add_f32 v11, 0x358637bd, v11
v_sqrt_f32 v11, v11
v_rcp_f32 v11, v11",
        );
        for c in 0..4 {
            out.line(&format!("v_mul_f32 v{0}, v11, v{0}", 3 + c));
        }
        out.label(&format!(".Lplain{i}"));
        out.line("global_store_dwordx4 v1, v[3:6], s[4:5]");
        advance(&mut out, 4);
        out.line(&format!("s_cmp_eq_u32 s20, {}", i + 1));
        out.line(&format!("s_cbranch_scc1 .Lwalked{i}"));
    }
    out.comment("a lone slice leaves the last three rows of its window; behind row i they are inputs i-2 to i");

    for i in 0..SLICE_ROWS {
        out.label(&format!(".Lwalked{i}"));
        out.line("s_cmp_gt_u32 s13, 32");
        out.line("s_cbranch_scc1 .Lstored");
        for lag in 0..3 {
            let v = window(i + 1 + lag);
            out.line(&format!(
                "global_store_dwordx4 v1, v[{v}:{}], s[8:9]",
                v + 3
            ));
            advance(&mut out, 8);
        }
        out.line("s_branch .Lstored");
    }
    out.label(".Lstored");
    out.line("s_wait_storecnt 0x0");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Values of one head that a wave steps, in two sets of four. A value has eight lanes, and a lane holds sixteen words of its
/// state, four each of four of the sum's 32 lanes. `plan.rs` counts the groups by it.
const VALUES: usize = 8;
/// The parts of a row in the order the rule takes them: three keys with their values and strengths, then the query.
const PARTS: usize = 4;
/// Parts in registers or on their way: two rows.
const SLOTS: usize = 2 * PARTS;

/// The banks of the first word of every four: the state's by set and place, a key's by place, and the sums' by set and
/// place. A dual instruction that reads six registers takes between 1.7 and 6 clocks by the banks they lie in. Of 260 maps
/// measured on a card this one is the cheapest: 27 clocks for the products with a key and 25.5 for its update.
const STATE_BANKS: [[usize; 4]; 2] = [[3, 0, 1, 0], [3, 2, 3, 2]];
const KEY_BANKS: [usize; 4] = [2, 3, 0, 1];
const SUM_BANKS: [[usize; 4]; 2] = [[3, 2, 2, 3], [1, 0, 3, 0]];

/// Where the delta rule keeps what: the first register of each.
struct Places {
    state: [[usize; 4]; 2],
    keys: [[usize; 4]; SLOTS],
    /// The two values of a lane.
    values: [usize; SLOTS],
    /// The strength of a key, and in a query's slot the exponent of the row behind.
    rates: [usize; SLOTS],
    sums: [[usize; 4]; 2],
    answers: [[usize; 4]; 2],
    answer: usize,
    error: usize,
    decay: usize,
    state_at: usize,
    keys_at: [usize; PARTS],
    values_at: [usize; PARTS - 1],
    rates_at: [usize; PARTS],
    answer_at: usize,
}

impl Places {
    fn new() -> Self {
        let mut free = [true; 256];
        let mut take = |count: usize, banks: &[usize]| {
            let at = (0..=free.len() - count)
                .find(|at| {
                    banks.contains(&(at % 4)) && free[*at..at + count].iter().all(|own| *own)
                })
                .expect("the delta rule has too many registers");
            free[at..at + count].fill(false);
            at
        };
        const ANY: [usize; 4] = [0, 1, 2, 3];
        // the first four are the head's scratch until the state is loaded
        let scratch = take(4, &[0]);
        let mut single = || take(1, &ANY);
        let state_at = single();
        let keys_at = [(); PARTS].map(|()| single());
        let values_at = [(); PARTS - 1].map(|()| single());
        let rates_at = [(); PARTS].map(|()| single());
        let answer_at = single();
        // fours of one bank lie side by side, and the rest fills what is left between them
        let (mut state, mut keys) = ([[0; 4]; 2], [[0; 4]; SLOTS]);
        for bank in 0..4 {
            for (own, banks) in state.iter_mut().zip(STATE_BANKS) {
                for (at, _) in own.iter_mut().zip(banks).filter(|(_, own)| *own == bank) {
                    *at = take(4, &[bank]);
                }
            }
            for own in &mut keys {
                for (at, _) in own
                    .iter_mut()
                    .zip(KEY_BANKS)
                    .filter(|(_, own)| *own == bank)
                {
                    *at = take(4, &[bank]);
                }
            }
        }
        let mut sums = || SUM_BANKS.map(|set| set.map(|bank| take(1, &[bank])));
        let (sums, answers) = (sums(), sums());
        assert_eq!(scratch, 0);
        Self {
            state,
            keys,
            error: take(2, &[0]),
            answer: take(2, &[0, 2]),
            decay: take(2, &ANY),
            values: [(); SLOTS].map(|()| take(2, &ANY)),
            rates: [(); SLOTS].map(|()| take(1, &[2, 3])),
            sums,
            answers,
            state_at,
            keys_at,
            values_at,
            rates_at,
            answer_at,
        }
    }

    /// Each set's products with a key, summed a lane of four words at a time in the order of the words.
    fn products(&self, key: &[usize; 4], sums: &[[usize; 4]; 2]) -> Vec<Item> {
        let mut items = Vec::new();
        for word in 0..4 {
            let op = if word == 0 { "mul" } else { "fmac" };
            for pair in [0, 2] {
                for (state, sums) in self.state.iter().zip(sums) {
                    let half = |at: usize| {
                        format!(
                            "v_dual_{op}_f32 v{}, v{}, v{}",
                            sums[at],
                            state[at] + word,
                            key[at] + word
                        )
                    };
                    items.push(Item::Line(format!("{} :: {}", half(pair), half(pair + 1))));
                }
            }
        }
        items
    }

    /// The answers of a row whose products are taken.
    fn answered(&self) -> Vec<Item> {
        let mut items = summed(&self.answers);
        let [first, second] = whole(&self.answers);
        items.push(Item::Line(format!(
            "v_dual_mul_f32 v{}, 0x3db504f3, v{first} :: v_dual_mul_f32 v{}, 0x3db504f3, v{second}",
            self.answer,
            self.answer + 1
        )));
        items
    }

    /// The store of a row's answers. The eight lanes of a value write the same word.
    fn stored(&self) -> MemoryLine {
        MemoryLine::Store(format!(
            "global_store_dwordx2 v{}, v[{}:{}], s[10:11]",
            self.answer_at,
            self.answer,
            self.answer + 1
        ))
    }

    /// The loads of a part into its slot, from the row at the pointers; with the query comes the exponent of the row behind.
    fn loaded(&self, slot: usize) -> Vec<MemoryLine> {
        let own = slot % PARTS;
        let load = |line: String| MemoryLine::Load(slot.to_string(), line);
        // the query is the first band of a row
        let band = self.keys_at[(own + 1) % PARTS];
        let quads = self.keys[slot].iter().enumerate();
        let mut loads: Vec<_> = quads
            .map(|(at, to)| {
                load(format!(
                    "global_load_dwordx4 v[{to}:{}], v{band}, s[4:5] offset:{}",
                    to + 3,
                    64 * at
                ))
            })
            .collect();
        let rate = self.rates[slot];
        if own < PARTS - 1 {
            let (to, from) = (self.values[slot], self.values_at[own]);
            loads.push(load(format!(
                "global_load_dwordx2 v[{to}:{}], v{from}, s[4:5]",
                to + 1
            )));
            let from = self.rates_at[1 + own];
            loads.push(load(format!("global_load_dword v{rate}, v{from}, s[6:7]")));
        } else {
            let from = self.rates_at[0];
            loads.push(load(format!(
                "global_load_dword v{rate}, v{from}, s[24:25]"
            )));
        }
        loads
    }

    /// The factor of a row's decay, twice, from the exponent in `v{from}`.
    fn decay_of(&self, from: usize) -> Vec<Item> {
        let (one, two) = (self.decay, self.decay + 1);
        [
            format!("v_mul_f32 v{one}, 0x3fb8aa3b, v{from}"),
            format!("v_exp_f32 v{one}, v{one}"),
            format!("v_mov_b32 v{two}, v{one}"),
        ]
        .map(Item::Line)
        .into()
    }

    /// The states of both sets, less than they were by the row's decay.
    fn decayed(&self) -> impl Iterator<Item = Item> {
        let fours = self.state.iter().flatten();
        fours.flat_map(|at| {
            [0, 2].map(|word| {
                Item::Line(format!(
                    "v_dual_mul_f32 v{0}, v{2}, v{0} :: v_dual_mul_f32 v{1}, v{3}, v{1}",
                    at + word,
                    at + word + 1,
                    self.decay,
                    self.decay + 1
                ))
            })
        })
    }

    /// The error of a key's values, times its strength.
    fn missed(&self, slot: usize) -> [Item; 2] {
        let [first, second] = whole(&self.sums);
        let (error, value, rate) = (self.error, self.values[slot], self.rates[slot]);
        [
            format!(
                "v_dual_sub_f32 v{error}, v{value}, v{first} :: v_dual_sub_f32 v{}, v{}, v{second}",
                error + 1,
                value + 1
            ),
            format!(
                "v_dual_mul_f32 v{error}, v{rate}, v{error} :: v_dual_mul_f32 v{0}, v{0}, v{rate}",
                error + 1
            ),
        ]
        .map(Item::Line)
    }

    /// Both states, and in each its error times the key. The halves take neighbouring words, for they may not read or write
    /// one bank.
    fn written(&self, key: &[usize; 4]) -> Vec<Item> {
        let [first, second] = &self.state;
        let mut items = Vec::new();
        for at in 0..4 {
            for word in 0..4 {
                let other = word ^ 1;
                items.push(Item::Line(format!(
                    "v_dual_fmac_f32 v{}, v{}, v{} :: v_dual_fmac_f32 v{}, v{}, v{}",
                    first[at] + word,
                    self.error,
                    key[at] + word,
                    second[at] + other,
                    self.error + 1,
                    key[at] + other
                )));
            }
        }
        items
    }

    /// One row: the decay of the states, three keys written into them, and the query's products. `parts` is the slot of its
    /// first part. Beside it run the answers of the row before. Its memory work stands in two bundles behind the sums of its
    /// first and third key, where the wave waits for the last addition anyway: the parts whose slots are free, which are two
    /// rows ahead, and the store of the answers. The first row has no row before.
    fn stepped(&self, weave: &mut Weave, out: &mut Source, parts: usize, first: bool) {
        const BEFORE: usize = 0;
        const DECAYED: usize = 1;
        let query = parts + PARTS - 1;
        let behind = (parts + PARTS) % SLOTS;
        let mut main = vec![Item::Open(BEFORE)];
        main.extend(self.decayed());
        for own in 0..PARTS - 1 {
            let slot = parts + own;
            let key = &self.keys[slot];
            // the third key's slot is waited for with the query's, whose exponent is due before the row ends
            let last = own == PARTS - 2;
            main.push(Item::Wait(if last { query } else { slot }.to_string()));
            if last {
                main.push(Item::Open(DECAYED));
            }
            main.extend(self.products(key, &self.sums));
            main.extend(summed(&self.sums));
            match own {
                0 if !first => {
                    main.push(block(NEXT));
                    let loads = [self.loaded(behind + 2), self.loaded(behind + 3)].concat();
                    main.push(Item::Bundle(loads));
                    main.push(block(AHEAD));
                }
                2 => {
                    main.push(Item::Close(BEFORE));
                    let mut all = if first {
                        Vec::new()
                    } else {
                        vec![self.stored()]
                    };
                    all.extend(self.loaded(parts));
                    all.extend(self.loaded(parts + 1));
                    main.push(Item::Bundle(all));
                    if !first {
                        main.push(block(ANSWERED));
                    }
                }
                _ => {}
            }
            main.extend(self.missed(slot));
            main.extend(self.written(key));
        }
        main.push(Item::Close(DECAYED));
        main.extend(self.products(&self.keys[query], &self.answers));
        let before = if first { Vec::new() } else { self.answered() };
        weave.run(out, main, vec![before, self.decay_of(self.rates[query])]);
    }
}

/// `s[24:25]`: the strengths of the row behind the pointers, or of the last one.
const NEXT: &str = "s_cmp_eq_u32 s26, 0
s_cselect_b32 s28, 0, s23
s_add_u32 s24, s6, s28
s_addc_u32 s25, s7, 0";

/// The pointers one row on, or still at the last one.
const AHEAD: &str = "s_mov_b32 s6, s24
s_mov_b32 s7, s25
s_cmp_eq_u32 s26, 0
s_cselect_b32 s27, 0, s22
s_cselect_b32 s29, 0, 1
s_add_u32 s4, s4, s27
s_addc_u32 s5, s5, 0
s_sub_u32 s26, s26, s29";

const ANSWERED: &str = "s_add_u32 s10, s10, s19
s_addc_u32 s11, s11, 0";

fn block(lines: &str) -> Item {
    Item::Block(lines.lines().map(str::to_owned).collect())
}

/// The other sums of the products: each set's value in every lane of its register of [`whole`].
///
/// The sum of a value is the one over 32 lanes of four words, which pair up at the distances 8, 4, 2, 1 and 16. A lane holds
/// four of them that lie 4 apart, so the first two additions stay in it.
fn summed(sums: &[[usize; 4]; 2]) -> Vec<Item> {
    let dual = |[a, b, c, d, e, f]: [usize; 6]| {
        Item::Line(format!(
            "v_dual_add_f32 v{a}, v{b}, v{c} :: v_dual_add_f32 v{d}, v{e}, v{f}"
        ))
    };
    let mut items: Vec<_> = sums
        .iter()
        .map(|own| dual([own[0], own[0], own[2], own[1], own[1], own[3]]))
        .collect();
    let ([a, b, ..], [c, d, ..]) = (sums[0], sums[1]);
    items.push(dual([a, a, b, d, c, d]));
    // a lane's third bit is the fifth of the lanes that hold a value
    for mask in [2, 1, 4] {
        items.extend(whole(sums).map(|sum| {
            Item::Line(format!(
                "v_add_f32_dpp v{sum}, v{sum}, v{sum} row_xmask:{mask} row_mask:0xf bank_mask:0xf"
            ))
        }));
    }
    items
}

/// The registers in which [`summed`] leaves the sums of both sets: an odd and an even one.
fn whole(sums: &[[usize; 4]; 2]) -> [usize; 2] {
    [sums[0][0], sums[1][1]]
}

/// **The delta rule of a head's values over the rows of a pass.** Arguments: `0x00` the mixed rows, `0x08` the strengths,
/// `0x10` the seat's entry, `0x18` the answers, `0x20` the local heads, `0x24` the rows, `0x28` where the states begin in the
/// record. One wave steps eight values of one head.
///
/// What it costs is measured on a card with the wave's own clock. A dependent step takes 5 clocks, one over the lanes 6. A
/// memory instruction between vector instructions takes 23, however many follow it at once up to sixteen, so a row has two
/// bundles of them. Loads alone in the empty slots of the sums cost two fifths of the whole.
pub fn delta() -> String {
    let own = Places::new();
    let mut out = Source::new(
        "nano_delta_gfx1201_v1.s",
        "Nano GDP. One wave for eight values of a local head, eight lanes a value. The state rows stay in registers across the entire pass, and the rows ahead load while one is stepped.",
    );
    out.comment("mixed, rates, the seat's entry, output, local heads, tokens, where the state begins in the record");
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
v_and_b32 v1, 31, v0
s_waitcnt lgkmcnt(0)
s_load_dwordx2 s[30:31], s[8:9], 0x0
s_mov_b32 s32, s14
s_lshl_b32 s14, ttmp9, {}
s_lshr_b32 s15, s14, 6
s_waitcnt lgkmcnt(0)
s_add_u32 s8, s30, s32
s_addc_u32 s9, s31, 0
s_cmp_eq_u32 s13, 0
s_cbranch_scc1 .Ldone
s_cmp_ge_u32 s15, s12
s_cbranch_scc1 .Ldone
s_cmp_gt_u32 s12, 24
s_cbranch_scc1 .Ldone",
            VALUES.ilog2()
        ),
    );
    out.comment("the wave's first value s14, its head s15; the lane's first value of its two v2");
    out.comment("the lane's first words in a row of 128: v1");
    ops(
        &mut out,
        "v_lshrrev_b32 v2, 3, v1
v_lshl_add_u32 v2, v2, 1, s14
v_bfe_u32 v3, v1, 2, 1
v_and_b32 v1, 3, v1
v_lshlrev_b32 v1, 4, v1
v_lshl_add_u32 v1, v3, 8, v1",
    );
    out.comment("offsets in a row: the state's, the query's and the keys', the values', the strengths', the answers'");
    let (state, keys, values, rates) = (own.state_at, own.keys_at, own.values_at, own.rates_at);
    ops(
        &mut out,
        &format!(
            "v_lshlrev_b32 v{state}, 9, v2
v_add_u32 v{state}, v{state}, v1
s_lshl_b32 s17, s15, 9
v_add_u32 v{}, s17, v1
s_lshl_b32 s18, s12, 9
v_lshlrev_b32 v{}, 2, v2
s_lshl_b32 s21, s12, 11
v_add_u32 v{}, s21, v{1}
s_lshl_b32 s19, s12, 8
s_lshl_b32 s16, s15, 2
v_mov_b32 v{}, s16
s_lshl_b32 s20, s12, 2",
            keys[0], own.answer_at, values[0], rates[0],
        ),
    );
    for (bands, step) in [(&keys[..], 18), (&values[..], 19), (&rates[..], 20)] {
        for pair in bands.windows(2) {
            out.line(&format!("v_add_u32 v{}, s{step}, v{}", pair[1], pair[0]));
        }
    }
    ops(
        &mut out,
        "s_mul_i32 s22, s12, 2816
s_lshl_b32 s23, s12, 4
s_sub_u32 s26, s13, 1",
    );
    let states = |out: &mut Source, op: &dyn Fn(usize) -> String| {
        for (set, fours) in own.state.iter().enumerate() {
            for (at, first) in fours.iter().enumerate() {
                out.line(&format!("{} offset:{}", op(*first), 512 * set + 64 * at));
            }
        }
    };
    let mut weave = Weave::default();
    states(&mut out, &|to| {
        format!("global_load_dwordx4 v[{to}:{}], v{state}, s[8:9]", to + 3)
    });
    out.line(&format!(
        "global_load_dword v{}, v{}, s[6:7]",
        own.decay + 1,
        rates[0]
    ));
    weave.loads.issue("first", 9);
    for row in 0..SLOTS / PARTS {
        let loads = (0..PARTS)
            .flat_map(|part| own.loaded(PARTS * row + part))
            .collect();
        let main = vec![block(NEXT), Item::Bundle(loads), block(AHEAD)];
        weave.run(&mut out, main, Vec::new());
    }
    weave.loads.wait(&mut out, "first");
    weave.run(&mut out, own.decay_of(own.decay + 1), Vec::new());
    let ends = |out: &mut Source| {
        ops(
            out,
            "s_sub_u32 s13, s13, 1
s_cmp_eq_u32 s13, 0
s_cbranch_scc1 .Lstepped",
        );
    };
    own.stepped(&mut weave, &mut out, 0, true);
    ends(&mut out);
    out.label(".Ltoken");
    let found = weave.loads.clone();
    for parts in [PARTS, 0] {
        own.stepped(&mut weave, &mut out, parts, false);
        ends(&mut out);
    }
    assert!(weave.loads == found, "a turn leaves the loads it found");
    out.line("s_branch .Ltoken");
    out.label(".Lstepped");
    let mut last = own.answered();
    last.push(Item::Bundle(vec![own.stored()]));
    weave.run(&mut out, last, Vec::new());
    out.line("s_waitcnt vmcnt(0)");
    states(&mut out, &|from| {
        format!(
            "global_store_dwordx4 v{state}, v[{from}:{}], s[8:9]",
            from + 3
        )
    });
    out.line("s_wait_storecnt 0x0");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::{VALUES, delta};
    use crate::kernels::wave::Grid;

    const KEY: usize = 128;
    const HEAD: usize = 64;

    fn floats(memory: &[u8], at: usize, count: usize) -> Vec<f32> {
        let words = memory[at..at + 4 * count].as_chunks::<4>().0.iter();
        words.map(|word| f32::from_le_bytes(*word)).collect()
    }

    /// The rule's sum: 32 lanes add four products each in order, then pair up at five distances.
    fn dot(state: &[f32], key: &[f32]) -> f32 {
        let mut sums: [f32; 32] = std::array::from_fn(|lane| {
            let (s, k) = (&state[4 * lane..][..4], &key[4 * lane..][..4]);
            (1..4).fold(s[0] * k[0], |sum, i| s[i].mul_add(k[i], sum))
        });
        for distance in [8, 4, 2, 1, 16] {
            sums = std::array::from_fn(|lane| sums[lane] + sums[lane ^ distance]);
        }
        sums[0]
    }

    /// **The delta rule steps every value of a head as a row alone does, bit for bit**, over one row to seven, which leave
    /// the loop behind either of its two rows, and reads no word before the load of it was waited for.
    ///
    /// **Mutation caught:** a level of the sum left out or taken before another, a slot loaded again before its last read,
    /// a wait short of one load, the second set's value or answer in the first one's place.
    #[test]
    fn the_delta_rule_is_every_row_stepped_alone() {
        let source = delta();
        let mut seed = 0x2545_f491_u32;
        let mut noise = move |reach: f32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            reach * ((seed % 20_001) as f32 / 10_000. - 1.)
        };
        for (heads, rows) in [(4, 1), (4, 2), (4, 3), (8, 4), (4, 7)] {
            let row_words = heads * (4 * KEY + 3 * HEAD);
            let (values, front) = (heads * HEAD, 64);
            let (entry, mixed, rates) = (0x100, 0x1000, 0x1000 + 4 * rows * row_words);
            let out = rates + 16 * rows * heads;
            let record = out + 4 * rows * values;
            let mut memory = vec![0_u8; record + front + 4 * values * KEY];
            let mut put =
                |at: usize, bytes: &[u8]| memory[at..at + bytes.len()].copy_from_slice(bytes);
            for (at, word) in [
                (0, mixed),
                (8, rates),
                (16, entry),
                (24, out),
                (entry, record),
            ] {
                put(at, &(word as u64).to_le_bytes());
            }
            for (at, word) in [(32, heads), (36, rows), (40, front)] {
                put(at, &(word as u32).to_le_bytes());
            }
            for at in 0..rows * row_words {
                put(mixed + 4 * at, &noise(0.3).to_le_bytes());
            }
            for at in 0..rows * 4 * heads {
                // a decay's exponent is not above zero
                let word = if at % (4 * heads) < heads {
                    -noise(2.).abs()
                } else {
                    noise(1.).abs()
                };
                put(rates + 4 * at, &word.to_le_bytes());
            }
            for at in 0..values * KEY {
                put(record + front + 4 * at, &noise(0.5).to_le_bytes());
            }
            let (rows_in, rates_in) = (
                floats(&memory, mixed, rows * row_words),
                floats(&memory, rates, rows * 4 * heads),
            );
            let mut held = floats(&memory, record + front, values * KEY);
            let mut grid = Grid::new(memory);
            grid.dispatch(&source, 32, (values / VALUES) as u32, 0);
            let answers = floats(&grid.memory, out, rows * values);
            let rows_in = rows_in.chunks(row_words).zip(rates_in.chunks(4 * heads));
            for (row, (mixed, rates)) in rows_in.enumerate() {
                for (value, state) in held.chunks_mut(KEY).enumerate() {
                    let head = value / HEAD;
                    let key = |band: usize| &mixed[(band * heads + head) * KEY..][..KEY];
                    let exponent = f32::from_bits(0x3fb8_aa3b) * rates[head];
                    let decay = f64::from(exponent).exp2() as f32;
                    state.iter_mut().for_each(|word| *word *= decay);
                    for write in 0..3 {
                        let given = mixed[4 * heads * KEY + write * values + value];
                        let error = rates[(write + 1) * heads + head]
                            * (given - dot(state, key(write + 1)));
                        for (word, k) in state.iter_mut().zip(key(write + 1)) {
                            *word = error.mul_add(*k, *word);
                        }
                    }
                    let answer = f32::from_bits(0x3db5_04f3) * dot(state, key(0));
                    let own = answers[row * values + value];
                    assert_eq!(
                        own.to_bits(),
                        answer.to_bits(),
                        "row {row} of {rows}, value {value}"
                    );
                }
            }
            let left = floats(&grid.memory, record + front, values * KEY);
            let same = left
                .iter()
                .zip(&held)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "the states behind {rows} rows of {heads} heads");
        }
    }
}
