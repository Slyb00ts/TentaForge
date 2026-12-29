// =============================================================================
// File: tops.rs
// Description: How a row of the Nano sparse attention that sees many positions finds its picks in a few reads.
// Example: tops::pick(&mut k, &row, "whole")?;
// =============================================================================

//! [`super::index_pick`] reads the scores of every position that a row sees six times. A row with more than [`KEPT`] whole
//! tiles of [`TILE`] positions reads much less here, and picks the same positions.
//!
//! **What it reads.** The scan leaves the largest score of every whole tile behind the scores of a row, its *tops*. The row
//! takes the [`KEPT`] tiles with the largest tops, of equal ones the earlier, and then reads the scores of those tiles and of
//! the tile that its sight ends in.
//!
//! **Why that is exact.** A position in another whole tile has [`KEPT`] positions before it, one in each kept tile: its top is
//! larger, or as large and earlier. A row takes [`super::PICKS`] positions, which are no more. For the same reason the last
//! top that was taken is a floor: no score below it is taken.
//!
//! On the GB10 the first walk may keep fewer tiles. It takes every tile
//! whose top reaches a trial floor. All omitted scores are strictly lower.
//! This is sufficient if at least as many scores reach the floor as the
//! row needs and all fit. Otherwise the ordinary walk over tops runs.
//!
//! **What it holds.** The scores of those tiles that stand on or above the floor, read once, where they fit ([`HELD`]). How many
//! do depends on the text, because the neighbours of a good position are good too: over whole prompts 44 % of the rows of
//! 32,768 to 65,536 positions had more, and 0.5 % of those of 131,072 and more.
//!
//! **Where they do not fit.** The row takes its picks among the ones that it does hold. The last of those is a floor for all,
//! since the row has that many on or above it, and the row reads its tiles again over that floor. Only where the floor does
//! not rise, because too many scores are equal, does every pass of the walk read the tiles again. Every way picks the same
//! positions.

use super::*;

/// Positions of a tile.
pub const TILE: u32 = CACHE_BLOCK;
/// Tiles that a row takes by their tops, one for each position that it picks.
const KEPT: u32 = PICKS;
const PICK_THREADS: u32 = 256;

/// Shared bytes of the digits.
pub(super) const DIGITS: u32 = 4 * 256 + 8 * 8;
/// Shared bytes behind those of the digits: two bits for each tile or slot, and the kept tiles. A slot is a position of a
/// kept tile, counted over the kept tiles.
const LARGER_AT: u32 = DIGITS;
const BITS: u32 = (1 << 20) / TILE / 8;
const EQUAL_AT: u32 = LARGER_AT + BITS;
const TILES_AT: u32 = EQUAL_AT + BITS;
/// Behind the kept tiles: how many scores a row holds, the scores, and the slot of each. They take what a block may share.
const HELD_AT: u32 = TILES_AT + 2 * KEPT;
const KEYS_AT: u32 = HELD_AT + 16;
const HELD: u32 = (Target::Sm121a.most_shared()[1] - KEYS_AT) / 6 / 16 * 16;
const HELD_SLOTS_AT: u32 = KEYS_AT + 4 * HELD;
pub(super) const SHARED: u32 = HELD_SLOTS_AT + 2 * HELD;
/// Loads of a thread that are under way together.
const UNDER_WAY: u32 = 4;
/// The slots of the kept tiles and of the one that the sight ends in, in whole turns of the threads.
const SLOTS: u32 = ((KEPT + 1) * TILE).next_multiple_of(PICK_THREADS);
const _: () = assert!(SLOTS / 8 <= BITS && SLOTS <= 1 << 16 && (1 << 20) / TILE <= 1 << 16);

/// Whether a row that sees `visible` positions has tops to choose from.
#[must_use]
pub const fn tiled(visible: usize) -> bool {
    visible / TILE as usize > KEPT as usize
}

/// Words of a row of scores whose scan sees `visible` positions: the scores, and its tops behind a whole number of tiles.
#[must_use]
pub const fn scored(visible: usize) -> usize {
    if tiled(visible) {
        let tile = TILE as usize;
        visible.next_multiple_of(tile) + visible / tile
    } else {
        visible
    }
}

/// Words from the first score of such a row to its first top.
#[must_use]
pub const fn first_top(visible: usize) -> usize {
    visible.next_multiple_of(TILE as usize)
}

/// For a scan over `visible` positions: whether its rows have tops, and the address of the first one of a row whose scores
/// begin at `scores`.
pub(super) fn tops_of(k: &mut KernelBuilder, visible: Reg, scores: Reg) -> (Reg, Reg) {
    let (tiled, at, tmp) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::B32),
    );
    k.line(format!(
        "setp.ge.u32 {tiled}, {visible}, {};",
        (KEPT + 1) * TILE
    ));
    k.line(format!("add.u32 {tmp}, {visible}, {};", TILE - 1));
    k.line(format!("and.b32 {tmp}, {tmp}, 0x{:08x};", !(TILE - 1)));
    k.line(format!("mad.wide.u32 {at}, {tmp}, 4, {scores};"));
    (tiled, at)
}

/// A score that a top may be made of: one that is not finite is a NaN, which every larger score keeps.
pub(super) fn topped(k: &mut KernelBuilder, score: Reg) -> Reg {
    let (value, finite) = (k.reg(RegClass::F32), k.reg(RegClass::Pred));
    k.line(format!("testp.finite.f32 {finite}, {score};"));
    k.line(format!("selp.f32 {value}, {score}, 0f7fc00000, {finite};"));
    value
}

/// What [`super::index_pick`] knows of its row.
pub(super) struct PickedRow {
    pub thread: Reg,
    pub lane: Reg,
    pub warp: Reg,
    pub smem: Reg,
    pub visible: Reg,
    /// Addresses of its first score and its first top, of its seat's blocks, of its list and of its word.
    pub scores: Reg,
    pub tops: Reg,
    pub table: Reg,
    pub list: Reg,
    pub raised: Reg,
}

/// One bit a thread stands for: whether what it holds is larger than the last one taken, or equal to it.
struct Marks {
    larger: Reg,
    equal: Reg,
}

/// Independent loads of consecutive groups of tile maxima.
fn load_tops(k: &mut KernelBuilder, tiles: Reg, at: Reg, tmp: Reg, from: Reg) -> Vec<(Reg, Reg)> {
    (0..UNDER_WAY)
        .map(|i| {
            let (score, there) = (k.reg(RegClass::F32), k.reg(RegClass::Pred));
            k.line(format!("add.u32 {tmp}, {at}, {};", i * PICK_THREADS));
            k.line(format!("setp.lt.u32 {there}, {tmp}, {tiles};"));
            k.line(format!("mov.f32 {score}, 0f00000000;"));
            k.line(format!(
                "@{there} ld.global.f32 {score}, [{from}+{}];",
                4 * i * PICK_THREADS
            ));
            (score, there)
        })
        .collect()
}

/// A successful histogram trial has fewer tiles than the ordinary
/// selection can keep. The last, incomplete tile always follows them.
struct TileFloor {
    active: Reg,
    kept: Reg,
    slots: Reg,
}

/// On a GB10, with clustered scores, a row of 2,048 picks typically
/// occupies fewer than 1,000 whole tiles. Estimate a lower bound from
/// the tops of *all* its tiles, with extra room for isolated scores.
/// The bin width and the rank affect the amount of work only.
fn try_floor(
    k: &mut KernelBuilder,
    row: &PickedRow,
    [tiles, need, held, bad]: [Reg; 4],
) -> Result<TileFloor, EmitError> {
    let PickedRow { thread, smem, .. } = *row;
    let [kept, slots, at, tmp, ignored] = regs(k, RegClass::B32);
    let [active, test] = regs(k, RegClass::Pred);
    let from = k.reg(RegClass::B64);
    let floor = k.reg(RegClass::F32);
    k.line(format!("setp.ne.u32 {bad}, {thread}, {thread};"));
    k.line(format!("setp.lt.u32 {test}, {tiles}, {};", 2 * KEPT));
    k.line(format!("selp.u32 {need}, 1056, 1280, {test};"));
    // The byte counters occupy 0..1024, the warp totals 1024..1056,
    // the boundary and counts 1056..1068, the fault word 1068..1072.
    const _: () = assert!(DIGITS >= 1072);
    k.line(format!("setp.eq.u32 {test}, {thread}, 0;"));
    k.line(format!("mov.u32 {tmp}, 0;"));
    k.line(format!("@{test} st.shared.u32 [{smem}+1068], {tmp};"));
    clear_digits(k, thread, smem);
    k.line(format!("mov.u32 {at}, {thread};"));
    k.label("sample_tops")?;
    k.line(format!("mad.wide.u32 {from}, {at}, 4, {};", row.tops));
    for (score, there) in load_tops(k, tiles, at, tmp, from) {
        unless_finite(k, score, bad);
        let [bin, one, count] = regs(k, RegClass::B32);
        // floor(8*x) clips only into the two end bins. A selected
        // bottom bin has no representable lower edge in this scale.
        k.line(format!("mul.rn.f32 {score}, {score}, 0f41000000;"));
        k.line(format!("cvt.rmi.s32.f32 {bin}, {score};"));
        k.line(format!("max.s32 {bin}, {bin}, -128;"));
        k.line(format!("min.s32 {bin}, {bin}, 127;"));
        k.line(format!("add.s32 {bin}, {bin}, 128;"));
        k.line(format!("mad.lo.u32 {bin}, {bin}, 4, {smem};"));
        k.line(format!("mov.u32 {one}, 1;"));
        k.line(format!(
            "@{there} atom.shared.add.u32 {count}, [{bin}], {one};"
        ));
    }
    k.line(format!("add.u32 {at}, {at}, {};", UNDER_WAY * PICK_THREADS));
    k.line(format!("setp.lt.u32 {test}, {at}, {tiles};"));
    k.line(format!("@{test} bra sample_tops;"));
    k.line(format!("mov.u32 {tmp}, 1;"));
    k.line(format!(
        "@{bad} atom.shared.or.b32 {ignored}, [{smem}+1068], {tmp};"
    ));
    let [bin, _] = digit_bounds(k, row, need, Some(kept));
    k.line(format!("ld.shared.u32 {tmp}, [{smem}+1068];"));
    k.line(format!("setp.ne.u32 {test}, {tmp}, 0;"));
    k.line(format!("setp.gt.or.u32 {test}, {kept}, {KEPT}, {test};"));
    k.line(format!("setp.eq.or.u32 {test}, {bin}, 0, {test};"));
    k.line(format!("@{test} bra.uni exact_tops;"));
    k.line(format!("add.s32 {bin}, {bin}, -128;"));
    k.line(format!("cvt.rn.f32.s32 {floor}, {bin};"));
    k.line(format!("mul.rn.f32 {floor}, {floor}, 0f3e000000;"));
    ordered(k, floor, held);
    // Keep every tie at the floor, including either sign of zero.
    k.line(format!("mov.u32 {need}, {KEPT};"));
    k.line(format!("setp.eq.u32 {active}, {thread}, {thread};"));
    k.line("bra.uni mark_tops;");
    k.label("exact_tops")?;
    k.line(format!("mov.u32 {kept}, {KEPT};"));
    k.line(format!("setp.ne.u32 {active}, {thread}, {thread};"));
    Ok(TileFloor {
        active,
        kept,
        slots,
    })
}

/// If the entire boundary bucket fits exactly, its low bits cannot
/// change membership. Include every tie and leave the order to the
/// bit scan. A partial set of held scores still needs a precise floor.
fn take_bucket(
    k: &mut KernelBuilder,
    row: &PickedRow,
    pass: u32,
    [need, held]: [Reg; 2],
    overflow: Option<Reg>,
    done: &str,
) {
    if k.target() != Target::Sm121a || !(1..=2).contains(&pass) {
        find_digit(k, row, pass, need, held);
        return;
    }
    let through = k.reg(RegClass::B32);
    let exact = k.reg(RegClass::Pred);
    let bounds = digit_bounds(k, row, need, Some(through));
    k.line(match overflow {
        Some(more) => format!("setp.eq.and.u32 {exact}, {through}, {need}, !{more};"),
        None => format!("setp.eq.u32 {exact}, {through}, {need};"),
    });
    hold_digit(k, pass, need, held, bounds);
    k.line(format!("@{exact} bra.uni {done};"));
}

/// The picks of `row`, and the end of the program; or a branch to `whole` with nothing left behind but what the walk there
/// overwrites. Every thread of the block takes the same way.
/// # Errors
/// A label that is taken.
pub(super) fn pick(k: &mut KernelBuilder, row: &PickedRow, whole: &str) -> Result<(), EmitError> {
    let PickedRow { thread, smem, .. } = *row;
    let [tiles, need, held, tmp, at, key] = regs(k, RegClass::B32);
    let [bad, test, again] = regs(k, RegClass::Pred);
    let score = k.reg(RegClass::F32);
    let from = k.reg(RegClass::B64);
    k.line(format!(
        "shr.u32 {tiles}, {}, {};",
        row.visible,
        TILE.ilog2()
    ));
    k.line(format!("setp.le.u32 {test}, {tiles}, {KEPT};"));
    k.line(format!("@{test} bra {whole};"));

    let trial = if k.target() == Target::Sm121a {
        Some(try_floor(k, row, [tiles, need, held, bad])?)
    } else {
        None
    };
    let kept = trial
        .as_ref()
        .map_or_else(|| KEPT.to_string(), |t| t.kept.to_string());
    let slots = trial
        .as_ref()
        .map_or_else(|| SLOTS.to_string(), |t| t.slots.to_string());

    // The last top that the row takes, and how many of its equals.
    k.line(format!("setp.ne.u32 {bad}, {thread}, {thread};"));
    k.line(format!("mov.u32 {need}, {KEPT};"));
    k.line(format!("mov.u32 {held}, 0;"));
    for pass in 0..4 {
        clear_digits(k, thread, smem);
        k.line(format!("mov.u32 {at}, {thread};"));
        k.line(format!("setp.ge.u32 {test}, {at}, {tiles};"));
        k.line(format!("@{test} bra topped_{pass};"));
        k.label(&format!("top_{pass}"))?;
        k.line(format!("mad.wide.u32 {from}, {at}, 4, {};", row.tops));
        let loaded = load_tops(k, tiles, at, tmp, from);
        for (score, there) in loaded {
            if pass == 0 {
                unless_finite(k, score, bad);
            }
            ordered(k, score, key);
            count_digit(k, (key, held), pass, smem, Some(there));
        }
        k.line(format!("add.u32 {at}, {at}, {};", UNDER_WAY * PICK_THREADS));
        k.line(format!("setp.lt.u32 {again}, {at}, {tiles};"));
        k.line(format!("@{again} bra top_{pass};"));
        k.label(&format!("topped_{pass}"))?;
        take_bucket(k, row, pass, [need, held], None, "mark_tops");
    }
    if trial.is_some() {
        k.label("mark_tops")?;
    }

    // A warp's lanes hold the tops of 32 tiles that follow each other, a word of either kind of bits.
    let (words, word) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    clear_bits(k, row, (1 << 20) / TILE);
    k.line(format!("add.u32 {words}, {tiles}, {};", PICK_THREADS - 1));
    k.line(format!("shr.u32 {words}, {words}, 8;"));
    k.line(format!("mov.u32 {at}, {thread};"));
    k.line(format!("mad.lo.u32 {word}, {}, 4, {smem};", row.warp));
    k.line(format!("mov.u32 {tmp}, 0;"));
    k.label("mark_tiles")?;
    k.line(format!("setp.lt.u32 {test}, {at}, {tiles};"));
    k.line(format!("mov.f32 {score}, 0f00000000;"));
    k.line(format!("mad.wide.u32 {from}, {at}, 4, {};", row.tops));
    k.line(format!("@{test} ld.global.f32 {score}, [{from}];"));
    ordered(k, score, key);
    let marks = compare(k, key, held, test);
    keep_marks(k, &marks, word);
    k.line(format!("add.u32 {at}, {at}, {PICK_THREADS};"));
    k.line(format!("add.u32 {word}, {word}, 32;"));
    k.line(format!("add.u32 {tmp}, {tmp}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {tmp}, {words};"));
    k.line(format!("@{again} bra mark_tiles;"));
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {words}, {words}, 31;"));
    k.line(format!("shr.u32 {words}, {words}, 5;"));
    in_order(k, row, "tiles", words, need, |k, place, tile| {
        let (to, short) = (k.reg(RegClass::B32), k.reg(RegClass::B16));
        k.line(format!("mad.lo.u32 {to}, {place}, 2, {smem};"));
        k.line(format!("cvt.u16.u32 {short}, {tile};"));
        k.line(format!("st.shared.u16 [{to}+{TILES_AT}], {short};"));
    })?;

    // The scores of those tiles and of the last one, sixteen threads a tile. Only those on or above the floor count.
    let [slot, tile, position, floor] = regs(k, RegClass::B32);
    k.line(format!("mov.u32 {floor}, {held};"));
    let slot_tile = |k: &mut KernelBuilder, slot: Reg, tile: Reg, position: Reg| {
        let (at, short, last) = (
            k.reg(RegClass::B32),
            k.reg(RegClass::B16),
            k.reg(RegClass::Pred),
        );
        k.line(format!("shr.u32 {at}, {slot}, {};", TILE.ilog2()));
        k.line(format!("setp.ge.u32 {last}, {at}, {kept};"));
        k.line(format!("sub.u32 {tile}, {at}, {kept};"));
        k.line(format!("add.u32 {tile}, {tile}, {tiles};"));
        k.line(format!("mad.lo.u32 {at}, {at}, 2, {smem};"));
        k.line(format!("mov.u16 {short}, 0;"));
        k.line(format!(
            "@!{last} ld.shared.u16 {short}, [{at}+{TILES_AT}];"
        ));
        k.line(format!("@!{last} cvt.u32.u16 {tile}, {short};"));
        k.line(format!("and.b32 {position}, {slot}, {};", TILE - 1));
        k.line(format!(
            "mad.lo.u32 {position}, {tile}, {TILE}, {position};"
        ));
    };
    let slot_key = |k: &mut KernelBuilder| {
        let counts = k.reg(RegClass::Pred);
        slot_tile(k, slot, tile, position);
        // Slots behind the last tile name tiles past the sight.
        k.line(format!("setp.lt.u32 {test}, {position}, {};", row.visible));
        k.line(format!("mov.f32 {score}, 0f00000000;"));
        k.line(format!(
            "mad.wide.u32 {from}, {position}, 4, {};",
            row.scores
        ));
        k.line(format!("@{test} ld.global.f32 {score}, [{from}];"));
        ordered(k, score, key);
        k.line(format!("setp.ge.and.u32 {counts}, {key}, {floor}, {test};"));
        counts
    };

    // Hold the scores on or above the floor, each warp behind what the others hold already.
    let [total, below, place, one] = regs(k, RegClass::B32);
    let more = k.reg(RegClass::Pred);
    k.label("read")?;
    k.line("bar.sync 0;");
    k.line(format!("setp.eq.u32 {test}, {thread}, 0;"));
    k.line(format!("mov.u32 {tmp}, 0;"));
    k.line(format!("@{test} st.shared.u32 [{smem}+{HELD_AT}], {tmp};"));
    k.line("bar.sync 0;");
    k.line(format!("mov.u32 {below}, %lanemask_lt;"));
    k.line(format!("mov.u32 {slot}, {thread};"));
    if trial.is_some() {
        // The extra tile is the partial one. Keep the loop bounds
        // uniform, including for the last warp's ballot.
        k.line(format!(
            "mad.lo.u32 {slots}, {kept}, {TILE}, {};",
            TILE + PICK_THREADS - 1
        ));
        k.line(format!(
            "and.b32 {slots}, {slots}, 0x{:08x};",
            !(PICK_THREADS - 1)
        ));
    }
    k.label("hold")?;
    let mut read = Vec::new();
    for i in 0..UNDER_WAY {
        let [own, tile, position] = regs(k, RegClass::B32);
        let (score, there, from) = (
            k.reg(RegClass::F32),
            k.reg(RegClass::Pred),
            k.reg(RegClass::B64),
        );
        k.line(format!("add.u32 {own}, {slot}, {};", i * PICK_THREADS));
        slot_tile(k, own, tile, position);
        k.line(format!("setp.lt.u32 {there}, {position}, {};", row.visible));
        k.line(format!("mov.f32 {score}, 0f00000000;"));
        k.line(format!(
            "mad.wide.u32 {from}, {position}, 4, {};",
            row.scores
        ));
        k.line(format!("@{there} ld.global.f32 {score}, [{from}];"));
        read.push((own, score, there));
    }
    for (own, score, there) in read {
        let [ballot, many, base] = regs(k, RegClass::B32);
        let [counts, first, fits] = regs(k, RegClass::Pred);
        let short = k.reg(RegClass::B16);
        unless_finite(k, score, bad);
        ordered(k, score, key);
        k.line(format!(
            "setp.ge.and.u32 {counts}, {key}, {floor}, {there};"
        ));
        k.line(format!(
            "vote.sync.ballot.b32 {ballot}, {counts}, 0xffffffff;"
        ));
        k.line(format!("popc.b32 {many}, {ballot};"));
        k.line(format!("setp.eq.u32 {first}, {}, 0;", row.lane));
        k.line(format!("mov.u32 {base}, 0;"));
        k.line(format!(
            "@{first} atom.shared.add.u32 {base}, [{smem}+{HELD_AT}], {many};"
        ));
        k.line(format!(
            "shfl.sync.idx.b32 {base}, {base}, 0, 0x1f, 0xffffffff;"
        ));
        k.line(format!("and.b32 {ballot}, {ballot}, {below};"));
        k.line(format!("popc.b32 {place}, {ballot};"));
        k.line(format!("add.u32 {place}, {place}, {base};"));
        k.line(format!(
            "setp.lt.and.u32 {fits}, {place}, {HELD}, {counts};"
        ));
        k.line(format!("mad.lo.u32 {tmp}, {place}, 4, {smem};"));
        k.line(format!("@{fits} st.shared.u32 [{tmp}+{KEYS_AT}], {key};"));
        k.line(format!("mad.lo.u32 {tmp}, {place}, 2, {smem};"));
        k.line(format!("cvt.u16.u32 {short}, {own};"));
        k.line(format!(
            "@{fits} st.shared.u16 [{tmp}+{HELD_SLOTS_AT}], {short};"
        ));
    }
    k.line(format!(
        "add.u32 {slot}, {slot}, {};",
        UNDER_WAY * PICK_THREADS
    ));
    k.line(format!("setp.lt.u32 {again}, {slot}, {slots};"));
    k.line(format!("@{again} bra hold;"));
    raise(k, bad, row.raised);
    k.line("bar.sync 0;");
    k.line(format!("ld.shared.u32 {total}, [{smem}+{HELD_AT}];"));
    k.line(format!("setp.gt.u32 {more}, {total}, {HELD};"));
    if let Some(trial) = &trial {
        // Every score in an omitted tile is strictly below this
        // floor. Accept only a complete set that contains all picks.
        k.line(format!("setp.lt.or.u32 {test}, {total}, {PICKS}, {more};"));
        k.line(format!("and.pred {test}, {test}, {};", trial.active));
        k.line(format!("@{test} bra.uni exact_tops;"));
    }
    k.line(format!("min.u32 {total}, {total}, {HELD};"));
    // The last score that the row takes, and how many of its equals, among those that it holds.
    k.line(format!("mov.u32 {need}, {PICKS};"));
    k.line(format!("mov.u32 {held}, 0;"));
    for pass in 0..4 {
        clear_digits(k, thread, smem);
        k.line(format!("mov.u32 {at}, {thread};"));
        k.line(format!("setp.ge.u32 {test}, {at}, {total};"));
        k.line(format!("@{test} bra held_{pass};"));
        k.label(&format!("holds_{pass}"))?;
        k.line(format!("mad.lo.u32 {tmp}, {at}, 4, {smem};"));
        k.line(format!("ld.shared.u32 {key}, [{tmp}+{KEYS_AT}];"));
        count_digit(k, (key, held), pass, smem, None);
        k.line(format!("add.u32 {at}, {at}, {PICK_THREADS};"));
        k.line(format!("setp.lt.u32 {again}, {at}, {total};"));
        k.line(format!("@{again} bra holds_{pass};"));
        k.label(&format!("held_{pass}"))?;
        take_bucket(k, row, pass, [need, held], Some(more), "held_floor");
    }
    if trial.is_some() {
        k.label("held_floor")?;
    }
    // Too many: what some of them end at is a floor for all, and a higher one.
    k.line(format!("@!{more} bra all_held;"));
    k.line(format!("setp.eq.u32 {test}, {held}, {floor};"));
    k.line(format!("@{test} bra level;"));
    k.line(format!("mov.u32 {floor}, {held};"));
    k.line("bra read;");
    k.label("all_held")?;
    clear_bits(k, row, SLOTS);
    k.line(format!("mov.u32 {one}, 1;"));
    k.line(format!("mov.u32 {at}, {thread};"));
    k.line(format!("setp.ge.u32 {test}, {at}, {total};"));
    k.line(format!("@{test} bra marked;"));
    k.label("mark_held")?;
    {
        let (short, there) = (k.reg(RegClass::B16), k.reg(RegClass::Pred));
        let [bit, old] = regs(k, RegClass::B32);
        k.line(format!("mad.lo.u32 {tmp}, {at}, 4, {smem};"));
        k.line(format!("ld.shared.u32 {key}, [{tmp}+{KEYS_AT}];"));
        k.line(format!("mad.lo.u32 {tmp}, {at}, 2, {smem};"));
        k.line(format!("ld.shared.u16 {short}, [{tmp}+{HELD_SLOTS_AT}];"));
        k.line(format!("cvt.u32.u16 {slot}, {short};"));
        k.line(format!("setp.eq.u32 {there}, {at}, {at};"));
        let marks = compare(k, key, held, there);
        k.line(format!("shr.u32 {tmp}, {slot}, 5;"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, 4, {smem};"));
        k.line(format!("and.b32 {bit}, {slot}, 31;"));
        k.line(format!("shl.b32 {bit}, {one}, {bit};"));
        for (mark, to) in [(marks.larger, LARGER_AT), (marks.equal, EQUAL_AT)] {
            k.line(format!(
                "@{mark} atom.shared.or.b32 {old}, [{tmp}+{to}], {bit};"
            ));
        }
    }
    k.line(format!("add.u32 {at}, {at}, {PICK_THREADS};"));
    k.line(format!("setp.lt.u32 {again}, {at}, {total};"));
    k.line(format!("@{again} bra mark_held;"));
    k.label("marked")?;
    k.line("bra marks;");

    // The same where too many are equal: every pass reads the kept tiles again.
    k.label("level")?;
    k.line(format!("mov.u32 {need}, {PICKS};"));
    k.line(format!("mov.u32 {held}, 0;"));
    for pass in 0..4 {
        clear_digits(k, thread, smem);
        k.line(format!("mov.u32 {slot}, {thread};"));
        k.label(&format!("score_{pass}"))?;
        let counts = slot_key(k);
        count_digit(k, (key, held), pass, smem, Some(counts));
        k.line(format!("add.u32 {slot}, {slot}, {PICK_THREADS};"));
        k.line(format!("setp.lt.u32 {again}, {slot}, {slots};"));
        k.line(format!("@{again} bra score_{pass};"));
        find_digit(k, row, pass, need, held);
    }

    // Their slots as bits, in the order of the positions.
    clear_bits(k, row, SLOTS);
    k.line(format!("mov.u32 {slot}, {thread};"));
    k.line(format!("mad.lo.u32 {word}, {}, 4, {smem};", row.warp));
    k.label("mark_slots")?;
    let counts = slot_key(k);
    let marks = compare(k, key, held, counts);
    keep_marks(k, &marks, word);
    k.line(format!("add.u32 {word}, {word}, 32;"));
    k.line(format!("add.u32 {slot}, {slot}, {PICK_THREADS};"));
    k.line(format!("setp.lt.u32 {again}, {slot}, {slots};"));
    k.line(format!("@{again} bra mark_slots;"));
    k.label("marks")?;
    k.line("bar.sync 0;");
    k.line(format!(
        "mov.u32 {words}, {};",
        SLOTS.div_ceil(32 * PICK_THREADS)
    ));
    in_order(k, row, "slots", words, need, |k, place, slot| {
        let [tile, position, id] = regs(k, RegClass::B32);
        let from = k.reg(RegClass::B64);
        slot_tile(k, slot, tile, position);
        k.line(format!("mad.wide.u32 {from}, {tile}, 4, {};", row.table));
        k.line(format!("ld.global.u32 {id}, [{from}];"));
        k.line(format!(
            "bfi.b32 {id}, {id}, {position}, {}, 28;",
            CACHE_BLOCK.ilog2()
        ));
        k.line(format!("mad.wide.u32 {from}, {place}, 4, {};", row.list));
        k.line(format!("st.global.u32 [{from}], {id};"));
    })?;
    k.line("ret;");
    Ok(())
}

/// Clear both kinds of bits of `many` tiles or slots.
fn clear_bits(k: &mut KernelBuilder, row: &PickedRow, many: u32) {
    let [at, zero] = regs(k, RegClass::B32);
    k.line("bar.sync 0;");
    k.line(format!("mov.u32 {zero}, 0;"));
    k.line(format!("mad.lo.u32 {at}, {}, 4, {};", row.thread, row.smem));
    for turn in 0..many.div_ceil(32 * PICK_THREADS) {
        for to in [LARGER_AT, EQUAL_AT] {
            let to = to + 4 * PICK_THREADS * turn;
            k.line(format!("st.shared.u32 [{at}+{to}], {zero};"));
        }
    }
    k.line("bar.sync 0;");
}

/// Raise `bad` where `score` is not finite.
fn unless_finite(k: &mut KernelBuilder, score: Reg, bad: Reg) {
    let finite = k.reg(RegClass::Pred);
    k.line(format!("testp.finite.f32 {finite}, {score};"));
    k.line(format!("not.pred {finite}, {finite};"));
    k.line(format!("or.pred {bad}, {bad}, {finite};"));
}

/// How `key` stands to the last one that is taken. Neither holds where `there` does not.
fn compare(k: &mut KernelBuilder, key: Reg, held: Reg, there: Reg) -> Marks {
    let [larger, equal] = regs(k, RegClass::Pred);
    k.line(format!("setp.gt.and.u32 {larger}, {key}, {held}, {there};"));
    k.line(format!("setp.eq.and.u32 {equal}, {key}, {held}, {there};"));
    Marks { larger, equal }
}

/// Store what a warp's lanes found of 32 tiles or slots that follow each other, a word of either kind of bits at `word`.
fn keep_marks(k: &mut KernelBuilder, marks: &Marks, word: Reg) {
    for (mark, to) in [(marks.larger, LARGER_AT), (marks.equal, EQUAL_AT)] {
        let ballot = k.reg(RegClass::B32);
        k.line(format!(
            "vote.sync.ballot.b32 {ballot}, {mark}, 0xffffffff;"
        ));
        k.line(format!("st.shared.u32 [{word}+{to}], {ballot};"));
    }
}

/// Walk `turns` words of either kind of bits a thread, the next word at the next thread, and hand over every bit of the larger
/// ones and of the first `need` equal ones: its place among all of them, and its number.
fn in_order(
    k: &mut KernelBuilder,
    row: &PickedRow,
    name: &str,
    turns: Reg,
    need: Reg,
    mut take: impl FnMut(&mut KernelBuilder, Reg, Reg),
) -> Result<(), EmitError> {
    let [turn, at, base, bits] = regs(k, RegClass::B32);
    let own: [Reg; 2] = regs(k, RegClass::B32);
    let done: [Reg; 2] = regs(k, RegClass::B32);
    let [again, none, larger, taken] = regs(k, RegClass::Pred);
    k.line(format!("mov.u32 {turn}, 0;"));
    k.line(format!("mad.lo.u32 {at}, {}, 4, {};", row.thread, row.smem));
    k.line(format!("shl.b32 {base}, {}, 5;", row.thread));
    for done in done {
        k.line(format!("mov.u32 {done}, 0;"));
    }
    k.label(&format!("{name}_turn"))?;
    // How many of either kind stand before the thread's word.
    let mut before = [turn; 2];
    for (i, (own, from)) in own.iter().zip([LARGER_AT, EQUAL_AT]).enumerate() {
        let count = k.reg(RegClass::B32);
        k.line(format!("ld.shared.u32 {own}, [{at}+{from}];"));
        k.line(format!("popc.b32 {count}, {own};"));
        let [mine, all] = sum_before(k, row, count);
        k.line(format!("add.u32 {mine}, {mine}, {};", done[i]));
        k.line(format!("add.u32 {}, {}, {all};", done[i], done[i]));
        before[i] = mine;
    }
    k.line(format!("or.b32 {bits}, {}, {};", own[0], own[1]));
    k.line(format!("setp.eq.u32 {none}, {bits}, 0;"));
    k.line(format!("@{none} bra {name}_empty;"));
    k.label(&format!("{name}_bit"))?;
    let [turned, number, bit, place, rank] = regs(k, RegClass::B32);
    k.line(format!("brev.b32 {turned}, {bits};"));
    k.line(format!("clz.b32 {number}, {turned};"));
    k.line(format!("mov.u32 {bit}, 1;"));
    k.line(format!("shl.b32 {bit}, {bit}, {number};"));
    k.line(format!("xor.b32 {bits}, {bits}, {bit};"));
    k.line(format!("and.b32 {bit}, {bit}, {};", own[0]));
    k.line(format!("setp.ne.u32 {larger}, {bit}, 0;"));
    k.line(format!("min.u32 {rank}, {}, {need};", before[1]));
    k.line(format!("add.u32 {place}, {}, {rank};", before[0]));
    k.line(format!(
        "setp.lt.or.u32 {taken}, {}, {need}, {larger};",
        before[1]
    ));
    k.line(format!(
        "@{larger} add.u32 {}, {}, 1;",
        before[0], before[0]
    ));
    k.line(format!(
        "@!{larger} add.u32 {}, {}, 1;",
        before[1], before[1]
    ));
    k.line(format!("add.u32 {number}, {number}, {base};"));
    k.line(format!("@!{taken} bra {name}_left;"));
    take(k, place, number);
    k.label(&format!("{name}_left"))?;
    k.line(format!("setp.ne.u32 {none}, {bits}, 0;"));
    k.line(format!("@{none} bra {name}_bit;"));
    k.label(&format!("{name}_empty"))?;
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {at}, {at}, {};", 4 * PICK_THREADS));
    k.line(format!("add.u32 {base}, {base}, {};", 32 * PICK_THREADS));
    k.line(format!("add.u32 {turn}, {turn}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {turn}, {turns};"));
    k.line(format!("@{again} bra {name}_turn;"));
    Ok(())
}

/// The sum of `count` over the threads before this one, and over all of them.
fn sum_before(k: &mut KernelBuilder, row: &PickedRow, count: Reg) -> [Reg; 2] {
    let [sum, all, other, at] = regs(k, RegClass::B32);
    let follows = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {sum}, {count};"));
    for distance in [1, 2, 4, 8, 16] {
        k.line(format!(
            "shfl.sync.up.b32 {other}, {sum}, {distance}, 0, 0xffffffff;"
        ));
        k.line(format!("setp.ge.u32 {follows}, {}, {distance};", row.lane));
        k.line(format!("@{follows} add.u32 {sum}, {sum}, {other};"));
    }
    k.line(format!("mad.lo.u32 {at}, {}, 4, {};", row.warp, row.smem));
    k.line(format!("setp.eq.u32 {follows}, {}, 31;", row.lane));
    k.line("bar.sync 0;");
    k.line(format!("@{follows} st.shared.u32 [{at}+1024], {sum};"));
    k.line("bar.sync 0;");
    k.line(format!("sub.u32 {sum}, {sum}, {count};"));
    k.line(format!("mov.u32 {all}, 0;"));
    for before in 0..PICK_THREADS / 32 {
        k.line(format!(
            "ld.shared.u32 {other}, [{}+{}];",
            row.smem,
            1024 + 4 * before
        ));
        k.line(format!("add.u32 {all}, {all}, {other};"));
        k.line(format!("setp.gt.u32 {follows}, {}, {before};", row.warp));
        k.line(format!("@{follows} add.u32 {sum}, {sum}, {other};"));
    }
    k.line("bar.sync 0;");
    [sum, all]
}
