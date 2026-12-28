// =============================================================================
// File: residual.rs
// Description: The host arithmetic between two Nano operators of each row, as two card programs.
// Example: let launch = nano_latent_grid([30800, 30720, 3072, 3072])?;
// =============================================================================

//! Both programs repeat functions of `tenta_schedule::nemochonk` on the coordinator, so the residual streams
//! of a decode row or a prompt block stay there. Every product and every sum rounds on its own, and the energy of
//! a row is the host's serial sum. Finite rows have the host's bits. The bits of a NaN are not part of this.
//!
//! A launch has one workgroup a token, and no workgroup reads or writes another token's rows. A row therefore
//! has the same bits alone and inside any block.

use super::block::MOST_TOKENS;
use super::int8::{Int8Codes, code_block, largest, place};
use super::serial::{Add, Real, emit_serial_sum};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Width of one hidden row and of one routed latent row.
pub(super) const HIDDEN: u32 = 3072;
const WIDTH: usize = HIDDEN as usize;
pub(crate) const EXPERT_WIDTH: usize = 768;
const LATENT: u32 = EXPERT_WIDTH as u32;
/// Bytes of one read record of [`nano_residual`]: three stream coefficients,
/// one word of padding and the norm gain. A write record holds nine mix
/// coefficients and then three update gains.
pub const NANO_READ_BYTES: usize = 16 + 4 * HIDDEN as usize;
pub const NANO_WRITE_BYTES: usize = 48;
/// Bytes of a hidden row in FP16, and of one in codes.
pub const HALF_ROW: usize = 2 * HIDDEN as usize;
pub const CODE_ROW: usize = Int8Codes::Eight.row_bytes(HIDDEN as usize);
/// Bytes of one token in the packet of [`nano_latent`]: ten gate weights, ten
/// row indices and room for ten peer rows. The weights and indices of every
/// token come before the first peer row.
pub const NANO_PACKET_HEAD: usize = 80;
pub const NANO_PACKET_BYTES: usize = NANO_PACKET_HEAD + 10 * 4 * LATENT as usize;
/// The terms of a turn that takes no update: the streams stand as another card left them.
pub const NANO_KEEP: u32 = 3;
/// A row index from here on counts the coordinator's own expert rows.
pub const NANO_LOCAL_ROW: u32 = 1 << 16;
const _: () = assert!(10 * MOST_TOKENS <= NANO_LOCAL_ROW as usize);

/// One workgroup of `lanes` for each token.
fn launch(tokens: usize, lanes: u32) -> Option<LaunchConfig> {
    (1..=MOST_TOKENS)
        .contains(&tokens)
        .then(|| grid(tokens, lanes))
}

const fn grid(tokens: usize, lanes: u32) -> LaunchConfig {
    LaunchConfig {
        grid: [tokens as u32, 1, 1],
        block: [lanes, 1, 1],
        dynamic_shared_bytes: 0,
    }
}

/// How the residual streams of a token lie between two turns, `[3, 3072]`. A turn computes in FP32 either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualRows {
    /// As the host keeps them.
    F32,
    /// Rounded once a turn, before it reads its rows of them. A stage of a span that begins with these streams therefore reads the
    /// rows that one card does.
    Bf16,
}

impl ResidualRows {
    const fn size(self) -> u32 {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
        }
    }

    /// Bytes of the streams of one token.
    pub const fn bytes(self) -> usize {
        (3 * HIDDEN * self.size()) as usize
    }
}

/// Exact byte views for one residual turn, in binding order: the streams, the
/// update, the second update, the write record, the read records, the first
/// row and the second row. The update's bytes give the token count, and every
/// view but the records has that many rows.
pub fn nano_residual_grid(
    lie: ResidualRows,
    bytes: [usize; 7],
    terms: u32,
    reads: u32,
) -> Option<LaunchConfig> {
    let tokens = bytes[1] / (4 * HIDDEN as usize);
    let shape = launch(tokens, 512)?;
    let rows = tokens * 4 * HIDDEN as usize;
    let needs = [
        tokens * lie.bytes(),
        rows,
        rows,
        NANO_WRITE_BYTES,
        reads as usize * NANO_READ_BYTES,
        rows,
        rows,
    ];
    // A turn without reads ends a stage of a span, and one that keeps its streams begins the next.
    let turns = match reads {
        0 => (1..=2).contains(&terms),
        1 | 2 => terms <= NANO_KEEP,
        _ => false,
    };
    (turns && bytes == needs).then_some(shape)
}

/// [`nano_residual_grid`] of the turn that leaves its rows in codes: the same views, the streams in BF16 and the second row in
/// FP16, and behind them
/// the codes of either row and a word a token.
pub fn nano_coded_residual_grid(
    bytes: [usize; 10],
    terms: u32,
    reads: u32,
) -> Option<LaunchConfig> {
    let [
        streams,
        update,
        extra,
        write,
        read,
        row,
        kept,
        codes,
        kept_codes,
        raised,
    ] = bytes;
    let grid = nano_residual_grid(
        ResidualRows::Bf16,
        [streams, update, extra, write, read, row, row],
        terms,
        reads,
    )?;
    let tokens = grid.grid[0] as usize;
    let rows =
        [kept, codes, kept_codes, raised] == [HALF_ROW, CODE_ROW, CODE_ROW, 4].map(|n| n * tokens);
    (rows && reads > 0).then_some(grid)
}

/// What the program of a turn leaves of the rows that it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnRows {
    /// Both in FP32, over streams that lie as said.
    Whole(ResidualRows),
    /// What a prompt's products read, over streams in BF16: the first in codes, and in FP32 where the turn is asked to, the second in codes and in
    /// FP16. The codes are those of `int8_rows` over the FP32 row, bit for bit. Bind the codes of the first row, those of the
    /// second and the words of the tokens behind the other views, and behind the counts whether to leave the first row in FP32.
    /// A token whose rows the host would refuse, or whose second row FP16 cannot hold, raises its word too.
    Coded,
}

/// Apply one operator update to the three residual streams of every token and
/// read the rows that the next operators start from. Bind the streams as
/// [tokens,3,3072] and the updates and rows as [tokens,3072]. The records are
/// the same for every token. No terms start a token: every stream becomes the
/// update. One term writes the update and two terms write the sum
/// of both updates, as `write_streams` of tenta-schedule does. [`NANO_KEEP`]
/// writes nothing and takes the streams as they stand. Each of the up to
/// two reads then combines the new streams, normalizes and applies its
/// gain, as `read_streams` does. Every product, every sum and the serial
/// energy sum follow the host in FP32, so finite rows are the host's bits.
/// A read that the host would refuse leaves a NaN in the streams. It stays
/// there through every later turn, so a later host check cannot miss it.
/// A token's updates are consumed before its first row is written, so they may
/// lie on its own rows. In a launch of several tokens they must not reach
/// another token's rows. All other views are disjoint. The second update is
/// read for two terms only and the second row is written for two reads only.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_residual(target: Target, leaves: TurnRows) -> Result<PtxKernel, EmitError> {
    let coded = leaves == TurnRows::Coded;
    let (name, lie) = match leaves {
        TurnRows::Whole(ResidualRows::F32) => ("nano_residual", ResidualRows::F32),
        TurnRows::Whole(ResidualRows::Bf16) => ("nano_residual_bf16", ResidualRows::Bf16),
        TurnRows::Coded => ("nano_residual_coded", ResidualRows::Bf16),
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([512, 1, 1])?;
    k.shared(LINES_AT + 2 * LINES, 0);
    let views = ["streams", "update", "extra", "write", "read", "row", "kept"];
    let more = ["codes", "kept_codes", "raised"]
        .into_iter()
        .filter(|_| coded);
    for name in views.into_iter().chain(more) {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["terms", "reads", "whole"]
        .into_iter()
        .take(if coded { 3 } else { 2 })
    {
        k.param(name, ArgKind::U32)?;
    }
    let streams = k.ld_param("streams")?;
    let update = k.ld_param("update")?;
    let extra = k.ld_param("extra")?;
    let write = k.ld_param("write")?;
    let read = k.ld_param("read")?;
    let row = k.ld_param("row")?;
    let kept = k.ld_param("kept")?;
    let terms = k.ld_param("terms")?;
    let reads = k.ld_param("reads")?;
    let [lane, token] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [shared, own, line, gains] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let [test, single, good, none, both, leads, keeps, reading] =
        std::array::from_fn(|_| k.reg(RegClass::Pred));
    let [part, scale] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let mix: [Reg; 12] = std::array::from_fn(|_| k.reg(RegClass::F32));
    // Six columns a lane, 512 apart. No lane reads another lane's column.
    let mut six = || -> [Reg; 6] { std::array::from_fn(|_| k.reg(RegClass::F32)) };
    let [delta, second] = [six(), six()];
    let [cells, next] = [(); 2].map(|()| [six(), six(), six()]);
    let [rows, norms] = [(); 2].map(|()| [six(), six()]);
    let squares = six();
    // What a value in BF16 passes through.
    let mut threes =
        |class| -> [[Reg; 6]; 3] { std::array::from_fn(|_| std::array::from_fn(|_| k.reg(class))) };
    let [narrow, halves] = [RegClass::B32, RegClass::B16].map(&mut threes);
    let weights: [[Reg; 3]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u64 {shared}, smem;"));
    k.line(format!("mad.wide.u32 {own}, {lane}, 4, {shared};"));
    k.line(format!("shr.u32 {token}, {lane}, 5;"));
    k.line(format!("mad.wide.u32 {line}, {token}, 4, {shared};"));
    k.line(format!("and.b32 {token}, {lane}, 31;"));
    k.line(format!("setp.eq.u32 {leads}, {token}, 0;"));
    k.line(format!("mad.wide.u32 {gains}, {lane}, 4, {read};"));
    k.line(format!("mov.u32 {token}, %ctaid.x;"));
    // Bytes of a value of the second row.
    let size = if coded { 2 } else { 4 };
    for (p, rows, size) in [
        (streams, 3, lie.size()),
        (update, 1, 4),
        (extra, 1, 4),
        (row, 1, 4),
        (kept, 1, size),
    ] {
        let pitch = size * HIDDEN * rows;
        k.line(format!("mad.wide.u32 {p}, {token}, {pitch}, {p};"));
        k.line(format!("mad.wide.u32 {p}, {lane}, {size}, {p};"));
    }
    let codes = coded
        .then(|| coded_places(&mut k, shared, lane, token))
        .transpose()?;
    k.line(format!("setp.eq.u32 {none}, {terms}, 0;"));
    k.line(format!("setp.eq.u32 {both}, {terms}, 2;"));
    k.line(format!("setp.eq.u32 {keeps}, {terms}, {NANO_KEEP};"));
    k.line(format!("setp.ne.u32 {reading}, {reads}, 0;"));
    k.line(format!("setp.lt.u32 {single}, {reads}, 2;"));
    // Every load goes out before the first of them is waited for: a lone row is mostly the memory's latency.
    let load = |k: &mut KernelBuilder, guard: &str, to: Reg, from: Reg, at: usize| {
        k.line(format!("{guard}ld.global.f32 {to}, [{from}+{at}];"));
    };
    let [some, two, one, pair] = [
        format!("@!{none} "),
        format!("@{both} "),
        format!("@{reading} "),
        format!("@!{single} "),
    ];
    for (i, &c) in mix.iter().enumerate() {
        load(&mut k, &some, c, write, 4 * i);
    }
    for (r, guard) in [&one, &pair].into_iter().enumerate() {
        let from = NANO_READ_BYTES * r;
        for (s, &c) in weights[r].iter().enumerate() {
            load(&mut k, guard, c, read, from + 4 * s);
        }
        for (i, &c) in norms[r].iter().enumerate() {
            load(&mut k, guard, c, gains, from + 16 + 2048 * i);
        }
    }
    for i in 0..6 {
        let column = 2048 * i;
        load(&mut k, "", delta[i], update, column);
        load(&mut k, &two, second[i], extra, column);
        for (s, stream) in cells.iter().enumerate() {
            let at = lie.size() as usize * (WIDTH * s + 512 * i);
            match lie {
                ResidualRows::F32 => load(&mut k, &some, stream[i], streams, at),
                ResidualRows::Bf16 => {
                    let half = &narrow[s][i];
                    k.line(format!("{some}ld.global.u16 {half}, [{streams}+{at}];"));
                }
            }
        }
    }
    for stream in &next {
        for (out, d) in stream.iter().zip(delta) {
            k.line(format!("mov.f32 {out}, {d};"));
        }
    }
    k.line(format!("@{none} bra read_streams;"));
    if lie == ResidualRows::Bf16 {
        for (cell, half) in cells.iter().flatten().zip(narrow.iter().flatten()) {
            k.line(format!("shl.b32 {half}, {half}, 16;"));
            k.line(format!("mov.b32 {cell}, {half};"));
        }
    }
    k.line(format!("@{keeps} bra keep_streams;"));
    for (d, value) in delta.iter().zip(second) {
        k.line(format!("@{both} add.rn.f32 {d}, {d}, {value};"));
    }
    for (s, stream) in next.iter().enumerate() {
        for (i, out) in stream.iter().enumerate() {
            k.line(format!(
                "mul.rn.f32 {out}, {}, {};",
                mix[3 * s],
                cells[0][i]
            ));
            for (a, b) in [
                (mix[3 * s + 1], cells[1][i]),
                (mix[3 * s + 2], cells[2][i]),
                (mix[9 + s], delta[i]),
            ] {
                k.line(format!("mul.rn.f32 {part}, {a}, {b};"));
                k.line(format!("add.rn.f32 {out}, {out}, {part};"));
            }
        }
    }
    k.label("read_streams")?;
    if lie == ResidualRows::Bf16 {
        for (v, (cell, half)) in next
            .iter()
            .flatten()
            .zip(narrow.iter().flatten().zip(halves.iter().flatten()))
        {
            k.line(format!("cvt.rn.bf16.f32 {half}, {v};"));
            k.line(format!("cvt.u32.u16 {cell}, {half};"));
            k.line(format!("shl.b32 {cell}, {cell}, 16;"));
            k.line(format!("mov.b32 {v}, {cell};"));
        }
    }
    k.line(format!("@!{reading} bra store_streams;"));
    for (r, (columns, weights)) in rows.iter().zip(weights).enumerate() {
        if r == 1 {
            k.line(format!("@{single} bra sum_rows;"));
        }
        for (i, out) in columns.iter().enumerate() {
            k.line(format!("mul.rn.f32 {out}, {}, {};", weights[0], next[0][i]));
            for s in 1..3 {
                k.line(format!(
                    "mul.rn.f32 {part}, {}, {};",
                    weights[s], next[s][i]
                ));
                k.line(format!("add.rn.f32 {out}, {out}, {part};"));
            }
            let square = squares[i];
            k.line(format!("mul.rn.f32 {square}, {out}, {out};"));
            k.line(format!(
                "st.shared.f32 [{own}+{}], {square};",
                12288 * r + 2048 * i
            ));
        }
        // What the lines of 32 squares come to tells the summing warp about where each of its runs starts.
        for distance in [16, 8, 4, 2, 1] {
            for square in squares {
                k.line(format!(
                    "shfl.sync.bfly.b32 {part}, {square}, {distance}, 0x1f, 0xffffffff;"
                ));
                k.line(format!("add.rn.f32 {square}, {square}, {part};"));
            }
        }
        for (i, square) in squares.iter().enumerate() {
            let at = LINES_AT + LINES * r as u32 + 64 * i as u32;
            k.line(format!("@{leads} st.shared.f32 [{line}+{at}], {square};"));
        }
    }
    k.label("sum_rows")?;
    k.line("bar.sync 0;");
    emit_serial_scale(
        &mut k,
        shared,
        lane,
        (&reads.to_string(), 2),
        Some(LINES_AT),
        HIDDEN,
    )?;
    // The other warps store the streams in the meantime.
    k.label("store_streams")?;
    for (s, stream) in next.iter().enumerate() {
        for (i, v) in stream.iter().enumerate() {
            let at = lie.size() as usize * (WIDTH * s + 512 * i);
            let store = match lie {
                ResidualRows::F32 => format!("st.global.f32 [{streams}+{at}], {v};"),
                ResidualRows::Bf16 => format!("st.global.b16 [{streams}+{at}], {};", halves[s][i]),
            };
            k.line(store);
        }
    }
    k.line(format!("@!{reading} bra left_streams;"));
    k.line("bar.sync 0;");
    k.line(format!("setp.eq.u32 {good}, {lane}, {lane};"));
    for (r, (columns, out)) in rows.iter().zip([row, kept]).enumerate() {
        if r == 1 {
            let behind = if coded { "code_rows" } else { "check_rows" };
            k.line(format!("@{single} bra {behind};"));
        }
        k.line(format!("ld.shared.f32 {scale}, [{shared}+{}];", 12288 * r));
        for (i, v) in columns.iter().enumerate() {
            k.line(format!("mul.rn.f32 {v}, {v}, {scale};"));
            k.line(format!("mul.rn.f32 {v}, {v}, {};", norms[r][i]));
            k.line(format!("testp.finite.f32 {test}, {v};"));
            k.line(format!("and.pred {good}, {good}, {test};"));
            let Some(codes) = &codes else {
                k.line(format!("st.global.f32 [{out}+{}], {v};", 2048 * i));
                continue;
            };
            if r == 0 {
                let whole = codes.whole;
                k.line(format!("@{whole} st.global.f32 [{out}+{}], {v};", 2048 * i));
            } else {
                let half = k.reg(RegClass::B16);
                k.line(format!("abs.f32 {part}, {v};"));
                k.line(format!(
                    "setp.lt.f32.and {good}, {part}, 0f477ff000, {good};"
                ));
                k.line(format!("cvt.rn.f16.f32 {half}, {v};"));
                k.line(format!("st.global.b16 [{out}+{}], {half};", 1024 * i));
            }
            // The 32 lanes of a warp have a block of columns, and four warps the span that shares a scale. The lines of
            // squares are summed, so their places take the blocks' largest magnitudes.
            let most = largest(&mut k, *v);
            let at = magnitude(r, i);
            k.line(format!("@{leads} st.shared.f32 [{line}+{at}], {most};"));
        }
    }
    if let Some(codes) = &codes {
        k.label("code_rows")?;
        k.line("bar.sync 0;");
        for (r, columns) in rows.iter().enumerate() {
            if r == 1 {
                k.line(format!("@{single} bra check_rows;"));
            }
            for (i, v) in columns.iter().enumerate() {
                let (most, at) = (k.reg(RegClass::F32), magnitude(r, i));
                k.line(format!("ld.shared.f32 {most}, [{}+{at}];", codes.theirs));
                let ahead = [512 * i, 64 * i];
                code_block(&mut k, [*v, most], codes.rows[r], ahead, leads);
            }
        }
    }
    k.label("check_rows")?;
    if lie == ResidualRows::Bf16 {
        k.line(format!("mov.u32 {token}, 0x7fc0;"));
        k.line(format!("@!{good} st.global.u16 [{streams}], {token};"));
    } else {
        k.line(format!("mov.f32 {part}, 0f7fc00000;"));
        k.line(format!("@!{good} st.global.f32 [{streams}], {part};"));
    }
    if let Some(codes) = &codes {
        k.line(format!("mov.u32 {token}, 1;"));
        k.line(format!(
            "@!{good} st.global.b32 [{}], {token};",
            codes.raised
        ));
    }
    k.label("left_streams")?;
    k.line("ret;");
    k.label("keep_streams")?;
    for (out, cell) in next.iter().flatten().zip(cells.iter().flatten()) {
        k.line(format!("mov.f32 {out}, {cell};"));
    }
    k.line("bra read_streams;");
    k.finish()
}

/// Where a lane of [`TurnRows::Coded`] leaves its codes.
struct CodedPlaces {
    /// Of either row: the lane's first code, and its warp's first scale.
    rows: [[Reg; 2]; 2],
    /// Where the largest magnitude of the block of the warp lies that is the lane's number, of the four of a span.
    theirs: Reg,
    /// The word of the token.
    raised: Reg,
    /// Whether the first row is left in FP32 too.
    whole: Reg,
}

fn coded_places(
    k: &mut KernelBuilder,
    shared: Reg,
    lane: Reg,
    token: Reg,
) -> Result<CodedPlaces, EmitError> {
    let raised = k.ld_param("raised")?;
    let asked = k.ld_param("whole")?;
    let whole = k.reg(RegClass::Pred);
    let block = k.reg(RegClass::B32);
    k.line(format!("setp.ne.u32 {whole}, {asked}, 0;"));
    let [other, theirs] = [k.reg(RegClass::B32), k.reg(RegClass::B64)];
    k.line(format!("shr.u32 {block}, {lane}, 5;"));
    let own = k.reg(RegClass::B32);
    k.line(format!("and.b32 {other}, {block}, 0xfffffffc;"));
    k.line(format!("and.b32 {own}, {lane}, 3;"));
    k.line(format!("or.b32 {other}, {other}, {own};"));
    k.line(format!("mad.wide.u32 {theirs}, {other}, 4, {shared};"));
    k.line(format!("mad.wide.u32 {raised}, {token}, 4, {raised};"));
    let at = place(k, lane);
    let mut row = |name: &str| -> Result<[Reg; 2], EmitError> {
        let codes = k.ld_param(name)?;
        let scales = k.reg(RegClass::B64);
        k.line(format!(
            "mad.wide.u32 {codes}, {token}, {CODE_ROW}, {codes};"
        ));
        k.line(format!("mad.wide.u32 {scales}, {block}, 4, {codes};"));
        k.line(format!("add.u64 {scales}, {scales}, {HIDDEN};"));
        k.line(format!("mad.wide.u32 {codes}, {at}, 1, {codes};"));
        Ok([codes, scales])
    };
    let rows = [row("codes")?, row("kept_codes")?];
    Ok(CodedPlaces {
        rows,
        theirs,
        raised,
        whole,
    })
}

/// Shared bytes that the lanes of one warp hand over in [`emit_serial_scale`].
const PARTS: u32 = Real::F32.table();
/// Where [`nano_residual`] leaves the sums of the lines of 32 squares of its two rows, and their bytes a row.
pub(super) const LINES_AT: u32 = 2 * (4 * HIDDEN + PARTS);
pub(super) const LINES: u32 = 4 * HIDDEN / 32;

/// Where the first warp leaves the largest magnitude of its block of the columns `512 i` on of the `r`th row.
const fn magnitude(r: usize, i: usize) -> usize {
    LINES_AT as usize + LINES as usize * r + 64 * i
}

/// Replace the first word of each of `rows` shared rows of `width` squares by 1 / sqrt(sum / width + 1e-5), all in
/// FP32 as the host norm does. The sum is the host's, which adds the squares in index order and rounds every step. A
/// nonfinite sum becomes a NaN scale, where the host refuses the row. The squares must be complete behind a
/// barrier and the scales need another one. Behind the `room` rows of squares lie [`PARTS`] bytes for each. A warp has a
/// row, and the warps that have none pass by. About what each run comes to is summed from the lines at `lines`, or from
/// the squares themselves.
pub(super) fn emit_serial_scale(
    k: &mut KernelBuilder,
    shared: Reg,
    lane: Reg,
    (rows, room): (&str, u32),
    lines: Option<u32>,
    width: u32,
) -> Result<(), EmitError> {
    let run = width / 32;
    let [idle, finite] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    let [first, table] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let [row, part] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let scale = k.reg(RegClass::F32);
    k.line(format!("shr.u32 {row}, {lane}, 5;"));
    k.line(format!("setp.ge.u32 {idle}, {row}, {rows};"));
    k.line(format!("@{idle} bra scale_ready;"));
    k.line(format!("and.b32 {part}, {lane}, 31;"));
    k.line(format!(
        "mad.wide.u32 {first}, {row}, {}, {shared};",
        4 * width
    ));
    k.line(format!("mad.wide.u32 {table}, {row}, {PARTS}, {shared};"));
    k.line(format!("add.u64 {table}, {table}, {};", room * 4 * width));
    let walk = |k: &mut KernelBuilder, _: &str, which: Reg, add: Add<'_>| {
        let from = k.reg(RegClass::B64);
        k.line(format!(
            "mad.wide.u32 {from}, {which}, {}, {first};",
            4 * run
        ));
        for i in 0..run / 4 {
            let four: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::F32));
            let [a, b, c, d] = four;
            k.line(format!(
                "ld.shared.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}+{}];",
                16 * i
            ));
            for (column, v) in four.into_iter().enumerate() {
                add(k, column, v);
            }
        }
        Ok(())
    };
    let about: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let mut terms = 4;
    if let Some(lines) = lines {
        // A run is three lines.
        terms = run as usize / 32;
        let from = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {from}, {row}, {LINES}, {shared};"));
        k.line(format!("mad.wide.u32 {from}, {part}, {}, {from};", run / 8));
        for (i, line) in about.iter().enumerate().take(terms) {
            let at = lines as usize + 4 * i;
            k.line(format!("ld.shared.f32 {line}, [{from}+{at}];"));
        }
    } else {
        for sum in about {
            k.line(format!("mov.f32 {sum}, 0f00000000;"));
        }
        walk(k, "about", part, &|k, column, v| {
            k.line(format!("add.rn.f32 {0}, {0}, {v};", about[column]));
        })?;
    }
    for line in &about[1..terms] {
        k.line(format!("add.rn.f32 {0}, {0}, {line};", about[0]));
    }
    let place = (part, table);
    let total = emit_serial_sum(k, Real::F32, place, about[0], &walk, "scale_ready")?;
    k.line(format!("testp.finite.f32 {finite}, {total};"));
    k.line(format!(
        "div.rn.f32 {scale}, {total}, 0f{:08X};",
        (width as f32).to_bits()
    ));
    k.line(format!(
        "add.rn.f32 {scale}, {scale}, 0f{:08X};",
        1e-5_f32.to_bits()
    ));
    k.line(format!("sqrt.rn.f32 {scale}, {scale};"));
    k.line(format!("div.rn.f32 {scale}, 0f3F800000, {scale};"));
    k.line(format!("@!{finite} mov.f32 {scale}, 0f7fc00000;"));
    k.line(format!("st.shared.f32 [{first}], {scale};"));
    k.label("scale_ready")?;
    Ok(())
}

/// Byte views for one routed reduction, in binding order: the packet,
/// the coordinator's expert rows, the norm gain and the latent rows, whose
/// bytes give the token count. The expert rows may be those of more tokens,
/// which the packet's places tell apart. The other views are exact.
pub fn nano_latent_grid(bytes: [usize; 4]) -> Option<LaunchConfig> {
    let row = 4 * LATENT as usize;
    let tokens = bytes[3] / row;
    let shape = launch(tokens, 256)?;
    let needs = [
        tokens * NANO_PACKET_BYTES,
        tokens * 10 * row,
        row,
        tokens * row,
    ];
    let whole = bytes[1] >= needs[1] && bytes[1].is_multiple_of(10 * row);
    let exact = [0, 2, 3].iter().all(|&view| bytes[view] == needs[view]);
    (whole && exact).then_some(shape)
}

/// Weight each token's ten expert rows in gate order, normalize the sum and
/// apply the gain, with the FP32 operations of `routed_output` in
/// tenta-schedule and in their order. The packet starts with ten gate weights
/// and ten row indices a token. An index below [`NANO_LOCAL_ROW`] counts the
/// packet's rows, and one from there on the coordinator's, over all tokens in
/// either case. A nonfinite row leaves every output of its token nonfinite.
/// The output overlaps no other view.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_latent(target: Target) -> Result<PtxKernel, EmitError> {
    latent(target, false)
}

/// Byte views for one share of a routed reduction, in binding order: the packet's gates and places, the expert rows of one
/// share of the hidden units, which may hold more than these tokens', and the weighted rows, whose bytes give the token count.
pub fn nano_latent_share_grid(bytes: [usize; 3]) -> Option<LaunchConfig> {
    let row = 4 * LATENT as usize;
    let tokens = bytes[2] / row;
    let holds = bytes[1] >= tokens * 10 * row && bytes[1].is_multiple_of(row);
    let needs = [tokens * NANO_PACKET_HEAD, bytes[1], tokens * row];
    (holds && bytes == needs && (1..=super::block::heads::MOST_ROWS).contains(&tokens))
        .then(|| grid(tokens, 256))
}

/// Weight each token's ten expert rows in gate order as [`nano_latent`] does, and leave the sum as it is: what one share of the
/// hidden units adds to a token whose shares lie on several cards. Behind them [`nano_latent`] itself takes the shares of a
/// token for its expert rows, each with a gate of one.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_latent_share(target: Target) -> Result<PtxKernel, EmitError> {
    latent(target, true)
}

fn latent(target: Target, share: bool) -> Result<PtxKernel, EmitError> {
    let name = if share {
        "nano_latent_share"
    } else {
        "nano_latent"
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([256, 1, 1])?;
    if !share {
        k.shared(4 * LATENT + PARTS, 0);
    }
    for name in ["packet", "local", "gain", "out"] {
        if name != "gain" || !share {
            k.param(name, ArgKind::Ptr)?;
        }
    }
    let packet = k.ld_param("packet")?;
    let local = k.ld_param("local")?;
    let gain = k.ld_param(if share { "out" } else { "gain" })?;
    let out = k.ld_param("out")?;
    let [lane, slot, token] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [shared, own, peers, at] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let here = k.reg(RegClass::Pred);
    let [weight, value, scale] = std::array::from_fn(|_| k.reg(RegClass::F32));
    // Three columns a lane, 256 apart.
    let sums: [Reg; 3] = std::array::from_fn(|_| k.reg(RegClass::F32));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    if !share {
        k.line(format!("mov.u64 {shared}, smem;"));
        k.line(format!("mad.wide.u32 {own}, {lane}, 4, {shared};"));
    }
    // The peers' rows start behind the head of the last token.
    k.line(format!("mov.u32 {token}, %nctaid.x;"));
    k.line(format!(
        "mad.wide.u32 {peers}, {token}, {NANO_PACKET_HEAD}, {packet};"
    ));
    k.line(format!("mov.u32 {token}, %ctaid.x;"));
    for (p, pitch) in [(packet, NANO_PACKET_HEAD as u32), (out, 4 * LATENT)] {
        k.line(format!("mad.wide.u32 {p}, {token}, {pitch}, {p};"));
    }
    for p in [peers, local, gain, out] {
        k.line(format!("mad.wide.u32 {p}, {lane}, 4, {p};"));
    }
    for v in sums {
        k.line(format!("mov.f32 {v}, 0f00000000;"));
    }
    for i in 0..10 {
        k.line(format!("ld.global.f32 {weight}, [{packet}+{}];", 4 * i));
        k.line(format!("ld.global.u32 {slot}, [{packet}+{}];", 40 + 4 * i));
        k.line(format!("setp.ge.u32 {here}, {slot}, {NANO_LOCAL_ROW};"));
        k.line(format!("selp.b64 {at}, {local}, {peers}, {here};"));
        k.line(format!("@{here} sub.u32 {slot}, {slot}, {NANO_LOCAL_ROW};"));
        k.line(format!("mad.wide.u32 {at}, {slot}, {}, {at};", 4 * LATENT));
        for (j, sum) in sums.iter().enumerate() {
            k.line(format!("ld.global.f32 {value}, [{at}+{}];", 1024 * j));
            k.line(format!("mul.rn.f32 {value}, {value}, {weight};"));
            k.line(format!("add.rn.f32 {sum}, {sum}, {value};"));
        }
    }
    if share {
        for (j, sum) in sums.iter().enumerate() {
            k.line(format!("st.global.f32 [{out}+{}], {sum};", 1024 * j));
        }
        k.line("ret;");
        return k.finish();
    }
    for (j, sum) in sums.iter().enumerate() {
        k.line(format!("mul.rn.f32 {value}, {sum}, {sum};"));
        k.line(format!("st.shared.f32 [{own}+{}], {value};", 1024 * j));
    }
    k.line("bar.sync 0;");
    emit_serial_scale(&mut k, shared, lane, ("1", 1), None, LATENT)?;
    k.line("bar.sync 0;");
    k.line(format!("ld.shared.f32 {scale}, [{shared}];"));
    for (j, sum) in sums.iter().enumerate() {
        k.line(format!("ld.global.f32 {value}, [{gain}+{}];", 1024 * j));
        k.line(format!("mul.rn.f32 {sum}, {sum}, {scale};"));
        k.line(format!("mul.rn.f32 {sum}, {sum}, {value};"));
        k.line(format!("st.global.f32 [{out}+{}], {sum};", 1024 * j));
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
pub(super) mod tests;
