// =============================================================================
// File: post_norm.rs
// Description: The post-norm cross-encoder's own gfx1201 programs (ADR-0043 amendment of 2026-12-01, AMD levers of 2026-12-02): the f32 product of token-major rows by a row-major weight, an output one fma a column ascending from +0 then the bias then the residual, in a narrow tile and a scalar-weight tile of the same sums, the GELU in its epilogue; the f32 flash attention of one 64-wide head over its own sequence's rows in key tiles of 32 ascending; and the LayerNorm a lane a row, the graph LayerNorm's bits.
// Example: kernels::post_norm::write_linear_scalar()
// =============================================================================

//! **The product** `C[t][o] = ((Σₖ X[t][k] · W[o][k]) + bias[o]) + R[t][o]`: `X` is `[rows][K]`
//! token-major, `W` `[O][K]` as stored, `C` and the optional residual `R` rows of `O` outputs at a
//! stride of their own (`q`, `k` and `v` side by side in one row). Every output
//! is the same chain whatever the tile: `acc = +0`, then `acc = fma(X[t][k], W[o][k], acc)` for `k`
//! ascending, then `acc + bias[o]`, then `+ R[t][o]` or the GELU (the graph chain's
//! `((erf(u · (1/√2)) + 1) · u) · 0.5`, Erf-13), each rounded once. The narrow tile: a lane holds
//! eight tokens by eight outputs (two quads of each, half a tile apart); a workgroup stages sixteen
//! `k` of its tile's tokens and outputs into local memory, double-buffered, and issues its products
//! as dual-issue `fmac` pairs. The scalar-weight tile ([`write_linear_scalar`]): eight waves of 128
//! tokens by eight outputs each, only the tokens staged, the weights read by scalar loads as the
//! products' scalar operand (an eighth of the local reads a product). The tile decides only which
//! workgroup computes an output, never its sum.
//!
//! **The attention** of one head of width 64 over one sequence: a workgroup is one wave of 32 lanes,
//! a lane one query of the sequence. The keys and values come in tiles of 32 rows from the sequence's
//! first row, read by scalar loads (every lane reads the same key) straight into the products as
//! their scalar operand; a lane's score of key `j` is `Σ_d q[d] · k[j][d]` one fma a dimension
//! ascending from `+0`, `t = s · c` (`c = scale · log₂ e`, one rounding); the tile's maximum `M` of
//! `t` over its keys in the sequence is exact (a key past the sequence scores `−∞`); the running
//! maximum `m' = max(m, M)`, `α = 2^(m − m')`, `p = 2^(t − m')` (`v_exp_f32`); `l = l · α`, then
//! `l += p` key by key ascending; `o[d] = o[d] · α`, then `o[d] = fma(p, v[j][d], o[d])` key by key
//! ascending (a key past the sequence is skipped); at the end `o[d] · rcp(l)`. Every row's order is
//! a function of its own sequence's rows and length alone.

use super::graph_common::{SQRT_SCRATCH, sqrt};
use super::sampling::divide_f32;
use crate::asm::Source;

/// The product's argument block: `c, x, w, bias, residual` (eight bytes each), then `rows, K, O`,
/// the shift of the output tiles a row of the grid, the row stride of `c` and the residual, and the
/// GELU word (nonzero: the GELU after the bias, never with a residual).
pub const LINEAR_KERNARG_BYTES: u32 = 64;
/// The `k` a workgroup stages at once.
pub const LINEAR_CHUNK: u32 = 16;

/// **A product tile**: `tokens` by `outputs`, eight by eight a lane.
#[derive(Clone, Copy, Debug)]
pub struct LinearTile {
    pub tokens: u32,
    pub outputs: u32,
}

/// The narrow tile: 64 tokens by 64 outputs, 64 lanes, for a product of few rows.
pub const LINEAR_NARROW: LinearTile = LinearTile {
    tokens: 64,
    outputs: 64,
};

impl LinearTile {
    #[must_use]
    pub const fn lanes(self) -> u32 {
        (self.tokens / 8) * (self.outputs / 8)
    }

    /// One staging buffer: sixteen rows of the tokens and sixteen of the outputs, each row padded by
    /// four values so a transposing store spreads over the banks.
    const fn buffer(self) -> u32 {
        LINEAR_CHUNK * (self.tokens + 4 + self.outputs + 4) * 4
    }

    const fn weights_at(self) -> u32 {
        LINEAR_CHUNK * (self.tokens + 4) * 4
    }

    /// The 16-byte loads of one chunk's tokens (or outputs) one lane issues.
    const fn x_passes(self) -> u32 {
        self.tokens * 4 / self.lanes()
    }

    const fn w_passes(self) -> u32 {
        self.outputs * 4 / self.lanes()
    }

    #[must_use]
    pub fn file(self) -> &'static str {
        match (self.tokens, self.outputs) {
            (64, 64) => "post_norm_linear_narrow_gfx1201_v1.s",
            _ => unreachable!("a post-norm tile of {self:?}"),
        }
    }
}

// The product's registers.
const LANE: u32 = 0;
const X_READ: u32 = 3;
const W_READ: u32 = 4;
const X_STORE: u32 = 5;
const W_STORE: u32 = 6;
/// The global offsets of a chunk's token loads (one a pass), then of its weight loads.
const X_GLOBAL: u32 = 8;
const W_GLOBAL: u32 = 12;
/// Operand set `s`: tokens at `32 + 16 s`, outputs eight further.
const OPERANDS: u32 = 32;
/// `acc(i, j)` at `64 + 8 i + j`: token `i`, output `j` of the lane's eight by eight.
const ACC: u32 = 64;
/// The staged chunk between its global loads and its local stores.
const STAGING: u32 = 128;

const fn acc(i: u32, j: u32) -> u32 {
    ACC + 8 * i + j
}

const fn token_operand(set: u32, i: u32) -> u32 {
    OPERANDS + 16 * set + i
}

const fn output_operand(set: u32, j: u32) -> u32 {
    OPERANDS + 16 * set + 8 + j
}

/// One `k`'s operands into set `set`: two quads of tokens and two of outputs from buffer `buffer`.
fn linear_operands(out: &mut Source, tile: LinearTile, buffer: u32, k: u32, set: u32) {
    let base = buffer * tile.buffer();
    let x = base + k * (tile.tokens + 4) * 4;
    let w = base + tile.weights_at() + k * (tile.outputs + 4) * 4;
    for (half, reg) in [(0, token_operand(set, 0)), (1, token_operand(set, 4))] {
        out.line(&format!(
            "ds_load_b128 v[{reg}:{}], v{X_READ} offset:{}",
            reg + 3,
            x + half * tile.tokens / 2 * 4
        ));
    }
    for (half, reg) in [(0, output_operand(set, 0)), (1, output_operand(set, 4))] {
        out.line(&format!(
            "ds_load_b128 v[{reg}:{}], v{W_READ} offset:{}",
            reg + 3,
            w + half * tile.outputs / 2 * 4
        ));
    }
}

/// One `k`'s 64 products as 32 dual-issue pairs: `(i, j)` beside `(i + 1, j ^ 1)` for even `i`, so
/// the pair reads two banks of tokens, two of outputs and writes accumulators of opposite parity.
fn linear_products(out: &mut Source, set: u32) {
    for i in (0..8).step_by(2) {
        for j in 0..8 {
            let (i2, j2) = (i + 1, j ^ 1);
            out.line(&format!(
                "v_dual_fmac_f32 v{}, v{}, v{} :: v_dual_fmac_f32 v{}, v{}, v{}",
                acc(i, j),
                token_operand(set, i),
                output_operand(set, j),
                acc(i2, j2),
                token_operand(set, i2),
                output_operand(set, j2)
            ));
        }
    }
}

/// The sixteen `k` of the chunk staged in `buffer`, operands double-buffered a `k` ahead.
fn linear_chunk(out: &mut Source, tile: LinearTile, buffer: u32) {
    linear_operands(out, tile, buffer, 0, 0);
    for k in 0..LINEAR_CHUNK {
        if k + 1 < LINEAR_CHUNK {
            linear_operands(out, tile, buffer, k + 1, (k + 1) % 2);
            out.line("s_wait_dscnt 0x4");
        } else {
            out.line("s_wait_dscnt 0x0");
        }
        linear_products(out, k % 2);
    }
}

/// The next chunk's global loads into the staging registers, each offset then one chunk on.
fn linear_global_loads(out: &mut Source, tile: LinearTile) {
    for p in 0..tile.x_passes() {
        let reg = STAGING + 4 * p;
        out.line(&format!(
            "global_load_b128 v[{reg}:{}], v{}, s[6:7]",
            reg + 3,
            X_GLOBAL + p
        ));
    }
    for p in 0..tile.w_passes() {
        let reg = STAGING + 4 * (tile.x_passes() + p);
        out.line(&format!(
            "global_load_b128 v[{reg}:{}], v{}, s[8:9]",
            reg + 3,
            W_GLOBAL + p
        ));
    }
    for p in 0..tile.x_passes() {
        out.line(&format!(
            "v_add_nc_u32 v{0}, {1}, v{0}",
            X_GLOBAL + p,
            LINEAR_CHUNK * 4
        ));
    }
    for p in 0..tile.w_passes() {
        out.line(&format!(
            "v_add_nc_u32 v{0}, {1}, v{0}",
            W_GLOBAL + p,
            LINEAR_CHUNK * 4
        ));
    }
}

/// The staged chunk into `buffer`, transposed to `k`-major rows, then the workgroup's barrier.
fn linear_stores(out: &mut Source, tile: LinearTile, buffer: u32) {
    out.line("s_wait_loadcnt 0x0");
    let base = buffer * tile.buffer();
    for p in 0..tile.x_passes() {
        for e in 0..4 {
            out.line(&format!(
                "ds_store_b32 v{X_STORE}, v{} offset:{}",
                STAGING + 4 * p + e,
                base + p * tile.lanes() + e * (tile.tokens + 4) * 4
            ));
        }
    }
    for p in 0..tile.w_passes() {
        for e in 0..4 {
            out.line(&format!(
                "ds_store_b32 v{W_STORE}, v{} offset:{}",
                STAGING + 4 * (tile.x_passes() + p) + e,
                base + tile.weights_at() + p * tile.lanes() + e * (tile.outputs + 4) * 4
            ));
        }
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
}

/// What an epilogue adds to a sum after its bias.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Epilogue {
    Plain,
    Residual,
    Gelu,
}

impl Epilogue {
    const fn label(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Residual => "residual",
            Self::Gelu => "gelu",
        }
    }
}

/// The epilogue of one token `i` of the lane: its eight sums plus the bias (then the residual, or
/// the GELU), stored where the token is a row.
fn linear_store_token(out: &mut Source, tile: LinearTile, i: u32, epilogue: Epilogue) {
    let label = epilogue.label();
    let local = if i < 4 { i } else { tile.tokens / 2 + i - 4 };
    out.comment(&format!("token {i}: t = t0 + 4 tx + {local}"));
    out.line(&format!("v_add_nc_u32 v7, {local}, v1"));
    out.line("v_cmp_gt_u32 vcc_lo, s36, v7");
    out.line("s_and_saveexec_b32 s30, vcc_lo");
    out.line(&format!("s_cbranch_execz .Lskip_{label}_{i}"));
    // v24 = (t ldc + o) 4 for the first quad of outputs
    out.line("v_mul_lo_u32 v24, v7, s47");
    out.line("v_add_nc_u32 v24, v24, v2");
    out.line("v_lshlrev_b32 v24, 2, v24");
    out.line(&format!("v_add_nc_u32 v25, {}, v24", tile.outputs / 2 * 4));
    if epilogue == Epilogue::Residual {
        out.line("global_load_b128 v[32:35], v24, s[12:13]");
        out.line("global_load_b128 v[36:39], v25, s[12:13]");
    }
    for j in 0..8 {
        out.line(&format!(
            "v_add_f32 v{}, v{}, v{}",
            40 + j,
            acc(i, j),
            16 + j
        ));
    }
    match epilogue {
        Epilogue::Plain => {}
        Epilogue::Residual => {
            out.line("s_wait_loadcnt 0x0");
            for j in 0..8 {
                out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", 40 + j, 32 + j));
            }
        }
        Epilogue::Gelu => out.line("s_call_b64 s[48:49], .Lgelu"),
    }
    out.line("global_store_b128 v24, v[40:43], s[4:5]");
    out.line("global_store_b128 v25, v[44:47], s[4:5]");
    out.label(&format!(".Lskip_{label}_{i}"));
    out.line("s_mov_b32 exec_lo, s31");
}

/// `1/√2` rounded to binary32, the chain's first operand.
const INVERSE_ROOT_TWO_BITS: u32 = 0x3f35_04f3;

/// **The GELU of `v{values}` to `v{values + 7}`**, in place, called with its return in `s[48:49]`:
/// exactly the graph chain's sequence, `((erf(u · (1/√2)) + 1) · u) · 0.5`, each operation rounded
/// once, Erf-13 the transcendental program's (six work registers from `v{work}`, the stream
/// `v{work + 6}`, the NaN mask `s52`).
fn linear_gelu(out: &mut Source, values: u32, work: u32) {
    let stream = work + 6;
    out.label(".Lgelu");
    for j in 0..8 {
        let u = values + j;
        out.line(&format!(
            "v_mul_f32 v{stream}, v{u}, 0x{INVERSE_ROOT_TWO_BITS:08x}"
        ));
        super::graph_transcend::erf_in_place(out, stream, work, 52);
        out.line(&format!("v_add_f32 v{stream}, v{stream}, 1.0"));
        out.line(&format!("v_mul_f32 v{stream}, v{stream}, v{u}"));
        out.line(&format!("v_mul_f32 v{u}, v{stream}, 0.5"));
    }
    out.line("s_setpc_b64 s[48:49]");
}

/// **The product program of `tile`.**
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn write_linear(tile: LinearTile) -> String {
    let description = format!(
        "gfx1201 post-norm f32 product of token-major rows by a row-major weight, a tile of {} tokens by {} outputs, eight by eight a lane of {}: an output one fma a column ascending from +0, then the bias, then the optional residual, each rounded once; sixteen k a stage in local memory, double-buffered, the products as dual-issue fmac pairs.",
        tile.tokens,
        tile.outputs,
        tile.lanes()
    );
    let mut out = Source::new(tile.file(), &description);
    let token_lanes = tile.tokens / 8;
    out.comment("s[4:5] c, s[6:7] x, s[8:9] w, s[10:11] bias, s[12:13] residual (0: none)");
    out.comment("s36 rows, s37 K, s38 O, s39 the shift of the output tiles a grid row, s47 the row stride of c and the residual, s51 the GELU (0: none)");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[36:39], s[0:1], 0x28");
    out.line("s_load_dword s47, s[0:1], 0x38");
    out.line("s_load_dword s51, s[0:1], 0x3c");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s31, exec_lo");
    out.comment("s40 = the tile's first token, s41 = its first output");
    out.line("s_lshl_b32 s42, 1, s39");
    out.line("s_sub_u32 s42, s42, 1");
    out.line("s_and_b32 s41, ttmp9, s42");
    out.line(&format!("s_mul_i32 s41, s41, {}", tile.outputs));
    out.line("s_lshr_b32 s40, ttmp9, s39");
    out.line(&format!("s_mul_i32 s40, s40, {}", tile.tokens));
    out.comment("v1 = t0 + 4 tx, v2 = o0 + 4 ty (tx the lane's token quad, ty its output quad)");
    out.line(&format!("v_and_b32 v1, {}, v{LANE}", token_lanes - 1));
    out.line(&format!(
        "v_lshrrev_b32 v2, {}, v{LANE}",
        token_lanes.trailing_zeros()
    ));
    out.line("v_lshlrev_b32 v1, 4, v1");
    out.line("v_lshlrev_b32 v2, 4, v2");
    out.comment("the local reads: 16 tx and 16 ty bytes into a row");
    out.line(&format!("v_mov_b32 v{X_READ}, v1"));
    out.line(&format!("v_mov_b32 v{W_READ}, v2"));
    out.line("v_lshrrev_b32 v1, 2, v1");
    out.line("v_lshrrev_b32 v2, 2, v2");
    out.line("v_add_nc_u32 v1, s40, v1");
    out.line("v_add_nc_u32 v2, s41, v2");
    out.comment("the staging: quad q = lane & 3 of row lane >> 2 (+ lanes / 4 a pass)");
    out.line(&format!("v_and_b32 v20, 3, v{LANE}"));
    out.line(&format!("v_lshrrev_b32 v21, 2, v{LANE}"));
    out.comment("local stores: (4 q (side + 4) + row) 4 bytes");
    out.line(&format!(
        "v_mul_u32_u24 v{X_STORE}, {}, v20",
        4 * (tile.tokens + 4)
    ));
    out.line(&format!("v_add_nc_u32 v{X_STORE}, v{X_STORE}, v21"));
    out.line(&format!("v_lshlrev_b32 v{X_STORE}, 2, v{X_STORE}"));
    out.line(&format!(
        "v_mul_u32_u24 v{W_STORE}, {}, v20",
        4 * (tile.outputs + 4)
    ));
    out.line(&format!("v_add_nc_u32 v{W_STORE}, v{W_STORE}, v21"));
    out.line(&format!("v_lshlrev_b32 v{W_STORE}, 2, v{W_STORE}"));
    out.comment("global offsets: ((row, clamped below the rows) K + 4 q) 4 bytes");
    out.line("s_sub_u32 s43, s36, 1");
    out.line("v_lshlrev_b32 v20, 2, v20");
    for p in 0..tile.x_passes() {
        let reg = X_GLOBAL + p;
        out.line(&format!("v_add_nc_u32 v22, {}, v21", p * tile.lanes() / 4));
        out.line("v_add_nc_u32 v22, s40, v22");
        out.line("v_min_u32 v22, s43, v22");
        out.line(&format!("v_mul_lo_u32 v{reg}, v22, s37"));
        out.line(&format!("v_add_nc_u32 v{reg}, v{reg}, v20"));
        out.line(&format!("v_lshlrev_b32 v{reg}, 2, v{reg}"));
    }
    for p in 0..tile.w_passes() {
        let reg = W_GLOBAL + p;
        out.line(&format!("v_add_nc_u32 v22, {}, v21", p * tile.lanes() / 4));
        out.line("v_add_nc_u32 v22, s41, v22");
        out.line(&format!("v_mul_lo_u32 v{reg}, v22, s37"));
        out.line(&format!("v_add_nc_u32 v{reg}, v{reg}, v20"));
        out.line(&format!("v_lshlrev_b32 v{reg}, 2, v{reg}"));
    }
    out.comment("every sum from +0");
    for i in 0..8 {
        for j in (0..8).step_by(2) {
            out.line(&format!(
                "v_dual_mov_b32 v{}, 0 :: v_dual_mov_b32 v{}, 0",
                acc(i, j),
                acc(i, j + 1)
            ));
        }
    }
    out.comment("chunk 0 into buffer 0");
    linear_global_loads(&mut out, tile);
    linear_stores(&mut out, tile, 0);
    out.comment("s44 = the chunks K / 16 (even), s45 = the chunk in hand");
    out.line(&format!(
        "s_lshr_b32 s44, s37, {}",
        LINEAR_CHUNK.trailing_zeros()
    ));
    out.line("s_mov_b32 s45, 0");
    out.label(".Lpair");
    out.comment("an even chunk: buffer 0, the next one always follows");
    linear_global_loads(&mut out, tile);
    linear_chunk(&mut out, tile, 0);
    linear_stores(&mut out, tile, 1);
    out.line("s_add_u32 s45, s45, 1");
    out.comment("an odd chunk: buffer 1, the next one unless it was the last");
    out.line("s_add_u32 s46, s45, 1");
    out.line("s_cmp_lt_u32 s46, s44");
    out.line("s_cbranch_scc0 .Llast");
    linear_global_loads(&mut out, tile);
    linear_chunk(&mut out, tile, 1);
    linear_stores(&mut out, tile, 0);
    out.line("s_add_u32 s45, s45, 1");
    out.line("s_branch .Lpair");
    out.label(".Llast");
    linear_chunk(&mut out, tile, 1);
    out.comment("the epilogue: v1 = t0 + 4 tx, v2 = o0 + 4 ty; the bias of the lane's outputs");
    out.line("v_lshlrev_b32 v24, 2, v2");
    out.line(&format!("v_add_nc_u32 v25, {}, v24", tile.outputs / 2 * 4));
    out.line("global_load_b128 v[16:19], v24, s[10:11]");
    out.line("global_load_b128 v[20:23], v25, s[10:11]");
    out.line("s_wait_loadcnt 0x0");
    out.line("s_cmp_lg_u64 s[12:13], 0");
    out.line("s_cbranch_scc1 .Lresidual");
    out.line("s_cmp_lg_u32 s51, 0");
    out.line("s_cbranch_scc1 .Lgelu_tokens");
    for epilogue in [Epilogue::Plain, Epilogue::Residual, Epilogue::Gelu] {
        match epilogue {
            Epilogue::Plain => {}
            Epilogue::Residual => out.label(".Lresidual"),
            Epilogue::Gelu => out.label(".Lgelu_tokens"),
        }
        for i in 0..8 {
            linear_store_token(&mut out, tile, i, epilogue);
        }
        out.line("s_endpgm");
    }
    linear_gelu(&mut out, 40, 32);
    out.finish()
}

/// **The scalar-weight product's tile**: 128 tokens by 64 outputs, eight waves, a lane four tokens
/// (its own and the three 32 rows on) by the eight outputs of its wave.
pub const SCALAR_TOKENS: u32 = 128;
pub const SCALAR_OUTPUTS: u32 = 64;
/// The `k` a workgroup stages at once; `K` is a multiple of twice it.
pub const SCALAR_CHUNK: u32 = 32;
/// A staged token row's stride in local memory: the chunk and four values, so the rows' 16-byte
/// reads spread over the banks.
const SCALAR_ROW: u32 = (SCALAR_CHUNK + 4) * 4;
/// One staging buffer (local memory holds two).
const SCALAR_BUFFER: u32 = SCALAR_TOKENS * SCALAR_ROW;

// The scalar-weight product's registers: the two operand sets of four tokens by four `k` (VGPRs)
// and of eight outputs by four `k` (SGPRs), the staged chunk, the 32 sums, the epilogue's values,
// residual and GELU work.
const SC_X: [u32; 2] = [32, 48];
const SC_W: [u32; 2] = [40, 72];
const SC_STAGING: u32 = 64;
const SC_ACC: u32 = 80;
const SC_VALUES: u32 = 112;
const SC_RESIDUAL: u32 = 120;
const SC_GELU_WORK: u32 = 128;

const fn sc_acc(i: u32, j: u32) -> u32 {
    SC_ACC + 8 * i + j
}

/// One step's operands into set `set`: the lane's four tokens' four `k` from local buffer `buffer`
/// (step `step` of the chunk), and the wave's eight weight rows' four `k` at `s38`, which then
/// moves on a step.
fn scalar_operands(out: &mut Source, buffer: u32, step: u32, set: usize) {
    for i in 0..4 {
        let reg = SC_X[set] + 4 * i;
        out.line(&format!(
            "ds_load_b128 v[{reg}:{}], v2 offset:{}",
            reg + 3,
            buffer * SCALAR_BUFFER + i * 32 * SCALAR_ROW + step * 16
        ));
    }
    for j in 0..8 {
        let reg = SC_W[set] + 4 * j;
        out.line(&format!(
            "s_load_b128 s[{reg}:{}], s[{}:{}], s38",
            reg + 3,
            20 + 2 * j,
            21 + 2 * j
        ));
    }
    out.line("s_add_u32 s38, s38, 16");
}

/// One step's 128 products as 64 dual-issue pairs: outputs `j` and `j + 1` of one token beside each
/// other (the token's value read once, the weights two scalar operands, the sums of opposite
/// parity), `k` ascending.
fn scalar_products(out: &mut Source, set: usize) {
    for kk in 0..4 {
        for i in 0..4 {
            for j in (0..8).step_by(2) {
                let x = SC_X[set] + 4 * i + kk;
                out.line(&format!(
                    "v_dual_fmac_f32 v{}, s{}, v{x} :: v_dual_fmac_f32 v{}, s{}, v{x}",
                    sc_acc(i, j),
                    SC_W[set] + 4 * j + kk,
                    sc_acc(i, j + 1),
                    SC_W[set] + 4 * (j + 1) + kk,
                ));
            }
        }
    }
}

/// The 32 `k` of the chunk staged in `buffer`, eight steps of four, each step's operands loaded
/// while the step before it computes.
fn scalar_chunk(out: &mut Source, buffer: u32) {
    let steps = SCALAR_CHUNK / 4;
    scalar_operands(out, buffer, 0, 0);
    for step in 0..steps {
        out.line("s_wait_dscnt 0x0");
        out.line("s_wait_kmcnt 0x0");
        if step + 1 < steps {
            scalar_operands(out, buffer, step + 1, ((step + 1) % 2) as usize);
        }
        scalar_products(out, (step % 2) as usize);
    }
}

/// The next chunk's global loads into the staging registers, each offset then one chunk on.
fn scalar_global_loads(out: &mut Source) {
    for p in 0..4 {
        let reg = SC_STAGING + 4 * p;
        out.line(&format!(
            "global_load_b128 v[{reg}:{}], v{}, s[6:7]",
            reg + 3,
            4 + p
        ));
    }
    for p in 0..4 {
        out.line(&format!(
            "v_add_nc_u32 v{0}, {1}, v{0}",
            4 + p,
            SCALAR_CHUNK * 4
        ));
    }
}

/// The staged chunk into `buffer` (token rows as they lie), then the workgroup's barrier.
fn scalar_stores(out: &mut Source, buffer: u32) {
    out.line("s_wait_loadcnt 0x0");
    for p in 0..4 {
        let reg = SC_STAGING + 4 * p;
        out.line(&format!(
            "ds_store_b128 v3, v[{reg}:{}] offset:{}",
            reg + 3,
            buffer * SCALAR_BUFFER + p * 32 * SCALAR_ROW
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
}

/// The epilogue of token `i` of the lane: its eight sums plus the bias (then the residual, or the
/// GELU), stored where the token is a row.
fn scalar_store_token(out: &mut Source, i: u32, epilogue: Epilogue) {
    let label = epilogue.label();
    out.comment(&format!("token {i}: t = t0 + lane + {}", 32 * i));
    out.line(&format!("v_add_nc_u32 v7, {}, v1", 32 * i));
    out.line("v_cmp_gt_u32 vcc_lo, s16, v7");
    out.line("s_and_saveexec_b32 s105, vcc_lo");
    out.line(&format!("s_cbranch_execz .Lskip_{label}_{i}"));
    out.comment("v24 = (t ldc + o0) 4");
    out.line("v_mul_lo_u32 v24, v7, s14");
    out.line("v_add_nc_u32 v24, s37, v24");
    out.line("v_lshlrev_b32 v24, 2, v24");
    let (r, e) = (SC_RESIDUAL, SC_VALUES);
    if epilogue == Epilogue::Residual {
        out.line(&format!("global_load_b128 v[{r}:{}], v24, s[12:13]", r + 3));
        out.line(&format!(
            "global_load_b128 v[{}:{}], v24, s[12:13] offset:16",
            r + 4,
            r + 7
        ));
    }
    for j in 0..8 {
        out.line(&format!(
            "v_add_f32_e64 v{}, v{}, s{}",
            e + j,
            sc_acc(i, j),
            40 + j
        ));
    }
    match epilogue {
        Epilogue::Plain => {}
        Epilogue::Residual => {
            out.line("s_wait_loadcnt 0x0");
            for j in 0..8 {
                out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", e + j, r + j));
            }
        }
        Epilogue::Gelu => out.line("s_call_b64 s[48:49], .Lgelu"),
    }
    out.line(&format!("global_store_b128 v24, v[{e}:{}], s[4:5]", e + 3));
    out.line(&format!(
        "global_store_b128 v24, v[{}:{}], s[4:5] offset:16",
        e + 4,
        e + 7
    ));
    out.label(&format!(".Lskip_{label}_{i}"));
    out.line("s_mov_b32 exec_lo, s104");
}

/// **The scalar-weight product program**: the definition of [`write_linear`]'s (an output one fma a
/// column ascending from `+0`, then the bias, then the residual or the GELU), its weights read as
/// the scalar operand of the dual-issue products, only the tokens staged in local memory.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn write_linear_scalar() -> String {
    let mut out = Source::new(
        "post_norm_linear_scalar_gfx1201_v1.s",
        "gfx1201 post-norm f32 product of token-major rows by a row-major weight, a tile of 128 tokens by 64 outputs in eight waves, a lane four tokens by its wave's eight outputs: an output one fma a column ascending from +0, then the bias, then the optional residual or GELU, each rounded once; the tokens 32 k a stage in local memory, double-buffered, the weights read by scalar loads as the scalar operand of dual-issue fmac pairs.",
    );
    out.comment("s[4:5] c, s[6:7] x, s[8:9] w, s[10:11] bias, s[12:13] residual (0: none)");
    out.comment("s16 rows, s17 K, s18 O, s19 the shift of the output tiles a grid row, s14 the row stride of c and the residual, s15 the GELU (0: none)");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x28");
    out.line("s_load_dwordx2 s[14:15], s[0:1], 0x38");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s104, exec_lo");
    out.comment("s36 = the tile's first token, s37 = the wave's first output");
    out.line("s_lshl_b32 s2, 1, s19");
    out.line("s_sub_u32 s2, s2, 1");
    out.line("s_and_b32 s37, ttmp9, s2");
    out.line(&format!("s_mul_i32 s37, s37, {SCALAR_OUTPUTS}"));
    out.line("s_lshr_b32 s36, ttmp9, s19");
    out.line(&format!("s_mul_i32 s36, s36, {SCALAR_TOKENS}"));
    out.line("v_lshrrev_b32 v1, 5, v0");
    out.line("v_readfirstlane_b32 s3, v1");
    out.line("s_lshl_b32 s3, s3, 3");
    out.line("s_add_u32 s37, s37, s3");
    out.comment("s[20:35] = the wave's eight weight rows: w + (o0 + j) K 4");
    out.line("s_lshl_b32 s3, s17, 2");
    out.line("s_mul_i32 s2, s37, s3");
    out.line("s_add_u32 s20, s8, s2");
    out.line("s_addc_u32 s21, s9, 0");
    for j in 1..8 {
        out.line(&format!("s_add_u32 s{}, s{}, s3", 20 + 2 * j, 18 + 2 * j));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", 21 + 2 * j, 19 + 2 * j));
    }
    out.line("s_mov_b32 s38, 0");
    out.comment("v1 = the lane's first token (t0 + lane in the wave); v2 = its local reads");
    out.line("v_and_b32 v8, 31, v0");
    out.line("v_add_nc_u32 v1, s36, v8");
    out.line(&format!("v_mul_u32_u24 v2, {SCALAR_ROW}, v8"));
    out.comment(
        "staging: row r = lane >> 3 (+ 32 a pass), quad q = lane & 7; v3 = its local store",
    );
    out.line("v_lshrrev_b32 v9, 3, v0");
    out.line("v_and_b32 v10, 7, v0");
    out.line(&format!("v_mul_u32_u24 v3, {SCALAR_ROW}, v9"));
    out.line("v_lshlrev_b32 v11, 4, v10");
    out.line("v_add_nc_u32 v3, v3, v11");
    out.comment("v4..v7 = ((row, clamped below the rows) K + 4 q) 4 for each pass");
    out.line("s_sub_u32 s2, s16, 1");
    out.line("v_lshlrev_b32 v10, 2, v10");
    for p in 0..4 {
        out.line(&format!("v_add_nc_u32 v12, {}, v9", 32 * p));
        out.line("v_add_nc_u32 v12, s36, v12");
        out.line("v_min_u32 v12, s2, v12");
        out.line(&format!("v_mul_lo_u32 v{}, v12, s17", 4 + p));
        out.line(&format!("v_add_nc_u32 v{0}, v{0}, v10", 4 + p));
        out.line(&format!("v_lshlrev_b32 v{0}, 2, v{0}", 4 + p));
    }
    out.comment("every sum from +0");
    for i in 0..4 {
        for j in (0..8).step_by(2) {
            out.line(&format!(
                "v_dual_mov_b32 v{}, 0 :: v_dual_mov_b32 v{}, 0",
                sc_acc(i, j),
                sc_acc(i, j + 1)
            ));
        }
    }
    out.comment("chunk 0 into buffer 0");
    scalar_global_loads(&mut out);
    scalar_stores(&mut out, 0);
    out.comment("s39 = the chunks K / 32 (even), s2 = the chunk in hand");
    out.line(&format!(
        "s_lshr_b32 s39, s17, {}",
        SCALAR_CHUNK.trailing_zeros()
    ));
    out.line("s_mov_b32 s2, 0");
    out.label(".Lpair");
    scalar_global_loads(&mut out);
    scalar_chunk(&mut out, 0);
    scalar_stores(&mut out, 1);
    out.line("s_add_u32 s2, s2, 1");
    out.line("s_add_u32 s3, s2, 1");
    out.line("s_cmp_lt_u32 s3, s39");
    out.line("s_cbranch_scc0 .Llast");
    scalar_global_loads(&mut out);
    scalar_chunk(&mut out, 1);
    scalar_stores(&mut out, 0);
    out.line("s_add_u32 s2, s2, 1");
    out.line("s_branch .Lpair");
    out.label(".Llast");
    scalar_chunk(&mut out, 1);
    out.comment("the epilogue: the bias of the wave's outputs in s[40:47]");
    out.line("s_lshl_b32 s3, s37, 2");
    out.line("s_load_b256 s[40:47], s[10:11], s3");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_lg_u64 s[12:13], 0");
    out.line("s_cbranch_scc1 .Lresidual");
    out.line("s_cmp_lg_u32 s15, 0");
    out.line("s_cbranch_scc1 .Lgelu_tokens");
    for epilogue in [Epilogue::Plain, Epilogue::Residual, Epilogue::Gelu] {
        match epilogue {
            Epilogue::Plain => {}
            Epilogue::Residual => out.label(".Lresidual"),
            Epilogue::Gelu => out.label(".Lgelu_tokens"),
        }
        for i in 0..4 {
            scalar_store_token(&mut out, i, epilogue);
        }
        out.line("s_endpgm");
    }
    linear_gelu(&mut out, SC_VALUES, SC_GELU_WORK);
    out.finish()
}

/// The attention's argument block: `out, q, k, v, blocks` (eight bytes each), then the rows' stride
/// of `q`, `k` and `v` and of `out` (in values), `c = scale · log₂ e` and the shift of the heads.
pub const ATTENTION_KERNARG_BYTES: u32 = 64;
/// The keys of one tile, and the queries of one workgroup.
pub const ATTENTION_TILE: u32 = 32;
/// The head width the attention takes.
pub const ATTENTION_HEAD_WIDTH: u32 = 64;
/// Bytes of one block entry: the sequence's first row, its length, the block's first query, a pad.
pub const ATTENTION_BLOCK_BYTES: u32 = 16;

// The attention's registers: the query, the output, the scores (then the weights), the running
// maximum and sum.
const Q: u32 = 32;
const O: u32 = 96;
const S: u32 = 160;
const M: u32 = 192;
const L: u32 = 193;
/// The two scalar operand sets, 32 values each.
const SET: [u32; 2] = [40, 72];

/// One step of the scores: keys `4 g + u` (`u < 4`), dimensions `8 c ..`, from set `set`.
fn score_step(out: &mut Source, g: u32, c: u32, set: u32) {
    for e in 0..8 {
        for u in [0, 2] {
            out.line(&format!(
                "v_dual_fmac_f32 v{}, s{}, v{} :: v_dual_fmac_f32 v{}, s{}, v{}",
                S + 4 * g + u,
                set + 8 * u + e,
                Q + 8 * c + e,
                S + 4 * g + u + 1,
                set + 8 * (u + 1) + e,
                Q + 8 * c + e
            ));
        }
    }
}

/// The scalar loads of score step `(g, c)` into `set`: key `4 g + u` at `s{u}` bytes past the
/// tile's first key, its dimensions `8 c ..`.
fn score_loads(out: &mut Source, c: u32, set: u32) {
    for u in 0..4 {
        out.line(&format!(
            "s_load_b256 s[{}:{}], s[32:33], s{u} offset:{}",
            set + 8 * u,
            set + 8 * u + 7,
            32 * c
        ));
    }
}

/// The key offsets of group `g`: `s{u} = (4 g + u) · row bytes`.
fn score_offsets(out: &mut Source, g: u32) {
    for u in 0..4 {
        out.line(&format!("s_mul_i32 s{u}, s28, {}", 4 * g + u));
    }
}

/// The scalar loads of value step `(pair, c)` into `set`: keys `2 pair` and `2 pair + 1`, their
/// dimensions `16 c ..`.
fn value_loads(out: &mut Source, c: u32, set: u32) {
    for u in 0..2 {
        out.line(&format!(
            "s_load_b512 s[{}:{}], s[34:35], s{u} offset:{}",
            set + 16 * u,
            set + 16 * u + 15,
            64 * c
        ));
    }
}

fn value_offsets(out: &mut Source, pair: u32) {
    for u in 0..2 {
        out.line(&format!("s_mul_i32 s{u}, s28, {}", 2 * pair + u));
    }
}

/// Key `j`'s weighted values over dimensions `16 c ..` from `set`.
fn value_key(out: &mut Source, j: u32, c: u32, set: u32) {
    for e in (0..16).step_by(2) {
        out.line(&format!(
            "v_dual_fmac_f32 v{}, s{}, v{} :: v_dual_fmac_f32 v{}, s{}, v{}",
            O + 16 * c + e,
            set + e,
            S + j,
            O + 16 * c + e + 1,
            set + e + 1,
            S + j
        ));
    }
}

/// **The attention program.**
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn write_attention() -> String {
    let mut out = Source::new(
        "post_norm_attention_gfx1201_v1.s",
        "gfx1201 post-norm f32 bidirectional attention of one 64-wide head over its own sequence: a lane a query, 32 queries a one-wave workgroup; keys and values in tiles of 32 rows from the sequence's first row read by scalar loads; a score one fma a dimension ascending from +0, an exact tile maximum, v_exp_f32 weights with an online rescale, the sum and the weighted values key by key ascending, the output times rcp of the sum.",
    );
    let steps = 64_u32;
    out.comment("s[4:5] out, s[6:7] q, s[8:9] k, s[10:11] v, s[12:13] the blocks");
    out.comment(
        "s16 the q/k/v row stride, s17 the out row stride (values), s18 c, s19 the heads' shift",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x28");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s38, exec_lo");
    out.comment(
        "s20 = the head, s21 = the block; s[24:27] = its sequence's first row, length, first query",
    );
    out.line("s_lshl_b32 s22, 1, s19");
    out.line("s_sub_u32 s22, s22, 1");
    out.line("s_and_b32 s20, ttmp9, s22");
    out.line("s_lshr_b32 s21, ttmp9, s19");
    out.line(&format!(
        "s_lshl_b32 s22, s21, {}",
        ATTENTION_BLOCK_BYTES.trailing_zeros()
    ));
    out.line("s_load_dwordx4 s[24:27], s[12:13], s22 offset:0x0");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s28 = the row's bytes, s36 = the head's bytes");
    out.line("s_lshl_b32 s28, s16, 2");
    out.line(&format!(
        "s_lshl_b32 s36, s20, {}",
        (ATTENTION_HEAD_WIDTH * 4).trailing_zeros()
    ));
    out.comment("v1 = the lane's query row: first + min(first query + lane, length - 1)");
    out.line("v_and_b32 v2, 31, v0");
    out.line("v_add_nc_u32 v2, s26, v2");
    out.line("s_sub_u32 s22, s25, 1");
    out.line("v_min_u32 v1, s22, v2");
    out.line("v_add_nc_u32 v1, s24, v1");
    out.comment("v3 = the query's bytes in q: row stride + head");
    out.line("v_mul_lo_u32 v3, v1, s28");
    out.line("v_add_nc_u32 v3, s36, v3");
    for i in 0..16 {
        out.line(&format!(
            "global_load_b128 v[{}:{}], v3, s[6:7] offset:{}",
            Q + 4 * i,
            Q + 4 * i + 3,
            16 * i
        ));
    }
    out.comment("the output and the sum from +0, the running maximum -inf");
    for d in (0..ATTENTION_HEAD_WIDTH).step_by(2) {
        out.line(&format!(
            "v_dual_mov_b32 v{}, 0 :: v_dual_mov_b32 v{}, 0",
            O + d,
            O + d + 1
        ));
    }
    out.line(&format!("v_mov_b32 v{M}, 0xff800000"));
    out.line(&format!("v_mov_b32 v{L}, 0"));
    out.line("s_wait_loadcnt 0x0");
    out.line("s_mov_b32 s29, 0");
    out.label(".Ltile");
    out.comment("s30 = the keys left; s[32:33] = the tile's first key, s[34:35] its first value");
    out.line("s_sub_u32 s30, s25, s29");
    out.line("s_add_u32 s22, s24, s29");
    out.line("s_mul_i32 s22, s22, s28");
    out.line("s_add_u32 s22, s22, s36");
    out.line("s_add_u32 s32, s8, s22");
    out.line("s_addc_u32 s33, s9, 0");
    out.line("s_add_u32 s34, s10, s22");
    out.line("s_addc_u32 s35, s11, 0");
    out.comment("the scores from +0");
    for j in (0..ATTENTION_TILE).step_by(2) {
        out.line(&format!(
            "v_dual_mov_b32 v{}, 0 :: v_dual_mov_b32 v{}, 0",
            S + j,
            S + j + 1
        ));
    }
    score_offsets(&mut out, 0);
    score_loads(&mut out, 0, SET[0]);
    for n in 0..steps {
        let (g, c) = (n / 8, n % 8);
        out.line("s_wait_kmcnt 0x0");
        if n + 1 < steps {
            let (g2, c2) = ((n + 1) / 8, (n + 1) % 8);
            if c2 == 0 {
                // the next group's keys only where the tile holds one
                out.line(&format!("s_cmp_ge_u32 {}, s30", 4 * g2));
                out.line(&format!("s_cbranch_scc1 .Lscore_{n}"));
                score_offsets(&mut out, g2);
            }
            score_loads(&mut out, c2, SET[((n + 1) % 2) as usize]);
            if c2 == 0 {
                out.label(&format!(".Lscore_{n}"));
            }
        }
        score_step(&mut out, g, c, SET[(n % 2) as usize]);
        if c == 7 && n + 1 < steps {
            out.line(&format!("s_cmp_ge_u32 {}, s30", 4 * (g + 1)));
            out.line("s_cbranch_scc1 .Lscored");
        }
    }
    out.label(".Lscored");
    out.line("s_wait_kmcnt 0x0");
    out.comment("t = s c; a key past the sequence scores -inf (the last tile only)");
    for j in (0..ATTENTION_TILE).step_by(2) {
        out.line(&format!(
            "v_dual_mul_f32 v{0}, s18, v{0} :: v_dual_mul_f32 v{1}, s18, v{1}",
            S + j,
            S + j + 1
        ));
    }
    out.line(&format!("s_cmp_ge_u32 s30, {ATTENTION_TILE}"));
    out.line("s_cbranch_scc1 .Lwhole");
    for j in 1..ATTENTION_TILE {
        out.line(&format!("s_cmp_lt_u32 {j}, s30"));
        out.line("s_cselect_b32 s37, -1, 0");
        out.line(&format!(
            "v_cndmask_b32_e64 v{0}, 0xff800000, v{0}, s37",
            S + j
        ));
    }
    out.label(".Lwhole");
    out.comment("v194 = the tile's maximum, a fixed tree; v195 = the running maximum m'");
    let mut level: Vec<u32> = (0..ATTENTION_TILE).map(|j| S + j).collect();
    let temps = [196_u32, 212];
    let mut round = 0;
    while level.len() > 1 {
        let base = temps[round % 2];
        let next: Vec<u32> = (0..level.len() as u32 / 2).map(|i| base + i).collect();
        for (i, target) in next.iter().enumerate() {
            out.line(&format!(
                "v_max_num_f32 v{target}, v{}, v{}",
                level[2 * i],
                level[2 * i + 1]
            ));
        }
        level = next;
        round += 1;
    }
    out.line(&format!("v_max_num_f32 v195, v{M}, v{}", level[0]));
    out.comment("v194 = alpha = 2^(m - m'); m = m'");
    out.line(&format!("v_sub_f32 v194, v{M}, v195"));
    out.line("v_exp_f32 v194, v194");
    out.line(&format!("v_mov_b32 v{M}, v195"));
    out.comment("p = 2^(t - m')");
    for j in 0..ATTENTION_TILE {
        out.line(&format!("v_sub_f32 v{0}, v{0}, v195", S + j));
    }
    for j in 0..ATTENTION_TILE {
        out.line(&format!("v_exp_f32 v{0}, v{0}", S + j));
    }
    out.comment("l = l alpha, then + p key by key ascending (a key past the sequence weighs +0)");
    out.line(&format!("v_mul_f32 v{L}, v{L}, v194"));
    for j in 0..ATTENTION_TILE {
        out.line(&format!("v_add_f32 v{L}, v{L}, v{}", S + j));
    }
    out.comment("o = o alpha");
    for d in (0..ATTENTION_HEAD_WIDTH).step_by(2) {
        out.line(&format!(
            "v_dual_mul_f32 v{0}, v194, v{0} :: v_dual_mul_f32 v{1}, v194, v{1}",
            O + d,
            O + d + 1
        ));
    }
    out.comment("the weighted values, key by key ascending; a key past the sequence is skipped");
    value_offsets(&mut out, 0);
    value_loads(&mut out, 0, SET[0]);
    for n in 0..steps {
        let (pair, c) = (n / 4, n % 4);
        let set = SET[(n % 2) as usize];
        out.line("s_wait_kmcnt 0x0");
        if n + 1 < steps {
            let (p2, c2) = ((n + 1) / 4, (n + 1) % 4);
            if c2 == 0 {
                out.line(&format!("s_cmp_ge_u32 {}, s30", 2 * p2));
                out.line(&format!("s_cbranch_scc1 .Lvalue_{n}"));
                value_offsets(&mut out, p2);
            }
            value_loads(&mut out, c2, SET[((n + 1) % 2) as usize]);
            if c2 == 0 {
                out.label(&format!(".Lvalue_{n}"));
            }
        }
        value_key(&mut out, 2 * pair, c, set);
        out.line(&format!("s_cmp_ge_u32 {}, s30", 2 * pair + 1));
        out.line(&format!("s_cbranch_scc1 .Lsecond_{n}"));
        value_key(&mut out, 2 * pair + 1, c, set + 16);
        out.label(&format!(".Lsecond_{n}"));
        if c == 3 && n + 1 < steps {
            out.line(&format!("s_cmp_ge_u32 {}, s30", 2 * (pair + 1)));
            out.line("s_cbranch_scc1 .Lvalued");
        }
    }
    out.label(".Lvalued");
    out.line("s_wait_kmcnt 0x0");
    out.line(&format!("s_add_u32 s29, s29, {ATTENTION_TILE}"));
    out.line("s_cmp_lt_u32 s29, s25");
    out.line("s_cbranch_scc1 .Ltile");
    out.comment("o / l as o rcp(l); a lane whose query is in the sequence stores its row");
    out.line(&format!("v_rcp_f32 v194, v{L}"));
    for d in (0..ATTENTION_HEAD_WIDTH).step_by(2) {
        out.line(&format!(
            "v_dual_mul_f32 v{0}, v194, v{0} :: v_dual_mul_f32 v{1}, v194, v{1}",
            O + d,
            O + d + 1
        ));
    }
    out.line("v_cmp_gt_u32 vcc_lo, s25, v2");
    out.line("s_and_saveexec_b32 s39, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line("s_lshl_b32 s22, s17, 2");
    out.line("v_mul_lo_u32 v3, v1, s22");
    out.line("v_add_nc_u32 v3, s36, v3");
    for i in 0..16 {
        out.line(&format!(
            "global_store_b128 v3, v[{}:{}], s[4:5] offset:{}",
            O + 4 * i,
            O + 4 * i + 3,
            16 * i
        ));
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// The LayerNorm's argument block: `dst, x, scale, bias` (eight bytes each), then `rows`, `n`,
/// `f32(n)` and `epsilon` (f32 bits).
pub const LAYER_NORM_KERNARG_BYTES: u32 = 64;
/// The values of a row one step of a pass holds: eight 16-byte loads a lane.
pub const LAYER_NORM_STEP: u32 = 32;
/// Rows a workgroup: one wave, a lane a row.
pub const LAYER_NORM_ROWS: u32 = 32;

/// The register banks of a pass's steps: three steps' loads in flight while one computes (two
/// banks for the last pass, whose steps are long enough to cover their loads and whose code is
/// twice a step's).
const LN_BANKS: [&[u32]; 3] = [&[32, 64, 96, 128], &[32, 64, 96, 128], &[32, 64]];

/// Issues the eight loads of one step of the lane's row into `bank`, at the row's byte offset `v2`
/// plus `s21`, held to the row's last step (a load past the row reads that step again and is never
/// used, so every step waits on the same count).
fn layer_norm_loads(out: &mut Source, bank: u32) {
    out.line("s_min_u32 s24, s21, s25");
    out.line("v_add_nc_u32 v3, s24, v2");
    for c in 0..LAYER_NORM_STEP / 4 {
        out.line(&format!(
            "global_load_b128 v[{}:{}], v3, s[6:7] offset:{}",
            bank + 4 * c,
            bank + 4 * c + 3,
            16 * c
        ));
    }
}

/// `v{d} = x − mean` with `x` in `v{x}`, the mean in `v11` and its NaN mask in `s34`: exactly the
/// graph LayerNorm's binary32 subtraction (a NaN mean answers itself where `x` is a number).
fn layer_norm_deviation(out: &mut Source, d: u32, x: u32) {
    out.line(&format!("v_sub_f32 v{d}, v{x}, v11"));
    out.line(&format!("v_cmp_o_f32_e64 s35, v{x}, v{x}"));
    out.line("s_and_b32 s35, s34, s35");
    out.line(&format!("v_cndmask_b32_e64 v{d}, v{d}, v11, s35"));
}

/// The elements whose quotients run interleaved, each with five scratch registers from
/// [`LN_DIVIDE`] and its own saved `vcc` from `s26`.
const LN_GROUP: u32 = 8;
const LN_DIVIDE: u32 = 160;

/// `v{x} = v{x} / v19` for the [`LN_GROUP`] elements from `first` of `bank`, exactly
/// [`divide_f32`]'s instructions for each, interleaved one instruction of every element at a time
/// (each element's own scratch and its own `vcc`, so the values are the ones the sequence answers
/// alone).
fn layer_norm_divide_group(out: &mut Source, bank: u32, first: u32) {
    let elements: Vec<(u32, [u32; 5], u32)> = (0..LN_GROUP)
        .map(|g| {
            let t = LN_DIVIDE + 5 * g;
            (bank + first + g, [t, t + 1, t + 2, t + 3, t + 4], 26 + g)
        })
        .collect();
    let each = |out: &mut Source, line: &dyn Fn(u32, [u32; 5], u32) -> String| {
        for &(x, t, saved) in &elements {
            out.line(&line(x, t, saved));
        }
    };
    each(out, &|x, t, _| {
        format!("v_div_scale_f32 v{}, null, v19, v19, v{x}", t[0])
    });
    each(out, &|_, t, _| format!("v_rcp_f32 v{}, v{}", t[1], t[0]));
    each(out, &|_, t, _| {
        format!("v_xor_b32 v{0}, 0x80000000, v{0}", t[0])
    });
    each(out, &|_, t, _| {
        format!("v_fma_f32 v{}, v{}, v{}, 1.0", t[2], t[0], t[1])
    });
    each(out, &|_, t, _| {
        format!("v_fmac_f32 v{}, v{}, v{}", t[1], t[2], t[1])
    });
    each(out, &|x, t, saved| {
        format!("v_div_scale_f32 v{}, s{saved}, v{x}, v19, v{x}", t[2])
    });
    each(out, &|_, t, _| {
        format!("v_mul_f32 v{}, v{}, v{}", t[3], t[2], t[1])
    });
    each(out, &|_, t, _| {
        format!("v_fma_f32 v{}, v{}, v{}, v{}", t[4], t[0], t[3], t[2])
    });
    each(out, &|_, t, _| {
        format!("v_fmac_f32 v{}, v{}, v{}", t[3], t[4], t[1])
    });
    each(out, &|_, t, _| {
        format!("v_fmac_f32 v{}, v{}, v{}", t[2], t[0], t[3])
    });
    for &(_, t, saved) in &elements {
        out.line(&format!("s_mov_b32 vcc_lo, s{saved}"));
        out.line(&format!(
            "v_div_fmas_f32 v{}, v{}, v{}, v{}",
            t[0], t[2], t[1], t[3]
        ));
    }
    each(out, &|x, t, _| {
        format!("v_div_fixup_f32 v{x}, v{}, v19, v{x}", t[0])
    });
}

/// One step of a pass on `bank`: `which` 0 adds the values to the sum `v10`, 1 their squared
/// deviations to `v18`, 2 writes `f32(d / root) · scale + bias` back and stores the step. Where no
/// lane's mean is NaN (`s34` empty) a deviation is the subtraction alone and the independent
/// operations of the step's values run side by side; otherwise each value runs the graph program's
/// sequence on its own. The operations, their operands and their order into a sum are the same on
/// both roads.
fn layer_norm_step(out: &mut Source, bank: u32, which: u32) {
    let label = format!(".Lstep{which}_{bank}");
    match which {
        0 => {
            for e in 0..LAYER_NORM_STEP {
                out.line(&format!("v_add_f32 v10, v10, v{}", bank + e));
            }
        }
        1 => {
            out.line("s_cmp_lg_u32 s34, 0");
            out.line(&format!("s_cbranch_scc1 {label}_nan"));
            for e in 0..LAYER_NORM_STEP {
                out.line(&format!("v_sub_f32 v{}, v{}, v11", LN_DIVIDE + e, bank + e));
            }
            for e in 0..LAYER_NORM_STEP {
                out.line(&format!("v_mul_f32 v{0}, v{0}, v{0}", LN_DIVIDE + e));
            }
            for e in 0..LAYER_NORM_STEP {
                out.line(&format!("v_add_f32 v18, v18, v{}", LN_DIVIDE + e));
            }
            out.line(&format!("s_branch {label}_done"));
            out.label(&format!("{label}_nan"));
            for e in 0..LAYER_NORM_STEP {
                layer_norm_deviation(out, 5, bank + e);
                out.line("v_mul_f32 v5, v5, v5");
                out.line("v_add_f32 v18, v18, v5");
            }
            out.label(&format!("{label}_done"));
        }
        _ => {
            out.comment("the step's scale in s[40:71], its bias in s[72:103]");
            out.line("s_load_b512 s[40:55], s[8:9], s22");
            out.line("s_load_b512 s[56:71], s[8:9], s22 offset:0x40");
            out.line("s_load_b512 s[72:87], s[10:11], s22");
            out.line("s_load_b512 s[88:103], s[10:11], s22 offset:0x40");
            out.line("s_cmp_lg_u32 s34, 0");
            out.line(&format!("s_cbranch_scc1 {label}_nan"));
            for e in 0..LAYER_NORM_STEP {
                out.line(&format!("v_sub_f32 v{0}, v{0}, v11", bank + e));
            }
            for first in (0..LAYER_NORM_STEP).step_by(LN_GROUP as usize) {
                layer_norm_divide_group(out, bank, first);
            }
            out.line(&format!("s_branch {label}_done"));
            out.label(&format!("{label}_nan"));
            for e in 0..LAYER_NORM_STEP {
                let x = bank + e;
                layer_norm_deviation(out, 5, x);
                divide_f32(out, x, 5, 19, [13, 14, 15, 16, 17]);
            }
            out.label(&format!("{label}_done"));
            out.line("s_wait_kmcnt 0x0");
            for e in 0..LAYER_NORM_STEP {
                let x = bank + e;
                out.line(&format!("v_mul_f32_e64 v{x}, v{x}, s{}", 40 + e));
            }
            for e in 0..LAYER_NORM_STEP {
                let x = bank + e;
                out.line(&format!("v_add_f32_e64 v{x}, v{x}, s{}", 72 + e));
            }
            out.line("v_add_nc_u32 v3, s22, v2");
            for c in 0..LAYER_NORM_STEP / 4 {
                out.line(&format!(
                    "global_store_b128 v3, v[{}:{}], s[4:5] offset:{}",
                    bank + 4 * c,
                    bank + 4 * c + 3,
                    16 * c
                ));
            }
        }
    }
}

/// One pass over the row, a turn of one step a bank: each step computes once its own loads have
/// landed, then loads the step a turn ahead into its bank (`n` a multiple of 128): `s21` the byte
/// offset loaded next, `s22` the step's own.
fn layer_norm_pass(out: &mut Source, which: u32) {
    let label = format!(".Lpass{which}");
    let bank_list = LN_BANKS[which as usize];
    let banks = bank_list.len() as u32;
    let loads = LAYER_NORM_STEP / 4;
    out.line("s_mov_b32 s21, 0");
    out.line("s_mov_b32 s22, 0");
    for bank in &bank_list[..bank_list.len() - 1] {
        layer_norm_loads(out, *bank);
        out.line(&format!("s_add_u32 s21, s21, {}", LAYER_NORM_STEP * 4));
    }
    out.label(&label);
    for (turn, bank) in bank_list.iter().copied().enumerate() {
        // the banks after this one hold loads still in flight, at most `banks - 2` of them a step
        out.line(&format!("s_wait_loadcnt 0x{:x}", loads * (banks - 2)));
        layer_norm_step(out, bank, which);
        out.line(&format!("s_add_u32 s22, s22, {}", LAYER_NORM_STEP * 4));
        let ahead = bank_list[(turn + banks as usize - 1) % banks as usize];
        layer_norm_loads(out, ahead);
        out.line(&format!("s_add_u32 s21, s21, {}", LAYER_NORM_STEP * 4));
    }
    out.line("s_cmp_lt_u32 s22, s23");
    out.line(&format!("s_cbranch_scc1 {label}"));
    out.line("s_wait_loadcnt 0x0");
}

/// **The post-norm encoder's LayerNorm**, a lane a row: exactly the graph LayerNorm's values
/// (`layernormalization-17-s17-v1`, the CPU oracle's order): the row's sum from `+0` in ascending
/// order, `mean = sum / f32(n)`, the ascending sum of `d · d` with `d = x − mean`, `root =
/// sqrt(squares / f32(n) + epsilon)`, then `f32(d / root) · scale[i] + bias[i]`, every operation one
/// IEEE rounding, the quotients and the root correctly rounded, denormals kept. Where the graph
/// program adds a row's values one lane after another inside one wave, here each lane walks its own
/// row, so the additions are the same ones in the same order.
#[must_use]
pub fn write_layer_norm() -> String {
    let mut out = Source::new(
        "post_norm_layer_norm_gfx1201_v1.s",
        "gfx1201 post-norm LayerNorm over rows of f32, a lane a row: the row's sum and its sum of squared deviations from +0 in ascending order, the mean, variance and quotient correctly rounded divisions, the correctly rounded square root, then the scale and the bias, every operation separately rounded, denormals kept; the graph LayerNorm's values bit for bit.",
    );
    out.comment("s[4:5] dst, s[6:7] x, s[8:9] scale, s[10:11] bias, s12 rows, s13 n, s14 f32(n), s15 epsilon");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.comment("v1 = the lane's row; a lane past the rows is off");
    out.line(&format!(
        "s_lshl_b32 s16, ttmp9, {}",
        LAYER_NORM_ROWS.trailing_zeros()
    ));
    out.line("v_add_nc_u32 v1, s16, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s12, v1");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.comment("v2 = the row's byte offset, s23 = the row's bytes, s25 = its last step's offset");
    out.line("s_lshl_b32 s23, s13, 2");
    out.line(&format!("s_sub_u32 s25, s23, {}", LAYER_NORM_STEP * 4));
    out.line("v_mul_lo_u32 v2, v1, s23");
    out.comment("pass 1: v10 = the row's sum from +0, in ascending order");
    out.line("v_mov_b32 v10, 0");
    layer_norm_pass(&mut out, 0);
    out.comment("v11 = mean = sum / f32(n), correctly rounded; s34 its NaN mask");
    out.line("v_mov_b32 v12, s14");
    divide_f32(&mut out, 11, 10, 12, [13, 14, 15, 16, 17]);
    out.line("v_cmp_u_f32_e64 s34, v11, v11");
    out.comment("pass 2: v18 = the sum of d * d from +0, d = x - mean, each operation rounded");
    out.line("v_mov_b32 v18, 0");
    layer_norm_pass(&mut out, 1);
    out.comment("v19 = root = sqrt(squares / f32(n) + epsilon), each step correctly rounded");
    divide_f32(&mut out, 19, 18, 12, [13, 14, 15, 16, 17]);
    out.line("v_add_f32_e64 v19, v19, s15");
    const { assert!(20 + SQRT_SCRATCH <= 25) };
    sqrt(&mut out, 19, 20, 36);
    out.comment("pass 3: y = f32(d / root) * scale[i] + bias[i]");
    layer_norm_pass(&mut out, 2);
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}
