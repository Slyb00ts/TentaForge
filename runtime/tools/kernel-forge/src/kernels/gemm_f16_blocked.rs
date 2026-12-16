//! **The `F16` product's 128-token tile, blocked through local memory** (the second series of 2026-12-16, Radiance's
//! `r4d_gemm_bf16_nt_tiled` read before it was written): a workgroup of eight waves answers 128 output rows by 128
//! tokens, as [`super::gemm_bf16::write_f16`]'s 128-token form did, so the host's geometry is unchanged. Each 64-value
//! slice of the contraction is staged once into local memory (the weights' 128 rows at a 144-byte pitch, the activation
//! tile's eight 2 KiB token-tile runs as they lie), the next slice loaded into registers while this one computes, and
//! each wave reads two row fragments and four token fragments a 16-value step for eight WMMAs (six local reads where the
//! unblocked form made nine global ones).
//!
//! **The same bits.** A fragment is the same sixteen bytes in the same lanes the unblocked form read (a weight half
//! permuted into the tile's order `(0, 2), (1, 3), (4, 6), (5, 7)`, an activation lane's sixteen bytes of the lane-major
//! tile), and every accumulator still adds one WMMA a 16-value block of the contraction in ascending order from zero,
//! then takes the narrowed copy's `2^k` back where the scale word names one. So every column is the unblocked form's,
//! and the `BF16` products' (`a_narrowed_bf16_plane_answers_the_bf16_products_bits`).

use super::gemm_bf16::{MIRROR_ARGUMENT, MIRROR_ROWS_ARGUMENT, SCALE_ARGUMENT};
use crate::asm::Source;

/// `2^-k`'s bits are this less `2^k`'s, for a power of two.
const INVERSE: u32 = 0x7f00_0000;
/// Bytes a staged weight row takes in local memory: the slice's 128 bytes and 16 of padding, so the sixteen rows a
/// fragment read touches start on different banks.
const WEIGHT_PITCH: usize = 144;
/// Rows a workgroup answers, and tokens.
const BLOCK_ROWS: usize = 128;
const BLOCK_TOKENS: usize = 128;
/// Where the staged activations start in local memory.
const ACTIVATION_AT: usize = BLOCK_ROWS * WEIGHT_PITCH;
/// **The local memory a workgroup takes** (the dispatch packet's group segment): the weights' rows and the
/// activations' eight token tiles of four 512-byte groups.
pub const GROUP_SEGMENT: usize = ACTIVATION_AT + 8 * 4 * 512;

pub fn write() -> String {
    // registers
    let acc = 8; // 2 row tiles x 4 token tiles x 8
    let wraw = acc + 64; // 2 row tiles x 4 steps x 4
    let act = wraw + 32; // 4 token tiles x 4 steps x 4
    let af = act + 64; // 2 row tiles' permuted fragment
    let pw = af + 8; // the next slice's weights, 4 chunks
    let pa = pw + 16; // and activations, 4 chunks
    let wv = pa + 16; // 4 weight row addresses
    let av = wv + 4; // 4 activation addresses
    let wl = av + 4; // 4 local weight stores
    let al = wl + 4; // 4 local activation stores
    let wfa = al + 4; // a wave's weight fragment base
    let afa = wfa + 1; // its activation fragment base
    let t = afa + 1; // temporaries
    let acc_of = |i: usize, j: usize| acc + 8 * (4 * i + j);
    let wraw_of = |i: usize, s: usize| wraw + 16 * i + 4 * s;
    let act_of = |j: usize, s: usize| act + 16 * j + 4 * s;

    let mut out = Source::new(
        "f16_gemm_f16_t128_gfx1201_v1.s",
        "gfx1201 F16 matrix product at a 128-token tile, its operands staged through local memory: 128 rows by 128 tokens a workgroup, each wave 32 rows by 64 tokens, every column's WMMA chain the unblocked form's.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.comment("the mirror and the tokens it takes (TF-P02-095 S22; zero for none)");
    out.line(&format!(
        "s_load_dwordx2 s[34:35], s[0:1], {MIRROR_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s33, s[0:1], {MIRROR_ROWS_ARGUMENT:#x}"
    ));
    out.comment(
        "the narrowed copy's scale, 2^k's bits (zero for none: the file's own half values)",
    );
    out.line(&format!("s_load_dword s22, s[0:1], {SCALE_ARGUMENT:#x}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.comment("s15 the token block, s16 the row block, s17 its first row");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {BLOCK_ROWS}"));
    out.comment("a row's place: a shift of zero is row-major, anything else a group stride with an offset inside it");
    out.line("s_mul_i32 s18, s10, 512");
    out.line("s_lshl_b32 s18, s18, s25");
    out.line("s_lshl_b32 s26, 512, s25");
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.comment("s20 a 16-token tile's activation bytes; s28 the slices of 64 values");
    out.line(&format!("s_mul_i32 s20, s10, {}", 16 * 512));
    out.line("s_lshl_b32 s28, s10, 2");
    out.comment("the four weight chunks this thread stages: row t/8 + 32i, sixteen bytes (t%8) of the slice");
    out.line(&format!("v_lshrrev_b32 v{t}, 3, v0"));
    out.line(&format!("v_and_b32 v{}, 7, v0", t + 1));
    out.line(&format!("v_lshlrev_b32 v{0}, 4, v{0}", t + 1));
    for i in 0..4 {
        out.line(&format!("v_add_u32 v{}, {}, v{t}", t + 2, 32 * i));
        out.line(&format!(
            "v_mul_u32_u24 v{}, {WEIGHT_PITCH}, v{}",
            wl + i,
            t + 2
        ));
        out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", wl + i, t + 1));
        out.line(&format!("v_add_u32 v{0}, s17, v{0}", t + 2));
        out.line(&format!("v_lshrrev_b32 v{}, s25, v{}", t + 3, t + 2));
        out.line(&format!("v_mul_lo_u32 v{}, s18, v{}", wv + i, t + 3));
        out.line(&format!("v_and_b32 v{0}, s27, v{0}", t + 2));
        out.line(&format!("v_mul_u32_u24 v{0}, 512, v{0}", t + 2));
        out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", wv + i, t + 2));
        out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", wv + i, t + 1));
    }
    out.comment("the four activation chunks: token tile t/128 + 2i of the block, sixteen bytes (t%128) of its run");
    out.line(&format!("v_and_b32 v{t}, 127, v0"));
    out.line(&format!("v_lshlrev_b32 v{t}, 4, v{t}"));
    out.line(&format!("v_lshrrev_b32 v{}, 7, v0", t + 1));
    out.line("s_lshl_b32 s29, s15, 3");
    for i in 0..4 {
        out.line(&format!("v_add_u32 v{}, {}, v{}", t + 2, 2 * i, t + 1));
        out.line(&format!("v_lshlrev_b32 v{}, 11, v{}", al + i, t + 2));
        out.line(&format!("v_add_u32 v{0}, v{t}, v{0}", al + i));
        out.line(&format!("v_add_u32 v{0}, {ACTIVATION_AT}, v{0}", al + i));
        out.line(&format!("v_add_u32 v{0}, s29, v{0}", t + 2));
        out.line(&format!("v_mul_lo_u32 v{}, s20, v{}", av + i, t + 2));
        out.line(&format!("v_add_u32 v{0}, v{t}, v{0}", av + i));
    }
    out.comment("a wave's fragments: rows 32 (w % 4) + lane % 16 at its half's sixteen bytes; tokens 64 (w / 4)");
    out.line(&format!("v_and_b32 v{t}, 3, v2"));
    out.line(&format!("v_lshlrev_b32 v{t}, 5, v{t}"));
    out.line(&format!("v_add_u32 v{t}, v3, v{t}"));
    out.line(&format!("v_mul_u32_u24 v{wfa}, {WEIGHT_PITCH}, v{t}"));
    out.line(&format!("v_lshlrev_b32 v{}, 4, v4", t + 1));
    out.line(&format!("v_add_u32 v{wfa}, v{}, v{wfa}", t + 1));
    out.line(&format!("v_lshrrev_b32 v{t}, 2, v2"));
    out.line(&format!("v_lshlrev_b32 v{afa}, 13, v{t}"));
    out.line(&format!("v_lshlrev_b32 v{}, 4, v1", t + 1));
    out.line(&format!("v_add_u32 v{afa}, v{}, v{afa}", t + 1));
    out.line(&format!("v_add_u32 v{afa}, {ACTIVATION_AT}, v{afa}"));
    for index in 0..64 {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
    }
    out.comment("the first slice's chunks into registers");
    let load_slice = |out: &mut Source| {
        for i in 0..4 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{}, s[40:41]",
                pw + 4 * i,
                pw + 4 * i + 3,
                wv + i
            ));
        }
        for i in 0..4 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{}, s[42:43]",
                pa + 4 * i,
                pa + 4 * i + 3,
                av + i
            ));
        }
    };
    // slice s21's bases: the weights' step (s21 / 4) at s26 a step and 128 bytes a quarter; the activations' 2 KiB a slice
    let bases = |out: &mut Source| {
        out.line("s_lshr_b32 s24, s21, 2");
        out.line("s_mul_i32 s24, s24, s26");
        out.line("s_and_b32 s29, s21, 3");
        out.line("s_lshl_b32 s29, s29, 7");
        out.line("s_add_u32 s24, s24, s29");
        out.line("s_add_u32 s40, s6, s24");
        out.line("s_addc_u32 s41, s7, 0");
        out.line("s_lshl_b32 s24, s21, 11");
        out.line("s_add_u32 s42, s8, s24");
        out.line("s_addc_u32 s43, s9, 0");
    };
    out.line("s_mov_b32 s21, 0");
    bases(&mut out);
    load_slice(&mut out);
    out.label(".Lslice");
    out.comment("every wave has read the slice before: its chunks go into local memory");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    for i in 0..4 {
        out.line(&format!(
            "ds_store_b128 v{}, v[{}:{}]",
            wl + i,
            pw + 4 * i,
            pw + 4 * i + 3
        ));
    }
    for i in 0..4 {
        out.line(&format!(
            "ds_store_b128 v{}, v[{}:{}]",
            al + i,
            pa + 4 * i,
            pa + 4 * i + 3
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment("the next slice's chunks load while this one computes");
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_cmp_lt_u32 s21, s28");
    out.line("s_cbranch_scc0 .Lstaged");
    bases(&mut out);
    load_slice(&mut out);
    out.label(".Lstaged");
    for i in 0..2 {
        for s in 0..4 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{wfa} offset:{}",
                wraw_of(i, s),
                wraw_of(i, s) + 3,
                16 * WEIGHT_PITCH * i + 32 * s
            ));
        }
    }
    for j in 0..4 {
        for s in 0..4 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{afa} offset:{}",
                act_of(j, s),
                act_of(j, s) + 3,
                2048 * j + 512 * s
            ));
        }
    }
    out.line("s_wait_dscnt 0x0");
    for s in 0..4 {
        out.comment("a 16-value step: each row fragment in the tile's order (0, 2), (1, 3), (4, 6), (5, 7), then eight WMMAs");
        for i in 0..2 {
            for pair in 0..2 {
                let (low, high) = (wraw_of(i, s) + 2 * pair, wraw_of(i, s) + 2 * pair + 1);
                out.line(&format!(
                    "v_perm_b32 v{}, v{high}, v{low}, 0x05040100",
                    af + 4 * i + 2 * pair
                ));
                out.line(&format!(
                    "v_perm_b32 v{}, v{high}, v{low}, 0x07060302",
                    af + 4 * i + 2 * pair + 1
                ));
            }
        }
        for i in 0..2 {
            for j in 0..4 {
                let target = acc_of(i, j);
                out.line(&format!(
                    "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{}:{}], v[{}:{}], v[{target}:{}]",
                    target + 7,
                    af + 4 * i,
                    af + 4 * i + 3,
                    act_of(j, s),
                    act_of(j, s) + 3,
                    target + 7
                ));
            }
        }
    }
    out.line("s_cmp_lt_u32 s21, s28");
    out.line("s_cbranch_scc1 .Lslice");
    out.comment("a copy narrowed from BF16 at 2^k gives its 2^-k back; zero none");
    out.line("s_cmp_eq_u32 s22, 0");
    out.line("s_cbranch_scc1 .Lunscaled");
    out.line(&format!("s_sub_u32 s23, {INVERSE:#010x}, s22"));
    for index in 0..64 {
        out.line(&format!("v_mul_f32 v{0}, s23, v{0}", acc + index));
    }
    out.label(".Lunscaled");
    out.comment("the result, token major: tile (i, j)'s rows 32 (w % 4) + 16 i + 8 (lane / 16), token 64 (w / 4) + 16 j + lane % 16");
    out.line(&format!("v_and_b32 v{t}, 3, v2"));
    out.line(&format!("v_lshlrev_b32 v{t}, 5, v{t}"));
    out.line(&format!("v_add_u32 v{t}, s17, v{t}"));
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", t + 1));
    out.line(&format!("v_add_u32 v{t}, v{}, v{t}", t + 1));
    out.line(&format!(
        "s_lshl_b32 s19, s15, {}",
        BLOCK_TOKENS.trailing_zeros()
    ));
    out.line(&format!("v_lshrrev_b32 v{}, 2, v2", t + 1));
    out.line(&format!("v_lshlrev_b32 v{0}, 6, v{0}", t + 1));
    out.line(&format!("v_add_u32 v{0}, s19, v{0}", t + 1));
    out.line(&format!("v_add_u32 v{0}, v3, v{0}", t + 1));
    for i in 0..2 {
        for j in 0..4 {
            let source = acc_of(i, j);
            let (token, address) = (t + 2, t + 3);
            out.line(&format!("v_add_u32 v{token}, {}, v{}", 16 * j, t + 1));
            out.line(&format!("v_mul_lo_u32 v{address}, s11, v{token}"));
            out.line(&format!("v_add_u32 v{address}, v{t}, v{address}"));
            if i > 0 {
                out.line(&format!("v_add_u32 v{address}, {}, v{address}", 16 * i));
            }
            out.line(&format!("v_lshlrev_b32 v{address}, 2, v{address}"));
            out.line(&format!(
                "global_store_dwordx4 v{address}, v[{source}:{}], s[4:5]",
                source + 3
            ));
            out.line(&format!(
                "global_store_dwordx4 v{address}, v[{}:{}], s[4:5] offset:16",
                source + 4,
                source + 7
            ));
            let label = format!(".Lnomirror{i}{j}");
            out.comment("the same rows into the mirror, when there is one, its tokens only");
            out.line("s_cmp_eq_u64 s[34:35], 0");
            out.line(&format!("s_cbranch_scc1 {label}"));
            out.line(&format!("v_cmp_gt_u32 vcc_lo, s33, v{token}"));
            out.line("s_and_saveexec_b32 s36, vcc_lo");
            out.line(&format!(
                "global_store_dwordx4 v{address}, v[{source}:{}], s[34:35]",
                source + 3
            ));
            out.line(&format!(
                "global_store_dwordx4 v{address}, v[{}:{}], s[34:35] offset:16",
                source + 4,
                source + 7
            ));
            out.line("s_mov_b32 exec_lo, s36");
            out.label(&label);
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
