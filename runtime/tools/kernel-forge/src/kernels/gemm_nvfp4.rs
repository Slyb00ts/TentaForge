// =============================================================================
// File: gemm_nvfp4.rs
// Description: The NVFP4 matrix product on half-precision WMMA. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E4M3 group scale is converted by the card's FP8 convert, multiplied by the tensor's scale times 2^14 and applied by one packed multiply.
// Example: kernel-forge gemm-nvfp4 backends/amd/asm/nvfp4_gemm_f16_gfx1201_v1.s
// =============================================================================

//! **This is the `Q6_K` product with the weight path replaced, and nothing else.** NVFP4's sixteen-
//! element block with one scale is exactly `Q6_K`'s sixteen-element group with one scale, so the
//! row tile, the wave shape, the activation tiles, the group holding and the epilogue are
//! `super::gemm_q6`'s; see there for why each is what it is.
//!
//! **The resident step** (`tenta_execution_artifact::transcode`, `pack_nvfp4_row`) is 144 bytes: the
//! sixteen E4M3 group scales, then for each half of a group's sixteen elements one dword per group
//! — a lane that carries half `h` of a contraction step reads the sixteen dwords at `16 + 64h` — and
//! inside a dword byte `b` holds element `b` low and element `b + 4` high.
//!
//! **The weight, in four instructions a packed pair.** An E2M1 code is a sign, two exponent bits and
//! one mantissa bit, and `(sign << 15) | (magnitude << 9)` is a half-precision number equal to the
//! code's value times `2^-14` — exponent field `e`, mantissa bit `m`, and for `e = 0` the half's own
//! subnormal is exactly the code's `m / 2`. Two shifts of the word place the magnitude and the sign
//! of both halves of a register; one mask and one `v_and_or_b32` keep them. No table, no seed and no
//! bias to remove.
//!
//! **The scale.** `v_cvt_pk_f32_fp8` turns two E4M3 bytes into two singles exactly (OCP E4M3; the
//! transcoder refuses every byte GGML reads differently: `0x7f`, and any with the top bit set). Each is multiplied by `S`, the
//! tensor's scale times `2^14`, which the host passes as a kernel argument; the product is rounded to
//! half precision once and multiplies the eight codes a lane holds. The `2^14` keeps a small group
//! scale out of half precision's subnormal range and the code's own `2^-14` takes it back exactly, so
//! the weight the matrix instruction sees is `f16(E2M1 · f16(E4M3 · scale2 · 2^14) · 2^-14)`. The host
//! refuses a model whose group scale reaches four, where `S · E4M3` would leave half precision.

use crate::asm::Source;

pub(super) const KERNEL: &str = "nvfp4_gemm_f16";

/// Row tiles a wave covers. One, as for `Q6_K`.
const ROW_TILES: usize = 1;

/// Waves a workgroup holds: the same shapes as `Q6_K`, for the same reasons.
pub const TILED_WAVES: usize = 8;
pub const FLAT_WAVES: usize = 2;
/// Token tiles the wide product carries, which is the shape that keeps the bare name.
const WIDE_TOKEN_TILES: usize = 4;
/// Bytes one 256-element step of a row occupies: sixteen scales and a hundred and twenty-eight bytes
/// of codes.
pub const NVFP4_STEP_BYTES: usize = 144;
/// Where the group scales end and the codes begin inside a step.
pub(super) const CODES_OFFSET: usize = 16;
/// **How a code dword becomes four packed pairs of half-precision weights**: for each register of
/// the matrix operand, the shift that puts a pair's magnitudes at bits 9..11 of each half and the
/// shift that puts their signs at bit 15 (negative is a right shift). With [`MAGNITUDE_MASK`] and
/// [`SIGN_MASK`] they turn byte `b` of the dword — element `b` low, element `b + 4` high — into the
/// contraction pairs `(0,2) (1,3) (4,6) (5,7)`. `pairs_follow_the_resident_step` below holds the
/// three together against the transcoder's layout.
const PAIRS: [(i32, i32); 4] = [(9, 12), (1, 4), (5, 8), (-3, 0)];
// The sign is only ever moved left (or not at all); the emitter has no right shift for it.
const _: () = {
    let mut index = 0;
    while index < PAIRS.len() {
        assert!(PAIRS[index].1 >= 0, "a sign shift is a left shift");
        index += 1;
    }
};
/// The magnitude field of both halves of a register.
const MAGNITUDE_MASK: u32 = 0x0e00_0e00;
/// The sign bit of both halves of a register.
const SIGN_MASK: u32 = 0x8000_8000;

/// Where the host writes `S = scale2 · 2^14` among the product's arguments.
pub const TENSOR_SCALE_ARGUMENT: usize = 96;

/// `token_tiles` of one is the single-token form a continuation uses.
pub fn write(token_tiles: usize) -> String {
    write_shaped(token_tiles, token_tiles == 1)
}

/// **The prompt product: 32 rows by 256 tokens a workgroup, each group's weights unpacked once by one
/// wave and shared with the other three through the group segment** (TF-P02-139): the MXFP4
/// shared-unpack product (`super::gemm_mxfp4::write_shared`, TF-P02-095 S11) over this encoding's
/// step. The weight a matrix instruction sees is the wide product's,
/// `f16(E2M1 · f16(E4M3 · S) · 2^-14)`, the groups are taken in order and every output keeps its own
/// accumulator, so every value is bit for bit what the sixty-four-token form answers.
pub fn write_shared() -> String {
    super::gemm_mxfp4::write_shared_tiles(4, super::gemm_mxfp4::SharedWeights::Nvfp4)
}

/// One token tile with `flat` false is the tiled sixteen-token shape a small batch wants.
pub fn write_shaped(token_tiles: usize, flat: bool) -> String {
    assert!(
        !flat || token_tiles == 1,
        "the flat form carries one token and was asked for {token_tiles} tiles"
    );
    let token_tiles = token_tiles.max(1);
    #[allow(non_snake_case)]
    let TOKEN_TILES = token_tiles;
    // eight code dwords: the half-block this lane reads, one per group
    let code = 8;
    let af = code + 8;
    // How many of the half-block's eight groups hold their activations at once; see `gemm_q6`.
    let groups_held = if flat {
        2
    } else {
        (64 / (4 * TOKEN_TILES)).clamp(2, 8)
    };
    let b = af + 4;
    let acc = b + 4 * TOKEN_TILES * groups_held;
    let dsc = acc + 8 * ROW_TILES * TOKEN_TILES;
    let wh = dsc + 16;
    let wq = wh + 1;
    let xq = wq + 1;
    let xq2 = xq + TOKEN_TILES;
    let rowb = xq2 + TOKEN_TILES;
    let tbase = rowb + 1;
    let tmp = tbase + 1;
    let group = tmp + 4;
    // eight scratch registers for the four packed pairs, then the group scale in half precision
    let pair = tmp + 4;
    let half_scale = pair + 8;

    let act = |bytes: usize| if flat { bytes / 16 } else { bytes };

    #[allow(non_snake_case)]
    let ROW_GROUPS = if flat { FLAT_WAVES } else { TILED_WAVES };
    let rows_per_group = 16 * ROW_TILES * ROW_GROUPS;
    let tokens_per_group = 16 * TOKEN_TILES;
    let token_shift = (tokens_per_group - 1).ilog2() + 1;

    let suffix = if flat {
        "_t1".to_string()
    } else if TOKEN_TILES == WIDE_TOKEN_TILES {
        String::new()
    } else {
        format!("_t{}", 16 * TOKEN_TILES)
    };
    let file = format!("{KERNEL}{suffix}_gfx1201_v1.s");
    let mut out = Source::new(
        &file,
        "gfx1201 NVFP4 matrix product on half-precision WMMA. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E4M3 group scale is converted by the card's FP8 convert, multiplied by the tensor's scale times 2^14 and applied by one packed multiply, so a single accumulator carries the whole contraction.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dword s24, s[0:1], {TENSOR_SCALE_ARGUMENT:#x}"
    ));
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {rows_per_group}"));
    out.line(&format!("s_lshl_b32 s19, s15, {token_shift}"));
    out.comment("A shift of zero is row-major and anything else is a group stride with an offset");
    out.comment("inside it, exactly as for the other resident products.");
    out.line(&format!("s_mul_i32 s18, s10, {NVFP4_STEP_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {NVFP4_STEP_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.line(&format!("s_mul_i32 s20, s10, {}", 16 * 512));
    out.comment("the magnitude field and the sign bit of both halves of a register");
    out.line(&format!("s_mov_b32 s22, {MAGNITUDE_MASK:#010x}"));
    out.line(&format!("s_mov_b32 s23, {SIGN_MASK:#010x}"));
    out.line(&format!("v_and_b32 v{tmp}, {}, v2", ROW_GROUPS - 1));
    out.line(&format!(
        "v_mul_u32_u24 v{rowb}, {}, v{tmp}",
        16 * ROW_TILES
    ));
    out.line(&format!("v_add_u32 v{rowb}, s17, v{rowb}"));
    out.line(&format!(
        "v_lshrrev_b32 v{tbase}, {}, v2",
        (ROW_GROUPS - 1).ilog2() + 1
    ));
    out.line(&format!(
        "v_mul_u32_u24 v{tbase}, {}, v{tbase}",
        16 * TOKEN_TILES
    ));
    out.line(&format!("v_add_u32 v{tbase}, s19, v{tbase}"));
    out.comment("this lane's half of every group: sixty-four bytes a half, after the scales");
    out.line(&format!("v_lshlrev_b32 v{}, 6, v4", tmp + 1));
    out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v3"));
    out.line(&format!("v_lshrrev_b32 v{group}, s25, v{tmp}"));
    out.line(&format!("v_mul_lo_u32 v{wh}, s18, v{group}"));
    out.line(&format!("v_and_b32 v{group}, s27, v{tmp}"));
    out.line(&format!(
        "v_mul_u32_u24 v{group}, {NVFP4_STEP_BYTES}, v{group}"
    ));
    out.line(&format!("v_add_u32 v{wh}, v{group}, v{wh}"));
    out.line(&format!("v_add_u32 v{wq}, v{}, v{wh}", tmp + 1));
    if flat {
        out.comment(
            "One token, held once: the lane term is which half of the contraction step this",
        );
        out.comment("lane carries, and every column of the tile reads it.");
        out.line(&format!("v_lshlrev_b32 v{xq}, 4, v4"));
        out.line(&format!("v_add_u32 v{xq2}, {}, v{xq}", act(0x1000)));
    } else {
        out.comment(
            "The activation tile is stored lane-major: the sixteen bytes one lane reads for one",
        );
        out.comment(
            "matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte",
        );
        out.comment("tile, so one instruction fetches that whole tile rather than sixteen rows.");
        out.line(&format!("v_lshlrev_b32 v{}, 4, v1", tmp + 2));
        out.line(&format!("v_lshrrev_b32 v{}, 4, v{tbase}", tmp + 3));
        for tile in 0..TOKEN_TILES {
            out.line(&format!("v_add_u32 v{tmp}, {tile}, v{}", tmp + 3));
            out.line(&format!("v_mul_lo_u32 v{}, s20, v{tmp}", xq + tile));
            out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", xq + tile, tmp + 2));
            out.line(&format!(
                "v_add_u32 v{}, 0x1000, v{}",
                xq2 + tile,
                xq + tile
            ));
        }
    }
    for index in 0..8 * ROW_TILES * TOKEN_TILES {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
    }
    out.line("s_mov_b32 s21, 0");
    out.label(".Lsuperblock");
    out.comment("the sixteen E4M3 group scales of this lane's row, exact in single precision,");
    out.comment("then times the tensor's scale and 2^14");
    out.line(&format!(
        "global_load_dwordx4 v[{tmp}:{}], v{wh}, s[6:7]",
        tmp + 3
    ));
    out.line("s_waitcnt vmcnt(0)");
    for pair_index in 0..8 {
        out.line(&format!(
            "v_cvt_pk_f32_fp8 v[{}:{}], v{} op_sel:[{},0]",
            dsc + 2 * pair_index,
            dsc + 2 * pair_index + 1,
            tmp + pair_index / 2,
            pair_index % 2
        ));
    }
    for group in 0..16 {
        out.line(&format!("v_mul_f32 v{0}, s24, v{0}", dsc + group));
    }
    let slot = |group_local: usize, tile: usize| {
        b + 4 * (TOKEN_TILES * (group_local % groups_held) + tile)
    };
    out.comment("two half blocks of eight groups");
    for half in 0..2 {
        for quad in 0..2 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{wq}, s[6:7] offset:{}",
                code + 4 * quad,
                code + 4 * quad + 3,
                CODES_OFFSET + 32 * half + 16 * quad
            ));
        }
        for local in 0..8 {
            let group = 8 * half + local;
            if local % groups_held == 0 {
                out.comment("Every group this bank holds is issued before any of them is waited");
                out.comment("on; the wait that follows covers the codes too.");
                for step in 0..groups_held {
                    for tile in 0..TOKEN_TILES {
                        let target = group + step;
                        let base = if target < 8 { xq } else { xq2 } + tile;
                        out.line(&format!(
                            "global_load_dwordx4 v[{}:{}], v{base}, s[8:9] offset:{}",
                            slot(local + step, tile),
                            slot(local + step, tile) + 3,
                            act((target % 8) * 512)
                        ));
                    }
                }
                out.line("s_waitcnt vmcnt(0)");
            }
            let word = code + local;
            out.comment(
                "Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude",
            );
            out.comment("shifted to bits 9..11 of each half, the sign to bit 15.");
            for (index, (magnitude, sign)) in PAIRS.iter().enumerate() {
                let (placed, signed) = (pair + 2 * index, pair + 2 * index + 1);
                if *magnitude >= 0 {
                    out.line(&format!("v_lshlrev_b32 v{placed}, {magnitude}, v{word}"));
                } else {
                    out.line(&format!("v_lshrrev_b32 v{placed}, {}, v{word}", -magnitude));
                }
                if *sign > 0 {
                    out.line(&format!("v_lshlrev_b32 v{signed}, {sign}, v{word}"));
                    out.line(&format!("v_and_b32 v{signed}, s23, v{signed}"));
                } else {
                    out.line(&format!("v_and_b32 v{signed}, s23, v{word}"));
                }
                out.line(&format!(
                    "v_and_or_b32 v{}, v{placed}, s22, v{signed}",
                    af + index
                ));
            }
            out.line(&format!("v_cvt_f16_f32 v{half_scale}, v{}", dsc + group));
            for index in 0..4 {
                out.line(&format!(
                    "v_pk_mul_f16 v{0}, v{0}, v{half_scale} op_sel_hi:[1,0]",
                    af + index
                ));
            }
            for tile in 0..TOKEN_TILES {
                let target = acc + 8 * tile;
                out.line(&format!(
                    "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{af}:{}], v[{}:{}], v[{target}:{}]",
                    target + 7,
                    af + 3,
                    slot(local, tile),
                    slot(local, tile) + 3,
                    target + 7
                ));
            }
        }
    }
    out.line(&format!("v_add_u32 v{wh}, s26, v{wh}"));
    out.line(&format!("v_add_u32 v{wq}, s26, v{wq}"));
    let activation_step = act(16 * 512);
    for tile in 0..TOKEN_TILES {
        out.line(&format!(
            "v_add_u32 v{0}, {activation_step}, v{0}",
            xq + tile
        ));
        out.line(&format!(
            "v_add_u32 v{0}, {activation_step}, v{0}",
            xq2 + tile
        ));
    }
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_cmp_lt_u32 s21, s10");
    out.line("s_cbranch_scc1 .Lsuperblock");
    out.comment("the result, token major");
    if flat {
        out.comment(
            "Every column of the tile answered the same token, so only the first is written",
        );
        out.comment("and the buffer downstream holds one token rather than sixteen copies of it.");
        out.line("v_cmp_eq_u32 vcc_lo, 0, v3");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    }
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
    for tile in 0..TOKEN_TILES {
        let source = acc + 8 * tile;
        out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
        if tile > 0 {
            out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * tile));
        }
        out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
        out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
        out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
        out.line(&format!(
            "global_store_dwordx4 v{tmp}, v[{source}:{}], s[4:5]",
            source + 3
        ));
        out.line(&format!(
            "global_store_dwordx4 v{tmp}, v[{}:{}], s[4:5] offset:16",
            source + 4,
            source + 7
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::{MAGNITUDE_MASK, PAIRS, SIGN_MASK};

    /// The dword a lane that carries half `half` of group `group` reads from a resident step, when
    /// the file's only nonzero code is `code` at element `8 * half + element` of that group.
    fn resident_dword(group: usize, half: usize, element: usize, code: u8) -> u32 {
        use tenta_core_types::{ContentHash, SchemaId};
        use tenta_execution_artifact::{ResidentMetadataSource, write_resident_tensor};
        let hash = |value: u8| {
            ContentHash::new(
                SchemaId::of_source("tentaforge-model-source").expect("schema"),
                [value; 32],
            )
        };
        // 32 rows of one 256-element step: four 36-byte GGML blocks a row
        let mut source = vec![0_u8; 32 * 144];
        let column = 16 * group + 8 * half + element;
        let block = &mut source[column / 64 * 36..column / 64 * 36 + 36];
        block[..4].copy_from_slice(&[0x38; 4]);
        let (sub, j) = (column % 64 / 16, column % 16);
        let byte = &mut block[4 + 8 * sub + j % 8];
        *byte |= if j < 8 { code } else { code << 4 };
        let record = ResidentMetadataSource {
            name: "test.weight".to_owned(),
            source_artifact_hash: hash(1),
            source_byte_offset: 0,
            source_byte_length: source.len() as u64,
            source_dimensions: vec![256, 32],
            source_encoding: 5,
            source_content_hash: hash(2),
            destination_span: 0,
            destination_offset: 0,
            destination_length: 32 * 144,
            destination_rows: 32,
            destination_columns: 256,
            destination_groups: 1,
            destination_encoding: 5,
            destination_group_shift: 5,
            destination_row_padding: 0,
            destination_block_bytes: 144,
            destination_alignment: 256,
        };
        let mut resident = vec![0_u8; 32 * 144];
        write_resident_tensor(&record, &source, &mut resident).expect("the transcoder");
        // row 0 is the group's first step; the lane of half `h` reads `CODES_OFFSET + 64h + 4g`
        let at = super::CODES_OFFSET + 64 * half + 4 * group;
        u32::from_le_bytes(resident[at..at + 4].try_into().expect("a dword"))
    }

    /// The register the emitted shift/mask sequence builds from one code dword, computed the way
    /// the card computes it.
    fn register(word: u32, (magnitude, sign): (i32, i32)) -> u32 {
        let placed = if magnitude >= 0 {
            word << magnitude
        } else {
            word >> -magnitude
        };
        let signed = if sign > 0 { word << sign } else { word } & SIGN_MASK;
        (placed & MAGNITUDE_MASK) | signed
    }

    /// **Every code of a dword lands where the matrix operand expects it, as its own value times
    /// `2^-14`.** The dword is the one the transcoder writes and the product reads, for a file whose
    /// only nonzero code is the one under test. Register `r` must carry the
    /// contraction pair `(0,2) (1,3) (4,6) (5,7)`[r] — the order the shared activation tile is
    /// written in — and each half must read, as a half-precision number, exactly the E2M1 value.
    /// Walked over every code in every one of the eight places.
    #[test]
    fn pairs_follow_the_resident_step() {
        const ORDER: [(usize, usize); 4] = [(0, 2), (1, 3), (4, 6), (5, 7)];
        const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let half = |bits: u16| -> f32 {
            let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
            let exponent = i32::from((bits >> 10) & 0x1f);
            let mantissa = f32::from(bits & 0x3ff);
            if exponent == 0 {
                sign * mantissa * 2f32.powi(-24)
            } else {
                sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
            }
        };
        for element in 0..8 {
            for code in 0..16_u32 {
                // One GGML block whose element `element` of group 5, second half, is `code` and
                // every other element zero, re-laid by the transcoder the load runs; the dword the
                // lane reads is taken from the resident step at the place the product reads it.
                let word = resident_dword(5, 1, element, code as u8);
                let expected = if code & 8 != 0 { -1.0 } else { 1.0 }
                    * E2M1[(code & 7) as usize]
                    * 2f32.powi(-14);
                let mut found = 0;
                for (index, pair) in PAIRS.iter().enumerate() {
                    let value = register(word, *pair);
                    for (slot, owner) in [ORDER[index].0, ORDER[index].1].into_iter().enumerate() {
                        let got = half((value >> (16 * slot)) as u16);
                        if owner == element {
                            assert_eq!(
                                got.to_bits(),
                                expected.to_bits(),
                                "element {element} code {code}"
                            );
                            found += 1;
                        } else {
                            assert_eq!(got.abs(), 0.0, "element {element} leaked into {owner}");
                        }
                    }
                }
                assert_eq!(found, 1, "element {element} is carried once");
            }
        }
    }
}
