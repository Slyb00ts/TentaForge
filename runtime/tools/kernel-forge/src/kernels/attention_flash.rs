// =============================================================================
// File: attention_flash.rs
// Description: Causal grouped-query attention on half-precision matrix instructions. One wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles; the first product is oriented to produce the transposed score, so its accumulator is already the second product's operand.
// Example: kernel-forge attention-flash backends/amd/asm/attention_flash_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

/// Query tokens and keys in one matrix tile.
const TILE: usize = 16;
const HEAD_DIM: usize = 128;
const DIM_TILES: usize = HEAD_DIM / TILE;
/// Elements one cache position occupies.
///
/// **A model's shape, multiplied into the machine code.** It appears as the immediate of a
/// `v_mul_u32_u24` that turns a position into an address, so a program emitted with this number
/// addresses the cache of a model with this many key-and-value elements per position and no other.
/// `pub(crate)` because `main.rs`'s geometry table pairs it with the host constant that must agree
/// with it — before `TF-P02-047` stage five nothing did, and the pair could have drifted in silence.
pub(crate) const KV_STRIDE: usize = 1024;
/// Elements one token of the query occupies — the model's width.
///
/// The same kind of number as [`KV_STRIDE`] and in the same kind of instruction. See there.
pub(crate) const QUERY_STRIDE: usize = 4096;

/// **The heads one program attends and the strides it addresses them by**, multiplied into its
/// machine code. [`WHOLE`] is the dense engine's model: thirty-two query heads of a hundred and
/// twenty-eight over eight key heads, four query heads a key head.
#[derive(Clone, Copy)]
struct Geometry {
    /// Query heads the workgroup identifier is cut into.
    heads: usize,
    /// Elements one token of the query (and of the answer) occupies: the heads side by side.
    query_stride: usize,
    /// Elements one cache position occupies: the key heads side by side.
    kv_stride: usize,
}

/// The dense engine's whole model, which every program of this file was emitted for until
/// ADR-0049 slice S24-7b.
const WHOLE: Geometry = Geometry {
    heads: 32,
    query_stride: QUERY_STRIDE,
    kv_stride: KV_STRIDE,
};

/// **One card's share of the dense engine's heads on a tensor-parallel group** (ADR-0049 slice
/// S24-7b): `key_heads` key heads of a hundred and twenty-eight and the four query heads that read
/// each, compact, so the card's query row is its query heads and its cache row its key heads. Every
/// head's arithmetic is [`WHOLE`]'s; only the head count and the strides it addresses by change.
/// One to four key heads: Bielik 7B's eight over two to eight cards (`4, 4`; `2, 3, 3`; two each;
/// `1, 2, 1, 2, 2`; one each).
const fn dense_share(key_heads: usize) -> Geometry {
    Geometry {
        heads: 4 * key_heads,
        query_stride: 4 * key_heads * HEAD_DIM,
        kv_stride: key_heads * HEAD_DIM,
    }
}

/// The key heads of every share a dense tensor-parallel card attends (ADR-0049 S24-7b).
pub const SHARE_KEY_HEADS: [usize; 4] = [1, 2, 3, 4];

/// **Which cache the key operand comes out of.**
///
/// The two differ in one place and in one place only: how a key tile becomes the half-precision
/// operand the score product takes. Everything else — the query, the transposed value operand, the
/// causal bound, the softmax, the output — is the same program, which is why it is one generator.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Keys {
    /// Two bytes an element, read straight into the operand.
    Half,
    /// Four bits an element under a half-precision scale a block of thirty-two, widened into the
    /// operand in registers.
    Int4,
    /// One E4M3 code an element under a power-of-two scale a position and key head
    /// (`dense_fp8`, ADR-0050 amendment of 2026-11-27): widened into the operand in registers,
    /// exactly, and the score takes the scale after the product.
    Fp8,
}

/// Bytes one position of the four-bit key cache occupies, and where its scales begin. The row
/// `kv_pack_int4`, `kv_append_batched_int4` and `attention_decode_int4k` all agree on.
const INT4_ROW_BYTES: usize = 576;
const INT4_SCALE_PLANE: usize = 512;
/// Elements one block of the four-bit cache holds under one scale.
const INT4_BLOCK_ELEMENTS: usize = 32;

/// **Which cache the value operand comes out of, and in which arithmetic the second product runs.**
///
/// `v_wmma_f32_16x16x16_fp8_fp8` takes *both* operands at eight bits, so a value tile that enters
/// the matrix unit in its stored format drags the softmax weights down with it. That is a second
/// lossy step and not a second reading of the first — see
/// `evidence/TF-P02-067/what-to-read-fp8-values-with.md`, which prices the alternative at about a
/// hundred and sixty instructions a tile against this one's four.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Values {
    /// Two bytes an element, read straight into the operand by a transposing load.
    Half,
    /// One byte an element, `e4m3`, no block scale.
    Fp8,
}

pub fn write() -> String {
    emit(Keys::Half, Values::Half, WHOLE)
}

pub fn write_int4() -> String {
    emit(Keys::Int4, Values::Half, WHOLE)
}

pub fn write_int4_fp8_values() -> String {
    emit(Keys::Int4, Values::Fp8, WHOLE)
}

/// **The prompt attention over the dense engine's FP8 cache** (ADR-0050 amendment of 2026-11-27):
/// scaled E4M3 keys, plain E4M3 values.
pub fn write_fp8() -> String {
    emit(Keys::Fp8, Values::Fp8, WHOLE)
}

/// The file [`write_fp8`] is written to.
pub const FP8_FILE: &str = "attention_flash_fp8k_fp8v_gfx1201_v1.s";

/// **The same prompt attention over one card's share of the dense engine's heads** (ADR-0049
/// slice S24-7b): `key_heads` key heads, four query heads each, over a half-precision cache whose
/// row is the card's own key heads.
pub fn write_share(key_heads: usize) -> String {
    assert!(
        SHARE_KEY_HEADS.contains(&key_heads),
        "a dense share holds one to four key heads"
    );
    emit(Keys::Half, Values::Half, dense_share(key_heads))
}

/// The file a share's program is written to.
pub fn share_file(key_heads: usize) -> &'static str {
    match key_heads {
        1 => "attention_flash_h4_gfx1201_v1.s",
        2 => "attention_flash_h8_gfx1201_v1.s",
        3 => "attention_flash_h12_gfx1201_v1.s",
        _ => "attention_flash_h16_gfx1201_v1.s",
    }
}

/// **The prompt attention over the FP8 cache of one card's share of the dense engine's heads**
/// (ADR-0050 amendment of 2026-11-27, the group's slice): `key_heads` key heads, four query heads
/// each, over the share's own FP8 cache row.
pub fn write_fp8_share(key_heads: usize) -> String {
    assert!(
        SHARE_KEY_HEADS.contains(&key_heads),
        "a dense share holds one to four key heads"
    );
    emit(Keys::Fp8, Values::Fp8, dense_share(key_heads))
}

/// The file a share's program over the FP8 cache is written to.
pub fn fp8_share_file(key_heads: usize) -> &'static str {
    match key_heads {
        1 => "attention_flash_fp8k_fp8v_h4_gfx1201_v1.s",
        2 => "attention_flash_fp8k_fp8v_h8_gfx1201_v1.s",
        3 => "attention_flash_fp8k_fp8v_h12_gfx1201_v1.s",
        _ => "attention_flash_fp8k_fp8v_h16_gfx1201_v1.s",
    }
}

fn emit(keys: Keys, values: Values, geometry: Geometry) -> String {
    let narrow = keys == Keys::Int4;
    let codes = keys == Keys::Fp8;
    // The key pool is addressed in bytes and a lane's sixty-four elements are contiguous in it.
    let packed = narrow || codes;
    let narrow_values = values == Values::Fp8;
    let whole = geometry.heads == WHOLE.heads;
    assert!(
        whole || !narrow,
        "a share of the dense engine's heads reads a half-precision cache or the FP8 cache"
    );
    assert!(
        !codes || narrow_values,
        "the FP8 key stream is the FP8 cache's, whose values are codes too"
    );
    let Geometry {
        heads,
        query_stride: query_row,
        kv_stride: kv_row,
    } = geometry;
    // Transposing loads a tile: one moves sixteen-bit units, so over a row of codes it moves two
    // dimensions at a time and half of them cover the head.
    let value_loads = if narrow_values {
        DIM_TILES / 2
    } else {
        DIM_TILES
    };
    let qf = 8;
    let ka = qf + 4 * DIM_TILES;
    let va = ka + 4 * DIM_TILES;
    let s = va + 4 * DIM_TILES;
    let o = s + 8;
    let maxv = o + 8 * DIM_TILES;
    let den = maxv + 1;
    let kaddr = den + 1;
    let vaddr = kaddr + 1;
    let qaddr = vaddr + 1;
    let keyidx = qaddr + 1;
    let qidx = keyidx + 1;
    let negbig = qidx + 1;
    let tmp = negbig + 1;
    // Only the narrow variant carries these: where the block scales of this lane's key are read
    // from, the two of them a lane needs, and the three constants the widening runs on.
    let saddr = if codes { tmp + 16 } else { tmp + 14 };
    // The FP8 keys' own: the eight scales a lane's keys stand under, in the registers the
    // half-precision weights are converted through (which eight-bit weights leave free), and the
    // pair a pair of codes widens through.
    let key_scales = tmp + 8;
    let wide = tmp + 17;
    let scale = [tmp + 15, tmp + 16];
    let bias = tmp + 17;
    let minus = tmp + 18;
    let spare = tmp + 19;
    let tile_shift = TILE.ilog2();

    let mut out = if !whole && codes {
        Source::new(
            fp8_share_file(heads / 4),
            &format!(
                "Project-owned gfx1201 causal grouped-query prompt attention over the dense engine's FP8 cache of one card's share of a tensor-parallel group's heads (ADR-0050 amendment of 2026-11-27): {heads} heads of one hundred and twenty-eight elements over {} key heads, a query row of {query_row} and a cache row of {kv_row} elements. The whole model's FP8 program's body emitted at this geometry, so every head answers what it answers.",
                heads / 4
            ),
        )
    } else if !whole {
        Source::new(
            share_file(heads / 4),
            &format!(
                "Project-owned gfx1201 causal grouped-query prompt attention over one card's share of a tensor-parallel group's heads (ADR-0049 S24-7b): {heads} heads of one hundred and twenty-eight elements over {} key heads, four query heads to a key head, a query row of {query_row} and a cache row of {kv_row} elements, on half-precision matrix instructions. The thirty-two-head program's body emitted at this geometry, so every head answers what it answers: one wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles.",
                heads / 4
            ),
        )
    } else if codes {
        Source::new(
            FP8_FILE,
            "Project-owned gfx1201 causal grouped-query prompt attention over the dense engine's FP8 cache (ADR-0050 amendment of 2026-11-27): E4M3 keys under a power-of-two scale a position and key head, widened exactly into the half-precision operand, each score multiplied by its key's scale after the product; plain E4M3 values in v_wmma_f32_16x16x16_fp8_fp8 where they lie, as the four-bit key variant beside it reads them.",
        )
    } else if narrow_values {
        Source::new(
            "attention_flash_int4k_fp8v_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query attention over a four-bit integer key cache and an eight-bit float value cache. The value tile enters v_wmma_f32_16x16x16_fp8_fp8 in the format it is stored in, which takes both operands at eight bits, so the softmax weights are narrowed to e4m3 as well; a transposing load moves two dimensions of a position together and one v_perm_b32 an output register separates them, leaving the dimension axis permuted and the output store to undo it.",
        )
    } else if narrow {
        Source::new(
            "attention_flash_int4k_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query attention over a four-bit integer key cache and a half-precision value cache. The same program as the half-precision variant beside it in everything but one place: a key tile arrives as nibbles under a block scale and is widened into the operand in registers, so the matrix instruction, the query, the value and the softmax are untouched.",
        )
    } else {
        Source::new(
            "attention_flash_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query attention on half-precision matrix instructions. One wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles. The first product is oriented to produce the transposed score, so its accumulator is already the second product's operand and no instruction moves it; the transposed value operand comes from one transposed load per dimension tile.",
        )
    };
    if narrow {
        out.comment(
            "**The widening, and why it is a widening rather than a four-bit matrix product.**",
        );
        out.comment(
            "`v_wmma_i32_16x16x32_iu4` exists on this board and its depth is exactly a block of",
        );
        out.comment(
            "scale, which is cheaper — but it takes both operands at four bits, so the query would",
        );
        out.comment(
            "have to be quantized here and nowhere else, and prefill and decode would then run two",
        );
        out.comment(
            "different arithmetics over one cache. `evidence/TF-P02-067/what-to-compute-prefill-keys-with.md`",
        );
        out.comment("prices both; this is the one where only the key's encoding changes.");
        out.line("//");
        out.comment(
            "A code becomes a half for nothing, because `0x6400 | n` **is** `1024 + n` in half",
        );
        out.comment(
            "precision: the exponent of a thousand and twenty-four gives the last ten bits a step of",
        );
        out.comment(
            "one. So a dword of eight nibbles becomes four dwords of two halves by four masks, and",
        );
        out.comment(
            "`(n ^ 8) - 8` is the signed code, which is one packed subtract of a thousand and",
        );
        out.comment("thirty-two. Then the block's scale, and the operand is what it always was.");
        out.line(&format!(".set ROWBYTES, {INT4_ROW_BYTES}"));
        out.line(&format!(".set SCALEPLANE, {INT4_SCALE_PLANE}"));
        out.line(&format!(
            ".if ROWBYTES != {}",
            KV_STRIDE / 2 + KV_STRIDE / INT4_BLOCK_ELEMENTS * 2
        ));
        out.line(".error \"the packed row and the elements it holds disagree\"");
        out.line(".endif");
    }
    if codes {
        out.comment(
            "**A key block is sixteen positions of codes and then their scales**, so a position",
        );
        out.comment(
            "costs ROWBYTES of its block: a block's bytes are sixteen of them, and a tile is a block.",
        );
        out.comment("SCALEPLANE is where a block's scales begin, a head's sixteen side by side.");
        out.line(&format!(
            ".set ROWBYTES, {}",
            super::dense_fp8::key_block_bytes(kv_row as u32) / super::BLOCK_POSITIONS
        ));
        out.line(&format!(
            ".set SCALEPLANE, {}",
            super::dense_fp8::scale_plane(kv_row as u32)
        ));
    }
    out.line(&format!(".set KVBLOCK, {}", super::BLOCK_POSITIONS));
    out.line(&format!(
        ".set LOGKVBLOCK, {}",
        super::BLOCK_POSITIONS.ilog2()
    ));
    out.line(&format!(
        ".if ({TILE} > KVBLOCK) || (KVBLOCK % {TILE}) != 0"
    ));
    out.line(
        ".error \"a key tile can straddle two cache blocks, and one table entry answers the tile\"",
    );
    out.line(".endif");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s14, s[0:1], 0x30");
    out.line("s_load_dword s18, s[0:1], 0x34");
    out.line("s_load_dwordx2 s[30:31], s[0:1], 0x38");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_and_b32 v2, 15, v1");
    out.line("v_lshrrev_b32 v3, 4, v1");
    out.line("s_mov_b32 s19, ttmp9");
    if heads.is_power_of_two() {
        out.line(&format!("s_and_b32 s20, s19, {}", heads - 1));
        out.line(&format!("s_lshr_b32 s21, s19, {}", heads.trailing_zeros()));
    } else {
        out.comment(
            "the head count is not a power of two, so the tile of queries and the head come",
        );
        out.comment("out of a division rather than a shift and a mask");
        out.divide("s19", &format!("{heads}"), 5, 6, 4);
        out.line("v_readfirstlane_b32 s21, v5");
        out.line("v_readfirstlane_b32 s20, v6");
    }
    out.line(&format!("s_lshl_b32 s21, s21, {tile_shift}"));
    if packed {
        // The key head is wanted twice more below, in units the half-precision variant has no use
        // for, so it is kept rather than folded straight into the element base.
        out.line("s_lshr_b32 s39, s20, 2");
        out.line(&format!("s_mul_i32 s22, s39, {HEAD_DIM}"));
    } else {
        out.line("s_lshr_b32 s22, s20, 2");
        out.line(&format!("s_mul_i32 s22, s22, {HEAD_DIM}"));
        out.line("s_add_u32 s22, s18, s22");
    }
    out.comment(
        "**Where the first tile of the cache physically is.** A tile is sixteen consecutive",
    );
    out.comment("positions and so is a block (`KVBLOCK`), so a tile never straddles two of");
    out.comment("them and one entry of the block table answers the whole tile. `TF-P02-054`.");
    out.line("s_load_dword s33, s[30:31], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    if packed {
        out.comment(
            "**Two pools, two units.** The value row is still counted in elements; the key row is",
        );
        out.comment(
            "counted in bytes, because four bits an element is not a shift of an element index. So",
        );
        out.comment(
            "`s33` carries the row this tile begins at and both bases are derived from it — and the",
        );
        out.comment(
            "layer is named by the pointer alone, because one first element could not serve both.",
        );
        out.line("s_lshl_b32 s33, s33, LOGKVBLOCK");
        // the value pool's unit a row: the whole model's 1,024, or a share's own row of codes
        out.scalar_times("s34", "s33", if codes { kv_row } else { KV_STRIDE });
        out.line("s_add_u32 s22, s34, s22");
        out.line("s_mul_i32 s34, s33, ROWBYTES");
        // a head's bytes of a key row, and its scales' of the plane: nibbles and halves, or
        // codes and single-precision words
        let (head_bytes, head_scales) = if codes { (7, 6) } else { (6, 3) };
        out.line(&format!("s_lshl_b32 s37, s39, {head_bytes}"));
        out.line("s_add_u32 s37, s34, s37");
        out.line(&format!("s_lshl_b32 s38, s39, {head_scales}"));
        out.line("s_add_u32 s38, s38, SCALEPLANE");
        out.line("s_add_u32 s38, s34, s38");
    } else if whole {
        out.line("s_lshl_b32 s33, s33, LOGKVBLOCK+10");
        out.line("s_add_u32 s22, s33, s22");
    } else {
        out.scalar_times("s33", "s33", super::BLOCK_POSITIONS as usize * kv_row);
        out.line("s_add_u32 s22, s33, s22");
    }
    out.line(&format!("s_mul_i32 s23, s20, {HEAD_DIM}"));
    out.comment("this lane's query, absolute, and the first key its row of the score tile holds");
    out.line(&format!("v_lshlrev_b32 v{keyidx}, 3, v3"));
    out.line(&format!("v_add_u32 v{qidx}, s21, v2"));
    out.line(&format!("v_add_u32 v{qidx}, s14, v{qidx}"));
    out.line(&format!("v_mov_b32 v{negbig}, 0xf149f2ca"));
    out.comment("the identity lane pattern, so the exchange swaps the two halves of the wave");
    out.comment("rather than broadcasting one lane of them");
    out.line("s_mov_b32 s28, 0x76543210");
    out.line("s_mov_b32 s29, 0xfedcba98");
    out.comment("query operand: loaded as single precision, converted once");
    out.line(&format!("v_add_u32 v{tmp}, s21, v2"));
    out.line(&format!("v_mul_u32_u24 v{qaddr}, {query_row}, v{tmp}"));
    out.line(&format!("v_add_u32 v{qaddr}, s23, v{qaddr}"));
    out.line(&format!(
        "v_lshlrev_b32 v{tmp}, {}, v3",
        if packed { 6 } else { 3 }
    ));
    out.line(&format!("v_add_u32 v{qaddr}, v{tmp}, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{qaddr}, 2, v{qaddr}"));
    // **The depth may be permuted, as long as both operands are permuted alike.** The product sums
    // over the depth, so which slot of an operand carries which element is free — and the narrow
    // variant spends that freedom on making a lane's sixty-four elements *contiguous* in the cache,
    // which turns eight strided loads into two. The query is laid out to match, here, once.
    // The FP8 keys keep that layout and pair a register's halves as the half-precision variant
    // does: a pair of codes is two adjacent bytes, where a pair of nibbles is four elements apart.
    let query_stride = if packed { 32 } else { 64 };
    for pair in 0..DIM_TILES / 2 {
        for half in 0..2 {
            let dimension = 2 * pair + half;
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{qaddr}, s[6:7] offset:{}",
                tmp + 8 * half,
                tmp + 8 * half + 3,
                query_stride * dimension
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{qaddr}, s[6:7] offset:{}",
                tmp + 8 * half + 4,
                tmp + 8 * half + 7,
                query_stride * dimension + 16
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for half in 0..2 {
            let dimension = 2 * pair + half;
            for index in 0..8 {
                out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", tmp + 8 * half + index));
            }
            for index in 0..4 {
                let (low, high) = if narrow {
                    (index, index + 4)
                } else {
                    (2 * index, 2 * index + 1)
                };
                out.line(&format!(
                    "v_pack_b32_f16 v{}, v{}, v{}",
                    qf + 4 * dimension + index,
                    tmp + 8 * half + low,
                    tmp + 8 * half + high
                ));
            }
        }
    }
    out.comment(
        "key operand address: key is the lane modulo sixteen, eight dimensions of one position",
    );
    if narrow {
        out.line(&format!("v_mul_u32_u24 v{kaddr}, ROWBYTES, v2"));
        out.line(&format!("v_add_u32 v{kaddr}, s37, v{kaddr}"));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 5, v3"));
        out.line(&format!("v_add_u32 v{kaddr}, v{tmp}, v{kaddr}"));
        out.comment("and the two block scales this lane's sixty-four elements stand under, which");
        out.comment("are adjacent halves of one dword because a row's scales are one plane");
        out.line(&format!("v_mul_u32_u24 v{saddr}, ROWBYTES, v2"));
        out.line(&format!("v_add_u32 v{saddr}, s38, v{saddr}"));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v3"));
        out.line(&format!("v_add_u32 v{saddr}, v{tmp}, v{saddr}"));
        out.line(&format!("v_mov_b32 v{bias}, 0x64006400"));
        out.line(&format!("v_mov_b32 v{minus}, 0xe408e408"));
    } else if codes {
        out.comment(
            "a lane's sixty-four codes of its key: block + key * row + head * 128 + 64 * half",
        );
        out.vector_times(&format!("v{kaddr}"), "v2", kv_row);
        out.line(&format!("v_add_u32 v{kaddr}, s37, v{kaddr}"));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 6, v3"));
        out.line(&format!("v_add_u32 v{kaddr}, v{tmp}, v{kaddr}"));
        out.comment("and the scales of the eight keys its rows of the score tile hold");
        out.line(&format!("v_lshlrev_b32 v{saddr}, 5, v3"));
        out.line(&format!("v_add_u32 v{saddr}, s38, v{saddr}"));
    } else {
        out.line(&format!("v_mul_u32_u24 v{kaddr}, {kv_row}, v2"));
        out.line(&format!("v_add_u32 v{kaddr}, s22, v{kaddr}"));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v3"));
        out.line(&format!("v_add_u32 v{kaddr}, v{tmp}, v{kaddr}"));
        out.line(&format!("v_lshlrev_b32 v{kaddr}, 1, v{kaddr}"));
    }
    out.comment("transposed value operand: donor lane D covers position 8*(D/16) + D mod 8");
    if narrow_values {
        out.comment(
            "and the sixteen bytes from 16*((D/8) mod 2) — the same sixteen bytes the wide variant",
        );
        out.comment(
            "takes as eight halves, which here are thirty-two dimensions rather than eight, and a",
        );
        out.comment("row of codes needs no doubling because an element is already a byte.");
    } else {
        out.comment("and dimension 8*((D/8) mod 2)");
    }
    out.line(&format!("v_lshrrev_b32 v{tmp}, 4, v1"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v{tmp}"));
    out.line(&format!("v_and_b32 v{}, 7, v1", tmp + 1));
    out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
    out.line(&format!("v_mul_u32_u24 v{vaddr}, {kv_row}, v{tmp}"));
    out.line(&format!("v_add_u32 v{vaddr}, s22, v{vaddr}"));
    out.line(&format!("v_lshrrev_b32 v{tmp}, 3, v1"));
    out.line(&format!("v_and_b32 v{tmp}, 1, v{tmp}"));
    out.line(&format!(
        "v_lshlrev_b32 v{tmp}, {}, v{tmp}",
        if narrow_values { 4 } else { 3 }
    ));
    out.line(&format!("v_add_u32 v{vaddr}, v{tmp}, v{vaddr}"));
    if !narrow_values {
        out.line(&format!("v_lshlrev_b32 v{vaddr}, 1, v{vaddr}"));
    }
    if narrow_values {
        out.comment(
            "**Eight binades of headroom for the weights.** A weight is `exp(s - max)` and lies in",
        );
        out.comment(
            "`(0, 1]`, while `e4m3` reaches from four hundred and forty-eight down to two to the",
        );
        out.comment(
            "minus ninth — so weights against the top of that range would flush to zero five",
        );
        out.comment(
            "binades earlier than they need to. Subtracting eight natural logarithms of two from",
        );
        out.comment(
            "the row maximum multiplies every weight by two hundred and fifty-six, which still fits",
        );
        out.comment(
            "and reaches five binades further down. The denominator is summed from the same shifted",
        );
        out.comment(
            "weights and the accumulator's rescale is unshifted, so the quotient needs no undoing.",
        );
        out.line(&format!("v_mov_b32 v{}, 0x40b17218", tmp + 7));
    }
    out.line(&format!("v_mov_b32 v{maxv}, v{negbig}"));
    out.line(&format!("v_mov_b32 v{den}, 0"));
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mov_b32 v{}, 0", o + index));
    }
    out.comment("key tiles this wave must walk: every position up to the last query of its tile");
    out.line("s_add_u32 s24, s14, s21");
    out.line(&format!("s_lshr_b32 s25, s24, {tile_shift}"));
    out.line("s_add_u32 s25, s25, 1");
    out.line("s_mov_b32 s26, 0");
    out.line("s_mov_b32 s27, 0");
    out.label(".Lkeytile");
    if narrow {
        out.comment("a lane's whole share of the tile, in two loads and a quarter of the bytes");
        out.line(&format!(
            "global_load_dwordx4 v[{ka}:{}], v{kaddr}, s[8:9]",
            ka + 3
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{kaddr}, s[8:9] offset:16",
            ka + 4,
            ka + 7
        ));
        out.line(&format!("global_load_dword v{spare}, v{saddr}, s[8:9]"));
    } else if codes {
        out.comment("a lane's whole share of the tile in four loads, and its eight scales in two");
        for load in 0..4 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{kaddr}, s[8:9] offset:{}",
                ka + 4 * load,
                ka + 4 * load + 3,
                16 * load
            ));
        }
        for load in 0..2 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{saddr}, s[8:9] offset:{}",
                key_scales + 4 * load,
                key_scales + 4 * load + 3,
                16 * load
            ));
        }
    } else {
        for dimension in 0..DIM_TILES {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{kaddr}, s[8:9] offset:{}",
                ka + 4 * dimension,
                ka + 4 * dimension + 3,
                32 * dimension
            ));
        }
    }
    for load in 0..value_loads {
        out.line(&format!(
            "global_load_tr_b128 v[{}:{}], v{vaddr}, s[10:11] offset:{}",
            va + 4 * load,
            va + 4 * load + 3,
            32 * load
        ));
    }
    out.line(&format!("s_waitcnt vmcnt({value_loads})"));
    if narrow {
        out.comment(
            "**The widening, in place.** The eight dwords of nibbles sit at the bottom of the",
        );
        out.comment(
            "operand bank and are consumed from the top down, so the four halves a dword becomes",
        );
        out.comment(
            "never overwrite a dword that has not been read yet — and the last one reads its own",
        );
        out.comment("register before the last write lands on it.");
        out.line(&format!(
            "v_perm_b32 v{}, v{spare}, v{spare}, 0x01000100",
            scale[0]
        ));
        out.line(&format!(
            "v_perm_b32 v{}, v{spare}, v{spare}, 0x03020302",
            scale[1]
        ));
        for dimension in (0..DIM_TILES).rev() {
            let raw = ka + dimension;
            out.line(&format!("v_xor_b32 v{raw}, 0x88888888, v{raw}"));
            for index in (0..4).rev() {
                let slot = ka + 4 * dimension + index;
                if index == 0 {
                    out.line(&format!(
                        "v_and_or_b32 v{slot}, v{raw}, 0x000f000f, v{bias}"
                    ));
                } else {
                    out.line(&format!("v_lshrrev_b32 v{slot}, {}, v{raw}", 4 * index));
                    out.line(&format!(
                        "v_and_or_b32 v{slot}, v{slot}, 0x000f000f, v{bias}"
                    ));
                }
            }
            let block = scale[dimension / (DIM_TILES / 2)];
            for index in 0..4 {
                let slot = ka + 4 * dimension + index;
                out.line(&format!("v_pk_add_f16 v{slot}, v{slot}, v{minus}"));
                out.line(&format!("v_pk_mul_f16 v{slot}, v{slot}, v{block}"));
            }
        }
    }
    if codes {
        out.comment(
            "**The widening, in place.** Sixteen dwords of codes sit at the bottom of the operand",
        );
        out.comment(
            "bank; a dimension tile's four registers come from two of them, a pair of codes a",
        );
        out.comment(
            "register, taken from the top down so no dword is overwritten before it is read. Every",
        );
        out.comment("E4M3 value is a half-precision value, so nothing is rounded.");
        for dimension in (0..DIM_TILES).rev() {
            for index in (0..4).rev() {
                out.line(&format!(
                    "v_cvt_pk_f32_fp8 v[{wide}:{}], v{} op_sel:[{},0]",
                    wide + 1,
                    ka + 2 * dimension + index / 2,
                    index % 2
                ));
                out.line(&format!(
                    "v_cvt_pk_rtz_f16_f32 v{}, v{wide}, v{}",
                    ka + 4 * dimension + index,
                    wide + 1
                ));
            }
        }
    }
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", s + index));
    }
    for dimension in 0..DIM_TILES {
        out.line(&format!(
            "v_wmma_f32_16x16x16_f16 v[{s}:{}], v[{}:{}], v[{}:{}], v[{s}:{}]",
            s + 7,
            ka + 4 * dimension,
            ka + 4 * dimension + 3,
            qf + 4 * dimension,
            qf + 4 * dimension + 3,
            s + 7
        ));
    }
    for index in 0..8 {
        out.line(&format!("v_mul_f32 v{0}, 0x3db504f3, v{0}", s + index));
    }
    if codes {
        out.comment("each score times its key's scale, a power of two: the product is exact");
        for index in 0..8 {
            out.line(&format!(
                "v_mul_f32 v{0}, v{0}, v{1}",
                s + index,
                key_scales + index
            ));
        }
    }
    out.comment(
        "causal bound without a branch: a key past this lane's query is pushed out of range",
    );
    out.line(&format!("v_add_u32 v{tmp}, s26, v{keyidx}"));
    for index in 0..8 {
        out.line(&format!("v_add_u32 v{}, {index}, v{tmp}", tmp + 1));
        out.line(&format!("v_cmp_le_u32_e32 vcc_lo, v{}, v{qidx}", tmp + 1));
        out.line(&format!(
            "v_cndmask_b32_e32 v{0}, v{negbig}, v{0}, vcc_lo",
            s + index
        ));
    }
    out.comment("row maximum: eight registers of this lane, then the other half of the wave");
    out.line(&format!("v_max3_f32 v{tmp}, v{s}, v{}, v{}", s + 1, s + 2));
    out.line(&format!(
        "v_max3_f32 v{tmp}, v{tmp}, v{}, v{}",
        s + 3,
        s + 4
    ));
    out.line(&format!(
        "v_max3_f32 v{tmp}, v{tmp}, v{}, v{}",
        s + 5,
        s + 6
    ));
    out.line(&format!("v_max_f32 v{tmp}, v{tmp}, v{}", s + 7));
    out.line(&format!("v_permlanex16_b32 v{}, v{tmp}, s28, s29", tmp + 1));
    out.line(&format!("v_max_f32 v{tmp}, v{tmp}, v{}", tmp + 1));
    out.line(&format!("v_max_f32 v{}, v{maxv}, v{tmp}", tmp + 2));
    out.line(&format!("v_sub_f32 v{}, v{maxv}, v{}", tmp + 3, tmp + 2));
    out.line(&format!("v_mul_f32 v{0}, 0x3fb8aa3b, v{0}", tmp + 3));
    out.line(&format!("v_exp_f32 v{0}, v{0}", tmp + 3));
    out.line(&format!("v_mov_b32 v{maxv}, v{}", tmp + 2));
    out.comment("every exponential in one run: it pairs with vector arithmetic but not with a");
    out.comment("matrix instruction");
    let subtracted = if narrow_values {
        out.line(&format!(
            "v_sub_f32 v{}, v{}, v{}",
            tmp + 6,
            tmp + 2,
            tmp + 7
        ));
        tmp + 6
    } else {
        tmp + 2
    };
    for index in 0..8 {
        out.line(&format!(
            "v_sub_f32 v{0}, v{0}, v{1}",
            s + index,
            subtracted
        ));
    }
    for index in 0..8 {
        out.line(&format!("v_mul_f32 v{0}, 0x3fb8aa3b, v{0}", s + index));
    }
    for index in 0..8 {
        out.line(&format!("v_exp_f32 v{0}, v{0}", s + index));
    }
    out.line(&format!("v_add_f32 v{}, v{s}, v{}", tmp + 4, s + 1));
    for index in 2..8 {
        out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", tmp + 4, s + index));
    }
    out.line(&format!(
        "v_permlanex16_b32 v{}, v{}, s28, s29",
        tmp + 5,
        tmp + 4
    ));
    out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", tmp + 4, tmp + 5));
    out.line(&format!("v_mul_f32 v{den}, v{den}, v{}", tmp + 3));
    out.line(&format!("v_add_f32 v{den}, v{den}, v{}", tmp + 4));
    out.comment("the weights become the second product's operand where they already sit");
    if narrow_values {
        out.comment(
            "**Eight bits on both sides, because the instruction takes no other pairing.** A weight",
        );
        out.comment(
            "is `exp(s - max)` and lies in `(0, 1]`, where `e4m3` gives it three bits of mantissa;",
        );
        out.comment(
            "the denominator is summed from the single-precision weights above, so it stays exact",
        );
        out.comment("while the numerator is the one that narrows.");
        for pair in 0..2 {
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{}, v{}, v{}",
                s + pair,
                s + 4 * pair,
                s + 4 * pair + 1
            ));
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{}, v{}, v{} op_sel:[0,0,1]",
                s + pair,
                s + 4 * pair + 2,
                s + 4 * pair + 3
            ));
        }
    } else {
        for index in 0..8 {
            out.line(&format!(
                "v_cvt_f16_f32 v{}, v{}",
                tmp + 6 + index,
                s + index
            ));
        }
        for index in 0..4 {
            out.line(&format!(
                "v_pack_b32_f16 v{}, v{}, v{}",
                s + index,
                tmp + 6 + 2 * index,
                tmp + 6 + 2 * index + 1
            ));
        }
    }
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", o + index, tmp + 3));
    }
    out.line("s_waitcnt vmcnt(0)");
    if narrow_values {
        out.comment("**One unit is two dimensions of one position**, read off the hardware in");
        out.comment(
            "`evidence/TF-P02-067/uklad-operandow-fp8.md`, so the even bytes of a load are one",
        );
        out.comment(
            "operand and the odd bytes another — one `v_perm_b32` an output register, and the",
        );
        out.comment("dimension axis comes out interleaved for the store to undo.");
        for load in 0..value_loads {
            let raw = va + 4 * load;
            let split = va + 4 * value_loads + 4 * load;
            for (parity, mask) in [(0usize, "0x06040200"), (1, "0x07050301")] {
                for half in 0..2 {
                    out.line(&format!(
                        "v_perm_b32 v{}, v{}, v{}, {mask}",
                        split + 2 * parity + half,
                        raw + 2 * half + 1,
                        raw + 2 * half
                    ));
                }
            }
        }
        for load in 0..value_loads {
            for parity in 0..2 {
                let split = va + 4 * value_loads + 4 * load + 2 * parity;
                let acc = o + 8 * (2 * load + parity);
                out.line(&format!(
                    "v_wmma_f32_16x16x16_fp8_fp8 v[{acc}:{}], v[{split}:{}], v[{s}:{}], v[{acc}:{}]",
                    acc + 7,
                    split + 1,
                    s + 1,
                    acc + 7
                ));
            }
        }
    } else {
        for dimension in 0..DIM_TILES {
            out.line(&format!(
                "v_wmma_f32_16x16x16_f16 v[{0}:{1}], v[{2}:{3}], v[{s}:{4}], v[{0}:{1}]",
                o + 8 * dimension,
                o + 8 * dimension + 7,
                va + 4 * dimension,
                va + 4 * dimension + 3,
                s + 3
            ));
        }
    }
    out.line(&format!("s_add_u32 s26, s26, {TILE}"));
    out.comment("**The next tile is wherever the block table put it, and the address moves by the");
    out.comment(
        "difference.** A fixed stride stood here, which is the same number for as long as the",
    );
    out.comment(
        "table is the identity and a different one the moment two regions share a block. Doing",
    );
    out.comment(
        "it as a delta keeps the lane's own part of the address in the register it is already in,",
    );
    out.comment(
        "so the indirection costs eight scalar instructions a tile and not a vector register —",
    );
    out.comment("this kernel has none free, and one more would cost it a granule of occupancy.");
    out.line("s_lshr_b32 s34, s26, LOGKVBLOCK");
    out.line("s_lshl_b32 s34, s34, 2");
    out.line("s_load_dword s35, s[30:31], s34");
    out.line("s_and_b32 s36, s26, KVBLOCK-1");
    if packed {
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("s_lshl_b32 s35, s35, LOGKVBLOCK");
        out.line("s_add_u32 s35, s35, s36");
        out.comment("one difference in rows, spent in two units");
        out.line("s_sub_u32 s36, s35, s33");
        out.line("s_mov_b32 s33, s35");
        if codes {
            out.scalar_times("s34", "s36", kv_row);
        } else {
            out.line(&format!(
                "s_lshl_b32 s34, s36, {}",
                if narrow_values { 10 } else { 11 }
            ));
        }
        out.line(&format!("v_add_u32 v{vaddr}, s34, v{vaddr}"));
        out.line("s_mul_i32 s36, s36, ROWBYTES");
        out.line(&format!("v_add_u32 v{kaddr}, s36, v{kaddr}"));
        out.line(&format!("v_add_u32 v{saddr}, s36, v{saddr}"));
    } else if whole {
        out.line("s_lshl_b32 s36, s36, 10");
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("s_lshl_b32 s35, s35, LOGKVBLOCK+10");
        out.line("s_add_u32 s35, s35, s36");
        out.line("s_sub_u32 s36, s35, s33");
        out.line("s_mov_b32 s33, s35");
        out.line("s_lshl_b32 s36, s36, 1");
        out.line(&format!("v_add_u32 v{kaddr}, s36, v{kaddr}"));
        out.line(&format!("v_add_u32 v{vaddr}, s36, v{vaddr}"));
    } else {
        // the same walk at the share's cache row: a block of sixteen of its positions
        out.scalar_times("s36", "s36", kv_row);
        out.line("s_waitcnt lgkmcnt(0)");
        out.scalar_times("s35", "s35", super::BLOCK_POSITIONS as usize * kv_row);
        out.line("s_add_u32 s35, s35, s36");
        out.line("s_sub_u32 s36, s35, s33");
        out.line("s_mov_b32 s33, s35");
        out.line("s_lshl_b32 s36, s36, 1");
        out.line(&format!("v_add_u32 v{kaddr}, s36, v{kaddr}"));
        out.line(&format!("v_add_u32 v{vaddr}, s36, v{vaddr}"));
    }
    out.line("s_add_u32 s27, s27, 1");
    out.line("s_cmp_lt_u32 s27, s25");
    out.line("s_cbranch_scc1 .Lkeytile");
    out.comment("the output transposed back by the address rather than by a shuffle");
    out.line(&format!("v_rcp_f32 v{tmp}, v{den}"));
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{tmp}", o + index));
    }
    out.line(&format!("v_add_u32 v{tmp}, s21, v2"));
    out.line(&format!("v_mul_u32_u24 v{qaddr}, {query_row}, v{tmp}"));
    out.line(&format!("v_add_u32 v{qaddr}, s23, v{qaddr}"));
    out.line(&format!(
        "v_lshlrev_b32 v{tmp}, {}, v3",
        if narrow_values { 4 } else { 3 }
    ));
    out.line(&format!("v_add_u32 v{qaddr}, v{tmp}, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{qaddr}, 2, v{qaddr}"));
    if narrow_values {
        out.comment(
            "**The interleaving of the dimension axis is undone here and costs nothing.** A tile's",
        );
        out.comment(
            "accumulator holds every second dimension, so a register is stored by itself rather",
        );
        out.comment(
            "than four at a time — forty-eight instructions more, once for the whole wave, against",
        );
        out.comment("a loop that runs once every sixteen positions of the history.");
        for load in 0..value_loads {
            for parity in 0..2 {
                for register in 0..8 {
                    out.line(&format!(
                        "global_store_dword v{qaddr}, v{}, s[4:5] offset:{}",
                        o + 8 * (2 * load + parity) + register,
                        128 * load + 8 * register + 4 * parity
                    ));
                }
            }
        }
    } else {
        for dimension in 0..DIM_TILES {
            out.line(&format!(
                "global_store_dwordx4 v{qaddr}, v[{}:{}], s[4:5] offset:{}",
                o + 8 * dimension,
                o + 8 * dimension + 3,
                64 * dimension
            ));
            out.line(&format!(
                "global_store_dwordx4 v{qaddr}, v[{}:{}], s[4:5] offset:{}",
                o + 8 * dimension + 4,
                o + 8 * dimension + 7,
                64 * dimension + 16
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
