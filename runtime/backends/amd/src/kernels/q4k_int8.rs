//! **Muse Glimmer's `Q4_K` product over per-token INT8 activations** (the owner's word of 2026-12-19, ADR-0050
//! amendment of 2026-12-19; the release's trained recipe, `qat_quantization_spec.json`'s INT4w / INT8a): a token's
//! binary32 activations quantized to symmetric eight-bit codes under one half-precision scale, each superblock's
//! code sum beside them ([`q4k_int8_quantize`]), and a plane of one-run `Q4_K` superblocks multiplied by them on the
//! integer matrix instruction ([`q4k_int8_product`]). The definition is `tenta_quant::token_int8`'s, every backend's and
//! the oracle's, bit for bit: a superblock's interior is one exact integer and a row's superblocks one chain in order,
//! so a row's value never depends on the tile, the token count or the other tokens of a pass.
//!
//! Only a plane whose every superblock is one run (`tenta_quant::token_int8::q4_k_one_run`, the release's QAT grid) is
//! admitted; any other `Q4_K` plane keeps the exact products.

use super::program::{Dispatch, Program};
use super::resident::{Kind, Plane};

/// Rows one workgroup of the product answers (kernel-forge's `q4k_int8::GROUP_ROWS`).
pub(crate) const Q4K_INT8_ROWS: usize = 128;
/// Values a superblock holds.
const SUPERBLOCK: usize = tenta_quant::K_QUANT_ELEMENTS;
/// Tokens of the narrowest tile, the grain of a pass.
pub(crate) const Q4K_INT8_TOKENS: usize = 16;
/// Where the product reads its pass's token tiles, a count (kernel-forge's `q4k_int8::TOKEN_TILES_ARGUMENT`).
const TOKEN_TILES_ARGUMENT: usize = 0x20;
/// Where it reads the superblock code sums (kernel-forge's `q4k_int8::SUMS_ARGUMENT`).
const SUMS_ARGUMENT: usize = 0x48;

/// **The product's tiles**, the widest first: `(tokens, program)`. Sixteen tokens run the direct product, a wave's
/// sixteen rows loaded straight into its fragments (a decode step's).
const TILES: [(usize, Program); 4] = [
    (128, Program::Q4kInt8T128),
    (64, Program::Q4kInt8T64),
    (32, Program::Q4kInt8T32),
    (16, Program::Q4kInt8D16),
];
/// Rows one workgroup of the direct product answers (kernel-forge's `q4k_int8::DIRECT_ROWS · DIRECT_WAVES`).
pub(crate) const DIRECT_ROWS: usize = 32;

/// **The tile a pass of `tokens` tokens runs**: the widest whose tokens divide the pass. `None` where `tokens` is not a
/// nonzero multiple of [`Q4K_INT8_TOKENS`]. Every tile answers a row the same bits, so the choice moves none.
pub(crate) fn q4k_int8_tile(tokens: usize) -> Option<(usize, Program)> {
    if tokens == 0 || !tokens.is_multiple_of(Q4K_INT8_TOKENS) {
        return None;
    }
    TILES
        .into_iter()
        .find(|(width, _)| tokens.is_multiple_of(*width))
}

/// **The buffers of a pass's eight-bit activations**, by address: the codes (a byte a value, the eight-bit tile's
/// fragment order), the token scales (`f32`) and the superblock code sums (`f32 [16-token group][superblock][16]`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Int8Activations {
    pub(crate) codes: u64,
    pub(crate) scales: u64,
    pub(crate) sums: u64,
}

/// **The bytes of a pass's eight-bit activations** over `tokens` tokens of `columns` values: `[codes, scales, sums]`.
pub(crate) const fn q4k_int8_activation_bytes(columns: usize, tokens: usize) -> [usize; 3] {
    [
        tokens * columns,
        tokens * 4,
        tokens * (columns / SUPERBLOCK) * 4,
    ]
}

/// The widest row the quantizer takes (kernel-forge's `q4k_int8::QUANTIZE_WIDEST`).
pub(crate) const Q4K_INT8_QUANTIZE_WIDEST: usize = 20_480;

/// **The quantization of `tokens` binary32 rows at `rows`** (`columns` values a row, whole superblocks, at most
/// [`Q4K_INT8_QUANTIZE_WIDEST`]; `stride` values between two rows, zero `columns`): each token's scale, codes and
/// superblock sums, one workgroup a token (`tenta_quant::token_int8::quantize_token_int8`'s bits). `None` where the
/// row is not whole superblocks or past the widest.
pub(crate) fn q4k_int8_quantize(
    rows: u64,
    activations: Int8Activations,
    (columns, stride): (usize, usize),
    tokens: usize,
) -> Option<Dispatch> {
    if columns == 0
        || !columns.is_multiple_of(SUPERBLOCK)
        || columns > Q4K_INT8_QUANTIZE_WIDEST
        || (stride != 0 && stride < columns)
        || tokens == 0
    {
        return None;
    }
    Some(Dispatch {
        program: Program::Q4kInt8Quantize,
        barrier: true,
        workgroups: u32::try_from(tokens).ok()?,
        arguments: vec![
            (0, activations.codes),
            (8, rows),
            (16, activations.scales),
            (24, activations.sums),
            (32, columns as u64 | ((stride as u64) << 32)),
        ],
    })
}

/// **The product's dispatch** (`live` the pass's tokens the engine reads, the rest padding whose outputs are not
/// defined; zero or `tokens` all) of the one-run `Q4_K` plane `plane` (at `weights`) into `output` (`f32 [token][row]`) over
/// the eight-bit activations of `tokens` tokens ([`q4k_int8_quantize`]'s); `None` where the plane is not `Q4_K` of whole
/// 128-row groups and whole superblocks or the tokens are not whole sixteen-token groups. The caller has admitted the
/// plane's superblocks as one run each.
pub(crate) fn q4k_int8_product(
    plane: Plane,
    weights: u64,
    output: u64,
    activations: Int8Activations,
    (tokens, live): (usize, usize),
) -> Option<Dispatch> {
    let (_, program) = q4k_int8_tile(tokens)?;
    q4k_int8_product_on(program, plane, weights, output, activations, (tokens, live))
}

/// **The product's dispatch on `program`**, one of the tiles' (each answers the same bits): [`q4k_int8_product`]'s, or
/// a diagnostic's choice.
/// **The direct product's dispatch with its output rows `stride` logits apart** (a split head's share written at its
/// place in whole rows, `gemma4::HeadSplit`): the direct program reads the high half of its plane word only as the
/// distance between two tokens' outputs, so a share of the plane's rows writes each token's row of them at the row's
/// place; every other program reads that half as its rows, and is answered `None`.
pub(crate) fn q4k_int8_direct_with_stride(
    mut dispatch: Dispatch,
    stride: usize,
) -> Option<Dispatch> {
    if dispatch.program != Program::Q4kInt8D16 {
        return None;
    }
    let stride = u32::try_from(stride).ok()?;
    let word = dispatch.arguments.iter_mut().find(|(at, _)| *at == 24)?;
    word.1 = (word.1 & u64::from(u32::MAX)) | (u64::from(stride) << 32);
    Some(dispatch)
}

pub(crate) fn q4k_int8_product_on(
    program: Program,
    plane: Plane,
    weights: u64,
    output: u64,
    activations: Int8Activations,
    (tokens, live): (usize, usize),
) -> Option<Dispatch> {
    let (width, group_rows) = match program {
        Program::Q4kInt8T128 => (128, Q4K_INT8_ROWS),
        Program::Q4kInt8C128 => (128, Q4K_INT8_ROWS),
        Program::Q4kInt8T64 => (64, Q4K_INT8_ROWS),
        Program::Q4kInt8C64 => (64, Q4K_INT8_ROWS),
        Program::Q4kInt8T32 => (32, Q4K_INT8_ROWS),
        Program::Q4kInt8C32 => (32, Q4K_INT8_ROWS),
        Program::Q4kInt8D16 | Program::Q4kInt8Compact => (16, DIRECT_ROWS),
        _ => return None,
    };
    if plane.kind != Kind::Q4
        || !plane.rows.is_multiple_of(group_rows)
        || plane.columns == 0
        || !plane.columns.is_multiple_of(SUPERBLOCK)
        || tokens == 0
        || !tokens.is_multiple_of(width)
        || live > tokens
    {
        return None;
    }
    let steps = plane.columns / SUPERBLOCK;
    let workgroups = plane.rows / group_rows * (tokens / width);
    Some(Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(workgroups).ok()?,
        arguments: vec![
            (0, output),
            (8, weights),
            (16, activations.codes),
            (24, steps as u64 | ((plane.rows as u64) << 32)),
            // the token tiles, and above them the live tokens (the direct product's: zero all)
            (
                TOKEN_TILES_ARGUMENT,
                (tokens / width) as u64 | ((live as u64) << 32),
            ),
            (40, u64::from(plane.group_shift)),
            (48, activations.scales),
            (SUMS_ARGUMENT, activations.sums),
            // the pair's mirror region (the W4A8 products' word): zero mirrors nothing, its rows unread
            (crate::kernels::qwen::GEMM_MXFP4_MIRROR_ARGUMENT, 0),
        ],
    })
}

pub(crate) fn compact_product(
    plane: Plane,
    weights: u64,
    output: u64,
    activations: Int8Activations,
    pass: (usize, usize),
) -> Option<Dispatch> {
    let program = match q4k_int8_tile(pass.0)?.1 {
        Program::Q4kInt8T128 => Program::Q4kInt8C128,
        Program::Q4kInt8T64 => Program::Q4kInt8C64,
        Program::Q4kInt8T32 => Program::Q4kInt8C32,
        Program::Q4kInt8D16 => Program::Q4kInt8Compact,
        _ => return None,
    };
    q4k_int8_product_on(program, plane, weights, output, activations, pass)
}
