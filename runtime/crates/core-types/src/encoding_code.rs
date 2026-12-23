// =============================================================================
// File: encoding_code.rs
// Description: The one arithmetic of model encoding codes: fixed codes below 64, then a code for every NumericRegistry identity in each of its two layouts (ADR-0012 amendment, 2026-10-04).
// Example: let q5_resident = registry_encoding_code(28, EncodingLayout::ResidentInterleaved);
// =============================================================================

//! **Codes are a function of the registry, not a list kept by hand.** A tensor's encoding is a `u32`
//! in the manifest. Codes `0..=63` are the fixed codes ADR-0012 and ADR-0016 already gave out:
//! F32, BF16 and FP16, Q4_K and Q6_K row-major and interleaved, NVFP4, and Q8_0. Codes 10–63 are
//! reserved. From 64 on, every identity in `tenta_quant::STANDARD_FORMAT_ALIASES` has two codes,
//! its own storage row-major and the same storage in the resident interleaved layout:
//! `64 + 2 * ordinal + layout`. The list is append-only, so a code never moves.
//!
//! This crate knows no alias. The ordinal is the caller's, and the crate that holds the list
//! (`tenta-quant`) pins the codes its identities take; every other crate reads the arithmetic from
//! here, so the backend, the codec and the host cannot disagree about it.

/// The first registry-assigned code. Everything below it is a fixed code.
pub const REGISTRY_ENCODING_BASE: u32 = 64;

/// How many registry identities the code space and the ABI 18 capability bitset cover: 256
/// identities in two layouts, `8 * 64` bits.
pub const REGISTRY_ENCODING_CAPACITY: u32 = 256;

/// The words of the ABI 18 registry capability bitset.
pub const REGISTRY_ENCODING_WORDS: usize = 8;

/// Which layout of an identity's storage a code names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodingLayout {
    /// The identity's own storage, row-major: a source encoding, or a destination that copies it.
    RowMajor = 0,
    /// The same storage in the ADR-0016 resident layout, rows interleaved in groups of 32.
    ResidentInterleaved = 1,
}

/// The code of a registry identity at `ordinal` in `layout`, or `None` past the capacity.
#[must_use]
pub const fn registry_encoding_code(ordinal: u32, layout: EncodingLayout) -> Option<u32> {
    if ordinal >= REGISTRY_ENCODING_CAPACITY {
        return None;
    }
    Some(REGISTRY_ENCODING_BASE + 2 * ordinal + layout as u32)
}

/// The registry ordinal and layout a code names, or `None` for a fixed code or one past the
/// capacity.
#[must_use]
pub const fn registry_encoding_of(code: u32) -> Option<(u32, EncodingLayout)> {
    if code < REGISTRY_ENCODING_BASE
        || code >= REGISTRY_ENCODING_BASE + 2 * REGISTRY_ENCODING_CAPACITY
    {
        return None;
    }
    let offset = code - REGISTRY_ENCODING_BASE;
    let layout = if offset.is_multiple_of(2) {
        EncodingLayout::RowMajor
    } else {
        EncodingLayout::ResidentInterleaved
    };
    Some((offset / 2, layout))
}

/// The ABI 18 capability bit a registry code sets: `(word, bit)`, or `None` for any other code.
#[must_use]
pub const fn registry_capability_bit(code: u32) -> Option<(usize, u32)> {
    if registry_encoding_of(code).is_none() {
        return None;
    }
    let offset = code - REGISTRY_ENCODING_BASE;
    Some(((offset / 64) as usize, offset % 64))
}

/// **`Q4_0` as stored in GGUF**, ordinal 22 of `STANDARD_FORMAT_ALIASES` (`gguf-q4-0`): ggml's 18-byte
/// block, one `F16` scale then sixteen bytes of 4-bit codes for 32 values, rows row-major. The destination
/// of profile `gemma4-text`'s matrices, kept byte for byte as Google's QAT file stores them (ADR-0016
/// amendment of 2026-12-02). Pinned against the registry by `tenta-quant`.
pub const Q4_0_SOURCE: u32 = 108;

/// Bytes of one stored [`Q4_0_SOURCE`] block: the `F16` scale, then sixteen bytes of codes.
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// `Q5_K` as stored in GGUF, ordinal 28 of `STANDARD_FORMAT_ALIASES`: the first registry code a
/// manifest carries (TF-P02-079). Pinned against the registry by `tenta-quant`.
pub const Q5_K_SOURCE: u32 = 120;
/// `Q5_K` in the resident interleaved layout, the destination of profile `amd-qwen3-dense`.
pub const Q5_K_RESIDENT: u32 = 121;

/// **MLX's affine quantization as stored**, ordinal 60 of `STANDARD_FORMAT_ALIASES`
/// (`mlx-affine`): the family's code, which names no bits, group or scale dtype — the setting
/// travels in the source records (ADR-0016 amendment of 2026-10-07, MLX serving). Pinned against
/// the registry by `tenta-quant`.
pub const MLX_AFFINE_SOURCE: u32 = 184;
/// MLX affine in the ADR-0016 resident layout of the 2026-10-07 amendment: 128-column steps of
/// scale and bias pairs then codes, rows interleaved in 32s and padded to 128. The destination of
/// `amd-qwen3-dense` version 3's affine rows, and of GGUF `Q4_1` and `Q5_1` at group 32.
pub const MLX_AFFINE_RESIDENT: u32 = 185;

/// **`gguf-mxfp4` as stored**, ordinal 58 of `STANDARD_FORMAT_ALIASES`: ggml's 17-byte `MXFP4`
/// block, one E8M0 scale then sixteen bytes of E2M1 codes (TF-P02-095). Pinned against the
/// registry by `tenta-quant`.
pub const MXFP4_SOURCE: u32 = 180;
/// **`mxfp4` in the ADR-0016 resident layout** (ordinal 15, layout 1): the 136-byte step of the
/// `amd-qwen38-mxfp4` profile, eight E8M0 scales then 128 bytes of codes (ADR-0016 amendment of
/// 2026-10-16).
pub const MXFP4_RESIDENT: u32 = 95;
/// **`bf16` in the ADR-0016 resident layout** (ordinal 3, layout 1): 256 BF16 values a step, rows
/// interleaved in 32s, the bits unchanged (the `amd-qwen38-mxfp4` embedding and head).
pub const BF16_RESIDENT: u32 = 71;
/// **Fixed code 5, `nvfp4` resident** (ordinal 14): the 144-byte step of the `amd-qwen36-nvfp4` profile, sixteen E4M3
/// group scales then 128 bytes of codes, rows interleaved in 32s; a ggml `NVFP4` source is named by the same code, kept
/// as NVFP4 (`gemma4-text` version 4, ADR-0012 amendment of 2026-12-11).
pub const NVFP4_RESIDENT: u32 = 5;

/// **`fp8-e4m3-channel` as stored** (ordinal 67 of `STANDARD_FORMAT_ALIASES`): one OCP E4M3 code a
/// weight, row-major `[rows, columns]`, under one BF16 scale an output row held beside it — the
/// compressed-tensors `float-quantized` channel form, carried code for code (ADR-0016 amendment of
/// 2026-11-12, owner decision of 2026-11-13). Pinned against the registry by `tenta-quant`.
pub const FP8_CHANNEL_SOURCE: u32 = 198;
/// `fp8-e4m3-channel` in the ADR-0016 resident layout (ordinal 67, layout 1). No profile names it
/// as a destination yet: a backend that computes the FP8 product declares it when its kernel lands.
pub const FP8_CHANNEL_RESIDENT: u32 = 199;

/// **How many identities the registry registers today**: the length of
/// `tenta_quant::STANDARD_FORMAT_ALIASES`, pinned against it by `tenta-quant`. A registry code
/// whose ordinal is at or past this names no identity, and no capability bit or manifest may carry
/// it. Appending an identity raises this number; it never renumbers a code.
pub const REGISTERED_IDENTITIES: u32 = 68;

/// **The registered identities that are not storage formats** (ADR-0012 amendment, "Not every
/// identity is a tensor encoding"): literal codebooks, grids, the sign mask and `tf32`, whose
/// role is compute only. Their codes exist so that the arithmetic stays the ordinal, but neither
/// layout is a tensor encoding. Pinned against the registry by `tenta-quant`, which reads each
/// entry's kind and roles.
pub const NON_STORAGE_ORDINALS: [u32; 16] = [
    7, 32, 35, 36, 37, 38, 39, 40, 41, 49, 53, 55, 56, 57, 64, 65,
];

/// **Every registry code a fixed code already names, as `(fixed, registry)`** (ADR-0012
/// amendment, "The fixed code is canonical where it overlaps"). The registry spelling of these
/// pairs is refused as a weight encoding. Fixed code 5, NVFP4 resident, is the `nvfp4` identity
/// (ordinal 14), the format the `amd-qwen36-nvfp4` profile keeps, not `gguf-nvfp4` (ordinal 59).
/// Pinned against the registry's aliases by `tenta-quant`.
pub const FIXED_CODE_OVERLAPS: [(u32, u32); 10] = [
    (0, 66),  // fp32, row-major
    (1, 70),  // bf16, row-major
    (2, 68),  // fp16, row-major
    (3, 118), // gguf-q4-k, row-major
    (4, 122), // gguf-q6-k, row-major
    (5, 93),  // nvfp4, resident
    (6, 113), // gguf-q8-0, resident
    (7, 119), // gguf-q4-k, resident
    (8, 123), // gguf-q6-k, resident
    (9, 112), // gguf-q8-0, row-major (raw, source only)
];

/// The fixed codes a weight encoding may take: 0–9, with 10–63 reserved.
pub const FIXED_ENCODING_CODES: u32 = 10;

/// **Whether `code` may name a weight encoding at all** (ADR-0012 amendment): a fixed code 0–9,
/// or a registry code of a registered storage identity that no fixed code already names. Which of
/// them a manifest may carry is the selected profile's decision, and which a backend computes is
/// its capability row's; this is the code space's own rule, the same for every profile and backend.
///
/// **Not the tensor dtype rule.** A group-21 port dtype (ADR-0045) is a separate namespace: the
/// element type of a host-visible tensor, never a stored layout, spelled only in registry
/// row-major codes. `f32` is fixed code 0 as a weight encoding and registry code 66 as a dtype.
#[must_use]
pub fn is_weight_encoding_code(code: u32) -> bool {
    if code < FIXED_ENCODING_CODES {
        return true;
    }
    let Some((ordinal, _)) = registry_encoding_of(code) else {
        return false;
    };
    ordinal < REGISTERED_IDENTITIES
        && !NON_STORAGE_ORDINALS.contains(&ordinal)
        && !FIXED_CODE_OVERLAPS
            .iter()
            .any(|(_, registry)| *registry == code)
}

/// **`fp16` as a precision-plan format**: fixed code 2 (the fixed code is canonical over the
/// registry's 68).
pub const PLAN_FP16: u32 = 2;
/// **`bf16` as a precision-plan format**: fixed code 1. The Apple GPU Stream program's prompt expert operands
/// (ADR-0050 amendment of 2026-12-10).
pub const PLAN_BF16: u32 = 1;
/// **`fp8-e4m3` as a precision-plan format**: ordinal 4, row-major (ADR-0012 amendment of
/// 2026-10-19).
pub const PLAN_FP8_E4M3: u32 = 72;
/// **`mxfp4` as a precision-plan format**: ordinal 15, row-major.
pub const PLAN_MXFP4: u32 = 94;
/// **`gguf-q8-0` row-major as a precision-plan format** (fixed code 9, which the registry spells 112): `Q8` activation blocks, the integer products' input.
pub const PLAN_Q8_BLOCKS: u32 = 9;
/// **`int8` as a precision-plan format**: ordinal 9, row-major. Activations quantised to `int8` under one scale a token, the
/// products' input of the Apple GPU W8A8 prompt product (`--prompt-precision w8a8`).
pub const PLAN_INT8: u32 = 82;
/// **`int16` as a precision-plan format**: ordinal 16, row-major. Activations as `Q16B32` codes, sixteen bits under a scale
/// a block of 32 columns (`tenta_quant::block_int16`), which an INT8 matrix unit takes as two signed bytes (ADR-0050
/// amendment of 2026-12-23 on NemoChonk Nano's decode rows).
pub const PLAN_INT16: u32 = 96;

/// **The encoding of a precision-plan role that means the model's own arithmetic** (ADR-0050,
/// ADR-0012 amendment of 2026-10-19): outside the code space, never a weight encoding.
pub const PRECISION_NATIVE: u32 = u32::MAX;

/// The registry ordinal of `tf32`: refused as a weight encoding because its role is compute only,
/// and admitted as a precision-plan encoding for the same reason.
const TF32_ORDINAL: u32 = 7;

/// **Whether `code` may name the format of a precision-plan role** (ADR-0012 amendment of
/// 2026-10-19): [`PRECISION_NATIVE`], a fixed code 0–9, or a registry code of layout 0 whose
/// ordinal is registered and is not a codebook, grid or sign mask (`tf32` is admitted), and that
/// no fixed code already spells. A plan names a format, not a stored layout, so the resident
/// layout's codes are refused.
#[must_use]
pub fn is_precision_encoding_code(code: u32) -> bool {
    if code == PRECISION_NATIVE || code < FIXED_ENCODING_CODES {
        return true;
    }
    let Some((ordinal, layout)) = registry_encoding_of(code) else {
        return false;
    };
    layout == EncodingLayout::RowMajor
        && ordinal < REGISTERED_IDENTITIES
        && (ordinal == TF32_ORDINAL || !NON_STORAGE_ORDINALS.contains(&ordinal))
        && !FIXED_CODE_OVERLAPS
            .iter()
            .any(|(_, registry)| *registry == code)
}

/// **Whether a precision capability row advertises `code`** (ADR-0050): a fixed code's bit in
/// `fixed`, a registry code's bit in `registry`. [`PRECISION_NATIVE`] is the row's own flag, not a
/// bit, and is not answered here; a code that is no plan encoding is never advertised.
#[must_use]
pub fn precision_advertises(
    fixed: u64,
    registry: &[u64; REGISTRY_ENCODING_WORDS],
    code: u32,
) -> bool {
    if code == PRECISION_NATIVE || !is_precision_encoding_code(code) {
        return false;
    }
    if code < FIXED_ENCODING_CODES {
        return fixed & (1 << code) != 0;
    }
    registry_capability_bit(code).is_some_and(|(word, bit)| {
        registry
            .get(word)
            .is_some_and(|bits| bits & (1 << bit) != 0)
    })
}

/// **Whether a capability row advertises `code`**: a fixed code's bit in `fixed`, a registry
/// code's bit in `registry`. Any code that is not a weight encoding is never advertised, whatever
/// the bits say.
#[must_use]
pub fn capability_advertises(
    fixed: u64,
    registry: &[u64; REGISTRY_ENCODING_WORDS],
    code: u32,
) -> bool {
    if !is_weight_encoding_code(code) {
        return false;
    }
    if code < FIXED_ENCODING_CODES {
        return fixed & (1 << code) != 0;
    }
    registry_capability_bit(code).is_some_and(|(word, bit)| {
        registry
            .get(word)
            .is_some_and(|bits| bits & (1 << bit) != 0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_codes_are_the_ordinal_and_the_layout_and_nothing_else() {
        assert_eq!(
            registry_encoding_code(0, EncodingLayout::RowMajor),
            Some(64)
        );
        assert_eq!(
            registry_encoding_code(0, EncodingLayout::ResidentInterleaved),
            Some(65)
        );
        assert_eq!(
            registry_encoding_code(28, EncodingLayout::RowMajor),
            Some(Q5_K_SOURCE)
        );
        assert_eq!(
            registry_encoding_code(28, EncodingLayout::ResidentInterleaved),
            Some(Q5_K_RESIDENT)
        );
        assert_eq!(
            registry_encoding_code(255, EncodingLayout::ResidentInterleaved),
            Some(575)
        );
        assert_eq!(registry_encoding_code(256, EncodingLayout::RowMajor), None);
        assert_eq!(
            registry_encoding_of(Q5_K_RESIDENT),
            Some((28, EncodingLayout::ResidentInterleaved))
        );
        for fixed in 0..64 {
            assert_eq!(registry_encoding_of(fixed), None, "fixed code {fixed}");
        }
        assert_eq!(registry_encoding_of(576), None);
        assert_eq!(registry_capability_bit(64), Some((0, 0)));
        assert_eq!(registry_capability_bit(Q5_K_RESIDENT), Some((0, 57)));
        assert_eq!(registry_capability_bit(575), Some((7, 63)));
        assert_eq!(registry_capability_bit(8), None);
        assert_eq!(
            REGISTRY_ENCODING_WORDS as u32 * 64,
            2 * REGISTRY_ENCODING_CAPACITY
        );
    }

    /// **The code space's weight-encoding rule** (ADR-0012 amendment): fixed codes 0–9, and
    /// registry codes of registered storage identities that no fixed code names. Every other code
    /// is refused, and a capability row cannot advertise one.
    #[test]
    fn only_registered_storage_codes_without_a_fixed_spelling_are_weight_encodings() {
        for fixed in 0..10 {
            assert!(is_weight_encoding_code(fixed), "fixed code {fixed}");
        }
        for reserved in 10..64 {
            assert!(
                !is_weight_encoding_code(reserved),
                "reserved code {reserved}"
            );
        }
        assert!(is_weight_encoding_code(Q5_K_SOURCE));
        assert!(is_weight_encoding_code(Q5_K_RESIDENT));
        for (fixed, registry) in FIXED_CODE_OVERLAPS {
            assert!(is_weight_encoding_code(fixed));
            assert!(
                !is_weight_encoding_code(registry),
                "{registry} overlaps {fixed}"
            );
        }
        for ordinal in NON_STORAGE_ORDINALS {
            for layout in [
                EncodingLayout::RowMajor,
                EncodingLayout::ResidentInterleaved,
            ] {
                let code = registry_encoding_code(ordinal, layout).expect("a code");
                assert!(!is_weight_encoding_code(code), "non-storage {code}");
            }
        }
        let first_unregistered =
            registry_encoding_code(REGISTERED_IDENTITIES, EncodingLayout::RowMajor).expect("code");
        assert!(!is_weight_encoding_code(first_unregistered));
        assert!(!is_weight_encoding_code(first_unregistered + 1));
        assert!(!is_weight_encoding_code(575));
        assert!(!is_weight_encoding_code(576));
        // f32 as a weight encoding is fixed code 0; its registry spelling 66 is refused.
        assert!(!is_weight_encoding_code(66));

        let mut registry = [0_u64; REGISTRY_ENCODING_WORDS];
        registry[0] = 1 << (Q5_K_RESIDENT - 64);
        assert!(capability_advertises(0b1, &registry, 0));
        assert!(!capability_advertises(0b1, &registry, 3));
        assert!(capability_advertises(0, &registry, Q5_K_RESIDENT));
        assert!(!capability_advertises(0, &registry, Q5_K_SOURCE));
        // A bit on a code that is not a weight encoding advertises nothing.
        registry[0] |= 1 << 2;
        assert!(!capability_advertises(0, &registry, 66));
    }

    /// **The plan encodings are formats, not layouts** (ADR-0012 amendment of 2026-10-19): the
    /// numeric formats a plan names today are admitted, their resident spellings and the codebooks
    /// are not, `tf32` is, and the native sentinel is admitted but never advertised by a bit.
    #[test]
    fn precision_encodings_name_formats() {
        for code in [0, 1, 2, 72, 74, 76, 82, 84, 92, 94, PRECISION_NATIVE] {
            assert!(is_precision_encoding_code(code), "{code}");
        }
        // tf32 (ordinal 7) row-major is 78: compute only, so a plan format and no weight encoding
        assert!(is_precision_encoding_code(78) && !is_weight_encoding_code(78));
        // the resident layout of fp8-e4m3, the registry spelling of fp16, a codebook, past the registry
        for code in [73, 68, 64 + 2 * 32, 575, 576, 10, 63] {
            assert!(!is_precision_encoding_code(code), "{code}");
        }
        let mut registry = [0_u64; REGISTRY_ENCODING_WORDS];
        registry[0] = 1 << (72 - 64);
        assert!(precision_advertises(0b100, &registry, 2));
        assert!(precision_advertises(0, &registry, 72));
        assert!(!precision_advertises(0, &registry, 74));
        assert!(!precision_advertises(
            u64::MAX,
            &[u64::MAX; 8],
            PRECISION_NATIVE
        ));
        registry[0] |= 1 << (73 - 64);
        assert!(!precision_advertises(0, &registry, 73));
    }
}
