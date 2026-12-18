// =============================================================================
// File: ggml_blocks.rs
// Description: ggml's 4-bit blocks `Q4_K` and `Q4_0` decoded to `f32` directly, the registry's `gguf-q4-k` and `gguf-q4-0` definitions written out for speed and held to them bit for bit.
// Example: let mut values = [0.0; K_QUANT_ELEMENTS]; decode_q4_k_block(&block, &mut values);
// =============================================================================

//! **One place for a 4-bit block's values** (ADR-0071 amendment of 2026-12-18): a model's load and its oracle read
//! `Q4_K` and `Q4_0` rows here, never through a copy of their own. The registry ([`crate::decode_block`]) stays the
//! definition; these functions are it written out for a row reader, held to it bit for bit over random blocks
//! (`the_direct_4_bit_decoders_are_the_registrys`).
//!
//! - `Q4_K` (144 bytes, 256 values): the `d` and `dmin` halves, twelve bytes of six-bit scales and minima (ggml's
//!   `get_scale_min_k4`), 128 bytes of codes. Sub-block `j`'s value is `d · sc · q − dmin · m`, `d · sc` and
//!   `dmin · m` each rounded to `f32` and the product and difference unfused; the low nibbles of codes
//!   `32c..32c + 32` are sub-block `2c` and the high ones `2c + 1`.
//! - `Q4_0` (18 bytes, 32 values): the `d` half and 16 bytes of codes, a value `d · (q − 8)`; the low nibbles are values
//!   0 to 15 and the high ones 16 to 31.

use tenta_core_types::encoding_code::Q4_0_BLOCK_BYTES;

use crate::{K_QUANT_ELEMENTS, Q4_K_BLOCK_BYTES, fp16_to_f32};

/// `Q4_0`'s values a block (its bytes are `tenta_core_types::encoding_code::Q4_0_BLOCK_BYTES`).
pub const Q4_0_ELEMENTS: usize = 32;

/// **One `Q4_K` block's 256 values.** Sub-block `j`'s six-bit scale and minimum are ggml's `get_scale_min_k4` of the
/// twelve bytes `q`: `q[j] & 63` and `q[j + 4] & 63` below four, else the low (scale) or high (minimum) nibble of
/// `q[j + 4]` under the top two bits of `q[j - 4]` (scale) or `q[j]` (minimum).
pub fn decode_q4_k_block(block: &[u8; Q4_K_BLOCK_BYTES], values: &mut [f32; K_QUANT_ELEMENTS]) {
    let [d0, d1, n0, n1, l0, l1, l2, l3, m0, m1, m2, m3, h0, h1, h2, h3, codes @ ..] = block;
    let d = fp16_to_f32(u16::from_le_bytes([*d0, *d1]));
    let dmin = fp16_to_f32(u16::from_le_bytes([*n0, *n1]));
    let (low, mid, high) = ([l0, l1, l2, l3], [m0, m1, m2, m3], [h0, h1, h2, h3]);
    let first = low.iter().zip(&mid).map(|(l, m)| (*l & 63, *m & 63));
    let last = low
        .iter()
        .zip(&mid)
        .zip(&high)
        .map(|((l, m), h)| ((*h & 0xF) | ((*l >> 6) << 4), (*h >> 4) | ((*m >> 6) << 4)));
    let mut scales_and_minima = first.chain(last);
    for (codes, out) in codes
        .as_chunks::<32>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<64>().0)
    {
        // sub-blocks 2c (the low nibbles) and 2c + 1 (the high ones)
        let (Some((sc1, m1)), Some((sc2, m2))) =
            (scales_and_minima.next(), scales_and_minima.next())
        else {
            return;
        };
        let (d1, m1) = (d * f32::from(sc1), dmin * f32::from(m1));
        let (d2, m2) = (d * f32::from(sc2), dmin * f32::from(m2));
        let (low, high) = out.split_at_mut(32);
        for ((l, h), code) in low.iter_mut().zip(high.iter_mut()).zip(codes) {
            *l = d1 * f32::from(code & 0xF) - m1;
            *h = d2 * f32::from(code >> 4) - m2;
        }
    }
}

/// **One `Q4_0` block's 32 values.**
pub fn decode_q4_0_block(block: &[u8; Q4_0_BLOCK_BYTES], values: &mut [f32; Q4_0_ELEMENTS]) {
    let [d0, d1, codes @ ..] = block;
    let d = fp16_to_f32(u16::from_le_bytes([*d0, *d1]));
    let (low, high) = values.split_at_mut(16);
    for ((l, h), code) in low.iter_mut().zip(high.iter_mut()).zip(codes) {
        *l = d * f32::from(i16::from(code & 0xF) - 8);
        *h = d * f32::from(i16::from(code >> 4) - 8);
    }
}

#[cfg(test)]
mod tests {
    use super::{Q4_0_BLOCK_BYTES, Q4_0_ELEMENTS, decode_q4_0_block, decode_q4_k_block};
    use crate::{
        BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, NumericRegistry,
        Q4_K_BLOCK_BYTES, RegisteredSemanticRef, ScalarByteOrder, decode_block, standard_alias,
    };

    fn storage(registry: &NumericRegistry, name: &str) -> RegisteredSemanticRef {
        let alias = standard_alias(registry, name).expect("alias");
        let resolved = registry.resolve(&alias).expect("resolved");
        let reference = RegisteredSemanticRef::of(resolved).expect("reference");
        registry
            .require_standard_block_storage(&reference, name)
            .expect("a block storage");
        reference
    }

    fn registry_bits(
        registry: &NumericRegistry,
        storage: &RegisteredSemanticRef,
        block: &[u8],
        elements: usize,
    ) -> Vec<u32> {
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 1,
            input_bytes: block.len() as u64,
            output_elements: elements as u64,
        });
        let mut bits = vec![0_u32; elements];
        decode_block(
            registry,
            storage,
            BlockInput {
                bytes: block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut bits,
            &mut budget,
        )
        .expect("a block");
        bits
    }

    /// **The direct decoders are the registry's, bit for bit**, over random blocks of both formats (finite halves).
    ///
    /// **Mutation caught.** A scale's high bits from the wrong byte, the nibbles of a pair swapped, a fused
    /// `d · sc · q − dmin · m`, `Q4_0`'s halves interleaved.
    #[test]
    fn the_direct_4_bit_decoders_are_the_registrys() {
        let registry = NumericRegistry::with_standard_formats().expect("the standard registry");
        let (q4_k, q4_0) = (storage(&registry, "gguf-q4-k"), storage(&registry, "gguf-q4-0"));
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for _ in 0..2_000 {
            let mut block = [0_u8; Q4_K_BLOCK_BYTES];
            block.fill_with(&mut next);
            // finite halves: exponent below 31
            block[1] &= 0b1011_1111;
            block[3] &= 0b1011_1111;
            let mut values = [0.0; K_QUANT_ELEMENTS];
            decode_q4_k_block(&block, &mut values);
            assert_eq!(
                bits(&values),
                registry_bits(&registry, &q4_k, &block, K_QUANT_ELEMENTS),
                "Q4_K {block:02x?}"
            );

            let mut block = [0_u8; Q4_0_BLOCK_BYTES];
            block.fill_with(&mut next);
            block[1] &= 0b1011_1111;
            let mut values = [0.0; Q4_0_ELEMENTS];
            decode_q4_0_block(&block, &mut values);
            assert_eq!(
                bits(&values),
                registry_bits(&registry, &q4_0, &block, Q4_0_ELEMENTS),
                "Q4_0 {block:02x?}"
            );
        }
    }
}
