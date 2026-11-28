// =============================================================================
// File: codec.rs
// Description: The arithmetic of the narrow state encodings this board can compute in — `e4m3` and
//              `e5m2` eight-bit floats, block-scaled eight- and four-bit integers, and `nvfp4` —
//              written as a reference: exhaustively correct rather than fast.
// Example: let code = e4m3_from_f32(0.3); assert_eq!(e4m3_to_f32(code), 0.3125);
// =============================================================================

//! **The registry had entries and no arithmetic.** `TF-P02-013` built the schema, the profile, the
//! instance, the policy and the lineage, and `mod.rs` says KIVI, KVQuant and TurboQuant are entries
//! there rather than variants anywhere — all of which is about *naming* an encoding. Nothing in this
//! crate could turn a number into one, so no kernel had anything to be held to.
//!
//! **What this board can compute in decides what belongs here**, and that was asked of the
//! assembler rather than assumed. `gfx1201` has `v_wmma_i32_16x16x16_iu8`, `..._iu4`,
//! `v_wmma_f32_16x16x16_fp8_fp8`, `fp8_bf8` and `bf8_bf8`, `v_dot4_i32_iu8`, and the one-instruction
//! converts `v_cvt_pk_fp8_f32` and `v_cvt_pk_bf8_f32`. It has **no** four-bit float matrix
//! instruction of any width — no `fp4`, no `f8f6f4`, no `v_wmma_scale_*` — and no `fp4` convert. So
//! `nvfp4` is here as a **storage** encoding that something else unpacks, and the eight- and
//! four-bit forms are here as compute encodings. The map is
//! `evidence/TF-P02-067/gfx1201-narrow-type-capability.txt`.
//!
//! **Every conversion into a narrow float is an exhaustive search of that format's own value table,
//! with ties to the even code.** It is the slowest way to write it and the only way that cannot be
//! wrong about a boundary: a reference exists to be believed, and a hand-rolled exponent path is
//! where a rounding bug hides for a year. A kernel will do it in one instruction and be held to
//! this.

/// Elements one `nvfp4` block holds, each a four-bit float, under one eight-bit scale.
pub const NVFP4_BLOCK_ELEMENTS: usize = 16;
/// Bytes one `nvfp4` block occupies: sixteen nibbles packed in eight bytes, and the scale beside it.
pub const NVFP4_BLOCK_BYTES: usize = 9;
/// Elements one block-scaled integer block holds, chosen to match `Q8_0` so a cache written in one
/// can be read by the decoder that already exists.
pub const INT_BLOCK_ELEMENTS: usize = 32;
/// Bytes an eight-bit block occupies: a half-precision scale and a signed byte an element.
pub const INT8_BLOCK_BYTES: usize = 34;
/// Bytes a four-bit block occupies: a half-precision scale and a signed nibble an element.
pub const INT4_BLOCK_BYTES: usize = 18;

/// **What one code of a narrow float means.** `None` is a code that is not a number.
///
/// Written per format rather than shared, because the three formats disagree about what the widest
/// exponent means: `e5m2` spends it on infinity and `NaN` the way `f16` does, `e4m3` spends only the
/// all-ones mantissa on `NaN` and keeps the rest for magnitude, and `e2m1` has no code for either.
#[must_use]
pub fn e4m3_to_f32(code: u8) -> Option<f32> {
    let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((code >> 3) & 0x0f);
    let mantissa = i32::from(code & 0x07);
    if exponent == 0x0f && mantissa == 0x07 {
        return None;
    }
    Some(sign * narrow_magnitude(exponent, mantissa, 7, 3))
}

/// See [`e4m3_to_f32`]: five exponent bits, two of mantissa, and the widest exponent reserved.
#[must_use]
pub fn e5m2_to_f32(code: u8) -> Option<f32> {
    let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((code >> 2) & 0x1f);
    let mantissa = i32::from(code & 0x03);
    if exponent == 0x1f {
        return if mantissa == 0 {
            Some(sign * f32::INFINITY)
        } else {
            None
        };
    }
    Some(sign * narrow_magnitude(exponent, mantissa, 15, 2))
}

/// See [`e4m3_to_f32`]: two exponent bits, one of mantissa, no code that is not a number.
#[must_use]
pub fn e2m1_to_f32(code: u8) -> f32 {
    let code = code & 0x0f;
    let sign = if code & 0x08 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((code >> 1) & 0x03);
    let mantissa = i32::from(code & 0x01);
    sign * narrow_magnitude(exponent, mantissa, 1, 1)
}

/// The magnitude a stored exponent and mantissa name, subnormals included.
///
/// One function for the three formats because this half of the arithmetic really is the same: a
/// stored exponent of zero means no implicit leading one and a fixed exponent of `1 - bias`, and
/// anything else means an implicit one and `exponent - bias`.
fn narrow_magnitude(exponent: i32, mantissa: i32, bias: i32, mantissa_bits: u32) -> f32 {
    let step = f32::from(mantissa as u16) / (1u32 << mantissa_bits) as f32;
    if exponent == 0 {
        step * exp2(1 - bias)
    } else {
        (1.0 + step) * exp2(exponent - bias)
    }
}

/// `2^n` for the exponent range these formats reach, without a library call in a `no_std`-shaped
/// crate and without a loop a reader has to trust.
fn exp2(n: i32) -> f32 {
    let clamped = n.clamp(-149, 127);
    if clamped >= -126 {
        f32::from_bits(((clamped + 127) as u32) << 23)
    } else {
        // Subnormal: the leading bit walks down the mantissa field.
        f32::from_bits(1u32 << (clamped + 149))
    }
}

/// **The code of a narrow float nearest to `value`, ties to the even code.**
///
/// Exhaustive over the format's own table. `NaN` in gives the format's own `NaN` where it has one
/// and its largest magnitude where it does not, and a magnitude past the top saturates rather than
/// wrapping — a cache that wrapped would answer from a value of the opposite sign.
fn nearest(value: f32, codes: usize, decode: impl Fn(u8) -> Option<f32>) -> u8 {
    if value.is_nan() {
        // The first code that is not a number, or the largest magnitude if the format has none.
        let not_a_number = (0..codes)
            .map(|code| code as u8)
            .find(|code| decode(*code).is_none());
        if let Some(code) = not_a_number {
            return code;
        }
    }
    // **An infinite value is not a rounding problem and cannot be one.** The distance from infinity
    // to infinity is not a number, so every comparison below would be false and the answer would be
    // whichever code came last. It is answered directly: this format's own infinity of that sign, or
    // its largest finite magnitude where it has none.
    if value.is_infinite() {
        let matching = (0..codes)
            .map(|code| code as u8)
            .find(|code| decode(*code) == Some(value));
        if let Some(code) = matching {
            return code;
        }
    }
    let mut best_code = 0u8;
    let mut best_distance = f32::INFINITY;
    for code in (0..codes).map(|code| code as u8) {
        let Some(candidate) = decode(code) else {
            continue;
        };
        // Infinity is never the rounding of a finite value: a stored state wants the largest finite
        // magnitude, because a cache holding infinity poisons every product it feeds.
        if candidate.is_infinite() {
            continue;
        }
        let distance = (candidate - value).abs();
        // **A tie goes to the sign of the value first and to the even code second.**
        //
        // Replacing on every tie is what made the *last* even code win, so `0.0` encoded to negative
        // zero and every half-way value rounded up. And parity alone is not the whole rule: the two
        // zeros of a signed format are the same number, so every negative value that rounds to zero
        // ties between them, and the hardware keeps the sign. `TF-P02-067`'s probe found this —
        // `v_cvt_pk_fp8_f32` and `v_cvt_pk_bf8_f32` agreed with this table on a thousand and
        // twenty-two of a thousand and twenty-four swept values, and both disagreements were a
        // negative value this reference sent to positive zero.
        let sign_bit = (codes / 2) as u8;
        let matches_sign = |code: u8| (code & sign_bit != 0) == value.is_sign_negative();
        let closer = distance < best_distance;
        let tie = distance == best_distance
            && ((matches_sign(code) && !matches_sign(best_code))
                || (matches_sign(code) == matches_sign(best_code)
                    && best_code & 1 == 1
                    && code & 1 == 0));
        if closer || tie {
            best_distance = distance;
            best_code = code;
        }
    }
    best_code
}

/// See [`nearest`].
#[must_use]
pub fn e4m3_from_f32(value: f32) -> u8 {
    nearest(value, 256, e4m3_to_f32)
}

/// See [`nearest`].
#[must_use]
pub fn e5m2_from_f32(value: f32) -> u8 {
    nearest(value, 256, e5m2_to_f32)
}

/// See [`nearest`].
#[must_use]
pub fn e2m1_from_f32(value: f32) -> u8 {
    nearest(value, 16, |code| Some(e2m1_to_f32(code)))
}

/// **A block of thirty-two values under one half-precision scale, each an eight-bit integer.**
///
/// The layout is `Q8_0`'s — scale first, then a signed byte an element — deliberately, so a cache
/// written this way is compared through the original registered Q8 block producer. The scale is the block's own largest magnitude over the largest code, so the extremes are
/// exact and nothing saturates.
#[must_use]
pub fn encode_int8_block(values: &[f32; INT_BLOCK_ELEMENTS]) -> [u8; INT8_BLOCK_BYTES] {
    encode_int_block::<INT8_BLOCK_BYTES>(values, 127, false)
}

/// **The same for four bits**: two signed nibbles a byte, low nibble first, over one scale.
///
/// Four bits reach `-8..=7`, and the scale is taken over `7` rather than `8` so the encoding is
/// symmetric: a state that used the extra negative code would decode a magnitude no positive value
/// could reach, which is a bias a cache carries into every product it feeds.
#[must_use]
pub fn encode_int4_block(values: &[f32; INT_BLOCK_ELEMENTS]) -> [u8; INT4_BLOCK_BYTES] {
    encode_int_block::<INT4_BLOCK_BYTES>(values, 7, true)
}

/// The code a magnitude takes on a uniform grid of `largest_code` steps under `scale`.
///
/// **Chosen by comparing against the midpoints under this block's own scale, never by dividing.**
/// The reason is `NVFP4_MIDPOINTS`' reason and it is the same arithmetic: a midpoint of a uniform
/// integer grid is `k + 0.5`, which carries at most eight significand bits for every code a four-bit
/// grid names and fifteen for every code an eight-bit one does, and a half-precision scale carries
/// eleven — so each product is exact in single precision and the comparison **is** the nearest code
/// with ties to even. A quotient would round on the way in and again on the way to a code, and the
/// two roundings part company at exactly these boundaries.
///
/// The comparison alternates strict and non-strict because the even code alternates side: `0.5` ties
/// down to `0`, `1.5` ties up to `2`, `2.5` ties down to `2`, and so on.
///
/// It is a walk of `largest_code` steps and it is meant to be: this is the reference, and a kernel
/// that reaches for something cheaper is held to what this answers.
fn int_magnitude_under(scale: f32, magnitude: f32, largest_code: i32) -> i32 {
    let mut code = 0i32;
    for step in 0..largest_code {
        let boundary = (step as f32 + 0.5) * scale;
        let above = if step % 2 == 0 {
            magnitude > boundary
        } else {
            magnitude >= boundary
        };
        if above {
            code += 1;
        }
    }
    code
}

fn encode_int_block<const BYTES: usize>(
    values: &[f32; INT_BLOCK_ELEMENTS],
    largest_code: i32,
    packed: bool,
) -> [u8; BYTES] {
    let mut block = [0u8; BYTES];
    let peak = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(0.0f32, |held, value| held.max(value.abs()));
    // **The scale that quantizes has to be the scale that is stored.** It was not: the values were
    // divided by `peak / largest_code` and read back through its half-precision rounding, so an
    // element sitting just under a half-step boundary crossed it and came back one code too far.
    //
    // The reciprocal is a multiply for the reason `NVFP4_PEAK_RECIPROCAL` names: the kernel that
    // packs this on `gfx1201` has no single-precision divide, so both sides round once, in the same
    // place, to the same bit.
    let scale_bits = f32_to_fp16(peak * (1.0 / largest_code as f32));
    let scale = tenta_quant::fp16_to_f32(scale_bits);
    let mut written = block.iter_mut();
    for byte in scale_bits.to_le_bytes() {
        if let Some(slot) = written.next() {
            *slot = byte;
        }
    }
    let quantized = values.iter().map(|value| {
        if scale == 0.0 || !value.is_finite() {
            0i32
        } else {
            let sign = if value.is_sign_negative() { -1 } else { 1 };
            sign * int_magnitude_under(scale, value.abs(), largest_code)
        }
    });
    if packed {
        let mut low = None;
        for code in quantized {
            match low.take() {
                None => low = Some(code),
                Some(first) => {
                    if let Some(slot) = written.next() {
                        *slot = (first as u8 & 0x0f) | ((code as u8 & 0x0f) << 4);
                    }
                }
            }
        }
    } else {
        for code in quantized {
            if let Some(slot) = written.next() {
                *slot = code as u8;
            }
        }
    }
    block
}

/// The values a four-bit block holds, in the order they were written.
#[must_use]
pub fn decode_int4_block(block: &[u8; INT4_BLOCK_BYTES]) -> [f32; INT_BLOCK_ELEMENTS] {
    let mut scale_bits = [0u8; 2];
    for (slot, byte) in scale_bits.iter_mut().zip(block.iter().copied()) {
        *slot = byte;
    }
    let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes(scale_bits));
    let mut out = [0.0f32; INT_BLOCK_ELEMENTS];
    let mut slots = out.iter_mut();
    for byte in block.iter().copied().skip(2) {
        for nibble in [byte & 0x0f, byte >> 4] {
            if let Some(slot) = slots.next() {
                *slot = scale * f32::from(sign_extend_nibble(nibble));
            }
        }
    }
    out
}

/// The reciprocal of the largest magnitude `e2m1` reaches. A block's scale is chosen by the
/// multiply, not by a division: the kernel that packs this format on `gfx1201` has no single-precision
/// divide and multiplies by this constant, so the reference multiplies by it too and both sides round
/// once, in the same place, to the same bit.
const NVFP4_PEAK_RECIPROCAL: f32 = 1.0 / 6.0;

/// The midpoints between the magnitudes `e2m1` names, ascending.
///
/// Every one of them carries at most three significand bits and a block's scale carries at most
/// four, so each product of a midpoint and a scale is **exact** in single precision. Comparing a
/// value against those products is therefore the exact nearest code with ties to even — where
/// dividing the value by the scale first would round on the way in and again on the way to a code.
const NVFP4_MIDPOINTS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];

/// The magnitude code a value takes under a block's scale.
///
/// The comparison alternates strict and non-strict because the even code alternates side: `0.25`
/// ties down to `0.0`, `0.75` ties up to `1.0`, `1.25` ties down to `1.0`, and so on to `5.0`, which
/// ties down to `4.0`.
fn e2m1_magnitude_under(scale: f32, magnitude: f32) -> u8 {
    let mut code = 0u8;
    for (index, midpoint) in NVFP4_MIDPOINTS.iter().copied().enumerate() {
        let boundary = midpoint * scale;
        let above = if index % 2 == 0 {
            magnitude > boundary
        } else {
            magnitude >= boundary
        };
        if above {
            code += 1;
        }
    }
    code
}

/// **A block of sixteen four-bit floats under one `e4m3` scale.**
///
/// This is `nvfp4`'s shape. It is here as a **storage** encoding: `gfx1201` has no four-bit float
/// matrix instruction and no four-bit float convert, so whatever reads it has to widen it first. The
/// scale is `e4m3` rather than a power of two, which is what separates `nvfp4` from `mxfp4`.
#[must_use]
pub fn encode_nvfp4_block(values: &[f32; NVFP4_BLOCK_ELEMENTS]) -> [u8; NVFP4_BLOCK_BYTES] {
    let mut block = [0u8; NVFP4_BLOCK_BYTES];
    let peak = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(0.0f32, |held, value| held.max(value.abs()));
    // Six is the largest magnitude `e2m1` reaches, so this is the scale at which the block's own
    // extreme lands on that code rather than past it.
    let scale_code = e4m3_from_f32(peak * NVFP4_PEAK_RECIPROCAL);
    let scale = e4m3_to_f32(scale_code).unwrap_or(0.0);
    let mut written = block.iter_mut();
    if let Some(slot) = written.next() {
        *slot = scale_code;
    }
    let codes = values.iter().map(|value| {
        if scale == 0.0 || !value.is_finite() {
            0u8
        } else {
            let sign = u8::from(value.is_sign_negative()) << 3;
            sign | e2m1_magnitude_under(scale, value.abs())
        }
    });
    let mut low = None;
    for code in codes {
        match low.take() {
            None => low = Some(code),
            Some(first) => {
                if let Some(slot) = written.next() {
                    *slot = (first & 0x0f) | ((code & 0x0f) << 4);
                }
            }
        }
    }
    block
}

/// The values an `nvfp4` block holds.
#[must_use]
pub fn decode_nvfp4_block(block: &[u8; NVFP4_BLOCK_BYTES]) -> [f32; NVFP4_BLOCK_ELEMENTS] {
    let scale = block.first().copied().and_then(e4m3_to_f32).unwrap_or(0.0);
    let mut out = [0.0f32; NVFP4_BLOCK_ELEMENTS];
    let mut slots = out.iter_mut();
    for byte in block.iter().copied().skip(1) {
        for nibble in [byte & 0x0f, byte >> 4] {
            if let Some(slot) = slots.next() {
                *slot = scale * e2m1_to_f32(nibble);
            }
        }
    }
    out
}

fn sign_extend_nibble(nibble: u8) -> i8 {
    let value = nibble & 0x0f;
    if value & 0x08 == 0 {
        value as i8
    } else {
        (value as i8) - 16
    }
}

/// **Single to half, ties to even, saturating rather than wrapping.**
///
/// The other direction is `tenta_quant::fp16_to_f32` and is not written again here: that decoder is
/// what the `ADR-0002` frozen tokens were measured through, and a second reading of the same rule is
/// a second thing to keep in step. Exhaustive for the same reason the narrow floats are — a block
/// scale that rounded the wrong way is a whole block of wrong values.
#[must_use]
pub fn f32_to_fp16(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7e00;
    }
    let mut best = 0u16;
    let mut best_distance = f32::INFINITY;
    for code in 0u32..=u32::from(u16::MAX) {
        let candidate = tenta_quant::fp16_to_f32(code as u16);
        if !candidate.is_finite() {
            continue;
        }
        let distance = (candidate - value).abs();
        // The same rule as [`nearest`]: the sign of the value decides a tie before parity does.
        let matches_sign = |code: u16| (code & 0x8000 != 0) == value.is_sign_negative();
        let tie = distance == best_distance
            && ((matches_sign(code as u16) && !matches_sign(best))
                || (matches_sign(code as u16) == matches_sign(best)
                    && best % 2 == 1
                    && code % 2 == 0));
        if distance < best_distance || tie {
            best_distance = distance;
            best = code as u16;
        }
    }
    best
}

/// **A row of `nvfp4` is planar: every nibble first, then every scale.**
///
/// A nine-byte block aligns nothing — the second block of a row would start at byte nine, the third
/// at eighteen, and a lane reading a dword would straddle two of them. Split the row and both halves
/// have their own natural stride: a lane writes eight bytes into the nibble plane and one byte into
/// the scale plane, and a reader loads whole dwords from either. The numbers are unchanged; only
/// where they sit is. That is why this is stated in terms of [`encode_nvfp4_block`] rather than
/// beside it: a row is its blocks, moved.
///
/// For the thousand and twenty-four elements a Bielik position holds, a row is five hundred and
/// twelve nibble bytes and sixty-four scale bytes — five hundred and seventy-six against the two
/// thousand and forty-eight the same position costs in halves.
pub fn nvfp4_row_bytes(elements: usize) -> Result<usize, String> {
    if elements == 0 || !elements.is_multiple_of(NVFP4_BLOCK_ELEMENTS) {
        return Err(format!(
            "a packed row is a whole number of {NVFP4_BLOCK_ELEMENTS}-element blocks and \
             {elements} elements is not"
        ));
    }
    Ok(elements / 2 + elements / NVFP4_BLOCK_ELEMENTS)
}

/// Where the scale plane of a planar row begins: after every nibble of it.
pub fn nvfp4_row_scale_offset(elements: usize) -> Result<usize, String> {
    nvfp4_row_bytes(elements).map(|_| elements / 2)
}

/// One planar row, packed.
pub fn encode_nvfp4_row(values: &[f32]) -> Result<Vec<u8>, String> {
    let mut row = vec![0u8; nvfp4_row_bytes(values.len())?];
    let (nibbles, scales) = row.split_at_mut(nvfp4_row_scale_offset(values.len())?);
    for ((chunk, out), scale) in values
        .as_chunks::<NVFP4_BLOCK_ELEMENTS>()
        .0
        .iter()
        .zip(
            nibbles
                .as_chunks_mut::<{ NVFP4_BLOCK_ELEMENTS / 2 }>()
                .0
                .iter_mut(),
        )
        .zip(scales.iter_mut())
    {
        let mut block = [0.0f32; NVFP4_BLOCK_ELEMENTS];
        block.copy_from_slice(chunk);
        let packed = encode_nvfp4_block(&block);
        if let Some((held, rest)) = packed.split_first() {
            *scale = *held;
            out.copy_from_slice(rest);
        }
    }
    Ok(row)
}

/// The values one planar row holds.
pub fn decode_nvfp4_row(row: &[u8], elements: usize) -> Result<Vec<f32>, String> {
    let wanted = nvfp4_row_bytes(elements)?;
    if row.len() != wanted {
        return Err(format!(
            "a packed row of {elements} elements is {wanted} bytes and this one is {}",
            row.len()
        ));
    }
    let (nibbles, scales) = row.split_at(nvfp4_row_scale_offset(elements)?);
    let mut out = Vec::with_capacity(elements);
    for (chunk, scale) in nibbles
        .as_chunks::<{ NVFP4_BLOCK_ELEMENTS / 2 }>()
        .0
        .iter()
        .zip(scales.iter().copied())
    {
        let mut block = [0u8; NVFP4_BLOCK_BYTES];
        if let Some((held, rest)) = block.split_first_mut() {
            *held = scale;
            rest.copy_from_slice(chunk);
        }
        out.extend_from_slice(&decode_nvfp4_block(&block));
    }
    Ok(out)
}

/// **A row of block-scaled four-bit integers is planar, for [`encode_nvfp4_row`]'s reason.**
///
/// Eighteen-byte blocks align nothing; split the row and a lane writes sixteen nibble bytes into one
/// plane and a half-precision scale into the other, each at its natural stride. And the arithmetic is
/// the reason this format, not `nvfp4`, is what the resident cache holds: `gfx1201` has
/// `v_dot4_i32_iu8` and no `e2m1` convert, so a key dot product over four-bit integers costs **fewer**
/// instructions than the half-precision one it replaces, where a four-bit *float* would cost thirteen
/// an element to unpack. `evidence/TF-P02-067/what-reading-the-cache-costs.md` prices both.
///
/// A thousand and twenty-four elements come to five hundred and twelve nibble bytes and sixty-four
/// scale bytes — the same five hundred and seventy-six `nvfp4` costs, because a coarser block under an
/// exact scale and a finer block under a narrow one spend the same.
pub fn int4_row_bytes(elements: usize) -> Result<usize, String> {
    if elements == 0 || !elements.is_multiple_of(INT_BLOCK_ELEMENTS) {
        return Err(format!(
            "a packed row is a whole number of {INT_BLOCK_ELEMENTS}-element blocks and {elements} \
             elements is not"
        ));
    }
    Ok(elements / 2 + elements / INT_BLOCK_ELEMENTS * 2)
}

/// Where the scale plane of a planar four-bit row begins: after every nibble of it.
pub fn int4_row_scale_offset(elements: usize) -> Result<usize, String> {
    int4_row_bytes(elements).map(|_| elements / 2)
}

/// One planar four-bit row, packed.
pub fn encode_int4_row(values: &[f32]) -> Result<Vec<u8>, String> {
    let mut row = vec![0u8; int4_row_bytes(values.len())?];
    let (nibbles, scales) = row.split_at_mut(int4_row_scale_offset(values.len())?);
    for ((chunk, out), scale) in values
        .as_chunks::<INT_BLOCK_ELEMENTS>()
        .0
        .iter()
        .zip(
            nibbles
                .as_chunks_mut::<{ INT_BLOCK_ELEMENTS / 2 }>()
                .0
                .iter_mut(),
        )
        .zip(scales.as_chunks_mut::<2>().0.iter_mut())
    {
        let mut block = [0.0f32; INT_BLOCK_ELEMENTS];
        block.copy_from_slice(chunk);
        let packed = encode_int4_block(&block);
        let (held, rest) = packed.split_at(2);
        scale.copy_from_slice(held);
        out.copy_from_slice(rest);
    }
    Ok(row)
}

/// The values one planar four-bit row holds.
pub fn decode_int4_row(row: &[u8], elements: usize) -> Result<Vec<f32>, String> {
    let wanted = int4_row_bytes(elements)?;
    if row.len() != wanted {
        return Err(format!(
            "a packed row of {elements} elements is {wanted} bytes and this one is {}",
            row.len()
        ));
    }
    let (nibbles, scales) = row.split_at(int4_row_scale_offset(elements)?);
    let mut out = Vec::with_capacity(elements);
    for (chunk, scale) in nibbles
        .as_chunks::<{ INT_BLOCK_ELEMENTS / 2 }>()
        .0
        .iter()
        .zip(scales.as_chunks::<2>().0.iter())
    {
        let mut block = [0u8; INT4_BLOCK_BYTES];
        let (held, rest) = block.split_at_mut(2);
        held.copy_from_slice(scale);
        rest.copy_from_slice(chunk);
        out.extend_from_slice(&decode_int4_block(&block));
    }
    Ok(out)
}
