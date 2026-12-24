// =============================================================================
// File: nano_cache.rs
// Description: Finite, unit-scale Nano sparse rows under ADR-0050.
// Example: let bytes = tenta_numerics::nano_cache::target_row(&[0.0; 640]);
// =============================================================================

//! Each row is K[256], V[256], then the normalized index[128]. Conversion
//! happens on private arrays so a rejected component never exposes a prefix.
//! These are the logical bytes before any device allocation padding.

use crate::nvfp4::{e4m3_value, shift_to_even};

fn narrow(value: f32) -> Option<u16> {
    let magnitude = value.abs().to_bits();
    // 65520 rounds to infinity. Reject NaNs and infinities by the same test.
    if magnitude >= 65520.0f32.to_bits() {
        return None;
    }
    let sign = ((value.to_bits() >> 16) & 0x8000) as u16;
    let exponent = magnitude >> 23;
    let fraction = magnitude & 0x7f_ffff;
    let payload = if exponent < 113 {
        // Subnormal units of 2^-24, including the tie to zero at 2^-25.
        shift_to_even(u64::from(0x80_0000 | fraction), 126 - exponent)
    } else {
        shift_to_even(u64::from(magnitude - (112 << 23)), 13)
    };
    Some(sign | payload as u16)
}

fn widen(half: u16) -> Option<f32> {
    let exponent = u32::from((half >> 10) & 31);
    let fraction = u32::from(half & 1023);
    let magnitude = match exponent {
        31 => return None,
        0 => fraction as f32 * (1.0 / 16_777_216.0),
        _ => f32::from_bits(((exponent + 112) << 23) | (fraction << 13)),
    };
    Some(if half & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    })
}

/// [`e4m3_byte`](crate::nvfp4::e4m3_byte) of a finite value's magnitude, with its sign: no branch, so a loop of it runs on
/// several values at once.
#[inline(always)]
fn finite_byte(value: f32) -> u8 {
    /// The least normal, and the number whose last binary place is the step below it, `2^-9`.
    const NORMAL: f32 = 1. / 64.;
    const STEPS: f32 = 16_384.;
    let magnitude = value.abs().min(448.);
    let bits = magnitude.to_bits();
    // To the nearest of the values with three bits behind the point, a tie to the even one.
    let normal = (bits + 0x7_ffff + ((bits >> 20) & 1)) >> 20;
    let steps = (magnitude + STEPS).to_bits() - STEPS.to_bits();
    let code = if magnitude < NORMAL {
        steps
    } else {
        normal.wrapping_sub(120 << 3)
    };
    code as u8 | ((value.to_bits() >> 24) & 0x80) as u8
}

fn pack(values: &[f32], bytes: &mut [u8]) -> Option<()> {
    for (&value, byte) in values.iter().zip(bytes) {
        *byte = finite_byte(value);
    }
    let finite = values
        .iter()
        .fold(true, |all, value| all & value.is_finite());
    finite.then_some(())
}

fn unpack(bytes: &[u8], values: &mut [f32]) -> Option<()> {
    for (&byte, value) in bytes.iter().zip(values) {
        *value = e4m3_value(byte);
        if !value.is_finite() {
            return None;
        }
    }
    Some(())
}

/// Encode one main-model sparse position as three E4M3 components.
#[must_use]
pub fn target_row(input: &[f32; 640]) -> Option<[u8; 640]> {
    let mut row = [0; 640];
    pack(input, &mut row)?;
    Some(row)
}

/// Restore one main-model sparse position, rejecting either E4M3 NaN.
#[must_use]
pub fn read_target(row: &[u8; 640]) -> Option<[f32; 640]> {
    let mut values = [0.; 640];
    unpack(row, &mut values)?;
    Some(values)
}

/// Encode native prediction KV as little-endian binary16 and its index as E4M3.
#[must_use]
pub fn mtp_row(input: &[f32; 640]) -> Option<[u8; 1152]> {
    let mut row = [0; 1152];
    let (keys_and_values, index) = input.split_at(512);
    let (kv, codes) = row.split_at_mut(1024);
    for (&value, code) in keys_and_values.iter().zip(kv.as_chunks_mut::<2>().0) {
        *code = narrow(value)?.to_le_bytes();
    }
    pack(index, codes)?;
    Some(row)
}

/// Restore a native prediction position, rejecting invalid codes in every component.
#[must_use]
pub fn read_mtp(row: &[u8; 1152]) -> Option<[f32; 640]> {
    let mut values = [0.; 640];
    let (keys_and_values, index) = values.split_at_mut(512);
    let (kv, codes) = row.split_at(1024);
    for (value, &code) in keys_and_values.iter_mut().zip(kv.as_chunks::<2>().0) {
        *value = widen(u16::from_le_bytes(code))?;
    }
    unpack(codes, index)?;
    Some(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_half_domain_and_every_rounding_boundary() {
        for code in 0..=u16::MAX {
            let Some(value) = widen(code) else {
                assert_eq!(code & 0x7c00, 0x7c00);
                continue;
            };
            assert!(value.is_finite());
            assert_eq!(narrow(value), Some(code));
        }
        for low in 0..0x7c00 {
            let left = widen(low).unwrap();
            let right = widen(low + 1).unwrap_or(65536.);
            let mid = (left + right) / 2.;
            for (x, expected) in [
                (mid.next_down(), low),
                (mid, low + (low & 1)),
                (mid.next_up(), low + 1),
            ] {
                assert_eq!(narrow(x), (expected < 0x7c00).then_some(expected));
                assert_eq!(narrow(-x), (expected < 0x7c00).then_some(expected | 0x8000));
            }
        }
    }

    /// The codes of a row are the shared definition's at every rounding boundary of E4M3 and its neighbours, and over a walk
    /// through all exponents.
    #[test]
    fn a_rows_bytes_are_the_definitions() {
        let check = |value: f32| {
            for value in [value, -value] {
                let sign = u8::from(value.is_sign_negative()) << 7;
                let byte = crate::nvfp4::e4m3_byte(value.abs()) | sign;
                assert_eq!(finite_byte(value), byte, "{value:e}");
            }
        };
        for code in 0..0x7e {
            let (low, high) = (e4m3_value(code), e4m3_value(code + 1));
            let middle = (low + high) / 2.;
            for value in [low, middle, high] {
                for near in [value.next_down().max(0.), value, value.next_up()] {
                    check(near);
                }
            }
        }
        (0..f32::INFINITY.to_bits())
            .step_by(4_099)
            .for_each(|bits| check(f32::from_bits(bits)));
    }

    #[test]
    fn sparse_components_distinguish_half_and_byte_and_keep_signed_zero() {
        let mut row = [-0.; 640];
        row[0] = 512.;
        row[511] = -65504.;
        row[512] = -512.;
        let target = target_row(&row).unwrap();
        let mtp = mtp_row(&row).unwrap();
        assert_eq!(&target[..2], &[0x7e, 0x80]);
        assert_eq!(&target[511..513], &[0xfe, 0xfe]);
        assert_eq!(&mtp[..4], &[0, 0x60, 0, 0x80]);
        assert_eq!(&mtp[1022..1025], &[0xff, 0xfb, 0xfe]);
        for (i, (a, b)) in read_target(&target)
            .unwrap()
            .into_iter()
            .zip(read_mtp(&mtp).unwrap())
            .enumerate()
        {
            assert_eq!(a.to_bits(), row[i].clamp(-448., 448.).to_bits());
            assert_eq!(b.to_bits(), if i < 512 { row[i] } else { a }.to_bits());
        }
    }

    #[test]
    fn invalid_components_never_publish_a_partial_row() {
        for at in [0, 255, 256, 511, 512, 639] {
            for v in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
                let mut row = [0.; 640];
                row[at] = v;
                assert!(target_row(&row).is_none());
                assert!(mtp_row(&row).is_none());
            }
            let mut target = [0; 640];
            target[at] = 0x7f;
            assert!(read_target(&target).is_none());
            let mut mtp = [0; 1152];
            mtp[if at < 512 { 2 * at + 1 } else { 512 + at }] = 0xff;
            assert!(read_mtp(&mtp).is_none());
        }
    }
}
