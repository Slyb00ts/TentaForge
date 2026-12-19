// =============================================================================
// File: half_products.rs
// Description: The drafters' one road for a Q8_0 product: the rows rounded to half and multiplied on the matrix unit,
//              read from the image's steps, at every row count (the review of 4c2748e3a, its H3, and the coordinator's
//              ruling of 2026-12-19 for the hybrid engine's drafter).
// Example: products.product(&stream, (&matrix, n, k), Arg::Ptr(&input), Arg::Ptr(&half), Arg::Ptr(&out), rows)?;
// =============================================================================

//! **A drafter row's product is the same bits alone and beside any other rows.** Every `Q8_0` product of NVIDIA's
//! drafters (the layered drafter of Gemma 4, Muse Glimmer and Qwen4-35B-A3B, and the hybrid engine's Qwen 3.8 27B DFlash 2
//! drafter) rounds its `f32` rows to half (`f32_to_f16_rows`) and runs `q8_step_gemm_f16`, or its wide twin where its grid
//! fills the card (`q8_gemm_f16::step_wide`, the same bits), over the matrix as the image holds it. Both drafters chose
//! a kernel by the pass's rows before (a small `f32` kernel up to 64 rows and another past them), so one seat's sixteen
//! draft rows and five seats' eighty computed the same row to other bits and could propose other drafts. A draft's
//! proposals are the only thing that reads these rows; the target decides what is kept, so a T=0 text does not move.

use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceView, Function, LoadedModule, Stream};
use crate::emitter::kernels::{encoder_flash, q8_gemm_f16};
use crate::engine::{EngineError, e, load_kernel, target_of};

type R<T> = Result<T, EngineError>;

/// **The kernels of a drafter's `Q8_0` products** ([`Self::product`]).
pub(crate) struct HalfProducts {
    /// `q8_step_gemm_f16`.
    q8_half: Function,
    /// `q8_step_gemm_f16_wide`: the products whose grid fills the card ([`q8_gemm_f16::step_wide`]), the same bits.
    q8_half_wide: Function,
    /// The card's multiprocessors, which [`q8_gemm_f16::step_wide`] reads.
    multiprocessors: u32,
    /// `f32_to_f16_rows`.
    to_half: Function,
}

impl HalfProducts {
    /// The kernels for `card`'s target, their modules kept in `keep`.
    ///
    /// # Errors
    /// An emitter or driver refusal.
    pub(crate) fn load(card: &Arc<Card>, keep: &mut Vec<Arc<LoadedModule>>) -> R<Self> {
        let t = target_of(card)?;
        Ok(Self {
            q8_half: load_kernel(card, e(q8_gemm_f16::q8_step_gemm_f16(t))?, keep)?,
            q8_half_wide: load_kernel(card, e(q8_gemm_f16::q8_step_gemm_f16_wide(t))?, keep)?,
            multiprocessors: card.info().multiprocessors,
            to_half: load_kernel(card, e(encoder_flash::f32_to_f16_rows(t))?, keep)?,
        })
    }

    /// `count` `f32` values of `input` rounded to half into `out`.
    ///
    /// # Errors
    /// A count no launch covers, or a driver refusal.
    pub(crate) fn to_half(
        &self,
        stream: &Stream,
        input: Arg<'_>,
        out: Arg<'_>,
        count: u32,
    ) -> R<()> {
        let c =
            encoder_flash::convert_launch_config(count).ok_or("the drafter's half rows launch")?;
        self.to_half.launch(
            c.grid,
            c.block,
            0,
            &[input, out, Arg::U32(count)],
            Some(stream),
        )?;
        Ok(())
    }

    /// **The product of `matrix`** (`n` rows of `k` columns, `Q8_0` steps as the image holds them) **over `rows` half
    /// rows of `input`**, into `out` (`f32`).
    ///
    /// # Errors
    /// A shape no launch covers, or a driver refusal.
    pub(crate) fn half_product(
        &self,
        stream: &Stream,
        (matrix, n, k): (&DeviceView<'_>, u32, u32),
        input: Arg<'_>,
        out: Arg<'_>,
        rows: u32,
    ) -> R<()> {
        let (kernel, g) = if q8_gemm_f16::step_wide(n, rows, self.multiprocessors) {
            (
                &self.q8_half_wide,
                q8_gemm_f16::f16_step_wide_launch_config(k, n, rows),
            )
        } else {
            (&self.q8_half, q8_gemm_f16::f16_launch_config(k, n, rows))
        };
        let g = g.ok_or("the drafter's half product launch")?;
        kernel.launch(
            g.grid,
            g.block,
            g.dynamic_shared_bytes,
            &[
                Arg::View(matrix),
                input,
                out,
                Arg::U32(k),
                Arg::U32(n),
                Arg::U32(rows),
            ],
            Some(stream),
        )?;
        Ok(())
    }

    /// **The product of `matrix` over `rows` `f32` rows of `input`**, into `out`: the rows rounded to half into `half`
    /// (at least [`half_rows_bytes`]`(rows, k)` bytes), then [`Self::half_product`]. The one road at every row count.
    ///
    /// # Errors
    /// As [`Self::to_half`] and [`Self::half_product`].
    pub(crate) fn product(
        &self,
        stream: &Stream,
        matrix: (&DeviceView<'_>, u32, u32),
        input: Arg<'_>,
        half: Arg<'_>,
        out: Arg<'_>,
        rows: u32,
    ) -> R<()> {
        self.to_half(stream, input, half, rows * matrix.2)?;
        self.half_product(stream, matrix, half, out, rows)
    }
}

/// The bytes of `rows` half rows of `columns`: what a product's `half` staging takes.
#[must_use]
pub(crate) const fn half_rows_bytes(rows: usize, columns: usize) -> usize {
    rows * columns * 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::Driver;
    use tenta_execution_artifact::{DFLASH_Q8_STEP_BYTES, dflash_q8_step_offset};

    /// A value in `[-1, 1)` from `seed` and `i`.
    fn value(seed: u64, i: usize) -> f32 {
        let mut x = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(i as u64)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 31;
        ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// The half bits of a finite `v` (round to nearest even), subnormals included.
    fn half_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mantissa = bits & 0x7f_ffff;
        if exponent >= 31 {
            return sign | 0x7c00;
        }
        if exponent <= 0 {
            if exponent < -10 {
                return sign;
            }
            let m = mantissa | 0x80_0000;
            let shift = (14 - exponent) as u32;
            let half = m >> shift;
            let rest = m & ((1 << shift) - 1);
            let midpoint = 1 << (shift - 1);
            let up = rest > midpoint || (rest == midpoint && half & 1 == 1);
            return sign | (half + u32::from(up)) as u16;
        }
        let half = ((exponent as u32) << 10) | (mantissa >> 13);
        let rest = mantissa & 0x1fff;
        let up = rest > 0x1000 || (rest == 0x1000 && half & 1 == 1);
        sign | (half + u32::from(up)) as u16
    }

    /// **A drafter row's product is its own bits whatever rows beside it** (the review of 4c2748e3a, its H3, and the
    /// hybrid engine's drafter, the coordinator's ruling of 2026-12-19): over `f32` rows, through [`HalfProducts::product`]
    /// (the rounding to half and the matrix unit, the wide kernel where the grid fills the card), one seat's sixteen draft
    /// rows are the first sixteen of five seats' eighty and of two hundred, and 130 rows the first 130 of 200, bit for
    /// bit, on a drafter's feed-forward shape, a selector's narrow one and a small odd one.
    ///
    /// **Mutation caught:** a kernel chosen by the rows whose order differs (the small `f32` kernel up to 64 rows), a
    /// rounding that reads another row, a wide grid whose bits are not the plain one's.
    #[test]
    #[ignore = "a GPU process: opens card 0"]
    fn a_drafter_rows_product_is_its_own_whatever_rows_beside_it() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let mut keep = Vec::new();
        let products = HalfProducts::load(&card, &mut keep).unwrap();
        let stream = card
            .create_stream(crate::driver::StreamKind::blocking())
            .unwrap();
        let upload = |bytes: &[u8]| {
            let buffer = card.alloc(bytes.len().max(16)).unwrap();
            buffer.write(bytes).unwrap();
            buffer
        };
        for (seed, (n, k)) in [
            (1_u64, (96_usize, 768_usize)),
            (2, (256, 5_120)),
            (3, (2_048, 5_120)),
        ] {
            let steps = k / 256;
            let mut image = vec![0_u8; n * steps * DFLASH_Q8_STEP_BYTES];
            for row in 0..n {
                for step in 0..steps {
                    let at = dflash_q8_step_offset(row, step, steps);
                    for block in 0..8 {
                        let i = (row * steps + step) * 8 + block;
                        let bits = half_bits(value(seed + 10, i) * 0.02).to_le_bytes();
                        image[at + 2 * block..at + 2 * block + 2].copy_from_slice(&bits);
                    }
                    for within in 0..256 {
                        let code = (value(seed + 11, row * k + step * 256 + within) * 127.0) as i8;
                        image[at + 16 + within] = (code as u8) ^ 0x80;
                    }
                }
            }
            let most = 200;
            let x: Vec<u8> = (0..most * k)
                .flat_map(|i| (value(seed + 12, i) * 3.0).to_le_bytes())
                .collect();
            let (image_buffer, x_buffer) = (upload(&image), upload(&x));
            let half = card.alloc(half_rows_bytes(most, k)).unwrap();
            let out = card.alloc(most * n * 4).unwrap();
            let matrix = image_buffer.view(0, image.len()).unwrap();
            let run = |rows: usize| -> Vec<u8> {
                out.write(&vec![0xff_u8; rows * n * 4]).unwrap();
                products
                    .product(
                        &stream,
                        (&matrix, n as u32, k as u32),
                        Arg::Ptr(&x_buffer),
                        Arg::Ptr(&half),
                        Arg::Ptr(&out),
                        rows as u32,
                    )
                    .unwrap();
                stream.synchronize().unwrap();
                let mut bytes = vec![0_u8; rows * n * 4];
                out.view(0, bytes.len()).unwrap().read(&mut bytes).unwrap();
                bytes
            };
            let (one, five, wide) = (run(16), run(80), run(most));
            assert!(
                one.as_chunks::<4>().0.iter().any(|w| *w != [0; 4]),
                "a product of zeros proves nothing"
            );
            assert_eq!(
                &five[..16 * n * 4],
                &one[..],
                "n {n} k {k}: 16 rows beside 80"
            );
            assert_eq!(
                &wide[..16 * n * 4],
                &one[..],
                "n {n} k {k}: 16 rows beside 200"
            );
            assert_eq!(
                &wide[..130 * n * 4],
                &run(130)[..],
                "n {n} k {k}: 130 rows beside 200"
            );
        }
    }
}
