// =============================================================================
// File: encoder_int.rs
// Description: The CPU encoder product with Q8-quantised activations and integer dot products against the weights' own quantised codes (Q4_K, Q5_K, Q6_K and the resident Q8): deterministic, row-independent, tiled over weight rows like the exact f32 product.
// Example: product_int(&source, &weights, plane_first_row, width, columns, &activations, &mut outputs)?;
// =============================================================================

//! **What this path computes.** An input row is quantised once to `Q8` blocks: 256 values with one `f32` scale and sixteen sums of sixteen (for the K-quant
//! weights, the standard pairing) or 32 values with one scale (for the resident `Q8_0` weights). A weight block's codes and sub-block scales stay integers; the
//! dot of one block is `x_scale * (w_scale * sum_j(sc_j * sum(code * q)) - w_min * sum_j(mn_j * sum(q)))` with every inner sum an exact `i32`, and the blocks of
//! a row are added in ascending order in `f32`. Every output depends on its own weight row and its own input row alone, so the answer of a row is the same
//! alone, in any batch and in any tile, on every instruction set (integer sums are exact and the float steps are plain IEEE multiplies and adds, never fused).
//!
//! **Quality.** The quantisation of the activation is the only approximation beyond the weights' own: a relative error of about 1/254 of the block's largest
//! magnitude per value. The cosine guard against the exact path is in the tests and in the ADR-0050 amendment of 2026-11-03.

mod direct;
#[cfg(target_arch = "aarch64")]
mod dot;
#[cfg(target_arch = "aarch64")]
mod mm;

use crate::encoder_kernels::LeaseCapped as _;
use std::io;
use std::sync::{Mutex, PoisonError};

use tenta_cpu_simd::{Isa, SimdKernel, WorkerPool};
use tenta_execution_artifact::{INTERLEAVE_ROWS, ResidentMetadataSource};

use crate::encoder_weights::{KQuant, scale_and_minimum};

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

/// The encoder compute mode: the exact `f32` product, or this integer one (the default, ADR-0050 amendment of 2026-11-03). A load's
/// plan names it (`prompt-activation`: `f32` or `Q8` blocks; the operator's `--prompt-precision exact|q8`) and nothing else does: no
/// environment variable is a setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Compute {
    Exact,
    #[default]
    Int,
}

impl Compute {
    /// The mode a load computes in: what its plan chose, else the default.
    pub(crate) fn of_load(planned: Option<Self>) -> Self {
        planned.unwrap_or_default()
    }
}

/// **Re-laid Q8 weight tiles kept across requests** (ADR-0016 amendment of 2026-11-05, proposed): the microkernel's tile of a Q8 plane (`Packed`, 296 bytes for each 272-byte block,
/// 1.09x of the quantized plane) is built from the resident blocks once, on the first request that needs it, and read by every later one, instead of being unpacked and re-laid per
/// request (the cost of a short request on a Q8 encoder: 2.09x at 13 tokens measured). The cache belongs to one loaded model (its program holds it, keyed by its own weight arena), is bounded
/// by `capacity` bytes the model's begin RESERVED in the device's one ledger and the seal backed, never grows past it (a tile that does not fit is built per request as before), and is dropped with the
/// model. A tile is the bytes `Packed` builds either way, so no answer depends on whether it was cached.
#[cfg(target_arch = "x86_64")]
/// A prepared tile's place: the address of its weight plane, its first weight row, its width and its steps.
type TileKey = (usize, usize, usize, usize);

#[cfg(target_arch = "x86_64")]
pub(crate) struct PreparedWeights {
    tiles: Mutex<std::collections::HashMap<TileKey, std::sync::Arc<crate::encoder_gemm::Packed>>>,
    capacity: u64,
    held: std::sync::atomic::AtomicU64,
}

#[cfg(target_arch = "x86_64")]
impl PreparedWeights {
    /// A cache that may hold `capacity` bytes of tiles.
    pub(crate) fn new(capacity: u64) -> Self {
        Self {
            tiles: Mutex::new(std::collections::HashMap::new()),
            capacity,
            held: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// The bytes of tiles held now.
    #[cfg(test)]
    pub(crate) fn held(&self) -> u64 {
        self.held.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn get(&self, key: &TileKey) -> Option<std::sync::Arc<crate::encoder_gemm::Packed>> {
        self.tiles
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(key)
            .cloned()
    }

    /// Keeps `tile` under `key` when the capacity has room for it; the tile is returned either way.
    fn keep(
        &self,
        key: TileKey,
        tile: crate::encoder_gemm::Packed,
    ) -> std::sync::Arc<crate::encoder_gemm::Packed> {
        let bytes = tile.bytes();
        let tile = std::sync::Arc::new(tile);
        let mut tiles = self.tiles.lock().unwrap_or_else(PoisonError::into_inner);
        if !tiles.contains_key(&key)
            && self
                .held
                .load(std::sync::atomic::Ordering::Relaxed)
                .checked_add(bytes)
                .is_some_and(|total| total <= self.capacity)
        {
            self.held
                .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            tiles.insert(key, std::sync::Arc::clone(&tile));
        }
        tile
    }
}

/// **No prepared tiles exist off x86-64** (the tile is the AVX2 microkernel's): the model's cache is an empty marker there and its begin promises no tile.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) struct PreparedWeights;

#[cfg(not(target_arch = "x86_64"))]
impl PreparedWeights {
    pub(crate) fn new(_capacity: u64) -> Self {
        Self
    }
}

/// The quantisations of one input matrix, kept for the matrices that read the same input (Q, K and V; gate and up): an input is quantised once per format
/// however many matrices multiply it. A cache is made for one group of matrices over one input and dropped with it; it also remembers which input it holds
/// and quantises again if it is handed another.
#[derive(Default)]
pub(crate) struct ActivationCache {
    compute: Compute,
    input: (usize, usize, usize),
    held: Vec<(IntFormat, Activations)>,
    /// The loaded model's prepared Q8 tiles, when it has them.
    prepared: Option<std::sync::Arc<PreparedWeights>>,
}

impl ActivationCache {
    /// A cache for matrices computed in `compute`.
    pub(crate) fn new(compute: Compute, prepared: Option<std::sync::Arc<PreparedWeights>>) -> Self {
        Self {
            compute,
            prepared,
            ..Self::default()
        }
    }

    /// The loaded model's prepared Q8 tiles.
    pub(crate) fn prepared(&self) -> Option<&PreparedWeights> {
        self.prepared.as_deref()
    }

    /// A handle on the loaded model's prepared Q8 tiles, for a caller that goes on to borrow the cache for the quantisation.
    pub(crate) fn prepared_handle(&self) -> Option<std::sync::Arc<PreparedWeights>> {
        self.prepared.clone()
    }

    /// The mode the matrices of this group compute in.
    pub(crate) const fn compute(&self) -> Compute {
        self.compute
    }

    /// The quantisation already held for the group's input at `format`.
    pub(crate) fn held(&self, format: IntFormat) -> Option<&Activations> {
        self.held
            .iter()
            .find(|(held, _)| *held == format)
            .map(|(_, activations)| activations)
    }

    /// The quantisation of `inputs` (`rows` rows of `columns`) at `format`, made now or kept from an earlier matrix of the group.
    pub(crate) fn get(
        &mut self,
        inputs: &[f32],
        rows: usize,
        columns: usize,
        format: IntFormat,
    ) -> io::Result<&Activations> {
        let input = (inputs.as_ptr() as usize, inputs.len(), columns);
        if self.input != input {
            self.held.clear();
            self.input = input;
        }
        if let Some(at) = self.held.iter().position(|(held, _)| *held == format) {
            return Ok(&self.held[at].1);
        }
        let made = Activations::quantise(inputs, rows, columns, format)?;
        self.held.push((format, made));
        Ok(&self.held[self.held.len() - 1].1)
    }
}

/// Input rows quantised to `Q8` blocks of `block` values.
pub(crate) struct Activations {
    /// The format the rows were quantised for: the integer-matrix-multiply layout of the row pairs (aarch64) is per format class ([`IntFormat::layout`]), so a product over a
    /// plane of another class is refused on every architecture, not silently wrong on the ones that pair rows.
    pub(crate) format: IntFormat,
    pub(crate) block: usize,
    pub(crate) columns: usize,
    pub(crate) rows: usize,
    pub(crate) q: Vec<i8>,
    pub(crate) scale: Vec<f32>,
    /// Sums of sixteen consecutive codes (K-quant blocks only).
    pub(crate) sums: Vec<i32>,
    /// For `Q8` blocks (32 values): minus 128 times the block's code sum, the offset the unsigned-weight dot product of the VNNI body is started from (empty for every other format).
    #[cfg(target_arch = "x86_64")]
    pub(crate) offsets: Vec<i32>,
    /// The row-pair layout of the integer-matrix-multiply body (built only where the CPU has one).
    #[cfg(target_arch = "aarch64")]
    pairs: Option<mm::ActivationPairs>,
}

/// Quantises whole rows of `inputs` in blocks of `block` into `codes`, `scales` and the sums of sixteen.
#[inline(always)]
fn quantise_rows(
    inputs: &[f32],
    block: usize,
    codes: &mut [i8],
    scales: &mut [f32],
    sums: &mut [i32],
) -> io::Result<()> {
    for (index, (x, codes)) in inputs
        .chunks_exact(block)
        .zip(codes.chunks_exact_mut(block))
        .enumerate()
    {
        let largest = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        if !largest.is_finite() {
            return Err(invalid("CPU activation is nonfinite"));
        }
        if largest > 0.0 {
            let inverse = 127.0 / largest;
            for (code, &value) in codes.iter_mut().zip(x) {
                *code = (value * inverse).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
            scales[index] = largest / 127.0;
        }
        for (sum, sixteen) in sums[index * block / 16..(index + 1) * block / 16]
            .iter_mut()
            .zip(codes.as_chunks::<16>().0)
        {
            *sum = sixteen.iter().map(|&c| i32::from(c)).sum();
        }
    }
    Ok(())
}

/// **The activation quantiser as a kernel**: [`quantise_rows`] compiled with the level's vector instructions (the absolute maximum, the scaled round-to-nearest-even and the clamp
/// vectorise; `max` of non-NaN values is order-free and the rounding is the same one at every level), so the codes, scales and sums are the scalar loop's.
struct QuantiseRows<'a> {
    inputs: &'a [f32],
    block: usize,
    codes: &'a mut [i8],
    scales: &'a mut [f32],
    sums: &'a mut [i32],
}

impl SimdKernel for QuantiseRows<'_> {
    type Output = io::Result<()>;

    fn scalar(self) -> Self::Output {
        quantise_rows(self.inputs, self.block, self.codes, self.scales, self.sums)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, _token: tenta_cpu_simd::Avx2) -> Self::Output {
        quantise_rows(self.inputs, self.block, self.codes, self.scales, self.sums)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, _token: tenta_cpu_simd::Avx512) -> Self::Output {
        quantise_rows(self.inputs, self.block, self.codes, self.scales, self.sums)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, _token: tenta_cpu_simd::Neon) -> Self::Output {
        quantise_rows(self.inputs, self.block, self.codes, self.scales, self.sums)
    }
}

impl Activations {
    /// Quantises `rows` rows of `columns` values in blocks of `block` (256 or 32): the scale of a block is its largest magnitude over 127 and a code is the
    /// value over the scale rounded to nearest even, so the largest value of a block is code ±127 and an all-zero block has scale 0.
    pub(crate) fn quantise(
        inputs: &[f32],
        rows: usize,
        columns: usize,
        format: IntFormat,
    ) -> io::Result<Self> {
        let block = format.activation_block();
        if block == 0
            || columns == 0
            || !columns.is_multiple_of(block)
            || inputs.len() != rows * columns
        {
            return Err(invalid("CPU activation geometry"));
        }
        let blocks = rows * columns / block;
        let mut q = vec![0_i8; inputs.len()];
        let mut scale = vec![0.0_f32; blocks];
        let mut sums = vec![0_i32; inputs.len() / 16];
        // rows are independent: a few chunks of rows on the pool when there is enough to quantise
        let chunk_rows = if inputs.len() >= 1 << 16 {
            rows.div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 2)
                .max(1)
        } else {
            rows.max(1)
        };
        type Piece<'a> = (&'a mut [i8], &'a mut [f32], &'a mut [i32]);
        let pieces: Vec<Mutex<Piece<'_>>> = q
            .chunks_mut(chunk_rows * columns)
            .zip(scale.chunks_mut(chunk_rows * columns / block))
            .zip(sums.chunks_mut(chunk_rows * columns / 16))
            .map(|((q, scale), sums)| Mutex::new((q, scale, sums)))
            .collect();
        let failure: Mutex<Option<io::Error>> = Mutex::new(None);
        // read on this thread: the pool's tasks run at the kernel set of the call
        let isa = crate::encoder_kernels::kernel_isa();
        let task = |index: usize| {
            let Some(piece) = pieces.get(index) else {
                return;
            };
            let mut piece = piece.lock().unwrap_or_else(PoisonError::into_inner);
            let (codes, scales, sums) = &mut *piece;
            let first = index * chunk_rows * columns;
            let x = &inputs[first..(first + codes.len())];
            if let Err(error) = isa.dispatch(QuantiseRows {
                inputs: x,
                block,
                codes,
                scales,
                sums,
            }) {
                failure
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .get_or_insert(error);
            }
        };
        if pieces.len() <= 1 {
            for index in 0..pieces.len() {
                task(index);
            }
        } else {
            WorkerPool::global()
                .lease_for(
                    inputs
                        .len()
                        .saturating_mul(crate::encoder_kernels::ELEMENT_MACS),
                )
                .run(pieces.len(), &task);
        }
        drop(pieces);
        if let Some(error) = failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
            return Err(error);
        }
        #[allow(unused_mut)]
        let mut this = Self {
            format,
            block,
            columns,
            rows,
            q,
            scale,
            #[cfg(target_arch = "x86_64")]
            offsets: if block == 32 {
                sums.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| -128 * (pair[0] + pair[1]))
                    .collect()
            } else {
                Vec::new()
            },
            sums,
            #[cfg(target_arch = "aarch64")]
            pairs: None,
        };
        #[cfg(target_arch = "aarch64")]
        if isa.neon_mm().is_some() {
            this.pairs = Some(mm::ActivationPairs::new(&this, format));
        }
        Ok(this)
    }
}

/// **The weight tile's unpack** (`count` output rows of `steps` blocks): every block into its codes and its integers, in one dispatched call so the byte loops of
/// [`unpack`] are compiled with the level's vector instructions. The integers are the scalar unpack's at every level.
struct UnpackTile<'a> {
    format: IntFormat,
    /// The plane's blocks are the file's `Q4_0` ([`unpack_q4_0`]), each 256-column step answered as a resident `Q8` step.
    q4_0: bool,
    raw: bool,
    plane: &'a [u8],
    first_row: usize,
    count: usize,
    steps: usize,
    step_bytes: usize,
    codes: &'a mut [i8],
    metas: &'a mut [Meta],
}

impl UnpackTile<'_> {
    /// Unpacks every block of the tile by the scalar definition ([`unpack`]).
    #[inline(always)]
    fn run(self) -> io::Result<()> {
        if self.q4_0 {
            return self.run_by(|_, block, codes, meta| unpack_q4_0(block, codes, meta));
        }
        self.run_by(unpack)
    }

    /// Unpacks every block of the tile by `block`, a function that answers [`unpack`]'s codes and [`Meta`] bit for bit.
    #[inline(always)]
    fn run_by(
        self,
        block: impl Fn(IntFormat, &[u8], &mut [i8], &mut Meta) -> io::Result<()>,
    ) -> io::Result<()> {
        for output in 0..self.count {
            let row = self.first_row + output;
            for step in 0..self.steps {
                let at = if self.raw {
                    (row * self.steps + step) * self.step_bytes
                } else {
                    ((row / INTERLEAVE_ROWS) * self.steps * INTERLEAVE_ROWS
                        + step * INTERLEAVE_ROWS
                        + row % INTERLEAVE_ROWS)
                        * self.step_bytes
                };
                let slot = output * self.steps + step;
                block(
                    self.format,
                    self.plane
                        .get(at..at + self.step_bytes)
                        .ok_or_else(|| invalid("CPU resident block extent"))?,
                    self.codes
                        .get_mut(slot * 256..slot * 256 + 256)
                        .ok_or_else(|| invalid("CPU unpacked code extent"))?,
                    self.metas
                        .get_mut(slot)
                        .ok_or_else(|| invalid("CPU unpacked meta extent"))?,
                )?;
            }
        }
        Ok(())
    }
}

impl SimdKernel for UnpackTile<'_> {
    type Output = io::Result<()>;

    fn scalar(self) -> Self::Output {
        self.run()
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, _token: tenta_cpu_simd::Avx2) -> Self::Output {
        self.run()
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, _token: tenta_cpu_simd::Avx512) -> Self::Output {
        self.run()
    }

    /// A resident `Q8` block by [`unpack_q8_neon`]; every other format (and a `Q4_0` plane) by the scalar definition.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: tenta_cpu_simd::Neon) -> Self::Output {
        if self.q4_0 {
            return self.run();
        }
        self.run_by(|format, block, codes, meta| match format {
            IntFormat::Q8 => unpack_q8_neon(token, block, codes, meta),
            _ => unpack(format, block, codes, meta),
        })
    }
}

/// **A resident `Q8` block unpacked with Advanced SIMD**, bit for bit [`unpack`]'s `Q8` arm: the eight sub-block scales
/// widened by `FCVTL`/`FCVTL2` ([`tenta_cpu_simd::Neon::f32x8_from_f16`], every finite half to the `f32` of its value) and
/// refused where any is not finite, the 256 offset-binary codes flipped to signed sixteen at a time by `EOR`
/// ([`tenta_cpu_simd::Neon::flip_high_bits16`]). The scalar body spends about five times Q6_K's unpack on these bytes
/// (`evidence/TF-P02-104/cpu-neon-q8-unpack-gb10-20261126.md`). Held by
/// `tests::the_neon_q8_unpack_answers_the_scalar_bytes_at_every_kernel_set`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn unpack_q8_neon(
    token: tenta_cpu_simd::Neon,
    block: &[u8],
    codes: &mut [i8],
    meta: &mut Meta,
) -> io::Result<()> {
    let (Some(scales), Some(stored), Some(codes)) =
        (block.get(..16), block.get(16..272), codes.get_mut(..256))
    else {
        return Err(invalid("CPU Q8 block extent"));
    };
    let mut halves = [0_u16; 8];
    for (half, bytes) in halves.iter_mut().zip(scales.as_chunks::<2>().0) {
        *half = u16::from_le_bytes(*bytes);
    }
    let (low, high) = token.f32x8_from_f16(&halves);
    let (low, high) = (low.to_array(), high.to_array());
    if low.iter().chain(&high).any(|scale| !scale.is_finite()) {
        return Err(invalid("CPU Q8 scale is nonfinite"));
    }
    meta.q8[..4].copy_from_slice(&low);
    meta.q8[4..].copy_from_slice(&high);
    for (out, run) in codes
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(stored.as_chunks::<16>().0)
    {
        *out = token.flip_high_bits16(run);
    }
    Ok(())
}

/// One weight block's integers: codes, sub-block scales and minima, and the float scales.
#[derive(Clone, Copy)]
pub(crate) struct Meta {
    pub(crate) d: f32,
    pub(crate) dmin: f32,
    pub(crate) sc: [i32; 16],
    pub(crate) mn: [i32; 8],
    /// `Q8_0` sub-block scales (resident Q8 only).
    pub(crate) q8: [f32; 8],
}

const EMPTY: Meta = Meta {
    d: 0.0,
    dmin: 0.0,
    sc: [0; 16],
    mn: [0; 8],
    q8: [0.0; 8],
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IntFormat {
    Q4,
    Q5,
    Q6,
    Q8,
}

impl IntFormat {
    /// The class of activation layout this format reads: `Q4_K` and `Q5_K` share one, `Q6_K` and `Q8_0` have their own.
    pub(crate) fn layout(self) -> u8 {
        match self {
            Self::Q4 | Self::Q5 => 0,
            Self::Q6 => 1,
            Self::Q8 => 2,
        }
    }

    /// The activation block this weight format is paired with.
    pub(crate) fn activation_block(self) -> usize {
        if self == Self::Q8 { 32 } else { 256 }
    }
}

/// The weight format of a resident source the integer path computes, else `None` (the affine layout stays on the exact path).
pub(crate) fn format_of(source: &ResidentMetadataSource) -> Option<IntFormat> {
    format_of_encoding(source.destination_encoding)
}

/// The integer format of a resident destination encoding, else `None` (the exact path).
pub(crate) fn format_of_encoding(encoding: u32) -> Option<IntFormat> {
    match encoding {
        3 | 7 => Some(IntFormat::Q4),
        4 | 8 => Some(IntFormat::Q6),
        tenta_core_types::encoding_code::Q5_K_RESIDENT => Some(IntFormat::Q5),
        6 => Some(IntFormat::Q8),
        _ => None,
    }
}

fn half(block: &[u8], at: usize) -> f32 {
    tenta_quant::fp16_to_f32(u16::from_le_bytes([block[at], block[at + 1]]))
}

/// Unpacks one 256-column block into `codes` (signed codes) and its [`Meta`].
#[inline(always)]
fn unpack(format: IntFormat, block: &[u8], codes: &mut [i8], meta: &mut Meta) -> io::Result<()> {
    match format {
        IntFormat::Q4 | IntFormat::Q5 => {
            let (d, dmin) = (half(block, 0), half(block, 2));
            if !d.is_finite() || !dmin.is_finite() {
                return Err(invalid("CPU K-quant scale is nonfinite"));
            }
            let packed = &block[4..16];
            let (high, bytes) = if format == IntFormat::Q5 {
                (&block[16..48], &block[48..176])
            } else {
                (&block[0..0], &block[16..144])
            };
            for group in 0..4 {
                for (half_index, shift) in [(0, 0), (1, 4)] {
                    let sub = 2 * group + half_index;
                    let (sc, mn) = scale_and_minimum(packed, sub);
                    meta.sc[sub] = i32::from(sc);
                    meta.mn[sub] = i32::from(mn);
                    // byte operations on whole 32-lane rows, no branch: the compiler turns this into a handful of vector instructions
                    let bit = (2 * group + half_index) as u32;
                    let source: &[u8; 32] = bytes[group * 32..group * 32 + 32]
                        .first_chunk()
                        .ok_or_else(|| invalid("CPU K-quant block geometry"))?;
                    let target: &mut [i8; 32] = codes
                        [group * 64 + half_index * 32..group * 64 + half_index * 32 + 32]
                        .first_chunk_mut()
                        .ok_or_else(|| invalid("CPU K-quant code geometry"))?;
                    if format == IntFormat::Q5 {
                        let extra: &[u8; 32] = high
                            .first_chunk()
                            .ok_or_else(|| invalid("CPU Q5_K high bits"))?;
                        for lane in 0..32 {
                            target[lane] = (((source[lane] >> shift) & 0x0f)
                                | (((extra[lane] >> bit) & 1) << 4))
                                as i8;
                        }
                    } else {
                        for lane in 0..32 {
                            target[lane] = ((source[lane] >> shift) & 0x0f) as i8;
                        }
                    }
                }
            }
            meta.d = d;
            meta.dmin = dmin;
        }
        IntFormat::Q6 => {
            let d = half(block, 208);
            if !d.is_finite() {
                return Err(invalid("CPU K-quant scale is nonfinite"));
            }
            let (low, high, scales) = (&block[0..128], &block[128..192], &block[192..208]);
            for half_index in 0..2 {
                for lane in 0..32 {
                    let (ql, ql2, qh) = (
                        low[half_index * 64 + lane],
                        low[half_index * 64 + lane + 32],
                        high[half_index * 32 + lane],
                    );
                    let base = half_index * 128;
                    // the codes stay unsigned (0..63, the value plus 32): the dot subtracts 32 times the activation sums, so the byte product has an unsigned operand
                    codes[base + lane] = ((ql & 0x0f) | ((qh & 3) << 4)) as i8;
                    codes[base + lane + 32] = ((ql2 & 0x0f) | (((qh >> 2) & 3) << 4)) as i8;
                    codes[base + lane + 64] = ((ql >> 4) | (((qh >> 4) & 3) << 4)) as i8;
                    codes[base + lane + 96] = ((ql2 >> 4) | (((qh >> 6) & 3) << 4)) as i8;
                }
            }
            for (slot, &scale) in meta.sc.iter_mut().zip(scales) {
                *slot = i32::from(scale as i8);
            }
            meta.d = d;
        }
        IntFormat::Q8 => {
            for sub in 0..8 {
                let scale = half(block, sub * 2);
                if !scale.is_finite() {
                    return Err(invalid("CPU Q8 scale is nonfinite"));
                }
                meta.q8[sub] = scale;
                for lane in 0..32 {
                    codes[sub * 32 + lane] = (block[16 + sub * 32 + lane] ^ 0x80) as i8;
                }
            }
        }
    }
    Ok(())
}

/// **Eight of the file's `Q4_0` blocks (256 columns, 144 bytes) unpacked as one resident `Q8` step**: block `b`'s
/// half-precision scale is the step's sub-block scale `b`, and its 32 codes are the low nibbles of its sixteen bytes, then
/// the high nibbles, each less eight (`-8 ..= 7`), so the `Q8` dot computes `d · Σ (q − 8) · x` exactly as the file means it
/// (ggml's `dequantize_row_q4_0`). Every later body (the dot, the tiles, the microkernels) is the resident `Q8`'s.
#[inline(always)]
fn unpack_q4_0(block: &[u8], codes: &mut [i8], meta: &mut Meta) -> io::Result<()> {
    if block.len() != Q4_0_STEP_BYTES || codes.len() < 256 {
        return Err(invalid("CPU Q4_0 block extent"));
    }
    for (sub, (stored, out)) in block
        .as_chunks::<18>()
        .0
        .iter()
        .zip(codes.as_chunks_mut::<32>().0)
        .enumerate()
    {
        let scale = half(stored.as_slice(), 0);
        if !scale.is_finite() {
            return Err(invalid("CPU Q4_0 scale is nonfinite"));
        }
        meta.q8[sub] = scale;
        for (lane, byte) in stored[2..18].iter().enumerate() {
            out[lane] = (byte & 0x0f) as i8 - 8;
            out[lane + 16] = (byte >> 4) as i8 - 8;
        }
    }
    Ok(())
}

/// The bytes of one 256-column step of a `Q4_0` plane: eight 18-byte blocks.
pub(crate) const Q4_0_STEP_BYTES: usize = 144;

/// Sum of `a[i] * b[i]` in `i32`.
#[inline(always)]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}

/// The dot of one weight block with the same-position activation block(s): see the module comment.
#[inline(always)]
fn block_dot(
    format: IntFormat,
    codes: &[i8],
    meta: &Meta,
    x: &Activations,
    row: usize,
    step: usize,
) -> f32 {
    let steps = x.columns / 256;
    match format {
        IntFormat::Q4 | IntFormat::Q5 => {
            let base = row * x.columns + step * 256;
            let q = &x.q[base..base + 256];
            let sums = &x.sums[base / 16..base / 16 + 16];
            let (mut isum, mut msum) = (0_i32, 0_i32);
            for sub in 0..8 {
                isum += meta.sc[sub]
                    * dot_i8(&codes[sub * 32..sub * 32 + 32], &q[sub * 32..sub * 32 + 32]);
                msum += meta.mn[sub] * (sums[2 * sub] + sums[2 * sub + 1]);
            }
            let scale = x.scale[row * steps + step];
            scale * (meta.d * isum as f32 - meta.dmin * msum as f32)
        }
        IntFormat::Q6 => {
            let base = row * x.columns + step * 256;
            let q = &x.q[base..base + 256];
            let sums = &x.sums[base / 16..base / 16 + 16];
            let mut isum = 0_i32;
            for sub in 0..16 {
                isum += meta.sc[sub]
                    * (dot_i8(&codes[sub * 16..sub * 16 + 16], &q[sub * 16..sub * 16 + 16])
                        - 32 * sums[sub]);
            }
            x.scale[row * steps + step] * (meta.d * isum as f32)
        }
        IntFormat::Q8 => {
            let base = row * x.columns + step * 256;
            let mut total = 0.0_f32;
            for sub in 0..8 {
                let s = dot_i8(
                    &codes[sub * 32..sub * 32 + 32],
                    &x.q[base + sub * 32..base + sub * 32 + 32],
                );
                total += meta.q8[sub]
                    * x.scale[(row * x.columns + step * 256 + sub * 32) / 32]
                    * s as f32;
            }
            total
        }
    }
}

/// The byte dot product an x86 body sums with: `VPMADDUBSW` plus `VPMADDWD` at AVX2, one `VPDPBUSD` with `AVX512_VNNI`; the same integers.
#[cfg(target_arch = "x86_64")]
trait ByteDot: Copy {
    fn lanes(self) -> tenta_cpu_simd::Avx2;
    fn dot(
        self,
        u: tenta_cpu_simd::x86::U8x32,
        s: tenta_cpu_simd::x86::I8x32,
    ) -> tenta_cpu_simd::x86::I32x8;
    /// **The output-lane microkernel over a re-laid weight tile**, by this body's byte multiply-add (`VPMADDUBSW` at AVX2, `VPDPBUSD` with `AVX512_VNNI`): the same answers.
    fn gemm(
        self,
        packed: &crate::encoder_gemm::Packed,
        x: &Activations,
        row0: usize,
        row1: usize,
        count: usize,
        answers: &mut [f32],
    );
    /// [`Self::dot`] with lanes 0..4 multiplied by `low` and lanes 4..8 by `high` (exact integers either way).
    fn dot_scaled(
        self,
        u: tenta_cpu_simd::x86::U8x32,
        s: tenta_cpu_simd::x86::I8x32,
        low: i32,
        high: i32,
    ) -> tenta_cpu_simd::x86::I32x8;
}

#[cfg(target_arch = "x86_64")]
impl ByteDot for tenta_cpu_simd::Avx2 {
    #[inline(always)]
    fn lanes(self) -> tenta_cpu_simd::Avx2 {
        self
    }
    #[inline(always)]
    fn gemm(
        self,
        packed: &crate::encoder_gemm::Packed,
        x: &Activations,
        row0: usize,
        row1: usize,
        count: usize,
        answers: &mut [f32],
    ) {
        crate::encoder_gemm::gemm_tile(self, packed, x, row0, row1, count, answers);
    }
    #[inline(always)]
    fn dot(
        self,
        u: tenta_cpu_simd::x86::U8x32,
        s: tenta_cpu_simd::x86::I8x32,
    ) -> tenta_cpu_simd::x86::I32x8 {
        self.dot_u8_i8(u, s)
    }
    #[inline(always)]
    fn dot_scaled(
        self,
        u: tenta_cpu_simd::x86::U8x32,
        s: tenta_cpu_simd::x86::I8x32,
        low: i32,
        high: i32,
    ) -> tenta_cpu_simd::x86::I32x8 {
        // the scales are at most 127 in magnitude (a K-quant sub-block scale)
        self.dot_u8_i8_scaled(u, s, low as i16, high as i16)
    }
}

#[cfg(target_arch = "x86_64")]
impl ByteDot for tenta_cpu_simd::Avx512Vnni {
    #[inline(always)]
    fn lanes(self) -> tenta_cpu_simd::Avx2 {
        self.avx2()
    }
    #[inline(always)]
    fn gemm(
        self,
        packed: &crate::encoder_gemm::Packed,
        x: &Activations,
        row0: usize,
        row1: usize,
        count: usize,
        answers: &mut [f32],
    ) {
        crate::encoder_gemm::gemm_tile_vnni(self, packed, x, row0, row1, count, answers);
    }
    #[inline(always)]
    fn dot(
        self,
        u: tenta_cpu_simd::x86::U8x32,
        s: tenta_cpu_simd::x86::I8x32,
    ) -> tenta_cpu_simd::x86::I32x8 {
        self.dot_u8_i8(u, s)
    }
    #[inline(always)]
    fn dot_scaled(
        self,
        u: tenta_cpu_simd::x86::U8x32,
        s: tenta_cpu_simd::x86::I8x32,
        low: i32,
        high: i32,
    ) -> tenta_cpu_simd::x86::I32x8 {
        let lanes = self.avx2();
        self.dot_u8_i8(u, s)
            .mul_lo(lanes.i32x8_load(&[low, low, low, low, high, high, high, high]))
    }
}

/// The x86 form of [`block_dot`] for the K-quant formats: the same integers, summed by byte multiply-adds (`VPMADDUBSW` then `VPMADDWD` against the sub-block scales, or
/// `VPDPBUSD` where the CPU has it) with the weight code as the unsigned operand. **Every operand is a whole-block array** (the caller converts a chunk once), so no index is
/// checked inside the loop and the block is a straight line of loads, byte products and adds.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn block_dot_k_quant(
    bytes_dot: impl ByteDot,
    format: IntFormat,
    codes: &[i8; 256],
    meta: &Meta,
    q: &[i8; 256],
    sums: &[i32; 16],
    scale: f32,
) -> f32 {
    let lanes = bytes_dot.lanes();
    let bytes = |at: usize| -> &[i8; 32] { q[at..at + 32].first_chunk::<32>().unwrap_or(&[0; 32]) };
    let weights =
        |at: usize| -> &[i8; 32] { codes[at..at + 32].first_chunk::<32>().unwrap_or(&[0; 32]) };
    if format == IntFormat::Q6 {
        let mut acc = lanes.i32x8_splat(0);
        let mut offset = 0_i32;
        for pair in 0..8 {
            let (a, b) = (meta.sc[2 * pair], meta.sc[2 * pair + 1]);
            acc = acc
                + bytes_dot.dot_scaled(
                    lanes.u8x32_load_bits(weights(pair * 32)),
                    lanes.i8x32_load(bytes(pair * 32)),
                    a,
                    b,
                );
            offset += a * sums[2 * pair] + b * sums[2 * pair + 1];
        }
        scale * (meta.d * (acc.horizontal_sum() - 32 * offset) as f32)
    } else {
        let mut acc = lanes.i32x8_splat(0);
        let mut msum = 0_i32;
        for sub in 0..8 {
            acc = acc
                + bytes_dot.dot_scaled(
                    lanes.u8x32_load_bits(weights(sub * 32)),
                    lanes.i8x32_load(bytes(sub * 32)),
                    meta.sc[sub],
                    meta.sc[sub],
                );
            msum += meta.mn[sub] * (sums[2 * sub] + sums[2 * sub + 1]);
        }
        scale * (meta.d * acc.horizontal_sum() as f32 - meta.dmin * msum as f32)
    }
}

/// The x86 form of [`block_dot`] for `Q8_0` steps: eight 32-value dots, each scaled in `f32` by its own weight and activation scale and added in ascending order.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn block_dot_q8(
    bytes_dot: impl ByteDot,
    codes: &[i8; 256],
    meta: &Meta,
    q: &[i8; 256],
    scales: &[f32; 8],
) -> f32 {
    let lanes = bytes_dot.lanes();
    let mut total = 0.0_f32;
    for sub in 0..8 {
        let w = lanes.i8x32_load(
            codes[sub * 32..sub * 32 + 32]
                .first_chunk::<32>()
                .unwrap_or(&[0; 32]),
        );
        let xs = lanes.i8x32_load(
            q[sub * 32..sub * 32 + 32]
                .first_chunk::<32>()
                .unwrap_or(&[0; 32]),
        );
        let dot = bytes_dot.dot(w.magnitude(), xs.sign_by(w)).horizontal_sum();
        total += meta.q8[sub] * scales[sub] * dot as f32;
    }
    total
}

/// The NEON form of [`block_dot`]: the same integers, summed by `SDOT` (or its widening-multiply equivalent) over sixteen signed bytes at a time. The weight codes are
/// already signed bytes (K-quant codes are 0..=31 or 0..=63, resident Q8 is -128..=127), so no sign trick is needed and the sums need no bound.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn block_dot_neon<T: tenta_cpu_simd::neon::ByteDot>(
    token: T,
    format: IntFormat,
    codes: &[i8],
    meta: &Meta,
    x: &Activations,
    row: usize,
    step: usize,
) -> f32 {
    let steps = x.columns / 256;
    let base = row * x.columns + step * 256;
    let q = &x.q[base..base + 256];
    const ZERO: [i8; 16] = [0; 16];
    let bytes = |at: usize| -> &[i8; 16] { q[at..at + 16].first_chunk::<16>().unwrap_or(&ZERO) };
    let weights =
        |at: usize| -> &[i8; 16] { codes[at..at + 16].first_chunk::<16>().unwrap_or(&ZERO) };
    let load_w = |at: usize| token.i8x16_load(weights(at));
    let load_x = |at: usize| token.i8x16_load(bytes(at));
    let zero = token.i32x4_splat(0);
    match format {
        IntFormat::Q4 | IntFormat::Q5 => {
            let sums = &x.sums[base / 16..base / 16 + 16];
            let mut acc = zero;
            let mut msum = 0_i32;
            for sub in 0..8 {
                let at = sub * 32;
                let dot = token.dot_acc(zero, load_w(at), load_x(at));
                let dot = token.dot_acc(dot, load_w(at + 16), load_x(at + 16));
                acc = acc + dot.mul_lo(token.i32x4_splat(meta.sc[sub]));
                msum += meta.mn[sub] * (sums[2 * sub] + sums[2 * sub + 1]);
            }
            let isum = acc.horizontal_sum();
            x.scale[row * steps + step] * (meta.d * isum as f32 - meta.dmin * msum as f32)
        }
        IntFormat::Q6 => {
            let sums = &x.sums[base / 16..base / 16 + 16];
            let mut acc = zero;
            let mut offset = 0_i32;
            for (sub, &sum) in sums.iter().enumerate() {
                let dot = token.dot_acc(zero, load_w(sub * 16), load_x(sub * 16));
                acc = acc + dot.mul_lo(token.i32x4_splat(meta.sc[sub]));
                offset += meta.sc[sub] * sum;
            }
            x.scale[row * steps + step] * (meta.d * (acc.horizontal_sum() - 32 * offset) as f32)
        }
        IntFormat::Q8 => {
            let mut total = 0.0_f32;
            for (sub, q8) in meta.q8.iter().enumerate().take(8) {
                let at = sub * 32;
                let dot = token.dot_acc(zero, load_w(at), load_x(at));
                let dot = token.dot_acc(dot, load_w(at + 16), load_x(at + 16));
                total += *q8 * x.scale[(base + at) / 32] * dot.horizontal_sum() as f32;
            }
            total
        }
    }
}

/// One task's work: a few weight rows against every input row, as a kernel so the integer loops are compiled with the level's instructions.
struct Tile<'a> {
    format: IntFormat,
    codes: &'a [i8],
    metas: &'a [Meta],
    x: &'a Activations,
    steps: usize,
    count: usize,
    answers: &'a mut [f32],
    row0: usize,
    row1: usize,
    /// The weight tile re-laid for the output-lane microkernel (x86, where the CPU has AVX2).
    #[cfg(target_arch = "x86_64")]
    packed: Option<&'a crate::encoder_gemm::Packed>,
    /// The output-octet layout of the integer-matrix-multiply body.
    #[cfg(target_arch = "aarch64")]
    octets: Option<&'a mm::WeightOctets>,
    /// The output-lane layout of the byte-dot-product body (a CPU without the integer matrix multiply).
    #[cfg(target_arch = "aarch64")]
    lanes: Option<&'a dot::WeightLanes>,
}

impl Tile<'_> {
    /// **The x86 bodies**: the output-lane microkernel over the re-laid weight tile where there is one, else the streaming dots (`bytes_dot`).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn gemm_or_rows(self, bytes_dot: impl ByteDot) {
        match self.packed {
            Some(packed) => bytes_dot.gemm(
                packed,
                self.x,
                self.row0,
                self.row1,
                self.count,
                self.answers,
            ),
            None => self.run_rows(bytes_dot),
        }
    }

    /// **[`Self::run`] for the x86 bodies, streaming**: for each row and output the weight blocks, their integers and the activation row's blocks, sums and scales are walked
    /// together as chunk iterators (no per-block index arithmetic or bounds check), and the blocks of an output are added in ascending order, so the answers are `run`'s bits.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn run_rows(self, bytes_dot: impl ByteDot) {
        let (steps, columns) = (self.steps, self.x.columns);
        let q8 = self.format == IntFormat::Q8;
        for row in self.row0..self.row1 {
            let xq = &self.x.q[row * columns..(row + 1) * columns];
            let xsums = if q8 {
                &[][..]
            } else {
                &self.x.sums[row * columns / 16..(row + 1) * columns / 16]
            };
            let xscale =
                &self.x.scale[row * (columns / self.x.block)..(row + 1) * (columns / self.x.block)];
            for output in 0..self.count {
                let codes = &self.codes[output * steps * 256..(output + 1) * steps * 256];
                let metas = &self.metas[output * steps..(output + 1) * steps];
                let mut total = 0.0_f32;
                if q8 {
                    for (((block, meta), activation), scales) in codes
                        .as_chunks::<256>()
                        .0
                        .iter()
                        .zip(metas)
                        .zip(xq.as_chunks::<256>().0.iter())
                        .zip(xscale.as_chunks::<8>().0.iter())
                    {
                        total += block_dot_q8(bytes_dot, block, meta, activation, scales);
                    }
                } else {
                    for ((((block, meta), activation), sums), scale) in codes
                        .as_chunks::<256>()
                        .0
                        .iter()
                        .zip(metas)
                        .zip(xq.as_chunks::<256>().0.iter())
                        .zip(xsums.as_chunks::<16>().0.iter())
                        .zip(xscale)
                    {
                        total += block_dot_k_quant(
                            bytes_dot,
                            self.format,
                            block,
                            meta,
                            activation,
                            sums,
                            *scale,
                        );
                    }
                }
                self.answers[(row - self.row0) * self.count + output] = total;
            }
        }
    }

    /// Every (row, output) pair of the tile, each answered by `dot` for one block and added in ascending block order.
    ///
    /// **The closure a vector body passes must be `#[inline(always)]`**: a closure is its own function, compiled without the entry's target features, so a body that is
    /// not folded into `run` calls every intrinsic out of line (measured 2026-11-03: a 100-word jina request 315 ms inlined, 3,248 ms not).
    #[inline(always)]
    fn run(self, dot: impl Fn(IntFormat, &[i8], &Meta, &Activations, usize, usize) -> f32) {
        for row in self.row0..self.row1 {
            for output in 0..self.count {
                let mut total = 0.0_f32;
                for step in 0..self.steps {
                    let at = output * self.steps + step;
                    let (codes, meta) = (&self.codes[at * 256..at * 256 + 256], &self.metas[at]);
                    total += dot(self.format, codes, meta, self.x, row, step);
                }
                self.answers[(row - self.row0) * self.count + output] = total;
            }
        }
    }
}

impl SimdKernel for Tile<'_> {
    type Output = ();

    fn scalar(self) {
        self.run(block_dot);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: tenta_cpu_simd::Avx2) {
        self.gemm_or_rows(token);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512_vnni(self, token: tenta_cpu_simd::Avx512Vnni) {
        self.gemm_or_rows(token);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: tenta_cpu_simd::Neon) {
        self.run(
            #[inline(always)]
            |f, c, m, x, r, s| block_dot_neon(token, f, c, m, x, r, s),
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon_dot(self, token: tenta_cpu_simd::NeonDot) {
        if self.lanes.is_some() {
            dot::tile(token, self);
        } else {
            self.run(
                #[inline(always)]
                |f, c, m, x, r, s| block_dot_neon(token, f, c, m, x, r, s),
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon_mm(self, token: tenta_cpu_simd::NeonMm) {
        if self.octets.is_some() && self.x.pairs.is_some() {
            mm::tile(token, self);
        } else {
            self.neon_dot(token.dot());
        }
    }
}

const TILE_ANSWERS: usize = 1024;

/// **The page charge of one allocation of `values` elements of `size` bytes** (zero for none: an empty `Vec` allocates
/// nothing), as the CPU's ledger charges an allocation.
pub(crate) fn page_charge(values: usize, size: usize, page: u64) -> io::Result<u64> {
    let bytes = values
        .checked_mul(size)
        .ok_or_else(|| invalid("CPU encoder allocation overflow"))?;
    crate::memory_budget::charge(bytes as u64, page).map_err(|_| invalid("CPU encoder page charge"))
}

/// **What [`Activations::quantise`] allocates for `rows` rows of `columns` at `format`** on this machine's instructions:
/// the codes, the block scales and the sixteen-code sums, the VNNI offsets of a `Q8` quantisation (x86-64), and the row
/// pairs the matrix-multiply body re-lays them into where the CPU has it (aarch64), each a page-charged allocation.
pub(crate) fn activation_bytes(
    rows: usize,
    columns: usize,
    format: IntFormat,
    page: u64,
) -> io::Result<u64> {
    let values = rows
        .checked_mul(columns)
        .ok_or_else(|| invalid("CPU encoder allocation overflow"))?;
    let block = format.activation_block();
    #[allow(unused_mut)]
    let mut total = [
        page_charge(values, 1, page)?,
        page_charge(values / block, 4, page)?,
        page_charge(values / 16, 4, page)?,
    ]
    .into_iter()
    .try_fold(0u64, |sum, n| {
        sum.checked_add(n)
            .ok_or_else(|| invalid("CPU encoder allocation overflow"))
    })?;
    #[cfg(target_arch = "x86_64")]
    if block == 32 {
        total = total
            .checked_add(page_charge(values / 32, 4, page)?)
            .ok_or_else(|| invalid("CPU encoder allocation overflow"))?;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::encoder_kernels::kernel_isa().neon_mm().is_some() {
        total = total
            .checked_add(mm::pairs_bytes(rows, columns, format, page)?)
            .ok_or_else(|| invalid("CPU encoder allocation overflow"))?;
    }
    Ok(total)
}

/// **The weight rows one task of a product of `width` outputs over `columns` takes for `rows` activation rows**: the one rule
/// [`Job::over_layout`] cuts by and the encoder's pricing reads. A tile of up to 16 outputs, halved under four tiles a participant;
/// a product of few activation rows does little work a tile output (the direct body's rows, whatever body the plane takes), so its
/// tile is as wide as [`FEW_ROWS_TILE`] (halved while the plane would give fewer than [`FEW_ROWS_TASKS`] tiles or a tile would read
/// past [`FEW_ROWS_TILE_WORK`]). A rule over the plane's shape alone; an output's sum does not depend on its tile, so no bit moves.
pub(crate) fn task_block(width: usize, columns: usize, rows: usize) -> usize {
    let participants = tenta_cpu_simd::pool::MAX_PARTICIPANTS;
    let mut block = 16.min(width);
    while block > 2 && width.div_ceil(block) < participants * 4 {
        block /= 2;
    }
    let block = block.max(1);
    if rows > direct::DIRECT_AUTO_ROWS {
        return block;
    }
    let mut wide = FEW_ROWS_TILE.min(width);
    while wide > block
        && (width.div_ceil(wide) < FEW_ROWS_TASKS
            || wide.saturating_mul(columns) > FEW_ROWS_TILE_WORK)
    {
        wide /= 2;
    }
    block.max(wide)
}

/// **What one running task of an integer product allocates** (`Job::run` of a `width x columns` plane over `rows` input
/// rows at `format`): the unpacked codes and block metadata of its weight rows, their re-laid tile for this machine's body
/// (the SMMLA octets or the dot lanes on aarch64, the AVX2 groups on x86-64) and its answers.
pub(crate) fn task_bytes(
    format: IntFormat,
    width: usize,
    columns: usize,
    rows: usize,
    page: u64,
) -> io::Result<u64> {
    let count = task_block(width, columns, rows);
    let steps = columns / 256;
    let answer_rows = (TILE_ANSWERS / count).clamp(1, rows.max(1));
    let relaid = {
        #[cfg(target_arch = "aarch64")]
        {
            let isa = crate::encoder_kernels::kernel_isa();
            if isa.neon_mm().is_some() {
                mm::octets_bytes(format, count, steps, page)?
            } else if isa.neon_dot().is_some() {
                dot::lanes_bytes(format, count, steps, page)?
            } else {
                0
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::encoder_kernels::kernel_isa().avx2().is_some() {
                // the tile and the `Arc` that holds it (`Job::run`'s `Arc::new`, or the prepared store's `keep`)
                crate::encoder_gemm::Packed::allocated(format, count, steps, page)?
                    + page_charge(
                        1,
                        std::mem::size_of::<crate::encoder_gemm::Packed>()
                            + 2 * std::mem::size_of::<usize>(),
                        page,
                    )?
            } else {
                0
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            0
        }
    };
    [
        page_charge(count * columns, 1, page)?,
        page_charge(count * steps, std::mem::size_of::<Meta>(), page)?,
        relaid,
        page_charge(answer_rows * count, 4, page)?,
    ]
    .into_iter()
    .try_fold(0u64, |sum, n| {
        sum.checked_add(n)
            .ok_or_else(|| invalid("CPU encoder allocation overflow"))
    })
}

/// **How many tasks of a group of products over `rows` input rows run at once**: the lease's participants, or one where
/// the group's work stays on the calling thread ([`group`]'s threshold).
pub(crate) fn tasks_at_once(work: usize, rows: usize, tasks: usize) -> usize {
    if work < (1 << 18) {
        1
    } else {
        crate::encoder_kernels::participants(work, rows)
            .min(tasks)
            .max(1)
    }
}

/// The product of weight rows `first_row .. first_row + width` of `source` with the quantised input rows: `outputs[row * width + output]`.
pub(crate) fn product_int(
    source: &ResidentMetadataSource,
    weights: &[u8],
    first_row: usize,
    width: usize,
    x: &Activations,
    outputs: &mut [f32],
    prepared: Option<&PreparedWeights>,
) -> io::Result<()> {
    let job =
        Job::new(source, weights, first_row, width, x, outputs, None)?.with_prepared(prepared);
    product_group(&[job])
}

/// [`product_int`] with the tile's weight-row block and the answer rows of a pass optionally forced (`shape`: `(block, answer_rows)`): only the tests force
/// them, to prove that the cut changes no bit.
#[cfg(test)]
pub(crate) fn product_int_shaped(
    source: &ResidentMetadataSource,
    weights: &[u8],
    first_row: usize,
    width: usize,
    x: &Activations,
    outputs: &mut [f32],
    shape: Option<(usize, usize)>,
) -> io::Result<()> {
    let job = Job::new(source, weights, first_row, width, x, outputs, shape)?;
    product_group(&[job])
}

/// **What the integer product needs to know of a weight plane**: its destination encoding, its stored rows and padding, its width, the bytes of a block and the plane's
/// place in the arena.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlaneGeometry {
    pub(crate) encoding: u32,
    pub(crate) rows: usize,
    pub(crate) padding: usize,
    pub(crate) columns: usize,
    pub(crate) block_bytes: usize,
    pub(crate) length: u64,
    pub(crate) offset: u64,
}

impl PlaneGeometry {
    /// The geometry a manifest's source record states.
    pub(crate) fn of(source: &ResidentMetadataSource) -> Self {
        Self {
            encoding: source.destination_encoding,
            rows: source.destination_rows as usize,
            padding: source.destination_row_padding as usize,
            columns: source.destination_columns as usize,
            block_bytes: source.destination_block_bytes as usize,
            length: source.destination_length,
            offset: source.destination_offset,
        }
    }
}

/// **The widest tile of a product of at most [`direct::DIRECT_AUTO_ROWS`] activation rows, in outputs** (the direct body's tiles
/// and the tiled body's of a hybrid decoder's interleaved plane alike). Measured on the GB10 (aarch64, a spanning lease of 20 participants,
/// `one_row_direct_timing`, diagnostic): one activation row over Qwen3.5 0.8B's 3,584 x 1,024 `Q4_K` gate plane takes 99.5, 52.2,
/// 29.7, 16.4 and 14.7 us in tiles of 8, 16, 32, 64 and 128 outputs. The time is linear in the tile count: a one-row tile's work is
/// small beside the pool's hand-out of a task, so a tile's fixed cost dominates. The per-tile answer buffer was not the cost
/// (storing straight into the claimed cell gained 0-11 %). The rule covers every body: the hybrid decoders' planes are interleaved, so
/// their one-row products take the tiled body, and a first version that widened only the direct body's tiles (the dense engine's)
/// left the hybrid's decode where it was (a 0.8B `q8` decode pass 17.19 ms before, 17.40 ms after; 14.50 ms with every body widened, diagnostic).
/// An output's bits do not depend on its tile (each output sums its own
/// blocks); `a_product_answers_the_locked_roads_bits_at_every_set_and_participant_count` holds tiles of 1, 2, 16, 32, 64 and 128 outputs
/// to the same bits, row-major and interleaved, and `the_integer_product_has_one_float_order_whatever_the_cut` interleaved `Q8`. One value for every architecture today (`evidence/TF-P02-104/cpu-one-row-direct-tiles-gb10-20261126.md`).
const FEW_ROWS_TILE: usize = 64;
/// The fewest tiles a few-row product is cut into before its tiles narrow, so a spanning lease's participants keep busy.
const FEW_ROWS_TASKS: usize = 32;
/// The most weight columns times outputs a few-row tile reads before it narrows: a wide tile of a long plane is heavy, and too few heavy
/// tiles leave the lease's fast and slow cores waiting on the last one (Qwen3.5 4B's 2,560 x 9,216 down plane in tiles of 64: a `q8`
/// decode pass's down products 11.46 -> 34.51 ms on the GB10, diagnostic). 64 outputs of 1,024 columns or 32 of 2,560 fit, 16 of 9,216 do not.
const FEW_ROWS_TILE_WORK: usize = 1 << 17;

/// **One product of a group** (`Q`, `K` and `V` read one input; so do gate and up): the plan of its tiles and where its answers go. A group's jobs run as the tasks of one pool step.
pub(crate) struct Job<'a> {
    format: IntFormat,
    /// The plane is the file's `Q4_0` blocks, computed as resident `Q8` steps ([`unpack_q4_0`]).
    q4_0: bool,
    raw: bool,
    plane: &'a [u8],
    first_row: usize,
    width: usize,
    x: &'a Activations,
    columns: usize,
    steps: usize,
    step_bytes: usize,
    block: usize,
    answer_rows: usize,
    /// The answers `rows x width`, each tile's columns of every row claimed once (no lock while tiles write).
    sink: tenta_cpu_simd::ColumnSplit<'a>,
    prepared: Option<&'a PreparedWeights>,
    body: TileBody,
}

/// **Which body serves a K-quant tile of row-major blocks**: the direct one (a block unpacked into registers and dotted with every activation row) or the tiled one (the tile
/// unpacked, re-laid and run by the output-lane microkernel). Both give a row the same bits (a permanent test holds them to it); `Auto` picks by the number of activation rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TileBody {
    #[default]
    Auto,
    #[cfg(test)]
    Direct,
    #[cfg(test)]
    Tiled,
}

impl TileBody {
    fn direct(self, rows: usize, isa: Isa) -> bool {
        // a vector level: AVX2 or more on x86, Advanced SIMD on aarch64 (`direct::DirectRows` has no scalar body)
        #[cfg(target_arch = "x86_64")]
        let vector = isa.avx2().is_some();
        #[cfg(target_arch = "aarch64")]
        let vector = isa.neon().is_some();
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let vector = false;
        if !vector {
            return false;
        }
        match self {
            Self::Auto => rows <= direct::DIRECT_AUTO_ROWS,
            #[cfg(test)]
            Self::Direct => rows <= direct::DIRECT_MAX_ROWS,
            #[cfg(test)]
            Self::Tiled => false,
        }
    }
}

impl<'a> Job<'a> {
    /// This job on a given route (the tests force one to hold the two to the same bits).
    #[cfg(test)]
    pub(crate) fn with_body(mut self, body: TileBody) -> Self {
        self.body = body;
        self
    }

    /// This job reading (and filling) the model's prepared tiles.
    pub(crate) fn with_prepared(mut self, prepared: Option<&'a PreparedWeights>) -> Self {
        self.prepared = prepared;
        self
    }

    pub(crate) fn new(
        source: &ResidentMetadataSource,
        weights: &'a [u8],
        first_row: usize,
        width: usize,
        x: &'a Activations,
        outputs: &'a mut [f32],
        shape: Option<(usize, usize)>,
    ) -> io::Result<Self> {
        Self::over(
            &PlaneGeometry::of(source),
            weights,
            first_row,
            width,
            x,
            outputs,
            shape,
        )
    }

    /// The job over a plane described by its geometry alone (the dense decoder's planes are not manifest sources of this shape).
    pub(crate) fn over(
        source: &PlaneGeometry,
        weights: &'a [u8],
        first_row: usize,
        width: usize,
        x: &'a Activations,
        outputs: &'a mut [f32],
        shape: Option<(usize, usize)>,
    ) -> io::Result<Self> {
        let raw = matches!(
            source.encoding,
            3 | 4 | tenta_core_types::encoding_code::Q4_0_SOURCE
        );
        if !raw && !source.rows.is_multiple_of(128) {
            return Err(invalid("CPU resident row geometry"));
        }
        Self::over_layout(source, raw, weights, first_row, width, x, outputs, shape)
    }

    /// [`Self::over`] for a plane whose layout the caller states (`raw`: row-major blocks, else interleaved groups of [`INTERLEAVE_ROWS`] rows): the hybrid decoders' planes, whose
    /// encoding code does not say it and whose stored rows are a multiple of one group.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn over_layout(
        source: &PlaneGeometry,
        raw: bool,
        weights: &'a [u8],
        first_row: usize,
        width: usize,
        x: &'a Activations,
        outputs: &'a mut [f32],
        shape: Option<(usize, usize)>,
    ) -> io::Result<Self> {
        // a `Q4_0` plane (the file's blocks, row-major) is read eight blocks a step as a resident `Q8` step
        let q4_0 = source.encoding == tenta_core_types::encoding_code::Q4_0_SOURCE;
        if q4_0 && !raw {
            return Err(invalid("CPU Q4_0 planes are row-major"));
        }
        let format = match source.encoding {
            3 | 7 => IntFormat::Q4,
            4 | 8 => IntFormat::Q6,
            tenta_core_types::encoding_code::Q5_K_RESIDENT => IntFormat::Q5,
            6 | tenta_core_types::encoding_code::Q4_0_SOURCE => IntFormat::Q8,
            _ => {
                return Err(invalid(
                    "CPU integer product does not compute this encoding",
                ));
            }
        };
        let columns = source.columns;
        let stored = source.rows;
        let real = stored
            .checked_sub(source.padding)
            .ok_or_else(|| invalid("CPU resident row padding underflow"))?;
        let step_bytes = match format {
            IntFormat::Q4 => KQuant::Q4.block_bytes(),
            IntFormat::Q5 => KQuant::Q5.block_bytes(),
            IntFormat::Q6 => KQuant::Q6.block_bytes(),
            IntFormat::Q8 if q4_0 => Q4_0_STEP_BYTES,
            IntFormat::Q8 => 272,
        };
        let rows = x.rows;
        if columns == 0
            || x.columns != columns
            || x.block != format.activation_block()
            || x.format.layout() != format.layout()
            || !columns.is_multiple_of(256)
            || first_row.checked_add(width).is_none_or(|end| end > real)
            || outputs.len() != rows * width
            || source.block_bytes != step_bytes
        {
            return Err(invalid("CPU integer product geometry"));
        }
        let steps = columns / 256;
        let bytes = stored
            .checked_mul(steps)
            .and_then(|n| n.checked_mul(step_bytes))
            .ok_or_else(|| invalid("CPU resident byte extent overflow"))?;
        if source.length != bytes as u64 || (!raw && !stored.is_multiple_of(INTERLEAVE_ROWS)) {
            return Err(invalid("CPU resident row geometry"));
        }
        let start =
            usize::try_from(source.offset).map_err(|_| invalid("CPU resident arena offset"))?;
        let plane = weights
            .get(start..start + bytes)
            .ok_or_else(|| invalid("CPU resident arena short"))?;
        let block = task_block(width, columns, rows);
        let answer_rows = (TILE_ANSWERS / block).clamp(1, rows);
        let (block, answer_rows) = shape.map_or((block, answer_rows), |(b, a)| {
            (b.clamp(1, width), a.clamp(1, rows))
        });
        Ok(Self {
            format,
            q4_0,
            raw,
            plane,
            first_row,
            width,
            x,
            columns,
            steps,
            step_bytes,
            block,
            answer_rows,
            sink: tenta_cpu_simd::ColumnSplit::new(outputs, rows, width)
                .map_err(|_| invalid("CPU integer product geometry"))?,
            prepared: None,
            body: TileBody::Auto,
        })
    }

    fn tasks(&self) -> usize {
        self.width.div_ceil(self.block)
    }

    /// The work of this job's tile `index`: unpack its weight rows, run every answer-row pass against them, publish the answers into the tile's own columns of every row.
    fn run(&self, index: usize, isa: Isa) -> io::Result<()> {
        let first = index * self.block;
        let count = self.block.min(self.width - first);
        let mut cell = self.sink.claim(first..first + count).map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("CPU integer product tile: {error}"),
            )
        })?;
        // one activation row through the direct body: its answers are the cell's one row, so the body stores them there (no
        // answer buffer a tile); the same sums in the same places as `compute`'s copy
        if self.x.rows == 1 && self.direct_tile(isa) {
            let into = cell
                .row_mut(0)
                .ok_or_else(|| invalid("CPU integer product tile row"))?;
            isa.dispatch(direct::DirectRows {
                format: self.format,
                plane: self.plane,
                first_row: self.first_row + first,
                count,
                steps: self.steps,
                step_bytes: self.step_bytes,
                x: self.x,
                answers: into,
            })?;
            if into.iter().any(|v| !v.is_finite()) {
                return Err(invalid("CPU integer product is nonfinite"));
            }
            return Ok(());
        }
        self.compute(index, isa, &mut |row, values| {
            cell.row_mut(row)
                .filter(|into| into.len() == values.len())
                .ok_or_else(|| invalid("CPU integer product tile row"))?
                .copy_from_slice(values);
            Ok(())
        })
    }

    /// Whether this job's tiles take the direct body: row-major `Q4_K` or `Q6_K` blocks and a body that takes this many rows.
    fn direct_tile(&self, isa: Isa) -> bool {
        self.raw
            && matches!(self.format, IntFormat::Q4 | IntFormat::Q6)
            && self.body.direct(self.x.rows, isa)
    }

    /// Tile `index`'s answers, row by row: `publish(row, values)` with the tile's `count` answers of activation row `row`, in row order.
    fn compute(
        &self,
        index: usize,
        isa: Isa,
        publish: &mut dyn FnMut(usize, &[f32]) -> io::Result<()>,
    ) -> io::Result<()> {
        let Self {
            format,
            q4_0,
            raw,
            plane,
            first_row,
            width,
            x,
            columns,
            steps,
            step_bytes,
            block,
            answer_rows,
            #[cfg(target_arch = "x86_64")]
            prepared,
            ..
        } = *self;
        let rows = x.rows;
        let first = index * block;
        let count = block.min(width - first);
        // a few activation rows against row-major K-quant blocks: read the blocks directly
        if self.direct_tile(isa) {
            let mut answers = vec![0.0_f32; rows * count];
            isa.dispatch(direct::DirectRows {
                format,
                plane,
                first_row: first_row + first,
                count,
                steps,
                step_bytes,
                x,
                answers: &mut answers,
            })?;
            if answers.iter().any(|v| !v.is_finite()) {
                return Err(invalid("CPU integer product is nonfinite"));
            }
            for row in 0..rows {
                publish(row, &answers[row * count..(row + 1) * count])?;
            }
            return Ok(());
        }
        // a Q8 tile the model already prepared is read as it is; any other is unpacked (and, for a Q8 plane, kept for the next request when the model's cache has room)
        #[cfg(target_arch = "x86_64")]
        let key = (plane.as_ptr() as usize, first_row + first, count, steps);
        #[cfg(target_arch = "x86_64")]
        let cached = prepared
            .filter(|_| format == IntFormat::Q8 && !q4_0)
            .and_then(|prepared| prepared.get(&key));
        #[cfg(not(target_arch = "x86_64"))]
        let cached: Option<()> = None;
        let (mut codes, mut metas) = (Vec::new(), Vec::new());
        if cached.is_none() {
            codes = vec![0_i8; count * columns];
            metas = vec![EMPTY; count * steps];
            // one dispatched call unpacks the whole tile: the loops are compiled with the level's vector instructions
            isa.dispatch(UnpackTile {
                format,
                q4_0,
                raw,
                plane,
                first_row: first_row + first,
                count,
                steps,
                step_bytes,
                codes: &mut codes,
                metas: &mut metas,
            })?;
        }
        #[cfg(target_arch = "aarch64")]
        let octets = x
            .pairs
            .as_ref()
            .map(|_| mm::WeightOctets::new(format, &codes, &metas, count, steps));
        #[cfg(target_arch = "aarch64")]
        let lanes = (octets.is_none() && isa.neon_dot().is_some())
            .then(|| dot::WeightLanes::new(format, &codes, &metas, count, steps));
        let mut answers = vec![0.0_f32; answer_rows * count];
        #[cfg(target_arch = "x86_64")]
        let packed: Option<std::sync::Arc<crate::encoder_gemm::Packed>> = match cached {
            Some(tile) => Some(tile),
            None => isa.avx2().map(|_| {
                let tile = crate::encoder_gemm::Packed::new(format, &codes, &metas, count, steps);
                match prepared.filter(|_| format == IntFormat::Q8 && !q4_0) {
                    Some(prepared) => prepared.keep(key, tile),
                    None => std::sync::Arc::new(tile),
                }
            }),
        };
        let mut row0 = 0;
        while row0 < rows {
            let row1 = (row0 + answer_rows).min(rows);
            isa.dispatch(Tile {
                format,
                codes: &codes,
                metas: &metas,
                x,
                steps,
                count,
                answers: &mut answers,
                row0,
                row1,
                #[cfg(target_arch = "x86_64")]
                packed: packed.as_deref(),
                #[cfg(target_arch = "aarch64")]
                octets: octets.as_ref(),
                #[cfg(target_arch = "aarch64")]
                lanes: lanes.as_ref(),
            });
            // the answers are checked finite here, by the task that has them in cache, not by the caller over every output after the step
            if answers[..(row1 - row0) * count]
                .iter()
                .any(|v| !v.is_finite())
            {
                return Err(invalid("CPU integer product is nonfinite"));
            }
            for row in row0..row1 {
                let from = (row - row0) * count;
                publish(row, &answers[from..from + count])?;
            }
            row0 = row1;
        }
        Ok(())
    }
}

/// **Several products as one pool step**: the tiles of every job are the tasks of a single fork-join (a tile's bits are the same wherever it runs), then the answers are checked finite.
pub(crate) fn product_group(jobs: &[Job<'_>]) -> io::Result<()> {
    group(jobs, None)
}

/// [`product_group`] on a lease the caller already holds (a step that leases the pool once for all its work cannot lease it again): the same tiles, the same bits.
pub(crate) fn product_group_in(
    lease: &mut tenta_cpu_simd::pool::Lease<'_>,
    jobs: &[Job<'_>],
) -> io::Result<()> {
    group(jobs, Some(lease))
}

fn group(jobs: &[Job<'_>], held: Option<&mut tenta_cpu_simd::pool::Lease<'_>>) -> io::Result<()> {
    let isa = crate::encoder_kernels::kernel_isa();
    let failure: Mutex<Option<io::Error>> = Mutex::new(None);
    let task = |index: usize| {
        let mut index = index;
        for job in jobs {
            let tasks = job.tasks();
            if index < tasks {
                if failure
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .is_some()
                {
                    return;
                }
                if let Err(error) = job.run(index, isa) {
                    failure
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .get_or_insert(error);
                }
                return;
            }
            index -= tasks;
        }
    };
    let tasks: usize = jobs.iter().map(Job::tasks).sum();
    let work: usize = jobs
        .iter()
        .map(|job| {
            job.x
                .rows
                .saturating_mul(job.width)
                .saturating_mul(job.columns)
        })
        .fold(0, usize::saturating_add);
    if work < (1 << 18) {
        for index in 0..tasks {
            task(index);
        }
    } else {
        if let Some(lease) = held {
            lease.run(tasks, &task);
        } else {
            let widest = jobs.iter().map(|job| job.x.rows).max().unwrap_or(0);
            WorkerPool::global()
                .lease_for_rows(work, widest)
                .run(tasks, &task);
        }
    }
    if let Some(error) = failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
        return Err(error);
    }
    Ok(())
}

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod tests {
    use super::*;
    use tenta_core_types::encoding_code::Q4_0_SOURCE;

    /// **The integer product's rate on one thread** (run by hand, release): Gemma's feed-forward plane shape (1,152 rows of 768 columns) and a 534-token pass in each K-quant format and the resident `Q8`, one participant,
    /// the multiply-adds a second and the share of the core's byte-multiply peak (two `VPMADDUBSW` of 32 multiply-adds a cycle at 3.9 GHz: 250 G/s).
    /// `cargo test -p tenta-backend-cpu --release --lib -- --ignored --nocapture integer_product_rate`
    #[test]
    #[ignore = "timing, run by hand in release"]
    fn integer_product_rate() {
        use tenta_cpu_simd::pool::WorkerPool;
        let (rows, columns, tokens) = (1_152_usize, 768_usize, 534_usize);
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let inputs: Vec<f32> = (0..tokens * columns)
            .map(|_| (next() % 2000) as f32 / 1000.0 - 1.0)
            .collect();
        for (name, encoding, format, step_bytes) in [
            ("Q4_K", 3_u32, IntFormat::Q4, 144_usize),
            (
                "Q5_K",
                tenta_core_types::encoding_code::Q5_K_RESIDENT,
                IntFormat::Q5,
                176,
            ),
            ("Q6_K", 4, IntFormat::Q6, 210),
            ("Q8", 6, IntFormat::Q8, 272),
        ] {
            let steps = columns / 256;
            let mut plane: Vec<u8> = (0..rows * steps * step_bytes)
                .map(|_| next() as u8)
                .collect();
            for block in plane.chunks_exact_mut(step_bytes) {
                match format {
                    IntFormat::Q8 => {
                        for sub in 0..8 {
                            block[sub * 2..sub * 2 + 2].copy_from_slice(&0x2c00_u16.to_le_bytes());
                        }
                    }
                    IntFormat::Q6 => block[208..210].copy_from_slice(&0x2c00_u16.to_le_bytes()),
                    _ => {
                        block[0..2].copy_from_slice(&0x2c00_u16.to_le_bytes());
                        block[2..4].copy_from_slice(&0x2800_u16.to_le_bytes());
                    }
                }
            }
            let geometry = PlaneGeometry {
                encoding: if matches!(format, IntFormat::Q8) {
                    6
                } else {
                    encoding
                },
                rows,
                padding: 0,
                columns,
                block_bytes: step_bytes,
                length: plane.len() as u64,
                offset: 0,
            };
            let activations =
                Activations::quantise(&inputs, tokens, columns, format).expect("quantise");
            let mut best = f64::MAX;
            for _ in 0..4 {
                let mut out = vec![0.0_f32; tokens * rows];
                let job = Job::over_layout(
                    &geometry,
                    true,
                    &plane,
                    0,
                    rows,
                    &activations,
                    &mut out,
                    None,
                )
                .expect("a job");
                let mut lease = WorkerPool::global().lease(1);
                let started = std::time::Instant::now();
                product_group_in(&mut lease, &[job]).expect("a product");
                best = best.min(started.elapsed().as_secs_f64());
            }
            let mut group_best = f64::MAX;
            for _ in 0..6 {
                let mut out = vec![0.0_f32; tokens * rows];
                let job = Job::over_layout(
                    &geometry,
                    true,
                    &plane,
                    0,
                    rows,
                    &activations,
                    &mut out,
                    None,
                )
                .expect("a job");
                let started = std::time::Instant::now();
                product_group(&[job]).expect("a product");
                group_best = group_best.min(started.elapsed().as_secs_f64());
            }
            let macs = (rows * columns * tokens) as f64;
            eprintln!(
                "INTRATE {name} through product_group (the production lease): {:6.1} G multiply-adds/s = {:.1}x one thread",
                macs / group_best / 1e9,
                best / group_best
            );
            eprintln!(
                "INTRATE {name} {rows}x{columns} x {tokens} tokens: {:6.1} G multiply-adds/s on one thread = {:4.1} % of the 250 G/s byte-multiply peak",
                macs / best / 1e9,
                macs / best / 2.5e9
            );
        }
    }

    /// Runs `tile` at the vector body `which` (0: the widest the CPU has, through the dispatcher so it is compiled with the instructions; on aarch64 1: the widening-multiply body, 2: `SDOT`, 3: `SMMLA`, the last two called directly: right bits, not their speed),
    /// or `None` when this CPU has no such body.
    fn vector(tile: Tile<'_>, which: u8) -> Option<()> {
        #[cfg(target_arch = "x86_64")]
        {
            let token = Isa::configured().avx2()?;
            match which {
                // the widest body the CPU has, through the dispatcher (so the VNNI body where there is one)
                0 => {
                    Isa::configured().dispatch(tile);
                    Some(())
                }
                // the AVX2 byte multiply-add body, called directly: right bits, not its speed
                1 => {
                    tile.avx2(token);
                    Some(())
                }
                // the VNNI body on its own, where the CPU has it
                2 => Isa::configured().avx512_vnni().map(|t| tile.avx512_vnni(t)),
                _ => None,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            match which {
                0 => Isa::configured()
                    .neon()
                    .map(|_| Isa::configured().dispatch(tile)),
                1 => Isa::configured().neon().map(|t| tile.neon(t)),
                2 => Isa::configured().neon_dot().map(|t| tile.neon_dot(t)),
                _ => Isa::configured().neon_mm().map(|t| tile.neon_mm(t)),
            }
        }
    }

    /// **The AVX2 byte-lane body answers the scalar body's bits**, for every format over random codes within each format's range, random scales and random
    /// activations (including a row of all zeros and a row of the extreme code), and neither can saturate: the codes are bounded as the byte multiply-add needs.
    #[test]
    fn the_wide_dot_has_the_scalar_bits() {
        let mut seed = 0x1234_5678_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let mut ran = 0_u32;
        // every (rows, outputs) cut that reaches a remainder of a vector body: odd and even row counts around the row pairs and
        // the four-row cut, output counts around the pairs and the octet, 1..=13 input rows, 1..=9 outputs and 17 outputs (two octets and a rest)
        let shapes: Vec<(usize, usize)> = (1..=13)
            .flat_map(|rows| [1, 2, 3, 5, 7, 8, 9, 17].map(|count| (rows, count)))
            .collect();
        for format in [IntFormat::Q4, IntFormat::Q5, IntFormat::Q6, IntFormat::Q8] {
            let (columns, steps) = (512_usize, 2_usize);
            for &(rows, count) in &shapes {
                let mut inputs: Vec<f32> = (0..rows * columns)
                    .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
                    .collect();
                if rows > 2 {
                    inputs[columns..2 * columns].fill(0.0);
                    inputs[2 * columns] = 1000.0;
                }
                // the extreme code in every sub-block of the last row
                if rows > 3 {
                    for (n, v) in inputs[(rows - 1) * columns..].iter_mut().enumerate() {
                        *v = if (n / 7) % 2 == 0 { 1.0 } else { -1.0 };
                    }
                }
                let x = Activations::quantise(&inputs, rows, columns, format).unwrap();
                let codes: Vec<i8> = (0..count * steps * 256)
                    .map(|_| match format {
                        IntFormat::Q4 => (next() % 16) as i8,
                        IntFormat::Q5 => (next() % 32) as i8,
                        IntFormat::Q6 => (next() % 64) as i8,
                        IntFormat::Q8 => (next() % 256) as u8 as i8,
                    })
                    .collect();
                let metas: Vec<Meta> = (0..count * steps)
                    .map(|_| {
                        let mut meta = EMPTY;
                        meta.d = (next() % 1000) as f32 / 4000.0;
                        meta.dmin = (next() % 1000) as f32 / 4000.0;
                        for v in &mut meta.sc {
                            *v = if format == IntFormat::Q6 {
                                (next() % 256) as i32 - 128
                            } else {
                                (next() % 64) as i32
                            };
                        }
                        for v in &mut meta.mn {
                            *v = (next() % 64) as i32;
                        }
                        for v in &mut meta.q8 {
                            *v = (next() % 1000) as f32 / 8000.0;
                        }
                        meta
                    })
                    .collect();
                let run = |which: Option<u8>, first: usize, last: usize| {
                    let mut answers = vec![0.0_f32; (last - first) * count];
                    #[cfg(target_arch = "aarch64")]
                    let octets = mm::WeightOctets::new(format, &codes, &metas, count, steps);
                    #[cfg(target_arch = "aarch64")]
                    let lanes = dot::WeightLanes::new(format, &codes, &metas, count, steps);
                    #[cfg(target_arch = "x86_64")]
                    let packed =
                        crate::encoder_gemm::Packed::new(format, &codes, &metas, count, steps);
                    let tile = Tile {
                        format,
                        codes: &codes,
                        metas: &metas,
                        x: &x,
                        steps,
                        count,
                        answers: &mut answers,
                        row0: first,
                        row1: last,
                        #[cfg(target_arch = "x86_64")]
                        packed: Some(&packed),
                        #[cfg(target_arch = "aarch64")]
                        octets: Some(&octets),
                        #[cfg(target_arch = "aarch64")]
                        lanes: Some(&lanes),
                    };
                    match which {
                        None => tile.scalar(),
                        Some(which) => {
                            vector(tile, which)?;
                        }
                    }
                    Some(answers)
                };
                let a = run(None, 0, rows).unwrap();
                assert!(a.iter().any(|v| *v != 0.0));
                // the whole tile, and a tile that starts on an odd row (a row pair half outside the tile)
                let cuts = [(0, rows), (rows / 2, rows)];
                for which in 0..4 {
                    for (first, last) in cuts {
                        let Some(b) = run(Some(which), first, last) else {
                            continue;
                        };
                        ran |= 1 << which;
                        for (n, q) in b.iter().enumerate() {
                            assert_eq!(
                                a[first * count + n].to_bits(),
                                q.to_bits(),
                                "{} body {which} rows {rows} outputs {count} cut {first}..{last} answer {n}",
                                format as u8
                            );
                        }
                    }
                }
            }
        }
        // A CPU without any vector body has nothing to compare; every ARM64 and AVX2 machine runs at least one.
        eprintln!(
            "encoder_int bodies compared against the scalar body (bit 0 dispatched, 1 AVX2, 2 VNNI): {ran:#b}"
        );
        #[cfg(target_arch = "x86_64")]
        if Isa::configured().avx512_vnni().is_some() {
            assert!(
                ran & 0b100 != 0,
                "the CPU has VNNI enabled and its body was not compared"
            );
        }
        #[cfg(target_arch = "aarch64")]
        if Isa::configured().neon_mm().is_some() {
            assert!(
                ran & 0b1000 != 0,
                "the CPU has SMMLA and its body was not compared"
            );
        }
    }

    /// Diagnostic timer (not a result): block dots a second for each body.
    #[test]
    #[ignore = "timing instrument: cargo test -p tenta-backend-cpu --release -- --ignored --nocapture tile_timing"]
    fn tile_timing() {
        for format in [IntFormat::Q4, IntFormat::Q5, IntFormat::Q6, IntFormat::Q8] {
            let (columns, steps, rows, count) = (1024_usize, 4_usize, 106_usize, 16_usize);
            let inputs: Vec<f32> = (0..rows * columns)
                .map(|i| (i % 97) as f32 / 50.0 - 1.0)
                .collect();
            let x = Activations::quantise(&inputs, rows, columns, format).unwrap();
            let codes: Vec<i8> = (0..count * steps * 256).map(|i| (i % 31) as i8).collect();
            let mut meta = EMPTY;
            meta.d = 0.01;
            meta.sc = [3; 16];
            meta.mn = [5; 8];
            meta.dmin = 0.02;
            meta.q8 = [0.01; 8];
            let metas = vec![meta; count * steps];
            for which in [None, Some(0_u8), Some(1), Some(2), Some(3)] {
                let mut answers = vec![0.0_f32; rows * count];
                #[cfg(target_arch = "aarch64")]
                let octets = mm::WeightOctets::new(format, &codes, &metas, count, steps);
                #[cfg(target_arch = "aarch64")]
                let lanes = dot::WeightLanes::new(format, &codes, &metas, count, steps);
                let started = std::time::Instant::now();
                #[cfg(target_arch = "x86_64")]
                let packed = crate::encoder_gemm::Packed::new(format, &codes, &metas, count, steps);
                for _ in 0..20 {
                    let tile = Tile {
                        format,
                        codes: &codes,
                        metas: &metas,
                        x: &x,
                        steps,
                        count,
                        answers: &mut answers,
                        row0: 0,
                        row1: rows,
                        #[cfg(target_arch = "x86_64")]
                        packed: Some(&packed),
                        #[cfg(target_arch = "aarch64")]
                        octets: Some(&octets),
                        #[cfg(target_arch = "aarch64")]
                        lanes: Some(&lanes),
                    };
                    match which {
                        None => tile.scalar(),
                        Some(which) => {
                            if vector(tile, which).is_none() {
                                break;
                            }
                        }
                    }
                }
                let dots = (20 * rows * count * steps) as f64;
                println!(
                    "{} {}: {:.1} ns per 256-value block dot",
                    format as u8,
                    match which {
                        None => "scalar",
                        Some(0) => "widest",
                        Some(1) => "neon-widening",
                        Some(2) => "sdot",
                        Some(_) => "smmla",
                    },
                    started.elapsed().as_secs_f64() * 1e9 / dots
                );
            }
        }
    }

    /// Diagnostic timer (not a result): one thread, a realistic task (600 input rows of 3,072 columns against 16 weight rows, 64 rows at a time). Pin it to a performance core to read it.
    #[test]
    #[ignore = "timing instrument: cargo test -p tenta-backend-cpu --release -- --ignored --nocapture realistic_timing"]
    fn realistic_timing() {
        for format in [IntFormat::Q4, IntFormat::Q5, IntFormat::Q6, IntFormat::Q8] {
            let (columns, rows, count) = (3072_usize, 600_usize, 16_usize);
            let steps = columns / 256;
            let inputs: Vec<f32> = (0..rows * columns)
                .map(|i| ((i * 7919) % 97) as f32 / 50.0 - 1.0)
                .collect();
            let x = Activations::quantise(&inputs, rows, columns, format).unwrap();
            let codes: Vec<i8> = (0..count * steps * 256).map(|i| (i % 31) as i8).collect();
            let mut meta = EMPTY;
            meta.d = 0.01;
            meta.sc = [3; 16];
            meta.mn = [5; 8];
            meta.dmin = 0.02;
            meta.q8 = [0.01; 8];
            let metas = vec![meta; count * steps];
            #[cfg(target_arch = "aarch64")]
            let octets = mm::WeightOctets::new(format, &codes, &metas, count, steps);
            #[cfg(target_arch = "aarch64")]
            let lanes = dot::WeightLanes::new(format, &codes, &metas, count, steps);
            let mut answers = vec![0.0_f32; 64 * count];
            let isa = Isa::configured();
            #[cfg(target_arch = "x86_64")]
            let packed = crate::encoder_gemm::Packed::new(format, &codes, &metas, count, steps);
            let started = std::time::Instant::now();
            let reps = 60;
            for _ in 0..reps {
                let mut row0 = 0;
                while row0 < rows {
                    let row1 = (row0 + 64).min(rows);
                    isa.dispatch(Tile {
                        format,
                        codes: &codes,
                        metas: &metas,
                        x: &x,
                        steps,
                        count,
                        answers: &mut answers,
                        row0,
                        row1,
                        #[cfg(target_arch = "x86_64")]
                        packed: Some(&packed),
                        #[cfg(target_arch = "aarch64")]
                        octets: Some(&octets),
                        #[cfg(target_arch = "aarch64")]
                        lanes: Some(&lanes),
                    });
                    row0 = row1;
                }
            }
            let macs = (reps * rows * count * columns) as f64;
            let secs = started.elapsed().as_secs_f64();
            println!(
                "{}: {:.1} GMAC/s one thread, {:.2} ns per 256-value block dot",
                format as u8,
                macs / secs / 1e9,
                secs * 1e9 / (macs / 256.0)
            );
        }
    }

    /// A resident `Q8` source of `rows` stored rows (a multiple of 128) of `columns` columns, with random finite scales and random codes, and its plane.
    /// Diagnostic timer (not a result): the cost of preparing one weight tile (unpack to codes, then the layout the vector body reads) per 256-value block.
    #[test]
    #[ignore = "timing instrument: cargo test -p tenta-backend-cpu --release -- --ignored --nocapture prep_timing"]
    fn prep_timing() {
        for format in [IntFormat::Q4, IntFormat::Q5, IntFormat::Q6, IntFormat::Q8] {
            let (columns, count) = (3072_usize, 16_usize);
            let steps = columns / 256;
            let step_bytes = match format {
                IntFormat::Q4 => KQuant::Q4.block_bytes(),
                IntFormat::Q5 => KQuant::Q5.block_bytes(),
                IntFormat::Q6 => KQuant::Q6.block_bytes(),
                IntFormat::Q8 => 272,
            };
            let mut plane = vec![0_u8; count * steps * step_bytes];
            for (i, b) in plane.iter_mut().enumerate() {
                *b = ((i * 2654435761) >> 7) as u8;
            }
            // finite scales
            for block in plane.chunks_mut(step_bytes) {
                match format {
                    IntFormat::Q6 => block[208..210].copy_from_slice(&[0x00, 0x2c]),
                    IntFormat::Q8 => {
                        for s in 0..8 {
                            block[s * 2..s * 2 + 2].copy_from_slice(&[0x00, 0x2c]);
                        }
                    }
                    _ => block[0..4].copy_from_slice(&[0x00, 0x2c, 0x00, 0x2c]),
                }
            }
            let mut codes = vec![0_i8; count * columns];
            let mut metas = vec![EMPTY; count * steps];
            let reps = 200;
            let started = std::time::Instant::now();
            for _ in 0..reps {
                Isa::configured()
                    .dispatch(UnpackTile {
                        format,
                        q4_0: false,
                        raw: true,
                        plane: &plane,
                        first_row: 0,
                        count,
                        steps,
                        step_bytes,
                        codes: &mut codes,
                        metas: &mut metas,
                    })
                    .unwrap();
            }
            let blocks = (reps * count * steps) as f64;
            let unpack = started.elapsed().as_secs_f64() * 1e9 / blocks;
            let started = std::time::Instant::now();
            #[allow(unused_mut)]
            let mut keep = 0_usize;
            for _ in 0..reps {
                #[cfg(target_arch = "aarch64")]
                {
                    keep += std::hint::black_box(mm::WeightOctets::new(
                        format, &codes, &metas, count, steps,
                    ))
                    .q_len();
                }
                #[cfg(target_arch = "x86_64")]
                {
                    let _ = crate::encoder_gemm::Packed::new(format, &codes, &metas, count, steps);
                }
            }
            let layout = started.elapsed().as_secs_f64() * 1e9 / blocks;
            println!(
                "{}: unpack {unpack:.1} ns, layout {layout:.1} ns per 256-value block ({keep})",
                format as u8
            );
        }
    }

    /// **The NEON `Q8` unpack answers the scalar definition's bytes at every kernel set** (TF-P02-104, 2026-11-26): resident
    /// `Q8` planes row-major (40 rows) and interleaved (72 rows, a short last group), of one and three steps, unpacked by tiles
    /// that start inside an interleave group, end on a short tail, and hold one row up to the whole plane; the scales drawn over
    /// every finite half (subnormals, zeros, negatives), the codes over every byte. Every kernel set's codes and [`Meta`] bits
    /// equal the scalar's, and a block with an infinite or NaN scale is refused at every set as the scalar refuses it.
    ///
    /// **Mutation.** Flip `0x81` in place of `0x80`, or store the high four scales in the low lanes: the row fails.
    #[test]
    fn the_neon_q8_unpack_answers_the_scalar_bytes_at_every_kernel_set() {
        let mut seed = 0x0bad_5eed_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let meta_bits = |meta: &Meta| {
            let mut bits = vec![meta.d.to_bits(), meta.dmin.to_bits()];
            bits.extend(meta.sc.iter().map(|&v| v as u32));
            bits.extend(meta.mn.iter().map(|&v| v as u32));
            bits.extend(meta.q8.iter().map(|v| v.to_bits()));
            bits
        };
        let unpacked = |set: Option<Isa>,
                        raw: bool,
                        plane: &[u8],
                        (first_row, count, steps): (usize, usize, usize)| {
            let mut codes = vec![0_i8; count * steps * 256];
            let mut metas = vec![EMPTY; count * steps];
            let tile = UnpackTile {
                format: IntFormat::Q8,
                q4_0: false,
                raw,
                plane,
                first_row,
                count,
                steps,
                step_bytes: 272,
                codes: &mut codes,
                metas: &mut metas,
            };
            let answer = match set {
                Some(set) => set.dispatch(tile),
                None => tile.run(),
            };
            (
                answer.is_ok(),
                codes,
                metas.iter().map(meta_bits).collect::<Vec<_>>(),
            )
        };
        let mut checked = 0;
        for (raw, rows) in [(true, 40_usize), (false, 72)] {
            for steps in [1_usize, 3] {
                let blocks = if raw {
                    rows
                } else {
                    rows.div_ceil(INTERLEAVE_ROWS) * INTERLEAVE_ROWS
                } * steps;
                let mut plane = vec![0_u8; blocks * 272];
                for block in plane.as_chunks_mut::<272>().0.iter_mut() {
                    for scale in 0..8 {
                        // every finite half: the exponent field of 31 (infinity, NaN) left out
                        let half = loop {
                            let bits = (next() & 0xffff) as u16;
                            if bits & 0x7c00 != 0x7c00 {
                                break bits;
                            }
                        };
                        block[scale * 2..scale * 2 + 2].copy_from_slice(&half.to_le_bytes());
                    }
                    for byte in &mut block[16..] {
                        *byte = next() as u8;
                    }
                }
                let cuts = [(0, rows), (1, 7), (5, 33), (31, 2), (33, 1), (rows - 9, 9)];
                for &(first_row, count) in &cuts {
                    let reference = unpacked(None, raw, &plane, (first_row, count, steps));
                    assert!(reference.0, "the scalar unpack refused finite scales");
                    for set in Isa::configured().kernel_sets() {
                        let got = unpacked(Some(set), raw, &plane, (first_row, count, steps));
                        assert!(
                            got == reference,
                            "raw={raw} rows={rows} steps={steps} tile ({first_row}, {count}) at {set:?}"
                        );
                        checked += 1;
                    }
                }
                // a scale that is not finite is refused at every set as by the scalar body
                for bad in [0x7c00_u16, 0xfc00, 0x7e01, 0x7c01] {
                    let mut poisoned = plane.clone();
                    let at = (blocks / 2) * 272 + 2 * (next() as usize % 8);
                    poisoned[at..at + 2].copy_from_slice(&bad.to_le_bytes());
                    let whole = (0, rows, steps);
                    assert!(!unpacked(None, raw, &poisoned, whole).0);
                    for set in Isa::configured().kernel_sets() {
                        assert!(
                            !unpacked(Some(set), raw, &poisoned, whole).0,
                            "{bad:#06x} at {set:?}"
                        );
                    }
                }
            }
        }
        assert!(checked >= 24);
    }

    fn q8_source(
        rows: usize,
        columns: usize,
        next: &mut impl FnMut() -> u32,
    ) -> (ResidentMetadataSource, Vec<u8>) {
        use tenta_core_types::{ContentHash, SchemaId};
        let steps = columns / 256;
        let hash = ContentHash::new(SchemaId::new("cpu-q8-literal", 1).expect("schema"), [0; 32]);
        let mut plane = vec![0_u8; rows * steps * 272];
        for step in plane.as_chunks_mut::<272>().0.iter_mut() {
            for scale in 0..8 {
                let half = tenta_quant::f32_to_fp16((next() % 1000) as f32 / 40_000.0 + 0.001);
                step[scale * 2..scale * 2 + 2].copy_from_slice(&half.to_le_bytes());
            }
            for byte in &mut step[16..] {
                *byte = (next() >> 3) as u8;
            }
        }
        let source = ResidentMetadataSource {
            name: "literal.weight".to_owned(),
            source_artifact_hash: hash.clone(),
            source_byte_offset: 0,
            source_byte_length: 0,
            source_dimensions: vec![columns as u64, rows as u64],
            source_encoding: 5,
            source_content_hash: hash,
            destination_span: 0,
            destination_offset: 0,
            destination_length: plane.len() as u64,
            destination_rows: rows as u32,
            destination_columns: columns as u32,
            destination_groups: steps as u32,
            destination_encoding: 6,
            destination_group_shift: 5,
            destination_row_padding: 0,
            destination_block_bytes: 272,
            destination_alignment: 256,
        };
        (source, plane)
    }

    /// **One float order per output, whatever the cut** (owner rule of 2026-11-03): the integer product of 1 input row, of N rows together, with the tile's weight
    /// block and answer rows forced to every awkward shape, and of each row alone, gives the same bits for every output.
    ///
    /// **Mutation caught.** A tile whose rows reorder the block sum, a row that depends on its neighbours, or a block edge that drops or doubles an output.
    #[test]
    fn the_integer_product_has_one_float_order_whatever_the_cut() {
        let mut seed = 0x9e37_79b9_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let (rows_stored, columns, rows, width) = (128_usize, 512_usize, 9_usize, 37_usize);
        let (source, plane) = q8_source(rows_stored, columns, &mut next);
        let inputs: Vec<f32> = (0..rows * columns)
            .map(|_| (next() % 2001) as f32 / 700.0 - 1.4)
            .collect();
        let all = Activations::quantise(&inputs, rows, columns, IntFormat::Q8).unwrap();
        let mut reference = vec![0.0_f32; rows * width];
        product_int_shaped(&source, &plane, 3, width, &all, &mut reference, None).unwrap();
        for shape in [(1, 1), (2, 3), (5, 4), (16, 64), (width, rows), (7, 1)] {
            let mut got = vec![0.0_f32; rows * width];
            product_int_shaped(&source, &plane, 3, width, &all, &mut got, Some(shape)).unwrap();
            assert!(
                got.iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "shape {shape:?}"
            );
        }
        for row in 0..rows {
            let one = Activations::quantise(
                &inputs[row * columns..(row + 1) * columns],
                1,
                columns,
                IntFormat::Q8,
            )
            .unwrap();
            let mut alone = vec![0.0_f32; width];
            product_int_shaped(&source, &plane, 3, width, &one, &mut alone, None).unwrap();
            assert!(
                alone
                    .iter()
                    .zip(&reference[row * width..(row + 1) * width])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "row {row} alone"
            );
        }
        assert!(reference.iter().any(|v| *v != 0.0));
    }

    /// **The integer product is the same bits at 1, 2, 3, 5, 8, 12 and 16 participants** (the one-order rule; the pool grants what the machine has).
    #[test]
    fn the_integer_product_changes_no_bit_with_the_participants() {
        let mut seed = 0x1f83_d9ab_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let (rows_stored, columns, rows, width) = (512_usize, 1024_usize, 21_usize, 301_usize);
        let (source, plane) = q8_source(rows_stored, columns, &mut next);
        let inputs: Vec<f32> = (0..rows * columns)
            .map(|_| (next() % 2001) as f32 / 700.0 - 1.4)
            .collect();
        let all = Activations::quantise(&inputs, rows, columns, IntFormat::Q8).unwrap();
        let mut reference: Option<Vec<u32>> = None;
        for count in [1_usize, 2, 3, 5, 8, 12, 16] {
            let mut got = vec![0.0_f32; rows * width];
            crate::encoder_kernels::with_participants(count, || {
                product_int_shaped(&source, &plane, 3, width, &all, &mut got, None).unwrap();
            });
            let bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            match &reference {
                None => reference = Some(bits),
                Some(first) => assert!(&bits == first, "{count} participants"),
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    /// **A prepared Q8 tile answers the bits of the per-request path** (solo and inside a batch, filling and reading, a capacity too small to keep a tile, at several participant counts).
    #[test]
    fn the_prepared_tiles_answer_the_bits_of_the_per_request_path() {
        let mut seed = 0x6a09_e667_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let (rows_stored, columns, rows, width) = (512_usize, 1024_usize, 21_usize, 301_usize);
        let (source, plane) = q8_source(rows_stored, columns, &mut next);
        let inputs: Vec<f32> = (0..rows * columns)
            .map(|_| (next() % 2001) as f32 / 700.0 - 1.4)
            .collect();
        let all = Activations::quantise(&inputs, rows, columns, IntFormat::Q8).unwrap();
        let one = Activations::quantise(&inputs[..columns], 1, columns, IntFormat::Q8).unwrap();
        let bits = |prepared: Option<&PreparedWeights>, x: &Activations, count: usize| {
            let mut got = vec![0.0_f32; x.rows * width];
            crate::encoder_kernels::with_participants(count, || {
                product_int(&source, &plane, 3, width, x, &mut got, prepared).unwrap();
            });
            got.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
        };
        let reference_all = bits(None, &all, 1);
        let reference_one = bits(None, &one, 1);
        let kept = PreparedWeights::new(1 << 30);
        for count in [1_usize, 3, 8, 16] {
            // the first pass fills the cache, the second reads it
            for _ in 0..2 {
                assert!(
                    bits(Some(&kept), &all, count) == reference_all,
                    "{count} participants, batch"
                );
                assert!(
                    bits(Some(&kept), &one, count) == reference_one,
                    "{count} participants, solo"
                );
            }
        }
        assert!(kept.held() > 0, "the tiles were kept");
        let none = PreparedWeights::new(0);
        for _ in 0..2 {
            assert!(
                bits(Some(&none), &all, 4) == reference_all,
                "a cache with no room"
            );
        }
        assert_eq!(
            none.held(),
            0,
            "a tile larger than the capacity is not kept"
        );
    }

    /// Diagnostic timer (not a result): a jina-sized feed-forward product (427 input rows, 3,072 weight rows of 1,024 columns) on the pool; set `--cpu-participants` and `taskset` to read the scaling.
    #[test]
    #[ignore = "timing instrument: cargo test -p tenta-backend-cpu --release -- --ignored --nocapture product_scaling"]
    fn product_scaling() {
        let mut seed = 7_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let (stored, columns, rows) = (
            std::env::var("SC_W")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(3072_usize),
            1024_usize,
            427_usize,
        );
        let (source, plane) = q8_source(stored, columns, &mut next);
        let inputs: Vec<f32> = (0..rows * columns)
            .map(|_| (next() % 2001) as f32 / 700.0 - 1.4)
            .collect();
        let x = Activations::quantise(&inputs, rows, columns, IntFormat::Q8).unwrap();
        let mut out = vec![0.0_f32; rows * stored];
        let mut best = f64::MAX;
        for _ in 0..12 {
            let t = std::time::Instant::now();
            let shape = std::env::var("SC_SHAPE").ok().and_then(|v| {
                let (a, b) = v.split_once(',')?;
                Some((a.parse().ok()?, b.parse().ok()?))
            });
            product_int_shaped(&source, &plane, 0, stored, &x, &mut out, shape).unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        let macs = (rows * stored * columns) as f64;
        let stats = WorkerPool::global().stats();
        println!(
            "SCALING {:.2} ms, {:.0} GMAC/s, {:.1} helpers a lease",
            best * 1e3,
            macs / best / 1e9,
            stats.helpers_granted as f64 / stats.leases.max(1) as f64
        );
    }

    /// **A cached quantisation is the quantisation**: the same input at the same format is made once and equals a fresh one, another format is made beside it, and another
    /// input (different contents at another address) is quantised again, never answered from the old one.
    #[test]
    fn the_activation_cache_holds_one_quantisation_per_input_and_format() {
        let (rows, columns) = (5_usize, 512_usize);
        let first: Vec<f32> = (0..rows * columns)
            .map(|i| (i % 91) as f32 / 40.0 - 1.1)
            .collect();
        let second: Vec<f32> = (0..rows * columns)
            .map(|i| (i % 53) as f32 / 30.0 - 0.8)
            .collect();
        let mut cache = ActivationCache::default();
        let a = cache
            .get(&first, rows, columns, IntFormat::Q5)
            .unwrap()
            .q
            .clone();
        let again = cache.get(&first, rows, columns, IntFormat::Q5).unwrap();
        assert_eq!(again.q, a);
        assert_eq!(cache.held.len(), 1);
        cache.get(&first, rows, columns, IntFormat::Q8).unwrap();
        assert_eq!(cache.held.len(), 2);
        let other = cache.get(&second, rows, columns, IntFormat::Q5).unwrap();
        let fresh = Activations::quantise(&second, rows, columns, IntFormat::Q5).unwrap();
        assert_eq!(other.q, fresh.q);
        assert_eq!(cache.held.len(), 1, "another input empties the cache");
    }

    /// **A product's answers are the locked road's at every kernel set and participant count** (permanent): random `Q4_K` and
    /// `Q6_K` planes of 4,096 columns, row-major of 40 rows and interleaved (the hybrid decoders' layout) of 128 (every arm past
    /// the group's serial threshold, so the direct body's tiles run in parallel too) against 1, 5, 9 and 40 activation rows (the direct and
    /// the tiled bodies), as one job and as two jobs of one group over one input, at every kernel set of the machine and over leases
    /// of 1, 2, 3, 8 and 32 participants. The reference publishes every tile's rows under one lock, one tile after another (the
    /// road before the column split); the production road writes each tile's columns through its claimed cell, in parallel.
    ///
    /// The same products cut into tiles of 1, 2, 16, 32, 64 and 128 outputs answer the same bits (a direct-body job's tiles are wider).
    ///
    /// **Mutation caught:** a cell claimed one column off (the claim overlaps its neighbour and the job answers an error), a row
    /// written to the row before it, a one-row direct tile stored one output off.
    #[test]
    fn a_product_answers_the_locked_roads_bits_at_every_set_and_participant_count() {
        let mut state = 0x00c0_ffee_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let half = |value: f32| tenta_quant::f32_to_fp16(value).to_le_bytes();
        // 4,096 columns put even one activation row past `group`'s serial threshold, so every arm runs on the lease
        let columns = 4096_usize;
        // row-major planes of 40 rows and interleaved ones (the hybrid decoders' layout) of 128
        for (encoding, block_bytes, format, rows) in [
            (3_u32, 144_usize, IntFormat::Q4, 40_usize),
            (4, 210, IntFormat::Q6, 40),
            (7, 144, IntFormat::Q4, 128),
            (8, 210, IntFormat::Q6, 128),
            // `Q4_0` as a GGUF stores it (Gemma 4's matrices), against `Q8` activation blocks of 32
            (Q4_0_SOURCE, Q4_0_STEP_BYTES, IntFormat::Q8, 40),
        ] {
            let mut arena: Vec<u8> = Vec::new();
            for _ in 0..rows * columns / 256 {
                let start = arena.len();
                arena.extend((0..block_bytes).map(|_| (next() >> 24) as u8));
                if encoding == Q4_0_SOURCE {
                    for sub in 0..8 {
                        arena[start + sub * 18..start + sub * 18 + 2].copy_from_slice(&half(0.02));
                    }
                } else if format == IntFormat::Q4 {
                    arena[start..start + 2].copy_from_slice(&half(0.02));
                    arena[start + 2..start + 4].copy_from_slice(&half(0.01));
                } else {
                    arena[start + 208..start + 210].copy_from_slice(&half(0.02));
                }
            }
            let geometry = PlaneGeometry {
                encoding,
                rows,
                padding: 0,
                columns,
                block_bytes,
                length: arena.len() as u64,
                offset: 0,
            };
            for tokens in [1_usize, 5, 9, 40] {
                let input: Vec<f32> = (0..tokens * columns)
                    .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
                    .collect();
                let x = Activations::quantise(&input, tokens, columns, format).expect("q8");
                // two jobs of one group: rows 0..40 and rows 7..40 of the plane
                let cuts = [(0_usize, rows), (7, rows - 7)];
                let work: usize = cuts
                    .iter()
                    .map(|&(_, width)| tokens * width * columns)
                    .sum();
                assert!(work >= 1 << 18, "{tokens} rows would run serially");
                let reference: Vec<Vec<u32>> = cuts
                    .iter()
                    .map(|&(first, width)| {
                        let mut dummy = vec![0.0_f32; tokens * width];
                        let job = Job::over(&geometry, &arena, first, width, &x, &mut dummy, None)
                            .expect("job");
                        let locked = Mutex::new(vec![0.0_f32; tokens * width]);
                        for tile in 0..job.tasks() {
                            let at = tile * job.block;
                            job.compute(tile, Isa::configured(), &mut |row, values| {
                                let mut into =
                                    locked.lock().unwrap_or_else(PoisonError::into_inner);
                                into[row * width + at..row * width + at + values.len()]
                                    .copy_from_slice(values);
                                Ok(())
                            })
                            .expect("tile");
                        }
                        locked
                            .into_inner()
                            .unwrap()
                            .iter()
                            .map(|v| v.to_bits())
                            .collect()
                    })
                    .collect();
                assert!(reference[0].iter().any(|bits| *bits != 0));
                // the tile's width moves no bit: every width the job may be cut at, direct and tiled alike
                for (set, wide) in Isa::configured()
                    .kernel_sets()
                    .flat_map(|set| [1_usize, 2, 16, 32, 64, 128].map(|wide| (set, wide)))
                {
                    for (n, &(first, width)) in cuts.iter().enumerate() {
                        let mut out = vec![0.0_f32; tokens * width];
                        {
                            let job = Job::over(
                                &geometry,
                                &arena,
                                first,
                                width,
                                &x,
                                &mut out,
                                Some((wide, tokens)),
                            )
                            .expect("job");
                            let mut lease =
                                tenta_cpu_simd::pool::WorkerPool::global().lease_spanning(32);
                            crate::encoder_kernels::at_kernel_set(set, || {
                                product_group_in(&mut lease, std::slice::from_ref(&job))
                            })
                            .expect("product");
                        }
                        let bits: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
                        assert!(
                            bits == reference[n],
                            "{format:?} {tokens} rows, job {n}, tiles of {wide} at {set:?}"
                        );
                    }
                }
                for set in Isa::configured().kernel_sets() {
                    for participants in [1_usize, 2, 3, 8, 32] {
                        let mut outs: Vec<Vec<f32>> = cuts
                            .iter()
                            .map(|&(_, width)| vec![0.0_f32; tokens * width])
                            .collect();
                        {
                            let jobs: Vec<Job<'_>> = cuts
                                .iter()
                                .zip(outs.iter_mut())
                                .map(|(&(first, width), out)| {
                                    Job::over(&geometry, &arena, first, width, &x, out, None)
                                        .expect("job")
                                })
                                .collect();
                            let mut lease = tenta_cpu_simd::pool::WorkerPool::global()
                                .lease_spanning(participants);
                            crate::encoder_kernels::at_kernel_set(set, || {
                                product_group_in(&mut lease, &jobs)
                            })
                            .expect("product");
                        }
                        for (n, out) in outs.iter().enumerate() {
                            let bits: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
                            assert!(
                                bits == reference[n],
                                "{format:?} encoding {encoding}, {tokens} rows, job {n}, {participants} participants at {set:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// **A few-row product's tiles are the three widths the rule gives** (permanent): one activation row over planes of 2,048 outputs,
    /// row-major and interleaved, at 1,024 columns (tiles of 64: `FEW_ROWS_TILE`), 2,560 (32: the work bound) and 9,216 (16: the
    /// old rule's tile, the work bound past it); a prompt's rows keep the old rule's 16. The bits of every width are held by
    /// [`a_product_answers_the_locked_roads_bits_at_every_set_and_participant_count`].
    #[test]
    fn a_few_row_product_takes_the_tiles_its_plane_gives() {
        for (encoding, block_bytes) in [(3_u32, 144_usize), (7, 144), (4, 210), (8, 210)] {
            for (columns, tile) in [(1024_usize, 64_usize), (2560, 32), (9216, 16)] {
                let rows = 2048_usize;
                let arena = vec![0_u8; rows * columns / 256 * block_bytes];
                let geometry = PlaneGeometry {
                    encoding,
                    rows,
                    padding: 0,
                    columns,
                    block_bytes,
                    length: arena.len() as u64,
                    offset: 0,
                };
                let format = if block_bytes == 144 {
                    IntFormat::Q4
                } else {
                    IntFormat::Q6
                };
                for (tokens, expected) in [
                    (1_usize, tile),
                    (direct::DIRECT_AUTO_ROWS, tile),
                    (direct::DIRECT_AUTO_ROWS + 1, 16),
                ] {
                    let x = Activations::quantise(
                        &vec![0.25_f32; tokens * columns],
                        tokens,
                        columns,
                        format,
                    )
                    .expect("q8");
                    let mut out = vec![0.0_f32; tokens * rows];
                    let job =
                        Job::over(&geometry, &arena, 0, rows, &x, &mut out, None).expect("job");
                    assert_eq!(
                        job.block, expected,
                        "encoding {encoding}, {columns} columns, {tokens} rows"
                    );
                }
            }
        }
    }

    /// **A claim that meets another tile's columns is refused, and the job answers an error**, never a partly aliased write.
    #[test]
    fn a_tile_claimed_twice_answers_an_error() {
        let (rows, columns) = (16_usize, 256_usize);
        let arena: Vec<u8> = (0..rows * columns / 256 * 144)
            .map(|n| (n * 37) as u8)
            .collect();
        let geometry = PlaneGeometry {
            encoding: 3,
            rows,
            padding: 0,
            columns,
            block_bytes: 144,
            length: arena.len() as u64,
            offset: 0,
        };
        let input = vec![0.5_f32; columns];
        let x = Activations::quantise(&input, 1, columns, IntFormat::Q4).expect("q8");
        let mut out = vec![0.0_f32; rows];
        let job = Job::over(&geometry, &arena, 0, rows, &x, &mut out, None).expect("job");
        job.run(0, Isa::configured()).expect("the first claim");
        let error = job.run(0, Isa::configured()).expect_err("the second claim");
        assert!(error.to_string().contains("overlapping"), "{error}");
    }

    /// **One activation row through the direct body at the hybrid decoders' widths** (diagnostic, run by hand, release): the feed-forward gate's
    /// shape of Qwen3.5 0.8B (3,584 rows of 1,024 columns) and 4B (9,216 of 2,560) and a head-like plane (16,384 rows of 1,024),
    /// `Q4_K` and `Q6_K`, on a spanning lease of 32 participants as a hybrid step holds it, the best of 200 products.
    /// `cargo test -p tenta-backend-cpu --release --lib -- --ignored --nocapture one_row_direct_timing`
    #[test]
    #[ignore = "timing, run by hand"]
    fn one_row_direct_timing() {
        let mut state = 0x5eed_0f0e_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let half = |value: f32| tenta_quant::f32_to_fp16(value).to_le_bytes();
        for (rows, columns) in [(3584_usize, 1024_usize), (16_384, 1024), (9216, 2560)] {
            for (encoding, block_bytes, format) in
                [(3_u32, 144_usize, IntFormat::Q4), (4, 210, IntFormat::Q6)]
            {
                let mut arena: Vec<u8> = Vec::new();
                for _ in 0..rows * columns / 256 {
                    let start = arena.len();
                    arena.extend((0..block_bytes).map(|_| (next() >> 24) as u8));
                    if format == IntFormat::Q4 {
                        arena[start..start + 2].copy_from_slice(&half(0.02));
                        arena[start + 2..start + 4].copy_from_slice(&half(0.01));
                    } else {
                        arena[start + 208..start + 210].copy_from_slice(&half(0.02));
                    }
                }
                let geometry = PlaneGeometry {
                    encoding,
                    rows,
                    padding: 0,
                    columns,
                    block_bytes,
                    length: arena.len() as u64,
                    offset: 0,
                };
                let input: Vec<f32> = (0..columns)
                    .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
                    .collect();
                let x = Activations::quantise(&input, 1, columns, format).expect("q8");
                let mut out = vec![0.0_f32; rows];
                let mut lease = tenta_cpu_simd::pool::WorkerPool::global().lease_spanning(32);
                let best = (0..200)
                    .map(|_| {
                        let job =
                            Job::over(&geometry, &arena, 0, rows, &x, &mut out, None).expect("job");
                        let start = std::time::Instant::now();
                        product_group_in(&mut lease, std::slice::from_ref(&job)).expect("product");
                        start.elapsed().as_secs_f64() * 1e6
                    })
                    .fold(f64::INFINITY, f64::min);
                eprintln!("ONE-ROW {format:?} {rows} x {columns}: {best:8.1} us");
            }
        }
    }

    /// **A `Q4_0` plane's integer product is the product of its codes as GGUF defines them** (`(nibble − 8) · d`, the low
    /// nibbles the first 16 values of a block and the high nibbles the last 16): at every kernel set, each answer is within
    /// the `Q8` activations' rounding of the `f64` product of the dequantized row and the unquantised input.
    ///
    /// **Mutation caught:** the nibbles' halves swapped (low and high), the offset of 8 left out, a sub-block's scale read
    /// from the next sub-block.
    #[test]
    fn a_q4_0_product_reads_the_codes_as_gguf_defines_them() {
        let mut state = 0x0bad_5eed_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (rows, columns, tokens) = (24_usize, 512_usize, 3_usize);
        let mut arena = Vec::new();
        let mut weights = vec![0.0_f64; rows * columns];
        for row in 0..rows {
            for block in 0..columns / 32 {
                let scale = 0.01 + (next() % 100) as f32 / 5000.0;
                let stored = tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(scale));
                arena.extend_from_slice(&tenta_quant::f32_to_fp16(scale).to_le_bytes());
                for lane in 0..16 {
                    let byte = (next() >> 32) as u8;
                    arena.push(byte);
                    let at = row * columns + block * 32;
                    weights[at + lane] = f64::from((byte & 0x0f) as i8 - 8) * f64::from(stored);
                    weights[at + lane + 16] = f64::from((byte >> 4) as i8 - 8) * f64::from(stored);
                }
            }
        }
        let geometry = PlaneGeometry {
            encoding: Q4_0_SOURCE,
            rows,
            padding: 0,
            columns,
            block_bytes: Q4_0_STEP_BYTES,
            length: arena.len() as u64,
            offset: 0,
        };
        let input: Vec<f32> = (0..tokens * columns)
            .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let x = Activations::quantise(&input, tokens, columns, IntFormat::Q8).expect("q8");
        for set in Isa::configured().kernel_sets() {
            let mut out = vec![0.0_f32; tokens * rows];
            {
                let job = Job::over(&geometry, &arena, 0, rows, &x, &mut out, None).expect("job");
                crate::encoder_kernels::at_kernel_set(set, || product_group(&[job]))
                    .expect("product");
            }
            for token in 0..tokens {
                for row in 0..rows {
                    let exact: f64 = (0..columns)
                        .map(|c| weights[row * columns + c] * f64::from(input[token * columns + c]))
                        .sum();
                    let bound: f64 = (0..columns)
                        .map(|c| weights[row * columns + c].abs())
                        .sum::<f64>()
                        / 127.0;
                    let got = f64::from(out[token * rows + row]);
                    assert!(
                        (got - exact).abs() <= bound,
                        "row {row} token {token} at {set:?}: {got} against {exact} (bound {bound})"
                    );
                }
            }
        }
    }
}
