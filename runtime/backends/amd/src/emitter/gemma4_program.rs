// =============================================================================
// File: gemma4_program.rs
// Description: Gemma 4's program list on gfx1201 (ADR-0016 amendment of 2026-12-02, slice 5): the Q8 activation quantizer, the Q4_0, Q6_K and exact F16 products, the root-mean-square norm and the GELU-tanh gate, each program's workgroup and argument block, and the argument blocks a caller dispatches them with.
// Example: let args = ProductArguments::new(out, plane, codes, scales, sums, rows, k, tokens)?; runner.push(Gemma4Kernel::ProductQ4_0, args.workgroups(), &args.kernarg())?;
// =============================================================================

//! **The definitions are the CPU oracle's** (`tenta_backend_cpu::gemma4_oracle`; the programs' module comment in
//! kernel-forge's `gemma4` says how each is computed). A row's value is a function of its own activations and the
//! weights alone: one lane an output row, the tokens of a workgroup each summed alone, so a token answers the same
//! bits alone and in any batch.
//!
//! **The block kernels are the card's own** (the amendment's slice 5 row): the norm adds its squares in its own
//! order and roots by `v_sqrt_f32`, the GELU-tanh is binary32 over `v_exp_f32`; a step is held to the CPU's logits
//! within a stated tolerance, and solo to batch bit for bit (every program's row reads its own values alone).
//!
//! **Who dispatches them.** The engine that serves kind 16 (`kernels::gemma4`) and the card checks
//! (`kernels::gemma4_device_tests`).
//!
//! **Bounds.** Every program forms its byte offsets in 32 bits from a 64-bit base; the builders refuse an extent past
//! them before anything is dispatched. No product reads past its plane's last row, so a plane needs no guard bytes:
//! the `Q6_K` product reads a step from the dword below it and its last four bytes as two halves at the step's own
//! address.

use super::{Emitter, EmitterError, NativeModule};

/// Threads of the quantizer's workgroup: one lane a run of 32 values (kernel-forge's `QUANTIZE_THREADS`).
pub(crate) const GEMMA4_QUANTIZE_THREADS: u64 = 256;
/// Threads of a product's workgroup: one lane an output row (kernel-forge's `PRODUCT_THREADS`).
pub(crate) const GEMMA4_PRODUCT_THREADS: u64 = 64;
/// Tokens a product's workgroup carries (kernel-forge's `PRODUCT_TOKENS`).
pub(crate) const GEMMA4_PRODUCT_TOKENS: u64 = 4;
/// The quantizer's argument block.
const QUANTIZE_KERNARG_BYTES: u16 = 48;
/// A product's argument block.
const PRODUCT_KERNARG_BYTES: u16 = 64;
/// The norm's argument block, its workgroup (one segment) and the widest segment it takes.
const NORM_KERNARG_BYTES: u16 = 64;
pub(crate) const GEMMA4_NORM_THREADS: u64 = 256;
pub(crate) const GEMMA4_NORM_WIDEST: u64 = 2048;
/// The GELU gate's argument block and workgroup.
const GELU_KERNARG_BYTES: u16 = 40;
pub(crate) const GEMMA4_GELU_THREADS: u64 = 256;
/// The rotary's, the gather's and the scaled sum's workgroup, and their argument blocks.
pub(crate) const GEMMA4_ELEMENT_THREADS: u64 = 256;
const ROTARY_ARGUMENT_BYTES: u16 = 32;
const GATHER_KERNARG_BYTES: u16 = 40;
const SCALE_ADD_KERNARG_BYTES: u16 = 40;
/// The tiled attention's argument: the address of its seats' records.
const TILED_KERNARG_BYTES: u16 = 8;
/// **One row's entry of the row table** the attention and the key/value write read: the address of its seat's own
/// table row (`u32` block numbers from the seat's first block; a staged seat's is its stage's), its position, and a
/// word not read.
pub(crate) const GEMMA4_ROW_ENTRY_BYTES: usize = 16;

/// The row table's entry of one row (see [`GEMMA4_ROW_ENTRY_BYTES`]).
pub(crate) fn gemma4_row_entry(table_row: u64, position: u32) -> [u8; GEMMA4_ROW_ENTRY_BYTES] {
    let mut entry = [0_u8; GEMMA4_ROW_ENTRY_BYTES];
    entry[..8].copy_from_slice(&table_row.to_le_bytes());
    entry[8..12].copy_from_slice(&position.to_le_bytes());
    entry
}

/// The key/value write's argument block and the widest row it takes (kernel-forge's `KV_WRITE_WIDEST`).
const KV_WRITE_KERNARG_BYTES: u16 = 64;
pub(crate) const GEMMA4_KV_WRITE_WIDEST: u64 = 1024;

/// **Gemma 4's programs.**
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Gemma4Kernel {
    Quantize,
    ProductQ4_0,
    ProductQ6K,
    ProductF16,
    Norm,
    GeluGate,
    Rotary,
    Gather,
    ScaleAdd,
    KvWrite,
    AttentionTiledSliding,
    AttentionTiledFull,
}

impl Gemma4Kernel {
    pub(crate) const ALL: [Self; 12] = [
        Self::Quantize,
        Self::ProductQ4_0,
        Self::ProductQ6K,
        Self::ProductF16,
        Self::Norm,
        Self::GeluGate,
        Self::Rotary,
        Self::Gather,
        Self::ScaleAdd,
        Self::KvWrite,
        Self::AttentionTiledSliding,
        Self::AttentionTiledFull,
    ];

    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    pub(crate) const fn threads(self) -> u16 {
        match self {
            Self::Quantize => GEMMA4_QUANTIZE_THREADS as u16,
            Self::ProductQ4_0 | Self::ProductQ6K | Self::ProductF16 => {
                GEMMA4_PRODUCT_THREADS as u16
            }
            Self::Norm => GEMMA4_NORM_THREADS as u16,
            Self::GeluGate => GEMMA4_GELU_THREADS as u16,
            Self::Rotary | Self::Gather | Self::ScaleAdd | Self::KvWrite => {
                GEMMA4_ELEMENT_THREADS as u16
            }
            // a wave a head of 256; two split a head of 512
            Self::AttentionTiledSliding => 32,
            Self::AttentionTiledFull => 64,
        }
    }

    pub(crate) const fn kernarg_bytes(self) -> u16 {
        match self {
            Self::Quantize => QUANTIZE_KERNARG_BYTES,
            Self::ProductQ4_0 | Self::ProductQ6K | Self::ProductF16 => PRODUCT_KERNARG_BYTES,
            Self::Norm => NORM_KERNARG_BYTES,
            Self::GeluGate => GELU_KERNARG_BYTES,
            Self::Rotary => ROTARY_ARGUMENT_BYTES,
            Self::Gather => GATHER_KERNARG_BYTES,
            Self::ScaleAdd => SCALE_ADD_KERNARG_BYTES,
            Self::KvWrite => KV_WRITE_KERNARG_BYTES,
            Self::AttentionTiledSliding | Self::AttentionTiledFull => TILED_KERNARG_BYTES,
        }
    }

    /// The norm's eight wave sums and the attention's query head, tile weights and wave folds; no other program of the
    /// list holds local memory.
    pub(crate) const fn group_segment(self) -> u32 {
        match self {
            Self::Norm => 32,
            // the two waves' partial scores
            Self::AttentionTiledFull => 2048,
            _ => 0,
        }
    }

    /// The canonical 24-byte source record its manifest hashes.
    pub(super) fn source_ir(self) -> [u8; 24] {
        let name: &[u8] = match self {
            Self::Quantize => b"tf.gemma4.quantize",
            Self::ProductQ4_0 => b"tf.gemma4.q4_0",
            Self::ProductQ6K => b"tf.gemma4.q6_k",
            Self::ProductF16 => b"tf.gemma4.f16",
            Self::Norm => b"tf.gemma4.norm",
            Self::GeluGate => b"tf.gemma4.gelu",
            Self::Rotary => b"tf.gemma4.rotary",
            Self::Gather => b"tf.gemma4.gather",
            Self::ScaleAdd => b"tf.gemma4.scale_add",
            Self::KvWrite => b"tf.gemma4.kv_write",
            Self::AttentionTiledSliding => b"tf.gemma4.att_slide",
            Self::AttentionTiledFull => b"tf.gemma4.att_full",
        };
        let mut bytes = [0_u8; 24];
        bytes[..name.len()].copy_from_slice(name);
        bytes[20..22].copy_from_slice(&self.threads().to_le_bytes());
        bytes[22..24].copy_from_slice(&self.kernarg_bytes().to_le_bytes());
        bytes
    }

    /// Emits its code object.
    ///
    /// # Errors
    /// The emitter's own refusal; none is expected for a closed program.
    pub(crate) fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        match self {
            Self::Quantize => emitter.emit_gemma4_quantize(),
            Self::ProductQ4_0 => emitter.emit_gemma4_product_q4_0(),
            Self::ProductQ6K => emitter.emit_gemma4_product_q6_k(),
            Self::ProductF16 => emitter.emit_gemma4_product_f16(),
            Self::Norm => emitter.emit_gemma4_norm(),
            Self::GeluGate => emitter.emit_gemma4_gelu_gate(),
            Self::Rotary => emitter.emit_gemma4_rotary(),
            Self::Gather => emitter.emit_gemma4_gather(),
            Self::ScaleAdd => emitter.emit_gemma4_scale_add(),
            Self::KvWrite => emitter.emit_gemma4_kv_write(),
            Self::AttentionTiledSliding => emitter.emit_gemma4_attention_tiled_sliding(),
            Self::AttentionTiledFull => emitter.emit_gemma4_attention_tiled_full(),
        }
    }
}

/// A Gemma 4 argument refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gemma4ArgumentError(pub &'static str);

fn put_u64(block: &mut [u8], at: usize, value: u64) {
    block[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(block: &mut [u8], at: usize, value: u32) {
    block[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn below_offsets(bytes: u64, what: &'static str) -> Result<(), Gemma4ArgumentError> {
    if bytes >= 1 << 32 {
        return Err(Gemma4ArgumentError(what));
    }
    Ok(())
}

fn size(value: u64) -> Result<u32, Gemma4ArgumentError> {
    u32::try_from(value).map_err(|_| Gemma4ArgumentError("a Gemma 4 size past 32 bits"))
}

/// **The activation blocks a product reads**: `Q8` blocks of 32 values for a `Q4_0` plane, of 256 for a `Q6_K` one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ActivationBlock {
    Of32,
    Of256,
}

impl ActivationBlock {
    pub(crate) const fn values(self) -> u64 {
        match self {
            Self::Of32 => 32,
            Self::Of256 => 256,
        }
    }
}

/// **One quantization's arguments**: `rows` rows of `k` binary32 values into their codes (`rows · k` bytes), their
/// scales (`rows · k / B` binary32) and their sums of sixteen codes (`rows · k / 16` `i32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QuantizeArguments {
    values: u64,
    codes: u64,
    scales: u64,
    sums: u64,
    runs: u32,
    block: ActivationBlock,
}

impl QuantizeArguments {
    /// # Errors
    /// No row, a `k` that is not a multiple of 256 (every product's step), or an extent past 32-bit offsets.
    pub(crate) fn new(
        values: u64,
        codes: u64,
        scales: u64,
        sums: u64,
        rows: u64,
        k: u64,
        block: ActivationBlock,
    ) -> Result<Self, Gemma4ArgumentError> {
        if rows == 0 || k == 0 || !k.is_multiple_of(256) {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 quantization of no row or of a row not a multiple of 256",
            ));
        }
        below_offsets(
            rows * k * 4,
            "a Gemma 4 quantization's rows past 32-bit offsets",
        )?;
        Ok(Self {
            values,
            codes,
            scales,
            sums,
            runs: size(rows * k / 32)?,
            block,
        })
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(QUANTIZE_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.values);
        put_u64(&mut block, 0x08, self.codes);
        put_u64(&mut block, 0x10, self.scales);
        put_u64(&mut block, 0x18, self.sums);
        put_u32(&mut block, 0x20, self.runs);
        put_u32(
            &mut block,
            0x24,
            (self.block.values() / 32).trailing_zeros(),
        );
        block
    }

    pub(crate) fn workgroups(&self) -> u32 {
        self.runs.div_ceil(GEMMA4_QUANTIZE_THREADS as u32)
    }
}

/// **The encoding a product's plane holds.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlaneEncoding {
    /// The file's `Q4_0` blocks, row-major: against [`ActivationBlock::Of32`].
    Q4_0,
    /// The file's `Q6_K` blocks, row-major: against [`ActivationBlock::Of256`]. Nothing past the plane's last row
    /// is read.
    Q6K,
    /// IEEE half precision, row-major: against binary32 rows, exact.
    F16,
}

impl PlaneEncoding {
    /// Bytes of a row of `k` columns.
    pub(crate) const fn row_bytes(self, k: u64) -> u64 {
        match self {
            // an 18-byte block of 32 values; a 210-byte block of 256
            Self::Q4_0 => k / 32 * tenta_core_types::encoding_code::Q4_0_BLOCK_BYTES as u64,
            Self::Q6K => k / 256 * 210,
            Self::F16 => 2 * k,
        }
    }

    pub(crate) const fn kernel(self) -> Gemma4Kernel {
        match self {
            Self::Q4_0 => Gemma4Kernel::ProductQ4_0,
            Self::Q6K => Gemma4Kernel::ProductQ6K,
            Self::F16 => Gemma4Kernel::ProductF16,
        }
    }

    /// The activation blocks it reads, `None` for the exact product.
    #[cfg(test)]
    pub(crate) const fn activations(self) -> Option<ActivationBlock> {
        match self {
            Self::Q4_0 => Some(ActivationBlock::Of32),
            Self::Q6K => Some(ActivationBlock::Of256),
            Self::F16 => None,
        }
    }
}

/// **One product's arguments**: `out[t][o]` (rows `ldo` values apart) of a plane of `o` rows of `k` columns against
/// `tokens` activation rows: the quantizer's codes, scales and sums, or (`F16`) the binary32 rows in `codes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProductArguments {
    encoding: PlaneEncoding,
    out: u64,
    plane: u64,
    codes: u64,
    scales: u64,
    sums: u64,
    o: u32,
    k: u32,
    tokens: u32,
    ldo: u32,
}

impl ProductArguments {
    /// # Errors
    /// No row, column or token, a `k` that is not a multiple of 256, rows or a row's bytes past 24 bits, or an
    /// extent past 32-bit offsets.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        encoding: PlaneEncoding,
        out: u64,
        plane: u64,
        codes: u64,
        scales: u64,
        sums: u64,
        o: u64,
        k: u64,
        tokens: u64,
    ) -> Result<Self, Gemma4ArgumentError> {
        if o == 0 || tokens == 0 || k == 0 || !k.is_multiple_of(256) {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 product of no row or token, or of a K not a multiple of 256",
            ));
        }
        // a lane's row offset is `v_mul_u32_u24` of its row and the row's bytes: both below 2^24
        if o >= 1 << 24 || encoding.row_bytes(k) >= 1 << 24 {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 product's rows or row bytes past 24 bits",
            ));
        }
        below_offsets(
            o * encoding.row_bytes(k),
            "a Gemma 4 product's plane past 32-bit offsets",
        )?;
        below_offsets(
            tokens * k * 4,
            "a Gemma 4 product's activations past 32-bit offsets",
        )?;
        below_offsets(
            tokens * o * 4,
            "a Gemma 4 product's result past 32-bit offsets",
        )?;
        Ok(Self {
            encoding,
            out,
            plane,
            codes,
            scales,
            sums,
            o: size(o)?,
            k: size(k)?,
            tokens: size(tokens)?,
            ldo: size(o)?,
        })
    }

    /// The result's rows `ldo` values apart, `O` by default.
    ///
    /// # Errors
    /// A stride below the outputs or past 32-bit offsets.
    #[cfg(test)]
    pub(crate) fn with_stride(mut self, ldo: u64) -> Result<Self, Gemma4ArgumentError> {
        if ldo < u64::from(self.o) {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 product's row stride below its row",
            ));
        }
        below_offsets(
            u64::from(self.tokens) * ldo * 4,
            "a Gemma 4 product's result past 32-bit offsets",
        )?;
        self.ldo = size(ldo)?;
        Ok(self)
    }

    pub(crate) const fn kernel(&self) -> Gemma4Kernel {
        self.encoding.kernel()
    }

    /// `log2` of the token tiles the grid is cut into: the tiles rounded up to a power of two, the extra ones
    /// retiring at once.
    fn tile_shift(&self) -> u32 {
        u64::from(self.tokens)
            .div_ceil(GEMMA4_PRODUCT_TOKENS)
            .next_power_of_two()
            .trailing_zeros()
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(PRODUCT_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.plane);
        put_u64(&mut block, 0x10, self.codes);
        put_u64(&mut block, 0x18, self.scales);
        put_u64(&mut block, 0x20, self.sums);
        put_u32(&mut block, 0x28, self.o);
        put_u32(&mut block, 0x2c, self.k);
        put_u32(&mut block, 0x30, self.tokens);
        put_u32(&mut block, 0x34, self.ldo);
        put_u32(&mut block, 0x38, self.tile_shift());
        block
    }

    pub(crate) fn workgroups(&self) -> u32 {
        let rows = u64::from(self.o).div_ceil(GEMMA4_PRODUCT_THREADS);
        u32::try_from(rows << self.tile_shift()).unwrap_or(u32::MAX)
    }
}

/// **One norm's arguments**: `segments` segments of `width` values, each `(x · r) · w` (or `x · r` without a weight),
/// written into `out` or added into it, then multiplied by the scale at `scale` where one is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NormArguments {
    out: u64,
    x: u64,
    weight: u64,
    scale: u64,
    segments: u32,
    width: u32,
    epsilon_bits: u32,
    add: bool,
}

impl NormArguments {
    /// # Errors
    /// No segment, a width that is not a multiple of 256 up to [`GEMMA4_NORM_WIDEST`], or rows past 32-bit offsets.
    pub(crate) fn new(
        out: u64,
        x: u64,
        weight: Option<u64>,
        segments: u64,
        width: u64,
        epsilon: f32,
    ) -> Result<Self, Gemma4ArgumentError> {
        if segments == 0
            || width == 0
            || !width.is_multiple_of(GEMMA4_NORM_THREADS)
            || width > GEMMA4_NORM_WIDEST
        {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 norm of no segment or of a width not a multiple of 256 up to 2048",
            ));
        }
        below_offsets(
            segments * width * 4,
            "a Gemma 4 norm's rows past 32-bit offsets",
        )?;
        Ok(Self {
            out,
            x,
            weight: weight.unwrap_or(0),
            scale: 0,
            segments: size(segments)?,
            width: size(width)?,
            epsilon_bits: epsilon.to_bits(),
            add: false,
        })
    }

    /// The result added into `out` (`h += norm(x) · w`).
    pub(crate) const fn adding(mut self) -> Self {
        self.add = true;
        self
    }

    /// `out` multiplied by the binary32 at `scale` after (`layer_output_scale`).
    pub(crate) const fn scaled_by(mut self, scale: u64) -> Self {
        self.scale = scale;
        self
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(NORM_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.x);
        put_u64(&mut block, 0x10, self.weight);
        put_u64(&mut block, 0x18, self.scale);
        put_u32(&mut block, 0x20, self.segments);
        put_u32(&mut block, 0x24, self.width);
        put_u32(&mut block, 0x28, self.epsilon_bits);
        put_u32(&mut block, 0x2c, u32::from(self.add));
        #[allow(clippy::cast_precision_loss)]
        put_u32(&mut block, 0x30, (self.width as f32).to_bits());
        block
    }

    pub(crate) const fn workgroups(&self) -> u32 {
        self.segments
    }
}

/// **One GELU gate's arguments**: `out[i] = gelu(gate[i]) · other[j]` over `count` values, `j = i` or, with
/// [`GeluArguments::with_other_rows`], row `i / width` of the other operand `stride` values apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GeluArguments {
    out: u64,
    gate: u64,
    other: u64,
    count: u32,
    /// `log2` of the other operand's row; 31 reads it whole.
    shift: u32,
    stride: u32,
}

impl GeluArguments {
    /// # Errors
    /// No value, or values past 32-bit offsets.
    pub(crate) fn new(
        out: u64,
        gate: u64,
        other: u64,
        count: u64,
    ) -> Result<Self, Gemma4ArgumentError> {
        if count == 0 {
            return Err(Gemma4ArgumentError("a Gemma 4 GELU gate of no value"));
        }
        below_offsets(count * 4, "a Gemma 4 GELU gate past 32-bit offsets")?;
        Ok(Self {
            out,
            gate,
            other,
            count: size(count)?,
            shift: 31,
            stride: 0,
        })
    }

    /// The other operand read a row of `width` values (a power of two) at a time, its rows `stride` values apart: one
    /// layer's per-layer input inside rows of every layer's.
    ///
    /// # Errors
    /// A width that is not a power of two, a count that is not whole rows, a stride below the width, or rows past
    /// 32-bit offsets.
    pub(crate) fn with_other_rows(
        mut self,
        width: u64,
        stride: u64,
    ) -> Result<Self, Gemma4ArgumentError> {
        let count = u64::from(self.count);
        if !width.is_power_of_two() || !count.is_multiple_of(width) || stride < width {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 GELU gate's other rows not whole powers of two inside their stride",
            ));
        }
        below_offsets(
            (count / width) * stride * 4,
            "a Gemma 4 GELU gate's other rows past 32-bit offsets",
        )?;
        self.shift = width.trailing_zeros();
        self.stride = size(stride)?;
        Ok(self)
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(GELU_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.gate);
        put_u64(&mut block, 0x10, self.other);
        put_u32(&mut block, 0x18, self.count);
        put_u32(&mut block, 0x1c, self.shift);
        put_u32(&mut block, 0x20, self.stride);
        block
    }

    pub(crate) fn workgroups(&self) -> u32 {
        self.count.div_ceil(GEMMA4_GELU_THREADS as u32)
    }
}

/// **One rotary's arguments**: `rows` rows of `heads` heads of `2 · half` values turned in place by the rows' angle
/// tables (a row's `half` cosines, then its `half` sines).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RotaryArguments {
    rows: u64,
    angles: u64,
    pairs: u32,
    heads_half_shift: u32,
    half_shift: u32,
}

impl RotaryArguments {
    /// # Errors
    /// No row, head or pair, a head count or a half width that is not a power of two, or extents past 32-bit offsets.
    pub(crate) fn new(
        rows: u64,
        angles: u64,
        count: u64,
        heads: u64,
        half: u64,
    ) -> Result<Self, Gemma4ArgumentError> {
        if count == 0 || !heads.is_power_of_two() || !half.is_power_of_two() {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 rotary of no row, or of heads or a half width that is not a power of two",
            ));
        }
        below_offsets(
            count * heads * half * 2 * 4,
            "a Gemma 4 rotary's rows past 32-bit offsets",
        )?;
        Ok(Self {
            rows,
            angles,
            pairs: size(count * heads * half)?,
            heads_half_shift: (heads * half).trailing_zeros(),
            half_shift: half.trailing_zeros(),
        })
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(ROTARY_ARGUMENT_BYTES)];
        put_u64(&mut block, 0x00, self.rows);
        put_u64(&mut block, 0x08, self.angles);
        put_u32(&mut block, 0x10, self.pairs);
        put_u32(&mut block, 0x14, self.heads_half_shift);
        put_u32(&mut block, 0x18, self.half_shift);
        block
    }

    pub(crate) fn workgroups(&self) -> u32 {
        self.pairs.div_ceil(GEMMA4_ELEMENT_THREADS as u32)
    }
}

/// **One gather's arguments**: the rows of a `Q6_K` table of `table_rows` rows of `columns` values named by the tokens,
/// each value times `scale`, into one binary32 row a token. The tokens the card reads at `tokens` are the host's
/// `held`, every one of them below `table_rows`; the program bounds them again and writes a NaN row for a token past
/// the table, reading nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GatherArguments {
    out: u64,
    table: u64,
    tokens: u64,
    scale_bits: u32,
    steps: u32,
    count: u32,
    table_rows: u32,
}

impl GatherArguments {
    /// # Errors
    /// No token, a token at or past the table's rows, a width that is not whole 256-value steps, or a table or rows
    /// past 32-bit offsets.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        out: u64,
        table: u64,
        tokens: u64,
        held: &[u32],
        table_rows: u64,
        columns: u64,
        scale: f32,
    ) -> Result<Self, Gemma4ArgumentError> {
        let count = held.len() as u64;
        if count == 0 || columns == 0 || !columns.is_multiple_of(256) {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 gather of no token, or of a row not whole 256-value steps",
            ));
        }
        if held.iter().any(|token| u64::from(*token) >= table_rows) {
            return Err(Gemma4ArgumentError("a Gemma 4 token past its table"));
        }
        below_offsets(
            table_rows * PlaneEncoding::Q6K.row_bytes(columns),
            "a Gemma 4 gathered table past 32-bit offsets",
        )?;
        below_offsets(
            count * columns * 4,
            "a Gemma 4 gather's rows past 32-bit offsets",
        )?;
        Ok(Self {
            out,
            table,
            tokens,
            scale_bits: scale.to_bits(),
            steps: size(columns / 256)?,
            count: size(count)?,
            table_rows: size(table_rows)?,
        })
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(GATHER_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.table);
        put_u64(&mut block, 0x10, self.tokens);
        put_u32(&mut block, 0x18, self.scale_bits);
        put_u32(&mut block, 0x1c, self.steps);
        put_u32(&mut block, 0x20, self.table_rows);
        block
    }

    pub(crate) const fn workgroups(&self) -> u32 {
        self.count
    }
}

/// **One scaled sum's arguments**: `out[i] = (x[i] + y[i]) · s`, or `x[i] · s` with no `y`, over `count` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScaleAddArguments {
    out: u64,
    x: u64,
    y: Option<u64>,
    count: u32,
    scale_bits: u32,
}

impl ScaleAddArguments {
    /// # Errors
    /// No value, or values past 32-bit offsets.
    pub(crate) fn new(
        out: u64,
        x: u64,
        y: Option<u64>,
        count: u64,
        scale: f32,
    ) -> Result<Self, Gemma4ArgumentError> {
        if count == 0 {
            return Err(Gemma4ArgumentError("a Gemma 4 scaled sum of no value"));
        }
        below_offsets(count * 4, "a Gemma 4 scaled sum past 32-bit offsets")?;
        Ok(Self {
            out,
            x,
            y,
            count: size(count)?,
            scale_bits: scale.to_bits(),
        })
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(SCALE_ADD_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.x);
        put_u64(&mut block, 0x10, self.y.unwrap_or(0));
        put_u32(&mut block, 0x18, self.count);
        put_u32(&mut block, 0x1c, self.scale_bits);
        put_u32(&mut block, 0x20, u32::from(self.y.is_some()));
        block
    }

    pub(crate) fn workgroups(&self) -> u32 {
        self.count.div_ceil(GEMMA4_ELEMENT_THREADS as u32)
    }
}

/// **One key/value write's arguments**: `rows` rows of `width` binary32 keys and values into the pool at `place`, each row
/// at its seat's position (`row_table`: [`GEMMA4_ROW_ENTRY_BYTES`] a row, as the attention reads them).
///
/// **The program trusts the row table** as the attention does: the engine promises every row's position within its
/// seat's mapped blocks by a host check before the dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvWriteArguments {
    keys: u64,
    values: u64,
    place: PoolPlace,
    row_table: u64,
    rows: u32,
    width: u32,
}

impl KvWriteArguments {
    /// # Errors
    /// No row; a width of none or past [`GEMMA4_KV_WRITE_WIDEST`]; a place whose width passes its row; or rows past
    /// 32-bit offsets.
    pub(crate) fn new(
        keys: u64,
        values: u64,
        place: PoolPlace,
        row_table: u64,
        rows: u64,
        width: u64,
    ) -> Result<Self, Gemma4ArgumentError> {
        if rows == 0 || width == 0 || width > GEMMA4_KV_WRITE_WIDEST {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 key/value write of no row or of a width past the program's",
            ));
        }
        if (place.offset + width) * 2 > place.row_bytes {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 key/value write past its pool row",
            ));
        }
        below_offsets(
            rows * width * 4,
            "a Gemma 4 key/value write's rows past 32-bit offsets",
        )?;
        // the pool row's bytes and the place's offset are 32-bit words of the arguments
        size(place.row_bytes)?;
        size(place.offset)?;
        Ok(Self {
            keys,
            values,
            place,
            row_table,
            rows: size(rows)?,
            width: size(width)?,
        })
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(KV_WRITE_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.keys);
        put_u64(&mut block, 0x08, self.values);
        put_u64(&mut block, 0x10, self.place.keys);
        put_u64(&mut block, 0x18, self.place.values);
        put_u64(&mut block, 0x28, self.row_table);
        put_u32(&mut block, 0x30, self.place.row_bytes as u32);
        put_u32(&mut block, 0x34, self.place.offset as u32);
        put_u32(&mut block, 0x38, self.width);
        block
    }

    pub(crate) const fn workgroups(&self) -> u32 {
        self.rows
    }
}

/// **Where a layer's keys and values lie in the pool** for the attention and the key/value write: the key and value
/// arenas of its producer's pool row (`KvRows`' place, so a shared layer reads its producer's), a position's row
/// `row_bytes` apart, the layer's key heads from element `offset`, one head width apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolPlace {
    pub(crate) keys: u64,
    pub(crate) values: u64,
    pub(crate) row_bytes: u64,
    pub(crate) offset: u64,
}

/// **Query tiles of sixteen rows one seat's slot of the tiled attention holds** (kernel-forge's
/// `GEMMA4_TILED_SLOT_TILES`): a wave's rows of one seat.
pub(crate) const GEMMA4_TILED_SLOT_TILES: u32 = 8;
/// Bytes of one seat's record of the tiled attention (kernel-forge's `SEAT_RECORD_BYTES`).
pub(crate) const GEMMA4_SEAT_RECORD_BYTES: usize = 64;

/// **One seat's record of the tiled attention** (`gemma4_attention_tiled_*`): the argument block a dispatch of that
/// seat's rows alone carries. `rows` consecutive query rows of one seat from position `first`, its table row of `u32`
/// blocks, the layer's keys and values at `place`, the queries and the answers at their first row.
///
/// **The program trusts the record as the key/value write trusts its row table**: the engine promises every row's
/// position within its seat's mapped blocks before the dispatch, in its admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TiledAttentionRecord {
    out: u64,
    queries: u64,
    place: PoolPlace,
    table: u64,
    first: u32,
    rows: u32,
}

impl TiledAttentionRecord {
    /// # Errors
    /// No row, more rows than a seat's slot, a pool row other than the program's 512 halves, or a first position past
    /// 32 bits.
    pub(crate) fn new(
        out: u64,
        queries: u64,
        place: PoolPlace,
        table: u64,
        first: usize,
        rows: usize,
    ) -> Result<Self, Gemma4ArgumentError> {
        if rows == 0 || rows > (GEMMA4_TILED_SLOT_TILES * 16) as usize {
            return Err(Gemma4ArgumentError(
                "a tiled attention record of one to a slot's rows",
            ));
        }
        if place.row_bytes != 1024 {
            return Err(Gemma4ArgumentError(
                "a tiled attention over a pool row of 512 halves",
            ));
        }
        let first = u32::try_from(first)
            .map_err(|_| Gemma4ArgumentError("a first position past 32 bits"))?;
        Ok(Self {
            out,
            queries,
            place,
            table,
            first,
            rows: rows as u32,
        })
    }

    /// The record's bytes: out `0x00`, queries `0x08`, keys `0x10`, values `0x18`, the table row `0x20`, the first
    /// position `0x30`, the layer's first element `0x34`, the rows `0x38`.
    pub(crate) fn bytes(&self) -> [u8; GEMMA4_SEAT_RECORD_BYTES] {
        let mut block = [0_u8; GEMMA4_SEAT_RECORD_BYTES];
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.queries);
        put_u64(&mut block, 0x10, self.place.keys);
        put_u64(&mut block, 0x18, self.place.values);
        put_u64(&mut block, 0x20, self.table);
        put_u32(&mut block, 0x30, self.first);
        put_u32(&mut block, 0x34, self.place.offset as u32);
        put_u32(&mut block, 0x38, self.rows);
        block
    }
}

/// The tiled attention's workgroups over `seats` records: a slot of tiles times eight heads a seat.
pub(crate) const fn tiled_attention_workgroups(seats: u32) -> u32 {
    seats * GEMMA4_TILED_SLOT_TILES * 8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(block: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(block[at..at + 4].try_into().expect("4"))
    }

    /// **The grid is the rows' tiles times the token tiles rounded up to a power of two**, and a shape a program
    /// cannot take is refused before anything runs.
    #[test]
    fn the_grid_and_the_blocks_follow_the_shape() {
        let decode =
            ProductArguments::new(PlaneEncoding::Q4_0, 1, 2, 3, 4, 5, 1536, 1536, 1).expect("one");
        assert_eq!(decode.workgroups(), 24);
        assert_eq!(word(&decode.kernarg(), 0x38), 0);
        let batch =
            ProductArguments::new(PlaneEncoding::Q4_0, 1, 2, 3, 4, 5, 2048, 1536, 13).expect("13");
        // 13 tokens are four tiles: 32 row tiles shifted by two
        assert_eq!(batch.workgroups(), 32 << 2);
        assert_eq!(word(&batch.kernarg(), 0x30), 13);
        assert_eq!(word(&batch.kernarg(), 0x34), 2048);
        let strided = batch.with_stride(4096).expect("a stride");
        assert_eq!(word(&strided.kernarg(), 0x34), 4096);
        assert!(batch.with_stride(100).is_err());
        assert!(ProductArguments::new(PlaneEncoding::Q6K, 1, 2, 3, 4, 5, 8, 1000, 1).is_err());
        assert!(ProductArguments::new(PlaneEncoding::F16, 1, 2, 3, 4, 5, 0, 256, 1).is_err());
        // a token at or past the table's rows is refused before any dispatch
        assert!(GatherArguments::new(1, 2, 3, &[0, 9], 10, 256, 1.0).is_ok());
        assert!(GatherArguments::new(1, 2, 3, &[0, 10], 10, 256, 1.0).is_err());
        assert!(GatherArguments::new(1, 2, 3, &[], 10, 256, 1.0).is_err());
        let block = GatherArguments::new(1, 2, 3, &[4], 10, 512, 2.0)
            .expect("the arguments")
            .kernarg();
        assert_eq!((word(&block, 0x1c), word(&block, 0x20)), (2, 10));
        // a lane's row offset is a 24-bit product
        assert!(
            ProductArguments::new(PlaneEncoding::Q4_0, 1, 2, 3, 4, 5, 1 << 24, 256, 1).is_err()
        );
        assert!(
            ProductArguments::new(PlaneEncoding::Q4_0, 1, 2, 3, 4, 5, (1 << 24) - 1, 256, 1)
                .is_ok()
        );
        assert!(ProductArguments::new(PlaneEncoding::F16, 1, 2, 3, 4, 5, 1, 1 << 23, 1).is_err());
        assert_eq!(PlaneEncoding::Q4_0.row_bytes(1536), 864);
        assert_eq!(PlaneEncoding::Q6K.row_bytes(1536), 1260);
        assert_eq!(PlaneEncoding::F16.row_bytes(1536), 3072);
        let quantize =
            QuantizeArguments::new(1, 2, 3, 4, 3, 1536, ActivationBlock::Of256).expect("q");
        assert_eq!(quantize.workgroups(), 1);
        assert_eq!(word(&quantize.kernarg(), 0x20), 144);
        assert_eq!(word(&quantize.kernarg(), 0x24), 3);
        assert!(QuantizeArguments::new(1, 2, 3, 4, 3, 1000, ActivationBlock::Of32).is_err());
        let norm = NormArguments::new(1, 2, None, 24, 256, 1e-6).expect("heads");
        assert_eq!(norm.workgroups(), 24);
        assert_eq!(word(&norm.kernarg(), 0x2c), 0);
        assert_eq!(word(&norm.adding().scaled_by(9).kernarg(), 0x2c), 1);
        assert_eq!(word(&norm.kernarg(), 0x30), 256.0_f32.to_bits());
        assert!(NormArguments::new(1, 2, None, 1, 2304, 1e-6).is_err());
        assert!(NormArguments::new(1, 2, None, 1, 100, 1e-6).is_err());
        assert_eq!(
            GeluArguments::new(1, 2, 3, 257).expect("gelu").workgroups(),
            2
        );
    }

    /// **A seat's record of the tiled attention is the argument block kernel-forge's all-seats program reads**, and a
    /// record the program cannot take is refused before anything runs.
    ///
    /// **Mutation caught:** a field at another offset, the slot's rows bound by anything but its eight tiles, or the
    /// grid other than eight tiles of eight heads a seat.
    #[test]
    fn a_tiled_attention_record_is_the_programs_argument_block() {
        let place = PoolPlace {
            keys: 0x1000,
            values: 0x2000,
            row_bytes: 1024,
            offset: 256,
        };
        let record =
            TiledAttentionRecord::new(0x10, 0x20, place, 0x30, 700, 128).expect("a record");
        let bytes = record.bytes();
        let long = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8"));
        assert_eq!(
            [long(0x00), long(0x08), long(0x10), long(0x18), long(0x20)],
            [0x10, 0x20, 0x1000, 0x2000, 0x30]
        );
        assert_eq!(long(0x28), 0);
        assert_eq!(
            [word(&bytes, 0x30), word(&bytes, 0x34), word(&bytes, 0x38)],
            [700, 256, 128]
        );
        assert!(TiledAttentionRecord::new(0x10, 0x20, place, 0x30, 0, 0).is_err());
        assert!(TiledAttentionRecord::new(0x10, 0x20, place, 0x30, 0, 129).is_err());
        let wide = PoolPlace {
            row_bytes: 2048,
            ..place
        };
        assert!(TiledAttentionRecord::new(0x10, 0x20, wide, 0x30, 0, 1).is_err());
        assert_eq!(GEMMA4_SEAT_RECORD_BYTES, 64);
        assert_eq!(tiled_attention_workgroups(3), 3 * 64);
    }

    #[test]
    fn every_program_states_its_block_and_workgroup() {
        for kernel in Gemma4Kernel::ALL {
            // (the tiled attention's block is the address of its seats' records)
            assert!(kernel.kernarg_bytes() >= 8 && kernel.kernarg_bytes() <= 128);
            assert!(kernel.threads() > 0);
            assert_eq!(Gemma4Kernel::ALL[kernel.index()], kernel);
        }
    }
}
