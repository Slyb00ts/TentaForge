// =============================================================================
// File: shape.rs
// Description: Kernel shapes this backend computes, validated before anything reaches the device.
// Example: let shape = GemvShape::new(BlockFormat::Q4K, 5120, 17408)?; shape.weight_bytes()
// =============================================================================
//! These checks hold on every platform, so they are compiled and tested off macOS too.

use tenta_quant::{
    K_QUANT_ELEMENTS, Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES,
    Q8_0_ELEMENTS,
};

use crate::error::MetalError;

/// Bytes in one `f32` or `u32`.
const ELEMENT_BYTES: usize = 4;
/// The widest attention head the decode kernel holds: eight elements per lane.
pub const MAX_ATTENTION_WIDTH: u32 = 256;
/// The largest element count a kernel indexes with a 32-bit thread index. Kernels step an index
/// by up to 1024 threads at a time, so a count closer to `u32::MAX` than that would wrap the index
/// and loop or skip elements; the margin keeps every step below the wrap.
pub const MAX_INDEXED_ELEMENTS: u32 = u32::MAX - 4096;

fn indexed(kernel: &'static str, factors: &[u32]) -> Result<u32, MetalError> {
    factors
        .iter()
        .try_fold(1u32, |product, factor| product.checked_mul(*factor))
        .filter(|elements| *elements <= MAX_INDEXED_ELEMENTS)
        .ok_or_else(|| {
            invalid(kernel)(format!(
                "{factors:?} is more than {MAX_INDEXED_ELEMENTS} indexed elements"
            ))
        })
}

fn invalid(kernel: &'static str) -> impl Fn(String) -> MetalError {
    move |reason| MetalError::InvalidShape { kernel, reason }
}

fn bytes_of(kernel: &'static str, factors: &[u32]) -> Result<usize, MetalError> {
    factors
        .iter()
        .try_fold(ELEMENT_BYTES, |product, factor| {
            product.checked_mul(*factor as usize)
        })
        .ok_or_else(|| invalid(kernel)(format!("{factors:?} overflows")))
}

/// A GGUF block encoding a weight matrix is stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockFormat {
    Q4K,
    /// `Q5_K`: 176 bytes a block of 256 — `d`, `dmin`, twelve packed bytes of scales and minima,
    /// 32 bytes of fifth bits, 128 bytes of low nibbles (the published layout, ADR-0016 code 121
    /// keeps the blocks whole).
    Q5K,
    Q6K,
    Q80,
    /// ADR-0016's resident Q8 (destination code 6): a 256-element step of eight fp16 scales and
    /// 256 values stored XOR `0x80`, 272 bytes.
    Q8Step,
    /// Exact affine resident steps: F32 scale/bias pairs followed by half-split code chunks.
    Affine(tenta_execution_artifact::AffineResident),
    /// Resident BF16 (destination code 71): a 256-element step of 512 bytes, the values' bits in
    /// the half-precision product's lane order (`bf16_resident_offset`).
    Bf16,
    /// Resident MXFP4 (destination code 95): eight E8M0 scales then 128 bytes of E2M1 codes,
    /// 136 bytes a 256-element step (`relay_mxfp4_step`).
    Mxfp4,
    /// Resident NVFP4 (destination code 5): sixteen E4M3 group scales then 128 bytes of E2M1
    /// codes, 144 bytes a 256-element step (`pack_nvfp4_row`).
    Nvfp4,
    /// The file's `Q4_0` as stored (Gemma 4's matrices): a 256-element step of eight 18-byte blocks, each an fp16
    /// scale `d` then sixteen bytes, the low nibbles its elements 0-15 and the high ones 16-31; a weight is
    /// `f16(d · (q − 8))`.
    Q40,
    /// Row-major fp16 weights as the file stores them (Gemma 4's per-layer model projection): 512 bytes a 256-element
    /// step, each weight itself.
    F16,
}

/// Bytes of a 256-element step of the file's `Q4_0`: eight blocks of an fp16 scale and sixteen code bytes.
pub const Q4_0_STEP_BYTES: usize = 8 * 18;
/// Bytes of a 256-element step of row-major fp16 weights.
pub const F16_STEP_BYTES: usize = 256 * 2;

/// The largest row-group shift a matrix layout takes: ADR-0016 interleaves rows by 32.
pub const MAX_GROUP_SHIFT: u32 = 5;

impl BlockFormat {
    pub const fn block_elements(self) -> u32 {
        match self {
            Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8Step
            | Self::Bf16
            | Self::Mxfp4
            | Self::Nvfp4
            | Self::Q40
            | Self::F16 => K_QUANT_ELEMENTS as u32,
            Self::Q80 => Q8_0_ELEMENTS as u32,
            Self::Affine(_) => 128,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => Q4_K_BLOCK_BYTES,
            Self::Q5K => Q5_K_BLOCK_BYTES,
            Self::Q6K => Q6_K_BLOCK_BYTES,
            Self::Q80 => Q8_0_BLOCK_BYTES,
            // Eight Q8_0 blocks re-laid: their eight fp16 scales together, then their 256 values.
            Self::Q8Step => 8 * Q8_0_BLOCK_BYTES,
            Self::Affine(setting) => setting.step_bytes(),
            Self::Bf16 => tenta_execution_artifact::BF16_STEP_BYTES,
            Self::Mxfp4 => tenta_execution_artifact::MXFP4_STEP_BYTES,
            Self::Nvfp4 => tenta_execution_artifact::NVFP4_STEP_BYTES,
            Self::Q40 => Q4_0_STEP_BYTES,
            Self::F16 => F16_STEP_BYTES,
        }
    }
}

/// A block-encoded matrix of `rows` rows, each `columns` long, multiplied by one `f32` vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvShape {
    format: BlockFormat,
    rows: u32,
    columns: u32,
    /// log2 of the rows a group holds its blocks together for; zero is row after row.
    group_shift: u32,
}

impl GemvShape {
    pub fn new(format: BlockFormat, rows: u32, columns: u32) -> Result<Self, MetalError> {
        let refuse = invalid(match format {
            BlockFormat::Q4K => "q4_k_product",
            BlockFormat::Q5K => "q5_k_product",
            BlockFormat::Q6K => "q6_k_product",
            BlockFormat::Q80 => "q8_0_product",
            BlockFormat::Q8Step => "q8_step_product",
            BlockFormat::Affine(_) => "affine_product",
            BlockFormat::Bf16 => "bf16_product",
            BlockFormat::Mxfp4 => "mxfp4_product",
            BlockFormat::Nvfp4 => "nvfp4_product",
            BlockFormat::Q40 => "q4_0_product",
            BlockFormat::F16 => "f16_product",
        });
        if rows == 0 || columns == 0 {
            return Err(refuse(format!("{rows} rows by {columns} columns is empty")));
        }
        let elements = format.block_elements();
        if !columns.is_multiple_of(elements) {
            return Err(refuse(format!(
                "{columns} columns is not a whole number of {elements}-element blocks"
            )));
        }
        let shape = Self {
            format,
            rows,
            columns,
            group_shift: 0,
        };
        shape
            .checked_weight_bytes()
            .ok_or_else(|| refuse(format!("{rows} rows by {columns} columns overflows")))?;
        Ok(shape)
    }

    /// **The same matrix in ADR-0016's interleaved layout**: rows in groups of `1 << shift`, each
    /// group holding one step of all its rows together. A row count that is not a whole number of
    /// groups reads the first `rows` rows of a layout padded to whole groups — the recurrence's 16
    /// gate rows inside the 32-row group the producer stores them in — and the weights it requires
    /// are the padded layout's. Refused for a shift past [`MAX_GROUP_SHIFT`].
    pub fn with_group_shift(self, shift: u32) -> Result<Self, MetalError> {
        if shift > MAX_GROUP_SHIFT {
            return Err(invalid("gemv")(format!(
                "a group of 2^{shift} rows is past the 2^{MAX_GROUP_SHIFT} ADR-0016 groups by"
            )));
        }
        let shape = Self {
            group_shift: shift,
            ..self
        };
        shape
            .checked_weight_bytes()
            .ok_or_else(|| invalid("gemv")(format!("{} padded rows overflow", self.rows)))?;
        Ok(shape)
    }

    pub const fn group_shift(self) -> u32 {
        self.group_shift
    }

    pub const fn format(self) -> BlockFormat {
        self.format
    }

    pub const fn rows(self) -> u32 {
        self.rows
    }

    pub const fn columns(self) -> u32 {
        self.columns
    }

    pub const fn blocks_per_row(self) -> u32 {
        self.columns / self.format.block_elements()
    }

    pub fn weight_bytes(self) -> usize {
        self.checked_weight_bytes()
            .expect("checked when the shape was made")
    }

    pub const fn input_bytes(self) -> usize {
        self.columns as usize * ELEMENT_BYTES
    }

    pub const fn output_bytes(self) -> usize {
        self.rows as usize * ELEMENT_BYTES
    }

    /// The rows the layout stores: whole groups of `1 << group_shift`.
    const fn stored_rows(self) -> usize {
        let group = 1_usize << self.group_shift;
        (self.rows as usize).div_ceil(group) * group
    }

    fn checked_weight_bytes(self) -> Option<usize> {
        self.stored_rows()
            .checked_mul(self.blocks_per_row() as usize)?
            .checked_mul(self.format.block_bytes())
    }
}

/// `rows` rows of `columns` `f32`s, each normalised by its root mean square and scaled by one
/// shared weight vector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RmsNormShape {
    rows: u32,
    columns: u32,
    epsilon: f32,
    /// Elements from one input row's start to the next: `columns` unless set by
    /// [`RmsNormShape::with_input_stride`]. The output is always contiguous.
    input_stride: u32,
}

impl RmsNormShape {
    pub fn new(rows: u32, columns: u32, epsilon: f32) -> Result<Self, MetalError> {
        let refuse = invalid("rms_norm_f32");
        if rows == 0 || columns == 0 {
            return Err(refuse(format!("{rows} rows by {columns} columns is empty")));
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(refuse(format!(
                "epsilon {epsilon} is not a positive finite number"
            )));
        }
        bytes_of("rms_norm_f32", &[rows, columns])?;
        indexed("rms_norm_f32", &[columns])?;
        Ok(Self {
            rows,
            columns,
            epsilon,
            input_stride: columns,
        })
    }

    /// **The same norm over input rows `stride` elements apart** — a head's query inside Qwen's
    /// interleaved `[query | gate]` projection is read at stride 512 and written contiguously, which
    /// de-interleaves it in the same pass. The stride is at least the row.
    pub fn with_input_stride(self, stride: u32) -> Result<Self, MetalError> {
        let refuse = invalid("rms_norm_f32");
        if stride < self.columns {
            return Err(refuse(format!(
                "an input stride of {stride} is shorter than a row of {}",
                self.columns
            )));
        }
        bytes_of("rms_norm_f32", &[self.rows, stride])?;
        Ok(Self {
            input_stride: stride,
            ..self
        })
    }

    pub const fn input_stride(self) -> u32 {
        self.input_stride
    }

    /// The input bytes the last row ends at.
    pub const fn input_bytes(self) -> usize {
        ((self.rows as usize - 1) * self.input_stride as usize + self.columns as usize)
            * ELEMENT_BYTES
    }

    pub const fn rows(self) -> u32 {
        self.rows
    }

    pub const fn columns(self) -> u32 {
        self.columns
    }

    pub const fn epsilon(self) -> f32 {
        self.epsilon
    }

    pub const fn matrix_bytes(self) -> usize {
        self.rows as usize * self.columns as usize * ELEMENT_BYTES
    }

    pub const fn weight_bytes(self) -> usize {
        self.columns as usize * ELEMENT_BYTES
    }
}

/// The number of `u32`s a fill writes over a buffer of `bytes`.
pub fn fill_elements(bytes: usize) -> Result<u32, MetalError> {
    let refuse = invalid("fill_u32");
    if !bytes.is_multiple_of(ELEMENT_BYTES) {
        return Err(refuse(format!(
            "{bytes} bytes is not a whole number of u32s"
        )));
    }
    let count = u32::try_from(bytes / ELEMENT_BYTES)
        .map_err(|_| refuse(format!("{bytes} bytes is more than u32::MAX elements")))?;
    indexed("fill_u32", &[count])
}

/// `count` `f32`s combined element by element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElementwiseShape {
    count: u32,
}

impl ElementwiseShape {
    pub fn new(count: u32) -> Result<Self, MetalError> {
        if count == 0 {
            return Err(invalid("elementwise")("no elements".to_owned()));
        }
        indexed("elementwise", &[count])?;
        Ok(Self { count })
    }

    pub const fn count(self) -> u32 {
        self.count
    }

    pub const fn bytes(self) -> usize {
        self.count as usize * ELEMENT_BYTES
    }
}

/// Which elements of a head a rotary pair joins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotaryPairing {
    /// Element `p` with `p + rotary_width / 2`, as Qwen and NeoX lay a head out.
    Split,
    /// Element `2p` with `2p + 1`.
    Adjacent,
}

/// `rows` rows of `heads` heads of `head_width` `f32`s, whose first `rotary_width` elements rotate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotaryShape {
    rows: u32,
    heads: u32,
    head_width: u32,
    rotary_width: u32,
    pairing: RotaryPairing,
}

impl RotaryShape {
    pub fn new(
        rows: u32,
        heads: u32,
        head_width: u32,
        rotary_width: u32,
        pairing: RotaryPairing,
    ) -> Result<Self, MetalError> {
        let refuse = invalid("rotary_f32");
        if rows == 0 || heads == 0 || rotary_width == 0 {
            return Err(refuse(format!(
                "{rows} rows, {heads} heads, {rotary_width} rotary elements is empty"
            )));
        }
        if !rotary_width.is_multiple_of(2) || rotary_width > head_width {
            return Err(refuse(format!(
                "{rotary_width} rotary elements is odd or wider than a {head_width}-element head"
            )));
        }
        bytes_of("rotary_f32", &[rows, heads, head_width])?;
        indexed("rotary_f32", &[rows, heads, rotary_width / 2])?;
        indexed("rotary_f32", &[rows, rotary_width])?;
        Ok(Self {
            rows,
            heads,
            head_width,
            rotary_width,
            pairing,
        })
    }

    pub const fn rows(self) -> u32 {
        self.rows
    }

    pub const fn heads(self) -> u32 {
        self.heads
    }

    pub const fn head_width(self) -> u32 {
        self.head_width
    }

    pub const fn pairs(self) -> u32 {
        self.rotary_width / 2
    }

    pub const fn pairing(self) -> RotaryPairing {
        self.pairing
    }

    pub const fn values_bytes(self) -> usize {
        self.rows as usize * self.heads as usize * self.head_width as usize * ELEMENT_BYTES
    }

    pub const fn table_bytes(self) -> usize {
        self.rows as usize * self.pairs() as usize * 2 * ELEMENT_BYTES
    }

    /// The `(cos, sin)` table for one position per row, computed on the host exactly as the CPU
    /// reference computes it: frequency `base^(-2p / rotary_width)`, angle `position * frequency`.
    pub fn table(self, base: f32, positions: &[u32]) -> Result<Vec<f32>, MetalError> {
        let refuse = invalid("rotary_f32");
        if positions.len() != self.rows as usize {
            return Err(refuse(format!(
                "{} positions for {} rows",
                positions.len(),
                self.rows
            )));
        }
        if !base.is_finite() || base <= 0.0 {
            return Err(refuse(format!(
                "frequency base {base} is not positive and finite"
            )));
        }
        let mut table = Vec::with_capacity(self.table_bytes() / ELEMENT_BYTES);
        for position in positions {
            for pair in 0..self.pairs() {
                let frequency = base.powf(-((2 * pair) as f32) / self.rotary_width as f32);
                let (sin, cos) = (*position as f32 * frequency).sin_cos();
                table.extend([cos, sin]);
            }
        }
        Ok(table)
    }

    /// **The `(cos, sin)` table of the host's angles** (`tenta_schedule::rotary`, the one definition every engine
    /// reads, Gemma 4's slice 5): `frequencies` one a pair, each row's angles at its position by `rotary_angles`, laid
    /// out as [`Self::table`] lays its own.
    pub fn table_of(self, frequencies: &[f64], positions: &[u32]) -> Result<Vec<f32>, MetalError> {
        let refuse = invalid("rotary_f32");
        if positions.len() != self.rows as usize || frequencies.len() != self.pairs() as usize {
            return Err(refuse(format!(
                "{} positions and {} frequencies for {} rows of {} pairs",
                positions.len(),
                frequencies.len(),
                self.rows,
                self.pairs()
            )));
        }
        let mut angles = vec![0.0_f32; 2 * frequencies.len()];
        let mut table = Vec::with_capacity(self.table_bytes() / ELEMENT_BYTES);
        for position in positions {
            tenta_schedule::rotary::rotary_angles(frequencies, *position as usize, &mut angles);
            let (cosines, sines) = angles.split_at(frequencies.len());
            for (cos, sin) in cosines.iter().zip(sines) {
                table.extend([*cos, *sin]);
            }
        }
        Ok(table)
    }

    /// The `(cos, sin)` table for three position ids a row (`[t, row, col]`, the IMROPE layout of
    /// the Qwen 3.8 language model): pair `p` turns by the id of the stream
    /// [`tenta_schedule::imrope::imrope_stream`] names for it, at the frequency `p` has in
    /// [`Self::table`]. A row whose three ids are equal gets exactly that row of [`Self::table`].
    pub fn table_ids(self, base: f32, ids: &[[u32; 3]]) -> Result<Vec<f32>, MetalError> {
        let refuse = invalid("rotary_f32");
        if ids.len() != self.rows as usize {
            return Err(refuse(format!(
                "{} position triples for {} rows",
                ids.len(),
                self.rows
            )));
        }
        if !base.is_finite() || base <= 0.0 {
            return Err(refuse(format!(
                "frequency base {base} is not positive and finite"
            )));
        }
        let mut table = Vec::with_capacity(self.table_bytes() / ELEMENT_BYTES);
        for row in ids {
            for pair in 0..self.pairs() {
                let frequency = base.powf(-((2 * pair) as f32) / self.rotary_width as f32);
                let position = row[tenta_schedule::imrope::imrope_stream(pair as usize)];
                let (sin, cos) = (position as f32 * frequency).sin_cos();
                table.extend([cos, sin]);
            }
        }
        Ok(table)
    }
}

/// The bytes of one whole greedy pick record (`GreedyPickRepr`: token, candidates, value bits,
/// reserved), as `pick_rows_f32` writes it.
pub const PICK_RECORD_BYTES: usize = 16;

/// **What `pick_rows_f32` writes a picked row**: the whole 16-byte record, or its token alone (a
/// drafter's next token, read by the next gather of the same command buffer or by the host).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickRecord {
    Whole,
    Token,
}

impl PickRecord {
    /// The words written a picked row.
    pub const fn words(self) -> u32 {
        match self {
            Self::Whole => 4,
            Self::Token => 1,
        }
    }
}

/// **The greedy pick of `picks` rows of a buffer of `f32` rows `width` wide**
/// (`GreedyPickRepr::of_row` of each), the rows named by a list of row indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickShape {
    picks: u32,
    width: u32,
    record: PickRecord,
}

impl PickShape {
    pub fn new(picks: u32, width: u32, record: PickRecord) -> Result<Self, MetalError> {
        if picks == 0 || width == 0 {
            return Err(invalid("pick_rows_f32")(format!(
                "{picks} picks of rows {width} wide"
            )));
        }
        indexed("pick_rows_f32", &[width])?;
        Ok(Self {
            picks,
            width,
            record,
        })
    }

    pub const fn picks(self) -> u32 {
        self.picks
    }

    pub const fn width(self) -> u32 {
        self.width
    }

    pub const fn record(self) -> PickRecord {
        self.record
    }

    /// The bytes of one row of values.
    pub const fn row_bytes(self) -> usize {
        self.width as usize * ELEMENT_BYTES
    }

    /// The bytes of the row index list.
    pub const fn index_bytes(self) -> usize {
        self.picks as usize * ELEMENT_BYTES
    }

    /// The bytes the picks write.
    pub const fn output_bytes(self) -> usize {
        self.picks as usize * self.record.words() as usize * ELEMENT_BYTES
    }
}

/// The bytes of one sampling-parameter record as `sample_rows_f32` reads it (`SampleParams`: the
/// scale, the nucleus mass, the top-k bound, a zero word, the seed and the generator counter).
pub const SAMPLE_PARAMS_BYTES: usize = 32;

/// The bytes of one `JudgedDraft` as `judge_rows_f32` reads it: sixteen candidates, their weights, the weights' sum, the
/// proposed token's lane and the count of candidates.
pub const JUDGED_DRAFT_BYTES: usize = 144;

/// **The sampled pick of `picks` rows of a buffer of `f32` rows `width` wide**
/// (`SampledPickRepr::of_row` of each under its own parameters). One list buffer carries the row
/// index of pick `p` at word `index_base + p` and, from byte `params_offset`, the
/// [`SAMPLE_PARAMS_BYTES`] record of pick `p` at record `p`; pick `p` writes its 16-byte record at
/// record `record_base + p`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleShape {
    picks: u32,
    width: u32,
    record_base: u32,
    index_base: u32,
    params_offset: u32,
}

impl SampleShape {
    pub fn new(
        picks: u32,
        width: u32,
        record_base: u32,
        index_base: u32,
        params_offset: u32,
    ) -> Result<Self, MetalError> {
        if picks == 0 || width == 0 || !params_offset.is_multiple_of(8) {
            return Err(invalid("sample_rows_f32")(format!(
                "{picks} picks of rows {width} wide, parameters at byte {params_offset}"
            )));
        }
        indexed("sample_rows_f32", &[width])?;
        Ok(Self {
            picks,
            width,
            record_base,
            index_base,
            params_offset,
        })
    }

    pub const fn picks(self) -> u32 {
        self.picks
    }

    pub const fn width(self) -> u32 {
        self.width
    }

    pub const fn record_base(self) -> u32 {
        self.record_base
    }

    pub const fn index_base(self) -> u32 {
        self.index_base
    }

    pub const fn params_offset(self) -> u32 {
        self.params_offset
    }

    /// The bytes of one row of values.
    pub const fn row_bytes(self) -> usize {
        self.width as usize * ELEMENT_BYTES
    }

    /// The bytes the list buffer must hold: the indices and the parameters.
    pub const fn list_bytes(self) -> usize {
        let indices = (self.index_base as usize + self.picks as usize) * ELEMENT_BYTES;
        let params = self.params_offset as usize + self.picks as usize * SAMPLE_PARAMS_BYTES;
        if indices > params { indices } else { params }
    }

    /// The byte `judge_rows_f32` reads the picks' drafts from: behind their parameters.
    pub const fn judged_offset(self) -> usize {
        self.params_offset as usize + self.picks as usize * SAMPLE_PARAMS_BYTES
    }

    /// The bytes the records end at (the base included).
    pub const fn output_bytes(self) -> usize {
        (self.record_base as usize + self.picks as usize) * PICK_RECORD_BYTES
    }
}

/// `tokens` rows of a `vocabulary`-row block-encoded table, dequantised to `f32` rows of
/// `columns`: the embedding gather.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherShape {
    format: BlockFormat,
    vocabulary: u32,
    columns: u32,
    tokens: u32,
    /// As [`GemvShape::group_shift`]: zero is the row-major table, five ADR-0016's interleaved one
    /// (the tied `Q6_K` embedding of the Qwen3.5 hybrid, code 8).
    group_shift: u32,
}

impl GatherShape {
    pub fn new(
        format: BlockFormat,
        vocabulary: u32,
        columns: u32,
        tokens: u32,
    ) -> Result<Self, MetalError> {
        let refuse = invalid("rows_f32");
        if matches!(
            format,
            BlockFormat::Q80 | BlockFormat::Q40 | BlockFormat::F16
        ) {
            return Err(refuse(format!("{format:?} rows have no gather kernel")));
        }
        if tokens == 0 {
            return Err(refuse("no tokens".to_owned()));
        }
        let table = GemvShape::new(format, vocabulary, columns).map_err(|error| match error {
            MetalError::InvalidShape { reason, .. } => refuse(reason),
            other => other,
        })?;
        bytes_of("rows_f32", &[tokens, columns])?;
        Ok(Self {
            format: table.format(),
            vocabulary,
            columns,
            tokens,
            group_shift: 0,
        })
    }

    pub const fn format(self) -> BlockFormat {
        self.format
    }

    pub const fn vocabulary(self) -> u32 {
        self.vocabulary
    }

    /// **The same gather over ADR-0016's interleaved table** (see [`GemvShape::with_group_shift`]).
    pub fn with_group_shift(self, shift: u32) -> Result<Self, MetalError> {
        GemvShape::new(self.format, self.vocabulary, self.columns)?.with_group_shift(shift)?;
        Ok(Self {
            group_shift: shift,
            ..self
        })
    }

    pub const fn group_shift(self) -> u32 {
        self.group_shift
    }

    pub const fn tokens(self) -> u32 {
        self.tokens
    }

    pub const fn blocks_per_row(self) -> u32 {
        self.columns / self.format.block_elements()
    }

    pub const fn table_bytes(self) -> usize {
        let group = 1_usize << self.group_shift;
        (self.vocabulary as usize).div_ceil(group)
            * group
            * self.blocks_per_row() as usize
            * self.format.block_bytes()
    }

    pub const fn token_bytes(self) -> usize {
        self.tokens as usize * ELEMENT_BYTES
    }

    pub const fn output_bytes(self) -> usize {
        self.tokens as usize * self.columns as usize * ELEMENT_BYTES
    }
}

/// `tokens` query rows of `query_heads` heads against a cache of `kv_heads` heads, every head
/// `width` `f32`s. Query row `t` sits at position `history + t` and attends causally to positions
/// `0 ..= history + t`; decode is one row. Scores are multiplied by `scale` (the model's query
/// scale; the reference models use `1 / sqrt(width)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionShape {
    query_heads: u32,
    kv_heads: u32,
    width: u32,
    tokens: u32,
    history: u32,
    scale: f32,
}

/// Whole-input attention, bidirectional or causal, optionally limited to an inclusive sliding
/// radius, over `rows` query rows of one or several inputs laid one after another. The inputs and
/// the query rows each owns are named by `tiles` (see `EncoderTile` in the kernel source): a tile
/// is up to [`ENCODER_TILE_ROWS`] rows of one input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EncoderAttentionShape {
    pub(crate) query_heads: u32,
    pub(crate) kv_heads: u32,
    pub(crate) width: u32,
    pub(crate) rows: u32,
    pub(crate) tiles: u32,
    /// The cache positions the inputs span from the table's first entry: what the table is
    /// checked for.
    pub(crate) reach: u32,
    pub(crate) radius: u32,
    pub(crate) scale: f32,
    pub(crate) causal: bool,
}

/// The query rows one tile of an encoder attention dispatch owns, at most.
pub const ENCODER_TILE_ROWS: u32 = 64;

impl EncoderAttentionShape {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        query_heads: u32,
        kv_heads: u32,
        width: u32,
        rows: u32,
        tiles: u32,
        reach: u32,
        radius: Option<u32>,
        scale: f32,
    ) -> Result<Self, MetalError> {
        let refuse = invalid("encoder_attention_paged_f16");
        if query_heads == 0
            || kv_heads == 0
            || rows == 0
            || tiles == 0
            || reach == 0
            || !query_heads.is_multiple_of(kv_heads)
        {
            return Err(refuse(
                "empty or incompatible attention heads/rows".to_owned(),
            ));
        }
        if width == 0 || width > 512 || !scale.is_finite() || scale <= 0.0 {
            return Err(refuse(
                "unsupported head width or attention scale".to_owned(),
            ));
        }
        indexed("encoder_attention_paged_f16", &[rows, tiles])?;
        bytes_of("encoder_attention_paged_f16", &[rows, query_heads, width])?;
        bytes_of("encoder_attention_paged_f16", &[rows, kv_heads, width])?;
        Ok(Self {
            query_heads,
            kv_heads,
            width,
            rows,
            tiles,
            reach,
            radius: radius.unwrap_or(u32::MAX),
            scale,
            causal: false,
        })
    }

    /// Every query reads only keys up to its own position when the model declares causal attention.
    pub const fn with_causal(self, causal: bool) -> Self {
        Self { causal, ..self }
    }

    pub const fn query_bytes(self) -> usize {
        self.rows as usize * self.query_heads as usize * self.width as usize * ELEMENT_BYTES
    }

    /// The bytes of the tile table this shape reads: five words a tile.
    pub const fn tile_bytes(self) -> usize {
        self.tiles as usize * ENCODER_TILE_WORDS * 4
    }
}

/// The words of one tile of an encoder attention dispatch: `row_base`, `tokens`, `block_base`,
/// `first`, `rows`.
pub const ENCODER_TILE_WORDS: usize = 5;

impl AttentionShape {
    pub fn new(
        query_heads: u32,
        kv_heads: u32,
        width: u32,
        tokens: u32,
        history: u32,
        scale: f32,
    ) -> Result<Self, MetalError> {
        let refuse = invalid("attention_f32");
        if !scale.is_finite() || scale <= 0.0 {
            return Err(refuse(format!(
                "scale {scale} is not a positive finite number"
            )));
        }
        if query_heads == 0 || kv_heads == 0 || width == 0 || tokens == 0 {
            return Err(refuse(format!(
                "{query_heads} query heads, {kv_heads} key heads, width {width}, \
                 {tokens} tokens is empty"
            )));
        }
        if !query_heads.is_multiple_of(kv_heads) {
            return Err(refuse(format!(
                "{query_heads} query heads do not divide into {kv_heads} key heads"
            )));
        }
        if width > MAX_ATTENTION_WIDTH {
            return Err(refuse(format!(
                "width {width} exceeds {MAX_ATTENTION_WIDTH}"
            )));
        }
        let positions = history
            .checked_add(tokens)
            .filter(|positions| *positions <= MAX_INDEXED_ELEMENTS)
            .ok_or_else(|| refuse(format!("{history} + {tokens} positions overflows")))?;
        bytes_of("attention_f32", &[positions, kv_heads, width])?;
        bytes_of("attention_f32", &[tokens, query_heads, width])?;
        Ok(Self {
            query_heads,
            kv_heads,
            width,
            tokens,
            history,
            scale,
        })
    }

    pub const fn query_heads(self) -> u32 {
        self.query_heads
    }

    pub const fn kv_heads(self) -> u32 {
        self.kv_heads
    }

    pub const fn width(self) -> u32 {
        self.width
    }

    pub const fn tokens(self) -> u32 {
        self.tokens
    }

    pub const fn history(self) -> u32 {
        self.history
    }

    pub const fn scale(self) -> f32 {
        self.scale
    }

    pub const fn query_bytes(self) -> usize {
        self.tokens as usize * self.query_heads as usize * self.width as usize * ELEMENT_BYTES
    }

    /// The cache rows the last query row reads: every position up to and including its own.
    pub const fn cache_bytes(self) -> usize {
        (self.history as usize + self.tokens as usize)
            * self.kv_heads as usize
            * self.width as usize
            * ELEMENT_BYTES
    }
}

/// `tokens` rows of `row_elements` `f32`s written into a cache at rows `first_row ..`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppendShape {
    row_elements: u32,
    first_row: u32,
    tokens: u32,
}

impl AppendShape {
    pub fn new(row_elements: u32, first_row: u32, tokens: u32) -> Result<Self, MetalError> {
        let refuse = invalid("kv_append_f32");
        if row_elements == 0 || tokens == 0 {
            return Err(refuse(format!(
                "{tokens} rows of {row_elements} elements is empty"
            )));
        }
        indexed("kv_append_f32", &[tokens, row_elements])?;
        let rows = first_row
            .checked_add(tokens)
            .ok_or_else(|| refuse(format!("rows from {first_row} plus {tokens} overflow")))?;
        bytes_of("kv_append_f32", &[rows, row_elements])?;
        Ok(Self {
            row_elements,
            first_row,
            tokens,
        })
    }

    pub const fn count(self) -> u32 {
        self.tokens * self.row_elements
    }

    /// The first cache element written: 64 bits, since a cache can hold more than `u32::MAX`.
    pub const fn first_element(self) -> u64 {
        self.first_row as u64 * self.row_elements as u64
    }

    /// The kernel's `AppendParams`: the element count, then the first element as its low and
    /// high 32-bit words.
    pub const fn words(self) -> [u32; 3] {
        let first = self.first_element();
        [self.count(), first as u32, (first >> 32) as u32]
    }

    pub const fn source_bytes(self) -> usize {
        self.count() as usize * ELEMENT_BYTES
    }

    /// The cache bytes the last written row ends at.
    pub const fn cache_bytes(self) -> usize {
        (self.first_row as usize + self.tokens as usize)
            * self.row_elements as usize
            * ELEMENT_BYTES
    }
}

/// Bytes in one `half` cache element.
const HALF_BYTES: usize = 2;
/// Bytes of one FP8 scale (`f32`), kept for every position and key head.
const FP8_SCALE_BYTES: usize = 4;

/// **How a paged cache stores a row** (ADR-0050, the plan's `kv-cache-key` / `kv-cache-value`
/// roles): `Half` is two bytes an element, the format every cache had before ABI 29's follow-up;
/// `Fp8` is one E4M3 byte an element under one `f32` scale a position and key head of `head_width`
/// elements (`max |x| / 448`), the scales after the codes of each block, so a block stays one byte
/// range that a copy of whole blocks moves without knowing the format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheFormat {
    Half,
    Fp8 { head_width: u32 },
}

/// Which plane of a paged cache a dispatch reads or writes: a pair of formats may store its keys and
/// its values differently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPlane {
    Key,
    Value,
}

/// **A paged key or value cache**: `blocks` blocks of `block_positions` positions, each position
/// one row of `row_elements` elements (every key-value head of one layer) in the cache's
/// [`KvCacheFormat`]. A sequence's position `p` lives in block `table[p / block_positions]`; the
/// table is the caller's, and every kernel that reads it is refused unless each entry it will read
/// names a block below `blocks`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPaging {
    row_elements: u32,
    block_positions: u32,
    blocks: u32,
    format: KvCacheFormat,
}

impl KvPaging {
    /// A half-precision cache.
    pub fn new(row_elements: u32, block_positions: u32, blocks: u32) -> Result<Self, MetalError> {
        Self::with_format(row_elements, block_positions, blocks, KvCacheFormat::Half)
    }

    pub fn with_format(
        row_elements: u32,
        block_positions: u32,
        blocks: u32,
        format: KvCacheFormat,
    ) -> Result<Self, MetalError> {
        let refuse = invalid("paged cache");
        if row_elements == 0 || block_positions == 0 || blocks == 0 {
            return Err(refuse(format!(
                "{blocks} blocks of {block_positions} positions of {row_elements} elements is empty"
            )));
        }
        if let KvCacheFormat::Fp8 { head_width } = format {
            // Eight codes are read as one word pair, and a position's scales start four-byte aligned.
            if head_width == 0
                || !head_width.is_multiple_of(8)
                || !row_elements.is_multiple_of(head_width)
                || !block_positions.is_multiple_of(4)
            {
                return Err(refuse(format!(
                    "a row of {row_elements} elements is not whole FP8 heads of {head_width} \
                     (a multiple of 8) in blocks of {block_positions} positions"
                )));
            }
        }
        // Every element index a kernel forms is a 64-bit row times the row width; the cache's
        // byte length must also fit this host.
        let paging = Self {
            row_elements,
            block_positions,
            blocks,
            format,
        };
        paging
            .plane_block_bytes_checked()
            .and_then(|(keys, values)| keys.max(values).checked_mul(blocks as usize))
            .ok_or_else(|| refuse("the cache's byte length overflows".to_owned()))?;
        Ok(paging)
    }

    /// The same cache cut for `blocks` blocks.
    pub fn with_blocks(self, blocks: u32) -> Result<Self, MetalError> {
        Self::with_format(self.row_elements, self.block_positions, blocks, self.format)
    }

    pub const fn row_elements(self) -> u32 {
        self.row_elements
    }

    pub const fn block_positions(self) -> u32 {
        self.block_positions
    }

    pub const fn blocks(self) -> u32 {
        self.blocks
    }

    pub const fn format(self) -> KvCacheFormat {
        self.format
    }

    /// The bytes of one block of the key plane and of the value plane, or `None` past 64 bits.
    fn plane_block_bytes_checked(self) -> Option<(usize, usize)> {
        let positions = self.block_positions as usize;
        let row = self.row_elements as usize;
        let full = positions.checked_mul(row)?;
        Some(match self.format {
            KvCacheFormat::Half => {
                let bytes = full.checked_mul(HALF_BYTES)?;
                (bytes, bytes)
            }
            KvCacheFormat::Fp8 { head_width } => {
                let heads = row / head_width as usize;
                let bytes =
                    full.checked_add(positions.checked_mul(heads)?.checked_mul(FP8_SCALE_BYTES)?)?;
                (bytes, bytes)
            }
        })
    }

    /// The bytes of one block of the key cache.
    pub const fn key_block_bytes(self) -> usize {
        let positions = self.block_positions as usize;
        let row = self.row_elements as usize;
        match self.format {
            KvCacheFormat::Half => positions * row * HALF_BYTES,
            KvCacheFormat::Fp8 { head_width } => {
                positions * row + positions * (row / head_width as usize) * FP8_SCALE_BYTES
            }
        }
    }

    /// The bytes of one block of the value cache.
    pub const fn value_block_bytes(self) -> usize {
        let positions = self.block_positions as usize;
        let row = self.row_elements as usize;
        match self.format {
            KvCacheFormat::Half => positions * row * HALF_BYTES,
            KvCacheFormat::Fp8 { head_width } => {
                positions * row + positions * (row / head_width as usize) * FP8_SCALE_BYTES
            }
        }
    }

    /// The bytes of the whole key cache.
    pub const fn key_cache_bytes(self) -> usize {
        self.key_block_bytes() * self.blocks as usize
    }

    /// The bytes of the whole value cache.
    pub const fn value_cache_bytes(self) -> usize {
        self.value_block_bytes() * self.blocks as usize
    }

    /// The table entries a sequence of `positions` positions reads.
    pub const fn table_entries(self, positions: u32) -> u32 {
        positions.div_ceil(self.block_positions)
    }

    /// **Checks a table for `positions` positions**: long enough, and every entry it will read
    /// names a block of this cache. `table` is the table's bytes, little-endian `u32`s.
    pub fn admit_table(self, table: &[u8], positions: u32) -> Result<(), MetalError> {
        self.admit_table_from(table, 0, positions)
    }

    /// **Checks a table for positions `first .. positions`**: long enough for `positions`, and every entry from the one
    /// that holds `first` names a block of this cache. A dispatch that reads no position below `first` admits no entry
    /// below it: a ring lane's entries below its window name blocks it gave back (ADR-0069 amendment of 2026-12-05,
    /// decision 2), never read.
    pub fn admit_table_from(
        self,
        table: &[u8],
        first: u32,
        positions: u32,
    ) -> Result<(), MetalError> {
        let refuse = invalid("paged cache");
        let entries = self.table_entries(positions) as usize;
        let needed = entries * ELEMENT_BYTES;
        let bytes = table.get(..needed).ok_or_else(|| {
            refuse(format!(
                "the block table holds {} bytes where {needed} are needed for {positions} positions",
                table.len()
            ))
        })?;
        let skipped = (first / self.block_positions) as usize;
        for (index, entry) in bytes
            .as_chunks::<ELEMENT_BYTES>()
            .0
            .iter()
            .enumerate()
            .skip(skipped)
        {
            let block = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
            if block >= self.blocks {
                return Err(refuse(format!(
                    "table entry {index} names block {block} of a {}-block cache",
                    self.blocks
                )));
            }
        }
        Ok(())
    }
}

/// **One Gemma 4 attention dispatch over a pool laid out by `tenta_pool_runtime::KvRows`** (ADR-0016 amendment of
/// 2026-12-02, slice 7): `tokens` rows of one seat at positions `history ..`, `query_heads` heads of `width` (Gemma 4's 256 for
/// a sliding layer and 512 for a full one, Muse Glimmer's 128 for both) over `kv_heads` key heads read at `offset` elements into the pool's rows of
/// `paging.row_elements()` halves, a row at position `p` seeing `max(0, p + 1 − window) ..= p` (`window` `None`: from
/// position 0). The cache is half precision; the scores' scale is one (Gemma's) unless [`Self::with_scale`] names
/// another (Muse Glimmer's): the kernels multiply every score by `scale · log2 e` either way, so a scale of one is the
/// bits it always was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemma4AttentionShape {
    paging: KvPaging,
    query_heads: u32,
    kv_heads: u32,
    width: u32,
    tokens: u32,
    history: u32,
    offset: u32,
    window: Option<u32>,
    /// The scores' scale, as its bits (one unless [`Self::with_scale`]).
    scale: u32,
}

/// The head widths Gemma 4's attention instances are compiled for (`GEMMA4_ATTENTION_INSTANCES`): Gemma 4's 256 and
/// 512, Muse Glimmer's 128.
pub const GEMMA4_ATTENTION_WIDTHS: [u32; 3] = [128, 256, 512];

impl Gemma4AttentionShape {
    /// # Errors
    /// [`MetalError::InvalidShape`] for a narrow cache, a head width with no instance, query heads that are not whole
    /// groups of at most sixteen a key head (a decode SIMD group's sixteen fragment rows), an offset off a four-element boundary, heads that pass the pool's row, a
    /// window of zero, no rows, or positions that overflow.
    pub fn new(
        paging: KvPaging,
        (query_heads, kv_heads, width): (u32, u32, u32),
        tokens: u32,
        history: u32,
        offset: u32,
        window: Option<u32>,
    ) -> Result<Self, MetalError> {
        let refuse = invalid("gemma4_attention");
        if paging.format() != KvCacheFormat::Half {
            return Err(refuse(format!(
                "a {:?} cache: Gemma 4's attention reads half rows",
                paging.format()
            )));
        }
        if !GEMMA4_ATTENTION_WIDTHS.contains(&width) {
            return Err(refuse(format!("no instance reads heads of {width}")));
        }
        if kv_heads == 0
            || tokens == 0
            || !query_heads.is_multiple_of(kv_heads)
            || query_heads / kv_heads == 0
            || query_heads / kv_heads > 16
        {
            return Err(refuse(format!(
                "{query_heads} query heads over {kv_heads} key heads, {tokens} rows"
            )));
        }
        // the halves are read four at a time, eight bytes aligned
        if !offset.is_multiple_of(4)
            || u64::from(offset) + u64::from(kv_heads) * u64::from(width)
                > u64::from(paging.row_elements())
        {
            return Err(refuse(format!(
                "{kv_heads} key heads of {width} at offset {offset} of a row of {}",
                paging.row_elements()
            )));
        }
        if window == Some(0) {
            return Err(refuse("a window of no position".to_owned()));
        }
        let positions = history
            .checked_add(tokens)
            .filter(|positions| *positions <= MAX_INDEXED_ELEMENTS)
            .ok_or_else(|| refuse(format!("{history} + {tokens} positions overflows")))?;
        bytes_of("gemma4_attention", &[tokens, query_heads, width])?;
        bytes_of(
            "gemma4_attention",
            &[positions.div_ceil(64), tokens, query_heads, width + 2],
        )?;
        Ok(Self {
            paging,
            query_heads,
            kv_heads,
            width,
            tokens,
            history,
            offset,
            window,
            scale: 1.0_f32.to_bits(),
        })
    }

    /// **The same dispatch with the scores scaled by `scale`** (Muse Glimmer's `1/√128`, its query's multiplier folded
    /// in or not as the model's definition says); the shape's own is one.
    ///
    /// # Errors
    /// [`MetalError::InvalidShape`] for a scale that is not a positive finite number.
    pub fn with_scale(self, scale: f32) -> Result<Self, MetalError> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(invalid("gemma4_attention")(format!("a scale of {scale}")));
        }
        Ok(Self {
            scale: scale.to_bits(),
            ..self
        })
    }

    /// The scores' scale.
    pub const fn scale(self) -> f32 {
        f32::from_bits(self.scale)
    }

    pub const fn paging(self) -> KvPaging {
        self.paging
    }

    /// **The same walk over another arena of the pool's rows** (ADR-0069 B3): the stream window's or the tier's
    /// mapping, a block of `paging` holding a pool row's block as the pool's does (the same row, so the same place).
    #[must_use]
    pub const fn with_paging(self, paging: KvPaging) -> Self {
        Self { paging, ..self }
    }

    pub const fn query_heads(self) -> u32 {
        self.query_heads
    }

    pub const fn kv_heads(self) -> u32 {
        self.kv_heads
    }

    pub const fn width(self) -> u32 {
        self.width
    }

    pub const fn tokens(self) -> u32 {
        self.tokens
    }

    pub const fn history(self) -> u32 {
        self.history
    }

    pub const fn offset(self) -> u32 {
        self.offset
    }

    pub const fn window(self) -> Option<u32> {
        self.window
    }

    /// Bytes of the queries and of the output: `tokens` rows of `query_heads` heads of `width` `f32`s.
    pub const fn query_bytes(self) -> usize {
        self.tokens as usize * self.query_heads as usize * self.width as usize * ELEMENT_BYTES
    }

    /// Bytes of the queries' half copy the prompt walk reads: the rows of [`Self::query_bytes`] in half precision.
    pub const fn half_query_bytes(self) -> usize {
        self.query_bytes() / 2
    }

    /// Positions of the seat the dispatch reads: its history and its rows.
    pub const fn positions(self) -> u32 {
        self.history + self.tokens
    }

    /// **The lowest position any row of the dispatch reads**, rounded down to its 64-position chunk: a walk starts at
    /// the chunk of its first row's lowest visible position (zero without a window).
    pub const fn first_read(self) -> u32 {
        match self.window {
            Some(window) => (self.history + 1).saturating_sub(window) / 64 * 64,
            None => 0,
        }
    }

    /// Chunks of 64 positions of the longest row, the partials' records a (row, head).
    pub const fn chunks(self) -> usize {
        (self.positions() as usize).div_ceil(64)
    }

    /// Bytes of the decode partials: a `[maximum, denominator, width values]` record a (row, head, chunk).
    pub const fn partials_bytes(self) -> usize {
        self.tokens as usize
            * self.query_heads as usize
            * self.chunks()
            * (self.width as usize + 2)
            * ELEMENT_BYTES
    }

    /// The kernels' `Gemma4Reading`: the pool row's elements, the layer's offset in it, the window (0: none).
    pub fn reading_words(self) -> [u32; 3] {
        [
            self.paging.row_elements(),
            self.offset,
            self.window.unwrap_or(0),
        ]
    }
}

/// **The carry the prompt's attention keeps between two parts of a span** (`crate::kernels::PromptPart`, ADR-0069 B3):
/// each SIMD group of sixteen rows of each of `query_heads` heads, 32 lanes of four floats and half a head of `width`
/// of accumulation. One figure for the kernel's admission and for the working set's price.
#[must_use]
pub const fn prompt_carry_bytes(query_heads: usize, tokens: usize, width: usize) -> usize {
    query_heads * tokens.div_ceil(16) * 32 * (4 + width / 2) * std::mem::size_of::<f32>()
}

/// **The carry Gemma 4's prompt walk keeps between two parts of a span** (`gemma4_prompt_carry`): `query_heads` heads
/// of `tokens.div_ceil(16)` threadgroups of four SIMD groups of 32 lanes, each lane four floats and an eighth of a head
/// of `width` of accumulation.
#[must_use]
pub const fn gemma4_prompt_carry_bytes(query_heads: usize, tokens: usize, width: usize) -> usize {
    query_heads * tokens.div_ceil(16) * 4 * 32 * (4 + width / 8) * std::mem::size_of::<f32>()
}

/// `tokens` rows of `row_elements` `f32`s appended to a paged half cache at positions
/// `first_position ..`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedAppendShape {
    paging: KvPaging,
    first_position: u32,
    tokens: u32,
}

impl PagedAppendShape {
    pub fn new(paging: KvPaging, first_position: u32, tokens: u32) -> Result<Self, MetalError> {
        let refuse = invalid("kv_append_paged_f16");
        if tokens == 0 {
            return Err(refuse("no rows".to_owned()));
        }
        indexed("kv_append_paged_f16", &[tokens, paging.row_elements()])?;
        first_position
            .checked_add(tokens)
            .ok_or_else(|| refuse(format!("{first_position} + {tokens} positions overflow")))?;
        Ok(Self {
            paging,
            first_position,
            tokens,
        })
    }

    pub const fn paging(self) -> KvPaging {
        self.paging
    }

    pub const fn first_position(self) -> u32 {
        self.first_position
    }

    pub const fn tokens(self) -> u32 {
        self.tokens
    }

    /// One past the last position written.
    pub const fn positions(self) -> u32 {
        self.first_position + self.tokens
    }

    pub const fn count(self) -> u32 {
        self.tokens * self.paging.row_elements()
    }

    pub const fn source_bytes(self) -> usize {
        self.count() as usize * ELEMENT_BYTES
    }
}

/// `rows` rows of `width` `f32`s, each divided by `max(|row|, epsilon)` in place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct L2NormShape {
    rows: u32,
    width: u32,
    epsilon: f32,
    /// Rows `group_rows` at a time sit contiguously, groups `group_stride` elements apart: by
    /// default one group of all rows. Qwen's query and key heads are the first rows of every
    /// token's `[token][10240]` projection row.
    group_rows: u32,
    group_stride: u32,
}

impl L2NormShape {
    pub fn new(rows: u32, width: u32, epsilon: f32) -> Result<Self, MetalError> {
        let refuse = invalid("l2_norm_f32");
        if rows == 0 || width == 0 {
            return Err(refuse(format!("{rows} rows of {width} is empty")));
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(refuse(format!(
                "epsilon {epsilon} is not a positive finite number"
            )));
        }
        bytes_of("l2_norm_f32", &[rows, width])?;
        indexed("l2_norm_f32", &[width])?;
        Ok(Self {
            rows,
            width,
            epsilon,
            group_rows: rows,
            group_stride: rows * width,
        })
    }

    /// **The same norm over rows in groups**: `group_rows` contiguous rows, groups `group_stride`
    /// elements apart (at least a group's own length); the rows divide into whole groups.
    pub fn grouped(self, group_rows: u32, group_stride: u32) -> Result<Self, MetalError> {
        let refuse = invalid("l2_norm_f32");
        if group_rows == 0 || !self.rows.is_multiple_of(group_rows) {
            return Err(refuse(format!(
                "{} rows are not whole groups of {group_rows}",
                self.rows
            )));
        }
        group_rows
            .checked_mul(self.width)
            .filter(|group| *group <= group_stride)
            .ok_or_else(|| {
                refuse(format!(
                    "a group of {group_rows} rows of {} is wider than a stride of {group_stride}",
                    self.width
                ))
            })?;
        indexed("l2_norm_f32", &[self.rows / group_rows, group_stride])?;
        Ok(Self {
            group_rows,
            group_stride,
            ..self
        })
    }

    pub const fn group_rows(self) -> u32 {
        self.group_rows
    }

    pub const fn group_stride(self) -> u32 {
        self.group_stride
    }

    pub const fn rows(self) -> u32 {
        self.rows
    }

    pub const fn width(self) -> u32 {
        self.width
    }

    pub const fn epsilon(self) -> f32 {
        self.epsilon
    }

    /// The bytes the last row ends at.
    pub const fn bytes(self) -> usize {
        ((self.rows / self.group_rows - 1) as usize * self.group_stride as usize
            + self.group_rows as usize * self.width as usize)
            * ELEMENT_BYTES
    }
}

/// `rows` rows of `width` `f32`s, each multiplied in place by the logistic of a gate row read at
/// `gate_stride` elements per row: Qwen's attention output gate, read from the gate half of its
/// interleaved `[query | gate]` projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateShape {
    rows: u32,
    width: u32,
    gate_stride: u32,
}

impl GateShape {
    pub fn new(rows: u32, width: u32, gate_stride: u32) -> Result<Self, MetalError> {
        let refuse = invalid("sigmoid_gate_f32");
        if rows == 0 || width == 0 {
            return Err(refuse(format!("{rows} rows of {width} is empty")));
        }
        if gate_stride < width {
            return Err(refuse(format!(
                "a gate stride of {gate_stride} is shorter than a row of {width}"
            )));
        }
        indexed("sigmoid_gate_f32", &[rows, width])?;
        bytes_of("sigmoid_gate_f32", &[rows, gate_stride])?;
        Ok(Self {
            rows,
            width,
            gate_stride,
        })
    }

    pub const fn rows(self) -> u32 {
        self.rows
    }

    pub const fn width(self) -> u32 {
        self.width
    }

    pub const fn gate_stride(self) -> u32 {
        self.gate_stride
    }

    pub const fn count(self) -> u32 {
        self.rows * self.width
    }

    pub const fn value_bytes(self) -> usize {
        self.count() as usize * ELEMENT_BYTES
    }

    /// The gate bytes the last row ends at.
    pub const fn gate_bytes(self) -> usize {
        ((self.rows as usize - 1) * self.gate_stride as usize + self.width as usize) * ELEMENT_BYTES
    }
}

/// The widest causal convolution kernel: `CONV_MAX_KERNEL` in the source.
pub const MAX_CONV_KERNEL: u32 = 8;

/// `tokens` rows of `channels` convolved causally with a `kernel`-tap filter per channel, then
/// passed through SiLU; a history of `kernel - 1` rows carries the window across calls. A 1-tap
/// filter is refused: it would have an empty history, and a buffer of zero bytes is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvShape {
    tokens: u32,
    channels: u32,
    kernel: u32,
}

impl ConvShape {
    pub fn new(tokens: u32, channels: u32, kernel: u32) -> Result<Self, MetalError> {
        let refuse = invalid("causal_conv_silu_f32");
        if tokens == 0 || channels == 0 {
            return Err(refuse(format!(
                "{tokens} rows of {channels} channels is empty"
            )));
        }
        if !(2..=MAX_CONV_KERNEL).contains(&kernel) {
            return Err(refuse(format!(
                "a kernel of {kernel} taps is outside 2..={MAX_CONV_KERNEL}"
            )));
        }
        bytes_of("causal_conv_silu_f32", &[tokens, channels])?;
        bytes_of("causal_conv_silu_f32", &[channels, kernel])?;
        indexed("causal_conv_silu_f32", &[channels])?;
        Ok(Self {
            tokens,
            channels,
            kernel,
        })
    }

    pub const fn tokens(self) -> u32 {
        self.tokens
    }

    pub const fn channels(self) -> u32 {
        self.channels
    }

    pub const fn kernel(self) -> u32 {
        self.kernel
    }

    pub const fn rows_bytes(self) -> usize {
        self.tokens as usize * self.channels as usize * ELEMENT_BYTES
    }

    pub const fn weight_bytes(self) -> usize {
        self.channels as usize * self.kernel as usize * ELEMENT_BYTES
    }

    pub const fn history_bytes(self) -> usize {
        (self.kernel as usize - 1) * self.channels as usize * ELEMENT_BYTES
    }
}

/// **A Gated DeltaNet layer's prework in one launch** (`gdn_prework_f32`): the convolution of [`ConvShape`] and the l2
/// norm of [`L2NormShape`] over the first `normed_heads` heads of `width` channels of every row. The heads are whole
/// SIMD rows of at most [`MAX_PREWORK_WIDTH`] channels; any other shape runs the two kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreworkShape {
    conv: ConvShape,
    width: u32,
    normed_heads: u32,
    epsilon: f32,
}

/// The widest head the fused prework holds in a lane's registers (`PREWORK_MAX_COLUMNS` lanes' columns of 32).
pub const MAX_PREWORK_WIDTH: u32 = 128;

impl PreworkShape {
    pub fn new(
        conv: ConvShape,
        width: u32,
        normed_heads: u32,
        epsilon: f32,
    ) -> Result<Self, MetalError> {
        let refuse = invalid("gdn_prework_f32");
        if width == 0 || !width.is_multiple_of(32) || width > MAX_PREWORK_WIDTH {
            return Err(refuse(format!(
                "a head of {width} channels is not a whole number of SIMD rows up to {MAX_PREWORK_WIDTH}"
            )));
        }
        if !conv.channels.is_multiple_of(width) || normed_heads > conv.channels / width {
            return Err(refuse(format!(
                "{} channels are not whole heads of {width} with {normed_heads} of them normed",
                conv.channels
            )));
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(refuse(format!(
                "epsilon {epsilon} is not a positive finite number"
            )));
        }
        Ok(Self {
            conv,
            width,
            normed_heads,
            epsilon,
        })
    }

    pub const fn conv(self) -> ConvShape {
        self.conv
    }

    pub const fn width(self) -> u32 {
        self.width
    }

    pub const fn normed_heads(self) -> u32 {
        self.normed_heads
    }

    pub const fn epsilon(self) -> f32 {
        self.epsilon
    }

    /// The SIMD groups of a launch: one a head and block of tokens.
    pub const fn items(self, token_block: u32) -> usize {
        (self.conv.channels / self.width) as usize * self.conv.tokens.div_ceil(token_block) as usize
    }
}

/// The widest recurrence head: four threads per value column, each holding up to 32 of its rows in
/// registers (`DELTA_SPLIT` and `DELTA_MAX_ROWS` in the source). Qwen's heads are 128 wide. Holding
/// 64 rows a thread, for heads up to 256, measured 2.2 times slower at decode on the M4, so wider
/// heads are refused rather than run slowly.
pub const MAX_DELTA_WIDTH: u32 = 128;

/// **Which key head a Gated DeltaNet value head reads**: the one place the two forms of a recurrent model's tensors
/// differ beyond a landed value (`tenta_execution_artifact::StreamForm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueHeadOrder {
    /// llama.cpp's converter's: the key heads tile across the value heads, value head `v` reading key head
    /// `v % key_heads`.
    Tiled,
    /// The checkpoint's: the value heads grouped by key head, value head `v` reading key head
    /// `v / (value_heads / key_heads)`.
    Grouped,
}

/// The gated delta rule over `tokens` steps: `value_heads` heads of state `width x width`, whose
/// queries and keys come from `key_heads` heads in the shape's [`ValueHeadOrder`] (tiled unless named).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaShape {
    tokens: u32,
    key_heads: u32,
    value_heads: u32,
    width: u32,
    query_scale: f32,
    order: ValueHeadOrder,
}

impl DeltaShape {
    pub fn new(
        tokens: u32,
        key_heads: u32,
        value_heads: u32,
        width: u32,
        query_scale: f32,
    ) -> Result<Self, MetalError> {
        let refuse = invalid("gated_delta_f32");
        if tokens == 0 || key_heads == 0 || value_heads == 0 || width == 0 {
            return Err(refuse(format!(
                "{tokens} tokens, {key_heads} key heads, {value_heads} value heads, \
                 width {width} is empty"
            )));
        }
        if width > MAX_DELTA_WIDTH {
            return Err(refuse(format!("width {width} exceeds {MAX_DELTA_WIDTH}")));
        }
        if !query_scale.is_finite() || query_scale <= 0.0 {
            return Err(refuse(format!(
                "query scale {query_scale} is not a positive finite number"
            )));
        }
        let channels = key_heads
            .checked_mul(2)
            .and_then(|keys| keys.checked_add(value_heads))
            .and_then(|heads| heads.checked_mul(width))
            .ok_or_else(|| refuse("the channel count overflows".to_owned()))?;
        bytes_of("gated_delta_f32", &[tokens, channels])?;
        bytes_of("gated_delta_f32", &[value_heads, width, width])?;
        bytes_of("gated_delta_f32", &[tokens, value_heads, width])?;
        Ok(Self {
            tokens,
            key_heads,
            value_heads,
            width,
            query_scale,
            order: ValueHeadOrder::Tiled,
        })
    }

    /// The same shape with its value heads in `order`; the grouped order needs whole groups of value heads a key head.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for value heads that are not whole groups of the key heads.
    pub fn with_order(self, order: ValueHeadOrder) -> Result<Self, MetalError> {
        if order == ValueHeadOrder::Grouped && !self.value_heads.is_multiple_of(self.key_heads) {
            return Err(invalid("gated_delta_f32")(format!(
                "{} value heads are not whole groups of {} key heads",
                self.value_heads, self.key_heads
            )));
        }
        Ok(Self { order, ..self })
    }

    pub const fn order(self) -> ValueHeadOrder {
        self.order
    }

    pub const fn tokens(self) -> u32 {
        self.tokens
    }

    pub const fn key_heads(self) -> u32 {
        self.key_heads
    }

    pub const fn value_heads(self) -> u32 {
        self.value_heads
    }

    pub const fn width(self) -> u32 {
        self.width
    }

    pub const fn query_scale(self) -> f32 {
        self.query_scale
    }

    /// Channels of one mixed row: query and key blocks of the key heads, then the value block.
    pub const fn channels(self) -> u32 {
        (2 * self.key_heads + self.value_heads) * self.width
    }

    pub const fn mixed_bytes(self) -> usize {
        self.tokens as usize * self.channels() as usize * ELEMENT_BYTES
    }

    pub const fn gate_bytes(self) -> usize {
        self.tokens as usize * self.value_heads as usize * ELEMENT_BYTES
    }

    pub const fn head_bytes(self) -> usize {
        self.value_heads as usize * ELEMENT_BYTES
    }

    pub const fn state_bytes(self) -> usize {
        self.value_heads as usize * self.width as usize * self.width as usize * ELEMENT_BYTES
    }

    pub const fn output_bytes(self) -> usize {
        self.tokens as usize * self.value_heads as usize * self.width as usize * ELEMENT_BYTES
    }
}

/// `tokens` `f32` input rows multiplied by a block-encoded matrix of `rows` rows of `columns`: the
/// prefill projection, answering `tokens` rows of `rows` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmShape {
    matrix: GemvShape,
    tokens: u32,
}

impl GemmShape {
    pub fn new(
        format: BlockFormat,
        tokens: u32,
        rows: u32,
        columns: u32,
    ) -> Result<Self, MetalError> {
        let refuse = invalid("matrix_product");
        if tokens == 0 {
            return Err(refuse("no tokens".to_owned()));
        }
        let matrix = GemvShape::new(format, rows, columns).map_err(|error| match error {
            MetalError::InvalidShape { reason, .. } => refuse(reason),
            other => other,
        })?;
        bytes_of("matrix_product", &[tokens, columns])?;
        bytes_of("matrix_product", &[tokens, rows])?;
        indexed("matrix_product", &[rows])?;
        indexed("matrix_product", &[tokens])?;
        Ok(Self { matrix, tokens })
    }

    /// The same product over the interleaved layout. See [`GemvShape::with_group_shift`].
    pub fn with_group_shift(self, shift: u32) -> Result<Self, MetalError> {
        Ok(Self {
            matrix: self.matrix.with_group_shift(shift)?,
            ..self
        })
    }

    pub const fn matrix(self) -> GemvShape {
        self.matrix
    }

    pub const fn tokens(self) -> u32 {
        self.tokens
    }

    pub const fn input_bytes(self) -> usize {
        self.tokens as usize * self.matrix.columns() as usize * ELEMENT_BYTES
    }

    pub const fn output_bytes(self) -> usize {
        self.tokens as usize * self.matrix.rows() as usize * ELEMENT_BYTES
    }
}

/// **A one-run `Q4_K` plane the token-int8 products read** (`tenta_quant::token_int8`, Muse Glimmer's serving default):
/// `rows` of `columns` ggml `block_q4_K`, row-major, every block one affine run. Made only by [`Self::admit`], which
/// reads the plane through the shared load rule `tenta_quant::q4_k_plane_runs`: the kernels read a run's `(ws, wm)` off
/// its block's first sub-block, which only an admitted plane makes the run's.
///
/// **Its order** is the file's until [`Self::lay`] puts the plane in tiles of sixteen rows, the order `token_int8.metal`'s
/// `Ti8Row<true>` reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4kRunsShape {
    rows: u32,
    columns: u32,
    laid: bool,
}

impl Q4kRunsShape {
    /// **Admits `plane` as `rows` one-run rows of `columns`**: refused by name for an empty shape, a width that is not
    /// whole runs of 256, a plane of another size, the first block that is not one run (by its row and block), or a
    /// shape past the kernels' 32-bit indices.
    pub fn admit(plane: &[u8], rows: u32, columns: u32) -> Result<Self, MetalError> {
        let refuse = invalid("token_int8_product");
        if rows == 0 {
            return Err(refuse("no rows".to_owned()));
        }
        tenta_quant::q4_k_plane_runs(plane, rows as usize, columns as usize).map_err(
            |refusal| match refusal {
                tenta_quant::Q4kRunsRefusal::NotWholeRuns { k } => {
                    refuse(format!("{k} columns are not whole runs of 256"))
                }
                tenta_quant::Q4kRunsRefusal::PlaneSize { bytes, want } => {
                    refuse(format!("a plane of {bytes} bytes where {want} are needed"))
                }
                tenta_quant::Q4kRunsRefusal::NotOneRun { row, block } => refuse(format!(
                    "row {row}'s block {block} is not one run (its eight scales or minima differ)"
                )),
            },
        )?;
        indexed(
            "token_int8_product",
            &[rows, columns / K_QUANT_ELEMENTS as u32],
        )?;
        Ok(Self {
            rows,
            columns,
            laid: false,
        })
    }

    /// The rows of a laid plane's tile (`TI8_LAID_ROWS` of the source).
    pub const LAID_ROWS: usize = 16;

    /// **The bytes of one tile of the laid order**, the sixteen rows' own bytes of the file's.
    pub const fn tile_bytes(self) -> usize {
        Self::LAID_ROWS * self.runs() as usize * Q4_K_BLOCK_BYTES
    }

    /// The plane's shape once each of its tiles went through [`Self::lay_tile`]; `None` where it is not whole tiles.
    pub const fn laid(self) -> Option<Self> {
        if !(self.rows as usize).is_multiple_of(Self::LAID_ROWS) {
            return None;
        }
        Some(Self { laid: true, ..self })
    }

    /// Whether the plane lies in tiles.
    pub const fn is_laid(self) -> bool {
        self.laid
    }

    /// **Lays one tile in place**: its runs one behind another, a run the headers of its sixteen rows, eight bytes each
    /// (`d` and `dmin` as the file has them, the row's scale, its minimum, two zeros), and then their code bytes in row
    /// order. What is left at the tile's end is what repeated the scale and the minimum, and nothing reads it. `held` is
    /// the caller's scratch.
    pub fn lay_tile(tile: &mut [u8], held: &mut Vec<u8>) {
        const CODES: usize = Q4_K_BLOCK_BYTES - 16;
        held.clear();
        held.extend_from_slice(tile);
        let runs = tile.len() / (Self::LAID_ROWS * Q4_K_BLOCK_BYTES);
        for (at, block) in held.as_chunks::<Q4_K_BLOCK_BYTES>().0.iter().enumerate() {
            let (row, run) = (at / runs, at % runs);
            let run = &mut tile[run * (Self::LAID_ROWS + 1) * CODES..];
            run[(row + 1) * CODES..][..CODES].copy_from_slice(&block[16..]);
            let head = [
                block[0],
                block[1],
                block[2],
                block[3],
                block[4] & 63,
                block[8] & 63,
                0,
                0,
            ];
            run[row * 8..][..8].copy_from_slice(&head);
        }
    }

    pub const fn rows(self) -> u32 {
        self.rows
    }

    pub const fn columns(self) -> u32 {
        self.columns
    }

    /// The runs of a row, `columns / 256`.
    pub const fn runs(self) -> u32 {
        self.columns / K_QUANT_ELEMENTS as u32
    }

    /// The plane's bytes.
    pub const fn weight_bytes(self) -> usize {
        self.rows as usize * self.runs() as usize * Q4_K_BLOCK_BYTES
    }
}
