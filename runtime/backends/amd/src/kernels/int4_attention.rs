// =============================================================================
// File: int4_attention.rs
// Description: A decode attention run on the card by itself, over a cache this runner owns — either the four-bit integer key format or the half-precision one, from the same inputs, so what the narrower encoding costs the answer is a difference and not an estimate.
// Example: NativeDecodeAttentionRunner::new(CacheFormat::Int4, 64)?.run(&query, &keys, &values, &cosine, &sine)
// =============================================================================

//! **Why a runner and not a step of the engine.**
//!
//! The program this drives is one of four that read the cache, and the other three are not written
//! yet — a decode step that read four bits and a prefill that wrote sixteen would answer nonsense.
//! So the proof comes first and the plumbing after: this builds the program's whole argument block
//! itself, over buffers it owns, and holds it to a reference that shares no code with it.
//!
//! Everything the runner declares is the dispatch the engine would make: the same workgroup width,
//! the same group segment, the same block table, one slice and one stream.

use crate::aql::{FenceScope, KernelDispatchPacket};
use crate::emitter::Emitter;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::queue::{CompletionSignal, NativeQueue};
use crate::submit::NativeContext;
use std::io;
use std::time::{Duration, Instant};

use super::chunk::{
    ATTENTION_DECODE_GROUP_SEGMENT, ATTENTION_DECODE_HEADS_PER_GROUP, ATTENTION_DECODE_SPLIT,
    ATTENTION_DECODE_WAVES, KV_ELEMENTS, attention_split_accumulators, attention_split_headers,
    attention_split_scratch_bytes,
};
use super::program::Program;

/// **Which entry of the encoding catalogue a run holds** — both streams, because a position costs
/// what its key row and its value row cost together and a caller choosing a cache is choosing both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheFormat {
    /// Two bytes an element in both streams, which is what every accepted kernel in this tree reads.
    Half,
    /// Keys four bits an element under a half-precision scale a block of thirty-two, planar in the
    /// row; values still half precision.
    Int4,
    /// The same key row, and a value row of eight-bit floats — one byte an element, `e4m3`, no
    /// block scale.
    Int4Fp8,
}

impl CacheFormat {
    #[must_use]
    pub const fn program(self) -> Program {
        match self {
            Self::Half => Program::AttentionDecodeFused,
            Self::Int4 => Program::AttentionDecodeInt4Keys,
            Self::Int4Fp8 => Program::AttentionDecodeInt4KeysFp8Values,
        }
    }

    /// Bytes one position's key row occupies in this format.
    #[must_use]
    pub const fn row_bytes(self) -> usize {
        match self {
            Self::Half => KV_ELEMENTS * 2,
            Self::Int4 | Self::Int4Fp8 => KV_ELEMENTS / 2 + KV_ELEMENTS / INT4_BLOCK * 2,
        }
    }

    /// Bytes one element of the value row occupies.
    #[must_use]
    pub const fn value_element_bytes(self) -> usize {
        match self {
            Self::Half | Self::Int4 => 2,
            Self::Int4Fp8 => 1,
        }
    }

    /// Bytes one position of one layer costs across both streams, which is the number capacity is
    /// counted in.
    #[must_use]
    pub const fn position_bytes(self) -> usize {
        self.row_bytes() + KV_ELEMENTS * self.value_element_bytes()
    }
}

/// **Where the cache this runner owns lives.**
///
/// A correctness run keeps it in GTT so the host can read a row back for nothing; a cost run has to
/// put it in device memory, because a stage whose whole question is bytes a second measures the bus
/// otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CachePlacement {
    Host,
    Device,
}

impl CachePlacement {
    const fn kind(self) -> MemoryKind {
        match self {
            Self::Host => MemoryKind::HostData,
            Self::Device => MemoryKind::DeviceData,
        }
    }
}

/// Elements one four-bit block holds under one scale.
pub const INT4_BLOCK: usize = 32;
/// Positions one page of the cache holds, which is what one entry of the block table addresses.
pub const PAGE_POSITIONS: usize = 16;
/// Elements of one head, which is also the width of one query row.
pub const HEAD_ELEMENTS: usize = 128;
/// Query heads this program is cut for.
pub const QUERY_HEADS: usize = 32;
/// Key heads the query heads share.
pub const KEY_HEADS: usize = KV_ELEMENTS / HEAD_ELEMENTS;

/// One decode attention, dispatched over a cache this runner fills.
pub struct NativeDecodeAttentionRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    query: MemoryBuffer,
    keys: MemoryBuffer,
    values: MemoryBuffer,
    scratch: MemoryBuffer,
    positions: MemoryBuffer,
    /// Held so the table the kernel walks outlives the dispatch; nothing reads it again here.
    #[allow(dead_code)]
    pages: MemoryBuffer,
    cosine: MemoryBuffer,
    sine: MemoryBuffer,
    key_step: MemoryBuffer,
    value_step: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
    format: CacheFormat,
    /// Positions the cache holds, which is the page span rather than the history a run declares.
    held: usize,
}

impl NativeDecodeAttentionRunner {
    /// `positions` is the deepest history a run may declare, and the cache is rounded up to whole
    /// pages of it.
    pub fn new(
        format: CacheFormat,
        positions: usize,
        placement: CachePlacement,
    ) -> io::Result<Self> {
        if positions == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a decode step attends over at least one position",
            ));
        }
        let program = format.program();
        let module = program.build(Emitter::gfx1201()).map_err(|error| {
            io::Error::other(format!("decode attention emission failed: {error:?}"))
        })?;
        module.validate().map_err(|error| {
            io::Error::other(format!("decode attention validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;

        let pages = positions.div_ceil(PAGE_POSITIONS);
        let held = pages * PAGE_POSITIONS;
        let mut output = MemoryBuffer::allocate(
            &context,
            (QUERY_HEADS * HEAD_ELEMENTS * 4) as u64,
            MemoryKind::HostData,
        )?;
        let mut query = MemoryBuffer::allocate(
            &context,
            (QUERY_HEADS * HEAD_ELEMENTS * 4) as u64,
            MemoryKind::HostData,
        )?;
        let mut keys = MemoryBuffer::allocate(
            &context,
            (held * format.row_bytes()) as u64,
            placement.kind(),
        )?;
        let mut values = MemoryBuffer::allocate(
            &context,
            (held * KV_ELEMENTS * format.value_element_bytes()) as u64,
            placement.kind(),
        )?;
        let mut scratch = MemoryBuffer::allocate(
            &context,
            attention_split_scratch_bytes(QUERY_HEADS),
            MemoryKind::HostData,
        )?;
        let mut step_positions = MemoryBuffer::allocate(&context, 64, MemoryKind::HostData)?;
        let mut table =
            MemoryBuffer::allocate(&context, (pages.max(1) * 4) as u64, MemoryKind::HostData)?;
        let mut cosine = MemoryBuffer::allocate(
            &context,
            (held * HEAD_ELEMENTS * 2) as u64,
            MemoryKind::HostData,
        )?;
        let mut sine = MemoryBuffer::allocate(
            &context,
            (held * HEAD_ELEMENTS * 2) as u64,
            MemoryKind::HostData,
        )?;
        let mut key_step =
            MemoryBuffer::allocate(&context, (KV_ELEMENTS * 4) as u64, MemoryKind::HostData)?;
        let mut value_step =
            MemoryBuffer::allocate(&context, (KV_ELEMENTS * 4) as u64, MemoryKind::HostData)?;
        for buffer in [
            &mut output,
            &mut query,
            &mut keys,
            &mut values,
            &mut scratch,
            &mut step_positions,
            &mut table,
            &mut cosine,
            &mut sine,
            &mut key_step,
            &mut value_step,
        ] {
            buffer.zero()?;
        }

        // **The page table is not the identity, deliberately.** A kernel that computes where a page
        // ought to be rather than reading where it is passes an identity table and fails nothing.
        let mut entries = Vec::with_capacity((pages + 2) * 4);
        for page in 0..pages + 2 {
            entries.extend_from_slice(&((pages - 1 - page.min(pages - 1)) as u32).to_le_bytes());
        }
        table.write(0, &entries)?;

        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &query.va().to_le_bytes())?;
        kernargs.write(16, &keys.va().to_le_bytes())?;
        kernargs.write(24, &values.va().to_le_bytes())?;
        kernargs.write(32, &scratch.va().to_le_bytes())?;
        kernargs.write(40, &step_positions.va().to_le_bytes())?;
        // The layer's element offset, which this runner holds at zero because it owns one layer.
        kernargs.write(52, &0u32.to_le_bytes())?;
        // No `Q8_1` copy of the answer: the argument is a pointer and zero means the kernel skips it.
        kernargs.write(56, &0u64.to_le_bytes())?;
        kernargs.write(64, &cosine.va().to_le_bytes())?;
        kernargs.write(72, &sine.va().to_le_bytes())?;
        kernargs.write(80, &key_step.va().to_le_bytes())?;
        kernargs.write(88, &value_step.va().to_le_bytes())?;
        kernargs.write(100, &0u32.to_le_bytes())?;
        // One slice a head: the shift is zero and the mask is zero, which is the arm that publishes
        // the answer directly instead of through the cross-workgroup fold.
        kernargs.write(104, &0u32.to_le_bytes())?;
        kernargs.write(108, &0u32.to_le_bytes())?;
        kernargs.write(
            112,
            &(scratch.va() + attention_split_accumulators(QUERY_HEADS)).to_le_bytes(),
        )?;
        kernargs.write(
            120,
            &(scratch.va()
                + attention_split_accumulators(QUERY_HEADS)
                + attention_split_headers(QUERY_HEADS))
            .to_le_bytes(),
        )?;
        // The stream's own entry: where it stands, its region, and the row of the block table it
        // reads through. The region is unused by a single-stream dispatch and is written anyway,
        // because the kernel reads the record and not a shape this runner remembers.
        step_positions.write(8, &table.va().to_le_bytes())?;

        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            query,
            keys,
            values,
            scratch,
            positions: step_positions,
            pages: table,
            cosine,
            sine,
            key_step,
            value_step,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
            format,
            held,
        })
    }

    #[must_use]
    pub const fn format(&self) -> CacheFormat {
        self.format
    }

    /// Where the page table sends page `index`: the last page first, so the table is read.
    #[must_use]
    pub fn page_of(&self, index: usize) -> usize {
        self.held / PAGE_POSITIONS - 1 - index
    }

    /// The byte a logical position's row begins at, through the same table the kernel walks.
    #[must_use]
    pub fn row_offset(&self, position: usize) -> usize {
        let row =
            self.page_of(position / PAGE_POSITIONS) * PAGE_POSITIONS + position % PAGE_POSITIONS;
        row * self.format.row_bytes()
    }

    /// The **byte** a logical position's value row begins at, which is not the same arithmetic in
    /// every format: one holds two bytes an element and another one.
    #[must_use]
    pub fn value_offset(&self, position: usize) -> usize {
        let row =
            self.page_of(position / PAGE_POSITIONS) * PAGE_POSITIONS + position % PAGE_POSITIONS;
        row * KV_ELEMENTS * self.format.value_element_bytes()
    }

    /// Writes one position's key row, already encoded in this runner's format.
    pub fn write_key_row(&mut self, position: usize, row: &[u8]) -> io::Result<()> {
        if row.len() != self.format.row_bytes() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a key row of this format is {} bytes and this one is {}",
                    self.format.row_bytes(),
                    row.len()
                ),
            ));
        }
        let offset = self.row_offset(position);
        self.keys.write(offset, row)
    }

    /// Reads one position's key row back, which is how the appended row is compared with the
    /// reference byte for byte.
    pub fn read_key_row(&self, position: usize) -> io::Result<Vec<u8>> {
        let mut row = vec![0u8; self.format.row_bytes()];
        self.keys.read(self.row_offset(position), &mut row)?;
        Ok(row)
    }

    /// Writes one position's value row, half precision, in the layout the kernel reads. Refused
    /// where the format's value row is not half precision, because the caller would be writing two
    /// bytes into a row of one.
    pub fn write_value_row(&mut self, position: usize, row: &[u16]) -> io::Result<()> {
        if self.format.value_element_bytes() != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "this cache holds its values in eight bits; write them as codes",
            ));
        }
        if row.len() != KV_ELEMENTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a value row is {KV_ELEMENTS} elements and this one is {}",
                    row.len()
                ),
            ));
        }
        let mut bytes = Vec::with_capacity(row.len() * 2);
        for half in row {
            bytes.extend_from_slice(&half.to_le_bytes());
        }
        self.values.write(self.value_offset(position), &bytes)
    }

    /// Writes one position's value row as eight-bit float codes, which is the row the narrow-value
    /// program reads. One byte an element, in element order, no scale.
    pub fn write_value_codes(&mut self, position: usize, row: &[u8]) -> io::Result<()> {
        if self.format.value_element_bytes() != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "this cache holds its values in half precision; write them as halves",
            ));
        }
        if row.len() != KV_ELEMENTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a value row is {KV_ELEMENTS} elements and this one is {}",
                    row.len()
                ),
            ));
        }
        self.values.write(self.value_offset(position), row)
    }

    /// Reads one position's value row back as codes, which is how the appended row is compared with
    /// the reference byte for byte.
    pub fn read_value_codes(&self, position: usize) -> io::Result<Vec<u8>> {
        if self.format.value_element_bytes() != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "this cache holds its values in half precision",
            ));
        }
        let mut row = vec![0u8; KV_ELEMENTS];
        self.values.read(self.value_offset(position), &mut row)?;
        Ok(row)
    }

    /// The rotary coefficients of one position: sixty-four pairs, one for each pair of elements.
    pub fn write_rotary(
        &mut self,
        position: usize,
        cosine: &[f32],
        sine: &[f32],
    ) -> io::Result<()> {
        let wanted = HEAD_ELEMENTS / 2;
        if cosine.len() != wanted || sine.len() != wanted {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a position takes {wanted} rotary pairs"),
            ));
        }
        let flatten = |values: &[f32]| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for value in values {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            bytes
        };
        let at = position * HEAD_ELEMENTS * 2;
        self.cosine.write(at, &flatten(cosine))?;
        self.sine.write(at, &flatten(sine))
    }

    /// **One decode step at `position`**, attending over the `position + 1` positions the cache
    /// holds once this step has appended its own.
    ///
    /// `query` is the whole query of the step, `key` and `value` the projections this position
    /// contributes; the kernel rotates the query and the key itself and packs the key into the
    /// format it reads. The answer is one row an attention head.
    ///
    /// **One slice, which is the arm that publishes the answer directly.** The dispatch the engine
    /// makes cuts a head into as many as [`ATTENTION_DECODE_SPLIT`] slices; [`Self::run_sliced`] is
    /// that dispatch.
    pub fn run(
        &mut self,
        position: usize,
        query: &[f32],
        key: &[f32],
        value: &[f32],
    ) -> io::Result<(Vec<f32>, Duration)> {
        self.run_sliced(position, query, key, value, 1)
    }

    /// **The same step with a head cut into `slices`**, which is what a deep context dispatches: the
    /// slices publish their own maxima, totals and rows, and the one that finds itself last folds
    /// them. A power of two, because the kernel divides the workgroup identifier by it with a shift.
    pub fn run_sliced(
        &mut self,
        position: usize,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        slices: u32,
    ) -> io::Result<(Vec<f32>, Duration)> {
        if slices == 0 || !slices.is_power_of_two() || slices > ATTENTION_DECODE_SPLIT {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a head is cut into a power of two slices, at most {ATTENTION_DECODE_SPLIT},                      and this run asked for {slices}"
                ),
            ));
        }
        if query.len() != QUERY_HEADS * HEAD_ELEMENTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a query is {} elements and this one is {}",
                    QUERY_HEADS * HEAD_ELEMENTS,
                    query.len()
                ),
            ));
        }
        if key.len() != KV_ELEMENTS || value.len() != KV_ELEMENTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a key and a value are {KV_ELEMENTS} elements each"),
            ));
        }
        if position >= self.held {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "this cache holds {} positions and the step is at {position}",
                    self.held
                ),
            ));
        }
        let flatten = |values: &[f32]| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for value in values {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            bytes
        };
        self.query.write(0, &flatten(query))?;
        self.key_step.write(0, &flatten(key))?;
        self.value_step.write(0, &flatten(value))?;
        self.positions.write_u32_volatile(0, position as u32)?;
        self.kernargs
            .write(104, &slices.trailing_zeros().to_le_bytes())?;
        self.kernargs.write(108, &(slices - 1).to_le_bytes())?;
        self.output.zero()?;
        // The counters the slice fold closes a head on are zero when a dispatch starts. One slice
        // never reaches them, and they are zeroed anyway so a run of several slices later cannot
        // inherit whatever the last one left.
        self.scratch.zero()?;
        self.signal.arm()?;
        let workgroups = QUERY_HEADS as u32 / ATTENTION_DECODE_HEADS_PER_GROUP * slices;
        let threads = u32::from(ATTENTION_DECODE_WAVES) * 32;
        let mut packet = KernelDispatchPacket::new(
            [threads as u16, 1, 1],
            [workgroups * threads, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid decode attention packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        packet.group_segment_size = ATTENTION_DECODE_GROUP_SEGMENT;
        let started = Instant::now();
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(30))?;
        let elapsed = started.elapsed();
        let rows = self.output.read_f32(0, QUERY_HEADS * HEAD_ELEMENTS)?;
        Ok((rows, elapsed))
    }
}

/// **The batched cache append that writes four-bit keys, run on the card.**
///
/// The prefill half of the pair: the decode attention packs the one position it appends, and this
/// packs a whole chunk of them. Both are held to the same reference, because a cache written by two
/// programs is one cache only where both agree with the number.
pub struct NativeInt4AppendRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    keys: MemoryBuffer,
    values: MemoryBuffer,
    key_source: MemoryBuffer,
    value_source: MemoryBuffer,
    /// Held so the table the kernel walks outlives the dispatch.
    #[allow(dead_code)]
    pages: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
    format: CacheFormat,
    held: usize,
}

impl NativeInt4AppendRunner {
    /// Bytes one packed key row occupies.
    pub const ROW_BYTES: usize = KV_ELEMENTS / 2 + KV_ELEMENTS / INT4_BLOCK * 2;
    /// Elements one workgroup of the append covers, which is what its thread count writes.
    const PER_GROUP: usize = 256;

    /// `positions` is the cache this fills, rounded up to whole pages. Both formats this takes
    /// write four-bit keys and differ only in the value stream, so the half-precision cache — which
    /// this program does not write at all — is refused rather than silently treated as one of them.
    pub fn new(format: CacheFormat, positions: usize) -> io::Result<Self> {
        if positions == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "an append covers at least one position",
            ));
        }
        let program = match format {
            CacheFormat::Int4 => Program::KvAppendBatchedInt4Keys,
            CacheFormat::Int4Fp8 => Program::KvAppendBatchedInt4KeysFp8Values,
            CacheFormat::Half => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "this append writes four-bit keys and the half-precision cache has its own",
                ));
            }
        };
        let module = program
            .build(Emitter::gfx1201())
            .map_err(|error| io::Error::other(format!("INT4 append emission failed: {error:?}")))?;
        module.validate().map_err(|error| {
            io::Error::other(format!("INT4 append validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;

        let pages = positions.div_ceil(PAGE_POSITIONS);
        let held = pages * PAGE_POSITIONS;
        let mut keys = MemoryBuffer::allocate(
            &context,
            (held * Self::ROW_BYTES) as u64,
            MemoryKind::HostData,
        )?;
        let mut values = MemoryBuffer::allocate(
            &context,
            (held * KV_ELEMENTS * format.value_element_bytes()) as u64,
            MemoryKind::HostData,
        )?;
        let mut key_source = MemoryBuffer::allocate(
            &context,
            (positions * KV_ELEMENTS * 4) as u64,
            MemoryKind::HostData,
        )?;
        let mut value_source = MemoryBuffer::allocate(
            &context,
            (positions * KV_ELEMENTS * 4) as u64,
            MemoryKind::HostData,
        )?;
        let mut table = MemoryBuffer::allocate(&context, (pages * 4) as u64, MemoryKind::HostData)?;
        for buffer in [
            &mut keys,
            &mut values,
            &mut key_source,
            &mut value_source,
            &mut table,
        ] {
            buffer.zero()?;
        }
        // The last page first, so a kernel that computes where a page ought to be rather than
        // reading where it is fails here rather than at depth.
        let mut entries = Vec::with_capacity(pages * 4);
        for page in 0..pages {
            entries.extend_from_slice(&((pages - 1 - page) as u32).to_le_bytes());
        }
        table.write(0, &entries)?;

        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &keys.va().to_le_bytes())?;
        kernargs.write(8, &values.va().to_le_bytes())?;
        kernargs.write(16, &key_source.va().to_le_bytes())?;
        kernargs.write(24, &value_source.va().to_le_bytes())?;
        kernargs.write(40, &table.va().to_le_bytes())?;
        // The row fold names no rows, which is the dispatch this append has always been.
        kernargs.write(48, &0u64.to_le_bytes())?;
        kernargs.write(56, &0u64.to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            keys,
            values,
            key_source,
            value_source,
            pages: table,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
            format,
            held,
        })
    }

    /// Which cache this append writes.
    #[must_use]
    pub const fn format(&self) -> CacheFormat {
        self.format
    }

    /// The byte a logical position's packed row begins at, through the same table the kernel walks.
    #[must_use]
    pub fn row_offset(&self, position: usize) -> usize {
        let page = self.held / PAGE_POSITIONS - 1 - position / PAGE_POSITIONS;
        (page * PAGE_POSITIONS + position % PAGE_POSITIONS) * Self::ROW_BYTES
    }

    /// The **byte** a logical position's value row begins at, which is not the same arithmetic in
    /// the two formats: one holds two bytes an element and the other one.
    #[must_use]
    pub fn value_offset(&self, position: usize) -> usize {
        let page = self.held / PAGE_POSITIONS - 1 - position / PAGE_POSITIONS;
        (page * PAGE_POSITIONS + position % PAGE_POSITIONS)
            * KV_ELEMENTS
            * self.format.value_element_bytes()
    }

    /// Appends `keys` and `values` — one row of [`KV_ELEMENTS`] each per position — starting at
    /// `first`, and answers both caches as the card left them, in bytes, because the value row is
    /// two bytes an element in one format and one in the other.
    pub fn run(
        &mut self,
        first: usize,
        keys: &[f32],
        values: &[f32],
    ) -> io::Result<(Vec<u8>, Vec<u8>)> {
        if keys.len() != values.len() || !keys.len().is_multiple_of(KV_ELEMENTS) || keys.is_empty()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "an append takes a whole number of equal-length key and value rows",
            ));
        }
        let tokens = keys.len() / KV_ELEMENTS;
        if first + tokens > self.held {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "this cache holds {} positions and the append reaches {}",
                    self.held,
                    first + tokens
                ),
            ));
        }
        let flatten = |values: &[f32]| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for value in values {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            bytes
        };
        self.key_source.write(0, &flatten(keys))?;
        self.value_source.write(0, &flatten(values))?;
        self.kernargs.write(32, &(first as u32).to_le_bytes())?;
        self.keys.zero()?;
        self.values.zero()?;
        self.signal.arm()?;
        let groups = (tokens * KV_ELEMENTS / Self::PER_GROUP) as u32;
        let packet = KernelDispatchPacket::new(
            [Self::PER_GROUP as u16, 1, 1],
            [groups * Self::PER_GROUP as u32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid INT4 append packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(30))?;
        let mut packed = vec![0u8; self.held * Self::ROW_BYTES];
        self.keys.read(0, &mut packed)?;
        let mut written = vec![0u8; self.held * KV_ELEMENTS * self.format.value_element_bytes()];
        self.values.read(0, &mut written)?;
        Ok((packed, written))
    }
}

/// Query tokens one workgroup of the prompt attention owns.
pub const PREFILL_TOKEN_TILE: usize = 16;
/// Elements one token of the query occupies, which is the model's width.
pub const QUERY_STRIDE: usize = QUERY_HEADS * HEAD_ELEMENTS;

/// **The prompt attention, run on the card by itself, over a cache this runner owns.**
///
/// The counterpart of [`NativeDecodeAttentionRunner`] for the other half of the pair, and built the
/// same way and for the same reason: the reader is proved before the engine can dispatch it,
/// because a prompt that reads four bits needs a whole pipeline that writes them.
pub struct NativePrefillAttentionRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    query: MemoryBuffer,
    keys: MemoryBuffer,
    values: MemoryBuffer,
    /// Held so the table the kernel walks outlives the dispatch.
    #[allow(dead_code)]
    pages: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
    format: CacheFormat,
    tokens: usize,
    held: usize,
}

impl NativePrefillAttentionRunner {
    pub fn new(
        format: CacheFormat,
        tokens: usize,
        positions: usize,
        placement: CachePlacement,
    ) -> io::Result<Self> {
        if tokens == 0 || !tokens.is_multiple_of(PREFILL_TOKEN_TILE) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a prompt chunk is a whole number of {PREFILL_TOKEN_TILE} token tiles"),
            ));
        }
        let program = match format {
            CacheFormat::Half => Program::AttentionFlash,
            CacheFormat::Int4 => Program::AttentionFlashInt4Keys,
            CacheFormat::Int4Fp8 => Program::AttentionFlashInt4KeysFp8Values,
        };
        let module = program.build(Emitter::gfx1201()).map_err(|error| {
            io::Error::other(format!("prompt attention emission failed: {error:?}"))
        })?;
        module.validate().map_err(|error| {
            io::Error::other(format!("prompt attention validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;

        let pages = positions.max(tokens).div_ceil(PAGE_POSITIONS);
        let held = pages * PAGE_POSITIONS;
        // **A page of slack, and a row of table beyond the last.** The prompt attention advances its
        // address once more than it reads, at the bottom of the last tile, and the entry it reads to
        // do that is one past the pages the run uses — the engine's own block table row carries slack
        // for exactly this. A harness that allocated to the byte would fault there and the fault
        // would look like the kernel's.
        let slack = PAGE_POSITIONS;
        let row = (tokens * QUERY_STRIDE * 4) as u64;
        // The query and the answer follow the cache: a cost run that left them in GTT would pay
        // several milliseconds a dispatch for the bus and read the same number at every depth.
        let mut output = MemoryBuffer::allocate(&context, row, placement.kind())?;
        let mut query = MemoryBuffer::allocate(&context, row, placement.kind())?;
        let mut keys = MemoryBuffer::allocate(
            &context,
            ((held + slack) * format.row_bytes()) as u64,
            placement.kind(),
        )?;
        let mut values = MemoryBuffer::allocate(
            &context,
            ((held + slack) * KV_ELEMENTS * format.value_element_bytes()) as u64,
            placement.kind(),
        )?;
        let mut table =
            MemoryBuffer::allocate(&context, ((pages + 2) * 4) as u64, MemoryKind::HostData)?;
        for buffer in [&mut output, &mut query, &mut keys, &mut values, &mut table] {
            buffer.zero()?;
        }
        let mut entries = Vec::with_capacity(pages * 4);
        for page in 0..pages {
            entries.extend_from_slice(&((pages - 1 - page) as u32).to_le_bytes());
        }
        table.write(0, &entries)?;

        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &query.va().to_le_bytes())?;
        kernargs.write(16, &keys.va().to_le_bytes())?;
        kernargs.write(24, &values.va().to_le_bytes())?;
        kernargs.write(48, &0u32.to_le_bytes())?;
        kernargs.write(52, &0u32.to_le_bytes())?;
        kernargs.write(56, &table.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            query,
            keys,
            values,
            pages: table,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
            format,
            tokens,
            held,
        })
    }

    #[must_use]
    pub const fn format(&self) -> CacheFormat {
        self.format
    }

    #[must_use]
    pub fn row_offset(&self, position: usize) -> usize {
        let page = self.held / PAGE_POSITIONS - 1 - position / PAGE_POSITIONS;
        (page * PAGE_POSITIONS + position % PAGE_POSITIONS) * self.format.row_bytes()
    }

    /// The **byte** a logical position's value row begins at.
    #[must_use]
    pub fn value_offset(&self, position: usize) -> usize {
        let page = self.held / PAGE_POSITIONS - 1 - position / PAGE_POSITIONS;
        (page * PAGE_POSITIONS + position % PAGE_POSITIONS)
            * KV_ELEMENTS
            * self.format.value_element_bytes()
    }

    /// Writes one position's value row as eight-bit float codes, one byte an element.
    pub fn write_value_codes(&mut self, position: usize, row: &[u8]) -> io::Result<()> {
        if self.format.value_element_bytes() != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "this cache holds its values in half precision; write them as halves",
            ));
        }
        if row.len() != KV_ELEMENTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a value row is a whole row of elements",
            ));
        }
        let at = self.value_offset(position);
        self.values.write(at, row)
    }

    pub fn write_key_row(&mut self, position: usize, row: &[u8]) -> io::Result<()> {
        if row.len() != self.format.row_bytes() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a key row of this format is a different length",
            ));
        }
        let at = self.row_offset(position);
        self.keys.write(at, row)
    }

    pub fn write_value_row(&mut self, position: usize, row: &[u16]) -> io::Result<()> {
        if self.format.value_element_bytes() != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "this cache holds its values in eight bits; write them as codes",
            ));
        }
        if row.len() != KV_ELEMENTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a value row is a different length",
            ));
        }
        let mut bytes = Vec::with_capacity(row.len() * 2);
        for half in row {
            bytes.extend_from_slice(&half.to_le_bytes());
        }
        self.values.write(self.value_offset(position), &bytes)
    }

    /// One chunk of the prompt attention, from position zero, over the cache as it stands.
    pub fn run(&mut self, query: &[f32]) -> io::Result<(Vec<f32>, Duration)> {
        self.run_at(0, query)
    }

    /// The chunk this runner will answer for, written once.
    pub fn load_query(&mut self, query: &[f32]) -> io::Result<()> {
        if query.len() != self.tokens * QUERY_STRIDE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a chunk of {} tokens takes {} query elements",
                    self.tokens,
                    self.tokens * QUERY_STRIDE
                ),
            ));
        }
        let mut bytes = Vec::with_capacity(query.len() * 4);
        for value in query {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        self.query.write(0, &bytes)
    }

    /// **One dispatch and its duration, with the answer left where it is.** A cost run must not read
    /// it back: an answer in device memory comes home across the aperture, and that walk is longer
    /// than the stage being measured. The query is whatever [`Self::load_query`] last wrote.
    pub fn time_at(&mut self, first: usize) -> io::Result<Duration> {
        if first + self.tokens > self.held {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "this cache holds {} positions and the chunk reaches {}",
                    self.held,
                    first + self.tokens
                ),
            ));
        }
        self.kernargs.write(48, &(first as u32).to_le_bytes())?;
        self.signal.arm()?;
        let groups = (self.tokens / PREFILL_TOKEN_TILE * QUERY_HEADS) as u32;
        let packet = KernelDispatchPacket::new(
            [32, 1, 1],
            [groups * 32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid prompt attention packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let started = Instant::now();
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(60))?;
        Ok(started.elapsed())
    }

    /// **The same chunk placed at `first`**, which is where a prompt's second and later chunks sit:
    /// the tokens are the chunk's, and the history the kernel walks is everything up to them. A cost
    /// run needs this, because what a prompt costs is the history and not the chunk.
    pub fn run_at(&mut self, first: usize, query: &[f32]) -> io::Result<(Vec<f32>, Duration)> {
        if query.len() != self.tokens * QUERY_STRIDE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a chunk of {} tokens takes {} query elements",
                    self.tokens,
                    self.tokens * QUERY_STRIDE
                ),
            ));
        }
        let mut bytes = Vec::with_capacity(query.len() * 4);
        for value in query {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        if first + self.tokens > self.held {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "this cache holds {} positions and the chunk reaches {}",
                    self.held,
                    first + self.tokens
                ),
            ));
        }
        self.query.write(0, &bytes)?;
        self.kernargs.write(48, &(first as u32).to_le_bytes())?;
        self.output.zero()?;
        self.signal.arm()?;
        let groups = (self.tokens / PREFILL_TOKEN_TILE * QUERY_HEADS) as u32;
        let packet = KernelDispatchPacket::new(
            [32, 1, 1],
            [groups * 32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid prompt attention packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let started = Instant::now();
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(60))?;
        let elapsed = started.elapsed();
        let rows = self.output.read_f32(0, self.tokens * QUERY_STRIDE)?;
        Ok((rows, elapsed))
    }
}
