// =============================================================================
// File: wmma.rs
// Description: Single-wave INT8 WMMA probe runner used to establish the gfx1201 matrix operand layout on hardware.
// Example: NativeWmmaProbeRunner::new()?.run(&a_lane_major, &b_lane_major)
// =============================================================================

use crate::aql::{FenceScope, KernelDispatchPacket};
use crate::emitter::Emitter;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::queue::{CompletionSignal, NativeQueue};
use crate::submit::NativeContext;
use std::io;
use std::time::{Duration, Instant};

/// One `v_wmma_i32_16x16x16_iu8` executes a 16 by 16 by 16 matrix product.
pub const WMMA_TILE: usize = 16;
/// Bytes of one INT8 operand matrix, which is also 8 bytes for each of 32 lanes.
pub const WMMA_OPERAND_BYTES: usize = WMMA_TILE * WMMA_TILE;
/// Elements of the INT32 accumulator, which is 8 registers for each of 32 lanes.
pub const WMMA_ACCUMULATOR_ELEMENTS: usize = WMMA_TILE * WMMA_TILE;

/// Executes one INT8 WMMA over operands supplied in raw lane-major order, so the caller
/// decides which logical matrix element each lane byte carries.
#[derive(Debug)]
pub struct NativeWmmaProbeRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    left: MemoryBuffer,
    right: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativeWmmaProbeRunner {
    pub fn new() -> io::Result<Self> {
        let module = Emitter::gfx1201()
            .emit_wmma_probe()
            .map_err(|error| io::Error::other(format!("WMMA probe emission failed: {error:?}")))?;
        module.validate().map_err(|error| {
            io::Error::other(format!("WMMA probe validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let mut output = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        let mut left = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        let mut right = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        output.zero()?;
        left.zero()?;
        right.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &left.va().to_le_bytes())?;
        kernargs.write(16, &right.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            left,
            right,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    /// `left` and `right` are 256 bytes each, indexed as `lane * 8 + byte`.
    pub fn run(&mut self, left: &[i8], right: &[i8]) -> io::Result<Vec<i32>> {
        if left.len() != WMMA_OPERAND_BYTES || right.len() != WMMA_OPERAND_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "WMMA probe operands must each be exactly 256 lane-major bytes",
            ));
        }
        let left_bytes: Vec<u8> = left.iter().map(|value| *value as u8).collect();
        let right_bytes: Vec<u8> = right.iter().map(|value| *value as u8).collect();
        self.left.write(0, &left_bytes)?;
        self.right.write(0, &right_bytes)?;
        self.output.zero()?;
        self.signal.arm()?;
        let packet = KernelDispatchPacket::new(
            [32, 1, 1],
            [32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid WMMA probe packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let submitted_index = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted_index, Duration::from_secs(10))?;
        let mut values = Vec::with_capacity(WMMA_ACCUMULATOR_ELEMENTS);
        for index in 0..WMMA_ACCUMULATOR_ELEMENTS {
            values.push(self.output.read_u32_volatile(index * 4)? as i32);
        }
        Ok(values)
    }
}

/// Confirms the half-precision matrix layout on hardware. Operands are 512 lane-major bytes,
/// indexed as `lane * 8 + element`, and the accumulator comes back as 256 single-precision values.
#[derive(Debug)]
pub struct NativeWmmaProbeF16Runner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    left: MemoryBuffer,
    right: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativeWmmaProbeF16Runner {
    pub fn new() -> io::Result<Self> {
        let module = Emitter::gfx1201().emit_wmma_probe_f16().map_err(|error| {
            io::Error::other(format!(
                "half-precision WMMA probe emission failed: {error:?}"
            ))
        })?;
        module.validate().map_err(|error| {
            io::Error::other(format!(
                "half-precision WMMA probe validation failed: {error:?}"
            ))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let mut output = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        let mut left = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        let mut right = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        output.zero()?;
        left.zero()?;
        right.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &left.va().to_le_bytes())?;
        kernargs.write(16, &right.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            left,
            right,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    /// `left` and `right` are 256 half-precision values each, indexed as `lane * 8 + element`.
    pub fn run(&mut self, left: &[u16], right: &[u16]) -> io::Result<Vec<f32>> {
        if left.len() != WMMA_ACCUMULATOR_ELEMENTS || right.len() != WMMA_ACCUMULATOR_ELEMENTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "half-precision WMMA probe operands must each be exactly 256 lane-major values",
            ));
        }
        let pack = |values: &[u16]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        self.left.write(0, &pack(left))?;
        self.right.write(0, &pack(right))?;
        self.output.zero()?;
        self.signal.arm()?;
        let packet = KernelDispatchPacket::new(
            [32, 1, 1],
            [32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| {
            io::Error::other(format!(
                "invalid half-precision WMMA probe packet: {error:?}"
            ))
        })?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let submitted_index = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted_index, Duration::from_secs(10))?;
        let mut values = Vec::with_capacity(WMMA_ACCUMULATOR_ELEMENTS);
        for index in 0..WMMA_ACCUMULATOR_ELEMENTS {
            values.push(f32::from_bits(self.output.read_u32_volatile(index * 4)?));
        }
        Ok(values)
    }
}

/// Confirms on hardware that one `global_load_tr_b128` produces a matrix-instruction operand of a
/// transposed tile, given the address each lane supplies.
#[derive(Debug)]
pub struct NativeTrProbeRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    input: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativeTrProbeRunner {
    pub fn new() -> io::Result<Self> {
        let module = Emitter::gfx1201().emit_tr_probe().map_err(|error| {
            io::Error::other(format!("transposed load probe emission failed: {error:?}"))
        })?;
        module.validate().map_err(|error| {
            io::Error::other(format!(
                "transposed load probe validation failed: {error:?}"
            ))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let mut output = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        let mut input = MemoryBuffer::allocate(&context, 1 << 20, MemoryKind::HostData)?;
        output.zero()?;
        input.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &input.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            input,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    /// `values` is a row-major half-precision matrix with `stride` values per row.
    pub fn run(&mut self, values: &[u16], stride: usize) -> io::Result<Vec<u16>> {
        let mut raw = Vec::with_capacity(values.len() * 2);
        for value in values {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        self.input.write(0, &raw)?;
        self.kernargs.write(16, &(stride as u32).to_le_bytes())?;
        self.output.zero()?;
        self.signal.arm()?;
        let packet = KernelDispatchPacket::new(
            [32, 1, 1],
            [32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid transposed load packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(10))?;
        let mut result = vec![0u16; 32 * 8];
        for (index, slot) in result.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let word = self.output.read_u32_volatile(index * 4)?;
            slot[0] = word as u16;
            slot[1] = (word >> 16) as u16;
        }
        Ok(result)
    }
}

/// **Reads what the four-bit float unpack answers, off the hardware.**
///
/// There is no `e2m1` convert on this board, so the unpack is a sequence of shifts and a select, and
/// a sequence is a thing that can be subtly wrong. Sixteen codes is the whole format, so this is not
/// a sample of it: it is all of it.
#[derive(Debug)]
/// **The `INT4` key dot product, run on the card.**
///
/// Sixty-four lanes, sixteen elements each: one position's key row against one query. What the probe
/// is for is the four things that are new — the widening, the signedness of `v_dot4_i32_iu8`'s two
/// operands, the bias an unsigned widening leaves, and the order nibbles come out in — answered
/// before they enter an eight-hundred-line kernel the frozen tokens guard.
pub struct NativeInt4DotProbeRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    partials: MemoryBuffer,
    keys: MemoryBuffer,
    query: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativeInt4DotProbeRunner {
    /// Elements one position of a key row holds.
    pub const ELEMENTS: usize = 1_024;
    /// Elements one lane answers, which is half a thirty-two element block.
    pub const PER_LANE: usize = 16;
    /// Lanes, which are the row divided by what a lane answers.
    pub const LANES: usize = Self::ELEMENTS / Self::PER_LANE;
    /// Bytes one packed row occupies.
    pub const ROW_BYTES: usize = Self::ELEMENTS / 2 + Self::ELEMENTS / 32 * 2;

    pub fn new() -> io::Result<Self> {
        let module = Emitter::gfx1201().emit_int4_dot_probe().map_err(|error| {
            io::Error::other(format!("INT4 dot probe emission failed: {error:?}"))
        })?;
        module.validate().map_err(|error| {
            io::Error::other(format!("INT4 dot probe validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let mut partials =
            MemoryBuffer::allocate(&context, (Self::LANES * 4) as u64, MemoryKind::HostData)?;
        let mut keys =
            MemoryBuffer::allocate(&context, Self::ROW_BYTES as u64, MemoryKind::HostData)?;
        let mut query =
            MemoryBuffer::allocate(&context, Self::ELEMENTS as u64, MemoryKind::HostData)?;
        partials.zero()?;
        keys.zero()?;
        query.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &partials.va().to_le_bytes())?;
        kernargs.write(8, &keys.va().to_le_bytes())?;
        kernargs.write(16, &query.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            partials,
            keys,
            query,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    /// Answers each lane's own partial product.
    ///
    /// `packed` is one planar `INT4` row; `query` is the row's own eight-bit codes already laid out the
    /// way the widening produces them — evens then odds within each dword of nibbles — and `scale` is
    /// the single scale those codes stand under.
    pub fn run(&mut self, packed: &[u8], query: &[i8], scale: f32) -> io::Result<Vec<f32>> {
        if packed.len() != Self::ROW_BYTES || query.len() != Self::ELEMENTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "the probe takes {} packed bytes and {} query codes, and was given {} and {}",
                    Self::ROW_BYTES,
                    Self::ELEMENTS,
                    packed.len(),
                    query.len()
                ),
            ));
        }
        self.keys.write(0, packed)?;
        let codes: Vec<u8> = query.iter().map(|code| *code as u8).collect();
        self.query.write(0, &codes)?;
        self.kernargs.write(24, &scale.to_bits().to_le_bytes())?;
        self.partials.zero()?;
        self.signal.arm()?;
        let packet = KernelDispatchPacket::new(
            [Self::LANES as u16, 1, 1],
            [Self::LANES as u32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid INT4 dot packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(30))?;
        let mut out = Vec::with_capacity(Self::LANES);
        for lane in 0..Self::LANES {
            out.push(f32::from_bits(self.partials.read_u32_volatile(lane * 4)?));
        }
        Ok(out)
    }
}

/// **The `INT4` packing of key rows, run on the card, through the page table.**
///
/// A row is one workgroup and a block is one lane. The page table is the caller's, and the runner
/// deliberately hands it a **non-identity** one: a layout that is only tolerated rather than read
/// would pass an identity table and fail nothing.
pub struct NativeKvPackInt4Runner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    packed: MemoryBuffer,
    source: MemoryBuffer,
    pages: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
    rows: usize,
}

impl NativeKvPackInt4Runner {
    /// Elements one position of a key row holds.
    pub const ELEMENTS: usize = 1_024;
    /// Bytes one packed row occupies: five hundred and twelve of nibbles then thirty-two scales.
    pub const ROW_BYTES: usize = Self::ELEMENTS / 2 + Self::ELEMENTS / 32 * 2;
    /// Positions one page holds, which is what one entry of the block table addresses.
    pub const PAGE_POSITIONS: usize = 16;

    pub fn new(rows: usize) -> io::Result<Self> {
        if rows == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a packing run covers at least one row",
            ));
        }
        let module = Emitter::gfx1201().emit_kv_pack_int4().map_err(|error| {
            io::Error::other(format!("INT4 packing emission failed: {error:?}"))
        })?;
        module.validate().map_err(|error| {
            io::Error::other(format!("INT4 packing validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let table = rows.div_ceil(Self::PAGE_POSITIONS);
        // The whole page span, because a non-identity table sends rows anywhere inside it.
        let held = (table * Self::PAGE_POSITIONS * Self::ROW_BYTES) as u64;
        let mut packed = MemoryBuffer::allocate(&context, held, MemoryKind::HostData)?;
        let mut source = MemoryBuffer::allocate(
            &context,
            (rows * Self::ELEMENTS * 4) as u64,
            MemoryKind::HostData,
        )?;
        let mut pages =
            MemoryBuffer::allocate(&context, (table.max(1) * 4) as u64, MemoryKind::HostData)?;
        packed.zero()?;
        source.zero()?;
        pages.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &packed.va().to_le_bytes())?;
        kernargs.write(8, &source.va().to_le_bytes())?;
        kernargs.write(24, &pages.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            packed,
            source,
            pages,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
            rows,
        })
    }

    /// Where the page table this runner uses sends page `index`: the last page first, so the table is
    /// read rather than assumed.
    #[must_use]
    pub fn page_of(&self, index: usize) -> usize {
        self.rows.div_ceil(Self::PAGE_POSITIONS) - 1 - index
    }

    /// Packs the key rows given and answers the whole page span the card wrote.
    pub fn run(&mut self, keys: &[f32]) -> io::Result<Vec<u8>> {
        let wanted = self.rows * Self::ELEMENTS;
        if keys.len() != wanted {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a run of {} rows takes {wanted} elements and was given {}",
                    self.rows,
                    keys.len()
                ),
            ));
        }
        let mut raw = Vec::with_capacity(keys.len() * 4);
        for value in keys {
            raw.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        self.source.write(0, &raw)?;
        let table = self.rows.div_ceil(Self::PAGE_POSITIONS);
        let mut entries = Vec::with_capacity(table * 4);
        for index in 0..table {
            entries.extend_from_slice(&(self.page_of(index) as u32).to_le_bytes());
        }
        self.pages.write(0, &entries)?;
        // The first position this dispatch writes.
        self.kernargs.write(16, &0u32.to_le_bytes())?;
        self.packed.zero()?;
        self.signal.arm()?;
        let packet = KernelDispatchPacket::new(
            [32, 1, 1],
            [(self.rows * 32) as u32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid INT4 packing packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(30))?;
        let bytes = table * Self::PAGE_POSITIONS * Self::ROW_BYTES;
        let mut out = Vec::with_capacity(bytes);
        for word in 0..bytes / 4 {
            out.extend_from_slice(&self.packed.read_u32_volatile(word * 4)?.to_le_bytes());
        }
        Ok(out)
    }
}

/// **The `nvfp4` packing of key and value rows, run on the card.**
///
/// A row is one workgroup and a block is one lane, so a dispatch of `rows` groups packs `rows`
/// positions of both streams. Addressing is flat: the paged block table the production append walks
/// belongs with the six kernels that read the cache, and this proves the packing rather than the
/// placement.
pub struct NativeKvPackNvfp4Runner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    keys_out: MemoryBuffer,
    values_out: MemoryBuffer,
    keys_in: MemoryBuffer,
    values_in: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
    rows: usize,
}

impl NativeKvPackNvfp4Runner {
    /// Elements one position of a Bielik key or value row holds.
    pub const ELEMENTS: usize = 1_024;
    /// Bytes one packed row occupies: five hundred and twelve of nibbles then sixty-four of scales.
    pub const ROW_BYTES: usize = Self::ELEMENTS / 2 + Self::ELEMENTS / 16;

    pub fn new(rows: usize) -> io::Result<Self> {
        if rows == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a packing run covers at least one row",
            ));
        }
        let module = Emitter::gfx1201().emit_kv_pack_nvfp4().map_err(|error| {
            io::Error::other(format!("nvfp4 packing emission failed: {error:?}"))
        })?;
        module.validate().map_err(|error| {
            io::Error::other(format!("nvfp4 packing validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let packed = (rows * Self::ROW_BYTES) as u64;
        let source = (rows * Self::ELEMENTS * 4) as u64;
        let mut keys_out = MemoryBuffer::allocate(&context, packed, MemoryKind::HostData)?;
        let mut values_out = MemoryBuffer::allocate(&context, packed, MemoryKind::HostData)?;
        let mut keys_in = MemoryBuffer::allocate(&context, source, MemoryKind::HostData)?;
        let mut values_in = MemoryBuffer::allocate(&context, source, MemoryKind::HostData)?;
        keys_out.zero()?;
        values_out.zero()?;
        keys_in.zero()?;
        values_in.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &keys_out.va().to_le_bytes())?;
        kernargs.write(8, &values_out.va().to_le_bytes())?;
        kernargs.write(16, &keys_in.va().to_le_bytes())?;
        kernargs.write(24, &values_in.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            keys_out,
            values_out,
            keys_in,
            values_in,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
            rows,
        })
    }

    /// Packs the rows given and answers what the card wrote, one packed row a vector.
    pub fn run(&mut self, keys: &[f32], values: &[f32]) -> io::Result<(Vec<u8>, Vec<u8>)> {
        let wanted = self.rows * Self::ELEMENTS;
        if keys.len() != wanted || values.len() != wanted {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a run of {} rows takes {wanted} key and {wanted} value elements and was given \
                     {} and {}",
                    self.rows,
                    keys.len(),
                    values.len()
                ),
            ));
        }
        for (buffer, source) in [(&mut self.keys_in, keys), (&mut self.values_in, values)] {
            let mut raw = Vec::with_capacity(source.len() * 4);
            for value in source {
                raw.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            buffer.write(0, &raw)?;
        }
        // The first row this dispatch writes. Flat addressing: row zero is the base of the buffer.
        self.kernargs.write(32, &0u64.to_le_bytes())?;
        self.keys_out.zero()?;
        self.values_out.zero()?;
        self.signal.arm()?;
        let packet = KernelDispatchPacket::new(
            [64, 1, 1],
            [(self.rows * 64) as u32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid nvfp4 packing packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(30))?;
        let bytes = self.rows * Self::ROW_BYTES;
        let mut packed = (Vec::with_capacity(bytes), Vec::with_capacity(bytes));
        for (buffer, out) in [
            (&self.keys_out, &mut packed.0),
            (&self.values_out, &mut packed.1),
        ] {
            for word in 0..bytes / 4 {
                out.extend_from_slice(&buffer.read_u32_volatile(word * 4)?.to_le_bytes());
            }
        }
        Ok(packed)
    }
}

pub struct NativeFp4ProbeRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    input: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativeFp4ProbeRunner {
    /// Dwords one dispatch answers, each holding eight codes. A whole number of waves, because the
    /// kernel takes no tail.
    pub const DWORDS: usize = 32;

    pub fn new() -> io::Result<Self> {
        let module = Emitter::gfx1201().emit_fp4_probe().map_err(|error| {
            io::Error::other(format!("four-bit float probe emission failed: {error:?}"))
        })?;
        module.validate().map_err(|error| {
            io::Error::other(format!("four-bit float probe validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        // Eight single-precision values out a dword in.
        let mut output =
            MemoryBuffer::allocate(&context, (Self::DWORDS * 32) as u64, MemoryKind::HostData)?;
        let mut input =
            MemoryBuffer::allocate(&context, (Self::DWORDS * 4) as u64, MemoryKind::HostData)?;
        output.zero()?;
        input.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &input.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            input,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    /// Answers what the hardware unpacked each of the `8 * dwords.len()` codes to.
    pub fn run(&mut self, dwords: &[u32]) -> io::Result<Vec<f32>> {
        if dwords.len() != Self::DWORDS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "the four-bit float probe takes exactly {} dwords and was given {}",
                    Self::DWORDS,
                    dwords.len()
                ),
            ));
        }
        let mut raw = Vec::with_capacity(dwords.len() * 4);
        for word in dwords {
            raw.extend_from_slice(&word.to_le_bytes());
        }
        self.input.write(0, &raw)?;
        self.kernargs
            .write(16, &(dwords.len() as u32).to_le_bytes())?;
        self.output.zero()?;
        self.signal.arm()?;
        let packet = KernelDispatchPacket::new(
            [32, 1, 1],
            [32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid four-bit float packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(30))?;
        let mut result = Vec::with_capacity(dwords.len() * 8);
        for index in 0..dwords.len() * 8 {
            result.push(f32::from_bits(self.output.read_u32_volatile(index * 4)?));
        }
        Ok(result)
    }
}

/// **Reads what the eight-bit float converts round to, off the hardware.**
///
/// `TF-P02-067`'s reference rounds by exhaustive search of each format's own table, which cannot be
/// wrong about a boundary but is only a claim about what *should* happen. This says what the one
/// instruction does, and where the two disagree it is the reference that moves: the cache holds what
/// the hardware wrote.
#[derive(Debug)]
pub struct NativeFp8ProbeRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    input: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativeFp8ProbeRunner {
    /// Pairs one dispatch answers. A wave takes thirty-two of them a round and the kernel takes no
    /// tail, so this is a whole number of waves by construction.
    pub const PAIRS: usize = 32 * 512;

    pub fn new() -> io::Result<Self> {
        let module = Emitter::gfx1201().emit_fp8_probe().map_err(|error| {
            io::Error::other(format!("eight-bit float probe emission failed: {error:?}"))
        })?;
        module.validate().map_err(|error| {
            io::Error::other(format!(
                "eight-bit float probe validation failed: {error:?}"
            ))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        // Two dwords a pair: one region for each convert.
        let mut output =
            MemoryBuffer::allocate(&context, (Self::PAIRS * 8) as u64, MemoryKind::HostData)?;
        let mut input =
            MemoryBuffer::allocate(&context, (Self::PAIRS * 8) as u64, MemoryKind::HostData)?;
        output.zero()?;
        input.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &input.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            input,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    /// Answers, for each value, the `e4m3` code and the `e5m2` code the hardware rounded it to.
    ///
    /// `values` is taken in pairs because the converts take two at a time, so an odd count is a
    /// refusal rather than a value quietly dropped.
    pub fn run(&mut self, values: &[f32]) -> io::Result<Vec<(u8, u8)>> {
        if !values.len().is_multiple_of(2) || values.len() / 2 > Self::PAIRS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "the eight-bit float probe takes an even count of at most {} values and was given {}",
                    Self::PAIRS * 2,
                    values.len()
                ),
            ));
        }
        let pairs = values.len() / 2;
        if !pairs.is_multiple_of(32) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the probe takes no tail: the pair count is a whole number of waves",
            ));
        }
        let mut raw = Vec::with_capacity(values.len() * 4);
        for value in values {
            raw.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        self.input.write(0, &raw)?;
        self.kernargs.write(16, &(pairs as u32).to_le_bytes())?;
        self.output.zero()?;
        self.signal.arm()?;
        let packet = KernelDispatchPacket::new(
            [32, 1, 1],
            [32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid eight-bit float packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(30))?;
        let mut result = Vec::with_capacity(values.len());
        for pair in 0..pairs {
            // Two regions, one a convert: the `e4m3` pairs first and the `e5m2` pairs after all of
            // them. Nothing is combined on the device, so nothing has to be taken apart here.
            let narrow = self.output.read_u32_volatile(pair * 4)?;
            let wide = self.output.read_u32_volatile((pairs + pair) * 4)?;
            result.push((narrow as u8, wide as u8));
            result.push(((narrow >> 8) as u8, (wide >> 8) as u8));
        }
        Ok(result)
    }
}

/// Measures the sustained INT8 WMMA issue rate with no memory traffic in the loop.
#[derive(Debug)]
pub struct NativeWmmaThroughputRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    #[allow(dead_code)]
    output: MemoryBuffer,
    #[allow(dead_code)]
    left: MemoryBuffer,
    #[allow(dead_code)]
    right: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativeWmmaThroughputRunner {
    pub fn new() -> io::Result<Self> {
        let module = Emitter::gfx1201().emit_wmma_throughput().map_err(|error| {
            io::Error::other(format!("WMMA throughput emission failed: {error:?}"))
        })?;
        Self::with_module(module)
    }

    /// The same probe over another instruction's module: the FP16 and FP8 issue-rate probes of
    /// TF-P02-095 S4 share this one's arguments, grid and four accumulator chains.
    pub fn with_module(module: crate::emitter::NativeModule) -> io::Result<Self> {
        module.validate().map_err(|error| {
            io::Error::other(format!("WMMA throughput validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let mut output = MemoryBuffer::allocate(&context, 1 << 20, MemoryKind::DeviceData)?;
        let mut left = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        let mut right = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        output.zero()?;
        left.zero()?;
        right.zero()?;
        left.write(0, &[1u8; 256])?;
        right.write(0, &[1u8; 256])?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &left.va().to_le_bytes())?;
        kernargs.write(16, &right.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            left,
            right,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    /// Returns the wall time of `dispatches` chained launches, each running `workgroups`
    /// workgroups of eight waves, every wave issuing `iterations * 4` WMMA instructions.
    pub fn run(
        &mut self,
        workgroups: u32,
        iterations: u32,
        dispatches: u32,
    ) -> io::Result<Duration> {
        if workgroups == 0 || iterations == 0 || dispatches == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "WMMA throughput probe needs positive workgroups, iterations and dispatches",
            ));
        }
        self.kernargs.write(24, &iterations.to_le_bytes())?;
        self.signal.arm()?;
        let started = Instant::now();
        let mut submitted_index = 0;
        for dispatch in 0..dispatches {
            let last = dispatch + 1 == dispatches;
            let packet = KernelDispatchPacket::new(
                [256, 1, 1],
                [workgroups * 256, 1, 1],
                self.code_va + self.descriptor_offset,
                self.kernargs.va(),
                if last { self.signal.va() } else { 0 },
            )
            .map_err(|error| {
                io::Error::other(format!("invalid WMMA throughput packet: {error:?}"))
            })?
            .with_fence_scopes(
                if dispatch == 0 {
                    FenceScope::System
                } else {
                    FenceScope::Agent
                },
                if last {
                    FenceScope::System
                } else {
                    FenceScope::Agent
                },
            );
            submitted_index = self.queue.publish_deferred(packet)?;
        }
        self.queue.commit_deferred(submitted_index)?;
        self.queue
            .wait_completion(&self.signal, submitted_index, Duration::from_secs(60))?;
        Ok(started.elapsed())
    }
}

/// **The four-bit matrix product, run once, so its layout is read rather than assumed.**
///
/// `v_wmma_i32_16x16x32_iu4` is not the eight-bit instruction with narrower elements: its depth is
/// thirty-two rather than sixteen, so a lane carries twice as many depth positions in the same eight
/// bytes, and where the second sixteen land is what a kernel written against a guess would get
/// wrong. It would compute a product either way — of the wrong pairs.
///
/// Operands are given as **nibbles**, one signed code an entry, indexed `lane * 16 + nibble`; the
/// runner packs two to a byte, low nibble first. Both operands are signed, which is what a key cache
/// and a query hold.
pub struct NativeWmmaProbeIu4Runner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    left: MemoryBuffer,
    right: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativeWmmaProbeIu4Runner {
    /// Lanes of the wave this runs on.
    pub const LANES: usize = 32;
    /// Nibbles one lane holds of each operand.
    pub const NIBBLES_PER_LANE: usize = 16;
    /// Entries one operand holds, which is the tile times its depth.
    pub const OPERAND_NIBBLES: usize = Self::LANES * Self::NIBBLES_PER_LANE;
    /// Accumulator registers a lane holds.
    pub const REGISTERS: usize = 8;
    /// The depth this instruction contracts over.
    pub const DEPTH: usize = 32;

    pub fn new() -> io::Result<Self> {
        let module = Emitter::gfx1201().emit_wmma_probe_iu4().map_err(|error| {
            io::Error::other(format!("INT4 WMMA probe emission failed: {error:?}"))
        })?;
        module.validate().map_err(|error| {
            io::Error::other(format!("INT4 WMMA probe validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let mut output = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        let mut left = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        let mut right = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        output.zero()?;
        left.zero()?;
        right.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &left.va().to_le_bytes())?;
        kernargs.write(16, &right.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            left,
            right,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    /// Two codes to a byte, low nibble first, which is the packing the whole cache uses.
    fn pack(entries: &[i8]) -> Vec<u8> {
        entries
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| (pair[0] as u8 & 0x0f) | ((pair[1] as u8 & 0x0f) << 4))
            .collect()
    }

    /// `left` and `right` are [`Self::OPERAND_NIBBLES`] signed codes each, indexed
    /// `lane * 16 + nibble`.
    pub fn run(&mut self, left: &[i8], right: &[i8]) -> io::Result<Vec<i32>> {
        if left.len() != Self::OPERAND_NIBBLES || right.len() != Self::OPERAND_NIBBLES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "the four-bit probe takes {} codes an operand",
                    Self::OPERAND_NIBBLES
                ),
            ));
        }
        self.left.write(0, &Self::pack(left))?;
        self.right.write(0, &Self::pack(right))?;
        self.output.zero()?;
        self.signal.arm()?;
        let packet = KernelDispatchPacket::new(
            [Self::LANES as u16, 1, 1],
            [Self::LANES as u32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid INT4 WMMA probe packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(10))?;
        let mut values = Vec::with_capacity(Self::LANES * Self::REGISTERS);
        for index in 0..Self::LANES * Self::REGISTERS {
            values.push(self.output.read_u32_volatile(index * 4)? as i32);
        }
        Ok(values)
    }
}

/// **The eight-bit float matrix product, run once, so its layout is read rather than assumed.**
///
/// Neither integer probe answers for `v_wmma_f32_16x16x16_fp8_fp8`: its operands are two registers
/// rather than four, its depth is sixteen rather than the four-bit product's thirty-two, and its
/// accumulator is single precision. What the prompt attention over a narrow value cache needs from
/// it is one number — whether the two bytes of a sixteen-bit unit, which is what a transposing load
/// moves, land in adjacent depth positions or in adjacent columns.
///
/// Operands are given as **codes**, one byte an entry, indexed `lane * 8 + byte`, narrowed by the
/// caller with the same reference the cache is written by. Keeping a probe's values to small
/// integers keeps every product and every sum exact, so a disagreement is a layout and never a
/// rounding.
pub struct NativeWmmaProbeFp8Runner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    left: MemoryBuffer,
    right: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativeWmmaProbeFp8Runner {
    /// Lanes of the wave this runs on.
    pub const LANES: usize = 32;
    /// Codes one lane holds of each operand.
    pub const CODES_PER_LANE: usize = 8;
    /// Entries one operand holds, which is the tile times its depth.
    pub const OPERAND_CODES: usize = Self::LANES * Self::CODES_PER_LANE;
    /// Accumulator registers a lane holds.
    pub const REGISTERS: usize = 8;
    /// The depth this instruction contracts over.
    pub const DEPTH: usize = 16;

    pub fn new() -> io::Result<Self> {
        let module = Emitter::gfx1201().emit_wmma_probe_fp8().map_err(|error| {
            io::Error::other(format!("fp8 WMMA probe emission failed: {error:?}"))
        })?;
        module.validate().map_err(|error| {
            io::Error::other(format!("fp8 WMMA probe validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let mut output = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        let mut left = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        let mut right = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        output.zero()?;
        left.zero()?;
        right.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &left.va().to_le_bytes())?;
        kernargs.write(16, &right.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            left,
            right,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    /// `left` and `right` are [`Self::OPERAND_CODES`] codes each, indexed `lane * 8 + byte`.
    pub fn run(&mut self, left: &[u8], right: &[u8]) -> io::Result<Vec<f32>> {
        if left.len() != Self::OPERAND_CODES || right.len() != Self::OPERAND_CODES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "the eight-bit float probe takes {} codes an operand",
                    Self::OPERAND_CODES
                ),
            ));
        }
        self.left.write(0, left)?;
        self.right.write(0, right)?;
        self.output.zero()?;
        self.signal.arm()?;
        let packet = KernelDispatchPacket::new(
            [Self::LANES as u16, 1, 1],
            [Self::LANES as u32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid fp8 WMMA probe packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(10))?;
        self.output.read_f32(0, Self::LANES * Self::REGISTERS)
    }
}

/// **Reading an eight-bit float back, in both halves of a register.**
///
/// `NativeFp8ProbeRunner` beside it proves the other direction — a single-precision value narrowed to
/// a code — and takes no `op_sel`, which the reader of a narrow value cache cannot do without: it
/// converts two bytes at a time and there are four in a register. A kernel that had the two halves
/// the wrong way round would still convert every byte and still produce a number for every element;
/// the elements would be in the wrong places, which is a defect no tolerance finds.
///
/// The whole format is two hundred and fifty-six codes, so a run is exhaustive rather than swept.
pub struct NativeFp8DecodeProbeRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    input: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativeFp8DecodeProbeRunner {
    /// Codes an eight-bit float names, which is also how many values a run answers.
    pub const CODES: usize = 256;
    /// Lanes of the wave this runs on.
    pub const LANES: usize = 32;

    pub fn new() -> io::Result<Self> {
        let module = Emitter::gfx1201()
            .emit_fp8_decode_probe()
            .map_err(|error| {
                io::Error::other(format!("fp8 decode probe emission failed: {error:?}"))
            })?;
        module.validate().map_err(|error| {
            io::Error::other(format!("fp8 decode probe validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let mut output = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        let mut input = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        output.zero()?;
        input.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &input.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            input,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    /// Answers what the card reads out of every one of the `codes` bytes, in the order they were
    /// given — so an element that came back from the wrong half of a register is a value out of
    /// place rather than a value out of range.
    pub fn run(&mut self, codes: &[u8]) -> io::Result<Vec<f32>> {
        if codes.len() != Self::CODES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "the probe takes {} codes and was given {}",
                    Self::CODES,
                    codes.len()
                ),
            ));
        }
        self.input.write(0, codes)?;
        self.output.zero()?;
        self.signal.arm()?;
        let packet = KernelDispatchPacket::new(
            [Self::LANES as u16, 1, 1],
            [Self::LANES as u32, 1, 1],
            self.code_va + self.descriptor_offset,
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid fp8 decode packet: {error:?}")))?
        .with_fence_scopes(FenceScope::System, FenceScope::System);
        let submitted = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(10))?;
        self.output.read_f32(0, Self::CODES)
    }
}
