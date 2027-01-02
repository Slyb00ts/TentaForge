// =============================================================================
// File: nano/mixer.rs
// Description: A causal Nano drafter over the target's normalized mixer inputs and final readout.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu nano::mixer -- --ignored
// =============================================================================

//! Each target pass leaves five groups of rows, one group per tap. Project them once,
//! then retain the five layers' keys and values by seat and absolute position. A mask
//! can see older masks in its own proposal but cannot write the seat's history.

use crate::device::{
    MetalBatch, MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView,
};
use crate::error::MetalError;
use crate::nano_price::{MODEL_WIDTH as HIDDEN, PROMPT_ROWS, VOCABULARY, WAITING_ROWS};

use tenta_pool_runtime::draft_contexts::DraftWindow;

mod attached;
#[cfg(test)]
mod device_tests;

pub(super) use attached::Attachment;

const DEPTH: usize = 5;
const MASKS: usize = 15;
const ROWS: usize = 1 + MASKS;
const FEATURES: usize = 5;
const MIXER_HEAD_WIDTH: usize = 128;
const KV: usize = 2 * MIXER_HEAD_WIDTH;
const QUERY: usize = 16 * MIXER_HEAD_WIDTH;
const INTERMEDIATE: usize = 6144;
const DYNAMIC: usize = 768;
const CODE_WIDTH: usize = 256;
const PAST: usize = 2047;
// A window can cross a block boundary. Prompt cuts end on absolute
// PROMPT_ROWS boundaries except for the last, possibly partial block.
pub(super) const JOINED_READOUTS: [usize; 1 + PAST.div_ceil(PROMPT_ROWS)] =
    [FEATURES * HIDDEN * 4 * PROMPT_ROWS; 1 + PAST.div_ceil(PROMPT_ROWS)];
// The last PAST committed positions must survive rejecting a full verification pass.
const HISTORY: usize = PAST + WAITING_ROWS;
const PICKS: usize = 32;

const TIME: usize = 0;
const PROJECTED: usize = 1;
const CONTEXT: usize = 2;
const KEY: usize = 3;
const VALUE_SLOT: usize = 4;
const STATE: usize = 5;
const NORMAL: usize = 6;
const TAPS: usize = 7;
const FILTERED: usize = 8;
const Q: usize = 9;
const MIXED: usize = 10;
const UPDATE: usize = 11;
const UP: usize = 12;
const GATE: usize = 13;
const FACTORS: usize = 14;
const SCORES: usize = 15;
const FIRST: usize = 16;
const SECOND: usize = 17;
const TOKENS: usize = 18;
const RINGS: usize = 19;
const ROOM: [usize; RINGS] = [
    PROMPT_ROWS * MIXER_HEAD_WIDTH * 4,
    PROMPT_ROWS * HIDDEN * 4,
    PROMPT_ROWS * HIDDEN * 4,
    PROMPT_ROWS * KV * 4,
    PROMPT_ROWS * KV * 4,
    ROWS * HIDDEN * 4,
    ROWS * HIDDEN * 4,
    ROWS * DYNAMIC * 4,
    ROWS * HIDDEN * 4,
    ROWS * QUERY * 4,
    ROWS * QUERY * 4,
    ROWS * HIDDEN * 4,
    ROWS * INTERMEDIATE * 4,
    ROWS * INTERMEDIATE * 4,
    MASKS * CODE_WIDTH * 4,
    MASKS * VOCABULARY * 4,
    MASKS * (VOCABULARY / 256) * PICKS * 8,
    MASKS * (VOCABULARY / 2048) * PICKS * 8,
    MASKS * 8,
];
pub(super) const RING_BYTES: usize = DEPTH * HISTORY * (2 * KV) * 4;

const _: () = assert!(RING_BYTES == crate::nano_price::MIXER_RING_BYTES);

/// One sealed image, one set of intermediates and two banks of taps.
/// Each allocation has its own page tail. Target tables are borrowed.
pub(crate) const fn mixer_fixed_bytes(page: u64, affine: bool) -> u64 {
    use tenta_execution_artifact::NanoMixer;
    let arena = if affine {
        NanoMixer::AFFINE_ARENA_BYTES
    } else {
        NanoMixer::ARENA_BYTES
    };
    let mut total = arena.next_multiple_of(page);
    let mut index = 0;
    while index < ROOM.len() {
        total += (ROOM[index] as u64).next_multiple_of(page);
        index += 1;
    }
    let per_row = (FEATURES * HIDDEN * 4) as u64;
    total
        + (per_row * PROMPT_ROWS as u64).next_multiple_of(page)
        + (per_row * crate::nano_price::STEP_ROWS as u64).next_multiple_of(page)
}

pub(super) const fn outside(positions: &std::ops::Range<usize>, end: usize) -> bool {
    tenta_pool_runtime::draft_contexts::ring_passes_over(
        positions.start,
        positions.end - positions.start,
        end,
        PAST,
    )
}

fn refuse(reason: &str) -> MetalError {
    MetalError::InvalidShape {
        kernel: "nano mixer",
        reason: reason.into(),
    }
}

// All offsets refer to the original BF16 file. The optional compact
// representation changes only the spans listed in the profile.
#[derive(Clone, Copy)]
struct Image<'a> {
    buffer: &'a MetalBuffer,
    base: usize,
    affine: bool,
}

#[derive(Clone, Copy)]
struct Matrix {
    at: usize,
    width: usize,
    rows: usize,
}

impl Matrix {
    const fn new(at: usize, width: usize, rows: usize) -> Self {
        Self { at, width, rows }
    }

    fn placement(self, affine: bool, projection: bool) -> Result<(usize, usize), MetalError> {
        let span = self.width * self.rows * 2;
        if !affine {
            return Ok((self.at, span));
        }
        let mut removed = 0;
        for (start, width, rows) in tenta_execution_artifact::NanoMixer::PROJECTIONS {
            if self.at + span <= start {
                break;
            }
            let original = width * rows * 2;
            let stored = width * rows / 128 * 80;
            if self.at < start + original {
                if projection && (self.at, self.width, self.rows) == (start, width, rows) {
                    return Ok((start - removed, stored));
                }
                return Err(refuse("unexpected affine projection range"));
            }
            removed += original - stored;
        }
        if projection {
            return Err(refuse("missing affine projection"));
        }
        Ok((self.at - removed, span))
    }

    fn view(self, image: Image<'_>, projection: bool) -> Result<MetalView<'_>, MetalError> {
        let (offset, length) = self.placement(image.affine, projection)?;
        MetalView::new(image.buffer, image.base + offset, length)
    }
}

const FACTOR: Matrix = Matrix::new(0, HIDDEN, CODE_WIDTH);
const LEFT: Matrix = Matrix::new(1_572_864, CODE_WIDTH, VOCABULARY);
const RIGHT: Matrix = Matrix::new(135_790_592, CODE_WIDTH, VOCABULARY);
const INPUT: Matrix = Matrix::new(270_008_320, FEATURES * HIDDEN, HIDDEN);
const GAIN: Matrix = Matrix::new(364_380_160, HIDDEN, 1);
const NORM: Matrix = Matrix::new(1_119_670_784, HIDDEN, 1);

#[derive(Clone, Copy)]
struct Layer(usize);

impl Layer {
    fn matrix(self, offset: usize, width: usize, rows: usize) -> Matrix {
        Matrix::new(364_386_304 + self.0 * 151_056_896 + offset, width, rows)
    }

    fn key(self) -> Matrix {
        self.matrix(122_745_088, HIDDEN, KV)
    }
    fn value(self) -> Matrix {
        self.matrix(149_484_032, HIDDEN, KV)
    }
    fn key_gain(self) -> Matrix {
        self.matrix(122_744_832, MIXER_HEAD_WIDTH, 1)
    }
}

struct Launch<'a> {
    tables: Vec<MetalView<'a>>,
    reads: Vec<usize>,
    writes: Vec<usize>,
    constants: Vec<u32>,
}

impl<'a> Launch<'a> {
    fn new(reads: &[usize], output: usize) -> Self {
        Self {
            tables: vec![],
            reads: reads.to_vec(),
            writes: vec![output],
            constants: vec![],
        }
    }

    fn table(mut self, view: MetalView<'a>) -> Self {
        self.tables.push(view);
        self
    }

    fn parameters(mut self, values: &[usize]) -> Result<Self, MetalError> {
        for &value in values {
            self.constants.push(
                u32::try_from(value).map_err(|_| refuse("position exceeds the device index"))?,
            );
        }
        Ok(self)
    }

    fn send(
        self,
        batch: &mut MetalBatch<'a>,
        pipeline: &'a MetalPipeline,
        grid: [usize; 2],
        threads: usize,
    ) -> Result<(), MetalError> {
        batch.encode(move |set| {
            let (read, write) = set.slots_listed(&self.reads, &self.writes)?;
            let mut args = self
                .tables
                .into_iter()
                .map(MetalBinding::ReadAt)
                .chain(read.into_iter().map(MetalBinding::Read))
                .chain(write.into_iter().map(MetalBinding::Write))
                .collect::<Vec<_>>();
            if !self.constants.is_empty() {
                args.push(MetalBinding::Inline(
                    self.constants
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect(),
                ));
            }
            Ok(MetalDispatch::checked(
                pipeline,
                args,
                [grid[0], grid[1], 1],
                [threads, 1, 1],
            ))
        })
    }
}

struct Kernels {
    product: MetalPipeline,
    q8_product: MetalPipeline,
    affine_product: MetalPipeline,
    embed: MetalPipeline,
    normalize: MetalPipeline,
    turn: MetalPipeline,
    filter: MetalPipeline,
    activate: MetalPipeline,
    remember: MetalPipeline,
    attention: MetalPipeline,
    shortlist: MetalPipeline,
    reduce: MetalPipeline,
    chain: MetalPipeline,
}

impl Kernels {
    fn new(device: &MetalDevice) -> Result<Self, MetalError> {
        let library = device.compile(include_str!("../nano_mixer.metal"))?;
        let make = |name, requested| {
            let pipeline = device.pipeline(&library, name)?;
            let maximum = pipeline.max_threads_per_threadgroup();
            if requested > maximum {
                return Err(MetalError::InvalidThreadgroup { requested, maximum });
            }
            Ok(pipeline)
        };
        Ok(Self {
            product: make("mixer_product", 128)?,
            q8_product: make("mixer_q8_product", 128)?,
            affine_product: make("mixer_affine_product", 128)?,
            embed: make("mixer_embed", 256)?,
            normalize: make("mixer_normalize", 32)?,
            turn: make("mixer_turn", 32)?,
            filter: make("mixer_filter", 256)?,
            activate: make("mixer_activate", 256)?,
            remember: make("mixer_remember", 256)?,
            attention: make("mixer_attention", 256)?,
            shortlist: make("mixer_shortlist", 32)?,
            reduce: make("mixer_reduce", 32)?,
            chain: make("mixer_chain", 32)?,
        })
    }
}

struct Pass<'a> {
    kernels: &'a Kernels,
    image: Image<'a>,
    slots: &'a [Option<usize>],
    batch: MetalBatch<'a>,
    rows: usize,
}

impl<'a> Pass<'a> {
    fn projection(&self) -> &'a MetalPipeline {
        if self.image.affine {
            &self.kernels.affine_product
        } else {
            &self.kernels.product
        }
    }

    fn product(&mut self, matrix: Matrix, from: usize, to: usize) -> Result<(), MetalError> {
        let kernel = self.projection();
        Launch::new(&[from], to)
            .table(matrix.view(self.image, true)?)
            .parameters(&[matrix.width, matrix.rows, self.rows, 0])?
            .send(
                &mut self.batch,
                kernel,
                [matrix.rows / 4, self.rows.div_ceil(4)],
                128,
            )
    }

    fn normalize(&mut self, gain: Matrix, from: usize, to: usize) -> Result<(), MetalError> {
        Launch::new(&[from], to)
            .table(gain.view(self.image, false)?)
            .send(&mut self.batch, &self.kernels.normalize, [self.rows, 1], 32)
    }

    fn rotate(&mut self, gain: Matrix, heads: usize, slot: usize) -> Result<(), MetalError> {
        Launch::new(&[TIME], slot)
            .table(gain.view(self.image, false)?)
            .parameters(&[heads])?
            .send(&mut self.batch, &self.kernels.turn, [heads, self.rows], 32)
    }

    fn kv(&mut self, layer: Layer, source: usize) -> Result<(), MetalError> {
        self.product(layer.key(), source, KEY)?;
        self.product(layer.value(), source, VALUE_SLOT)?;
        self.rotate(layer.key_gain(), KV / MIXER_HEAD_WIDTH, KEY)
    }

    fn capture(&mut self, rows: MetalView<'a>, segments: &[MixerRows]) -> Result<(), MetalError> {
        let kernel = self.projection();
        Launch::new(&[], PROJECTED)
            .table(INPUT.view(self.image, true)?)
            .table(rows)
            .parameters(&[INPUT.width, HIDDEN, self.rows, 0])?
            .send(
                &mut self.batch,
                kernel,
                [HIDDEN / 4, self.rows.div_ceil(4)],
                128,
            )?;
        self.normalize(GAIN, PROJECTED, CONTEXT)?;
        for index in 0..DEPTH {
            self.kv(Layer(index), CONTEXT)?;
            let mut first = 0;
            for &MixerRows {
                seat,
                position,
                count,
            } in segments
            {
                if let Some(slot) = self.slots[seat] {
                    Launch::new(&[KEY, VALUE_SLOT], slot)
                        .parameters(&[first, position, HISTORY, index])?
                        .send(&mut self.batch, &self.kernels.remember, [1, count], 256)?;
                }
                first += count;
            }
        }
        Ok(())
    }

    fn convolve(&mut self, base: Matrix, side: usize) -> Result<(), MetalError> {
        let (from, to) = if side == 0 {
            (NORMAL, FILTERED)
        } else {
            (UPDATE, STATE)
        };
        Launch::new(&[from, TAPS], to)
            .table(base.view(self.image, false)?)
            .parameters(&[side])?
            .send(
                &mut self.batch,
                &self.kernels.filter,
                [HIDDEN / 256, self.rows],
                256,
            )
    }

    fn layer(&mut self, layer: Layer, seat: usize, position: usize) -> Result<(), MetalError> {
        let attention = layer.matrix(0, HIDDEN, 4);
        self.normalize(layer.matrix(4_743_168, HIDDEN, 1), STATE, NORMAL)?;
        self.product(layer.matrix(24_576, HIDDEN, DYNAMIC), NORMAL, TAPS)?;
        self.convolve(attention, 0)?;
        self.product(layer.matrix(136_901_120, HIDDEN, QUERY), FILTERED, Q)?;
        self.rotate(
            layer.matrix(136_900_864, MIXER_HEAD_WIDTH, 1),
            QUERY / MIXER_HEAD_WIDTH,
            Q,
        )?;
        self.kv(layer, FILTERED)?;
        let ring = self.slots[seat].ok_or_else(|| refuse("no key history for the seat"))?;
        Launch::new(&[Q, KEY, VALUE_SLOT, ring], MIXED)
            .parameters(&[0, position, HISTORY, layer.0])?
            .send(
                &mut self.batch,
                &self.kernels.attention,
                [QUERY / MIXER_HEAD_WIDTH, self.rows],
                256,
            )?;
        self.product(layer.matrix(124_317_952, QUERY, HIDDEN), MIXED, UPDATE)?;
        self.convolve(attention, 1)?;

        let feed = layer.matrix(117_995_520, HIDDEN, 4);
        self.normalize(layer.matrix(122_738_688, HIDDEN, 1), STATE, NORMAL)?;
        self.product(layer.matrix(118_020_096, HIDDEN, DYNAMIC), NORMAL, TAPS)?;
        self.convolve(feed, 0)?;
        self.product(layer.matrix(80_246_784, HIDDEN, INTERMEDIATE), FILTERED, UP)?;
        self.product(
            layer.matrix(42_498_048, HIDDEN, INTERMEDIATE),
            FILTERED,
            GATE,
        )?;
        Launch::new(&[UP], GATE).send(
            &mut self.batch,
            &self.kernels.activate,
            [INTERMEDIATE / 256 * self.rows, 1],
            256,
        )?;
        self.product(layer.matrix(4_749_312, INTERMEDIATE, HIDDEN), GATE, UPDATE)?;
        self.convolve(feed, 1)
    }

    fn choose(
        &mut self,
        tables: MixerVocabulary<'a>,
        seat: usize,
        position: usize,
        anchor: u32,
    ) -> Result<(), MetalError> {
        Launch::new(&[], STATE)
            .table(tables.embedding)
            .parameters(&[anchor as usize, tables.words.code() as usize])?
            .send(
                &mut self.batch,
                &self.kernels.embed,
                [HIDDEN / 4 / 256, self.rows],
                256,
            )?;
        for index in 0..DEPTH {
            self.layer(Layer(index), seat, position)?;
        }
        self.normalize(NORM, STATE, NORMAL)?;
        let masks = self.rows - 1;
        let projection = match tables.words {
            MixerWords::Bf16 => &self.kernels.product,
            MixerWords::Q8 => &self.kernels.q8_product,
        };
        for (table, outputs, slot, kernel) in [
            (
                FACTOR.view(self.image, true)?,
                CODE_WIDTH,
                FACTORS,
                self.projection(),
            ),
            (tables.output, VOCABULARY, SCORES, projection),
        ] {
            Launch::new(&[NORMAL], slot)
                .table(table)
                .parameters(&[HIDDEN, outputs, masks, 1])?
                .send(
                    &mut self.batch,
                    kernel,
                    [outputs / 4, masks.div_ceil(4)],
                    128,
                )?;
        }
        Launch::new(&[SCORES], FIRST).send(
            &mut self.batch,
            &self.kernels.shortlist,
            [VOCABULARY / 256, masks],
            32,
        )?;
        let mut width = VOCABULARY / 256 * PICKS;
        let (mut current, mut scratch) = (FIRST, SECOND);
        while width > PICKS {
            let tiles = width.div_ceil(256);
            Launch::new(&[current], scratch)
                .parameters(&[width])?
                .send(&mut self.batch, &self.kernels.reduce, [tiles, masks], 32)?;
            width = tiles * PICKS;
            std::mem::swap(&mut current, &mut scratch);
        }
        Launch::new(&[FACTORS, current], TOKENS)
            .table(LEFT.view(self.image, false)?)
            .table(RIGHT.view(self.image, false)?)
            .parameters(&[anchor as usize, masks])?
            .send(&mut self.batch, &self.kernels.chain, [1, 1], 32)
    }
}

#[derive(Clone, Copy)]
pub(super) struct MixerRows {
    pub(super) seat: usize,
    pub(super) position: usize,
    pub(super) count: usize,
}

// These words belong to the target. Neither format changes the draft's
// own projection, filters, codebooks or arithmetic.
#[derive(Clone, Copy)]
enum MixerWords {
    Bf16,
    Q8,
}

impl MixerWords {
    const fn code(self) -> u32 {
        match self {
            Self::Bf16 => 30,
            Self::Q8 => 8,
        }
    }

    const fn stride(self) -> usize {
        match self {
            Self::Bf16 => HIDDEN * 2,
            Self::Q8 => HIDDEN / 32 * 34,
        }
    }
}

#[derive(Clone, Copy)]
struct MixerVocabulary<'a> {
    words: MixerWords,
    embedding: MetalView<'a>,
    output: MetalView<'a>,
}

pub(super) struct MixerDraft {
    kernels: Kernels,
    room: Vec<MetalBuffer>,
    base: usize,
    affine: bool,
    history: Vec<DraftWindow>,
    slots: Vec<Option<usize>>,
}

fn angles(buffer: &mut MetalBuffer, segments: &[MixerRows]) {
    let rates: [f64; MIXER_HEAD_WIDTH / 2] =
        std::array::from_fn(|i| 10_000.0f64.powf(-(i as f64) / (MIXER_HEAD_WIDTH / 2) as f64));
    let bytes = buffer.as_bytes_mut();
    let mut offset = 0;
    for part in segments {
        for p in part.position..part.position + part.count {
            for rate in rates {
                let (s, c) = (p as f64 * rate).sin_cos();
                bytes[offset..offset + 4].copy_from_slice(&(c as f32).to_le_bytes());
                bytes[offset + 4..offset + 8].copy_from_slice(&(s as f32).to_le_bytes());
                offset += 8;
            }
        }
    }
}

impl MixerDraft {
    pub(super) fn new(
        device: &MetalDevice,
        seats: usize,
        base: usize,
        affine: bool,
    ) -> Result<Self, MetalError> {
        if seats == 0 {
            return Err(refuse("no draft seats"));
        }
        let kernels = Kernels::new(device)?;
        let room = ROOM
            .into_iter()
            .map(|n| device.allocate(n))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            kernels,
            room,
            base,
            affine,
            history: vec![DraftWindow::default(); seats],
            slots: vec![None; seats],
        })
    }

    // A seat already owns this storage in its Nano drafting record. Slots name
    // buffers in a command batch, never grants or a second set of reservations.
    pub(super) fn install(&mut self, seat: usize, mut ring: MetalBuffer) {
        debug_assert!(self.slots[seat].is_none());
        debug_assert_eq!(ring.byte_len(), RING_BYTES);
        ring.as_bytes_mut().fill(0);
        self.slots[seat] = Some(self.room.len());
        self.room.push(ring);
        self.history[seat] = DraftWindow::default();
    }

    pub(super) fn clear(&mut self, seat: usize) {
        self.history[seat] = DraftWindow::default();
        if let Some(slot) = self.slots[seat] {
            self.room[slot].as_bytes_mut().fill(0);
        }
    }

    pub(super) fn remove(&mut self, seat: usize) -> bool {
        self.clear(seat);
        let Some(slot) = self.slots[seat].take() else {
            return false;
        };
        self.room.swap_remove(slot);
        if slot < self.room.len() {
            let moved = self
                .slots
                .iter_mut()
                .find(|own| **own == Some(self.room.len()))
                .expect("a moved ring has an owner");
            *moved = Some(slot);
        }
        true
    }

    pub(super) fn holds(&self, seat: usize) -> bool {
        self.slots.get(seat).is_some_and(Option::is_some)
    }

    pub(super) fn ready(&self, seat: usize, position: usize) -> bool {
        self.history
            .get(seat)
            .is_some_and(|history| history.ready(position, PAST))
    }

    pub(super) fn commit(&mut self, seat: usize, position: usize) {
        self.history[seat].commit(position);
    }

    fn pass<'a>(
        &'a mut self,
        device: &'a MetalDevice,
        image: &'a MetalBuffer,
        segments: &[MixerRows],
    ) -> Result<Pass<'a>, MetalError> {
        use tenta_execution_artifact::NanoMixer;
        let size = if self.affine {
            NanoMixer::AFFINE_BYTES
        } else {
            NanoMixer::BYTES
        };
        if image
            .byte_len()
            .checked_sub(self.base)
            .is_none_or(|len| (len as u64) < size)
        {
            return Err(refuse("wrong mixer payload length"));
        }
        let mut rows = 0;
        for (i, s) in segments.iter().enumerate() {
            if s.seat >= self.history.len()
                || s.count == 0
                || s.count > PROMPT_ROWS - rows
                || s.position > u32::MAX as usize - s.count
                || segments[..i].iter().any(|other| other.seat == s.seat)
            {
                return Err(refuse("bad span in the mixer pass"));
            }
            rows += s.count;
        }
        if rows == 0 {
            return Err(refuse("empty mixer pass"));
        }
        angles(&mut self.room[TIME], segments);
        Ok(Pass {
            kernels: &self.kernels,
            image: Image {
                buffer: image,
                base: self.base,
                affine: self.affine,
            },
            slots: &self.slots,
            batch: device.batch(&mut self.room)?,
            rows,
        })
    }

    pub(super) fn capture(
        &mut self,
        device: &MetalDevice,
        image: &MetalBuffer,
        taps: &MetalBuffer,
        segments: &[MixerRows],
    ) -> Result<f64, MetalError> {
        let mut run = || {
            let mut pass = self.pass(device, image, segments)?;
            let view = MetalView::new(taps, 0, pass.rows * FEATURES * HIDDEN * 4)?;
            pass.capture(view, segments)?;
            Ok(pass.batch.finish()?.gpu_seconds)
        };
        let result = run();
        if result.is_ok() {
            for &segment in segments {
                if self.slots[segment.seat].is_some() {
                    self.history[segment.seat]
                        .extend(segment.position..segment.position + segment.count, HISTORY);
                }
            }
        } else {
            for segment in segments {
                if let Some(history) = self.history.get_mut(segment.seat) {
                    *history = DraftWindow::default();
                }
            }
        }
        result
    }

    fn propose(
        &mut self,
        device: &MetalDevice,
        image: &MetalBuffer,
        tables: MixerVocabulary<'_>,
        ask: MixerRows,
        token: u32,
    ) -> Result<Vec<u32>, MetalError> {
        let MixerRows {
            seat,
            position,
            count,
        } = ask;
        if !self.ready(seat, position)
            || !(1..=MASKS).contains(&count)
            || token as usize >= VOCABULARY
            || tables.embedding.byte_len() != tables.words.stride() * VOCABULARY
            || tables.output.byte_len() != tables.words.stride() * VOCABULARY
        {
            return Err(refuse(
                "cannot draft from this anchor, context or pair of target matrices",
            ));
        }
        let mut pass = self.pass(
            device,
            image,
            &[MixerRows {
                count: count + 1,
                ..ask
            }],
        )?;
        pass.choose(tables, seat, position, token)?;
        pass.batch.finish()?;
        let mut path = Vec::with_capacity(count);
        for pair in self.room[TOKENS].as_bytes()[..count * 8].as_chunks::<8>().0 {
            let id = u32::from_le_bytes(pair[..4].try_into().expect("a proposal"));
            if id as usize >= VOCABULARY {
                return Err(refuse("non-finite scores for a mixer proposal"));
            }
            path.push(id);
        }
        Ok(path)
    }
}
