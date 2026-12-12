// =============================================================================
// File: chunk.rs
// Description: Prefill chunk engine: one queue, one code object per stage, one kernel-argument arena, and one submission for a whole chunk of tokens through a whole layer.
// Example: NativePrefillEngine::new(1)?.run_layer(&plan, 0, 0)
// =============================================================================

use super::product::{Product, matrix_product};
use super::program::{Dispatch, Program};
use super::resident::{Kind, Plane};
// **Moved to `tenta-schedule`** (TF-P02-077, B1 slice S6): the model shape the programs answer
// for and one dense layer's plan are what every backend's dense engine reads.
use super::working::{CHUNK_TOKENS, Widths, Working};
use crate::kernels::selection::ScannedRow;
use crate::memory::{CacheArena, MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;
// **The seat rules both engines ask the same way** (TF-P02-077, B1 slice S7): bounds, the
// reservation answer, what a seat holds.
use std::ops::Range;
use std::time::{Duration, Instant};
use tenta_cache::capacity::{BlockTable, CacheGeometry, MappedRow};
use tenta_pool_runtime::BlockOffset;
pub use tenta_schedule::dense::{LayerPlan, ProgramShape};
use tenta_schedule::seat as seat_rules;

/// **The model width the emitted programs were built for.**
///
/// It was described as *"model width of the frozen Bielik profile"*, which is what it was and is not
/// what it may be. `TF-P02-047` stage five found the reason it cannot simply become a field:
/// `kernel-forge` multiplies this number into the prefill attention's address arithmetic as the
/// immediate of a `v_mul_u32_u24`, so a program emitted with it addresses the query rows of a model
/// of this width and no other. `Program::AttentionFlash` of this engine is that program.
///
/// **Until stage five nothing checked that.** The head count was paired with its emitted twin and
/// the pairing caught a mistake the same day; this one and [`KV_ELEMENTS`] were not paired at all,
/// and could have drifted in silence. Both are now rows of `kernel-forge`'s geometry table, against
/// `attention_flash::QUERY_STRIDE` and `attention_flash::KV_STRIDE`, and the build fails when they
/// disagree.
///
/// The width a request runs with is read from the model file and **checked against this** before the
/// device is opened. See [`NativePrefillEngine::with_cache`].
pub const HIDDEN: usize = 4_096;
/// **The widest feed-forward this engine's buffers may be cut for.**
///
/// Not a model's width — `TF-P02-047` stage three took that out and put it on the engine, read from
/// the file. This is what remains of the constant: a bound on how much a single activation buffer
/// may be asked for, so a metadata field that says something absurd is a refusal naming the number
/// rather than an allocation that fails somewhere else. It is the widest of the frozen files
/// (`qwen38-27b-Q4_K_M.gguf`, 17 408) rounded up to the next multiple of the chunk width.
pub const MAX_FEED_FORWARD: usize = 32_768;
/// **The key-and-value elements one position occupies, as the emitted programs were built for.**
///
/// Eight grouped heads of 128 in the frozen Bielik profile — and, like [`HIDDEN`], an immediate in
/// the prefill attention's address arithmetic rather than a number the host is free to choose. Paired
/// with `attention_flash::KV_STRIDE` in `kernel-forge`'s geometry table since stage five.
pub const KV_ELEMENTS: usize = 1_024;

/// **How many rows of headroom this engine's cache buffers carry past the pool's last block.**
///
/// The flash attention fetches the next tile at the bottom of its loop and only then tests whether
/// there is one, so the last turn reads past the history it folded. The buffer is cut longer by
/// this much so that read lands inside the allocation.
///
/// **It is a parameter of `layer_kv_bytes` and not that function's own literal**, because the mixed
/// engine reads further and cuts sixteen: a shared sizing function with one engine's constant baked
/// in charged the other engine's fit less than its allocation took. The rule stays shared; the
/// distance each engine reads is each engine's own.
pub(crate) const CACHE_SLACK_ROWS: usize = 8;

/// **How many positions one block of the key and value cache holds.**
///
/// The cache is not a region a seat owns end to end — it is a pool of blocks, and a region is the
/// row of the block table that names which ones it holds. This is the size of one of them, and it
/// is bound to `kernel-forge`'s `KV_BLOCK_POSITIONS` by the constant table because every kernel
/// that reads the cache derives an address from it.
///
/// Sixteen is a floor the instruction set sets. `attention_flash` reads a tile of sixteen positions
/// a wave through one transposed load, so a smaller block would break that read into sixteen. And
/// larger is not free: a block spans every layer, so at two hundred and fifty-six positions one
/// block of `bielik-7b` is thirty-two megabytes and a request of ten tokens holds all of it.
pub const KV_BLOCK_POSITIONS: usize = 16;
/// **The query heads the decode attention *program* was emitted for.**
///
/// Not a bound and not a preference: `kernel-forge` bakes this count into the machine code. The
/// group index is recovered with a shift by `GROUPS.trailing_zeros()` and a mask of `GROUPS - 1`,
/// both computed at emission from `HEADS / HEADS_PER_WAVE`, so a program built for thirty-two heads
/// addresses sixteen groups and will keep addressing sixteen whatever a host hands it.
///
/// `TF-P02-047` stage four set out to delete this and found that it cannot be deleted — it can only
/// be made **honest**. The head count a request runs with now comes from the model file and drives
/// the two dispatch grids and the attention scratch; this says what the program can answer for, and
/// a model whose file declares anything else is **refused at construction** rather than dispatched
/// into a kernel that would compute the wrong head index and fold the result into an answer nobody
/// compares. That is the `-inf` failure `bielik/mod.rs` already demonstrated, and it is the one
/// thing this stage must not reproduce.
///
/// `kernel-forge`'s geometry table pairs this constant with `attention_decode::HEADS` and fails the
/// build if the two drift apart. It caught this change; the pairing is why.
pub const ATTENTION_DECODE_PROGRAM_HEADS: usize = 32;
/// **Waves in one workgroup of the decode attention, and slices of the cache one head is cut into.**
/// Both are declared in the kernel source as well — `.set WAVES` and the split arrives as an argument
/// — and these are what every dispatch of it must agree with. A wave folds one position at a time, so
/// the wave count is the depth of the chain of dependent loads; the slice count is how many compute
/// units the head reaches, because one workgroup lives on one of them and this model has thirty-two
/// heads on a board of sixty-four.
pub const ATTENTION_DECODE_WAVES: u16 = 16;
/// The most slices a head of the whole model is cut into: thirty-two heads are sixteen workgroups a
/// slice, so four slices are the board.
pub const ATTENTION_DECODE_SPLIT: u32 = 4;
/// **The most slices any head is cut into**, which the multi-row program's fold is written out to
/// (bound to its `SLICES_MOST` by `kernel-forge`).
pub const ATTENTION_DECODE_SPLIT_MOST: u32 = 8;
/// **Compute units of the board the cut is aimed at.** One workgroup lives on one of them.
pub const ATTENTION_DECODE_UNITS: u32 = 64;
/// **Where a decode attention reads how many of a head's slices one workgroup walks**, as a shift
/// (bound to the kernel's own `WALK_WORD` by `kernel-forge`). A dispatch that writes nothing there
/// asks for one slice a workgroup.
pub const ATTENTION_DECODE_WALK_WORD: usize = 128;

/// **The most slices a row's head is cut into, by the heads its program answers**: as many as fill
/// the board with one workgroup a slice, never fewer than the whole model's four nor more than the
/// fold holds. A card's share of a tensor group answers half the heads or fewer, and at four slices
/// its row left half the board idle (`evidence/TF-P02-104/amd-dense-fp8-cache-served-20261127.md`,
/// section 9).
///
/// **The slices are the row's numerics**: the order its partial sums meet in. So this is a rule of
/// the heads and [`attention_slices`] one of the row's own reach, and neither reads the pass. What
/// follows the pass is how many workgroups walk those slices ([`attention_spread`]), which moves
/// no bit.
#[must_use]
pub const fn attention_decode_split(query_heads: usize) -> u32 {
    let fill = ATTENTION_DECODE_UNITS / attention_decode_groups(query_heads);
    if fill < ATTENTION_DECODE_SPLIT {
        ATTENTION_DECODE_SPLIT
    } else if fill > ATTENTION_DECODE_SPLIT_MOST {
        ATTENTION_DECODE_SPLIT_MOST
    } else {
        fill
    }
}

/// **How many workgroups a head pair's slices are spread over.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttentionSpread {
    /// What the pass's rows leave of the board ([`attention_spread`]): what the dense engine asks.
    ByThePass,
    /// A stated count, a power of two (no more than a row's slices are ever used): the card test
    /// that holds every spread to one answer, and the routed readers, whose walk no card test holds
    /// and which state one workgroup a slice.
    Stated(u32),
}

/// **Workgroups a head pair's `slices` are spread over in a pass of `rows` rows**: all of them
/// while the pass leaves the board room, and fewer as its rows fill it, each workgroup then walking
/// several slices in turn. A slice is folded the same way whoever walks it, so this is free to
/// follow the pass where the slices are not (`attention_spread_device_tests` holds every count to
/// the same bits).
///
/// **Measured on the R9700, and it is the cache's** (`evidence/TF-P02-104/amd-decode-spread-20261128.md`):
/// over half precision a pass that fills the board decodes up to 2.3 % faster at one workgroup a
/// head pair than at one a slice, and a card's share cut into eight costs four long requests
/// nothing where one workgroup a slice cost them 3 to 4 %. Over the FP8 cache every walk measured
/// slower, by 1 to 5 %: a position costs more instructions there for half the bytes, and the card
/// wants the waves. So the FP8 cache keeps one workgroup a slice.
#[must_use]
pub const fn attention_spread(
    rows: u32,
    groups: u32,
    slices: u32,
    cache: crate::kernels::catalogue::CacheStreams,
) -> u32 {
    if cache.fp8_keys {
        return slices;
    }
    let busy = rows.saturating_mul(groups);
    if busy == 0 || busy >= ATTENTION_DECODE_UNITS {
        return 1;
    }
    let room = ATTENTION_DECODE_UNITS / busy;
    let spread = 1 << (31 - room.leading_zeros());
    if spread > slices { slices } else { spread }
}
/// Positions a slice wants before it is worth being a workgroup of its own. A slice has to fill a
/// turn of the loop — thirty-two waves with eight positions each — before the publication, the atomic
/// and the fold across slices are paid for by the compute units it reaches. Measured on Bielik 11B:
/// cutting into four at a depth of sixteen thousand is `39.21 -> 42.61 t/s`, and the same cut over a
/// response of eight thousand, where most steps are far shorter, is `63.54 -> 62.06`. So the cut is
/// chosen per step from the length in front of it.
///
/// Eight slices from two thousand positions each was measured and is worse: `42.97 -> 41.51` at a
/// depth of sixteen thousand, and one run in two stopped. Four is where this stands.
///
/// **The threshold moved from four thousand to two hundred and fifty-six when a workgroup began
/// answering two heads.** Half as many head-groups is half as many workgroups, and at four thousand
/// positions that left sixteen of the board's sixty-four compute units with work: the same change
/// that is worth `+1.7%` at sixteen thousand cost `-3.4%` there until the cut followed it. Swept at
/// four thousand: `66.57` at a threshold of four thousand, `69.46` at two thousand, `69.15` at one
/// thousand and at two hundred and fifty-six; at five hundred, `75.53 / 75.35 / 75.37 / 75.85`. A
/// slice also carries twice the work it used to, so it pays for its merge over a shorter run.
const ATTENTION_SLICE_POSITIONS: u32 = 256;
/// **Positions a slice wants past the whole model's four.** Every slice is merged across its waves
/// and published whoever walks it, so a short one costs a pass whose rows already fill the board:
/// a card's share cut into eight from two thousand positions decoded eight requests of 2.3K at once
/// 2.2 % slower in half precision and 4.8 % slower over the FP8 cache than at four, where one
/// request gained nothing under 4.8K, 1 to 3 % at 7.1K and 3 to 13 % from 9.4K to 32.9K
/// (`evidence/TF-P02-104/amd-decode-spread-20261128.md`). So the eighth slice waits for a slice of
/// a thousand positions.
const ATTENTION_WIDE_SLICE_POSITIONS: u32 = 1024;

/// The cosine and sine one position's rotation is built from, a pair per rotary pair.
///
/// Pulled out of `build_rotary_table` so the arithmetic can be checked against
/// `tenta_reference::rotary_interleaved` on the host. The table itself needs a device allocation and
/// so is unreachable from `cargo test`, which meant the whole repaired path — the serving path
/// reading an admitted frequency base and this loop turning it into coefficients — had no automated
/// cover at any level: reintroducing a literal here would have passed every gate in this tree.
fn rotary_coefficients(frequency_base: f32, position: usize) -> impl Iterator<Item = (f32, f32)> {
    (0..ROTARY_PAIRS).map(move |pair| {
        let frequency = frequency_base.powf(-((2 * pair) as f32) / (2 * ROTARY_PAIRS) as f32);
        let (sin, cos) = (position as f32 * frequency).sin_cos();
        (cos, sin)
    })
}

/// **The rotary coefficients, and the only route to their device addresses.**
///
/// This module exists because of a defect this tree paid for three times. The coefficients live in
/// two device buffers that are allocated with the engine and written by `build_rotary_table`. When
/// they are allocated and never written they read as zero, and a rotation by a cosine of zero and a
/// sine of zero does not fail — it multiplies the query and the key to nothing. The run still
/// submits, still returns `Ok`, still reports a wall time, and still names a token. Three probes in
/// `examples/` carried exactly that: `prefill-logits` selected `3007` against its own frozen `13`,
/// and `prefill-bielik7b` and `prefill-layer` blamed their projection kernels for a device vector
/// that was zero because nothing had rotated it.
///
/// Adding the missing call in three places fixes three probes and leaves the fourth caller to be
/// written. So the buffers moved in here instead, with private fields. Nothing outside this module
/// can name a rotary address at all; the one function that hands one out refuses while the table is
/// unwritten. Rotating by coefficients that were never built is now unreachable rather than
/// remembered, and the compiler is what enforces it — not a reviewer, and not this comment.
mod rotary {
    use super::{
        CacheGeometry, MemoryBuffer, MemoryKind, NativeContext, ROTARY_PAIRS, rotary_coefficients,
    };
    use std::io;

    /// The refusal an unbuilt table raises. One definition, so the message a caller reads and the
    /// test that pins it cannot drift apart.
    pub(super) const ROTARY_TABLE_NOT_BUILT: &str = "rotary table not built: its coefficients were never written, so every position would \
         rotate by a cosine and a sine of zero and the query and the key would come back as zero; \
         call NativePrefillEngine::build_rotary_table with the model's rope frequency base before \
         a chunk or a decode step";

    /// Whether the coefficients have been written, and what they were written from.
    ///
    /// A closed pair with no wildcard reader. The frequency base is carried rather than dropped so
    /// that the built state is a record of what produced the table and not a bare flag.
    #[derive(Debug)]
    pub(super) enum Coefficients {
        NeverBuilt,
        Built { frequency_base: f32 },
    }

    impl Coefficients {
        /// The base the table was written from, or the refusal.
        ///
        /// Pure on purpose: the table itself needs a device allocation and so is unreachable from
        /// `cargo test`, but this gate — the part that decides between a number and a refusal — is
        /// checkable on a host with no card.
        pub(super) fn require_built(&self) -> io::Result<f32> {
            match self {
                Coefficients::NeverBuilt => Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    ROTARY_TABLE_NOT_BUILT,
                )),
                Coefficients::Built { frequency_base } => Ok(*frequency_base),
            }
        }
    }

    /// The device addresses of a built table. Obtainable only from `RotaryTable::addresses`, which
    /// is the gate; there is no constructor here that does not go through it.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct RotaryAddresses {
        pub(super) cosine: u64,
        pub(super) sine: u64,
        /// The inverse rotation's sine. See [`RotaryTable::inverse_sine`].
        pub(super) inverse_sine: u64,
    }

    /// Two device buffers and the record of what wrote them. The buffers are private to this
    /// module, so `.va()` on either of them is not an expression the rest of this crate can write.
    #[derive(Debug)]
    pub(super) struct RotaryTable {
        cosine: MemoryBuffer,
        sine: MemoryBuffer,
        /// The same table with every sine negated, which is the **inverse** rotation.
        ///
        /// A rotation by `-p` is a rotation by `p` with the sine's sign flipped, and the dispatch
        /// reads cosine and sine from two separate pointers — so undoing a position costs a second
        /// table and no second kernel. Moving a span from `a` to `b` is therefore two passes: undo
        /// `a`, apply `b`. It is deliberately not one pass by a constant delta, because the kernel
        /// indexes the table **per token** and a span's delta is constant while its positions are
        /// not: one pass would need a kernel that takes two bases, and two passes need neither.
        ///
        /// The cost is the precision of two rotations rather than one, measured at `2.5e-5` in
        /// `evidence/TF-P02-020/why-a-fragment-is-not-a-prefix.md`, which is why `ADR-0010` exists.
        inverse_sine: MemoryBuffer,
        state: Coefficients,
    }

    impl RotaryTable {
        /// One entry per rotary pair per position the cache reserves, on each of the two buffers.
        /// The size comes from the same `CacheGeometry` the table is later filled from, so the
        /// allocation and the fill cannot disagree about how many positions exist.
        pub(super) fn allocate(
            context: &NativeContext,
            geometry: &CacheGeometry,
        ) -> io::Result<Self> {
            let [cosine, sine, inverse_sine] = Self::device_bytes(geometry)?;
            Ok(Self {
                cosine: MemoryBuffer::allocate(context, cosine, MemoryKind::DeviceData)?,
                sine: MemoryBuffer::allocate(context, sine, MemoryKind::DeviceData)?,
                inverse_sine: MemoryBuffer::allocate(
                    context,
                    inverse_sine,
                    MemoryKind::DeviceData,
                )?,
                state: Coefficients::NeverBuilt,
            })
        }

        /// **The three tables' bytes, in the order [`Self::allocate`] cuts them**: what a
        /// working-set prediction counts (ADR-0039).
        pub(super) fn device_bytes(geometry: &CacheGeometry) -> io::Result<[u64; 3]> {
            let bytes = Self::bytes(geometry)? as u64;
            Ok([bytes; 3])
        }

        fn bytes(geometry: &CacheGeometry) -> io::Result<usize> {
            geometry
                .per_position(ROTARY_PAIRS * 4)
                .map_err(io::Error::other)
        }

        /// Writes the coefficients for every position the cache reserves. The pattern repeats every
        /// head, so a position needs `ROTARY_PAIRS` entries, and the frequencies depend only on the
        /// pair: computing them here costs one exponentiation per entry rather than per token.
        pub(super) fn build(
            &mut self,
            frequency_base: f32,
            geometry: &CacheGeometry,
        ) -> io::Result<()> {
            let bytes = Self::bytes(geometry)?;
            let mut cosine = Vec::with_capacity(bytes);
            let mut sine = Vec::with_capacity(bytes);
            let mut inverse = Vec::with_capacity(bytes);
            for position in 0..geometry.positions() {
                for (cos, sin) in rotary_coefficients(frequency_base, position) {
                    cosine.extend_from_slice(&cos.to_le_bytes());
                    sine.extend_from_slice(&sin.to_le_bytes());
                    // The negation is exact in binary floating point — it flips one bit — so the
                    // inverse table is the forward one and not an approximation of it.
                    inverse.extend_from_slice(&(-sin).to_le_bytes());
                }
            }
            self.cosine.write(0, &cosine)?;
            self.sine.write(0, &sine)?;
            self.inverse_sine.write(0, &inverse)?;
            // Published only once both writes have landed. A failure on the second leaves the table
            // refusing rather than half written and silent, which is the state this module exists
            // to make unreachable.
            self.state = Coefficients::Built { frequency_base };
            Ok(())
        }

        /// The addresses a dispatch rotates from, or the refusal. This is the only way out of this
        /// module for either buffer's address.
        pub(super) fn addresses(&self) -> io::Result<RotaryAddresses> {
            self.state.require_built()?;
            Ok(RotaryAddresses {
                cosine: self.cosine.va(),
                sine: self.sine.va(),
                inverse_sine: self.inverse_sine.va(),
            })
        }
    }
}

use rotary::RotaryTable;

mod bielik_chain;
pub(crate) mod gemma4_pass_scratch;
pub(crate) mod gemma4_program;
mod pipeline;
mod tensor;
pub(crate) use super::group::keep_mapped;
pub use super::group::{TensorMeeting, TensorPeer};
pub use pipeline::{PIPELINE_SLOTS, PipelineLink, PipelinePeer, PipelineRole};
pub(crate) use tensor::{
    TensorState, admit_packed_shards, dense_cache_split, dense_facts, dense_widest_row,
    shard_window as tensor_shard_window,
};

/// The two weight buffers every stage reads from, behind the same boundary as `mod rotary`.
///
/// They are the third and fourth instances of one defect shape this tree has now paid for twice in
/// probes and once in a gate: a method somebody has to remember (`load_weights`,
/// `load_norm_weights`), a value everything downstream reads, zero when it is skipped, and no guard
/// anywhere. An empty arena reads as device memory nobody ever wrote; an unloaded norm table turns
/// every RMS stage into a division by an epsilon computed from zeros. Either way the run submits,
/// returns `Ok`, reports a wall time and names a token — the exact silence `prefill-logits` lived in
/// with its rotary coefficients before that table moved behind its own gate.
///
/// So both buffers live in here with private fields. An address leaves this module only through a
/// function that first asks whether anything was actually written where the caller is pointing, and
/// refuses by name when the answer is no. What the gate sees is honest and bounded: it checks the
/// **start** of every read against the set of byte ranges some `write` landed on, not the full width
/// of what each kernel fetches — a read whose first byte was never written refuses, and a read that
/// starts inside written bytes passes even if it runs past them, because claiming otherwise would
/// need a per-kernel model of every fetch pattern and a wrong one breaks working paths.
mod resident_weights {
    use super::{HIDDEN, MAX_LAYERS, MemoryBuffer, MemoryKind, NativeContext};
    use crate::kernels::tiers::TieredWeights;
    use crate::memory::CacheArena;
    use std::io;

    /// The refusal an unloaded norm table raises. One definition, shared by the gate and the test
    /// that pins it.
    const NORM_WEIGHTS_NEVER_LOADED: &str = "normalization weights not loaded: the layer-norm table was never written, so every RMS \
         stage would normalize by a sum computed from memory nobody wrote and the hidden states \
         would come back as zero; call NativePrefillEngine::load_norm_weights with the model's \
         layer plans before a chunk or a decode step";

    /// The refusal for an arena read whose first byte nothing ever wrote.
    const WEIGHT_BYTES_NEVER_WRITTEN: &str = "weight bytes never written at this offset of the resident weight arena: the kernel \
         dispatched there would read device memory nobody wrote and fold garbage into every \
         downstream stage; load the projection with NativePrefillEngine::load_weights before \
         building a plan that reads it";

    /// Byte offset of the final-norm slot inside the norm table. It lived as the same literal in
    /// three dispatch builders; it lives once here, next to the buffer whose layout it names.
    pub(super) const FINAL_NORM_OFFSET: u64 = ((MAX_LAYERS - 1) * 2 * HIDDEN * 4) as u64;
    /// Width of that slot: one model-wide vector.
    pub(super) const FINAL_NORM_BYTES: usize = HIDDEN * 4;

    /// Whether the layer-norm table has been written, and how many layers it covered.
    ///
    /// A closed pair with no wildcard reader, mirroring `mod rotary`'s `Coefficients`. The layer
    /// count is carried rather than dropped so the loaded state records what produced the table.
    #[derive(Debug)]
    pub(super) enum NormState {
        NeverLoaded,
        Loaded { layers: usize },
    }

    impl NormState {
        /// Pure on purpose: the table needs a device allocation and is unreachable from
        /// `cargo test`, but this gate — the part that decides between a base address and a
        /// refusal — is checkable on a host with no card, exactly like `Coefficients::require_built`.
        pub(super) fn require_loaded(&self) -> io::Result<usize> {
            match self {
                NormState::NeverLoaded => Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    NORM_WEIGHTS_NEVER_LOADED,
                )),
                NormState::Loaded { layers } => Ok(*layers),
            }
        }

        /// The same gate, told how many per-layer slots the caller is about to offset into.
        ///
        /// Pure for the same reason: this is the part that decides between an address and a
        /// refusal, and it must be checkable on a host with no card.
        pub(super) fn require_layers(&self, wanted: usize) -> io::Result<usize> {
            let loaded = self.require_loaded()?;
            if wanted > loaded {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "the norm table holds {loaded} layers and this run reaches {wanted}, so the layers past {loaded} would read device memory nobody wrote"
                    ),
                ));
            }
            Ok(loaded)
        }
    }

    /// The layer-norm table and the final-norm slot, plus the record of what wrote them. Private
    /// buffer, so `.va()` on it is not an expression the rest of this crate can write.
    #[derive(Debug)]
    pub(super) struct NormWeights {
        buffer: MemoryBuffer,
        state: NormState,
    }

    impl NormWeights {
        /// The layer-norm table's bytes: two norms a layer, as many layers as the table can name.
        pub(super) const BYTES: u64 = (MAX_LAYERS * 2 * HIDDEN * 4) as u64;

        pub(super) fn allocate(context: &NativeContext) -> io::Result<Self> {
            Ok(Self {
                buffer: MemoryBuffer::allocate(context, Self::BYTES, MemoryKind::DeviceData)?,
                state: NormState::NeverLoaded,
            })
        }

        /// Writes the whole layer table. Published as loaded only once the write has landed, so a
        /// failed write leaves the table refusing rather than half published — the same rule
        /// `RotaryTable::build` follows.
        pub(super) fn load(&mut self, raw: &[u8], layers: usize) -> io::Result<()> {
            self.buffer.write(0, raw)?;
            self.state = NormState::Loaded { layers };
            Ok(())
        }

        /// Rewrites the final-norm slot for a run. Requires a loaded table: the slot sits inside
        /// it, and writing into an unloaded table would publish addresses for a structure whose
        /// rest nobody wrote.
        pub(super) fn write_final_norm(&mut self, values: &[f32]) -> io::Result<()> {
            self.state.require_loaded()?;
            let mut raw = Vec::with_capacity(FINAL_NORM_BYTES);
            for value in values {
                raw.extend_from_slice(&value.to_le_bytes());
            }
            debug_assert_eq!(raw.len(), FINAL_NORM_BYTES);
            self.buffer.write(FINAL_NORM_OFFSET as usize, &raw)
        }

        /// The base address every norm dispatch offsets from, or the refusal. This is the only way
        /// out of this module for the buffer's address.
        ///
        /// `layers` is how many per-layer slots the caller is about to offset into, and the gate
        /// answers only if that many were written. It used to discard the recorded count, so a
        /// caller that loaded `n` layers and ran `m > n` got an address and dispatched RMS for the
        /// layers nobody wrote — two places that had to agree, bound by nothing. The head paths
        /// read the final-norm slot alone and pass zero, which says so rather than implying it.
        pub(super) fn base(&self, layers: usize) -> io::Result<u64> {
            self.state.require_layers(layers)?;
            Ok(self.buffer.va())
        }
    }

    /// The set of byte ranges some write has landed on, kept merged and sorted. Small on purpose:
    /// a model places a few dozen projections, so a linear merge is cheaper than any cleverness
    /// and easier to see correct.
    #[derive(Debug, Default)]
    pub(super) struct WrittenSpans {
        spans: Vec<(u64, u64)>,
    }

    impl WrittenSpans {
        /// Records one landed write, absorbing every span it touches or abuts. Adjacent writes
        /// become one span, so a projection written in two halves reads as covered either way.
        pub(super) fn record(&mut self, start: u64, len: u64) {
            let mut pending = (start, start + len.max(1));
            let mut merged = Vec::with_capacity(self.spans.len() + 1);
            for &(from, until) in &self.spans {
                let disjoint = until < pending.0 || from > pending.1;
                if disjoint {
                    merged.push((from, until));
                } else {
                    pending.0 = pending.0.min(from);
                    pending.1 = pending.1.max(until);
                }
            }
            merged.push(pending);
            merged.sort_unstable();
            self.spans = merged;
        }

        /// Whether `offset` falls inside something a write landed on. This is the whole strength
        /// of the arena gate and its stated limit: the start of a read is checked, its width is not.
        pub(super) fn covers_start_of(&self, offset: u64) -> bool {
            self.spans
                .iter()
                .any(|&(from, until)| from <= offset && offset < until)
        }

        /// The merged spans as sorted disjoint `(start, end)` pairs. A reader for the tests that
        /// pin this gate's behaviour; nothing outside decides coverage with it.
        #[cfg(test)]
        pub(super) fn spans(&self) -> &[(u64, u64)] {
            &self.spans
        }
    }

    /// The resident weight arena and the record of what was placed in it.
    ///
    /// **A `SplitArena` since TF-P02-068 phase C item 2**, placed by the same fused decision the
    /// mixed engine's arena is (`WeightsArena::arena_now`): the first part in the card's own
    /// memory, the rest in host memory the card reads over the bus, at one contiguous address. It
    /// was one `MemoryBuffer` in device memory, so `--vram-budget` could not move a dense weight
    /// and `bielik-11b` put 6 660 MiB on a card declared as 4 096. Every dispatch reads a weight at
    /// [`Self::region`]'s `base + offset`, which is true across the seam because the arena reserves
    /// its whole span once; no kernel changed. Placed whole on the card it is the same allocation
    /// the buffer was — one reservation, one `DeviceData` piece.
    pub(super) struct WeightArena {
        buffer: TieredWeights,
        written: WrittenSpans,
    }

    impl WeightArena {
        /// Wraps the arena the placement decision allocated. Nothing is recorded as written.
        pub(super) fn placed(buffer: TieredWeights) -> Self {
            Self {
                buffer,
                written: WrittenSpans::default(),
            }
        }

        /// **Where the engine put its weights, read off the arena's own seam** — the plan
        /// `placement()` prints, built here so the arena never leaves this module: an arena handed
        /// out is an address handed out, and [`Self::region`] is the one way out for that.
        pub(super) fn placement(
            &self,
            opened_with: u64,
            now: u64,
            weights: u64,
            // **The cache arenas, handed on whole**: both of their figures are read off their own
            // seams inside the report, as the mixed engine's are (slice D2).
            cache: &[&[CacheArena]],
            // **Under the one byte budget the cache is what the pool maps now** (the memory
            // plan's S3, the mixed engine's rule, `memory::MappedPool`): the ledger reads the
            // extents backed so far, not the range the arenas reserve.
            mapped: Option<u64>,
            // the resident ledger's bytes on the card and in host memory
            (on_the_card, in_host_memory): (u64, u64),
        ) -> super::Placement {
            match mapped {
                Some(mapped) => super::Placement::of_arenas(
                    opened_with,
                    now,
                    weights,
                    &self.buffer,
                    &[&[crate::memory::MappedPool(mapped)]],
                    on_the_card,
                    in_host_memory,
                ),
                None => super::Placement::of_arenas(
                    opened_with,
                    now,
                    weights,
                    &self.buffer,
                    cache,
                    on_the_card,
                    in_host_memory,
                ),
            }
        }

        /// Places one blob and records it. The recorded span is what later reads are checked
        /// against, so it is updated only after the write has actually succeeded.
        pub(super) fn write(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
            self.buffer.write(offset, bytes)?;
            self.written.record(offset, bytes.len() as u64);
            Ok(())
        }

        /// The address a dispatch reads weights from, or the refusal. This is the only way out of
        /// this module for the arena's address.
        ///
        /// **Tier-aware since ADR-0040**: an offset in a layer a disk tier streams is answered only
        /// while a staging slot holds that layer for the plan being built, and refused otherwise —
        /// "never written" became "never addressable" ([`TieredWeights::address`]).
        pub(super) fn region(&self, offset: u64) -> io::Result<u64> {
            if !self.written.covers_start_of(offset) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{WEIGHT_BYTES_NEVER_WRITTEN}: offset {offset}"),
                ));
            }
            self.buffer.address(offset)
        }

        /// The tiered arena, for the staging protocol and the operator's figures. It hands out no
        /// address: [`Self::region`] is still the only way out for one.
        pub(super) const fn tiers(&self) -> &TieredWeights {
            &self.buffer
        }

        /// The same, to stage into and to mark submissions on.
        pub(super) fn tiers_mut(&mut self) -> &mut TieredWeights {
            &mut self.buffer
        }
    }
}
use resident_weights::{FINAL_NORM_OFFSET, NormWeights, WeightArena};

/// Bytes one position of the eight-bit float value cache occupies: one byte an element, `e4m3`, no
/// block scale.
pub const FP8_VALUE_ROW_BYTES: usize = KV_ELEMENTS;

/// Bytes one position of the four-bit key cache occupies: half a byte an element, then one
/// half-precision scale a block of thirty-two. The row `kv_pack_int4`, `kv_append_batched_int4`,
/// `attention_decode_int4k` and `attention_flash_int4k` all agree on.
pub const INT4_KEY_ROW_BYTES: usize = KV_ELEMENTS / 2 + KV_ELEMENTS / INT4_KEY_BLOCK * 2;
/// Elements one block of that row holds under one scale.
pub const INT4_KEY_BLOCK: usize = 32;

/// Refuses a row whose largest value is not the one the device's own scan named.
///
/// **One definition, because two had already disagreed.** This guard lived in this file and again
/// in the `tenta` binary's Qwen engine, and the copies had drifted apart on two points: the
/// declared-probe escape existed only here, and the error kind was `InvalidData` here and `Other`
/// there, so a caller classifying on `kind()` saw two different failures for one condition. Both
/// engines call this now.
///
/// Cheap, and it catches three separate things the same way: a selection dispatch that never ran
/// (the buffer is armed with `u32::MAX`, which is outside the row), a row read from the wrong
/// offset, and a row of NaNs (every comparison against a NaN is false, so the running maximum stays
/// at negative infinity and the named value cannot reach it). Written as `named >= best` rather
/// than a negated `<` so that a NaN fails it instead of passing.
pub fn confirm_selection(selected: u32, row: &[f32]) -> io::Result<()> {
    let named = row.get(selected as usize).copied().ok_or_else(|| {
        SelectionUnconfirmed::error(format!(
            "the selection named token {selected} and this row holds {}, so the step that produced it is not usable",
            row.len()
        ))
    })?;
    // Sixteen running maxima folded at the end, rather than one: a single running maximum is a
    // dependency chain the length of the row, and over a 248,320-word row that chain cost `0.8 ms`
    // an eight-row step at `TF-P02-065`. Sixteen independent chains vectorise, and the fold keeps
    // the NaN rule above: a NaN loses every comparison, in a lane as in the chain.
    let mut lanes = [f32::NEG_INFINITY; 16];
    let (blocks, remainder) = row.as_chunks::<16>();
    for block in blocks {
        for (lane, value) in lanes.iter_mut().zip(block) {
            if *value > *lane {
                *lane = *value;
            }
        }
    }
    for (lane, value) in lanes.iter_mut().zip(remainder) {
        if *value > *lane {
            *lane = *value;
        }
    }
    let mut best = f32::NEG_INFINITY;
    for lane in lanes {
        if lane > best {
            best = lane;
        }
    }
    if named >= best {
        Ok(())
    } else {
        Err(SelectionUnconfirmed::error(format!(
            "the selection named token {selected} at {named} while the row read back holds {best}, so the row and the scan are not the same row"
        )))
    }
}

/// **The payload of [`confirm_selection`]'s refusal**, an `InvalidData` error a caller can tell
/// from every other one: the pass ran to its end and only its answer is unusable, so a spanned
/// model whose last stage refuses this way has not diverged across its stages (multi-GPU E1).
#[derive(Debug)]
pub(crate) struct SelectionUnconfirmed(String);

impl SelectionUnconfirmed {
    pub(crate) fn error(message: String) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, Self(message))
    }

    /// Whether `error` is [`confirm_selection`]'s refusal.
    #[must_use]
    pub(crate) fn is(error: &io::Error) -> bool {
        error.get_ref().is_some_and(|inner| inner.is::<Self>())
    }
}

impl std::fmt::Display for SelectionUnconfirmed {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for SelectionUnconfirmed {}

/// How many slices a row that reaches `positions` is cut into, `most` at most
/// ([`attention_decode_split`] of its program's heads): a power of two, because the kernel divides
/// the workgroup identifier by it with a shift.
pub(crate) fn attention_slices(positions: u32, most: u32) -> io::Result<u32> {
    if most == 0 || !most.is_power_of_two() || most > ATTENTION_DECODE_SPLIT_MOST {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "a head cut into {most} slices at most; the attention cuts a power of two, \
                 {ATTENTION_DECODE_SPLIT_MOST} at most"
            ),
        ));
    }
    let cut = |per_slice: u32| {
        let wanted = (positions / per_slice).max(1);
        1_u32 << (31 - wanted.leading_zeros())
    };
    let narrow = ATTENTION_DECODE_SPLIT.min(cut(ATTENTION_SLICE_POSITIONS));
    Ok(most.min(narrow.max(cut(ATTENTION_WIDE_SLICE_POSITIONS))))
}
/// Local memory one workgroup of it needs: an accumulator a wave, then their maxima and totals.
/// What the slices of the decode attention leave for each other: a row a slice, then their maxima
/// and totals, then one counter a head. The counter must be zero when a dispatch starts, and the
/// slice that closes a head resets it, so this is zeroed once at allocation and never again.
/// **The scratch layout, as a function of how many heads the model has.**
///
/// These were four `const` values multiplied out of `QUERY_HEADS`, which was the 11B's thirty-two
/// written into the code that drives the card. `TF-P02-047` stage four made the head count a value
/// the engine is handed and left the *layout* where it was: one formula, four readers, and the
/// caller says how many heads it has. `bielik/mod.rs` is the other caller and passes its own
/// declared count, so the two engines share the arithmetic and no longer share a model.
#[must_use]
pub const fn attention_split_rows(query_heads: usize) -> u64 {
    query_heads as u64 * attention_decode_split(query_heads) as u64
}

#[must_use]
pub const fn attention_split_accumulators(query_heads: usize) -> u64 {
    attention_split_rows(query_heads) * 512
}

#[must_use]
pub const fn attention_split_headers(query_heads: usize) -> u64 {
    attention_split_rows(query_heads) * 16
}

#[must_use]
pub const fn attention_split_scratch_bytes(query_heads: usize) -> u64 {
    attention_split_accumulators(query_heads)
        + attention_split_headers(query_heads)
        + query_heads as u64 * 4
}

/// **Rows one verify pass of the dense engine carries at most** (speculation phase 2): the buffers a
/// stepping pass writes a row of are cut for the wider of this and the seats.
pub const DENSE_VERIFY_ROWS: usize = 64;

/// **Rows of one seat one workgroup of [`Program::AttentionDecodeRows`] answers at most**
/// (TF-P02-021): what its registers hold. Bound to the kernel's own `ROWS` by `kernel-forge`.
pub const ATTENTION_DECODE_ROWS: usize = 3;
/// **The multi-row attention's local memory**: one fused segment a row, every row's partial sums
/// held at once for its one merge.
pub const ATTENTION_DECODE_ROWS_SEGMENT: u32 =
    ATTENTION_DECODE_ROWS as u32 * ATTENTION_DECODE_GROUP_SEGMENT;
const _: () = assert!(
    ATTENTION_DECODE_SPLIT == 4 && ATTENTION_DECODE_SPLIT_MOST == 8,
    "the multi-row attention folds two, four or eight slices of a head"
);
/// Where the multi-row attention's argument block carries its run table, and how many runs fit.
pub const ATTENTION_DECODE_ROWS_TABLE: usize = 96;
/// One fewer than the block holds: a run's word is written as eight bytes, and the last may not
/// spill past the block (PM review L5).
pub const ATTENTION_DECODE_ROWS_TABLE_ENTRIES: usize =
    (super::program::KERNARG_BLOCK - ATTENTION_DECODE_ROWS_TABLE) / 4 - 1;
const _: () = assert!(
    ATTENTION_DECODE_ROWS_TABLE + 4 * (ATTENTION_DECODE_ROWS_TABLE_ENTRIES - 1) + 8
        <= super::program::KERNARG_BLOCK,
    "the run table outgrows the argument block"
);

/// **A run of one seat's consecutive rows that one workgroup of the multi-row attention answers.**
///
/// `first` is the run's first row of the pass and `rows` how many follow it; every row of a run
/// stands one position after the row before it in the same region, and all of them cut their
/// attention into the same `slices`, so the run reads the seat's cache once for every row and each
/// row's reduction is the one its single step makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowRun {
    pub(crate) first: usize,
    pub(crate) rows: usize,
    pub(crate) slices: u32,
}

/// **Cuts a verify pass's rows into runs**: a row joins the run before it when it is the same
/// region's next position, cuts its attention into the same slices, and the run is shorter than
/// `limit`. Rows keep their order, so every row belongs to exactly one run and the runs cover the
/// pass. `slices_of` is the slice rule of a row's reach (`position + 1`).
pub(crate) fn row_runs(
    streams: &[BatchStream],
    limit: usize,
    slices_of: impl Fn(u32) -> io::Result<u32>,
) -> io::Result<Vec<RowRun>> {
    if limit == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a run carries at least one row",
        ));
    }
    let mut runs: Vec<RowRun> = Vec::new();
    for (index, stream) in streams.iter().enumerate() {
        let slices = slices_of(stream.position + 1)?;
        let joins = match runs.last() {
            Some(run) => {
                let last = streams[run.first + run.rows - 1];
                run.rows < limit
                    && run.slices == slices
                    && last.region == stream.region
                    && last.position.checked_add(1) == Some(stream.position)
            }
            None => false,
        };
        match runs.last_mut() {
            Some(run) if joins => run.rows += 1,
            _ => runs.push(RowRun {
                first: index,
                rows: 1,
                slices,
            }),
        }
    }
    Ok(runs)
}

/// **The elements of one head of the dense engine's model**: a hundred and twenty-eight.
pub const DENSE_HEAD_DIM: usize = 128;

/// **The query heads that read one key head of the dense engine's model**: four.
pub const DENSE_GROUP: usize = 4;

/// **The heads one dense engine attends** (ADR-0049 slice S24-7b): the model's whole — thirty-two
/// query heads over eight key heads of a hundred and twenty-eight — or one card's share of them on a
/// tensor-parallel group, `key_heads` key heads from `first_key` and the four query heads each,
/// compact. The card's query row is its query heads and its cache row its key heads, so every
/// program that addresses them is emitted for the share's count: the prompt, fused decode and
/// verify-row attentions and the append ([`Self::programs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseHeads {
    pub first_key: usize,
    pub key_heads: usize,
}

/// **The programs that attend and append one geometry of heads**, chosen together so a cache is
/// always read by the readers of the row it was written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseHeadPrograms {
    pub prompt: Program,
    pub fused: Program,
    pub rows: Program,
    pub append: Program,
}

impl DenseHeads {
    /// The model's whole: every head on the card.
    pub const WHOLE: Self = Self {
        first_key: 0,
        key_heads: KV_ELEMENTS / DENSE_HEAD_DIM,
    };

    /// One card's share of the key heads ([`tenta_tensor_parallel::partition::key_head_shares`]).
    #[must_use]
    pub fn of_share(share: &tenta_tensor_parallel::partition::AttentionShare) -> Self {
        Self {
            first_key: share.key.start,
            key_heads: share.key.len(),
        }
    }

    /// Whether this is every head of the model.
    #[must_use]
    pub const fn whole(self) -> bool {
        self.first_key == 0 && self.key_heads == Self::WHOLE.key_heads
    }

    /// The query heads attended: four a key head.
    #[must_use]
    pub const fn query_heads(self) -> usize {
        self.key_heads * DENSE_GROUP
    }

    /// **The most slices a decoding row of these heads is cut into** ([`attention_decode_split`]):
    /// the engine's cut and the plan's bound read the one figure.
    #[must_use]
    pub const fn decode_split(self) -> u32 {
        attention_decode_split(self.query_heads())
    }

    /// The first query head attended, in the model's numbering.
    #[must_use]
    pub const fn first_query(self) -> usize {
        self.first_key * DENSE_GROUP
    }

    /// Elements one token's query (and attended row) spans: the heads side by side.
    #[must_use]
    pub const fn query_width(self) -> usize {
        self.query_heads() * DENSE_HEAD_DIM
    }

    /// Elements one cache position spans: the key heads side by side.
    #[must_use]
    pub const fn kv_elements(self) -> usize {
        self.key_heads * DENSE_HEAD_DIM
    }

    /// **The programs emitted for this geometry over a half-precision cache**, or `None` for a
    /// count none is emitted for: the whole model's, or a share of one to four key heads.
    #[must_use]
    pub const fn programs(self) -> Option<DenseHeadPrograms> {
        let (prompt, fused, rows, append) = match self.key_heads {
            8 => (
                Program::AttentionFlash,
                Program::AttentionDecodeFused,
                Program::AttentionDecodeRows,
                Program::KvAppendBatched,
            ),
            1 => (
                Program::AttentionFlashH4,
                Program::AttentionDecodeFusedH4,
                Program::AttentionDecodeRowsH4,
                Program::KvAppendBatched128,
            ),
            2 => (
                Program::AttentionFlashH8,
                Program::AttentionDecodeFusedH8,
                Program::AttentionDecodeRowsH8,
                Program::KvAppendBatched256,
            ),
            3 => (
                Program::AttentionFlashH12,
                Program::AttentionDecodeFusedH12,
                Program::AttentionDecodeRowsH12,
                Program::KvAppendBatched384,
            ),
            4 => (
                Program::AttentionFlashH16,
                Program::AttentionDecodeFusedH16,
                Program::AttentionDecodeRowsH16,
                Program::KvAppendBatched512,
            ),
            _ => return None,
        };
        Some(DenseHeadPrograms {
            prompt,
            fused,
            rows,
            append,
        })
    }

    /// **The programs emitted for this geometry over the dense engine's FP8 cache** (ADR-0050
    /// amendment of 2026-11-27), or `None` for a count none is emitted for: the whole model's, or
    /// a share of one to four key heads, as [`Self::programs`].
    #[must_use]
    pub const fn fp8_programs(self) -> Option<DenseHeadPrograms> {
        let (prompt, fused, rows, append) = match self.key_heads {
            8 => (
                Program::AttentionFlashFp8KeysFp8Values,
                Program::AttentionDecodeFusedFp8,
                Program::AttentionDecodeRowsFp8,
                Program::KvAppendFp8H128,
            ),
            1 => (
                Program::AttentionFlashFp8KeysFp8ValuesH4,
                Program::AttentionDecodeFusedFp8H4,
                Program::AttentionDecodeRowsFp8H4,
                Program::KvAppendFp8H128Keys1,
            ),
            2 => (
                Program::AttentionFlashFp8KeysFp8ValuesH8,
                Program::AttentionDecodeFusedFp8H8,
                Program::AttentionDecodeRowsFp8H8,
                Program::KvAppendFp8H128Keys2,
            ),
            3 => (
                Program::AttentionFlashFp8KeysFp8ValuesH12,
                Program::AttentionDecodeFusedFp8H12,
                Program::AttentionDecodeRowsFp8H12,
                Program::KvAppendFp8H128Keys3,
            ),
            4 => (
                Program::AttentionFlashFp8KeysFp8ValuesH16,
                Program::AttentionDecodeFusedFp8H16,
                Program::AttentionDecodeRowsFp8H16,
                Program::KvAppendFp8H128Keys4,
            ),
            _ => return None,
        };
        Some(DenseHeadPrograms {
            prompt,
            fused,
            rows,
            append,
        })
    }

    /// **The programs that write and read `cache` at this geometry**: [`Self::programs`] over
    /// half precision, [`Self::fp8_programs`] over the FP8 cache; the four of one cache and one
    /// geometry, never a mix.
    ///
    /// # Errors
    ///
    /// A share of a key-head count no program is emitted for.
    pub fn programs_over(
        self,
        cache: crate::kernels::catalogue::CacheStreams,
    ) -> io::Result<DenseHeadPrograms> {
        if !cache.fp8_keys {
            return self.programs_or_refuse();
        }
        self.fp8_programs().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "a dense card attends {} key heads and the fp8-e4m3 programs are emitted for \
                     one to four of them and for the whole model",
                    self.key_heads
                ),
            )
        })
    }

    /// **The workgroups the FP8 append of `tokens` positions runs at this geometry**: a wave a
    /// position and key head, the key heads rounded up to a power of two (a share of three runs
    /// four waves a position and the fourth writes nothing).
    #[must_use]
    pub const fn fp8_append_workgroups(self, tokens: usize) -> usize {
        tokens * self.key_heads.next_power_of_two()
    }

    /// The programs of [`Self::programs`], refused by name for a count none is emitted for.
    ///
    /// # Errors
    ///
    /// A share of a key-head count no program is emitted for.
    pub fn programs_or_refuse(self) -> io::Result<DenseHeadPrograms> {
        self.programs().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "a dense card attends {} key heads and the share programs are emitted for one \
                     to four of them and for the whole model",
                    self.key_heads
                ),
            )
        })
    }
}

/// **The buffers a step's decode attention reads and writes**, as addresses.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeAttentionAddresses {
    /// Row zero of the step's answer and of its query; a row is [`DenseHeads::query_width`]
    /// elements further on.
    pub(crate) attention: u64,
    pub(crate) query: u64,
    /// The layer's key and value pools.
    pub(crate) keys: u64,
    pub(crate) values: u64,
    /// Row zero's key and value projections, [`DenseHeads::kv_elements`] a row, which the fused
    /// program rotates and appends.
    pub(crate) key_stage: u64,
    pub(crate) value_stage: u64,
    /// Row zero's scratch block; a row's is [`attention_split_scratch_bytes`] further on.
    pub(crate) scratch: u64,
    /// Row zero's record of where it stands (position, region, block table row), sixteen bytes a
    /// row.
    pub(crate) positions: u64,
    pub(crate) cosine: u64,
    pub(crate) sine: u64,
    /// The heads attended: the model's whole, or one card's share (ADR-0049 S24-7b).
    pub(crate) heads: DenseHeads,
    /// The streams the two pools hold, which choose the programs that read them. The FP8
    /// programs do not read the word at `0x34`, so [`Self::keys`] and [`Self::values`] are the
    /// layer's own pools there, as every caller passes them.
    pub(crate) cache: crate::kernels::catalogue::CacheStreams,
    /// How many workgroups a row's slices are spread over.
    pub(crate) spread: AttentionSpread,
}

/// **Which program attends a verify pass's rows.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionRoad {
    /// The fused program, a workgroup a row: what a batched step runs, and a verify pass ran until
    /// the multi-row program existed. Kept for steps and as the reference a run is priced against.
    Fused,
    /// [`Program::AttentionDecodeRows`]: a workgroup a run of a seat's rows, each bank of the
    /// seat's cache read once for the run.
    Rows,
}

/// **One step's decode attention, every dispatch of it**: `streams` are the rows that answer.
///
/// **Each row's attention is cut into the slices its own position asks for** (`slices_of` of its
/// reach), the rule a single step has always followed: the slice count is the order the partial
/// sums are merged in, so it has to be the row's alone for a row to answer the same in any batch.
///
/// A plain step (`verify` false) runs the fused program: rows of one count that stand next to each
/// other are one dispatch, each folding its slices in a scratch block of its own — the kernel
/// offsets a row's block by the stride at `0x30`.
///
/// **A verify pass appends every row before any row attends** (`NativePrefillEngine::verify_rows`):
/// one fused dispatch over every row that stops after the append (the word at `0x60`), unsliced
/// because it attends to nothing. Then [`AttentionRoad::Fused`] runs the fused passes again — they
/// append the same bytes again and attend — and [`AttentionRoad::Rows`] runs the multi-row program
/// over the runs [`row_runs`] cuts, so a seat's cache is read once a run rather than once a row.
pub(crate) fn decode_attention_plan(
    streams: &[BatchStream],
    verify: bool,
    road: AttentionRoad,
    slices_of: impl Fn(u32) -> io::Result<u32>,
    at: &DecodeAttentionAddresses,
) -> io::Result<Vec<Dispatch>> {
    if streams.is_empty() {
        return Ok(Vec::new());
    }
    let programs = at.heads.programs_over(at.cache)?;
    let scratch_bytes = attention_split_scratch_bytes(at.heads.query_heads());
    let accumulators = attention_split_accumulators(at.heads.query_heads());
    let headers = attention_split_headers(at.heads.query_heads());
    let groups = attention_decode_groups(at.heads.query_heads());
    let (query_width, kv_elements) = (at.heads.query_width(), at.heads.kv_elements());
    // **The workgroups a row's slices are spread over follow the pass**, every row of it: the
    // slices themselves are each row's own.
    let rows_at_once = streams.len() as u32;
    let spread_of = |slices: u32| match at.spread {
        AttentionSpread::ByThePass => attention_spread(rows_at_once, groups, slices, at.cache),
        AttentionSpread::Stated(count) => count.clamp(1, slices),
    };
    let fused = |first: usize, length: usize, slices: u32, barrier: bool| {
        let row = |width: usize| (first * width * 4) as u64;
        let scratch = at.scratch + first as u64 * scratch_bytes;
        let spread = spread_of(slices);
        Dispatch {
            program: programs.fused,
            // The streams the caller named, not the padded width: a padded workgroup would append
            // its key and value into a real region's cache.
            workgroups: length as u32 * groups * spread,
            barrier,
            arguments: vec![
                (0, at.attention + row(query_width)),
                (8, at.query + row(query_width)),
                (16, at.keys),
                (24, at.values),
                (32, scratch),
                (40, at.positions + (first * 16) as u64),
                // One row's scratch block apart, for the rows after the first.
                (48, scratch_bytes),
                (52, 0),
                (56, 0),
                (64, at.cosine),
                (72, at.sine),
                (80, at.key_stage + row(kv_elements)),
                (88, at.value_stage + row(kv_elements)),
                // The region stride the kernel multiplied by is gone: a region's positions are
                // wherever its block table says, so there is no stride to multiply. Stated as zero
                // rather than removed, because the field is still read.
                (100, 0),
                (104, u64::from(slices.trailing_zeros())),
                (108, u64::from(slices - 1)),
                (112, scratch + accumulators),
                (120, scratch + accumulators + headers),
                (
                    ATTENTION_DECODE_WALK_WORD,
                    u64::from((slices / spread).trailing_zeros()),
                ),
            ],
        }
    };
    let mut plan = Vec::new();
    if verify {
        let mut append = fused(0, streams.len(), 1, true);
        append.arguments.push((96, 1));
        plan.push(append);
    }
    // **A pass in which every seat has a single row keeps the fused program**: a run of one row
    // shares no read, and the fused program is the faster one-row workgroup (measured at 0.91 to
    // 1.03 of it). Either answers every row bit for bit.
    let single_rows = {
        let mut regions: Vec<u32> = streams.iter().map(|stream| stream.region).collect();
        regions.sort_unstable();
        regions.windows(2).all(|pair| pair[0] != pair[1])
    };
    match (verify, road) {
        (true, AttentionRoad::Rows) if !single_rows => {
            let runs = row_runs(streams, ATTENTION_DECODE_ROWS, slices_of)?;
            let regions: Vec<u32> = streams.iter().map(|stream| stream.region).collect();
            let mut rows = rows_attention_dispatches(&runs, &regions, at, programs.rows)?;
            if let Some(first) = rows.first_mut() {
                first.barrier = true;
            }
            plan.extend(rows);
        }
        _ => {
            let mut runs: Vec<(usize, usize, u32)> = Vec::new();
            for (stream, row) in streams.iter().enumerate() {
                let slices = slices_of(row.position + 1)?;
                match runs.last_mut() {
                    Some((_, length, last)) if *last == slices => *length += 1,
                    _ => runs.push((stream, 1, slices)),
                }
            }
            let mut first_of_pass = true;
            for (first, length, slices) in runs {
                plan.push(fused(first, length, slices, first_of_pass));
                first_of_pass = false;
            }
        }
    }
    Ok(plan)
}

/// **The dispatches of a verify pass's multi-row attention over `runs`**: one dispatch for each
/// slice count and as many whole seats' runs as an argument block's table holds, every workgroup a
/// run, a group of two heads and a slice. The runs touch rows of their own, so none waits for
/// another.
fn rows_attention_dispatches(
    runs: &[RowRun],
    regions: &[u32],
    at: &DecodeAttentionAddresses,
    program: Program,
) -> io::Result<Vec<Dispatch>> {
    let scratch_stride = attention_split_scratch_bytes(at.heads.query_heads());
    let accumulators = attention_split_accumulators(at.heads.query_heads());
    let headers = attention_split_headers(at.heads.query_heads());
    let mut slice_counts: Vec<u32> = runs.iter().map(|run| run.slices).collect();
    slice_counts.sort_unstable();
    slice_counts.dedup();
    let mut plan = Vec::new();
    for slices in slice_counts {
        if slices == 0 || !slices.is_power_of_two() || slices > at.heads.decode_split() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a run cut into {slices} slices; the attention cuts a power of two"),
            ));
        }
        let members: Vec<&RowRun> = runs.iter().filter(|run| run.slices == slices).collect();
        // Whole seats to a dispatch: a seat's runs share its cache only if they share a dispatch.
        let mut chunks: Vec<Vec<&RowRun>> = Vec::new();
        let mut index = 0;
        while index < members.len() {
            let region = regions[members[index].first];
            let mut end = index;
            while end < members.len() && regions[members[end].first] == region {
                end += 1;
            }
            let seat = &members[index..end];
            match chunks.last_mut() {
                Some(chunk) if chunk.len() + seat.len() <= ATTENTION_DECODE_ROWS_TABLE_ENTRIES => {
                    chunk.extend_from_slice(seat);
                }
                _ => {
                    for part in seat.chunks(ATTENTION_DECODE_ROWS_TABLE_ENTRIES) {
                        chunks.push(part.to_vec());
                    }
                }
            }
            index = end;
        }
        for chunk in chunks {
            let mut arguments = vec![
                (0, at.attention),
                (8, at.query),
                (16, at.keys),
                (24, at.values),
                (32, at.scratch),
                (40, at.positions),
                (48, scratch_stride),
                (56, u64::from(slices.trailing_zeros())),
                (60, u64::from(slices - 1)),
                (64, at.cosine),
                (72, at.sine),
                (80, at.scratch + accumulators),
                (88, at.scratch + accumulators + headers),
            ];
            for (index, run) in chunk.iter().enumerate() {
                if run.rows == 0 || run.rows > ATTENTION_DECODE_ROWS || run.first > 0xffff {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "a run of {} rows from row {}: a workgroup answers one to \
                             {ATTENTION_DECODE_ROWS} rows of a pass",
                            run.rows, run.first
                        ),
                    ));
                }
                arguments.push((
                    ATTENTION_DECODE_ROWS_TABLE + index * 4,
                    run.first as u64 | (run.rows as u64) << 16,
                ));
            }
            plan.push(Dispatch {
                program,
                workgroups: chunk.len() as u32
                    * attention_decode_groups(at.heads.query_heads())
                    * slices,
                barrier: false,
                arguments,
            });
        }
    }
    Ok(plan)
}

/// **Query heads one workgroup of the decode attention answers, and the same number is declared in
/// the kernel source.** The heads that share a key head are answered together so the cache they
/// share is requested once instead of once each: a wave's two halves hold the two heads and issue
/// the same addresses, which the coalescer merges. Measured on this stage, the time follows the
/// number of requests and not the number of bytes.
pub const ATTENTION_DECODE_HEADS_PER_GROUP: u32 = 2;
/// **Workgroups a model's heads are cut into for the decode attention**: a group of
/// [`ATTENTION_DECODE_HEADS_PER_GROUP`] heads each, padded to a power of two because the programs
/// take the group from the identifier's low bits by a mask (ADR-0049 S24-7b: a share of three key
/// heads, six groups, dispatches eight and its two padding groups retire at once).
#[must_use]
pub const fn attention_decode_groups(query_heads: usize) -> u32 {
    (query_heads as u32 / ATTENTION_DECODE_HEADS_PER_GROUP).next_power_of_two()
}
pub const ATTENTION_DECODE_GROUP_SEGMENT: u32 =
    ATTENTION_DECODE_WAVES as u32 * 512 * ATTENTION_DECODE_HEADS_PER_GROUP
        + ATTENTION_DECODE_WAVES as u32 * 8 * ATTENTION_DECODE_HEADS_PER_GROUP;
/// Positions the key and value cache reserves per layer. The kernels take the layer's first
/// element as an argument, so this is a run-time choice rather than an addressing limit.
/// Positions the cache reserves per sequence when a caller does not say.
///
/// It is a default and no longer a second source. `TF-P02-015` moved the extent into
/// [`tenta_cache::capacity::CacheGeometry`], which the engine builds once and every bound check,
/// stream stride and per-position table below is derived from. The way the two were made to
/// disagree was raising this constant while a caller kept its own literal — the bound check then
/// allowed positions the buffers did not have, and a prompt of thirty-two thousand wrote past the
/// end of every layer's cache into the next layer's.
pub const CACHE_POSITIONS: usize = 16_384;
/// Layers the normalization-weight arena holds.
pub const MAX_LAYERS: usize = 64;
/// Tokens the output head covers in one pass. Only the last position of a prompt needs logits, and
/// the matrix kernel's smallest token tile is 64, so the head runs over the last 64 positions.
pub const HEAD_TOKENS: usize = 128;
/// Vocabulary the logits buffer is sized for.
pub const MAX_VOCABULARY: usize = 32_768;

/// Where a decode step's one row of logits lives.
///
/// The host reads this whole row back for every token it commits, because the serving path
/// transforms the distribution and so cannot take the device's own argmax. It is the only place in
/// a decode step where the host touches a device buffer at the size of a vocabulary, and it decides
/// what the step costs outside the dispatch.
///
/// It is `HostData` — a GTT allocation — and not `DeviceData`, and the difference is not small.
/// Measured on `0000:07:00.0` with `examples/logit-readback-profile`, the identical 128,512-byte
/// copy of a Bielik row costs **1350–6750 µs out of a `DeviceData` buffer and 1.6 µs out of a
/// `HostData` one**. A `DeviceData` allocation is VRAM behind the PCIe BAR, and a host read of it
/// is an uncached walk across the bus at about 20–95 MB/s, at which speed one row costs more than a
/// fifth of the step that produced it. The record is in `evidence/TF-P02-038/`.
///
/// The prefill head keeps its own [`Self::logits`] in VRAM and is not moved here. It writes
/// `HEAD_TOKENS` rows for every row the host reads, so the same trade that pays for itself many
/// times over on decode costs about twenty milliseconds a prompt there; that is measured in the
/// same evidence, and it is why there are two buffers and not one.
pub const DECODE_LOGITS_RESIDENCE: MemoryKind = MemoryKind::HostData;
/// Query tokens one attention workgroup covers. Every token of the group reads the same key and
/// value history, so one pass over it serves all of them.
pub const ATTENTION_TOKEN_GROUP: usize = 16;
/// **Values one workgroup of the flat conversions converts** (`HalfFlat`, `SiluHalfFlat`): 256 threads of eight.
const FLAT_VALUES_A_WORKGROUP: usize = 2_048;

/// **Whether a pass's row is converted into a flat half row and read by the flat single-token product**: a lone
/// row (`real` of one) over a `Q4_K` or `Q6_K` plane of whole workgroups, the planes `row_stage` reads through the
/// tile-column form. The gated activation and the attention output's conversion then cover the one row (`SiluHalfFlat`,
/// `HalfFlat`, the tiled forms' per-element instructions) where the tiled forms covered sixteen columns on as few as
/// eight workgroups, and the flat product (`Q4GemmF16T1`, `Q6GemmF16T1`) runs the tile-column program's arithmetic
/// over the row, so every bit is the tile column's (`dense_lone_row_device_tests`). Chosen by the row count alone, as
/// `row_stage`'s single-token form is.
fn lone_row_reads_flat(projection: Plane, real: usize) -> bool {
    real == 1
        && matches!(projection.kind, Kind::Q4 | Kind::Q6)
        && projection
            .rows
            .is_multiple_of(super::qwen::RESIDENT_ROW_GROUP)
}

/// **Whether a pass's product runs the lone decode row's own `Q4_K` program** (`Q4LoneRow`, `Q4LoneRowC`; plan role 23,
/// ADR-0050 amendment of 2026-12-07): the engine's flag on, a pass of one decode row (one real token, not a verify; a
/// prompt chunk of any length is the prompt road's), a `Q4_K` plane of whole workgroups of the program's two rows.
/// Every other pass, and every `Q6_K` plane, keeps the tile's column.
fn runs_lone_product(on: bool, projection: Plane, real: usize, verify: bool) -> bool {
    on && !verify
        && real == 1
        && projection.kind == Kind::Q4
        && projection
            .rows
            .is_multiple_of(super::qwen::LONE_ROW_ROWS_PER_GROUP)
}

/// The attention output of a lone row converted into its flat half row (`HalfFlat`).
fn half_flat_stage(output: u64, input: u64, columns: usize) -> Dispatch {
    Dispatch {
        program: Program::HalfFlat,
        workgroups: columns.div_ceil(FLAT_VALUES_A_WORKGROUP) as u32,
        barrier: true,
        arguments: super::qwen::half_arguments(output, input, columns),
    }
}

/// Rotary coefficient pairs one head covers; the pattern repeats for every head.
const ROTARY_PAIRS: usize = 64;

/// **The token tile of the batched matrix products, which is the narrowest batch a decode step can
/// be.**
///
/// Read off `qwen::GEMM_Q4_TOKENS_PER_TILE` rather than written again, because it *is* that number
/// and a second copy of it would let a dispatch answer a subset of a tile without saying so. The
/// refusal in `decode_batch` used to name 128, which is two tiles and not one, and refused a valid
/// sixty-four-wide batch for no reason.
const GEMM_BATCH_TILE: usize = super::qwen::GEMM_Q4_TOKENS_PER_TILE;
const _: () = assert!(
    GEMM_BATCH_TILE == super::qwen::GEMM_Q6_TOKENS_PER_TILE,
    "the two quantisations this engine batches share a token tile; a split needs the wider of them"
);

// The programs a prefill chunk dispatches are `Program`, and so are the ones a continuation
// dispatches. There was an `enum Stage` here listing twenty-five of the forty-six this backend
// builds, and a second list in the recurrence engine listing twenty-eight of them, with seven in
// both, one program under two names and two names over four different programs. `TF-P02-055`
// step two made it one list, and this comment stands where the second one was.

/// One prefix held in host memory, and what it holds.
///
/// The bytes are the seat's key and value cache as it stood; `positions` is how many positions of
/// it are meant, because a store's buffers are sized for the widest prefix the cache can hold and a
/// parked one is usually shorter.
#[derive(Debug)]
struct ParkedPrefix {
    /// What the caller calls this prefix. Opaque here: which tokens it holds and whose they are is
    /// the serving core's record, and a backend that kept a second copy of it would be a second
    /// place for the two to disagree.
    handle: u64,
    positions: usize,
    bytes: MemoryBuffer,
}

/// **What one rotation dispatch is: which way, over what angles, at what precision.**
///
/// The three were positional arguments and the fourth caller would have got one of them wrong. They
/// are not independent in practice — a constant angle over the half-precision cache is what a graft
/// does, and a ramp over the single-precision projection output is what a prefill does — but naming
/// them together is what makes a wrong pairing a thing a reader can see.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rotation {
    turning: Turning,
    angles: Angles,
    width: Width,
}

/// The precision of the buffer a rotation turns.
///
/// **The two are not interchangeable and the difference is silent.** `Program::RotaryBatched` reads a
/// `dwordx2` per pair, which is two `f32`, and runs between the projection and the cache append.
/// `Program::RotaryHalf` reads a `dword`, which is the two `f16` the cache actually holds. Pointing
/// the single-precision one at the cache reads two pairs' bytes as one pair and writes twice the
/// span — measured, before this type existed, as `outside_moved=1949754` on a graft whose placement
/// had already been proved exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Width {
    /// The single-precision projection output.
    Single,
    /// The half-precision key cache.
    Half,
    /// The four-bit key cache, where the turn also chooses the block's scale again: a code carries
    /// no exponent of its own, so the scale the block stood under no longer describes it.
    Int4,
}

/// Whether a rotation walks the positions or applies one angle to all of them.
///
/// The kernel is the same and the difference is the shift it is given. See `rotary_stage_in`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Angles {
    /// Token `i` is rotated by `first_position + i`. What a prefill does.
    Ramp,
    /// Every token is rotated by `first_position`. What moving a span by a fixed distance does.
    Constant,
}

/// **How a cache is cut: its regions, each region's window, and the pool of blocks behind them.**
///
/// `pool` is [`KvPoolSize::Whole`] for a pool that holds every block of every region — what every
/// cache in this tree was until `TF-P02-054` stage two, and still what `with_cache` builds. A
/// declared or fitted budget is shared by all regions; a region maps blocks from it as it grows and gives them back
/// when a request on it no longer needs them, so the device holds what is in flight rather than
/// `regions × window`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheExtent {
    pub regions: usize,
    pub positions: usize,
    pub pool: KvPoolSize,
}

/// **The four pool asks, the three weight asks, the headroom the fit keeps, the share of a pool a
/// device holds, the plan that carries both and the budget baseline — all of them
/// `tenta-placement`'s now.**
///
/// `TF-P02-068` phase C, slices S1 and S3: how many blocks fit, which of them the card's own memory
/// holds and how much of a weight arena the card takes are properties of the engine and not of the
/// silicon (`PLAYBOOK-HARDWARE.md`). What stays here is what only this backend can know — the
/// granule and the page below, the reading of the card and its freshness refusal ([`CardReading`]),
/// the allocator a decision is placed through (`SplitArena`, behind the one `ArenaPlacer` below),
/// the cache geometry and the row formats — and it is handed to that crate as a [`ChargeRule`], a
/// reading, a placer and a few closures.
///
/// **The public re-export keeps the names this backend's callers read, and it widens nothing a
/// caller could do with them.** `KvPoolSize` and `WeightsOnCard` are asks, declared since slice S4
/// in `tenta-placement-host`, the half of placement a host reaches: the plugin builds them from ABI
/// words, and the binary takes them from the serving core now rather than from here.
/// `WeightsOnCard`'s one decision, `arena_now`, is a method of `tenta_placement::WeightsArena`, a
/// sealed trait this backend re-exports crate-privately below, so no caller outside this crate can
/// even name it; and it needs an `ArenaPlacer` and a reading of that placer's own kind — a
/// `CardReading`, which is crate-private here with no public road to one — so nothing outside this
/// crate can call it against this card (a crate with its own edge to `tenta-placement` could call
/// it with a reading and placer of its own, which reach no memory of this backend's; only this
/// backend has that edge, and `the_reports_are_minted_by_this_backend_alone` holds it); and its old
/// `pub fn bytes_of`, which answered a placement as a bare number, is not public outside the new
/// crate. `CardBlocks` arrives with `get` and, under the `fixture` feature no shipped build
/// enables, `for_a_test`. The crate-private line below carries the decisions' own types.
/// `the_reports_are_minted_by_this_backend_alone` pins both lines' visibility and contents, and
/// `one_place_in_this_backend_decides_a_pool_and_its_seam` counts where the decisions are called.
pub use tenta_placement::{CardBlocks, KvPoolSize, MovableBlocks, WeightsOnCard};

// The decisions' own types, to this crate alone: the baseline the engines carry from before the
// weights to the pool fit, the charge rule, the plan the pool decision answers, and the sealed
// trait the weight decision is a method of since slice S4 moved the weight ask to the host half.
pub(crate) use tenta_placement::{BudgetBaseline, ChargeRule, PoolPlan, WeightsArena};

/// **What the driver charges a device buffer in: whole granules of two mebibytes.**
///
/// Measured, not read, and **an upper bound rather than the driver's own number**: `pool-budget fit`
/// cut eight buffers of 3889.23 MiB each and the card lost exactly 6.125 MiB more than their sizes,
/// which is each of them rounded up to 3890 MiB (`evidence/TF-P02-068/raw/
/// pool-budget-2026-09-11-fit.txt`). That measurement rules out a granule of four kibibytes and
/// cannot separate two mebibytes from one: both round 3889.23 up to 3890. Charging the larger is the
/// conservative direction — it leaves the headroom longer, never shorter — and the driver's source
/// was not read. The first fit counted raw sizes and left the headroom short by the rounding of
/// every buffer, which grows with the layers. A critic worked the rounding out; a second held this
/// claim to what the numbers actually separate.
pub const DEVICE_ALLOCATION_GRANULE_BYTES: u64 = 2 * 1024 * 1024;

/// **Device memory a fit leaves free on this card, by the driver's own count**: room for what the
/// driver and a later allocation need, so fitting the pool or the weights does not leave the card
/// at its last byte.
///
/// It was `tenta-placement`'s `FIT_HEADROOM_BYTES` until TF-P02-068 phase C, slice S5: a figure of
/// this card's driver compiled into the neutral arithmetic. It is this backend's now, reported with
/// the granule and the page on the plugin ABI (ABI 14's `PlacementCapabilitiesRepr::
/// driver_headroom`, now `PlacementCapabilitiesRepr`'s, ADR-0039) and handed to the arithmetic inside [`CHARGE`].
pub const DRIVER_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// **What this card charges an allocation in, aligns a seam on and keeps free**, as one value
/// handed to the arithmetic that needs them — and the one value the plugin ABI reports them from.
///
/// The three figures are this backend's measurements and the arithmetic is not: a `const` here
/// rather than a literal in `tenta-placement` is what `PLAYBOOK-HARDWARE.md` means by a backend
/// supplying a capability. Since slice S5 they are backend-**reported** (ADR-0039):
/// `plugin::placement` answers `get_placement_capabilities` from this constant and the engines' fits
/// read it, so a host checking a budget before any load and the fit that runs inside the load read
/// one number. A zero is a type error here and a refused report at the ABI.
pub(crate) const CHARGE: ChargeRule = match (
    std::num::NonZeroU64::new(DEVICE_ALLOCATION_GRANULE_BYTES),
    std::num::NonZeroU64::new(crate::memory::PAGE_BYTES),
    std::num::NonZeroU64::new(DRIVER_HEADROOM_BYTES),
) {
    (Some(granule), Some(page), Some(headroom)) => ChargeRule::new(granule, page, headroom),
    _ => panic!("this card's granule, page and headroom are not zero"),
};

/// **One prefill chunk, as the positions the smallest useful cache is counted in** — and, because
/// the mixed engine declares no prefill minimum of its own, the padding admission charges it too.
pub(crate) const CHUNK_POSITIONS: std::num::NonZeroUsize =
    match std::num::NonZeroUsize::new(CHUNK_TOKENS) {
        Some(positions) => positions,
        None => panic!("a prefill chunk holds positions"),
    };

/// **How many positions one block of this backend's pool holds**, as the value the pool decision
/// reads a declared pool and a prefill chunk in. Not zero, for the reason [`CHARGE`]'s figures are
/// not.
const BLOCK_POSITIONS: std::num::NonZeroUsize =
    match std::num::NonZeroUsize::new(KV_BLOCK_POSITIONS) {
        Some(positions) => positions,
        None => panic!("a block of this pool holds positions"),
    };

/// **One layer's key buffer and value buffer, in bytes, for a pool of `pool_blocks`** of the dense
/// engine's rows of `streams` (`CacheStreams::dense_rows`): half precision, or a narrow row's own
/// bytes. The one place both the fit and the allocation read the sizes from
/// ([`layer_kv_bytes_rows`], which the mixed engine calls with its own rows).
///
/// **`slack_rows` is the caller's, because the two engines read different distances past the end.**
/// It was this function's own constant `8`, which is the dense engine's; the mixed engine allocates
/// with sixteen, so its fit charged less than its allocation would take — `427_802_624` bytes a
/// buffer against the `427_819_008` it then cut, and up to a whole `charged()` rounding step of
/// `2 MiB` a buffer once the difference crosses one. Bounded by the headroom and so never fatal,
/// but a fit that does not charge what the allocation takes is not a fit.
pub(crate) fn layer_kv_bytes(
    geometry: CacheGeometry,
    pool_blocks: usize,
    streams: crate::kernels::catalogue::CacheStreams,
    slack_rows: usize,
) -> io::Result<(u64, u64)> {
    let (key_row, value_row) = streams.dense_rows();
    layer_kv_bytes_rows(geometry, pool_blocks, key_row, value_row, slack_rows)
}

/// **Each row's share of a half-precision cache of `cache` bytes**, for whichever road produced
/// its bytes: a half-precision row is the cache's own bytes, and every narrow row is its bytes
/// for the positions the cache holds.
///
/// Written once because the fit's road ([`layer_kv_bytes_rows`]) and the allocation's
/// ([`layer_kv_bytes_of`]) must not disagree about what a narrow row costs: a fit that charges a
/// different row than the allocation cuts is not a fit.
fn row_halves(
    cache: u64,
    geometry: CacheGeometry,
    (key_row, value_row): (
        crate::kernels::catalogue::CacheRow,
        crate::kernels::catalogue::CacheRow,
    ),
) -> (u64, u64) {
    // **The geometry's row, not this engine's constant**: the row is a property of the cache.
    let row = geometry.row_elements();
    let positions_held = cache / 2 / row as u64;
    let bytes = |format: crate::kernels::catalogue::CacheRow| match format {
        crate::kernels::catalogue::CacheRow::Half => cache,
        narrow => positions_held * narrow.bytes(row) as u64,
    };
    (bytes(key_row), bytes(value_row))
}

/// **[`layer_kv_bytes`] for a pair of rows named as rows** — the hybrid engine's road, which also
/// holds the FP8 cache prototype's scaled rows (TF-P02-095 S14). A half-precision row is the
/// cache's own bytes, and every narrow row is its bytes for the positions the cache holds.
pub(crate) fn layer_kv_bytes_rows(
    geometry: CacheGeometry,
    pool_blocks: usize,
    key_row: crate::kernels::catalogue::CacheRow,
    value_row: crate::kernels::catalogue::CacheRow,
    slack_rows: usize,
) -> io::Result<(u64, u64)> {
    let cache = kv_cache_bytes(geometry, pool_blocks, slack_rows)?;
    Ok(row_halves(cache, geometry, (key_row, value_row)))
}

/// **The sequences the weight fit's cache floor counts: one** (ADR-0067, the host's rule for an on-demand backend). This backend declares group 38 (`SeatLifecycle`), so a workspace's
/// `seats` is the upper bound of an id range (up to 1,024), never a reservation: counting it here charged every id a chunk of cache, which on a small card (a 27B or
/// Bielik-class model on 16 GB beside its weights) left the weights no room and tiered or refused them. The floor is what ONE sequence needs; the pool takes the rest and the host
/// derives how many requests it holds from what the pool really has.
pub(crate) const FLOOR_SEATS: usize = 1;

/// [`smallest_useful_cache`] for a pair of rows named as rows (TF-P02-095 S14).
pub(crate) fn smallest_useful_cache_rows(
    geometry: CacheGeometry,
    seats: usize,
    layers: usize,
    key_row: crate::kernels::catalogue::CacheRow,
    value_row: crate::kernels::catalogue::CacheRow,
    slack_rows: usize,
) -> io::Result<u64> {
    tenta_placement::smallest_useful_cache(
        seats,
        layers,
        CHUNK_POSITIONS,
        CHUNK_TOKENS,
        geometry_block(geometry),
        CHARGE,
        |blocks| layer_kv_bytes_rows(geometry, blocks, key_row, value_row, slack_rows),
    )
}

/// **The blocks a floor counts are the geometry's own**: a sliced group's card holds a block of `16 · s` positions at
/// `1/s` of a row (ADR-0049 amendment of 2026-12-12), and counting its window in blocks of sixteen priced each at its own
/// block's bytes charged it `s` times its floor (a tight `--vram` that fit was refused); every other geometry's block is
/// sixteen.
fn geometry_block(geometry: CacheGeometry) -> std::num::NonZeroUsize {
    std::num::NonZeroUsize::new(geometry.block_positions()).unwrap_or(BLOCK_POSITIONS)
}

/// **The two reports a placement is printed as — `tenta-placement`'s now, and re-exported to this
/// crate alone.**
///
/// `TF-P02-068` phase C, slice S2: [`Placement`] (where an engine put what it needed, and what the
/// card's counter says about it) and [`KvPool`] (the pool behind a cache) are figures read off the
/// allocations, and nothing about them is this card's. What stays here is what only this backend
/// can supply: the arenas a placement is read off (`SplitArena` answers
/// [`tenta_placement::Seamed`]), the retention report the ledger is handed beside the plan, and the
/// two ABI projections in `plugin::resident`.
///
/// **`pub(crate)`, and that is the guard.** Both constructors were `pub(crate)` here, so nothing
/// outside this crate could make a report. In `tenta-placement` they have to be `pub`, and what
/// keeps the binary from writing `KvPool::reported(…)` is that it cannot *name* the type: it has no
/// `[dependencies]` edge to that crate, and this re-export does not give it one.
/// `the_reports_are_minted_by_this_backend_alone` holds both halves.
pub(crate) use tenta_placement::{KvPool, Placement};

/// **A reading of the card that knows when it stopped being true.**
///
/// Every placement decision in both engines divides a number read off the card, and every one of
/// them is only correct if the reading was taken at the point the decision is made. Two orderings
/// carry the whole of `TF-P02-068`:
///
///   * the weight fit reads the card **after** the working buffers are on it, or it divides an
///     estimate of the working set — and an estimate that is wrong either wastes the card or makes
///     the cache fit refuse;
///   * the pool fit reads the card **after** the weights are placed, or it fits itself into a card
///     the weights are about to spend. Measured, on a card declared to hold 4 GiB: 6.8 GiB of
///     allocations.
///
/// What held those in place was a lexical census over this file — `source.find` for five needles.
/// A critic walked past it twice with an ordinary refactor, hoisting the reading one statement and
/// storing it in a local, full suite green both times. A census is upstream of the value it guards:
/// it can say where a *call* is written, never where a *number* came from.
///
/// So the number carries its own provenance. [`crate::submit::ResidentLedger`] counts every
/// allocation and release this process makes; a reading records that count, and
/// [`Self::available`] refuses if it has moved since. A hoisted reading is then not a silent
/// change of meaning, it is an engine that will not start — on any card, in any run, without a
/// test having to name the line it was hoisted past.
pub(crate) struct CardReading<'a> {
    ledger: &'a crate::submit::ResidentLedger,
    memory: crate::submit::DeviceMemory,
    at: u64,
}

/// **Gives the card back what this process released, and waits until the card shows it**, before a
/// placement reading (ADR-0032): the card's retention owner is drained (`retire_parked`; a card whose
/// queues are not quiescent keeps its parked units, and the reading counts them), and then, where
/// units were retired since the last reading of this card, the card is read every 20 ms until what
/// it has free is back within KFD's count. KFD's count (`AVAILABLE_MEMORY`) falls at a FREE; the
/// card's own `mem_info_vram_used` falls when the driver lets the memory go, about two seconds later.
/// A load that followed another's release read the card with the earlier holdings still on it and
/// placed up to 6.4 GB of its weights in host memory (2026-11-15,
/// `evidence/TF-P02-104/amd-second-load-reads-freed-memory-late-20261115.md`).
///
/// The allowance is the gap between the two counts at the last reading that settled (at first the
/// card's open, [`crate::submit::NativeContext::opened_gap`]) and 256 MiB, so the driver's own
/// holdings growing with what this process maps cost one wait at most. After five seconds the
/// reading goes ahead with what the card shows and says so on stderr (`card_reading=unsettled`),
/// never a silent smaller fit. A card nothing was released on since is read at once. For the
/// readings a load decides by: [`CardReading::of`] and the placement words; never a serving step.
pub(crate) fn settle_card(context: &crate::submit::NativeContext) {
    use std::sync::Mutex;
    // per card: the retired units seen at the last reading, and the gap it settled at
    static SETTLED: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());
    let _ = context.retention().retire_parked();
    let read = || {
        context
            .device_memory()
            .ok()
            .map(|memory| (memory.kfd_available, memory.card_free.unwrap_or(u64::MAX)))
    };
    let retired = context.retention().report().retired_units();
    let gap = {
        let mut settled = SETTLED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let index = match settled.iter().position(|entry| entry.0 == context.gpu_id()) {
            Some(index) => index,
            None => {
                settled.push((context.gpu_id(), 0, context.opened_gap()));
                settled.len() - 1
            }
        };
        if settled[index].1 == retired {
            return;
        }
        settled[index].1 = retired;
        settled[index].2
    };
    let slack = gap.saturating_add(256 << 20);
    let started = Instant::now();
    let settled_at = loop {
        let Some((kfd, card)) = read() else {
            return;
        };
        if card.saturating_add(slack) >= kfd {
            break kfd.saturating_sub(card);
        }
        if started.elapsed() >= Duration::from_secs(5) {
            eprintln!(
                "tenta-backend-amd card_reading=unsettled gpu_id={} card_free={card} \
                 kfd_available={kfd} other_clients={gap} waited_ms={}",
                context.gpu_id(),
                started.elapsed().as_millis()
            );
            break kfd.saturating_sub(card);
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let mut settled = SETTLED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = settled.iter_mut().find(|entry| entry.0 == context.gpu_id()) {
        entry.2 = settled_at;
    }
}

impl<'a> CardReading<'a> {
    /// **Reads the card now.** The only constructor outside tests, so a reading cannot be assembled
    /// from a number that was read somewhere else.
    pub(crate) fn of(context: &'a crate::submit::NativeContext) -> io::Result<Self> {
        // what this process released reaches the card first ([`settle_card`])
        settle_card(context);
        let ledger = context.resident();
        // The count is taken **after** the reading: an allocation that lands between the two makes
        // this reading look older than it is, which refuses. Taken before, the same allocation
        // would make it look current, which is the answer that must never be wrong.
        let memory = context.device_memory()?;
        Ok(Self {
            ledger,
            memory,
            at: ledger.changes(),
        })
    }

    /// What the two counters said, for a report. Not a decision: no freshness is claimed.
    pub(crate) const fn memory(&self) -> crate::submit::DeviceMemory {
        self.memory
    }

    /// **What the card had free, if nothing has been allocated or released since it was read.**
    ///
    /// The refusal is the point. It says which decision was about to be made against a stale
    /// number, so the message names the count rather than only complaining.
    pub(crate) fn available(&self) -> io::Result<u64> {
        let now = self.ledger.changes();
        if now == self.at {
            return Ok(self.memory.available());
        }
        Err(io::Error::other(format!(
            "a placement decision was given a reading of the card taken {} allocations ago: the \
             card is read where the decision is made, or the decision divides a number that was \
             true before the weights, the working set or the cache landed on it",
            now.wrapping_sub(self.at)
        )))
    }

    /// A reading a test names, from a ledger a test owns.
    #[cfg(test)]
    pub(crate) fn taken_from(ledger: &'a crate::submit::ResidentLedger, available: u64) -> Self {
        Self {
            ledger,
            memory: crate::submit::DeviceMemory {
                kfd_available: available,
                card_free: None,
            },
            at: ledger.changes(),
        }
    }
}

/// **The reading `tenta-placement`'s decisions divide**, and the only thing they can get from it:
/// the figure [`CardReading::available`] answers, freshness refusal and all.
///
/// `TF-P02-068` phase C, slice S3. The decisions moved to that crate and the refusal did not — only
/// this backend keeps the ledger it compares against — so the neutral trait has one method and this
/// is its one implementation, forwarding to the inherent one. `a_decision_is_placed_by_this_backends_own_allocator`
/// pins that there is no other implementation in this backend and that this body is the forward.
impl tenta_placement::DeviceReading for CardReading<'_> {
    fn available(&self) -> io::Result<u64> {
        CardReading::available(self)
    }
}

/// **This card's allocator, as the one road a placement decision reaches memory by.**
///
/// `tenta-placement` decides how much of a weight arena or of a cache half the card's own memory
/// holds, and hands the decision — never a number — to an `ArenaPlacer` in the same call. This is
/// that placer: a context of this card, allocating a `SplitArena` over the two figures the decision
/// is consumed for. A crate-private newtype rather than `&NativeContext` itself, because its
/// reading is [`CardReading`], which is crate-private, and a public type's trait implementation
/// cannot name it (`E0446`); making the reading public to get round that would widen it. The fusion `chunk.rs` held — decide and allocate in one call, with no number
/// between them for the next statement to bend — is now the neutral crate's call and this body.
///
/// `reads` answers whether a reading was taken through this context's own ledger, which is what a
/// reading's freshness is measured against: a weight fit divided against one context's reading and
/// allocated through another would spend memory whose ledger the reading never watched. Every
/// engine here reads and allocates through one runner's context, so it never refuses a served
/// path; it is the half of "a decision is placed by the placer it was made for" a type cannot say.
///
/// `a_decision_is_placed_by_this_backends_own_allocator` pins that this is the one implementation
/// and that its body is these two lines.
pub(crate) struct CardArenas<'a>(pub(crate) &'a crate::submit::NativeContext);

impl<'a> tenta_placement::ArenaPlacer for CardArenas<'a> {
    type Arena = crate::memory::SplitArena;
    type Reading = CardReading<'a>;

    fn reads(&self, reading: &CardReading<'a>) -> bool {
        std::ptr::eq(reading.ledger, self.0.resident())
    }

    fn place(
        self,
        decision: tenta_placement::PlacementDecision,
    ) -> io::Result<crate::memory::SplitArena> {
        let (bytes, on_the_card, movable) = decision.into_parts().ok_or_else(|| {
            io::Error::other("a streamed run handed to the cache placer, which places two tiers")
        })?;
        // **No part of an arena moves** (the owner's decision of 2026-11-16: the drafter never
        // gives its room back): this card places a decision of two pieces alone
        if movable != 0 {
            return Err(io::Error::other(
                "a decision with a movable part handed to this card, which moves none",
            ));
        }
        crate::memory::SplitArena::allocate(self.0, bytes, on_the_card)
    }
}

/// **The pool a table is cut for, and the seam through it** — `tenta_placement::pool_blocks_of`,
/// with this card's charge rule and block size.
///
/// The decision moved (`TF-P02-068` phase C, slice S3) and the four arms, the fit, the split and
/// their witnesses moved with it; what this adds is [`CHARGE`] and [`BLOCK_POSITIONS`] and nothing
/// else, so both engines' call sites — and the censuses in `schedule.rs` that read them — are
/// unchanged. `available_now` is a [`CardReading`], which refuses when the card has moved since
/// it was read; the neutral function asks it where it decides, for the fit and again for the split.
// **Eight parameters, and they stay flat**, for the reason `Placement::reported`'s do: a struct of
// them is a struct literal, and a caller that can assemble the inputs to a placement decision can
// assemble the decision. The ninth, `offset`, is the reach of the programs that read the pool.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pool_blocks_of(
    pool: KvPoolSize,
    whole_blocks: usize,
    baseline: BudgetBaseline,
    available_now: Option<&CardReading<'_>>,
    layers: usize,
    in_host_memory: u64,
    per_block: &[u64],
    offset: BlockOffset,
    bytes_for: impl Fn(usize) -> io::Result<(u64, u64)>,
) -> io::Result<PoolPlan> {
    // **A pool is cut to the block table's ceiling, not refused at the seal.** `BlockTable::pooled`
    // refuses a table past `MOST_ADDRESSABLE_BLOCKS` (an entry the kernels turn into a 32-bit byte
    // offset), and a fit over a context-times-seats whole (Qwen3.5 0.8B at its 128-slot ceiling is
    // 139,714 blocks) reached it and answered `INVALID` at `seal_model`. Every decision of this backend
    // goes through here, so the bound is applied once: the largest pool the table can address, 2^17
    // blocks, two million positions.
    // **And to the reach of the programs that read it** (2026-12-06): a program that forms a block's bytes in 32 bits
    // reaches `2^32` bytes of an arena, so a row of 2,048 halves (64 KiB a block) wraps at 65,536 blocks, below the
    // table's ceiling; Gemma 4's 12B read another seat's keys there
    let reach = offset.addressable_blocks(per_block);
    if whole_blocks > reach && reach < BlockTable::MOST_ADDRESSABLE_BLOCKS {
        eprintln!(
            "tenta-backend-amd pool_cut_to_program_reach whole_blocks={whole_blocks} reach_blocks={reach} offset={offset:?}"
        );
    }
    let whole_blocks = whole_blocks.min(reach);
    tenta_placement::pool_blocks_of(
        pool,
        whole_blocks,
        baseline,
        available_now,
        layers,
        in_host_memory,
        per_block,
        CHARGE,
        BLOCK_POSITIONS,
        bytes_for,
    )
}

/// **The baseline a diagnostic budget is measured from, read off this card before the weights
/// land** — `tenta_placement::BudgetBaseline::before_weights` over a [`CardReading`] of `context`.
///
/// It read `context.device_memory()?.available()` directly while the type lived here. The neutral
/// constructor takes a reading, and a reading of this card taken and asked at once is the same two
/// counters by the same ioctl and the same sysfs file, with the ledger's count read beside them.
pub(crate) fn budget_baseline(
    context: &crate::submit::NativeContext,
    pool: KvPoolSize,
) -> io::Result<BudgetBaseline> {
    BudgetBaseline::before_weights(pool, || CardReading::of(context))
}

/// **The smallest key and value cache worth starting with**, in bytes over every attention layer —
/// `tenta_placement::smallest_useful_cache` over one prefill chunk of window and one of padding a
/// seat, this card's charge rule, and the rows this backend cuts at the caller's slack.
///
/// **The padding is one chunk**, which is what admission charges the mixed engine: it declares no
/// prefill minimum, so it is charged the configured chunk (`tenta_placement_host::admission_padding`).
/// One chunk a seat with no padding was what this reserved until slice S5, and the served-window
/// rule refuses that pool: a weight fit that left exactly it chose a refusal over a slower model.
/// **The dense engine calls this too since TF-P02-068 phase C item 2** and declares a smaller
/// minimum (`HEAD_TOKENS`), so for it this leaves half a chunk a seat more than its window needs —
/// the conservative direction, and the padding the host's floor counts before the load ("a whole
/// chunk … so the floor holds for both", ADR-0039), which keeps the fit and the floor one number.
///
/// **The caller's slack, not this file's.** It read `CACHE_SLACK_ROWS` — *this* module's eight —
/// from a function whose only caller is the mixed engine, whose slack is sixteen and whose fit and
/// allocation both pass that. `the_smallest_cache_is_charged_what_the_driver_takes` holds it to the
/// value it is given.
pub(crate) fn smallest_useful_cache(
    geometry: CacheGeometry,
    seats: usize,
    layers: usize,
    streams: crate::kernels::catalogue::CacheStreams,
    slack_rows: usize,
) -> io::Result<u64> {
    tenta_placement::smallest_useful_cache(
        seats,
        layers,
        CHUNK_POSITIONS,
        CHUNK_TOKENS,
        geometry_block(geometry),
        CHARGE,
        |blocks| layer_kv_bytes(geometry, blocks, streams, slack_rows),
    )
}

/// **One layer's half of the cache, with the card's share of it decided and allocated in one
/// call** — `tenta_placement::cache_arena`, placed through this card's allocator, with the table's
/// own block count and `row`'s own bytes for a run of blocks.
///
/// The share is a [`CardBlocks`] off the pool's plan, and the decision of what it comes to in bytes
/// — the slack rows with the last block, the whole half when every block is on the card — is the
/// neutral crate's, private there, and reaches memory only through the placer. **The table, not a
/// number**: this takes `&BlockTable` and reads `pool_blocks()` off it here, because the neutral
/// crate takes no edge to `tenta-cache`; a count passed in beside a table is the defect that cut a
/// whole product's cache next to a small pool, so the one line that reads it is pinned by
/// `one_place_in_this_backend_decides_a_pool_and_its_seam`.
/// `a_pool_the_card_holds_whole_leaves_nothing_across_the_bus` in `schedule.rs` holds the
/// arithmetic.
pub(crate) fn cache_arena(
    context: &crate::submit::NativeContext,
    row: crate::kernels::catalogue::CacheRow,
    geometry: CacheGeometry,
    map: &BlockTable,
    blocks_on_the_card: CardBlocks,
    whole: u64,
) -> io::Result<crate::memory::SplitArena> {
    tenta_placement::cache_arena(
        CardArenas(context),
        map.pool_blocks(),
        (blocks_on_the_card, MovableBlocks::NONE),
        whole,
        |blocks| {
            Ok(row.bytes(
                geometry
                    .block_run_elements(blocks)
                    .map_err(io::Error::other)?,
            ) as u64)
        },
    )
}

/// **The bytes one layer's half-precision key buffer — or value buffer — needs for a pool of
/// `pool_blocks`**: the geometry's own count of the pool's elements with `slack_rows` rows of
/// slack, at two bytes each.
///
/// The kernels address a block as `table[entry] << (LOGKVBLOCK + 10)`, so a buffer only has to
/// reach the highest physical block the pool can hand out. For the whole pool this is exactly
/// what `geometry.elements_with_slack(8) * 2` cut before, which a test pins.
fn kv_cache_bytes(
    geometry: CacheGeometry,
    pool_blocks: usize,
    slack_rows: usize,
) -> io::Result<u64> {
    let elements = geometry
        .pool_elements_with_slack(pool_blocks, slack_rows)
        .map_err(io::Error::other)?;
    u64::try_from(elements)
        .ok()
        .and_then(|half| half.checked_mul(2))
        .ok_or_else(|| io::Error::other("a pool this wide does not fit in sixty-four bits"))
}

/// **One layer's key and value buffers for the pool a table actually holds.**
///
/// The allocation's road to [`layer_kv_bytes`], as against the fit's. The fit searches candidate
/// block counts and must take a number; the allocation has the table in hand and must not take one,
/// because a number beside a table is the two-counts defect that cut `64.00 GiB` next to a
/// thirteen-thousand-block pool. Both engines' allocations come through here or through
/// `BlockTable::cache_elements_with_slack`, which is the same count by the same route:
/// [`BlockTable::pool_blocks`] is `free + Σ filled`, counted rather than stored.
pub(crate) fn layer_kv_bytes_of(
    map: &BlockTable,
    streams: crate::kernels::catalogue::CacheStreams,
    slack_rows: usize,
) -> io::Result<(u64, u64)> {
    let cache = u64::try_from(
        map.cache_elements_with_slack(slack_rows)
            .map_err(io::Error::other)?,
    )
    .ok()
    .and_then(|half| half.checked_mul(2))
    .ok_or_else(|| io::Error::other("a pool this wide does not fit in sixty-four bits"))?;
    Ok(row_halves(cache, map.geometry(), streams.dense_rows()))
}

/// Which direction a rotation turns.
///
/// A key carries the rotation of the position it was computed at. Moving it to another position is
/// undoing the first and applying the second, which is two passes of one kernel over two tables
/// rather than one pass of a kernel that takes two bases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Turning {
    /// Apply the rotation of these positions.
    Forward,
    /// Undo it.
    Undo,
}

/// Which way [`NativePrefillEngine::capture_prefix`] and its twin move a prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefixDirection {
    /// Device to host: the card writes the prefix out.
    Out,
    /// Host to device: the prefix goes back in.
    In,
}

/// **Threads one `Program::CopyFlat` workgroup runs, paired with the number baked into its program.**
///
/// `kernel-forge`'s geometry table holds this pair. The count is a multiplication inside the
/// kernel — `s_mul_i32 s10, s9, 1024` is `THREADS * UNROLL` — so a host that dispatched a different
/// width would leave a hole in the copy or write a range twice, and neither is visible in the bytes
/// that come out the other end.
pub const COPY_THREADS: usize = 256;

/// Quads one thread of a copy moves, paired the same way. See [`COPY_THREADS`].
pub const COPY_QUADS_PER_THREAD: usize = 2;

/// Bytes one quad is: a `dwordx4`, the widest load and store this ISA has.
pub const COPY_QUAD_BYTES: usize = 16;

/// **Quads one copy workgroup covers, which is the number the program multiplies by.**
///
/// The product of the two above, written once so the geometry table has a single constant to bind
/// `s_mul_i32 s10, s9, 512` to. A host that dispatched a different number of workgroups for the
/// same range would leave a hole in a prefix or write part of it twice — and neither shows in the
/// bytes that come out: the copy would still be fast and the continuation it fed would still look
/// like a continuation.
/// It is a **literal** and not the product spelled out, because `kernel-forge --check` compares it
/// with the operand it reads out of the assembly and cannot evaluate an expression. The product is
/// still checked — by the assertion below, at compile time — so the two ways of saying it cannot
/// drift apart.
pub const COPY_QUADS_PER_WORKGROUP: usize = 512;

const _: () = assert!(
    COPY_QUADS_PER_WORKGROUP == COPY_THREADS * COPY_QUADS_PER_THREAD,
    "the copy's workgroup reach is its thread count times its quads per thread"
);

/// What the host will do to a step's logits between the output head and the committed token.
///
/// The device scans the row it produced and names its largest element, which is one dispatch over
/// the vocabulary instead of a walk of it across the bus. That answer is the committed token only
/// when nothing on the host can move *which* element is largest. Temperature, top-p, min-p, a
/// repetition penalty and a grammar constraint each can, and a constraint that suppresses the
/// winner has to be able to reach the runner-up — which is unreachable from an index.
///
/// So this is not a preference and not a tuning knob: it is the caller stating which of the two
/// answers it is entitled to. The enum is closed and every reader of it below matches all of its
/// variants with no wildcard arm, so a third kind of pipeline does not compile until someone has
/// decided whether the device's own scan still answers for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostOutputTransforms {
    /// Nothing runs between the head and the commit. The largest logit of the row *is* the token.
    Identity,
    /// At least one ordered output transform runs, so the row itself is the answer and the
    /// device's scan answers a question nobody asked.
    Transforming,
}

/// Permission to take the token the device's own scan named instead of the row it scanned.
///
/// Its single field is private and its single constructor refuses
/// [`HostOutputTransforms::Transforming`], so there is no expression outside this module that
/// produces one for a pipeline that transforms. A caller that grows a transform stops being able
/// to build this value; it does not merely stop being *allowed* to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceArgmaxAdmission {
    transforms: HostOutputTransforms,
}

impl DeviceArgmaxAdmission {
    /// Issues the admission, or refuses with `None` for a pipeline that transforms.
    ///
    /// `None` rather than a fallback to the row: a caller that asked for the fast path and cannot
    /// have it has to say what it does instead, and the only thing it can do is read the row.
    #[must_use]
    pub const fn for_pipeline(transforms: HostOutputTransforms) -> Option<Self> {
        match transforms {
            HostOutputTransforms::Identity => Some(Self { transforms }),
            HostOutputTransforms::Transforming => None,
        }
    }

    /// The pipeline this admission was issued for, read by the head before it takes the shortcut.
    #[must_use]
    pub const fn transforms(self) -> HostOutputTransforms {
        self.transforms
    }
}

/// Stages a timing probe may leave out. Any omission makes the result numerically wrong; it
/// exists only to attribute cost, never to produce a reported figure.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct StageOmission {
    pub attention: bool,
    pub conversion: bool,
    pub matrix: bool,
    pub normalization: bool,
    pub elementwise: bool,
}

/// **The addressable layout of a resident model, to the engine that runs it.**
///
/// Named `ResidentLayout` and not `ResidentModel`: `tenta-model-runtime` already has a
/// `ResidentModel`, which is a residency **accounting** record — a key, a device, a tenant and a
/// byte count. The duplicate gate caught the collision the same hour it was written, which is what
/// that gate is for. These two are not the same idea and must not share a name.
///
/// The layer plans, the output head, the output norm, and where the embedding table sits. Moved out
/// of `runtime/tools/tenta`'s `Session` by `TF-P02-055` step six: it was passed as five arguments
/// into every decode entry point, which is what kept the dense session from being the same thin
/// delegator the mixed one already was.
pub struct ResidentLayout {
    pub layers: Vec<LayerPlan>,
    pub head: Plane,
    pub output_norm: Vec<f32>,
    pub embedding_offset: u64,
    pub embedding_row_bytes: usize,
    pub vocabulary: usize,
}

/// **The program a dense engine runs over its pool**: its own buffers, weights and resident description, apart from
/// the seats, the pool, its table and every road below the card, which are the engine's (the owner's order of
/// 2026-12-02: Gemma 4 is a dense model like the others, a program of this engine).
pub(crate) enum ProgramPart {
    /// The Bielik layer plan (`LayerPlan`, `run_with`, the decode and verify steps).
    Bielik(Box<BielikPart>),
    /// Gemma 4's text program (profile kind 16, [`gemma4_program`]): one card, its own step over the engine's seats.
    Gemma4(Box<gemma4_program::Gemma4Part>),
}

/// **The refusal of a Bielik-plan road on a Gemma 4 program**: a road of the dense engine its program has not been
/// written for yet is refused by name, never run over buffers the program does not hold.
pub(crate) const GEMMA4_ROAD_NOT_WRITTEN: &str = "this road of the dense engine runs the Bielik layer plan and is not written for a Gemma 4 program yet";

impl ProgramPart {
    /// The Bielik layer plan's part.
    pub(crate) fn bielik(&self) -> io::Result<&BielikPart> {
        match self {
            Self::Bielik(program) => Ok(program),
            Self::Gemma4(_) => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                GEMMA4_ROAD_NOT_WRITTEN,
            )),
        }
    }

    /// The Bielik layer plan's part, to write.
    pub(crate) fn bielik_mut(&mut self) -> io::Result<&mut BielikPart> {
        match self {
            Self::Bielik(program) => Ok(program),
            Self::Gemma4(_) => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                GEMMA4_ROAD_NOT_WRITTEN,
            )),
        }
    }

    /// **The program's weight arena**: what the placement report, the weight tiers and the streaming of layers read,
    /// whatever program runs.
    fn weights(&self) -> &WeightArena {
        match self {
            Self::Bielik(program) => &program.weights,
            Self::Gemma4(program) => &program.weights,
        }
    }

    /// [`Self::weights`], to write: the load's bytes, a layer staged or streamed.
    fn weights_mut(&mut self) -> &mut WeightArena {
        match self {
            Self::Bielik(program) => &mut program.weights,
            Self::Gemma4(program) => &mut program.weights,
        }
    }

    /// **The address of the residual a pass carries**: what a pipeline's seam copies between the cards. A Gemma 4
    /// program is never a stage of a span, so it has none to give.
    fn hidden_va(&self) -> io::Result<u64> {
        Ok(self.bielik()?.working.hidden.va())
    }

    /// **The model's layer count**, `None` before a model is resident.
    fn layers(&self) -> Option<usize> {
        match self {
            Self::Bielik(program) => program
                .resident
                .as_ref()
                .map(|resident| resident.layers.len()),
            Self::Gemma4(program) => program.engine.as_ref().map(|_| program.layers()),
        }
    }

    /// **The model's vocabulary**, `None` before a model is resident.
    fn vocabulary(&self) -> Option<usize> {
        match self {
            Self::Bielik(program) => program
                .resident
                .as_ref()
                .map(|resident| resident.vocabulary),
            Self::Gemma4(program) => program.engine.as_ref().map(|_| program.vocabulary()),
        }
    }

    /// **Whether the program's model is resident**, so a pass may pack the prompt chunks of several seats.
    fn batched(&self) -> bool {
        match self {
            Self::Bielik(program) => program.resident.is_some(),
            // (Gemma 4 packs its seats in its own step, never through the Bielik plan's packed pass)
            Self::Gemma4(_) => false,
        }
    }
}

/// **A dense pass planned and not yet submitted** ([`NativePrefillEngine::decode_rows_plan`]): its dispatches, the
/// seats it steps, what a weight tier's mid-plan flushes took, and a tensor group's frame.
struct DenseRowsPlan {
    plan: Vec<Dispatch>,
    stepped: Vec<usize>,
    streamed: Duration,
    tensor: Option<tensor::TensorStep>,
}

/// **The Bielik layer plan's own part of a dense engine** ([`ProgramPart::Bielik`]).
pub(crate) struct BielikPart {
    token_ids: MemoryBuffer,
    /// **One position per stream, for the step the decode attention is about to run.**
    ///
    /// The fused decode attention reads its stream's position from here rather than taking one
    /// scalar for the whole dispatch, which is what lets a single dispatch serve requests that are
    /// **not** at the same position. That is the whole of the concurrency win: measured, two
    /// concurrent requests cost exactly twice one, because each paid the weight stream again.
    ///
    /// Host-written, because the host is what knows where each request stands, and one dword per
    /// stream is nothing beside the weights the same step reads.
    step_positions: MemoryBuffer,
    attention_scratch: MemoryBuffer,
    weights: WeightArena,
    norm_weights: NormWeights,
    /// The buffers one pass writes into, cut in `kernels::working` from the widths this engine was
    /// opened for. Both plan builders own one.
    working: Working,
    normed_attention: MemoryBuffer,
    activated: MemoryBuffer,
    rotary: RotaryTable,
    logits: MemoryBuffer,
    /// **Where a batched step's rows are read from, and it is not where the head wrote them.**
    ///
    /// The head writes into [`Self::logits`], which is VRAM behind the PCIe aperture, and a host read
    /// of a row there costs `1350–6750 µs` — see [`DECODE_LOGITS_RESIDENCE`], where the same
    /// asymmetry was measured and fixed for the single-stream path. A batched step reads one row per
    /// stream, so on eight streams that path spent `18.8 ms` of host time a round against a `23.6 ms`
    /// dispatch: it gave back most of what batching had just bought. Measured, before this buffer
    /// existed: host CPU over sixteen hundred tokens went from `0.42 s` unbatched to `3.76 s` batched.
    ///
    /// So the card writes the rows out itself, into GTT, with the same `Program::CopyFlat` it moves a
    /// prefix with — one megabyte for eight streams at `20.5 GB/s`, about fifty microseconds — and the
    /// host reads them at `1.6 µs` a row.
    batch_logits: MemoryBuffer,
    /// **The resident description of the model this engine runs.**
    ///
    /// Held here since `TF-P02-055` step six. It used to live in `runtime/tools/tenta`'s `Session`,
    /// which passed five of these into every decode call — while the mixed engine held its own and
    /// took none. That asymmetry, and nothing else, is why the two sessions could not be one type:
    /// one of them was a thin delegator and the other carried the model.
    resident: Option<ResidentLayout>,
    /// **The chained greedy passes on the card** (ABI 44 group 41), oldest first: at most one a selection page
    /// ([`bielik_chain`]).
    chained: std::collections::VecDeque<bielik_chain::DenseChainedPass>,
}

/// Runs whole prefill chunks. Every stage of every layer is staged into one kernel-argument arena
/// and published as one deferred run, so a chunk costs one host round trip rather than one per
/// stage.
pub struct NativePrefillEngine {
    /// **The one submission runner, shared with the mixed engine.**
    ///
    /// These were seven fields — queue, signal, code, descriptor table, argument arena, its address
    /// and the context — written here and again in `DispatchRunner`, together with a forty-line
    /// dispatch loop that differed in one acquire scope and in which diagnostic switches it read.
    /// `TF-P02-055` step five made them one; the switches are handed over rather than read here.
    runner: super::qwen::DispatchRunner,
    /// **The program this engine runs over its pool** ([`ProgramPart`]): the Bielik layer plan's buffers, weights and
    /// resident description. The seats, the pool, its table and every road below the card are the engine's, whatever
    /// program runs over them.
    program: ProgramPart,
    /// **How many streams of the last batched step were real rather than padding.**
    ///
    /// `NativePrefillEngine::tokens` is the width the matrix products ran, which is the batch rounded
    /// up to the product's token tile. This is what the caller asked for, and it is what the
    /// attention dispatched and what the selection reports — so a padded row never touches a cache
    /// region and never produces a token.
    streams: usize,
    /// **Each layer's key and value halves, across the card and host memory at one address each**
    /// (TF-P02-068 phase C item 2, slice D2): the low blocks of the pool in the card's own memory,
    /// the rest — when the pool was fitted with a host allowance — in host memory the card reads
    /// over the bus. Every dispatch reaches a block as the layer's base plus the table's entry
    /// times the block stride, which holds across the seam because `SplitArena` reserves the span
    /// once and places both pieces inside it. A pool the card holds whole is one card piece: the
    /// allocation `MemoryBuffer::allocate(DeviceData)` made before. Each is held as the mixed
    /// engine holds its own ([`CacheArena`]), so the shared pool's device reads both engines' arenas
    /// alike (ADR-0069); every pool this engine cuts today is a split arena.
    key_cache: Vec<CacheArena>,
    value_cache: Vec<CacheArena>,
    /// The formats the key and value pools hold. They decide the programs that write and read the
    /// cache and each pool's bytes a block, and nothing else: every argument block is the same.
    cache: crate::kernels::catalogue::CacheStreams,
    tokens: usize,
    dispatch_count: usize,
    /// **The pipeline stage this engine is, when its model spans cards** (ADR-0034 group 23): its
    /// layers and its seam. `None` runs the whole model, as every engine did before.
    stage: Option<super::stage::StagePort>,
    /// This card's share of a tensor-parallel group (ADR-0048), when it runs in one.
    tensor: Option<tensor::TensorState>,
    /// **Whether this engine's arena holds a tensor-group rank's shards alone** (ADR-0049 slice
    /// S24-5): every pass then runs tensor-parallel, and a pass that would not is refused before a
    /// token is uploaded, since it would read rows and steps of the feed-forward another rank holds.
    sharded: bool,
    /// This card's half of the pipeline a prompt can run through instead (the group's other road).
    pipeline: Option<pipeline::PipelineState>,
    /// What the next pass of a pipelined prompt does beyond its layers; taken by `run_with`.
    pass_mode: Option<pipeline::PassMode>,
    omission: StageOmission,
    /// **Whether a pass of one decode row runs its own product** (plan role 23 `lone-decode-row`, ADR-0050 amendments
    /// of 2026-12-05 and 2026-12-07), set at the cut of a model whole on its card ([`Self::set_lone_decode_row`]).
    lone_decode_row: bool,
    /// **The runs of a packed prompt pass** (TF-P02-100): `(seat, first position, first row,
    /// rows)` each, set by [`Self::prefill_packed`] for the one pass it runs and taken by it.
    packed_runs: Vec<(Seat, usize, usize, usize)>,
    /// **Whether the next pass is a rehearsal** ([`Self::rehearse`]): its rows' room is made and
    /// its rows are mapped as the pass makes and maps them ([`Self::ready_rows`]), and the pass
    /// answers `Rehearsed` there, before its first dispatch. Set only for a word run through
    /// [`Self::rehearse`] and taken by the pass's room.
    rehearse_next: bool,
    /// **Prefixes parked in host memory, and the context they were opened over.**
    ///
    /// The RAM tier: a place a seat's key and value bytes go when the seat is about to be written
    /// by another prompt, so the prefix outlives the seat that computed it. A prefix out and back is
    /// `4.09` and `3.19 ms` against roughly `70 ms` to prefill the tokens it holds, so a parked one
    /// that is used even once has paid for itself twice over.
    ///
    /// Empty unless a composition asked for a store, because a parked prefix is `prefix_bytes` of
    /// **host** memory — 80 MiB per prefix at 512 positions on `bielik-7b` — and reserving that for
    /// a deployment that never reuses a prompt is a cost nobody asked for.
    parked: Vec<ParkedPrefix>,
    /// **This card's transfer staging** (ABI 28 group 30, ADR-0054): two persistent banks of
    /// registered user pages and the SDMA queue that fills or drains them, bank by bank, for the
    /// export or the import in progress. See [`crate::kernels::transfer`].
    transfer: crate::kernels::transfer::CardTransfer,
    /// **The staged table and the layer signals of a pool with a stage window** (the mixed
    /// engine's `kv_stage`, ADR-0069 amendment of 2026-11-23, decision 8): `None` for a pool with
    /// no disk tier or no window.
    kv_stage: Option<crate::kernels::schedule::kv_stage::KvStage>,
    /// The seat an import through the banks is writing ([`Self::map_import`] to its settle or
    /// end): no spill or fill chooses its blocks (`AmdPoolEngine::transfer_holds_seat`).
    importing: Option<usize>,
    /// The seats group 44 imports are writing, each with its job's ticket
    /// ([`Self::enqueue_import`] to the job's retirement).
    moving_seats: Vec<(u64, usize)>,
    /// The bytes this store may hold, which is the operator's own declaration.
    ///
    /// **Bytes and not a count of prefixes.** A prefix is as large as the tokens it holds — 80 MiB
    /// at 512 positions on a forty-layer model and 160 MiB at 1 024 — so a bound in prefixes is a
    /// bound whose real size nobody can know. It was a count until 2026-08-28.
    parked_limit: u64,
    /// The one source of this cache's shape. Every position bound, every stream stride and every
    /// per-position table below comes from here; nothing multiplies its way to one of them.
    geometry: CacheGeometry,
    sequences: usize,
    active_sequence: Seat,
    /// **Where a logical position of a region physically lives.**
    ///
    /// One `u32` per block per region: `table[region * blocks_per_region + block]` names the
    /// physical block of the pool that holds it. Every layer uses the same table, because every
    /// layer's pool has the same shape — so a block index is a fact about a position, not about a
    /// layer, and one row serves the whole model.
    ///
    /// The kernels read the cache through this and nothing else. What that buys is stated in
    /// `TF-P02-054`: two regions holding the same prefix can name the same physical blocks, so the
    /// bytes are read once and paid for once. It is filled with the identity permutation here, so
    /// this round changes the addressing and not the layout — a paged address and the linear one it
    /// replaces are the same address, to the byte, until something writes a different table.
    block_table: MemoryBuffer,
    /// **The table in 16-position tiles** (ADR-0049 amendment of 2026-12-12, each kind by its own rule): where a group's
    /// table holds `16 · s` positions a block and a lane is cut by key heads, that lane's programs read block `b`'s tile
    /// `k` at entry `s · b + k` of this mirror, a row rewritten at each of its lane's sends
    /// ([`Self::tiled_lane_row`]). `None` for a table of sixteen positions a block.
    tiled_table: Option<TiledTable>,
    /// **The shared seat pool the row addresses come from** (ADR-0069; [`tenta_pool_runtime::SeatPool`] over one
    /// [`BlockTable`], [`Self::table`]): the pool is cut whole on the card, with no extents and no store, so the
    /// pool's roads below the card find nothing to move yet.
    pool: tenta_pool_runtime::SeatPool,
    /// What the card had left when the pool was fitted to it; `None` for a whole or declared pool.
    fitted_from: Option<crate::submit::DeviceMemory>,
    /// What the card had free before this **process** allocated anything, read off the context.
    opened_with: u64,
    /// What the weights came to. The ledger counts them, but cannot name them.
    weight_bytes: u64,
    /// What this engine was asked to cut. See [`KvPool::asked`].
    pool_asked: KvPoolSize,
    /// See [`KvPool::fitted_to`].
    fitted_to: Option<u64>,
    /// **The RMS-normalization epsilon this engine normalizes with, read from the model file.**
    ///
    /// It was `1.0e-5` written out at five plan-building sites and read from nothing. The value
    /// agreed with what both Bielik files declare, so nothing had gone wrong — but a number that
    /// describes a model had been written into the code that drives the card, which is exactly what
    /// `TF-P02-047` exists to undo. Bielik declares `1e-5` and Qwen declares `1e-6`: the literal was
    /// already wrong for one of the two families, and only the second engine reading its own file
    /// kept that from mattering.
    ///
    /// Bound as bits at construction, because that is the form every kernel argument takes it in and
    /// converting once is one conversion to check rather than five.
    rms_epsilon_bits: u32,
    /// **The feed-forward width this engine's buffers are cut for, read from the model file.**
    ///
    /// It was `FEED_FORWARD = 14_336` — the 11B's width — used to size the activation buffer and the
    /// quantized feed buffer for *every* model. `bielik-7b-Q4_K_M.gguf` declares `11_264`, so a 7B
    /// run allocated twenty-seven per cent more than it used and nothing said so; and a model of the
    /// same family declaring anything wider than `14_336` would have written past the end of both.
    /// The dispatch grid was never the problem — the gated activation has always taken its width
    /// from `layer.gate.rows`, which is the tensor's own shape — so what this fixes is the pair of
    /// allocations that did not follow it.
    feed_forward: usize,
    /// **The query heads this engine dispatches, read from the model file.**
    ///
    /// It was `QUERY_HEADS = 32` — the 11B's — and it is not only a buffer: two dispatch grids are
    /// multiplied by it and the attention scratch is cut by it. That is the combination
    /// `TF-P02-047` warns about by name, because it is the one that already went wrong once:
    /// `bielik/mod.rs` sent thirty-two workgroups into a program built for sixteen and its attention
    /// answered `-inf`, and nothing noticed. So the two grids and the scratch now come from this one
    /// field, and a test dispatches a plan and reads the grids back off it.
    query_heads: usize,
    /// **The heads this card attends** (ADR-0049 slice S24-7b): the model's whole, or — on a card
    /// of a tensor-parallel group whose cut splits attention by key heads — its share, whose query
    /// row, cache row and programs every attention stage addresses by.
    heads: DenseHeads,
    /// **The pool's account of its card's one byte budget** (`POOL_ONE_BUDGET`), `None` for every
    /// other pool kind: every extent of the cache arenas is a grant of it
    /// (`kernels::schedule::budget_cache`, the mixed engine's cut).
    pool_ledger: Option<crate::memory::PoolLedger>,
}

/// **The bytes of every buffer the dense engine cuts beside its weights and its cache**, from the
/// shape, the seats and the window alone — what [`NativePrefillEngine::with_pooled_cache`] allocates
/// and what a working-set prediction sums (ADR-0039).
///
/// The host buffers — the stream positions, the rows the host reads back when they live in host
/// memory — are here too, so the allocation reads every figure off this one value; [`Self::device`]
/// is the part the card's own memory holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DenseWorkingBytes {
    token_ids: u64,
    step_positions: u64,
    attention_scratch: u64,
    norm_weights: u64,
    working: [u64; 11],
    normed_attention: u64,
    activated: u64,
    rotary: [u64; 3],
    logits: u64,
    batch_logits: u64,
}

impl DenseWorkingBytes {
    /// The figures for a feed-forward width, a query-head count, and `sequences` regions of
    /// `cache_positions` positions each — the geometry the rotary table is cut for.
    pub(crate) fn of(
        feed_forward: usize,
        query_heads: usize,
        geometry: &CacheGeometry,
        sequences: usize,
    ) -> io::Result<Self> {
        Ok(Self {
            // the unchained pass's ids, then each chained lane's ids and sources (ABI 44 group 41)
            token_ids: (CHUNK_TOKENS * 4 + bielik_chain::CHAIN_IDS_BYTES) as u64,
            // Sixteen bytes a stream since `TF-P02-054`: where it stands, which region it owns, and
            // where that region's row of the block table begins; then each chained lane's rows.
            step_positions: (CHUNK_TOKENS * 16 + bielik_chain::CHAIN_POSITIONS_BYTES) as u64,
            // One row's slicing scratch for every row a pass can carry, so the rows of a step
            // (and of a verify pass) attend at once.
            attention_scratch: attention_split_scratch_bytes(query_heads)
                * sequences.max(DENSE_VERIFY_ROWS) as u64,
            norm_weights: NormWeights::BYTES,
            working: Working::device_bytes(Self::widths(feed_forward)),
            normed_attention: (CHUNK_TOKENS * HIDDEN * 4) as u64,
            activated: (CHUNK_TOKENS * feed_forward * 4) as u64,
            rotary: RotaryTable::device_bytes(geometry)?,
            // One row per token of a chunk, because a batched step selects for every stream at once
            logits: (CHUNK_TOKENS * MAX_VOCABULARY * 4) as u64,
            batch_logits: (sequences.max(DENSE_VERIFY_ROWS) * MAX_VOCABULARY * 4) as u64,
        })
    }

    /// The widths one pass of this family is cut for.
    const fn widths(feed_forward: usize) -> Widths {
        Widths {
            chunk: CHUNK_TOKENS,
            hidden: HIDDEN,
            // This family has no row wider than its own width: its query rows are
            // `query_heads * head_dim`, which the programs require to be `HIDDEN`, and it
            // declares no recurrence.
            widest: HIDDEN,
            feed_forward,
            query: HIDDEN,
            cache_row: KV_ELEMENTS,
        }
    }

    /// **Every figure the card's own memory holds**, in the order the engine allocates them: the
    /// stream positions are host memory, and so are the two rows the host reads back unless
    /// [`DECODE_LOGITS_RESIDENCE`] says otherwise.
    pub(crate) fn device(&self) -> Vec<u64> {
        let mut device = vec![self.token_ids, self.attention_scratch, self.norm_weights];
        device.extend(self.working);
        device.extend([self.normed_attention, self.activated]);
        device.extend(self.rotary);
        device.push(self.logits);
        if DECODE_LOGITS_RESIDENCE.on_the_card() {
            device.push(self.batch_logits);
        }
        device
    }
}

/// **The cache geometry the dense engine cuts for `sequences` regions of `cache_positions`**, a
/// region a whole number of blocks — the one derivation the engine and a working-set prediction
/// (ADR-0039) share, since the rotary table is cut for it.
pub(crate) fn dense_geometry(
    sequences: usize,
    cache_positions: usize,
) -> io::Result<CacheGeometry> {
    dense_geometry_of(sequences, cache_positions, KV_ELEMENTS)
}

/// **The one byte budget's pool of the dense engine** (ABI 50 `POOL_ONE_BUDGET`): the card's `P`, a
/// model's `@budget` cap on its account (ABI 52), and whether the account is of the card's one ledger
/// (`card`; an emulated rank keeps a ledger of its own, as the mixed engine's does). `host_store`
/// is the host memory the plan's `kv-host-store` role names for this card's pool (role 19; a model
/// whole on one card cuts a store from it, ADR-0069 amendment of 2026-11-25) and `move_pool` what
/// the host's move pool keeps out of the card's bound beside it (role 20). `disk_store` is the
/// key/value disk tier the plan's `kv-disk-store` role names below that store (role 21, its
/// directory group 46's; ADR-0069 amendment of 2026-11-23).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseBudget {
    pub p: u64,
    pub cap: Option<u64>,
    pub card: bool,
    pub(crate) host_store: u64,
    pub(crate) move_pool: crate::kernels::schedule::RegionsKept,
    pub(crate) disk_store: Option<tenta_pool_runtime::deep_queue::DiskStoreAsk>,
}

/// **The extent the dense engine cuts a large pool in**: two allocation granules. A pool cut in
/// pieces of one granule (2 MiB) wrote a 32,565-token prompt 1.3 % slower than the same pool in
/// one piece an arena (Bielik 7B on one R9700, time to first token 11.02 to 11.16 s against 10.95
/// to 11.01 s); in pieces of 4, 8 and 16 MiB it was not slower (10.98, 10.93 and 10.95 s). The
/// figures are in `evidence/TF-P02-104/amd-dense-shared-pool-20261125.md`.
pub(crate) const DENSE_EXTENT_BYTES: u64 = 2 * DEVICE_ALLOCATION_GRANULE_BYTES;

/// **AMD's extent arithmetic as the dense engine cuts under it** ([`crate::kernels::schedule::AMD_EXTENTS`]
/// with a smaller extent and more of them in `P`): this engine keeps an arena a layer for keys and
/// one for values (80 for Bielik 7B, 100 for the 11B) and no record under the budget, so what `P`
/// leaves past its last whole extent of every arena is lost to it: the mixed engine's row (eight
/// extents in `P`, 32 MiB at most) cut Bielik 7B's 21 GB budget in 16 MiB extents and left 320
/// blocks of 7,999 unbacked. An extent is
/// [`DENSE_EXTENT_BYTES`] wherever `P` holds sixteen of them in every arena, which is where a
/// pool of half rows can hold a prompt of 32K positions (16 extents of 128 blocks of 16
/// positions), the length the one-granule pieces were measured slower at; a smaller `P` is cut in
/// one-granule extents, so a small pool loses a granule of every arena at most, as it did when
/// each arena was one piece. A model whole on its card backs an extent where a promise or a
/// mapping first needs it and keeps it mapped while it is alone on its card, so the finer
/// extents cost maps at a pool's first growth and none after; a stage's and a rank's pool is
/// backed whole at the cut.
pub(crate) const DENSE_EXTENTS: tenta_cache::kv_extents::ExtentConstants =
    tenta_cache::kv_extents::ExtentConstants {
        extent_bytes: DENSE_EXTENT_BYTES,
        extents_in_p: 16,
        ..crate::kernels::schedule::AMD_EXTENTS
    };

/// **The blocks past the pool's last a dense kernel may read** ([`CACHE_SLACK_ROWS`] in whole
/// blocks): what a budget's last extent holds beyond the blocks it hands out.
const DENSE_SLACK_BLOCKS: usize = CACHE_SLACK_ROWS.div_ceil(KV_BLOCK_POSITIONS);

/// **The one range the dense engine's cards cut under the one byte budget**: the blocks `budget`
/// backs in whole charged extents of `layers` key and value arenas (the most layers any card
/// caches: one card's every layer, or the largest stage of a span), by the shared extent rule
/// under [`DENSE_EXTENTS`] (`tenta_cache::kv_extents::charged_range_blocks`, the count
/// `kernels::schedule::budget_cache` then lays out and the cut backs whole), at most every one of
/// `sequences` seats' whole window of `positions` and the block table's ceiling. `row_elements` is
/// the widest cache row a card holds (a group's largest share).
///
/// # Errors
///
/// A budget below the smallest cache a seat serves from (one window and its padding,
/// [`smallest_useful_cache`]), by name.
pub(crate) fn dense_budget_blocks(
    budget: u64,
    layers: usize,
    (sequences, positions): (usize, usize),
    row_elements: usize,
    streams: crate::kernels::catalogue::CacheStreams,
) -> io::Result<usize> {
    use tenta_cache::kv_extents::{charged_range_blocks, extent_blocks_of, extent_bytes_for};
    let geometry = dense_geometry_of(sequences, positions, row_elements)?;
    let floor = smallest_useful_cache(geometry, FLOOR_SEATS, layers, streams, CACHE_SLACK_ROWS)?;
    if budget < floor {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "the one byte budget P={budget} is below the smallest cache the dense engine serves \
                 from: {floor} bytes over {layers} layers (one window of {positions} positions and \
                 its padding)"
            ),
        ));
    }
    let most = geometry
        .whole_blocks()
        .map_err(io::Error::other)?
        .min(BlockTable::MOST_ADDRESSABLE_BLOCKS);
    let (key_row, value_row) = streams.dense_rows();
    let a_block = geometry.block_run_elements(1).map_err(io::Error::other)?;
    let block = [
        key_row.bytes(a_block) as u64,
        value_row.bytes(a_block) as u64,
    ];
    let per_extent = extent_blocks_of(
        &DENSE_EXTENTS,
        &block,
        extent_bytes_for(&DENSE_EXTENTS, Some(budget), 2 * layers.max(1) as u64),
    );
    Ok(most.min(charged_range_blocks(
        &DENSE_EXTENTS,
        budget,
        layers.max(1),
        block,
        per_extent,
        DENSE_SLACK_BLOCKS,
    )))
}

/// **The dense engine under the shared pool's host** (ADR-0069 amendment of 2026-11-25, step 3):
/// its pool, its arenas and its pool device from its own fields. It keeps no record under the
/// budget, runs no draft ahead and leaves no step in flight. A transfer holds the seat an import
/// is writing, and that seat's blocks are the import chain no relocation moves (a pool that
/// shares its card relocates at a trim, `kernels::schedule::trim_shared_tail`).
impl crate::kernels::schedule::AmdPoolEngine for NativePrefillEngine {
    fn pool_mut(&mut self) -> &mut tenta_pool_runtime::SeatPool {
        &mut self.pool
    }

    /// Every model this engine runs has no recurrence: a seat is cut to any position.
    fn rewinds(&self) -> bool {
        true
    }

    fn store_released(&mut self, seat: usize) {
        eprintln!(
            "{}",
            crate::kernels::schedule::kv_store_at_line(
                &self.kv_store_now(),
                crate::kernels::schedule::KvStoreAt::Release,
                seat,
                self.tensor_rank()
            )
        );
    }

    fn pool_and_arenas(
        &mut self,
    ) -> (
        &mut tenta_pool_runtime::SeatPool,
        crate::kernels::schedule::AmdArenas<'_, crate::kernels::schedule::KfdSlots>,
    ) {
        let whole_on_one_card = self.whole_on_one_card();
        let extents = self.pool.extents;
        let context = self.runner.context().clone();
        let Self {
            key_cache,
            value_cache,
            pool_ledger,
            pool,
            ..
        } = self;
        (
            pool,
            crate::kernels::schedule::AmdArenas::new(
                key_cache,
                value_cache,
                crate::kernels::schedule::KfdSlots::on(context),
                pool_ledger.as_ref(),
                extents,
                whole_on_one_card,
            ),
        )
    }

    fn pool_parts(
        &mut self,
    ) -> (
        &mut tenta_pool_runtime::SeatPool,
        crate::kernels::schedule::AmdPoolDevice<'_>,
    ) {
        let whole_on_one_card = self.whole_on_one_card();
        let extents = self.pool.extents;
        let resolve = self.transfer_resolve();
        // the store's geometry as the mixed engine names it: a store extent is a card extent's
        // blocks of every arena, laid past the card's extents in each arena
        let store = extents
            .filter(|extents| extents.host_extents > 0)
            .map(|extents| tenta_pool_runtime::StoreGeometry {
                chunk_bytes: self
                    .key_cache
                    .iter()
                    .chain(&self.value_cache)
                    .filter_map(|arena| arena.extents().map(crate::memory::SlotArena::slot_bytes))
                    .sum(),
                chunk_blocks: u32::try_from(extents.extent_blocks).unwrap_or(u32::MAX),
                base: tenta_pool_runtime::StoreBase::PastCardExtents,
                order: tenta_pool_runtime::StoreOrder::InItsArena,
            });
        let constants = tenta_pool_runtime::PoolConstants {
            extents: DENSE_EXTENTS,
            ..crate::kernels::schedule::amd_pool_constants(CHUNK_TOKENS, store)
        };
        let Self {
            key_cache,
            value_cache,
            runner,
            block_table,
            transfer,
            pool_ledger,
            pool,
            ..
        } = self;
        let device = crate::kernels::schedule::AmdPoolDevice::over(
            crate::kernels::schedule::AmdPoolFields {
                keys: key_cache,
                values: value_cache,
                runner,
                block_table,
                transfer,
                ledger: pool_ledger.as_ref(),
            },
            extents,
            resolve,
            // this engine chains no pass, drafts nothing ahead and leaves no verify pending
            tenta_pool_runtime::InFlight::default(),
            whole_on_one_card,
            constants,
        );
        (pool, device)
    }

    fn record_granule(&self) -> Option<u64> {
        None
    }

    fn spare_record_bytes(&self) -> u64 {
        self.pass_scratch_spare_bytes() + self.drafter_spare_bytes()
    }

    fn records_still_wanted(&self, _region: Option<usize>, _optional: bool) -> u64 {
        // (Gemma 4's drafter's contexts of the promised seats, records of `P` by the one-pool rule of 2026-12-08)
        self.drafter_records_wanted()
    }

    fn seat_record_charges(&self) -> tenta_pool_runtime::RecordCharges {
        tenta_pool_runtime::RecordCharges::default()
    }

    fn give_back_spare_records(&mut self) -> io::Result<()> {
        // (Gemma 4's pass scratch spare, ADR-0067 amendment of 2026-12-08: a room road's first give; and its drafter's
        // context extents no block holds, records of `P` since the design of 2026-12-08)
        self.give_back_drafter_extents();
        self.give_back_pass_scratch().map(|_| ())
    }

    fn transfer_holds_seat(&self, seat: usize) -> bool {
        self.importing == Some(seat) || self.moving_seats.iter().any(|(_, moving)| *moving == seat)
    }

    fn import_chain_blocks(&self) -> std::collections::BTreeSet<u32> {
        // (an import fixes its copies' addresses where it begins: its seat's blocks stand until
        // it ends, through the banks' windows and a group 44 job alike)
        self.importing
            .into_iter()
            .chain(self.moving_seats.iter().map(|&(_, seat)| seat))
            .flat_map(|seat| {
                let held = self.pool.table.held(seat).unwrap_or(0);
                self.pool
                    .table
                    .region_blocks(seat, held)
                    .unwrap_or_default()
            })
            .collect()
    }

    fn records_beside_the_free_room(&self, _optional: bool) -> u64 {
        0
    }

    fn first_blocks_stored(&mut self, seat: usize) {
        eprintln!(
            "{}",
            crate::kernels::schedule::kv_store_at_line(
                &self.kv_store_now(),
                crate::kernels::schedule::KvStoreAt::Spill,
                seat,
                self.tensor_rank()
            )
        );
    }

    fn settle_ahead(&mut self) {}

    fn whole_on_one_card(&self) -> bool {
        Self::whole_on_one_card(self)
    }

    fn hold_promised_records(&self) -> Result<(), tenta_cache::one_budget::Shortfall> {
        self.pool
            .hold_promised_records(self.pool_ledger.as_deref(), self)
    }

    fn store_registered_bytes(&self) -> u64 {
        self.key_cache
            .iter()
            .chain(&self.value_cache)
            .map(CacheArena::host_tier_bytes)
            .sum()
    }
}

impl tenta_pool_runtime::DeviceErrors for NativePrefillEngine {
    type Error = io::Error;

    fn pool_refusal(refusal: tenta_pool_runtime::PoolRefusal) -> io::Error {
        crate::kernels::schedule::pool_refusal_error(refusal)
    }

    fn is_ordinary_busy(error: &io::Error) -> bool {
        crate::kernels::schedule::io_ordinary_busy(error)
    }

    fn torn(error: io::Error) -> io::Error {
        <crate::kernels::schedule::AmdPoolDevice<'_> as tenta_pool_runtime::DeviceErrors>::torn(
            error,
        )
    }
}

/// **The dense engine's records demand, as the shared pool's readers take it**: none (it keeps no
/// record under the budget).
impl tenta_pool_runtime::RecordDemand for NativePrefillEngine {
    fn record_granule(&self) -> Option<u64> {
        None
    }

    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        0
    }

    fn records_still_wanted(&self, _region: Option<usize>, _optional: bool) -> u64 {
        // (Gemma 4's drafter's contexts of the promised seats, records of `P` by the one-pool rule of 2026-12-08)
        self.drafter_records_wanted()
    }

    fn seat_record_charges(&self) -> tenta_pool_runtime::RecordCharges {
        tenta_pool_runtime::RecordCharges::default()
    }

    fn give_back_spare_records(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl tenta_pool_runtime::MoveHolds for NativePrefillEngine {
    fn holds_seat(&self, seat: usize) -> bool {
        crate::kernels::schedule::AmdPoolEngine::transfer_holds_seat(self, seat)
    }

    fn chain_blocks(&self) -> std::collections::BTreeSet<u32> {
        std::collections::BTreeSet::new()
    }
}

impl Drop for NativePrefillEngine {
    fn drop(&mut self) {
        // the disk tier's copy thread ends before the arenas whose pages it reads and writes go
        self.transfer.end_deep_store();
    }
}

/// **An import's pieces, their bytes and the block runs it claimed** (`NativePrefillEngine::import_pieces`).
type ImportPieces = (
    Vec<crate::kernels::transfer::ImagePiece>,
    usize,
    Vec<(u32, usize)>,
);

impl NativePrefillEngine {
    /// **The blocks of a live seat's keep tail**: the engine's widest pass and one more, so every
    /// block a seat's next step can write in stays on the card (the mixed engine's rule).
    const fn keep_tail_blocks() -> usize {
        CHUNK_TOKENS.div_ceil(KV_BLOCK_POSITIONS) + 1
    }

    /// **Makes the blocks a pass writes the card's and maps each seat's row, before the pass's
    /// first dispatch** (ADR-0069 amendment of 2026-11-25, decision 2; nothing for a pool without
    /// a store, whose rows map where the stages name them as they always did): for each distinct
    /// seat of the pass, `(seat, base, reach)`, the write's word and the card's room
    /// (`kernels::schedule::room_for_pass`, every member's base named so no member's block is
    /// spilled for another's room), then the row mapped through `reach` at once, so the next
    /// seat's room does not count the free blocks this one is about to take. A wait (a fill in
    /// flight) and a pool short of room are refused here with nothing dispatched.
    fn ready_rows(&mut self, rows: &[(Seat, usize, usize)]) -> io::Result<()> {
        // **whether this pass is a rehearsal**, taken whatever its room answers: a refused pass
        // forgets it
        let rehearsal = std::mem::take(&mut self.rehearse_next);
        if self.pool.table.has_store() {
            // the reads of a staged pass that was planned and never submitted are no pass's
            if let Some(stage) = self.kv_stage.as_mut() {
                stage.forget();
            }
            let writes: Vec<(usize, usize)> = rows
                .iter()
                .map(|&(seat, base, _)| (seat.index(), base))
                .collect();
            for &(seat, base, reach) in rows {
                crate::kernels::schedule::room_for_pass(self, seat.index(), base, reach, &writes)?;
                // (a seat of ring lanes maps every lane, each from its own head: `lane_tables`)
                if self.pool.lanes.lanes() > 1 {
                    let _tables = self.lane_tables(seat, base, reach)?;
                } else {
                    let _row =
                        self.row_for(seat, Claim::stage(base, reach.saturating_sub(base)))?;
                }
            }
        }
        if rehearsal {
            return Err(io::Error::other(crate::kernels::schedule::Rehearsed));
        }
        Ok(())
    }

    /// **Runs `word` as a rehearsal of its pass** (the ordinary `BUSY` contract for an in-process
    /// tensor group, `plugin::tensor`; the mixed engine's `ScheduleEngine::rehearse`): the word's
    /// admissions run and its pass's room is made and its rows are mapped as the pass makes and
    /// maps them ([`Self::ready_rows`]: the write's word, the card's room, a block filled back or
    /// spilled inside the word), and the pass answers before its first dispatch. Every rank of a
    /// group rehearses before any rank meets (each on its own thread, `rehearse_dense_cards`), so
    /// a pool short of room on one rank is the whole group's ordinary `BUSY` and no rank waits at
    /// a meeting the refusing rank never reaches; the pass that follows on every rank finds its
    /// room made.
    ///
    /// What a rehearsal leaves is what a refused pass may leave: a seat cut to its base, blocks
    /// spilled or filled back, rows mapped through their reach. `Ok` is a rehearsed pass; any other
    /// answer is the word's own refusal or failure.
    ///
    /// # Errors
    ///
    /// The word's refusal before its pass, or its room's.
    pub(crate) fn rehearse<T>(
        &mut self,
        word: impl FnOnce(&mut Self) -> io::Result<T>,
    ) -> io::Result<()> {
        self.rehearse_next = true;
        let answered = word(self);
        let unrun = std::mem::take(&mut self.rehearse_next);
        match answered {
            Err(error) if crate::kernels::schedule::is_rehearsed(&error) => Ok(()),
            Err(error) => Err(error),
            Ok(_) if unrun => Err(io::Error::other(
                "a rehearsed word answered without running a pass",
            )),
            Ok(_) => Err(io::Error::other("a rehearsed word ran its pass whole")),
        }
    }

    /// **Whether a pass over `rows` (each a seat, the position its rows begin at and the position
    /// they reach) may be refused for room on this card** (the mixed engine's
    /// `ScheduleEngine::pass_takes_room`): never on a pool without a store, whose mappings the
    /// host's promise holds; with one, where the write's word has something to do for a seat (a
    /// block from its rows' first position on lies below the card or is leaving it: the word
    /// cuts, or fills the block the rows begin inside back, which takes a card block and may
    /// spill one), or where the blocks the seats still lack pass the card's free blocks any of
    /// them may map now (the room road spills). A pass that takes none of that cannot be refused for room, and a group need not
    /// rehearse it: a step of a seat whose older blocks lie in the store rehearses nothing while
    /// it writes inside a block of the card.
    #[must_use]
    pub(crate) fn pass_takes_room(&self, rows: &[(usize, usize, usize)]) -> bool {
        // **a Gemma 4 rank maps its lanes' new blocks inside its step** (`lane_tables`), on a pool with a store or none,
        // and a mapping may be refused for room where cached prefixes hold the blocks its promise counts on: its group
        // rehearses such a pass, and chains none (one card's refusal of its own step moves nothing, so it asks nothing)
        if self.runs_gemma4() && self.tensor.is_some() && self.gemma4_maps_new_blocks(rows) {
            return true;
        }
        // (each lane by its own region and first position: the shared reading, `SeatLanes::pass_takes_room`)
        self.pool.lanes.pass_takes_room(&self.pool.table, rows)
    }

    /// **Commits this card's spills and fills that landed** and, with `ahead`, starts the spill
    /// and the fill ahead of need (`SeatPool::settle`, at a word's start: this engine leaves no
    /// step in flight). Nothing on a pool without a store.
    ///
    /// # Errors
    /// A commit, a start or a fill the card refuses; a queue lost uncertainly.
    pub(crate) fn settle_spill_jobs(&mut self, ahead: bool) -> io::Result<()> {
        tenta_pool_runtime::SeatPool::settle(
            &mut crate::kernels::schedule::AmdPoolHost(self),
            ahead,
        )
    }

    /// **The host store's chunks registered at load** (an extent of every arena each), zero
    /// without one.
    pub(crate) fn host_store_chunks(&self) -> usize {
        self.pool.host_store_chunks()
    }

    /// **Cuts the host store to its first `chunks` chunks** while it holds nothing (the ranks of
    /// an in-process group start with one store size, the least any rank reserved), as the mixed
    /// engine's ranks do (`SeatPool::cut_host_store_to`).
    ///
    /// # Errors
    /// A store that holds a block already, or a piece the card refuses to give back.
    pub(crate) fn cut_host_store_to(&mut self, chunks: usize) -> io::Result<()> {
        tenta_pool_runtime::SeatPool::cut_host_store_to(
            &mut crate::kernels::schedule::AmdPoolHost(self),
            chunks,
        )
    }

    /// **Spills up to `blocks` of `seat`'s oldest unshared card blocks to the host store** (the
    /// host's `spill_seat` word, `SeatPool::spill_seat_on_word`); the blocks planned. On a pool of
    /// ring lanes (Gemma 4) the shared word spills the seat's full lanes and keeps its rings on the
    /// card (ADR-0069 amendment of 2026-12-08).
    ///
    /// # Errors
    /// A card that refuses a wait, a copy or a row.
    pub(crate) fn spill_seat_on_word(&mut self, seat: usize, blocks: usize) -> io::Result<usize> {
        tenta_pool_runtime::SeatPool::spill_seat_on_word(
            &mut crate::kernels::schedule::AmdPoolHost(self),
            seat,
            blocks,
        )
    }

    /// Pins `seat` against the spill order, or lifts its pin (advisory: no block moves).
    pub(crate) fn pin_seat(&mut self, seat: usize, pinned: bool) {
        self.pool.pin_seat(seat, pinned);
    }

    /// **The frozen blocks this card's moves renamed since the last call**, `(was, now)`: a block
    /// a prefix handle shares that was filled back from the store is the card's under a new id,
    /// and the handles' lists follow (`LoadedModel::rename_shared_blocks`).
    pub(crate) fn take_renamed_blocks(&mut self) -> Vec<(u32, u32)> {
        self.pool.table.take_renamed()
    }

    /// **The pool's host store now** (`SeatPool::host_tier`): `(blocks held there, blocks it
    /// holds, bytes registered for it over every arena, blocks spilled since the cut, chunks
    /// registered at load)`; `None` for a pool without one.
    #[must_use]
    pub(crate) fn host_tier(&self) -> Option<(usize, usize, u64, u64, u64)> {
        self.pool.host_tier(
            self.key_cache
                .iter()
                .chain(&self.value_cache)
                .map(CacheArena::host_tier_bytes)
                .sum(),
        )
    }

    /// **The card's free blocks for a promise** (the placement report's `free`): the backed free
    /// blocks and the blocks the budget still backs past the records the promised seats still want
    /// (Gemma 4's drafter's contexts), whole extents only.
    #[must_use]
    pub(crate) fn card_free_blocks(&self) -> usize {
        self.pool
            .card_free_blocks_past(self.pool_ledger.as_deref(), self, false)
    }

    /// The card blocks leaving in spill jobs the host's words asked for (ABI 62's `leaving`).
    #[must_use]
    pub(crate) fn leaving_blocks(&self) -> usize {
        self.pool.leaving_blocks()
    }

    /// **Where `seat`'s blocks live** (a card test's reading of the host tier): `(its leading
    /// blocks in the host tier, its blocks in the host tier, its blocks)`, of its full lane (a seat of one lane is its
    /// region).
    #[cfg(test)]
    pub(crate) fn host_tier_seat(&self, seat: usize) -> io::Result<(usize, usize, usize)> {
        let region = self.full_lane_region(seat);
        let held = self.pool.table.held(region).map_err(io::Error::other)?;
        let blocks = self
            .pool
            .table
            .region_blocks(region, held)
            .map_err(io::Error::other)?;
        let from = self.pool.table.store_base();
        let host = |block: &&u32| (**block as usize) >= from;
        Ok((
            blocks.iter().take_while(host).count(),
            blocks.iter().filter(host).count(),
            blocks.len(),
        ))
    }

    /// The bytes one extent of every key and value arena takes on the card (a card test's reading).
    #[cfg(test)]
    pub(crate) fn kv_extent_bytes(&self) -> u64 {
        self.key_cache
            .iter()
            .chain(&self.value_cache)
            .filter_map(|arena| arena.extents().map(crate::memory::SlotArena::slot_bytes))
            .sum()
    }

    /// The host store's counters as the mixed engine's line names them
    /// (`kernels::schedule::kv_store_line`); this engine streams through no ring.
    fn kv_store_now(&self) -> String {
        crate::kernels::schedule::kv_store_line(
            self.pool.kv_use.spilled,
            self.pool.table.store_held(),
            0,
            0,
        )
    }

    /// Whether this engine holds the whole model on one card: no stage of a span, no rank of a
    /// tensor group.
    fn whole_on_one_card(&self) -> bool {
        self.stage.is_none() && self.tensor.is_none() && !self.sharded
    }
}

/// **What the dense engine's pool cut is asked** ([`cut_dense_pool`]): the card, the geometry whose row is the cached
/// row's width, the pool kind and the card's reading before the engine allocated anything, the cached rows (a layer a
/// row for the Bielik program, `KvRows::rows` for Gemma 4's), the host allowance, the cache's formats, the one byte
/// budget, and whether the model is whole on this card, a rank of a tensor group, or streams its weights.
pub(crate) struct DensePoolAsk<'a> {
    pub(crate) context: &'a crate::submit::NativeContext,
    pub(crate) geometry: CacheGeometry,
    pub(crate) pool: KvPoolSize,
    pub(crate) started_with: BudgetBaseline,
    pub(crate) cache_layers: usize,
    pub(crate) kv_in_host: u64,
    pub(crate) streams: crate::kernels::catalogue::CacheStreams,
    pub(crate) budget: Option<DenseBudget>,
    pub(crate) whole_on_one_card: bool,
    pub(crate) rank_of_a_group: bool,
    pub(crate) weights_stream: bool,
    pub(crate) sequences: usize,
    /// **The staging set of each row** where the program's pass reads a row again apart (Gemma 4's
    /// `KvRows::stage_sets`); `None`: row `r` takes set `r % 2`.
    pub(crate) stage_sets: Option<Vec<usize>>,
    /// How the pool's programs address a block: the pool is cut to their reach ([`BlockOffset`]).
    pub(crate) block_offset: BlockOffset,
}

/// **The dense engine's pool, cut** ([`cut_dense_pool`]): the reading it was fitted from and to, the block table's
/// buffer and map, a key and a value arena a cached row, the budget's ledger and extents, the transfer's deep store and
/// the stage window, and the account's cap.
pub(crate) struct DensePoolCut {
    pub(crate) fitted_from: Option<crate::submit::DeviceMemory>,
    pub(crate) fitted_to: Option<u64>,
    pub(crate) block_table: MemoryBuffer,
    pub(crate) key_cache: Vec<CacheArena>,
    pub(crate) value_cache: Vec<CacheArena>,
    pub(crate) pool_ledger: Option<crate::memory::PoolLedger>,
    pub(crate) kv_extents: Option<tenta_cache::kv_extents::KvExtents>,
    pub(crate) map: BlockTable,
    pub(crate) transfer: crate::kernels::transfer::CardTransfer,
    pub(crate) kv_stage: Option<crate::kernels::schedule::kv_stage::KvStage>,
    pub(crate) account_cap: Option<u64>,
}

/// **What a dense engine's weights are placed by** ([`place_dense_weights`]): the card, the disk tier's stream and a
/// stage's window, the arena's bytes and the operator's card ask, the budget's baseline and the pool ask the fit leaves
/// room for, and the smallest useful cache's figures (its geometry, cached layers and streams).
struct DenseWeightsAsk<'a> {
    context: &'a crate::submit::NativeContext,
    streaming: Option<crate::kernels::tiers::StreamSetup>,
    window: Option<crate::kernels::tiers::StageWindow>,
    bytes: u64,
    on_card: WeightsOnCard,
    started_with: BudgetBaseline,
    pool: KvPoolSize,
    geometry: CacheGeometry,
    cache_layers: usize,
    streams: crate::kernels::catalogue::CacheStreams,
}

/// **The one placement of a dense engine's weights arena**, whichever program it runs: after the working set and
/// before the pool, through this card's one placer (`WeightsOnCard::arena_now`), the fit leaving the smallest useful
/// cache and keeping the headroom this backend reports (ADR-0039, [`CHARGE`]).
///
/// # Errors
///
/// The card's reading or the fit's refusal.
fn place_dense_weights(ask: DenseWeightsAsk<'_>) -> io::Result<WeightArena> {
    let DenseWeightsAsk {
        context,
        streaming,
        window,
        bytes,
        on_card,
        started_with,
        pool,
        geometry,
        cache_layers,
        streams,
    } = ask;
    let streaming_ask = streaming.as_ref().map(|setup| setup.ask.clone());
    Ok(WeightArena::placed(on_card.arena_now(
        crate::kernels::tiers::CardWeightArenas::new(context, streaming).windowed(window),
        bytes,
        &CardReading::of(context)?,
        started_with,
        pool,
        // The headroom the fit leaves is the one this backend reports (ADR-0039), inside the
        // charge rule the pool fit reads too.
        CHARGE,
        smallest_useful_cache(
            geometry,
            FLOOR_SEATS,
            cache_layers,
            streams,
            CACHE_SLACK_ROWS,
        )?,
        streaming_ask.as_ref(),
    )?))
}

/// **The dense engine's one pool cut**, for every program it runs: the pool decision (`pool_blocks_of`), the block
/// table, and the arenas, under the one byte budget (`budget_cache`, with its host store and disk tier) or cut at the
/// pool's size. The weights are on the card before this is asked, so a pool fitted to the card is sized from what is
/// really left.
pub(crate) fn cut_dense_pool(ask: DensePoolAsk<'_>) -> io::Result<DensePoolCut> {
    let DensePoolAsk {
        context,
        geometry,
        pool,
        started_with,
        cache_layers,
        kv_in_host,
        streams,
        budget,
        whole_on_one_card,
        rank_of_a_group,
        weights_stream,
        sequences,
        stage_sets,
        block_offset,
    } = ask;
    // **The whole product, counted rather than built.** This built a `BlockTable::identity`
    // only to read `blocks_per_region()` off it, which inherits that constructor's ceiling on
    // the identity permutation's highest entry — a ceiling a pool never reaches.
    let whole_blocks = geometry.whole_blocks().map_err(io::Error::other)?;
    let reading = match BudgetBaseline::reads_the_card(pool) {
        true => Some(CardReading::of(context)?),
        false => None,
    };
    let fitted_from = reading.as_ref().map(CardReading::memory);
    // **The rows, named once**, and what one block costs in each: the seam has to land on a
    // page in both arenas of a layer, and a four-bit key block is 9 216 bytes where an
    // eight-bit value block is 16 384 — the mixed engine's pair, off the same streams.
    let (key_row, value_row) = streams.dense_rows();
    let a_block = geometry.block_run_elements(1).map_err(io::Error::other)?;
    // **One decision, returned whole: the pool and the seam through it** — the mixed engine's
    // call, with this engine's host allowance where it passed a zero and nothing to align
    // (TF-P02-068 phase C item 2, slice D2). With no allowance the card holds every block, as
    // every pool of this engine did before.
    let plan = pool_blocks_of(
        pool,
        whole_blocks,
        started_with,
        reading.as_ref(),
        cache_layers,
        kv_in_host,
        &[
            key_row.bytes(a_block) as u64,
            value_row.bytes(a_block) as u64,
        ],
        block_offset,
        |blocks| layer_kv_bytes(geometry, blocks, streams, CACHE_SLACK_ROWS),
    )?;
    let (pool_blocks, fitted_to) = (plan.blocks(), plan.fitted_to());
    let map = BlockTable::pooled(geometry, pool_blocks).map_err(io::Error::other)?;
    let blocks_on_the_card = plan.on_the_card();
    let block_table = {
        let raw = map.to_le_bytes();
        let mut buffer = MemoryBuffer::allocate(context, raw.len() as u64, MemoryKind::HostData)?;
        buffer.write(0, &raw)?;
        buffer
    };
    // **Each pool is sized by its own row and everything counted in positions is untouched** —
    // the geometry, the block table, the slack. A position of keys is five hundred and
    // seventy-six bytes in four bits where it is two thousand and forty-eight in halves; a
    // position of values is a thousand and twenty-four in eight-bit floats where it is two
    // thousand and forty-eight.
    // **From the table, not from the local that built it.** These read `pool_blocks`, the
    // same `usize` the fit produced and the table was cut from — which is one count until
    // somebody writes `pool_blocks / 2` or `whole_blocks` on this line, and a critic wrote both
    // with all 215 tests green. The engine that had this closed took the table; this one was
    // said to be covered by that and was not. `layer_kv_bytes_of` asks the table, so the count
    // is the free list's and its arithmetic is held by
    // `the_buffer_a_table_names_holds_every_block_it_can_hand_out_and_no_more` in `tenta-cache`.
    let (key_cache_bytes, value_cache_bytes) = layer_kv_bytes_of(&map, streams, CACHE_SLACK_ROWS)?;
    // **A cache that does not fit says what it asked for.** The allocator answers `os error 12`
    // and nothing else, and an operator reading that cannot tell whether to cut the window, cut
    // the seats, or use another card. Until `TF-P02-054` stage two makes this a function of the
    // blocks actually used, the arithmetic is a product of four numbers and every one of them
    // is something the caller chose.
    let whole = (value_cache_bytes + key_cache_bytes)
        .checked_mul(cache_layers.max(1) as u64)
        .ok_or_else(|| io::Error::other("this cache does not fit in sixty-four bits"))?;
    // **Under the one byte budget the pool is the mixed engine's cut** (ADR-0069 amendment of
    // 2026-11-25, step 3): every layer's two arenas in one reserved range spanning the table,
    // each extent a grant of the card's account (`budget_cache`). A model whole on its card
    // backs an extent where a promise or a mapping first needs it (`NativePrefillEngine::reserve_sequence`,
    // `NativePrefillEngine::row_for`), so another model of the card finds what this one does not use; a
    // stage of a span and a rank of a group back every extent once the engine stands
    // (`NativePrefillEngine::back_the_whole_pool`: their cards keep their backing alike). Every other pool
    // kind keeps its arenas cut at the pool's size.
    // (`whole_on_one_card`: a model whole on this card keeps a store,
    // [`NativePrefillEngine::whole_on_one_card`]'s rule: a rank of a tensor group is cut with a stage
    // too, `tensor_prepare_in` admitting a sharded card alone)
    // (`rank_of_a_group`: **a rank of a tensor group keeps a store too** (ADR-0069 amendment of
    // 2026-11-25, its note of 2026-11-26): its spills and the fill of the block a step begins inside
    // are made inside the word, every rank alike, and the load cuts every rank's store to the
    // least any reserved (`LoadSession::cut_dense_stages`). A stage of a span keeps none)
    let mut transfer = crate::kernels::transfer::CardTransfer::default();
    let mut kv_stage = None;
    let account_cap = budget
        .as_ref()
        .filter(|budget| budget.card)
        .and_then(|budget| budget.cap);
    let (key_cache, value_cache, pool_ledger, kv_extents, map) = match budget {
        Some(budget) => {
            // **A disk tier lies below the host store of one whole card** (plan role 21): a
            // stage of a span and a rank of a group cut none, named once
            let disk_store = budget.disk_store.as_ref().filter(|_| whole_on_one_card);
            if let (Some(ask), None) = (budget.disk_store.as_ref(), disk_store) {
                eprintln!(
                    "tenta-backend-amd kv_disk_store asked={} slots=0 cut=\"a stage of a span \
                         or a rank of a tensor group cuts no disk tier\"",
                    ask.bytes
                );
            }
            // (a static host allowance a plan of several models still divides is not drawn on
            // under the budget, as the mixed engine draws on none: the range was cut from `P`,
            // so the fit above placed every block on the card; a stage's or a rank's table
            // past what `P` backs is refused by name below, `NativePrefillEngine::back_the_whole_pool`)
            let cut = crate::kernels::schedule::budget_cache(
                context,
                &DENSE_EXTENTS,
                geometry,
                cache_layers.max(1),
                (key_row, value_row),
                &map,
                None,
                // **a model whole on this card and a rank of a group keep a host store**
                // (plan role 19): a step below what its seat holds cuts the blocks past its
                // base and fills the block it begins inside back (`NativePrefillEngine::ready_rows`), as a
                // job on one whole card and inside the word on a rank
                (
                    Some(budget.p),
                    crate::kernels::schedule::rewinding_store_bytes(
                        true,
                        whole_on_one_card || rank_of_a_group,
                        budget.host_store,
                    ),
                    budget.move_pool,
                ),
                crate::kernels::schedule::LedgerShare {
                    card: budget.card,
                    cap: budget.cap,
                },
                // (a stage window only where the tier below is cut, and none where the
                // weights stream from disk: such a pass is submitted in pieces, ADR-0040,
                // and a staged pass is published whole; the tier then sinks and raises
                // idle seats alone), each row's set the program's where it reads a row apart
                (
                    disk_store.filter(|_| !weights_stream).map(|ask| ask.bytes),
                    stage_sets.as_deref(),
                ),
            )?;
            // (a pool with a host store is the table cut again over the card's extents and
            // the store; its frozen blocks stay on the card: a cached prefix is not spilled)
            let stored = cut.host_table.is_some();
            let mut table = cut.host_table.unwrap_or(map);
            let (keys, values, mut stage_window) = (cut.keys, cut.values, cut.stage);
            match disk_store {
                Some(ask) if !stored => eprintln!(
                    "tenta-backend-amd kv_disk_store asked={} slots=0 cut=\"the pool has no \
                         host store to lie below\"",
                    ask.bytes
                ),
                Some(ask) => {
                    // the table's deep slots, the tier's file and the queue that sinks and
                    // raises the store's own pages (the mixed engine's cut, `deep_store`)
                    if let Some(deep) = crate::kernels::deep_store::open_below(
                        &mut table,
                        (&keys, &values),
                        [
                            key_row.bytes(a_block) as u64,
                            value_row.bytes(a_block) as u64,
                        ],
                        ask,
                    )? {
                        let mut held = None;
                        // **the window makes one seat stageable** (decision 8): its passes
                        // read through the staged table (`kv_stage`)
                        if let Some(stage) = stage_window.take() {
                            let slots = stage.slots().min(table.deep_slots());
                            if slots > 0 {
                                kv_stage = Some(crate::kernels::schedule::kv_stage::KvStage::open(
                                    context,
                                    table.blocks_per_region(),
                                    stage.row_sets.clone(),
                                )?);
                                table.set_stage_window(slots).map_err(io::Error::other)?;
                            }
                            held = Some(stage);
                        }
                        transfer.hold_deep_store(deep, held);
                    }
                }
                None => {}
            }
            // a pool backed on demand hands out no block until one is backed
            table.limit_blocks(0).map_err(io::Error::other)?;
            (keys, values, Some(cut.ledger), Some(cut.extents), table)
        }
        None => {
            let mut key_cache = Vec::with_capacity(cache_layers.max(1));
            let mut value_cache = Vec::with_capacity(cache_layers.max(1));
            for _ in 0..cache_layers.max(1) {
                // **Each half through the one cache-half decision**, with its own row: the card's share
                // of it is decided and allocated in one call (`cache_arena`), off the plan's seam.
                for (cut, row, bytes) in [
                    (&mut key_cache, key_row, key_cache_bytes),
                    (&mut value_cache, value_row, value_cache_bytes),
                ] {
                    cut.push(
                        cache_arena(context, row, geometry, &map, blocks_on_the_card, bytes).map_err(
                            |error| {
                                io::Error::new(
                                    error.kind(),
                                    format!(
                                        "the key and value cache does not fit: a pool of {pool_blocks} blocks ({} of them on the card) behind {sequences} regions of {} positions, over {} layers, is {:.2} GiB, and this half of one layer is {:.2} MiB ({error}). A smaller pool is a declared budget (--kv-positions)",
                                        geometry.positions(),
                                        blocks_on_the_card.get(),
                                        cache_layers.max(1),
                                        whole as f64 / (1024.0 * 1024.0 * 1024.0),
                                        bytes as f64 / (1024.0 * 1024.0),
                                    ),
                                )
                            },
                        )?,
                    );
                }
            }
            (
                key_cache.into_iter().map(CacheArena::Split).collect(),
                value_cache.into_iter().map(CacheArena::Split).collect(),
                None,
                None,
                map,
            )
        }
    };
    Ok(DensePoolCut {
        fitted_from,
        fitted_to,
        block_table,
        key_cache,
        value_cache,
        pool_ledger,
        kv_extents,
        map,
        transfer,
        kv_stage,
        account_cap,
    })
}

/// **A sliced group's pool geometry** (ADR-0049 amendment of 2026-12-12, decision 6): `regions` regions of the served
/// window's `positions` in whole table blocks of `table_block` positions, a position `1/s` of a pool row of
/// `row_elements`, so a block's bytes are the sixteen rows the card holds of it and the table counts the table's blocks.
///
/// # Errors
///
/// A row the slices do not divide, or a geometry the cache refuses.
pub(crate) fn gemma4_sliced_geometry(
    regions: usize,
    positions: usize,
    row_elements: usize,
    table_block: usize,
) -> io::Result<tenta_cache::CacheGeometry> {
    let slices = table_block / KV_BLOCK_POSITIONS;
    if slices == 0 || !row_elements.is_multiple_of(slices) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a sliced Gemma 4 row its slices do not divide",
        ));
    }
    let blocks = positions.div_ceil(table_block).max(1);
    tenta_cache::CacheGeometry::new(
        blocks * table_block,
        regions.max(1),
        row_elements / slices,
        table_block,
    )
    .map_err(io::Error::other)
}

/// [`dense_geometry`] over a cache row of `row_elements`: the whole model's, or a card's share of
/// the key heads on a tensor-parallel group (ADR-0049 S24-7b). Positions, regions and blocks are
/// the same; a block holds the row the card caches.
pub(crate) fn dense_geometry_of(
    sequences: usize,
    cache_positions: usize,
    row_elements: usize,
) -> io::Result<CacheGeometry> {
    let blocks_per_region = cache_positions.div_ceil(KV_BLOCK_POSITIONS).max(1);
    CacheGeometry::new(
        blocks_per_region * KV_BLOCK_POSITIONS,
        sequences.max(1),
        row_elements,
        KV_BLOCK_POSITIONS,
    )
    .map_err(io::Error::other)
}

impl NativePrefillEngine {
    /// `weight_bytes` sizes the resident weight arena; the caller places projections in it.
    ///
    /// `rms_epsilon` is the model file's own — `AdmittedModel::rms_norm_epsilon` — and
    /// `feed_forward` is the width of its gate projection. There is no default and no fallback for
    /// either: an engine that chose one would be choosing a property of a model.
    pub fn new(
        weight_bytes: u64,
        layers: usize,
        rms_epsilon: f32,
        feed_forward: usize,
        shape: ProgramShape,
    ) -> io::Result<Self> {
        Self::with_cache(
            weight_bytes,
            layers,
            1,
            CACHE_POSITIONS,
            rms_epsilon,
            feed_forward,
            shape,
        )
    }

    /// A cache shaped for `sequences` streams of `cache_positions` each, which is what a batched
    /// step needs: one region per stream rather than one long region. Its pool holds every block of
    /// every region; [`Self::with_pooled_cache`] builds one that holds a declared budget.
    pub fn with_cache(
        weight_bytes: u64,
        layers: usize,
        sequences: usize,
        cache_positions: usize,
        rms_epsilon: f32,
        feed_forward: usize,
        shape: ProgramShape,
    ) -> io::Result<Self> {
        Self::with_pooled_cache(
            weight_bytes,
            layers,
            CacheExtent {
                regions: sequences,
                positions: cache_positions,
                pool: KvPoolSize::Whole,
            },
            // Every weight on the card, which is what these two constructors always cut: their
            // callers are the probes and conformance examples, which measure the card's own memory.
            WeightsOnCard::Whole,
            // And every block of the cache on the card: a `Whole` pool is not fitted, so there is no
            // fit for an allowance to widen, and `pool_blocks_of` ignores one on this ask.
            0,
            rms_epsilon,
            feed_forward,
            shape,
            // No disk tier: the probes measure a card that holds the model.
            None,
        )
    }

    /// **A cache whose regions share a pool** — every block, a declared budget, or as many blocks as
    /// the card holds ([`KvPoolSize`]). The key and value buffers of every layer are cut for the
    /// pool's blocks, not for `regions × window`: this is what makes the device
    /// memory a function of what is in flight. A claim the pool has no room for is refused by the
    /// block table (`CapacityRefusal::PoolExhausted`) before anything is written.
    // **Eight parameters since slice D2, and they stay flat**, as the mixed engine's `cut` keeps
    // its own: the host allowance joined the weight ask as the second placement input, and a
    // struct of them is a struct literal a caller can assemble with any answer in it.
    #[allow(clippy::too_many_arguments)]
    pub fn with_pooled_cache(
        weight_bytes: u64,
        layers: usize,
        extent: CacheExtent,
        // **Where the weights go**: the ask the mixed engine takes, decided against the card inside
        // this constructor once the working set is on it (`WeightsArena::arena_now`). `Fit` by
        // default on every served road, which on a card that holds the model is every byte on it.
        weights_on_card: WeightsOnCard,
        // **Host memory the key and value pool may spend on top of the card's** — the mixed
        // engine's `kv_in_host`, taken by the same decision (TF-P02-068 phase C item 2, slice D2).
        // Zero is every block on the card, which is what this engine's pool always was.
        kv_in_host: u64,
        rms_epsilon: f32,
        feed_forward: usize,
        shape: ProgramShape,
        // **The disk tier a host set on this load** (ADR-0040): the ask the weight decision reads
        // and what the placer needs to stream a run. `None` places the weights as every load
        // before ABI 15 did.
        streaming: Option<crate::kernels::tiers::StreamSetup>,
    ) -> io::Result<Self> {
        Self::with_pooled_cache_staged(
            weight_bytes,
            layers,
            extent,
            weights_on_card,
            kv_in_host,
            rms_epsilon,
            feed_forward,
            shape,
            streaming,
            None,
            None,
            None,
            crate::kernels::catalogue::CacheStreams::HALF,
        )
    }

    /// [`Self::with_pooled_cache`] as one pipeline stage of a model spanned across cards (ADR-0034
    /// group 23): the engine opens on the stage's card, holds the stage's layers and the tail of the
    /// arena, cuts the key and value cache for the stage's layers only, and a seam for the residual.
    #[allow(clippy::too_many_arguments)]
    pub fn with_pooled_cache_staged(
        weight_bytes: u64,
        layers: usize,
        extent: CacheExtent,
        // **Where the weights go**: the ask the mixed engine takes, decided against the card inside
        // this constructor once the working set is on it (`WeightsArena::arena_now`). `Fit` by
        // default on every served road, which on a card that holds the model is every byte on it.
        weights_on_card: WeightsOnCard,
        // **Host memory the key and value pool may spend on top of the card's** — the mixed
        // engine's `kv_in_host`, taken by the same decision (TF-P02-068 phase C item 2, slice D2).
        // Zero is every block on the card, which is what this engine's pool always was.
        kv_in_host: u64,
        rms_epsilon: f32,
        feed_forward: usize,
        shape: ProgramShape,
        // **The disk tier a host set on this load** (ADR-0040): the ask the weight decision reads
        // and what the placer needs to stream a run. `None` places the weights as every load
        // before ABI 15 did.
        streaming: Option<crate::kernels::tiers::StreamSetup>,
        stage: Option<super::stage::StageCut>,
        // **The card a whole model opens on** (ADR-0061 prerequisite P1): the context of the card
        // its load was begun on. `None` opens the selected card; a stage opens on its own
        // card and passes `None`.
        card: Option<crate::submit::NativeContext>,
        // **The one byte budget the pool is a grant of** (ABI 50), `None` for every other pool
        // kind: the pool's arenas are taken whole from the card's account before they are
        // allocated, so another workspace's account of the card sees them taken.
        budget: Option<DenseBudget>,
        // **The formats the key and value pools hold** (ABI 22's cache roles as the load resolved
        // them): half precision, or the FP8 cache on a model whole on its card (ADR-0050
        // amendment of 2026-11-27).
        streams: crate::kernels::catalogue::CacheStreams,
    ) -> io::Result<Self> {
        let CacheExtent {
            regions: sequences,
            positions: cache_positions,
            pool,
        } = extent;
        let ProgramShape {
            query_heads,
            hidden,
            kv_elements,
        } = shape;
        // Refused here rather than trusted, because every normalization of every layer divides by
        // the square root of a mean plus this number. A zero, a negative or a not-a-number would
        // produce a row of infinities or of not-a-numbers that no later stage would notice — the
        // failure mode `bielik/mod.rs` already demonstrated with `-inf` and nothing seeing it.
        if !rms_epsilon.is_finite() || rms_epsilon <= 0.0 {
            return Err(io::Error::other(format!(
                "the RMS epsilon a model declares has to be finite and positive, and this one is \
                 {rms_epsilon}"
            )));
        }
        let rms_epsilon_bits = rms_epsilon.to_bits();
        // The two buffers this width cuts are indexed by a kernel that takes the width from the
        // tensor, so a width that is not a whole number of the quantization block would leave the
        // last block of a row half-allocated and the kernel would still write it. Refused here, with
        // the number, rather than discovered as a page fault under load.
        if feed_forward == 0 || !feed_forward.is_multiple_of(256) || feed_forward > MAX_FEED_FORWARD
        {
            return Err(io::Error::other(format!(
                "a feed-forward width has to be a positive multiple of 256 and at most \
                 {MAX_FEED_FORWARD}, and this model declares {feed_forward}"
            )));
        }
        // **The one place the model and the emitted program have to agree.** The grids and the
        // scratch below follow the model's own head count; the kernel's group index does not,
        // because it is a shift and a mask baked in at emission. So a model the program cannot
        // answer for is refused here, with both numbers in the message, rather than dispatched into
        // a kernel that would address the wrong head and fold the result into an answer nobody
        // compares.
        if query_heads != ATTENTION_DECODE_PROGRAM_HEADS {
            return Err(io::Error::other(format!(
                "the decode attention program this engine emits is built for a query-head count \
                 of {ATTENTION_DECODE_PROGRAM_HEADS} — the group index is a shift and a mask fixed \
                 at emission — and this model declares {query_heads}"
            )));
        }
        // The same rule for the two dimensions the *prefill* attention multiplies into its address
        // arithmetic. Both are immediates in the emitted program, both are paired with it in
        // `kernel-forge`'s geometry table, and neither can follow a model the program was not built
        // for. A width that disagreed would address the wrong row of the query and fold the result
        // into an answer nobody compares.
        if hidden != HIDDEN || kv_elements != KV_ELEMENTS {
            return Err(io::Error::other(format!(
                "the prefill attention program this engine emits multiplies a width of {HIDDEN} \
                 and {KV_ELEMENTS} key-and-value elements into its addresses, and this model \
                 declares {hidden} and {kv_elements}"
            )));
        }
        // **One runner, shared with the mixed engine.** It opens the context, loads every program
        // of the one list, cuts the argument arena and creates the queue and its signal — all of
        // which stood here as a second copy until `TF-P02-055` step five.
        // **A stage opens on its own card**; a whole model on the selected one.
        let opened = match (stage.as_ref(), card) {
            (Some(cut), _) => super::qwen::DispatchRunner::open_unprobed_on(cut.context.clone())?,
            (None, Some(card)) => super::qwen::DispatchRunner::open_unprobed_on(card)?,
            (None, None) => super::qwen::DispatchRunner::open_unprobed()?,
        };
        if let Some(cut) = stage.as_ref()
            && (cut.total_layers != layers || streaming.is_some())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a pipeline stage is cut from the model's own layer count and streams nothing",
            ));
        }
        // What this engine holds of the arena, and how many layers' cache it cuts: the whole model,
        // or one stage's layers and the tail.
        let placed_bytes = stage
            .as_ref()
            .map_or(weight_bytes, |cut| cut.window.bytes());
        let window = stage.as_ref().map(|cut| cut.window.clone());
        let cache_layers = stage.as_ref().map_or(layers, |cut| cut.layers.len());
        let mut runner = opened;
        // **The second argument lane a chained greedy step publishes into** (ABI 44 group 41): a model whole on its
        // card chains its steps, and placement charges the lane there (`card_working_parts`)
        if stage.is_none() {
            runner.open_chain_lane()?;
        }
        let context = runner.context();
        // A diagnostic budget is measured from here: what this engine allocates from now on comes
        // off it. See [`KvPoolSize::FitBudget`].
        let started_with = budget_baseline(context, pool)?;
        // The attention kernel fetches one step of positions past the context it reads, so the
        // cache carries that much slack rather than the kernel carrying a branch.
        // One buffer per layer. A single allocation of the whole cache stalls partway through a
        // run once it passes about seven gigabytes, and a layer's own region is never near that.
        // The descriptor is built before anything is allocated, because everything that follows is
        // derived from it. `TF-P02-015` moved this here after the constant and a caller's literal
        // were allowed to disagree.
        // **A region is a whole number of blocks.** The kernels address a position as a block and
        // an offset inside it, so a region that ended part-way through a block would have its last
        // block shared with the next region — and the table that is meant to keep two regions apart
        // would be the thing that crossed them. Rounding up here costs at most one block a region
        // and is the only place the two shapes are reconciled.
        // **The cache streams and the heads this card attends** (ADR-0049 slice S24-7b), decided
        // before the geometry, whose row is the key heads the card caches: a card of a
        // tensor-parallel group whose cut splits attention caches its share alone, held to the
        // residency rule the host sized the group's pool by.
        // **The FP8 cache splits as half precision does** (ADR-0050 amendment of 2026-11-27, the
        // group's slice): a rank reads its share of the key heads through the share's FP8
        // programs, over a cache row of its own key heads.
        let group = stage.as_ref().and_then(|cut| cut.tensor);
        let facts = tensor::dense_facts(layers, query_heads, None);
        let narrow = streams.keeps_attention_whole();
        let split =
            group.is_some_and(|group| tensor::dense_cache_split(&facts, group.ranks(), narrow));
        let heads = tensor::dense_heads(&facts, group, split)?;
        if let Some(group) = group {
            tensor::admit_dense_attention_residency(&facts, group, narrow, split, heads)?;
        }
        let geometry = dense_geometry_of(sequences, cache_positions, heads.kv_elements())?;
        let bytes = DenseWorkingBytes::of(feed_forward, query_heads, &geometry, sequences)?;
        // **The identity permutation, written once.** Region `r` holds blocks
        // `r * blocks_per_region .. (r + 1) * blocks_per_region`, in order, which is exactly where
        // the linear addressing this replaces would have put them.
        //
        // **The map is the cache crate's; the buffer is this engine's.** Both engines wrote this
        // loop out — the identity permutation, the entry of slack, the `region * blocks + block
        // .min(..)` arithmetic — and `TF-P02-054` stage two adds a free list to it, stage three
        // sharing. Written twice each of those is a second place the rule can drift, and the drift
        // is two regions addressing one block. `BlockTable` holds the map beside the geometry that
        // decides its shape; `tenta_cache::capacity::tests` pins its bytes against the loop that
        // used to be here.
        // **A pool the size of today's allocation, and this is the second time it is wired.**
        //
        // The first time was withdrawn the same day. `row_for` covered four dispatch sites and I
        // wrote that four was all of them **without enumerating them**; a critic enumerated and
        // found `move_prefix` and `graft_span` addressing the same cache through
        // `CacheRow::bytes(geometry.region_base(...))` — the region's linear base in the pointer,
        // the second road this file's own `the_decode_dispatch_carries_no_second_copy_of_the_region`
        // forbids. The 3/3 seat run that had looked like proof was taken with no
        // `--share-prefixes`, so those paths never executed: **a green measurement over a path that
        // did not run is not evidence about that path.**
        //
        // What is different this time is not confidence, it is a list that was derived rather than
        // remembered. Every road is closed, each by its own test: `move_prefix` and `graft_span`
        // through `BlockTable::runs`, pinned both against the linear arithmetic they replaced and
        // on the dispatches they emit; `cache_spans` deleted with its last caller; `scan_cache` and
        // `cache_row_base` — and `read_cache_row`/`write_cache_row` through it — through
        // `BlockTable::position_elements`; and the dispatches through `row_for`, which maps before
        // it answers.
        //
        // The enumeration is repeatable, which is what makes it a list rather than a memory: no
        // `region_base`, `region_stride`, `cache_spans` or `geometry.offset` remains anywhere in
        // this file's production half, and `the_pooled_block_table_is_wired_and_no_second_road_
        // came_back` is that sweep. `block_run_elements` and `elements_with_slack` do remain, and
        // both are **sizes** rather than addresses.
        //
        // **The pool is every block, a declared budget, or what the card holds** ([`KvPoolSize`]).
        // It was always the whole product until `TF-P02-054` stage two, so no mapping could fail
        // and the memory never moved. With a smaller pool the buffers below are cut for the pool
        // alone, and a claim it has no room for is `CapacityRefusal::PoolExhausted` — refused
        // before any block is spent or any byte written.
        // **Everything that is not the key and value cache is allocated first**, so a pool fitted to
        // the card is sized from what is really left: the weights, the working buffers, the logits
        // and the rotary table are all on the card before the pool is decided.
        let token_ids = MemoryBuffer::allocate(context, bytes.token_ids, MemoryKind::DeviceData)?;
        let step_positions =
            MemoryBuffer::allocate(context, bytes.step_positions, MemoryKind::HostData)?;
        let attention_scratch =
            MemoryBuffer::allocate(context, bytes.attention_scratch, MemoryKind::DeviceData)?;
        let norm_weights = NormWeights::allocate(context)?;
        let working = Working::allocate(context, DenseWorkingBytes::widths(feed_forward))?;
        let normed_attention =
            MemoryBuffer::allocate(context, bytes.normed_attention, MemoryKind::DeviceData)?;
        let activated = MemoryBuffer::allocate(context, bytes.activated, MemoryKind::DeviceData)?;
        let rotary = RotaryTable::allocate(context, &geometry)?;
        let logits = MemoryBuffer::allocate(context, bytes.logits, MemoryKind::DeviceData)?;
        let batch_logits =
            MemoryBuffer::allocate(context, bytes.batch_logits, DECODE_LOGITS_RESIDENCE)?;
        // **The dense engine's cache is the plan's** (ABI 22): half precision, or the FP8 cache
        // whose rows are this engine's own (`CacheStreams::dense_rows`); `streams` was read before
        // the geometry.
        // **The weights are placed here, after the working set and before the pool** — the mixed
        // engine's order and its one fused call (TF-P02-068 phase C item 2).
        //
        // The arena was allocated in the middle of the working buffers, whole, in the card's own
        // memory, with no decision at all: `--vram-budget` bound the pool and not the weights, and
        // `bielik-11b` put 6 660 MiB on a card declared as 4 096. The fit needs what the card has
        // left once everything that is neither weights nor cache is on it, so the reading is taken
        // here, after the last working buffer; and the pool reading below is taken after this
        // arena, so the pool fits into what the weights left. `arena_now` decides and allocates in
        // one call, through this card's one placer, and no number crosses between the two.
        let weights = place_dense_weights(DenseWeightsAsk {
            context,
            streaming,
            window,
            bytes: placed_bytes,
            on_card: weights_on_card,
            started_with,
            pool,
            geometry,
            cache_layers,
            streams,
        })?;
        let DensePoolCut {
            fitted_from,
            fitted_to,
            block_table,
            key_cache,
            value_cache,
            pool_ledger,
            kv_extents,
            map,
            transfer,
            kv_stage,
            account_cap,
        } = cut_dense_pool(DensePoolAsk {
            context,
            geometry,
            pool,
            started_with,
            cache_layers,
            kv_in_host,
            streams,
            budget,
            whole_on_one_card: stage.is_none(),
            rank_of_a_group: stage.as_ref().is_some_and(|cut| cut.tensor.is_some()),
            weights_stream: weights.tiers().first_streamed_layer().is_some(),
            sequences,
            stage_sets: None,
            block_offset: BlockOffset::Bits32,
        })?;
        let sharded = stage.as_ref().is_some_and(|cut| cut.tensor.is_some());
        // **The seam**: the residual of a whole chunk, the widest pass this engine runs.
        let stage = match stage {
            Some(cut) => Some(super::stage::StagePort::open(
                context,
                cut.layers.clone(),
                cut.total_layers,
                &[CHUNK_TOKENS * HIDDEN * 4],
            )?),
            None => None,
        };
        let engine = Self {
            program: ProgramPart::Bielik(Box::new(BielikPart {
                token_ids,
                step_positions,
                attention_scratch,
                weights,
                norm_weights,
                working,
                normed_attention,
                activated,
                rotary,
                logits,
                batch_logits,
                resident: None,
                chained: std::collections::VecDeque::new(),
            })),
            stage,
            tensor: None,
            sharded,
            pipeline: None,
            pass_mode: None,
            rms_epsilon_bits,
            feed_forward,
            query_heads,
            heads,
            streams: 0,
            opened_with: context.opened_with(),
            weight_bytes: placed_bytes,
            block_table,
            tiled_table: None,
            pool: tenta_pool_runtime::SeatPool::cut(
                tenta_cache::kv_table::KvTable::Whole(map),
                kv_extents,
                sequences,
                account_cap,
                &crate::kernels::schedule::arena_geometry(&key_cache, &value_cache, kv_extents),
            ),
            fitted_from,
            pool_asked: pool,
            fitted_to,
            key_cache,
            cache: streams,
            value_cache,
            tokens: 0,
            dispatch_count: 0,
            omission: StageOmission::default(),
            lone_decode_row: false,
            packed_runs: Vec::new(),
            rehearse_next: false,
            parked: Vec::new(),
            transfer,
            kv_stage,
            importing: None,
            moving_seats: Vec::new(),
            parked_limit: 0,
            runner,
            geometry,
            sequences,
            active_sequence: Seat::admitted(0),
            pool_ledger,
        };
        let mut engine = engine;
        engine.back_the_whole_pool()?;
        Ok(engine)
    }

    /// **Backs every extent of a stage's or a rank's pool under the one byte budget** (nothing
    /// for a pool cut at its size, and nothing for a model whole on its card, which backs on
    /// demand: [`Self::back_on_demand`]): the shared backing over this engine's arenas
    /// ([`tenta_pool_runtime::back_kv`]), so the table hands out every block it was cut for. The
    /// range was cut to what `P` pays for ([`dense_budget_blocks`]); a backing that still ends
    /// short (the card's account holds another workspace's grants, or the card refused a map)
    /// refuses the load by name: the cards of a span and of a group keep their backing alike, so
    /// none of them backs on demand.
    fn back_the_whole_pool(&mut self) -> io::Result<()> {
        if self.pool.extents.is_none() || self.whole_on_one_card() {
            return Ok(());
        }
        // (the card's blocks: a table cut over a host store spans the store's slots too)
        let blocks = self.pool.extents.map_or(0, |extents| extents.pool_blocks);
        let backing =
            tenta_pool_runtime::back_kv(&mut crate::kernels::schedule::AmdPoolHost(self), blocks)?;
        if backing == tenta_pool_runtime::Backing::Backed {
            return Ok(());
        }
        Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "tenta-backend-amd one_budget refused: the dense pool's {blocks} blocks are past \
                 what the card's one byte budget gives this model: {backing:?}"
            ),
        ))
    }

    /// Places one blob in the resident weight arena. The arena records what landed, and every
    /// address a dispatch later reads from is checked against that record — see
    /// `mod resident_weights`. There used to be a `weight_va` beside this that handed out an
    /// unguarded base-plus-offset to anyone who asked; it had no caller, and a boundary with a
    /// second ungated exit would be the rotary hole again.
    ///
    /// # Errors
    ///
    /// Bytes written into Gemma 4's arena once its program is resident: its `Q4_0` planes are laid out interleaved then
    /// (`gemma4::interleave_planes`), and the file's row-major rows would land where the products read interleaved ones.
    pub fn load_weights(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        if matches!(&self.program, ProgramPart::Gemma4(part) if part.engine.is_some()) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "Gemma 4's weights are written before its program is made: its planes are laid out then",
            ));
        }
        self.program.weights_mut().write(offset, bytes)
    }

    /// **Stages layer `index` before the plan being built names it** (ADR-0040): a no-op for a
    /// layer no disk tier streams; otherwise, when its slot is still named by this plan, the plan
    /// so far is submitted and waited on first, and then the layer is read, verified leaf by leaf
    /// and copied into its slot. Answers the time any submission it made took; `dispatched` counts
    /// what was submitted, for `dispatch_count`.
    fn stage_layer(
        &mut self,
        index: usize,
        plan: &mut Vec<Dispatch>,
        dispatched: &mut usize,
    ) -> io::Result<Duration> {
        if !self.program.weights().tiers().streams_layer(index) {
            return Ok(Duration::ZERO);
        }
        let mut elapsed = Duration::ZERO;
        if self.program.weights().tiers().needs_flush(index) {
            *dispatched += plan.len();
            elapsed = self.submit_streamed(plan)?;
            plan.clear();
        }
        self.program.weights_mut().tiers_mut().stage(index)?;
        Ok(elapsed)
    }

    /// **Submits a plan that may name staging slots, and releases them only once it is seen to
    /// complete** (ADR-0040): the runner waits on the plan's completion signal before it answers,
    /// so a slot is rewritten only after the submission that read it has been observed done. A
    /// submission that fails leaves its slots named, and the next pass refuses.
    fn submit_streamed(&mut self, plan: &[Dispatch]) -> io::Result<Duration> {
        self.program.weights_mut().tiers_mut().submitting();
        let elapsed = self.submit(plan)?;
        self.program.weights_mut().tiers_mut().completed();
        Ok(elapsed)
    }

    /// Bytes of the weight arena a disk tier streams, what its staging slots take of host memory,
    /// what its spill file takes on disk, and the first streamed layer — the operator's figures.
    #[must_use]
    pub fn weight_tiers(&self) -> (u64, u64, u64, Option<usize>) {
        let tiers = self.program.weights().tiers();
        (
            tiers.streamed_bytes(),
            tiers.staging_bytes(),
            tiers.spill_bytes(),
            tiers.first_streamed_layer(),
        )
    }

    /// Writes the chunk's hidden state.
    ///
    /// It does **not** write the rotary coefficients, though it used to say it did and used to take
    /// the two arguments that would determine them — a first position and a frequency base — and
    /// drop both on the floor. Every caller passed a real, varying position and the model's base,
    /// so every caller believed they mattered; the parameters are gone rather than silently
    /// ignored. The coefficients come from `build_rotary_table`, and `rotary_stage` only picks the
    /// slice of that table `run`'s own `first_position` starts at. A chunk loaded here and run
    /// without that table now refuses — see `mod rotary` — because for a long time it did not.
    pub fn load_chunk(&mut self, values: &[f32]) -> io::Result<()> {
        if values.is_empty()
            || !values.len().is_multiple_of(HIDDEN)
            || values.len() / HIDDEN > CHUNK_TOKENS
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a prefill chunk holds between one and CHUNK_TOKENS whole hidden states",
            ));
        }
        self.tokens = values.len() / HIDDEN;
        if !self.tokens.is_multiple_of(16) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a prefill chunk holds a whole number of sixteen-token groups",
            ));
        }
        let mut raw = Vec::with_capacity(values.len() * 4);
        for value in values {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        self.program.bielik_mut()?.working.hidden.write(0, &raw)?;
        Ok(())
    }

    /// Packs every layer's two normalization weights, in layer order. Each layer reads its own,
    /// which a single shared pair would silently get wrong for every layer but the first.
    /// Expands the chunk's tokens straight into the hidden state from the resident embedding
    /// table. Doing this on the device is what keeps the card busy between chunks: expanding a
    /// 256-token chunk on the host leaves it idle for a fifth of a chunk's own time.
    pub fn embed_tokens(&mut self, tokens: &[u32]) -> io::Result<Duration> {
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let (table_offset, row_bytes) = (resident.embedding_offset, resident.embedding_row_bytes);
        self.program.bielik_mut()?.resident = Some(resident);
        self.embed_tokens_with(tokens, table_offset, row_bytes)
    }

    pub fn embed_tokens_with(
        &mut self,
        tokens: &[u32],
        table_offset: u64,
        row_bytes: usize,
    ) -> io::Result<Duration> {
        if tokens.is_empty() || tokens.len() > CHUNK_TOKENS || !tokens.len().is_multiple_of(16) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "an embedded chunk holds a whole number of sixteen-token groups",
            ));
        }
        let mut raw = Vec::with_capacity(tokens.len() * 4);
        for token in tokens {
            raw.extend_from_slice(&token.to_le_bytes());
        }
        self.program.bielik_mut()?.token_ids.write(0, &raw)?;
        self.tokens = tokens.len();
        let table_va = self.program.bielik()?.weights.region(table_offset)?;
        let arguments = vec![
            (0, self.program.bielik()?.working.hidden.va()),
            (8, table_va),
            (16, self.program.bielik()?.token_ids.va()),
            (32, (HIDDEN / 256) as u64),
            (36, row_bytes as u64),
        ];
        let plan = [Dispatch {
            program: Program::EmbedGather,
            workgroups: tokens.len() as u32,
            barrier: true,
            arguments,
        }];
        self.submit(&plan)
    }

    /// Builds the rotary coefficients for every position the cache reserves, once.
    ///
    /// **Until this has run, every path that rotates refuses.** The table's buffers are private to
    /// `mod rotary` and their addresses come out of one function that names the refusal, so a
    /// caller who forgets this gets an error naming the missing table rather than a query and a key
    /// multiplied to zero. Three probes in `examples/` were living in that second state.
    pub fn build_rotary_table(&mut self, frequency_base: f32) -> io::Result<()> {
        self.program
            .bielik_mut()?
            .rotary
            .build(frequency_base, &self.geometry)
    }

    /// **Rotates one token's key elements by `at`, and answers what came back.**
    ///
    /// A probe, and it is here rather than in an example because the rotation is a dispatch and the
    /// buffers a dispatch reads are private to this module. It exists to answer one question with a
    /// measurement instead of an argument: *does rotating a key by `p` and then by `q - p` give the
    /// same bytes as rotating it by `q`?*
    ///
    /// That question is the first of the two obstacles to reusing a piece of a prompt that is not a
    /// prefix. The second — a token's key and value above the first layer depending on the whole
    /// context before it — is a property of causal attention and has no exact answer at all. This
    /// one might, because rotation composes.
    ///
    /// It writes through the same `Program::RotaryBatched` dispatch the prefill uses, at the same table
    /// offset, so what it measures is the rotation this engine actually performs.
    pub fn rotate_probe(&mut self, values: &[f32], at: u32) -> io::Result<Vec<f32>> {
        self.refuse_a_share_row()?;
        if values.len() != KV_ELEMENTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a rotation probe covers exactly one token's key elements",
            ));
        }
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        self.program
            .bielik_mut()?
            .working
            .key_stage
            .write(0, &bytes)?;
        let plan = [self.rotary_stage(
            self.program.bielik()?.working.key_stage.va(),
            KV_ELEMENTS,
            1,
            at,
        )?];
        self.submit(&plan)?;
        Self::read_f32(&self.program.bielik()?.working.key_stage, KV_ELEMENTS)
    }

    /// How many layers the resident model has, and how wide its vocabulary is. Zero before
    /// [`Self::make_resident`], which is the only state in which a caller can ask and get nothing.
    ///
    /// **Zero is a latent trap and is named as one.** `Session::over` calls `make_resident` before
    /// it returns, so no `Session` can see it; a future constructor that forgot to would turn any
    /// `for _ in 0..layers()` into a silent no-op. `Session::narrow_cache_rows` refuses on it for
    /// exactly that reason, and it is the only loop in this tree shaped that way.
    #[must_use]
    pub fn layers(&self) -> usize {
        self.program.layers().unwrap_or(0)
    }

    #[must_use]
    pub fn vocabulary(&self) -> usize {
        self.program.vocabulary().unwrap_or(0)
    }

    /// **One prompt chunk, on the seat this engine has selected, answering the last row.**
    ///
    /// The counterpart of `schedule::ScheduleEngine::prefill_span`, which has always been in this
    /// crate; the dense reading of the same loop lived in the binary instead, because the binary
    /// owned the dense construction too. ADR-0034 moves the construction here, so the loop it
    /// drives comes with it.
    ///
    /// The prompt is walked on the device's own chunk grid: `CHUNK_TOKENS` wide, never narrower
    /// than `HEAD_TOKENS`, rounded to a power of two. A chunk wider than what is left is filled
    /// with repeats of the chunk's last token, which is safe because attention is causal — no
    /// padded position can reach a position inside the prompt. `base` is the position the **first**
    /// token of `tokens` occupies, so a continuation rotates and places its cache rows where the
    /// model will read them.
    ///
    /// The head runs only when the caller says this chunk decides a token: reading the whole
    /// vocabulary back costs a walk of it across the bus, and a chunk in the middle of a prompt
    /// decides nothing.
    ///
    /// **What it deliberately does not do.** It does not narrow the cache rows it wrote. That is a
    /// host-side probe behind `TF_CACHE_NVFP4` which re-encodes each written row through the
    /// serving crate's NVFP4 codec, and a backend may not reach the serving crate. A caller that
    /// wants the probe runs it itself, as the binary's own session does.
    pub fn prefill_span(
        &mut self,
        tokens: &[u32],
        base: usize,
        decide_next_token: bool,
    ) -> io::Result<(Option<Vec<f32>>, Duration)> {
        let Some(last) = tokens.len().checked_sub(1) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a prefill chunk covers at least one position",
            ));
        };
        if self.runs_gemma4() {
            return self.gemma4_prefill_span(tokens, base, decide_next_token);
        }
        let vocabulary = self.vocabulary();
        if tokens.iter().any(|token| *token as usize >= vocabulary) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a prompt token is outside the vocabulary",
            ));
        }
        // every chunk below is at most one chunk wide
        self.admit_sharded_pass(super::working::CHUNK_TOKENS)?;
        self.admit_unfrozen(self.active_sequence.index(), base)?;
        // **A prompt of several chunks holds its whole reach to the room before its first chunk**
        // (the ordinary `BUSY` contract, `plugin::error`); one chunk's own mapping refuses before it
        // writes. On a pool with a host store the room is made for the whole reach here too (the
        // write's word and the card's room, as the mixed engine's prompt word asks them before
        // its first pass), so a wait for a spill or a fill is a refusal without effect
        if tokens.len() > super::working::CHUNK_TOKENS {
            let reach = dense_prompt_reach(tokens.len());
            self.room_for_reach(self.active_sequence.index(), base, reach)?;
        }
        let mut elapsed = Duration::ZERO;
        let mut row = None;
        let mut first = 0_usize;
        // the chunks written so far: a failure after one is no refusal without effect
        let mut written = 0_usize;
        while first < tokens.len() {
            let width = super::working::CHUNK_TOKENS
                .min(tokens.len() - first)
                .max(HEAD_TOKENS);
            let width = width
                .next_power_of_two()
                .clamp(HEAD_TOKENS, super::working::CHUNK_TOKENS);
            let mut slice = Vec::with_capacity(width);
            for index in 0..width {
                let at = (first + index).min(last);
                slice.push(*tokens.get(at).ok_or_else(|| {
                    io::Error::other("a prompt index left the chunk it was taken from")
                })?);
            }
            let at = u32::try_from(base + first).map_err(|_| {
                io::Error::other("a prompt position exceeds what the device can name")
            })?;
            // (the chunk's blocks the card's, its room made and its row mapped before its first
            // dispatch; nothing on a pool without a store)
            let chunk = self
                .ready_rows(&[(self.active_sequence, base + first, base + first + width)])
                .and_then(|()| {
                    if self.is_first_stage() {
                        self.embed_tokens(&slice)
                    } else {
                        self.import_rows(width)
                    }
                })
                .and_then(|embedded| Ok(embedded + self.run(at)?));
            elapsed += match chunk {
                Ok(time) => {
                    // the chunk's pass ran: a rise of its seat is owed no more step
                    self.pool.note_stepped(&[self.active_sequence.index()]);
                    time
                }
                Err(error) if written > 0 => {
                    return Err(io::Error::other(
                        crate::kernels::schedule::PromptPassesWritten {
                            passes: written,
                            cause: error,
                        },
                    ));
                }
                Err(error) => return Err(error),
            };
            written += 1;
            if decide_next_token && self.is_last_stage() && first + width > last {
                let started = Instant::now();
                row = Some(self.run_output_head_logits(last - first)?);
                elapsed += started.elapsed();
            }
            first += width;
        }
        Ok((row, elapsed))
    }

    /// **Whether this engine packs the prompt chunks of several seats into one pass** (TF-P02-100,
    /// ADR-0058): a whole model on one card — no pipeline stage, no pipelined pair, no
    /// tensor-parallel group — with no timing probe omitting a stage or keeping a weight stream.
    #[must_use]
    pub fn packs_prompts(&self) -> bool {
        self.stage.is_none()
            && self.tensor.is_none()
            && !self.is_pipelined()
            && self.omission == StageOmission::default()
            && self.program.batched()
    }

    /// **Several seats' prompt chunks as one packed pass** (TF-P02-100, ADR-0058), each chunk
    /// `(seat, tokens, base, decides)` one of at most [`HEAD_TOKENS`] tokens — a pass of this engine
    /// is never narrower than its head tile, so a run is that wide — and the row of each deciding
    /// chunk's last position read into the next of `rows`.
    ///
    /// Every chunk is admitted as [`Self::prefill_span`] admits it — its tokens inside the
    /// vocabulary, its padded positions inside the cache, no frozen block written — and the seats
    /// are distinct, before anything moves. Each run is padded with its own last token; the
    /// embedding, the norms, the products and the activation run over the whole pass, row by row,
    /// and each run's rotary, cache append and prompt attention run that chunk's own dispatches
    /// through its own seat's row; each deciding run's head reads its own last tile, as its own pass
    /// reads its last tile.
    pub fn prefill_packed(
        &mut self,
        chunks: &[(Seat, &[u32], usize, bool)],
        rows: &mut [&mut [f32]],
    ) -> io::Result<Duration> {
        if !self.packs_prompts() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this engine does not pack prompt chunks of several seats into one pass",
            ));
        }
        let vocabulary = self.vocabulary();
        let deciding = chunks.iter().filter(|(_, _, _, decides)| *decides).count();
        if chunks.is_empty()
            || chunks.len() * HEAD_TOKENS > super::working::CHUNK_TOKENS
            || rows.len() != deciding
            || rows.iter().any(|row| row.len() != vocabulary)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a packed prompt pass of more runs than one pass holds, or destinations that are \
                 not one vocabulary per deciding chunk",
            ));
        }
        let mut runs = Vec::with_capacity(chunks.len());
        let mut padded: Vec<u32> = Vec::with_capacity(chunks.len() * HEAD_TOKENS);
        for (index, (seat, tokens, base, _)) in chunks.iter().enumerate() {
            if tokens.len() < 2
                || tokens.len() > HEAD_TOKENS
                || tokens.iter().any(|token| *token as usize >= vocabulary)
                || chunks[..index]
                    .iter()
                    .any(|(other, ..)| other.index() == seat.index())
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a packed prompt chunk of fewer than two or more than a head tile of tokens, \
                     a token outside the vocabulary, or a seat named twice",
                ));
            }
            self.admit_unfrozen(seat.index(), *base)?;
            if let Err(refusal) = self.geometry.span(*base, HEAD_TOKENS) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("a packed chunk at {base}: {refusal}"),
                ));
            }
            let last = tokens.len() - 1;
            runs.push((*seat, *base, padded.len(), HEAD_TOKENS));
            padded.extend((0..HEAD_TOKENS).map(|at| tokens[at.min(last)]));
        }
        // every run's blocks the card's, its room made and its row mapped, before any dispatch
        let ready: Vec<(Seat, usize, usize)> = runs
            .iter()
            .map(|&(seat, base, _, width)| (seat, base, base + width))
            .collect();
        self.ready_rows(&ready)?;
        let mut elapsed = self.embed_tokens(&padded)?;
        self.packed_runs = runs.clone();
        let ran = self.run(0);
        self.packed_runs.clear();
        elapsed += ran?;
        // the pass ran: a rise of its seats is owed no more step
        let stepped: Vec<usize> = ready.iter().map(|(seat, ..)| seat.index()).collect();
        self.pool.note_stepped(&stepped);
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let answered =
            self.prefill_packed_with(&resident.output_norm, resident.head, &runs, chunks, rows);
        self.program.bielik_mut()?.resident = Some(resident);
        answered.map(|heads| elapsed + heads)
    }

    /// The heads of [`Self::prefill_packed`]'s deciding runs, from the explicit output norm and
    /// head: each deciding run's row read from its own last position, within its own tile, into
    /// the next of `rows`.
    fn prefill_packed_with(
        &mut self,
        output_norm: &[f32],
        head: Plane,
        runs: &[(Seat, usize, usize, usize)],
        chunks: &[(Seat, &[u32], usize, bool)],
        rows: &mut [&mut [f32]],
    ) -> io::Result<Duration> {
        let mut elapsed = Duration::ZERO;
        let mut next = 0;
        for ((_, _, start, width), (_, tokens, _, decides)) in runs.iter().zip(chunks) {
            if !*decides {
                continue;
            }
            let started = Instant::now();
            let values = self
                .run_output_head_dispatch_at(
                    output_norm,
                    head,
                    start + tokens.len() - 1,
                    start + width,
                )
                .and_then(|_| {
                    let values =
                        self.read_logits_row(&self.program.bielik()?.batch_logits, 0, head.rows)?;
                    self.confirm_selection(
                        0,
                        ScannedRow::new(&self.program.bielik()?.batch_logits, 0, head.rows),
                        &values,
                    )?;
                    Ok(values)
                })?;
            elapsed += started.elapsed();
            let into = rows
                .get_mut(next)
                .ok_or_else(|| io::Error::other("a packed pass's destinations ran out"))?;
            into.copy_from_slice(&values);
            next += 1;
        }
        Ok(elapsed)
    }

    /// One decode step on the selected seat, answering the whole vocabulary's logits.
    ///
    /// The same relationship to [`Self::decode_step_logits`] that
    /// `schedule::ScheduleEngine::decode_logits` has to its own step: a name the serving path uses,
    /// and no second body.
    pub fn decode_logits(&mut self, token: u32, position: u32) -> io::Result<(Vec<f32>, Duration)> {
        self.decode_step_logits(token, position)
    }

    /// **Makes a model resident in this engine**, which is what every decode entry point below
    /// reads instead of taking five arguments.
    ///
    /// One call, at open. Refuses a second: a resident description is what the weights already
    /// loaded describe, so replacing it would leave the engine running one model over another
    /// model's arena.
    ///
    /// **What this refusal does and does not close, because a critic measured both.** It is the
    /// only door that *sets* the description, and the only caller in the tree is `Session::over`,
    /// once — so the refusal is unreachable today and untested. It also does not, by itself, keep
    /// the engine running one model: [`Self::load_norm_weights`] is the thing `make_resident`
    /// actually does with weights and it takes its own guard now, while the nine `_with` entry
    /// points deliberately run whatever plans a caller carries. Those are for the differential
    /// examples, which own no model; a caller that hands a resident engine somebody else's plans
    /// gets what it asked for, and this refusal was never the thing standing in its way.
    pub fn make_resident(&mut self, resident: ResidentLayout) -> io::Result<()> {
        if self.program.bielik()?.resident.is_some() {
            return Err(io::Error::other(
                "this engine already runs a resident model, and a second description would name \
                 layers the loaded weights do not hold",
            ));
        }
        self.load_norm_weights(&resident.layers)?;
        self.program.bielik_mut()?.resident = Some(resident);
        Ok(())
    }

    /// **Refuses to rewrite the norm table of an engine that already has a resident model.**
    ///
    /// This is what `make_resident` does with weights, and it stayed public and unguarded when that
    /// refusal was added — so the one thing the refusal was written to prevent could still be done
    /// through the door beside it. A critic found the gap the same day.
    pub fn load_norm_weights(&mut self, layers: &[LayerPlan]) -> io::Result<()> {
        if self.program.bielik()?.resident.is_some() {
            return Err(io::Error::other(
                "this engine already runs a resident model, so rewriting its norm table would \
                 leave the description and the weights describing different models",
            ));
        }
        if layers.is_empty() || layers.len() > MAX_LAYERS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a run holds between one and MAX_LAYERS layers",
            ));
        }
        let mut raw = Vec::with_capacity(layers.len() * 2 * HIDDEN * 4);
        for layer in layers {
            if layer.attention_norm.len() != HIDDEN || layer.feed_forward_norm.len() != HIDDEN {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "normalization weights must both be one model width wide",
                ));
            }
            for value in layer
                .attention_norm
                .iter()
                .chain(layer.feed_forward_norm.iter())
            {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        self.program
            .bielik_mut()?
            .norm_weights
            .load(&raw, layers.len())
    }

    /// The argument block for one dispatch, cleared before it is filled.
    ///
    /// **The clearing is the point, and it was missing.** The arena is reused across submissions, so
    /// a field a caller leaves alone holds whatever the dispatch that had that slot last wrote there.
    /// The `Q4_K` matrix product reads a group shift at byte `120` and applies it to the weight
    /// row stride with `s_lshl_b32`; this path never wrote that byte, so the stride was shifted by
    /// whatever the previous occupant of the slot happened to leave — usually zero, occasionally a
    /// value that put the weight read far outside every mapping this process owns.
    ///
    /// That is the intermittent stop this backend has carried for months. It is a page fault, the
    /// faulting wave never retires, the queue stops behind it, the firmware scheduler then cannot
    /// remove the queue and the driver resets the card. Writing the named words over a cleared block
    /// removes the whole class rather than the one field, because the same mistake had already been
    /// made twice before with other kernels.
    fn read_f32(buffer: &MemoryBuffer, count: usize) -> io::Result<Vec<f32>> {
        let mut values = vec![0.0f32; count];
        for (index, slot) in values.iter_mut().enumerate() {
            *slot = f32::from_bits(buffer.read_u32_volatile(index * 4)?);
        }
        Ok(values)
    }

    pub fn read_hidden(&self) -> io::Result<Vec<f32>> {
        Self::read_f32(&self.program.bielik()?.working.hidden, self.tokens * HIDDEN)
    }

    pub fn read_normed(&self) -> io::Result<Vec<f32>> {
        Self::read_f32(&self.program.bielik()?.working.normed, self.tokens * HIDDEN)
    }

    /// The attention block's normalization keeps its own buffer, so a stage check can read the
    /// exact activation the projections consumed rather than the feed-forward one that follows.
    pub fn read_normed_attention(&self) -> io::Result<Vec<f32>> {
        Self::read_f32(
            &self.program.bielik()?.normed_attention,
            self.tokens * HIDDEN,
        )
    }

    pub fn read_query(&self) -> io::Result<Vec<f32>> {
        Self::read_f32(&self.program.bielik()?.working.query, self.tokens * HIDDEN)
    }

    pub fn read_key(&self) -> io::Result<Vec<f32>> {
        Self::read_f32(
            &self.program.bielik()?.working.key_stage,
            self.tokens * KV_ELEMENTS,
        )
    }

    pub fn read_attention(&self) -> io::Result<Vec<f32>> {
        Self::read_f32(
            &self.program.bielik()?.working.attended,
            self.tokens * HIDDEN,
        )
    }

    /// The gated activation of a **decode** step, in single precision.
    ///
    /// `Program::GatedSiluQ8` — the decode path's activation — writes this buffer. The prefill path's
    /// `Program::SiluHalf` writes the half-precision tile the contraction reads instead, so after a
    /// prefill this buffer holds whatever it held before. `TF-P02-031` found that out by reading it
    /// after a prefill and getting a vector of zeros whose maximum error was exactly the reference's
    /// own scale. [`Self::read_activated_half`] is the one to ask after a prefill.
    pub fn read_activated(&self) -> io::Result<Vec<f32>> {
        Self::read_f32(
            &self.program.bielik()?.activated,
            self.tokens * self.feed_forward,
        )
    }

    /// The gated activation of a **prefill** chunk, converted from the half-precision tile the
    /// contraction reads.
    ///
    /// The conversion is `kernels::gemm::half_value`, the same decoder every other reader of a
    /// half-precision buffer in this backend uses — including the one that refuses to turn a
    /// saturated exponent into a finite number, which is what keeps a comparison against this from
    /// passing on a value that is not one.
    pub fn read_activated_half(&self) -> io::Result<Vec<f32>> {
        let count = self.tokens * self.feed_forward;
        let mut values = Vec::with_capacity(count);
        for index in 0..count.div_ceil(2) {
            let word = self
                .program
                .bielik()?
                .working
                .half_feed
                .read_u32_volatile(index * 4)?;
            for half in [word as u16, (word >> 16) as u16] {
                if values.len() < count {
                    values.push(crate::kernels::gemm::half_value(half));
                }
            }
        }
        Ok(values)
    }

    /// **The four buffers a layer checkpoint needed and this engine did not hand out.**
    ///
    /// `TF-P02-031`'s rule is that a checkpoint is taken through *the kernels serving uses*, and that
    /// if a stage cannot be read without a new entry into this engine, the entry is added here rather
    /// than a second engine written beside it. These are those entries. Nothing else about the engine
    /// changes: each returns the contents of a buffer a stage already wrote, in the same shape
    /// `read_query` and the rest already return theirs.
    ///
    /// The alternative was the one this tree is removing — a second implementation of the same
    /// arithmetic, which agreed with the first until it did not and answered `-inf` with nothing
    /// noticing.
    pub fn read_value(&self) -> io::Result<Vec<f32>> {
        Self::read_f32(
            &self.program.bielik()?.working.value_stage,
            self.tokens * KV_ELEMENTS,
        )
    }

    /// The attention output projection, before the residual is added to it.
    pub fn read_projected(&self) -> io::Result<Vec<f32>> {
        Self::read_f32(
            &self.program.bielik()?.working.projected,
            self.tokens * HIDDEN,
        )
    }

    /// The feed-forward gate projection, before the activation consumes it.
    pub fn read_gate(&self) -> io::Result<Vec<f32>> {
        Self::read_f32(
            &self.program.bielik()?.working.feed_a,
            self.tokens * self.feed_forward,
        )
    }

    /// The feed-forward up projection, beside the gate.
    pub fn read_up(&self) -> io::Result<Vec<f32>> {
        Self::read_f32(
            &self.program.bielik()?.working.feed_b,
            self.tokens * self.feed_forward,
        )
    }

    /// Builds and submits every stage of `layers` over the resident chunk, and returns the wall
    /// time of the submission.
    pub fn run(&mut self, first_position: u32) -> io::Result<Duration> {
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let outcome = self.run_with(&resident.layers, first_position);
        self.program.bielik_mut()?.resident = Some(resident);
        outcome
    }

    /// **The same pass over layer plans the caller carries**, for a caller that has not made a
    /// model resident — every differential example under `examples/` builds its own plans and
    /// compares one stage, and none of them owns a model. `run` is the resident road and this is
    /// the explicit one; they share every line below.
    pub fn run_with(&mut self, layers: &[LayerPlan], first_position: u32) -> io::Result<Duration> {
        // **A packed prompt pass's runs** (TF-P02-100), each a chunk of its own seat's prompt at
        // its own rows; empty for every other pass.
        let runs = std::mem::take(&mut self.packed_runs);
        for (_, first, _, width) in &runs {
            if let Err(refusal) = self.geometry.span(*first, *width) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("a packed chunk of {width} at {first}: {refusal}"),
                ));
            }
        }
        // The chunk appends its tokens to the cache, so its last position has to be inside it. The
        // same rule as the one a step is held to, at the other end of the same buffer.
        // Every position the chunk will write is proved to be inside the cache, from the
        // descriptor, before a single dispatch is built. The refusal names the chunk as well as the
        // position, because "a chunk of 256 at 16 300" is what a caller has to fix.
        // (a packed pass's runs were each held to it above)
        if let Some(refusal) = runs
            .is_empty()
            .then(|| {
                self.geometry
                    .span(first_position as usize, self.tokens)
                    .err()
            })
            .flatten()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a chunk of {} at {first_position}: {refusal}", self.tokens),
            ));
        }
        if self.tokens == 0 || layers.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a prefill run needs a resident chunk and at least one layer",
            ));
        }
        let tokens = self.tokens;
        // **A card that holds its shards alone runs every pass tensor-parallel** (ADR-0049 slice
        // S24-5): a pipelined pass or a wider one is refused before anything is built.
        self.admit_sharded_pass(tokens)?;
        // **A pipeline stage runs its own layers** (ADR-0034 group 23): the plans are sliced to
        // them, and the norm table, which holds every layer of the model, is read at the global one.
        let base = self.stage.as_ref().map_or(0, |port| port.layers().start);
        let layers = match self.stage.as_ref() {
            Some(port) => port.slice(layers)?,
            None => layers,
        };
        // **A pipelined prompt runs a range of the layers of a whole-model engine**: the norm table
        // and the cache are the whole model's, so the layers are numbered from the model's first.
        let mode = self.take_pass_mode();
        let (base, layers, id_base) = match mode.as_ref() {
            Some(mode) => (
                mode.range.start,
                layers.get(mode.range.clone()).ok_or_else(|| {
                    io::Error::other("a pipelined pass names layers the model does not have")
                })?,
                mode.range.start,
            ),
            None => (base, layers, 0),
        };
        let mut plan: Vec<Dispatch> = Vec::with_capacity(layers.len() * 20);
        if let Some((source, _)) = mode.as_ref().and_then(|mode| mode.import) {
            plan.push(self.seam_import(source, tokens)?);
        }
        let inverse = (1.0f32 / HIDDEN as f32).to_bits() as u64;
        let epsilon = u64::from(self.rms_epsilon_bits);
        let norm_va = self
            .program
            .bielik()?
            .norm_weights
            .base(base + layers.len())?;
        let vas = Vas {
            hidden: self.program.bielik()?.working.hidden.va(),
            normed: self.program.bielik()?.working.normed.va(),
            normed_attention: self.program.bielik()?.normed_attention.va(),
            half_hidden: self.program.bielik()?.working.half_hidden.va(),
            half_feed: self.program.bielik()?.working.half_feed.va(),
            query: self.program.bielik()?.working.query.va(),
            key: self.program.bielik()?.working.key_stage.va(),
            value: self.program.bielik()?.working.value_stage.va(),
            attention: self.program.bielik()?.working.attended.va(),
            projected: self.program.bielik()?.working.projected.va(),
            gate: self.program.bielik()?.working.feed_a.va(),
            up: self.program.bielik()?.working.feed_b.va(),
        };
        // **Tensor-parallel: a chunk of a prompt splits its feed-forward between the cards like a
        // step does** (ADR-0048), and its attention by key heads where the group's cut split them
        // (ADR-0049 S24-7b): each card then appends its own heads of the chunk to its own cache;
        // where the attention stays whole each card appends the whole chunk.
        let mut tensor = if mode.is_some() {
            None
        } else {
            self.tensor_frame(tokens)?
        };

        self.program
            .bielik_mut()?
            .weights
            .tiers_mut()
            .begin_pass()?;
        let mut streamed = Duration::ZERO;
        let mut dispatched = 0;
        for (layer_index, layer) in layers.iter().enumerate() {
            streamed += self.stage_layer(id_base + layer_index, &mut plan, &mut dispatched)?;
            let layer_id = (id_base + layer_index) as u64;
            // The residual is the hidden state itself: the block's contribution is added onto it
            // in place, so no copy and no second buffer are needed.
            let layer_norm = norm_va + ((base + layer_index) * 2 * HIDDEN * 4) as u64;
            if !self.omission.normalization {
                // The residual of the layer before, added by the normalization that reads it: the
                // same fold the batched step makes, for the same reason. The first layer of a chunk
                // has none owed and says so with a scale of zero.
                let d = self.norm_stage(
                    vas.normed_attention,
                    vas.hidden,
                    layer_norm,
                    inverse,
                    epsilon,
                    vas.projected,
                    if layer_index == 0 || self.omission.elementwise {
                        0.0
                    } else {
                        1.0
                    },
                    vas.half_hidden,
                    tokens,
                )?;
                plan.push(d);
            }
            // **A card of a group that splits attention by key heads attends its own heads**
            // (ADR-0049 slice S24-7b): its rows of the three projections, its heads turned,
            // appended and attended over its own cache row, then the attended rows gathered (a
            // pair) or projected into a partial the rank tree adds (past a pair).
            if let Some(frame) = tensor.as_mut()
                && let Some(shard) = frame.attention_of(layer_index)
            {
                for (plane, target) in [
                    (shard.query, vas.query),
                    (shard.key, vas.key),
                    (shard.value, vas.value),
                ] {
                    plan.push(self.shard_stage(
                        plane,
                        plane.offset,
                        target,
                        vas.half_hidden,
                        tokens,
                        tokens,
                    )?);
                }
                let (query_width, kv_elements) =
                    (self.heads.query_width(), self.heads.kv_elements());
                plan.push(self.rotary_stage(vas.query, query_width, tokens, first_position)?);
                plan.push(self.rotary_stage(vas.key, kv_elements, tokens, first_position)?);
                plan.push(self.kv_stage(&vas, layer_id, first_position, tokens)?);
                plan.push(self.attention_stage(&vas, layer_id, first_position, tokens)?);
                self.tensor_attention_out(
                    &mut plan,
                    frame,
                    layer_index,
                    &shard,
                    layer.output,
                    &vas,
                    tokens,
                    tokens,
                )?;
            } else {
                for (projection, target) in [
                    (layer.query, vas.query),
                    (layer.key, vas.key),
                    (layer.value, vas.value),
                ] {
                    if !self.omission.matrix {
                        let d = self.gemm_stage(projection, target, vas.half_hidden, tokens)?;
                        plan.push(d);
                    }
                }
                if !runs.is_empty() {
                    // **Each packed run turns, appends and attends on its own** (TF-P02-100): the
                    // four dispatches that chunk's pass alone makes, from its own rows of the
                    // staging, at its own positions, through its own seat's row.
                    for (seat, first, start, width) in &runs {
                        let at = |va: u64, elements: usize| va + (start * elements * 4) as u64;
                        let own = Vas {
                            query: at(vas.query, HIDDEN),
                            key: at(vas.key, KV_ELEMENTS),
                            value: at(vas.value, KV_ELEMENTS),
                            attention: at(vas.attention, HIDDEN),
                            ..vas
                        };
                        let first = *first as u32;
                        plan.push(self.rotary_stage(own.query, HIDDEN, *width, first)?);
                        plan.push(self.rotary_stage(own.key, KV_ELEMENTS, *width, first)?);
                        plan.push(self.kv_stage_for(*seat, &own, layer_id, first, *width)?);
                        plan.push(self.attention_stage_for(*seat, &own, layer_id, first, *width)?);
                    }
                } else {
                    if !self.omission.elementwise {
                        let d = self.rotary_stage(vas.query, HIDDEN, tokens, first_position)?;
                        plan.push(d);
                    }
                    if !self.omission.elementwise {
                        let d = self.rotary_stage(vas.key, KV_ELEMENTS, tokens, first_position)?;
                        plan.push(d);
                    }
                    if !self.omission.elementwise {
                        let d = self.kv_stage(&vas, layer_id, first_position, tokens)?;
                        plan.push(d);
                    }
                    if !self.omission.attention {
                        let d = self.attention_stage(&vas, layer_id, first_position, tokens)?;
                        plan.push(d);
                    }
                }
                if !self.omission.conversion {
                    let d = self.half_stage(vas.half_hidden, vas.attention, HIDDEN, tokens)?;
                    plan.push(d);
                }
                if !self.omission.matrix {
                    let d =
                        self.gemm_stage(layer.output, vas.projected, vas.half_hidden, tokens)?;
                    plan.push(d);
                }
            }
            // feed-forward block
            if !self.omission.normalization {
                let d = self.norm_stage(
                    vas.normed,
                    vas.hidden,
                    layer_norm + (HIDDEN * 4) as u64,
                    inverse,
                    epsilon,
                    vas.projected,
                    if self.omission.elementwise { 0.0 } else { 1.0 },
                    vas.half_hidden,
                    tokens,
                )?;
                plan.push(d);
            }
            if let Some(frame) = tensor.as_mut() {
                self.tensor_feed(&mut plan, frame, layer_index, &vas, tokens, tokens)?;
            } else {
                if !self.omission.matrix {
                    let d = self.gemm_stage(layer.gate, vas.gate, vas.half_hidden, tokens)?;
                    plan.push(d);
                }
                if !self.omission.matrix {
                    let d = self.gemm_stage(layer.up, vas.up, vas.half_hidden, tokens)?;
                    plan.push(d);
                }
            }
            // The activation writes the tile the contraction reads, so no conversion follows it.
            if tensor.is_none() && !self.omission.elementwise {
                let steps = layer.gate.rows / 128;
                let shift = Self::width_slice_shift(steps)?;
                let arguments = vec![
                    (0, vas.half_feed),
                    (8, vas.gate),
                    (16, vas.up),
                    (24, u64::from((-std::f32::consts::LOG2_E).to_bits())),
                    (28, u64::from(1.0f32.to_bits())),
                    (32, layer.gate.rows as u64),
                    (36, u64::from(steps as u32 >> shift)),
                    (40, (layer.gate.rows / 256 * 8_192) as u64),
                    (48, u64::from(shift)),
                ];
                plan.push(Dispatch {
                    program: Program::SiluHalf,
                    workgroups: ((tokens / 16) << shift) as u32,
                    barrier: true,
                    arguments,
                });
            }
            if tensor.is_none() && !self.omission.matrix {
                let d = self.gemm_stage(layer.down, vas.projected, vas.half_feed, tokens)?;
                plan.push(d);
            }
            // The last layer's residual has no normalization after it inside this plan, so that one
            // is still added by a dispatch of its own.
            if !self.omission.elementwise && layer_index + 1 == layers.len() {
                let d = self.add_stage(
                    Program::F32Add,
                    tokens * HIDDEN,
                    &[(0, vas.hidden), (8, vas.hidden), (16, vas.projected)],
                    0.5,
                )?;
                plan.push(d);
            }
        }
        // **A stage that is not the last hands its residual over** — after the add above, so
        // the next stage's first layer owes none, as a model's first layer owes none.
        if let Some(port) = self.stage.as_mut()
            && !port.last()
        {
            plan.push(port.export(0, vas.hidden, tokens * HIDDEN * 4)?);
        }
        if let Some((destination, _)) = mode.as_ref().and_then(|mode| mode.export) {
            plan.push(self.seam_export(destination, tokens)?);
        }
        self.dispatch_count = dispatched + plan.len();
        if let Some(mut frame) = tensor {
            let started = Instant::now();
            self.tensor_finish(&plan, &mut frame)?;
            return Ok(streamed + started.elapsed());
        }
        if let Some(mode) = mode {
            // A pass of a pipelined prompt waits on the other card's signal ahead of its first
            // dispatch and raises its own behind its last; the host waits for it to complete.
            let started = Instant::now();
            let gate = mode.import.map(|(_, signal)| signal);
            let handoff = mode.export.map(|(_, signal)| signal);
            let submitted =
                self.runner
                    .enqueue_linked(&plan, 0, gate.as_slice(), handoff.as_slice(), true)?;
            self.runner
                .wait_enqueued(submitted, Duration::from_secs(120))?;
            return Ok(streamed + started.elapsed());
        }
        Ok(streamed + self.submit_pass(plan)?)
    }

    /// **Whether this engine runs the head**: a whole model, or the last stage of a spanned one.
    #[must_use]
    pub fn is_last_stage(&self) -> bool {
        self.stage
            .as_ref()
            .is_none_or(super::stage::StagePort::last)
    }

    /// **Whether this engine embeds tokens**: a whole model, or the first stage of a spanned one.
    #[must_use]
    pub fn is_first_stage(&self) -> bool {
        self.stage
            .as_ref()
            .is_none_or(super::stage::StagePort::first)
    }

    /// The pipeline stage this engine is, for the seam handoff between two stages.
    pub fn stage_port_mut(&mut self) -> Option<&mut super::stage::StagePort> {
        self.stage.as_mut()
    }

    /// **Arms one word of E2's road** (multi-GPU slice E2): the seam slot it reads and writes and
    /// the bytes of it the stage before wrote, the signal its first submission waits on, and the
    /// handoff the submission that writes the next stage's rows signals.
    pub(crate) fn link_word(
        &mut self,
        slot: usize,
        arrived: usize,
        gate: Option<u64>,
        handoff: Option<super::stage::Handoff>,
    ) {
        if let Some(port) = self.stage.as_mut() {
            port.select_slot(slot, arrived);
        }
        if let Some(signal) = gate {
            self.runner.gate_next(signal);
        }
        if let Some(handoff) = handoff {
            self.runner.handoff_from(handoff);
        }
    }

    /// Whether this word's handoff still waits for the submission that writes its rows.
    #[must_use]
    pub const fn handoff_open(&self) -> bool {
        self.runner.handoff_open()
    }

    /// Drops whatever link the word left armed.
    pub fn unlink(&mut self) {
        self.runner.unlink();
    }

    /// The card this engine runs on.
    #[must_use]
    pub fn card(&self) -> &crate::submit::NativeContext {
        self.runner.context()
    }

    /// **Takes a chunk of `rows` residual rows from the seam**, in place of an embedding: a
    /// stage that is not the first starts from the rows the stage before handed over.
    fn import_rows(&mut self, rows: usize) -> io::Result<Duration> {
        if rows == 0 || rows > CHUNK_TOKENS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a stage imports between one row and a chunk",
            ));
        }
        let port = self
            .stage
            .as_ref()
            .ok_or_else(|| io::Error::other("an import on an engine that is no stage"))?;
        let dispatch = port.import(
            0,
            self.program.bielik()?.working.hidden.va(),
            rows * HIDDEN * 4,
        )?;
        self.tokens = rows;
        self.submit(&[dispatch])
    }

    pub fn set_omission(&mut self, omission: StageOmission) {
        self.omission = omission;
    }

    /// **A lone decode row's own product, as the plan names it** (role 23): set at the cut of a model whole on its card;
    /// off, every pass runs the tile's column (`--decode-precision exact`).
    pub fn set_lone_decode_row(&mut self, on: bool) {
        self.lone_decode_row = on;
    }

    /// Whether a pass of one decode row runs its own product ([`Self::set_lone_decode_row`]).
    #[must_use]
    pub const fn lone_decode_row(&self) -> bool {
        self.lone_decode_row
    }

    /// The whole vocabulary's logits for one position of the chunk.
    ///
    /// This is the answer: one number per token, as the head computed them, for a host that runs
    /// chapter 21's ordered output transforms and selects from what they leave. The row crosses the
    /// bus a word at a time, which is what a host-visible device buffer costs and is the price of
    /// there being a distribution to transform at all.
    ///
    /// The device's own scan still runs and is still checked against the row here, because a
    /// selection that names a token whose logit is not the largest is the row being read from the
    /// wrong offset — a defect this file has already paid for once, in the margin instrument.
    pub fn run_output_head_logits(&mut self, position: usize) -> io::Result<Vec<f32>> {
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let outcome =
            self.run_output_head_logits_with(&resident.output_norm, resident.head, position);
        self.program.bielik_mut()?.resident = Some(resident);
        outcome
    }

    pub fn run_output_head_logits_with(
        &mut self,
        norm_weight: &[f32],
        head: Plane,
        position: usize,
    ) -> io::Result<Vec<f32>> {
        let _row = self.run_output_head_dispatch(norm_weight, head, position)?;
        // The head wrote the row in VRAM and the dispatch copied it out; both hold the same bytes and
        // cost five hundred times apart to read. See the copy in `run_output_head_dispatch`.
        let values = self.read_logits_row(&self.program.bielik()?.batch_logits, 0, head.rows)?;
        self.confirm_selection(
            0,
            ScannedRow::new(&self.program.bielik()?.batch_logits, 0, head.rows),
            &values,
        )?;
        Ok(values)
    }

    /// The token the device's own scan named, for a host whose transforms cannot move it.
    ///
    /// One dispatch over the vocabulary instead of a walk of it across the bus. The admission is
    /// the whole reason this is not simply the cheaper call: it cannot be built for a pipeline
    /// that transforms, so a caller that gains a temperature loses this overload at the type
    /// level rather than at review time.
    pub fn run_output_head(
        &mut self,
        position: usize,
        admission: DeviceArgmaxAdmission,
    ) -> io::Result<usize> {
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let outcome =
            self.run_output_head_with(&resident.output_norm, resident.head, position, admission);
        self.program.bielik_mut()?.resident = Some(resident);
        outcome
    }

    pub fn run_output_head_with(
        &mut self,
        norm_weight: &[f32],
        head: Plane,
        position: usize,
        admission: DeviceArgmaxAdmission,
    ) -> io::Result<usize> {
        Self::require_identity(admission)?;
        let row = self.run_output_head_dispatch(norm_weight, head, position)?;
        self.selected_token(&self.program.bielik()?.logits, 0, row, head.rows)
    }

    /// Normalizes the chunk, converts it, applies the output head and scans it, returning the byte
    /// offset into the logits buffer at which `position`'s row begins. The head runs over the last
    /// [`HEAD_TOKENS`] positions because that is the matrix kernel's smallest token tile.
    fn run_output_head_dispatch(
        &mut self,
        norm_weight: &[f32],
        head: Plane,
        position: usize,
    ) -> io::Result<usize> {
        self.run_output_head_dispatch_at(norm_weight, head, position, self.tokens)
    }

    /// [`Self::run_output_head_dispatch`] over the last whole tile of the rows ending at `end`: the
    /// chunk's for a pass of one chunk, a run's own for a packed prompt pass (TF-P02-100), which
    /// is what that chunk's pass alone reads.
    fn run_output_head_dispatch_at(
        &mut self,
        norm_weight: &[f32],
        head: Plane,
        position: usize,
        end: usize,
    ) -> io::Result<usize> {
        if norm_weight.len() != HIDDEN
            || head.columns != HIDDEN
            || head.rows > MAX_VOCABULARY
            || !head.rows.is_multiple_of(128)
            || position >= end
            || end > self.tokens
            || end < HEAD_TOKENS
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the output head needs a model-wide weight, a 128-row vocabulary and a resident chunk",
            ));
        }
        self.program
            .bielik_mut()?
            .norm_weights
            .write_final_norm(norm_weight)?;
        // The head reads the last whole tile of the chunk, so the position of interest is measured
        // from the start of that tile.
        let first = end - HEAD_TOKENS;
        if position < first {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the output head covers only the last tile of the chunk",
            ));
        }
        let hidden = self.program.bielik()?.working.hidden.va() + (first * HIDDEN * 4) as u64;
        let normed = self.program.bielik()?.working.normed.va();
        let half = self.program.bielik()?.working.half_hidden.va();
        let logits = self.program.bielik()?.logits.va();
        let inverse = (1.0f32 / HIDDEN as f32).to_bits() as u64;
        let epsilon = u64::from(self.rms_epsilon_bits);
        let norm_va = self.program.bielik()?.norm_weights.base(0)?;
        let mut plan = Vec::with_capacity(3);
        let d = self.norm_stage(
            normed,
            hidden,
            norm_va + FINAL_NORM_OFFSET,
            inverse,
            epsilon,
            hidden,
            0.0,
            half,
            HEAD_TOKENS,
        )?;
        plan.push(d);
        let d = self.gemm_stage(head, logits, half, HEAD_TOKENS)?;
        plan.push(d);
        let row = ((position - first) * head.rows * 4) as u64;
        if !head.rows.is_multiple_of(32) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the selection scans the vocabulary thirty-two lanes at a time",
            ));
        }
        self.program.bielik_mut()?.working.selection.arm(0)?;
        let arguments = vec![
            (0, self.program.bielik()?.working.selection.va()),
            (8, logits + row),
            (16, head.rows as u64),
        ];
        plan.push(Dispatch {
            program: Program::F32Argmax,
            workgroups: 1,
            barrier: true,
            arguments,
        });
        // **And the one row the host is about to read, written out by the card.**
        //
        // The head's own output stays in VRAM, which is right: it writes `HEAD_TOKENS` rows for
        // every row anybody reads, and putting all of them in GTT costs about twenty milliseconds a
        // prompt. What was wrong was the *read*: a host read of one row out of VRAM behind the
        // aperture is `6 748 µs` measured — `examples/logit-readback-profile` — against `13.5 µs`
        // out of GTT, and on a prompt whose whole time to first token is `46 ms` that is a seventh
        // of it. So the card copies the one row, which costs about `six microseconds` at
        // `20.5 GB/s`, and the host reads it there.
        let row_bytes = head.rows * 4;
        let quads = row_bytes.div_ceil(COPY_QUAD_BYTES);
        let arguments = vec![
            (0, self.program.bielik()?.batch_logits.va()),
            (8, logits + row),
            (16, quads as u64),
        ];
        plan.push(Dispatch {
            program: Program::CopyFlat,
            workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
            // It reads what the product wrote.
            barrier: true,
            arguments,
        });
        self.submit(&plan)?;
        Ok(row as usize)
    }

    /// The token the selection named, refused unless this vocabulary has it.
    ///
    /// **An out-of-range token is not a wrong answer, it is an out-of-bounds read.** The embedding
    /// gather of the next step multiplies the token by the row stride and reads there, and nothing
    /// between here and that read looks at the value. The selection answers `u32::MAX` when no logit
    /// ever compared greater than negative infinity, which is what a row of NaNs gives it, because
    /// every comparison against a NaN is false — and the buffer is armed with the same value, so a
    /// dispatch that never ran reads the same way. A deliberately broken attention kernel produced
    /// exactly that here: four tokens of finite output, then a queue that stopped at the same packet
    /// every run with no hardware exception standing. This turns that into an error at the step that
    /// caused it.
    /// Refuses an admission that was somehow issued for a transforming pipeline.
    ///
    /// A second exhaustive match over [`HostOutputTransforms`], at the point the shortcut is
    /// actually taken. `for_pipeline` already refuses, so this arm is not expected to fire — but it
    /// is an error and not an assertion, because the cost of being wrong here is a token committed
    /// from a distribution nobody transformed, and a third variant of the enum has to fail here
    /// too rather than only at construction.
    fn require_identity(admission: DeviceArgmaxAdmission) -> io::Result<()> {
        match admission.transforms() {
            HostOutputTransforms::Identity => Ok(()),
            HostOutputTransforms::Transforming => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the device's own selection answers only for a pipeline that transforms nothing",
            )),
        }
    }

    /// One row of the logits buffer, read back a word at a time.
    ///
    /// `logits_offset` is the byte offset the selection kernel was given for the same row, so the
    /// row that comes back and the row that was scanned cannot be different rows.
    fn read_logits_row(
        &self,
        buffer: &MemoryBuffer,
        logits_offset: usize,
        rows: usize,
    ) -> io::Result<Vec<f32>> {
        // One copy rather than a volatile word per token. Measured on `0000:07:00.0` over Bielik
        // 11B's 32,128-token vocabulary, the word-at-a-time walk this replaced cost 20.5 ms a row,
        // which is longer than the decode step that produced it; the record of both numbers is in
        // `evidence/TF-P02-029/`. The dispatch's completion has already been waited on by the time
        // this runs, which is what makes a plain copy correct here.
        let span = tenta_device::hot_trace::Span::inner();
        let row = buffer.read_f32(logits_offset, rows);
        span.stop(tenta_device::hot_trace::Point::EngineRowRead);
        row
    }

    /// Reads back the index this stream's scan named and hands it to the one guard, above.
    ///
    /// The lookup and the check are separate so that the check is a pure function of a named index
    /// and a row — testable without a device, which is what the two divergent copies never were.
    ///
    /// `row` is what the selection kernel was pointed at, and it is here rather than at a separate
    /// call because the readback measures the margin of the row it scanned; the instrument used to
    /// be a private method of this engine and a caller that forgot it lost the measurement without
    /// losing anything else. See [`SelectionBuffer`].
    fn confirm_selection(
        &self,
        stream: usize,
        row: ScannedRow<'_>,
        values: &[f32],
    ) -> io::Result<()> {
        let selected = self
            .program
            .bielik()?
            .working
            .selection
            .token(stream, row)?;
        confirm_selection(selected, values)
    }

    fn selected_token(
        &self,
        buffer: &MemoryBuffer,
        stream: usize,
        logits_offset: usize,
        rows: usize,
    ) -> io::Result<usize> {
        let selected = self
            .program
            .bielik()?
            .working
            .selection
            .token(stream, ScannedRow::new(buffer, logits_offset, rows))?;
        let index = selected as usize;
        if index >= rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "the selection named token {selected} and this vocabulary has {rows}, so the step that produced it is not usable"
                ),
            ));
        }
        Ok(index)
    }

    /// Runs one token through every layer and the head, and returns the whole vocabulary's logits
    /// for the step together with the time the device spent on it.
    ///
    /// The decode counterpart of [`Self::run_output_head_logits`]. A decode step writes its row at
    /// the start of the logits buffer, so the row and the scan share offset zero.
    // One parameter per resident plane a step reads; grouping them would name the same planes
    // twice, once in the struct and once at every call.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_logits(
        &mut self,
        token: u32,
        position: u32,
    ) -> io::Result<(Vec<f32>, Duration)> {
        // **Delegates rather than copies.** Both of the hot entry points held their twin's body
        // verbatim until a critic measured it: seven identical lines in two places, in the two
        // methods a decode step actually runs. They were the same today and that is exactly the
        // state a copy is in on the day before it drifts.
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let outcome = self.decode_step_logits_with(
            &resident.layers,
            resident.head,
            resident.embedding_offset,
            resident.embedding_row_bytes,
            &resident.output_norm,
            token,
            position,
        );
        self.program.bielik_mut()?.resident = Some(resident);
        outcome
    }

    /// **[`Self::decode_step_logits`], reading the row into `into` instead of a new vector.**
    ///
    /// The plugin's model-bound `execute` fills the output allocation it was bound over, which is
    /// host memory, so the row goes from the engine's host-visible logits straight into it: one
    /// copy, no vector per step. `into` must be exactly one vocabulary wide.
    pub fn decode_step_logits_into(
        &mut self,
        token: u32,
        position: u32,
        into: &mut [f32],
    ) -> io::Result<Duration> {
        if self.runs_gemma4() {
            return self.gemma4_decode_into(token, position as usize, into);
        }
        self.admit_unfrozen(self.active_sequence.index(), position as usize)?;
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let outcome = self.decode_step_logits_into_with(
            &resident.layers,
            resident.head,
            resident.embedding_offset,
            resident.embedding_row_bytes,
            &resident.output_norm,
            token,
            position,
            into,
        );
        self.program.bielik_mut()?.resident = Some(resident);
        outcome
    }

    /// Runs one token through every layer and the head, and returns the token that follows.
    ///
    /// The whole step is one submission, as a chunk is. Decode reads the same weights and the same
    /// key and value cache a prefill chunk writes, so a prompt and its continuation share state
    /// without a copy. The admission is what keeps this from being a silently cheaper way to get a
    /// token: it does not exist for a host that transforms the row.
    pub fn decode_step(
        &mut self,
        token: u32,
        position: u32,
        admission: DeviceArgmaxAdmission,
    ) -> io::Result<(usize, Duration)> {
        // Delegates rather than copies — see [`Self::decode_step_logits`]. The admission is checked
        // by the twin, once, rather than by both.
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let outcome = self.decode_step_with(
            &resident.layers,
            resident.head,
            resident.embedding_offset,
            resident.embedding_row_bytes,
            &resident.output_norm,
            token,
            position,
            admission,
        );
        self.program.bielik_mut()?.resident = Some(resident);
        outcome
    }

    /// The same step over plans the caller carries. See [`Self::run_with`].
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_logits_with(
        &mut self,
        layers: &[LayerPlan],
        head: Plane,
        embedding_offset: u64,
        embedding_row_bytes: usize,
        output_norm: &[f32],
        token: u32,
        position: u32,
    ) -> io::Result<(Vec<f32>, Duration)> {
        let elapsed = self.decode_step_dispatch(
            layers,
            head,
            embedding_offset,
            embedding_row_bytes,
            output_norm,
            token,
            position,
        )?;
        let values = self.read_logits_row(&self.program.bielik()?.batch_logits, 0, head.rows)?;
        self.confirm_selection(
            0,
            ScannedRow::new(&self.program.bielik()?.batch_logits, 0, head.rows),
            &values,
        )?;
        Ok((values, elapsed))
    }

    /// [`Self::decode_step_logits_into`] over plans the caller carries. See [`Self::run_with`].
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_logits_into_with(
        &mut self,
        layers: &[LayerPlan],
        head: Plane,
        embedding_offset: u64,
        embedding_row_bytes: usize,
        output_norm: &[f32],
        token: u32,
        position: u32,
        into: &mut [f32],
    ) -> io::Result<Duration> {
        // A stage that is not the last answers no row (ADR-0034 group 23), so it takes none.
        if self.is_last_stage() && into.len() != head.rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a decode step's destination is not one vocabulary wide",
            ));
        }
        let elapsed = self.decode_step_dispatch(
            layers,
            head,
            embedding_offset,
            embedding_row_bytes,
            output_norm,
            token,
            position,
        )?;
        if !self.is_last_stage() {
            return Ok(elapsed);
        }
        let span = tenta_device::hot_trace::Span::inner();
        self.program.bielik()?.batch_logits.read_f32_into(0, into)?;
        span.stop(tenta_device::hot_trace::Point::EngineRowReadInto);
        self.confirm_selection(
            0,
            ScannedRow::new(&self.program.bielik()?.batch_logits, 0, head.rows),
            into,
        )?;
        Ok(elapsed)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_with(
        &mut self,
        layers: &[LayerPlan],
        head: Plane,
        embedding_offset: u64,
        embedding_row_bytes: usize,
        output_norm: &[f32],
        token: u32,
        position: u32,
        admission: DeviceArgmaxAdmission,
    ) -> io::Result<(usize, Duration)> {
        Self::require_identity(admission)?;
        let elapsed = self.decode_step_dispatch(
            layers,
            head,
            embedding_offset,
            embedding_row_bytes,
            output_norm,
            token,
            position,
        )?;
        let selected = self.selected_token(&self.program.bielik()?.logits, 0, 0, head.rows)?;
        Ok((selected, elapsed))
    }

    /// **One decode step: the batched step over one row, then its head** (speculation phase 2).
    ///
    /// A single step and a row of a batched step or of a verify pass are one computation, so a
    /// request's tokens do not depend on who steps beside it or on whether it speculates. The
    /// products of one row are the single-token forms that read token zero of the batched step's
    /// tile ([`Self::row_stage`]); every other stage is the batched step's own. The row lands in
    /// the host-visible [`Self::batch_logits`] and the selection in [`Self::logits`]'s scan, as a
    /// batched step's do.
    #[allow(clippy::too_many_arguments)]
    fn decode_step_dispatch(
        &mut self,
        layers: &[LayerPlan],
        head: Plane,
        embedding_offset: u64,
        embedding_row_bytes: usize,
        output_norm: &[f32],
        token: u32,
        position: u32,
    ) -> io::Result<Duration> {
        let stream = BatchStream::in_seat(self.active_sequence, position)?;
        let elapsed = self.decode_rows_with(
            layers,
            &[token],
            embedding_offset,
            embedding_row_bytes,
            &[stream],
            false,
        )?;
        // A stage that is not the last has handed its rows over and runs no head.
        if !self.is_last_stage() {
            return Ok(elapsed);
        }
        let started = Instant::now();
        self.run_output_head_batch_dispatch(output_norm, head)?;
        Ok(elapsed + started.elapsed())
    }

    /// **Writes where each stream stands, for the step about to run.**
    ///
    /// The buffer is `CHUNK_TOKENS` wide and a batch is never wider, so a short batch leaves stale
    /// entries above it — and that is safe only because the dispatch covers exactly the streams the
    /// caller named. Stated here rather than left to be noticed, because it is the kind of thing a
    /// later change to the grid would break silently.
    /// **The narrowest matrix-product width that holds this many streams.**
    ///
    /// The product derives its token tile by a shift, so the number of tiles is a power of two and
    /// the width is `GEMM_BATCH_TILE` times it. Public, because a caller deciding how many requests
    /// to put in one step needs to know where the next step in the cost is — padding six streams to
    /// sixty-four costs what sixty-four cost.
    pub fn batch_width(streams: usize) -> io::Result<usize> {
        if streams == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a batch of no streams has no width",
            ));
        }
        // **The narrowest tile they fit in.** A batch is padded up to its product's token tile and
        // pays for the whole of it, so a batch rounded up past the tile it would fit pays for tokens
        // nobody asked for. Sixteen is one matrix instruction and there is nothing below it.
        if streams <= super::qwen::GEMM_MICRO_TOKENS_PER_TILE {
            return Ok(super::qwen::GEMM_MICRO_TOKENS_PER_TILE);
        }
        if streams <= super::qwen::GEMM_NARROW_TOKENS_PER_TILE {
            return Ok(super::qwen::GEMM_NARROW_TOKENS_PER_TILE);
        }
        let tiles = streams.div_ceil(GEMM_BATCH_TILE).next_power_of_two();
        tiles.checked_mul(GEMM_BATCH_TILE).ok_or_else(|| {
            io::Error::other("a batch of this many streams does not fit in a dispatch")
        })
    }

    fn write_step_positions(&mut self, streams: &[BatchStream], at: usize) -> io::Result<()> {
        if streams.len() > CHUNK_TOKENS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a step carries no more streams than the widest batch this engine allocates for",
            ));
        }
        let mut raw = Vec::with_capacity(streams.len() * 16);
        for stream in streams {
            raw.extend_from_slice(&stream.position.to_le_bytes());
            raw.extend_from_slice(&stream.region.to_le_bytes());
            // **Where this region's row of the block table begins.** Resolved here rather than in
            // the kernel so the kernel needs neither the table's base nor how wide a row is: it
            // reads one pointer and indexes it by the block, which is the whole of the indirection.
            //
            // Asked of [`Self::block_row_va`] and never multiplied here. This line computed the
            // stride itself — `blocks_per_region * 4` — and then the flash attention needed a slack
            // entry a row, which made the rows one entry wider and left this arithmetic four bytes
            // short a region. Seat zero still landed on its own row, so the frozen tokens, which
            // are a single stream, said nothing; every other seat read the row of the seat below it
            // and answered from another request's cache. Found by three identical concurrent
            // requests answering three different things.
            //
            // **Mapped through this stream's own position before the address is taken.** The step
            // is about to read and write position `stream.position` of this region, so the row has
            // to cover `position + 1` positions — the position is an index and the map counts.
            let seat = Seat::of_stream(stream);
            let claim = Claim::step(stream.position as usize);
            raw.extend_from_slice(&self.row_for(seat, claim)?.to_le_bytes());
        }
        self.program.bielik_mut()?.step_positions.write(at, &raw)
    }

    /// **One step of a batch: every stream advances by one token, sharing the weight stream a single
    /// stream pays for alone.**
    ///
    /// The projections become matrix products over the batch and the attention runs one workgroup
    /// per head per stream, over that stream's own region.
    ///
    /// **Why this is the largest performance item in this tree.** Measured on
    /// `bielik-7b-Q4_K_M.gguf`, `raw/decode-batch-scaling-2026-08-28.txt`: one stream costs
    /// `9.05 ms` a step and sixty-four streams cost `25.84 ms` — `110` tokens a second against
    /// `2 477`. A decode step is bound by reading the weights, and reading them once for a batch is
    /// the whole of the difference. Until this took a stream per position it could not serve
    /// concurrent requests, which are never at the same position, and two of them cost exactly twice
    /// one.
    ///
    /// **The batch is padded to the matrix tile and the padding is real work.** The product derives
    /// its token tile by a shift, so a batch is `GEMM_BATCH_TILE` times a power of two — sixty-four
    /// at the narrowest. Fewer streams than that are padded up, and the padded rows cost what the
    /// real ones cost. What they do not cost is another pass over the weights, which is why a batch
    /// of eight padded to sixty-four still beats eight separate steps.
    ///
    /// Padding does **not** reach the attention or the selection: those run over the streams the
    /// caller named, so no padded row touches a cache region or produces a token.
    pub fn decode_batch(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
    ) -> io::Result<Duration> {
        if self.runs_gemma4() {
            return self.gemma4_decode_batch(tokens, streams);
        }
        for stream in streams {
            self.admit_unfrozen(stream.region as usize, stream.position as usize)?;
        }
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let outcome = self.decode_batch_with(
            &resident.layers,
            tokens,
            resident.embedding_offset,
            resident.embedding_row_bytes,
            streams,
        );
        self.program.bielik_mut()?.resident = Some(resident);
        outcome
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_batch_with(
        &mut self,
        layers: &[LayerPlan],
        tokens: &[u32],
        embedding_offset: u64,
        embedding_row_bytes: usize,
        streams: &[BatchStream],
    ) -> io::Result<Duration> {
        self.decode_rows_with(
            layers,
            tokens,
            embedding_offset,
            embedding_row_bytes,
            streams,
            false,
        )
    }

    /// **[`Self::decode_batch`] over rows that may share a seat: the speculative verify pass**
    /// (TF-P02-021 phase 2).
    ///
    /// Each row is a token at its own position in its own seat, and several rows may be one seat's
    /// consecutive positions. Every stage of the batched step computes a row from that row alone —
    /// the products are the matrix instruction's tiles, whose column is its own token's — except the
    /// fused attention, which appends a row's key and value and attends over the cache in one
    /// program: a row of a seat reads the keys an earlier row of the same seat appends in the same
    /// dispatch. So the attention runs twice. The first appends every row's key and value; the
    /// second appends the same bytes again and attends over a cache that now holds every earlier
    /// row. The appended bytes are a function of the row alone, so the second pass reads them
    /// whichever write lands first, and every row is the single step's own, bit for bit.
    ///
    /// The cache holds every row's position afterwards; [`Self::truncate_sequence`] cuts a seat back
    /// to what it keeps. The rows are read with [`Self::run_output_head_batch_logits_rows`].
    pub fn verify_rows(&mut self, tokens: &[u32], streams: &[BatchStream]) -> io::Result<Duration> {
        if self.runs_gemma4() {
            return self.gemma4_verify(tokens, streams);
        }
        for stream in streams {
            self.admit_unfrozen(stream.region as usize, stream.position as usize)?;
        }
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let outcome = self.verify_rows_with(
            &resident.layers,
            tokens,
            resident.embedding_offset,
            resident.embedding_row_bytes,
            streams,
        );
        self.program.bielik_mut()?.resident = Some(resident);
        outcome
    }

    /// [`Self::verify_rows`] over an explicit plan, as every resident entry point has a twin.
    pub fn verify_rows_with(
        &mut self,
        layers: &[LayerPlan],
        tokens: &[u32],
        embedding_offset: u64,
        embedding_row_bytes: usize,
        streams: &[BatchStream],
    ) -> io::Result<Duration> {
        self.decode_rows_with(
            layers,
            tokens,
            embedding_offset,
            embedding_row_bytes,
            streams,
            true,
        )
    }

    fn decode_rows_with(
        &mut self,
        layers: &[LayerPlan],
        tokens: &[u32],
        embedding_offset: u64,
        embedding_row_bytes: usize,
        streams: &[BatchStream],
        verify: bool,
    ) -> io::Result<Duration> {
        // **no ordinary pass behind a chained one** (ABI 44 group 41): its ids, positions and selection page are the
        // unchained pass's, and the host settles every chained round before another word
        if self.bielik_chained_in_flight() > 0 {
            return Err(io::Error::other(
                "an ordinary pass behind a chained pass still on the card",
            ));
        }
        let DenseRowsPlan {
            plan,
            stepped,
            streamed,
            tensor,
        } = self.decode_rows_plan(
            layers,
            tokens,
            embedding_offset,
            embedding_row_bytes,
            streams,
            verify,
            None,
        )?;
        if let Some(mut frame) = tensor {
            let started = Instant::now();
            self.tensor_finish(&plan, &mut frame)?;
            self.pool.note_stepped(&stepped);
            return Ok(streamed + started.elapsed());
        }
        let submitted = self.submit_pass(plan)?;
        // the pass ran (submitted and waited): a rise of its seats is owed no more step
        self.pool.note_stepped(&stepped);
        Ok(streamed + submitted)
    }

    /// **[`Self::decode_rows_with`]'s pass, planned and not submitted**: the rows admitted, their room made and mapped,
    /// their ids and positions written (the unchained pass's areas, or with `lane` that chained lane's, ABI 44 group 41)
    /// and every dispatch through the last layer's residual. What a weight tier flushes mid-plan is submitted here.
    #[allow(clippy::too_many_arguments)]
    fn decode_rows_plan(
        &mut self,
        layers: &[LayerPlan],
        tokens: &[u32],
        embedding_offset: u64,
        embedding_row_bytes: usize,
        streams: &[BatchStream],
        verify: bool,
        lane: Option<usize>,
    ) -> io::Result<DenseRowsPlan> {
        let (ids_at, positions_at) = bielik_chain::lane_areas(lane);
        // A verify pass carries rows, not seats: as many as its buffers were cut for.
        let limit = if verify {
            DENSE_VERIFY_ROWS
        } else {
            self.sequences
        };
        if tokens.is_empty() || tokens.len() > limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a batched step carries at least one stream and no more than the cache holds",
            ));
        }
        // **Every stream states where it stands and whose cache it reads.** The dispatch no longer
        // folds one history for all of them, so a caller that gave one number for a batch would be
        // choosing a position for requests that are not at it.
        if streams.len() != tokens.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a batched step carries one position and one region per stream",
            ));
        }
        for stream in streams {
            if stream.region as usize >= self.sequences {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a stream names a cache region this engine does not hold",
                ));
            }
            if self.geometry.position(stream.position as usize).is_err() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a stream stands past the last position its cache region holds",
                ));
            }
        }
        // **a staged seat verifies no run** (the mixed engine's rule, decision 8 of ADR-0069's
        // amendment of 2026-11-23): answered as the verify word's ordinary wait, which a host
        // reads as a plain round, with nothing mapped or dispatched
        if let Some(staged) = self.pool.staged_seat().filter(|staged| {
            verify
                && streams
                    .iter()
                    .any(|stream| stream.region as usize == *staged)
        }) {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                crate::kernels::schedule::staged_seat_verifies_no_run(staged),
            ));
        }
        let real = tokens.len();
        let width = Self::batch_width(real)?;
        if width > CHUNK_TOKENS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a batch this wide needs activation buffers this engine did not allocate",
            ));
        }
        // The padding repeats the first stream, so every padded row carries a token that exists and
        // a position the cache holds. Zeroes would do for the arithmetic and would not for the
        // reader: a row of token zero at position zero is a row somebody would later have to work
        // out was padding.
        let mut streams = streams.to_vec();
        let mut tokens = tokens.to_vec();
        let (token, stream) = (tokens[0], streams[0]);
        tokens.resize(width, token);
        streams.resize(width, stream);
        let (tokens, streams) = (tokens.as_slice(), streams.as_slice());
        self.admit_sharded_pass(width)?;
        // every seat's blocks the card's, its room made and its row mapped, before any dispatch:
        // a seat's rows of the pass from its least position through its last
        let mut ready: Vec<(Seat, usize, usize)> = Vec::new();
        for stream in &streams[..real] {
            let (seat, position) = (Seat::of_stream(stream), stream.position as usize);
            match ready
                .iter_mut()
                .find(|(other, ..)| other.index() == seat.index())
            {
                Some((_, base, reach)) => {
                    *base = (*base).min(position);
                    *reach = (*reach).max(position + 1);
                }
                None => ready.push((seat, position, position + 1)),
            }
        }
        self.ready_rows(&ready)?;
        self.write_step_positions(streams, positions_at)?;
        let mut raw = Vec::with_capacity(tokens.len() * 4);
        for token in tokens {
            raw.extend_from_slice(&token.to_le_bytes());
        }
        self.program.bielik_mut()?.token_ids.write(ids_at, &raw)?;
        // **The width is what the matrix products run, and `real` is what answers.** They are two
        // different numbers from here down, and every stage takes the one it is entitled to: the
        // products and the elementwise passes take `count`, the attention and the selection take
        // `self.streams`.
        self.tokens = width;
        self.streams = real;
        let count = width;
        // **What the padding is for, and what it is not for.** The matrix products need the whole
        // token tile because a matrix instruction is sixteen wide; nothing else in the plan does. A
        // normalization is a workgroup a token and a residual add is an element a lane, so running
        // them over the padded width is fourteen sixteenths of their work thrown away at two
        // streams — `TF-P02-053` measured the step at two streams as `10.73 ms` against the
        // reference's `9.47`, and the whole of that difference is outside the matrix products.
        // The tile slots the padding leaves untouched hold the step before's values, which the
        // products multiply and nobody reads.
        let real_tokens = real;
        // **a lone decode row's own products** (plan role 23): the flag of a model whole on its card, never a stage's
        // or a group rank's
        let lone = self.lone_decode_row && self.stage.is_none();
        // One row normalizes one row: its tile column is all a single-token product reads.
        let norm_rows = if real == 1 { 1 } else { count };
        let inverse = (1.0f32 / HIDDEN as f32).to_bits() as u64;
        let epsilon = u64::from(self.rms_epsilon_bits);
        // A pipeline stage's own layers, at their global norms (ADR-0034 group 23).
        let base = self.stage.as_ref().map_or(0, |port| port.layers().start);
        let layers = match self.stage.as_ref() {
            Some(port) => port.slice(layers)?,
            None => layers,
        };
        let norm_va = self
            .program
            .bielik()?
            .norm_weights
            .base(base + layers.len())?;
        let vas = Vas {
            hidden: self.program.bielik()?.working.hidden.va(),
            normed: self.program.bielik()?.working.normed.va(),
            normed_attention: self.program.bielik()?.normed_attention.va(),
            half_hidden: self.program.bielik()?.working.half_hidden.va(),
            half_feed: self.program.bielik()?.working.half_feed.va(),
            query: self.program.bielik()?.working.query.va(),
            key: self.program.bielik()?.working.key_stage.va(),
            value: self.program.bielik()?.working.value_stage.va(),
            attention: self.program.bielik()?.working.attended.va(),
            projected: self.program.bielik()?.working.projected.va(),
            gate: self.program.bielik()?.working.feed_a.va(),
            up: self.program.bielik()?.working.feed_b.va(),
        };
        // **Tensor-parallel: arms this card's signals and meets the other card before any segment
        // of the step is published** (ADR-0048).
        let mut tensor = self.tensor_frame(width)?;
        let mut plan: Vec<Dispatch> = Vec::with_capacity(layers.len() * 15 + 3);
        match self.stage.as_ref() {
            // A stage after the first starts from the rows the stage before handed over.
            Some(port) if !port.first() => {
                plan.push(port.import(0, vas.hidden, count * HIDDEN * 4)?);
            }
            _ => {
                let embedding_va = self.program.bielik()?.weights.region(embedding_offset)?;
                let arguments = vec![
                    (0, vas.hidden),
                    (8, embedding_va),
                    (16, self.program.bielik()?.token_ids.va() + ids_at as u64),
                    (32, (HIDDEN / 256) as u64),
                    (36, embedding_row_bytes as u64),
                ];
                plan.push(Dispatch {
                    program: Program::EmbedGather,
                    workgroups: real_tokens as u32,
                    barrier: true,
                    arguments,
                });
            }
        }

        self.program
            .bielik_mut()?
            .weights
            .tiers_mut()
            .begin_pass()?;
        let mut streamed = Duration::ZERO;
        let mut dispatched = 0;
        for (index, layer) in layers.iter().enumerate() {
            streamed += self.stage_layer(index, &mut plan, &mut dispatched)?;
            let layer_norm = norm_va + ((base + index) * 2 * HIDDEN * 4) as u64;
            // **The residual of the layer before, added by the normalization that reads it.** The
            // block's contribution is in `vas.projected` and this is the first thing that touches
            // the state after it; the first layer of a step has none owed and says so with a scale
            // of zero rather than with a buffer of zeroes.
            if !self.omission.normalization {
                plan.push(self.norm_stage(
                    vas.normed_attention,
                    vas.hidden,
                    layer_norm,
                    inverse,
                    epsilon,
                    vas.projected,
                    if index == 0 { 0.0 } else { 1.0 },
                    vas.half_hidden,
                    norm_rows,
                )?);
            }
            // **Three projections of one activation into three buffers wait for the activation,
            // not for each other.** The barrier bit is the only ordering an AQL packet has and it is
            // all-or-nothing: a packet that carries it waits for every packet before it to *finish*.
            // The query carries it and so waits for the conversion above; the key and the value are
            // launched behind a packet that has already waited, read the same buffer it waited for,
            // and write buffers nothing else in this group touches. `TF-P02-053` priced the bit at
            // `4.85 ms` of a `13.87 ms` step across the whole plan, which is what makes three
            // needless ones a layer worth naming.
            // **A card of a group that splits attention by key heads projects, appends and attends
            // its own heads** (ADR-0049 slice S24-7b): its planes lie at addresses of its own, and
            // planes the window packed one after another join as the whole model's do.
            let split = tensor.as_ref().and_then(|frame| frame.attention_of(index));
            let mut waited = false;
            // **One row's query and key are one product when their weights are adjacent**: a row
            // of a product depends on its own weights alone, so the joined product answers each
            // row exactly as the two would, and a single step is one packet shorter. Its key then
            // sits right after its query, where the attention below is told to read it.
            let (query, key, value) = match split {
                Some(shard) => (shard.query, shard.key, shard.value),
                None => (layer.query, layer.key, layer.value),
            };
            let joined = (real_tokens == 1)
                .then(|| query.joined(key))
                .flatten()
                .filter(|_| !self.omission.matrix);
            let key_stage = if joined.is_some() {
                vas.query + (query.rows * 4) as u64
            } else {
                vas.key
            };
            // And the value after the key, when its weights follow too: then the three are one.
            let value_joined = joined.and_then(|joined| joined.joined(value));
            let value_stage = if value_joined.is_some() {
                key_stage + (key.rows * 4) as u64
            } else {
                vas.value
            };
            let projections = match (joined, value_joined) {
                (_, Some(all)) => vec![(all, vas.query)],
                (Some(joined), None) => vec![(joined, vas.query), (value, vas.value)],
                (None, None) => vec![(query, vas.query), (key, vas.key), (value, vas.value)],
            };
            for (projection, target) in projections {
                if self.omission.matrix {
                    continue;
                }
                let mut dispatch = match split {
                    Some(_) => self.shard_stage(
                        projection,
                        projection.offset,
                        target,
                        vas.half_hidden,
                        count,
                        real_tokens,
                    )?,
                    // a lone decode row's own product reads token zero of the normalization's tile
                    None if runs_lone_product(lone, projection, real_tokens, verify) => {
                        self.lone_stage(projection, target, vas.half_hidden, true)?
                    }
                    None => {
                        self.row_stage(projection, target, vas.half_hidden, count, real_tokens)?
                    }
                };
                // Whichever of the three runs first waits for the conversion; the rest are launched
                // behind a packet that has already waited for it.
                dispatch.barrier = !waited;
                waited = true;
                plan.push(dispatch);
            }
            let (key_va, value_va) = self.cache_va(index);
            // Same table, same refusal, on the batched step. The arguments are written whether or
            // not the dispatch is kept, so the requirement sits with the arguments.
            let coefficients = self.program.bielik()?.rotary.addresses()?;
            if !self.omission.attention {
                // a verify pass's rows attend through the multi-row program, which every geometry
                // of heads this engine attends has (ADR-0049 S24-7b)
                let road = if verify {
                    AttentionRoad::Rows
                } else {
                    AttentionRoad::Fused
                };
                plan.extend(decode_attention_plan(
                    &streams[..self.streams],
                    verify,
                    road,
                    |reach| attention_slices(reach, self.heads.decode_split()),
                    &DecodeAttentionAddresses {
                        attention: vas.attention,
                        query: vas.query,
                        keys: key_va,
                        values: value_va,
                        key_stage,
                        value_stage,
                        scratch: self.program.bielik()?.attention_scratch.va(),
                        positions: self.program.bielik()?.step_positions.va() + positions_at as u64,
                        cosine: coefficients.cosine,
                        sine: coefficients.sine,
                        heads: self.heads,
                        cache: self.cache,
                        spread: AttentionSpread::ByThePass,
                    },
                )?);
            }

            match (split, tensor.as_mut()) {
                (Some(shard), Some(frame)) => self.tensor_attention_out(
                    &mut plan,
                    frame,
                    index,
                    &shard,
                    layer.output,
                    &vas,
                    count,
                    real_tokens,
                )?,
                _ => {
                    // a lone row is converted and read flat (`lone_row_reads_flat`)
                    let flat = lone_row_reads_flat(layer.output, real_tokens);
                    if !self.omission.conversion {
                        plan.push(if flat {
                            half_flat_stage(vas.half_hidden, vas.attention, HIDDEN)
                        } else {
                            self.half_stage(vas.half_hidden, vas.attention, HIDDEN, count)?
                        });
                    }
                    if !self.omission.matrix {
                        plan.push(
                            if flat && runs_lone_product(lone, layer.output, real_tokens, verify) {
                                self.lone_stage(
                                    layer.output,
                                    vas.projected,
                                    vas.half_hidden,
                                    false,
                                )?
                            } else if flat {
                                self.flat_row_stage(layer.output, vas.projected, vas.half_hidden)?
                            } else {
                                self.row_stage(
                                    layer.output,
                                    vas.projected,
                                    vas.half_hidden,
                                    count,
                                    real_tokens,
                                )?
                            },
                        );
                    }
                }
            }
            if !self.omission.normalization {
                plan.push(self.norm_stage(
                    vas.normed,
                    vas.hidden,
                    layer_norm + (HIDDEN * 4) as u64,
                    inverse,
                    epsilon,
                    vas.projected,
                    1.0,
                    vas.half_hidden,
                    norm_rows,
                )?);
            }
            // **Two projections of one activation that sit next to each other are one dispatch.**
            //
            // The single-stream path has joined these since it was written; this one dispatched them
            // separately and paid a packet for it. A packet costs about seven microseconds of drain
            // here — `TF-P02-053` measured the barrier bit at `2.7 ms` of a step whose floor without
            // it is `8.7` — so forty of them a step is worth the arithmetic below. The joined product
            // writes token-major over both row blocks, so the activation reads its input at twice the
            // row stride and finds the second half a row on; its *output* tile is unchanged, because
            // that is indexed by the contraction it walks and not by the rows it was handed.
            if let Some(frame) = tensor.as_mut() {
                self.tensor_feed(&mut plan, frame, index, &vas, count, real_tokens)?;
            } else {
                let joined_feed = layer.gate.joined(layer.up);
                let feed_stride = match joined_feed {
                    Some(joined) => {
                        if !self.omission.matrix {
                            plan.push(if runs_lone_product(lone, joined, real_tokens, verify) {
                                self.lone_stage(joined, vas.gate, vas.half_hidden, true)?
                            } else {
                                self.row_stage(
                                    joined,
                                    vas.gate,
                                    vas.half_hidden,
                                    count,
                                    real_tokens,
                                )?
                            });
                        }
                        joined.rows
                    }
                    None => {
                        if !self.omission.matrix {
                            plan.push(
                                if runs_lone_product(lone, layer.gate, real_tokens, verify) {
                                    self.lone_stage(layer.gate, vas.gate, vas.half_hidden, true)?
                                } else {
                                    self.row_stage(
                                        layer.gate,
                                        vas.gate,
                                        vas.half_hidden,
                                        count,
                                        real_tokens,
                                    )?
                                },
                            );
                        }
                        if !self.omission.matrix {
                            // The gate above already waited for the conversion both of them read, and
                            // they write different buffers, so this one does not wait again.
                            let mut dispatch =
                                if runs_lone_product(lone, layer.up, real_tokens, verify) {
                                    self.lone_stage(layer.up, vas.up, vas.half_hidden, true)?
                                } else {
                                    self.row_stage(
                                        layer.up,
                                        vas.up,
                                        vas.half_hidden,
                                        count,
                                        real_tokens,
                                    )?
                                };
                            dispatch.barrier = false;
                            plan.push(dispatch);
                        }
                        layer.gate.rows
                    }
                };
                let up_input = match joined_feed {
                    Some(_) => vas.gate + (layer.gate.rows * 4) as u64,
                    None => vas.up,
                };
                // a lone row is activated and read flat (`lone_row_reads_flat`): `SiluHalfFlat`'s
                // per-element instructions are `SiluHalf`'s, over the one row
                let flat = lone_row_reads_flat(layer.down, real_tokens);
                let steps = layer.gate.rows / 128;
                let shift = Self::width_slice_shift(steps)?;
                let arguments = vec![
                    (0, vas.half_feed),
                    (8, vas.gate),
                    (16, up_input),
                    (24, u64::from((-std::f32::consts::LOG2_E).to_bits())),
                    (28, u64::from(1.0f32.to_bits())),
                    // the tiled form's row stride, the flat form's count
                    (32, if flat { layer.gate.rows } else { feed_stride } as u64),
                    (36, u64::from(steps as u32 >> shift)),
                    // the bytes a group of sixteen tokens takes in the tile
                    (40, super::qwen::tile_group_bytes(layer.gate.rows) as u64),
                    (48, u64::from(shift)),
                ];
                if !self.omission.elementwise {
                    plan.push(if flat {
                        Dispatch {
                            program: Program::SiluHalfFlat,
                            workgroups: layer.gate.rows.div_ceil(FLAT_VALUES_A_WORKGROUP) as u32,
                            barrier: true,
                            arguments,
                        }
                    } else {
                        Dispatch {
                            program: Program::SiluHalf,
                            workgroups: ((count / 16) << shift) as u32,
                            barrier: true,
                            arguments,
                        }
                    });
                }
                if !self.omission.matrix {
                    plan.push(
                        if flat && runs_lone_product(lone, layer.down, real_tokens, verify) {
                            self.lone_stage(layer.down, vas.projected, vas.half_feed, false)?
                        } else if flat {
                            self.flat_row_stage(layer.down, vas.projected, vas.half_feed)?
                        } else {
                            self.row_stage(
                                layer.down,
                                vas.projected,
                                vas.half_feed,
                                count,
                                real_tokens,
                            )?
                        },
                    );
                }
            }
            // The last layer's residual has no normalization after it inside this plan — the output
            // head's does not belong to it — so that one is still added by a dispatch of its own.
            if index + 1 == layers.len() {
                plan.push(self.add_stage(
                    Program::F32Add,
                    real_tokens * HIDDEN,
                    &[(0, vas.hidden), (8, vas.hidden), (16, vas.projected)],
                    0.5,
                )?);
            }
        }
        // A stage that is not the last hands its residual over, after the last layer's add.
        if let Some(port) = self.stage.as_mut()
            && !port.last()
        {
            plan.push(port.export(0, vas.hidden, count * HIDDEN * 4)?);
        }
        self.dispatch_count = dispatched + plan.len();
        let stepped: Vec<usize> = ready.iter().map(|(seat, ..)| seat.index()).collect();
        Ok(DenseRowsPlan {
            plan,
            stepped,
            streamed,
            tensor,
        })
    }

    /// **Whether [`Self::truncate_sequence`] admits `seat`**, asked without moving anything: a
    /// spanned model asks every stage before the first one truncates (multi-GPU E1, M1).
    pub fn admit_truncation(&self, seat: Seat) -> io::Result<()> {
        seat_rules::admit_region(
            seat.index(),
            self.sequences,
            "a truncation names a cache region this engine does not hold",
        )
    }

    /// **Gives back every block `seat` holds above the one `positions` ends in, and answers how
    /// many went back to the pool.**
    ///
    /// The engine half of `BlockTable::truncate`: the map gives the blocks back and answers with the
    /// row that changed, and this puts that row on the card through [`Self::send_row`] — the same
    /// road every other change to a row takes — so the card never reads an entry naming a block the
    /// seat no longer holds.
    ///
    /// **Who calls it and with what** is the serving runtime's business: `ADR-0009` keeps a finished
    /// request's region for the next turn of the same conversation, so the dead part of a seat is
    /// everything above the prefix the *next* request reuses, known only when that request opens.
    ///
    /// **Why a block may move to another seat without being zeroed.** Once blocks come back, the
    /// free list hands them to whichever seat grows next, so seat 2 can be given a block seat 0
    /// wrote. That is within one security context, because this backend declares
    /// `ExecutionIsolationMode::SingleSecurityContext` with cross-tenant batching off, and nothing
    /// a kernel reads there is another seat's answer: a seat writes a position before any stage
    /// reads it as history, the attention's causal mask weights every key past the query by an
    /// exact zero, and the one tile read past a seat's prefix lands — through the tail fill — on a
    /// block that seat still owns. **This stops holding the moment the backend declares
    /// `PerSlot`**: a block handed to another tenant has to be zeroed first, and this function
    /// would have to do it.
    pub fn truncate_sequence(&mut self, seat: Seat, positions: usize) -> io::Result<usize> {
        self.admit_truncation(seat)?;
        // The count comes from the table, where each block is pushed and where it is tested; it
        // was a difference of the free list's length before and after, taken here, which no test
        // without a card could reach — a critic answered a constant and every suite stayed green.
        // **every lane of the seat at once** (`SeatLanes::rewind`, ADR-0069 amendment of 2026-12-05): a seat of one lane
        // is its region's own cut; a seat whose rings dropped the window `positions` reads is released whole
        let (_rewound, rows, returned) = {
            let tenta_pool_runtime::SeatPool { table, lanes, .. } = &mut self.pool;
            let tenta_cache::kv_table::KvTable::Whole(table) = table else {
                return Err(Self::not_one_table());
            };
            lanes
                .rewind(table, seat.index(), positions)
                .map_err(io::Error::other)?
        };
        for row in rows {
            let region = row.region();
            let _row = self.send_row(region, row)?;
        }
        Ok(returned)
    }

    /// Notes `positions` as every lane of `seat`'s promise (the spill order, the fill ahead and the drafter's contexts
    /// read it).
    fn grant_lanes(&mut self, seat: usize, positions: usize) {
        for lane in 0..self.pool.lanes.lanes() {
            let at = self.pool.lanes.region(seat, lane);
            if let Some(granted) = self.pool.granted.get_mut(at) {
                *granted = positions;
            }
        }
    }

    /// **Whether the budget holds the drafter's contexts of the promised seats** (Gemma 4's, the one-pool rule of
    /// 2026-12-08): their bytes still wanted are held ahead where the budget has them; where it does not, the free top
    /// key/value extents are given back for them (the records' own road, `give_back_kv_for`), and what is still short is
    /// answered as `(wanted, room)` blocks of this pool, for the host's room road. `None` where they fit.
    ///
    /// # Errors
    /// A card that refuses a wait or an unmap of the give.
    fn drafter_room_short(&mut self) -> io::Result<Option<(usize, usize)>> {
        let wanted = self.drafter_records_wanted();
        let Some(ledger) = self.pool_ledger.clone() else {
            return Ok(None);
        };
        if wanted == 0 || self.pool.extents.is_none() {
            return Ok(None);
        }
        let mut free = ledger.available();
        if wanted > free {
            let (spill_reach, whole) =
                (self.pool.spill_jobs.card_reach(), self.whole_on_one_card());
            let (pool, mut device) = crate::kernels::schedule::AmdPoolEngine::pool_parts(self);
            pool.give_back_kv_for(
                &mut tenta_pool_runtime::Paired::new(&mut device.arenas, &mut device.compute),
                wanted - free,
                spill_reach,
                whole,
            )?;
            free = ledger.available();
        }
        // (the extents are mapped now, at the promise: no pass the gate prices maps memory)
        if wanted <= free && self.back_promised_contexts() {
            return Ok(None);
        }
        let free = ledger.available();
        let wanted = self.drafter_records_wanted();
        if wanted <= free {
            return Ok(None);
        }
        let short = wanted - free;
        let block = self
            .pool
            .extents
            .map_or(1, |extents| {
                self.pool.extent_charge(self.pool_ledger.as_deref())
                    / extents.extent_blocks.max(1) as u64
            })
            .max(1);
        let room = self.pool.table.free_blocks();
        Ok(Some((room + short.div_ceil(block) as usize, room)))
    }

    /// **Promises `seat`'s lanes enough blocks to reach `positions`** (`SeatLanes::reserve`: every lane at once, a
    /// refusal changing none), the table's answer.
    fn reserve_lanes(
        &mut self,
        seat: usize,
        positions: usize,
    ) -> io::Result<tenta_cache::CapacityResult<()>> {
        let tenta_pool_runtime::SeatPool { table, lanes, .. } = &mut self.pool;
        let tenta_cache::kv_table::KvTable::Whole(table) = table else {
            return Err(Self::not_one_table());
        };
        Ok(lanes.reserve(table, seat, positions))
    }

    /// **Promise `seat` enough blocks to hold `positions`, or answer the shortfall.**
    ///
    /// `Ok(None)` is promised. `Ok(Some((wanted, room)))` is the blocks it would take beyond what the
    /// seat holds and the room there is — an answer, not an error, because the caller's next move is
    /// to make room and ask again. Zero positions releases the promise. See `BlockTable::reserve`.
    pub fn reserve_sequence(
        &mut self,
        seat: Seat,
        positions: usize,
    ) -> io::Result<Option<(usize, usize)>> {
        let region = seat.index();
        seat_rules::admit_region(
            region,
            self.sequences,
            "a reservation names a cache region this engine does not hold",
        )?;
        let live = self.pool.table.promised_regions();
        let before = self
            .pool
            .granted
            .get(self.pool.lanes.region(region, 0))
            .copied()
            .unwrap_or(0);
        // **A pool backed on demand backs what the promise lacks** and asks again (the mixed
        // engine's rule at its own promise): a budget that cannot answers the room the table has
        // after the backing (a backing that stopped short keeps the extents it mapped), never
        // the room before it, which a fresh pool answers as nothing; a seat of several lanes is
        // answered its whole lack a room, so it is asked at most once a lane (`promise_backed`)
        let asks = if self.pool.extents.is_some() {
            self.pool.lanes.lanes()
        } else {
            0
        };
        let answer = tenta_pool_runtime::promise_backed(
            self,
            asks,
            |engine| seat_rules::shortfall(engine.reserve_lanes(region, positions)?),
            |engine, blocks| {
                let limit = engine.pool.table.block_limit();
                let _ = engine.back_on_demand(blocks)?;
                Ok(engine.pool.table.block_limit() > limit)
            },
        )?;
        // **A seat promised past the card backs the card first** (ADR-0069 amendment of 2026-12-08): its full lanes'
        // promise counts the store, so the promise backed nothing; as much of what its lanes still map as the card's
        // budget backs is backed now, as a promise from the card alone backed it, so its blocks land on the card before
        // any of them spills and its prompt never waits for a backing (a budget short of it answers what it backed)
        if answer.is_none()
            && self.pool.extents.is_some()
            && let tenta_cache::kv_table::KvTable::Whole(table) = &self.pool.table
        {
            let lanes = &self.pool.lanes;
            let regions = (0..lanes.lanes()).map(|lane| lanes.region(region, lane));
            let past = regions.clone().any(|at| table.promised_past_the_card(at));
            let unmapped: usize = regions
                .map(|at| {
                    let promised = table.promised(at).unwrap_or(0);
                    promised.saturating_sub(table.held(at).unwrap_or(0))
                })
                .sum();
            let short = unmapped.saturating_sub(table.free_blocks());
            if past && short > 0 {
                let _ = self.back_on_demand(short)?;
            }
        }
        // **A promise against the host store holds every live seat's keep tail on the card** (the
        // mixed engine's rule, `SeatPool::store_promise_drafts`): a new live seat is promised
        // only while every promised seat's keep tail fits what the card can give; nothing on a
        // pool without a store. This engine's verify takes no record of `P` (its records demand
        // answers no verify record), so a seat it promises always drafts
        if answer.is_none()
            && self.pool.table.promised_regions() > live
            && let Err(shortfall) = self.pool.store_promise_drafts(
                region,
                self.pool_ledger.as_deref(),
                (Self::keep_tail_blocks(), self.sequences),
                self,
                self,
            )
        {
            // the region held no promise before this one
            self.reserve_lanes(region, 0)?.map_err(io::Error::other)?;
            return Ok(Some(shortfall));
        }
        // the spill order and the fill ahead read which seats hold a promise (a live request), each lane's region
        if answer.is_none() {
            self.grant_lanes(region, positions);
            // **the drafter's context is promised with the blocks** (the one-pool rule of 2026-12-08): where the budget
            // cannot hold the promised seats' contexts, the promise is taken back and the room it lacks answered, which
            // the host's room road makes as for any block (a cached prefix dropped, an idle seat spilled, or a wait)
            if let Some(short) = self.drafter_room_short()? {
                self.reserve_lanes(region, before)?
                    .map_err(io::Error::other)?;
                self.grant_lanes(region, before);
                return Ok(Some(short));
            }
        }
        Ok(answer)
    }

    /// How many blocks `seat`'s region holds now; zero for a seat this engine does not hold.
    #[must_use]
    pub fn held_blocks(&self, seat: Seat) -> usize {
        // (a seat of lanes holds its blocks counted from position zero, `SeatLanes::held_end`; one lane is its region)
        self.table().map_or(0, |map| {
            if self.pool.lanes.lanes() == 1 {
                seat_rules::held_by(map, seat.index())
            } else {
                self.pool.lanes.held_end(map, seat.index()).unwrap_or(0)
            }
        })
    }

    // ---- prefix blocks shared between seats (ABI 26 group 28, ADR-0052) ------------------------

    /// **Takes a prefix handle's reference on `seat`'s first `positions` positions**, a positive
    /// whole number of blocks the seat holds, and answers the physical blocks in order. They are
    /// frozen in the seat from here on: no step of this engine writes below them again.
    pub fn share_prefix(&mut self, seat: Seat, positions: usize) -> io::Result<Vec<u32>> {
        seat_rules::admit_region(
            seat.index(),
            self.sequences,
            "a published prefix names a cache region this engine does not hold",
        )?;
        let block = self.geometry.block_positions();
        if positions == 0 || !positions.is_multiple_of(block) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a published prefix is a positive whole number of cache blocks",
            ));
        }
        // **a seat of ring lanes shares each lane from its head** (ADR-0069 amendment of 2026-12-05, decision 7; ABI 73):
        // the handle holds the window its end reads, in lane order, and attaches only at that end
        if self.pool.lanes.lanes() > 1 {
            let tenta_pool_runtime::SeatPool { table, lanes, .. } = &mut self.pool;
            let tenta_cache::kv_table::KvTable::Whole(table) = table else {
                return Err(Self::not_one_table());
            };
            return lanes
                .share_lanes(table, seat.index(), positions)
                .map_err(io::Error::other);
        }
        self.pool
            .table
            .share(seat.index(), positions / block)
            .map_err(io::Error::other)
    }

    /// **Whether this engine's seats hold ring lanes** (ADR-0069 amendment of 2026-12-05): a prefix handle of one holds
    /// each lane from its head and attaches only at its own end (ABI 73).
    #[must_use]
    pub fn ring_lanes(&self) -> bool {
        self.pool.lanes.lanes() > 1
    }

    /// **Maps a prefix handle's `blocks`, the handle of `[0, positions)`, as the beginning of the empty `seat`**, and
    /// puts the rows on the card. The seat stands at `positions`, every block frozen; nothing is copied. A seat of ring
    /// lanes takes each lane's part from its head ([`tenta_pool_runtime::SeatLanes::adopt_lanes`]), so it stands only at
    /// the handle's own end.
    pub fn adopt_prefix(&mut self, seat: Seat, positions: usize, blocks: &[u32]) -> io::Result<()> {
        seat_rules::admit_region(
            seat.index(),
            self.sequences,
            "an attached prefix names a cache region this engine does not hold",
        )?;
        if self.pool.lanes.lanes() > 1 {
            let rows = {
                let tenta_pool_runtime::SeatPool { table, lanes, .. } = &mut self.pool;
                let tenta_cache::kv_table::KvTable::Whole(table) = table else {
                    return Err(Self::not_one_table());
                };
                lanes
                    .adopt_lanes(table, seat.index(), positions, blocks)
                    .map_err(io::Error::other)?
            };
            for row in rows {
                let _row = self.send_row(row.region(), row)?;
            }
            return Ok(());
        }
        let mapped = self
            .pool
            .table
            .adopt(seat.index(), blocks)
            .map_err(io::Error::other)?;
        let _row = self.send_row(seat.index(), mapped)?;
        Ok(())
    }

    /// **Gives a prefix handle's references back**, answering how many blocks reached the free
    /// list (a block a seat still maps stays where it is).
    pub fn unshare_prefix(&mut self, blocks: &[u32]) -> io::Result<usize> {
        self.pool.table.unshare(blocks).map_err(io::Error::other)
    }

    /// **The positions of `seat` no step may write**: the frozen blocks a published or attached
    /// prefix holds. Zero for a seat this engine does not hold.
    #[must_use]
    pub fn frozen_positions(&self, seat: Seat) -> usize {
        self.frozen_end(seat.index())
    }

    /// **The positions of seat `seat` no step may write**, from position zero: one lane's region's frozen blocks, or on
    /// a pool of lanes every lane's from its own origin (`SeatLanes::frozen_end`: a ring's frozen count is of the
    /// blocks it still holds).
    fn frozen_end(&self, seat: usize) -> usize {
        if self.pool.lanes.lanes() == 1 {
            return self
                .pool
                .table
                .frozen_positions(self.pool.lanes.region(seat, 0))
                .unwrap_or(0);
        }
        self.table()
            .ok()
            .and_then(|table| self.pool.lanes.frozen_end(table, seat).ok())
            .unwrap_or(0)
    }

    /// **The card's room a handle of `blocks` gives back when dropped** (its last-held blocks and, on ring lanes, what
    /// the live rings' take shrinks by: [`BlockTable::prefix_room_given`], ABI 81), and how many of `seat`'s blocks the
    /// seat is the last holder of: what a drop and a cut to nothing would free (ABI 26 `get_prefix_holding`).
    #[must_use]
    pub fn prefix_holding(&self, blocks: &[u32], seat: Seat) -> (usize, usize) {
        // a seat of ring lanes is its lanes' regions, every one of them (`SeatLanes::last_held`); one lane its region
        let seat_held = if self.pool.lanes.lanes() > 1 {
            self.table()
                .ok()
                .and_then(|table| self.pool.lanes.last_held(table, seat.index()).ok())
                .unwrap_or(0)
        } else {
            self.pool.table.region_last_held(seat.index()).unwrap_or(0)
        };
        (self.pool.table.prefix_room_given(blocks), seat_held)
    }

    /// **The blocks only prefix handles hold**, for the pool's report.
    #[must_use]
    pub fn cached_only_blocks(&self) -> usize {
        self.table().map_or(0, BlockTable::cached_only_blocks)
    }

    // ---- prefix transfer images (ABI 28 group 30, ADR-0054) ------------------------------------

    /// **One block's key bytes and value bytes, and the layers a transfer image walks**: this
    /// engine's part of an image's header.
    pub fn transfer_block_bytes(&self) -> io::Result<(usize, usize, usize)> {
        let (key, value) = self.layer_prefix_bytes(self.geometry.block_positions())?;
        Ok((key, value, self.key_cache.len()))
    }

    /// **Begins the export of a prefix handle's `blocks` through this card's banks**
    /// ([`Self::read_export`]): every layer's key bytes of the blocks in order, then its value
    /// bytes — the layout [`Self::restore_prefix_bytes`] reads, so the image goes back into any
    /// seat — and answers the bytes. The copy engine starts filling the first two banks at once;
    /// nothing of the cache moves.
    pub fn export_blocks(&mut self, blocks: &[u32], handle: u64) -> io::Result<usize> {
        use crate::kernels::transfer::CopyDirection;
        self.transfer.end(&self.transfer_resolve());
        self.importing = None;
        let (pieces, bytes) = self.export_pieces(blocks, handle)?;
        // every plan that wrote what the copies read has finished
        self.runner.finish_pending()?;
        self.runner.wait_behind()?;
        let resolve = self.transfer_resolve();
        self.transfer.begin(
            self.runner.context(),
            (
                CopyDirection::Out,
                crate::kernels::transfer::StreamOf::Prefix,
            ),
            &pieces,
            bytes,
            &resolve,
        )?;
        Ok(bytes)
    }

    /// The pieces of the export of a prefix handle's `blocks`, and their bytes: every layer's key
    /// bytes of the blocks in order, then its value bytes; then, where this card's drafter holds the handle's context
    /// ([`Self::drafter_part`]), the drafter's part of the image (ADR-0054 amendment of 2026-12-11).
    fn export_pieces(
        &mut self,
        blocks: &[u32],
        handle: u64,
    ) -> io::Result<(Vec<crate::kernels::transfer::ImagePiece>, usize)> {
        use crate::kernels::transfer::{block_runs, image_pieces};
        let (key, value, _) = self.transfer_block_bytes()?;
        let (mut pieces, bytes) =
            image_pieces(&self.layer_cache_vas(), &block_runs(blocks), (key, value))?;
        let Some(image) = self
            .gemma4_program_mut()
            .and_then(crate::kernels::gemma4::Gemma4Engine::dflash_mut)
            .and_then(|drafter| drafter.image_of(handle))
        else {
            return Ok((pieces, bytes));
        };
        let (more, carried) = self.drafter_pieces(&image, bytes)?;
        pieces.extend(more);
        Ok((pieces, bytes + carried))
    }

    /// **This card's drafter part of `handle`'s image** (`(state bytes, drafter positions)` of the card's header record,
    /// ADR-0054 amendment of 2026-12-11): the bytes of the drafter's context the handle holds from zero, and its
    /// positions; zero in both where the card holds no drafter or the handle no context of it.
    pub(crate) fn drafter_part(&mut self, handle: u64) -> (u64, u32) {
        let Some(drafter) = self
            .gemma4_program_mut()
            .and_then(crate::kernels::gemma4::Gemma4Engine::dflash_mut)
        else {
            return (0, 0);
        };
        let Some(image) = drafter.image_of(handle) else {
            return (0, 0);
        };
        match u32::try_from(image.positions) {
            Ok(positions) => (drafter.image_bytes(image.positions) as u64, positions),
            Err(_) => (0, 0),
        }
    }

    /// **The pieces of a drafter's part of an image**, from `at` in the card's part, and their bytes: every table layer's
    /// keys of `image.blocks` then their values, then every sliding layer's keys of `image.window` then their values, in
    /// the drafter's arenas past the target's in [`Self::transfer_resolve`]. Refused where the bytes are not the part's.
    fn drafter_pieces(
        &self,
        image: &tenta_pool_runtime::draft_contexts::DraftContextImage,
        at: usize,
    ) -> io::Result<(Vec<crate::kernels::transfer::ImagePiece>, usize)> {
        use crate::kernels::transfer::block_runs;
        use tenta_pool_runtime::ArenaId;
        let drafter = self
            .gemma4_drafter()
            .ok_or_else(|| io::Error::other("a drafter part on a card with no drafter"))?;
        let (full, sliding) = drafter.image_layers();
        let block =
            tenta_pool_runtime::draft_contexts::DRAFT_BLOCK * crate::kernels::dflash::CACHE_ROW * 2;
        let base = 2 * self.key_cache.len();
        let arena = |index: usize| u32::try_from(base + index).map(ArenaId).ok();
        let resolve = self.transfer_resolve();
        let mut pieces = Vec::new();
        let mut bytes = 0_usize;
        for (first, layers, blocks) in
            [(0, full, &image.blocks), (2 * full, sliding, &image.window)]
        {
            if layers == 0 || blocks.is_empty() {
                continue;
            }
            let arenas = (0..layers)
                .map(|layer| Some((arena(first + layer)?, arena(first + layers + layer)?)))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| io::Error::other("a drafter arena past an id"))?;
            let (part, part_bytes) = tenta_pool_runtime::transfer::image_pieces(
                &resolve,
                &arenas,
                &block_runs(blocks),
                (block, block),
            )
            .map_err(io::Error::from)?;
            pieces.extend(part.into_iter().map(|mut piece| {
                piece.image += at + bytes;
                piece
            }));
            bytes += part_bytes;
        }
        if bytes != drafter.image_bytes(image.positions) {
            return Err(io::Error::other(format!(
                "a drafter part of {bytes} bytes where its positions take {}",
                drafter.image_bytes(image.positions)
            )));
        }
        Ok((pieces, bytes))
    }

    /// Gemma 4's drafter on this card, where this engine's program holds one.
    fn gemma4_drafter(&self) -> Option<&crate::kernels::gemma4::dflash::Gemma4Drafter> {
        self.gemma4_program()
            .and_then(crate::kernels::gemma4::Gemma4Engine::dflash)
    }

    /// **Enqueues the export of a prefix handle's `blocks` straight into `spans`** (ABI 54 group
    /// 44) under `ticket` and answers the bytes: the copies read frozen blocks no step writes, so
    /// they run beside every step; an export through the banks in progress is forgotten.
    pub(crate) fn enqueue_export(
        &mut self,
        ticket: u64,
        (blocks, handle): (&[u32], u64),
        spans: &[crate::kernels::transfer::HostSpan],
        within: (usize, usize),
    ) -> io::Result<usize> {
        use crate::kernels::transfer::{CopyDirection, clip_pieces, span_copies};
        let (whole, bytes) = self.export_pieces(blocks, handle)?;
        // a window of the image (ABI 55) is this part's range `within` of it
        let pieces = clip_pieces(&whole, within)?;
        let resolve = self.transfer_resolve();
        let copies = span_copies(
            &pieces,
            spans,
            CopyDirection::Out,
            &resolve,
            self.transfer.regions(),
        )?;
        self.runner.finish_pending()?;
        self.runner.wait_behind()?;
        self.transfer.forget_export();
        let context = self.runner.context().clone();
        let touches = crate::kernels::transfer::piece_ranges(&resolve, &pieces)?;
        self.transfer.enqueue_job(
            &context,
            ticket,
            CopyDirection::Out,
            copies,
            touches,
            &resolve,
        )?;
        Ok(bytes)
    }

    /// **Copies `into.len()` bytes of the export in progress from `at`**, out of the banks the copy
    /// engine fills; refused when no export is in progress or the range runs past it.
    pub fn read_export(&mut self, at: usize, into: &mut [u8]) -> io::Result<()> {
        if self.transfer.direction() != Some(crate::kernels::transfer::CopyDirection::Out) {
            return Err(io::Error::other("no transfer export is in progress"));
        }
        self.transfer.read(at, into, &self.transfer_resolve())
    }

    /// **Makes this card's queue and banks if it has none**, moving nothing: asked before an import
    /// claims a block, so a queue or pages the system refuses are a miss with nothing moved.
    pub fn prepare_transfer(&mut self) -> io::Result<()> {
        self.transfer.prepare(self.runner.context())
    }

    /// **Makes this card's copy queue if it has none**, and no bank: what an import as a job of the
    /// queue goes through (ABI 54 group 44).
    pub fn prepare_transfer_queue(&mut self) -> io::Result<()> {
        self.transfer.prepare_queue(self.runner.context())
    }

    /// **Claims the selected, empty seat's first `positions` positions for an image** and answers
    /// the pieces its key/value bytes land in: every layer's keys then values (the layout
    /// [`Self::export_blocks`] writes), their bytes and the block runs claimed. Every plan before the copies (the row) has
    /// finished.
    ///
    /// **A card's part of `part` bytes past its key/value bytes carries a drafter's part** (ADR-0054 amendment of
    /// 2026-12-11): where it is this card's drafter's part for `positions`, the drafter adopts the seat's context and
    /// the part lands in its blocks, so the seat drafts from its first row; otherwise the part is passed over (no piece
    /// names it) and the seat drafts nothing until it starts again, as before. The answer's bytes are the whole part's.
    fn import_pieces(&mut self, positions: usize, part: usize) -> io::Result<ImportPieces> {
        use crate::kernels::transfer::image_pieces;
        let (key, value, layers) = self.transfer_block_bytes()?;
        let needed = self.prefix_bytes(positions)?;
        let claimed = self.claim_runs(0, positions, PrefixDirection::In)?;
        let (mut pieces, bytes) =
            image_pieces(&self.layer_cache_vas(), claimed.runs(), (key, value))?;
        if !needed.is_exactly(bytes) || layers != self.key_cache.len() || part < bytes {
            return Err(io::Error::other(format!(
                "a transfer plan addresses {bytes} host bytes of an image the prefix's size is not"
            )));
        }
        let carried = part - bytes;
        let seat = self.active_sequence.index();
        let adopted = self
            .gemma4_program_mut()
            .and_then(crate::kernels::gemma4::Gemma4Engine::dflash_mut)
            .and_then(|drafter| {
                if carried > 0 && carried == drafter.image_bytes(positions) {
                    drafter.adopt_image(seat, positions)
                } else {
                    drafter.release(seat);
                    None
                }
            });
        if let Some(image) = adopted {
            match self.drafter_pieces(&image, bytes) {
                Ok((more, _)) => pieces.extend(more),
                Err(error) => {
                    if let Some(drafter) = self
                        .gemma4_program_mut()
                        .and_then(crate::kernels::gemma4::Gemma4Engine::dflash_mut)
                    {
                        drafter.release(seat);
                    }
                    eprintln!("tenta-backend-amd gemma4_drafter_image_refused {error}");
                }
            }
        }
        self.runner.finish_pending()?;
        self.runner.wait_behind()?;
        Ok((pieces, part, claimed.runs().to_vec()))
    }

    /// **Claims the selected, empty seat's first `positions` positions and begins an import of an
    /// image's key/value bytes into them through this card's banks** ([`Self::write_import`], then
    /// [`Self::settle_import`]), copied as the banks fill. A failure leaves the caller to give the
    /// seat back.
    pub fn map_import(&mut self, positions: usize, part: usize) -> io::Result<()> {
        use crate::kernels::transfer::CopyDirection;
        self.transfer.end(&self.transfer_resolve());
        self.importing = None;
        let (pieces, bytes, _) = self.import_pieces(positions, part)?;
        let resolve = self.transfer_resolve();
        self.transfer.begin(
            self.runner.context(),
            (
                CopyDirection::In,
                crate::kernels::transfer::StreamOf::Prefix,
            ),
            &pieces,
            bytes,
            &resolve,
        )?;
        // the seat is the import's until it settles or ends: no spill chooses its blocks
        self.importing = Some(self.active_sequence.index());
        Ok(())
    }

    /// **Claims the selected, empty seat's first `positions` positions and enqueues an import of an
    /// image's key/value bytes straight from `spans`** (ABI 54 group 44) under `ticket`, answering the block runs claimed
    /// (a tensor group's ranks must claim one map, `tenta_pool_runtime::transfer::map_on_every_rank`). The seat is
    /// the caller's import-pending seat, which no word reads until the job is retired. A failure
    /// leaves the caller to give the seat back.
    pub(crate) fn enqueue_import(
        &mut self,
        ticket: u64,
        positions: usize,
        spans: &[crate::kernels::transfer::HostSpan],
    ) -> io::Result<Vec<(u32, usize)>> {
        use crate::kernels::transfer::{CopyDirection, span_copies};
        let part = spans.iter().map(|span| span.bytes).sum();
        let (pieces, _, runs) = self.import_pieces(positions, part)?;
        let resolve = self.transfer_resolve();
        let copies = span_copies(
            &pieces,
            spans,
            CopyDirection::In,
            &resolve,
            self.transfer.regions(),
        )?;
        let context = self.runner.context().clone();
        let touches = crate::kernels::transfer::piece_ranges(&resolve, &pieces)?;
        self.transfer.enqueue_job(
            &context,
            ticket,
            CopyDirection::In,
            copies,
            touches,
            &resolve,
        )?;
        self.moving_seats
            .push((ticket, self.active_sequence.index()));
        Ok(runs)
    }

    /// Writes `bytes` of the import in progress at `at`, in order.
    pub fn write_import(&mut self, at: usize, bytes: &[u8]) -> io::Result<()> {
        self.transfer.write(at, bytes, &self.transfer_resolve())
    }

    /// **Completes the import in progress**: its last copies waited.
    pub fn settle_import(&mut self) -> io::Result<()> {
        self.importing = None;
        self.transfer.finish(&self.transfer_resolve())
    }

    /// **Ends the transfer in progress on this card**, its copies waited; the banks stay.
    pub fn end_transfer(&mut self) {
        self.importing = None;
        self.transfer.end(&self.transfer_resolve());
    }

    /// **Ends an export in progress on this card**, and nothing else.
    pub fn end_export(&mut self) {
        if self.transfer.direction() == Some(crate::kernels::transfer::CopyDirection::Out) {
            self.transfer.end(&self.transfer_resolve());
        }
    }

    /// The `gpu_id` of the card this engine runs on.
    pub(crate) fn gpu_id(&self) -> u32 {
        self.runner.context().gpu_id()
    }

    /// Whether the card holds a given-back piece of any account not yet credited (the mixed
    /// engine's `card_parked`).
    pub(crate) fn card_parked(&self) -> bool {
        self.runner.context().parked_credits().waiting(None) > 0
    }

    /// The card's given-back pieces not yet credited, of every account.
    pub(crate) fn card_parked_pieces(&self) -> usize {
        self.runner.context().parked_credits().waiting(None)
    }

    /// The card's parked pieces retired and credited ([`crate::kernels::schedule::credit_parked_on`]).
    pub(crate) fn credit_card_parked(&mut self) -> u64 {
        crate::kernels::schedule::credit_parked_on(self.runner.context())
    }

    /// **This card's transfer staging**: its copy queue's jobs, polled, cancelled and retired by
    /// the model's group 44 words.
    pub(crate) fn card_transfer(&mut self) -> &mut crate::kernels::transfer::CardTransfer {
        &mut self.transfer
    }

    /// **Where this card's transfer copies lie now**: every layer's key cache, then every value
    /// cache, at one block's bytes. Built at each call that feeds or drains the card's jobs and
    /// never kept, so a job's places are resolved where the caches hold them at submit; a geometry
    /// that answers no block's bytes lays no piece (`image_pieces` refuses an empty block), so no
    /// copy names a block of it.
    pub(crate) fn transfer_resolve(&self) -> crate::kernels::schedule::AmdResolve {
        let (key, value) = self
            .layer_prefix_bytes(self.geometry.block_positions())
            .unwrap_or((0, 0));
        // (Gemma 4's drafter's arenas past the target's: an image's drafter part, ADR-0054 amendment of 2026-12-11)
        let drafter = self
            .gemma4_drafter()
            .map(crate::kernels::gemma4::dflash::Gemma4Drafter::image_arenas)
            .unwrap_or_default();
        crate::kernels::transfer::image_resolve_beside(
            &self.layer_cache_vas(),
            (key, value),
            &drafter,
        )
        .0
        // (a pool with a disk tier names its deep ids as the tier's places)
        .with_deep(self.transfer.deep_geometry())
    }

    /// Whether the pool's host store has a disk tier below it (the table's deep slots).
    #[must_use]
    pub fn holds_disk_tier(&self) -> bool {
        self.pool.table.deep_slots() > 0
    }

    /// **The blocks one staged seat reaches below the host store** (decision 8 of ADR-0069's
    /// amendment of 2026-11-23, the mixed engine's word): the table's stage window, zero for a
    /// pool with none.
    #[must_use]
    pub fn stage_reach_blocks(&self) -> usize {
        self.pool.table.stage_window()
    }

    /// The spills this engine's pool has in flight.
    #[cfg(test)]
    pub(crate) fn spill_jobs_in_flight(&self) -> usize {
        self.pool.spill_jobs.len()
    }

    /// [`crate::kernels::deep_store::disk_tier_seat_of`] over this engine's pool.
    #[cfg(test)]
    pub(crate) fn disk_tier_seat(&self, seat: usize) -> io::Result<(usize, usize, usize, u64)> {
        // (a seat of lanes holds its blocks over its lanes' regions: their deep blocks together)
        let mut tier = (0, 0, 0, 0);
        for (region, _) in self.pool.lanes.lane_regions(seat) {
            let (slots, free, held, shifted) =
                crate::kernels::deep_store::disk_tier_seat_of(&self.pool, region)?;
            tier = (slots, free, tier.2 + held, shifted);
        }
        Ok(tier)
    }

    /// [`crate::kernels::deep_store::deep_leading_seat_of`] over this engine's pool.
    #[cfg(test)]
    pub(crate) fn deep_leading_seat(&self, seat: usize) -> io::Result<usize> {
        crate::kernels::deep_store::deep_leading_seat_of(&self.pool, self.full_lane_region(seat))
    }

    /// **The region of `seat`'s first full lane** (a card test's reading): the lane whose blocks run from position
    /// zero, so its leading blocks are the seat's oldest; a seat of one lane is its own region.
    #[cfg(test)]
    fn full_lane_region(&self, seat: usize) -> usize {
        let lanes = &self.pool.lanes;
        (0..lanes.lanes())
            .find(|&lane| lanes.window(lane).is_none())
            .map_or(seat, |lane| lanes.region(seat, lane))
    }

    /// **Moves this card's jobs on without waiting** ([`crate::kernels::transfer::CardTransfer::advance`]
    /// over [`Self::transfer_resolve`]); a card with no copy queue has nothing to move, and no
    /// resolve is built for it.
    pub(crate) fn advance_card_jobs(&mut self) {
        if !self.transfer.has_queue() {
            return;
        }
        let resolve = self.transfer_resolve();
        self.transfer.advance(&resolve);
    }

    /// **Removes job `ticket` once nothing of it is in flight**
    /// ([`crate::kernels::transfer::CardTransfer::retire_job`] over [`Self::transfer_resolve`]).
    pub(crate) fn retire_card_job(
        &mut self,
        ticket: u64,
    ) -> Option<crate::kernels::transfer::JobProgress> {
        let resolve = self.transfer_resolve();
        let progress = self.transfer.retire_job(ticket, &resolve);
        // (a job still copying is kept and answers pending: its seat stays held)
        if !progress
            .is_some_and(|progress| progress.state == crate::kernels::transfer::JobState::Pending)
        {
            self.moving_seats.retain(|(job, _)| *job != ticket);
        }
        progress
    }

    /// **Ends job `ticket` now** ([`crate::kernels::transfer::CardTransfer::abandon_job`] over
    /// [`Self::transfer_resolve`]); `false` for no such job.
    pub(crate) fn abandon_card_job(&mut self, ticket: u64) -> bool {
        let resolve = self.transfer_resolve();
        self.moving_seats.retain(|(job, _)| *job != ticket);
        self.transfer.abandon_job(ticket, &resolve)
    }

    /// The card a region of this engine's model is registered on.
    pub(crate) fn transfer_context(&self) -> crate::submit::NativeContext {
        self.runner.context().clone()
    }

    /// **Whether a prompt chunk on `seat` from `base` would be admitted**, with nothing moved
    /// (TF-P02-100, ADR-0058): no frozen block written and, for a chunk [`Self::prefill_packed`]
    /// would take, its padded run inside the cache — so `prefill_rows` refuses a call before any of
    /// its chunks runs.
    pub fn admit_prompt_chunk(&self, seat: Seat, base: usize, tokens: usize) -> io::Result<()> {
        self.admit_unfrozen(seat.index(), base)?;
        if (2..=HEAD_TOKENS).contains(&tokens)
            && let Err(refusal) = self.geometry.span(base, HEAD_TOKENS)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a prompt chunk at {base}: {refusal}"),
            ));
        }
        Ok(())
    }

    /// **Refuses a write that would land in a frozen block** (ADR-0052): a step of `seat` whose
    /// first written position lies below what a published or attached prefix holds (every lane's frozen blocks from its
    /// own origin, `SeatLanes::frozen_end`: a ring's frozen count is of the blocks it still holds).
    fn admit_unfrozen(&self, seat: usize, first: usize) -> io::Result<()> {
        let frozen = self.frozen_end(seat);
        if first < frozen {
            // The table's own refusal, so it crosses the plugin boundary as a cache refusal and not
            // as a lost device (`plugin::error::device_refusal`).
            return Err(io::Error::other(
                tenta_cache::CapacityRefusal::FrozenBlock {
                    region: seat,
                    block: first / self.geometry.block_positions().max(1),
                },
            ));
        }
        Ok(())
    }

    /// **Where this engine put what it needed, and what the card's retention owner held when that
    /// was read.** See [`Placement`].
    ///
    /// The card is read here rather than remembered, so the plan reports what the counter says now
    /// and not what it said when the engine opened. The retention report is read last, where it was
    /// read when it was a field of the plan, and travels beside it rather than inside it: it is this
    /// backend's vocabulary and the plan is `tenta-placement`'s (ADR-0032; TF-P02-068 slice S2).
    pub fn placement(&self) -> io::Result<(Placement, crate::memory::RetentionReport)> {
        let ledger = self.runner.context().resident();
        // **The weights' device part off the arena's own seam, and both cache figures off the cache
        // arenas' own seams**, since every one of them can be split (slice D2). There is no number
        // at this call site for a later edit to replace: the arenas are the argument.
        let plan = self.program.weights().placement(
            self.opened_with,
            self.runner.context().device_memory()?.available(),
            self.weight_bytes,
            &[&self.key_cache, &self.value_cache],
            self.one_budget_bytes(),
            (ledger.on_the_card(), ledger.in_host_memory()),
        );
        Ok((plan, self.runner.context().retention_report()))
    }

    /// **The bytes of the weight arena this engine holds**: the whole model, a pipeline stage's
    /// part, or a tensor-group rank's shards and the replicated tensors (ADR-0049 slice S24-4).
    #[must_use]
    pub const fn weight_arena_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// **The pool's bytes under the one byte budget** (what its account of the card's budget has
    /// mapped now: the extents of its arenas backed so far), `None` for every other pool
    /// kind: what the placement report's `cache_bytes` sums over a span's stages or a group's ranks.
    #[must_use]
    pub fn one_budget_bytes(&self) -> Option<u64> {
        self.pool_ledger.as_ref().map(|ledger| ledger.own_mapped())
    }

    /// **The cap the cut put on this pool's account of its card's budget** (ABI 52), `None` where it
    /// put none (no `@budget`, a ledger of its own).
    #[must_use]
    pub(crate) const fn account_cap(&self) -> Option<u64> {
        self.pool.account_cap
    }

    /// **This card's figures of [`crate::kernels::schedule::ImportFit`] for an image of `blocks`
    /// blocks**: the dense pool's range is cut to what `min(P, @budget)` pays for (under the one
    /// byte budget its extents are backed as mappings need them, `Self::row_for`), so the blocks
    /// it could ever hand out are its whole pool, with no host store; its budget is `None` (fixed
    /// at the cut), as a pool cut at its size's is.
    #[must_use]
    pub(crate) fn import_fit(&self, blocks: usize) -> crate::kernels::schedule::ImportFit {
        let pool = self.kv_pool();
        crate::kernels::schedule::ImportFit {
            image_blocks: blocks,
            // (an image lands on the card alone: a store's slots take none of it)
            card_blocks: self.pool.extents.map_or_else(
                || self.pool.table.pool_blocks(),
                |extents| extents.pool_blocks,
            ),
            store_blocks: 0,
            keep_blocks: 0,
            budget: None,
            fixed: 0,
            block_bytes: (pool.bytes() / (pool.blocks().max(1) as u64)).max(1),
        }
    }

    /// **The pool behind the cache**: blocks held, blocks free, and the bytes of its key and value
    /// arenas over every layer — both pieces of each, the card's and the host's, since slice D2
    /// (the placement line says which part is where).
    #[must_use]
    pub fn kv_pool(&self) -> KvPool {
        // (under a host store the card's blocks and the store's, `SeatPool::report_blocks`)
        let (blocks, free) = self.pool.report_blocks();
        // **a pool backed on demand reports the blocks its budget still backs as free**: the
        // table's free blocks are the backed ones alone, and a fresh pool has none
        let backable = self
            .card_free_blocks()
            .saturating_sub(self.pool.table.free_blocks());
        KvPool::reported(
            blocks,
            free + backable,
            self.key_cache
                .iter()
                .chain(&self.value_cache)
                .map(CacheArena::size)
                .sum(),
            self.fitted_from,
            self.pool_asked,
            self.fitted_to,
        )
    }

    /// **Which stream's region every stage that follows addresses.**
    ///
    /// The engine has always held this and nothing could read it, so the serving wrapper kept its
    /// own copy of the number — and a copy has to be maintained. It was not: two calls to
    /// `set_sequence` bypassed the setter that updated it, and the narrowing probe beside the
    /// prefill still passed a literal `0`. One number with one owner is the answer to both.
    #[must_use]
    pub const fn sequence(&self) -> Seat {
        self.active_sequence
    }

    /// Points prefill at one stream's own region of the cache. A batched run fills each stream's
    /// prompt in turn before the streams advance together.
    pub fn set_sequence(&mut self, seat: Seat) -> io::Result<()> {
        // **The seat it was handed is the seat it keeps.** This took `seat.index()` into a local,
        // checked it, and stored the local — so `let sequence = seat.index() * 0;` or storing `0`
        // after the check put every served request on seat zero with every suite green: the type
        // closed the call site and the number reappeared one line inside the callee. The field is a
        // `Seat` now, and what is stored is the argument itself; the number exists only for the
        // bounds check, where a wrong one refuses rather than misdirects.
        if seat.index() >= self.sequences {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the stream is outside the cache this engine holds",
            ));
        }
        self.active_sequence = seat;
        Ok(())
    }

    /// Every stream's whole vocabulary of logits from a batched step, one row per stream.
    ///
    /// The batch case of [`Self::run_output_head_logits`], and the same trade: the host gets a
    /// distribution per stream and pays a walk of the vocabulary per stream for it.
    pub fn run_output_head_batch_logits(&mut self) -> io::Result<Vec<Vec<f32>>> {
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let outcome = self.run_output_head_batch_logits_with(&resident.output_norm, resident.head);
        self.program.bielik_mut()?.resident = Some(resident);
        outcome
    }

    /// **[`Self::run_output_head_batch_logits`], reading every stream's row into `into`.**
    ///
    /// The plugin fills the output allocation it was bound over, which is host memory, so each row
    /// goes from the engine's host-visible copy straight to its place there — stream `i` at
    /// `i * vocabulary` — with no vector per row and no second copy. `into` must hold exactly one
    /// row per stream of the last batched step, and that is checked before the head runs. Every
    /// row is checked against the device's own selection exactly as the collecting version checks
    /// it. Answers how many rows were written.
    pub fn run_output_head_batch_logits_into(&mut self, into: &mut [f32]) -> io::Result<usize> {
        if self.runs_gemma4() {
            let rows = self.gemma4_take_rows()?;
            let vocabulary = self.vocabulary();
            if into.len() != rows.len() * vocabulary
                || rows.iter().any(|row| row.len() != vocabulary)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a destination that is not one vocabulary a row",
                ));
            }
            for (into, row) in into.chunks_exact_mut(vocabulary).zip(&rows) {
                into.copy_from_slice(row);
            }
            return Ok(rows.len());
        }
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let outcome =
            self.run_output_head_batch_logits_into_with(&resident.output_norm, resident.head, into);
        self.program.bielik_mut()?.resident = Some(resident);
        outcome
    }

    pub fn run_output_head_batch_logits_into_with(
        &mut self,
        norm_weight: &[f32],
        head: Plane,
        into: &mut [f32],
    ) -> io::Result<usize> {
        if self.streams.checked_mul(head.rows) != Some(into.len()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a batched head's destination is not one vocabulary per stream",
            ));
        }
        let count = self.run_output_head_batch_dispatch(norm_weight, head)?;
        for (stream, row) in into.chunks_exact_mut(head.rows).take(count).enumerate() {
            let offset = stream * head.rows * 4;
            // From the host-visible copy, as the collecting version reads it.
            self.program
                .bielik()?
                .batch_logits
                .read_f32_into(offset, row)?;
            self.confirm_selection(
                stream,
                ScannedRow::new(&self.program.bielik()?.batch_logits, offset, head.rows),
                row,
            )?;
        }
        Ok(count)
    }

    /// **[`Self::run_output_head_batch_logits_into`] with one destination per row** (ADR-0038).
    ///
    /// The same read, the same confirmation and the same order; only the destinations differ. A
    /// caller that hands each row out on its own gets the row written where it will hand it from,
    /// so the batch is copied once rather than into a span that is then cut up — measured at
    /// 18.3 µs a Qwen row, 147 µs of an eight-row step.
    pub fn run_output_head_batch_logits_rows(
        &mut self,
        rows: &mut [&mut [f32]],
    ) -> io::Result<usize> {
        if self.runs_gemma4() {
            let answered = self.gemma4_take_rows()?;
            if answered.len() != rows.len()
                || rows
                    .iter()
                    .zip(&answered)
                    .any(|(into, row)| into.len() != row.len())
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "destinations that are not one vocabulary a row",
                ));
            }
            for (into, row) in rows.iter_mut().zip(&answered) {
                into.copy_from_slice(row);
            }
            return Ok(answered.len());
        }
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let outcome =
            self.run_output_head_batch_logits_rows_with(&resident.output_norm, resident.head, rows);
        self.program.bielik_mut()?.resident = Some(resident);
        outcome
    }

    pub fn run_output_head_batch_logits_rows_with(
        &mut self,
        norm_weight: &[f32],
        head: Plane,
        rows: &mut [&mut [f32]],
    ) -> io::Result<usize> {
        if rows.len() != self.streams || rows.iter().any(|row| row.len() != head.rows) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a batched head's destinations are not one vocabulary per stream",
            ));
        }
        let count = self.run_output_head_batch_dispatch(norm_weight, head)?;
        for (stream, row) in rows.iter_mut().take(count).enumerate() {
            let offset = stream * head.rows * 4;
            // From the host-visible copy, as the collecting version reads it.
            self.program
                .bielik()?
                .batch_logits
                .read_f32_into(offset, row)?;
            self.confirm_selection(
                stream,
                ScannedRow::new(&self.program.bielik()?.batch_logits, offset, head.rows),
                row,
            )?;
        }
        Ok(count)
    }

    pub fn run_output_head_batch_logits_with(
        &mut self,
        norm_weight: &[f32],
        head: Plane,
    ) -> io::Result<Vec<Vec<f32>>> {
        let count = self.run_output_head_batch_dispatch(norm_weight, head)?;
        let mut rows = Vec::with_capacity(count);
        for stream in 0..count {
            let offset = stream * head.rows * 4;
            // **From the host-visible copy, not from the head's own output.** The two hold the same
            // bytes and cost three orders of magnitude apart to read. See [`Self::batch_logits`].
            let values =
                self.read_logits_row(&self.program.bielik()?.batch_logits, offset, head.rows)?;
            self.confirm_selection(
                stream,
                ScannedRow::new(&self.program.bielik()?.batch_logits, offset, head.rows),
                &values,
            )?;
            rows.push(values);
        }
        Ok(rows)
    }

    /// The token the device's own scan named for every stream of a batched step.
    ///
    /// Gated by the same admission as the single-row head, for the same reason: a batch whose host
    /// applies a penalty or a grammar to any stream is not entitled to any of these indices.
    pub fn run_output_head_batch(
        &mut self,
        admission: DeviceArgmaxAdmission,
    ) -> io::Result<Vec<usize>> {
        let resident = self.program.bielik_mut()?.resident.take().ok_or_else(|| {
            io::Error::other("no model is resident in this engine; `make_resident` was not called")
        })?;
        let outcome =
            self.run_output_head_batch_with(&resident.output_norm, resident.head, admission);
        self.program.bielik_mut()?.resident = Some(resident);
        outcome
    }

    pub fn run_output_head_batch_with(
        &mut self,
        norm_weight: &[f32],
        head: Plane,
        admission: DeviceArgmaxAdmission,
    ) -> io::Result<Vec<usize>> {
        Self::require_identity(admission)?;
        let count = self.run_output_head_batch_dispatch(norm_weight, head)?;
        let mut selected = Vec::with_capacity(count);
        for stream in 0..count {
            selected.push(self.selected_token(
                &self.program.bielik()?.logits,
                stream,
                stream * head.rows * 4,
                head.rows,
            )?);
        }
        Ok(selected)
    }

    /// The head over a batched step: one matrix product for every stream, then one selection per
    /// stream. The product is the same work the single-stream head does, shared by the batch.
    /// Returns how many streams the step covered.
    fn run_output_head_batch_dispatch(
        &mut self,
        norm_weight: &[f32],
        head: Plane,
    ) -> io::Result<usize> {
        let plan = self.output_head_plan(norm_weight, head, None)?;
        self.submit(&plan)?;
        Ok(self.streams)
    }

    /// **[`Self::run_output_head_batch_dispatch`]'s plan**: the final norm, the head's product, and for an unchained
    /// pass each real row copied out of the aperture and scanned into page zero, its word armed by the host. A chained
    /// pass's (`chained` its selection page, ABI 44 group 41) copies nothing out and scans each row with its record
    /// (`F32ArgmaxPick`, the same word) into its own page, which its `ChainIds` armed on the card.
    fn output_head_plan(
        &mut self,
        norm_weight: &[f32],
        head: Plane,
        chained: Option<usize>,
    ) -> io::Result<Vec<Dispatch>> {
        if norm_weight.len() != HIDDEN || head.columns != HIDDEN || head.rows > MAX_VOCABULARY {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the output head needs a model-wide weight and a resident vocabulary",
            ));
        }
        // The head's own matrix product runs the padded width, for the same reason the layers' do:
        // it derives its token tile by a shift. The **selection** runs the real streams, so a padded
        // row is computed and never read.
        let count = self.tokens;
        let real = self.streams;
        if count == 0 || count > CHUNK_TOKENS || count * 4 > 4_096 || real == 0 || real > count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the batched head reports one selection per stream",
            ));
        }
        // a pass on the card reads the final norm: the pass ahead of it wrote the same bytes
        if self.bielik_chained_in_flight() == 0 {
            self.program
                .bielik_mut()?
                .norm_weights
                .write_final_norm(norm_weight)?;
        }
        let inverse = (1.0f32 / HIDDEN as f32).to_bits() as u64;
        let epsilon = u64::from(self.rms_epsilon_bits);
        let norm_va = self.program.bielik()?.norm_weights.base(0)?;
        let logits = self.program.bielik()?.logits.va();
        let mut plan = Vec::with_capacity(3 + count);
        let d = self.norm_stage(
            self.program.bielik()?.working.normed.va(),
            self.program.bielik()?.working.hidden.va(),
            norm_va + FINAL_NORM_OFFSET,
            inverse,
            epsilon,
            self.program.bielik()?.working.hidden.va(),
            0.0,
            self.program.bielik()?.working.half_hidden.va(),
            if real == 1 { 1 } else { count },
        )?;
        plan.push(d);
        let d = self.row_stage(
            head,
            logits,
            self.program.bielik()?.working.half_hidden.va(),
            count,
            real,
        )?;
        plan.push(d);
        if let Some(page) = chained {
            plan.extend(self.chained_scans(page, logits, head.rows, real)?);
            return Ok(plan);
        }
        // **The rows the host is about to read, moved out of the aperture by the card.**
        //
        // One copy a stream, of the real streams only. It goes in before the selections so the
        // whole readback is one submission with the head: a second doorbell for a megabyte would
        // cost a round trip to save nothing. See [`Self::batch_logits`].
        let row_bytes = head.rows * 4;
        let quads = row_bytes.div_ceil(COPY_QUAD_BYTES);
        for stream in 0..real {
            let at = (stream * row_bytes) as u64;
            let arguments = vec![
                (0, self.program.bielik()?.batch_logits.va() + at),
                (8, logits + at),
                (16, quads as u64),
            ];
            plan.push(Dispatch {
                program: Program::CopyFlat,
                // The row is not a whole number of workgroups and does not have to be: every thread
                // checks its own quad against the count, so the last group runs with idle lanes and
                // never stores past the row.
                workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
                // It reads what the head's product just wrote.
                barrier: stream == 0,
                arguments,
            });
        }
        for stream in 0..real {
            self.program.bielik_mut()?.working.selection.arm(stream)?;
            let arguments = vec![
                (
                    0,
                    self.program.bielik()?.working.selection.va() + (stream * 4) as u64,
                ),
                (8, logits + (stream * head.rows * 4) as u64),
                (16, head.rows as u64),
            ];
            plan.push(Dispatch {
                program: Program::F32Argmax,
                workgroups: 1,
                // One selection per stream, each over its own row and its own result. The first
                // waits for the product and the last waits for the rest, so the completion the
                // host waits on covers every stream; the ones between run together, where making
                // each wait for the one before spends a whole scan of the vocabulary per stream.
                barrier: stream == 0 || stream + 1 == real,
                arguments,
            });
        }
        Ok(plan)
    }

    pub fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    fn submit(&mut self, plan: &[Dispatch]) -> io::Result<Duration> {
        // an ordinary submission rewrites the unchained pass's ids, positions and selection page, which a chained pass
        // on the card never reads, and arms page zero, which one may (ABI 44 group 41): the host settles every chained
        // round before another word, and this holds it to that
        if self.bielik_chained_in_flight() > 0 {
            return Err(io::Error::other(
                "an ordinary submission behind a chained pass still on the card",
            ));
        }
        self.runner.submit(plan)
    }

    fn add_stage(
        &mut self,
        stage: Program,
        elements: usize,
        words: &[(usize, u64)],
        _unused: f32,
    ) -> io::Result<Dispatch> {
        let arguments = words.to_vec();
        Ok(Dispatch {
            program: stage,
            workgroups: (elements / usize::from(stage.threads())) as u32,
            barrier: true,
            arguments,
        })
    }

    // One parameter per word of the normalization's argument block.
    #[allow(clippy::too_many_arguments)]
    /// **`addend` is added into `input` before the sum, and `addend_scale` is one or zero.**
    ///
    /// The residual add used to be a dispatch of its own in front of every normalization: it read
    /// the state, wrote it, and this stage read it again. Two packets and two passes for one sum, in
    /// a plan where the barrier bit alone is `4.14 ms` of a `13.03 ms` step. A caller with no
    /// residual to add passes the input as the addend and zero as the scale, which costs one read
    /// and needs no buffer of zeroes.
    ///
    /// **`tiled` receives the lane-major half-precision operand the matrix kernels read**, which was
    /// a second dispatch over the same values: `TF-P02-053` priced the three of them in a layer at
    /// `1.24 ms` of a `12.30 ms` step. A caller with no matrix product after it passes its own
    /// scratch and ignores what lands there.
    fn norm_stage(
        &mut self,
        output: u64,
        input: u64,
        weight: u64,
        inverse: u64,
        epsilon: u64,
        addend: u64,
        addend_scale: f32,
        tiled: u64,
        tokens: usize,
    ) -> io::Result<Dispatch> {
        let arguments = vec![
            (0, output),
            (8, input),
            (16, weight),
            (24, addend),
            (32, inverse),
            (36, epsilon),
            (40, u64::from(addend_scale.to_bits())),
            (48, tiled),
        ];
        Ok(Dispatch {
            program: Program::RmsBatched,
            workgroups: tokens as u32,
            barrier: true,
            arguments,
        })
    }

    /// **How many slices a width of `steps` blocks is cut into, as a shift.**
    ///
    /// The even part of the step count, so the slices divide it exactly and none of them is short.
    /// Four thousand and ninety-six columns is thirty-two blocks and thirty-two slices; the
    /// feed-forward's fourteen thousand three hundred and thirty-six is a hundred and twelve blocks,
    /// which is sixteen slices of seven.
    fn width_slice_shift(steps: usize) -> io::Result<u32> {
        if steps == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a width of no blocks has no slices",
            ));
        }
        Ok(steps.trailing_zeros())
    }

    /// **The grid is the token groups times the contraction slices, and it used to be the groups
    /// alone.** A batched decode step of sixteen tokens is one group, which was one workgroup on a
    /// sixty-four compute-unit board doing a quarter of a megabyte of work; `TF-P02-053` measured the
    /// three of these in a layer at `1.24 ms` of a `12.30 ms` step and two of them are now folded
    /// into the normalization. This is the third, and what was wrong with it was the grid.
    fn half_stage(
        &mut self,
        output: u64,
        input: u64,
        columns: usize,
        tokens: usize,
    ) -> io::Result<Dispatch> {
        let steps = columns / 128;
        let shift = Self::width_slice_shift(steps)?;
        let arguments = vec![
            (0, output),
            (8, input),
            (16, columns as u64),
            (20, u64::from(steps as u32 >> shift)),
            (24, (columns / 256 * 8_192) as u64),
            (28, u64::from(shift)),
        ];
        Ok(Dispatch {
            program: Program::PrefillHalf,
            workgroups: ((tokens / 16) << shift) as u32,
            barrier: true,
            arguments,
        })
    }

    /// One matrix product of this block, over the plane the caller names.
    ///
    /// The choice of program and grid is `kernels::product`'s, not this engine's: it reads the
    /// plane's own layout, so a builder no longer knows which programs to pick because of which
    /// engine it is in. `TF-P02-055` step five.
    /// **A stage's product over the pass's rows, and over one row the single-token form** that
    /// reads token zero of the same tile (speculation phase 2). A matrix-instruction column is its
    /// own token's, so the two answer token zero alike, and a step of one row does not pay the
    /// tile's fifteen idle columns. An encoding without that form takes the tile.
    fn row_stage(
        &mut self,
        projection: Plane,
        output: u64,
        activation: u64,
        tokens: usize,
        real: usize,
    ) -> io::Result<Dispatch> {
        // **A pass of one column has no tiled fallback.** `gemm_stage` over one token selects the
        // scalar matrix-vector product, which reads an activation quantized to `Q8_0`, not the half
        // tile this engine writes: a wrong answer, not a rounding difference. So a one-column pass
        // whose plane has no single-token form here (a kind other than `Q4_K` and `Q6_K`, or rows that
        // are not whole workgroups) is refused by name instead of being handed to it.
        let refuse_single_column = |tokens: usize| -> io::Result<()> {
            if tokens == 1 {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "the dense engine's single-token product covers Q4_K and Q6_K planes of whole \
                         workgroups of {} rows; this plane is {:?} of {} rows",
                        super::qwen::RESIDENT_ROW_GROUP,
                        projection.kind,
                        projection.rows
                    ),
                ));
            }
            Ok(())
        };
        let program = match projection.kind {
            Kind::Q4 => Program::Q4GemmF16T1c,
            Kind::Q6 => Program::Q6GemmF16T1c,
            _ => {
                refuse_single_column(tokens)?;
                return self.gemm_stage(projection, output, activation, tokens);
            }
        };
        // Two waves of sixteen rows a workgroup, the single-token forms' shape, which
        // `kernel-forge --check` holds to the emitted programs.
        let group_rows = super::qwen::RESIDENT_ROW_GROUP;
        if real != 1 || !projection.rows.is_multiple_of(group_rows) {
            refuse_single_column(tokens)?;
            return self.gemm_stage(projection, output, activation, tokens);
        }
        Ok(Dispatch {
            program,
            workgroups: (projection.rows / group_rows) as u32,
            barrier: true,
            arguments: super::qwen::gemm_arguments(
                output,
                self.program.bielik()?.weights.region(projection.offset)?,
                activation,
                projection.rows,
                projection.columns,
                1,
                0,
                false,
                projection.group_shift,
            ),
        })
    }

    /// **A lone decode row's own `Q4_K` product** (`runs_lone_product`): `Q4LoneRow` over the flat half row, or
    /// `Q4LoneRowC` over token zero of the half tile (`column`), two rows a workgroup.
    fn lone_stage(
        &mut self,
        projection: Plane,
        output: u64,
        activation: u64,
        column: bool,
    ) -> io::Result<Dispatch> {
        Ok(Dispatch {
            program: if column {
                Program::Q4LoneRowC
            } else {
                Program::Q4LoneRow
            },
            workgroups: (projection.rows / super::qwen::LONE_ROW_ROWS_PER_GROUP) as u32,
            barrier: true,
            arguments: super::qwen::gemm_arguments(
                output,
                self.program.bielik()?.weights.region(projection.offset)?,
                activation,
                projection.rows,
                projection.columns,
                1,
                0,
                false,
                projection.group_shift,
            ),
        })
    }

    /// **A lone row's product over its flat half row** (`lone_row_reads_flat`): the flat single-token form
    /// (`Q4GemmF16T1`, `Q6GemmF16T1`), the tile-column form's program read from a row instead of a tile's column zero,
    /// so the row is the bits `row_stage` answers for it (`dense_lone_row_device_tests`).
    fn flat_row_stage(
        &mut self,
        projection: Plane,
        output: u64,
        activation: u64,
    ) -> io::Result<Dispatch> {
        let program = match projection.kind {
            Kind::Q4 => Program::Q4GemmF16T1,
            Kind::Q6 => Program::Q6GemmF16T1,
            kind => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "the dense engine reads a flat row through Q4_K and Q6_K planes only, not {kind:?}"
                    ),
                ));
            }
        };
        Ok(Dispatch {
            program,
            workgroups: (projection.rows / super::qwen::RESIDENT_ROW_GROUP) as u32,
            barrier: true,
            arguments: super::qwen::gemm_arguments(
                output,
                self.program.bielik()?.weights.region(projection.offset)?,
                activation,
                projection.rows,
                projection.columns,
                1,
                0,
                false,
                projection.group_shift,
            ),
        })
    }

    fn gemm_stage(
        &mut self,
        projection: Plane,
        output: u64,
        activation: u64,
        tokens: usize,
    ) -> io::Result<Dispatch> {
        matrix_product(Product {
            plane: projection,
            weights: self.program.bielik()?.weights.region(projection.offset)?,
            // This family packs no encoding with a scale plane of its own.
            scales: 0,
            output,
            activation,
            tokens,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        })
    }

    fn rotary_stage(
        &mut self,
        buffer: u64,
        elements: usize,
        tokens: usize,
        first_position: u32,
    ) -> io::Result<Dispatch> {
        self.rotary_stage_in(
            buffer,
            elements,
            tokens,
            first_position,
            Rotation {
                turning: Turning::Forward,
                angles: Angles::Ramp,
                width: Width::Single,
            },
        )
    }

    /// The same rotation, forward or undone, over a ramp of positions or one angle. See [`Rotation`].
    fn rotary_stage_in(
        &mut self,
        buffer: u64,
        elements: usize,
        tokens: usize,
        first_position: u32,
        rotation: Rotation,
    ) -> io::Result<Dispatch> {
        let Rotation {
            turning,
            angles,
            width,
        } = rotation;
        let pairs = elements / 2;
        // The kernel recovers a token from the flat identifier by a shift, which needs the pairs
        // of a token to be a power of two. A single token has no such requirement and may hold a
        // width that is not one, so its shift is simply wide enough to leave zero.
        //
        // A shift wide enough to leave zero is also exactly what turns the ramp into one angle for
        // every token: the coefficient index the kernel forms is `(lane >> shift) << 6 | lane & 63`,
        // so a zero token index leaves the head-relative pair alone and every token reads the same
        // table row. That is why [`Angles::Constant`] is a shift and not a second kernel.
        // **A token of heads that are no power of two** (ADR-0049 S24-7b: a card that attends three
        // of the dense model's key heads turns twelve query heads and three key heads a token)
        // turns through the program that divides by the heads a token holds; every pair is turned
        // as `RotaryBatched` turns it.
        let heads_program = tokens > 1
            && angles == Angles::Ramp
            && width == Width::Single
            && !pairs.is_power_of_two()
            && elements.is_multiple_of(DENSE_HEAD_DIM);
        let shift = if tokens == 1 || angles == Angles::Constant {
            31
        } else if pairs.is_power_of_two() {
            pairs.trailing_zeros()
        } else if heads_program {
            (elements / DENSE_HEAD_DIM) as u32
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a rotation over several tokens needs a power-of-two number of pairs per token",
            ));
        };
        let table = u64::from(first_position) * (ROTARY_PAIRS * 4) as u64;
        // The refusal lands here, while the plan is still being built and before a single dispatch
        // has been submitted, so a caller who never built the table gets an error naming it instead
        // of a chunk rotated by nothing.
        let coefficients = self.program.bielik()?.rotary.addresses()?;
        let arguments = vec![
            (0, buffer),
            (8, buffer),
            (16, coefficients.cosine + table),
            (
                24,
                match turning {
                    Turning::Forward => coefficients.sine,
                    Turning::Undo => coefficients.inverse_sine,
                } + table,
            ),
            (32, u64::from(shift)),
        ];
        // Named once, so the descriptor and the local memory cannot come from two different
        // answers to the same question.
        let stage = match width {
            Width::Single if heads_program => Program::RotaryBatchedHeads,
            Width::Single => Program::RotaryBatched,
            Width::Half => Program::RotaryHalf,
            Width::Int4 => Program::RotaryInt4,
        };
        Ok(Dispatch {
            program: stage,
            workgroups: (tokens * pairs / 256) as u32,
            barrier: true,
            arguments,
        })
    }

    /// **The bytes of one seat's key and value cache, moved by the card into a host buffer.**
    ///
    /// This is the primitive a state tier is built on, and it exists because of one measured
    /// asymmetry: a host *read* of device memory runs at `47.9 MB/s` on this board and a host
    /// *write* at `22 945 MB/s`. A prefix can be put back by the host and cannot be taken out by
    /// it — 80 MiB out by host read is 1 751 ms against roughly 70 ms to recompute the prefill it
    /// would save. So the card writes the bytes out itself, which is the same move that took the
    /// decode logits readback from `2 466 µs` to `57 µs`.
    /// `evidence/TF-P02-020/what-it-costs-to-move-a-prefix.md` has both numbers.
    ///
    /// `into` is one buffer holding every layer's key then value, in `Program::CopyFlat` dispatches that
    /// all go out under one doorbell: the packets are ordered but nothing between them has to be
    /// waited on, so eighty copies cost one round trip rather than eighty.
    ///
    /// It copies **the selected stream's region only**, at `positions` positions, which is why the
    /// caller states how many rather than the engine assuming the whole cache: a prefix is as long
    /// as the tokens it holds, and copying the unwritten tail would be paying for zeroes.
    pub fn capture_prefix(
        &mut self,
        positions: usize,
        into: &MemoryBuffer,
    ) -> io::Result<Duration> {
        self.move_prefix(positions, into, PrefixDirection::Out)
    }

    /// **Parks the selected seat's prefix in host memory under `handle`.**
    ///
    /// The RAM tier's write half. `positions` is how much of the seat is meant — the prefix the
    /// caller knows it holds, not the whole cache — and the buffer is allocated for exactly that
    /// and no more, so a store's memory is the sum of what is actually in it.
    ///
    /// **A store with no room refuses**, and does not evict on the backend's behalf: which prefix
    /// is worth keeping is a question about tokens and tenants, and this layer knows neither.
    /// `Ok(false)` is the answer when the store is full, so a caller can decide.
    pub fn park_prefix(&mut self, positions: usize, handle: u64) -> io::Result<bool> {
        let bytes = self.prefix_bytes(positions)?;
        if self.parked_bytes().saturating_add(bytes.to_allocate()) > self.parked_limit {
            return Ok(false);
        }
        // **Host memory the host cannot give is a store with no room** (ADR-0055 review M1): a
        // swap reaches this when memory is scarcest, and a refused pinned allocation is not a lost
        // device.
        let Ok(buffer) = MemoryBuffer::allocate(
            self.runner.context(),
            bytes.to_allocate(),
            MemoryKind::HostData,
        ) else {
            return Ok(false);
        };
        // The dispatch first, and the record only if it landed: a record naming a buffer the copy
        // did not fill is a prefix that reads as warm and answers a wrong continuation.
        self.capture_prefix(positions, &buffer)?;
        self.parked.push(ParkedPrefix {
            handle,
            positions,
            bytes: buffer,
        });
        Ok(true)
    }

    /// **Brings a parked prefix back into the selected seat.**
    ///
    /// `Ok(None)` when this store holds no such handle, which is the answer a caller acts on rather
    /// than a refusal: a prefix that was evicted is a miss and not an error. `Ok(Some(n))` is how
    /// many positions the seat now holds.
    ///
    /// The parked copy is **kept**, not consumed. A prefix restored into one seat is as valid for
    /// the next request as it was for this one, and dropping it would make the second use of a
    /// popular prompt cost a full prefill again.
    pub fn unpark_prefix(&mut self, handle: u64) -> io::Result<Option<usize>> {
        let Some(index) = self.parked.iter().position(|held| held.handle == handle) else {
            return Ok(None);
        };
        // Taken out and put back so the borrow of `self` the dispatch needs does not overlap the
        // borrow of the buffer it reads.
        let held = self.parked.swap_remove(index);
        let restored = self.restore_prefix(held.positions, &held.bytes);
        let positions = held.positions;
        self.parked.push(held);
        restored?;
        Ok(Some(positions))
    }

    /// **One matrix-vector product over raw addresses, timed. The one this engine's decode runs.**
    ///
    /// A probe, so the kernel a decode step actually dispatches can be priced beside another shape
    /// instead of having its rate inferred from the whole step. It exists because that inference
    /// went wrong once: a several-column form of the *generated* product measured `198 GB/s` on the
    /// wide feed-forward projection, while the whole step sustains about `461 GB/s` — and the two
    /// cannot both be true of the same kernel. This settles which one the decode is.
    ///
    /// `rows` and `columns` describe the projection; the weights are row-major `Q4_K` at
    /// `weight_va`, which is the layout this engine's arena holds.
    ///
    /// `backends/amd/examples/gemv-columns.rs` is the caller and is a development example: no
    /// production path reaches this.
    pub fn gemv_probe(
        &mut self,
        output: u64,
        weight_offset: u64,
        activation: u64,
        rows: usize,
        columns: usize,
        repeats: usize,
    ) -> io::Result<Duration> {
        self.gemv_probe_of(
            Program::Q4GemvWave32,
            output,
            weight_offset,
            activation,
            rows,
            columns,
            repeats,
            0,
            0,
        )
    }

    /// **The same probe over two activation columns.** `activation_stride` and `output_stride` are
    /// the bytes between one column's row and the next, which the one-column shape does not take.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_c2_probe(
        &mut self,
        output: u64,
        weight_offset: u64,
        activation: u64,
        rows: usize,
        columns: usize,
        repeats: usize,
        activation_stride: u64,
        output_stride: u64,
    ) -> io::Result<Duration> {
        self.gemv_probe_of(
            Program::Q4GemvC2,
            output,
            weight_offset,
            activation,
            rows,
            columns,
            repeats,
            activation_stride,
            output_stride,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_probe_of(
        &mut self,
        stage: Program,
        output: u64,
        weight_offset: u64,
        activation: u64,
        rows: usize,
        columns: usize,
        repeats: usize,
        activation_stride: u64,
        output_stride: u64,
    ) -> io::Result<Duration> {
        if !rows.is_multiple_of(8) || !columns.is_multiple_of(256) || repeats == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a probe of this product takes whole row groups and whole super-blocks",
            ));
        }
        let superblocks = columns / 256;
        // One stored Q4_K super-block, from the one place this tree declares it.
        let row_bytes = superblocks * 144;
        // Through the gate, so a probe cannot reach an arena address the rest of this file may not.
        let weight_va = self.program.bielik()?.weights.region(weight_offset)?;
        let mut plan = Vec::with_capacity(repeats);
        for index in 0..repeats {
            let arguments = vec![
                (0, output),
                (8, weight_va),
                (16, activation),
                (24, superblocks as u64),
                (28, row_bytes as u64),
                (32, 0),
                (40, activation_stride),
                (44, output_stride),
            ];
            plan.push(Dispatch {
                program: stage,
                workgroups: (rows / 8) as u32,
                // Every repeat reads the same weights and writes the same rows, so none of them has
                // to wait for the one before it: what is being priced is a full queue.
                barrier: index == 0,
                arguments,
            });
        }
        self.submit(&plan)
    }

    /// **One flat copy of `bytes` from one device address to another, timed.**
    ///
    /// The state tier's own kernel, exposed so the board's memory system can be measured with the
    /// same program the tier uses rather than with a second one written for the measurement. It
    /// takes raw addresses because a bandwidth probe has no cache and no prefix; the caller owns
    /// both buffers and their lifetime.
    ///
    /// `backends/amd/examples/vram-bandwidth.rs` is the caller, and it is a development example: no
    /// production path reaches this.
    pub fn copy_flat(
        &mut self,
        destination: u64,
        source: u64,
        bytes: usize,
    ) -> io::Result<Duration> {
        if !bytes.is_multiple_of(COPY_QUADS_PER_WORKGROUP * COPY_QUAD_BYTES) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a flat copy is a whole number of copy workgroups",
            ));
        }
        let quads = bytes / COPY_QUAD_BYTES;
        let arguments = vec![(0, destination), (8, source), (16, quads as u64)];
        self.submit(&[Dispatch {
            program: Program::CopyFlat,
            workgroups: (quads / COPY_QUADS_PER_WORKGROUP) as u32,
            barrier: false,
            arguments,
        }])
    }

    /// **Grafts a span of key and value cache from where it was computed to where it now sits.**
    ///
    /// `ADR-0010`'s primitive, and the only part of non-prefix reuse that is not an approximation of
    /// its own: the bytes are copied into the destination positions and the **keys** are turned
    /// through the distance between the two, `now_at - was_at`. Values carry no rotation and are
    /// copied unchanged.
    ///
    /// **One rotation, not two.** A span moves by a distance that is the same for every token in it,
    /// so the move is one angle applied to all of them rather than undoing a ramp and applying
    /// another — [`Angles::Constant`], which is the same kernel with a wider shift. That halves the
    /// dispatches and, more to the point, leaves the span one rotation from the values a prefill
    /// would have produced instead of three. `examples/rotary-reposition.rs` is where that
    /// composition was checked against a fresh rotation rather than against a formula written here.
    ///
    /// **It does not make the result correct**, and saying so here is the point. A token's key and
    /// value above layer zero depend on every token before it, so a span grafted after different
    /// text is *approximately* what a prefill would have produced and exactly what
    /// `evidence/TF-P02-020/why-a-fragment-is-not-a-prefix.md` says it is. What this gives is the
    /// assembly a blend starts from, and the measurement of how far off it is.
    ///
    /// `bytes` is one span in the layout [`Self::capture_prefix`] writes: every layer's key then its
    /// value, in layer order.
    pub fn graft_span(
        &mut self,
        was_at: usize,
        now_at: usize,
        positions: usize,
        bytes: &[u8],
    ) -> io::Result<Duration> {
        // **A graft rotates, and over a packed row the turn quantizes the block again.** A four-bit
        // code carries no exponent of its own: it stands under a scale chosen for the block, and the
        // turn changes what that block's largest magnitude is. `Program::RotaryInt4` chooses the
        // scale again from what the turn produced, which is a **second lossy step** and the reason
        // this was refused until it was written rather than being a byte copy like a park.
        // **And over the FP8 cache there is no turn at all**: a key code stands under its head's
        // scale of its position, which a rotation changes, and no program turns that row.
        if self.cache.fp8_keys {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "a span is not grafted into an fp8-e4m3 cache: no program turns its key row",
            ));
        }
        let (key_bytes, value_bytes) = self.layer_prefix_bytes(positions)?;
        if now_at + positions > self.geometry.positions()
            || was_at + positions > self.geometry.positions()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a span does not fit at the position it is grafted to",
            ));
        }
        // The destination is a run of whole blocks, the same grid the span was written on. Off the
        // grid the bytes would still land — the region is flat inside itself — but the block a
        // partial graft half-filled would be a block nothing can describe.
        if !now_at.is_multiple_of(self.geometry.block_positions()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a span is grafted at a block boundary",
            ));
        }
        // **The widths the caller's buffer is measured against are the ones the check passed.**
        // The size check stood before this and read `layer_prefix_bytes` directly, so the two could
        // disagree; the only widths in scope now are the ones the refusal handed back.
        let (key_bytes, value_bytes) = whole_quad_widths(
            key_bytes,
            value_bytes,
            &format!("a span of {positions} positions"),
        )?;
        if bytes.len() != (key_bytes + value_bytes) * self.key_cache.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a span's bytes are not the size this many positions and layers occupy",
            ));
        }
        let mut staging = MemoryBuffer::allocate(
            self.runner.context(),
            bytes.len() as u64,
            MemoryKind::HostData,
        )?;
        staging.write(0, bytes)?;

        // **Where the span lands, asked of the block table rather than computed.**
        //
        // This used to be `cache_spans()` — the region's linear base — plus the span's own offset
        // in positions, which is the second road `move_prefix` stopped taking on 2026-09-08. A
        // graft asks a different question of the same rule: not "the region's first `n` blocks" but
        // "the blocks this span lands on", which is why `runs` takes a range.
        //
        // Under the identity table this is one run at the same address the two additions produced,
        // and `the_graft_through_the_row_lands_where_the_linear_offsets_landed` is that equality.
        let block_positions = self.geometry.block_positions();
        // A graft writes the span it lands on, so it claims those blocks the way a restore does —
        // and it claims *the range it is about to copy into*, which is the whole of why the range
        // is computed once and handed over rather than written out twice.
        let claimed = self.claim_runs(now_at, positions, PrefixDirection::In)?;
        let (block_key_bytes, block_value_bytes) = self.layer_prefix_bytes(block_positions)?;
        // Forward when the span moves later in the prompt, undone when it moves earlier. The angle
        // is the distance either way, because the table holds no negative positions.
        let (turning, distance) = if now_at >= was_at {
            (Turning::Forward, now_at - was_at)
        } else {
            (Turning::Undo, was_at - now_at)
        };
        let distance = u32::try_from(distance)
            .map_err(|_| io::Error::other("a span moves further than a dispatch can name"))?;
        let layers = self.layer_cache_vas();
        let targets = graft_copy_targets(
            &layers,
            &claimed,
            (block_key_bytes, block_value_bytes),
            block_positions,
            staging.va(),
        )?;
        let mut plan = Vec::with_capacity(targets.len() * 2);
        for target in &targets {
            let quads = target.bytes / COPY_QUAD_BYTES;
            plan.push(Dispatch {
                program: Program::CopyFlat,
                workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
                barrier: false,
                arguments: vec![
                    (0, target.destination),
                    (8, target.source),
                    (16, quads as u64),
                ],
            });
            // A span that has not moved is already at the angle it needs. Skipping the pass is not
            // an optimisation for its own sake: rotating by zero is a multiply by one and a
            // multiply by zero, and not doing it is the difference between a graft that is a copy
            // and a graft that is a copy plus rounding.
            if !target.rotate || distance == 0 {
                continue;
            }
            // The turn covers the run it follows, not the whole span — `target.positions` is the
            // run's own, and one pass over the whole span would walk off the end of a run into
            // whatever physical block came next, which under a pool is another region's. It reads
            // the buffer the copy above just filled, so it waits for it.
            let mut turn = self.rotary_stage_in(
                target.destination,
                self.geometry.row_elements(),
                target.positions,
                distance,
                Rotation {
                    turning,
                    angles: Angles::Constant,
                    width: if self.cache.int4_keys {
                        Width::Int4
                    } else {
                        Width::Half
                    },
                },
            )?;
            turn.barrier = true;
            plan.push(turn);
        }
        if plan.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a graft of no dispatches: the region holds no blocks where this span lands",
            ));
        }
        self.submit(&plan)
    }

    /// **Reads a parked prefix back into ordinary host memory, for a tier below this one.**
    ///
    /// A GTT read runs at roughly `70 GB/s` — `1.2 ms` for 80 MiB — so this is the cheap half of a
    /// spill and the medium is what the spill costs. `None` for a handle this store does not hold.
    ///
    /// It **does not** forget the prefix: what to do with a copy is the caller's decision, and a
    /// read that also evicted would make "look at it" and "give it up" one operation.
    pub fn read_parked_prefix(&self, handle: u64) -> io::Result<Option<(usize, Vec<u8>)>> {
        let Some(held) = self.parked.iter().find(|held| held.handle == handle) else {
            return Ok(None);
        };
        let mut bytes = vec![0u8; self.prefix_bytes(held.positions)?.to_allocate() as usize];
        held.bytes.read(0, &mut bytes)?;
        Ok(Some((held.positions, bytes)))
    }

    /// **Puts a prefix that came from a tier below back into the store.**
    ///
    /// The other half of a spill: bytes read off a medium become a parked prefix again, and the
    /// next request that matches it restores from host memory at `26.3 GB/s` rather than reading
    /// the medium a second time.
    ///
    /// `false` when the store has no room, exactly as [`Self::park_prefix`]: which prefix to give
    /// up is not this layer's decision.
    pub fn admit_parked_prefix(
        &mut self,
        handle: u64,
        positions: usize,
        bytes: &[u8],
    ) -> io::Result<bool> {
        let needed = self.prefix_bytes(positions)?;
        if self.parked_bytes().saturating_add(needed.to_allocate()) > self.parked_limit {
            return Ok(false);
        }
        if !needed.is_exactly(bytes.len()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the bytes offered are not the size a prefix of this many positions is",
            ));
        }
        let mut buffer = MemoryBuffer::allocate(
            self.runner.context(),
            needed.to_allocate(),
            MemoryKind::HostData,
        )?;
        buffer.write(0, bytes)?;
        self.parked.push(ParkedPrefix {
            handle,
            positions,
            bytes: buffer,
        });
        Ok(true)
    }

    /// **Puts bytes straight into the selected seat, without going through the store.**
    ///
    /// The road a recall takes when host memory has no room for what came off the medium. It costs
    /// one allocation and one copy that a stored prefix would not, and it is strictly better than
    /// the alternative — refusing the restore and prefilling the whole prompt — which is why it
    /// exists rather than being an error path.
    pub fn restore_prefix_bytes(&mut self, positions: usize, bytes: &[u8]) -> io::Result<()> {
        let needed = self.prefix_bytes(positions)?;
        if !needed.is_exactly(bytes.len()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the bytes offered are not the size a prefix of this many positions is",
            ));
        }
        let mut buffer = MemoryBuffer::allocate(
            self.runner.context(),
            needed.to_allocate(),
            MemoryKind::HostData,
        )?;
        buffer.write(0, bytes)?;
        self.restore_prefix(positions, &buffer)?;
        Ok(())
    }

    /// Forgets one parked prefix and gives its host memory back.
    ///
    /// `true` when this store held it. Nothing here decides *which* to forget: that is the caller's
    /// policy, for the same reason [`Self::park_prefix`] refuses rather than evicting.
    pub fn drop_parked_prefix(&mut self, handle: u64) -> bool {
        let Some(index) = self.parked.iter().position(|held| held.handle == handle) else {
            return false;
        };
        self.parked.swap_remove(index);
        true
    }

    /// What one prefix costs in host memory at the widest this cache can hold.
    ///
    /// Zero when the cache's own position count is not a whole number of its blocks, which is the
    /// honest answer for a report: [`Self::prefix_bytes`] refuses that shape, and printing a number
    /// this deployment could not actually park would be worse than printing none.
    #[must_use]
    pub fn widest_prefix_bytes(&self) -> usize {
        self.prefix_bytes(self.geometry.positions())
            .map_or(0, |bytes| bytes.to_allocate() as usize)
    }

    /// The bytes this store is holding right now, and the byte budget it may hold at once.
    #[must_use]
    pub fn parked_prefixes(&self) -> (u64, u64) {
        (self.parked_bytes(), self.parked_limit)
    }

    /// What this store is holding right now, in bytes.
    fn parked_bytes(&self) -> u64 {
        self.parked
            .iter()
            .map(|held| {
                self.prefix_bytes(held.positions)
                    .map_or(0, PrefixBytes::to_allocate)
            })
            .sum()
    }

    /// Whether this store is holding anything at all.
    ///
    /// **The list, not [`Self::parked_bytes`].** A prefix whose position count is not a whole
    /// number of this cache's blocks fails `prefix_bytes` and contributes zero to the byte sum, so
    /// a budget change gated on the sum alone could see nothing parked while the list is not empty
    /// — and drop that prefix's record out from under whatever still names its handle.
    #[must_use]
    pub fn has_parked_prefixes(&self) -> bool {
        !self.parked.is_empty()
    }

    /// Opens a store for `prefixes` parked prefixes.
    ///
    /// **A declaration and not a default.** A parked prefix is `prefix_bytes` of host memory, which
    /// is 80 MiB at 512 positions on a forty-layer model, so a store nobody asked for is a cost
    /// nobody chose. Zero — the value of every composition that never calls this — means the RAM
    /// tier is off and [`Self::park_prefix`] answers `false` to everything.
    pub fn open_prefix_store(&mut self, bytes: u64) {
        self.parked_limit = bytes;
        self.parked = Vec::new();
    }

    /// The other half: the host buffer's bytes go back into the selected stream's region.
    ///
    /// Also a dispatch rather than a host write, even though a host write to device memory is fast:
    /// one path, one set of offsets and one bound check for both directions. A second road that
    /// happened to be faster today is the second road this tree keeps paying for — and the host
    /// write would still have to be issued per layer, so it would be the same eighty operations
    /// against one submission.
    pub fn restore_prefix(
        &mut self,
        positions: usize,
        from: &MemoryBuffer,
    ) -> io::Result<Duration> {
        self.move_prefix(positions, from, PrefixDirection::In)
    }

    /// How many bytes one layer's key or value spans for a prefix this long.
    ///
    /// **Asked of the descriptor, never multiplied here.** `CacheGeometry` is the one source of a
    /// cache's extent in this tree — the constant that used to live twice is what wrote past every
    /// layer's cache into the next one's — so a prefix is expressed as a whole number of the
    /// descriptor's own blocks and its size is `block_run_elements`.
    ///
    /// A prefix that is not a whole number of blocks is a refusal rather than a rounding. It is
    /// also not a restriction in practice: `ADR-0009` already rounds a reusable prefix down to the
    /// prefill chunk, and the block is that chunk.
    fn layer_prefix_bytes(&self, positions: usize) -> io::Result<(usize, usize)> {
        let block = self.geometry.block_positions();
        if block == 0 || positions == 0 || !positions.is_multiple_of(block) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a prefix is a whole number of the cache's own blocks",
            ));
        }
        let elements = self
            .geometry
            .block_run_elements(positions / block)
            .map_err(io::Error::other)?;
        let (key_row, value_row) = self.cache.dense_rows();
        Ok((key_row.bytes(elements), value_row.bytes(elements)))
    }

    /// Which pair of stream formats this run holds, as a plan names it: Gemma 4's FP8 cache is the
    /// plan's FP8 pair (`CacheStreams::GEMMA4_FP8` is its rows on this engine).
    pub(crate) fn cache_streams(&self) -> crate::kernels::catalogue::CacheStreams {
        if self.cache.fixed_key_scale {
            crate::kernels::catalogue::CacheStreams::FP8
        } else {
            self.cache
        }
    }

    /// **The block table as the map holds it, and as the buffer the card reads holds it.**
    ///
    /// The only thing in this tree that can observe whether a row that was mapped was actually
    /// *sent*. That decision has no other guard, and the reason is worth writing down rather than
    /// discovering a fourth time:
    ///
    /// - the suite cannot see it — there is no [`NativePrefillEngine`] without a card, so the two
    ///   lines that upload the row are pinned by their text, and a critic deadened them with
    ///   `if false &&` while all one hundred and ninety tests passed;
    /// - `examples/span-graft` and `examples/prefix-movement` cannot see it either — **measured**,
    ///   not assumed: both were re-run with the upload deadened and both answered exactly as
    ///   before, because a host-driven copy reads `BlockTable::runs` and never the card's row.
    ///
    /// What reads that row is a *dispatch*, and what a dispatch does with a stale row under a
    /// pooled table is fault on `u32::MAX` rather than answer wrongly. So this reads the bytes back
    /// instead: `examples/row-upload` claims a region and compares the two, which is a value check
    /// of the upload and needs no fault to make its point.
    ///
    /// **It is a host load, not a round trip through the card, and the difference matters.** The
    /// block table is allocated `MemoryKind::HostData` — host-visible memory the card reads — so
    /// this reads the very bytes a dispatch consumes, through the mapping this process already
    /// holds. That proves the write ran, landed at the right offset and carried the right row. It
    /// cannot see a coherence or visibility failure, which is the one thing a real readback would
    /// add, and `examples/row-upload` says so rather than claiming to read "off the card".
    ///
    /// Whole table rather than one row, because a row's offset is exactly the arithmetic this file
    /// is forbidden to write.
    pub fn block_table_and_the_buffer_the_card_reads(&self) -> io::Result<(Vec<u8>, Vec<u8>)> {
        let here = self.table()?.to_le_bytes();
        let mut card = vec![0u8; here.len()];
        self.block_table.read(0, &mut card)?;
        Ok((here, card))
    }

    /// **How many bytes a whole prefix occupies in a host buffer**: key and value of every layer.
    ///
    /// A [`PrefixBytes`] rather than a `usize` for the reason [`RowVa`] is not a `u64`: the three
    /// callers each compare it with something, and a critic wrote `let needed = needed / 40;`
    /// beside one of them. `needed` was then one layer's bytes, a host buffer a fortieth of the
    /// size passed `host.size() < needed`, and `capture_prefix` wrote past the end of it — both
    /// suites green, and the count-of-three pin saw three intact lines. The rebind is the class
    /// this card cannot close in general; here it costs nothing to close, because every use is a
    /// comparison.
    ///
    /// **On a pool of ring lanes** an image holds every lane's blocks from its head (ADR-0013 amendment of 2026-12-05,
    /// `SeatLanes::image_blocks`), each block every arena's key and value bytes.
    pub fn prefix_bytes(&self, positions: usize) -> io::Result<PrefixBytes> {
        let (keys, values) = self.image_layer_bytes(positions)?;
        prefix_bytes_over(keys, values, self.key_cache.len())
    }

    /// **The bytes one layer's key and value carry in an image of `[0, positions)`**: a whole number of the cache's
    /// blocks on a pool of one lane ([`Self::layer_prefix_bytes`]); on a pool of ring lanes every lane's blocks from its
    /// head through the block `positions` ends in, at any position (a ring seat is parked exactly where it stands,
    /// inside a block: its image's heads are those of `positions`, and the step after it writes the rest of that block
    /// before anything reads it).
    fn image_layer_bytes(&self, positions: usize) -> io::Result<(usize, usize)> {
        let blocks = tenta_pool_runtime::image_blocks_of(&self.pool.lanes, positions)?;
        if self.pool.lanes.lanes() == 1 {
            return self.layer_prefix_bytes(positions);
        }
        let (key, value) = self.layer_prefix_bytes(self.geometry.block_positions())?;
        let over = |bytes: usize| {
            bytes
                .checked_mul(blocks)
                .ok_or_else(|| io::Error::other("a ring seat's image past the address space"))
        };
        Ok((over(key)?, over(value)?))
    }

    fn move_prefix(
        &mut self,
        positions: usize,
        host: &MemoryBuffer,
        direction: PrefixDirection,
    ) -> io::Result<Duration> {
        if positions == 0 || positions > self.geometry.positions() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a prefix is at least one position and no longer than the cache holds",
            ));
        }
        let (key_bytes, value_bytes) = self.image_layer_bytes(positions)?;
        // **Each stream is counted in its own row.** The pair comes back and this caller does not
        // use it: `move_prefix`'s copy is per block, not per prefix.
        //
        // **And the check is weaker than the last round said.** A critic showed the whole-stream
        // property is *implied* by the per-run one that `prefix_copy_plan` already enforces before
        // any dispatch — the stream total is the sum over runs, and if every term is a whole number
        // of workgroups so is the sum. So this converts a later refusal into an earlier one with a
        // message that names the prefix rather than a run; it does not prevent a short copy, and
        // the round that introduced it claimed it did. It is kept for the message and because a
        // refusal before an allocation is worth more than one after it.
        let _widths = whole_quad_widths(
            key_bytes,
            value_bytes,
            &format!("a prefix of {positions} positions"),
        )?;
        // **`prefix_bytes`, not the same product written out here.** The previous round replaced
        // this call with inline arithmetic so that the widths the refusal returned would be the
        // ones the host buffer is measured against — and put a hole where a tested `pub fn` had
        // been: `checked_mul(1)` made `needed` one layer's bytes instead of all layers', so a
        // buffer a fortieth of the size passed the check below and `capture_prefix` wrote past the
        // end of it. Both suites green. The coupling that refactor was for is real for the *runs*,
        // where the builder walks what the refusal returned; here the refusal hands back its own
        // arguments unchanged, so it bought nothing and cost this.
        let needed = self.prefix_bytes(positions)?;
        if !needed.fits(host.size()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the host buffer is shorter than the prefix it was asked to carry",
            ));
        }

        // **Where the region physically is, asked of the block table rather than computed.**
        //
        // This used to be `cache_spans()` — `CacheRow::bytes(geometry.region_base(region))`, the
        // region's linear base folded into the pointer — which is a **second road** to the same
        // region beside the row every dispatch already takes. Two roads agree only while the table
        // is the identity, and a critic measured what happens when they stop: a seat answers out of
        // another seat's history.
        //
        // `runs` answers with coalesced runs of consecutive physical blocks, and **under the
        // identity table it answers with exactly one**, starting where the arithmetic above
        // started — so this loop emits the same single copy per layer and stream that it emitted
        // before, byte for byte, for as long as the table is the identity.
        // **A restore claims the positions it writes; a capture only reads what the region holds.**
        //
        // The direction is the difference, and missing it is what the pooled table caught first:
        // `restore_prefix_bytes` on a fresh region asked `runs` for sixty-four blocks of a region
        // holding none and was refused — correctly, because under a pool a region holds nothing
        // until something claims it. A dispatch claims positions by touching them; a host write
        // claims them by writing them, and it has to say so the same way.
        //
        // A capture is left as it is: reading positions the region was never given is a bug, and
        // the refusal is the point.
        let claimed = self.claim_runs(0, positions, direction)?;
        let (block_key_bytes, block_value_bytes) =
            self.layer_prefix_bytes(self.geometry.block_positions())?;

        let layers = self.layer_cache_vas();
        let PrefixPlan {
            dispatches: plan,
            host_bytes,
        } = prefix_copy_plan(
            &layers,
            &claimed,
            (block_key_bytes, block_value_bytes),
            host.va(),
        )?;
        // **Against what this plan actually addresses.** See `PrefixPlan`: the size check above is
        // an early refusal with a clear message; this one is the check that cannot disagree with the
        // copy, because it is the copy's own total.
        if host.size() < host_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "the host buffer holds {} bytes and this copy addresses {host_bytes}",
                    host.size()
                ),
            ));
        }
        // **A copy of nothing is a refusal, not a success.** `runs` refuses a count the region does
        // not hold and `positions == 0` is refused above, so an empty plan is not reachable today —
        // which is exactly why it is worth saying out loud: the failure it guards against is
        // `capture_prefix` returning `Ok` having moved no bytes, and the caller then treating a
        // buffer of whatever was in it as a prefix. Unreachable is a claim; this is the check.
        if plan.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a prefix copy of no dispatches: the region holds no blocks to move",
            ));
        }
        // **In submissions the runner's arena holds** (ADR-0055): a copy is a dispatch per run of
        // consecutive physical blocks per layer and stream, and a seat on a fragmented pool —
        // what a swapped-out request comes back to — has as many runs as blocks: 166 blocks of a
        // 32-layer model are over ten thousand dispatches, past `MAX_DISPATCHES`, and one
        // submission of them was refused. The copies are independent of one another.
        if plan.len() <= PREFIX_COPY_SUBMISSION {
            return self.submit(&plan);
        }
        let started = Instant::now();
        for (part, chunk) in plan.chunks(PREFIX_COPY_SUBMISSION).enumerate() {
            let mut chunk = chunk.to_vec();
            if part > 0
                && let Some(first) = chunk.first_mut()
            {
                first.barrier = true;
            }
            self.submit(&chunk)?;
        }
        Ok(started.elapsed())
    }

    /// **The pool's one block table**: the dense engine cuts a pool's table, never a grid card's, so the words only a
    /// [`BlockTable`] answers (a copy's block runs, the table's bytes, a row's element offset) are asked here.
    ///
    /// # Errors
    /// A pool cut over a grid card's tables, which this engine never cuts.
    fn table(&self) -> io::Result<&BlockTable> {
        match &self.pool.table {
            tenta_cache::kv_table::KvTable::Whole(table) => Ok(table),
            tenta_cache::kv_table::KvTable::Sliced { .. } => Err(Self::not_one_table()),
        }
    }

    /// [`Self::table`], to change it.
    fn table_mut(&mut self) -> io::Result<&mut BlockTable> {
        match &mut self.pool.table {
            tenta_cache::kv_table::KvTable::Whole(table) => Ok(table),
            tenta_cache::kv_table::KvTable::Sliced { .. } => Err(Self::not_one_table()),
        }
    }

    /// The refusal of [`Self::table`].
    fn not_one_table() -> io::Error {
        io::Error::other("the dense engine's pool is one block table, never a grid card's tables")
    }

    /// The bytes one layer's cache spans, and the bytes one stream's region spans inside it. Both
    /// are chosen on the host, because the offset a lane carries is thirty-two bits wide.
    /// **Where a region's row of the block table begins.**
    ///
    /// Every stage that touches the cache passes this and nothing else about where the region is:
    /// the row is the region, and a stage that also shifted a pointer would shift it twice.
    fn row_for(&mut self, seat: Seat, claim: Claim) -> io::Result<RowVa> {
        let region = seat.index();
        if region >= self.sequences {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a stage names a cache region this engine does not hold",
            ));
        }
        // **Map first, then write the row back, then answer with the address.** The order is the
        // whole contract: a dispatch touching position `P` of this region against a row the card
        // has not been given would read an unmapped entry, and an unmapped entry is `u32::MAX`,
        // which is no guard: the kernels add a 32-bit offset built from it to the arena's base with
        // no bound, so it wraps to memory past the arena, a silent read. Only the mapping before the
        // dispatch, and the slack entry past it (`BlockTable::SLACK_ENTRIES`, held by the kernels'
        // `TABLE_ENTRIES_READ_PAST`), keep every read inside the region.
        //
        // Only a changed row is sent. `map_through` answers that, and answers `false` for the case
        // that is the rule: one more token in a block the region already holds. Re-sending
        // unconditionally would copy a row per token on the hot path.
        // **The address comes back from the call that mapped, and from nowhere else.**
        //
        // It used to be computed here after the mapping, and a critic wrapped the mapping in
        // `if false { … }`: the arithmetic still ran, the structural check still saw its three
        // lines in the right order, and every test passed. `MappedRow` has no constructor a caller
        // can reach, so there is no offset without the call that produced it.
        // **A pool with no free block for the claim is the pool's shortfall** (the ordinary `BUSY`
        // contract, `plugin::error`): the table counts before it spends, so nothing is mapped, and
        // the claim waits as the mixed engine's does ([`Self::mapping_refusal`]); a claim past the
        // window stays the caller's `INVALID`
        //
        // **A mapping the backed blocks cannot hold backs what it lacks first** (a pool backed on
        // demand: an import's or a graft's blocks past its seat's promise are mapped while `P`
        // backs them, as they were while the pool was backed whole at its cut)
        let short = self.blocks_short_of(region, claim.positions());
        if short > 0 && self.pool.extents.is_some() {
            let _ = self.back_on_demand(short)?;
        }
        let mapped = match self.pool.table.map_and_row(region, claim.positions()) {
            Ok(mapped) => mapped,
            Err(refusal) => return Err(self.mapping_refusal(region, claim.positions(), refusal)),
        };
        let changed = mapped.to_send().is_some();
        let row = self.send_row(region, mapped)?;
        self.staged_or(region, row, changed)
    }

    /// **The blocks a mapping of `region` through `positions` lacks of the table's free blocks**:
    /// zero where the table holds it (the rule: one more token in a block the region holds).
    ///
    /// Counted as the table grants a mapping (`BlockTable::map_through`): of its free blocks only
    /// the part no other region has been promised, so a seat that maps past its promise beside a
    /// promised seat's unmapped blocks is short of them and backs its own.
    fn blocks_short_of(&self, region: usize, positions: usize) -> usize {
        let held = self.pool.table.held(region).unwrap_or(0);
        let wanted = positions
            .div_ceil(self.geometry.block_positions())
            .saturating_sub(held);
        if wanted == 0 {
            return 0;
        }
        let room = self
            .pool
            .table
            .room_for(region)
            .unwrap_or(0)
            .min(self.pool.table.free_blocks());
        wanted.saturating_sub(room)
    }

    /// **Backs `blocks` more blocks of a pool backed on demand** (a model whole on its card
    /// under the one byte budget): the shared backing past the table's limit
    /// ([`tenta_pool_runtime::back_kv`] over this engine's arenas, an extent a grant of the
    /// card's account). Nothing for a pool cut at its size and for a stage's or a rank's, backed
    /// whole at the cut. A budget that cannot back them answers what it did
    /// ([`tenta_pool_runtime::Backing`]) and keeps the extents it mapped: the caller's promise or
    /// mapping then reads the table's own shortfall.
    ///
    /// # Errors
    /// A card that refuses a wait or a map.
    fn back_on_demand(&mut self, blocks: usize) -> io::Result<tenta_pool_runtime::Backing> {
        if self.pool.extents.is_none() || blocks == 0 {
            return Ok(tenta_pool_runtime::Backing::Backed);
        }
        // (past the records the promised seats still want: Gemma 4's drafter's contexts are promised with their blocks)
        tenta_pool_runtime::back_kv_past_records(
            &mut crate::kernels::schedule::AmdPoolHost(self),
            blocks,
            false,
        )
    }

    /// **Gives the pool's backed tail back where another workspace shares the card's budget**
    /// (`kernels::schedule::trim_shared_tail`, the mixed engine's trim after a release, a
    /// truncation or a dropped prefix): nothing for a pool alone on its card, a stage's, a
    /// rank's or one cut at its size. Answers the extents given back.
    ///
    /// # Errors
    /// A card that refuses a wait, a copy or an unmap.
    pub(crate) fn trim_shared_tail(&mut self, land: bool) -> io::Result<usize> {
        crate::kernels::schedule::trim_shared_tail(self, land)
    }

    /// **The pool's staged seat reads its row through the staged table** (the mixed engine's
    /// rule, `kernels::schedule::kv_stage`): its blocks on the disk tier are named as the stage
    /// window's slots, every other block as the mapping named it; any other seat, and the staged
    /// seat with nothing on the tier, keeps the mapped `row`. A pass asks a seat's row once a
    /// stage, so the staged table is written where the pass first asks and where the mapping
    /// `changed`, and answered as written in between.
    fn staged_or(&mut self, region: usize, row: RowVa, changed: bool) -> io::Result<RowVa> {
        let Some(stage) = self.kv_stage.as_mut() else {
            return Ok(row);
        };
        if !self.pool.table.is_staged(region) {
            return Ok(row);
        }
        if let (false, Some(kept)) = (changed, stage.kept_rows()) {
            return Ok(kept.first().copied().unwrap_or(row));
        }
        Ok(crate::kernels::schedule::kv_stage::staged_rows_of(
            &self.pool.table,
            self.transfer.stage_window(),
            Some(stage),
            &[region],
        )?
        .and_then(|rows| rows.first().copied())
        .unwrap_or(row))
    }

    /// **Submits a pass's whole plan**: staged where a row of the pool's staged seat was mapped
    /// through the window (cut at every attention layer and gated on the tier's reads,
    /// `kernels::schedule::kv_stage::submit_staged_pass`; this engine shapes no plan), else as
    /// any pass ([`Self::submit_streamed`]).
    fn submit_pass(&mut self, mut plan: Vec<Dispatch>) -> io::Result<Duration> {
        use crate::kernels::schedule::kv_stage;
        let Some(runs) = self
            .kv_stage
            .as_mut()
            .and_then(kv_stage::KvStage::take_pass)
        else {
            return self.submit_streamed(&plan);
        };
        let started = Instant::now();
        let arenas = kv_stage::staged_arenas(&self.key_cache, &self.value_cache);
        let reads = self.transfer.stage_reads(self.key_cache.len())?;
        let stage = self
            .kv_stage
            .as_mut()
            .ok_or_else(|| io::Error::other("a staged pass with no stage"))?;
        kv_stage::submit_staged_pass(
            kv_stage::StagedPass {
                runner: &mut self.runner,
                weights: Some(self.program.weights_mut().tiers_mut()),
                stage,
                reads,
                arenas,
            },
            &mut plan,
            &runs,
            |_| {},
        )?;
        Ok(started.elapsed())
    }

    /// **What a row's mapping the block table refused answers** (the ordinary `BUSY` contract,
    /// `plugin::error`, [`crate::kernels::schedule::mapping_refusal_of`]): a pool with too few free
    /// blocks is `PoolRoomShort`, `bytes_short` the blocks short at the pool's own block bytes under
    /// the one byte budget (zero for a pool cut in seats); any other refusal the table's, `INVALID`.
    fn mapping_refusal(
        &self,
        region: usize,
        reach: usize,
        refusal: tenta_cache::CapacityRefusal,
    ) -> io::Error {
        let block_bytes = self
            .pool_ledger
            .as_ref()
            .and_then(|_| {
                self.layer_prefix_bytes(self.geometry.block_positions())
                    .ok()
            })
            .and_then(|(key, value)| {
                key.checked_add(value)?
                    .checked_mul(self.key_cache.len())
                    .map(|bytes| bytes as u64)
            });
        // the dense pool never hands out more than its blocks, so a short block is its own bytes
        // (what the budget could still back was asked before the claim, `Self::row_for`); over a host store a
        // claim is bounded by the window alone and the spills in flight are named
        let stored = self.pool.table.has_store();
        let room = crate::kernels::schedule::ClaimRoom {
            held: self.pool.table.held(region).unwrap_or(0),
            most: (!stored).then(|| self.pool.table.pool_blocks()),
            landing: self.pool.landing_blocks(),
        };
        crate::kernels::schedule::mapping_refusal_of(region, reach, refusal, room, |blocks| {
            block_bytes.map(|bytes| bytes.saturating_mul(blocks as u64))
        })
    }

    /// **Holds the table's blocks at and past `limit` out of every row's reach** (a card test's
    /// store-less pool at its extent, the ordinary `BUSY` contract), or with `None` reads the limit
    /// alone; answers the limit before and the extent the seats hold.
    #[cfg(test)]
    pub(crate) fn limit_kv_for_a_test(
        &mut self,
        limit: Option<usize>,
    ) -> io::Result<(usize, usize)> {
        let answer = (self.pool.table.block_limit(), self.pool.table.held_extent());
        if let Some(limit) = limit {
            self.pool
                .table
                .limit_blocks(limit)
                .map_err(io::Error::other)?;
        }
        Ok(answer)
    }

    /// **Holds a prompt of several chunks to the blocks its seat may map now** (the ordinary `BUSY`
    /// contract, `plugin::error`): the blocks `region` still lacks through `reach` past the free
    /// blocks no other seat was promised answer `PoolRoomShort` before the first chunk, where the
    /// later chunk's mapping would have been refused after the earlier ones wrote.
    fn room_for_reach(&mut self, region: usize, base: usize, rows: usize) -> io::Result<()> {
        // a reach past the window is the caller's, refused as the chunk's own pass refuses it
        if let Err(refusal) = self.geometry.span(base, rows) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a prompt of {rows} rows at {base}: {refusal}"),
            ));
        }
        let reach = base + rows;
        // a pool with a host store makes the write's blocks the card's and the card's room for
        // the whole reach first (nothing on a pool without one)
        crate::kernels::schedule::room_for_pass(self, region, base, reach, &[])?;
        let Some(refusal) = self
            .pool
            .reach_short(region, reach, &DENSE_EXTENTS)
            .map_err(io::Error::other)?
        else {
            return Ok(());
        };
        Err(self.mapping_refusal(region, reach, refusal))
    }

    /// **Puts a row on the card when the mapping moved it, and answers with where it is.**
    ///
    /// The one road from a mapping to an address, so that the copies — which need the upload and
    /// not the address — and the dispatches — which need both — cannot drift into two versions of
    /// "when does a row have to be sent".
    ///
    /// **This is a text-pinned decision and it is weaker than a test.** There is no
    /// [`NativePrefillEngine`] without a card, so `one_place_computes_where_a_region_row_begins`
    /// reads these lines rather than running them, and a critic has twice left them standing and
    /// dead — `if false { … }`, and then `mapped.to_send().filter(|row| row.is_empty())` — with all
    /// one hundred and ninety tests green. What sees a dead upload is `examples/row-upload`, which
    /// claims a region and compares the buffer the card reads with the map the host holds; the
    /// mutation table in `evidence/TF-P02-054/raw/` records that it does, for both spellings.
    /// **Where a tiled lane's programs read region `region`'s row** (ADR-0049 amendment of 2026-12-12), its row just sent
    /// at `at` by [`Self::send_row`]: the row's tiled entries in [`TiledTable`] and the tiles a table entry, rewritten
    /// from the map's own row at every send (only its entries that differ from what the mirror last wrote), so no road that
    /// writes the table itself (a swap, an image, a fill) leaves them stale; `None` for a lane the mirror does not tile.
    pub(super) fn tiled_lane_row(
        &mut self,
        region: usize,
        at: usize,
        lane: usize,
    ) -> io::Result<Option<(u64, u64)>> {
        if !self
            .tiled_table
            .as_ref()
            .is_some_and(|table| table.tiles_lane(lane))
        {
            return Ok(None);
        }
        let whole = self
            .table()?
            .row_le_bytes(region)
            .map_err(io::Error::other)?;
        let Some(table) = self.tiled_table.as_mut() else {
            return Ok(None);
        };
        table.write(at, &whole)?;
        Ok(Some((table.row(at), table.tiles as u64)))
    }

    fn send_row(&mut self, expected_region: usize, mapped: MappedRow) -> io::Result<RowVa> {
        // **A tautology at every call site, said plainly, because the commit that added this claimed
        // otherwise.** It claimed this was "the one place in the tree where a region comparison is
        // not a tautology". It is not: `MappedRow.region` is literally the argument the caller passed
        // to `map_and_row` / `truncate_and_row` / `claim_runs`, and each of the three call sites here
        // hands `send_row` that same expression. The comparison is `f(x).region == x`, so it can only
        // catch a defect inside `tenta-cache` — never a caller naming the wrong region.
        //
        // It is kept for that narrow value and because it costs nothing, not because it closes the
        // attack it was written for. Nothing in this crate reaches `send_row` either: every
        // `with_cache` in the test module binds a refusal, so no test holds a constructed engine.
        if mapped.region() != expected_region {
            return Err(io::Error::other(format!(
                "a row mapped for region {} was sent as region {expected_region}",
                mapped.region()
            )));
        }
        if let Some(row) = mapped.to_send() {
            self.block_table.write(mapped.at(), row)?;
        }
        // **Through the named constructor, not the tuple.** This added the table's own base to the
        // mapping's offset by hand and wrapped the result in `RowVa(...)` directly — legal, because
        // the type is defined in this file, and so a third way in that its own doc did not list.
        // The guarantee was enforced against every file except the one that owns the type.
        Ok(RowVa::mapped(self.block_table.va(), &mapped))
    }

    /// **Claim the blocks a copy is about to touch, and answer with where they physically are.**
    ///
    /// Two numbers in, runs out. The range between them is built by [`graft_block_range`], which is
    /// checked by value — a prefix restore is the same rule at `now_at = 0`, and used to write
    /// `0..positions / block_positions` out for itself — and then handed to
    /// [`tenta_cache::BlockTable::claim_runs`], which claims the region through that range **and**
    /// answers with the runs for it.
    ///
    /// **The pairing is there rather than here on purpose.** It was two lines in this function, and
    /// a critic changed one of them each way round: first the claim to the span's own length, then,
    /// once that was answered, the *copy* to `0..blocks.len()` beside a correct claim. Both left all
    /// one hundred and ninety tests green, because each call had a test and the pairing had none.
    /// It has one now — `a_claim_covers_exactly_the_blocks_it_answers_with`, in the crate that owns
    /// the map, reading back both what the region holds and what the runs name.
    ///
    /// The direction is the other half: a restore writes what it moves and claims it, a capture
    /// reads what the region already holds and claims nothing, and a region that was never given
    /// those blocks then refuses rather than answering with somebody else's. [`claims`] is that
    /// rule with a value test; that *this* call passes the request's direction rather than a
    /// constant is pinned as text, and on the card shows up as `runs` refusing.
    fn claim_runs(
        &mut self,
        now_at: usize,
        positions: usize,
        direction: PrefixDirection,
    ) -> io::Result<ClaimedCopy> {
        // **a seat of ring lanes moves by its lanes' image** (ADR-0013 amendment of 2026-12-05, ring images): each lane's
        // blocks from its head, lane by lane, a whole seat from position zero (a graft onto a seat that holds blocks
        // carries no ring), below the card asked as a seat of one lane is, over every lane
        let runs = if self.pool.lanes.lanes() > 1 {
            self.claim_lane_runs(now_at, positions, direction)?
        } else {
            self.claim_region_runs(now_at, positions, direction)?
        };
        Ok(ClaimedCopy::from_claim(runs, direction))
    }

    /// **[`Self::claim_runs`] on a pool of one lane**: the selected seat's region through the blocks the copy touches,
    /// its row sent where the claim mapped.
    fn claim_region_runs(
        &mut self,
        now_at: usize,
        positions: usize,
        direction: PrefixDirection,
    ) -> io::Result<Vec<(u32, usize)>> {
        // **the pool's staged seat is copied by no card kernel** (its blocks on the disk tier are
        // read through the stage window alone): refused by name before the write's word or the
        // room is asked, so the refusal cuts and claims nothing
        let seat = self.active_sequence.index();
        if self.pool.staged_seat() == Some(seat) {
            return Err(io::Error::other(format!(
                "seat {seat} is staged from the disk tier: a copy by the card reads none of its \
                 blocks there"
            )));
        }
        // **a copy that writes claims card blocks**: on a pool with a host store the write's word
        // and the card's room are asked first, as a pass asks them (a graft, a prefix restore and
        // an image's import all claim here)
        if claims(direction) && self.pool.table.has_store() {
            crate::kernels::schedule::room_for_pass(self, seat, now_at, now_at + positions, &[])?;
        }
        // **a copy by the card's kernels reads card and store blocks alone**: on a pool with a
        // disk tier the seat's blocks rise first (a copy that claims asked it with its room; a
        // rise in flight is the word's ordinary wait), and a seat that still holds blocks there
        // after its rise is refused by name before any run is answered
        if self.holds_disk_tier() {
            if !claims(direction) {
                crate::kernels::schedule::rise_for_pass(self, &[seat])?;
            }
            let deep = self.pool.table.deep_held(seat).map_err(io::Error::other)?;
            if deep > 0 {
                return Err(io::Error::other(format!(
                    "seat {seat} holds {deep} blocks on the disk tier: a copy by the card reads \
                     none of them"
                )));
            }
        }
        let blocks = graft_block_range(now_at, positions, self.geometry.block_positions());
        let region = self.active_sequence.index();
        let (mapped, runs) = self
            .table_mut()?
            .claim_runs(region, blocks, claims(direction))
            .map_err(io::Error::other)?;
        if let Some(mapped) = mapped {
            let _row = self.send_row(self.active_sequence.index(), mapped)?;
        }
        Ok(runs)
    }

    /// **[`Self::claim_runs`] on a pool of ring lanes**: the selected seat's image of `[0, positions)`
    /// (`SeatLanes::image_runs`), read for a capture and claimed into the empty seat for a restore or an import, every
    /// lane's row sent. A copy at `now_at` past zero (a graft) is refused by name, with nothing moved.
    fn claim_lane_runs(
        &mut self,
        now_at: usize,
        positions: usize,
        direction: PrefixDirection,
    ) -> io::Result<Vec<(u32, usize)>> {
        if now_at != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a copy at {now_at} onto a seat of ring lanes: a seat's lanes move only as its whole image from \
                     position zero"
                ),
            ));
        }
        let seat = self.active_sequence.index();
        // (the guards of a seat of one lane, `claim_region_runs`, over the seat's lanes: the shared roads read a seat as
        // its lane regions, `SeatLanes::lane_regions`)
        if self.pool.staged_seat() == Some(seat) {
            return Err(io::Error::other(format!(
                "seat {seat} is staged from the disk tier: a copy by the card reads none of its \
                 blocks there"
            )));
        }
        // (a restore claims the empty seat's lanes each from the image's head, so its room is asked the same way: an
        // empty seat's origins are zero until `image_runs` sets them)
        if claims(direction) && self.pool.table.has_store() {
            crate::kernels::schedule::room_for_image(self, seat, positions)?;
        }
        if self.holds_disk_tier() {
            if !claims(direction) {
                crate::kernels::schedule::rise_for_pass(self, &[seat])?;
            }
            let mut deep = 0;
            for (region, _) in self.pool.lanes.lane_regions(seat) {
                deep += self
                    .pool
                    .table
                    .deep_held(region)
                    .map_err(io::Error::other)?;
            }
            if deep > 0 {
                return Err(io::Error::other(format!(
                    "seat {seat} holds {deep} blocks on the disk tier: a copy by the card reads \
                     none of them"
                )));
            }
        }
        let (rows, runs): tenta_pool_runtime::ImageRuns = {
            let tenta_pool_runtime::SeatPool { table, lanes, .. } = &mut self.pool;
            let tenta_cache::kv_table::KvTable::Whole(table) = table else {
                return Err(Self::not_one_table());
            };
            lanes
                .image_runs(table, seat, positions, claims(direction))
                .map_err(io::Error::other)?
        };
        for row in rows {
            let region = row.region();
            let _ = self.send_row(region, row)?;
        }
        Ok(runs)
    }

    /// **The blocks an image of `positions` holds**: every lane's from its head on a pool of ring lanes
    /// (`SeatLanes::image_blocks`), the region's `positions / block` on a pool of one lane.
    #[must_use]
    pub fn image_block_count(&self, positions: usize) -> usize {
        if self.pool.lanes.lanes() > 1 {
            self.pool.lanes.image_blocks(positions)
        } else {
            positions / self.geometry.block_positions().max(1)
        }
    }

    /// **The lanes an image of `positions` names** (ADR-0013 amendment of 2026-12-05, ring images): each lane's window,
    /// rows and the block its part begins at; none on a pool of one lane, whose header is what it was.
    #[must_use]
    pub fn image_lanes(&self, positions: usize) -> Vec<tenta_pool_runtime::transfer::LaneLayout> {
        let ProgramPart::Gemma4(part) = &self.program else {
            return Vec::new();
        };
        let heads = self.pool.lanes.image_heads(positions);
        part.image_lanes
            .iter()
            .zip(heads)
            .map(
                |(&(window, first_row, rows), head)| tenta_pool_runtime::transfer::LaneLayout {
                    window,
                    first_row,
                    rows,
                    head: u32::try_from(head).unwrap_or(u32::MAX),
                },
            )
            .collect()
    }

    /// The key and value cache of one layer. The layer is chosen by the buffer and the stream by
    /// the host pointer, so the offset a lane carries covers one stream's own positions.
    /// The first position of a layer's cache holding a half that is not finite, if there is one.
    ///
    /// A continuation folds every position before it, so one infinity anywhere in the cache makes the
    /// running maximum infinite and every weight `exp(inf - inf)`, which is a `NaN` that poisons the
    /// whole head. This reads the cache back and says where, which is the difference between knowing
    /// the answer went wrong and knowing which position wrote it.
    ///
    /// **It scans the selected seat, and until 2026-09-08 it scanned region zero whatever seat was
    /// selected.** So it answered "clean" for every seat but the first — the same shape as the
    /// defect this whole card began with, in the instrument meant to find that class of defect. A
    /// critic found it by reading; nothing here could have, because the value tests over the map
    /// never reach this function and the one caller runs on a card.
    pub fn scan_cache(
        &self,
        layer: usize,
        positions: usize,
    ) -> io::Result<Option<(usize, usize, u16)>> {
        // **A stream held narrower than half precision is skipped rather than misread.** Both the
        // packed key row and the row of eight-bit codes are shorter than a row of halves and none of
        // their bit patterns means what this test means, so walking one would read past the pool or
        // report an exponent that is a nibble.
        for (which, buffer) in [(0, &self.key_cache[layer]), (1, &self.value_cache[layer])]
            .into_iter()
            .filter(|(which, _)| !self.narrow_stream(*which))
        {
            for index in 0..positions.min(self.geometry.positions()) {
                // Through the map, for the reason `cache_row_base` gives: the region's linear base
                // is a second road to a region the row already names.
                let base = self.cache_row_base(self.active_sequence.index(), index)?;
                for half in half_row(buffer, base.at())? {
                    // exponent all ones is an infinity or a NaN, whichever the mantissa says
                    if half & 0x7c00 == 0x7c00 {
                        return Ok(Some((which, index, half)));
                    }
                }
            }
        }
        Ok(None)
    }

    /// **The one thing a narrow row still cannot do, said where it is asked for.**
    ///
    /// Parking, restoring and now grafting all work over any row. What does not is reading or
    /// writing a *single position* as halves: `read_cache_row` and `write_cache_row` exist to price
    /// a narrower encoding by narrowing every row through the reference while the kernels stay as
    /// they are, and a run that already holds the narrow cache has answered that question by
    /// running. So the two answer the same question two ways and cannot both be on.
    fn refuse_a_packed_row(&self, stream: usize) -> io::Result<()> {
        if self.narrow_stream(stream) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "this stream of this run is held narrower than half precision, so it has no row \
                 of halves to read or write",
            ));
        }
        self.refuse_a_share_row()
    }

    /// Whether stream `stream` (zero the keys, otherwise the values) is held narrower than half
    /// precision.
    fn narrow_stream(&self, stream: usize) -> bool {
        use crate::kernels::catalogue::CacheRow;
        let (key_row, value_row) = self.cache.dense_rows();
        match stream {
            0 => key_row != CacheRow::Half,
            _ => value_row != CacheRow::Half,
        }
    }

    /// **Refuses a whole-row probe on a card that caches its share of the key heads** (ADR-0049
    /// S24-7b): its cache row is its own key heads, not the model's [`KV_ELEMENTS`], so a probe
    /// written for the whole row would read or write another position's elements.
    fn refuse_a_share_row(&self) -> io::Result<()> {
        if self.heads.whole() {
            return Ok(());
        }
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "this card caches {} of the model's key heads, a row of {} elements, and a cache \
                 row probe reads the whole model's row of {KV_ELEMENTS}",
                self.heads.key_heads,
                self.heads.kv_elements()
            ),
        ))
    }

    /// The region is named rather than assumed, because a batched step gives each seat its own and a
    /// row read from the wrong one would be a different request's history.
    pub fn read_cache_row(
        &self,
        layer: usize,
        stream: usize,
        region: usize,
        index: usize,
    ) -> io::Result<Vec<f32>> {
        self.refuse_a_packed_row(stream)?;
        let buffer = self.cache_stream(layer, stream)?;
        let base = self.cache_row_base(region, index)?;
        Ok(half_row(buffer, base.at())?
            .into_iter()
            .map(crate::kernels::gemm::half_value)
            .collect())
    }

    /// Writes one position of one stream of a layer's cache, narrowed by the same encoder the append
    /// kernel's convert implements.
    pub fn write_cache_row(
        &mut self,
        layer: usize,
        stream: usize,
        region: usize,
        index: usize,
        values: &[f32],
    ) -> io::Result<()> {
        if values.len() != KV_ELEMENTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a cache row is {KV_ELEMENTS} elements and this one is {}",
                    values.len()
                ),
            ));
        }
        self.refuse_a_packed_row(stream)?;
        let base = self.cache_row_base(region, index)?;
        let mut raw = Vec::with_capacity(KV_ELEMENTS * 2);
        for value in values {
            raw.extend_from_slice(&crate::kernels::gemm::half_bits(*value).to_le_bytes());
        }
        let buffer = match stream {
            0 => self.key_cache.get_mut(layer),
            1 => self.value_cache.get_mut(layer),
            _ => None,
        }
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a cache has two streams and {layer} layers, not stream {stream}"),
            )
        })?;
        buffer.write(base.at() as u64, &raw)
    }

    fn cache_stream(&self, layer: usize, stream: usize) -> io::Result<&CacheArena> {
        match stream {
            0 => self.key_cache.get(layer),
            1 => self.value_cache.get(layer),
            _ => None,
        }
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a cache has two streams and {layer} layers, not stream {stream}"),
            )
        })
    }

    /// Where a region's position starts, in bytes of a half-precision row.
    ///
    /// **Through the map, not through `geometry.offset(region, position)`.** That was the third
    /// shape of the second road this card is closing — the region's linear base again — and it is
    /// the one `read_cache_row` and `write_cache_row` both take. Under the identity table
    /// `BlockTable::position_elements` answers the same number, which
    /// `a_positions_elements_are_the_geometrys_offset_under_the_identity` pins; under any other map
    /// it answers where the position really is, and refuses a position in a block the region does
    /// not hold rather than offsetting into whatever is there.
    fn cache_row_base(&self, region: usize, index: usize) -> io::Result<RowOffset> {
        cache_row_base(self.table()?, region, index)
    }

    /// **The three programs that write and read this run's cache, from one place.**
    ///
    /// See [`crate::kernels::catalogue::CachePrograms`] for why they are chosen together.
    fn cache_programs(&self) -> crate::kernels::catalogue::CachePrograms {
        self.cache.dense_programs()
    }

    /// **Every layer's key and value cache, in layer order.**
    ///
    /// One place, because it is wiring and wiring is where the tests were not looking: a critic
    /// reversed this iteration at one of its two call sites — grafting every layer's staged bytes
    /// into a different layer's cache, which is real corruption — and all one hundred and
    /// eighty-eight tests passed. The plan builders it feeds are functions of their arguments and
    /// tested as such; the list handed to them was neither.
    ///
    /// It cannot be checked by a unit test without a device, so what pins it is
    /// `the_layer_list_is_built_once_and_in_order`, which reads this body and both call sites.
    /// A structural check is weaker than a value check and is what there is.
    fn layer_cache_vas(&self) -> Vec<(u64, u64)> {
        (0..self.key_cache.len())
            .map(|layer| self.cache_va(layer))
            .collect()
    }

    fn cache_va(&self, layer: usize) -> (u64, u64) {
        (self.key_cache[layer].va(), self.value_cache[layer].va())
    }

    fn kv_stage(
        &mut self,
        vas: &Vas,
        layer: u64,
        first_position: u32,
        tokens: usize,
    ) -> io::Result<Dispatch> {
        self.kv_stage_for(self.sequence(), vas, layer, first_position, tokens)
    }

    /// [`Self::kv_stage`] for the seat a packed prompt pass's run names (TF-P02-100).
    fn kv_stage_for(
        &mut self,
        seat: Seat,
        vas: &Vas,
        layer: u64,
        first_position: u32,
        tokens: usize,
    ) -> io::Result<Dispatch> {
        let (key_va, value_va) = self.cache_va(layer as usize);
        // The positions this dispatch touches are `first_position ..= first_position + tokens - 1`,
        // so the region has to be mapped through `first_position + tokens`. Passed rather than
        // guessed: the region here is `self.active_sequence`, which says nothing about how far the
        // request has got, and guessing it from the geometry would map the whole region up front —
        // the identity table with extra steps.
        let through = Claim::stage(first_position as usize, tokens);
        let arguments = vec![
            (0, key_va),
            (8, value_va),
            (16, vas.key),
            (24, vas.value),
            (32, u64::from(first_position)),
            (36, 0),
            // Where this region's positions physically are. `TF-P02-054`: the pointer is the
            // layer's and the region is the row's.
            self.row_for(seat, through)?.argument(40),
        ];
        // **The append of the row this card caches** (ADR-0049 S24-7b): the whole model's through
        // the cache's own trio, a share of the key heads through its share's append
        let program = if self.heads.whole() {
            self.cache_programs().append
        } else {
            self.heads.programs_over(self.cache)?.append
        };
        // **The grid is the program's**: the FP8 append is one wave a position and key head, the
        // others a thread an element of the row.
        let workgroups = if self.cache.fp8_keys {
            self.heads.fp8_append_workgroups(tokens)
        } else {
            tokens * self.heads.kv_elements() / usize::from(program.threads())
        };
        Ok(Dispatch {
            program,
            workgroups: workgroups as u32,
            barrier: true,
            arguments,
        })
    }

    fn attention_stage(
        &mut self,
        vas: &Vas,
        layer: u64,
        first_position: u32,
        tokens: usize,
    ) -> io::Result<Dispatch> {
        self.attention_stage_for(self.sequence(), vas, layer, first_position, tokens)
    }

    /// [`Self::attention_stage`] for the seat a packed prompt pass's run names (TF-P02-100).
    fn attention_stage_for(
        &mut self,
        seat: Seat,
        vas: &Vas,
        layer: u64,
        first_position: u32,
        tokens: usize,
    ) -> io::Result<Dispatch> {
        let (key_va, value_va) = self.cache_va(layer as usize);
        // Attention reads the region up to and including this dispatch's last position, plus the
        // entry past it that the flash attention loads and never uses. The slack entry past the
        // region's prefix repeats its highest mapped block, so mapping through the last position
        // covers wherever that read lands.
        let through = Claim::stage(first_position as usize, tokens);
        let arguments = vec![
            (0, vas.attention),
            (8, vas.query),
            (16, key_va),
            (24, value_va),
            (48, u64::from(first_position)),
            (52, 0),
            self.row_for(seat, through)?.argument(56),
        ];
        // **The prompt attention over this card's heads** (ADR-0049 S24-7b): the whole model's
        // through the cache's own trio, a share of the key heads through its share's program
        let program = if self.heads.whole() {
            self.cache_programs().prompt
        } else {
            self.heads.programs_over(self.cache)?.prompt
        };
        Ok(Dispatch {
            program,
            workgroups: (tokens / ATTENTION_TOKEN_GROUP * self.heads.query_heads()) as u32,
            barrier: true,
            arguments,
        })
    }
}

/// **The rows a dense prompt of `tokens` dispatches**: every chunk's width as
/// [`NativePrefillEngine::prefill_span`] cuts it (a whole chunk while one is left, the last one's
/// width a power of two of at least the head tile), so its mapping's reach from its first position.
pub(crate) fn dense_prompt_reach(tokens: usize) -> usize {
    let mut reach = 0;
    while reach < tokens {
        reach += super::working::CHUNK_TOKENS
            .min(tokens - reach)
            .max(HEAD_TOKENS)
            .next_power_of_two()
            .clamp(HEAD_TOKENS, super::working::CHUNK_TOKENS);
    }
    reach
}

#[derive(Clone, Copy)]
struct Vas {
    hidden: u64,
    normed: u64,
    normed_attention: u64,
    half_hidden: u64,
    half_feed: u64,
    query: u64,
    key: u64,
    value: u64,
    attention: u64,
    projected: u64,
    gate: u64,
    up: u64,
}

/// **How far an operation claims a region, and the only way to say it.**
///
/// A newtype rather than a `usize`, because a `usize` is what the defect looks like — and the first
/// version of this type did not go far enough. It stopped `row_for(seat, positions)` from
/// compiling, and a critic wrote
///
/// ```text
/// self.row_for(self.active_sequence, Claim::graft(0, positions))?;
/// ```
///
/// which is correctly typed, names the right rule, carries the wrong number, and puts the original
/// bug back with all one hundred and ninety tests green. **A type that wraps a `usize` and lets
/// every constructor take any `usize` is a `usize`.** The sweep did not see it either: it counted
/// the literal `Claim::graft(now_at, positions)`, and this is a different string.
///
/// The answer for the **copies** was to stop expressing the claim here at all. A restore and a
/// graft each compute the range of blocks they are about to write, and
/// [`tenta_cache::BlockTable::claim_runs`] takes that range once and does both halves — claims the
/// region through it, and answers with where those blocks physically are — in the crate that owns
/// the map, where `a_claim_covers_exactly_the_blocks_it_answers_with` reads back both and fails if
/// they disagree. That was not pedantry: with the two halves side by side here, a critic left the
/// claim correct and shifted the **copy** to `0..blocks.len()`, and one hundred and ninety tests
/// stayed green while every graft landed at its region's beginning. Two users of one value in one
/// function is a convention; an argument is a place to write a second expression.
///
/// So what is left of this type is the **dispatches**, which claim a position rather than a range
/// because no range is computed beside them. [`Self::step`] and [`Self::stage`] are both checked
/// by value here — `37ffeb3` said all four constructors of the time were and only two were, and a
/// critic put an off-by-one into `step` and dropped `first_position` from `stage` with all one
/// hundred and ninety tests green. Both saturate rather than wrapping: a saturated claim is
/// refused by `map_through` as a region overflow, where a wrapped one would quietly map too
/// little.
///
/// **What no test here can see** is the *seat* a claim is made for. A critic wrote `let region =
/// 0;` inside [`NativePrefillEngine::row_for`] and every seat addressed seat zero's row, with the
/// suite and every device example green — the copies do not reach `row_for` any more, so only a
/// dispatch does. Three concurrent requests answered 0/3, one seat's answer carrying another's
/// prompt. For that class the concurrent probe is the check, and there is no other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Claim(usize);

impl Claim {
    /// **A step claims one past the position it is about to write.** The position is an index and
    /// the map counts, so a step at position zero claims one position and not none.
    const fn step(position: usize) -> Self {
        Self(position.saturating_add(1))
    }

    /// **A stage claims the end of the run of positions it touches.**
    ///
    /// `first_position ..= first_position + tokens - 1` are written and read, so the region has to
    /// hold `first_position + tokens`.
    const fn stage(first_position: usize, tokens: usize) -> Self {
        Self(first_position.saturating_add(tokens))
    }

    /// How many positions this claim covers.
    const fn positions(self) -> usize {
        self.0
    }
}

/// **What one claim bought: the blocks a copy is to address, and the direction it moves in.**
///
/// The two travel together because they came from one call, and a copy that reads either of them
/// from somewhere else is a copy that can disagree with what was claimed. That is not a
/// hypothetical about either field:
///
/// - the **runs** were a bare `Vec` handed to [`prefix_copy_plan`], and a critic sliced them to
///   `&runs[..1]` at the call site — a prefix restore that copies its first run and leaves the
///   rest of the region holding whatever was there. Both suites green, and **no probe in this tree
///   can see it**, because nothing here produces a region of more than one run;
/// - the **direction** was passed twice out of `move_prefix`, once to the claim and once to the
///   plan, and a critic replaced the second with the constant `PrefixDirection::In` — a capture
///   that overwrites the region it was asked to read out. Both suites green.
///
/// A struct does not make either impossible; it makes them one value with one source, so the edit
/// that breaks them has to say what it is doing. Reading a field is not the same as inventing one.
///
/// **It lives in a module of its own, and that is the whole of what makes the sentence above
/// true.** As a plain struct beside its callers it could be rebuilt at any call site —
/// `ClaimedCopy { runs: c.runs()[..1].to_vec(), direction: PrefixDirection::In }` restored both
/// defects in one line each, with both suites green. Private fields behind a module boundary
/// cannot be written from outside it, so `ClaimedCopy::from_claim` is the only road to one, and
/// that road is counted.
use claimed::ClaimedCopy;

mod claimed {
    use super::PrefixDirection;

    /// The runs and the direction, with no way in but the constructor.
    pub(in crate::kernels::chunk) struct ClaimedCopy {
        runs: Vec<(u32, usize)>,
        direction: PrefixDirection,
    }

    impl ClaimedCopy {
        /// **The one road to a `ClaimedCopy`, and it takes both halves at once.**
        ///
        /// Reachable outside this module because the engine builds one from the map's answer and
        /// the test module builds one from runs it chose. Two callers, counted.
        pub(in crate::kernels::chunk) const fn from_claim(
            runs: Vec<(u32, usize)>,
            direction: PrefixDirection,
        ) -> Self {
            Self { runs, direction }
        }

        /// The blocks this claim covers, as coalesced runs of consecutive physical blocks.
        pub(in crate::kernels::chunk) fn runs(&self) -> &[(u32, usize)] {
            &self.runs
        }

        /// Which way the bytes move, from the same call that claimed the blocks.
        pub(in crate::kernels::chunk) const fn direction(&self) -> PrefixDirection {
            self.direction
        }
    }
}

/// **Where a region's position starts, in bytes of a half-precision row.**
///
/// A free function over the map because the method on the engine could not be tested at all —
/// there is no [`NativePrefillEngine`] without a card — and it is the **only** address road for
/// `read_cache_row`, `write_cache_row` and `scan_cache`. Both of its halves mutated green under a
/// critic: the region argument replaced by `0`, which points every seat's host read and write at
/// seat zero, and the `* 2` replaced by `* 1`, which lands every one of them at half its offset,
/// on another position's data. Two lines, three callers, no test.
///
/// It has one now. Two bytes an element because a cache row is half precision; a packed key row
/// and a row of eight-bit codes are narrower and `refuse_a_packed_row` turns those callers away
/// before they reach here.
fn cache_row_base(map: &BlockTable, region: usize, index: usize) -> io::Result<RowOffset> {
    map.position_elements(region, index)
        .map_err(io::Error::other)?
        .checked_mul(2)
        .map(RowOffset)
        .ok_or_else(|| io::Error::other("a cache row offset does not fit in a machine word"))
}

/// **One half-precision row of a layer's cache, read back as the halves it holds, in order.**
///
/// `read_cache_row` and `scan_cache` read a row a word at a time through `MemoryBuffer`'s volatile
/// accessor while the cache was a list of whole card buffers. It is a `SplitArena` since
/// TF-P02-068 phase C item 2 (slice D2), and a row may be in either piece — never across the seam,
/// which falls on a block boundary — so the row is copied through the arena's own read, which
/// finds the piece. Not volatile, for the reason `MemoryBuffer::read` gives: both callers read a
/// cache the device has finished writing. The halves come out in the order the two words' low and
/// high halves did, because the host is little-endian and so is the row.
fn half_row(buffer: &CacheArena, at: usize) -> io::Result<Vec<u16>> {
    let mut raw = [0u8; KV_ELEMENTS * 2];
    buffer.read(at as u64, &mut raw)?;
    Ok(halves_of(&raw))
}

/// **A row's bytes as the halves they hold**, in the order the two little-endian words' low and
/// high halves came out when the row was read a word at a time. A free function of a fixed-width
/// row so a test holds the order and the width without a card.
fn halves_of(raw: &[u8; KV_ELEMENTS * 2]) -> Vec<u16> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

/// **Where a position's row starts inside a layer's buffer, and it does no arithmetic either.**
///
/// The host-side twin of [`RowVa`], for the same reason and from the same attack: a critic wrote
/// `self.cache_row_base(region, index)? * 0` in `read_cache_row`, in `write_cache_row` and in
/// `scan_cache`, and every seat then read — and **wrote** — at offset zero, with both suites green
/// and the counted call sites untouched. The seat argument was pinned; what the answer was
/// multiplied by afterwards was not.
///
/// [`Self::at`] is the one way out, and its three uses are counted. Like `RowVa` this makes the
/// one-token edit not compile; it does not make `base.at() * 0` impossible.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RowOffset(usize);

impl RowOffset {
    /// The offset, in bytes from the beginning of the layer's buffer.
    const fn at(self) -> usize {
        self.0
    }
}

/// **A seat and a stream now live in `tenta-core-types`** — they were the only two backend types in
/// the engine contract's signatures, and a contract naming one backend's types is not a contract
/// (`PLAN.md` phase B). Re-exported rather than mirrored so there is one definition and no
/// conversion on the way to a kernel's argument block.
pub use tenta_core_types::seat::{BatchStream, Seat};

/// **The device address of a region's row of the block table, and it does no arithmetic.**
///
/// `row_for` answered with a `u64` until 2026-09-09, and a critic subtracted four from it at each
/// of the three sites that use one:
///
/// ```text
/// raw.extend_from_slice(&(self.row_for(region, claim)? - 4).to_le_bytes());
/// (56, self.row_for(self.active_sequence, through)? - 4),
/// ```
///
/// Every seat then indexed into the row of the seat below it — **this card's founding defect,
/// verbatim** — with all one hundred and ninety-three tests green. Three separate pins stood over
/// those lines and none of them saw it: they pin the *call*, and the defect is in what happens to
/// its answer. A pin on a value cannot see arithmetic done to it afterwards.
///
/// So the answer is not a `u64`. There is no `Add`, no `Deref`, and no `into_u64`, and
/// `row_for(…)? - 4` does not compile.
///
/// **The ways in and out, counted, because the previous version of this comment was wrong.** It
/// claimed "no `Sub`" and "the two ways out" while the same commit added a third way out and two
/// ways in; a critic then rebuilt the founding defect through one of them with every test green.
/// Out: [`Self::to_le_bytes`], [`Self::argument`], and [`Self::delta_from`] — a subtraction, named,
/// answering a `u64` only for the difference of two rows a mapping produced. In: [`Self::mapped`],
/// which requires a [`MappedRow`] no caller outside `tenta-cache` can build, and [`Self::flat`],
/// which exists only under `cfg(test)` or the `conformance` feature and is therefore absent from
/// the build the gate lints the engine library with.
///
/// **What this does not do**, said plainly because the last ten rounds are a list of guards
/// described as stronger than they were: `row.argument(56).1` is a `u64` again and can be given
/// arithmetic. That is a visibly gratuitous edit rather than a one-token one, and the two calls
/// are counted — it is not an impossibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowVa(u64);

/// **A pool table's mirror in 16-position tiles** (ADR-0049 amendment of 2026-12-12, each kind by its own rule): the
/// group's table holds `16 · tiles` positions a block, and a lane cut by key heads holds every position of a block, so
/// its one-card programs read block `b`'s tile `k` at entry `tiles · b + k`, a pool row of the lane's width a position.
/// Every entry of the table is mirrored (an unmapped entry stays unmapped in every tile), so a row the table sends is
/// current here too.
pub(crate) struct TiledTable {
    buffer: MemoryBuffer,
    /// The table's own entries as the mirror last wrote them: a send writes only the entries that differ, since the
    /// buffer is uncached host memory and a whole row a seat, lane and rank every round held an eight-seat decode
    /// round at 30 ms where its passes took 13.
    shadow: Vec<u8>,
    tiles: usize,
    /// One a pool lane: whether its programs read this mirror.
    lanes: Vec<bool>,
}

impl TiledTable {
    /// The mirror of the table `raw` (its little-endian `u32` entries) in `tiles` tiles a block.
    pub(crate) fn of(
        context: &NativeContext,
        raw: &[u8],
        tiles: usize,
        lanes: Vec<bool>,
    ) -> io::Result<Self> {
        let expanded = tiled_entries(raw, tiles);
        let mut buffer =
            MemoryBuffer::allocate(context, expanded.len() as u64, MemoryKind::HostData)?;
        buffer.write(0, &expanded)?;
        Ok(Self {
            buffer,
            shadow: raw.to_vec(),
            tiles,
            lanes,
        })
    }

    /// Whether pool lane `lane`'s programs read this mirror.
    pub(crate) fn tiles_lane(&self, lane: usize) -> bool {
        self.lanes.get(lane).copied().unwrap_or(false)
    }

    /// Each pool lane's tiles a table block: the mirror's for a lane that reads it, one otherwise.
    pub(crate) fn lane_tiles(&self) -> Vec<u64> {
        self.lanes
            .iter()
            .map(|tiled| if *tiled { self.tiles as u64 } else { 1 })
            .collect()
    }

    fn write(&mut self, at: usize, row: &[u8]) -> io::Result<()> {
        let end = at
            .checked_add(row.len())
            .filter(|end| {
                *end <= self.shadow.len() && at.is_multiple_of(4) && row.len().is_multiple_of(4)
            })
            .ok_or_else(|| io::Error::other("a tiled row past the mirror's table"))?;
        let mut word = 0;
        while word < row.len() {
            if row[word..word + 4] == self.shadow[at + word..at + word + 4] {
                word += 4;
                continue;
            }
            // (one write a run of changed entries)
            let from = word;
            while word < row.len() && row[word..word + 4] != self.shadow[at + word..at + word + 4] {
                word += 4;
            }
            self.buffer.write(
                (at + from) * self.tiles,
                &tiled_entries(&row[from..word], self.tiles),
            )?;
        }
        self.shadow[at..end].copy_from_slice(row);
        Ok(())
    }

    /// Where the tiled entries of the row at byte `at` of the table begin.
    fn row(&self, at: usize) -> u64 {
        self.buffer.va() + (at * self.tiles) as u64
    }
}

/// **A table row's entries in `tiles` tiles a block**: entry `b` becomes `tiles · b + k` for `k` below `tiles`, an
/// unmapped entry (`u32::MAX`) unmapped in each.
pub(crate) fn tiled_entries(row: &[u8], tiles: usize) -> Vec<u8> {
    let tiles = tiles.max(1);
    row.as_chunks::<4>()
        .0
        .iter()
        .flat_map(|word| {
            let entry = u32::from_le_bytes(*word);
            (0..tiles).flat_map(move |tile| {
                if entry == u32::MAX {
                    u32::MAX
                } else {
                    entry
                        .saturating_mul(tiles as u32)
                        .saturating_add(tile as u32)
                }
                .to_le_bytes()
            })
        })
        .collect()
}

impl RowVa {
    /// The eight bytes a batched step's record carries.
    pub(crate) const fn to_le_bytes(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }

    /// This row, in the argument slot a stage's kernel reads it from.
    pub(crate) const fn argument(self, slot: usize) -> (usize, u64) {
        (slot, self.0)
    }

    /// **The distance from another row, which is what a folded step's record carries.**
    ///
    /// The one subtraction this type allows, named rather than reached for: a batched step writes
    /// each row's arguments as deltas against row zero's, so the difference between two mapped rows
    /// is a real quantity here — and it is still impossible to build an address out of nothing,
    /// because both sides must be `RowVa`s that a mapping produced. The mixed engine needs exactly
    /// this and nothing else; without it, that engine went back to `u64` and a critic replaced its
    /// mapping with arithmetic while every test passed.
    pub(crate) const fn delta_from(self, base: Self) -> u64 {
        self.0.wrapping_sub(base.0)
    }

    /// **Builds a row address from a mapping and the table it lives in** — the engine's constructor.
    ///
    /// It takes the [`MappedRow`] itself and not its offset, and that is the whole of the
    /// guarantee: `MappedRow` has private fields and is built in two places inside `tenta-cache`,
    /// so an address of this type cannot exist unless a mapping produced it. The dense engine has
    /// worked this way since `send_row`.
    ///
    /// The previous shape was `at(table: u64, offset: usize)` — the defeated critic's arithmetic
    /// spelled as a constructor. Handing it the table's address and `row_reach * 0` passed all 213
    /// tests and pointed every folded dispatch of every layer at row zero, which under a pool is
    /// this card's founding corruption. A type whose constructor takes the same two numbers the
    /// arithmetic took is not a guarantee, only a longer spelling.
    pub(crate) fn mapped(table: u64, mapped: &MappedRow) -> Self {
        Self(table + mapped.at() as u64)
    }

    /// **A ring row of the drafter's sliding layers** (`tenta_pool_runtime::draft_contexts::WindowRow`): built only from
    /// the row a seat's ring answers, the way [`Self::mapped`] is built only from a mapping.
    pub(crate) fn window(table: u64, row: tenta_pool_runtime::draft_contexts::WindowRow) -> Self {
        Self(table + row.at() as u64)
    }

    /// **A ring row** (the streamed KV ring's table, `kv_ring`): built only from the [`StagedRow`] a
    /// ring table answers, the way [`Self::mapped`] is built only from a mapping.
    ///
    /// [`StagedRow`]: crate::kernels::kv_ring::StagedRow
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const fn staged(row: crate::kernels::kv_ring::StagedRow) -> Self {
        Self(row.va())
    }

    /// **A row of a flat cache, for a reader that is not an engine.**
    ///
    /// The conformance examples build their own identity row — entry `i` names block `i` — and
    /// compare a kernel against a CPU reference over it. They hold an address that no mapping
    /// produced, because they have no block table to map through, and without this they could not
    /// call the argument builders at all.
    ///
    /// **This was the hole in the guarantee, and naming it was not enough.** The previous version
    /// of this comment argued that `RowVa::flat` in an engine "would be a visible lie rather than a
    /// plausible line of arithmetic". A critic then handed this constructor the block table's own
    /// address inside `run_chunk` and all 213 tests passed: relying on an edit being embarrassing
    /// is not a guarantee, because nothing checks for embarrassment.
    ///
    /// So it is gone from the engine's build. Under `cfg(test)` the suite's argument-builder tests
    /// keep it, and under the `conformance` feature the examples do; the gate lints the engine library
    /// with `--features amd` and neither applies, so an engine that reaches for this **fails to
    /// compile** rather than failing a text assertion someone can loosen.
    #[cfg(any(test, feature = "conformance"))]
    #[must_use]
    pub const fn flat(va: u64) -> Self {
        Self(va)
    }
}

/// **Key and value of every layer, which is what a prefix occupies in a host buffer.**
///
/// A free function beside [`graft_block_range`] and [`cache_row_base`], and for the reason those
/// two are: the arithmetic needs no engine, so it can be checked by value, and the method on the
/// engine cannot. That distinction is not academic here — [`PrefixBytes`] was introduced to stop
/// `let needed = needed / 40;` at the call site, its three accessors were then given value tests,
/// and a critic wrote the same division **inside the constructor**:
///
/// ```text
/// .and_then(|layer| layer.checked_mul(self.key_cache.len() / 40))
/// ```
///
/// Every accessor test still passed, because they all read the one number the constructor made:
/// the guard and the allocation agree with each other and disagree with the copy, which takes its
/// length from `layer_prefix_bytes` instead — so `capture_prefix` writes past the end of a host
/// buffer a fortieth of the size. **A newtype whose constructor has no test moves the defect
/// rather than closing it**, which is the same lesson two rounds running, one level further in.
fn prefix_bytes_over(keys: usize, values: usize, layers: usize) -> io::Result<PrefixBytes> {
    keys.checked_add(values)
        .and_then(|layer| layer.checked_mul(layers))
        .map(PrefixBytes)
        .ok_or_else(|| io::Error::other("a prefix of this many layers does not fit in a size"))
}

/// **The bytes a prefix occupies in a host buffer, and it does no arithmetic.**
///
/// Every caller compares it with a length it already has, so there is nothing here that answers
/// with a number to divide. See [`NativePrefillEngine::prefix_bytes`] for the mutation that made
/// this a type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PrefixBytes(usize);

impl PrefixBytes {
    /// Whether a buffer of `available` bytes is long enough to carry this prefix.
    const fn fits(self, available: usize) -> bool {
        available >= self.0
    }

    /// Whether an offered slice is exactly this prefix's size.
    const fn is_exactly(self, offered: usize) -> bool {
        offered == self.0
    }

    /// The size, for the one caller that allocates a buffer of it rather than comparing.
    pub const fn to_allocate(self) -> u64 {
        self.0 as u64
    }
}

/// **Whether a copy in this direction claims the region it touches.**
///
/// A restore **writes** the positions it moves, so it claims them the way a dispatch does; a
/// capture reads what the region already holds, and reading a position the region was never given
/// has to stay a refusal. That asymmetry was missed once and found by a device example rather than
/// by a test — `restore_prefix_bytes` on a fresh region, refused with `position: 64, positions: 0`.
///
/// Its own function because the `matches!` it replaces had nowhere to be tested:
/// `a_restore_claims_what_it_writes_and_a_capture_claims_nothing` is it.
const fn claims(direction: PrefixDirection) -> bool {
    matches!(direction, PrefixDirection::In)
}

/// **The blocks a span grafted at `now_at` for `positions` positions lands on.**
///
/// Two lines, and they are their own function because a mutation replacing them with `0..blocks` —
/// every graft landing at its region's beginning, which is what the position offset this replaced
/// existed to prevent — compiled and passed every test in this crate. The arithmetic that decides
/// *which* blocks is as much shipped arithmetic as the arithmetic that addresses them, and
/// `a_graft_lands_on_the_blocks_under_the_positions_it_is_written_at` reads this.
///
/// Both numbers are whole blocks by the time this is called: `graft_span` refuses a `now_at` off
/// the block grid and `layer_prefix_bytes` refuses a span that is not a whole number of blocks.
fn graft_block_range(now_at: usize, positions: usize, block_positions: usize) -> Range<usize> {
    let first = now_at / block_positions;
    first..first + positions / block_positions
}

/// **Where a graft's copies and turns go: one entry a layer, a stream and a run.**
///
/// The same reason [`prefix_copy_plan`] exists. `graft_span` computed these addresses inline and a
/// mutation taking the run range from `0..blocks` instead of `first_block..first_block + blocks` —
/// every graft landing at its region's beginning, which is exactly what the offset it replaced
/// existed to prevent — compiled and left all one hundred and eighty-six tests green. So did one
/// making the rotary turn cover the whole span rather than its own run, which under a pool would
/// rotate the next physical block, and under a pool the next physical block is another region's.
///
/// The turn cannot be built here — it needs the engine's rotary table — so what this returns is
/// where each turn goes and how far it reaches, and the caller builds it. That is the part the
/// mutations changed.
///
/// `rotate` is the key stream: a value row carries no angle.
fn graft_copy_targets(
    layers: &[(u64, u64)],
    claimed: &ClaimedCopy,
    block_bytes: (usize, usize),
    block_positions: usize,
    staging_va: u64,
) -> io::Result<Vec<GraftTarget>> {
    let runs = refuse_a_run_that_is_not_whole_quads(claimed, block_bytes)?;
    let (block_key_bytes, block_value_bytes) = block_bytes;
    let mut targets = Vec::with_capacity(layers.len() * 2 * runs.len().max(1));
    let mut source = 0u64;
    for (key_va, value_va) in layers {
        for (va, block_bytes, rotate) in [
            (*key_va, block_key_bytes, true),
            (*value_va, block_value_bytes, false),
        ] {
            for (first, count) in runs {
                let bytes = count * block_bytes;
                targets.push(GraftTarget {
                    destination: va + u64::from(*first) * block_bytes as u64,
                    source: staging_va + source,
                    bytes,
                    positions: count * block_positions,
                    rotate,
                });
                source += bytes as u64;
            }
        }
    }
    Ok(targets)
}

/// One copy of a graft, and the turn that follows it when the stream carries an angle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GraftTarget {
    destination: u64,
    source: u64,
    bytes: usize,
    positions: usize,
    rotate: bool,
}

/// **The dispatch list a prefix copy is, built where a test can call it.**
///
/// Taken out of [`NativePrefillEngine::move_prefix`] because the arithmetic in it had no test that
/// could see it: a mutation dropping the run's first block from the device address — turning every
/// region's copy into region zero's — compiled and left all one hundred and eighty-four tests
/// green. The plan needs the layers' addresses and nothing else about the engine, so it is a
/// function of its arguments and `the_prefix_plan_addresses_each_run_where_the_row_puts_it` reads
/// the dispatches it returns.
///
/// The host buffer is filled in logical order: layer by layer, keys then values, and within a
/// stream the runs in the order the region holds them. That is the layout `prefix_bytes` and
/// `layer_prefix_bytes` describe and the one the identity path has always written, so a pooled
/// table changes which device bytes are read and not where they land on the host.
/// **A prefix or a span has to be movable in both of its streams, and it answers with their
/// widths.**
///
/// The copy moves quads of sixteen bytes per stream (`Program::CopyFlat` stops at the quad count
/// it is given, so a run's last workgroup may be a part of one), and the two streams are
/// different widths: a packed four-bit key row is five hundred and seventy-six bytes a position
/// where a row of halves is two thousand and forty-eight, so one number cannot describe both.
/// Every row of this tree is whole quads a block; the check holds a caller's own widths to that.
///
/// **It was whole workgroups until the FP8 cache** (ADR-0050 amendment of 2026-11-27), whose key
/// block of 16,896 bytes is two workgroups and thirty-two quads: the dispatch counted
/// `quads / 512` and so needed the rule. It counts `quads.div_ceil(512)` now, as every other copy
/// of this backend does.
///
/// **It hands the pair back for the same reason [`refuse_a_run_that_is_not_whole_quads`]
/// hands the runs back.** This was two inline loops, one in each copy, and the *pin* on them was
/// the loop header `for bytes in [key_bytes, value_bytes]`. A critic left that header alone and
/// changed the predicate underneath it to read `key_bytes` — one token, both suites green, and a
/// prefix whose value stream is not whole accepted and dispatched short.
/// A check whose result the caller then uses cannot be a check of something else.
fn whole_quad_widths(
    key_bytes: usize,
    value_bytes: usize,
    what: &str,
) -> io::Result<(usize, usize)> {
    for bytes in [key_bytes, value_bytes] {
        if !bytes.is_multiple_of(COPY_QUAD_BYTES) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{what} is not a whole number of the copy's quads of {COPY_QUAD_BYTES} bytes \
                     in one of its streams"
                ),
            ));
        }
    }
    Ok((key_bytes, value_bytes))
}

/// **A run has to be movable on its own, and every run has to be.**
///
/// The copy moves whole quads, so a run whose bytes are not a whole number of them would be
/// dispatched with a truncated quad count and copy less than it was asked to. Under the identity
/// table there is one run and the check is the whole prefix; under a pool a region can hold blocks
/// that are not consecutive, and each run is a copy of its own.
///
/// **It lives inside the builders, and it did not before.** It was a loop of its own beside them —
/// a second walk of the same runs — and a critic wrote `claimed.runs().iter().take(1)` in the
/// refusal while the builder still walked all of them: the second run of a fragmented region was
/// never checked and was dispatched short, with both suites green.
///
/// **It answers with the runs, and the builders walk what it answered.** Moving it inside them was
/// not enough: it took a slice and they walked another, so a critic sliced the *argument* —
/// `refuse(&runs[..1], …)` beside `for … in runs`, and `refuse(&runs[..0], …)`, which turns the
/// graft's refusal off outright. Both green. Two expressions of one length is the same defect the
/// whole card keeps meeting, and the answer is the same: hand back the value, do not check a copy
/// of it.
fn refuse_a_run_that_is_not_whole_quads(
    claimed: &ClaimedCopy,
    block_bytes: (usize, usize),
) -> io::Result<&[(u32, usize)]> {
    let runs = claimed.runs();
    let (block_key_bytes, block_value_bytes) = block_bytes;
    for (_, count) in runs {
        for bytes in [count * block_key_bytes, count * block_value_bytes] {
            if !bytes.is_multiple_of(COPY_QUAD_BYTES) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "this region holds a run of {count} blocks, which is not a whole number of \
                         the copy's quads of {COPY_QUAD_BYTES} bytes in one of its streams"
                    ),
                ));
            }
        }
    }
    Ok(runs)
}

/// **A prefix copy's dispatches, and how many bytes of the host buffer they address.**
///
/// The second number comes out of the same walk that builds the first, and `move_prefix` measures
/// the caller's buffer against it. It used to measure against `prefix_bytes`, a separate
/// computation: a critic divided the layer count in the argument at that call site, the guard
/// passed a buffer a fortieth of the size, and the copy — whose length comes from the runs and the
/// block widths, not from `prefix_bytes` — wrote past its end, with every suite green. A guard that
/// checks the copy's own extent cannot disagree with the copy.
struct PrefixPlan {
    dispatches: Vec<Dispatch>,
    host_bytes: usize,
}

/// The most dispatches one submission of a prefix copy carries, well under the runner's arena.
const PREFIX_COPY_SUBMISSION: usize = 1_024;

fn prefix_copy_plan(
    layers: &[(u64, u64)],
    claimed: &ClaimedCopy,
    block_bytes: (usize, usize),
    host_va: u64,
) -> io::Result<PrefixPlan> {
    let runs = refuse_a_run_that_is_not_whole_quads(claimed, block_bytes)?;
    let direction = claimed.direction();
    let (block_key_bytes, block_value_bytes) = block_bytes;
    let mut plan = Vec::with_capacity(layers.len() * 2 * runs.len().max(1));
    let mut at = 0u64;
    for (key_va, value_va) in layers {
        for (va, block_bytes) in [(*key_va, block_key_bytes), (*value_va, block_value_bytes)] {
            for (first, count) in runs {
                let bytes = count * block_bytes;
                let device = va + u64::from(*first) * block_bytes as u64;
                let quads = bytes / COPY_QUAD_BYTES;
                let host_at = host_va + at;
                let (destination, source) = match direction {
                    PrefixDirection::Out => (host_at, device),
                    PrefixDirection::In => (device, host_at),
                };
                plan.push(Dispatch {
                    program: Program::CopyFlat,
                    workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
                    // Every copy reads and writes a range no other copy touches, so none of them
                    // has to wait for the one before it. The fence at the end of the submission is
                    // what orders the whole set against the host's read.
                    barrier: false,
                    arguments: vec![(0, destination), (8, source), (16, quads as u64)],
                });
                at += bytes as u64;
            }
        }
    }
    Ok(PrefixPlan {
        dispatches: plan,
        host_bytes: usize::try_from(at).map_err(|_| {
            io::Error::other("a prefix addresses more host bytes than a size holds")
        })?,
    })
}

#[cfg(test)]
pub(crate) mod tests {

    /// **The card/host split as production composes it**, over this card's charge rule and a
    /// [`CardReading`]. It exists because a test reaches a split of a *given* pool, which
    /// `pool_blocks_of` does not offer: that function fits the pool first and splits what it
    /// fitted. Since slice S3 the split is `tenta_placement`'s and private there, and
    /// `split_a_given_pool_for_a_test` — behind the `fixture` feature no shipped build enables — is
    /// the same two private calls `pool_blocks_of` makes, in its order: the reading resolved and
    /// freshness-checked, then the split.
    fn blocks_on_the_card(
        pool_blocks: usize,
        on_the_card: Option<&CardReading<'_>>,
        baseline: BudgetBaseline,
        ask: KvPoolSize,
        layers: usize,
        per_block: &[u64],
        bytes_for: &impl Fn(usize) -> io::Result<(u64, u64)>,
    ) -> io::Result<CardBlocks> {
        tenta_placement::split_a_given_pool_for_a_test(
            pool_blocks,
            on_the_card,
            baseline,
            ask,
            layers,
            super::CHARGE,
            per_block,
            bytes_for,
        )
    }

    /// **A placer that allocates nothing and answers the decision it was handed**, for the tests
    /// that read what this backend's allocator would have been given — a machine without a card
    /// cannot make a `SplitArena`.
    ///
    /// It is bound to a ledger the way [`CardArenas`] is bound to its context's, and answers
    /// `reads` by the same comparison, so a test can hand it a reading of another ledger and see
    /// the placement refused. It lives in tests: `a_decision_is_placed_by_this_backends_own_allocator`
    /// requires the production half of this backend to implement the placer trait exactly once.
    pub(crate) struct Recorded<'l>(pub(crate) &'l crate::submit::ResidentLedger);

    impl<'l> tenta_placement::ArenaPlacer for Recorded<'l> {
        type Arena = (u64, u64);
        type Reading = CardReading<'l>;

        fn reads(&self, reading: &CardReading<'l>) -> bool {
            std::ptr::eq(reading.ledger, self.0)
        }

        fn place(self, decision: tenta_placement::PlacementDecision) -> io::Result<(u64, u64)> {
            decision
                .into_parts()
                .map(|(arena, on_the_card, _)| (arena, on_the_card))
                .ok_or_else(|| io::Error::other("a streamed run handed to a two-tier recorder"))
        }
    }

    /// **What this backend's allocator would be handed for one layer's half of the cache**: the
    /// device's part of `whole`, through the decision production calls —
    /// `tenta_placement::cache_arena` with `row`'s own bytes — and a [`Recorded`] placer in place of
    /// the allocation. The arithmetic moved there in slice S3 and is private; the rows and the
    /// table are this backend's. `schedule.rs`'s tests read it through here, so that one file of
    /// this backend names the neutral decisions (`one_place_in_this_backend_decides_a_pool_and_its_seam`).
    pub(crate) fn card_half_bytes(
        row: crate::kernels::catalogue::CacheRow,
        geometry: CacheGeometry,
        map: &BlockTable,
        blocks_on_the_card: CardBlocks,
        whole: u64,
    ) -> io::Result<u64> {
        let ledger = crate::submit::ResidentLedger::default();
        tenta_placement::cache_arena(
            Recorded(&ledger),
            map.pool_blocks(),
            (blocks_on_the_card, MovableBlocks::NONE),
            whole,
            |blocks| {
                Ok(row.bytes(
                    geometry
                        .block_run_elements(blocks)
                        .map_err(io::Error::other)?,
                ) as u64)
            },
        )
        .map(|(arena, on_the_card)| {
            assert_eq!(arena, whole, "the placer was handed another half's size");
            on_the_card
        })
    }

    /// **One place in this backend calls each placement decision, and no other file names one.**
    ///
    /// The decisions are `tenta_placement`'s since slices S1 and S3, and `pub` there: what used to
    /// be a file-private function no other file could call is a workspace crate's public entry. A
    /// critic named that as the cost of the extraction — `blocks_on_the_card` was reachable from
    /// one file and a second call to it could only be written there, where a census could see it.
    /// This is the census that replaces the file boundary: production in this backend calls the
    /// pool decision once and the cache-half decision once, both in `chunk.rs` behind a wrapper
    /// that adds this card's figures and nothing else, and the weight decision once, in the mixed
    /// engine (whose own census pins that call's arguments); no other file names the first two, and
    /// nothing in this backend names the split `PoolPlan::decide` became private for.
    ///
    /// **Mutation.** Name any of the three decisions, this crate's wrappers round them, the
    /// private split or its fixture anywhere in this backend beyond `PLACEMENT_CALLS` — as a call,
    /// a bound function item or a path — or move a mention between a file's production and its
    /// tests: this fails. What it cannot see is a road that names none of them — an alias
    /// (`use … as`) is one — and the table being edited along with the road. Source outside the
    /// walk (`include!`, `#[path]`, a non-`.rs` file) is refused outright.
    #[test]
    fn one_place_in_this_backend_decides_a_pool_and_its_seam() {
        // Every name a placement decision is reached by — the neutral functions and this crate's
        // wrappers round them alike, since `chunk::cache_arena` is as much a placement as the
        // function it wraps — counted as words, per file, production and tests apart
        // (`placement_counts`). A critic reached a second weight placement through each gap the
        // earlier needles left: a `name(` needle missed a function item bound to a local, a
        // split at a file's first `#[cfg(test)]` hid production written after a test-only item,
        // and a whole-file count let a test lend a mention to production.
        assert_eq!(
            placement_counts(
                &[
                    "pool_blocks_of",
                    "cache_arena",
                    "arena_now",
                    "split_a_given_pool_for_a_test",
                ],
                &["PoolPlan::decide"],
            ),
            PLACEMENT_CALLS,
            "this backend names a placement decision a different number of times, or in a \
             different file; a second decision is the defeat this census exists for, and the \
             split behind a plan is private for a reason"
        );
        // **The cache-half wrapper reads its table's count off the table**, and a run's bytes off
        // the row it was handed — the neutral crate takes both as values, so this is where "the
        // table, not a number" is kept. `map.pool_blocks() / 2`, or a count from anywhere else, is
        // a card handed block indices past the end of its own buffers.
        let chunk =
            crate::kernels::schedule::tests::code_without_comments(include_str!("chunk.rs"))
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
        assert!(
            chunk.contains(
                "tenta_placement::cache_arena( CardArenas(context), map.pool_blocks(), \
                 (blocks_on_the_card, MovableBlocks::NONE), whole, |blocks| { Ok(row.bytes( \
                 geometry .block_run_elements(blocks) .map_err(io::Error::other)?, ) as u64) }, )"
            ),
            "the cache half is decided against something other than its own table's count and \
             its own row's bytes"
        );
    }

    /// Every `.rs` file under `directory`, comments stripped and string literals blanked.
    fn sources_under(directory: std::path::PathBuf) -> Vec<(std::path::PathBuf, String)> {
        let mut found = Vec::new();
        let mut stack = vec![directory];
        while let Some(directory) = stack.pop() {
            for entry in std::fs::read_dir(&directory).expect("a source directory") {
                let path = entry.expect("a directory entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|kind| kind == "rs") {
                    let code = crate::kernels::schedule::tests::code_without_comments(
                        &std::fs::read_to_string(&path).expect("a source file"),
                    );
                    found.push((path, code));
                }
            }
        }
        found.sort();
        found
    }

    /// **How often each placement name is written in each file of this backend, production and
    /// tests counted apart**: `file name production tests`, for every file that writes it.
    ///
    /// `words` are counted as whole identifiers — so a function item bound to a local, a wrapper
    /// reached through any path and a tuple constructor wrapped in parentheses are all counted,
    /// which `name(` needles were not. `paths` are counted where no identifier character follows.
    /// A file's tests start at its first inline `#[cfg(test)]` module (a file named `tests.rs` is
    /// tests throughout), and the two halves are pinned apart, because a whole-file count is a
    /// budget a test can lend to production — slice S2's defeat, which slice S3's first whole-file
    /// version brought back and a critic spent on a second weight placement.
    fn placement_counts(words: &[&str], paths: &[&str]) -> Vec<String> {
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        // **Every line of this backend is in a file this walk reads.** A critic put a second
        // weight placement in a non-`.rs` file that `chunk.rs` pulled in with `include!`, and the
        // counts below never saw it (slice S3's review, round 3); `#[path]` does the same. So the
        // source tree holds `.rs` files only, and none of them includes or relocates another.
        let mut stack = vec![source.clone()];
        while let Some(directory) = stack.pop() {
            for entry in std::fs::read_dir(&directory).expect("a source directory") {
                let path = entry.expect("a directory entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    assert!(
                        path.extension().is_some_and(|kind| kind == "rs"),
                        "{path:?} is source this walk does not read"
                    );
                    let text = crate::kernels::schedule::tests::code_without_comments(
                        &std::fs::read_to_string(&path).expect("a source file"),
                    );
                    assert!(
                        !text.contains(concat!("include", "!("))
                            && !text.contains(concat!("#[", "path")),
                        "{path:?} pulls in source from a file this walk does not read"
                    );
                }
            }
        }
        let mut counted = Vec::new();
        for (path, code) in sources_under(source.clone()) {
            let file = path
                .strip_prefix(&source)
                .expect("under the source root")
                .to_string_lossy()
                .into_owned()
                .replace(std::path::MAIN_SEPARATOR, "/");
            let split = if file.ends_with("tests.rs") {
                Some(0)
            } else {
                code.match_indices("\n#[cfg(test)]\n")
                    .map(|(at, found)| at + found.len())
                    .find(|&after| {
                        let line = code[after..].lines().next().unwrap_or("");
                        let line = line.trim_start();
                        let line = line
                            .strip_prefix("pub(crate) ")
                            .or_else(|| line.strip_prefix("pub "))
                            .unwrap_or(line);
                        line.starts_with("mod ") && line.trim_end().ends_with('{')
                    })
            };
            let (production, tests) = code.split_at(split.unwrap_or(code.len()));
            let word_count = |text: &str, name: &str| {
                text.split(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .filter(|word| *word == name)
                    .count()
            };
            let path_count = |text: &str, name: &str| {
                text.match_indices(name)
                    .filter(|(at, _)| {
                        !text[at + name.len()..]
                            .starts_with(|c: char| c.is_alphanumeric() || c == '_')
                    })
                    .count()
            };
            for name in words {
                let (p, t) = (word_count(production, name), word_count(tests, name));
                if p + t > 0 {
                    counted.push(format!("{file} {name} {p} {t}"));
                }
            }
            for name in paths {
                let (p, t) = (path_count(production, name), path_count(tests, name));
                if p + t > 0 {
                    counted.push(format!("{file} {name} {p} {t}"));
                }
            }
        }
        counted.sort();
        counted
    }

    /// **The two reports this backend prints are minted by this backend alone.**
    ///
    /// `Placement::reported`, `Placement::wholly_resident` and `KvPool::reported` were `pub(crate)`
    /// here, so "only the engines make a report" was a compiler error for every other crate. Since
    /// TF-P02-068 slice S2 the reports are `tenta-placement`'s and the constructors are `pub`.
    /// **That compiler error cannot come back across a crate boundary**: a `pub` associated function
    /// is callable through *any* path that reaches its type. What keeps it out of the binary is
    /// that the binary reaches no such path, and this test holds the two ways one could appear:
    ///
    /// 1. **An edge.** No workspace member but this backend may have a non-development edge to
    ///    `tenta-placement`. Read off `cargo metadata`, not off the manifests' text: a critic gave
    ///    the binary a normal edge the text walk read as none, twice — a TOML escape in the key
    ///    (`"tenta-placement"`) and a `target.'cfg(… "dev-dependencies" …)'.dependencies`
    ///    table — and Cargo resolves both exactly. A development edge is allowed — `tools/tenta`'s
    ///    tests take one, for the fixture — because nothing a development edge reaches ships.
    /// 2. **A path through this backend.** Every mention of the two reports, of the crate that
    ///    declares them and of the arena trait, in every file of this backend, is counted and
    ///    pinned per file. A critic walked a list of forbidden spellings twice — `pub use {…}`, a
    ///    `pub type` over a `pub(crate) type`, an associated `type Plan = …` in a public trait's
    ///    impl — each compiling and handing the binary `Plan::wholly_resident(…)` with every suite
    ///    green. Any road has to *name* the type (or the crate) somewhere in this backend, so a
    ///    count cannot be walked round by spelling: a new mention anywhere is a diff to the table
    ///    below, where a reviewer has to look at it. rustc also refuses a `pub` re-export of the
    ///    crate-private import itself (`E0365`).
    ///
    /// What this does not see: a macro in *another* crate that expands to such a path (this
    /// backend exports none that could), and the table being edited along with the road — which is
    /// the reason the table exists.
    ///
    /// **Mutation.** Give any member a normal edge in any spelling, re-export the crate, make the
    /// re-export `pub`, or add any alias, re-export, associated type or other mention of either
    /// report in any file: this fails.
    #[test]
    fn the_reports_are_minted_by_this_backend_alone() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("the workspace root");
        let metadata = std::process::Command::new(
            std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned()),
        )
        .args([
            "metadata",
            "--format-version",
            "1",
            "--offline",
            "--no-deps",
            "--manifest-path",
        ])
        .arg(root.join("Cargo.toml"))
        .output()
        .expect("cargo metadata starts");
        assert!(
            metadata.status.success(),
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&metadata.stderr)
        );
        let metadata = String::from_utf8(metadata.stdout).expect("cargo metadata is UTF-8");
        // Each dependency record is a flat object carrying `"req":`; the package it belongs to is
        // the next `"manifest_path"`, which Cargo writes after a package's dependency list.
        let mut edges = Vec::new();
        let mut kinds = Vec::new();
        let mut from = 0;
        while let Some(found) = metadata[from..].find("{\"name\":\"tenta-placement\"") {
            let start = from + found;
            let end = start + metadata[start..].find('}').expect("the record ends");
            from = end;
            let record = &metadata[start..end];
            // A dependency record carries `"req":`; the crate's own package record starts with the
            // same name and carries `"version":` — and once the crate has dependencies of its own,
            // the text up to its first `}` holds one of *their* `"req":` too.
            if !record.contains("\"req\":") || record.contains("\"version\":") {
                continue;
            }
            let owner_at = end
                + metadata[end..]
                    .find("\"manifest_path\":\"")
                    .expect("the owning package")
                + "\"manifest_path\":\"".len();
            let owner =
                &metadata[owner_at..owner_at + metadata[owner_at..].find('"').expect("a path")];
            // `cargo metadata` writes a Windows path with its backslashes escaped.
            let owner = owner.replace("\\\\", "\\");
            let owner = std::path::Path::new(&owner)
                .strip_prefix(&root)
                .expect("a member under the root")
                .to_string_lossy()
                .into_owned()
                .replace(std::path::MAIN_SEPARATOR, "/");
            kinds.push(format!("{owner} {record}"));
            if !record.contains("\"kind\":\"dev\"") {
                edges.push(owner);
            }
        }
        assert!(
            kinds.len() >= 3,
            "cargo metadata named {} dependency records on `tenta-placement`; this backend's two and \
             the binary's development one are expected, so the scan is not reading it: {kinds:?}",
            kinds.len()
        );
        assert_eq!(
            edges,
            ["backends/amd/Cargo.toml"],
            "a workspace member other than this backend can name `tenta-placement` in a shipped \
             build, and with it `Placement::reported` and `KvPool::reported`: a report no engine \
             made. Every record: {kinds:?}"
        );

        // Every mention, per file and per half — production, then tests. Words, so
        // `PlacementLedgerRepr` and `KvPoolSize` are not mentions of the reports. **Per half**
        // because a critic freed a mention in a test (two qualified calls became one import) and
        // spent it on `pub use tenta_placement as reports;` in production, keeping the file's
        // total: a count per file is a budget a test can lend to production.
        // Since slice S3 also the decisions' own names: the baseline this backend re-exports
        // crate-privately, the two traits a forged reading or allocator would implement, and the
        // decision nothing outside a placer may hold.
        let tracked = [
            "Placement",
            "KvPool",
            "tenta_placement",
            "Seamed",
            "BudgetBaseline",
            "DeviceReading",
            "ArenaPlacer",
            "PlacementDecision",
        ];
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let count = |code: &str| {
            let words: Vec<&str> = code
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .collect();
            tracked.map(|name| words.iter().filter(|word| **word == name).count())
        };
        let mut mentions = Vec::new();
        for (path, code) in sources_under(source.clone()) {
            let file = path
                .strip_prefix(&source)
                .expect("under the source root")
                .to_string_lossy()
                .into_owned()
                .replace(std::path::MAIN_SEPARATOR, "/");
            // A file named `tests.rs` is tests throughout; any other file is production up to its
            // first top-level `#[cfg(test)]` and tests after it.
            let (production, tests) = if file.ends_with("tests.rs") {
                ("", code.as_str())
            } else {
                code.split_once("\n#[cfg(test)]\n")
                    .unwrap_or((code.as_str(), ""))
            };
            let (production, tests) = (count(production), count(tests));
            if production.iter().chain(&tests).any(|count| *count > 0) {
                mentions.push(format!("{file} {production:?} {tests:?}"));
            }
        }
        // **And the mentions that are re-exports keep their visibility.** A count does not see
        // `pub(crate)` become `pub` on a line that was already counted — which is the widest road
        // of all, the reports and the pool decision under this crate's own public path.
        let chunk = sources_under(source.join("kernels"))
            .into_iter()
            .find(|(path, _)| path.ends_with("chunk.rs"))
            .expect("this file")
            .1;
        let chunk = chunk.split_whitespace().collect::<Vec<_>>().join(" ");
        for crate_private in [
            "pub(crate) use tenta_placement::{KvPool, Placement};",
            "pub(crate) use tenta_placement::{BudgetBaseline, ChargeRule, PoolPlan, WeightsArena};",
        ] {
            assert!(
                chunk.contains(crate_private),
                "`{crate_private}` is no longer crate-private, so every crate that depends on this \
                 backend reaches the constructors it names"
            );
        }
        // **And the one public re-export carries asks, and nothing that decides.** A name added
        // inside its braces changes no count above — the line was already counted — and would put a
        // decision's type under this crate's public path, which the binary reaches.
        assert_eq!(
            chunk.matches("pub use tenta_placement::").count(),
            1,
            "this backend re-exports `tenta_placement` publicly on a second line"
        );
        assert!(
            chunk.contains(
                "pub use tenta_placement::{CardBlocks, KvPoolSize, MovableBlocks, WeightsOnCard};"
            ),
            "the public re-export of `tenta_placement` changed what it carries: the four asks and \
             the share's type are vocabulary, and anything else there is a decision's type under \
             this crate's public path"
        );
        // **And each engine calls its own constructor, once.** At `fa8a0f62` the mixed engine
        // could not switch to `wholly_resident` over a summed cache: `reported` was `pub(crate)`,
        // and with its one caller gone `dead_code` failed clippy. A `pub` function in another crate
        // has no such lint, and a critic made exactly that switch — all the weights and the whole
        // cache charged to the card — with every suite and every clippy configuration green.
        let production_of = |directory: &str, name: &str| {
            let code = sources_under(source.join(directory))
                .into_iter()
                .find(|(path, _)| path.ends_with(name))
                .expect("an engine's file")
                .1;
            let production = code
                .split_once("\n#[cfg(test)]\n")
                .map_or(code.as_str(), |(production, _)| production)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            (
                production.matches("::reported(").count(),
                production.matches("of_arenas").count(),
            )
        };
        // (the memory plan's S3: under the one byte budget the plan is read off the pool's mapped
        // bytes, `memory::MappedPool`, a second `Placement::reported(` beside the arenas' one)
        assert_eq!(
            production_of("kernels", "schedule.rs"),
            (3, 0),
            "the mixed engine splits its cache across the seam, so its plan is read off every \
             arena — one `Placement::reported(` over the arenas, one over the one budget's mapped \
             pool, and one `KvPool::reported(`, with the weights' device part it read off its own \
             arena at the cut"
        );
        // **The dense engine reads every figure off an arena since slice D2**: its weights off the
        // weight arena's seam and its cache off the cache arenas' seams, through `of_arenas`, which
        // calls `reported`. `cache_resident`, which said the whole cache was on the card, is gone.
        // **The Whisper engine reads its cache off its two seat allocations** (TF-P02-129): one
        // `Placement::reported(` over them and one `KvPool::reported(` of no blocks.
        assert_eq!(
            production_of("kernels", "whisper.rs"),
            (2, 0),
            "the Whisper engine's plan is read off its own cross region and self cache"
        );
        // **The vision tower reads its cache off its seats' image-row regions** (ADR-0065 S3): one
        // `Placement::reported(` over them and one `KvPool::reported(` of no blocks.
        assert_eq!(
            production_of("kernels", "vision_model.rs"),
            (2, 0),
            "the vision tower's plan is read off its own seats' regions"
        );
        // **The post-norm encoder holds no cache** (profile kind 15): one `Placement::reported(`
        // over no cache and one `KvPool::reported(` of no blocks.
        assert_eq!(
            production_of("kernels", "post_norm.rs"),
            (2, 0),
            "the post-norm encoder's plan holds its weights and no cache"
        );
        // (the memory plan's S3 for the dense engine, 2026-11-26: under the one byte budget its
        // plan is read off the pool's mapped bytes, `memory::MappedPool`, a second `of_arenas`
        // beside the arenas' one, both in `resident_weights::placement`)
        assert_eq!(
            production_of("kernels", "chunk.rs"),
            (1, 2),
            "the dense engine reads its weights and its cache off their arenas' seams through \
             `of_arenas` (or, under the one byte budget, its cache off its mapped pool), with its \
             pool through `KvPool::reported`; a different mix is a plan built some other way"
        );
        assert_eq!(
            mentions, MENTIONS,
            "the two reports, their crate or the arena trait are named somewhere new in this \
             backend (counts are {tracked:?}). A new mention is a new road to `Placement::reported` \
             or a report built where no engine built it; look at it, then move this table"
        );
    }

    /// **Where this backend names the reports, their crate, the arena trait and the decisions' own
    /// names, and how often**: `[Placement, KvPool, tenta_placement, Seamed, BudgetBaseline,
    /// DeviceReading, ArenaPlacer, PlacementDecision]` per file, production then tests, comments and
    /// strings excluded.
    ///
    /// * `kernels/chunk.rs` — production: the crate-private re-export of both reports, the dense
    ///   engine's `placement()` and `kv_pool()`, the weight arena's `placement` (its return type
    ///   and its `of_arenas` call — the arena never leaves `mod resident_weights`, so the plan is
    ///   built there, with the cache arenas handed in) and the pool's constructor call; the crate named by
    ///   the three re-exports, the two trait implementations, the placer's decision parameter and
    ///   the four delegations (pool, smallest cache for the two forms of a row pair — TF-P02-095
    ///   S14 added the named-row form — and cache half); the baseline in its re-export,
    ///   the pool wrapper's parameter, `budget_baseline`'s return type and body and the dense
    ///   engine's `reads_the_card`; each trait and the decision once, in the two implementations.
    ///   Tests: the crate in two calls of the search, the fit's delegation, the split's fixture, the
    ///   test placer's implementation, its decision parameter, the cache-half delegation and one
    ///   import; the baseline in every test that names one; the test placer's trait and decision.
    /// * `kernels/schedule.rs` — the mixed engine's `placement()` and `kv_pool()` and their three
    ///   constructor calls (the plan over the arenas, or under the one byte budget over its mapped
    ///   pool), and its baseline field and `reads_the_card`.
    /// * `kernels/whisper.rs` — the Whisper engine's `placement()` and `kv_pool()` and their two
    ///   constructor calls (TF-P02-129).
    /// * `kernels/post_norm.rs` — the post-norm encoder's `placement()` and `kv_pool()` and their two
    ///   constructor calls (profile kind 15).
    /// * `memory/mod.rs` — the `Seamed` implementations (`SplitArena`, `MemoryBuffer` for the
    ///   Whisper engine's whole allocations, `CacheArena`, and `MappedPool`, the one byte budget's
    ///   mapped pool).
    /// * `plugin/resident.rs` — `pool()` and the two ABI projections' parameters.
    /// * `plugin/tests.rs` — the ledger projection's test: its import and two test plans.
    /// * `submit/mod.rs` — the re-export of `DeviceMemory`.
    // ADR-0040 added four rows and changed one: `kernels/tiers.rs` is the weight placer
    // (`ArenaPlacer` and `PlacementDecision` in its implementation's header and `place`,
    // `tenta_placement` in its two imports and `Seamed` in its one implementation); `memory/spill.rs`
    // named the crate for `SPILL_PAGE` until TF-P02-077 Q9 step 2 moved the spill file to
    // `tenta-spill`; `plugin/error.rs` names it for `TierRefusal`; `plugin/resident.rs`
    // for `StreamingAsk`; and `kernels/tiers.rs`'s tests name the crate once, for `TierRefusal`.
    // ADR-0069 step 1: `plugin/refusal_golden_tests.rs` names the crate once, for the `TierRefusal`
    // its golden table pins `device_refusal` reading.
    // 2026-11-26: `kernels/chunk.rs` names `Placement` once more, the dense engine's plan over its
    // mapped pool under the one byte budget (`resident_weights::placement`'s second `of_arenas`).
    // 2026-12-02: `kernels/chunk.rs` names `BudgetBaseline` once more, the field of the one weight placement's ask
    // (`DenseWeightsAsk`, both dense programs' constructors); `kernels/chunk/gemma4_program.rs` names the crate twice,
    // Gemma 4's per-layer token table placed by its one rule (`place_gather_part` over a `GatherPart`); and
    // `kernels/gemma4_engine_device_tests.rs` once, for the `WeightsOnCard` asks its card test makes.
    const MENTIONS: [&str; 14] = [
        "kernels/chunk/gemma4_program.rs [0, 0, 2, 0, 0, 0, 0, 0] [0, 0, 0, 0, 0, 0, 0, 0]",
        "kernels/chunk.rs [5, 3, 10, 0, 7, 1, 1, 1] [0, 0, 8, 0, 18, 0, 1, 1]",
        "kernels/gemma4_engine_device_tests.rs [0, 0, 0, 0, 0, 0, 0, 0] [0, 0, 1, 0, 0, 0, 0, 0]",
        "kernels/post_norm.rs [2, 2, 0, 0, 0, 0, 0, 0] [0, 0, 0, 0, 0, 0, 0, 0]",
        "kernels/schedule.rs [3, 2, 0, 0, 2, 0, 0, 0] [0, 0, 0, 0, 0, 0, 0, 0]",
        "kernels/tiers.rs [0, 0, 2, 1, 0, 0, 2, 2] [0, 0, 1, 0, 0, 0, 0, 0]",
        "kernels/vision_model.rs [2, 2, 0, 0, 0, 0, 0, 0] [0, 0, 0, 0, 0, 0, 0, 0]",
        "kernels/whisper.rs [2, 2, 0, 0, 0, 0, 0, 0] [0, 0, 0, 0, 0, 0, 0, 0]",
        "memory/mod.rs [0, 0, 4, 4, 0, 0, 0, 0] [0, 0, 0, 0, 0, 0, 0, 0]",
        "plugin/error.rs [0, 0, 1, 0, 0, 0, 0, 0] [0, 0, 0, 0, 0, 0, 0, 0]",
        "plugin/refusal_golden_tests.rs [0, 0, 0, 0, 0, 0, 0, 0] [0, 0, 1, 0, 0, 0, 0, 0]",
        "plugin/resident.rs [1, 2, 1, 0, 0, 0, 0, 0] [0, 0, 0, 0, 0, 0, 0, 0]",
        "plugin/tests.rs [0, 0, 0, 0, 0, 0, 0, 0] [3, 0, 0, 0, 0, 0, 0, 0]",
        "submit/mod.rs [0, 0, 1, 0, 0, 0, 0, 0] [0, 0, 0, 0, 0, 0, 0, 0]",
    ];

    /// **Where this backend names a placement decision**: `file name production tests`.
    ///
    /// * `chunk.rs` — production: the dense engine's one weight placement (TF-P02-068 phase C
    ///   item 2); the pool wrapper's declaration, its delegation and the dense engine's one call;
    ///   the cache-half wrapper's declaration, its delegation and the dense engine's one call — its
    ///   cache halves are split by the mixed engine's decision since slice D2. Tests: the four
    ///   pool decisions the pool tests make, the cache-half helper `schedule.rs` reads through, the
    ///   split's fixture, and the five weight placements through a test placer.
    /// * `schedule.rs` — production only: the mixed engine's one call of each.
    const PLACEMENT_CALLS: [&str; 7] = [
        "kernels/chunk.rs arena_now 1 5",
        "kernels/chunk.rs cache_arena 3 1",
        "kernels/chunk.rs pool_blocks_of 3 5",
        "kernels/chunk.rs split_a_given_pool_for_a_test 0 1",
        "kernels/schedule.rs arena_now 1 0",
        "kernels/schedule.rs cache_arena 1 0",
        "kernels/schedule.rs pool_blocks_of 1 0",
    ];

    /// **Where this backend names its placer, its reading and the allocation behind them**:
    /// `file name production tests`.
    ///
    /// * `chunk.rs` — production: the one placer (its declaration, its implementation, the
    ///   cache-half wrapper's construction and the dense engine's weight placement), the decision it is handed and its one allocation; the
    ///   reading's one implementation. Tests: the test placer's trait and decision.
    /// * `schedule.rs` — the mixed engine's one placer, for its weight fit.
    /// * `memory/mod.rs`, `memory/retention.rs` — one test each of the arena itself, both
    ///   `#[ignore]`d because they open the card.
    // ADR-0040: the weight arenas of both engines are placed by `kernels/tiers.rs`'s
    // `CardWeightArenas`, which knows a reading as its own through `CardArenas` (its one mention
    // there) and splits a resident arena with `SplitArena::allocate` as the cache placer does; so
    // `CardArenas` is named once less in `chunk.rs` and no longer in `schedule.rs`.
    const PLACERS_AND_READINGS: [&str; 12] = [
        "kernels/chunk.rs ArenaPlacer 1 1",
        "kernels/chunk.rs CardArenas 3 0",
        "kernels/chunk.rs DeviceReading 1 0",
        "kernels/chunk.rs PlacementDecision 1 1",
        "kernels/chunk.rs SplitArena::allocate 1 0",
        "kernels/split_arena_device_tests.rs SplitArena::allocate 0 1",
        "kernels/tiers.rs ArenaPlacer 2 0",
        "kernels/tiers.rs CardArenas 1 0",
        "kernels/tiers.rs PlacementDecision 2 0",
        "kernels/tiers.rs SplitArena::allocate 2 0",
        "memory/mod.rs SplitArena::allocate 0 1",
        "memory/retention.rs SplitArena::allocate 0 1",
    ];

    /// **A plan is read off this backend's own arenas, and off nothing a caller can write.**
    ///
    /// `Placement::reported` took `&[&[SplitArena]]` while it lived here, and only an allocation
    /// makes a `SplitArena`. In `tenta-placement` it takes any [`tenta_placement::Seamed`], so a
    /// `struct Whole(u64)` answering the whole cache as the card's part — written in this crate and
    /// wrapped round the real arenas so `schedule.rs`'s call-site census still matched — charged the
    /// whole pool to the card with every suite green. That is the newtype mint of the arenas
    /// defeat, under a new name; a critic wrote it against the first draft of this slice.
    ///
    /// So the trait is named in exactly one place in this backend, the one implementation, and its
    /// two answers are pinned: the arena's own seam and the arena's own size. No other crate has an
    /// edge to `tenta-placement` (`the_reports_are_minted_by_this_backend_alone`), so no other crate
    /// can implement it.
    ///
    /// **Mutation.** Implement `Seamed` for anything else, import it under another name, or answer
    /// the arena's size as its card part: this fails.
    #[test]
    fn a_plan_is_read_off_this_backends_own_arenas() {
        let mut named = Vec::new();
        for (path, code) in
            sources_under(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"))
        {
            let count = code
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .filter(|word| *word == "Seamed")
                .count();
            if count > 0 {
                named.push((
                    path.file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    count,
                ));
            }
        }
        // ADR-0040: the implementations of the split arena, the tiered weight arena, (the one
        // byte budget's pool, 2026-11-14) the cache arena that is a split arena or extents, and the
        // one budget's mapped pool (`MappedPool`, the memory plan's S3), whose answers are pinned
        // below it.
        assert_eq!(
            named,
            [("tiers.rs".to_owned(), 1), ("mod.rs".to_owned(), 4)],
            "the arena trait a plan is read off is named somewhere other than its two \
             implementations, which is another thing a plan can be read off"
        );
        let tiers =
            crate::kernels::schedule::tests::code_without_comments(include_str!("tiers.rs"));
        let tiered: String = tiers
            .split_once("impl tenta_placement::Seamed for TieredWeights {")
            .expect("the tiered arena's implementation")
            .1
            .split_once("\n}")
            .expect("the implementation ends")
            .0
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            tiered,
            "fn size(&self) -> u64 { if self.stream.is_some() { self.arena_bytes } else { \
             self.split.size() } } fn card_bytes(&self) -> u64 { self.split.card_bytes() } fn \
             streamed_bytes(&self) -> u64 { TieredWeights::streamed_bytes(self) }",
            "the tiered arena answers a plan with something other than its own figures"
        );
        let memory = crate::kernels::schedule::tests::code_without_comments(include_str!(
            "../memory/mod.rs"
        ));
        let implementation = memory
            .split_once("impl tenta_placement::Seamed for SplitArena {")
            .expect("the one implementation is `SplitArena`'s")
            .1;
        let body: String = implementation
            .split_once("\n}")
            .expect("the implementation ends")
            .0
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            body,
            "fn size(&self) -> u64 { SplitArena::size(self) } fn card_bytes(&self) -> u64 { \
             SplitArena::card_bytes(self) } fn streamed_bytes(&self) -> u64 { 0 }",
            "the arena answers a plan with something other than its own size and its own seam"
        );
        // **A plain allocation answers its own size and its kind's side of the bus** (TF-P02-129,
        // the Whisper engine's seats).
        let plain: String = memory
            .split_once("impl tenta_placement::Seamed for MemoryBuffer {")
            .expect("the plain allocation's implementation")
            .1
            .split_once("\n}")
            .expect("the implementation ends")
            .0
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            plain,
            "fn size(&self) -> u64 { self.placed.size as u64 } fn card_bytes(&self) -> u64 { if \
             self.placed.kind.on_the_card() { self.placed.size as u64 } else { 0 } } fn \
             streamed_bytes(&self) -> u64 { 0 }",
            "a plain allocation answers a plan with something other than its own size and kind"
        );
    }

    /// **A placement decision reaches memory through this backend's own allocator, and is divided
    /// against this backend's own reading.**
    ///
    /// `WeightsArena::arena_now` and `cache_arena` lived here and called `SplitArena::allocate`
    /// themselves, one call deciding and allocating, because a number between the two was bent
    /// twice (`weights_on_card.max(arena_bytes)`, and a second call answering `Whole` for any
    /// figure). Since slice S3 they are `tenta_placement`'s, and the fusion holds only if the two
    /// things they are handed are this backend's and nothing else: the `ArenaPlacer` the decision is
    /// consumed by, and the `DeviceReading` it divides. Either trait implemented a second time — a
    /// placer that allocates the whole arena on the card whatever it is handed, a reading that
    /// answers a number without comparing the ledger — is the defeat back, with every call site's
    /// census still matching, which is what `Seamed` taught in slice S2.
    ///
    /// So each trait is named in exactly one place in this backend's production code, its one
    /// implementation, and both bodies are pinned: the placer allocates the two figures the
    /// decision is consumed for, on its own context, and knows a reading as its own by that
    /// context's ledger; the reading answers its own freshness-checked figure. And
    /// `SplitArena::allocate` — `pub(crate)`, taking two bare numbers — has exactly one production
    /// caller, the placer, where it had two before: every arena this backend splits is placed
    /// through a decision.
    ///
    /// **Mutation.** Implement either trait for anything else in production, answer `reads` with
    /// `true`, allocate the whole arena on the card, read the reading's report instead of its
    /// checked figure, or call `SplitArena::allocate` anywhere else in production: this fails.
    #[test]
    fn a_decision_is_placed_by_this_backends_own_allocator() {
        // Per file, production and tests apart, as words and paths (`placement_counts`): every
        // placement takes a placer and a placer is consumed by it, so a second placement is a
        // second `CardArenas` somewhere, however it is spelled — `(CardArenas)(context)` walked
        // past a `CardArenas(` needle — and an arena split without a decision is a second
        // `SplitArena::allocate`, called or bound.
        assert_eq!(
            placement_counts(
                &[
                    "ArenaPlacer",
                    "DeviceReading",
                    "PlacementDecision",
                    "CardArenas"
                ],
                // The qualified spelling too, which the first needle does not match and rustfmt
                // keeps (slice S3's review, round 3). An alias of the type is not seen.
                &["SplitArena::allocate", "SplitArena>::allocate"],
            ),
            PLACERS_AND_READINGS,
            "the placer a decision is consumed by, or the reading it divides, is implemented or \
             named somewhere new — or an arena is split, or a placer made, somewhere new"
        );
        let chunk =
            crate::kernels::schedule::tests::code_without_comments(include_str!("chunk.rs"));
        let body_of = |head: &str| -> String {
            chunk
                .split_once(head)
                .unwrap_or_else(|| panic!("`{head}` is not this backend's implementation"))
                .1
                .split_once("\n}")
                .expect("the implementation ends")
                .0
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        };
        assert_eq!(
            body_of("impl<'a> tenta_placement::ArenaPlacer for CardArenas<'a> {"),
            "type Arena = crate::memory::SplitArena; type Reading = CardReading<'a>; fn \
             reads(&self, reading: &CardReading<'a>) -> bool { std::ptr::eq(reading.ledger, \
             self.0.resident()) } fn place( self, decision: tenta_placement::PlacementDecision, ) \
             -> io::Result<crate::memory::SplitArena> { let (bytes, on_the_card, movable) = \
             decision.into_parts().ok_or_else(|| { io::Error::other( ) })?; if movable != 0 { \
             return Err(io::Error::other( , )); } crate::memory::SplitArena::allocate(self.0, bytes, \
             on_the_card) }",
            "the placer allocates something other than the decision it is handed, on something \
             other than its own context, or takes a reading of another context as its own"
        );
        // And the placer derives nothing — a `Clone` or `Copy` is a placer used twice — and holds
        // nothing but its context.
        let declaration =
            "pub(crate) struct CardArenas<'a>(pub(crate) &'a crate::submit::NativeContext);";
        let (before, _) = chunk
            .split_once(declaration)
            .expect("the placer holds its context and nothing else");
        assert!(
            !before
                .lines()
                .rev()
                .find(|line| !line.trim().is_empty())
                .unwrap_or("")
                .trim_start()
                .starts_with('#')
                && chunk.matches("struct CardArenas").count() == 1,
            "the placer gained a derive or a field: a copied placer places twice, and a placer \
             with a figure of its own can disagree with the decision it is handed"
        );
        // **And the weight placer (ADR-0040) places the decision it is handed**: the split arena
        // for a decision with no streamed run — the two figures, on its own context, as the cache
        // placer does — and the three tiers only for a run and the setup its load carried.
        let tiers =
            crate::kernels::schedule::tests::code_without_comments(include_str!("tiers.rs"));
        let weight_placer: String = tiers
            .split_once("impl<'a> ArenaPlacer for CardWeightArenas<'a> {")
            .expect("the weight placer's implementation")
            .1
            .split_once("\n}")
            .expect("the implementation ends")
            .0
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            weight_placer,
            "type Arena = TieredWeights; type Reading = super::chunk::CardReading<'a>; fn \
             reads(&self, reading: &super::chunk::CardReading<'a>) -> bool { \
             super::chunk::CardArenas(self.context).reads(reading) } fn place(self, decision: \
             PlacementDecision) -> io::Result<TieredWeights> { let (bytes, on_the_card, run) = \
             decision.into_tiers(); if let Some(window) = self.window { if run.is_some() || \
             self.streaming.is_some() { return Err(refused( , )); } if bytes != window.bytes() { \
             return Err(refused(format!( , window.bytes() ))); } let mut arena = \
             TieredWeights::resident( SplitArena::allocate(self.context, bytes, on_the_card)?, \
             window.arena, ); arena.window = Some(window); return Ok(arena); } match (run, \
             self.streaming) { (None, _) => \
             Ok(TieredWeights::resident( SplitArena::allocate(self.context, bytes, on_the_card)?, \
             bytes, )), (Some(run), Some(setup)) => { TieredWeights::streaming(self.context, \
             bytes, on_the_card, run, setup) } (Some(_), None) => Err(refused( , )), } }",
            "the weight placer places something other than the decision it is handed"
        );
        assert_eq!(
            body_of("impl tenta_placement::DeviceReading for CardReading<'_> {"),
            "fn available(&self) -> io::Result<u64> { CardReading::available(self) }",
            "the reading a decision divides answers something other than its own \
             freshness-checked figure"
        );
    }

    /// **The bound the cache declares is the arithmetic this backend's kernels actually do.**
    ///
    /// `BlockTable::MOST_ADDRESSABLE_BLOCKS` is `2^32 / 32768`, and 32768 is a block of half keys:
    /// sixteen positions of a row of a thousand and twenty-four elements, two bytes each. That
    /// product lives in this file and the bound lives in `tenta-cache`, which can see neither
    /// constant — so raising `KV_ELEMENTS` would leave the bound wrong by the same factor,
    /// silently, with the wrap landing only on a machine large enough to reach it. A critic named
    /// this as the "a constant and a caller's literal disagree" class this tree has repaired twice.
    ///
    /// **Mutation.** Change either constant, or the bound, without the other: this fails.
    #[test]
    fn the_addressable_bound_matches_this_backends_block() {
        let block_bytes =
            crate::kernels::chunk::KV_BLOCK_POSITIONS * crate::kernels::chunk::KV_ELEMENTS * 2;
        assert_eq!(
            block_bytes, 32_768,
            "a block of half keys is what the kernels shift an entry by"
        );
        assert_eq!(
            tenta_cache::BlockTable::MOST_ADDRESSABLE_BLOCKS * block_bytes,
            1usize << 32,
            "the table admits an entry whose byte offset does not fit the 32-bit scalar the \
             kernels compute it in"
        );
    }
    /// **The prefix plan puts every run where the row says it is, and the host bytes in logical
    /// order.**
    ///
    /// The test the arithmetic did not have. `move_prefix` computed its device address inline, and
    /// a mutation dropping the run's first block — turning every region's copy into region zero's,
    /// which is the whole defect a pooled table introduces — compiled and left every test in this
    /// crate green. The plan is a function of its arguments now, so the dispatches can be read.
    ///
    /// Three properties, and they are the three that can go wrong:
    ///
    /// 1. **One run, one dispatch a layer a stream**, and the address is the layer's base plus the
    ///    run's first block. Under the identity table that is exactly the copy the linear base
    ///    produced — `the_prefix_copy_through_the_row_is_the_copy_through_the_linear_base` is the
    ///    other half of that equality.
    /// 2. **Several runs are several dispatches**, each at its own block, and the host offsets stay
    ///    contiguous in logical order — so a prefix written by one map is read back by another.
    /// 3. **The direction swaps source and destination and nothing else.**
    #[test]
    fn the_prefix_plan_addresses_each_run_where_the_row_puts_it() {
        const KEY: u64 = 0x1000_0000;
        const VALUE: u64 = 0x2000_0000;
        const HOST: u64 = 0x3000_0000;
        let block = (
            COPY_QUADS_PER_WORKGROUP * COPY_QUAD_BYTES,
            COPY_QUADS_PER_WORKGROUP * COPY_QUAD_BYTES * 2,
        );
        let layers = [(KEY, VALUE), (KEY + 0x1_0000, VALUE + 0x1_0000)];

        // One run at block seven: two layers, two streams, four dispatches.
        let plan = prefix_copy_plan(
            &layers,
            &claimed(&[(7, 3)], PrefixDirection::Out),
            block,
            HOST,
        )
        .expect("a plan of whole workgroups")
        .dispatches;
        assert_eq!(plan.len(), 4, "one run is one dispatch a layer a stream");
        let at = |dispatch: &Dispatch, slot: usize| {
            dispatch
                .arguments
                .iter()
                .find(|(offset, _)| *offset == slot)
                .expect("the argument this program takes")
                .1
        };
        // layer 0, keys: source is the key base plus seven blocks; host offset zero.
        assert_eq!(at(&plan[0], 8), KEY + 7 * block.0 as u64);
        assert_eq!(at(&plan[0], 0), HOST);
        assert_eq!(at(&plan[0], 16), (3 * block.0 / COPY_QUAD_BYTES) as u64);
        // layer 0, values: its own base and its own block size, host offset after the keys.
        assert_eq!(at(&plan[1], 8), VALUE + 7 * block.1 as u64);
        assert_eq!(at(&plan[1], 0), HOST + (3 * block.0) as u64);
        // layer 1 follows layer 0 on the host and starts again at block seven on the card.
        assert_eq!(at(&plan[2], 8), KEY + 0x1_0000 + 7 * block.0 as u64);
        assert_eq!(at(&plan[2], 0), HOST + (3 * block.0 + 3 * block.1) as u64);

        // Three one-block runs — what an interleaved pool gives — are three dispatches a stream,
        // each at its own physical block, with the host bytes still contiguous and in order.
        let scattered = prefix_copy_plan(
            &layers[..1],
            &claimed(&[(0, 1), (2, 1), (4, 1)], PrefixDirection::Out),
            block,
            HOST,
        )
        .expect("a plan of whole workgroups")
        .dispatches;
        assert_eq!(scattered.len(), 6, "three runs, two streams, one layer");
        assert_eq!(at(&scattered[0], 8), KEY);
        assert_eq!(at(&scattered[1], 8), KEY + 2 * block.0 as u64);
        assert_eq!(at(&scattered[2], 8), KEY + 4 * block.0 as u64);
        for (index, dispatch) in scattered.iter().take(3).enumerate() {
            assert_eq!(
                at(dispatch, 0),
                HOST + (index * block.0) as u64,
                "the host side of a scattered prefix is not contiguous, so a prefix written under \
                 one map could not be read back under another"
            );
        }
        // The bytes of the whole plan are the bytes of the prefix, whatever the map did.
        let one = prefix_copy_plan(
            &layers[..1],
            &claimed(&[(0, 3)], PrefixDirection::Out),
            block,
            HOST,
        )
        .expect("a plan of whole workgroups")
        .dispatches;
        let total = |plan: &[Dispatch]| {
            plan.iter()
                .map(|dispatch| at(dispatch, 16) * COPY_QUAD_BYTES as u64)
                .sum::<u64>()
        };
        assert_eq!(
            total(&scattered),
            total(&one),
            "three blocks in three runs is not the same number of bytes as three in one"
        );

        // Direction swaps the two addresses and changes nothing else.
        let inward = prefix_copy_plan(
            &layers[..1],
            &claimed(&[(7, 3)], PrefixDirection::In),
            block,
            HOST,
        )
        .expect("a plan of whole workgroups")
        .dispatches;
        assert_eq!(at(&inward[0], 0), KEY + 7 * block.0 as u64);
        assert_eq!(at(&inward[0], 8), HOST);
        assert_eq!(at(&inward[0], 16), at(&plan[0], 16));
    }

    /// A claim's answer, built here so the plan builders can be read by value without an engine.
    ///
    /// The production road to one is [`NativePrefillEngine::claim_runs`], which is the *only* place
    /// the two fields are ever put together — that is the point of the type. This is the test's
    /// road, and it exists so a plan can be checked against runs somebody chose rather than runs a
    /// card happened to hand out.
    fn claimed(runs: &[(u32, usize)], direction: PrefixDirection) -> ClaimedCopy {
        ClaimedCopy::from_claim(runs.to_vec(), direction)
    }

    /// **A copy plan's host extent is the bytes its dispatches move, walked once.**
    ///
    /// `move_prefix` measures the caller's buffer against this number, so a wrong one is a copy
    /// writing past a host allocation. It has to equal the sum of what the dispatches move, and for
    /// a plan over whole layers it has to equal key and value of every layer of every run.
    ///
    /// **Mutation.** Divide `at`, return the offset of the last dispatch instead of the end, or
    /// count one stream: this fails.
    /// **A stream in a seat carries that seat's region and its own position, and reads back as the
    /// seat it was made in.**
    ///
    /// **Mutation.** Multiply the region by zero, swap the two fields, or drop the refusal for a seat
    /// the record's field cannot hold: this fails.
    #[test]
    fn a_stream_in_a_seat_carries_that_seats_region_and_its_own_position() {
        for index in [0usize, 1, 3, 63] {
            let position = 7 + u32::try_from(index).expect("a small index");
            let stream =
                BatchStream::in_seat(Seat::admitted(index), position).expect("a seat that fits");
            assert_eq!(
                stream,
                BatchStream {
                    position,
                    region: u32::try_from(index).expect("a small index"),
                }
            );
            assert_eq!(Seat::of_stream(&stream).index(), index);
        }
        BatchStream::in_seat(Seat::admitted(usize::MAX), 0)
            .expect_err("a region the record's field cannot hold was accepted");
    }

    /// **A pool's buffers are cut for its blocks, and the whole pool costs what every cache cost.**
    ///
    /// **Mutation.** Size the buffer from the regions instead of the pool, drop the slack, round a
    /// budget down, or accept a pool of zero or one larger than the regions can map: this fails.
    #[test]
    fn a_pools_buffers_are_cut_for_its_blocks_and_a_whole_pool_costs_what_the_cache_did() {
        let geometry =
            CacheGeometry::new(1024, 4, KV_ELEMENTS, KV_BLOCK_POSITIONS).expect("a geometry");
        let whole = 4 * 1024 / KV_BLOCK_POSITIONS;
        assert_eq!(
            kv_cache_bytes(geometry, whole, CACHE_SLACK_ROWS).expect("a whole pool"),
            (geometry.elements_with_slack(8).expect("a cache") * 2) as u64,
            "a whole pool is not what the cache cost before pools had a size"
        );
        assert_eq!(
            kv_cache_bytes(geometry, 48, CACHE_SLACK_ROWS).expect("a pool"),
            ((48 * KV_BLOCK_POSITIONS + 8) * KV_ELEMENTS * 2) as u64
        );
        // **A declared pool, through the decision that reads it** — `tenta_placement`'s
        // `pool_blocks_for` is private, and what this backend adds is its block size.
        let pool_blocks_for = |positions: usize, whole_blocks: usize| {
            pool_blocks_of(
                KvPoolSize::Positions(positions),
                whole_blocks,
                BudgetBaseline::for_a_test(None),
                None,
                1,
                0,
                &[],
                BlockOffset::Bits32,
                |_| Ok((0, 0)),
            )
            .map(|plan| plan.blocks())
        };
        assert_eq!(pool_blocks_for(768, whole).expect("a budget"), 48);
        assert_eq!(
            pool_blocks_for(769, whole).expect("a budget"),
            49,
            "a budget part-way into a block holds that block"
        );
        assert_eq!(
            pool_blocks_for(whole * KV_BLOCK_POSITIONS, whole).expect("every block"),
            whole,
            "a pool of exactly every block the regions can map was refused"
        );
        pool_blocks_for(0, whole).expect_err("a pool of nothing");
        pool_blocks_for(whole * KV_BLOCK_POSITIONS + 1, whole)
            .expect_err("a pool larger than the regions can map");
    }

    /// **A pool fitted to the card is cut for the sizes the allocation cuts, in both row shapes.**
    ///
    /// **The search itself moved.** `blocks_that_fit` — the largest count whose buffers fit a
    /// budget, over a layer count, bounded by the whole product — is `tenta_placement`'s now, with
    /// its cases in `a_pool_fitted_to_a_budget_is_the_largest_that_fits` there. What is this
    /// backend's, and stays here, is the half that has to be true of *these* sizes: the fit's road
    /// and the allocation's road answer the same bytes for the same pool, for every combination of
    /// narrow and wide rows, with this engine's slack charged on both.
    ///
    /// **Mutation.** Size the fit from a formula other than the allocation's, drop the slack from
    /// either road, or narrow one half of a pair without the other: this fails.
    #[test]
    fn a_pool_fitted_to_the_card_is_the_largest_that_fits() {
        let geometry =
            CacheGeometry::new(1024, 4, KV_ELEMENTS, KV_BLOCK_POSITIONS).expect("a geometry");
        let whole = 4 * 1024 / KV_BLOCK_POSITIONS;
        let per_layer = |blocks: usize| {
            layer_kv_bytes(
                geometry,
                blocks,
                crate::kernels::catalogue::CacheStreams::HALF,
                CACHE_SLACK_ROWS,
            )
            .map(|(k, v)| k + v)
        };
        // The one figure the search still answers for this engine's own sizes: a budget that holds
        // exactly a hundred blocks over forty layers holds a hundred, and one byte less holds one
        // block fewer. The rest of the search's cases are the crate's.
        let bytes_of = |blocks: usize| 40 * per_layer(blocks).expect("a size");
        assert_eq!(
            tenta_placement::blocks_that_fit(bytes_of(100), 40, whole, per_layer).expect("a fit"),
            100
        );
        assert_eq!(
            tenta_placement::blocks_that_fit(bytes_of(100) - 1, 40, whole, per_layer)
                .expect("a fit"),
            99
        );
        // **The fit's road and the allocation's answer the same number.**
        //
        // `layer_kv_bytes` takes a candidate block count, because the fit searches over them;
        // `layer_kv_bytes_of` takes the table, because the allocation must not be handed a number
        // beside one. They share `narrow_halves` and nothing else, so "the two cannot drift" was a
        // claim about the row width only — and `layer_kv_bytes_of` had no test at all, so dropping
        // its `slack_rows` passed every suite and took this engine's eight rows of headroom with
        // it. Both are asked here, for both row shapes, over a pool that is not the whole product.
        let pairs = [
            (false, false, false),
            (true, true, false),
            (true, false, false),
            (false, true, false),
            (false, true, true),
        ];
        for (int4, fp8, fp8_keys) in pairs {
            let streams = crate::kernels::catalogue::CacheStreams {
                int4_keys: int4,
                fp8_values: fp8,
                fp8_keys,
                fixed_key_scale: false,
            };
            let pool = whole / 3;
            let table = BlockTable::pooled(geometry, pool).expect("a pool under the product");
            for slack in [0, CACHE_SLACK_ROWS] {
                assert_eq!(
                    layer_kv_bytes_of(&table, streams, slack).expect("the allocation's road"),
                    layer_kv_bytes(geometry, pool, streams, slack).expect("the fit's road"),
                    "int4={int4} fp8={fp8} fp8_keys={fp8_keys} slack={slack}: the fit and the allocation disagree \
                     about one layer's halves"
                );
            }
            // And the slack is not silently dropped on the allocation's road.
            assert_ne!(
                layer_kv_bytes_of(&table, streams, CACHE_SLACK_ROWS).expect("with headroom"),
                layer_kv_bytes_of(&table, streams, 0).expect("without"),
                "int4={int4} fp8={fp8}: the headroom this engine allocates with vanished"
            );
        }
        // The fit and the cut read one formula: the half-precision halves are the old buffer.
        let narrow_pair = |fp8_values: bool| crate::kernels::catalogue::CacheStreams {
            int4_keys: true,
            fp8_values,
            fp8_keys: false,
            fixed_key_scale: false,
        };
        let (keys, values) = layer_kv_bytes(
            geometry,
            whole,
            crate::kernels::catalogue::CacheStreams::HALF,
            CACHE_SLACK_ROWS,
        )
        .expect("a size");
        assert_eq!(
            keys,
            kv_cache_bytes(geometry, whole, CACHE_SLACK_ROWS).expect("a size")
        );
        assert_eq!(values, keys);
        let (narrow_keys, narrow_values) =
            layer_kv_bytes(geometry, whole, narrow_pair(true), CACHE_SLACK_ROWS).expect("a size");
        assert!(narrow_keys < keys && narrow_values < values);
        // Each narrow buffer is its own row over every position the wide one holds, slack included.
        let held = (whole * KV_BLOCK_POSITIONS + 8) as u64;
        assert_eq!(narrow_keys, held * INT4_KEY_ROW_BYTES as u64);
        assert_eq!(narrow_values, held * FP8_VALUE_ROW_BYTES as u64);
        let (narrow_only_keys, wide_values) =
            layer_kv_bytes(geometry, whole, narrow_pair(false), CACHE_SLACK_ROWS).expect("a size");
        assert_eq!(
            (narrow_only_keys, wide_values),
            (narrow_keys, values),
            "a narrow key stream narrowed the values too, or the other way round"
        );
        // **The FP8 cache's two pools are each stream's own blocks** (ADR-0050 amendment of
        // 2026-11-27): sixteen positions of codes and their scales a key block, the codes alone a
        // value block, and the slack rows past the last block at each row's bytes.
        let (fp8_keys, fp8_values) = layer_kv_bytes(
            geometry,
            whole,
            crate::kernels::catalogue::CacheStreams::FP8,
            CACHE_SLACK_ROWS,
        )
        .expect("a size");
        assert_eq!(fp8_keys, whole as u64 * 16_896 + 8 * 1_056);
        assert_eq!(fp8_values, whole as u64 * 16_384 + 8 * 1_024);
    }

    /// **A pool fitted to the card keeps the headroom by the driver's count, and a card with no room
    /// for one block is a refusal with the numbers, not a pool of nothing.**
    ///
    /// **Mutation.** Fit raw sizes instead of what the driver charges, fit without the headroom,
    /// subtract the headroom from a card that has less than it, or return a pool of zero blocks:
    /// this fails.
    #[test]
    fn a_fitted_pool_keeps_its_headroom_by_the_drivers_count() {
        let geometry =
            CacheGeometry::new(1024, 4, KV_ELEMENTS, KV_BLOCK_POSITIONS).expect("a geometry");
        let whole = 4 * 1024 / KV_BLOCK_POSITIONS;
        let pair = |blocks: usize| {
            layer_kv_bytes(
                geometry,
                blocks,
                crate::kernels::catalogue::CacheStreams::HALF,
                CACHE_SLACK_ROWS,
            )
        };
        let raw = |blocks: usize| {
            let (keys, values) = pair(blocks).expect("a size");
            40 * (keys + values)
        };
        let charged_of = |blocks: usize| {
            let (keys, values) = pair(blocks).expect("a size");
            40 * (CHARGE.charged(keys) + CHARGE.charged(values))
        };
        // A second road to the same number: every size walked, largest first.
        let reference = |budget: u64| {
            (0..=whole)
                .rev()
                .find(|blocks| charged_of(*blocks) <= budget)
                .unwrap_or(0)
        };
        // The search and the refusal are `tenta_placement::fit_pool`'s; what this test holds is
        // this card's charge rule and this engine's own row sizes going into it.
        let fit_pool = |available, layers, whole_blocks, pair| {
            tenta_placement::fit_pool(available, layers, whole_blocks, CHARGE, pair)
        };
        let fitted = fit_pool(DRIVER_HEADROOM_BYTES + raw(100), 40, whole, pair).expect("a fit");
        assert_eq!(fitted, reference(raw(100)));
        assert!(
            fitted < 100,
            "{fitted} blocks in a budget that holds 100 only before the driver rounds each buffer"
        );
        assert_eq!(CHARGE.charged(1), DEVICE_ALLOCATION_GRANULE_BYTES);
        assert_eq!(
            CHARGE.charged(DEVICE_ALLOCATION_GRANULE_BYTES),
            DEVICE_ALLOCATION_GRANULE_BYTES
        );
        let refused = fit_pool(DRIVER_HEADROOM_BYTES + charged_of(1) - 1, 40, whole, pair)
            .expect_err("a card with room for no block was given a pool of nothing");
        assert_eq!(refused.kind(), io::ErrorKind::OutOfMemory);
        assert!(refused.to_string().contains("512 MiB"), "{refused}");
        let starved = fit_pool(DRIVER_HEADROOM_BYTES / 2, 40, whole, pair)
            .expect_err("a card with less than the headroom was fitted");
        assert_eq!(starved.kind(), io::ErrorKind::OutOfMemory);
    }

    /// **A cache for every stream is cut whole.** `with_cache` builds a device engine, which a unit
    /// test cannot, so the one argument that decides its pool is read off the source.
    ///
    /// **Mutation.** Fit a one-shot command's cache to the card: this fails.
    #[test]
    fn a_cache_for_every_stream_is_cut_whole() {
        let source = include_str!("chunk.rs");
        let (_, after) = source
            .split_once("    pub fn with_cache(")
            .expect("the whole-cache constructor");
        let (body, _) = after
            .split_once("    pub fn with_pooled_cache(")
            .expect("the pooled constructor follows it");
        assert!(
            body.contains("pool: KvPoolSize::Whole,"),
            "`with_cache` no longer cuts every block of every stream"
        );
    }

    #[test]
    fn a_copy_plans_host_extent_is_what_its_dispatches_move() {
        const KEY: u64 = 0x1000_0000;
        const VALUE: u64 = 0x2000_0000;
        const HOST: u64 = 0x3000_0000;
        let whole = COPY_QUADS_PER_WORKGROUP * COPY_QUAD_BYTES;
        let block = (whole, whole * 2);
        let layers = [
            (KEY, VALUE),
            (KEY + 0x10_0000, VALUE + 0x10_0000),
            (KEY + 0x20_0000, VALUE + 0x20_0000),
        ];
        for runs in [
            vec![(0u32, 1usize)],
            vec![(0, 3)],
            vec![(0, 1), (2, 1), (4, 2)],
        ] {
            let blocks: usize = runs.iter().map(|(_, count)| count).sum();
            let plan =
                prefix_copy_plan(&layers, &claimed(&runs, PrefixDirection::Out), block, HOST)
                    .expect("a plan of whole workgroups");
            let moved: u64 = plan
                .dispatches
                .iter()
                .map(|dispatch| {
                    dispatch
                        .arguments
                        .iter()
                        .find(|(slot, _)| *slot == 16)
                        .expect("a copy carries its quad count")
                        .1
                        * COPY_QUAD_BYTES as u64
                })
                .sum();
            assert_eq!(
                plan.host_bytes as u64, moved,
                "the plan's host extent is not what its dispatches move"
            );
            assert_eq!(
                plan.host_bytes,
                (block.0 + block.1) * blocks * layers.len(),
                "the plan's host extent is not key and value of every layer of every run"
            );
        }
    }

    /// **A prefix is key and value of *every* layer.**
    ///
    /// The constructor behind `PrefixBytes`, which had no test while all three of its accessors
    /// did. A critic divided the layer count inside it: every accessor test still passed, because
    /// they read the one number it made — the guard and the allocation agreed with each other and
    /// disagreed with the copy, whose length comes from `layer_prefix_bytes`. The result is
    /// `capture_prefix` writing past the end of a host buffer a fortieth of the size.
    ///
    /// **Mutation.** Divide or drop the layer count, add instead of multiply, or read one stream:
    /// this fails.
    #[test]
    fn a_prefix_is_key_and_value_of_every_layer() {
        // Bielik's shape: forty layers, and the two streams are not the same width under int4.
        assert_eq!(
            prefix_bytes_over(2_048, 2_048, 40)
                .expect("a shape this size fits")
                .to_allocate(),
            (2_048 + 2_048) * 40
        );
        assert_eq!(
            prefix_bytes_over(576, 1_024, 40)
                .expect("a narrow key row and an eight-bit value row")
                .to_allocate(),
            (576 + 1_024) * 40
        );
        // One layer is not forty, which is the whole of the mutation that survived.
        assert_ne!(
            prefix_bytes_over(2_048, 2_048, 40)
                .expect("a shape this size fits")
                .to_allocate(),
            prefix_bytes_over(2_048, 2_048, 1)
                .expect("one layer")
                .to_allocate()
        );
        // Both streams are counted: dropping either changes the answer.
        assert_ne!(
            prefix_bytes_over(576, 1_024, 40)
                .expect("both")
                .to_allocate(),
            prefix_bytes_over(576, 0, 40)
                .expect("keys only")
                .to_allocate()
        );
        assert_ne!(
            prefix_bytes_over(576, 1_024, 40)
                .expect("both")
                .to_allocate(),
            prefix_bytes_over(0, 1_024, 40)
                .expect("values only")
                .to_allocate()
        );
        // And a size that cannot be counted is a refusal, not a wrap.
        assert!(prefix_bytes_over(usize::MAX, 1, 40).is_err());
        assert!(prefix_bytes_over(usize::MAX / 2, 0, 40).is_err());
    }

    /// **A prefix's size is the size, through all three of its answers.**
    ///
    /// `PrefixBytes` was added in the same commit whose subject was "I added a type and did not
    /// write the type's test" — and it shipped with no asserts either. A critic put the same
    /// division inside each accessor:
    ///
    /// ```text
    /// const fn fits(self, available: usize) -> bool { available >= self.0 / 40 }
    /// const fn to_allocate(self) -> u64 { (self.0 / 40) as u64 }
    /// ```
    ///
    /// and all one hundred and ninety-four tests passed. `fits` is `capture_prefix`'s only guard,
    /// so the first lets a host buffer a fortieth of the size through and the copy writes past its
    /// end; `to_allocate` is the `pub` one, so the second makes `parked_bytes` undercount by forty
    /// and `retrieve_prefix` return a truncated prefix without saying so.
    ///
    /// **Mutation.** Any arithmetic in any of the three: this fails.
    #[test]
    fn a_prefixs_size_is_the_size_in_all_three_of_its_answers() {
        const BYTES: usize = 83_886_080;
        let needed = PrefixBytes(BYTES);

        // The guard `capture_prefix` and `restore_prefix` take.
        assert!(
            needed.fits(BYTES),
            "a buffer of exactly the size does not fit"
        );
        assert!(needed.fits(BYTES + 1));
        assert!(
            !needed.fits(BYTES - 1),
            "a buffer one byte short was accepted"
        );
        assert!(
            !needed.fits(BYTES / 40),
            "a buffer a fortieth of the size was accepted, which is what a copy then writes past"
        );

        // The equality the two store roads take.
        assert!(needed.is_exactly(BYTES));
        assert!(!needed.is_exactly(BYTES / 40));
        assert!(!needed.is_exactly(BYTES + 1));

        // And the number the one allocating caller takes.
        assert_eq!(needed.to_allocate(), BYTES as u64);
        assert_ne!(needed.to_allocate(), (BYTES / 40) as u64);
        assert_eq!(PrefixBytes(0).to_allocate(), 0);
        assert!(
            PrefixBytes(0).fits(0),
            "an empty prefix does not fit nothing"
        );
    }

    /// **A row address is the address the mapping gave, in both of the two ways out.**
    ///
    /// `RowVa` was added to stop `row_for(…)? - 4` compiling, and it does. What it did **not** come
    /// with was this test — and a critic put the `- 4` inside the type's own accessors instead:
    ///
    /// ```text
    /// const fn argument(self, slot: usize) -> (usize, u64) { (slot, self.0 - 4) }
    /// const fn to_le_bytes(self) -> [u8; 8] { (self.0 - 4).to_le_bytes() }
    /// ```
    ///
    /// One token each, on lines no pin and no count covered, and all one hundred and ninety-three
    /// tests passed. **That was a net regression**: before the type, this defect cost three edits at
    /// three pinned call sites; after it, one edit at an unpinned line — and `argument` feeds *both*
    /// dispatch sites, so one edit now corrupts what three used to.
    ///
    /// The type needs no card, so the test is two asserts and should have arrived with it. Its host
    /// twin `RowOffset` had one from the start, which is why the same mutation on `at()` fails.
    ///
    /// **Mutation.** Any arithmetic inside `argument` or `to_le_bytes`: this fails.
    #[test]
    fn a_row_address_is_what_the_mapping_gave_it_in_both_ways_out() {
        const AT: u64 = 0x1234_5678_9abc;
        let row = RowVa(AT);

        // The dispatch slot: the slot the caller named, and the address unchanged.
        assert_eq!(row.argument(40), (40, AT));
        assert_eq!(row.argument(56), (56, AT));
        assert_ne!(
            row.argument(56),
            (56, AT - 4),
            "a row four bytes low is the row of the seat below, which is this card's founding \
             defect"
        );

        // The batched step's record: the same address, little-endian.
        assert_eq!(row.to_le_bytes(), AT.to_le_bytes());
        assert_ne!(row.to_le_bytes(), (AT - 4).to_le_bytes());

        // And zero is a real address here, not a stand-in for "none": the first seat's row starts
        // at the table's own base, so a type that treated it as absent would lose it.
        assert_eq!(RowVa(0).argument(40), (40, 0));
        assert_eq!(RowVa(0).to_le_bytes(), 0u64.to_le_bytes());
    }

    /// **Where a region's position starts, by value: the seat matters and a row is two bytes an
    /// element.**
    ///
    /// `cache_row_base` is the only address road for `read_cache_row`, `write_cache_row` and
    /// `scan_cache`, and it had **no test of either half**. A critic replaced its region argument
    /// with `0` — every seat's host read and write landing on seat zero, which is this card's
    /// founding defect — and its `* 2` with `* 1` — every one of them landing at half its offset,
    /// inside another position's row. Both left all one hundred and ninety tests green.
    ///
    /// **Mutation.** `region` → `0`: the second block of assertions fails. `* 2` → `* 1`: the
    /// first fails. Drop `position_elements` for `index * row_elements`: the pooled case fails.
    #[test]
    fn a_positions_row_starts_where_its_seat_and_its_width_put_it() {
        let geometry = CacheGeometry::new(1024, 4, KV_ELEMENTS, 16).expect("a geometry");
        let identity = BlockTable::identity(geometry).expect("an identity table");

        // Two bytes an element, and the first position of the first region is the beginning.
        assert_eq!(cache_row_base(&identity, 0, 0).expect("a position").at(), 0);
        assert_eq!(
            cache_row_base(&identity, 0, 1).expect("a position").at(),
            KV_ELEMENTS * 2,
            "a row is two bytes an element, so the second position starts a row of halves in"
        );

        // **The seat is not decoration.** Region one's first position is a whole region past
        // region zero's, and a base that ignored its argument would answer zero for both.
        let region_one = cache_row_base(&identity, 1, 0).expect("a position").at();
        assert_ne!(
            region_one, 0,
            "the second seat's first position starts where the first seat's does"
        );
        // Against the descriptor's own answer for where region one begins, in bytes — not against
        // a product of extents written here, which is the second place a shape comes to live.
        assert_eq!(
            region_one,
            cache_row_base(&identity, 0, 0).expect("a position").at()
                + geometry
                    .region_base(geometry.region(1).expect("a region"))
                    .expect("a region base")
                    * 2,
            "the second seat does not start where the descriptor puts it"
        );
        assert_ne!(
            cache_row_base(&identity, 2, 5).expect("a position").at(),
            cache_row_base(&identity, 3, 5).expect("a position").at(),
            "two seats answer the same address for the same position"
        );

        // **And under a pool it is the map's answer, not the arithmetic.** Two regions growing in
        // turn interleave, so region one's third block is physical block five, and its first
        // position is five blocks in — which the linear arithmetic would put at region one's own
        // beginning plus two blocks.
        let per_region = identity.blocks_per_region();
        let mut pooled = BlockTable::pooled(geometry, 4 * per_region).expect("a pool");
        for round in 1..=3 {
            for region in 0..2 {
                pooled
                    .map_through(region, round * 16)
                    .expect("a pool this size cannot run out");
            }
        }
        let block = 16 * KV_ELEMENTS * 2;
        assert_eq!(
            cache_row_base(&pooled, 1, 32)
                .expect("a position this region holds")
                .at(),
            5 * block,
            "a pooled region's third block is not where the map put it"
        );
        assert_eq!(
            cache_row_base(&pooled, 0, 32)
                .expect("a position this region holds")
                .at(),
            4 * block
        );
        // A position in a block the region does not hold is a refusal, not an offset into
        // whatever is there.
        assert!(
            cache_row_base(&pooled, 0, 48).is_err(),
            "a position past what the region holds was answered with an address"
        );
    }

    /// **Both streams are counted, and the widths that come back are the ones that were checked.**
    ///
    /// The prefix and the span each had this as an inline loop, and the *pin* on them was the loop
    /// header `for bytes in [key_bytes, value_bytes]`. A critic left the header alone and changed
    /// the predicate under it to read `key_bytes` — one token, both suites green — so a prefix
    /// whose **value** stream is not whole was accepted and dispatched
    /// short. The pin was satisfied and the behaviour was wrong, which is a pin closing a
    /// mutation's spelling rather than its defect.
    ///
    /// It is a function that answers with the pair now, and both callers use what it answered:
    /// `move_prefix` measures the host buffer against it, `graft_span` measures the caller's bytes.
    ///
    /// **Mutation.** Read only `key_bytes`: the second case stops refusing. Return the arguments
    /// without checking: both refusing cases stop.
    #[test]
    fn a_copy_is_whole_quads_in_both_of_its_streams() {
        let whole = COPY_QUADS_PER_WORKGROUP * COPY_QUAD_BYTES;

        assert_eq!(
            whole_quad_widths(whole, whole * 2, "a prefix").expect("both are whole"),
            (whole, whole * 2),
            "the widths that come back are not the ones that were checked"
        );

        // A part of a workgroup is movable: a packed four-bit key block is an eighth of one and
        // the FP8 cache's key block two and thirty-two quads.
        assert_eq!(
            whole_quad_widths(whole / 8, 16_896, "a prefix").expect("both are whole quads"),
            (whole / 8, 16_896)
        );

        whole_quad_widths(whole + 8, whole, "a prefix")
            .expect_err("a key stream of half a quad over was accepted");

        // **And the value stream, which is the half a critic switched off.**
        whole_quad_widths(whole, whole / 2 + 4, "a prefix")
            .expect_err("a value stream a quarter of a quad over was accepted");

        // The message names what was being moved, so a refusal from either caller says which.
        let refused = whole_quad_widths(whole, whole + 1, "a span of 256 positions")
            .expect_err("a value stream one byte over was accepted");
        assert!(
            refused.to_string().contains("a span of 256 positions"),
            "the refusal does not say what could not be moved: {refused}"
        );
    }

    /// **Every run of a fragmented region is checked, not just the first.**
    ///
    /// The refusal used to be a loop of its own beside the builders — a **second** walk of the same
    /// runs — and a critic wrote `.take(1)` in it while the builder still walked all of them: the
    /// second run of a fragmented region went unchecked and was dispatched with a truncated quad
    /// count, both suites green. It walks inside the builder now, so one walk cannot be given a
    /// different length from itself.
    ///
    /// **And the runs here come from the map, interleaved, not from a literal.** Two regions
    /// growing in turn is the case that produces more than one run — the shipped free list is
    /// global and popped in order, so it happens whatever size the pool is — and until this test
    /// nothing fed such a region to the copy path.
    ///
    /// **Mutation.** `.take(1)` in `refuse_a_run_that_is_not_whole_quads`: the second case
    /// stops refusing. Check only the key stream: the third stops.
    #[test]
    fn every_run_of_a_fragmented_region_has_to_be_whole_quads() {
        let geometry = CacheGeometry::new(1024, 4, KV_ELEMENTS, 16).expect("a geometry");
        let per_region = BlockTable::identity(geometry)
            .expect("an identity table")
            .blocks_per_region();
        let mut pooled = BlockTable::pooled(geometry, 4 * per_region).expect("a pool");
        for round in 1..=3 {
            for region in 0..2 {
                pooled
                    .map_through(region, round * 16)
                    .expect("a pool this size cannot run out");
            }
        }
        let (_mapped, runs) = pooled
            .claim_runs(0, 0..3, false)
            .expect("a region that holds three blocks");
        assert_eq!(
            runs,
            vec![(0, 1), (2, 1), (4, 1)],
            "two regions growing in turn no longer interleave, so this test stopped being about \
             a fragmented region"
        );

        let whole = COPY_QUADS_PER_WORKGROUP * COPY_QUAD_BYTES;
        let claim = claimed(&runs, PrefixDirection::In);

        // A block that is a whole workgroup in both streams: every one-block run is movable.
        refuse_a_run_that_is_not_whole_quads(&claim, (whole, whole))
            .expect("one block is one workgroup in both streams");

        // And so is a block that is a part of one: the FP8 cache's key block beside its value
        // block (`every_rows_block_is_whole_quads_so_any_run_is_copyable`).
        refuse_a_run_that_is_not_whole_quads(&claim, (16_896, 16_384))
            .expect("a run of one block of the FP8 cache is whole quads");

        refuse_a_run_that_is_not_whole_quads(&claim, (whole + 8, whole))
            .expect_err("a run of one block of half a quad over was accepted");

        // **The value stream is checked too**, which a refusal reading only the keys would miss.
        refuse_a_run_that_is_not_whole_quads(&claim, (whole, whole + 8))
            .expect_err("a run whose value stream is half a quad over was accepted");

        // **And it is every run, not the first.** A first run that is movable in front of a second
        // that is not: this is the `.take(1)` case.
        let mixed = [(0u32, 1usize), (2, 1)];
        refuse_a_run_that_is_not_whole_quads(
            &claimed(&mixed[..1], PrefixDirection::In),
            (whole, whole),
        )
        .expect("the first run alone is movable");
        // (a block of half a quad over: two of them are whole quads, one is not)
        let uneven = [(0u32, 2usize), (2, 1)];
        refuse_a_run_that_is_not_whole_quads(
            &claimed(&uneven, PrefixDirection::In),
            (whole + 8, whole),
        )
        .expect_err("a second run of half a quad over was accepted behind a whole first one");
    }

    /// **A restore claims what it writes; a capture claims nothing.**
    ///
    /// One rule, one bool, and it is a function so that it has somewhere to be tested. It was a
    /// bare `matches!(direction, PrefixDirection::In)` inside `claim_runs` with nothing on it, and
    /// a critic replaced the argument with the constant `PrefixDirection::Out` — a restore that
    /// writes a region without claiming it — with all one hundred and ninety tests green.
    ///
    /// A capture answering `false` is not an oversight: reading positions a region was never given
    /// is a bug, and `BlockTable::claim_runs` refusing underneath is the point.
    ///
    /// **What this does not cover, and it is the reason the line above it is pinned separately:**
    /// that `claim_runs` passes the *request's* direction rather than a constant. That is a text
    /// pin, and on the card it shows up as `runs` refusing a region that holds nothing —
    /// `examples/prefix-movement` and `examples/row-upload` both fail on it.
    #[test]
    fn a_restore_claims_what_it_writes_and_a_capture_claims_nothing() {
        assert!(
            claims(PrefixDirection::In),
            "a restore writes the positions it moves, so it has to claim them"
        );
        assert!(
            !claims(PrefixDirection::Out),
            "a capture reads what a region already holds, and a region that was never given those \
             positions has to refuse rather than map itself something to read"
        );
    }

    /// **A step claims one past the position it writes, and a stage the end of its run.**
    ///
    /// `37ffeb3` said all four constructors were checked by value. Two were. A critic mutated
    /// `Self(position + 1)` to `Self(position)` and `Self(first_position + tokens)` to
    /// `Self(tokens)`, and both left all one hundred and ninety tests green — the first is the
    /// off-by-one the constructor's own doc comment warns about, the second makes every prefill
    /// chunk after the first claim only its own width and write past what it mapped.
    ///
    /// **Mutation.** Either of those two: this fails.
    #[test]
    fn a_step_claims_one_past_its_position_and_a_stage_the_end_of_its_run() {
        // The position is an index and the map counts, so the first token of a request claims one
        // position rather than none — a region mapped through zero holds no blocks at all.
        assert_eq!(Claim::step(0).positions(), 1);
        assert_eq!(Claim::step(15).positions(), 16);
        assert_eq!(
            Claim::step(16).positions(),
            17,
            "the first position of a second block"
        );
        assert_ne!(
            Claim::step(0).positions(),
            0,
            "a step that claims nothing maps nothing and writes into an unmapped block"
        );

        // A stage writes `first_position ..= first_position + tokens - 1`, so the region has to
        // hold the end of that run and not merely the width of the chunk.
        assert_eq!(Claim::stage(0, 128).positions(), 128);
        assert_eq!(Claim::stage(128, 128).positions(), 256);
        assert_eq!(Claim::stage(3968, 128).positions(), 4096);
        assert_ne!(
            Claim::stage(3968, 128).positions(),
            128,
            "a stage that claims only its own width maps the first block of the region and writes \
             into the last"
        );

        // Saturating, for the reason `over` gives.
        assert_eq!(Claim::step(usize::MAX).positions(), usize::MAX);
        assert_eq!(Claim::stage(usize::MAX, 128).positions(), usize::MAX);
    }

    /// **A graft lands on the blocks under the positions it is written at.**
    ///
    /// The range, not the addressing — the other half of what a graft gets wrong. A mutation
    /// replacing `first_block..first_block + blocks` with `0..blocks` put every graft at its
    /// region's beginning and passed every test in this crate, because the addressing test reads
    /// the runs it is handed and never asks which runs those should have been.
    ///
    /// **Mutation.** Drop the `first`: the second and third cases fail. Take `positions` rather
    /// than `positions / block_positions` as the length: the first case fails.
    #[test]
    fn a_graft_lands_on_the_blocks_under_the_positions_it_is_written_at() {
        // A span at the very beginning, one block long.
        assert_eq!(graft_block_range(0, 16, 16), 0..1);
        // A span that has moved: block five for four blocks, which is where the position offset
        // this replaced used to point.
        assert_eq!(graft_block_range(80, 64, 16), 5..9);
        // A wider block grid moves the same span to a different pair of numbers.
        assert_eq!(graft_block_range(64, 64, 32), 2..4);
        // A span of nothing is an empty range at its own start, not at zero.
        assert_eq!(graft_block_range(80, 0, 16), 5..5);
    }

    /// **The graft's targets land on the blocks the row names, and each turn covers its own run.**
    ///
    /// The test the graft's arithmetic did not have. Two mutations of the shipped code — taking the
    /// run range as `0..blocks` so every graft lands at its region's beginning, and rotating over
    /// the whole span rather than the run just written — both compiled and left all one hundred and
    /// eighty-six tests green. `graft_copy_targets` is a function of its arguments so the addresses
    /// it produces can be read, and this reads them.
    ///
    /// Three properties, and they are what those two mutations changed plus the one they could
    /// have:
    ///
    /// 1. **A run lands at its own physical block**, not at the region's first.
    /// 2. **The turn reaches exactly its run**, so it cannot walk into the next physical block —
    ///    which under a pool belongs to another region.
    /// 3. **The staging buffer is read in order**, layer by layer, keys then values, runs in the
    ///    order the region holds them, so the bytes a park wrote are the bytes a graft reads.
    #[test]
    fn the_graft_targets_land_on_the_blocks_the_row_names() {
        const KEY: u64 = 0x1000_0000;
        const VALUE: u64 = 0x2000_0000;
        const STAGING: u64 = 0x3000_0000;
        const BLOCK_POSITIONS: usize = 16;
        // A whole number of copy workgroups in each stream, and still two different widths: the
        // builder refuses a run it could not move, so a block pair that is half a workgroup wide
        // is now a refusal rather than a set of addresses to check.
        let block = (
            COPY_QUADS_PER_WORKGROUP * COPY_QUAD_BYTES,
            COPY_QUADS_PER_WORKGROUP * COPY_QUAD_BYTES * 2,
        );
        let layers = [(KEY, VALUE)];

        // One run of two blocks at physical block five: a span grafted into the middle of a region.
        let one = graft_copy_targets(
            &layers,
            &claimed(&[(5, 2)], PrefixDirection::In),
            block,
            BLOCK_POSITIONS,
            STAGING,
        )
        .expect("targets of whole workgroups");
        assert_eq!(one.len(), 2, "one run, one layer, two streams");
        assert_eq!(one[0].destination, KEY + 5 * block.0 as u64);
        assert_eq!(one[0].bytes, 2 * block.0);
        assert_eq!(one[0].positions, 2 * BLOCK_POSITIONS);
        assert!(one[0].rotate, "the key stream carries the angle");
        assert_eq!(one[0].source, STAGING);
        assert_eq!(one[1].destination, VALUE + 5 * block.1 as u64);
        assert!(!one[1].rotate, "a value row carries no angle");
        assert_eq!(
            one[1].source,
            STAGING + (2 * block.0) as u64,
            "the value stream reads the staging bytes after the key stream's"
        );

        // Three one-block runs — an interleaved pool — each at its own block, each turn one block
        // wide, and the staging offsets contiguous in order.
        let scattered = graft_copy_targets(
            &layers,
            &claimed(&[(1, 1), (4, 1), (9, 1)], PrefixDirection::In),
            block,
            BLOCK_POSITIONS,
            STAGING,
        )
        .expect("targets of whole workgroups");
        assert_eq!(scattered.len(), 6);
        for (index, first) in [1u64, 4, 9].iter().enumerate() {
            assert_eq!(
                scattered[index].destination,
                KEY + first * block.0 as u64,
                "run {index} of a scattered graft does not land on its own physical block"
            );
            assert_eq!(
                scattered[index].positions, BLOCK_POSITIONS,
                "the turn after run {index} reaches past the run it follows, into whatever \
                 physical block comes next — which under a pool is another region's"
            );
            assert_eq!(scattered[index].source, STAGING + (index * block.0) as u64);
        }

        // The bytes are the bytes of the span however the map scattered it.
        let whole: usize = scattered.iter().map(|target| target.bytes).sum();
        let contiguous: usize = graft_copy_targets(
            &layers,
            &claimed(&[(1, 3)], PrefixDirection::In),
            block,
            BLOCK_POSITIONS,
            STAGING,
        )
        .expect("targets of whole workgroups")
        .iter()
        .map(|target| target.bytes)
        .sum();
        assert_eq!(whole, contiguous);

        // A second layer starts again on the card and continues on the host.
        let two = graft_copy_targets(
            &[(KEY, VALUE), (KEY + 0x1_0000, VALUE + 0x1_0000)],
            &claimed(&[(5, 2)], PrefixDirection::In),
            block,
            BLOCK_POSITIONS,
            STAGING,
        )
        .expect("targets of whole workgroups");
        assert_eq!(two[2].destination, KEY + 0x1_0000 + 5 * block.0 as u64);
        assert_eq!(
            two[2].source,
            STAGING + (2 * block.0 + 2 * block.1) as u64,
            "the second layer reads the staging bytes after the first layer's two streams"
        );
    }

    /// **Through the row, a graft lands exactly where the two linear offsets landed.**
    ///
    /// `graft_span` addressed its destination as `va + cache_spans() + key_at`: the region's linear
    /// base, plus the span's own offset in positions. Two additions, both of them a second road to
    /// a region the row already names. It asks `BlockTable::runs` for the range the span lands on
    /// now, and under the identity table that range is one run.
    ///
    /// This is that equality — **same address, same length** — for every region of four geometries,
    /// both stream pairs, and every block-aligned place a span can land. It is the graft's half of
    /// what `the_prefix_copy_through_the_row_is_the_copy_through_the_linear_base` says for the
    /// prefix copy, and the two together are why deleting `cache_spans` was a deletion and not a
    /// change.
    ///
    /// **Mutation.** Take `runs` from `0..blocks` instead of `first_block..first_block + blocks`:
    /// every graft lands at the region's beginning, which is what the second addition existed to
    /// prevent, and this fails.
    #[test]
    fn the_graft_through_the_row_lands_where_the_linear_offsets_landed() {
        use crate::kernels::catalogue::CacheStreams;
        use tenta_cache::capacity::{BlockTable, CacheGeometry};

        for (positions, regions) in [(512, 1), (4096, 4), (1024, 8), (16384, 2)] {
            let geometry = CacheGeometry::new(positions, regions, KV_ELEMENTS, KV_BLOCK_POSITIONS)
                .expect("a geometry");
            let mut table = BlockTable::identity(geometry).expect("an identity table");
            let per_region = table.blocks_per_region();

            for streams in [
                CacheStreams {
                    int4_keys: false,
                    fp8_values: false,
                    fp8_keys: false,
                    fixed_key_scale: false,
                },
                CacheStreams {
                    int4_keys: true,
                    fp8_values: true,
                    fp8_keys: false,
                    fixed_key_scale: false,
                },
            ] {
                for row in [streams.key_row(), streams.value_row()] {
                    let block_bytes = row.bytes(
                        geometry
                            .block_run_elements(1)
                            .expect("one block of this geometry"),
                    );
                    for first_block in [0, 1, per_region / 2, per_region - 1] {
                        let blocks = 1;
                        if first_block + blocks > per_region {
                            continue;
                        }
                        let now_at = first_block * KV_BLOCK_POSITIONS;

                        for region in 0..regions {
                            // The two additions `graft_span` used to make.
                            let linear_base = row.bytes(
                                geometry
                                    .region_base(geometry.region(region).expect("a region"))
                                    .expect("a region base"),
                            );
                            let linear_at = row.bytes(
                                geometry
                                    .row_elements()
                                    .checked_mul(now_at)
                                    .expect("a cache row fits"),
                            );

                            let (_mapped, runs) = table
                                .claim_runs(region, first_block..first_block + blocks, false)
                                .expect("the identity maps every block");
                            assert_eq!(
                                runs.len(),
                                1,
                                "the identity answered with more than one run"
                            );
                            let (first, count) = runs[0];

                            assert_eq!(
                                first as usize * block_bytes,
                                linear_base + linear_at,
                                "{positions}x{regions}, region {region}, block {first_block}: the \
                                 graft through the row lands somewhere else than the graft through \
                                 the region base plus the span offset"
                            );
                            assert_eq!(
                                count * block_bytes,
                                row.bytes(
                                    geometry
                                        .block_run_elements(blocks)
                                        .expect("a run of this geometry")
                                ),
                                "the run is a different length than the span"
                            );
                        }
                    }
                }
            }
        }
    }

    /// **Through the row, the prefix copy addresses exactly the bytes it addressed through the
    /// linear base — for as long as the table is the identity.**
    ///
    /// `move_prefix` used to compute its device address as `va + cache_spans()`, which is
    /// `CacheRow::bytes(geometry.region_base(region))` — the region's linear base folded into the
    /// pointer, a second road to a region every dispatch already reaches through its row. It now
    /// asks `BlockTable::runs`, which under the identity table answers with one run.
    ///
    /// This is the equality that makes that substitution safe: **same start, same length, one
    /// copy**, for every region of four geometries and for both stream pairs this board runs. If it
    /// ever fails, the shipped prefix store has changed shape and the change is not a refactor.
    ///
    /// **Mutation.** Drop the `* per_region` from the run's first block, or take `block_run_elements`
    /// of the whole prefix instead of one block: both sides stop agreeing.
    #[test]
    fn the_prefix_copy_through_the_row_is_the_copy_through_the_linear_base() {
        use crate::kernels::catalogue::CacheStreams;
        use tenta_cache::capacity::{BlockTable, CacheGeometry};

        for (positions, regions) in [(512, 1), (4096, 4), (1024, 8), (16384, 2)] {
            let geometry = CacheGeometry::new(positions, regions, KV_ELEMENTS, KV_BLOCK_POSITIONS)
                .expect("a geometry");
            let mut table = BlockTable::identity(geometry).expect("an identity table");
            let per_region = table.blocks_per_region();

            for streams in [
                CacheStreams {
                    int4_keys: false,
                    fp8_values: false,
                    fp8_keys: false,
                    fixed_key_scale: false,
                },
                CacheStreams {
                    int4_keys: true,
                    fp8_values: true,
                    fp8_keys: false,
                    fixed_key_scale: false,
                },
            ] {
                for row in [streams.key_row(), streams.value_row()] {
                    // Every prefix length the copy admits, in whole blocks.
                    for blocks in [1, 2, per_region / 2, per_region] {
                        if blocks == 0 || blocks > per_region {
                            continue;
                        }
                        let block_bytes = row.bytes(
                            geometry
                                .block_run_elements(1)
                                .expect("one block of this geometry"),
                        );

                        for region in 0..regions {
                            // What `cache_spans()` produced: the region's linear base, in bytes of
                            // this stream's row, and the whole prefix as one length.
                            let linear_start = row.bytes(
                                geometry
                                    .region_base(geometry.region(region).expect("a region"))
                                    .expect("a region base"),
                            );
                            let linear_bytes = row.bytes(
                                geometry
                                    .block_run_elements(blocks)
                                    .expect("a run of this geometry"),
                            );

                            // What the row produces now.
                            let (_mapped, runs) = table
                                .claim_runs(region, 0..blocks, false)
                                .expect("the identity maps all");
                            assert_eq!(
                                runs.len(),
                                1,
                                "the identity table stopped answering with one run, so the prefix \
                                 copy would become one dispatch a run and the packet count would \
                                 move"
                            );
                            let (first, count) = runs[0];
                            let row_start = first as usize * block_bytes;
                            let row_bytes = count * block_bytes;

                            assert_eq!(
                                row_start, linear_start,
                                "{positions}x{regions}, region {region}, {blocks} blocks: the copy \
                                 through the row starts somewhere else than the copy through the \
                                 linear base"
                            );
                            assert_eq!(
                                row_bytes, linear_bytes,
                                "{positions}x{regions}, region {region}, {blocks} blocks: the copy \
                                 through the row is a different length"
                            );
                        }
                    }
                }
            }
        }
    }

    /// **Every row's block is whole quads, so any run of a pool is copyable.**
    ///
    /// `Program::CopyFlat` moves quads of [`COPY_QUAD_BYTES`] and stops at the count it is given,
    /// and the prefix copy dispatches `quads.div_ceil(COPY_QUADS_PER_WORKGROUP)` workgroups a run.
    /// Until the FP8 cache it dispatched `quads / COPY_QUADS_PER_WORKGROUP` and refused a run that
    /// was not whole workgroups, which a packed four-bit key row met only in runs of eight blocks
    /// and the FP8 cache's key block (16,896 bytes) only in runs of sixteen: a pool hands blocks
    /// out one at a time, so a fragmented region could not have been parked at all.
    ///
    /// This test is the arithmetic the relaxed rule rests on: a block of every row this tree cuts
    /// is whole quads, and the two rows whose block is not whole workgroups are named.
    ///
    /// **Mutation.** A row whose block is not a multiple of sixteen bytes: this fails, and
    /// `refuse_a_run_that_is_not_whole_quads` would refuse its odd runs.
    #[test]
    fn every_rows_block_is_whole_quads_so_any_run_is_copyable() {
        use crate::kernels::catalogue::{CacheRow, CacheStreams};

        let workgroup = COPY_QUADS_PER_WORKGROUP * COPY_QUAD_BYTES;
        let a_block = KV_BLOCK_POSITIONS * KV_ELEMENTS;
        let rows = [
            CacheRow::Half,
            CacheRow::Int4Keys,
            CacheRow::Fp8Values,
            CacheRow::Fp8Scaled,
            CacheRow::Fp8Keys128,
        ];
        for row in rows {
            assert!(
                row.bytes(a_block).is_multiple_of(COPY_QUAD_BYTES),
                "{row:?}: a block of {} bytes is not whole quads",
                row.bytes(a_block)
            );
        }
        // The rows a run of one block of which ends inside a workgroup.
        let partial: Vec<CacheRow> = rows
            .into_iter()
            .filter(|row| !row.bytes(a_block).is_multiple_of(workgroup))
            .collect();
        assert_eq!(
            partial,
            [
                CacheRow::Int4Keys,
                CacheRow::Fp8Scaled,
                CacheRow::Fp8Keys128
            ]
        );
        // The dense engine's FP8 cache: two workgroups and thirty-two quads a key block, two
        // workgroups a value block.
        let (keys, values) = CacheStreams::FP8.dense_rows();
        assert_eq!(keys.bytes(a_block), 2 * workgroup + 32 * COPY_QUAD_BYTES);
        assert_eq!(values.bytes(a_block), 2 * workgroup);
    }

    /// **A cache is read by the programs of its own rows**: the whole model over the FP8 cache
    /// names the four FP8 programs, a share of the key heads its own four over that cache, half
    /// precision what it always named, and a count no program is emitted for is refused.
    ///
    /// **Mutation (run).** Hand a share of four key heads the whole model's FP8 append
    /// (`Program::KvAppendFp8H128` in `fp8_programs`' arm of four): this fails.
    #[test]
    fn a_dense_cache_is_read_by_the_programs_of_its_rows() {
        use crate::kernels::catalogue::CacheStreams;

        assert_eq!(
            DenseHeads::WHOLE
                .programs_over(CacheStreams::FP8)
                .expect("the whole model"),
            DenseHeadPrograms {
                prompt: Program::AttentionFlashFp8KeysFp8Values,
                fused: Program::AttentionDecodeFusedFp8,
                rows: Program::AttentionDecodeRowsFp8,
                append: Program::KvAppendFp8H128,
            }
        );
        let share = DenseHeads {
            first_key: 4,
            key_heads: 4,
        };
        for heads in [DenseHeads::WHOLE, share] {
            assert_eq!(
                heads.programs_over(CacheStreams::HALF).expect("half rows"),
                heads.programs_or_refuse().expect("half rows")
            );
        }
        assert_eq!(
            share.programs_over(CacheStreams::FP8).expect("a share"),
            DenseHeadPrograms {
                prompt: Program::AttentionFlashFp8KeysFp8ValuesH16,
                fused: Program::AttentionDecodeFusedFp8H16,
                rows: Program::AttentionDecodeRowsFp8H16,
                append: Program::KvAppendFp8H128Keys4,
            }
        );
        // every share's four are its own, and none is another geometry's or half precision's
        let mut named = Vec::new();
        for key_heads in 1..=4 {
            let heads = DenseHeads {
                first_key: 0,
                key_heads,
            };
            let own = heads.programs_over(CacheStreams::FP8).expect("a share");
            let half = heads.programs_or_refuse().expect("a share");
            for program in [own.prompt, own.fused, own.rows, own.append] {
                assert!(!named.contains(&program), "{program:?} is named twice");
                assert!(![half.prompt, half.fused, half.rows, half.append].contains(&program));
                named.push(program);
            }
            // a share of three runs four waves a position
            assert_eq!(
                heads.fp8_append_workgroups(5),
                5 * [1, 2, 4, 4][key_heads - 1]
            );
        }
        assert_eq!(DenseHeads::WHOLE.fp8_append_workgroups(5), 40);
        let refused = DenseHeads {
            first_key: 0,
            key_heads: 5,
        }
        .programs_over(CacheStreams::FP8)
        .expect_err("no program is emitted for five key heads");
        assert_eq!(refused.kind(), io::ErrorKind::Unsupported);
    }

    /// **A run of the FP8 cache's blocks is copied to its last quad**: a key block is 1,056 quads,
    /// two workgroups and thirty-two quads more, so a run's last workgroup is partly past the
    /// count the program is handed (which it masks) and the dispatch is the count rounded up.
    ///
    /// **Mutation (run).** `quads / COPY_QUADS_PER_WORKGROUP` in `prefix_copy_plan`: the key runs
    /// are dispatched two and six workgroups, their last quads never move, and this fails.
    #[test]
    fn a_prefix_copy_of_fp8_blocks_dispatches_every_quad_of_a_run() {
        use crate::kernels::catalogue::CacheStreams;

        let a_block = KV_BLOCK_POSITIONS * KV_ELEMENTS;
        let (keys, values) = CacheStreams::FP8.dense_rows();
        let block = (keys.bytes(a_block), values.bytes(a_block));
        assert_eq!(block, (16_896, 16_384));
        let plan = prefix_copy_plan(
            &[(0x1000_0000, 0x2000_0000)],
            &claimed(&[(7, 1), (9, 3)], PrefixDirection::Out),
            block,
            0x3000_0000,
        )
        .expect("runs of whole quads");
        assert_eq!(plan.host_bytes, 4 * (block.0 + block.1));
        let read: Vec<(u64, u32)> = plan
            .dispatches
            .iter()
            .map(|dispatch| {
                let quads = dispatch
                    .arguments
                    .iter()
                    .find(|(offset, _)| *offset == 16)
                    .expect("the quad count")
                    .1;
                (quads, dispatch.workgroups)
            })
            .collect();
        // keys: one block, three blocks; values: one block, three blocks
        assert_eq!(read, [(1_056, 3), (3_168, 7), (1_024, 2), (3_072, 6)]);
        for (quads, workgroups) in read {
            assert!(u64::from(workgroups) * COPY_QUADS_PER_WORKGROUP as u64 >= quads);
        }
    }

    /// **The layer list both plan builders take is built once, in order, from one place.**
    ///
    /// The wiring, not the arithmetic. `prefix_copy_plan` and `graft_copy_targets` are functions of
    /// their arguments and are tested on the dispatches they emit — but the **list handed to them**
    /// was built inline at each call site and nothing looked at it. A critic reversed the iteration
    /// at one of the two, which grafts every layer's staged bytes into a different layer's cache,
    /// and all one hundred and eighty-eight tests passed.
    ///
    /// It cannot be checked by value without a device, so this reads the source: one builder,
    /// ascending, and both callers taking it rather than rolling their own. A structural check is
    /// weaker than a value check; it is what is available, and it is stronger than nothing, which
    /// is what was there.
    #[test]
    fn the_layer_list_is_built_once_and_in_order() {
        let source = crate::kernels::schedule::tests::code_without_comments(
            include_str!("chunk.rs")
                .split_once(concat!("\n#[cfg(", "test)]\npub(crate) mod tests {"))
                .expect("this file ends in a test module")
                .0,
        );
        let builder = source
            .split_once("fn layer_cache_vas")
            .expect("the one builder is in this file")
            .1;
        let builder = builder.split_once("\n    }").expect("a body ends").0;
        assert!(
            builder.contains("(0..self.key_cache.len())"),
            "the layer list no longer walks the layers ascending from zero"
        );
        assert!(
            !builder.contains(".rev()"),
            "the layer list is reversed, so every layer's bytes reach a different layer's cache"
        );
        // **And nobody builds a second one — counted on `cache_va`, not on a phrase.**
        //
        // The first version searched for one exact line, and a critic added a second builder
        // spelled differently (`.rev().map(|idx| self.cache_va(idx))`) which passed. Any builder
        // has to call `cache_va`, whatever it looks like, so that is what is counted: four sites,
        // each one named here. A fifth is a builder nobody has looked at, and the order of a layer
        // list is not something a reader can see is wrong.
        let calls = source.matches("self.cache_va(").count();
        assert_eq!(
            calls, 4,
            "`self.cache_va(` is called {calls} times, 4 expected: the decode step (single or \
             batched, one builder since speculation phase 2), `layer_cache_vas`, `kv_stage` and \
             `attention_stage`"
        );
        assert_eq!(
            source.matches("self.layer_cache_vas()").count(),
            5,
            "the four plan builders are `move_prefix`'s, `graft_span`'s, `export_blocks`'s and \
             `map_import`'s (ABI 28), and the transfer jobs' resolve (`transfer_resolve`), and \
             every one takes the list from the one place that makes it"
        );
    }

    /// **A sliced group's card floors one window at its own share** (ADR-0049 amendment of 2026-12-12): its geometry's
    /// block is `16 · s` positions at `1/s` of a row, so one window and its padding cost it `1/s` of one card's floor (to
    /// the granules a layer's halves are charged in), where counting blocks of sixteen at the sliced block's bytes charged it the whole card's.
    ///
    /// **Mutation caught:** the floor counted in blocks of sixteen whatever the geometry's block.
    #[test]
    fn a_sliced_cards_floor_is_its_share_of_one_cards() {
        let row = 2048;
        let floor = |geometry| {
            smallest_useful_cache(
                geometry,
                FLOOR_SEATS,
                10,
                crate::kernels::catalogue::CacheStreams::HALF,
                CACHE_SLACK_ROWS,
            )
            .expect("a floor")
        };
        let whole = floor(dense_geometry_of(1, 65_536, row).expect("one card"));
        for slices in [2_usize, 4] {
            let sliced =
                gemma4_sliced_geometry(1, 65_536, row, 16 * slices).expect("a sliced geometry");
            let share = floor(sliced);
            // (each layer's keys and values are charged whole granules)
            let granules = 2 * 10 * CHARGE.granule();
            assert!(
                share < whole && share <= whole / slices as u64 + granules,
                "{slices} slices: {share} against one card's {whole}"
            );
        }
    }

    /// **The weight fit's cache floor is one sequence's, whatever the seat range** (ADR-0067): an on-demand workspace is cut with an id range of up to 1,024 regions, and counting
    /// them reserved a chunk of cache for every id (a thousand-fold on a card that holds only the weights). The call sites pass [`FLOOR_SEATS`], so the floor of the default range is the
    /// floor of one region, and it stays the floor of one chunk and its padding.
    #[test]
    fn the_weight_fit_reserves_the_cache_of_one_sequence_whatever_the_seat_range() {
        let layers = 64;
        let one = dense_geometry(1, 4096).expect("one region");
        let range = dense_geometry(1024, 4096).expect("the default id range");
        assert_eq!(range.regions(), 1024);
        let floor = |geometry| {
            smallest_useful_cache(
                geometry,
                FLOOR_SEATS,
                layers,
                crate::kernels::catalogue::CacheStreams::HALF,
                CACHE_SLACK_ROWS,
            )
            .expect("a floor")
        };
        assert_eq!(floor(range), floor(one), "the range is not a reservation");
        // what the range would have been charged by the old rule, for the record: a thousand sequences
        let counted_every_id = smallest_useful_cache(
            range,
            range.regions(),
            layers,
            crate::kernels::catalogue::CacheStreams::HALF,
            CACHE_SLACK_ROWS,
        )
        .expect("the old floor");
        assert!(
            counted_every_id > 100 * floor(range),
            "counting every id charged {counted_every_id} against {}",
            floor(range)
        );
        // the rows form (the mixed engine's call) is the same rule
        let rows = |geometry| {
            smallest_useful_cache_rows(
                geometry,
                FLOOR_SEATS,
                layers,
                crate::kernels::catalogue::CacheRow::Half,
                crate::kernels::catalogue::CacheRow::Half,
                CACHE_SLACK_ROWS,
            )
            .expect("a floor")
        };
        assert_eq!(rows(range), rows(one));
    }

    /// **The reserve a weight fit leaves behind is what the pool fit will actually be charged.**
    ///
    /// The cache is two buffers per attention layer and the driver rounds each to its own granule,
    /// so at a handful of blocks the granule *is* the cost: reserving the data instead left the
    /// pool fit refusing the card it had been handed, measured on a 4 GiB budget as "that holds no
    /// block of the key and value cache". Dropping the `charged` calls passed every suite until
    /// this test existed.
    #[test]
    fn the_smallest_cache_is_charged_what_the_driver_takes() {
        let geometry =
            CacheGeometry::new(4096, 1, KV_ELEMENTS, KV_BLOCK_POSITIONS).expect("a geometry");
        let layers = 32;
        let reserved = smallest_useful_cache(
            geometry,
            1,
            layers,
            crate::kernels::catalogue::CacheStreams::HALF,
            CACHE_SLACK_ROWS,
        )
        .expect("a smallest cache");

        // One seat is one prefill chunk of positions, and the granule is charged on each of the two
        // buffers of every layer — so the floor is two granules a layer however small the data is.
        let floor = 2 * DEVICE_ALLOCATION_GRANULE_BYTES * layers as u64;
        assert!(
            reserved >= floor,
            "the reserve is {reserved} bytes, under the {floor} the driver takes for two buffers \
             on each of {layers} layers: the pool fit is charged the granule and a reserve that is \
             not leaves it short"
        );

        // And it is the data where the data is the larger of the two, so it is not a constant.
        let wide = smallest_useful_cache(
            geometry,
            64,
            layers,
            crate::kernels::catalogue::CacheStreams::HALF,
            CACHE_SLACK_ROWS,
        )
        .expect("a smallest cache for many seats");
        assert!(
            wide > reserved,
            "more seats need more cache: {wide} against {reserved}"
        );

        // **The caller's slack, not this module's**, and the assertion has to be strict.
        //
        // It was `>=` against a geometry whose rows are narrow enough that the 2 MiB granule
        // swallows eight rows whole — so `let _ = slack_rows;` followed by a literal eight, which
        // is precisely the defect this parameter exists to prevent, satisfied it. Both
        // `CACHE_SLACK_ROWS` censuses stayed at their numbers too, because the mutation is inside
        // the function they count around.
        //
        // A geometry with a row of 2^18 elements makes eight rows 4 MiB of each half of each
        // layer — two whole granules, so the rounding cannot hide it and the difference is exact.
        let wide_row = CacheGeometry::new(4096, 1, 1 << 18, KV_BLOCK_POSITIONS)
            .expect("a geometry whose rows are wider than the granule");
        let eight = smallest_useful_cache(
            wide_row,
            1,
            4,
            crate::kernels::catalogue::CacheStreams::HALF,
            8,
        )
        .expect("eight rows");
        let sixteen = smallest_useful_cache(
            wide_row,
            1,
            4,
            crate::kernels::catalogue::CacheStreams::HALF,
            16,
        )
        .expect("sixteen");
        let a_row = 2 * (1u64 << 18);
        assert_eq!(
            sixteen - eight,
            // Both halves of each of the four layers, eight rows more in each.
            2 * 4 * 8 * a_row,
            "the slack the caller asked for is not the slack that was charged: eight rows more on \
             each half of each layer is {} bytes, and the two reserves differ by {}",
            2 * 4 * 8 * a_row,
            sixteen - eight
        );

        // And on the narrow geometry above it still cannot reserve less, which is the weaker
        // statement that holds for every geometry.
        assert!(
            smallest_useful_cache(
                geometry,
                1,
                layers,
                crate::kernels::catalogue::CacheStreams::HALF,
                16
            )
            .expect("a wider slack")
                >= reserved,
            "a wider slack cannot reserve less"
        );

        // **A chunk of window and a chunk of padding a seat, since slice S5** — the pool the
        // served-window rule serves at one chunk. `qwen38-27b`'s half-precision cache at two seats:
        // sixty-four blocks and sixteen rows of slack is 2.03 MiB a half, charged two granules, over
        // sixteen attention layers — 128 MiB, where one chunk a seat (thirty-two blocks) was 64 MiB
        // and left `@8GiB` 496 positions a seat where 512 serve (ADR-0039).
        let qwen =
            CacheGeometry::new(4096, 2, KV_ELEMENTS, KV_BLOCK_POSITIONS).expect("a geometry");
        assert_eq!(
            smallest_useful_cache(
                qwen,
                2,
                16,
                crate::kernels::catalogue::CacheStreams::HALF,
                16
            )
            .expect("two seats"),
            16 * 2 * 2 * DEVICE_ALLOCATION_GRANULE_BYTES,
            "the smallest cache two seats are served in"
        );
    }

    /// **Where the weights go, for each of the three asks and for a card that cannot hold them.**
    ///
    /// `Fit` is the default and is the whole of what "the engine fits itself to the machine" means
    /// for the binding constraint: on a card that holds the model it is every byte on the card, and
    /// on one that does not it is as much as fits with the cache still able to start. A fit that
    /// took everything would make the pool fit refuse, which is a worse failure than a slower model.
    #[test]
    fn the_weights_take_as_much_of_the_card_as_leaves_a_cache() {
        let gib = 1024 * 1024 * 1024;
        let arena = 18 * gib;
        let cache = gib / 2;
        // **Through the road production takes**: the ask, a reading of this card, and a placer
        // bound to the same ledger — what the placer is handed is what `SplitArena::allocate` would
        // have been. The arithmetic is `tenta_placement`'s and private there, and its own tests
        // reach it directly; this is the half that is about this backend's reading and allocator.
        let ledger = crate::submit::ResidentLedger::default();
        let placed = |ask: WeightsOnCard, available: u64, for_the_cache: u64| {
            let reading = CardReading::taken_from(&ledger, available);
            let (whole, on_the_card) = ask
                .arena_now(
                    Recorded(&ledger),
                    arena,
                    &reading,
                    BudgetBaseline::for_a_test(None),
                    KvPoolSize::FitDevice,
                    CHARGE,
                    for_the_cache,
                    None,
                )
                .expect("a placement");
            assert_eq!(whole, arena, "the placer was handed another arena's size");
            on_the_card
        };

        // A card that holds the model: everything on it, and nothing about a large card changes.
        assert_eq!(
            placed(WeightsOnCard::Fit, 32 * gib, cache),
            arena,
            "a card with room for the model keeps all of it"
        );
        // A card that does not: as much as fits, less the headroom and the smallest cache.
        assert_eq!(
            placed(WeightsOnCard::Fit, 8 * gib, cache),
            8 * gib - DRIVER_HEADROOM_BYTES - cache,
            "a card that cannot hold the model holds what is left after the headroom and a cache"
        );
        // A card too small for even that: nothing on it, everything in host memory — which is the
        // case the whole mechanism exists for, and it must not underflow into a huge number.
        assert_eq!(
            placed(WeightsOnCard::Fit, cache, cache),
            0,
            "a card that cannot hold even the cache puts every weight in host memory"
        );
        assert_eq!(placed(WeightsOnCard::Fit, 0, 0), 0);

        // The two asks that are not fits ignore the card, which is what makes them comparisons.
        assert_eq!(placed(WeightsOnCard::Whole, gib, cache), arena);
        assert_eq!(placed(WeightsOnCard::AtMost(gib), 32 * gib, cache), gib);
        assert_eq!(
            placed(WeightsOnCard::AtMost(99 * gib), 32 * gib, cache),
            arena,
            "an override larger than the arena is the arena, not a promise of memory nobody asked for"
        );

        // **And through the budget**, which is what makes `--vram-budget` a smaller card for the
        // weights and not only for the pool: 30 GiB free at the baseline, 2 GiB taken since, a
        // budget of 8 GiB — so 6 GiB is what the fit divides.
        let reading = CardReading::taken_from(&ledger, 28 * gib);
        assert_eq!(
            WeightsOnCard::Fit
                .arena_now(
                    Recorded(&ledger),
                    arena,
                    &reading,
                    BudgetBaseline::for_a_test(Some(30 * gib)),
                    KvPoolSize::FitBudget(8 * gib),
                    CHARGE,
                    cache,
                    None,
                )
                .expect("a budgeted placement")
                .1,
            6 * gib - DRIVER_HEADROOM_BYTES - cache,
            "the weight fit divided the card rather than what the budget left of it"
        );
    }

    /// **A budget is the only ask measured before the weights land.**
    ///
    /// `BudgetBaseline::before_weights` had no test. Its `match` is a one-token edit —
    /// `FitBudget(_) => None` — that stops `--vram-budget` charging for what the engine allocated,
    /// which is exactly the defect the type answers with a compile error at the engine roots. A
    /// critic pointed out that making the baseline a type moved that road from a place with an
    /// adjacency guard to a place with none.
    ///
    /// The reading itself needs a card and no test here can take one. The **decision** does not,
    /// and this is it.
    #[test]
    fn a_budget_is_the_only_ask_measured_before_the_weights() {
        assert!(
            BudgetBaseline::samples(KvPoolSize::FitBudget(1)),
            "a diagnostic budget is measured from before the weights, or it charges nothing for \
             them and fits the pool to the whole card"
        );
        for unmeasured in [
            KvPoolSize::Whole,
            KvPoolSize::Positions(64),
            KvPoolSize::FitDevice,
        ] {
            assert!(
                !BudgetBaseline::samples(unmeasured),
                "{unmeasured:?} is measured before the weights, which reads the card for an ask \
                 that does not use the reading — and for `FitDevice` measures the wrong moment"
            );
        }
    }

    /// **The seam lands on a page in every one of a layer's arenas, and on the same block in both.**
    ///
    /// The alignment was per row, inside `card_half_bytes`, and the two rows of one layer do not
    /// have the same step: under `--int4-keys` a key block is 576 bytes a position over sixteen —
    /// 9 216, so `4096 / gcd(4096, 9216) = 4` — while its paired eight-bit value block is 16 384 and
    /// steps by one. Out of the same decision the key arena kept 60 blocks and the value arena 63,
    /// so blocks 60, 61 and 62 had their values in the card's memory and their keys across the bus.
    /// That is "one block at two speeds with nothing able to say which" — the thing a block boundary
    /// exists to prevent — moved from inside a half to across the pair, which is worse, because a
    /// tier that migrates blocks would plan against a count neither arena obeys.
    ///
    /// **Mutation.** Align per row again, take the first step instead of the least common multiple,
    /// or drop the alignment: this fails.
    ///
    /// **The step arithmetic moved** to `tenta_placement::seam_step`, whose own witness holds the
    /// cases that are about the arithmetic — an aligned pair, a zero-sized arena, the bound of one
    /// page. What is read here is the part that is about **this card**: the bytes its production
    /// narrow pair actually comes to, the page it aligns on, and that the decision lands on the step
    /// those two produce.
    #[test]
    fn a_seam_lands_on_a_page_in_every_arena_of_a_layer() {
        use crate::kernels::catalogue::CacheRow;
        use tenta_placement::{gcd, seam_step};
        let page = crate::memory::PAGE_BYTES;
        assert_eq!(
            page,
            CHARGE.page(),
            "this card's seam is aligned on something other than the page its memory is mapped in"
        );
        // The production narrow pair, whose two arenas disagree: 4-bit keys and 8-bit values over
        // this engine's own row, sixteen positions to a block.
        let a_block = KV_BLOCK_POSITIONS * KV_ELEMENTS;
        let keys = CacheRow::Int4Keys.bytes(a_block) as u64;
        let values = CacheRow::Fp8Values.bytes(a_block) as u64;
        assert_eq!(
            (keys, values),
            (9216, 16384),
            "the narrow pair changed shape"
        );
        assert_eq!(
            (page / gcd(page, keys), page / gcd(page, values)),
            (4, 1),
            "the two arenas of a layer no longer disagree, so this test is guarding nothing"
        );
        assert_eq!(
            seam_step(CHARGE, &[keys, values]),
            4,
            "the pair's step is not the least common multiple of the two, so one arena's seam \
             falls inside a block"
        );
        // Half precision at the same row is a whole page a block and costs nothing.
        let halves = CacheRow::Half.bytes(a_block) as u64;
        assert_eq!(seam_step(CHARGE, &[halves, halves]), 1);
        assert_eq!(
            seam_step(CHARGE, &[halves, values]),
            1,
            "a pair that is already aligned gave up blocks anyway"
        );

        // **And the decision lands on it — but only where there is a seam to land on.**
        //
        // The round-down ran unconditionally, so a card that held the whole pool gave up blocks to
        // an alignment for a boundary that does not exist: 63 blocks of the narrow pair became 60
        // and 1.17 MiB of cache crossed the bus with no `--kv-in-host` asked for, and a fitted pool
        // of one to three blocks went to zero — the whole cache in host memory on a card the fit
        // had just said could hold it. The test that stood here asserted that behaviour.
        let ledger = crate::submit::ResidentLedger::default();
        // A block costs the fit a whole granule in each arena, so the fit's answer is exact and
        // this test is about the alignment rather than about the search. The page geometry is the
        // narrow pair's, which is what `per_block` is for: the two are independent inputs.
        let a_block = 2 * DEVICE_ALLOCATION_GRANULE_BYTES;
        let per_layer =
            move |blocks: usize| Ok((blocks as u64 * a_block / 2, blocks as u64 * a_block / 2));
        let seam = |pool: usize, card: u64| {
            blocks_on_the_card(
                pool,
                Some(&CardReading::taken_from(&ledger, card)),
                BudgetBaseline::for_a_test(None),
                KvPoolSize::FitDevice,
                1,
                &[keys, values],
                &per_layer,
            )
            .expect("a seam")
            .get()
        };

        // A card that holds every block keeps every block, alignment or no alignment.
        for pool in 0..=32usize {
            assert_eq!(
                seam(pool, u64::MAX),
                pool,
                "a card with room for the whole pool gave {pool} blocks up to an alignment for a \
                 seam that does not exist"
            );
        }

        // A real seam: the card holds 63 of a thousand blocks, and the seam takes 60 — the largest
        // count both arenas can page-align. The three it gives up are the three that would
        // otherwise have had their values in the card's memory and their keys across the bus.
        let card = DRIVER_HEADROOM_BYTES + 63 * a_block;
        let kept = seam(1_000, card);
        assert_eq!(
            kept, 60,
            "the seam kept a count that is not a whole page of keys"
        );
        for bytes in [keys * kept as u64, values * kept as u64] {
            assert_eq!(
                bytes % page,
                0,
                "an arena's seam fell {} bytes into a page",
                bytes % page
            );
        }
        // **It never gives up more than the alignment costs — and at a small seam that is all of
        // it.** Below the step the only count that keeps every block whole on one side is zero, so
        // a card with room for one, two or three blocks of the narrow pair keeps none. That is
        // forced: the alternatives are a block split down the middle, or the two arenas keeping
        // different counts, both of which this engine treats as defects. It is asserted rather
        // than hidden, and it bites only where the step exceeds one, which today means only
        // `--int4-keys`.
        for blocks in 1..=3u64 {
            assert_eq!(
                seam(1_000, DRIVER_HEADROOM_BYTES + blocks * a_block),
                0,
                "a card with room for {blocks} blocks of a four-block granularity kept some of \
                 them, which means a block is split between the card and host memory"
            );
        }
        for blocks in 1..=32u64 {
            let kept = seam(1_000, DRIVER_HEADROOM_BYTES + blocks * a_block);
            assert!(
                kept as u64 <= blocks && kept as u64 + 4 > blocks,
                "a card with room for {blocks} blocks kept {kept}"
            );
            assert_eq!(
                kept % 4,
                0,
                "a kept count of {kept} is not a whole page of keys"
            );
        }

        // **A fitted ask with no reading, and an unfitted ask with one, are both refusals.** The
        // `None` arm is how "every block on the card" used to be mintable from anywhere in the
        // crate; it now has to agree with what was asked for.
        let bare = |ask, reading: Option<&CardReading<'_>>| {
            blocks_on_the_card(
                1_000,
                reading,
                BudgetBaseline::for_a_test(None),
                ask,
                1,
                &[keys, values],
                &per_layer,
            )
        };
        let reading = CardReading::taken_from(&ledger, u64::MAX);
        // **Refused by the reading's resolution, before the split** — the first of the two guards,
        // named by its own words. The split refuses the same pair in `tenta_placement` with a
        // sentence of its own, so a first guard that stopped refusing would be carried silently by
        // the second: this is what tells them apart.
        assert_eq!(
            bare(KvPoolSize::FitDevice, None)
                .expect_err("a fitted pool split itself against a card nobody read")
                .to_string(),
            "a fitted pool needs the card's own reading to know which of its blocks the card \
             holds, and was given none"
        );
        assert!(
            bare(KvPoolSize::Whole, Some(&reading)).is_err(),
            "a pool that was not fitted to the card took a reading of it anyway, which is how \
             `blocks_on_the_card(pool, None, ..)` minted a whole-pool answer beside the real one"
        );
        assert_eq!(
            bare(KvPoolSize::Whole, None)
                .expect("an ask that does not read the card")
                .get(),
            1_000,
            "an ask that names its own pool holds every block of it on the card"
        );
    }

    /// **The dense engine's constructor as it runs, read off the source**: `with_pooled_cache`'s body to the engine's
    /// build, with [`cut_dense_pool`]'s body read in where the constructor asks it, so a test of the order or the
    /// rows of the pool's cut reads the one cut both programs share.
    fn dense_constructor_with_its_pool_cut(whole: &str) -> String {
        let body = whole
            .split_once("    pub fn with_pooled_cache(")
            .expect("the dense engine's constructor")
            .1
            .split_once("        let engine = Self {")
            .expect("the constructor builds the engine")
            .0;
        let cut = whole
            .split_once("pub(crate) fn cut_dense_pool(")
            .expect("the dense pool's cut")
            .1
            .split_once("\n}\n")
            .expect("its end")
            .0;
        // **the constructor's ask, field by field** (the review of b5266a804): the cut's body read in below holds the
        // cut's own order, and this holds what the constructor hands it, so an ask of another pool, another allowance
        // or another store rule fails here
        let flat = body.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(
            flat.matches(
                "cut_dense_pool(DensePoolAsk { context, geometry, pool, started_with, cache_layers, kv_in_host, \
                 streams, budget, whole_on_one_card: stage.is_none(), rank_of_a_group: stage.as_ref().is_some_and(|cut| \
                 cut.tensor.is_some()), weights_stream: weights.tiers().first_streamed_layer().is_some(), sequences, stage_sets: None, \
                 block_offset: BlockOffset::Bits32, })?;"
            )
            .count(),
            1,
            "the dense constructor does not ask the one cut with its own pool, allowance, streams and budget"
        );
        let (before, after) = body
            .split_once("cut_dense_pool(DensePoolAsk {")
            .expect("the constructor asks the one cut");
        let body = format!("{before}cut_dense_pool(DensePoolAsk {{ /* the cut: */ {cut} {after}");
        // **and the one weight placement, read in where the constructor asks it** (both programs' constructors ask
        // it): the ask field by field, then its body
        let placement = whole
            .split_once("fn place_dense_weights(")
            .expect("the dense weights' placement")
            .1
            .split_once("\n}\n")
            .expect("its end")
            .0;
        let flat = body.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(
            flat.matches(
                "let weights = place_dense_weights(DenseWeightsAsk { context, streaming, window, bytes: placed_bytes, \
                 on_card: weights_on_card, started_with, pool, geometry, cache_layers, streams, })?;"
            )
            .count(),
            1,
            "the dense constructor does not ask the one placement with its own card, stream, window, bytes, ask, \
             baseline, pool and cache"
        );
        let (before, after) = body
            .split_once("place_dense_weights(DenseWeightsAsk {")
            .expect("the constructor asks the one placement");
        format!(
            "{before}place_dense_weights(DenseWeightsAsk {{ /* the placement: */ {placement} {after}"
        )
    }

    /// **The dense engine's weight fit sees its working set, and its pool sees the weights** —
    /// `schedule.rs`'s `the_weight_fit_sees_the_working_set_and_the_pool_sees_the_weights`, for the
    /// engine that placed no weight at all until TF-P02-068 phase C item 2.
    ///
    /// The reading refuses at the point of use when anything was allocated since it was taken
    /// ([`CardReading`]), which catches a hoisted *reading*. What it cannot catch is the *decision*
    /// moved: `arena_now` with a fresh reading of its own, placed above the working buffers where
    /// the whole arena used to be allocated, divides a card that still has the working set free,
    /// and the pool then fits into less than the fit left it. So the order is pinned here: every
    /// working allocation, then the one placement, then the pool's own reading and its decision.
    /// And the call is pinned whole: the ask the caller handed in, this card's placer and a reading
    /// taken at this line, the budget's baseline and the pool's ask (which make `--vram-budget` a
    /// smaller card rather than a smaller cache), this card's charge rule, and the smallest serving
    /// cache for this geometry's seats, layers and rows.
    ///
    /// **Mutation.** Place the weights above any working buffer or below the pool's reading, read
    /// the card a third time, hand the fit a whole-card ask, drop the budget's baseline or the
    /// pool's ask, or leave no cache: this fails.
    #[test]
    fn the_dense_weight_fit_sees_the_working_set_and_the_pool_sees_the_weights() {
        let whole =
            crate::kernels::schedule::tests::code_without_comments(include_str!("chunk.rs"));
        let body = dense_constructor_with_its_pool_cut(&whole);
        let body = body.as_str();
        let at = |needle: &str| {
            body.find(needle)
                .unwrap_or_else(|| panic!("`{needle}` is not in the dense engine's constructor"))
        };
        let last_working = [
            "MemoryBuffer::allocate(context, bytes.batch_logits",
            "MemoryBuffer::allocate(context, bytes.logits",
            "RotaryTable::allocate(",
            "Working::allocate(",
            "NormWeights::allocate(",
            "MemoryBuffer::allocate(context, bytes.token_ids",
        ]
        .map(at)
        .into_iter()
        .max()
        .expect("working allocations");
        let placed = at("Ok(WeightArena::placed(on_card.arena_now(");
        let reading = at("let reading = match BudgetBaseline::reads_the_card(pool) {");
        let pool = at("let plan = pool_blocks_of(");
        assert!(
            last_working < placed,
            "the dense weight fit is decided before the working set is on the card"
        );
        assert!(
            placed < reading && reading < pool,
            "the pool's reading of the card is taken before the weights are placed, or the pool is \
             fitted before the card is read for it"
        );
        // Every `MemoryBuffer::allocate` of the working set, and no other kind of allocation, sits
        // above the placement; below it only the table and the cache are cut.
        assert!(
            !body[placed..pool].contains("allocate("),
            "an allocation landed between the weight placement and the pool's decision"
        );
        assert_eq!(
            body.matches("CardReading::of(").count(),
            2,
            "the dense engine reads the card a different number of times than its two decisions"
        );
        assert_eq!(
            body.matches("arena_now(").count(),
            1,
            "the dense engine places its weights a different number of times than once"
        );
        // **And the ask is the caller's, by its own name.** Renaming the parameter and shadowing
        // it with a whole-card ask leaves the call text above untouched (review round 1).
        let signature = whole
            .split_once("    pub fn with_pooled_cache(")
            .expect("the dense engine's constructor")
            .1
            .split_once(") -> io::Result<Self> {")
            .expect("the constructor's signature")
            .0
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            signature,
            "weight_bytes: u64, layers: usize, extent: CacheExtent, weights_on_card: WeightsOnCard, \
             kv_in_host: u64, rms_epsilon: f32, feed_forward: usize, shape: ProgramShape, \
             streaming: Option<crate::kernels::tiers::StreamSetup>,",
            "the constructor's weight ask or host allowance is not the parameter the calls read"
        );
        assert_eq!(
            body.matches("let kv_in_host").count() + body.matches("let mut kv_in_host").count(),
            0,
            "the host allowance is rebound inside the constructor"
        );
        assert_eq!(
            body.matches("let weights_on_card").count()
                + body.matches("let mut weights_on_card").count(),
            0,
            "the weight ask is rebound inside the constructor"
        );
        let flat = body.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            flat.contains(
                "Ok(WeightArena::placed(on_card.arena_now( \
                 crate::kernels::tiers::CardWeightArenas::new(context, streaming).windowed(window), \
                 bytes, &CardReading::of(context)?, started_with, pool, CHARGE, \
                 smallest_useful_cache( geometry, FLOOR_SEATS, cache_layers, streams, \
                 CACHE_SLACK_ROWS, )?, streaming_ask.as_ref(), )?))"
            ),
            "the dense weight fit is not the call as written: the ask, this card's placer and a \
             reading taken here, the baseline, the pool's ask, this card's charge rule and the \
             smallest serving cache"
        );
    }

    /// **The dense pool and the seam through it are the mixed engine's one decision, and each cache
    /// half is cut by the one cache-half decision off that seam** (TF-P02-068 phase C item 2, slice
    /// D2).
    ///
    /// The dense constructor passed `pool_blocks_of` a literal `0` and an empty block list — "this
    /// engine does not split its cache" — and cut every half with `MemoryBuffer::allocate(..,
    /// DeviceData)`, so `--kv-in-host` had to be refused by name on a Bielik. The mixed engine's
    /// census (`schedule.rs`) pins its own call; this pins the dense one the same way, because
    /// every piece of it is a one-token edit a card run alone would not show:
    ///
    /// * the allowance handed to the decision is the constructor's own `kv_in_host` — a `0` there
    ///   puts `--kv-in-host` back on the floor in silence;
    /// * the per-block costs are both rows' bytes for one block, keys first — an empty list, or one
    ///   row twice, lets the seam fall inside a block of the other arena (`seam_step`);
    /// * the share each half is cut with is the plan's own `on_the_card()`, bound once, right after
    ///   the table, and nothing assigns to it;
    /// * each half is cut by `cache_arena` with its own row and its own bytes, and no
    ///   `MemoryBuffer::allocate` cuts a cache half any more.
    ///
    /// **Mutation.** Pass `0` or another allowance, drop or swap a block cost, bind the share from
    /// anywhere but the plan (or rebind it), hand a half the other half's row, or cut a half with
    /// `MemoryBuffer::allocate` again: this fails.
    #[test]
    fn the_dense_pool_is_split_by_the_mixed_engines_decision() {
        let whole =
            crate::kernels::schedule::tests::code_without_comments(include_str!("chunk.rs"));
        let body = dense_constructor_with_its_pool_cut(&whole);
        let body = body.as_str();
        let flat = body.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(
            flat.matches("let (key_row, value_row) = streams.dense_rows();")
                .count(),
            1,
            "the two rows are not the run's own streams' rows, named once"
        );
        assert_eq!(flat.matches("let (key_row, value_row)").count(), 1);
        assert_eq!(
            flat.matches(
                "let a_block = geometry.block_run_elements(1).map_err(io::Error::other)?;"
            )
            .count(),
            1,
            "a block's elements are not the geometry's own run of one block"
        );
        assert_eq!(flat.matches("let a_block").count(), 1);
        assert!(
            flat.contains(
                "let plan = pool_blocks_of( pool, whole_blocks, started_with, reading.as_ref(), \
                 cache_layers, kv_in_host, &[ key_row.bytes(a_block) as u64, value_row.bytes(a_block) \
                 as u64, ], block_offset, |blocks| layer_kv_bytes(geometry, blocks, streams, CACHE_SLACK_ROWS), )?;"
            ),
            "the dense pool is not decided with this constructor's host allowance and both rows' \
             block costs"
        );
        assert_eq!(
            flat.matches("let blocks_on_the_card = plan.on_the_card();")
                .count(),
            1,
            "the share the halves are cut with is not the plan's own"
        );
        assert_eq!(flat.matches("blocks_on_the_card =").count(), 1);
        assert_eq!(flat.matches("on_the_card()").count(), 1);
        let table = flat
            .find("let map = BlockTable::pooled(geometry, pool_blocks).map_err(io::Error::other)?;")
            .expect("the table");
        let share = flat.find("let blocks_on_the_card").expect("the share");
        assert!(
            share > table
                && flat[table..share].matches("let ").count() == 1
                && flat[table..share].matches(';').count() == 1,
            "something stands between the table and the share"
        );
        assert!(
            flat.contains(
                "for (cut, row, bytes) in [ (&mut key_cache, key_row, key_cache_bytes), (&mut \
                 value_cache, value_row, value_cache_bytes), ] {"
            ),
            "a cache half is not cut with its own row and its own bytes"
        );
        let halves = &flat[flat
            .find("let (key_cache_bytes, value_cache_bytes)")
            .expect("the halves' sizes")..];
        assert!(
            !halves.contains("MemoryBuffer::allocate("),
            "a cache half is cut as a whole card buffer again, which no seam can split"
        );
        assert!(
            whole.contains("    key_cache: Vec<CacheArena>,\n    value_cache: Vec<CacheArena>,"),
            "the engine holds its cache halves as something other than cache arenas"
        );
    }

    /// **A row read through the arena is the halves the word-at-a-time read produced, in order,
    /// and the whole row** (slice D2): `read_cache_row` and `scan_cache` read the cache a `u32` at a
    /// time through `MemoryBuffer::read_u32_volatile`, taking each word's low half before its high
    /// half. They copy the row through `SplitArena::read` now, which finds the piece a row is in,
    /// and `halves_of` decodes it; this is the old decoding written out beside it.
    ///
    /// **Mutation.** Decode big-endian, swap a word's halves, or drop half the row: this fails (the
    /// last does not compile: the row is a fixed-width array).
    #[test]
    fn a_row_read_through_the_arena_is_the_halves_the_words_held() {
        let mut raw = [0u8; KV_ELEMENTS * 2];
        for (at, byte) in raw.iter_mut().enumerate() {
            *byte = (at * 37 % 251) as u8;
        }
        let mut words = Vec::with_capacity(KV_ELEMENTS);
        for pair in 0..KV_ELEMENTS / 2 {
            let word = u32::from_le_bytes([
                raw[pair * 4],
                raw[pair * 4 + 1],
                raw[pair * 4 + 2],
                raw[pair * 4 + 3],
            ]);
            words.extend([word as u16, (word >> 16) as u16]);
        }
        assert_eq!(halves_of(&raw), words);
        assert_eq!(halves_of(&raw).len(), KV_ELEMENTS);
    }

    /// **Each host-side row accessor reaches the arena at the row the map names, once, and the
    /// plan and the pool are read off both halves of the cache** (slice D2).
    ///
    /// The three accessors take a [`RowOffset`] whose one way out is `at()`; the census counts
    /// the three uses as written, so `buffer.write(0, &raw)` — every seat's diagnostic write at the
    /// start of the layer — is a difference here and not only a clippy warning. And the report
    /// and the pool are handed both halves, in order: `&[&self.key_cache, &self.key_cache]` put
    /// the key arenas' seams where the value arenas' go, with every suite green, in both engines.
    ///
    /// **Mutation.** Write or read a row at any offset but the map's, hand the report or the pool
    /// one half twice, or cut a half in a loop body that rebinds its row or its bytes: this fails.
    #[test]
    fn the_host_side_rows_and_the_report_read_the_arenas_they_name() {
        let whole =
            crate::kernels::schedule::tests::code_without_comments(include_str!("chunk.rs"));
        let production = whole
            .split_once(concat!("\n#[cfg(", "test)]\npub(crate) mod tests {"))
            .expect("this file ends in a test module")
            .0;
        let flat = production.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(flat.matches("base.at()").count(), 3);
        assert_eq!(flat.matches("half_row(buffer, base.at())").count(), 2);
        assert_eq!(
            flat.matches("buffer.write(base.at() as u64, &raw)").count(),
            1
        );
        assert_eq!(
            flat.matches("&[&self.key_cache, &self.value_cache],")
                .count(),
            1,
            "the dense plan is not read off both halves of its cache, keys then values"
        );
        assert_eq!(
            flat.matches(
                "self.key_cache .iter() .chain(&self.value_cache) .map(CacheArena::size) .sum(),"
            )
            .count(),
            1,
            "the dense pool's bytes are not both halves' arenas"
        );
        let mixed =
            crate::kernels::schedule::tests::code_without_comments(include_str!("schedule.rs"))
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
        assert_eq!(
            mixed
                .matches("&[&self.working.keys, &self.working.values],")
                .count(),
            1,
            "the mixed plan is not read off both halves of its cache, keys then values"
        );
        assert_eq!(
            mixed
                .matches(
                    "self.one_budget_mapped().unwrap_or_else(|| { self.working .keys .iter() \
                     .chain(&self.working.values) .map(CacheArena::size) .sum() }),"
                )
                .count(),
            1,
            "the mixed pool's bytes are not both halves' arenas"
        );
        // **The dense half loop's body is the one statement it was written as.** A `let row =
        // key_row;` above it rebinds the row the header pins and cuts the value arenas at the key
        // row's seam (review round 1).
        let body = flat
            .split_once(
                "for (cut, row, bytes) in [ (&mut key_cache, key_row, key_cache_bytes), (&mut \
                 value_cache, value_row, value_cache_bytes), ] {",
            )
            .expect("the half loop")
            .1;
        let body = body.trim_start();
        assert!(
            body.starts_with(
                "cut.push( cache_arena(context, row, geometry, &map, blocks_on_the_card, bytes).map_err("
            ),
            "the half loop's body is not the one push it was written as: {}",
            &body[..body.len().min(200)]
        );
        let body = &body[..body.find("} }").expect("the loops close")];
        assert_eq!(
            body.matches(';').count(),
            1,
            "a statement stands in the half loop beside its push"
        );
    }

    /// **A reading of the card taken before an allocation is refused where a decision uses it.**
    ///
    /// The mechanism that replaces a lexical census for the two orderings `TF-P02-068` rests on.
    /// Both were guarded by `source.find` over five needles, and both fell to the same ordinary
    /// refactor: hoist the card reading one statement, store it in a local, use it where it was
    /// used before. Every suite green, twice, and the engine back to dividing a number that was
    /// true before the working set — or before eighteen gibibytes of weights — landed on the card.
    ///
    /// A needle can say where a call is written. It cannot say where a number came from. This can:
    /// the reading records [`crate::submit::ResidentLedger::changes`] and compares it at the point
    /// the number is consumed, so the hoist is refused by the engine rather than by a test.
    ///
    /// **Mutation.** Take the count before the reading instead of after, compare with `>=` instead
    /// of `==`, or return the bytes without comparing at all: this fails.
    #[test]
    fn a_stale_reading_of_the_card_is_refused() {
        use crate::memory::MemoryKind;
        let ledger = crate::submit::ResidentLedger::default();
        let card = 8 * 1024 * 1024 * 1024;
        let reading = CardReading::taken_from(&ledger, card);
        assert_eq!(
            reading.available().expect("nothing has moved"),
            card,
            "a reading nothing has invalidated is the number that was read"
        );

        // One allocation — the working set, the weight arena, a single cache buffer, any of them —
        // and the reading is about a card that no longer exists.
        ledger.took(MemoryKind::DeviceData, 4 * 1024 * 1024 * 1024);
        let refusal = reading
            .available()
            .expect_err("a reading taken before an allocation is not a reading of the card now")
            .to_string();
        assert!(
            refusal.contains("1 allocations ago"),
            "the refusal does not say how stale the reading is: {refusal}"
        );

        // **A release counts too**, not only an allocation: a card that was given memory back is as
        // different from the reading as one that was taken from.
        let later = CardReading::taken_from(&ledger, card);
        ledger.gave_back(MemoryKind::DeviceData, 1024);
        assert!(
            later.available().is_err(),
            "a buffer released after the reading left it current"
        );

        // **And the two decisions refuse rather than deciding.** This is the whole point: the
        // engine stops, on any card, in any run, instead of quietly fitting itself to a card that
        // has since been spent.
        let stale = CardReading::taken_from(&ledger, card);
        ledger.took(MemoryKind::DeviceData, 1);
        // Through `tenta_placement`'s decision, which asks the reading through the one trait it
        // has and is handed a placer that would record anything it was given.
        let weights = WeightsOnCard::Fit
            .arena_now(
                Recorded(&ledger),
                18 << 30,
                &stale,
                BudgetBaseline::for_a_test(None),
                KvPoolSize::FitDevice,
                CHARGE,
                0,
                None,
            )
            .expect_err("the weight fit divided a stale reading of the card")
            .to_string();
        assert!(
            weights.contains("allocations ago"),
            "the weight fit refused a stale reading with something other than the reading's own \
             refusal: {weights}"
        );
        let per_layer = |blocks: usize| Ok(((blocks as u64) << 20, (blocks as u64) << 20));
        assert!(
            pool_blocks_of(
                KvPoolSize::FitDevice,
                1_000,
                BudgetBaseline::for_a_test(None),
                Some(&stale),
                4,
                0,
                &[],
                BlockOffset::Bits32,
                per_layer,
            )
            .is_err(),
            "the pool fitted itself to a stale reading of the card"
        );
        // **The third decision, which this test named and did not cover.** It said "the two
        // decisions refuse rather than deciding" while `blocks_on_the_card` — the split between the
        // card and host memory — read through `CardReading::memory()`, the accessor whose own doc
        // says no freshness is claimed. Swapping `available()?` for `memory().available()` there
        // passed all 228.
        assert!(
            blocks_on_the_card(
                1_000,
                Some(&stale),
                BudgetBaseline::for_a_test(None),
                KvPoolSize::FitDevice,
                4,
                &[crate::memory::PAGE_BYTES],
                &per_layer,
            )
            .is_err(),
            "the split between the card and host memory divided a stale reading of the card"
        );

        // **And it fails closed.** `unwrap_or(pool_blocks)` answered "every block on the card" when
        // the arithmetic refused — the wrong direction for a memory placement to guess in, and
        // untested until an arithmetic refusal was fed to it.
        let ledger = crate::submit::ResidentLedger::default();
        let refused = blocks_on_the_card(
            1_000,
            Some(&CardReading::taken_from(&ledger, u64::MAX)),
            BudgetBaseline::for_a_test(None),
            KvPoolSize::FitDevice,
            4,
            &[crate::memory::PAGE_BYTES],
            &|_| Err(io::Error::other("a block of no known size")),
        );
        assert!(
            refused.is_err(),
            "an arithmetic refusal put every block of the pool on the card instead of stopping"
        );
    }

    /// **A weight placement decided against one context's reading is refused by another's
    /// allocator.**
    ///
    /// A reading's freshness is measured against the ledger of the context it was taken through,
    /// so a decision divided against context A's reading and allocated through context B spends
    /// memory whose ledger the reading never watched — an allocation on B between the two would
    /// not make it stale. `CardArenas::reads` compares the reading's ledger with its context's;
    /// the test placer compares the same way against a ledger it owns, and a reading of another
    /// ledger is refused before anything is placed. (`CardArenas`'s own body needs a card and is
    /// pinned by `a_decision_is_placed_by_this_backends_own_allocator`.)
    ///
    /// **Mutation.** Drop the device check in `tenta_placement`, or answer `reads` with `true`:
    /// this fails.
    #[test]
    fn a_weight_placement_is_refused_by_another_contexts_allocator() {
        let here = crate::submit::ResidentLedger::default();
        let there = crate::submit::ResidentLedger::default();
        let reading = CardReading::taken_from(&there, 32 << 30);
        let refused = WeightsOnCard::Fit
            .arena_now(
                Recorded(&here),
                18 << 30,
                &reading,
                BudgetBaseline::for_a_test(None),
                KvPoolSize::FitDevice,
                CHARGE,
                0,
                None,
            )
            .expect_err("a decision read off one context was placed through another")
            .to_string();
        assert!(
            refused.contains("allocator of another"),
            "the refusal does not say what was wrong: {refused}"
        );
        assert_eq!(
            WeightsOnCard::Fit
                .arena_now(
                    Recorded(&there),
                    18 << 30,
                    &reading,
                    BudgetBaseline::for_a_test(None),
                    KvPoolSize::FitDevice,
                    CHARGE,
                    0,
                    None,
                )
                .expect("the same reading, through its own context's allocator"),
            (18 << 30, 18 << 30)
        );
    }

    /// **Every ask is cut from what was asked for** — the four arms of the pool decision, with no
    /// card.
    ///
    /// They stood inline in each engine and what guarded them was a source census counting the
    /// identifier `pool_blocks`. A critic left the census at its number and rewrote the `FitDevice`
    /// arm to `whole_blocks.min(fitted.max(whole_blocks))` — computing the fit, mentioning it,
    /// discarding it — and both engines cut the whole product with every suite green. A census is
    /// upstream of the value it means to guard; this is the value.
    ///
    /// **Named as three comments in the two engines already named it.** They pointed at
    /// `a_pool_is_cut_from_what_was_asked_for` while the coverage sat inside
    /// `a_pool_fitted_to_the_card_is_the_largest_that_fits`, so the test they cite existed nowhere
    /// — a reader following the comment found nothing and would reasonably conclude the claim was
    /// empty.
    #[test]
    fn a_pool_is_cut_from_what_was_asked_for() {
        let layers = 4;
        let per_layer = |blocks: usize| -> io::Result<(u64, u64)> {
            let half = (blocks as u64) * 1_048_576;
            Ok((half, half))
        };
        // Named, because a bare literal beside a bound reads as a capacity to
        // `capacity_has_one_source`, and it is right that it should.
        let product = 1_000;
        // **A ledger the test owns**, so a reading can be built without a card. Nothing moves it
        // here, so every reading stays current; `a_stale_reading_of_the_card_is_refused` is where
        // moving it is the point.
        let ledger = crate::submit::ResidentLedger::default();
        let ask = |pool, started, now: Option<u64>| {
            let reading = now.map(|available| CardReading::taken_from(&ledger, available));
            pool_blocks_of(
                pool,
                product,
                BudgetBaseline::for_a_test(started),
                reading.as_ref(),
                layers,
                0,
                &[],
                BlockOffset::Bits32,
                per_layer,
            )
            .map(|plan| (plan.blocks(), plan.fitted_to()))
        };
        // **And the same ask with host memory behind it**, which is what lets a pool be deeper than
        // the card: `TF-P02-068` step five. The allowance is added to what the card has, so the fit
        // searches over a larger budget and answers more blocks.
        let across = |pool, started, now: Option<u64>, in_host| {
            let reading = now.map(|available| CardReading::taken_from(&ledger, available));
            pool_blocks_of(
                pool,
                product,
                BudgetBaseline::for_a_test(started),
                reading.as_ref(),
                layers,
                in_host,
                &[],
                BlockOffset::Bits32,
                per_layer,
            )
            .map(|plan| (plan.blocks(), plan.fitted_to()))
        };
        assert_eq!(
            ask(KvPoolSize::Whole, None, None).expect("a whole pool"),
            (product, None),
            "`Whole` is every block of every region and looks at no card"
        );
        assert_eq!(
            ask(KvPoolSize::Positions(320), None, None).expect("a declared pool"),
            (320 / KV_BLOCK_POSITIONS, None),
            "a declared pool is the operator's positions in blocks and looks at no card"
        );
        // A card whose free memory, less the headroom, holds far fewer than the product's
        // thousand blocks: the fit has to land under the product, not on it. Four times the
        // headroom, so that three quarters of it is still above the headroom and the budget
        // below is a fit rather than a refusal.
        let card = DRIVER_HEADROOM_BYTES * 4;
        let (fitted, charged) = ask(KvPoolSize::FitDevice, None, Some(card)).expect("a fit");
        // **The largest that fits, by arithmetic** — not `> 0 && < product`, which is a band
        // this test sat in the middle of. Dropping the layer count to one fits four times as
        // many blocks and satisfied it, in a test called "the largest that fits"; so did the
        // mixed engine's call passing `1` for `attention_layers`.
        let a_block = 2 * 1_048_576 * (layers as u64);
        assert_eq!(
            fitted,
            ((card - DRIVER_HEADROOM_BYTES) / a_block) as usize,
            "the fit is the largest pool whose halves fit in what the card has left, less the \
             headroom"
        );
        assert!(
            fitted < product,
            "and it is under the whole product, which is the case a fit is for"
        );
        assert_eq!(
            charged,
            Some(card),
            "the fit reports what it was made against"
        );
        // **The baseline and the reading now are different numbers**, which is what makes the
        // charge visible. This passed the same value for both, so a critic transposed the two
        // arguments of `budgeted_available` and nothing noticed.
        let budget = card / 4 * 3;
        let now = card - card / 8;
        let (budgeted, against) =
            ask(KvPoolSize::FitBudget(budget), Some(card), Some(now)).expect("a budget");
        assert_eq!(
            against,
            Some(budget - card / 8),
            "a budget is charged what this process took since the baseline"
        );
        assert_eq!(
            budgeted,
            ((budget - card / 8 - DRIVER_HEADROOM_BYTES) / a_block) as usize,
            "and the blocks are the largest that fit in what the budget has left"
        );
        assert!(
            budgeted < fitted,
            "a budget below the card fits fewer blocks than the card"
        );
        // **A budget larger than the card is bounded by the card.** Worth its own case: an
        // operator can name `--vram-budget 40GiB` on a 32 GiB card, and the pool must still be
        // cut for what the card has.
        let (over, against) = ask(KvPoolSize::FitBudget(card * 2), Some(card), Some(now))
            .expect("a budget larger than the card");
        assert_eq!(
            against,
            Some(now),
            "a budget of twice the card is still bounded by what the card has left"
        );
        assert_eq!(
            over,
            ((now - DRIVER_HEADROOM_BYTES) / a_block) as usize,
            "and the blocks are what that reading holds, not what the budget names"
        );

        // **A pool deeper than the card**, which is what step five is for: the allowance is added
        // to what the card has, so the same card answers more blocks and a window it could not
        // hold becomes one it can serve. The low blocks stay in the card's own memory.
        let (on_card_only, _) = ask(KvPoolSize::FitDevice, None, Some(card)).expect("a fit");
        let (across_the_bus, _) = across(KvPoolSize::FitDevice, None, Some(card), 400 * a_block)
            .expect("a fit with host memory behind it");
        assert!(
            across_the_bus > on_card_only,
            "host memory did not deepen the pool: {across_the_bus} against {on_card_only}"
        );
        // **The blocks that stay on the card are the ones that would have fitted with no allowance
        // at all** — the same budget, the same headroom, the same granule. This asserted the same
        // thing against a `blocks_on_the_card` that subtracted neither the headroom nor the
        // granule, so it passed by feeding the *reduced* card in on one side of an equality whose
        // other side reduced it again. On the card that showed up as the on-card half of a tiered
        // pool spending `fitted_to` **exactly**, to the byte.
        // A page-aligned block in both arenas, so this fixture's seam step is one and the counts
        // below are the fit's own answer. `a_seam_lands_on_a_page_in_every_arena_of_a_layer` is
        // where a step above one is the point.
        let a_page_aligned_block = [crate::memory::PAGE_BYTES, crate::memory::PAGE_BYTES];
        let seam = |blocks: usize, available: u64| {
            blocks_on_the_card(
                blocks,
                Some(&CardReading::taken_from(&ledger, available)),
                BudgetBaseline::for_a_test(None),
                KvPoolSize::FitDevice,
                layers,
                &a_page_aligned_block,
                &per_layer,
            )
            .map(CardBlocks::get)
        };
        assert_eq!(
            seam(across_the_bus, card).expect("a seam"),
            on_card_only,
            "the blocks that stay in the card's memory are the ones that would have fitted there \
             anyway; the rest are what the allowance bought"
        );
        assert_eq!(
            seam(across_the_bus, u64::MAX).expect("a seam"),
            across_the_bus,
            "a card with room for all of them keeps all of them"
        );
        assert_eq!(
            seam(across_the_bus, 0).expect("a seam"),
            0,
            "and a card with room for none of them keeps none"
        );
        // **And the headroom survives the split.** A card holding exactly one block's worth beyond
        // the headroom keeps one block, not the two the raw reading would have paid for.
        // A block costs the driver two granules a layer — one for each half — so this is one
        // block's worth above the headroom and no more.
        let a_charged_block = 2 * DEVICE_ALLOCATION_GRANULE_BYTES * layers as u64;
        assert!(
            seam(across_the_bus, DRIVER_HEADROOM_BYTES + a_charged_block).expect("a seam") > 0,
            "a card with the headroom and a block's worth over it kept no block at all"
        );
        assert_eq!(
            seam(across_the_bus, a_charged_block).expect("a seam"),
            0,
            "a card holding one block's worth and nothing over kept a block anyway: the headroom \
             is not being subtracted"
        );
        // A fitted ask with no reading is a refusal, not a silent whole pool.
        ask(KvPoolSize::FitDevice, None, None).expect_err("a fit with no card reading");
    }

    /// **The pooled block table is wired, and no second road to a region came back.**
    ///
    /// This test spent a day as its own opposite. It read "this engine may not take a pooled block
    /// table while any dispatch folds the region into a pointer", and listed the roads that still
    /// did **with their counts**, so that a partial repair would be visible — a presence check
    /// cannot tell "one of two closed" from "neither closed".
    ///
    /// They are all closed now, each by its own test: `move_prefix` and `graft_span` through
    /// `BlockTable::runs`, pinned against the linear arithmetic they replaced and on the dispatches
    /// they emit; `cache_spans` deleted with its last caller; `scan_cache` and `cache_row_base` —
    /// and `read_cache_row`/`write_cache_row` through it — through
    /// `BlockTable::position_elements`; the dispatches through `row_for`, which maps before it
    /// answers.
    ///
    /// So the assertion turns over: the constructor **is** pooled, and none of the roads has come
    /// back. The names stay because a road returning is how this breaks — and because the first
    /// version of the list was wrong twice: wrong about `.offset(` standing three times, having
    /// counted a mention inside a comment, and wrong about being complete at all. A critic
    /// enumerated and found two dispatches it had missed, after a 3/3 seat run that never executed
    /// them.
    ///
    /// **Mutation.** Put `BlockTable::identity` back in the constructor: this fails. Route any
    /// caller back through the region's linear base: this fails and names the shape.
    #[test]
    fn the_pooled_block_table_is_wired_and_no_second_road_came_back() {
        // The production half only: this test module names the same strings in its own assertions,
        // and a test that found itself would be answering its own question.
        //
        // **Stripped before the split, and the boundary checked for uniqueness** — the order
        // `schedule.rs`'s census spends a paragraph on and this one did the other way round until a
        // critic put the two side by side. Splitting raw text lets a block comment carrying the
        // marker move the boundary, and every `count == 0` assertion below gets *weaker* when the
        // boundary moves up. Blanked comments make a commented-out marker whitespace before the
        // split ever looks for it, and a second marker is a failure rather than a new boundary.
        let whole =
            crate::kernels::schedule::tests::code_without_comments(include_str!("chunk.rs"));
        assert_eq!(
            whole
                .matches(concat!("\n#[cfg(", "test)]\npub(crate) mod tests {"))
                .count(),
            1,
            "the test-module marker appears more than once once comments are stripped, so the \
             boundary this census reads can be moved by whatever added the second one"
        );
        let source = whole
            .split_once(concat!("\n#[cfg(", "test)]\npub(crate) mod tests {"))
            .expect("this file ends in a test module")
            .0
            .to_owned();
        assert!(
            source.contains("BlockTable::pooled("),
            "this engine went back to the identity table"
        );
        // **The allocation reads the table, and no `let` stands between the two.**
        //
        // These bytes were cut from `pool_blocks`, the local the fit produced — one count until
        // somebody writes `pool_blocks / 2` or `whole_blocks` on that line, and a critic wrote both
        // with all 215 tests green. The mixed engine had this closed by taking the table; the
        // commit that closed it said this engine was covered too, and it was not.
        //
        // The shadow is the other half. A critic defeated the assertion above by writing
        // `let pool_blocks = whole_blocks;` two lines before the constructor: the string it greps
        // for still matched while the engine cut the whole product. The binding a shadow needs does
        // not exist in this file, and this says so rather than trusting that it stays that way.
        assert!(
            source.contains("layer_kv_bytes_of(&map, streams, CACHE_SLACK_ROWS)?;"),
            "the cache buffers stopped being cut for the blocks the table can hand out"
        );
        // Adjacency, for the reason the mixed engine's census gives: an identifier count is a
        // global budget any legitimate mention can be traded against, and it fires on a rename
        // while missing the shadow it names.
        // The text between the decision and the table, which has to hold no binding at all. A
        // literal newline-and-indentation match would say the same thing and break on every
        // reformatting; what matters is that nothing is introduced in the gap.
        // **The gap starts at the binding, not at the call**, and nothing in it may touch the
        // count. Anchored at `pool_blocks_of(` this missed two things a critic wrote: the binding
        // itself made `mut` and then reassigned in the gap — a reassignment needs no `let`, so the
        // count of `let ` never moved — and a shadow placed *above* the call, where the gap did not
        // reach. `let started_with = None;` one line before the sampling turned `--vram-budget`
        // into a fit to the whole card, silently.
        //
        // The binding is spelled out, so `mut` does not compile past this; the gap is measured from
        // it, so anything between the binding and the table is inside; and an assignment to the
        // name is refused outright. What is left above the binding is the baseline, which is a type
        // only the card can produce (`chunk::BudgetBaseline`) rather than an `Option` a `let` can
        // redefine.
        let binding = "let (pool_blocks, fitted_to) = ";
        let decided = source
            .rfind(binding)
            .expect("this engine binds its pool from `pool_blocks_of` and nothing else");
        let cut = source
            .find("BlockTable::pooled(geometry, pool_blocks)")
            .expect("this engine cuts its table for that pool");
        assert!(decided < cut, "the pool is cut before it is decided");
        let between = &source[decided + binding.len()..cut];
        assert!(
            !between.contains("pool_blocks ="),
            "the pool's count is assigned to between the decision and the table: {between}"
        );
        // One binding in the gap, and it is `let map =` immediately before the table. A second is a
        // shadow, whatever its spelling — tuple pattern, slice pattern or plain `let`.
        assert_eq!(
            between.matches("let ").count(),
            1,
            "a binding stands between `pool_blocks_of` and the table it is cut for, which is where \
             every shadow this file has seen was written: {between}"
        );
        assert_eq!(
            source.matches("pool_blocks_of(").count(),
            3,
            "the pool's count comes from one place — the wrapper's declaration, its one delegation to \
             `tenta_placement`, and this engine's one call to it"
        );
        // The allocation's two sizes are bound once. A second `let` of the same pair — the shape a
        // critic used, `(key_cache_bytes / 2, value_cache_bytes / 2)` — is a second road.
        assert_eq!(
            source
                .matches("let (key_cache_bytes, value_cache_bytes)")
                .count(),
            1,
            "the cache halves are bound more than once, so what is allocated is not what \
             `layer_kv_bytes_of` returned"
        );
        // And this engine's fit charges this engine's slack, at the use and not only where it is
        // declared.
        assert!(
            source.contains("layer_kv_bytes(geometry, blocks, streams, CACHE_SLACK_ROWS)"),
            "the fit stopped charging the slack this engine allocates with"
        );
        // This engine's slack, counted for the same reason and with the same scope: the pool fit,
        // the allocation, the weight fit's smallest cache, and the declaration.
        assert_eq!(
            source.matches("CACHE_SLACK_ROWS").count(),
            6,
            "this engine's slack is declared once and read five times — by the pool fit, by the \
             allocation, by the smallest cache its weight fit leaves, and by the one byte budget's \
             range and its floor (`DENSE_SLACK_BLOCKS`, `dense_budget_blocks`) (TF-P02-068 phase C \
             item 2; `the_dense_weight_fit_sees_the_working_set_and_the_pool_sees_the_weights` pins that \
             call whole). `smallest_useful_cache` takes its caller's slack: it was once named as a \
             reader of this constant while it read none, when the mixed engine's sixteen was found \
             being charged as eight"
        );
        // This engine's slack is a value, not a spelling: `= 0` deletes the headroom the flash
        // attention reads into without changing any string a `contains` would notice.
        assert_eq!(
            super::CACHE_SLACK_ROWS,
            8,
            "this engine's cache buffers carry eight rows past the pool's last block"
        );
        // **The two copies claim what they are about to copy, and there is one expression of it.**
        //
        // This was a count of the call text. A critic kept the call and changed its argument —
        // `Claim::graft(0, positions)` — which is a different string, so the count still stood at
        // one, and the graft went back to claiming its own length instead of the end of where it
        // lands. `Claim::over` takes the range instead, and
        // [`NativePrefillEngine::claim_runs`] is handed that range **by value** and uses it for the
        // claim and for the copy, so the two cannot be given different numbers.
        //
        // What is counted now is that the range reaches the copy through that one function. A
        // caller that goes round it — asking `runs` directly, as both of these did before — is a
        // caller whose claim and landing are two expressions again.
        assert_eq!(
            source.matches("self.claim_runs(").count(),
            3,
            "the prefix copy, the graft and the transfer import (ABI 28) are the three callers that \
             claim a range and then copy it; a fourth, or a missing one, means a copy is \
             addressing blocks it never claimed"
        );
        // **And each of the two calls carries its own two numbers.** A text pin, so it catches a
        // substitution and not a deadening: replacing `direction` with `PrefixDirection::Out` here
        // stops a restore claiming what it writes — the defect the pooled table found first, as
        // `PositionOutsideCache { position: 64, positions: 0 }` — and no test in this crate sees
        // it, because seeing it needs a region and a region needs a card. `examples/prefix-movement`
        // is what sees it.
        for (call, what) in [
            (
                "self.claim_runs(0, positions, direction)",
                "a prefix copy claims what it writes when it is a restore, and nothing when it is \
                 a capture",
            ),
            (
                "self.claim_runs(now_at, positions, PrefixDirection::In)",
                "a graft writes where it lands, so it claims the end of where it lands",
            ),
        ] {
            assert_eq!(
                source.matches(call).count(),
                1,
                "`{call}` is not made where it should be — {what}"
            );
        }
        // **And the pairing itself is not written in this file at all.** It used to be two lines
        // here — a claim over a range, and `runs` over the same range — and a critic changed one of
        // them each way round: the claim to `0..blocks.len()`, and then, when that was answered,
        // the *copy* to `0..blocks.len()` beside a correct claim. Both left one hundred and ninety
        // tests green. `BlockTable::claim_runs` takes the range once and does both, where
        // `a_claim_covers_exactly_the_blocks_it_answers_with` reads back what the region holds and
        // what the runs name and fails if they disagree — a value check, in the crate that owns the
        // map. What is pinned here is only that this file goes through it.
        assert_eq!(
            source.matches(".runs(self.active_sequence").count(),
            0,
            "a copy asks the map for its runs beside its claim instead of through \
             `BlockTable::claim_runs`, which is how the two came to be different expressions"
        );
        assert_eq!(
            source
                .matches(
                    "let region = self.active_sequence.index();\n        let (mapped, runs) = self\n            \
                     .table_mut()?\n            .claim_runs(region, blocks, claims(direction))"
                )
                .count(),
            1,
            "the one call that pairs a claim with a copy is gone, or is passing a seat, a range or a \
             direction it was not given"
        );

        // **The engine's own wires, each pinned by its exact text.**
        //
        // None of these can be reached without a card, and every one of them was mutated green: the
        // graft's origin dropped so every graft lands at its region's beginning; the seat of the
        // host row reader replaced, so every seat reads seat zero's; the NaN scan pointed back at
        // region zero, which is the state its own comment records as the defect this card began
        // with; and the rotary turn widened from its run to the whole span, which under a pool
        // rotates another region's block. Text is what there is for these, and saying so is the
        // point — the value tests behind them (`graft_block_range`, `cache_row_base`,
        // `graft_copy_targets`) are all green under every one of these mutations, because what
        // moved is the argument, not the rule.
        for (wire, what) in [
            (
                "graft_block_range(now_at, positions, self.geometry.block_positions())",
                "a copy claims and copies the blocks under the positions it was given, not the \
                 ones at its region's beginning",
            ),
            (
                "cache_row_base(self.table()?, region, index)",
                "a host row read or write addresses the seat it was asked for",
            ),
            (
                "    pub const fn sequence(&self) -> Seat {\n        self.active_sequence\n    }",
                "the seat accessor answers the seat it is on. Both prompt-chunk stages and both \
                 narrowing sites read it, so `self.active_sequence * 0` sends all four to region \
                 zero — and it cannot be value-tested, because there is no engine without a card",
            ),
            (
                "self.cache_row_base(self.active_sequence.index(), index)",
                "the NaN scan reads the selected seat, not region zero",
            ),
            (
                "self.row_for(seat, through)?.argument(40),",
                "the key/value append reads the row from slot forty. `RowVa` stops arithmetic on \
                 the address; the **slot** is still a number, and moving it puts the row where the \
                 kernel does not look",
            ),
            (
                "self.row_for(seat, through)?.argument(56),",
                "and the attention stage reads it from slot fifty-six",
            ),
            (
                "    fn row_for(&mut self, seat: Seat, claim: Claim) -> io::Result<RowVa> {\n        let region = seat.index();",
                "`row_for` hands the cache crate the seat it was given. This is the one place a `Seat` \
                 becomes the number `BlockTable` takes, and a critic wrote `seat.index() * 0` on it: \
                 every dispatch then addressed seat zero's row. A text pin, because the cache crate \
                 takes a `usize` and no type crosses that boundary",
            ),
            (
                "if !now_at.is_multiple_of(self.geometry.block_positions()) {",
                "a graft lands on a block boundary. `graft_block_range` names this as its own \
                 precondition — it divides and floors — so without it a span lands on an earlier \
                 block and overwrites live positions",
            ),
            (
                "if !needed.fits(host.size()) {",
                "the host buffer is long enough for the prefix. Without it a capture writes past \
                 the end of the caller's buffer — and `needed` is a `PrefixBytes`, so the rebind \
                 that shrank it by a factor of forty is now a type error rather than a token",
            ),
            (
                "if bytes.len() != (key_bytes + value_bytes) * self.key_cache.len() {",
                "a span's bytes are the size its positions and layers occupy. Without it the copy \
                 plan reads past the end of the staging allocation",
            ),
            (
                "if let Some(mapped) = mapped {",
                "the copy path sends the row it just claimed. This is the `if false` / `.filter()` \
                 class the file records as having been defeated twice, and it had no pin here at \
                 all: `examples/row-upload` is what sees it, and only on a card",
            ),
            (
                "target.positions,",
                "a graft's rotary turn covers its own run, not the whole span",
            ),
        ] {
            assert!(
                source.contains(wire),
                "`{wire}` is gone — {what}. Nothing in this crate can see that: it needs a card"
            );
        }

        // **The seat every claim is made for.** No test in this crate can see it — a critic wrote
        // `let region = 0;` inside `row_for` and `let region = 0;` in `write_step_positions`, and
        // both passed all one hundred and ninety tests while every seat read seat zero's row. That
        // is the historical defect this whole card began with, and it is caught by exactly one
        // thing: three concurrent requests over HTTP answering three different things. Pinned as
        // text because text is what there is, and recorded as such.
        assert!(
            source.contains("let seat = Seat::of_stream(stream);"),
            "a batched step no longer takes the row of the stream that is stepping. A seat reading \
             another seat's row answers out of another request's cache, and only the concurrent \
             seat probe sees it"
        );
        // The two prompt-chunk stages take the seat they are handed and nothing else, and there
        // are two of them: the key/value append and the attention. Their ordinary entries hand them
        // the selected seat; a packed prompt pass (TF-P02-100) hands each its run's seat.
        assert_eq!(
            source.matches("self.row_for(seat, through)").count(),
            2,
            "a prompt-chunk stage stopped taking its seat's row, or a third one appeared"
        );
        assert_eq!(
            source.matches("_stage_for(self.sequence(), ").count(),
            2,
            "a prompt-chunk stage's ordinary entry stopped handing it the selected seat"
        );
        // **And every road to a row goes through one of those, or through `BlockTable::claim_runs`.**
        // The fourth is `ready_rows`, the prologue of a pass on a pool with a host store: it maps
        // the reach the pass's own stages claim, right after that seat's room was made. A fifth
        // `row_for` caller with a hand-made claim is a claim nothing counts.
        assert_eq!(
            source.matches("self.row_for(").count(),
            4,
            "there are four places a row is asked for — the batched step, the two prompt-chunk \
             stages and the prologue of a pass on a pool with a host store. A fifth is a claim no \
             rule here names"
        );
        assert!(
            source.contains("self.row_for(seat, Claim::stage(base, reach.saturating_sub(base)))"),
            "the prologue maps the seat it made the room for, through the pass's own reach"
        );
        // **The two roads *into* an address are counted too, because `row_for` is not the only
        // one.** A critic kept `row_for`'s call, threw its answer away, and built a second address
        // out of `map_and_row(0, …)` fed straight to `send_row` — every count above still right,
        // every seat then carrying seat zero's row. `send_row` turns any mapping into an address
        // and `map_and_row` makes a mapping of any region, so both are counted at the number of
        // places that legitimately have one.
        //
        // **Bare identifiers, not method spellings.** This file already knew that lesson and the
        // first version of these two was written with `.` and `self.` anyway: a critic answered
        // with `BlockTable::map_and_row(&mut self.block_map, 0, …)` (the table's field then) and `Self::send_row(self, m)`,
        // neither containing the prefix, and every stream's step record then carried seat zero's
        // row with all one hundred and ninety tests green. `row_offset_bytes` below is counted
        // bare for exactly this reason, from exactly this attack.
        for (call, count, what) in [
            (
                "map_and_row",
                1,
                "`row_for` is the only place that maps a region for a dispatch; the copies map                  through `BlockTable::claim_runs`",
            ),
            (
                "send_row",
                7,
                "a mapping becomes an address in `row_for`, in the copy path (a seat of one lane's \
                 region, a seat of ring lanes' image), in a truncation and in an attached prefix \
                 (ADR-0052; one region, or a ring seat's lanes, ABI 73) — six calls and the one \
                 definition, and nowhere else",
            ),
            (
                "truncate_and_row",
                0,
                "a seat gives blocks back through its lanes alone (`SeatLanes::rewind` and `release`, \
                 ADR-0069 amendment of 2026-12-05), never by the table's own cut of a lane region: a \
                 cut that skipped the lanes would leave a ring's origin behind its row",
            ),
            (
                ".rewind(table, seat.index(), positions)",
                1,
                "a seat gives blocks back in `truncate_sequence` and nowhere else, every lane at once, \
                 so each row that changed goes to the card by the one road every row change takes",
            ),
            (
                "ClaimedCopy::from_claim(runs, direction)",
                1,
                "the claim's own two values and no substitutes: `from_claim` takes any `Vec` and \
                 any direction, so a critic wrote `from_claim(runs[..1].to_vec(), direction)` and \
                 `from_claim(runs, PrefixDirection::Out)` — a graft copying one run, and a restore \
                 planned as a capture — with both suites green. Private fields stopped the struct \
                 literal, not the constructor",
            ),
            (
                "ClaimedCopy::from_claim(",
                1,
                "the engine's claim is the only road to one in this half: as a plain struct beside \
                 its callers, a truncated or redirected copy was one literal away",
            ),
            (
                "map_through",
                0,
                "an unpaired *claim*, which is the acknowledged `claim_runs(…, false)` hole one \
                 method over: this file claims through `BlockTable::claim_runs` and nowhere else",
            ),
            (
                "self.cache_row_base(region, index)",
                2,
                "the host row reader and the writer each address the seat they were asked for. \
                 **Counted, not merely present**: a critic dropped one of the two to `0` while the \
                 pin inside the forwarding method stood untouched, and a `contains` saw the other \
                 one and passed. Every seat then read, and `write_cache_row` **wrote**, region \
                 zero's rows",
            ),
            (
                "let needed = self.prefix_bytes(positions)?;",
                4,
                "the four host-side sizes — park, unpark, the prefix copy and the transfer import \
                 (ABI 28) — are every layer's \
                 bytes. Dividing one by the layer count passes a buffer a fortieth of the size, \
                 which the copy then writes past the end of; that hole was opened by the previous \
                 round replacing this call with inline arithmetic. **Counted, not contained**: \
                 there are four of these lines, a `contains` sees the other three, and my own \
                 mutation harness reported green while mutating a different one of them",
            ),
            (
                "position_elements",
                1,
                "the arithmetic half of `cache_row_base`, which is the one place that turns it \
                 into bytes. A second caller is a second road to a host address",
            ),
            (
                "claim_runs",
                5,
                "the engine's own definition, its three callers (the transfer import of ABI 28 the \
                 third), and the one call it makes into the map. A sixth is a copy pairing a claim \
                 with a range nothing else agreed to",
            ),
        ] {
            assert_eq!(
                source.matches(call).count(),
                count,
                "`{call}` stands {} times rather than {count} — {what}. A road to a row's address \
                 that no rule here names is how a seat comes to answer out of another seat's cache",
                source.matches(call).count()
            );
        }
        for (call, what) in [
            (
                "Claim::step(stream.position as usize)",
                "a step claims one past the position it writes",
            ),
            (
                "Claim::stage(first_position as usize, tokens)",
                "a stage claims the end of the run of positions it touches",
            ),
        ] {
            assert_eq!(
                source.matches(call).count(),
                if call.starts_with("Claim::stage") {
                    2
                } else {
                    1
                },
                "`{call}` is not made where it should be — {what}"
            );
        }

        for (road, why) in [
            (
                "fn cache_spans",
                "the linear region offset, deleted when its last caller went through the row",
            ),
            (
                ".offset(",
                "the host-side indexing by position within the region, which goes through \
                 `BlockTable::position_elements` now",
            ),
            (
                "region_base",
                "the region's linear base, which is the shape every one of them had",
            ),
            ("region_stride", "the same base under another name"),
            (
                "row_offset_bytes",
                "an offset into the block table taken beside the mapping instead of from it. \
                 `MappedRow` is this file's only road to one, because `if false` around the \
                 mapping left the arithmetic beside it running and every check green. The bare \
                 identifier rather than `.row_offset_bytes(`: a critic wrote \
                 `BlockTable::row_offset_bytes(&self.block_map, region)` (the table's field then) and the method spelling \
                 never appeared",
            ),
            (
                "row_entries",
                "the width of a row, which is the one number a caller needs to rebuild the linear \
                 base by hand — and one did, returning an address one entry off with every test \
                 green. Sizes this file legitimately needs are `block_run_elements` and \
                 `elements_with_slack`",
            ),
        ] {
            let found = source.matches(road).count();
            assert_eq!(
                found, 0,
                "`{road}` stands {found} times in this file's production half — {why}. A second \
                 road to a region agrees with the row only while the table is the identity, and it \
                 is not the identity any more"
            );
        }
    }

    use super::*;

    /// This file's own text, for the tests that assert a list agrees with the declaration it was
    /// written from.
    /// **No plan in this file writes down a model's epsilon.**
    ///
    /// `TF-P02-047` stage one. Until it, five plan builders each carried
    /// `1.0e-5` as an `f32` literal and read nothing; the value agreed with what both Bielik files
    /// declare, so nothing had gone wrong and nothing would have said so if it had. Every one of
    /// the five now
    /// takes `self.rms_epsilon_bits`, which `with_cache` was handed and refused unless it was
    /// finite and positive.
    ///
    /// The sweep is over this file's own text because that is the only form the claim has: "a
    /// constant describing a model does not appear here" is a statement about source, and a test
    /// that called a function could only show that one path reads the field. The needle is assembled
    /// rather than written out, because this test reads the file it lives in and a literal would
    /// match itself.
    ///
    /// **Mutation: put that literal back into any one of the five plan builders.** The count is one
    /// higher than the single occurrence this test allows — its own assembly — and it fails naming
    /// the file.
    #[test]
    fn no_dispatch_in_this_file_carries_a_models_epsilon() {
        let text = source();
        let needle = format!("{}{}{}", "1.0e-", "5f", "32");
        assert_eq!(
            text.matches(&needle).count(),
            0,
            "a model's epsilon is written down in the code that drives the card"
        );
        // And the field every builder reads is bound exactly once, from the argument.
        let bound = format!("{} = {}", "let rms_epsilon_bits", "rms_epsilon.to_bits()");
        assert_eq!(
            text.matches(&bound).count(),
            1,
            "the epsilon the engine normalizes with is bound somewhere other than at construction"
        );
        let reads = format!("{}({})", "u64::from", "self.rms_epsilon_bits");
        assert_eq!(
            text.matches(&reads).count(),
            4,
            "the number of plan builders reading the engine's epsilon changed; a builder that \
             stopped reading it is a builder normalizing with something else"
        );
    }

    /// An engine refuses an epsilon that cannot normalize anything.
    ///
    /// Zero, a negative and a not-a-number each produce a row of infinities or of not-a-numbers that
    /// no later stage inspects — the failure `bielik/mod.rs` already demonstrated by answering
    /// `-inf` with nothing noticing. The refusal is before the device is opened, so this runs
    /// without a card.
    ///
    /// **Mutation: delete the `is_finite() || <= 0.0` guard in `with_cache`.** Every value below is
    /// accepted and the refusal this test reads becomes a successful construction — or, on a host
    /// with a card, a model that normalizes by dividing by zero.
    #[test]
    fn an_epsilon_that_cannot_normalize_is_refused_before_the_device_is_opened() {
        for epsilon in [0.0_f32, -1.0e-5, f32::NAN, f32::INFINITY] {
            let refusal = NativePrefillEngine::with_cache(
                1_024,
                1,
                1,
                64,
                epsilon,
                14_336,
                ProgramShape {
                    query_heads: 32,
                    hidden: HIDDEN,
                    kv_elements: KV_ELEMENTS,
                },
            )
            .err()
            .unwrap_or_else(|| panic!("an epsilon of {epsilon} was accepted"));
            assert!(
                refusal.to_string().contains("finite and positive"),
                "the refusal for {epsilon} does not say what is wrong with it: {refusal}"
            );
        }
    }

    /// A feed-forward width that would cut a buffer wrong is refused before the device is opened.
    ///
    /// The two buffers this width cuts — the activation tile and the quantized feed — are indexed by
    /// a kernel that takes its width from the tensor, not from them. A width that is not a whole
    /// number of quantization blocks leaves the last block of a row half-allocated and the kernel
    /// writes it anyway; a width past the bound is an allocation nobody meant to ask for.
    ///
    /// **Mutation: delete the `% 256` term of the guard in `with_cache`.** `11_265` is accepted, and
    /// on a host with a card the quantized feed buffer is one block short of what the gated
    /// activation writes.
    ///
    /// **Mutation: delete the `> MAX_FEED_FORWARD` term.** `1 << 30` is accepted and the engine asks
    /// the driver for four gigabytes of activation tile per chunk.
    #[test]
    fn a_feed_forward_width_that_would_cut_a_buffer_wrong_is_refused() {
        for width in [0, 11_265, 255, MAX_FEED_FORWARD + 256] {
            let refusal = NativePrefillEngine::with_cache(
                1_024,
                1,
                1,
                64,
                1.0e-5,
                width,
                ProgramShape {
                    query_heads: 32,
                    hidden: HIDDEN,
                    kv_elements: KV_ELEMENTS,
                },
            )
            .err()
            .unwrap_or_else(|| panic!("a feed-forward width of {width} was accepted"));
            assert!(
                refusal.to_string().contains("multiple of 256"),
                "the refusal for {width} does not say what is wrong with it: {refusal}"
            );
        }
    }

    /// **No buffer in this file is cut for one model's feed-forward width.**
    ///
    /// `TF-P02-047` stage three. The constant that sized both buffers was the 11B's `14_336`, and
    /// `bielik-7b-Q4_K_M.gguf` declares `11_264` — so a 7B run allocated twenty-seven per cent more
    /// than it used, and a wider model of the same family would have written past the end. What is
    /// left of the constant is a bound, and a bound is not a model's width.
    ///
    /// **Mutation: size either buffer from the bound instead of from the field.** The cut appears in
    /// the text and this fails naming it.
    #[test]
    fn no_buffer_in_this_file_is_cut_for_one_models_feed_forward() {
        let text = source();
        // The bound may be named — it is declared here and the guard reads it — but it may never
        // *cut* anything: a buffer sized from a bound is a buffer sized for a model that is not the
        // one being served. Asserted on the two shapes a cut takes rather than on a count of the
        // name, so editing a comment does not move the goalposts.
        let bound = format!("{}_{}", "MAX_FEED", "FORWARD");
        for cut in [
            format!("{} * {}", "CHUNK_TOKENS", bound),
            format!("{} / 32", bound),
            format!("{} * 4", bound),
        ] {
            assert_eq!(
                text.matches(&cut).count(),
                0,
                "`{cut}` cuts a buffer from the bound instead of from the model's own width"
            );
        }
        let cut = format!("({} * {} * 4)", "CHUNK_TOKENS", "feed_forward");
        assert_eq!(
            text.matches(&cut).count(),
            1,
            "`{cut}` is not the one place that buffer is cut"
        );
    }

    /// **A model the emitted program cannot answer for is refused, not dispatched.**
    ///
    /// `TF-P02-047` stage four set out to delete the head-count constant and found it cannot be
    /// deleted: `kernel-forge` bakes the count into the machine code — the group index is recovered
    /// with a shift by `GROUPS.trailing_zeros()` and a mask of `GROUPS - 1`, both fixed at
    /// emission. A host that handed such a program a different count would get the wrong head
    /// index, folded into a result nobody compares. That is precisely the `-inf` failure
    /// `bielik/mod.rs` already demonstrated with nothing noticing.
    ///
    /// So the count is read from the model file, drives the two grids and the scratch, **and is
    /// checked against what the program can answer for** before the device is opened.
    ///
    /// **Mutation: delete the guard in `with_cache`.** Every count below is accepted; on a host with
    /// a card, a twenty-four-head model runs its decode attention through a kernel that addresses
    /// sixteen groups and answers for heads that are not there.
    ///
    /// **Mutation: change `ATTENTION_DECODE_PROGRAM_HEADS` without changing
    /// `attention_decode::HEADS`.** This test still passes and `kernel-forge --check` fails instead,
    /// which is the pairing doing the half of the job this test cannot.
    #[test]
    fn a_model_the_emitted_program_cannot_answer_for_is_refused() {
        for heads in [0, 24, 31, ATTENTION_DECODE_PROGRAM_HEADS * 2] {
            let refusal = NativePrefillEngine::with_cache(
                1_024,
                1,
                1,
                64,
                1.0e-5,
                14_336,
                ProgramShape {
                    query_heads: heads,
                    hidden: HIDDEN,
                    kv_elements: KV_ELEMENTS,
                },
            )
            .err()
            .unwrap_or_else(|| panic!("a query-head count of {heads} was accepted"));
            assert!(
                refusal.to_string().contains("built for a query-head count"),
                "the refusal for {heads} does not name both numbers: {refusal}"
            );
        }
    }

    /// **A model the prefill attention program cannot address is refused, not dispatched.**
    ///
    /// `TF-P02-047` stage five. The width and the key-and-value stride are multiplied into the
    /// prefill attention's address arithmetic as immediates of a `v_mul_u32_u24`, so the emitted
    /// program addresses the query rows of a model of one width and no other. **Nothing checked
    /// that until this stage** — the head count was paired with its emitted twin and the pairing
    /// caught a real mistake the same day; these two were in no pairing at all.
    ///
    /// Two things now hold them. This test, which refuses a model that disagrees, and
    /// `kernel-forge`'s geometry table, which fails the build if the constant and the emitted
    /// immediate drift apart — proven by bending `attention_flash::QUERY_STRIDE` to `5120` and
    /// watching `every_declared_pair_agrees_with_the_program_it_is_paired_with` fail.
    ///
    /// **Mutation: delete the width guard in `with_cache`.** Every shape below is accepted, and on a
    /// host with a card a model of another width reads its query from rows that are not its own.
    #[test]
    fn a_model_the_prefill_program_cannot_address_is_refused() {
        for shape in [
            ProgramShape {
                query_heads: ATTENTION_DECODE_PROGRAM_HEADS,
                hidden: 5_120,
                kv_elements: KV_ELEMENTS,
            },
            ProgramShape {
                query_heads: ATTENTION_DECODE_PROGRAM_HEADS,
                hidden: HIDDEN,
                kv_elements: 512,
            },
        ] {
            let refusal = NativePrefillEngine::with_cache(1_024, 1, 1, 64, 1.0e-5, 14_336, shape)
                .err()
                .unwrap_or_else(|| panic!("{shape:?} was accepted"));
            assert!(
                refusal.to_string().contains("into its addresses"),
                "the refusal for {shape:?} does not name both shapes: {refusal}"
            );
        }
    }

    /// **The scratch and the two grids move together, or this fails.**
    ///
    /// The card's rule for this stage is blunt: *no constant may be removed without a test that
    /// fails when the value read diverges from the dispatch grid.* The scratch layout and both grids
    /// are one formula with one input, so the test is that the formula is the only thing any of them
    /// is written as — checked over this file's own text, because "the grid follows the field" is a
    /// statement about every dispatch site and not about the one a call would reach.
    ///
    /// **Mutation: write `32` in either grid instead of the engine's head field.** The count of
    /// sites spelling that field drops and this fails naming it.
    ///
    /// **Mutation: cut the scratch from `MAX_QUERY_HEADS`.** The scratch stops following the grids,
    /// and the cut appears in the text where this asserts it does not.
    #[test]
    fn the_attention_grids_and_the_scratch_come_from_the_one_head_count() {
        let text = source();
        // **The heads this card attends** (ADR-0049 S24-7b): the model's whole, or its share on a
        // card of a tensor-parallel group that splits attention. Two sites read them: the prompt
        // attention's grid and the decode attention's plan, which is handed them whole
        // (`DecodeAttentionAddresses::heads`). The count is the whole point — a site that stopped
        // reading them would drop it by one.
        assert_eq!(
            text.matches(&format!("{}.{}.query_heads()", "self", "heads"))
                .count(),
            1,
            "the prompt attention's grid stopped reading the heads this card attends"
        );
        assert_eq!(
            text.matches(&format!("heads: {}.{}", "self", "heads"))
                .count(),
            1,
            "the decode attention's plan is handed another head count than this card's"
        );
        // **And the plan cuts every grid and scratch address from the heads it is handed**
        // (TF-P02-021): the fused plan's scratch, rows and headers and its grid, and the
        // multi-row plan's three and its grid. Eight.
        assert_eq!(
            text.matches(&format!("{}.{}.query_heads()", "at", "heads"))
                .count(),
            8,
            "a dispatch grid or the scratch of the attention's plan stopped reading the head count \
             it is handed"
        );
        let bound = format!("{}_{}", "MAX_QUERY", "HEADS");
        for cut in [
            format!("attention_split_scratch_bytes({bound})"),
            format!("* {bound}"),
        ] {
            assert_eq!(
                text.matches(&cut).count(),
                0,
                "`{cut}` cuts the attention scratch from a bound instead of from the model's own \
                 head count"
            );
        }
    }

    fn source() -> String {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/kernels/chunk.rs");
        std::fs::read_to_string(path).expect("this module's source is readable")
    }

    /// One function's body, from its signature to the line that closes it at the same indentation.
    fn body_of(text: &str, signature: &str) -> String {
        let start = text
            .find(signature)
            .unwrap_or_else(|| panic!("`{signature}` is declared in this module"));
        let rest = &text[start..];
        let end = rest
            .find("\n    }\n")
            .expect("the function closes at method indentation");
        rest[..end].to_string()
    }

    /// One method's body inside a nested module, which closes one level further in than a method on
    /// a top-level type does.
    fn nested_body_of(text: &str, signature: &str) -> String {
        let start = text
            .find(signature)
            .unwrap_or_else(|| panic!("`{signature}` is declared in this module"));
        let rest = &text[start..];
        let end = rest
            .find("\n        }\n")
            .expect("the function closes at nested method indentation");
        rest[..end].to_string()
    }

    /// The one selection guard, exercised on all three defects it exists for plus the row it must
    /// accept. It had two definitions that had already disagreed; this pins the surviving one.
    #[test]
    fn the_selection_guard_refuses_every_row_that_is_not_the_row_that_was_scanned() {
        confirm_selection(1, &[0.25, 2.5, 1.0]).expect("the row's own maximum is accepted");
        let outside = confirm_selection(9, &[0.25, 2.5, 1.0])
            .expect_err("an index outside the row is not a selection");
        assert_eq!(outside.kind(), io::ErrorKind::InvalidData);
        let never_ran = confirm_selection(u32::MAX, &[0.25, 2.5, 1.0])
            .expect_err("the armed value means the dispatch never ran");
        assert_eq!(never_ran.kind(), io::ErrorKind::InvalidData);
        let mismatch = confirm_selection(0, &[0.25, 2.5, 1.0])
            .expect_err("a named value below the row's maximum is a different row");
        assert_eq!(mismatch.kind(), io::ErrorKind::InvalidData);
        let nans = confirm_selection(0, &[f32::NAN, f32::NAN])
            .expect_err("a row of NaNs cannot have named a maximum");
        assert_eq!(nans.kind(), io::ErrorKind::InvalidData);
    }

    /// The norm table's address used to come out of the module with the loaded layer count thrown
    /// away, so a run that reached more layers than were written got an address and dispatched RMS
    /// over device memory nobody wrote.
    #[test]
    fn the_norm_table_refuses_a_run_that_reaches_past_the_layers_it_loaded() {
        let three = resident_weights::NormState::Loaded { layers: 3 };
        assert_eq!(
            three.require_layers(3).expect("reaching what was loaded"),
            3
        );
        assert_eq!(three.require_layers(0).expect("the head path"), 3);
        let past = three
            .require_layers(4)
            .expect_err("reaching a fourth layer of three is device memory nobody wrote");
        assert_eq!(past.kind(), io::ErrorKind::InvalidInput);
        assert!(past.to_string().contains("reaches 4"));
        assert!(
            resident_weights::NormState::NeverLoaded
                .require_layers(0)
                .is_err(),
            "an unloaded table answers no address at any layer count"
        );
    }

    /// The variant names of `HostOutputTransforms`, read out of the source rather than listed here,
    /// so that a third variant is picked up without this test being edited.
    fn host_output_transform_variants(text: &str) -> Vec<String> {
        let start = text
            .find("pub enum HostOutputTransforms {")
            .expect("the enum is declared in this module");
        let rest = &text[start..];
        let end = rest.find("\n}\n").expect("the enum closes");
        rest[..end]
            .lines()
            .filter_map(|line| {
                let trimmed = line.trim();
                let name = trimmed.strip_suffix(',')?;
                name.chars()
                    .next()
                    .is_some_and(char::is_uppercase)
                    .then(|| name.to_string())
            })
            .collect()
    }

    /// **The fast path is a type, not a habit.** A pipeline that transforms cannot produce the
    /// value the device-selection overloads demand, so there is no expression that commits the
    /// device's own index over a transformed distribution.
    #[test]
    fn a_transforming_pipeline_cannot_obtain_the_device_selection() {
        assert!(DeviceArgmaxAdmission::for_pipeline(HostOutputTransforms::Transforming).is_none());
        let admitted = DeviceArgmaxAdmission::for_pipeline(HostOutputTransforms::Identity)
            .expect("an identity pipeline is admitted");
        assert_eq!(admitted.transforms(), HostOutputTransforms::Identity);
        assert!(NativePrefillEngine::require_identity(admitted).is_ok());
    }

    /// The second gate, at the point the shortcut is taken. Reachable only from inside this module,
    /// which is the point: even a value forged past the constructor is refused rather than obeyed.
    #[test]
    fn a_forged_admission_is_refused_where_the_shortcut_is_taken() {
        let forged = DeviceArgmaxAdmission {
            transforms: HostOutputTransforms::Transforming,
        };
        let refused = NativePrefillEngine::require_identity(forged)
            .expect_err("a transforming pipeline is refused");
        assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
        assert!(refused.to_string().contains("transforms nothing"));
    }

    /// **Structural, and this is the test that says so.** Both readers of `HostOutputTransforms`
    /// name every variant and neither carries a wildcard arm, so adding a third kind of pipeline
    /// stops this crate compiling until someone has decided whether the device's scan answers for
    /// it. A `_ =>` in either of them would turn that compile error into a silent default, which is
    /// the exact shape of defect this admission exists to prevent.
    #[test]
    fn both_readers_of_the_pipeline_kind_are_exhaustive_without_a_wildcard() {
        let text = source();
        let variants = host_output_transform_variants(&text);
        assert_eq!(variants, ["Identity", "Transforming"]);
        for signature in [
            "pub const fn for_pipeline(transforms: HostOutputTransforms) -> Option<Self> {",
            "fn require_identity(admission: DeviceArgmaxAdmission) -> io::Result<()> {",
        ] {
            let body = body_of(&text, signature);
            assert!(
                !body.contains("_ =>"),
                "`{signature}` carries a wildcard arm over a closed enum"
            );
            for variant in &variants {
                assert!(
                    body.contains(&format!("HostOutputTransforms::{variant}")),
                    "`{signature}` does not name `{variant}`"
                );
            }
        }
    }

    /// **A rotation whose table was never built refuses instead of returning a number.**
    ///
    /// This is the gate every rotating dispatch passes through. Before it existed, an unwritten
    /// table read as zero on the device and the rotation multiplied the query and the key to
    /// nothing while the run reported success — the state `prefill-logits`, `prefill-bielik7b` and
    /// `prefill-layer` were all in.
    #[test]
    fn a_rotary_table_that_was_never_built_refuses() {
        let refusal = rotary::Coefficients::NeverBuilt
            .require_built()
            .expect_err("an unbuilt table hands out no addresses");
        assert_eq!(refusal.kind(), io::ErrorKind::InvalidInput);
        assert!(
            refusal.to_string().contains("rotary table not built"),
            "the refusal does not name the missing table: {refusal}"
        );
        assert!(
            refusal
                .to_string()
                .contains("rotate by a cosine and a sine of zero"),
            "the refusal does not say what would happen instead: {refusal}"
        );
        let base = rotary::Coefficients::Built {
            frequency_base: 10_000.0,
        }
        .require_built()
        .expect("a built table hands out its base");
        assert_eq!(base, 10_000.0);
    }

    /// **Structural, and this is the test that says so.** The two coefficient buffers live inside
    /// `mod rotary` with private fields, so a `.va()` on either of them is not an expression the rest
    /// of this file can write any more — the compiler refuses it, not a reviewer. This pins that
    /// shape: an edit that lifts the buffers back onto the engine, or that adds a second route out
    /// of the module, has to delete this test rather than slip past it.
    #[test]
    fn no_rotating_dispatch_can_name_a_coefficient_address_without_the_gate() {
        // The needles are assembled rather than written out, because this test reads the file it
        // lives in and a literal would match itself.
        let text = source();
        for half in ["cosine", "sine"] {
            let lifted = format!("rotary_{half}");
            assert!(
                !text.contains(&lifted),
                "`{lifted}` is back on the engine, outside the module that gates it"
            );
        }
        let body = nested_body_of(
            &text,
            "pub(super) fn require_built(&self) -> io::Result<f32> {",
        );
        assert!(
            !body.contains("_ =>"),
            "the built-or-not gate carries a wildcard arm over a closed enum"
        );
        for variant in ["Coefficients::NeverBuilt", "Coefficients::Built"] {
            assert!(body.contains(variant), "the gate does not name `{variant}`");
        }
        let addresses = nested_body_of(
            &text,
            "pub(super) fn addresses(&self) -> io::Result<RotaryAddresses> {",
        );
        assert!(
            addresses.contains("self.state.require_built()?"),
            "the one route to a coefficient address does not pass the gate"
        );
        // Every place a rotation's coefficients reach a kernel argument block: the chunk rotation
        // and the fused decode step, which a single step shares with a batched one since
        // speculation phase 2. Each one asks the gate.
        let gate = format!("self.program.bielik()?.{}.addresses()?", "rotary");
        assert_eq!(
            text.matches(gate.as_str()).count(),
            2,
            "a rotating dispatch was added or removed without its gate"
        );
        let named = format!("coefficients.{}", "cosine");
        assert_eq!(
            text.matches(named.as_str()).count(),
            2,
            "a coefficient address reaches an argument block by some other name"
        );
    }

    /// The rotary base the Bielik files declare (golden; ADR-0070 reads it from the file).
    const BIELIK_ROPE_BASE: f32 = 1_000_000.0;

    /// The rotation the serving path builds has to be the rotation the exact CPU reference defines,
    /// for the base admission proved. The device table is unreachable from a test, so this checks
    /// the coefficients that go into it: rotating a vector with them by hand must reproduce
    /// `tenta_reference::rotary_interleaved` to within f32 rounding.
    #[test]
    fn the_rotary_coefficients_are_the_exact_references_rotation() {
        let base = BIELIK_ROPE_BASE;
        let input: Vec<f32> = (0..ROTARY_PAIRS * 2)
            .map(|index| ((index % 29) as f32 - 14.0) / 8.0)
            .collect();
        for position in [0usize, 1, 511, 4_095] {
            let expected = tenta_reference::rotary_interleaved(&input, position as u32, base)
                .expect("the reference rotates this shape");
            let mut actual = Vec::with_capacity(input.len());
            for (pair, (cos, sin)) in rotary_coefficients(base, position).enumerate() {
                let (a, b) = (input[pair * 2], input[pair * 2 + 1]);
                actual.push(a * cos - b * sin);
                actual.push(a * sin + b * cos);
            }
            assert_eq!(actual.len(), expected.len());
            for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (got - want).abs() <= 1.0e-5,
                    "position {position} element {index}: {got} against {want}"
                );
            }
        }
    }

    /// Half the declared base is a different model, not a worse answer, and the coefficients say so
    /// long before a token does. This is the defect `TF-P01-021` found, at the arithmetic.
    #[test]
    fn half_the_declared_base_is_a_different_rotation() {
        let base = BIELIK_ROPE_BASE;
        let correct: Vec<(f32, f32)> = rotary_coefficients(base, 511).collect();
        let defective: Vec<(f32, f32)> = rotary_coefficients(base / 2.0, 511).collect();
        let moved = correct
            .iter()
            .zip(&defective)
            .filter(|((c1, s1), (c2, s2))| (c1 - c2).abs() > 1.0e-4 || (s1 - s2).abs() > 1.0e-4)
            .count();
        assert!(
            moved > ROTARY_PAIRS / 2,
            "only {moved} of {ROTARY_PAIRS} coefficient pairs moved"
        );
    }

    /// A stage name nobody recognises used to skip nothing and say nothing. The refusal names the
    /// legal set, so the message is actionable rather than only a rejection.
    #[test]
    fn an_unrecognised_stage_name_is_not_a_legal_skip() {
        assert!(!Program::ALL.iter().any(|stage| stage.name() == "Rms1"));
        // `Rms` until `TF-P02-055` step two, when the two program lists became one and every
        // variant took the name of the program it builds. The probes that name a stage name it by
        // this, so the word an operator writes moved with it.
        assert!(
            Program::ALL
                .iter()
                .any(|stage| stage.name() == "RmsBatched")
        );
    }
    /// **A norm table that was never loaded refuses instead of handing out an address.**
    ///
    /// The gate every norm dispatch passes through. Before it existed, a skipped
    /// `load_norm_weights` read as zero on the device and every RMS stage normalized by a sum
    /// computed from nothing while the run reported success — the same silence the rotary table
    /// lived in, one buffer over.
    #[test]
    fn a_norm_table_that_was_never_loaded_refuses() {
        let refusal = resident_weights::NormState::NeverLoaded
            .require_loaded()
            .expect_err("an unloaded table hands out no address");
        assert_eq!(refusal.kind(), io::ErrorKind::InvalidInput);
        assert!(
            refusal
                .to_string()
                .contains("normalization weights not loaded"),
            "the refusal does not name the missing table: {refusal}"
        );
        assert!(
            refusal.to_string().contains("load_norm_weights"),
            "the refusal does not name the call that would fix it: {refusal}"
        );
        let layers = resident_weights::NormState::Loaded { layers: 40 }
            .require_loaded()
            .expect("a loaded table reports what it covers");
        assert_eq!(layers, 40);
    }

    /// **An arena read whose first byte nobody wrote refuses.** The recorded spans are the whole
    /// gate, so they have to behave like memory that was written: covered starts pass, gaps and
    /// untouched offsets refuse by name, and adjacent or overlapping writes read as one span.
    #[test]
    fn an_arena_read_over_unwritten_bytes_refuses() {
        let mut written = resident_weights::WrittenSpans::default();
        assert!(
            !written.covers_start_of(0),
            "an empty arena covers something"
        );
        written.record(4_096, 1_024);
        assert!(written.covers_start_of(4_096));
        assert!(written.covers_start_of(5_119));
        assert!(
            !written.covers_start_of(5_120),
            "a span covers past its end"
        );
        assert!(
            !written.covers_start_of(0),
            "bytes before any write count as covered"
        );
        // A second blob abutting the first merges with it; a gap stays a gap.
        written.record(5_120, 64);
        assert!(written.covers_start_of(5_120));
        assert_eq!(written.spans().len(), 1, "abutting writes did not merge");
        written.record(8_192, 16);
        assert_eq!(
            written.spans().len(),
            2,
            "a gap between writes closed itself"
        );
        // An overlap extends the span instead of duplicating it.
        written.record(4_000, 256);
        assert!(written.covers_start_of(4_000));
        assert_eq!(written.spans().len(), 2);
        assert_eq!(written.spans()[0], (4_000, 5_184));
    }

    /// **Structural, like its rotary sibling.** Both weight buffers live inside
    /// `mod resident_weights` with private fields, so a `.va()` on either is not an expression the
    /// rest of this file can write. This pins that shape: lifting a buffer back onto the engine,
    /// adding a second route out of the module, or deleting a gate from a dispatch has to delete
    /// this test rather than slip past it.
    #[test]
    fn no_weight_address_leaves_the_module_without_its_gate() {
        let text = source();
        // The needles are assembled rather than written out, because this test reads the file it
        // lives in and a literal would match itself — the same rule the rotary test follows.
        for named in ["weights", "norm_weights"] {
            let lifted = format!("{named}{}", ".va()");
            assert!(
                !text.contains(&lifted),
                "`{lifted}` is a route to a weight address that bypasses the module's gates"
            );
        }
        assert!(
            !text.contains(&format!("fn {}", "weight_va")),
            "an unguarded arena-address method is back on the engine"
        );
        for gated in [
            "region(",
            "base(&self, layers: usize)",
            "require_layers",
            "write_final_norm",
            "require_loaded",
        ] {
            assert!(
                text.contains(gated),
                "the gate `{gated}` is gone from the module"
            );
        }
        // Every place the arena's addresses reach a kernel argument block: the chunk embed, the
        // decode embedding, the stage products, the one-row products of `row_stage` (speculation
        // phase 2) and of `flat_row_stage` (a lone row read flat), the lone decode row's own product of `lone_stage`
        // (plan role 23), and `gemv_probe` — which is a development probe and asks the gate for exactly
        // that reason, so a probe cannot reach an arena address the rest of this file may not.
        // (read with no whitespace: a chain the formatter wraps is the same reader)
        let packed: String = text.split_whitespace().collect();
        let region_gate = format!("self.program.bielik()?.{}.region(", "weights");
        assert_eq!(
            packed.matches(&region_gate).count(),
            7,
            "an arena reader was added or removed without its gate"
        );
        let base_gate = format!("{}{}", ".norm_weights", ".base(");
        assert_eq!(
            packed.matches(&base_gate).count(),
            4,
            "a norm reader was added or removed without its gate"
        );
        // The gate takes the layer count the caller is about to reach and compares it with the
        // count that was loaded. Deleting that comparison leaves the two bound by nothing again.
        let bound = nested_body_of(
            &text,
            "pub(super) fn require_layers(&self, wanted: usize) -> io::Result<usize> {",
        );
        assert!(
            bound.contains(&format!("{} > {}", "wanted", "loaded")),
            "the norm gate no longer compares the layers a run reaches with the layers it loaded"
        );
        let base_body = nested_body_of(
            &text,
            "pub(super) fn base(&self, layers: usize) -> io::Result<u64> {",
        );
        assert!(
            base_body.contains(&format!("{}({})", "require_layers", "layers")),
            "the norm address is handed out without the layer bound being asked"
        );
        // The final-norm slot is rewritten on both head paths — the prompt's and the batched one a
        // single step shares since speculation phase 2 — always through the module.
        let final_norm = format!("{}{}", ".write_final_norm", "(");
        assert_eq!(
            text.matches(&final_norm).count(),
            2,
            "a final-norm rewrite appeared outside the module"
        );
        let offset_literal = format!("({} - {}) * {} * {}", "MAX_LAYERS", "1", "2", "HIDDEN");
        assert_eq!(
            text.matches(&offset_literal).count(),
            1,
            "the final-norm offset literal escaped the buffer that owns its layout"
        );
        let require = nested_body_of(
            &text,
            "pub(super) fn require_loaded(&self) -> io::Result<usize> {",
        );
        assert!(
            !require.contains("_ =>"),
            "the loaded-or-not gate carries a wildcard arm over a closed enum"
        );
        for variant in ["NormState::NeverLoaded", "NormState::Loaded"] {
            assert!(
                require.contains(variant),
                "the gate does not name `{variant}`"
            );
        }
        let region = nested_body_of(
            &text,
            "pub(super) fn region(&self, offset: u64) -> io::Result<u64> {",
        );
        assert!(
            region.contains("covers_start_of"),
            "the arena gate does not ask what was written before answering"
        );
    }

    /// The decode row the host reads back every token must not be behind the PCIe BAR.
    ///
    /// This is the whole of what `TF-P02-038`'s aperture attribution bought. With the row in VRAM
    /// the host spent `2466 µs` a step copying it across the bus and the gate cell was bimodal at
    /// `86` and `96 tokens/s`; with the row in GTT it spends `57 µs` a step and the cell is single
    /// at `105 tokens/s`. Putting the row back in device memory is the mutation this refuses.
    #[test]
    fn the_decode_logit_row_does_not_cross_the_pcie_aperture() {
        assert!(
            !DECODE_LOGITS_RESIDENCE.crosses_the_pcie_aperture(),
            "the host reads this row once per committed token; behind the BAR that copy costs more \
             than a fifth of the step that produced it"
        );
        assert!(
            MemoryKind::DeviceData.crosses_the_pcie_aperture(),
            "the prefill head's buffer is the one that does cross it, and the contrast is the point"
        );
    }

    /// **The address of a region's row of the block table is computed in exactly one place.**
    ///
    /// It was computed in two. [`NativePrefillEngine::row_for`] multiplies by
    /// `block_row_entries`, and `write_step_positions` multiplied by `blocks_per_region` — the same
    /// stride until the flash attention needed a slack entry a row, which widened the rows and left
    /// the second copy four bytes short a region. Seat zero still landed on its own row, so it
    /// worked; every other seat read the row of the seat below it and answered out of another
    /// request's cache.
    ///
    /// **Nothing in the gate could see it.** The frozen tokens are one stream on seat zero, which
    /// is the one seat the defect spared. It took three identical concurrent requests over HTTP
    /// answering three different things. `.campaign/CRITIC-PROTOCOL.md` now carries that as a cell.
    ///
    /// **And since `TF-P02-054` stage two it is computed in no place here at all.** The stride
    /// moved to `tenta_cache::capacity::BlockTable::row_offset_bytes`, beside the geometry that
    /// decides it and shared with the mixed engine, which had written the same arithmetic out for
    /// itself. So the count this test asserts is **zero**: a line in this file that multiplies by
    /// the row width is a second copy of a rule that now lives elsewhere, which is the same defect
    /// as before with one more file to keep in agreement.
    ///
    /// **Mutation.** Compute the offset here instead of asking the map: this fails.
    #[test]
    fn one_place_computes_where_a_region_row_begins() {
        let source = include_str!("chunk.rs")
            .split_once("\n#[cfg(test)]\npub(crate) mod tests {")
            .expect("this file ends in a test module")
            .0;
        let arithmetic = source
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .filter(|line| line.contains("block_row_entries") && line.contains('*'))
            .count();
        assert_eq!(
            arithmetic, 0,
            "{arithmetic} places in this file turn a region into an offset of the block table; the \
             stride belongs to `BlockTable::row_offset_bytes` and a copy here is how a seat came to \
             read another seat's cache"
        );
        assert!(
            source.contains("fn row_for(&mut self, seat: Seat, claim: Claim)"),
            "the one place is `row_for`, and it is gone or no longer takes a `Seat` and a \
             `Claim` — a bare number is what each of those defects looks like"
        );

        // **It maps, it sends what the map handed back, and only then does it answer.**
        //
        // This pin was here at `27d2832`, `37ffeb3` deleted it as "no longer possible to get
        // wrong", and a critic immediately deleted the three-line upload from `row_for` and ran all
        // one hundred and ninety tests green. That was a regression, and this is it back.
        //
        // **What `MappedRow` actually bought, and what it did not.** It closed the *address* half:
        // the offset has no source but the call that mapped, so `if false { … }` around the mapping
        // now leaves nothing to return. It did not close the *send* half — the two lines that put
        // the row on the card — because those need a device and there is no
        // [`NativePrefillEngine`] without one. `BlockTable::map_and_row` carries the decision and
        // `mapping_a_region_answers_with_the_row_to_send_and_only_when_it_moved` checks it by
        // value; **what is left here is a text check, it is weaker than that test, and it is what
        // there is.** Claiming otherwise is what cost the pin.
        //
        // The answer is pinned by its exact shape rather than by a substring, because the other
        // walk-around a critic found was inside the body: keep the mapping, keep `mapped.at()`
        // somewhere, and return `self.block_table.va() + (region * stride + 4)` computed from
        // `row_entries()`. Two hundred tests passed on an address one entry off.
        let body = |signature: &str| {
            source
                .split_once(signature)
                .unwrap_or_else(|| panic!("`{signature}` is in this file"))
                .1
                .split_once("\n    }")
                .expect("a function body ends")
                .0
                .to_owned()
        };

        // `row_for` maps and then hands the mapping to the one thing that turns it into an address.
        let row_for = body("fn row_for(&mut self, seat: Seat, claim: Claim)");
        let maps = row_for
            .find(".map_and_row(region, claim.positions())")
            .expect("`row_for` no longer maps the region through the claim it was given");
        assert!(
            row_for.contains("let row = self.send_row(region, mapped)?;")
                && row_for
                    .trim_end()
                    .ends_with("self.staged_or(region, row, changed)"),
            "`row_for` answers with something other than what `send_row` makes of the mapping; \
             the walk-around was to keep the mapping and return `va() + region * row_entries()`"
        );
        // and the staged table answers for the pool's staged seat alone: every other seat, and a
        // pool with no stage, keeps the row `send_row` made
        let staged = body("fn staged_or(&mut self, region: usize, row: RowVa, changed: bool)");
        let flat = staged.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            flat.contains("let Some(stage) = self.kv_stage.as_mut() else { return Ok(row); };")
                && flat.contains("if !self.pool.table.is_staged(region) { return Ok(row); }")
                && flat.contains("if let (false, Some(kept)) = (changed, stage.kept_rows()) {")
                && flat.contains("kv_stage::staged_rows_of(")
                && flat.trim_end().ends_with(".unwrap_or(row))"),
            "a seat that is not the pool's staged one is answered a row no mapping made: {flat}"
        );
        assert!(
            maps < row_for
                .find("self.send_row(region, mapped)")
                .expect("it answers"),
            "`row_for` answers before it has mapped"
        );

        // And `send_row` sends before it answers, and answers with the mapping's own offset.
        let send_row = body("fn send_row(&mut self, expected_region: usize, mapped: MappedRow)");
        let sends = send_row
            .find("self.block_table.write(mapped.at(), row)")
            .expect(
                "`send_row` no longer sends the row the map handed it; on the card every dispatch \
                 would then read a row of `u32::MAX`",
            );
        const ANSWER: &str = "Ok(RowVa::mapped(self.block_table.va(), &mapped))";
        let answers = send_row.find(ANSWER).expect(
            "`send_row` answers with something other than the address the mapping handed back",
        );
        assert!(
            send_row.trim_end().ends_with(ANSWER),
            "`send_row` computes something after the address the mapping handed back"
        );
        assert!(
            sends < answers,
            "`send_row` answers before it has sent: a dispatch would address a row the card has \
             not been given"
        );

        // **And nothing else in this file touches the device copy of the table**, except the probe
        // that reads it back. Two roads to the row's address is how the historical defect began,
        // and a critic rebuilt one inside `row_for` from `row_entries()`; this counts the reads and
        // writes rather than trusting that the arithmetic is spelled the forbidden way.
        let touches = source.matches("self.block_table").count();
        assert_eq!(
            touches, 3,
            "`self.block_table` is touched {touches} times: twice by `send_row` and once by the \
             probe that reads it back. Another site is another road to a region's row"
        );
    }

    /// **No dispatch carries its own thread count or its own local memory.**
    ///
    /// Both are properties of the *program*, and `Stage::threads` and `Stage::group_segment` are
    /// where this file keeps them. A dispatch that writes a literal instead is a second place the
    /// number lives, and this tree has now paid for that twice:
    ///
    /// - `TF-P02-053`: `gemm_stage` wrote `group_segment: 0` while its stage asked for local
    ///   memory, so the split matrix products ran with none. The differential harness could not
    ///   see it — it declares a fixed sixteen kilobytes — and only a batch-against-single-stream
    ///   comparison caught it.
    /// - `TF-P02-055`: the table said the argmax needed none and all three of its dispatches
    ///   passed sixty-four. Nothing was wrong on the card, because the literals happened to be
    ///   right; what was wrong is that the table had stopped being the thing anyone asked.
    ///
    /// A text assertion over this file, for the same reason the test below is one: there is no
    /// [`NativePrefillEngine`] without a device, and a literal that agrees with the table today
    /// compiles, runs and answers correctly right up until the table changes under it.
    ///
    /// **Mutation.** Write `group_segment: 0` or `threads: 256` into any dispatch: this fails.
    #[test]
    fn no_dispatch_carries_a_geometry_the_stage_table_owns() {
        let source = include_str!("chunk.rs")
            .split_once("\n#[cfg(test)]\npub(crate) mod tests {")
            .expect("this file ends in a test module")
            .0;
        for field in ["group_segment", "threads"] {
            let literals = source
                .lines()
                .map(str::trim)
                .filter(|line| {
                    line.starts_with(&format!("{field}: "))
                        && line
                            .trim_start_matches(&format!("{field}: "))
                            .trim_end_matches(',')
                            .chars()
                            .all(|character| character.is_ascii_digit() || character == '_')
                })
                .count();
            assert_eq!(
                literals, 0,
                "{literals} dispatches write their own `{field}` instead of asking the stage that \
                 owns it, which is one number in two places"
            );
        }
    }

    /// **Every stage that touches the key and value cache addresses the selected stream's region.**
    ///
    /// The chunk path has done this since the cache was cut for several streams: `kv_stage` and
    /// `attention_stage` both add `cache_spans()`'s stream offset to the layer's base pointer. The
    /// **decode** path did not, so a decode step read and appended at stream zero whichever stream
    /// `set_sequence` had selected — and the two paths disagreeing is exactly the kind of defect
    /// that produces plausible tokens and no complaint.
    ///
    /// It was invisible while the executor above refused every slot but zero. The moment a second
    /// seat could reach the card it would have been two requests writing one region.
    ///
    /// Read out of the source for the same reason as the test below: there is no
    /// [`NativePrefillEngine`] without a device, and the mutation — dropping `+ stream_bytes` from
    /// the fused decode attention — compiles, runs and answers correctly for one stream.
    ///
    /// **Mutation.** Delete the `let (key_va, value_va) = (key_va + stream_bytes, ...)` line in the
    /// fused decode attention: this fails, and a two-seat server crosses two requests' caches.
    #[test]
    fn every_stage_that_touches_the_cache_addresses_the_selected_stream() {
        let source = include_str!("chunk.rs")
            .split_once("\n#[cfg(test)]\npub(crate) mod tests {")
            .expect("this file ends in a test module")
            .0;
        let dispatch = source
            .split_once("fn decode_step_dispatch")
            .expect("the decode dispatch is in this file")
            .1
            .split_once("\n    pub fn batch_width")
            .expect("the decode dispatch ends before the batch width")
            .0;
        // **The decode path names its region in the record, not in the pointer.** It used to add
        // `cache_spans()`'s offset to the layer's base, and `TF-P02-054` moved the answer into the
        // block table: the record carries the region and the row of the table it owns, and the
        // pointer is the layer's alone. Since speculation phase 2 a single step is the batched
        // step over one row, so the record is that row's stream and the batched step writes it.
        // The mutation is the same shape: a literal `region: 0` in place of the selected seat.
        assert!(
            dispatch.contains(
                "\n        let stream = BatchStream::in_seat(self.active_sequence, position)?;\n"
            ),
            "the decode dispatch never asks which stream's region it is working in"
        );
        assert!(
            dispatch.contains("&[stream],"),
            "the decode dispatch builds its stream and steps another"
        );
        // The two chunk stages, so a repair to one path cannot silently be a regression in the
        // other. Both are outside the decode dispatch, which is why they are read off the file.
        // Since TF-P02-100 each stage is its seat's `_for` twin: the stage names the selected
        // stream, the twin addresses the cache through the seat it is handed.
        for stage in ["kv_stage", "attention_stage"] {
            let wrapper = source
                .split_once(format!("fn {stage}(").as_str())
                .unwrap_or_else(|| panic!("{stage} is in this file"))
                .1;
            let wrapper = wrapper
                .split_once("\n    }")
                .expect("a function body ends")
                .0;
            assert!(
                wrapper.contains(&format!("self.{stage}_for(self.sequence(), ")),
                "{stage} does not hand its twin the selected stream"
            );
            let body = source
                .split_once(format!("fn {stage}_for(").as_str())
                .unwrap_or_else(|| panic!("{stage}_for is in this file"))
                .1;
            let body = body.split_once("\n    }").expect("a function body ends").0;
            assert!(
                body.contains("self.row_for(seat, through)?"),
                "{stage} addresses the cache without naming the stream's own region"
            );
            assert!(
                !body.contains("key_va + stream_bytes")
                    && !body.contains("value_va + stream_bytes"),
                "{stage} still folds the region into the pointer as well as into the block table, \
                 and the two can disagree"
            );
        }
    }

    /// **A single step reads the batched head's host-visible row and its scan** (speculation phase
    /// 2): the step is the batched step over one row, so its head is the batched head, which writes
    /// the tile in VRAM, copies each real row out to host memory and scans it there.
    ///
    /// A text assertion over this file, and it says so. There is no way to build a
    /// [`NativePrefillEngine`] without a device; the mutation this exists for — reading the single
    /// step's row back from `self.program.bielik()?.logits` — compiles, runs, answers correctly and only shows up as a
    /// number in a benchmark: a row behind the PCIe aperture costs milliseconds to read.
    #[test]
    fn the_decode_step_writes_scans_and_reads_one_buffer() {
        // Everything above the test module, and the cut is not cosmetic: a needle inside its own
        // haystack proves nothing.
        let source = include_str!("chunk.rs")
            .split_once("\n#[cfg(test)]\npub(crate) mod tests {")
            .expect("this file ends in a test module")
            .0;
        let dispatch = source
            .split_once("fn decode_step_dispatch")
            .expect("the decode dispatch is in this file")
            .1
            .split_once("\n    pub fn batch_width")
            .expect("the decode dispatch ends before the batch width")
            .0;
        assert!(
            dispatch.contains("self.run_output_head_batch_dispatch(output_norm, head)?"),
            "the single step's head is not the batched head"
        );
        for reader in [
            "ScannedRow::new(&self.program.bielik()?.batch_logits, 0, head.rows)",
            "self.read_logits_row(&self.program.bielik()?.batch_logits, 0, head.rows)",
            "self.program.bielik()?.batch_logits.read_f32_into(0, into)?",
        ] {
            assert!(
                source.contains(reader),
                "a decode readback does not take the batched head's host row: {reader}"
            );
        }
        // **No host readback names the head's own VRAM buffer, and that is the stronger rule.**
        //
        // This used to assert that the prefill head reads `self.program.bielik()?.logits`, which kept the two heads on
        // separate buffers and stopped there. Measured with `examples/logit-readback-profile`, a host
        // read of one row out of that buffer costs `6 748 µs` against `13.5 µs` out of a host-visible
        // one — five hundred times — because it is VRAM behind the PCIe aperture. The batched head
        // was doing it once a stream and gave back most of what batching bought; the prefill head was
        // doing it once a prompt, a seventh of the time to first token. Both now let the card copy the
        // row out with `Program::CopyFlat` and read it from GTT, so what this file must never grow back is a
        // **host read of `self.program.bielik()?.logits` at all**.
        // (read with no whitespace and through either accessor: a call the formatter wraps is the same read)
        let packed: String = source.split_whitespace().collect();
        for accessor in ["bielik()?", "bielik_mut()?"] {
            assert!(
                !packed.contains(&format!("read_logits_row(&self.program.{accessor}.logits")),
                "a host readback of the head's VRAM buffer is back; a row there costs 6.7 ms"
            );
            assert!(
                !packed.contains(&format!("ScannedRow::new(&self.program.{accessor}.logits")),
                "a selection check reads the head's VRAM buffer; a row there costs 6.7 ms"
            );
        }
        for reader in [
            "self.read_logits_row(&self.program.bielik()?.batch_logits, 0, head.rows)",
            "self.read_logits_row(&self.program.bielik()?.batch_logits, offset, head.rows)",
        ] {
            assert!(
                source.contains(reader),
                "a head readback no longer takes the host-visible copy: {reader}"
            );
        }
        // And the copy that fills it is dispatched by the card, not walked by the host.
        assert_eq!(
            source.matches("program: Program::CopyFlat,").count(),
            5,
            "a copy dispatch was added or removed; each one is a place the host would otherwise \
             read device memory"
        );
    }

    /// **Every resident entry point delegates to its `_with` twin; none holds a copy of it.**
    ///
    /// `TF-P02-055` step six gave each of the nine entry points a twin that takes the plans
    /// explicitly, for the differential examples that own no model. Seven delegated and **two held
    /// their twin's body verbatim** — `decode_step` and `decode_step_logits`, the two a decode step
    /// actually runs. A critic measured that; the bodies were identical that day, which is the
    /// state a copy is in the day before it drifts.
    ///
    /// Structural, and the limit is worth naming: this reads source, so it pins that the call is
    /// written, not that the two compute the same thing. A behavioural check needs a device, and
    /// the frozen tokens of three models are what stands in for it.
    #[test]
    fn every_resident_entry_point_delegates_to_its_explicit_twin() {
        let source = include_str!("chunk.rs");
        let (shipped, _) = source
            .split_once("\n#[cfg(test)]\n")
            .expect("the test module is still the tail of this file");

        // The eleven entry points, named rather than discovered, so one added later and forgotten
        // fails the count below rather than passing unnoticed.
        const RESIDENT: [&str; 14] = [
            "embed_tokens",
            "run",
            "decode_step",
            "decode_step_logits",
            "decode_step_logits_into",
            "decode_batch",
            "verify_rows",
            "run_output_head",
            "run_output_head_logits",
            "run_output_head_batch",
            "run_output_head_batch_logits",
            "run_output_head_batch_logits_into",
            "run_output_head_batch_logits_rows",
            "prefill_packed",
        ];

        for name in RESIDENT {
            let opening = format!("    pub fn {name}(");
            let (_, after) = shipped
                .split_once(opening.as_str())
                .unwrap_or_else(|| panic!("{name} is no longer a resident entry point"));
            let (body, _) = after
                .split_once("\n    }\n")
                .unwrap_or_else(|| panic!("{name} does not end"));
            assert!(
                body.contains("self.program.bielik_mut()?.resident.take()"),
                "{name} stopped reading the resident model"
            );
            assert!(
                body.contains(&format!("self.{name}_with(")),
                "{name} does not delegate to `{name}_with`; a body copied from its twin is two \
                 encodings of one rule, which is what this test exists for"
            );
            assert!(
                body.contains("self.program.bielik_mut()?.resident = Some(resident);"),
                "{name} takes the resident model and does not give it back"
            );
        }

        // And the count: exactly one `take` site per entry point, so one more cannot be added
        // without being named above.
        // (read with no whitespace: a `take` the formatter wraps is still one)
        assert_eq!(
            shipped
                .split_whitespace()
                .collect::<String>()
                .matches("self.program.bielik_mut()?.resident.take()")
                .count(),
            RESIDENT.len(),
            "the number of resident entry points changed and the list above did not"
        );
    }
}

#[cfg(test)]
mod row_run_tests {
    use super::*;

    fn rows(rows: &[(u32, u32)]) -> Vec<BatchStream> {
        rows.iter()
            .map(|&(region, position)| BatchStream { position, region })
            .collect()
    }

    fn at() -> DecodeAttentionAddresses {
        DecodeAttentionAddresses {
            attention: 0x1000_0000,
            query: 0x2000_0000,
            keys: 0x3000_0000,
            values: 0x4000_0000,
            key_stage: 0x5000_0000,
            value_stage: 0x6000_0000,
            scratch: 0x7000_0000,
            positions: 0x8000_0000,
            cosine: 0x9000_0000,
            sine: 0xa000_0000,
            heads: DenseHeads::WHOLE,
            cache: crate::kernels::catalogue::CacheStreams::HALF,
            spread: AttentionSpread::ByThePass,
        }
    }

    fn argument(dispatch: &Dispatch, offset: usize) -> Option<u64> {
        dispatch
            .arguments
            .iter()
            .rev()
            .find(|(at, _)| *at == offset)
            .map(|(_, value)| *value)
    }

    /// The slice rule of the engine, at its default threshold.
    fn slices(reach: u32) -> io::Result<u32> {
        attention_slices(reach, ATTENTION_DECODE_SPLIT)
    }

    #[test]
    fn a_run_is_one_seats_next_positions_up_to_the_limit() {
        let streams = rows(&[
            (1, 100),
            (1, 101),
            (1, 102),
            (1, 103),
            (2, 300),
            (2, 301),
            (1, 104),
            (3, 50),
            (3, 52),
        ]);
        let runs = row_runs(&streams, 3, slices).expect("runs");
        let cut: Vec<(usize, usize)> = runs.iter().map(|run| (run.first, run.rows)).collect();
        // a fourth row of seat one opens a run; a seat change, a return to an earlier seat and a
        // gap in the positions each cut one
        assert_eq!(cut, [(0, 3), (3, 1), (4, 2), (6, 1), (7, 1), (8, 1)]);
        assert_eq!(
            runs.iter().map(|run| run.rows).sum::<usize>(),
            streams.len()
        );
        assert!(row_runs(&streams, 0, slices).is_err());
    }

    #[test]
    fn a_run_never_spans_two_slice_counts() {
        // reaches 510..514 cross the 512 threshold from one slice to two
        let streams = rows(&[(0, 509), (0, 510), (0, 511), (0, 512), (0, 513)]);
        let runs = row_runs(&streams, 8, slices).expect("runs");
        let cut: Vec<(usize, usize, u32)> = runs
            .iter()
            .map(|run| (run.first, run.rows, run.slices))
            .collect();
        assert_eq!(cut, [(0, 2, 1), (2, 3, 2)]);
    }

    /// **The slices are the row's and the heads'; only the workgroups follow the pass.** A row of
    /// a card's share is cut into eight where the whole model's is cut into four, whatever else
    /// the pass holds, and the spread never passes the slices nor the board.
    #[test]
    fn the_slices_are_the_rows_and_the_spread_is_the_passes() {
        assert_eq!(attention_decode_split(32), 4);
        for share in [4, 8, 12, 16] {
            assert_eq!(attention_decode_split(share), 8, "{share} heads");
        }
        for (reach, most, slices) in [
            (1, 4, 1),
            (511, 8, 1),
            (512, 8, 2),
            (1_024, 8, 4),
            (8_191, 8, 4),
            (8_192, 8, 8),
            (8_192, 4, 4),
            (100_000, 8, 8),
            (100_000, 4, 4),
        ] {
            assert_eq!(
                attention_slices(reach, most).expect("slices"),
                slices,
                "{reach}"
            );
        }
        assert!(attention_slices(4_096, 3).is_err());
        assert!(attention_slices(4_096, 16).is_err());
        // (rows of the pass, head pairs, slices) -> workgroups a head pair
        for (rows, groups, slices, spread) in [
            (1, 16, 4, 4),
            (1, 8, 8, 8),
            (1, 8, 2, 2),
            (2, 8, 8, 4),
            (4, 8, 8, 2),
            (8, 8, 8, 1),
            (3, 16, 4, 1),
            (2, 16, 4, 2),
            (128, 16, 4, 1),
            (1, 2, 8, 8),
            (0, 16, 4, 1),
        ] {
            let half = crate::kernels::catalogue::CacheStreams::HALF;
            assert_eq!(
                attention_spread(rows, groups, slices, half),
                spread,
                "rows={rows} groups={groups} slices={slices}"
            );
            // the FP8 cache keeps one workgroup a slice, whatever the pass holds
            let fp8 = crate::kernels::catalogue::CacheStreams::FP8;
            assert_eq!(attention_spread(rows, groups, slices, fp8), slices);
        }
        // one row alone is cut over all its slices, the walk word zero: the dispatch every step
        // made before a workgroup could walk
        let alone = decode_attention_plan(
            &rows(&[(0, 3_000)]),
            false,
            AttentionRoad::Fused,
            slices,
            &at(),
        )
        .expect("plan");
        assert_eq!(alone[0].workgroups, 16 * 4);
        assert_eq!(argument(&alone[0], ATTENTION_DECODE_WALK_WORD), Some(0));
        // and a stated spread is taken as it is, capped by the row's slices
        for (stated, workgroups, walk) in [(1, 16, 2), (2, 32, 1), (4, 64, 0), (8, 64, 0)] {
            let mut addresses = at();
            addresses.spread = AttentionSpread::Stated(stated);
            let plan = decode_attention_plan(
                &rows(&[(0, 3_000)]),
                false,
                AttentionRoad::Fused,
                slices,
                &addresses,
            )
            .expect("plan");
            assert_eq!(plan[0].workgroups, workgroups, "stated {stated}");
            assert_eq!(argument(&plan[0], ATTENTION_DECODE_WALK_WORD), Some(walk));
        }
    }

    #[test]
    fn a_plain_step_keeps_the_fused_road() {
        let streams = rows(&[(0, 600), (1, 601), (2, 2000)]);
        for road in [AttentionRoad::Fused, AttentionRoad::Rows] {
            let plan = decode_attention_plan(&streams, false, road, slices, &at()).expect("plan");
            assert!(
                plan.iter()
                    .all(|d| d.program == Program::AttentionDecodeFused)
            );
            // two rows of two slices, then one of four; three rows of sixteen head pairs leave
            // the board one workgroup a head pair, which walks the row's slices
            assert_eq!(plan.len(), 2);
            assert_eq!(plan[0].workgroups, 2 * 16);
            assert_eq!(plan[1].workgroups, 16);
            assert_eq!(argument(&plan[0], 104), Some(1));
            assert_eq!(argument(&plan[0], ATTENTION_DECODE_WALK_WORD), Some(1));
            assert_eq!(argument(&plan[1], 104), Some(2));
            assert_eq!(argument(&plan[1], ATTENTION_DECODE_WALK_WORD), Some(2));
            assert_eq!(
                argument(&plan[1], 8),
                Some(at().query + 2 * HIDDEN as u64 * 4)
            );
            assert!(plan[0].barrier && !plan[1].barrier);
            assert!(plan.iter().all(|d| argument(d, 96).is_none()));
        }
    }

    #[test]
    fn a_verify_pass_appends_every_row_then_attends_its_runs() {
        let streams = rows(&[
            (4, 1100),
            (4, 1101),
            (4, 1102),
            (4, 1103),
            (4, 1104),
            (6, 200),
            (6, 201),
        ]);
        let plan = decode_attention_plan(&streams, true, AttentionRoad::Rows, slices, &at())
            .expect("plan");
        let append = &plan[0];
        assert_eq!(append.program, Program::AttentionDecodeFused);
        assert_eq!(argument(append, 96), Some(1));
        assert_eq!(append.workgroups, 7 * 16);
        assert_eq!(argument(append, 104), Some(0));
        // seat four's rows are four slices and seat six's one: a dispatch each
        let attend = &plan[1..];
        assert!(
            attend
                .iter()
                .all(|d| d.program == Program::AttentionDecodeRows)
        );
        assert_eq!(attend.len(), 2);
        assert!(attend[0].barrier && !attend[1].barrier);
        let one = attend
            .iter()
            .find(|d| argument(d, 56) == Some(0))
            .expect("the one-slice dispatch");
        assert_eq!(one.workgroups, 16);
        assert_eq!(
            argument(one, ATTENTION_DECODE_ROWS_TABLE),
            Some(5 | 2 << 16)
        );
        let four = attend
            .iter()
            .find(|d| argument(d, 56) == Some(2))
            .expect("the four-slice dispatch");
        assert_eq!(argument(four, 60), Some(3));
        assert_eq!(four.workgroups, 2 * 16 * 4);
        assert_eq!(argument(four, ATTENTION_DECODE_ROWS_TABLE), Some(3 << 16));
        assert_eq!(
            argument(four, ATTENTION_DECODE_ROWS_TABLE + 4),
            Some(3 | 2 << 16)
        );
        assert_eq!(
            argument(four, 48),
            Some(attention_split_scratch_bytes(32)),
            "a row's scratch block is its own"
        );
        // the fused road attends row by row after the same append
        let fused = decode_attention_plan(&streams, true, AttentionRoad::Fused, slices, &at())
            .expect("plan");
        assert_eq!(fused[0].arguments, append.arguments);
        assert!(
            fused[1..]
                .iter()
                .all(|d| d.program == Program::AttentionDecodeFused)
        );
    }

    #[test]
    fn a_verify_pass_of_one_row_a_seat_keeps_the_fused_program() {
        let streams = rows(&[(0, 600), (3, 1201), (5, 90)]);
        let rows_road = decode_attention_plan(&streams, true, AttentionRoad::Rows, slices, &at())
            .expect("plan");
        let fused = decode_attention_plan(&streams, true, AttentionRoad::Fused, slices, &at())
            .expect("plan");
        assert!(
            rows_road
                .iter()
                .all(|d| d.program == Program::AttentionDecodeFused)
        );
        assert_eq!(rows_road.len(), fused.len());
        for (a, b) in rows_road.iter().zip(&fused) {
            assert_eq!(a.arguments, b.arguments);
            assert_eq!((a.workgroups, a.barrier), (b.workgroups, b.barrier));
        }
        // a second row of any seat brings the multi-row program back
        let streams = rows(&[(0, 600), (3, 1201), (3, 1202)]);
        let plan = decode_attention_plan(&streams, true, AttentionRoad::Rows, slices, &at())
            .expect("plan");
        assert!(
            plan.iter()
                .any(|d| d.program == Program::AttentionDecodeRows)
        );
    }

    #[test]
    fn a_dispatch_carries_whole_seats_and_no_more_runs_than_its_table() {
        // ten seats of three runs each, one slice: thirty runs, seven whole seats to a table of 23
        let mut list = Vec::new();
        for seat in 0..10 {
            for step in 0..3 * ATTENTION_DECODE_ROWS as u32 {
                list.push((seat, 100 + step));
            }
        }
        let streams = rows(&list);
        let plan = decode_attention_plan(&streams, true, AttentionRoad::Rows, slices, &at())
            .expect("plan");
        let attend = &plan[1..];
        assert_eq!(attend.len(), 2);
        let runs = |d: &Dispatch| d.workgroups / 16;
        assert_eq!(runs(&attend[0]), 21);
        assert_eq!(runs(&attend[1]), 9);
        for dispatch in attend {
            for index in 0..runs(dispatch) as usize {
                let entry = argument(dispatch, ATTENTION_DECODE_ROWS_TABLE + index * 4)
                    .expect("an entry a run");
                assert_eq!(entry >> 16 & 0xffff, ATTENTION_DECODE_ROWS as u64);
            }
        }
    }
    /// **A whole pool past the block table's ceiling is cut to it, not refused at the seal**
    /// (Qwen3.5 0.8B at its 128-slot ceiling asked for 139,714 blocks and was refused `INVALID`).
    ///
    /// **Mutation.** Remove the `min` in `pool_blocks_of`: the plan holds the whole product and
    /// `BlockTable::pooled` refuses it.
    #[test]
    fn a_pool_past_the_tables_ceiling_is_cut_to_it() {
        let most = BlockTable::MOST_ADDRESSABLE_BLOCKS;
        let plan = pool_blocks_of(
            KvPoolSize::Whole,
            most + 8_642,
            BudgetBaseline::for_a_test(None),
            None,
            1,
            0,
            &[],
            BlockOffset::Bits32,
            |blocks| Ok((blocks as u64, blocks as u64)),
        )
        .expect("a whole pool is cut, not refused");
        assert_eq!(plan.blocks(), most);
    }
}

#[cfg(test)]
mod dense_budget_tests {
    use super::*;

    /// **The dense engine's one budget range is the blocks `P` backs in whole charged extents**
    /// (ADR-0069 amendment of 2026-11-25, step 3): the extents of every key and value arena that
    /// `P` pays for under [`DENSE_EXTENTS`], less the slack block the last one holds; one extent
    /// more passes `P`; the shared layout over the same layers and block (`layout_under`, what
    /// `budget_cache` lays the arenas out by) is exactly those extents over exactly those blocks.
    /// The served budgets are cut in extents of [`DENSE_EXTENT_BYTES`] (a pool in one-granule
    /// pieces prefills a long prompt slower) and lose under 3 % of the bare quotient; a `P` below
    /// sixteen such extents an arena is cut in one-granule extents and backs what it backed when
    /// each arena was one piece (63, 191, 575 and 1,599 blocks over 40 layers); every seat's whole
    /// window caps the range; a `P` below one window is refused by name. (The cut of a span's
    /// smaller stage and of a group's rank, whose layers and row differ from the range's, is held
    /// on the cards: `plugin::working_parts_card_tests`.)
    ///
    /// **Mutations.** `extent_bytes` left the mixed engine's in [`DENSE_EXTENTS`]: Bielik 7B's 21 GB
    /// budget is cut in 8 MiB extents and the extent line fails. `extents_in_p: 64`: the 21 GB budget is cut in 2 MiB extents and the extent line
    /// fails. `extents_in_p: 8`: 4 GiB is cut in 4 MiB extents and backs 1,535 blocks, not 1,599.
    /// A slack of zero in [`dense_budget_blocks`]: the range is not whole extents with its slack
    /// and that line fails.
    #[test]
    fn the_dense_budget_range_is_whole_charged_extents_within_p() {
        use tenta_cache::kv_extents::{
            extent_blocks_of, extent_bytes_for, layout_under, one_extent_charge,
        };
        let row = DenseHeads::WHOLE.kv_elements();
        let block = [32_768_u64; 2];
        // (P, layers) of the two served starts (Bielik 7B and 11B at `--vram 24GiB`)
        let served = [(21_071_089_664_u64, 40_usize), (18_840_539_136, 50)];
        // (P, layers, the blocks each arena in one piece backed)
        let small = [
            (200_u64 << 20, 40_usize, 63_usize),
            (600 << 20, 40, 191),
            (1536 << 20, 40, 575),
            (4 << 30, 40, 1_599),
        ];
        for (p, layers) in [(2_u64 << 30, 16_usize), (2 << 30, 24), (2 << 30, 40)]
            .into_iter()
            .chain(served)
            .chain(small.map(|(p, layers, _)| (p, layers)))
        {
            let blocks = dense_budget_blocks(
                p,
                layers,
                (128, 36_864),
                row,
                crate::kernels::catalogue::CacheStreams::HALF,
            )
            .expect("a range");
            let geometry = dense_geometry_of(128, 36_864, row).expect("a geometry");
            let per_extent = extent_blocks_of(
                &DENSE_EXTENTS,
                &block,
                extent_bytes_for(&DENSE_EXTENTS, Some(p), 2 * layers as u64),
            );
            let charge = one_extent_charge(&DENSE_EXTENTS, layers, block, per_extent);
            let extents = ((blocks + DENSE_SLACK_BLOCKS) / per_extent) as u64;
            assert_eq!(
                (blocks + DENSE_SLACK_BLOCKS) % per_extent,
                0,
                "{layers} layers: whole extents"
            );
            assert!(extents * charge <= p, "{layers} layers: within P");
            assert!(
                (extents + 1) * charge > p,
                "{layers} layers: the most that fits"
            );
            let laid = layout_under(
                &DENSE_EXTENTS,
                Some(p),
                geometry,
                layers,
                block,
                (blocks, DENSE_SLACK_BLOCKS),
                0,
                0,
            );
            assert_eq!(
                (laid.per_extent, laid.extents as u64, laid.pool),
                (per_extent, extents, blocks),
                "{layers} layers: the cut lays out the range it was handed"
            );
            let bare = (p / (layers as u64 * 2 * 32_768)) as usize;
            assert!(blocks < bare, "{layers} layers: {blocks} against {bare}");
            if served.contains(&(p, layers)) {
                assert_eq!(
                    per_extent as u64 * block[0],
                    DENSE_EXTENT_BYTES,
                    "{layers} layers: a served pool's extent"
                );
                assert!(
                    blocks * 100 >= bare * 97,
                    "{layers} layers: {blocks} of a bare {bare}"
                );
            }
            if let Some(&(_, _, one_piece)) = small.iter().find(|row| (row.0, row.1) == (p, layers))
            {
                assert_eq!(blocks, one_piece, "P={p} over {layers} layers");
            }
        }
        // every seat's whole window caps it
        assert_eq!(
            dense_budget_blocks(
                u64::MAX,
                40,
                (2, 160),
                row,
                crate::kernels::catalogue::CacheStreams::HALF
            )
            .expect("a range"),
            2 * 160_usize.div_ceil(KV_BLOCK_POSITIONS)
        );
        // a `P` below one window and its padding is refused by name
        let refused = dense_budget_blocks(
            64 << 20,
            40,
            (8, 8_192),
            row,
            crate::kernels::catalogue::CacheStreams::HALF,
        )
        .expect_err("refused");
        assert!(
            refused.to_string().contains("below the smallest cache"),
            "{refused}"
        );
    }
}

/// **The dense engine's ordinary `BUSY` for a pool with no free block** (the mixed engine's rule,
/// `kernels::schedule::mapping_refusal_of`).
#[cfg(test)]
mod dense_room_tests {
    use super::{HEAD_TOKENS, dense_prompt_reach};
    use crate::kernels::working::CHUNK_TOKENS;

    fn production() -> String {
        let whole =
            crate::kernels::schedule::tests::code_without_comments(include_str!("chunk.rs"));
        whole
            .split_once(concat!("\n#[cfg(", "test)]\n"))
            .expect("this file has test modules")
            .0
            .to_owned()
    }

    fn body(source: &str, signature: &str) -> String {
        let from = source
            .find(signature)
            .unwrap_or_else(|| panic!("`{signature}` is in this file"));
        let rest = &source[from..];
        rest[..rest.find("\n    }\n").expect("its end")].to_owned()
    }

    /// **A ring seat's image off the block grid carries the blocks its runs read** (the switch's card set found the
    /// refusal): on the 12B's lanes, a seat mapped through 2,300 positions (inside a block) is read by `image_runs` in
    /// runs whose blocks sum to `image_blocks_of`'s count, every lane from its head; one lane refuses 2,300 and answers
    /// 2,304's whole blocks; no position is refused on both.
    ///
    /// **Mutation caught:** a ring image held to the block grid (the refusal), or counted from block zero.
    #[test]
    fn a_ring_seats_image_off_the_grid_carries_the_blocks_its_runs_read() {
        let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .remove(2);
        let lanes = tenta_pool_runtime::KvRows::of(&shape)
            .expect("rows")
            .lanes();
        let mut seat_lanes =
            tenta_pool_runtime::SeatLanes::of(&lanes, super::KV_BLOCK_POSITIONS, 1, 256)
                .expect("lanes");
        let geometry = tenta_cache::CacheGeometry::new(
            4_096,
            seat_lanes.regions(),
            8,
            super::KV_BLOCK_POSITIONS,
        )
        .expect("a geometry");
        let mut table = tenta_cache::BlockTable::pooled(geometry, 5_376).expect("a pool");
        seat_lanes
            .map_and_rows(&mut table, 0, 2_300)
            .expect("mapped");
        let (_, runs) = seat_lanes
            .image_runs(&mut table, 0, 2_300, false)
            .expect("read");
        let read: usize = runs.iter().map(|(_, count)| *count).sum();
        let counted =
            tenta_pool_runtime::image_blocks_of(&seat_lanes, 2_300).expect("off the grid");
        assert_eq!(counted, read);
        assert!(counted < seat_lanes.lanes() * 2_300_usize.div_ceil(super::KV_BLOCK_POSITIONS));
        let one = tenta_pool_runtime::SeatLanes::one(1, super::KV_BLOCK_POSITIONS);
        assert!(tenta_pool_runtime::image_blocks_of(&one, 2_300).is_err());
        assert_eq!(
            tenta_pool_runtime::image_blocks_of(&one, 2_304).expect("whole blocks"),
            144
        );
        assert!(
            tenta_pool_runtime::image_blocks_of(&one, 0).is_err()
                && tenta_pool_runtime::image_blocks_of(&seat_lanes, 0).is_err()
        );
    }

    /// **A ring seat's image copy asks below the card as a seat of one lane does, over every lane** (road 4 of
    /// ADR-0069's amendment of 2026-12-05, the review of 52a604af0): `claim_lane_runs` refuses the staged seat, asks a
    /// restore's room by the image's lanes from their heads (`room_for_image`, never the seat from position zero), and
    /// raises a capture's deep blocks and refuses a lane still on the tier, all before the lanes' runs are asked; and
    /// `claim_region_runs` keeps its own guards. A text pin: the guards' effects need a card and a tier.
    ///
    /// **Mutation caught:** a guard left out, the room asked by `room_for_pass`, or the deep count of the seat's first
    /// region alone.
    #[test]
    fn a_ring_seats_image_copy_asks_below_the_card_over_every_lane() {
        let source = production();
        let lane = body(&source, "fn claim_lane_runs(");
        let flat = lane
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .replace(" .", ".");
        let at = |needle: &str| {
            flat.find(needle)
                .unwrap_or_else(|| panic!("`{needle}` is in claim_lane_runs: {flat}"))
        };
        let staged = at("if self.pool.staged_seat() == Some(seat) {");
        let room = at("if claims(direction) && self.pool.table.has_store() { \
             crate::kernels::schedule::room_for_image(self, seat, positions)?; }");
        let rise = at("if self.holds_disk_tier() { if !claims(direction) { \
             crate::kernels::schedule::rise_for_pass(self, &[seat])?; }");
        let deep = at(
            "for (region, _) in self.pool.lanes.lane_regions(seat) { deep += self.pool.table.deep_held(region)",
        );
        let refused = at("if deep > 0 { return Err(");
        let runs = at(".image_runs(table, seat, positions, claims(direction))");
        assert!(staged < room && room < rise && rise < deep && deep < refused && refused < runs);
        assert!(!flat.contains("room_for_pass"));
        let region = body(&source, "fn claim_region_runs(");
        let flat = region.split_whitespace().collect::<Vec<_>>().join(" ");
        for needle in [
            "if self.pool.staged_seat() == Some(seat) {",
            "crate::kernels::schedule::room_for_pass(self, seat, now_at, now_at + positions, &[])?;",
            "crate::kernels::schedule::rise_for_pass(self, &[seat])?;",
        ] {
            assert!(flat.contains(needle), "`{needle}` in claim_region_runs");
        }
    }

    /// **A dense prompt's reach is every chunk it is cut into** ([`dense_prompt_reach`]), as
    /// `prefill_span` cuts it: whole chunks of 256, the last a power of two of at least the head
    /// tile of 128 — literal reaches, not the formula again.
    ///
    /// **Mutation.** Answer the prompt's own length, or round the last chunk to a power of two
    /// without the head tile's floor: a row of the table fails.
    #[test]
    fn a_dense_prompts_reach_is_every_chunk_it_is_cut_into() {
        assert_eq!((HEAD_TOKENS, CHUNK_TOKENS), (128, 256), "the table's tiles");
        for (tokens, reach) in [
            (1_usize, 128_usize),
            (100, 128),
            (128, 128),
            (129, 256),
            (255, 256),
            (256, 256),
            (257, 384),
            (300, 384),
            (384, 384),
            (385, 512),
            (512, 512),
            (513, 640),
            (1_000, 1_024),
        ] {
            assert_eq!(dense_prompt_reach(tokens), reach, "{tokens} tokens");
        }
    }

    /// **Every dense road maps through `row_for`, whose dry mapping is the pool's shortfall; a
    /// prompt of several chunks holds its whole reach to the room before its first, and a chunk
    /// refused after one was written is no refusal without effect.**
    ///
    /// **Mutation.** Answer `row_for`'s refusal as `io::Error::other` again, drop `room_for_reach`
    /// from `prefill_span`, or answer a later chunk's failure as it is: this fails.
    #[test]
    fn a_dense_mapping_with_no_free_block_is_the_pools_shortfall() {
        let source = production();
        assert_eq!(
            source.matches(".map_and_row(").count(),
            1,
            "`row_for` is the dense engine's one mapping of a pass's row"
        );
        let row_for = body(&source, "    fn row_for(");
        assert!(
            row_for.contains("self.mapping_refusal(region, claim.positions(), refusal)"),
            "a dry mapping crosses as the block table's refusal"
        );
        let refusal = body(&source, "    fn mapping_refusal(");
        assert!(refusal.contains("crate::kernels::schedule::mapping_refusal_of("));
        let span = body(&source, "    pub fn prefill_span(");
        let room = span
            .find("self.room_for_reach(")
            .expect("the whole reach's room");
        let first = span.find("while first < tokens.len()").expect("the chunks");
        assert!(room < first, "the room is asked after the first chunk");
        assert!(
            span.contains("Err(error) if written > 0 =>")
                && span.contains("crate::kernels::schedule::PromptPassesWritten"),
            "a chunk refused after a written one answers its refusal as one without effect"
        );
    }
}

#[cfg(test)]
mod tiled_table_tests {
    use super::tiled_entries;
    use tenta_pool_runtime::ring_blocks;

    /// **A ring's bounds stay in table blocks, and a lane cut by key heads reads each of its positions at its tiled
    /// entry** (ADR-0049 amendment of 2026-12-12, each kind by its own rule): the table holds `16 · s` positions a
    /// block, a ring drops and bounds whole table blocks, and a tiled lane's program reads position `p` of a row whose
    /// first entry is ring origin `o` at entry `p / 16 − o · s` of the tiled row, the block `16 · s` positions named by
    /// the table's entry `p / (16 · s) − o`, tile `(p / 16) mod s`. Every position a sliding window of 1,024 reads
    /// behind a row the ring still holds lies on such an entry, and an unmapped entry stays unmapped in every tile.
    ///
    /// **Mutation caught:** a tiled entry that does not scale by `s` or does not add the tile, an origin not scaled by
    /// `s`, or a ring counted in sixteen-position tiles where the table counts blocks of `16 · s`.
    #[test]
    fn a_tiled_lane_reads_every_window_position_at_its_ring_entry() {
        let window = 1024;
        for slices in [2_usize, 4] {
            let block = 16 * slices;
            for last in [window - 1, window, 3 * window + 7, 9 * window + block - 1] {
                let first = (last + 1).saturating_sub(window);
                let origin = first / block;
                let held = last / block - origin + 1;
                assert!(
                    held <= ring_blocks(window, 1, block),
                    "a ring of {slices} slices holds {held} table blocks past its bound"
                );
                // (the ring's row: its blocks from the origin, then one unmapped entry)
                let row: Vec<u32> = (0..held as u32)
                    .map(|index| 1000 + 7 * index)
                    .chain([u32::MAX])
                    .collect();
                let raw: Vec<u8> = row.iter().flat_map(|entry| entry.to_le_bytes()).collect();
                let tiled: Vec<u32> = tiled_entries(&raw, slices)
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| u32::from_le_bytes(*word))
                    .collect();
                assert_eq!(tiled.len(), row.len() * slices);
                for position in first..=last {
                    let at = position / 16 - origin * slices;
                    let table = row[position / block - origin];
                    assert_eq!(
                        tiled[at],
                        table * slices as u32 + ((position / 16) % slices) as u32,
                        "position {position} of a ring at block {origin}, {slices} slices"
                    );
                }
                assert!(
                    tiled[held * slices..]
                        .iter()
                        .all(|entry| *entry == u32::MAX),
                    "an unmapped entry mapped in a tile"
                );
            }
        }
    }
}
