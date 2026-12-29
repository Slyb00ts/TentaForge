// =============================================================================
// File: ring.rs
// Description: The INT8 products of the experts that a wide prompt pass picks, up and down in one launch over a ring of activations.
// Example: let kernel = ring::int8_ring(target)?;
// =============================================================================

//! A pass of 16,384 rows has 163,840 picks. An up launch over them and a down launch behind it send 4,608 bytes of activations
//! a pick to the card's memory and back, as much as the weights of both banks. Here one launch has both products, and an
//! activation goes into a ring of a few tiles that never leaves the second cache.
//!
//! **The pieces.** A tile is [`TOKENS`] picks of one expert. Its up product is [`UPS`] pieces of 256 rows and its down product
//! [`DOWNS`]. The launch has a block for each processor, and a block takes piece after piece, so that the bytes of the next
//! one's first stage come while it multiplies the last stages of its own. All pieces stand in one order: the ups of tile `g`,
//! then the downs of tile `g -` [`LEAD`].
//!
//! **Why the ring never stands still.** A piece's number comes from a counter that only running blocks raise, so nobody waits
//! for a piece that no block has begun. A down piece waits for the ups of its tile, an up piece, before it stores, for the
//! downs of the tile that had its place. Both have smaller numbers, the second because the ring has more than [`LEAD`] tiles.
//! A block takes its next piece early, to bring its bytes, but it waits for that piece only once its own one is over. So the
//! smallest piece that is not over has a running block and waits for nobody, in whatever order the card starts the blocks and
//! however many of them run.
//!
//! **Why a wait ends all the same.** A mistake in this must cost an answer and not the card. A wait past [`PATIENCE`] raises
//! the pass's first fault word to [`INT8_RING_FAULT`] and goes on with what the ring holds, as does every wait that finds the
//! word so, and no block takes another piece. Nobody leaves early, so no warp waits at a barrier for one that is gone. The
//! host reads the words of every pass and gives its seat no answer.
//!
//! **What orders the memory.** Every tile has two counts in the launch's state.
//! - *Ups.* Every lane of a warp stores its activations. Behind the warp's barrier each lane fences (`fence.acq_rel.gpu`) and
//!   the first one adds one to the tile's count of ups: a release of what the whole warp stored. Every lane that copies a down
//!   piece's activations has itself loaded the count (`ld.acquire.gpu`) and found all [`UPS`] times [`WARPS`] there. Atomic
//!   additions carry each release on to that load, and a thread's copies are ordered after what it did before.
//! - *Downs.* A warp adds one to the tile's count of downs behind the same barrier and fence, once its last copy of the
//!   activations is in shared memory: it has waited for the barrier that counts those copies. The first warp of an up piece
//!   loads that count with an acquire, and the block's barrier lets the other warps store behind it. So no copy reads what
//!   the next tile in its place stores.
//! - *Between two launches.* The state is zeros of the launch's own packet, which the host queues on the stream of the
//!   launches. The stream ends the launch before, then writes them, and only then starts the next one.
//!
//! **Numerics** are those of the other tiles, bit for bit ([`super::span_sum`], [`super::store_coded`]).

use super::{
    Block, Int8Codes, Int8Form, Int8Matrix, Int8Out, Int8Weights, Lane, MMA_TOKENS, ROWS, SPAN,
    addends, columns, int8_row_bytes, int8_tile, span_sum, store, store_coded, whole_words,
};
use crate::emitter::kernels::mxfp4_gemm_s8::{int8_tables, mask_sources};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The experts of a layer, their inner values and their latent ones.
const EXPERTS: usize = 512;
const INNER: u32 = 4096;
const WIDTH: u32 = 768;
/// Warps of a block, its lanes and its rows.
pub(super) const WARPS: u32 = 16;
const LANES: u32 = 32 * WARPS;
const HEIGHT: u32 = ROWS * WARPS;
const TILE_STAGES: u32 = 3;
/// Eights of tokens of a tile, and its tokens. A stage of the file's rows leaves room for no more.
const EIGHTS: u32 = 11;
pub const INT8_RING_TOKENS: usize = (MMA_TOKENS * EIGHTS) as usize;
const TOKENS: u32 = MMA_TOKENS * EIGHTS;
/// Pieces of a tile's products and the stages of each.
const UPS: u32 = INNER / HEIGHT;
const DOWNS: u32 = WIDTH / HEIGHT;
const PIECES: u32 = UPS + DOWNS;
const UP_TURNS: u32 = WIDTH / SPAN;
const DOWN_TURNS: u32 = INNER / SPAN;
/// Tiles by which the ups run ahead of the downs. Fewer leave blocks waiting, more take a longer ring.
const LEAD: u32 = 3;
/// Tiles of the ring. The downs of a tile end some nine tiles behind its ups. Measured on sm_121a with the picks of a real
/// prompt, 10 to 24 are level, 8 leave blocks waiting (20 % off), and with 48 the second cache has lost most of the gain.
pub const INT8_RING_TILES: usize = 12;
/// Bytes of a pick's activations and of the ring.
const ACTIVATED: u32 = int8_row_bytes(INNER as usize) as u32;
pub const INT8_RING_BYTES: usize =
    INT8_RING_TILES * INT8_RING_TOKENS * int8_row_bytes(INNER as usize);

/// Bytes of a stage's codes and scales of a token, nine pieces of sixteen.
const TOKEN: u32 = SPAN + SPAN / 8;
const PIECE: u32 = 16;
/// Bytes of a file's row of a stage and the pieces that hold them wherever they begin.
const ROW: u32 = SPAN / 32 * 17;
const ROW_PIECES: u32 = 5;
const PITCH: u32 = ROW_PIECES * PIECE;
/// Bytes of a matrix of either bank.
const MATRIX: u32 = INNER * (WIDTH / SPAN * ROW);
const _: () = assert!(MATRIX == WIDTH * (INNER / SPAN * ROW));

/// A stage's room: the tokens' codes, then the weights, of which the file's rows take more than turned ones.
const WEIGHTS: u32 = TOKENS * TOKEN;
const STAGE: u32 = (WEIGHTS + HEIGHT * PITCH).next_multiple_of(128);
const _: () = assert!(PITCH >= columns::PITCH);
/// Behind the stages: the barrier of the lanes whose copies are there and that of the warps that have read a stage, eight
/// bytes a stage each, the block's next two pieces, and the records of their tiles.
const ARRIVED: u32 = TILE_STAGES * STAGE;
const LEFT: u32 = ARRIVED + 8 * TILE_STAGES;
const TAKEN: u32 = LEFT + 8 * TILE_STAGES;
const RECORDS: u32 = TAKEN + 16;
const RECORD: u32 = int8_tile(INT8_RING_TOKENS) as u32;
pub(super) const SHARED: u32 = RECORDS + 2 * RECORD;
const _: () = assert!(SHARED <= 99 << 10 && RECORDS.is_multiple_of(8));

/// The launch's state behind its descriptors: the counter of the pieces, and from [`COUNTS`] on a tile's ups and its downs.
const COUNTS: usize = 16;
const COUNT: usize = 8;

/// What a wait that never ended leaves in the first fault word of its pass, which no other fault does.
pub const INT8_RING_FAULT: u32 = 0x5249_4e47;
/// Nanoseconds of a wait that is none any more. The longest real ones take less than a millisecond.
const PATIENCE: u64 = 2_000_000_000;

/// What stands for a block's kind of piece.
const UP: u32 = 0;
const DOWN: u32 = 1;
const NONE: u32 = 2;

const fn matrix(weights: Int8Weights) -> Int8Matrix {
    Int8Matrix {
        weights,
        form: Int8Form::Ring { tiles: EIGHTS },
        codes: Int8Codes::Eight,
    }
}

/// Whether `target` multiplies the picks of a wide pass so, from an up bank and a down bank that lie as named.
#[must_use]
pub const fn int8_rings(target: Target, [up, down]: [Int8Weights; 2]) -> bool {
    matches!(
        (target, up, down),
        (
            Target::Sm121a,
            Int8Weights::Mxfp4,
            Int8Weights::Mxfp4Columns
        )
    )
}

fn tiles(jobs: &[(usize, usize)]) -> usize {
    super::tiles(jobs, INT8_RING_TOKENS).count()
}

/// The packet bytes of a launch over `jobs`, each a matrix and an input row: the descriptors and the state.
#[must_use]
pub fn int8_ring_header(jobs: &[(usize, usize)]) -> usize {
    let tiles = tiles(jobs);
    (tiles * (int8_tile(INT8_RING_TOKENS) + COUNT) + COUNTS).next_multiple_of(16)
}

/// The most that [`int8_ring_header`] is for so many `picks` of [`EXPERTS`].
#[must_use]
pub const fn int8_ring_room(picks: usize) -> usize {
    let tiles = picks / INT8_RING_TOKENS + EXPERTS;
    (tiles * (int8_tile(INT8_RING_TOKENS) + COUNT) + COUNTS).next_multiple_of(16)
}

/// Address the jobs of a pass: job `i` leaves line `i`. The banks have `bank` bytes each, the rows of codes begin `at` bytes
/// behind the packet's first and the lines have `[input_bytes, output_bytes]`. The answer is the tiles and the launch on a card
/// of so many `processors` over a ring of `ring` tiles. A refusal writes nothing.
#[must_use]
pub fn int8_ring_descriptors(
    bank: [u64; 2],
    jobs: &[(usize, usize)],
    at: usize,
    [input_bytes, output_bytes]: [usize; 2],
    [ring, processors]: [u32; 2],
    packet: &mut [u8],
) -> Option<(u32, LaunchConfig)> {
    let count = tiles(jobs);
    let [up, down] = bank;
    if up != down
        || packet.len() != int8_ring_header(jobs)
        || at < packet.len()
        || output_bytes != 4 * WIDTH as usize * jobs.len()
        || ring <= LEAD
        || processors == 0
    {
        return None;
    }
    let (descriptors, state) = packet.split_at_mut(count * RECORD as usize);
    // the activations have no place of their own: any whole number of lines addresses the ups
    let lines = jobs.len() * ACTIVATED as usize;
    let grid = super::int8_descriptors(
        (matrix(Int8Weights::Mxfp4), [WIDTH, INNER]),
        up,
        jobs,
        Int8Out::Activated,
        at,
        [input_bytes, lines],
        descriptors,
    )?;
    state.fill(0);
    let tiles = u32::try_from(count).ok()?;
    Some((
        tiles,
        LaunchConfig {
            grid: [processors.min(PIECES * tiles), 1, 1],
            dynamic_shared_bytes: SHARED,
            ..grid
        },
    ))
}

fn words<const N: usize>(k: &mut KernelBuilder) -> [Reg; N] {
    [0; N].map(|_| k.reg(RegClass::B32))
}

fn wide(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::B64)
}

/// A piece: its kind, its tile and its place among the pieces of the tile's product.
#[derive(Clone, Copy)]
struct Piece {
    kind: Reg,
    tile: Reg,
    place: Reg,
}

impl Piece {
    fn new(k: &mut KernelBuilder) -> Self {
        let [kind, tile, place] = words(k);
        Self { kind, tile, place }
    }

    fn set(self, k: &mut KernelBuilder, from: Self) {
        for (to, from) in [
            (self.kind, from.kind),
            (self.tile, from.tile),
            (self.place, from.place),
        ] {
            k.line(format!("mov.u32 {to}, {from};"));
        }
    }
}

/// What the parts of the program share: a lane's place, the start of the shared memory, and the launch's arguments.
struct Lanes {
    lane: Reg,
    warp: Reg,
    /// The lane in the block, and whether it is the block's first.
    thread: Reg,
    first: Reg,
    base: Reg,
    p: Reg,
    ups: Reg,
    downs: Reg,
    input: Reg,
    /// The counter, and the counts of tile zero.
    state: Reg,
    counts: Reg,
    activations: Reg,
    fault: Reg,
    tiles: Reg,
    ring: Reg,
}

impl Lanes {
    /// The shared place of the block's piece `number`: every other one takes the same, `bytes` each.
    fn own(&self, k: &mut KernelBuilder, number: Reg, bytes: u32) -> Reg {
        let [at] = words(k);
        k.line(format!("and.b32 {at}, {number}, 1;"));
        k.line(format!("mad.lo.u32 {at}, {at}, {bytes}, {};", self.base));
        at
    }

    /// The first lane takes the block's piece `number` for all, none where a wait has failed.
    fn take(&self, k: &mut KernelBuilder, number: Reg, name: &str) -> Result<(), EmitError> {
        let [taken, failed, next] = words(k);
        let p = self.p;
        k.line(format!("@!{} bra {name};", self.first));
        k.line(format!(
            "ld.relaxed.gpu.global.u32 {failed}, [{}];",
            self.fault
        ));
        k.line(format!(
            "atom.relaxed.gpu.global.add.u32 {taken}, [{}], 1;",
            self.state
        ));
        k.line(format!("setp.eq.u32 {p}, {failed}, {INT8_RING_FAULT};"));
        k.line(format!("@{p} mov.u32 {taken}, -1;"));
        let at = self.own(k, number, 8);
        k.line(format!("st.shared.u32 [{at}+{TAKEN}], {taken};"));
        // the piece's number and one says that it is there
        k.line(format!("add.u32 {next}, {number}, 1;"));
        k.line(format!(
            "st.release.cta.shared.u32 [{at}+{}], {next};",
            TAKEN + 4
        ));
        k.label(name)?;
        Ok(())
    }

    /// Every lane learns what the block's piece `number` is and brings its word of the tile's record. Nobody asks for the
    /// record whose room it takes any more: the last stage of the piece between them could not be there otherwise.
    fn learn(
        &self,
        k: &mut KernelBuilder,
        number: Reg,
        piece: Piece,
        name: &str,
    ) -> Result<(), EmitError> {
        let [taken, next, seen, all, rest] = words(k);
        let p = self.p;
        let Piece { kind, tile, place } = piece;
        let label = |what: &str| format!("{name}_{what}");
        let at = self.own(k, number, 8);
        k.line(format!("add.u32 {next}, {number}, 1;"));
        k.label(&label("waits"))?;
        k.line(format!(
            "ld.acquire.cta.shared.u32 {seen}, [{at}+{}];",
            TAKEN + 4
        ));
        k.line(format!("setp.ne.u32 {p}, {seen}, {next};"));
        k.line(format!("@{p} bra {};", label("waits")));
        k.line(format!("ld.shared.u32 {taken}, [{at}+{TAKEN}];"));
        k.line(format!("mov.u32 {kind}, {NONE};"));
        k.line(format!("mul.lo.u32 {all}, {}, {PIECES};", self.tiles));
        k.line(format!("setp.ge.u32 {p}, {taken}, {all};"));
        k.line(format!("@{p} bra {};", label("known")));
        // the first tiles' ups alone, then tiles of ups and downs, then the last tiles' downs alone
        let [lead, before, whole] = words(k);
        k.line(format!("min.u32 {lead}, {}, {LEAD};", self.tiles));
        k.line(format!("mul.lo.u32 {before}, {lead}, {UPS};"));
        k.line(format!("mov.u32 {kind}, {UP};"));
        k.line(format!("div.u32 {tile}, {taken}, {UPS};"));
        k.line(format!("rem.u32 {place}, {taken}, {UPS};"));
        k.line(format!("setp.lt.u32 {p}, {taken}, {before};"));
        k.line(format!("@{p} bra {};", label("record")));
        k.line(format!("sub.u32 {rest}, {taken}, {before};"));
        k.line(format!("sub.u32 {whole}, {}, {lead};", self.tiles));
        k.line(format!("mul.lo.u32 {all}, {whole}, {PIECES};"));
        k.line(format!("setp.ge.u32 {p}, {rest}, {all};"));
        k.line(format!("@{p} bra {};", label("last")));
        k.line(format!("div.u32 {tile}, {rest}, {PIECES};"));
        k.line(format!("rem.u32 {place}, {rest}, {PIECES};"));
        k.line(format!("setp.ge.u32 {p}, {place}, {UPS};"));
        k.line(format!("@{p} mov.u32 {kind}, {DOWN};"));
        k.line(format!("@{p} sub.u32 {place}, {place}, {UPS};"));
        k.line(format!("@!{p} add.u32 {tile}, {tile}, {lead};"));
        k.line(format!("bra {};", label("record")));
        k.label(&label("last"))?;
        k.line(format!("sub.u32 {rest}, {rest}, {all};"));
        k.line(format!("div.u32 {tile}, {rest}, {DOWNS};"));
        k.line(format!("rem.u32 {place}, {rest}, {DOWNS};"));
        k.line(format!("add.u32 {tile}, {tile}, {whole};"));
        k.line(format!("mov.u32 {kind}, {DOWN};"));
        k.label(&label("record"))?;
        k.line(format!("setp.ge.u32 {p}, {}, {};", self.thread, RECORD / 4));
        k.line(format!("@{p} bra {};", label("known")));
        let from = wide(k);
        k.line(format!(
            "mad.wide.u32 {from}, {tile}, {RECORD}, {};",
            self.input
        ));
        k.line(format!("mad.wide.u32 {from}, {}, 4, {from};", self.thread));
        k.line(format!("ld.global.b32 {seen}, [{from}];"));
        let to = self.own(k, number, RECORD);
        k.line(format!("mad.lo.u32 {to}, {}, 4, {to};", self.thread));
        k.line(format!("st.shared.b32 [{to}+{RECORDS}], {seen};"));
        k.label(&label("known"))?;
        Ok(())
    }

    /// The place of a count of `tile`: its ups, or its downs four bytes behind.
    fn count(&self, k: &mut KernelBuilder, tile: Reg, downs: bool) -> Reg {
        let at = wide(k);
        let from = self.counts;
        k.line(format!("mad.wide.u32 {at}, {tile}, {COUNT}, {from};"));
        if downs {
            k.line(format!("add.u64 {at}, {at}, 4;"));
        }
        at
    }

    /// Wait until the count at `count` is `all`. The acquire is each lane's own. A wait that lasts too long raises the fault
    /// word, and one that finds it raised is over.
    fn wait(
        &self,
        k: &mut KernelBuilder,
        (count, all): (Reg, u32),
        name: &str,
    ) -> Result<(), EmitError> {
        let [seen, failed] = words(k);
        let [began, now] = [wide(k), wide(k)];
        let p = self.p;
        let over = format!("{name}_over");
        k.line(format!("mov.u64 {began}, %globaltimer;"));
        k.label(name)?;
        k.line(format!("ld.acquire.gpu.global.u32 {seen}, [{count}];"));
        k.line(format!("setp.eq.u32 {p}, {seen}, {all};"));
        k.line(format!("@{p} bra {over};"));
        k.line(format!(
            "ld.relaxed.gpu.global.u32 {failed}, [{}];",
            self.fault
        ));
        k.line(format!("setp.eq.u32 {p}, {failed}, {INT8_RING_FAULT};"));
        k.line(format!("@{p} bra {over};"));
        k.line(format!("mov.u64 {now}, %globaltimer;"));
        k.line(format!("sub.u64 {now}, {now}, {began};"));
        k.line(format!("setp.lt.u64 {p}, {now}, {PATIENCE};"));
        k.line(format!("@{p} bra {name};"));
        k.line(format!("mov.u32 {failed}, {INT8_RING_FAULT};"));
        k.line(format!(
            "st.relaxed.gpu.global.u32 [{}], {failed};",
            self.fault
        ));
        k.label(&over)?;
        Ok(())
    }

    /// Say that the warp is done with its part of a piece: what its lanes stored, and what they read, comes before the count.
    fn tell(&self, k: &mut KernelBuilder, count: Reg) {
        let [one] = words(k);
        k.line("bar.warp.sync 0xffffffff;");
        k.line("fence.acq_rel.gpu;");
        k.line(format!("setp.eq.u32 {}, {}, 0;", self.p, self.lane));
        k.line(format!("mov.u32 {one}, 1;"));
        k.line(format!(
            "@{} red.relaxed.gpu.global.add.u32 [{count}], {one};",
            self.p
        ));
    }

    /// The requests form one uninterrupted run for each piece even when its first
    /// request precedes the retirement of the current piece. Keep the two token
    /// offsets and the weight copy plan across that run. Only stage zero reads the
    /// descriptor. None of the predicates controlling these transfers are lane
    /// predicates of the multiply loop.
    fn share(
        &self,
        k: &mut KernelBuilder,
        piece: Piece,
        [stage, slot, record]: [Reg; 3],
    ) -> Result<(), EmitError> {
        const _: () = assert!(HEIGHT == 256 && WIDTH == 768 && TOKENS == 88 && LANES == 512);
        const _: () = assert!(TOKEN == 144 && PITCH == 80 && ROW == 68 && PIECE == 16);
        let [to, matrix, first, tokens, width, ring_at, bar] = words(k);
        let down = k.reg(RegClass::Pred);
        let later = k.reg(RegClass::Pred);
        let from = wide(k);
        let offsets: [Reg; 2] = words(k);
        let strides: [Reg; 2] = words(k);
        let live = [0; 2].map(|_| k.reg(RegClass::Pred));
        let bank: [Reg; 3] = words(k);
        k.line(format!("setp.ne.u32 {later}, {stage}, 0;"));
        k.line(format!("@{later} bra stage_address;"));
        k.line(format!("ld.shared.b32 {matrix}, [{record}+{RECORDS}];"));
        k.line(format!(
            "ld.shared.b32 {tokens}, [{record}+{}];",
            RECORDS + 4
        ));
        k.line(format!("mul.lo.u32 {first}, {}, {HEIGHT};", piece.place));
        k.line(format!("setp.eq.u32 {down}, {}, {DOWN};", piece.kind));
        k.line(format!("selp.b32 {width}, {INNER}, {WIDTH}, {down};"));
        k.line(format!(
            "selp.b64 {from}, {}, {}, {down};",
            self.activations, self.input
        ));
        k.line(format!("rem.u32 {ring_at}, {}, {};", piece.tile, self.ring));
        k.line(format!(
            "mul.lo.u32 {ring_at}, {ring_at}, {};",
            TOKENS * ACTIVATED
        ));
        for (i, &offset) in offsets.iter().enumerate() {
            let [index, token, part, ptr] = words(k);
            let take = live[i];
            let indirect = k.reg(RegClass::Pred);
            let scale = k.reg(RegClass::Pred);
            k.line(format!(
                "add.u32 {index}, {}, {};",
                self.thread,
                i * LANES as usize
            ));
            k.line(format!("div.u32 {token}, {index}, 9;"));
            k.line(format!("mad.lo.s32 {part}, {token}, -9, {index};"));
            k.line(format!("setp.lt.u32 {take}, {token}, {tokens};"));
            k.line(format!(
                "setp.lt.and.u32 {indirect}, {token}, {tokens}, !{down};"
            ));
            k.line(format!("mad.lo.u32 {ptr}, {token}, 4, {record};"));
            k.line(format!(
                "mad.lo.u32 {offset}, {token}, {ACTIVATED}, {ring_at};"
            ));
            k.line(format!(
                "@{indirect} ld.shared.b32 {offset}, [{ptr}+{}];",
                RECORDS + 16
            ));
            k.line(format!("setp.eq.u32 {scale}, {part}, 8;"));
            k.line(format!(
                "selp.u32 {}, {PIECE}, {SPAN}, {scale};",
                strides[i]
            ));
            k.line(format!("mad.lo.u32 {offset}, {part}, {PIECE}, {offset};"));
            k.line(format!("@{scale} add.u32 {offset}, {offset}, {width};"));
            k.line(format!("@{scale} sub.u32 {offset}, {offset}, {SPAN};"));
        }
        {
            k.line(format!("@{down} bra plan_columns;"));
            // Five aligned pieces cover an up row even at the last of the four alignments.
            let [row0, tmp] = words(k);
            k.line(format!(
                "mad.lo.u32 {row0}, {}, {ROWS}, {first};",
                self.warp
            ));
            k.line(format!(
                "mad.lo.u32 {row0}, {row0}, {}, {matrix};",
                UP_TURNS * ROW
            ));
            for (i, &offset) in bank.iter().enumerate() {
                let [index, row] = words(k);
                k.line(format!("add.u32 {index}, {}, {};", self.lane, i * 32));
                k.line(format!("div.u32 {row}, {index}, {ROW_PIECES};"));
                // row * 408 + (index - row * 5) * 16
                k.line(format!("mad.lo.u32 {tmp}, {index}, {PIECE}, {row0};"));
                k.line(format!(
                    "mad.lo.u32 {offset}, {row}, {}, {tmp};",
                    UP_TURNS * ROW - PITCH
                ));
            }
            k.line("bra stage_address;");
            k.label("plan_columns")?;
            columns::plan_columns(k, bank, [matrix, first, self.thread], INNER);
        }
        k.label("stage_address")?;
        k.line(format!("mad.lo.u32 {to}, {slot}, {STAGE}, {};", self.base));
        let [dest] = words(k);
        k.line(format!(
            "mad.lo.u32 {dest}, {}, {PIECE}, {to};",
            self.thread
        ));
        for (i, &offset) in offsets.iter().enumerate() {
            let [address] = words(k);
            let ptr = wide(k);
            k.line(format!(
                "mad.lo.u32 {address}, {stage}, {}, {offset};",
                strides[i]
            ));
            k.line(format!("mad.wide.u32 {ptr}, {address}, 1, {from};"));
            k.line(format!(
                "@{} cp.async.cg.shared.global [{dest}+{}], [{ptr}], 16;",
                live[i],
                i * (LANES * PIECE) as usize
            ));
        }
        k.line(format!("add.u32 {to}, {to}, {WEIGHTS};"));
        k.line(format!("@{down} bra share_columns;"));
        {
            let [here] = words(k);
            let active = k.reg(RegClass::Pred);
            k.line(format!("setp.lt.u32 {active}, {}, 16;", self.lane));
            k.line(format!(
                "mad.lo.u32 {here}, {}, {}, {to};",
                self.warp,
                ROWS * PITCH
            ));
            k.line(format!(
                "mad.lo.u32 {here}, {}, {PIECE}, {here};",
                self.lane
            ));
            for (i, &offset) in bank.iter().enumerate() {
                let [address] = words(k);
                let ptr = wide(k);
                let pred = if i == 2 {
                    format!("@{active} ")
                } else {
                    String::new()
                };
                k.line(format!("mad.lo.u32 {address}, {stage}, {ROW}, {offset};"));
                k.line(format!("and.b32 {address}, {address}, -16;"));
                k.line(format!("mad.wide.u32 {ptr}, {address}, 1, {};", self.ups));
                k.line(format!(
                    "{pred}cp.async.cg.shared.global [{here}+{}], [{ptr}], 16;",
                    512 * i
                ));
            }
        }
        k.line("bra transfer_sent;");
        k.label("share_columns")?;
        columns::share(k, bank, self.downs, self.thread, stage, to);
        k.label("transfer_sent")?;
        k.line(format!("mad.lo.u32 {bar}, {slot}, 8, {};", self.base));
        k.line(format!(
            "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{bar}+{ARRIVED}];"
        ));
        Ok(())
    }

    /// Wait until the barrier `at` bytes behind the shared start, one of a stage in room `slot`, is past the phase of that
    /// parity. Every lane that it counts comes: none leaves the program inside a piece.
    fn passes(
        &self,
        k: &mut KernelBuilder,
        [slot, parity]: [Reg; 2],
        at: u32,
        name: &str,
    ) -> Result<(), EmitError> {
        let [bar] = words(k);
        let p = self.p;
        k.line(format!("mad.lo.u32 {bar}, {slot}, 8, {};", self.base));
        k.label(name)?;
        k.line(format!(
            "mbarrier.try_wait.parity.shared::cta.b64 {p}, [{bar}+{at}], {parity};"
        ));
        k.line(format!("@!{p} bra {name};"));
        Ok(())
    }

    /// The warp has read the stage in room `slot`: no lane does behind this.
    fn leave(&self, k: &mut KernelBuilder, slot: Reg) {
        let [bar] = words(k);
        k.line("bar.warp.sync 0xffffffff;");
        k.line("fence.proxy.async.shared::cta;");
        k.line(format!("mad.lo.u32 {bar}, {slot}, 8, {};", self.base));
        k.line(format!("setp.eq.u32 {}, {}, 0;", self.p, self.lane));
        k.line(format!(
            "@{} mbarrier.arrive.shared::cta.b64 _, [{bar}+{LEFT}];",
            self.p
        ));
    }
}

/// The registers of a stage's weights, which are the same for either product.
fn settled(k: &mut KernelBuilder, to: &[Block; 4], from: &[Block; 4]) {
    for (to, from) in to.iter().zip(from) {
        for (to, from) in to.codes.iter().zip(&from.codes) {
            k.line(format!("mov.b32 {to}, {from};"));
        }
        for (to, from) in to.scales[0].iter().zip(&from.scales[0]) {
            k.line(format!("mov.b32 {to}, {from};"));
        }
    }
}

/// Bind the up bank, the down bank, the packet of [`int8_ring_descriptors`] with the rows of codes behind it, the ring's
/// [`INT8_RING_BYTES`], the lines, the first fault word of the pass, and the tiles of the launch and of the ring.
/// # Errors
/// A target that [`int8_rings`] names none of, or invalid PTX.
#[allow(clippy::too_many_lines)]
pub fn int8_ring(target: Target) -> Result<PtxKernel, EmitError> {
    let banks = [Int8Weights::Mxfp4, Int8Weights::Mxfp4Columns];
    if !int8_rings(target, banks) {
        return Err(EmitError::BadOperand("a Nano ring of activations"));
    }
    let mut builder = KernelBuilder::new(target, "nano_int8_mxfp4_ring")?;
    let k = &mut builder;
    k.exact_block([32, WARPS, 1])?;
    k.min_ctas(1);
    k.shared(0, SHARED);
    for name in ["ups", "downs", "input", "activations", "out", "fault"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["tiles", "ring"] {
        k.param(name, ArgKind::U32)?;
    }
    let [lane, warp, thread, base] = words(k);
    let [p, first] = [0; 2].map(|_| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));
    k.line(format!("setp.eq.u32 {first}, {thread}, 0;"));
    k.line(format!("mov.u32 {base}, smem;"));
    let (tiles, input) = (k.ld_param("tiles")?, k.ld_param("input")?);
    let [state, counts] = [wide(k), wide(k)];
    k.line(format!("mad.wide.u32 {state}, {tiles}, {RECORD}, {input};"));
    k.line(format!("add.u64 {counts}, {state}, {COUNTS};"));
    let own = Lanes {
        lane,
        warp,
        thread,
        first,
        base,
        p,
        ups: k.ld_param("ups")?,
        downs: k.ld_param("downs")?,
        input,
        state,
        counts,
        activations: k.ld_param("activations")?,
        fault: k.ld_param("fault")?,
        tiles,
        ring: k.ld_param("ring")?,
    };
    for (at, count) in [(ARRIVED, LANES), (LEFT, WARPS)] {
        for stage in 0..TILE_STAGES {
            let at = at + 8 * stage;
            k.line(format!(
                "@{first} mbarrier.init.shared::cta.b64 [{base}+{at}], {count};"
            ));
        }
    }
    let [none, number] = words(k);
    k.line(format!("mov.u32 {none}, 0;"));
    for number in [0, 8] {
        let at = TAKEN + number + 4;
        k.line(format!("@{first} st.shared.u32 [{base}+{at}], {none};"));
    }
    k.line("fence.proxy.async.shared::cta;");
    k.line("bar.sync 0;");
    k.line(format!("mov.u32 {number}, 0;"));
    let (now, next) = (Piece::new(k), Piece::new(k));
    own.take(k, number, "begun")?;
    own.learn(k, number, now, "first")?;
    // the first piece's record is there for every lane
    k.line("bar.sync 0;");
    k.line(format!("setp.eq.u32 {p}, {}, {NONE};", now.kind));
    k.line(format!("@{p} bra done;"));

    let [g, t] = words(k);
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    let tables = (int8_tables(k), mask_sources(k));
    let reader = columns::TurnedReader::new(k, [lane, g, t, warp], WEIGHTS, tables);
    let bits = [0; 4].map(|_| k.reg(RegClass::B32));
    for reg in bits {
        k.line(format!("mov.b32 {reg}, 0x4b400000;"));
    }
    let sums: Vec<Vec<Reg>> = (0..EIGHTS)
        .map(|_| (0..4).map(|_| k.reg(RegClass::F32)).collect())
        .collect();
    let weights: [Block; 4] = std::array::from_fn(|_| Block {
        codes: words(k),
        scales: vec![[0; 2].map(|_| k.reg(RegClass::F32))],
        factor: None,
        least: None,
    });
    // the stages of the block over all its pieces, the room and the phase of the current one, and whether the first stage of
    // the current piece is still to be asked for
    let [turn, slot, phase, late, stage, turns, tokens, line] = words(k);
    for reg in [turn, slot, phase] {
        k.line(format!("mov.u32 {reg}, 0;"));
    }
    k.line(format!("mov.u32 {late}, 1;"));
    k.line(format!("mov.u32 {}, {NONE};", next.kind));

    k.label("piece")?;
    let record = own.own(k, number, RECORD);
    for (word, behind) in [(tokens, 4), (line, 8)] {
        let at = RECORDS + behind;
        k.line(format!("ld.shared.b32 {word}, [{record}+{at}];"));
    }
    k.line(format!("setp.eq.u32 {p}, {}, {UP};", now.kind));
    k.line(format!("selp.b32 {turns}, {UP_TURNS}, {DOWN_TURNS}, {p};"));
    k.line(format!("mov.u32 {stage}, 0;"));
    for sum in sums.iter().flatten() {
        k.line(format!("mov.b32 {sum}, 0f00000000;"));
    }

    k.label("stage")?;
    // the next piece is taken four stages before the end, so late that no other waits for it long, and known at the third
    let [left, following] = words(k);
    k.line(format!("sub.u32 {left}, {turns}, {stage};"));
    k.line(format!("add.u32 {following}, {number}, 1;"));
    k.line(format!("setp.ne.u32 {p}, {left}, 4;"));
    k.line(format!("@{p} bra taken;"));
    own.take(k, following, "takes")?;
    k.label("taken")?;
    k.line(format!("setp.ne.u32 {p}, {left}, 3;"));
    k.line(format!("@{p} bra known;"));
    own.learn(k, following, next, "next")?;
    k.label("known")?;

    // what is asked for: the current piece's first stage if that had to wait for its tile, and then the stage behind this one
    let asks = Piece::new(k);
    let [ask_stage, ask_slot, ask_record, ahead] = words(k);
    k.line(format!("setp.eq.u32 {p}, {late}, 0;"));
    k.line(format!("@{p} bra ahead;"));
    k.line(format!("mov.u32 {late}, 0;"));
    k.line(format!("setp.eq.u32 {p}, {}, {UP};", now.kind));
    k.line(format!("@{p} bra activated;"));
    let all_ups = (own.count(k, now.tile, false), UPS * WARPS);
    own.wait(k, all_ups, "ups_waits")?;
    k.label("activated")?;
    asks.set(k, now);
    k.line(format!("mov.u32 {ask_stage}, 0;"));
    k.line(format!("mov.u32 {ask_slot}, {slot};"));
    k.line(format!("mov.u32 {ask_record}, {record};"));
    k.line(format!("mov.u32 {ahead}, 0;"));
    k.line("bra room;");
    k.label("ahead")?;
    k.line(format!("mov.u32 {ahead}, 1;"));
    k.line(format!("add.u32 {ask_slot}, {slot}, 1;"));
    k.line(format!("setp.eq.u32 {p}, {ask_slot}, {TILE_STAGES};"));
    k.line(format!("@{p} mov.u32 {ask_slot}, 0;"));
    k.line(format!("add.u32 {ask_stage}, {stage}, 1;"));
    asks.set(k, now);
    k.line(format!("mov.u32 {ask_record}, {record};"));
    k.line(format!("setp.lt.u32 {p}, {ask_stage}, {turns};"));
    k.line(format!("@{p} bra room;"));
    // the first stage of the next piece, unless its tile's ups are not over: then this piece ends first
    k.line(format!("setp.eq.u32 {p}, {}, {NONE};", next.kind));
    k.line(format!("@{p} bra shared;"));
    k.line(format!("setp.eq.u32 {p}, {}, {UP};", next.kind));
    k.line(format!("@{p} bra follows;"));
    let [seen] = words(k);
    let count = own.count(k, next.tile, false);
    k.line(format!("ld.acquire.gpu.global.u32 {seen}, [{count}];"));
    k.line(format!("setp.eq.u32 {p}, {seen}, {};", UPS * WARPS));
    k.line(format!("@{p} bra follows;"));
    k.line(format!("mov.u32 {late}, 1;"));
    k.line("bra shared;");
    k.label("follows")?;
    asks.set(k, next);
    k.line(format!("mov.u32 {ask_stage}, 0;"));
    let behind = own.own(k, following, RECORD);
    k.line(format!("mov.u32 {ask_record}, {behind};"));
    // once every warp has read what was in the room
    k.label("room")?;
    let [asked, parity] = words(k);
    k.line(format!("add.u32 {asked}, {turn}, {ahead};"));
    k.line(format!("setp.lt.u32 {p}, {asked}, {TILE_STAGES};"));
    k.line(format!("@{p} bra free;"));
    // The last use of the current slot or a slot just ahead was in the
    // opposite phase. Only a slot wrapping back to zero has our phase.
    k.line(format!("setp.lt.u32 {p}, {ask_slot}, {slot};"));
    k.line(format!("xor.b32 {parity}, {phase}, 1;"));
    k.line(format!("@{p} mov.u32 {parity}, {phase};"));
    own.passes(k, [ask_slot, parity], LEFT, "leaves")?;
    k.label("free")?;
    own.share(k, asks, [ask_stage, ask_slot, ask_record])?;
    k.line(format!("setp.eq.u32 {p}, {ahead}, 0;"));
    k.line(format!("@{p} bra ahead;"));
    k.label("shared")?;
    own.passes(k, [slot, phase], ARRIVED, "arrives")?;
    let [buffer] = words(k);
    k.line(format!("mad.lo.u32 {buffer}, {slot}, {STAGE}, {base};"));

    k.line(format!("setp.eq.u32 {p}, {}, {DOWN};", now.kind));
    k.line(format!("@{p} bra columns;"));
    {
        // where the lane's row begins in its first piece
        let [row, at, words_at] = words(k);
        k.line(format!("mad.lo.u32 {at}, {}, {WARPS}, {warp};", now.place));
        k.line(format!("mad.lo.u32 {at}, {at}, {ROWS}, {g};"));
        k.line(format!("mul.lo.u32 {at}, {at}, {};", UP_TURNS * ROW));
        k.line(format!("mad.lo.u32 {at}, {stage}, {ROW}, {at};"));
        k.line(format!("and.b32 {at}, {at}, {};", PIECE - 1));
        k.line(format!("mad.lo.u32 {row}, {warp}, {ROWS}, {g};"));
        k.line(format!("mad.lo.u32 {at}, {row}, {PITCH}, {at};"));
        k.line(format!("add.u32 {at}, {at}, {buffer};"));
        k.line(format!("add.u32 {at}, {at}, {WEIGHTS};"));
        k.line(format!("mad.lo.u32 {words_at}, {t}, 4, {at};"));
        let own =
            [0, 1, 2, 3].map(|b| whole_words(k, Some(tables), [at, words_at], ROWS / 2 * PITCH, b));
        settled(k, &weights, &own);
    }
    k.line("bra products;");
    k.label("columns")?;
    reader.turn(k, buffer);
    k.line("bar.warp.sync 0xffffffff;");
    let turned = [0, 1, 2, 3].map(|b| reader.block(k, buffer, b));
    settled(k, &weights, &turned);
    k.label("products")?;
    // the lane's row of eight tokens' codes, of the first pair of blocks and of the second, and the scales of token `2 t`
    let [token, first_codes, last_codes, steps] = words(k);
    k.line(format!("and.b32 {token}, {lane}, 7;"));
    k.line(format!("shr.u32 {first_codes}, {lane}, 3;"));
    k.line(format!("mul.lo.u32 {first_codes}, {first_codes}, {PIECE};"));
    k.line(format!(
        "mad.lo.u32 {first_codes}, {token}, {TOKEN}, {first_codes};"
    ));
    k.line(format!("add.u32 {first_codes}, {first_codes}, {buffer};"));
    k.line(format!(
        "add.u32 {last_codes}, {first_codes}, {};",
        4 * PIECE
    ));
    k.line(format!("mad.lo.u32 {steps}, {t}, {}, {buffer};", 2 * TOKEN));
    let addends = addends(k, &weights);
    // A full tile needs no branch between fragments. Limit the register
    // lifetime of the independent products by keeping one compiler boundary
    // per group. Short tiles stop before their first unfilled fragment.
    k.line(format!("setp.lt.u32 {p}, {tokens}, {TOKENS};"));
    k.line(format!("@{p} bra partial_tile;"));
    for partial in [false, true] {
        if partial {
            k.line("bra multiplied;");
            k.label("partial_tile")?;
        }
        for (j, totals) in (0_u32..).zip(&sums) {
            if partial && j > 0 {
                k.line(format!("setp.le.u32 {p}, {tokens}, {};", MMA_TOKENS * j));
                k.line(format!("@{p} bra multiplied;"));
            }
            let at = j * MMA_TOKENS * TOKEN;
            let steps = (steps, [at + SPAN, at + TOKEN + SPAN]);
            let codes = ([first_codes, last_codes], at);
            if partial || j.is_multiple_of(4) {
                k.line("bar.warp.sync 0xffffffff;");
            }
            span_sum(k, (&weights, addends), codes, steps, bits, totals)?;
        }
    }
    k.label("multiplied")?;
    k.line(format!("add.u32 {stage}, {stage}, 1;"));
    k.line(format!("setp.eq.u32 {p}, {stage}, {turns};"));
    k.line(format!("@{p} bra whole;"));
    own.leave(k, slot);
    after(k, p, [turn, slot, phase]);
    k.line("bra stage;");

    k.label("whole")?;
    k.line(format!("setp.eq.u32 {p}, {}, {DOWN};", now.kind));
    k.line(format!("@{p} bra lines;"));
    {
        // the first warp waits for the readers of the tile that had this place, and the block's barrier passes that on. No warp
        // multiplies the stage any more behind it, whose room the codes take on their way out.
        k.line(format!("setp.ne.u32 {p}, {warp}, 0;"));
        k.line(format!("@{p} bra read;"));
        k.line(format!("setp.lt.u32 {p}, {}, {};", now.tile, own.ring));
        k.line(format!("@{p} bra read;"));
        let [before] = words(k);
        k.line(format!("sub.u32 {before}, {}, {};", now.tile, own.ring));
        let all_downs = (own.count(k, before, true), DOWNS * WARPS);
        own.wait(k, all_downs, "downs_waits")?;
        k.label("read")?;
        k.line("bar.sync 0;");
        let place = place(k, &own, [g, t], now, INNER);
        let [at] = words(k);
        k.line(format!("rem.u32 {at}, {}, {};", now.tile, own.ring));
        k.line(format!("mul.lo.u32 {at}, {at}, {TOKENS};"));
        store_coded(
            k,
            (matrix(Int8Weights::Mxfp4), WIDTH),
            [own.activations, buffer],
            &sums,
            &place,
            [tokens, at],
        );
        let count = own.count(k, now.tile, false);
        own.tell(k, count);
    }
    k.line("bra stored;");
    k.label("lines")?;
    {
        let count = own.count(k, now.tile, true);
        own.tell(k, count);
        let place = place(k, &own, [g, t], now, WIDTH);
        let to = k.ld_param("out")?;
        store(
            k,
            (Int8Codes::Eight, to, false),
            &sums,
            &place,
            [tokens, line],
        );
    }
    k.label("stored")?;
    own.leave(k, slot);
    after(k, p, [turn, slot, phase]);
    k.line(format!("add.u32 {number}, {number}, 1;"));
    now.set(k, next);
    k.line(format!("setp.ne.u32 {p}, {}, {NONE};", now.kind));
    k.line(format!("@{p} bra piece;"));
    k.label("done")?;
    k.line("ret;");
    builder.finish()
}

/// Go on to the block's next stage, its room and its phase.
fn after(k: &mut KernelBuilder, p: Reg, [turn, slot, phase]: [Reg; 3]) {
    k.line(format!("add.u32 {turn}, {turn}, 1;"));
    k.line(format!("add.u32 {slot}, {slot}, 1;"));
    k.line(format!("setp.eq.u32 {p}, {slot}, {TILE_STAGES};"));
    k.line(format!("@{p} mov.u32 {slot}, 0;"));
    k.line(format!("@{p} xor.b32 {phase}, {phase}, 1;"));
}

/// The lane's rows of a piece of a product of so many `rows`.
fn place(k: &mut KernelBuilder, own: &Lanes, [g, t]: [Reg; 2], piece: Piece, rows: u32) -> Lane {
    let [all, first] = words(k);
    k.line(format!("mov.u32 {all}, {rows};"));
    k.line(format!(
        "mad.lo.u32 {first}, {}, {WARPS}, {};",
        piece.place, own.warp
    ));
    k.line(format!("mul.lo.u32 {first}, {first}, {ROWS};"));
    Lane {
        lane: own.lane,
        g,
        t,
        rows: all,
        own: first,
        first,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces of a launch in the order in which the counter hands them out: what [`Lanes::learn`] works out of a number.
    fn order(tiles: u32) -> Vec<(u32, u32, u32)> {
        let lead = tiles.min(LEAD);
        let whole = tiles - lead;
        (0..tiles * PIECES)
            .map(|taken| {
                if taken < lead * UPS {
                    return (UP, taken / UPS, taken % UPS);
                }
                let rest = taken - lead * UPS;
                if rest >= whole * PIECES {
                    let rest = rest - whole * PIECES;
                    return (DOWN, rest / DOWNS + whole, rest % DOWNS);
                }
                let (tile, place) = (rest / PIECES, rest % PIECES);
                if place < UPS {
                    (UP, tile + lead, place)
                } else {
                    (DOWN, tile, place - UPS)
                }
            })
            .collect()
    }

    /// Every piece is handed out once, and all that a piece waits for has a smaller number: with that the smallest piece that is
    /// not over waits for nobody. A ring of [`LEAD`] tiles would not do.
    #[test]
    fn a_piece_waits_for_smaller_numbers_alone() {
        for tiles in [1, 2, 3, 4, 5, 12, 13, 100] {
            let order = order(tiles);
            let mut all = order.clone();
            all.sort_unstable();
            all.dedup();
            assert_eq!(all.len(), order.len());
            assert!(all.iter().all(|&(kind, tile, place)| {
                tile < tiles && place < [UPS, DOWNS][kind as usize]
            }));
            let last = |kind: u32, tile: u32| {
                let own = |piece: &(u32, u32, u32)| (piece.0, piece.1) == (kind, tile);
                order.iter().rposition(own).unwrap()
            };
            let stands = |ring: u32| {
                order.iter().enumerate().any(|(number, &(kind, tile, _))| {
                    kind == DOWN && last(UP, tile) > number
                        || kind == UP && tile >= ring && last(DOWN, tile - ring) > number
                })
            };
            assert!((LEAD + 1..=24).all(|ring| !stands(ring)), "{tiles} tiles");
            assert_eq!(stands(LEAD), tiles > LEAD, "{tiles} tiles");
        }
    }

    /// The packet has a record a tile and zeros behind them, no more than the room that is charged for it, and what does not
    /// belong together is refused without a byte.
    #[test]
    fn a_packet_is_its_tiles_and_a_state_of_zeros() {
        let bank = 512 * u64::from(MATRIX);
        let jobs: Vec<_> = (0..89).map(|t| (3, t)).chain([(511, 4)]).collect();
        let bytes = int8_ring_header(&jobs);
        assert!(bytes <= int8_ring_room(jobs.len()));
        let sizes = [89 * int8_row_bytes(WIDTH as usize), jobs.len() * 4 * 768];
        let mut packet = vec![0xa5; bytes];
        let (tiles, grid) =
            int8_ring_descriptors([bank; 2], &jobs, bytes, sizes, [12, 48], &mut packet).unwrap();
        assert_eq!((tiles, grid.grid), (3, [48, 1, 1]));
        assert_eq!(grid.dynamic_shared_bytes, SHARED);
        let word = |at: usize| u32::from_le_bytes(packet[at..at + 4].try_into().unwrap());
        for (tile, own) in [[3, 88, 0], [3, 1, 88], [511, 1, 89]].iter().enumerate() {
            let at = tile * RECORD as usize;
            assert_eq!(
                [0, 4, 8].map(|i| word(at + i)),
                [own[0] * MATRIX, own[1], own[2]]
            );
        }
        assert!(packet[3 * RECORD as usize..].iter().all(|&byte| byte == 0));
        // a card of more processors than pieces has a block a piece
        let few = int8_ring_descriptors([bank; 2], &jobs, bytes, sizes, [12, 99], &mut packet);
        assert_eq!(few.unwrap().1.grid, [3 * PIECES, 1, 1]);

        let mut kept = vec![0xa5; bytes];
        let mut refused = |banks, at, sizes, on, less: usize| {
            let own = &mut kept[less..];
            assert!(int8_ring_descriptors(banks, &jobs, at, sizes, on, own).is_none());
            assert!(own.iter().all(|&byte| byte == 0xa5));
        };
        refused([bank, bank / 2], bytes, sizes, [12, 48], 0);
        refused([bank / 2; 2], bytes, sizes, [12, 48], 0);
        refused([bank; 2], bytes - 16, sizes, [12, 48], 0);
        refused([bank; 2], bytes, [sizes[0], sizes[1] - 4], [12, 48], 0);
        refused([bank; 2], bytes, [sizes[0] / 89, sizes[1]], [12, 48], 0);
        refused([bank; 2], bytes, sizes, [LEAD, 48], 0);
        refused([bank; 2], bytes, sizes, [12, 0], 0);
        refused([bank; 2], bytes, sizes, [12, 48], 16);
    }

    /// Only the card whose down banks lie by columns has the program.
    #[test]
    fn one_target_has_the_ring() {
        let banks = [Int8Weights::Mxfp4, Int8Weights::Mxfp4Columns];
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            assert_eq!(int8_rings(target, banks), target == Target::Sm121a);
            assert_eq!(int8_ring(target).is_ok(), target == Target::Sm121a);
        }
        assert!(!int8_rings(Target::Sm121a, [Int8Weights::Mxfp4; 2]));
    }
}
