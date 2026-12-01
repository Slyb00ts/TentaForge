// =============================================================================
// File: graph_engine.rs
// Description: The Metal side of the tensor-graph group (ADR-0045): one dispatch per node of an admitted program, run on a seat's arena over the load's weights, the request's inputs and its outputs.
// Example: let seconds = engine.run(device, &job, &mut arena, &mut weights, &inputs, &mut outputs)?;
// =============================================================================

//! **One buffer a kind of value.** The arena, the outputs, the weights and the inputs are four
//! buffers a kernel is handed whole; a value is named by its space and byte offset, so a node reads
//! an operand wherever the program's own plan put it. The program is the shared one
//! (`tenta_schedule::graph`), unfused: every node a dispatch, in program order, on a serial
//! encoder, so a dispatch sees the writes of the ones before it.
//!
//! **Every element is f32 and every sum is the reference's**: a convolution adds one product at a
//! time in the reference's order (the kernel is compiled with contraction off), so its result is
//! the reference's bit for bit. The shape-moving nodes read through per-axis offset maps the host
//! builds for the request's symbols.

mod chain;

use crate::device::{MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline};
use crate::error::MetalError;
pub(crate) use crate::graph_host::{
    ByteInput, MATRIX_CONV_CHANNELS, MATRIX_ODD_CHANNELS, MATRIX_STRIDED_COLUMNS, TapFilter,
    row_on_the_matrix_units, tap_filter_bytes, tap_weight_bytes,
};
use std::collections::BTreeMap;
use tenta_schedule::graph::{
    FusedProgram, FusedStep, GraphOp, GraphProgram, GroupMember, GroupSource, ValueLocation,
};

pub(crate) const SOURCE: &str = include_str!("graph.metal");
pub(crate) const WORDS: usize = 64;
pub(crate) const GROUP_THREADS: usize = 256;
/// The consecutive elements a thread of `g_byte_table` runs (the kernel's `BYTE_RUN`, held to this
/// one by `graph_byte_tests`).
pub(crate) const BYTE_RUN: usize = 8;
/// The (output channels, columns) register tiles `g_conv_tiled` is instantiated for.
pub(crate) const CONV_TILES: [(u32, u32); 12] = [
    (8, 4),
    (8, 2),
    (4, 4),
    (4, 2),
    (4, 1),
    (2, 4),
    (2, 2),
    (2, 1),
    (1, 8),
    (1, 4),
    (1, 2),
    (1, 1),
];
/// The dispatch after which a graph run commits what it has encoded, and the stride after that.
const FIRST_FLUSH: usize = 48;
const FLUSH_EVERY: usize = 192;
/// Rank bound of a map-read node (the head grammar bounds every rank by 8).
const MAP_RANK: usize = 8;

/// The register tile of a convolution with `m` output channels in groups of `per_group`, `wo`
/// columns and `outputs` values in all. A thread computes as many values as keep at least
/// `TILE_THREADS` threads on the device (a small map has too few values to tile deeply: measured,
/// a 13 by 13 map is fastest at one value a thread), the channels first (as many as divide the
/// group's), then columns.
fn conv_tile(m: u32, per_group: u32, wo: u32, outputs: u64) -> (u32, u32) {
    const TILE_THREADS: u64 = 12_288;
    let mut values = 1_u32;
    while values < 32 && outputs / u64::from(values * 2) >= TILE_THREADS {
        values *= 2;
    }
    let wanted = match values {
        1 => 1,
        2 | 4 => 2,
        8 | 16 => 4,
        _ => 8,
    };
    let channels = [8_u32, 4, 2, 1]
        .into_iter()
        .find(|c| *c <= wanted && m.is_multiple_of(*c) && per_group.is_multiple_of(*c))
        .unwrap_or(1);
    // The columns: what is left of the values, at most as many as the tiles are built for.
    let widest = if channels == 1 { 8 } else { 4 };
    let columns = (values / channels)
        .clamp(1, widest)
        .min(wo.next_power_of_two());
    (channels, columns.max(if channels == 8 { 2 } else { 1 }))
}

/// **Which convolutions the matrix-unit kernel `g_conv_mu` takes: a function of the convolution's
/// own shape and of where its filter lies, nothing else** (never of a batch, a seat, a client
/// count, the load or an entry point; a larger batch runs more cells of the same sums). One group,
/// stride 1, dilation 1, at least [`MATRIX_CONV_CHANNELS`] output channels, and either
///
/// - a 1x1 kernel with no padding, at least eight positions and input channels a multiple of
///   eight (its filter is read where it lies, and a channel padded there would turn an infinity
///   into a NaN), or
/// - a 3x3 kernel whose filter is a weight of the load (the kernel reads the load's copy of it with
///   the taps outermost, [`tap_weights`]), input channels a multiple of eight or at least
///   `MATRIX_ODD_CHANNELS` (the channels past the last whole block of eight are gathered with
///   zeros), at most one column of padding at each end of a row and
///   at least `MATRIX_CONV_COLUMNS` output columns (so no tile lies at both ends of a row).
///
/// A 3x3 kernel at stride 2 is [`conv_strided_on_the_matrix_units`]'s; depthwise and grouped
/// convolutions keep the register tiles and the reference's order.
pub(crate) fn conv_on_the_matrix_units(words: &[u32; WORDS]) -> bool {
    let [c, h, wd, m, cg, kh, kw, ho, wo] =
        [10, 11, 12, 13, 14, 15, 16, 17, 18].map(|slot| words[slot]);
    let one_group = words[25] == m && c == cg;
    let unit_steps = words[19] == 1 && words[20] == 1 && words[23] == 1 && words[24] == 1;
    let shape = match (kh, kw) {
        (1, 1) => (ho, wo) == (h, wd) && words[21] == 0 && words[22] == 0 && h * wd >= 8,
        (3, 3) => {
            words[4] == 2
                && row_on_the_matrix_units(words[22], wd, wo)
                && filter_of_the_matrix_units(words)
        }
        _ => false,
    };
    let channels = c.is_multiple_of(8) || (kh * kw > 1 && c >= MATRIX_ODD_CHANNELS);
    one_group && unit_steps && shape && channels && m >= MATRIX_CONV_CHANNELS
}

/// The load's word on a 2-D filter (`graph_host::filter_on_the_matrix_units`), from a Conv's
/// parameter words: both matrix-unit rules of a 3x3 kernel ask it, so a Conv the load judged off the
/// matrix units (one it folded a Pad into, `graph_host::conv_takes_a_pad`) runs on none at any extent.
fn filter_of_the_matrix_units(words: &[u32; WORDS]) -> bool {
    let [c, m, cg, kh, kw] = [10, 13, 14, 15, 16].map(|slot| u64::from(words[slot]));
    let one_group = u64::from(words[25]) == m && c == cg;
    crate::graph_host::filter_on_the_matrix_units(
        if one_group { 1 } else { 2 },
        [m, cg, kh, kw],
        &[u64::from(words[19]), u64::from(words[20])],
        &[u64::from(words[23]), u64::from(words[24])],
    )
}

/// **Which convolutions the strided matrix-unit kernel `g_conv_mu_s2` takes: a function of the
/// convolution's own shape and of where its filter lies, nothing else.** One group, a 3x3 kernel
/// at stride 2 both ways and dilation 1 whose filter is a weight of the load, input channels a
/// multiple of eight, at least [`MATRIX_CONV_CHANNELS`] output channels and at least
/// [`MATRIX_STRIDED_COLUMNS`] output columns (one tile of eight). Any padding: the kernel gathers
/// its columns and a column on the padding is a zero.
pub(crate) fn conv_strided_on_the_matrix_units(words: &[u32; WORDS]) -> bool {
    let [c, m, cg, kh, kw, wo] = [10, 13, 14, 15, 16, 18].map(|slot| words[slot]);
    filter_of_the_matrix_units(words)
        && words[25] == m
        && c == cg
        && (kh, kw) == (3, 3)
        && words[19] == 2
        && words[20] == 2
        && words[23] == 1
        && words[24] == 1
        && words[4] == 2
        && c.is_multiple_of(8)
        && m >= MATRIX_CONV_CHANNELS
        && wo >= MATRIX_STRIDED_COLUMNS
}

/// The rows from which a Softmax gives a row one thread (`g_softmax_serial`) and not a SIMD group
/// (`g_softmax`). Measured on the M5-class device, one dispatch: 4,096 rows of 64 are 1.54 times
/// faster a thread a row (25.0 -> 16.2 us), 512 rows of 64 are 2.4 times slower (6.4 -> 15.5 us).
/// The row's length did not move the limit over what was measured (4,096 rows of 256: 86.7 -> 57.5
/// us; 512 rows of 256: 19.3 -> 56.0 us); no row longer than 256 was measured at 4,096 rows.
pub(crate) const SOFTMAX_THREAD_ROWS: u64 = 4096;

/// **Whether a Softmax gives each row one thread**: many rows fill the device with a thread each,
/// and a SIMD group a row then only waits on its neighbours' lanes; few rows leave it idle, and a
/// row's 32 lanes use it. Both kernels answer the same bits
/// (`graph_softmax_tests::the_row_softmax_equals_the_serial_kernel_bit_for_bit`), so the row count
/// may choose.
pub(crate) const fn softmax_rows_take_a_thread(rows: u64) -> bool {
    rows >= SOFTMAX_THREAD_ROWS
}

/// The dispatches of the last list the engine built for a request (after its chains were joined):
/// the card controls' count.
#[cfg(test)]
pub(crate) static LAST_LIST_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Of those, the dispatches on a pipeline built for their chain ([`GraphEngine::prepare`]).
#[cfg(test)]
pub(crate) static LAST_LIST_OWN_PIPELINES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// The most cells a block of a cell's sum (a tap's eight input channels) at which a matrix-unit
/// convolution splits each cell's sum over a threadgroup. Measured on the M5-class device, one
/// convolution on the card: a 1x1 of 384 > 384 at 13x13 (264 cells of 48 blocks, 5.5 a block) is
/// 1.27 times faster split, a 3x3 of 64 > 64 at 40x40 (480 cells of 72 blocks, 6.7 a block) 1.17
/// times slower.
pub(crate) const MATRIX_SPLIT_CELLS_A_BLOCK: u64 = 6;

/// **Which convolutions the row product `g_conv_row` takes: a function of the convolution's own
/// shape, nothing else** (never of a batch, a seat or a caller; a larger batch runs more outputs of
/// the same sums). A 1x1 kernel with no padding over a plane of one position, so the output's plane
/// is one position at any stride: the reduce and the expand of a squeeze-and-excitation block. The
/// register tiles ran such a Conv before (no other rule takes a plane of one position), and the
/// row product answers their bits (`graph_conv_tests` holds the two to the same bytes).
pub(crate) fn conv_plane_is_one_position(words: &[u32; WORDS]) -> bool {
    let [h, wd, kh, kw, ho, wo] = [11, 12, 15, 16, 17, 18].map(|slot| words[slot]);
    (h, wd, kh, kw, ho, wo) == (1, 1, 1, 1, 1, 1) && words[21] == 0 && words[22] == 0
}

/// **Whether a matrix-unit convolution splits each cell's sum over a threadgroup's eight SIMD
/// groups** (`g_conv_mu_split`, `g_conv_mu_s2_split`): a function of the convolution's shape
/// alone, the `cells` of one batch element against the `blocks` of a cell's sum (taps by input
/// channels over eight). A convolution of few cells and long sums leaves the device idle with a
/// SIMD group a cell; split, a cell is a threadgroup and an element is its eight partial sums in
/// the order of the groups. One of many cells and short sums keeps a SIMD group a cell.
pub(crate) const fn conv_cells_are_split(cells: u64, blocks: u64) -> bool {
    cells <= MATRIX_SPLIT_CELLS_A_BLOCK * blocks
}

/// The parameter word of a `g_conv_mu` step that names where its filter's copy with the taps
/// outermost lies in the load's tap weights (bytes).
pub(crate) const TAP_WORD: usize = 29;

/// **A filter `[m][c][kh][kw]` with the taps outermost, `[m][kh * kw][c up to a multiple of 8]`**:
/// eight channels of one tap are eight neighbours, which is what a matrix unit loads. The values
/// are the filter's own, with zeros after a tap's last channel up to the block of eight.
/// After them, a word an output channel: bit `t` set where the channel's filter holds a value that
/// is not finite at tap `t`, and bit `16 + t` where it holds a NaN there. The reference multiplies the
/// padding's zeros by the filter, so such a tap on the padding makes the output a NaN; `g_conv_mu` sums
/// no padding and reads the word: its low half for `f32` operands, its high half under one binary16 term
/// (an infinity is clamped to a finite term there, a NaN stays a NaN). The matrix units take kernels of
/// at most nine taps.
pub(crate) fn tap_weights(filter: &[u8], m: usize, c: usize, taps: usize) -> Vec<u8> {
    let held = c.next_multiple_of(8);
    let values = m * held * taps * 4;
    let mut out = vec![0_u8; tap_weight_bytes(m, c, taps)];
    for co in 0..m {
        let mut not_finite = 0_u32;
        for channel in 0..c {
            for tap in 0..taps {
                let from = ((co * c + channel) * taps + tap) * 4;
                let to = ((co * taps + tap) * held + channel) * 4;
                let value: [u8; 4] = [
                    filter[from],
                    filter[from + 1],
                    filter[from + 2],
                    filter[from + 3],
                ];
                let v = f32::from_le_bytes(value);
                if !v.is_finite() {
                    not_finite |= 1 << tap;
                }
                if v.is_nan() && tap < 16 {
                    not_finite |= 1 << (16 + tap);
                }
                out[to..to + 4].copy_from_slice(&value);
            }
        }
        out[values + co * 4..values + co * 4 + 4].copy_from_slice(&not_finite.to_le_bytes());
    }
    out
}

fn invalid(reason: impl Into<String>) -> MetalError {
    MetalError::InvalidShape {
        kernel: "graph",
        reason: reason.into(),
    }
}

/// The kernels of the graph programs, compiled once a device for each operand term count a load asks.
pub(crate) struct GraphEngine {
    /// The compiled kernels, from which a chain's own pipeline is built ([`GraphEngine::fixed_chain`]).
    library: crate::device::MetalLibrary,
    /// The pipelines built for one chain each, in the order they were asked for; a place is filled
    /// once and never emptied, so a kept list names one by its place after the engine's own.
    fixed: Vec<std::sync::OnceLock<FixedChain>>,
    /// The one-thread-per-output reference convolution, run by the tests beside the tiled ones.
    #[cfg(test)]
    pub(crate) conv_reference: MetalPipeline,
    /// The register tiles: (output channels, columns, the pipeline, its pipeline with an epilogue
    /// chain), largest first.
    conv_tiles: Vec<(u32, u32, MetalPipeline, MetalPipeline)>,
    conv_pointwise: MetalPipeline,
    conv_pointwise_chained: MetalPipeline,
    conv_tap: MetalPipeline,
    conv_row: MetalPipeline,
    conv_row_chained: MetalPipeline,
    resize_linear: MetalPipeline,
    conv_matrix: MetalPipeline,
    conv_matrix_chained: MetalPipeline,
    conv_strided: MetalPipeline,
    conv_strided_chained: MetalPipeline,
    conv_split: MetalPipeline,
    conv_split_chained: MetalPipeline,
    conv_strided_split: MetalPipeline,
    conv_strided_split_chained: MetalPipeline,
    maxpool: MetalPipeline,
    map: MetalPipeline,
    unary: MetalPipeline,
    chain: MetalPipeline,
    batchnorm: MetalPipeline,
    gap: MetalPipeline,
    pub(crate) convt: MetalPipeline,
    reduce_mean: MetalPipeline,
    softmax: MetalPipeline,
    softmax_serial: MetalPipeline,
    pick_row: MetalPipeline,
    pub(crate) matmul: MetalPipeline,
    pub(crate) matmul_tile: MetalPipeline,
    pub(crate) matmul_row: MetalPipeline,
    /// `g_matmul_row` with the chain of words 31..63 in its epilogue (a Gemm's bias and its activation).
    matmul_row_chained: MetalPipeline,
    avgpool: MetalPipeline,
    cast: MetalPipeline,
    byte_table: MetalPipeline,
    where_: MetalPipeline,
    embedding: MetalPipeline,
    layernorm: MetalPipeline,
    layernorm_row: MetalPipeline,
}

/// What one request needs to run: the program, its dispatch list, the request's symbols and the
/// weights' offsets in the load's span.
pub(crate) struct GraphJob<'a> {
    pub(crate) program: &'a GraphProgram,
    pub(crate) fused: &'a FusedProgram,
    /// The dispatches the load's placement took out: `(the step of fused.steps, its dispatch)`, ascending.
    pub(crate) elided: &'a [(usize, usize)],
    /// The dispatches the load decided run as one: each group's members by their step of
    /// `fused.steps`, with their operands.
    pub(crate) groups: &'a [Vec<GroupMember>],
    /// The Convs that read a folded Pad's input, by node, each with the padding it runs with,
    /// `[top, left, bottom, right]` (`graph_host::plan_graph_list`); ascending.
    pub(crate) pads: &'a [(usize, [u64; 4])],
    pub(crate) symbols: &'a BTreeMap<u32, (u64, u64)>,
    pub(crate) weight_offsets: &'a [u64],
    /// The program's folded ports of bytes (`tenta_schedule::byte_input`), each with its table: a
    /// request brings such a port's bytes and the nodes read the table's values.
    pub(crate) bytes: &'a [ByteInput],
}

/// The memory a run works in: what its load keeps between runs, an arena for each request of the
/// call (request `i` on `arenas[i]`, a seat's each) and the load's weights span.
pub(crate) struct RunMemory<'a, 'b> {
    pub(crate) kept: &'a mut KeptRun,
    pub(crate) arenas: &'a mut [&'b mut MetalBuffer],
    pub(crate) weights: &'a mut MetalBuffer,
    /// **The call's first seat**: request `i` takes the inputs and outputs buffers of seat `first + i` and the call's
    /// geometry is its set's own (ABI 67: two calls in flight on one load hold disjoint seats and write nothing in
    /// common). `arenas` are already the call's seats'.
    pub(crate) first: usize,
    /// **Where an enqueued call's committed batch goes** (ABI 67): with it the run commits and answers without waiting
    /// or reading the outputs back; [`GraphEngine::read_outputs`] reads them once the batch is finished. Without it the
    /// run waits and writes `outputs`.
    pub(crate) in_flight: Option<&'a mut Option<crate::device::MetalInFlight>>,
}

/// One kept dispatch list: the kernels by their place in [`GraphEngine::pipelines`], each with its
/// parameter words and thread count, and the geometry words they read.
struct KeptList {
    symbols: BTreeMap<u32, (u64, u64)>,
    input_lengths: Vec<usize>,
    steps: Vec<(usize, [u32; WORDS], usize)>,
    geometry: std::sync::Arc<[u32]>,
}

/// **A run's taken buffers between their take and their put-back**: dropped with any left in it (a panic or a refusal
/// on the way), it leaks them, since a call in flight may still read the load's weights span and tap weights.
struct HeldSet(Vec<MetalBuffer>);

impl Drop for HeldSet {
    fn drop(&mut self) {
        for buffer in self.0.drain(..) {
            std::mem::forget(buffer);
        }
    }
}

/// A seat set's geometry buffer and the words it holds ([`KeptRun`]'s `set_geometry`).
type SetGeometry = (Option<MetalBuffer>, Option<std::sync::Arc<[u32]>>);

/// **What a load keeps between its runs** so a request does not pay for what the one before it
/// already made: the dispatch lists of the last few request shapes (a list is a function of the
/// load, the request's symbols and its inputs' lengths, nothing else), the buffers its seal made
/// ([`KeptRun::at_load`]: a seat's inputs and outputs, the filters' tap weights) and a run's small
/// ones (the geometry words, and the stand-ins that sit in the arenas' and the weights' places
/// while a run holds them). Every byte a run reads from a kept buffer is one that run wrote or
/// the load's own, so a kept buffer answers what a fresh one would.
#[derive(Default)]
pub(crate) struct KeptRun {
    lists: Vec<std::sync::Arc<KeptList>>,
    /// The inputs' and the outputs' buffers, one of each a seat, each as large as the load's
    /// ports at their largest: made at the seal, off the load's promise.
    inputs: Vec<Option<MetalBuffer>>,
    outputs: Vec<Option<MetalBuffer>>,
    geometry: Option<MetalBuffer>,
    /// **The words `geometry` holds**, where they are a kept list's: a run of that list again writes nothing there (no
    /// kernel writes the geometry, and only a run of another list or a wipe changes it). A pose request's list is 1.4 MB
    /// of words that were cloned and written again at every run.
    geometry_holds: Option<std::sync::Arc<[u32]>>,
    /// **The geometry of the seat sets that begin past seat 0**, by their first seat, each with the words it holds
    /// (ABI 67): a call in flight reads its set's geometry while the next call writes its own.
    set_geometry: BTreeMap<usize, SetGeometry>,
    stand_ins: Vec<MetalBuffer>,
    /// The load's filters with the taps outermost ([`tap_weights`]), one after another, for the
    /// convolutions `g_conv_mu` and `g_conv_mu_s2` may run ([`tap_filters`]): where each lies and the buffer that
    /// holds them. A function of the load's weights, written once at the seal.
    tap_homes: Vec<(TapFilter, usize)>,
    taps: Option<MetalBuffer>,
}

impl KeptRun {
    /// **What a load holds for its runs, made once**: `taps` filled with the tap weights of
    /// `filters` read from `weights` (at least [`tap_filter_bytes`] long), a seat's `inputs`
    /// and `outputs` buffers, one pair a seat, and the `stand_ins` that sit in the arenas' and
    /// the weights' places while a run holds them, one a seat and one more.
    ///
    /// # Errors
    /// A filter outside the weights, or a `taps` buffer too short for the filters.
    pub(crate) fn at_load(
        filters: &[TapFilter],
        mut taps: MetalBuffer,
        weights: &MetalBuffer,
        inputs: Vec<MetalBuffer>,
        outputs: Vec<MetalBuffer>,
        stand_ins: Vec<MetalBuffer>,
    ) -> Result<Self, MetalError> {
        if taps.as_bytes().len() < tap_filter_bytes(filters) {
            return Err(invalid("a tap weights buffer shorter than the filters"));
        }
        let source = weights.as_bytes();
        let mut tap_homes = Vec::with_capacity(filters.len());
        let mut home = 0_usize;
        for filter in filters {
            let (offset, m, c, count) = (
                filter.0 as usize,
                filter.1 as usize,
                filter.2 as usize,
                filter.3 as usize,
            );
            let values = source
                .get(offset..offset + m * c * count * 4)
                .ok_or_else(|| invalid("a filter outside the weights"))?;
            let bytes = tap_weight_bytes(m, c, count);
            taps.as_bytes_mut()[home..home + bytes]
                .copy_from_slice(&tap_weights(values, m, c, count));
            tap_homes.push((*filter, home));
            home += bytes;
        }
        Ok(Self {
            lists: Vec::new(),
            inputs: inputs.into_iter().map(Some).collect(),
            outputs: outputs.into_iter().map(Some).collect(),
            geometry: None,
            geometry_holds: None,
            set_geometry: BTreeMap::new(),
            stand_ins,
            tap_homes,
            taps: Some(taps),
        })
    }

    /// Names every `g_conv_mu` and `g_conv_mu_s2` step of `steps` with a 2-D kernel the home of its filter's tap
    /// weights ([`TAP_WORD`]).
    fn name_tap_weights(
        &self,
        engine: &GraphEngine,
        steps: &mut [Step<'_>],
    ) -> Result<(), MetalError> {
        for step in steps.iter_mut() {
            let [m, c, kh, kw] = [13, 10, 15, 16].map(|slot| step.words[slot]);
            if !engine.reads_tap_weights(step.pipeline) || kh * kw == 1 {
                continue;
            }
            let filter = (step.words[5], m, c, kh * kw);
            let home = self
                .tap_homes
                .iter()
                .find(|(known, _)| *known == filter)
                .map(|(_, home)| *home)
                .ok_or_else(|| invalid("a convolution whose filter the load did not copy"))?;
            step.words[TAP_WORD] = word(home as u64)?;
        }
        Ok(())
    }

    /// A seat's kept buffer, which must hold `bytes`: the load made it for its ports at their
    /// largest, so a request it admitted fits.
    fn seat_buffer(
        kept: &mut Option<MetalBuffer>,
        bytes: usize,
    ) -> Result<&mut MetalBuffer, MetalError> {
        kept.as_mut()
            .filter(|buffer| buffer.as_bytes().len() >= bytes)
            .ok_or_else(|| invalid("a request past the buffers its load made for a seat"))
    }

    /// The lists kept a load: a detector has one request shape, a graph with free extents (a page
    /// of text) a few.
    const LISTS: usize = 8;

    fn list_of(
        &mut self,
        symbols: &BTreeMap<u32, (u64, u64)>,
        input_lengths: &[usize],
    ) -> Option<std::sync::Arc<KeptList>> {
        let at = self
            .lists
            .iter()
            .position(|list| list.symbols == *symbols && list.input_lengths == input_lengths)?;
        // the list just used moves to the front; the last is the one given up
        let list = self.lists.remove(at);
        self.lists.insert(0, std::sync::Arc::clone(&list));
        Some(list)
    }

    fn keep(
        &mut self,
        symbols: &BTreeMap<u32, (u64, u64)>,
        input_lengths: Vec<usize>,
        steps: Vec<(usize, [u32; WORDS], usize)>,
        geometry: std::sync::Arc<[u32]>,
    ) {
        self.lists.truncate(Self::LISTS - 1);
        self.lists.insert(
            0,
            std::sync::Arc::new(KeptList {
                symbols: symbols.clone(),
                input_lengths,
                steps,
                geometry,
            }),
        );
    }

    /// **Holds a buffer of `bytes` in `kept`** and answers it: the kept one where it fits, a new
    /// one otherwise (the one it replaces is wiped first). The buffer stays in its place, so a
    /// refusal later in the run's preparation loses none.
    fn hold<'k>(
        kept: &'k mut Option<MetalBuffer>,
        device: &MetalDevice,
        bytes: usize,
    ) -> Result<&'k mut MetalBuffer, MetalError> {
        // A kept buffer serves a request it holds and is not more than twice: one large request
        // does not pin its buffers on the load for good.
        let need = bytes.max(16);
        let fits = kept.as_ref().is_some_and(|buffer| {
            (need..=need.saturating_mul(2)).contains(&buffer.as_bytes().len())
        });
        if !fits {
            if let Some(mut old) = kept.take() {
                old.as_bytes_mut().fill(0);
            }
            *kept = Some(device.allocate(need)?);
        }
        kept.as_mut()
            .ok_or_else(|| invalid("a kept buffer that was just placed"))
    }

    /// Writes zeros over what the kept buffers hold of the last request (its inputs, its outputs
    /// and its geometry), before they are given back.
    pub(crate) fn wipe(&mut self) {
        for buffer in self
            .inputs
            .iter_mut()
            .chain(self.outputs.iter_mut())
            .chain(std::iter::once(&mut self.geometry))
            .chain(self.set_geometry.values_mut().map(|(buffer, _)| buffer))
            .flatten()
        {
            buffer.as_bytes_mut().fill(0);
        }
        self.geometry_holds = None;
        for (_, holds) in self.set_geometry.values_mut() {
            *holds = None;
        }
    }

    /// **Puts seat set `first`'s buffers where a run of the first set finds them** (or back, with `back`): the seats'
    /// inputs and outputs buffers to the front and the set's geometry in the load's place. Applied once and then with
    /// `back`, it leaves everything as it was.
    fn turn_to_set(&mut self, first: usize, back: bool) {
        if first == 0 {
            return;
        }
        let shift = first.min(self.inputs.len()).min(self.outputs.len());
        if back {
            self.inputs.rotate_right(shift);
            self.outputs.rotate_right(shift);
        } else {
            self.inputs.rotate_left(shift);
            self.outputs.rotate_left(shift);
        }
        let set = self.set_geometry.entry(first).or_default();
        std::mem::swap(&mut self.geometry, &mut set.0);
        std::mem::swap(&mut self.geometry_holds, &mut set.1);
    }
}

/// A value's home as a kernel names it: the space (0 arena, 1 outputs, 2 weights, 3 inputs) and the
/// byte offset in it.
#[derive(Clone, Copy)]
struct Home {
    space: u32,
    offset: u32,
}

/// A chain's shape as its kernels' function constants: the head word, then word 0 of each
/// operation without the space of its operand (which a dispatch still carries).
pub(crate) type ChainShape = [u32; FIXED_CHAIN_WORDS];
pub(crate) const FIXED_CHAIN_WORDS: usize = 1 + crate::graph_host::CHAIN_OPS;
/// The pipelines an engine builds for chains: a chain past them runs on the kernel that reads its
/// words.
const FIXED_CHAINS: usize = 256;

/// A chain kernel built for one chain: the kernel it was built from, the chain, and whether it
/// reads the tap weights.
struct FixedChain {
    function: String,
    shape: ChainShape,
    taps: bool,
    pipeline: MetalPipeline,
}

/// One dispatch to encode: its pipeline, its parameter words and the threads it needs.
pub(crate) struct Step<'e> {
    pub(crate) pipeline: &'e MetalPipeline,
    pub(crate) words: [u32; WORDS],
    pub(crate) threads: usize,
}

impl GraphEngine {
    /// **The kernels compiled for `operand_terms`** (ADR-0050 amendment of 2026-12-01): 0, each operand of a Conv, a
    /// ConvTranspose and a MatMul as it is (`f32`, the source as written); [`crate::precision::ONE_OPERAND_TERM`], each one
    /// binary16 term (`graph.metal`'s `ONE_TERM`). Any other count is refused.
    pub(crate) fn new(device: &MetalDevice, operand_terms: u32) -> Result<Self, MetalError> {
        let library = match operand_terms {
            0 => device.compile(SOURCE)?,
            crate::precision::ONE_OPERAND_TERM => {
                device.compile(&format!("#define ONE_TERM 1\n{SOURCE}"))?
            }
            _ => {
                return Err(invalid(
                    "an operand term count the graph kernels do not compute",
                ));
            }
        };
        Ok(Self {
            fixed: (0..FIXED_CHAINS)
                .map(|_| std::sync::OnceLock::new())
                .collect(),
            #[cfg(test)]
            conv_reference: device.pipeline(&library, "g_conv_ref")?,
            conv_tiles: CONV_TILES
                .iter()
                .map(|(co, px)| {
                    Ok((
                        *co,
                        *px,
                        device.pipeline(&library, &format!("g_conv_c{co}p{px}"))?,
                        device.pipeline_with(
                            &library,
                            &format!("g_conv_c{co}p{px}_chained"),
                            &[],
                        )?,
                    ))
                })
                .collect::<Result<_, MetalError>>()?,
            conv_pointwise: device.pipeline(&library, "g_conv_pw")?,
            conv_pointwise_chained: device.pipeline_with(&library, "g_conv_pw_chained", &[])?,
            conv_tap: device.pipeline(&library, "g_conv_tap")?,
            conv_row: device.pipeline(&library, "g_conv_row")?,
            conv_row_chained: device.pipeline_with(&library, "g_conv_row_chained", &[])?,
            resize_linear: device.pipeline(&library, "g_resize_linear")?,
            conv_matrix: device.pipeline(&library, "g_conv_mu")?,
            conv_matrix_chained: device.pipeline_with(&library, "g_conv_mu_chained", &[])?,
            conv_strided: device.pipeline(&library, "g_conv_mu_s2")?,
            conv_strided_chained: device.pipeline_with(&library, "g_conv_mu_s2_chained", &[])?,
            conv_split: device.pipeline(&library, "g_conv_mu_split")?,
            conv_split_chained: device.pipeline_with(&library, "g_conv_mu_split_chained", &[])?,
            conv_strided_split: device.pipeline(&library, "g_conv_mu_s2_split")?,
            conv_strided_split_chained: device.pipeline_with(
                &library,
                "g_conv_mu_s2_split_chained",
                &[],
            )?,
            maxpool: device.pipeline(&library, "g_maxpool")?,
            map: device.pipeline(&library, "g_map")?,
            unary: device.pipeline(&library, "g_unary")?,
            chain: device.pipeline_with(&library, "g_chain", &[])?,
            batchnorm: device.pipeline(&library, "g_batchnorm")?,
            gap: device.pipeline(&library, "g_gap")?,
            convt: device.pipeline(&library, "g_convt")?,
            reduce_mean: device.pipeline(&library, "g_reduce_mean")?,
            softmax: device.pipeline(&library, "g_softmax")?,
            softmax_serial: device.pipeline(&library, "g_softmax_serial")?,
            pick_row: device.pipeline(&library, "g_pick_row")?,
            matmul: device.pipeline(&library, "g_matmul")?,
            matmul_tile: device.pipeline(&library, "g_matmul_tile")?,
            matmul_row: device.pipeline(&library, "g_matmul_row")?,
            matmul_row_chained: device.pipeline_with(&library, "g_matmul_row_chained", &[])?,
            avgpool: device.pipeline(&library, "g_avgpool")?,
            cast: device.pipeline(&library, "g_cast")?,
            byte_table: device.pipeline(&library, "g_byte_table")?,
            where_: device.pipeline(&library, "g_where")?,
            embedding: device.pipeline(&library, "g_embedding")?,
            layernorm: device.pipeline(&library, "g_layernorm")?,
            layernorm_row: device.pipeline(&library, "g_layernorm_row")?,
            library,
        })
    }

    /// **The pipeline the load built for the chain `shape` on `base`** ([`GraphEngine::prepare`]), or
    /// `base` itself, which reads the chain's words: the same expressions either way. Where none
    /// was built and `wanted` is given, the chain is named there for the load to build.
    pub(crate) fn fixed_chain<'e>(
        &'e self,
        base: &'e MetalPipeline,
        shape: ChainShape,
        wanted: Option<&std::cell::RefCell<Vec<(&'e MetalPipeline, ChainShape)>>>,
    ) -> &'e MetalPipeline {
        for held in self.fixed.iter().map_while(std::sync::OnceLock::get) {
            if held.function == base.function() && held.shape == shape {
                return &held.pipeline;
            }
        }
        if let Some(wanted) = wanted {
            let mut wanted = wanted.borrow_mut();
            if !wanted
                .iter()
                .any(|(known, held)| std::ptr::eq(*known, base) && *held == shape)
            {
                wanted.push((base, shape));
            }
        }
        base
    }

    /// **The dispatch list of a request of `input_lengths`** under `job`'s symbols: the list a
    /// request like it made before (`kept`), or a new one, kept unless `profile`. Every chain of a
    /// group the engine runs on a pipeline built for it at the load ([`GraphEngine::prepare`]) runs
    /// on that pipeline; one built for no chain of its shape runs on the kernel that reads the
    /// words (the same expressions, so the same bits). A list never builds a pipeline: `wanted`,
    /// where given, collects the chains a list would run on their own pipelines, for the load.
    fn dispatch_list<'e>(
        &'e self,
        job: &GraphJob<'_>,
        kept: &mut KeptRun,
        input_lengths: &[usize],
        layout: &RequestLayout,
        profile: bool,
        wanted: Option<&std::cell::RefCell<Vec<(&'e MetalPipeline, ChainShape)>>>,
    ) -> Result<DispatchList<'e>, MetalError> {
        let program = job.program;
        // The dispatch list is a function of the load and of what the key names (the request's
        // symbols and its inputs' lengths): a request like one before it takes the list that one
        // made. A profiled run makes its own, for the kernels' names.
        let known = if profile {
            None
        } else {
            kept.list_of(job.symbols, input_lengths)
        };
        let pipelines = self.pipelines();
        let (steps, labels, geometry) = if let Some(list) = known {
            let mut steps = Vec::with_capacity(list.steps.len());
            for (pipeline, words, threads) in &list.steps {
                steps.push(Step {
                    pipeline: pipelines
                        .get(*pipeline)
                        .copied()
                        .ok_or_else(|| invalid("a kept dispatch names no kernel"))?,
                    words: *words,
                    threads: *threads,
                });
            }
            (steps, Vec::new(), std::sync::Arc::clone(&list.geometry))
        } else {
            let homes = Homes {
                fused: job.fused,
                inputs: &layout.input_offsets,
                folded: &layout.folded,
                outputs: &layout.output_offsets,
                weights: job.weight_offsets,
                in_a_group: std::cell::Cell::new(false),
            };
            let mut geometry: Vec<u32> = vec![0];
            let mut steps: Vec<Step<'_>> = Vec::new();
            let mut labels: Vec<String> = Vec::new();
            for (byte, (port, place)) in job.bytes.iter().zip(&layout.folded) {
                let dims = program
                    .dims_with(word(*port as u64)?, job.symbols)
                    .ok_or_else(|| invalid("a dimension that cannot be evaluated"))?;
                let total = product(&dims);
                let plane = product(dims.get(2..).unwrap_or(&[]));
                if dims.get(1) != Some(&u64::from(byte.channels))
                    || byte.table.len() != byte.channels as usize * 256
                    || input_lengths.get(*port).map(|bytes| *bytes as u64) != Some(total)
                    || plane == 0
                {
                    return Err(invalid("a port of bytes that is not its table's"));
                }
                let table = word(geometry.len() as u64)?;
                geometry.extend_from_slice(&byte.table);
                steps.push(self.byte_table_step(
                    [1, word(*place as u64)?],
                    [3, word(layout.input_offsets[*port] as u64)?],
                    table,
                    [byte.channels, word(plane)?, word(total)?],
                ));
                if profile {
                    labels.push("ByteTable".to_owned());
                }
            }
            // each group's place by its members' steps, and the members' dispatches as they are made
            let mut member_of: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
            for (group, members) in job.groups.iter().enumerate() {
                for (index, member) in members.iter().enumerate() {
                    member_of.insert(member.step, (group, index));
                }
            }
            let mut members_made: Vec<Vec<Step<'_>>> =
                job.groups.iter().map(|_| Vec::new()).collect();
            for (step_index, step) in job.fused.steps.iter().enumerate() {
                match step {
                    FusedStep::Node {
                        node, reads, write, ..
                    } => {
                        if let Some((group, index)) = member_of.get(&step_index).copied() {
                            // A member of a group is no dispatch of its own: the group runs as one
                            // at its last member's place.
                            homes.in_a_group.set(true);
                            let made =
                                self.node_steps(job, &homes, *node, reads, *write, &mut geometry);
                            homes.in_a_group.set(false);
                            let (members, held) = job
                                .groups
                                .get(group)
                                .zip(members_made.get_mut(group))
                                .ok_or_else(|| invalid("a group the load lacks"))?;
                            match <[Step<'_>; 1]>::try_from(made?) {
                                Ok([step]) if held.len() == index => held.push(step),
                                _ => {
                                    return Err(invalid("a group member that is not one dispatch"));
                                }
                            }
                            if held.len() < members.len() {
                                continue;
                            }
                            let with: Vec<(Step<'_>, &[GroupSource])> = std::mem::take(held)
                                .into_iter()
                                .zip(members)
                                .map(|(step, member)| (step, member.operands.as_slice()))
                                .collect();
                            let made = chain::group_step(self, &with, wanted).ok_or_else(|| {
                                invalid("a group the chain kernels do not run at this shape")
                            })?;
                            steps.push(made.step);
                            if profile {
                                let head = members
                                    .first()
                                    .and_then(|member| job.fused.steps.get(member.step))
                                    .and_then(|step| match step {
                                        FusedStep::Node { node: head, .. } => {
                                            program.nodes.get(*head)
                                        }
                                        FusedStep::PortCopy { .. } => None,
                                    })
                                    .map(|node| format!("{:?}", node.op))
                                    .unwrap_or_default();
                                let head = head.split([' ', '{', '(']).next().unwrap_or("");
                                labels.resize(steps.len() - 1, String::new());
                                labels.push(if made.epilogue {
                                    format!("{head}+Chain{}", made.operations)
                                } else {
                                    format!("Chain{}", made.operations)
                                });
                            }
                            continue;
                        }
                        let mut made =
                            self.node_steps(job, &homes, *node, reads, *write, &mut geometry)?;
                        // A dispatch the load placed is not run: its bytes already lie where it would copy them.
                        let mut part = 0;
                        made.retain(|_| {
                            part += 1;
                            job.elided.binary_search(&(step_index, part - 1)).is_err()
                        });
                        if made.is_empty() {
                            continue;
                        }
                        steps.extend(made);
                        if profile {
                            let op = format!("{:?}", program.nodes[*node].op);
                            let op = op.split([' ', '{', '(']).next().unwrap_or("").to_owned();
                            labels.resize(steps.len(), op);
                        }
                    }
                    FusedStep::PortCopy { port, value } => {
                        let count = element_count(job, *value)?;
                        let mut words = [0_u32; WORDS];
                        let to =
                            Home {
                                space: 1,
                                offset: *homes.outputs.get(*port).ok_or_else(|| {
                                    invalid("a port copy to a port the program lacks")
                                })? as u32,
                            };
                        set_home(&mut words, 0, to);
                        set_home(&mut words, 2, homes.of(*value)?);
                        words[4] = count;
                        words[5] = 0;
                        steps.push(Step {
                            pipeline: &self.unary,
                            words,
                            threads: count as usize,
                        });
                    }
                }
            }
            if profile {
                labels.resize(steps.len(), String::new());
            }
            if members_made.iter().any(|held| !held.is_empty()) {
                return Err(invalid("a group whose last member the list does not run"));
            }
            #[cfg(test)]
            {
                LAST_LIST_DISPATCHES.store(steps.len(), std::sync::atomic::Ordering::Relaxed);
                let own = steps
                    .iter()
                    .filter(|step| {
                        self.fixed
                            .iter()
                            .map_while(std::sync::OnceLock::get)
                            .any(|held| std::ptr::eq(step.pipeline, &held.pipeline))
                    })
                    .count();
                LAST_LIST_OWN_PIPELINES.store(own, std::sync::atomic::Ordering::Relaxed);
            }
            kept.name_tap_weights(self, &mut steps)?;
            let geometry: std::sync::Arc<[u32]> = geometry.into();
            if !profile {
                // the chains' own pipelines this list asked for are listed by now
                let pipelines = self.pipelines();
                let mut list = Vec::with_capacity(steps.len());
                for step in &steps {
                    let pipeline = pipelines
                        .iter()
                        .position(|known| std::ptr::eq(*known, step.pipeline))
                        .ok_or_else(|| {
                            invalid("a dispatch on a kernel the engine does not list")
                        })?;
                    list.push((pipeline, step.words, step.threads));
                }
                kept.keep(
                    job.symbols,
                    input_lengths.to_vec(),
                    list,
                    std::sync::Arc::clone(&geometry),
                );
            }
            (steps, labels, geometry)
        };
        Ok((steps, labels, geometry))
    }

    /// **Builds, at a load, the pipelines its chains run on** (a chain of a group as the constants of
    /// its kernel's build, [`chain::chain_runs_on_its_own_pipeline`]): the dispatch list of a request at the
    /// largest extents the load admits is planned, the chains it names are compiled side by side, and
    /// the list is kept, so the load's first request builds nothing. A request of other extents
    /// takes the pipelines its chains share with that list and the kernel that reads the words for
    /// the rest. Answers how many pipelines were built.
    pub(crate) fn prepare(
        &self,
        device: &MetalDevice,
        job: &GraphJob<'_>,
        kept: &mut KeptRun,
    ) -> Result<usize, MetalError> {
        let program = job.program;
        let input_lengths = (0..program.input_count)
            .map(|port| {
                // a port of bytes is carried a byte an element
                let bytes = if job.bytes.iter().any(|byte| byte.port == port as usize) {
                    program
                        .dims_with(word(port as u64)?, job.symbols)
                        .map(|dims| product(&dims))
                } else {
                    program.bytes_with(port, job.symbols)
                };
                bytes
                    .and_then(|bytes| usize::try_from(bytes).ok())
                    .ok_or_else(|| invalid("an input size that cannot be evaluated"))
            })
            .collect::<Result<Vec<usize>, MetalError>>()?;
        let layout = request_layout(job, &input_lengths)?;
        let wanted = std::cell::RefCell::new(Vec::new());
        // a profiled list is not kept: this one only names the chains
        self.dispatch_list(job, kept, &input_lengths, &layout, true, Some(&wanted))?;
        let count = self.build_chains(device, wanted.into_inner());
        self.dispatch_list(job, kept, &input_lengths, &layout, false, None)?;
        Ok(count)
    }

    /// **Builds the pipelines of `wanted`**, each its kernel with a chain as the constants of its build,
    /// the distinct ones the engine does not hold yet, side by side on at most as many host threads as
    /// the host runs at once, and keeps them in the engine's places. A build the device refuses, one
    /// whose threadgroup is narrower than the graph's dispatches, and one past the places are left to
    /// the kernel that reads the words. Answers how many were built.
    pub(crate) fn build_chains(
        &self,
        device: &MetalDevice,
        wanted: Vec<(&MetalPipeline, ChainShape)>,
    ) -> usize {
        let held = |function: &str, shape: &ChainShape| {
            self.fixed
                .iter()
                .map_while(std::sync::OnceLock::get)
                .any(|chain| chain.function == function && chain.shape == *shape)
        };
        let mut distinct: Vec<(&MetalPipeline, ChainShape)> = Vec::new();
        for (base, shape) in wanted {
            if !held(base.function(), &shape)
                && !distinct
                    .iter()
                    .any(|(other, seen)| other.function() == base.function() && *seen == shape)
            {
                distinct.push((base, shape));
            }
        }
        let free = self
            .fixed
            .iter()
            .filter(|place| place.get().is_none())
            .count();
        distinct.truncate(free);
        let lanes = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        let mut count = 0;
        for batch in distinct.chunks(lanes.max(1)) {
            let built: Vec<Option<MetalPipeline>> = std::thread::scope(|scope| {
                let handles: Vec<_> = batch
                    .iter()
                    .map(|(base, shape)| {
                        scope.spawn(move || {
                            device
                                .pipeline_with(&self.library, base.function(), shape)
                                .ok()
                                .filter(|built| {
                                    built.max_threads_per_threadgroup() >= GROUP_THREADS
                                })
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().ok().flatten())
                    .collect()
            });
            for ((base, shape), pipeline) in batch.iter().zip(built) {
                let Some(pipeline) = pipeline else {
                    continue;
                };
                if held(base.function(), shape) {
                    continue;
                }
                let Some(place) = self.fixed.iter().find(|place| place.get().is_none()) else {
                    return count;
                };
                let made = FixedChain {
                    function: base.function().to_owned(),
                    shape: *shape,
                    taps: self.reads_tap_weights(base),
                    pipeline,
                };
                if place.set(made).is_ok() {
                    count += 1;
                }
            }
        }
        count
    }

    /// The elementwise chain kernel, which the tests drive with words of their own.
    #[cfg(test)]
    pub(crate) fn chain_pipeline(&self) -> &MetalPipeline {
        &self.chain
    }

    /// The Cast kernel, which the byte tests drive with words of their own.
    #[cfg(test)]
    pub(crate) fn cast_pipeline(&self) -> &MetalPipeline {
        &self.cast
    }

    /// **The one dispatch of a byte input** (ADR-0045 amendment of 2026-11-30, decision 7): `total`
    /// bytes `[N, C, H, W]` at `bytes` through the table of `channels * 256` f32 whose bits start at
    /// geometry word `table`, written as f32 at `destination` (each of the two a space and a byte
    /// offset); `plane` is `H * W`.
    pub(crate) fn byte_table_step(
        &self,
        destination: [u32; 2],
        bytes: [u32; 2],
        table: u32,
        [channels, plane, total]: [u32; 3],
    ) -> Step<'_> {
        let mut words = [0_u32; WORDS];
        words[..5].copy_from_slice(&[destination[0], destination[1], bytes[0], bytes[1], table]);
        words[6..9].copy_from_slice(&[channels, plane, total]);
        Step {
            pipeline: &self.byte_table,
            words,
            threads: (total as usize).div_ceil(BYTE_RUN),
        }
    }

    /// The kernel that runs `pipeline`'s convolution with the chain of words 31..63 in its epilogue,
    /// for the register tiles, the row product `g_conv_row` and the matrix-unit kernels `g_conv_pw`, `g_conv_mu` and
    /// `g_conv_mu_s2`, and the MatMul of one row `g_matmul_row`; `None` for any other pipeline.
    pub(crate) fn chained(&self, pipeline: &MetalPipeline) -> Option<&MetalPipeline> {
        if std::ptr::eq(pipeline, &self.matmul_row) {
            return Some(&self.matmul_row_chained);
        }
        if std::ptr::eq(pipeline, &self.conv_pointwise) {
            return Some(&self.conv_pointwise_chained);
        }
        if std::ptr::eq(pipeline, &self.conv_row) {
            return Some(&self.conv_row_chained);
        }
        if std::ptr::eq(pipeline, &self.conv_strided) {
            return Some(&self.conv_strided_chained);
        }
        if std::ptr::eq(pipeline, &self.conv_split) {
            return Some(&self.conv_split_chained);
        }
        if std::ptr::eq(pipeline, &self.conv_strided_split) {
            return Some(&self.conv_strided_split_chained);
        }
        if std::ptr::eq(pipeline, &self.conv_matrix) {
            return Some(&self.conv_matrix_chained);
        }
        self.conv_tiles
            .iter()
            .find(|(_, _, plain, _)| std::ptr::eq(pipeline, plain))
            .map(|(_, _, _, chained)| chained)
    }

    /// The dispatch of one Conv node, from its parameter words (g_conv_ref's layout): the matrix
    /// units for a pointwise or 1-D tap convolution whose extents tile and for the 1x1 and 3x3
    /// shapes of [`conv_on_the_matrix_units`] (Conv is held to its dot bound there, so the order
    /// of the sum is free), the register-tiled kernel otherwise. The choice is a function of
    /// the convolution's shape; the batch only counts the cells.
    pub(crate) fn conv_step(&self, mut words: [u32; WORDS]) -> Result<Step<'_>, MetalError> {
        let [n, c, h, wd, m, cg, kh, kw, ho, wo] =
            [9, 10, 11, 12, 13, 14, 15, 16, 17, 18].map(|slot| u64::from(words[slot]));
        let single_group = u64::from(words[25]) == m;
        let (unit_stride, no_pad_top) = (words[19] == 1 && words[20] == 1, words[21] == 0);
        let positions = h * wd;
        // A plane of one position under a 1x1 kernel with no padding: the row product, one thread
        // an output, in the register tiles' order of the sum (the same bits).
        if conv_plane_is_one_position(&words) {
            return Ok(Step {
                pipeline: &self.conv_row,
                words,
                threads: usize::try_from(n * m).map_err(|_| invalid("a thread count"))?,
            });
        }
        if (kh, kw, single_group, h, wd) == (1, 1, true, ho, wo)
            && unit_stride
            && no_pad_top
            && words[22] == 0
            && c == cg
            && m % 16 == 0
            && positions % 16 == 0
            && c % 8 == 0
        {
            let tiles_p = positions.div_ceil(32);
            let tiles_m = m.div_ceil(64);
            words[27] = word(tiles_p)?;
            words[28] = word(tiles_m)?;
            return Ok(Step {
                pipeline: &self.conv_pointwise,
                words,
                threads: usize::try_from(n * tiles_p * tiles_m)
                    .map_err(|_| invalid("a tile count"))?
                    * GROUP_THREADS,
            });
        }
        // A 1-D convolution with taps, the same product with the taps folded in.
        if (kh, single_group, h, ho) == (1, true, 1, 1)
            && kw > 1
            && unit_stride
            && no_pad_top
            && c == cg
            && m % 16 == 0
            && wo % 16 == 0
        {
            let tiles_p = wo.div_ceil(32);
            let tiles_m = m.div_ceil(64);
            words[27] = word(tiles_p)?;
            words[28] = word(tiles_m)?;
            return Ok(Step {
                pipeline: &self.conv_tap,
                words,
                threads: usize::try_from(n * tiles_p * tiles_m)
                    .map_err(|_| invalid("a tile count"))?
                    * GROUP_THREADS,
            });
        }
        // A 1x1 or 3x3 convolution of one group at stride 1 the two rules above refuse (extents
        // that do not tile, a 2-D kernel): the matrix units over cells of 16 output channels by 16
        // columns of a row. A 1x1 kernel reads its positions as one row.
        if let Some(step) = self.conv_matrix_step(words, None)? {
            return Ok(step);
        }
        self.conv_tiled_step(words)
    }

    /// The matrix-unit step of a convolution [`conv_on_the_matrix_units`] or
    /// [`conv_strided_on_the_matrix_units`] takes, `None` for any other: cells of 16 output
    /// channels by 16 columns of a row (a 1x1 kernel reads its positions as one row). `split`
    /// names the kernel form; `None` is the engine's own choice, [`conv_cells_are_split`] over the
    /// cells of one batch element (a batch only counts more cells of the same sums).
    pub(crate) fn conv_matrix_step(
        &self,
        mut words: [u32; WORDS],
        split: Option<bool>,
    ) -> Result<Option<Step<'_>>, MetalError> {
        let [n, c, m, kh, kw, ho, wo] =
            [9, 10, 13, 15, 16, 17, 18].map(|slot| u64::from(words[slot]));
        let strided = conv_strided_on_the_matrix_units(&words);
        if !strided && !conv_on_the_matrix_units(&words) {
            return Ok(None);
        }
        let (rows, columns) = if kh == 1 { (1, ho * wo) } else { (ho, wo) };
        if kh == 1 {
            words[11] = 1;
            words[12] = word(columns)?;
            words[17] = 1;
            words[18] = word(columns)?;
        }
        let cells_x = columns.div_ceil(16);
        let cells_m = m.div_ceil(16);
        words[27] = word(cells_x)?;
        words[28] = word(cells_m)?;
        let cells = cells_m * rows * cells_x;
        let split = split.unwrap_or_else(|| conv_cells_are_split(cells, kh * kw * c.div_ceil(8)));
        let pipeline = match (strided, split) {
            (false, false) => &self.conv_matrix,
            (false, true) => &self.conv_split,
            (true, false) => &self.conv_strided,
            (true, true) => &self.conv_strided_split,
        };
        // A cell is a SIMD group of 32 threads, or a whole threadgroup where its sum is split.
        let threads_a_cell = if split { GROUP_THREADS } else { 32 };
        Ok(Some(Step {
            pipeline,
            words,
            threads: usize::try_from(n * cells).map_err(|_| invalid("a cell count"))?
                * threads_a_cell,
        }))
    }

    /// The register-tiled convolution step for `words`, on the largest tile the extents allow and
    /// the device can fill: every output adds its products in g_conv_ref's order whatever the tile,
    /// so the result is its bits.
    pub(crate) fn conv_tiled_step(&self, words: [u32; WORDS]) -> Result<Step<'_>, MetalError> {
        let (n, m, ho, wo) = (words[9], words[13], words[17], words[18]);
        let outputs = u64::from(n) * u64::from(m) * u64::from(ho) * u64::from(wo);
        let (co, px) = conv_tile(m, words[25], wo, outputs);
        self.conv_tile_step(words, co, px)
    }

    /// The step on one named tile of [`CONV_TILES`] (the tile's channels must divide the group's).
    pub(crate) fn conv_tile_step(
        &self,
        words: [u32; WORDS],
        co: u32,
        px: u32,
    ) -> Result<Step<'_>, MetalError> {
        let pipeline = self
            .conv_tiles
            .iter()
            .find(|(c, p, _, _)| (*c, *p) == (co, px))
            .map(|(_, _, pipeline, _)| pipeline)
            .ok_or_else(|| invalid("a convolution tile that is not built"))?;
        let (n, m, ho, wo) = (
            u64::from(words[9]),
            u64::from(words[13]),
            u64::from(words[17]),
            u64::from(words[18]),
        );
        let threads = n * (m / u64::from(co)) * ho * wo.div_ceil(u64::from(px));
        Ok(Step {
            pipeline,
            words,
            threads: usize::try_from(threads).map_err(|_| invalid("a thread count"))?,
        })
    }

    /// **Runs the program for every request of a call at once**: `inputs[i]` are request `i`'s
    /// input tensors' bytes in port order, `outputs[i]` the buffers its output ports are written
    /// to (each at least its port's size), `memory.arenas[i]` the arena it computes in. The
    /// requests bind the same symbols (`job.symbols`) and bring inputs of the same lengths, so one
    /// dispatch list serves them all: each step is encoded once a request, over that request's own
    /// arena, inputs and outputs, and the requests' dispatches of one step run side by side (they
    /// share nothing they write). A request's bytes are the ones it answers alone: every kernel
    /// reads its own request's buffers and the load's, never a neighbour's. Answers the device time.
    ///
    /// # Errors
    /// A shape or a value the dispatch cannot name, requests that differ in their inputs' lengths,
    /// or a device refusal.
    pub(crate) fn run(
        &self,
        device: &MetalDevice,
        job: &GraphJob<'_>,
        memory: RunMemory<'_, '_>,
        inputs: &[&[&[u8]]],
        outputs: &mut [&mut [&mut [u8]]],
    ) -> Result<f64, MetalError> {
        let RunMemory {
            kept,
            arenas,
            weights,
            first,
            in_flight,
        } = memory;
        if first + arenas.len() > kept.inputs.len().min(kept.outputs.len()) {
            return Err(invalid("a seat set past the buffers its load made"));
        }
        kept.turn_to_set(first, false);
        let outcome = self.run_set(
            device, job, kept, arenas, weights, in_flight, inputs, outputs,
        );
        kept.turn_to_set(first, true);
        outcome
    }

    /// [`Self::run`] on the seat set `kept` was turned to: request `i` on `arenas[i]` and kept buffers `i`.
    #[allow(clippy::too_many_arguments)]
    fn run_set(
        &self,
        device: &MetalDevice,
        job: &GraphJob<'_>,
        kept: &mut KeptRun,
        arenas: &mut [&mut MetalBuffer],
        weights: &mut MetalBuffer,
        mut in_flight: Option<&mut Option<crate::device::MetalInFlight>>,
        inputs: &[&[&[u8]]],
        outputs: &mut [&mut [&mut [u8]]],
    ) -> Result<f64, MetalError> {
        let started = std::time::Instant::now();
        let enqueued = in_flight.is_some();
        let program = job.program;
        let requests = arenas.len();
        if requests == 0 || inputs.len() != requests || outputs.len() != requests {
            return Err(invalid("an arena, inputs and outputs for every request"));
        }
        if outputs
            .iter()
            .any(|ports| ports.len() != program.outputs.len())
        {
            return Err(invalid("an output buffer for every output port, no more"));
        }
        let profile = crate::diagnostics::get().graph_profile;
        if profile && requests > 1 {
            return Err(invalid("a profiled run takes one request"));
        }
        // A request's inputs and its output buffers, packed at 16-byte offsets: the same offsets
        // for every request.
        let input_lengths: Vec<usize> = inputs[0].iter().map(|bytes| bytes.len()).collect();
        if inputs.iter().any(|request| {
            request.len() != input_lengths.len()
                || request
                    .iter()
                    .zip(&input_lengths)
                    .any(|(bytes, length)| bytes.len() != *length)
        }) {
            return Err(invalid("requests of one call with inputs of other lengths"));
        }
        let layout = request_layout(job, &input_lengths)?;
        let input_offsets = layout.input_offsets.clone();
        let output_offsets = layout.output_offsets.clone();
        let output_needs = layout.output_needs.clone();
        let total = layout.inputs;
        if kept.inputs.len() < requests || kept.outputs.len() < requests {
            return Err(invalid("more requests than the load made buffers for"));
        }
        // The buffers stay in `kept` until nothing of the preparation can refuse any more.
        let before_inputs = std::time::Instant::now();
        for (request, held) in inputs.iter().zip(kept.inputs.iter_mut()) {
            let buffer = KeptRun::seat_buffer(held, total)?;
            for (bytes, at) in request.iter().zip(&input_offsets) {
                buffer.as_bytes_mut()[*at..*at + bytes.len()].copy_from_slice(bytes);
            }
        }
        let inputs_written = (before_inputs.elapsed(), input_lengths.iter().sum::<usize>());
        if outputs.iter().any(|ports| {
            ports
                .iter()
                .zip(&output_needs)
                .any(|(bytes, need)| bytes.len() < *need)
        }) {
            return Err(invalid("an output buffer shorter than its port"));
        }
        let total = layout.outputs;
        for held in kept.outputs.iter_mut().take(requests) {
            KeptRun::seat_buffer(held, total)?;
        }
        let (steps, labels, geometry) =
            self.dispatch_list(job, kept, &input_lengths, &layout, profile, None)?;
        let written = kept.geometry.is_some()
            && kept
                .geometry_holds
                .as_ref()
                .is_some_and(|held| std::sync::Arc::ptr_eq(held, &geometry));
        if !written {
            kept.geometry_holds = None;
            let geometry_buffer = KeptRun::hold(&mut kept.geometry, device, geometry.len() * 4)?;
            for (word, chunk) in geometry
                .iter()
                .zip(geometry_buffer.as_bytes_mut().as_chunks_mut::<4>().0)
            {
                *chunk = word.to_le_bytes();
            }
            kept.geometry_holds = Some(std::sync::Arc::clone(&geometry));
        }
        // Slots: 0 arena, 1 outputs, 2 weights, 3 inputs, 4 geometry, 5 the tap weights, of the
        // first request; then an arena, outputs and inputs for each request after it
        // (`request_slots`). Every stand-in is in hand before an arena or the span leaves its place.
        if kept.stand_ins.len() <= requests {
            return Err(invalid("more requests than the load made stand-ins for"));
        }
        let stand_ins = kept
            .stand_ins
            .split_off(kept.stand_ins.len() - (requests + 1));
        let Some(tap_buffer) = kept.taps.take() else {
            kept.stand_ins.extend(stand_ins);
            return Err(invalid("the load's tap weights are not in their place"));
        };
        let mut stand_ins = stand_ins.into_iter();
        let mut swap = |place: &mut MetalBuffer| -> Result<MetalBuffer, MetalError> {
            let stand_in = stand_ins
                .next()
                .ok_or_else(|| invalid("a stand-in for every buffer a run takes"))?;
            Ok(std::mem::replace(place, stand_in))
        };
        // From here nothing refuses: every kept buffer was placed above and is taken now.
        let Some(geometry_buffer) = kept.geometry.take() else {
            kept.taps = Some(tap_buffer);
            kept.stand_ins.extend(stand_ins);
            return Err(invalid("the geometry buffer was lost"));
        };
        let mut output_buffers: Vec<MetalBuffer> = Vec::with_capacity(requests);
        let mut input_buffers: Vec<MetalBuffer> = Vec::with_capacity(requests);
        if kept.outputs[..requests]
            .iter()
            .chain(&kept.inputs[..requests])
            .any(Option::is_none)
        {
            kept.geometry = Some(geometry_buffer);
            kept.taps = Some(tap_buffer);
            kept.stand_ins.extend(stand_ins);
            return Err(invalid("a kept buffer for every request"));
        }
        output_buffers.extend(kept.outputs[..requests].iter_mut().filter_map(Option::take));
        input_buffers.extend(kept.inputs[..requests].iter_mut().filter_map(Option::take));
        let mut output_buffers = output_buffers.into_iter();
        let mut input_buffers = input_buffers.into_iter();
        let next = |buffers: &mut std::vec::IntoIter<MetalBuffer>| {
            buffers
                .next()
                .ok_or_else(|| invalid("a buffer for every request"))
        };
        // The taken set is held so that nothing in it is ever freed but by its put-back below: the load's weights span
        // and tap weights are read by a call of the load in flight (ABI 67), whose command buffers do not retain them,
        // and a panic or a refusal between the take and the put-back leaks them instead of freeing them.
        let mut set = HeldSet(Vec::with_capacity(6 + 3 * arenas.len()));
        set.0.push(geometry_buffer);
        set.0.push(tap_buffer);
        set.0.push(swap(arenas[0])?);
        set.0.push(next(&mut output_buffers)?);
        set.0.push(swap(weights)?);
        set.0.push(next(&mut input_buffers)?);
        // the binding order: arena, outputs, weights, inputs, geometry, taps
        set.0.rotate_left(2);
        for arena in arenas.iter_mut().skip(1) {
            set.0.push(swap(arena)?);
            set.0.push(next(&mut output_buffers)?);
            set.0.push(next(&mut input_buffers)?);
        }
        let set = &mut set.0;
        let prepared = std::time::Instant::now();
        let outcome = (|| -> Result<f64, MetalError> {
            // `--diagnostics apple-graph-profile` (diagnostic): where a graph spends its device time.
            // The dispatches of one kernel run together in command buffers of their own, repeated
            // until a buffer lasts long enough for the device to hold its clock, and the best of
            // four is that kernel's price; the whole graph is priced the same way beside them. A
            // dispatch alone in a command buffer is priced several times too high (the device
            // idles and drops its clock between buffers), which is why the kernels are grouped.
            if profile {
                let names: Vec<String> = steps
                    .iter()
                    .zip(labels.iter().chain(std::iter::repeat(&String::new())))
                    .map(|(step, label)| {
                        let function = step.pipeline.function();
                        if function.starts_with("g_conv_c")
                            || function.starts_with("g_conv_mu")
                            || function.starts_with("g_conv_row")
                        {
                            format!(
                                "{} m={} cg={} k={} s={} wo={}{}",
                                if function.starts_with("g_conv_mu") {
                                    "g_conv_mu"
                                } else if function.starts_with("g_conv_row") {
                                    "g_conv_row"
                                } else {
                                    "g_conv"
                                },
                                step.words[13],
                                step.words[14],
                                step.words[16],
                                step.words[20],
                                step.words[18],
                                if function.ends_with("_chained") {
                                    " +chain"
                                } else {
                                    ""
                                }
                            )
                        } else if function == "g_matmul" || function.starts_with("g_matmul_row") {
                            format!(
                                "{} m={} n={} k={} batch={}{}",
                                function.trim_end_matches("_chained"),
                                step.words[6],
                                step.words[7],
                                step.words[8],
                                step.words[11] / (step.words[6] * step.words[7]).max(1),
                                if function.ends_with("_chained") {
                                    " +chain"
                                } else {
                                    ""
                                }
                            )
                        } else {
                            format!("{function} {label}")
                        }
                    })
                    .collect();
                let mut price = |chosen: &[usize], once: bool| -> Result<f64, MetalError> {
                    let mut repeats = 1_usize;
                    let mut best = f64::INFINITY;
                    for round in 0..5 {
                        let mut batch = device.batch(set)?;
                        for _ in 0..repeats {
                            for &index in chosen {
                                let step = &steps[index];
                                let block = step_block(&step.words);
                                let groups = step.threads.div_ceil(GROUP_THREADS).max(1);
                                let pipeline = step.pipeline;
                                batch.encode(move |set| {
                                    step_dispatch(set, pipeline, block, groups)
                                })?;
                            }
                        }
                        let seconds = batch.finish()?.gpu_seconds / repeats as f64;
                        if once {
                            return Ok(seconds);
                        }
                        if round == 0 {
                            // the first round sizes the repeats: a buffer of about 20 ms
                            repeats = ((0.02 / seconds.max(1e-7)) as usize).clamp(1, 256);
                        } else {
                            best = best.min(seconds);
                        }
                    }
                    Ok(best)
                };
                let everything: Vec<usize> = (0..steps.len()).collect();
                let whole = price(&everything, false)?;
                let mut by_kernel: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
                for (index, name) in names.iter().enumerate() {
                    by_kernel.entry(name.as_str()).or_default().push(index);
                }
                // A kernel priced alone runs repeated and out of the graph's order, so what it
                // leaves is not the graph's values: the whole graph runs once in order before each
                // kernel, and every kernel is priced on the values the graph gives it (its own
                // repeats may still move a value it writes in place).
                let mut rows = Vec::new();
                for (name, chosen) in &by_kernel {
                    price(&everything, true)?;
                    rows.push((*name, chosen.len(), price(chosen, false)?));
                }
                rows.sort_by(|a, b| b.2.total_cmp(&a.2));
                let sum: f64 = rows.iter().map(|row| row.2).sum();
                eprintln!(
                    "tenta graph profile: whole graph {:.3} ms in {} dispatches of {} kernels (kernels priced apart sum to {:.3} ms)",
                    whole * 1e3,
                    steps.len(),
                    rows.len(),
                    sum * 1e3
                );
                for (name, count, seconds) in rows.iter().take(48) {
                    eprintln!(
                        "  {name:<40} {count:>5} x {:>9.3} ms {:>5.1} %",
                        seconds * 1e3,
                        100.0 * seconds / sum.max(1e-12)
                    );
                }
            }
            // The answer's own pass (after the profile's table, when that is on, with the host's
            // part of the run beside the device's).
            let planned = std::time::Instant::now();
            // A step of several requests is that many dispatches with nothing written in common:
            // the first is ordered after everything before it, the others run beside it.
            let mut batch = device.batch_with(set, requests > 1)?;
            for (index, step) in steps.into_iter().enumerate() {
                let groups = step.threads.div_ceil(GROUP_THREADS).max(1);
                let pipeline = step.pipeline;
                for request in 0..requests {
                    let block = step_block(&step.words);
                    if request == 0 {
                        batch.encode(move |set| {
                            request_dispatch(set, request, pipeline, block, groups)
                        })?;
                    } else {
                        batch.encode_unordered(move |set| {
                            request_dispatch(set, request, pipeline, block, groups)
                        })?;
                    }
                }
                // The device starts on the first dispatches while the rest are still being
                // encoded; a command buffer of the queue runs after the one before it.
                if index + 1 == FIRST_FLUSH || (index + 1) % FLUSH_EVERY == 0 {
                    batch.flush()?;
                }
            }
            let encoded = std::time::Instant::now();
            if let Some(slot) = in_flight.take() {
                // SAFETY: what the batch names stays allocated and unwritten until the handle is finished or dropped.
                // Its set is this call's seats' arenas and kept buffers, its set's geometry, the load's weights span
                // and tap weights; the run puts each back in its place below, and the executor holds the handle in the
                // load's record beside them (dropped first), refuses a release, an abort and any word that would write
                // them while it is live, and lets no other call take these seats until it is collected.
                #[allow(unsafe_code)]
                let committed = unsafe { batch.detach() };
                *slot = Some(committed);
                return Ok(0.0);
            }
            let seconds = batch.finish()?.gpu_seconds;
            if profile {
                eprintln!(
                    "tenta graph profile: this run's host side: prepare {:.3} ms (inputs, buffers, the dispatch list; {:.3} ms of it writing the inputs' {} bytes), encode {:.3} ms, wait {:.3} ms for {:.3} ms of device time",
                    (prepared - started).as_secs_f64() * 1e3,
                    inputs_written.0.as_secs_f64() * 1e3,
                    inputs_written.1,
                    (encoded - planned).as_secs_f64() * 1e3,
                    encoded.elapsed().as_secs_f64() * 1e3,
                    seconds * 1e3
                );
            }
            Ok(seconds)
        })();
        // Everything goes back where it came from, whatever the outcome.
        let mut taken = std::mem::take(set).into_iter();
        let mut produced = Vec::with_capacity(requests);
        let mut put_back = |place: &mut MetalBuffer, buffer: Option<MetalBuffer>| {
            if let Some(buffer) = buffer {
                kept.stand_ins.push(std::mem::replace(place, buffer));
            }
        };
        put_back(arenas[0], taken.next());
        produced.push(taken.next());
        put_back(weights, taken.next());
        kept.inputs[0] = taken.next();
        kept.geometry = taken.next();
        kept.taps = taken.next();
        for (request, arena) in arenas.iter_mut().enumerate().skip(1) {
            put_back(arena, taken.next());
            produced.push(taken.next());
            kept.inputs[request] = taken.next();
        }
        let outcome = outcome.and_then(|seconds| {
            if enqueued {
                // an enqueued call's outputs are read at its collect ([`Self::read_outputs`])
                return Ok(seconds);
            }
            let before_outputs = std::time::Instant::now();
            for (ports, buffer) in outputs.iter_mut().zip(&produced) {
                let buffer = buffer
                    .as_ref()
                    .ok_or_else(|| invalid("an outputs buffer was lost"))?;
                for ((destination, need), at) in
                    ports.iter_mut().zip(&output_needs).zip(&output_offsets)
                {
                    destination[..*need].copy_from_slice(&buffer.as_bytes()[*at..*at + *need]);
                }
            }
            if profile {
                eprintln!(
                    "tenta graph profile: this run's answer: {:.3} ms reading the outputs' {} bytes back",
                    before_outputs.elapsed().as_secs_f64() * 1e3,
                    output_needs.iter().sum::<usize>()
                );
            }
            Ok(seconds)
        });
        for (held, buffer) in kept.outputs.iter_mut().zip(produced) {
            *held = buffer;
        }
        outcome
    }

    /// **The outputs of a finished enqueued call** (ABI 67): request `i`'s ports read from the outputs buffer of seat
    /// `first + i`, at the offsets [`Self::run`] wrote them at for inputs of `input_lengths`, exactly the bytes a run
    /// that waited would have written. With `check` nothing is read or written: the destinations are only held to
    /// their outputs, before a collect retires its ticket.
    ///
    /// # Errors
    /// A seat set past the load's buffers, a request with the wrong number of ports, or a port shorter than its
    /// output.
    pub(crate) fn read_outputs(
        &self,
        job: &GraphJob<'_>,
        kept: &KeptRun,
        first: usize,
        input_lengths: &[usize],
        outputs: &mut [&mut [&mut [u8]]],
        check: bool,
    ) -> Result<(), MetalError> {
        let layout = request_layout(job, input_lengths)?;
        for (request, ports) in outputs.iter_mut().enumerate() {
            if ports.len() != layout.output_needs.len()
                || ports
                    .iter()
                    .zip(&layout.output_needs)
                    .any(|(port, need)| port.len() < *need)
            {
                return Err(invalid(
                    "an output buffer for every output port, each long enough",
                ));
            }
            if check {
                continue;
            }
            let buffer = kept
                .outputs
                .get(first + request)
                .and_then(Option::as_ref)
                .ok_or_else(|| invalid("an outputs buffer was lost"))?;
            for ((destination, need), at) in ports
                .iter_mut()
                .zip(&layout.output_needs)
                .zip(&layout.output_offsets)
            {
                let source = buffer
                    .as_bytes()
                    .get(*at..*at + *need)
                    .ok_or_else(|| invalid("an outputs buffer shorter than its ports"))?;
                destination
                    .get_mut(..*need)
                    .ok_or_else(|| invalid("an output buffer shorter than its port"))?
                    .copy_from_slice(source);
            }
        }
        Ok(())
    }

    /// Whether a step runs `g_conv_mu` (either form), which takes the tap weights as a sixth buffer.
    pub(crate) fn reads_tap_weights(&self, pipeline: &MetalPipeline) -> bool {
        std::ptr::eq(pipeline, &self.conv_matrix)
            || std::ptr::eq(pipeline, &self.conv_matrix_chained)
            || std::ptr::eq(pipeline, &self.conv_strided)
            || std::ptr::eq(pipeline, &self.conv_strided_chained)
            || std::ptr::eq(pipeline, &self.conv_split)
            || std::ptr::eq(pipeline, &self.conv_split_chained)
            || std::ptr::eq(pipeline, &self.conv_strided_split)
            || std::ptr::eq(pipeline, &self.conv_strided_split_chained)
            || self
                .fixed
                .iter()
                .map_while(std::sync::OnceLock::get)
                .any(|held| held.taps && std::ptr::eq(pipeline, &held.pipeline))
    }

    /// Every kernel a dispatch list may name, in one fixed order: a kept list names a kernel by
    /// its place here.
    fn pipelines(&self) -> Vec<&MetalPipeline> {
        let mut all: Vec<&MetalPipeline> = Vec::new();
        for (_, _, plain, chained) in &self.conv_tiles {
            all.push(plain);
            all.push(chained);
        }
        all.extend([
            &self.conv_pointwise,
            &self.conv_pointwise_chained,
            &self.conv_tap,
            &self.conv_matrix,
            &self.conv_matrix_chained,
            &self.conv_strided,
            &self.conv_strided_chained,
            &self.conv_split,
            &self.conv_split_chained,
            &self.conv_strided_split,
            &self.conv_strided_split_chained,
            &self.maxpool,
            &self.map,
            &self.unary,
            &self.chain,
            &self.batchnorm,
            &self.gap,
            &self.convt,
            &self.reduce_mean,
            &self.softmax,
            &self.softmax_serial,
            &self.pick_row,
            &self.matmul,
            &self.matmul_tile,
            &self.matmul_row,
            &self.matmul_row_chained,
            &self.avgpool,
            &self.cast,
            &self.where_,
            &self.embedding,
            &self.layernorm,
            &self.layernorm_row,
            &self.byte_table,
            &self.conv_row,
            &self.conv_row_chained,
            &self.resize_linear,
        ]);
        all.extend(
            self.fixed
                .iter()
                .map_while(std::sync::OnceLock::get)
                .map(|held| &held.pipeline),
        );
        all
    }

    /// **A linear Resize's dispatch** (profile version 8): the taps of the result rows and columns are the host's
    /// (`tenta_schedule::graph::resize_linear_axis`), written into the geometry as four words a coordinate (the two
    /// taps' element offsets, a row's already multiplied by the source's width, and the two weights' bits), one thread
    /// a result element. Only the plane's two axes are interpolated: the batch and channel extents stay.
    pub(crate) fn resize_linear_step<'e>(
        &'e self,
        mut words: [u32; WORDS],
        x_dims: &[u64],
        out_dims: &[u64],
        scales: &[u32],
        geometry: &mut Vec<u32>,
    ) -> Result<Step<'e>, MetalError> {
        let (&[n, c, height, width], &[on, oc, rows, columns], &[sn, sc, sh, sw]) =
            (x_dims, out_dims, scales)
        else {
            return Err(invalid("a linear Resize that is not of a plane"));
        };
        if on != n || oc != c || sn != 1.0_f32.to_bits() || sc != 1.0_f32.to_bits() {
            return Err(invalid("a linear Resize across the batch or the channels"));
        }
        let (Some(row_taps), Some(column_taps)) = (
            tenta_schedule::graph::resize_linear_axis(height, rows, f32::from_bits(sh)),
            tenta_schedule::graph::resize_linear_axis(width, columns, f32::from_bits(sw)),
        ) else {
            return Err(invalid("a linear Resize's scale"));
        };
        let total = word(n * c * rows * columns)?;
        words[6] = word(rows)?;
        words[7] = word(columns)?;
        words[8] = word(height * width)?;
        words[9] = total;
        words[10] = word(geometry.len() as u64)?;
        for tap in &row_taps {
            geometry.extend_from_slice(&[
                word(tap.first * width)?,
                word(tap.second * width)?,
                tap.first_weight.to_bits(),
                tap.second_weight.to_bits(),
            ]);
        }
        words[11] = word(geometry.len() as u64)?;
        for tap in &column_taps {
            geometry.extend_from_slice(&[
                word(tap.first)?,
                word(tap.second)?,
                tap.first_weight.to_bits(),
                tap.second_weight.to_bits(),
            ]);
        }
        Ok(Step {
            pipeline: &self.resize_linear,
            words,
            threads: total as usize,
        })
    }

    /// The dispatches of node `node`: one, except a Concat's, which writes each operand into its
    /// place in the result.
    fn node_steps<'e>(
        &'e self,
        job: &GraphJob<'_>,
        homes: &Homes<'_>,
        node: usize,
        reads: &[u32],
        write: u32,
        geometry: &mut Vec<u32>,
    ) -> Result<Vec<Step<'e>>, MetalError> {
        let program = job.program;
        let dims = |value: u32| -> Result<Vec<u64>, MetalError> {
            program
                .dims_with(value, job.symbols)
                .ok_or_else(|| invalid("a dimension that cannot be evaluated"))
        };
        let op = &program
            .nodes
            .get(node)
            .ok_or_else(|| invalid("a node the program lacks"))?
            .op;
        match op {
            GraphOp::Concat { axis } => {
                let out_dims = dims(write)?;
                let rank = out_dims.len();
                let axis = normalized_axis(*axis, rank)?;
                let out_strides = row_major_strides(&out_dims);
                let mut at = 0_u64;
                let mut steps = Vec::with_capacity(reads.len());
                for operand in reads {
                    let operand_dims = dims(*operand)?;
                    let total = u32::try_from(product(&operand_dims))
                        .map_err(|_| invalid("a Concat operand past 2^32 elements"))?;
                    let mut words = [0_u32; WORDS];
                    set_home(&mut words, 0, homes.of(write)?);
                    set_home(&mut words, 2, homes.of(*operand)?);
                    let zeros = vec![0_u64; rank];
                    fill_map(
                        &mut words,
                        &operand_dims,
                        geometry,
                        &row_major_strides(&operand_dims),
                        &zeros,
                        0,
                        total,
                    )?;
                    for (k, extent) in operand_dims.iter().enumerate() {
                        words[33 + k] = geometry.len() as u32;
                        for i in 0..*extent {
                            geometry.push(word(i * out_strides[k])?);
                        }
                    }
                    words[42] = 1;
                    words[43] = word(at * out_strides[axis])?;
                    at += operand_dims[axis];
                    steps.push(Step {
                        pipeline: &self.map,
                        words,
                        threads: total as usize,
                    });
                }
                Ok(steps)
            }
            GraphOp::Slice {
                starts,
                ends: _,
                axes,
                steps: step_list,
            } => {
                let x = *reads
                    .first()
                    .ok_or_else(|| invalid("an operand is missing"))?;
                let x_dims = dims(x)?;
                let out_dims = dims(write)?;
                let strides = row_major_strides(&x_dims);
                let rank = x_dims.len();
                // Per axis, the first source index and the step; an unlisted axis is whole.
                let mut first = vec![0_i64; rank];
                let mut step = vec![1_i64; rank];
                for (k, axis) in axes.iter().enumerate() {
                    let axis = normalized_axis(*axis, rank)?;
                    let dim = x_dims[axis] as i64;
                    let by = *step_list.get(k).ok_or_else(|| invalid("a Slice step"))?;
                    let start = *starts.get(k).ok_or_else(|| invalid("a Slice start"))?;
                    let start = if start < 0 { start + dim } else { start };
                    first[axis] = if by > 0 {
                        start.clamp(0, dim)
                    } else {
                        start.clamp(0, dim - 1)
                    };
                    step[axis] = by;
                }
                let total = u32::try_from(product(&out_dims))
                    .map_err(|_| invalid("a result past 2^32 elements"))?;
                let mut words = [0_u32; WORDS];
                set_home(&mut words, 0, homes.of(write)?);
                set_home(&mut words, 2, homes.of(x)?);
                if out_dims.len() > MAP_RANK {
                    return Err(invalid("a rank past the bound"));
                }
                words[6] = out_dims.len() as u32;
                words[7] = total;
                words[8] = 0;
                let zero_at = geometry.len() as u32;
                geometry.extend(std::iter::repeat_n(
                    0_u32,
                    out_dims.iter().copied().max().unwrap_or(1) as usize,
                ));
                for (axis, extent) in out_dims.iter().enumerate() {
                    words[9 + axis] = word(*extent)?;
                    words[17 + axis] = geometry.len() as u32;
                    for i in 0..*extent as i64 {
                        let index = first[axis] + i * step[axis];
                        let index = u64::try_from(index).map_err(|_| invalid("a Slice index"))?;
                        geometry.push(word(index * strides[axis])?);
                    }
                    words[25 + axis] = zero_at;
                }
                Ok(vec![Step {
                    pipeline: &self.map,
                    words,
                    threads: total as usize,
                }])
            }
            GraphOp::Tile { .. } | GraphOp::Pad { edge: true, .. } => {
                let x = *reads
                    .first()
                    .ok_or_else(|| invalid("an operand is missing"))?;
                let x_dims = dims(x)?;
                let out_dims = dims(write)?;
                let strides = row_major_strides(&x_dims);
                let tables: Vec<Vec<u64>> = out_dims
                    .iter()
                    .enumerate()
                    .map(|(axis, extent)| {
                        let own = x_dims[axis].max(1);
                        (0..*extent)
                            .map(|i| {
                                let source = match op {
                                    GraphOp::Pad { pads, .. } => {
                                        let shift = pads.get(axis).copied().unwrap_or(0);
                                        match i.wrapping_sub(shift) {
                                            relative if relative < own => relative,
                                            _ if i < shift => 0,
                                            _ => own - 1,
                                        }
                                    }
                                    _ => i % own,
                                };
                                source * strides[axis]
                            })
                            .collect()
                    })
                    .collect();
                let total = u32::try_from(product(&out_dims))
                    .map_err(|_| invalid("a result past 2^32 elements"))?;
                let mut words = [0_u32; WORDS];
                set_home(&mut words, 0, homes.of(write)?);
                set_home(&mut words, 2, homes.of(x)?);
                fill_tables(&mut words, &out_dims, geometry, &tables, total)?;
                Ok(vec![Step {
                    pipeline: &self.map,
                    words,
                    threads: total as usize,
                }])
            }
            GraphOp::Pad {
                pads,
                edge: false,
                value,
            } => {
                let x = *reads
                    .first()
                    .ok_or_else(|| invalid("an operand is missing"))?;
                let x_dims = dims(x)?;
                let out_dims = dims(write)?;
                let rank = out_dims.len();
                let out_strides = row_major_strides(&out_dims);
                let out_total = u32::try_from(product(&out_dims))
                    .map_err(|_| invalid("a result past 2^32 elements"))?;
                let total = u32::try_from(product(&x_dims))
                    .map_err(|_| invalid("an operand past 2^32 elements"))?;
                // the constant everywhere, then the operand over its window
                let mut fill = [0_u32; WORDS];
                set_home(&mut fill, 0, homes.of(write)?);
                set_home(&mut fill, 2, homes.of(write)?);
                fill[4] = out_total;
                fill[5] = 14;
                fill[6] = *value;
                let mut words = [0_u32; WORDS];
                set_home(&mut words, 0, homes.of(write)?);
                set_home(&mut words, 2, homes.of(x)?);
                fill_map(
                    &mut words,
                    &x_dims,
                    geometry,
                    &row_major_strides(&x_dims),
                    &vec![0_u64; rank],
                    0,
                    total,
                )?;
                let mut base = 0_u64;
                for (k, extent) in x_dims.iter().enumerate() {
                    words[33 + k] = geometry.len() as u32;
                    for i in 0..*extent {
                        geometry.push(word(i * out_strides[k])?);
                    }
                    base += pads.get(k).copied().unwrap_or(0) * out_strides[k];
                }
                words[42] = 1;
                words[43] = word(base)?;
                Ok(vec![
                    Step {
                        pipeline: &self.unary,
                        words: fill,
                        threads: out_total as usize,
                    },
                    Step {
                        pipeline: &self.map,
                        words,
                        threads: total as usize,
                    },
                ])
            }
            _ => self
                .node_step(job, homes, node, reads, write, geometry)
                .map(|step| vec![step]),
        }
    }

    /// The dispatch of node `node`, whose operands are `reads` and whose result is `write`.
    fn node_step<'e>(
        &'e self,
        job: &GraphJob<'_>,
        homes: &Homes<'_>,
        node: usize,
        reads: &[u32],
        write: u32,
        geometry: &mut Vec<u32>,
    ) -> Result<Step<'e>, MetalError> {
        let program = job.program;
        let dims = |value: u32| -> Result<Vec<u64>, MetalError> {
            program
                .dims_with(value, job.symbols)
                .ok_or_else(|| invalid("a dimension that cannot be evaluated"))
        };
        let op = &program
            .nodes
            .get(node)
            .ok_or_else(|| invalid("a node the program lacks"))?
            .op;
        let out_dims = dims(write)?;
        let total = u32::try_from(product(&out_dims))
            .map_err(|_| invalid("a result past 2^32 elements"))?;
        let mut words = [0_u32; WORDS];
        set_home(&mut words, 0, homes.of(write)?);
        let read = |index: usize| -> Result<u32, MetalError> {
            reads
                .get(index)
                .copied()
                .ok_or_else(|| invalid("an operand is missing"))
        };
        match op {
            GraphOp::Conv {
                group,
                kernel,
                pads,
                strides,
                dilations,
            } => {
                let (x, w) = (read(0)?, read(1)?);
                let (x_dims, w_dims) = (dims(x)?, dims(w)?);
                // A Conv that reads a folded Pad's input runs with the padding the load named: the
                // kernel reads a position outside the plane as +0.0 on every side, the bottom and the
                // right by the output's extents. A Pad of one row left a tensor of three dimensions.
                let folded = job
                    .pads
                    .binary_search_by_key(&node, |(conv, _)| *conv)
                    .ok()
                    .and_then(|at| job.pads.get(at))
                    .map(|(_, pads)| pads);
                let pads = folded.map_or(pads.as_slice(), |pads| pads.as_slice());
                let x_dims = match (folded, x_dims.as_slice()) {
                    (Some(_), [n, c, row]) => vec![*n, *c, 1, *row],
                    _ => x_dims,
                };
                let ([n, c, h, wd], [m, cg, kh, kw], [_, _, ho, wo]) =
                    (four(&x_dims)?, four(&w_dims)?, four(&out_dims)?);
                set_home(&mut words, 2, homes.of(x)?);
                set_home(&mut words, 4, homes.of(w)?);
                if let Some(bias) = reads.get(2) {
                    set_home(&mut words, 6, homes.of(*bias)?);
                    words[8] = 1;
                }
                let group_outputs = m / (*group).max(1);
                for (slot, value) in [
                    (9, n),
                    (10, c),
                    (11, h),
                    (12, wd),
                    (13, m),
                    (14, cg),
                    (15, kh),
                    (16, kw),
                    (17, ho),
                    (18, wo),
                    (19, strides[0]),
                    (20, strides[1]),
                    (21, pads[0]),
                    (22, pads[1]),
                    (23, dilations[0]),
                    (24, dilations[1]),
                    (25, group_outputs),
                ] {
                    words[slot] = word(value)?;
                }
                words[26] = total;
                let _ = kernel;
                self.conv_step(words)
            }
            GraphOp::MaxPool {
                kernel,
                pads,
                strides,
            } => {
                let x = read(0)?;
                let x_dims = dims(x)?;
                let ([n, c, h, wd], [_, _, ho, wo]) = (four(&x_dims)?, four(&out_dims)?);
                set_home(&mut words, 2, homes.of(x)?);
                for (slot, value) in [
                    (4, n * c),
                    (5, h),
                    (6, wd),
                    (7, ho),
                    (8, wo),
                    (9, kernel[0]),
                    (10, kernel[1]),
                    (11, strides[0]),
                    (12, strides[1]),
                    (13, pads[0]),
                    (14, pads[1]),
                ] {
                    words[slot] = word(value)?;
                }
                words[15] = total;
                Ok(Step {
                    pipeline: &self.maxpool,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::Relu
            | GraphOp::Sigmoid
            | GraphOp::Identity
            | GraphOp::Reshape
            | GraphOp::Squeeze { .. }
            | GraphOp::Unsqueeze { .. }
            | GraphOp::Sqrt
            | GraphOp::Pow
            | GraphOp::Erf
            | GraphOp::Tanh
            | GraphOp::Sin
            | GraphOp::Cos
            | GraphOp::Exp
            | GraphOp::Reciprocal
            | GraphOp::Softplus
            | GraphOp::Clip { .. } => {
                let x = read(0)?;
                set_home(&mut words, 2, homes.of(x)?);
                words[4] = total;
                words[5] = match op {
                    GraphOp::Relu => 1,
                    GraphOp::Sigmoid => 2,
                    GraphOp::Sqrt => 4,
                    GraphOp::Pow => 5,
                    GraphOp::Erf => 6,
                    GraphOp::Tanh => 7,
                    GraphOp::Sin => 8,
                    GraphOp::Cos => 9,
                    GraphOp::Exp => 10,
                    GraphOp::Reciprocal => 11,
                    GraphOp::Softplus => 12,
                    GraphOp::Clip { .. } => 13,
                    _ => 0,
                };
                if let GraphOp::Clip { lo, hi } = op {
                    words[6] = lo.unwrap_or(0);
                    words[7] = hi.unwrap_or(0);
                    words[8] = u32::from(lo.is_some()) | (u32::from(hi.is_some()) << 1);
                }
                Ok(Step {
                    pipeline: &self.unary,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::Add
            | GraphOp::Mul
            | GraphOp::Sub
            | GraphOp::Div
            | GraphOp::PRelu
            | GraphOp::Equal => {
                let (a, b) = (read(0)?, read(1)?);
                let (a_dims, b_dims) = (dims(a)?, dims(b)?);
                set_home(&mut words, 2, homes.of(a)?);
                set_home(&mut words, 4, homes.of(b)?);
                let a_maps = steps_of(&a_dims, &out_dims)?;
                let b_maps = steps_of(&b_dims, &out_dims)?;
                fill_map_merged(
                    &mut words,
                    &out_dims,
                    &a_maps,
                    &b_maps,
                    match op {
                        GraphOp::Sub => 2,
                        GraphOp::Mul => 3,
                        GraphOp::Div => 4,
                        GraphOp::PRelu => 5,
                        GraphOp::Equal => 6,
                        _ => 1,
                    },
                    total,
                )?;
                Ok(Step {
                    pipeline: &self.map,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::Transpose { perm } => {
                let x = read(0)?;
                let x_dims = dims(x)?;
                let strides = row_major_strides(&x_dims);
                let a_maps: Vec<u64> = perm
                    .iter()
                    .map(|axis| {
                        strides
                            .get(*axis)
                            .copied()
                            .ok_or_else(|| invalid("a permutation past the rank"))
                    })
                    .collect::<Result<_, _>>()?;
                set_home(&mut words, 2, homes.of(x)?);
                let b_maps = vec![0_u64; out_dims.len()];
                fill_map_merged(&mut words, &out_dims, &a_maps, &b_maps, 0, total)?;
                Ok(Step {
                    pipeline: &self.map,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::Resize { scales, linear } => {
                let x = read(0)?;
                if *linear {
                    let x_dims = dims(x)?;
                    set_home(&mut words, 2, homes.of(x)?);
                    return self.resize_linear_step(words, &x_dims, &out_dims, scales, geometry);
                }
                let x_dims = dims(x)?;
                set_home(&mut words, 2, homes.of(x)?);
                let strides = row_major_strides(&x_dims);
                if out_dims.len() > MAP_RANK || scales.len() != x_dims.len() {
                    return Err(invalid("a Resize past the rank bound"));
                }
                let mut starts_a = [0_u32; MAP_RANK];
                let mut starts_b = [0_u32; MAP_RANK];
                let zero_len = out_dims.iter().copied().max().unwrap_or(1) as usize;
                let zero_at = geometry.len() as u32;
                geometry.extend(std::iter::repeat_n(0_u32, zero_len));
                for axis in 0..out_dims.len() {
                    let scale = f64::from(f32::from_bits(scales[axis]));
                    let last = x_dims[axis] - 1;
                    starts_a[axis] = geometry.len() as u32;
                    for i in 0..out_dims[axis] {
                        let source = (i as f64 / scale).floor();
                        let index = if source >= last as f64 {
                            last
                        } else {
                            source as u64
                        };
                        geometry.push(word(index * strides[axis])?);
                    }
                    starts_b[axis] = zero_at;
                }
                words[6] = out_dims.len() as u32;
                words[7] = total;
                words[8] = 0;
                for axis in 0..out_dims.len() {
                    words[9 + axis] = word(out_dims[axis])?;
                    words[17 + axis] = starts_a[axis];
                    words[25 + axis] = starts_b[axis];
                }
                Ok(Step {
                    pipeline: &self.map,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::Expand { .. } => {
                let x = read(0)?;
                let x_dims = dims(x)?;
                set_home(&mut words, 2, homes.of(x)?);
                fill_map_merged(
                    &mut words,
                    &out_dims,
                    &steps_of(&x_dims, &out_dims)?,
                    &vec![0_u64; out_dims.len()],
                    0,
                    total,
                )?;
                Ok(Step {
                    pipeline: &self.map,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::Fill { value, .. } => {
                set_home(&mut words, 2, homes.of(write)?);
                words[4] = total;
                words[5] = 14;
                words[6] = *value;
                Ok(Step {
                    pipeline: &self.unary,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::ConstantList { values, .. } => {
                if values.len() as u64 != u64::from(total) {
                    return Err(invalid("a constant list that does not fill its result"));
                }
                set_home(&mut words, 2, homes.of(write)?);
                words[4] = total;
                words[5] = 15;
                words[6] = geometry.len() as u32;
                geometry.extend_from_slice(values);
                Ok(Step {
                    pipeline: &self.unary,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::Embedding => {
                let (table, ids) = (read(0)?, read(1)?);
                let table_dims = dims(table)?;
                set_home(&mut words, 2, homes.of(table)?);
                set_home(&mut words, 4, homes.of(ids)?);
                words[6] = word(
                    *table_dims
                        .first()
                        .ok_or_else(|| invalid("a scalar table"))?,
                )?;
                words[7] = word(product(&table_dims[1..]))?;
                words[8] = total;
                Ok(Step {
                    pipeline: &self.embedding,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::LayerNorm { epsilon } => {
                let x = read(0)?;
                let x_dims = dims(x)?;
                let extent = *x_dims
                    .last()
                    .ok_or_else(|| invalid("a normalization of a scalar"))?;
                set_home(&mut words, 2, homes.of(x)?);
                set_home(&mut words, 4, homes.of(read(1)?)?);
                if let Ok(bias) = read(2) {
                    set_home(&mut words, 6, homes.of(bias)?);
                    words[8] = 1;
                } else {
                    set_home(&mut words, 6, homes.of(x)?);
                }
                words[9] = *epsilon;
                let rows = product(&x_dims) / extent.max(1);
                words[10] = word(rows)?;
                words[11] = word(extent)?;
                if extent <= 1024 {
                    return Ok(Step {
                        pipeline: &self.layernorm_row,
                        words,
                        threads: (rows as usize) * 32,
                    });
                }
                Ok(Step {
                    pipeline: &self.layernorm,
                    words,
                    threads: rows as usize,
                })
            }
            GraphOp::ReduceMean | GraphOp::ReduceSum | GraphOp::Softmax => {
                let x = read(0)?;
                let x_dims = dims(x)?;
                let extent = *x_dims
                    .last()
                    .ok_or_else(|| invalid("a reduction of a scalar"))?;
                set_home(&mut words, 2, homes.of(x)?);
                let rows = product(&x_dims) / extent.max(1);
                words[4] = word(rows)?;
                words[5] = word(extent)?;
                words[6] = u32::from(matches!(op, GraphOp::ReduceSum));
                let softmax = matches!(op, GraphOp::Softmax);
                let a_thread_a_row = softmax_rows_take_a_thread(rows);
                Ok(Step {
                    pipeline: match (softmax, a_thread_a_row) {
                        (true, true) => &self.softmax_serial,
                        (true, false) => &self.softmax,
                        (false, _) => &self.reduce_mean,
                    },
                    words,
                    threads: if softmax && !a_thread_a_row {
                        (rows as usize) * 32
                    } else {
                        rows as usize
                    },
                })
            }
            GraphOp::ArgMax | GraphOp::ReduceMax => {
                let x = read(0)?;
                let x_dims = dims(x)?;
                let extent = *x_dims.last().ok_or_else(|| invalid("a pick of a scalar"))?;
                set_home(&mut words, 2, homes.of(x)?);
                let rows = product(&x_dims) / extent.max(1);
                words[4] = word(rows)?;
                words[5] = word(extent)?;
                words[6] = u32::from(matches!(op, GraphOp::ArgMax));
                Ok(Step {
                    pipeline: &self.pick_row,
                    words,
                    threads: (rows as usize) * GROUP_THREADS,
                })
            }
            GraphOp::MatMul => {
                let (a, b) = (read(0)?, read(1)?);
                let (a_dims, b_dims) = (dims(a)?, dims(b)?);
                set_home(&mut words, 2, homes.of(a)?);
                set_home(&mut words, 4, homes.of(b)?);
                let rank = out_dims.len();
                if rank < 2 || a_dims.len() < 2 || b_dims.len() < 2 {
                    return Err(invalid("a MatMul of rank below two"));
                }
                let (m, n) = (out_dims[rank - 2], out_dims[rank - 1]);
                let k = a_dims[a_dims.len() - 1];
                let batch_rank = rank - 2;
                let batches: u64 = out_dims[..batch_rank].iter().product();
                let offsets = |d: &[u64]| -> Vec<u32> {
                    let strides = row_major_strides(d);
                    let own = d.len() - 2;
                    let mut coord = vec![0_u64; batch_rank];
                    let mut table = Vec::with_capacity(batches as usize);
                    for _ in 0..batches {
                        let mut offset = 0_u64;
                        for axis in 0..own {
                            if d[axis] != 1 {
                                offset += coord[batch_rank - own + axis] * strides[axis];
                            }
                        }
                        table.push(offset as u32);
                        for axis in (0..batch_rank).rev() {
                            coord[axis] += 1;
                            if coord[axis] < out_dims[axis] {
                                break;
                            }
                            coord[axis] = 0;
                        }
                    }
                    table
                };
                words[6] = word(m)?;
                words[7] = word(n)?;
                words[8] = word(k)?;
                words[9] = geometry.len() as u32;
                geometry.extend(offsets(&a_dims));
                words[10] = geometry.len() as u32;
                geometry.extend(offsets(&b_dims));
                words[11] = total;
                // A MatMul of one row is the row product (`matmul_is_one_row`); an empty one keeps g_matmul, whose
                // threads stop at the total.
                if crate::graph_host::matmul_is_one_row(m) && total > 0 {
                    let blocks = n.div_ceil(8);
                    words[12] = word(blocks)?;
                    return Ok(Step {
                        pipeline: &self.matmul_row,
                        words,
                        threads: usize::try_from(batches * blocks)
                            .map_err(|_| invalid("a column block count"))?
                            * GROUP_THREADS,
                    });
                }
                // Past a few thousand outputs the operands are staged in tiles (the same sum, in
                // the same order, per output).
                if total >= 4096 {
                    let tiles_n = n.div_ceil(64);
                    let tiles_m = m.div_ceil(32);
                    words[12] = word(tiles_n)?;
                    words[13] = word(tiles_m)?;
                    return Ok(Step {
                        pipeline: &self.matmul_tile,
                        words,
                        threads: usize::try_from(batches * tiles_n * tiles_m)
                            .map_err(|_| invalid("a tile count"))?
                            * GROUP_THREADS,
                    });
                }
                Ok(Step {
                    pipeline: &self.matmul,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::AveragePool { kernel, strides } => {
                let x = read(0)?;
                let x_dims = dims(x)?;
                let [_, _, h, wd] = four(&x_dims)?;
                let [_, _, ho, wo] = four(&out_dims)?;
                set_home(&mut words, 2, homes.of(x)?);
                words[4] = word(h)?;
                words[5] = word(wd)?;
                words[6] = word(ho)?;
                words[7] = word(wo)?;
                words[8] = word(kernel[0])?;
                words[9] = word(kernel[1])?;
                words[10] = word(strides[0])?;
                words[11] = word(strides[1])?;
                words[12] = total;
                Ok(Step {
                    pipeline: &self.avgpool,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::Cast { from, to } => {
                let x = read(0)?;
                set_home(&mut words, 2, homes.of(x)?);
                words[4] = total;
                words[5] = match (*from, *to) {
                    (66, 100) => 0,
                    (100, 66) => 1,
                    (100, 100) => 2, // a bool cast to bool: the bytes
                    _ => {
                        return Err(invalid(
                            "a Cast between types the Metal programs do not hold",
                        ));
                    }
                };
                Ok(Step {
                    pipeline: &self.cast,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::Where => {
                let (c, x, y) = (read(0)?, read(1)?, read(2)?);
                for (value, at) in [(c, 2), (x, 4), (y, 6)] {
                    set_home(&mut words, at, homes.of(value)?);
                }
                if out_dims.len() > MAP_RANK {
                    return Err(invalid("a rank past the bound"));
                }
                words[8] = out_dims.len() as u32;
                words[9] = total;
                for (axis, extent) in out_dims.iter().enumerate() {
                    words[10 + axis] = word(*extent)?;
                }
                for (value, base) in [(c, 18), (x, 26), (y, 34)] {
                    let steps = steps_of(&dims(value)?, &out_dims)?;
                    for (axis, extent) in out_dims.iter().enumerate() {
                        words[base + axis] = geometry.len() as u32;
                        for i in 0..*extent {
                            geometry.push(word(i * steps[axis])?);
                        }
                    }
                }
                Ok(Step {
                    pipeline: &self.where_,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::HardSigmoid { alpha, beta } => {
                let x = read(0)?;
                set_home(&mut words, 2, homes.of(x)?);
                words[4] = total;
                words[5] = 3;
                words[6] = *alpha;
                words[7] = *beta;
                Ok(Step {
                    pipeline: &self.unary,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::BatchNormalization { epsilon } => {
                let x = read(0)?;
                let x_dims = dims(x)?;
                set_home(&mut words, 2, homes.of(x)?);
                for (k, at) in [(1, 4), (2, 6), (3, 8), (4, 10)] {
                    set_home(&mut words, at, homes.of(read(k)?)?);
                }
                words[12] = *epsilon;
                words[13] = word(
                    *x_dims
                        .get(1)
                        .ok_or_else(|| invalid("a BatchNormalization of rank one"))?,
                )?;
                words[14] = word(x_dims.iter().skip(2).product::<u64>())?;
                words[15] = total;
                Ok(Step {
                    pipeline: &self.batchnorm,
                    words,
                    threads: total as usize,
                })
            }
            GraphOp::GlobalAveragePool => {
                let x = read(0)?;
                let x_dims = dims(x)?;
                let [n, c, h, wd] = four(&x_dims)?;
                set_home(&mut words, 2, homes.of(x)?);
                words[4] = word(n * c)?;
                words[5] = word(h * wd)?;
                Ok(Step {
                    pipeline: &self.gap,
                    words,
                    // a SIMD group (32 lanes) a plane
                    threads: (n * c) as usize * 32,
                })
            }
            GraphOp::ConvTranspose { kernel } => {
                let (x, w) = (read(0)?, read(1)?);
                let (x_dims, w_dims) = (dims(x)?, dims(w)?);
                let ([_, c, h, wd], [_, m, _, _], [_, _, ho, wo]) =
                    (four(&x_dims)?, four(&w_dims)?, four(&out_dims)?);
                set_home(&mut words, 2, homes.of(x)?);
                set_home(&mut words, 4, homes.of(w)?);
                if let Some(bias) = reads.get(2) {
                    set_home(&mut words, 6, homes.of(*bias)?);
                    words[8] = 1;
                }
                words[9] = word(c)?;
                words[10] = word(h)?;
                words[11] = word(wd)?;
                words[12] = word(m)?;
                words[13] = word(kernel[0].max(1))?;
                words[14] = word(kernel[1].max(1))?;
                words[15] = word(ho)?;
                words[16] = word(wo)?;
                words[17] = total;
                Ok(Step {
                    pipeline: &self.convt,
                    words,
                    threads: total as usize,
                })
            }
            _ => Err(invalid("an operation the Metal graph programs do not run")),
        }
    }
}

/// Where the values of one run live.
struct Homes<'a> {
    fused: &'a FusedProgram,
    inputs: &'a [usize],
    /// The folded ports of bytes: `(port, where its table's values lie in the outputs buffer)`.
    folded: &'a [(usize, usize)],
    outputs: &'a [usize],
    weights: &'a [u64],
    /// The dispatch being made is a member of a group: a value the plan gives no place is one the
    /// group does not store, named by `chain::UNSTORED` until the group's own dispatch is written.
    in_a_group: std::cell::Cell<bool>,
}

impl Homes<'_> {
    fn of(&self, value: u32) -> Result<Home, MetalError> {
        let location = self
            .fused
            .arena
            .locations
            .get(value as usize)
            .copied()
            .ok_or_else(|| invalid("a value with no location"))?;
        let (space, offset) = match location {
            ValueLocation::Input(port) => match self.folded.iter().find(|(of, _)| *of == port) {
                Some((_, place)) => (1, *place as u64),
                None => (
                    3,
                    *self
                        .inputs
                        .get(port)
                        .ok_or_else(|| invalid("an input port"))? as u64,
                ),
            },
            ValueLocation::Weight(index) => (
                2,
                *self.weights.get(index).ok_or_else(|| invalid("a weight"))?,
            ),
            ValueLocation::Output(port) => (
                1,
                *self
                    .outputs
                    .get(port)
                    .ok_or_else(|| invalid("an output port"))? as u64,
            ),
            ValueLocation::Arena(offset) => (0, offset),
            ValueLocation::Absorbed if self.in_a_group.get() => {
                return Ok(Home {
                    space: 0,
                    offset: chain::UNSTORED,
                });
            }
            ValueLocation::Unused | ValueLocation::Absorbed => {
                return Err(invalid("a value no dispatch writes"));
            }
        };
        Ok(Home {
            space,
            offset: u32::try_from(offset).map_err(|_| invalid("an offset past 4 GiB"))?,
        })
    }
}

fn set_home(words: &mut [u32; WORDS], at: usize, home: Home) {
    words[at] = home.space;
    words[at + 1] = home.offset;
}

fn word(value: u64) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| invalid("a figure past 32 bits"))
}

fn normalized_axis(axis: i64, rank: usize) -> Result<usize, MetalError> {
    let rank = rank as i64;
    let axis = if axis < 0 { axis + rank } else { axis };
    usize::try_from(axis)
        .ok()
        .filter(|a| (*a as i64) < rank)
        .ok_or_else(|| invalid("an axis past the rank"))
}

fn product(dims: &[u64]) -> u64 {
    dims.iter().product()
}

fn four(dims: &[u64]) -> Result<[u64; 4], MetalError> {
    <[u64; 4]>::try_from(dims).map_err(|_| invalid("a tensor that is not rank four"))
}

fn element_count(job: &GraphJob<'_>, value: u32) -> Result<u32, MetalError> {
    let dims = job
        .program
        .dims_with(value, job.symbols)
        .ok_or_else(|| invalid("a dimension that cannot be evaluated"))?;
    word(product(&dims))
}

/// A step's parameter words as the bytes the kernel reads.
pub(crate) fn step_block(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// Where a request's own buffers lie in a run's set: its arena, its outputs and its inputs. The
/// first request's are slots 0, 1 and 3 (beside the weights at 2, the geometry at 4 and the tap
/// weights at 5, which every request reads); each request after it has three slots of its own.
const fn request_slots(request: usize) -> [usize; 3] {
    if request == 0 {
        [0, 1, 3]
    } else {
        let base = 6 + 3 * (request - 1);
        [base, base + 1, base + 2]
    }
}

/// One step's dispatch for the first request of a set ([`request_dispatch`]).
pub(crate) fn step_dispatch<'c, 's>(
    set: crate::device::BatchSet<'c, 's>,
    pipeline: &'c MetalPipeline,
    block: Vec<u8>,
    groups: usize,
) -> Result<MetalDispatch<'c>, MetalError> {
    request_dispatch(set, 0, pipeline, block, groups)
}

/// One step's dispatch for request `request` of a set: its arena and outputs written, its inputs,
/// the weights and the geometry read, and for `g_conv_mu` the tap weights (the one kernel with a
/// sixth buffer, after its parameter block).
pub(crate) fn request_dispatch<'c, 's>(
    set: crate::device::BatchSet<'c, 's>,
    request: usize,
    pipeline: &'c MetalPipeline,
    block: Vec<u8>,
    groups: usize,
) -> Result<MetalDispatch<'c>, MetalError> {
    let with_taps = pipeline.function().starts_with("g_conv_mu");
    let [arena, outputs, inputs] = request_slots(request);
    let ([weights, inputs, geometry, taps], [arena, outputs]) = set.slots(
        [2, inputs, 4, if with_taps { 5 } else { 2 }],
        [arena, outputs],
    )?;
    let mut bindings = vec![
        MetalBinding::Write(arena),
        MetalBinding::Write(outputs),
        MetalBinding::Read(weights),
        MetalBinding::Read(inputs),
        MetalBinding::Read(geometry),
        MetalBinding::Inline(block),
    ];
    if with_taps {
        bindings.push(MetalBinding::Read(taps));
    }
    Ok(MetalDispatch::checked(
        pipeline,
        bindings,
        [groups, 1, 1],
        [GROUP_THREADS, 1, 1],
    ))
}

fn row_major_strides(dims: &[u64]) -> Vec<u64> {
    let mut strides = vec![1_u64; dims.len()];
    for axis in (0..dims.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * dims[axis + 1];
    }
    strides
}

/// The element steps of an operand of `dims` read at every position of `out_dims`: its row-major
/// stride on an axis it spans, zero on an axis it broadcasts.
fn steps_of(dims: &[u64], out_dims: &[u64]) -> Result<Vec<u64>, MetalError> {
    let lead = out_dims
        .len()
        .checked_sub(dims.len())
        .ok_or_else(|| invalid("an operand of higher rank than the result"))?;
    let strides = row_major_strides(dims);
    Ok((0..out_dims.len())
        .map(|axis| {
            axis.checked_sub(lead)
                .map_or(0, |own| if dims[own] == 1 { 0 } else { strides[own] })
        })
        .collect())
}

/// [`fill_map`] over the fewest axes: an axis of extent one is dropped, and two neighbouring axes
/// are one when both operands step over the inner one's extent in the outer (the elements of
/// the merged axis are read at `i * inner step`), so a broadcast over a contiguous run is one axis and
/// the kernel walks fewer axes and reads fewer table entries a thread.
fn fill_map_merged(
    words: &mut [u32; WORDS],
    out_dims: &[u64],
    a_steps: &[u64],
    b_steps: &[u64],
    op: u32,
    total: u32,
) -> Result<(), MetalError> {
    let mut merged: Vec<(u64, u64, u64)> = Vec::with_capacity(out_dims.len());
    for ((extent, a), b) in out_dims.iter().zip(a_steps).zip(b_steps) {
        if *extent == 1 {
            continue;
        }
        match merged.last_mut() {
            Some((outer, outer_a, outer_b)) if *outer_a == a * extent && *outer_b == b * extent => {
                *outer *= extent;
                *outer_a = *a;
                *outer_b = *b;
            }
            _ => merged.push((*extent, *a, *b)),
        }
    }
    if merged.is_empty() {
        merged.push((1, 0, 0));
    }
    if merged.len() > MAP_RANK {
        return Err(invalid("a rank past the bound"));
    }
    // The maps are strides here (word 44), so the table of a long merged axis is never built.
    words[6] = merged.len() as u32;
    words[7] = total;
    words[8] = op;
    words[44] = 1;
    for (axis, (extent, a, b)) in merged.iter().enumerate() {
        words[9 + axis] = word(*extent)?;
        words[17 + axis] = word(*a)?;
        words[25 + axis] = word(*b)?;
    }
    Ok(())
}

/// Writes the extents and the two operands' per-axis maps (`i * step`) of a map-read node.
fn fill_map(
    words: &mut [u32; WORDS],
    out_dims: &[u64],
    geometry: &mut Vec<u32>,
    a_steps: &[u64],
    b_steps: &[u64],
    op: u32,
    total: u32,
) -> Result<(), MetalError> {
    if out_dims.len() > MAP_RANK {
        return Err(invalid("a rank past the bound"));
    }
    words[6] = out_dims.len() as u32;
    words[7] = total;
    words[8] = op;
    for (axis, extent) in out_dims.iter().enumerate() {
        words[9 + axis] = word(*extent)?;
        for (base, steps) in [(17, a_steps), (25, b_steps)] {
            words[base + axis] = geometry.len() as u32;
            for i in 0..*extent {
                geometry.push(word(i * steps[axis])?);
            }
        }
    }
    Ok(())
}

/// Writes the extents and, for the first operand, per-axis source offset tables (the node's own, not `i * step`) of a map-read copy.
fn fill_tables(
    words: &mut [u32; WORDS],
    out_dims: &[u64],
    geometry: &mut Vec<u32>,
    tables: &[Vec<u64>],
    total: u32,
) -> Result<(), MetalError> {
    if out_dims.len() > MAP_RANK {
        return Err(invalid("a rank past the bound"));
    }
    words[6] = out_dims.len() as u32;
    words[7] = total;
    words[8] = 0;
    let zero_at = geometry.len() as u32;
    geometry.extend(std::iter::repeat_n(
        0_u32,
        out_dims.iter().copied().max().unwrap_or(1) as usize,
    ));
    for (axis, extent) in out_dims.iter().enumerate() {
        words[9 + axis] = word(*extent)?;
        words[17 + axis] = geometry.len() as u32;
        for offset in &tables[axis] {
            geometry.push(word(*offset)?);
        }
        words[25 + axis] = zero_at;
    }
    Ok(())
}

/// A request's dispatches, their labels in a profiled run, and the geometry words they read.
type DispatchList<'e> = (Vec<Step<'e>>, Vec<String>, std::sync::Arc<[u32]>);

/// Where a request's inputs, outputs and folded byte tables lie in its seat's buffers: the same
/// offsets for every request of a call.
pub(crate) struct RequestLayout {
    input_offsets: Vec<usize>,
    output_offsets: Vec<usize>,
    output_needs: Vec<usize>,
    /// A folded port of bytes: its table's values lie behind the outputs in the seat's outputs
    /// buffer (4 bytes an element), written there by the lookup before any node runs.
    folded: Vec<(usize, usize)>,
    /// The bytes of the inputs' buffer and of the outputs' (the tables included).
    inputs: usize,
    outputs: usize,
}

/// A request's inputs and its output buffers, packed at 16-byte offsets.
fn request_layout(
    job: &GraphJob<'_>,
    input_lengths: &[usize],
) -> Result<RequestLayout, MetalError> {
    let program = job.program;
    let mut input_offsets = Vec::with_capacity(input_lengths.len());
    let mut inputs = 0_usize;
    for length in input_lengths {
        input_offsets.push(inputs);
        inputs += length.next_multiple_of(16);
    }
    let mut output_offsets = Vec::with_capacity(program.outputs.len());
    let mut output_needs = Vec::with_capacity(program.outputs.len());
    let mut outputs = 0_usize;
    for value in &program.outputs {
        output_offsets.push(outputs);
        let need = usize::try_from(
            program
                .bytes_with(*value, job.symbols)
                .ok_or_else(|| invalid("an output size that cannot be evaluated"))?,
        )
        .map_err(|_| invalid("an output size"))?;
        output_needs.push(need);
        outputs += need.next_multiple_of(16);
    }
    let mut folded = Vec::with_capacity(job.bytes.len());
    for byte in job.bytes {
        let count = *input_lengths
            .get(byte.port)
            .ok_or_else(|| invalid("a port of bytes the request lacks"))?;
        folded.push((byte.port, outputs));
        outputs += (count * 4).next_multiple_of(16);
    }
    Ok(RequestLayout {
        input_offsets,
        output_offsets,
        output_needs,
        folded,
        inputs,
        outputs,
    })
}
