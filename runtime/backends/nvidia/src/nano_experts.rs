// =============================================================================
// File: nano_experts.rs
// Description: Execute Nano expert pairs on their rank and restore gate order.
// Example: let rows = experts.run(layer, &selection, &latent)?;
// =============================================================================

use super::side::{SideRoad, forks_early};
use super::tables::{LaneTable, LaneTables};
use super::{
    NanoArenas,
    products::{PromptShape, RowCoding},
};
use super::{NanoScope, branches};
use crate::driver::{
    Arg, CLASS_GRANULE, DeviceBuffer, DeviceView, Event, LoadedKernel, ModuleMap, Stream,
};
use crate::emitter::kernels::nano_prefill::columns::column_tiles;
use crate::emitter::kernels::nano_prefill::experts::{
    Matrices, TILE, expert_tiles, shares_tiles, side_by_side, tile_descriptors, tile_header,
    tile_views, turned_descriptors, turned_views,
};
use crate::emitter::kernels::nano_product::{
    block_descriptors, down_descriptors, experts, nano_up, pack_experts,
};
use crate::emitter::kernels::nemochonk::bf16::experts::{
    ExpertMatrix, Lay, TILE_BYTES, TOKENS, nano_bf16_experts, tile_count,
};
use crate::emitter::kernels::nemochonk::int8::{
    Int8Codes, Int8Form, Int8Matrix, Int8Out, Int8Weights, int8_descriptors, int8_header,
    int8_product, int8_ring, int8_row_bytes, int8_tile, int8_views,
};
use crate::emitter::kernels::nemochonk::residual::{
    EXPERT_WIDTH, NANO_LOCAL_ROW, NANO_PACKET_BYTES, NANO_PACKET_HEAD,
};
use crate::emitter::kernels::nemochonk::route::shared::{
    SHARED_PACKET, nano_coded_launches, nano_expert_tiles, nano_shared_launches, shared_down,
    shared_grid,
};
use crate::emitter::kernels::nemochonk::route::{
    Jobs, ROUTE_BIAS, ROUTE_GATES, ROUTE_SCORES, nano_expert_launches, nano_route, route_grid,
    route_packet,
};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::{EngineError, target_of};
use crate::kernel::{LaunchConfig, Target};
use crate::nano_cache::MIN_SLOTS as ROUTES;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use tenta_execution_artifact::ManifestTensorDescriptor;
use tenta_tensor_parallel::nemochonk::{ExpertJob, expert_dispatch, nano_turns};
use tenta_tensor_parallel::partition::floor_partition;

#[path = "nano_joined.rs"]
mod joined;

const INNER: usize = 4096;

const HEADER: usize = 16;
/// Most packet and activation bytes of one pick: its two descriptors, of which
/// a tile's is the longest, its latent row and its activations. The picks of a
/// launch share latent rows, but a block may run in turns, and each turn has a
/// packet of its own with every latent row that it reads.
const PICK_INPUT: usize = 2 * TILE + 4 * EXPERT_WIDTH + 4 * INNER;
const ROW_INPUT: usize = ROUTES * PICK_INPUT;
/// The expert rows of one row. A rank's room holds those of a whole block, and
/// the reduction takes exactly those of its pass.
const ROW_RESULT: usize = ROUTES * 4 * EXPERT_WIDTH;
const _: () = assert!(ROW_RESULT == NANO_PACKET_BYTES - NANO_PACKET_HEAD);
/// Bytes on each rank for a block of `rows`: the inputs, then the results.
const fn block(rows: usize) -> usize {
    rows * (ROW_INPUT + ROW_RESULT)
}
/// The same inputs of a row under the BF16 plan, each pick in a tile of its own: two descriptors and a rounded activation. The
/// latent rows stay in the block's scratch.
const ROUNDED_INPUT: usize = ROUTES * (2 * TILE_BYTES + ExpertMatrix::Up.line());
/// Bytes of a row's inputs in the room of `shape`.
const fn inputs(shape: PromptShape) -> usize {
    if shape.rounds {
        ROUNDED_INPUT
    } else {
        ROW_INPUT
    }
}
/// Bytes on each rank for the passes of `shape`: a block's, or what the slices of the widest pass need together where that is
/// more, which is less where they go through a `ring` ([`rings`]).
pub(super) const fn work(shape: PromptShape, ring: bool) -> usize {
    let [block, joined] = if shape.rounds {
        let block = shape.rows * (ROUNDED_INPUT + ROW_RESULT);
        [block, joined::rounded_work(shape)]
    } else {
        [block(shape.rows), joined::work(shape, ring)]
    };
    if joined > block { joined } else { block }
}
const _: () = assert!(TILE >= HEADER);
// A decode pass has its packets and activations in front of the results too.
const _: () = assert!(
    PromptShape::BF16.rows * ROUNDED_INPUT >= PromptShape::ROWS.rows * ROW_INPUT
        && ExpertMatrix::Down.line() * ROUTES == ROW_RESULT
);
/// Bytes of one latent row in codes. A pass over codes takes less than an exact one: its activations have a third of the
/// bytes, and one copy of the latent rows, behind the packets, serves every turn.
const CODED_ROW: usize = int8_row_bytes(EXPERT_WIDTH);
const _: () =
    assert!(ROUTES * (2 * int8_tile(128) + int8_row_bytes(INNER)) + CODED_ROW <= ROW_INPUT);
/// Bytes of one latent row that is rounded.
const ROUNDED_LATENT: usize = 2 * EXPERT_WIDTH;
/// The granules either form is charged as.
const _: () = assert!(
    (work(PromptShape::CODED, false) as u64).div_ceil(CLASS_GRANULE) == 221
        && (work(PromptShape::CODED.sliced(4), false) as u64).div_ceil(CLASS_GRANULE) == 221
        && (work(PromptShape::EXACT, false) as u64).div_ceil(CLASS_GRANULE) == 28
        && (work(PromptShape::BF16, false) as u64).div_ceil(CLASS_GRANULE) == 113
        && (work(PromptShape::BF16.sliced(4), false) as u64).div_ceil(CLASS_GRANULE) == 234
        && (work(PromptShape::BF16.sliced(8), false) as u64).div_ceil(CLASS_GRANULE) == 361
);

/// Whether the experts of the passes of [`joined::RING_FROM`] rows and more go through a ring of activations ([`int8_ring`]): the
/// card that turns down matrices by columns has the experts' so too, and the file has every expert in MXFP4.
pub(super) fn rings(scope: NanoScope<'_>, prompt: PromptShape) -> Result<bool, EngineError> {
    if prompt.rounds || !scope.copies.turned || prompt.most() < joined::RING_FROM {
        return Ok(false);
    }
    let mut experts = scope.tensors.iter().filter(|t| t.name.contains("_exps."));
    experts.try_fold(true, |all, t| {
        let code = t.nano_row_geometry().map_err(super::error)?.ggml_type;
        Ok(all && Int8Weights::of(code) == Some(Int8Weights::Mxfp4))
    })
}

/// The latent rows of a block, in token order.
pub(super) enum Latents<'a> {
    /// Read by the host, which packs those that a rank reads.
    Host(Vec<f32>),
    /// Still on the coordinator, with what codes them there, for a layer whose banks read codes.
    Card(DeviceView<'a>, &'a RowCoding),
}

/// `offset` and `bytes` name what a launch indexes: a rank's whole share of
/// the bank, or its slots when `source` names the host copy behind them.
struct Bank {
    target: Target,
    code: u32,
    columns: u32,
    rows: u32,
    offset: usize,
    bytes: usize,
    source: Option<Source>,
    /// Whether the matrices are turned by columns. Then every program here reads them so, and [`Self::function`] is that of
    /// the tiles.
    turned: bool,
    function: Arc<LoadedKernel>,
    /// The program that reads a matrix once for several tokens of a prompt block or rows of a decode pass, for an encoding
    /// that has one, unless both of them read codes.
    tiles: Option<Arc<LoadedKernel>>,
    /// The prompt block's program over rows of codes, in both banks of a layer or in none.
    coded: Option<Coded>,
    /// The decode pass's over codes of sixteen bits, for a lone row as for several, in both banks or in none.
    turns: Option<Coded>,
    /// The prompt block's program over rows rounded to BF16, where the plan rounds them.
    rounded: Option<Arc<LoadedKernel>>,
    table: Option<LaneTable>,
}

/// A program over rows of codes, the weights that it reads and what it stores.
struct Coded {
    program: Arc<LoadedKernel>,
    matrix: Int8Matrix,
    out: Int8Out,
}

impl Bank {
    /// Bytes of one input row and of one output line of a prompt block.
    fn lines(&self) -> [usize; 2] {
        let [columns, rows] = [self.columns, self.rows].map(|n| n as usize);
        match &self.coded {
            Some(coded) => [
                int8_row_bytes(columns),
                coded.out.line(Int8Codes::Eight, rows),
            ],
            None => [4 * columns, 4 * rows],
        }
    }

    /// Tokens of a tile over codes, one without them.
    fn tile_tokens(&self) -> usize {
        self.coded
            .as_ref()
            .map_or(1, |coded| coded.matrix.tokens() as usize)
    }

    /// Descriptor bytes of a prompt block's jobs, each a matrix and an input row.
    fn header(&self, jobs: &[(usize, usize)]) -> usize {
        if let Some(coded) = &self.coded {
            int8_header(coded.matrix, jobs)
        } else if self.tiles.is_some() {
            tile_header(jobs)
        } else {
            HEADER * jobs.len()
        }
    }

    /// Address a prompt block's jobs over `input` bytes of rows and `output` bytes of lines. The rows start `at` bytes
    /// behind the descriptors' start, which is their end for all but the coded latent rows.
    fn address(
        &self,
        jobs: &[(usize, usize)],
        at: usize,
        [input, output]: [usize; 2],
        descriptors: &mut [u8],
    ) -> Option<LaunchConfig> {
        let (ggml, columns, rows) = (self.code, self.columns, self.rows);
        let bytes = self.bytes as u64;
        if let Some(coded) = &self.coded {
            int8_descriptors(
                (coded.matrix, [columns, rows]),
                bytes,
                jobs,
                coded.out,
                at,
                [input, output],
                descriptors,
            )
        } else if at != descriptors.len() {
            None
        } else if self.tiles.is_some() {
            self.address_exact(jobs, [input, output], descriptors)
        } else {
            let shape = (columns, rows);
            block_descriptors(
                (self.target, ggml),
                shape,
                bytes,
                jobs,
                input,
                output,
                descriptors,
            )
        }
    }

    /// [`Self::address`] of the tiles that read exact rows, which follow their descriptors.
    fn address_exact(
        &self,
        jobs: &[(usize, usize)],
        bytes: [usize; 2],
        descriptors: &mut [u8],
    ) -> Option<LaunchConfig> {
        let from = Matrices {
            ggml: self.code,
            columns: self.columns,
            rows: self.rows,
            bytes: self.bytes as u64,
        };
        let tiles = if self.turned {
            turned_descriptors
        } else {
            tile_descriptors
        };
        tiles(from, jobs, bytes, descriptors)
    }

    /// Whether the program of the tiles takes these addresses.
    fn tiled(&self, views: [u64; 3]) -> bool {
        if self.turned {
            turned_views(views)
        } else {
            tile_views(self.code, views)
        }
    }

    /// The extent that the program of a lone row's jobs takes: a tile the rows of a matrix, a grouped job its columns.
    fn extent(&self) -> u32 {
        if self.turned { self.rows } else { self.columns }
    }

    /// Queue the block program of this bank over a packet, which starts with its descriptors.
    fn launch(
        &self,
        grid: &LaunchConfig,
        indexed: &DeviceBuffer,
        [input, output]: [DeviceView<'_>; 2],
        stream: Option<&Stream>,
    ) -> Result<(), EngineError> {
        let weights = indexed.view(self.offset, self.bytes)?;
        let views = [weights.address(), input.address(), output.address()];
        let (function, extent) = match (&self.coded, &self.tiles) {
            (Some(coded), _) if int8_views(coded.out, views) => (&coded.program, self.rows),
            (None, Some(tiles)) if self.tiled(views) => (tiles, self.rows),
            (None, None) => (&self.function, self.columns),
            _ => return Err("unaligned Nano expert tile".into()),
        };
        let mut args = vec![
            Arg::View(&weights),
            Arg::View(&input),
            Arg::View(&output),
            Arg::U32(extent),
        ];
        let tabled = self
            .coded
            .as_ref()
            .is_none_or(|c| c.matrix.weights.tabled());
        let table = self.table.as_ref().filter(|_| tabled);
        let table = table.map(LaneTable::view).transpose()?;
        if let Some(table) = &table {
            args.push(Arg::View(table));
        }
        function.launch(grid, &args, stream).map_err(super::error)
    }
}

/// A page-locked bank and the bytes of one expert in it.
struct Source {
    bank: usize,
    stride: usize,
}
struct Rank {
    layers: BTreeMap<usize, [Bank; 2]>,
    work: DeviceBuffer,
}

/// Both blocking streams synchronize with the legacy stream. Inside a turn
/// an event hands each group of slots to the compute stream. The last group
/// runs on the legacy stream, joining both streams before any slot reuse.
/// Mutexes provide Sync. Only exclusive borrows access the streams.
struct Cache {
    stream: std::sync::Mutex<Stream>,
    compute: std::sync::Mutex<Stream>,
    staged: Event,
    slots: crate::nano_cache::Bound<DeviceBuffer>,
}

/// What a decode row runs where one card holds every expert: the choice of its experts and their pairs, on a road beside the
/// other operators.
struct Beside {
    side: SideRoad,
    /// Whether the branch starts before the attention, with its router, the sum of its experts and the expansion on the
    /// road too.
    early: bool,
    exact: Choice,
    /// For banks that read codes.
    coded: Option<Choice>,
}

/// The programs in front of a pass's pairs.
struct Choice {
    /// The choice that writes the descriptors of its own picks, and that over a down bank which is turned.
    own: Arc<LoadedKernel>,
    turned: Option<Arc<LoadedKernel>>,
    /// The choice whose rows share their experts, and what cuts it into tiles.
    shared: [Arc<LoadedKernel>; 2],
}

/// What a branch of a target that lets the host pick is refused with.
const UNROUTED: &str = "no Nano row is routed here";

/// Whether the picks of a decode pass are read in codes where its plan has them. Their arithmetic is most of the time on the
/// RTX 3090, and on the GB10 the reads of the weights are.
pub(super) const fn codes_picks(target: Target) -> bool {
    matches!(target, Target::Sm86 | Target::Sm89)
}
/// The codes of a decode pass's picks.
const TURNS: Int8Codes = Int8Codes::Sixteen;
const _: () = assert!(route_packet(true)[0] == (HEADER + TILE) * ROUTES + 4 * EXPERT_WIDTH);
const _: () = assert!(route_packet(true)[0] + 4 * ROUTES * INNER <= ROW_INPUT);
const _: () = assert!(SHARED_PACKET + 4 * ROUTES * INNER <= ROW_INPUT);

impl Beside {
    fn bind(
        card: &Arc<crate::driver::Card>,
        modules: &ModuleMap,
        codes: Option<Int8Codes>,
        turned: bool,
    ) -> Result<Self, EngineError> {
        let target = target_of(card)?;
        let load = |image: Result<PtxKernel, EmitError>| {
            let image = image.map_err(|e| EngineError(format!("{e:?}")))?;
            let loaded = modules.load(card, &image.descriptor, &image.image);
            loaded.map_err(super::error)
        };
        let choice = |codes: Option<Int8Codes>| -> Result<Choice, EngineError> {
            let turned = (turned && codes.is_none())
                .then(|| load(nano_route(target, Jobs::OwnTurned, codes)))
                .transpose()?;
            Ok(Choice {
                own: load(nano_route(target, Jobs::Own, codes))?,
                turned,
                shared: [
                    load(nano_route(target, Jobs::Shared, codes))?,
                    load(nano_expert_tiles(target, codes))?,
                ],
            })
        };
        Ok(Self {
            side: SideRoad::new(card)?,
            early: forks_early(target_of(card)?),
            exact: choice(None)?,
            coded: codes.map(|codes| choice(Some(codes))).transpose()?,
        })
    }
}

impl Cache {
    /// Take the slots of a cached target for good. A whole target has none.
    fn bind(arenas: &NanoArenas) -> Result<Option<Self>, EngineError> {
        let Some(store) = &arenas.experts else {
            return Ok(None);
        };
        let layers = arenas
            .layers()
            .filter(|&layer| branches(layer).is_some_and(|(_, branch)| branch == 2));
        let slots = store
            .slots
            .bind(layers)
            .ok_or("Nano expert slots are already bound")?;
        let stream = slots
            .memory()
            .card()
            .create_stream(crate::driver::StreamKind::blocking())?;
        Ok(Some(Self {
            stream: std::sync::Mutex::new(stream),
            compute: std::sync::Mutex::new(
                slots
                    .memory()
                    .card()
                    .create_stream(crate::driver::StreamKind::blocking())?,
            ),
            staged: slots.memory().card().create_event()?,
            slots,
        }))
    }

    /// Cut one block's jobs into turns that the slots hold, whose jobs name slots in place of experts.
    fn turns(&mut self, layer: usize, jobs: &[ExpertJob]) -> Option<Vec<Vec<ExpertJob>>> {
        let turns = self
            .slots
            .plan_block(layer, jobs.iter().map(|job| job.local_expert))?;
        let seat = |(job, slot): (usize, usize)| ExpertJob {
            local_expert: slot,
            ..jobs[job]
        };
        let turns = turns.into_iter();
        Some(
            turns
                .map(|turn| turn.into_iter().map(seat).collect())
                .collect(),
        )
    }

    /// Queue both banks of every expert that one turn of the pending pass
    /// misses. The copies wait for the launches of the turn before, which may
    /// still read the slots that they overwrite.
    fn fill(
        &mut self,
        hosts: &[crate::driver::PinnedBuffer],
        pair: [&Bank; 2],
        turn: usize,
    ) -> Result<(), EngineError> {
        let stream: &crate::driver::Stream = self
            .stream
            .get_mut()
            .map_err(|_| "poisoned Nano fill stream")?;
        let fills = self
            .slots
            .fills(turn)
            .ok_or("no pending Nano expert pass")?;
        for fill in fills {
            for bank in pair {
                let source = bank
                    .source
                    .as_ref()
                    .ok_or("no host copy of a Nano expert bank")?;
                self.slots
                    .memory()
                    .view(bank.offset + fill.slot * source.stride, source.stride)?
                    .write_async(&hosts[source.bank], fill.expert * source.stride, stream)?;
            }
        }
        Ok(())
    }
}

/// What a rank's work still has free for one block: the bytes of packets and activations, then the result lines.
struct Room {
    input: Range<usize>,
    lines: Range<usize>,
}

/// Take the next bytes of a range, or nothing if it has too few.
fn take(from: &mut Range<usize>, bytes: usize) -> Option<Range<usize>> {
    let end = from
        .start
        .checked_add(bytes)
        .filter(|&end| end <= from.end)?;
    Some(std::mem::replace(&mut from.start, end)..end)
}

/// The latent rows that the passes of one rank read.
#[derive(Clone)]
enum Rows<'a> {
    /// Rows of the host, of which a pass packs its own.
    Packed(&'a [f32]),
    /// The place of the whole block's rows of codes in the rank's work.
    Placed(Range<usize>),
}

/// One up and down launch over some jobs of a block. The up descriptors, the latent rows that the host packed, the
/// down descriptors and the activations follow each other from `start` on. No other pass of the block touches them or
/// the output lines. Coded latent rows lie behind every pass of the block, which all read them.
struct JobPacket {
    start: usize,
    /// Where the bytes that the up launch reads end.
    reach: usize,
    /// Everything before the activations.
    packet: Vec<u8>,
    /// Packet bytes before the down descriptors.
    split: usize,
    activation: usize,
    lines: Range<usize>,
    up: LaunchConfig,
    down: LaunchConfig,
}

impl JobPacket {
    /// Sort the jobs into the order of the lines they write, and address them in the next free part of the work.
    fn pack(
        [up, down]: &[Bank; 2],
        list: &mut [ExpertJob],
        latent: Rows<'_>,
        room: &mut Room,
    ) -> Result<Self, EngineError> {
        // Recency has already followed the gate order. The picks of an expert name one place in the bank,
        // its slot or the expert itself, so they come together in token order.
        if [up, down]
            .iter()
            .any(|b| b.tiles.is_some() || b.coded.is_some())
        {
            side_by_side(list, |job| job.local_expert);
        }
        let tokens: Vec<_> = match &latent {
            Rows::Packed(_) => {
                let mut tokens: Vec<_> = list.iter().map(|job| job.destination / ROUTES).collect();
                tokens.sort_unstable();
                tokens.dedup();
                tokens
            }
            Rows::Placed(rows) => (0..rows.len() / CODED_ROW).collect(),
        };
        // An up job reads the latent row of its token, a down job the line that its own position wrote.
        let latents: Vec<_> = list
            .iter()
            .map(|job| {
                let token = job.destination / ROUTES;
                (job.local_expert, tokens.partition_point(|&t| t < token))
            })
            .collect();
        let lines: Vec<_> = list
            .iter()
            .enumerate()
            .map(|(line, job)| (job.local_expert, line))
            .collect();
        let [read, activated] = up.lines();
        let payload = read * tokens.len();
        let header = up.header(&latents);
        let split = match latent {
            Rows::Packed(_) => header + payload,
            Rows::Placed(_) => header,
        };
        let mut packet = vec![0; split + down.header(&lines)];
        let activation = activated * list.len();
        let out = 4 * list.len() * EXPERT_WIDTH;
        let (own, lines_at) = take(&mut room.input, packet.len() + activation)
            .zip(take(&mut room.lines, out))
            .ok_or("expert packet overflow")?;
        let (at, reach) = match &latent {
            Rows::Packed(_) => (header, own.start + split),
            Rows::Placed(rows) => (rows.start - own.start, rows.end),
        };
        let u = up
            .address(&latents, at, [payload, activation], &mut packet[..header])
            .ok_or("invalid block up")?;
        if let Rows::Packed(latent) = latent {
            let rows = latent.as_chunks::<EXPERT_WIDTH>().0;
            let values = tokens.iter().flat_map(|&token| &rows[token]);
            let words = packet[header..split].as_chunks_mut::<4>().0;
            for (word, value) in words.iter_mut().zip(values) {
                *word = value.to_le_bytes();
            }
        }
        let below = packet.len() - split;
        let d = down
            .address(&lines, below, [activation, out], &mut packet[split..])
            .ok_or("invalid block down")?;
        Ok(Self {
            start: own.start,
            reach,
            packet,
            split,
            activation,
            lines: lines_at,
            up: u,
            down: d,
        })
    }

    /// Queue both launches in order on one stream. `indexed` holds the banks or their slots.
    fn launch(
        &self,
        [up, down]: &[Bank; 2],
        indexed: &DeviceBuffer,
        work: &DeviceBuffer,
        stream: Option<&Stream>,
    ) -> Result<(), EngineError> {
        // The activations follow the packet, so the down descriptors stand right before them.
        let split = self.start + self.split;
        let filled = self.start + self.packet.len();
        let activations = work.view(filled, self.activation)?;
        let packet = work.view(self.start, self.reach - self.start)?;
        up.launch(&self.up, indexed, [packet, activations], stream)?;
        let packet = work.view(split, filled + self.activation - split)?;
        let lines = work.view(self.lines.start, self.lines.len())?;
        down.launch(&self.down, indexed, [packet, lines], stream)
    }
}

/// One synchronous row. Outputs retain gate order and have not yet been
/// weighted. Module residency is outside the supplied per-card allowances.
/// The cache comes first: its stream waits for queued fills when it drops,
/// and only then may the arenas release the banks that those fills read.
pub struct NanoExperts {
    cache: Option<Cache>,
    /// A decode row's own stream, where one card holds every expert.
    beside: Option<Beside>,
    arenas: Arc<NanoArenas>,
    ranks: Vec<Rank>,
    /// Most rows of one block, which every rank's work was allocated for, and the bytes of the inputs of each.
    rows: usize,
    input: usize,
    /// Bytes of a latent row that waits for a pass of several slices.
    latent: usize,
    /// The program of both products of a wide pass and the first fault word of the passes, where [`rings`] says so.
    ring: Option<Arc<LoadedKernel>>,
    fault: Option<DeviceBuffer>,
    failed: bool,
}

/// Whether the host may have picked these weights. The reduction checks none.
fn gates(weights: &[[f32; ROUTES]]) -> bool {
    let mut weights = weights.iter().flatten();
    weights.all(|w| w.is_finite() && *w >= 0.)
}

/// The jobs of a pass over rounded rows, side by side by expert, and the heads of its reduction. No expert reads a row that is
/// `raised`: its weights are zeros, and its places name the line behind those of the jobs.
fn rounded_jobs(
    routes: &[[usize; ROUTES]],
    weights: &[[f32; ROUTES]],
    raised: &[bool],
) -> Result<(Vec<Vec<ExpertJob>>, Vec<u8>), EngineError> {
    if [weights.len(), raised.len()] != [routes.len(); 2] {
        return Err("invalid rounded Nano expert pass".into());
    }
    let mut jobs = expert_dispatch(routes, 1).map_err(super::error)?;
    let list = jobs.first_mut().ok_or("no rank of Nano experts")?;
    list.retain(|job| !raised[job.destination / ROUTES]);
    side_by_side(list, |job| job.local_expert);
    let spare = (NANO_LOCAL_ROW + list.len() as u32).to_le_bytes();
    let mut heads = vec![0; routes.len() * NANO_PACKET_HEAD];
    let own = weights.iter().zip(raised);
    let own = own.map(|(own, &lost)| if lost { [0.; ROUTES] } else { *own });
    let own: Vec<_> = own.collect();
    let rows = heads.as_chunks_mut::<NANO_PACKET_HEAD>().0.iter_mut();
    for (head, _) in rows.zip(raised).filter(|(_, lost)| **lost) {
        head.as_chunks_mut::<4>().0[ROUTES..].fill(spare);
    }
    NanoExperts::scatter(&jobs, &own, &mut heads, |_, _| Ok(()))?;
    Ok((jobs, heads))
}

fn price(left: &mut u64, bytes: usize) -> Result<(), EngineError> {
    *left = bytes
        .try_into()
        .ok()
        .and_then(|n: u64| n.checked_next_multiple_of(CLASS_GRANULE))
        .and_then(|cost| left.checked_sub(cost))
        .ok_or("Nano expert budget exhausted")?;
    Ok(())
}

impl NanoExperts {
    /// The experts of weights that hold none, which run nothing.
    pub(super) const fn elsewhere(arenas: Arc<NanoArenas>) -> Self {
        Self {
            cache: None,
            beside: None,
            arenas,
            ranks: Vec::new(),
            rows: 0,
            input: ROW_INPUT,
            latent: CODED_ROW,
            ring: None,
            fault: None,
            failed: false,
        }
    }

    pub(super) fn bind(
        arenas: Arc<NanoArenas>,
        tensors: &[ManifestTensorDescriptor],
        allowances: &[u64],
        tables: &[LaneTables],
    ) -> Result<(Self, Vec<u64>), EngineError> {
        if [allowances.len(), tables.len()] != [arenas.buffers.len(); 2] {
            return Err("unbound Nano experts".into());
        }
        // First, so that a second binding is refused before it has any effect.
        let cache = Cache::bind(&arenas)?;
        let mut left = allowances.to_vec();
        let mut ranks = Vec::new();
        let modules = ModuleMap::new();
        let cuts = floor_partition(512, left.len()).map_err(super::error)?;
        let prompt = arenas.prompt();
        let most = prompt.rows;
        let ringed = rings(arenas.scope(tensors), prompt)?;
        let work = work(prompt, ringed);
        for (rank, cut) in cuts.iter().enumerate() {
            let card = arenas.buffers[rank].card();
            let target = target_of(card)?;
            price(&mut left[rank], work)?;
            // Only the card that holds every expert chooses the picks of a decode row itself, and that choice writes the codes.
            let chooses = cache.is_none() && arenas.buffers.len() == 1;
            let turns = arenas.turns().filter(|_| chooses && codes_picks(target));
            let mut layers = BTreeMap::new();
            for layer in arenas.layers() {
                if branches(layer).ok_or("missing Nano layer")?.1 != 2 {
                    continue;
                }
                let tensor = |direction: &str| {
                    let name = format!("blk.{layer}.ffn_{direction}_exps.weight");
                    let mut tensors = tensors.iter();
                    tensors
                        .find(|t| t.name == name)
                        .ok_or("missing Nano expert tensor")
                };
                // The activations between the banks have one format, so both read codes or neither does.
                let mut known = true;
                for t in [tensor("up")?, tensor("down")?] {
                    let code = t.nano_row_geometry().map_err(super::error)?.ggml_type;
                    known &= Int8Weights::of(code).is_some();
                }
                let codes = prompt.codes.filter(|_| known);
                let turns = turns.filter(|_| known);
                let bank = |up: bool| -> Result<Bank, EngineError> {
                    let (direction, rows, cols) = if up {
                        ("up", INNER, EXPERT_WIDTH)
                    } else {
                        ("down", EXPERT_WIDTH, INNER)
                    };
                    let t = tensor(direction)?;
                    let shape = arenas
                        .layout
                        .geometry(t.span, t.offset)
                        .map_err(super::error)?;
                    if shape.columns != cols as u64 || shape.rows != (512 * rows) as u64 {
                        return Err("wrong Nano expert shape".into());
                    }
                    let (owner, start, length) = arenas.locate_rows(
                        (t.span, t.offset),
                        (cut.start * rows) as u64,
                        (cut.len() * rows) as u64,
                    )?;
                    if owner != rank {
                        return Err("wrong expert owner".into());
                    }
                    let (start, length, source) = match &arenas.experts {
                        None => (start, length, None),
                        Some(store) => {
                            let slots = store.placement.slots as u64;
                            let index = store
                                .placement
                                .bank(start, length)
                                .ok_or("unplaced Nano expert bank")?;
                            let bank = &store.placement.banks[index];
                            let source = Source {
                                bank: index,
                                stride: usize::try_from(bank.stride).map_err(super::error)?,
                            };
                            (bank.base, bank.stride * slots, Some(source))
                        }
                    };
                    let code = shape.ggml_type;
                    let turned = arenas.turned && nano_turns(&t.name, code);
                    let image = if up {
                        nano_up(target, code, true)
                    } else if turned {
                        column_tiles(target, cols as u32)
                    } else {
                        experts(target, code)
                    }
                    .map_err(|e| EngineError(format!("{e:?}")))?;
                    let function = modules
                        .load(card, &image.descriptor, &image.image)
                        .map_err(super::error)?;
                    let out = if up {
                        Int8Out::Activated
                    } else {
                        Int8Out::Plain
                    };
                    let program = |codes: Int8Codes| -> Result<Coded, EngineError> {
                        let weights = if turned {
                            Some(Int8Weights::Mxfp4Columns)
                        } else {
                            Int8Weights::of(code)
                        };
                        let weights = weights.ok_or("no Nano expert codes")?;
                        let matrix = Int8Matrix {
                            weights,
                            form: Int8Form::Routed {
                                tiles: weights.picked(target),
                            },
                            codes,
                        };
                        let image = int8_product(target, matrix, cols as u32, out)
                            .map_err(|e| EngineError(format!("{e:?}")))?;
                        let loaded = modules.load(card, &image.descriptor, &image.image);
                        Ok(Coded {
                            program: loaded.map_err(super::error)?,
                            matrix,
                            out,
                        })
                    };
                    let coded = codes.map(program).transpose()?;
                    let turns = turns.map(program).transpose()?;
                    let exact = coded.is_none() || turns.is_none();
                    let tiles = (shares_tiles(code) && exact)
                        .then(|| {
                            if turned {
                                return Ok(Arc::clone(&function));
                            }
                            let image = expert_tiles(target, code, cols as u32, up)
                                .map_err(|e| EngineError(format!("{e:?}")))?;
                            let loaded = modules.load(card, &image.descriptor, &image.image);
                            loaded.map_err(super::error)
                        })
                        .transpose()?;
                    let rounded = (prompt.rounds)
                        .then(|| {
                            let (expert, lay) = match (up, turned) {
                                (true, _) => (ExpertMatrix::Up, Lay::Rows),
                                (false, false) => (ExpertMatrix::Down, Lay::Rows),
                                (false, true) => (ExpertMatrix::Down, Lay::Columns),
                            };
                            let image = nano_bf16_experts(target, expert, lay)
                                .map_err(|e| EngineError(format!("{e:?}")))?;
                            let loaded = modules.load(card, &image.descriptor, &image.image);
                            loaded.map_err(super::error)
                        })
                        .transpose()?;
                    Ok(Bank {
                        target,
                        code,
                        columns: cols as u32,
                        rows: rows as u32,
                        offset: usize::try_from(start).map_err(super::error)?,
                        bytes: usize::try_from(length).map_err(super::error)?,
                        source,
                        turned,
                        function,
                        tiles,
                        coded,
                        turns,
                        rounded,
                        table: tables[rank].of(code)?,
                    })
                };
                layers.insert(layer, [bank(true)?, bank(false)?]);
            }
            ranks.push(Rank {
                layers,
                work: card.alloc(work)?,
            });
        }
        let beside = match (&cache, ranks.as_slice()) {
            (None, [rank]) => {
                let card = rank.work.card();
                let codes = arenas
                    .turns()
                    .filter(|_| target_of(card).is_ok_and(codes_picks));
                let mut banks = rank.layers.values().flatten();
                let turned = banks.any(|bank| bank.turned);
                Some(Beside::bind(card, &modules, codes, turned)?)
            }
            _ => None,
        };
        let ring = match ranks.as_slice() {
            [rank] if ringed && cache.is_none() => {
                let card = rank.work.card();
                let image =
                    int8_ring(target_of(card)?).map_err(|e| EngineError(format!("{e:?}")))?;
                let loaded = modules.load(card, &image.descriptor, &image.image);
                Some(loaded.map_err(super::error)?)
            }
            _ if ringed => return Err("a Nano ring over no whole card".into()),
            _ => None,
        };
        Ok((
            Self {
                cache,
                beside,
                arenas,
                ranks,
                rows: most,
                input: inputs(prompt),
                latent: if prompt.rounds {
                    ROUNDED_LATENT
                } else {
                    CODED_ROW
                },
                ring,
                fault: None,
                failed: false,
            },
            left,
        ))
    }

    /// The word that a wait of the ring raises, the first of every pass.
    pub(super) fn raise_into(&mut self, fault: DeviceBuffer) {
        self.fault = Some(fault);
    }

    pub fn run(
        &mut self,
        layer: usize,
        route: &[usize; ROUTES],
        latent: &[f32; EXPERT_WIDTH],
    ) -> Result<[[f32; EXPERT_WIDTH]; ROUTES], EngineError> {
        if !latent.iter().all(|v| v.is_finite()) {
            return Err("invalid Nano expert pass".into());
        }
        let jobs = self.submit(layer, route, latent)?;
        let result = (|| -> Result<_, EngineError> {
            let mut rows = [[0f32; EXPERT_WIDTH]; ROUTES];
            for (rank, list) in jobs.iter().enumerate() {
                let mut bytes = vec![0; list.len() * 4 * EXPERT_WIDTH];
                self.read_into(rank, &mut bytes)?;
                let words = bytes.as_chunks::<4>().0;
                if !words.iter().all(|w| f32::from_le_bytes(*w).is_finite()) {
                    return Err("nonfinite Nano expert result".into());
                }
                for (job, row) in list.iter().zip(bytes.as_chunks::<{ 4 * EXPERT_WIDTH }>().0) {
                    for (dst, word) in rows[job.destination].iter_mut().zip(row.as_chunks::<4>().0)
                    {
                        *dst = f32::from_le_bytes(*word);
                    }
                }
            }
            Ok(rows)
        })();
        self.settle(result)
    }

    /// Enqueue every expert pair of one row and lay out the packet of its
    /// reduction.
    pub(super) fn gather(
        &mut self,
        layer: usize,
        route: &[usize; ROUTES],
        latent: &[f32; EXPERT_WIDTH],
        weights: &[f32; ROUTES],
    ) -> Result<Vec<u8>, EngineError> {
        let weights = std::slice::from_ref(weights);
        if !gates(weights) {
            return Err("invalid Nano gate weights".into());
        }
        let jobs = self.submit(layer, route, latent)?;
        let result = self.packet(&jobs, weights);
        self.settle(result)
    }

    /// Whether one card holds every expert and chooses those of a decode row itself.
    pub(super) fn chooses(&self) -> bool {
        self.beside.is_some()
    }

    /// Whether the expert branch of a decode pass starts before the attention.
    pub(super) fn early(&self) -> bool {
        self.beside.as_ref().is_some_and(|beside| beside.early)
    }

    /// The road beside a decode pass's other operators, where its experts run.
    pub(super) fn side(&self) -> Result<&SideRoad, EngineError> {
        let beside = self.beside.as_ref().ok_or(UNROUTED)?;
        Ok(&beside.side)
    }

    /// Queue the choice of the experts of a pass of `rows` decode rows and the ten pairs of each on [`Self::side`],
    /// between its fork and its end. Bind the router's planes, the correction of every expert and the heads of the reduction's
    /// packet. A row with a value that is no number gets gate weights that are none.
    ///
    /// Several rows read an expert that they share once, where both banks have a program for that. A row's bits are those
    /// of its own pair.
    pub(super) fn choose(
        &mut self,
        (layer, rows): (usize, usize),
        [scores, correction, gates]: [&DeviceView<'_>; 3],
    ) -> Result<(), EngineError> {
        let invalid = || EngineError::from("invalid Nano expert choice");
        let results = self.results();
        let (Some(beside), [rank], [arena], false) = (
            &self.beside,
            self.ranks.as_slice(),
            self.arenas.buffers.as_slice(),
            self.failed,
        ) else {
            return Err(invalid());
        };
        if [scores, correction, gates].map(DeviceView::len)
            != [rows * ROUTE_SCORES, ROUTE_BIAS, rows * ROUTE_GATES]
            || !(1..=self.rows).contains(&rows)
        {
            return Err(invalid());
        }
        let banks = rank.layers.get(&layer).ok_or_else(invalid)?;
        let coded = match banks.each_ref().map(|bank| bank.turns.as_ref()) {
            [Some(up), Some(down)] => Some([up, down]),
            _ => None,
        };
        let shares = rows > 1 && (coded.is_some() || banks.iter().all(|bank| bank.tiles.is_some()));
        let bytes = banks.each_ref().map(|bank| bank.bytes as u64);
        let [up, down] = banks;
        let (strides, grids) = if let Some([first, second]) = coded {
            let shapes = [
                (first.matrix.weights, bytes[0]),
                (second.matrix.weights, bytes[1]),
            ];
            nano_coded_launches(TURNS, shapes, rows)
        } else if shares {
            let shapes = [(up.code, bytes[0]), (down.code, bytes[1])];
            nano_shared_launches(shapes, down.turned, rows)
        } else {
            let shapes = [
                ((up.target, up.code), bytes[0]),
                ((down.target, down.code), bytes[1]),
            ];
            nano_expert_launches(shapes, down.turned, rows)
        }
        .ok_or_else(invalid)?;
        // The second descriptors lie behind the latent rows, and their activations behind them.
        let tiled = shares || coded.is_some();
        let (end, below) = if tiled {
            (rows * SHARED_PACKET, shared_down(rows))
        } else {
            let [whole, tail] = route_packet(down.turned).map(|bytes| rows * bytes);
            (whole, whole - tail)
        };
        let packet = rank.work.view(0, end)?;
        let line = coded.map_or(4 * INNER, |_| TURNS.row_bytes(INNER));
        let activated = rows * ROUTES * line;
        let input = rank.work.view(below, end - below + activated)?;
        let places = [
            (&packet, rank.work.view(end, activated)?),
            (&input, rank.work.view(results, rows * ROW_RESULT)?),
        ];
        let views = [scores, correction, &packet, gates].map(Arg::View);
        let args = [views.as_slice(), &strides.map(Arg::U64)].concat();
        let side = beside.side.stream()?;
        let stream = side.as_deref();
        let queued = (|| -> Result<(), EngineError> {
            let grid = route_grid(rows as u32);
            let choice = match coded {
                Some(_) => beside.coded.as_ref().ok_or_else(invalid)?,
                None => &beside.exact,
            };
            let [route, tiles] = &choice.shared;
            let own = if down.turned {
                choice.turned.as_ref().ok_or_else(invalid)?
            } else {
                &choice.own
            };
            let route = if shares { route } else { own };
            let route = route.launch(&grid, &args, stream);
            route.map_err(super::error)?;
            if shares {
                // A tile's offsets are 32 bits wide, so the bytes of one expert are too.
                let mut args = [&packet, gates].map(Arg::View).to_vec();
                args.extend(strides.map(|bytes| Arg::U32(bytes as u32)));
                args.push(Arg::U32(rows as u32));
                let cut = tiles.launch(&shared_grid(), &args, stream);
                cut.map_err(super::error)?;
            }
            for ((bank, grid), (input, output)) in banks.iter().zip(&grids).zip(&places) {
                let weights = arena.view(bank.offset, bank.bytes)?;
                let views = [weights.address(), input.address(), output.address()];
                let (function, extent, aligned) = match (&bank.turns, &bank.tiles) {
                    (Some(codes), _) if coded.is_some() => {
                        (&codes.program, bank.rows, int8_views(codes.out, views))
                    }
                    (_, Some(tiles)) if shares => (tiles, bank.rows, bank.tiled(views)),
                    _ => {
                        let aligned = !bank.turned || bank.tiled(views);
                        (&bank.function, bank.extent(), aligned)
                    }
                };
                if !aligned {
                    return Err("unaligned Nano expert tile".into());
                }
                let mut args = [&weights, input, output].map(Arg::View).to_vec();
                args.push(Arg::U32(extent));
                let tabled = bank.turns.as_ref().filter(|_| coded.is_some());
                let tabled = tabled.is_none_or(|codes| codes.matrix.weights.tabled());
                let table = bank.table.as_ref().filter(|_| tabled);
                let table = table.map(LaneTable::view).transpose()?;
                args.extend(table.as_ref().map(Arg::View));
                function.launch(grid, &args, stream).map_err(super::error)?;
            }
            Ok(())
        })();
        drop(side);
        self.failed = true;
        self.settle(queued)
    }

    /// Whether the banks of a layer read coded latent rows in a prompt block.
    pub(super) fn coded(&self, layer: usize) -> bool {
        let banks = self.ranks.first().and_then(|rank| rank.layers.get(&layer));
        banks.is_some_and(|banks| banks.iter().all(|bank| bank.coded.is_some()))
    }

    /// Whether they read rounded ones.
    fn rounds(&self, layer: usize) -> bool {
        let banks = self.ranks.first().and_then(|rank| rank.layers.get(&layer));
        banks.is_some_and(|banks| banks.iter().all(|bank| bank.rounded.is_some()))
    }

    /// `gather` for the rows of a prompt block.
    pub(super) fn gather_block(
        &mut self,
        target: &DeviceView,
        layer: usize,
        routes: &[[usize; ROUTES]],
        latent: &Latents<'_>,
        weights: &[[f32; ROUTES]],
    ) -> Result<Vec<u8>, EngineError> {
        if weights.len() != routes.len() || !gates(weights) {
            return Err("invalid Nano gate weights".into());
        }
        let jobs = self.submit_block(layer, routes, latent)?;
        // Peer copies fill the tail before reduce writes the header. Like local
        // results, nonfinite peer values propagate to the next checked read.
        let mut header = vec![0; weights.len() * NANO_PACKET_HEAD];
        let prefix = header.len();
        let result = Self::scatter(&jobs, weights, &mut header, |rank, range| {
            let from = self.ranks[rank].work.alias(self.results(), range.len())?;
            target.write_peer(prefix + range.start, &from)?;
            Ok(())
        })
        .map(|()| header);
        self.settle(result)
    }

    /// [`Self::gather_block`] for latent rows `[rows, 768]` that are rounded on the card, where one card has every expert. Every pick
    /// is a product over its own row, so a line has the same bits in any tile. No expert reads a row whose word is `raised`: its
    /// weights are zeros, and its places name a line of zeros behind those of the others.
    pub(super) fn gather_rounded(
        &mut self,
        layer: usize,
        routes: &[[usize; ROUTES]],
        latents: &DeviceView<'_>,
        weights: &[[f32; ROUTES]],
        raised: &[bool],
    ) -> Result<Vec<u8>, EngineError> {
        let invalid = || EngineError::from("invalid rounded Nano expert pass");
        let rows = routes.len();
        let fits = (1..=self.rows).contains(&rows)
            && [weights.len(), raised.len()] == [rows; 2]
            && latents.len() == rows * 2 * EXPERT_WIDTH;
        if !fits || !gates(weights) || self.failed {
            return Err(invalid());
        }
        let (jobs, heads) = rounded_jobs(routes, weights, raised)?;
        let results = self.results();
        self.failed = true;
        let queued = self.queue_rounded(layer, (&jobs[0], rows), latents, [0, results, results]);
        self.settle(queued.map(|()| heads))
    }

    /// Queue both products of the jobs of a pass of `rows` rows over rounded latent rows, on the one card that has every expert. The
    /// descriptors start at the first of the places in its work and the activations follow them up to the second, of as many jobs
    /// at a time as have the room. The lines start at the third, and behind them one of zeros where a row has no job.
    fn queue_rounded(
        &self,
        layer: usize,
        (list, rows): (&[ExpertJob], usize),
        latents: &DeviceView<'_>,
        [from, to, lines]: [usize; 3],
    ) -> Result<(), EngineError> {
        let invalid = || EngineError::from("invalid rounded Nano expert pass");
        let ([rank], [arena], None) = (
            self.ranks.as_slice(),
            self.arenas.buffers.as_slice(),
            &self.cache,
        ) else {
            return Err(invalid());
        };
        let banks = rank.layers.get(&layer).ok_or_else(invalid)?;
        let [Some(first), Some(second)] = banks.each_ref().map(|bank| bank.rounded.as_deref())
        else {
            return Err(invalid());
        };
        let work = |at: usize, bytes: usize| rank.work.view(at, bytes);
        let [activated, line] = [ExpertMatrix::Up, ExpertMatrix::Down].map(ExpertMatrix::line);
        if list.len() < rows * ROUTES {
            work(lines + list.len() * line, line)?.fill(0)?;
        }
        // An up job reads the latent row of its token, a down job the activation that its own place in the turn wrote. A turn ends
        // where a tile does, so the turns have the tiles of one.
        let of = |job: &ExpertJob| (job.local_expert, job.destination / ROUTES);
        let picks: Vec<_> = list.iter().map(of).collect();
        let filled = from + 2 * tile_count(&picks) * TILE_BYTES;
        let most = to.saturating_sub(filled) / activated;
        let mut packet = Vec::with_capacity(filled - from);
        let mut turns = Vec::new();
        for own in joined::goes(list, TOKENS, most).ok_or_else(invalid)? {
            let picks = &picks[own.clone()];
            let (start, tiles) = (packet.len(), tile_count(picks) * TILE_BYTES);
            packet.resize(start + 2 * tiles, 0);
            let (above, below) = packet[start..].split_at_mut(tiles);
            let sizes = [banks[0].bytes, latents.len(), activated * own.len()];
            let up = ExpertMatrix::Up.address(picks, sizes, above);
            let places = picks.iter().enumerate();
            let places: Vec<_> = places.map(|(place, pick)| (pick.0, place)).collect();
            let sizes = [banks[1].bytes, activated * own.len(), line * own.len()];
            let down = ExpertMatrix::Down.address(&places, sizes, below);
            turns.push((own, [start, tiles], up.zip(down).ok_or_else(invalid)?));
        }
        if from + packet.len() != filled {
            return Err(invalid());
        }
        if turns.is_empty() {
            return Ok(());
        }
        work(from, packet.len())?.write(&packet)?;
        let launch = |(program, grid): (&LoadedKernel, &LaunchConfig),
                      bank: &Bank,
                      views: [&DeviceView<'_>; 3]|
         -> Result<(), EngineError> {
            let weights = arena.view(bank.offset, bank.bytes)?;
            let views = [&weights, views[0], views[1], views[2]];
            if !views.iter().all(|v| v.address().is_multiple_of(16)) {
                return Err(invalid());
            }
            program
                .launch(grid, &views.map(Arg::View), None)
                .map_err(super::error)
        };
        for (own, [start, tiles], (up, down)) in &turns {
            let above = work(from + start, *tiles)?;
            let below = work(from + start + tiles, *tiles)?;
            let activations = work(filled, activated * own.len())?;
            let out = work(lines + line * own.start, line * own.len())?;
            launch((first, up), &banks[0], [&above, latents, &activations])?;
            launch((second, down), &banks[1], [&below, &activations, &out])?;
        }
        Ok(())
    }

    /// The packet that nano_latent reduces for the queued jobs of a pass: the
    /// gate weights of each row and the place of every gate slot's expert row,
    /// then the peers' expert rows, which this waits for. The coordinator's own
    /// stay in its work buffer, where the reduction on the same stream reads
    /// them. A nonfinite value, there or of a peer, stays nonfinite through the reduction: it ends its own row.
    fn packet(
        &self,
        jobs: &[Vec<ExpertJob>],
        weights: &[[f32; ROUTES]],
    ) -> Result<Vec<u8>, EngineError> {
        Self::assemble(jobs, weights, |rank, rows| self.read_into(rank, rows))
    }

    fn assemble(
        jobs: &[Vec<ExpertJob>],
        weights: &[[f32; ROUTES]],
        mut read: impl FnMut(usize, &mut [u8]) -> Result<(), EngineError>,
    ) -> Result<Vec<u8>, EngineError> {
        // A peer writes straight into the tail of the reduction packet.
        // Leave the coordinator's results in device memory. The prefix
        // addresses peer rows in rank order, relative to the tail.
        let peers = jobs.iter().skip(1).map(Vec::len).sum::<usize>();
        let prefix = weights.len() * NANO_PACKET_HEAD;
        let mut packet = vec![0; prefix + peers * 4 * EXPERT_WIDTH];
        let (header, rows) = packet.split_at_mut(prefix);
        Self::scatter(jobs, weights, header, |rank, range| {
            read(rank, &mut rows[range])
        })?;
        Ok(packet)
    }

    /// The tail begins immediately after every row's header. Each nonempty
    /// peer owns a contiguous byte range relative to the start of the tail.
    fn scatter(
        jobs: &[Vec<ExpertJob>],
        weights: &[[f32; ROUTES]],
        header: &mut [u8],
        mut transfer: impl FnMut(usize, std::ops::Range<usize>) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let headers = header.as_chunks_mut::<NANO_PACKET_HEAD>().0;
        for (head, gates) in headers.iter_mut().zip(weights) {
            for (dest, gate) in head.as_chunks_mut::<4>().0.iter_mut().zip(gates) {
                *dest = gate.to_le_bytes();
            }
        }
        let mut next = 0;
        for (rank, list) in jobs.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let first = if rank == 0 { NANO_LOCAL_ROW } else { next };
            for (place, job) in (first..).zip(list) {
                let head = headers
                    .get_mut(job.destination / ROUTES)
                    .ok_or("misplaced Nano expert row")?;
                head.as_chunks_mut::<4>().0[ROUTES + job.destination % ROUTES] =
                    place.to_le_bytes();
            }
            if rank != 0 {
                let start = next as usize * 4 * EXPERT_WIDTH;
                next += list.len() as u32;
                transfer(rank, start..next as usize * 4 * EXPERT_WIDTH)?;
            }
        }
        Ok(())
    }

    /// Where a rank's results start in its work, behind the widest inputs.
    fn results(&self) -> usize {
        self.rows * self.input
    }

    /// The coordinator's expert rows of the last queued pass of `tokens` rows, in
    /// its job order.
    pub(super) fn local(&self, tokens: usize) -> Result<DeviceView<'_>, EngineError> {
        let results = self.results();
        Ok(self.ranks[0].work.view(results, tokens * ROW_RESULT)?)
    }

    /// Enqueue every expert pair. The coordinator's pair comes last. Its
    /// packet copy may wait for the work already queued there, and the peers
    /// start meanwhile. The lane stays failed until settle.
    fn submit(
        &mut self,
        layer: usize,
        route: &[usize; ROUTES],
        latent: &[f32; EXPERT_WIDTH],
    ) -> Result<Vec<Vec<ExpertJob>>, EngineError> {
        if self.failed {
            return Err("invalid Nano expert pass".into());
        }
        let jobs =
            expert_dispatch(std::slice::from_ref(route), self.ranks.len()).map_err(super::error)?;
        let mut packets = Vec::new();
        for (rank, list) in jobs.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let [up, down] = self.ranks[rank]
                .layers
                .get(&layer)
                .ok_or("no Nano expert bank for layer")?;
            let n = list.len();
            let ids = list.iter().map(|j| j.local_expert).collect::<Vec<_>>();
            // The kernels index slots exactly as they index a whole bank.
            let ids = match &mut self.cache {
                Some(cache) => cache
                    .slots
                    .plan(layer, &ids)
                    .ok_or("no slot for a selected Nano expert")?,
                None => ids,
            };
            let split = HEADER * n + 4 * EXPERT_WIDTH;
            let header = n * if down.turned { TILE } else { HEADER };
            let mut bytes = vec![0; split + header];
            let activation = 4 * n * INNER;
            let out = 4 * n * EXPERT_WIDTH;
            let u = pack_experts(
                (up.target, up.code),
                EXPERT_WIDTH as u32,
                up.bytes as u64,
                &ids,
                latent,
                activation,
                &mut bytes[..split],
            )
            .ok_or("invalid Nano expert up packet")?;
            let below = &mut bytes[split..];
            let d = if down.turned {
                let lines: Vec<_> = ids.iter().copied().zip(0..).collect();
                down.address_exact(&lines, [activation, out], below)
            } else {
                let from = (down.target, down.code);
                down_descriptors(from, down.bytes as u64, &ids, activation, out, below)
            }
            .ok_or("invalid Nano expert down packet")?;
            packets.push((rank, bytes, split, header, activation, out, u, d));
        }
        let results = self.results();
        self.failed = true;
        let result = (|| -> Result<(), EngineError> {
            for (rank, bytes, split, header, activation, out, u, d) in packets.iter().rev() {
                let local = &self.ranks[*rank];
                let [up, down] = &local.layers[&layer];
                if let (Some(cache), Some(store)) = (&mut self.cache, &self.arenas.experts) {
                    cache.fill(&store.banks, [up, down], 0)?;
                }
                let indexed = match &self.cache {
                    Some(cache) => cache.slots.memory(),
                    None => &self.arenas.buffers[*rank],
                };
                let packet = local.work.view(0, bytes.len())?;
                packet.write(bytes)?;
                let launch =
                    |bank: &Bank, grid: &LaunchConfig, x, y, n, m| -> Result<(), EngineError> {
                        let weights = indexed.view(bank.offset, bank.bytes)?;
                        let input = local.work.view(x, n)?;
                        let output = local.work.view(y, m)?;
                        let mut args = vec![
                            Arg::View(&weights),
                            Arg::View(&input),
                            Arg::View(&output),
                            Arg::U32(bank.extent()),
                        ];
                        let table = bank.table.as_ref().map(LaneTable::view).transpose()?;
                        args.extend(table.as_ref().map(Arg::View));
                        bank.function
                            .launch(grid, &args, None)
                            .map_err(super::error)
                    };
                launch(up, u, 0, bytes.len(), *split, *activation)?;
                launch(down, d, *split, results, header + activation, *out)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.drain();
        }
        result.map(|()| jobs)
    }

    /// Wait for one rank's rows.
    fn read_into(&self, rank: usize, bytes: &mut [u8]) -> Result<(), EngineError> {
        if !bytes.is_empty() {
            self.ranks[rank]
                .work
                .view(self.results(), bytes.len())?
                .read(bytes)?;
        }
        Ok(())
    }

    /// Reopen the lane after a pass, or wait for every rank after an error. A
    /// gathered pass may still run on the coordinator. The fills of each turn are
    /// queued before every later read of their slots, and its directory is
    /// planned again only for a later row or block, which starts after this one
    /// was read whole.
    fn settle<T>(&mut self, result: Result<T, EngineError>) -> Result<T, EngineError> {
        if result.is_err() {
            self.drain();
        } else {
            if let Some(cache) = &mut self.cache {
                cache.slots.commit();
            }
            self.failed = false;
        }
        result
    }

    /// `submit` for the rows of a prompt block. The answer has each rank's jobs in the order of the lines they write.
    ///
    /// A cached target may lack the slots for every expert of the block. It then runs the jobs in turns, each
    /// behind its own copies. Turns change when a line is written and where it lies, never its bits, and the
    /// reduction takes the lines in gate order.
    fn submit_block(
        &mut self,
        layer: usize,
        routes: &[[usize; ROUTES]],
        latent: &Latents<'_>,
    ) -> Result<Vec<Vec<ExpertJob>>, EngineError> {
        let values = routes.len() * EXPERT_WIDTH;
        let fits = match latent {
            Latents::Host(rows) => rows.len() == values,
            Latents::Card(rows, _) => rows.len() == 4 * values,
        };
        if self.failed
            || !fits
            || !(1..=self.rows).contains(&routes.len())
            || self.coded(layer) != matches!(latent, Latents::Card(..))
        {
            return Err("invalid Nano expert pass".into());
        }
        let results = self.results();
        let jobs = expert_dispatch(routes, self.ranks.len()).map_err(super::error)?;
        let mut queues: Vec<Vec<Vec<ExpertJob>>> = match &mut self.cache {
            // A rank without a pick has no turn.
            None => {
                let ranks = jobs.into_iter();
                ranks
                    .map(|list| Vec::from_iter((!list.is_empty()).then_some(list)))
                    .collect()
            }
            Some(cache) => {
                let [local] = jobs.as_slice() else {
                    return Err("invalid cached rank count".into());
                };
                let turns = cache.turns(layer, local);
                let turns = turns.ok_or("cannot hold the routed block")?;
                self.failed = true;
                vec![turns]
            }
        };
        let mut packets = Vec::new();
        // Rows of codes stand at the end of the inputs, in the same place on every rank.
        let placed = results - routes.len() * CODED_ROW..results;
        let (inputs, rows) = match latent {
            Latents::Host(rows) => (0..results, Rows::Packed(rows)),
            Latents::Card(..) => (0..placed.start, Rows::Placed(placed.clone())),
        };
        for (rank, turns) in queues.iter_mut().enumerate() {
            let mut room = Room {
                input: inputs.clone(),
                lines: results..results + self.rows * ROW_RESULT,
            };
            let mut passes = Vec::with_capacity(turns.len());
            for list in turns {
                let banks = self.ranks[rank]
                    .layers
                    .get(&layer)
                    .ok_or("no Nano expert bank for layer")?;
                passes.push(JobPacket::pack(banks, list, rows.clone(), &mut room)?);
            }
            packets.push(passes);
        }
        self.failed = true;
        let result = (|| -> Result<(), EngineError> {
            if let Latents::Card(plane, coding) = latent {
                let work = &self.ranks[0].work;
                let own = work.view(placed.start, placed.len())?;
                coding.queue(EXPERT_WIDTH, plane, &own, None)?;
                let own = work.alias(placed.start, placed.len())?;
                for (peer, passes) in self.ranks.iter().zip(&packets).skip(1) {
                    if !passes.is_empty() {
                        let target = peer.work.view(placed.start, placed.len())?;
                        target.write_peer(0, &own)?;
                    }
                }
            }
            for (rank, passes) in packets.iter().enumerate().rev() {
                let local = &self.ranks[rank];
                // Every packet goes up first. A later write would wait for the turns queued before it.
                for pass in passes {
                    let packet = local.work.view(pass.start, pass.packet.len())?;
                    packet.write(&pass.packet)?;
                }
                for (turn, pass) in passes.iter().enumerate() {
                    let banks = &local.layers[&layer];
                    if let (Some(cache), Some(store)) = (&mut self.cache, &self.arenas.experts) {
                        cache.fill(&store.banks, [&banks[0], &banks[1]], turn)?;
                        if cache.slots.overlap(turn).ok_or("no Nano expert turn")? {
                            let copy = cache
                                .stream
                                .get_mut()
                                .map_err(|_| "poisoned Nano fill stream")?;
                            let compute = cache
                                .compute
                                .get_mut()
                                .map_err(|_| "poisoned Nano compute stream")?;
                            cache.staged.record(Some(copy))?;
                            compute.wait_event(&cache.staged)?;
                            pass.launch(banks, cache.slots.memory(), &local.work, Some(compute))?;
                            continue;
                        }
                    }
                    let indexed = match &self.cache {
                        Some(cache) => cache.slots.memory(),
                        None => &self.arenas.buffers[rank],
                    };
                    pass.launch(banks, indexed, &local.work, None)?;
                }
            }
            Ok(())
        })();
        if result.is_err() {
            self.drain();
        }
        result.map(|()| queues.iter().map(|turns| turns.concat()).collect())
    }

    fn drain(&self) {
        for rank in &self.ranks {
            let _ = rank.work.card().synchronize();
        }
    }
}

impl Drop for NanoExperts {
    fn drop(&mut self) {
        if self.failed {
            self.drain();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peers_write_their_final_packet_ranges_in_rank_order() {
        let routes = [[410, 2, 1, 200, 201, 202, 405, 412, 413, 5]; 2];
        let mut jobs = expert_dispatch(&routes, 4).unwrap();
        assert!(jobs[2].is_empty());
        jobs[3].reverse();
        let weights =
            std::array::from_fn::<_, 2, _>(|t| std::array::from_fn(|i| (t * ROUTES + i) as f32));
        let packet = NanoExperts::assemble(&jobs, &weights, |rank, out| {
            assert!(rank == 1 || rank == 3);
            for (row, job) in out
                .as_chunks_mut::<{ 4 * EXPERT_WIDTH }>()
                .0
                .iter_mut()
                .zip(&jobs[rank])
            {
                row.fill(job.destination as u8);
            }
            Ok(())
        })
        .unwrap();
        let (header, tail) = packet.split_at(2 * NANO_PACKET_HEAD);
        let mut expected = [0; 2 * ROUTES];
        let mut remote = Vec::new();
        for (rank, list) in jobs.iter().enumerate() {
            for (i, job) in list.iter().enumerate() {
                expected[job.destination] = if rank == 0 {
                    NANO_LOCAL_ROW + i as u32
                } else {
                    let index = remote.len() / (4 * EXPERT_WIDTH);
                    remote.extend(std::iter::repeat_n(job.destination as u8, 4 * EXPERT_WIDTH));
                    index as u32
                };
            }
        }
        assert_eq!(tail, remote);
        for (t, head) in header.as_chunks::<NANO_PACKET_HEAD>().0.iter().enumerate() {
            let words = head.as_chunks::<4>().0;
            for i in 0..ROUTES {
                assert_eq!(words[i], weights[t][i].to_le_bytes());
                assert_eq!(words[ROUTES + i], expected[t * ROUTES + i].to_le_bytes());
            }
        }
        assert!(NanoExperts::assemble(&jobs, &weights, |_, _| Err("peer failed".into())).is_err());
    }

    /// No expert gets a job of a raised row, in a pass of any rows. Its weights are zeros and its places name the line behind those
    /// of the jobs, and every other row names the line of its own job.
    #[test]
    fn a_raised_row_has_no_job_and_reads_the_line_of_zeros() {
        const ROWS: usize = 300;
        let routes: Vec<[usize; ROUTES]> = (0..ROWS)
            .map(|row| std::array::from_fn(|i| (row * 31 + 37 * i) % 512))
            .collect();
        let weights = vec![[0.1; ROUTES]; ROWS];
        for lost in [vec![], vec![0], vec![7, 255, 299], (0..ROWS).collect()] {
            let raised: Vec<_> = (0..ROWS).map(|row| lost.contains(&row)).collect();
            let (jobs, heads) = rounded_jobs(&routes, &weights, &raised).unwrap();
            let list = &jobs[0];
            assert_eq!(list.len(), (ROWS - lost.len()) * ROUTES);
            let heads = heads.as_chunks::<NANO_PACKET_HEAD>().0;
            for (row, head) in heads.iter().enumerate() {
                let words = head.as_chunks::<4>().0;
                for (i, &expert) in routes[row].iter().enumerate() {
                    let weight = f32::from_le_bytes(words[i]);
                    let line = (u32::from_le_bytes(words[ROUTES + i]) - NANO_LOCAL_ROW) as usize;
                    if raised[row] {
                        assert_eq!((weight.to_bits(), line), (0, list.len()));
                        continue;
                    }
                    let job = &list[line];
                    assert_eq!(weight, 0.1);
                    assert_eq!(
                        (job.local_expert, job.destination),
                        (expert, row * ROUTES + i)
                    );
                }
            }
        }
        assert!(rounded_jobs(&routes, &weights, &[]).is_err());
    }

    /// A turn takes most when one pick is all it has, so a block of such turns fills its room to the last byte
    /// and one more pick finds none. Every address in it keeps the 16 bytes that the descriptors ask for.
    #[test]
    fn the_smallest_turns_of_a_whole_block_fit_its_work() {
        for rows in [1, 2, PromptShape::EXACT.rows] {
            let input = rows * ROW_INPUT;
            let mut room = Room {
                input: 0..input,
                lines: input..block(rows),
            };
            let pick =
                tile_header(&[(0, 0)]) + 4 * EXPERT_WIDTH + tile_header(&[(0, 0)]) + 4 * INNER;
            for _ in 0..rows * ROUTES {
                let own = take(&mut room.input, pick).unwrap();
                let line = take(&mut room.lines, 4 * EXPERT_WIDTH).unwrap();
                assert!(own.start.is_multiple_of(16) && line.start.is_multiple_of(16));
            }
            assert!(room.input.is_empty() && room.lines.is_empty());
            assert!(take(&mut room.input, 1).is_none() && take(&mut room.lines, 4).is_none());
        }
    }
}
