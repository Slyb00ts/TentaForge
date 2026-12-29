// =============================================================================
// File: nano_owned.rs
// Description: The rows of a Nano prompt pass that one card of a tensor group owns: every matrix that all cards hold whole.
// Example: owner.route(lane, layer)?; owner.front(lane, layer)?; owner.back(lane, layer)?;
// =============================================================================

//! A pass has two lanes of rows, and a card owns a block of consecutive rows in each. **A layer has two sides.** The
//! *front* runs what the other cards' work waits for: the router with its picks and the latent rows, and the products in front of the mixer. The
//! *back* runs behind what they send back: the end of the mixer, the shared branch, the experts' sum and the turns. Between the
//! two a lane has its rows in places of its own, so the other lane runs meanwhile in the same scratch.
//!
//! What crosses lies in the lane's buffer ([`NanoOwner::inputs`], [`NanoOwner::planes`], [`NanoOwner::picks`],
//! [`NanoOwner::codes`]), and what comes back a run a card ([`NanoRooms::answers`], [`NanoRooms::sums`]). The other half of a layer is
//! the group's (`nano_group::wide`).

use super::super::products::NanoHeadPlanes;
use super::super::products::{NanoTurn, PromptShape, ROW_AT, ROWS_WORK, block_work};
use super::super::{
    NanoArenas, NanoCopies, NanoPart, NanoScope, branches, error, every_layer, tables,
};
use super::residual::AsideRows;
use super::{MODEL, NanoOperators, Update, debit, recurrence};
use crate::driver::{Arg, Card, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nemochonk::block::heads::{
    ANSWER, RATES, nano_heads_unpack, nano_heads_unpack_grid,
};
use crate::emitter::kernels::nemochonk::residual::{
    EXPERT_WIDTH, NANO_LOCAL_ROW, NANO_PACKET_BYTES, NANO_PACKET_HEAD,
};
use crate::emitter::kernels::nemochonk::route::{Jobs, ROUTE_BIAS, nano_route, route_grid};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::{EngineError, target_of};
use crate::nano_attention::{self, AttentionShape, CachePlanes, RowOrder, SeatAttention, SeatRun};
use crate::nano_group::SCORE_ROOM;
use crate::nano_seats::NanoSeatPlaces;
use crate::row_staging::Uploads;
use std::sync::Arc;
use tenta_core_types::ContentHash;
use tenta_execution_artifact::ManifestTensorDescriptor;
use tenta_tensor_parallel::nemochonk::NanoRankLayout;
use tenta_tensor_parallel::nemochonk::group::block_positions;
use tenta_tensor_parallel::nemochonk::pass::{NanoPassShares, PASS_HEADS};

/// The lanes of a pass.
pub(crate) const LANES: usize = 2;
/// Bytes of a row's gate, of the answers of all heads, and of one part of its experts' sum.
const GATE: usize = 4 * 64 * PASS_HEADS;
const ANSWERS: usize = ANSWER as usize * PASS_HEADS;
const SUM: usize = 4 * EXPERT_WIDTH;
/// Bytes of a row's cache rows as they cross.
pub(crate) const PLANES: usize = 4 * 640;
/// Bytes of a sparse row's queries, of its index queries, of their weights and of what the attention answers.
const SPARSE: [usize; 4] = [4 * 4096, 4 * 512, 4 * 4, 4 * 4096];
const SPARSE_ROW: usize = SPARSE[0] + SPARSE[1] + SPARSE[2] + SPARSE[3] + PLANES;
/// Bytes of what the heads of every card read of a row: its codes and its rates.
pub(crate) const HEAD_INPUTS: [usize; 2] = [NanoHeadPlanes::ROW, RATES];
const INPUTS: usize = HEAD_INPUTS[0] + HEAD_INPUTS[1];
/// Bytes of a region of staged uploads: the lanes and the blocks of the attention for the rows of every card.
const REGION: usize = 4 << 20;
/// The most parts of a sum: the experts of a row, whose reduction adds them.
const PARTS: usize = 10;

fn invalid() -> EngineError {
    EngineError::from("invalid Nano pass of owned rows")
}

/// Bytes of a row in the lane's buffer: the heads of the experts' sum, its parts, what a mixer sends, the answers of the heads,
/// the gate, and the gates and names of its picks. A reduction binds [`NANO_PACKET_BYTES`] and ten lines a row, of which it reads the heads and the parts.
#[derive(Clone, Copy)]
struct Places {
    parts: usize,
}

impl Places {
    const HEADS_AT: usize = 0;
    const SUMS_AT: usize = NANO_PACKET_HEAD;

    const fn sent_at(self) -> usize {
        Self::SUMS_AT + self.parts * SUM
    }

    const SENT: usize = if INPUTS > SPARSE_ROW {
        INPUTS
    } else {
        SPARSE_ROW
    };

    const fn answers_at(self) -> usize {
        self.sent_at() + Self::SENT
    }

    const fn gate_at(self) -> usize {
        self.answers_at() + ANSWERS
    }

    const fn picks_at(self) -> usize {
        self.gate_at() + GATE
    }

    const fn row(self) -> usize {
        self.picks_at() + NANO_PACKET_HEAD
    }
}
const _: () = assert!(Places { parts: 1 }.row() >= NANO_PACKET_BYTES);
const _: () = assert!(Places { parts: 1 }.row() >= Places::SUMS_AT + 10 * SUM);

/// Where a card's own rows have what crosses, a buffer a lane: what the threads of the other cards read of an owner.
pub(crate) struct NanoRooms {
    lanes: Vec<DeviceBuffer>,
    shares: NanoPassShares,
}

impl NanoRooms {
    fn places(&self) -> Places {
        Places {
            parts: self.shares.parts(),
        }
    }

    /// The part of a lane of `rows` rows that starts `at` bytes a row, `length` bytes of it.
    fn part(
        &self,
        (lane, rows): (usize, usize),
        at: usize,
        length: usize,
    ) -> Result<DeviceBuffer, EngineError> {
        let room = self.lanes.get(lane).ok_or_else(invalid)?;
        Ok(room.alias(rows * at, length)?)
    }

    /// Where the results of a card's heads go for a lane of so many rows, `[rows, heads, ANSWER]`.
    pub(crate) fn answers(
        &self,
        (lane, rows): (usize, usize),
        rank: usize,
    ) -> Result<DeviceBuffer, EngineError> {
        let heads = &self.shares.ranks().get(rank).ok_or_else(invalid)?.heads;
        let row = ANSWER as usize;
        self.part(
            (lane, rows),
            self.places().answers_at() + heads.start * row,
            rows * heads.len() * row,
        )
    }

    /// Where a part of the experts' sums goes, a line of [`EXPERT_WIDTH`] numbers a row.
    pub(crate) fn sums(
        &self,
        (lane, rows): (usize, usize),
        part: usize,
    ) -> Result<DeviceBuffer, EngineError> {
        self.part((lane, rows), Places::SUMS_AT + part * SUM, rows * SUM)
    }

    /// The gates and the names of the picks of a lane's rows, [`NANO_PACKET_HEAD`] a row.
    pub(crate) fn picks(&self, (lane, rows): (usize, usize)) -> Result<DeviceBuffer, EngineError> {
        let at = self.places().picks_at();
        self.part((lane, rows), at, rows * NANO_PACKET_HEAD)
    }
}

/// One lane's rows of the card.
struct Lane {
    /// How many it has in the pass, and those of the attention's slices that are theirs.
    rows: usize,
    aside: Option<AsideRows>,
}

/// The operators of a card over the rows that it owns.
pub(crate) struct NanoOwner {
    ops: NanoOperators,
    attention: SeatAttention,
    uploads: Uploads,
    lanes: Vec<Lane>,
    rooms: Arc<NanoRooms>,
    rank: usize,
    /// The slice of the attention for each lane and card, where it has rows, and the rows of the pass.
    slices: Vec<Vec<Option<usize>>>,
    rows: usize,
    unpack: Arc<LoadedKernel>,
    pick: Arc<LoadedKernel>,
    /// What moves the router's scores of each layer, [`ROUTE_BIAS`] bytes each, and nothing for a layer without experts.
    biases: DeviceBuffer,
}

impl NanoOwner {
    /// Most rows that a card owns in a lane.
    pub(crate) const fn rows(ranks: usize) -> usize {
        PromptShape::owned(ranks).rows
    }

    /// What a card of the group takes for its own rows beside the matrices: every buffer of the card's, and behind them the
    /// page-locked host memory. `layout` is that of the matrices.
    pub(crate) fn price(
        layout: &NanoRankLayout,
        tensors: &[ManifestTensorDescriptor],
        shares: &NanoPassShares,
    ) -> Result<[Vec<u64>; 2], EngineError> {
        admit_parts(shares.parts())?;
        let ranks = shares.ranks().len();
        let shape = PromptShape::owned(ranks);
        let part = NanoPart {
            origin: 0,
            ranks: 1,
            layers: every_layer(),
        };
        let scope = NanoScope {
            tensors,
            layout,
            part: &part,
            copies: NanoCopies::default(),
        };
        let all = u64::MAX / 2;
        let mut left = all;
        tables::debit(&tables::encodings(scope, 0)?, &mut left)?;
        let products = 4 * (MODEL.hidden + MODEL.vocabulary);
        for bytes in [recurrence::WORK, products, block_work(shape), ROWS_WORK] {
            debit(&mut left, bytes)?;
        }
        let places = Places {
            parts: shares.parts(),
        };
        let layers = MODEL.layers;
        let mut card = vec![all - left];
        card.push((layers * ROUTE_BIAS) as u64);
        card.extend([(shape.rows * places.row()) as u64; LANES]);
        Ok([card, vec![REGION as u64; 2]])
    }

    /// What the attention of the card's rows works in: its own part, and behind it the room of the scores, which the group's passes of
    /// decode rows use too.
    pub(crate) fn work(ranks: usize, seats: &NanoSeatPlaces) -> [usize; 2] {
        nano_attention::work_parts(Self::attention(ranks, seats))
    }

    /// What the attention is asked for the rows of every card of the group.
    fn attention(ranks: usize, seats: &NanoSeatPlaces) -> AttentionShape {
        let shape = PromptShape::owned(ranks);
        AttentionShape {
            seats: seats.seats,
            window: seats.window * block_positions(ranks),
            rows: shape.rows,
            slices: LANES * ranks,
            lanes: shape.lanes,
            most: SCORE_ROOM,
            ring: false,
            units: true,
            collect: false,
        }
    }

    /// Bind the matrices that `layout` has put into `buffer` for the card `rank` of the group, whose attention works in `work`.
    pub(crate) fn bind(
        (layout, address): (&Arc<NanoRankLayout>, &ContentHash),
        [buffer, work]: [DeviceBuffer; 2],
        tensors: &[ManifestTensorDescriptor],
        (shares, rank): (&NanoPassShares, usize),
        seats: &NanoSeatPlaces,
    ) -> Result<Self, EngineError> {
        let ranks = shares.ranks().len();
        let card = Arc::clone(buffer.card());
        let target = target_of(&card)?;
        let weights = Arc::new(NanoArenas::of_rows(layout, address, buffer, ranks));
        let [priced, _] = Self::price(layout, tensors, shares)?;
        let all = u64::MAX / 2;
        let (ops, left, _) = NanoOperators::bind(weights, tensors, &[all], all)?;
        if left[..] != [all - priced[0]] {
            return Err("the operators of a Nano group take other memory than their price".into());
        }
        let shape = PromptShape::owned(ranks);
        let attention = Self::attention(ranks, seats);
        let modules = ModuleMap::new();
        let load = |kernel: Result<PtxKernel, EmitError>| {
            let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
            let loaded = modules.load(&card, &kernel.descriptor, &kernel.image);
            loaded.map_err(error)
        };
        let places = Places {
            parts: shares.parts(),
        };
        let heads = shares.ranks().iter().map(|share| share.heads.len());
        let heads: Vec<_> = heads.collect();
        let room = |_| card.alloc(shape.rows * places.row());
        let rooms = NanoRooms {
            lanes: (0..LANES).map(room).collect::<Result<_, _>>()?,
            shares: shares.clone(),
        };
        let lane = |_| Lane {
            rows: 0,
            aside: None,
        };
        let layers = MODEL.layers;
        let biases = card.alloc(layers * ROUTE_BIAS)?;
        for id in (0..layers).filter(|&id| branches(id).is_some_and(|(_, branch)| branch == 2)) {
            let own = ops.vector(Some(id), "exp_probs_b.bias")?;
            let own: Vec<u8> = own.iter().flat_map(|x| x.to_le_bytes()).collect();
            biases.view(id * ROUTE_BIAS, ROUTE_BIAS)?.write(&own)?;
        }
        Ok(Self {
            ops,
            attention: SeatAttention::bind_over(work, attention)?,
            uploads: Uploads::new(&card, REGION)?,
            lanes: (0..LANES).map(lane).collect(),
            rooms: Arc::new(rooms),
            rank,
            slices: Vec::new(),
            rows: 0,
            unpack: load(nano_heads_unpack(target, &heads))?,
            pick: load(nano_route(target, Jobs::Picks, None))?,
            biases,
        })
    }

    pub(crate) fn card(&self) -> &Arc<Card> {
        self.ops.weights.buffers[0].card()
    }

    /// Begin a pass, whose rows are `lanes`: for each lane and card the runs of the card's rows. `seats` names the blocks of sixteen
    /// positions of its seats, in the order of their positions, among the first `blocks` of the planes that [`Self::attend`] is given.
    pub(crate) fn open<'a>(
        &mut self,
        lanes: &[Vec<Vec<SeatRun>>],
        seats: impl IntoIterator<Item = (usize, &'a Vec<u32>)>,
        blocks: usize,
    ) -> Result<(), EngineError> {
        if lanes.len() > LANES || self.lanes.iter().any(|lane| lane.aside.is_some()) {
            return Err(invalid());
        }
        self.uploads.begin()?;
        for (seat, names) in seats {
            self.attention.place_seat(seat, names, &mut self.uploads)?;
        }
        let mut own = Vec::new();
        self.slices.clear();
        for lane in lanes {
            let slice = |runs: &Vec<SeatRun>| {
                (!runs.is_empty()).then(|| {
                    own.push(runs.clone());
                    own.len() - 1
                })
            };
            self.slices.push(lane.iter().map(slice).collect());
        }
        let rows = |runs: &[SeatRun]| runs.iter().map(|run| run.rows).sum::<usize>();
        self.rows = own.iter().map(|runs| rows(runs)).sum();
        let words = self.attention.fault_words(0..self.rows)?;
        words.view(0, words.len())?.fill(0)?;
        self.attention
            .stage(&own, RowOrder::Units, blocks, &mut self.uploads)?;
        let parts = self.rooms.places().parts;
        for (index, lane) in self.lanes.iter_mut().enumerate() {
            let runs = lanes.get(index).and_then(|lane| lane.get(self.rank));
            lane.rows = runs.map_or(0, |runs| rows(runs));
            if lane.rows > 0 {
                let heads = sum_heads(lane.rows, parts);
                let at = self.rooms.lanes[index].view(Places::HEADS_AT, heads.len())?;
                self.uploads.put(&at, &heads)?;
            }
        }
        Ok(())
    }

    fn places(&self) -> Places {
        self.rooms.places()
    }

    /// What the threads of the other cards read of this card's own rows.
    pub(crate) fn rooms(&self) -> &Arc<NanoRooms> {
        &self.rooms
    }

    /// The bytes of the lane's buffer that start `at` bytes a row, `length` of them.
    fn room(&self, lane: usize, at: usize, length: usize) -> Result<DeviceBuffer, EngineError> {
        self.rooms.part((lane, self.own(lane)), at, length)
    }

    /// Where the lane's rows leave what the heads of every card read of them, [`HEAD_INPUTS`] a row.
    pub(crate) fn inputs(&self, lane: usize) -> Result<[DeviceBuffer; 2], EngineError> {
        let (at, rows) = (self.places().sent_at(), self.own(lane));
        let [codes, rates] = HEAD_INPUTS;
        Ok([
            self.room(lane, at, rows * codes)?,
            self.room(lane, at + codes, rows * rates)?,
        ])
    }

    /// Where they leave the cache rows of a sparse layer, [`PLANES`] a row.
    pub(crate) fn planes(&self, lane: usize) -> Result<DeviceBuffer, EngineError> {
        self.room(lane, self.places().sent_at(), self.own(lane) * PLANES)
    }

    /// The gates and the names of the picks of the lane's rows behind its last [`Self::route`], [`NANO_PACKET_HEAD`] a row.
    pub(crate) fn picks(&self, lane: usize) -> Result<DeviceBuffer, EngineError> {
        self.rooms.picks((lane, self.own(lane)))
    }

    /// The codes of the lane's latent rows behind its last [`Self::route`].
    pub(crate) fn codes(&self, lane: usize) -> Result<DeviceBuffer, EngineError> {
        self.ops.products.waiting_latents(lane, self.own(lane))
    }

    /// The lane's rows on this card.
    pub(crate) fn own(&self, lane: usize) -> usize {
        self.lanes.get(lane).map_or(0, |lane| lane.rows)
    }

    /// Where the embeddings of the lane's rows go, [`WIDTH`] numbers a row, before [`Self::begin`].
    pub(crate) fn embedded(&self, lane: usize) -> Result<DeviceView<'_>, EngineError> {
        self.ops
            .products
            .rows(ROW_AT, NanoTurn::Block(self.own(lane)))
    }

    /// Turn the operators to a lane, behind everything of the other one that still reads the scratch.
    fn turn_to(&mut self, lane: usize) -> Result<(), EngineError> {
        let slice = self.slices.get(lane).and_then(|own| own[self.rank]);
        let rows = self.attention.on_slice(slice.ok_or_else(invalid)?)?;
        let raised = self.attention.fault_words(rows)?;
        self.ops.products.on_slice(lane, raised)
    }

    /// Start the lane's streams from the embeddings that stand at [`Self::embedded`].
    pub(crate) fn begin(&mut self, lane: usize) -> Result<(), EngineError> {
        self.turn_to(lane)?;
        self.ops.open_embedded(self.own(lane))
    }

    /// Pick the experts of a routed layer for the rows that the turn before left, and code their latent rows. The rest of the
    /// layer's [`Self::front`] follows.
    pub(crate) fn route(&mut self, lane: usize, id: usize) -> Result<(), EngineError> {
        let pass = NanoTurn::Block(self.own(lane));
        let picks = self.picks(lane)?;
        let bias = self.biases.view(id * ROUTE_BIAS, ROUTE_BIAS)?;
        let program = &self.pick;
        self.ops.products.pick_routes(id, pass, |scores| {
            let args = [Arg::View(scores), Arg::View(&bias), Arg::Ptr(&picks)];
            let grid = route_grid(pass.tokens() as u32);
            program.launch(&grid, &args, None).map_err(error)
        })?;
        self.ops.products.code_latents(pass)
    }

    /// Run the front of a layer, whose rows the turn before left, behind its [`Self::route`]. The lane then waits for the others'
    /// work.
    pub(crate) fn front(&mut self, lane: usize, id: usize) -> Result<(), EngineError> {
        let (sparse, _) = branches(id).ok_or_else(invalid)?;
        let pass = NanoTurn::Block(self.own(lane));
        if sparse {
            self.front_sparse(lane, id, pass)?;
        } else {
            self.front_heads(lane, id, pass)?;
        }
        self.lanes[lane].aside = Some(self.ops.put_aside()?);
        Ok(())
    }

    fn front_heads(&mut self, lane: usize, id: usize, pass: NanoTurn) -> Result<(), EngineError> {
        let [codes, rates] = self.inputs(lane)?;
        let places = [codes, rates, self.gate(lane)?];
        let [codes, rates, gate] = places.each_ref().map(|at| at.view(0, at.len()));
        self.ops.queue_heads(id, pass, [&codes?, &rates?, &gate?])
    }

    fn gate(&self, lane: usize) -> Result<DeviceBuffer, EngineError> {
        self.room(lane, self.places().gate_at(), self.own(lane) * GATE)
    }

    /// Where the queries of the lane's sparse rows, their index queries, those's weights and the attention's answers wait.
    fn sparse(&self, lane: usize) -> Result<[DeviceBuffer; 4], EngineError> {
        let rows = self.own(lane);
        let mut at = self.places().sent_at() + PLANES;
        let mut own = Vec::with_capacity(SPARSE.len());
        for bytes in SPARSE {
            own.push(self.room(lane, at, rows * bytes)?);
            at += bytes;
        }
        own.try_into().map_err(|_| invalid())
    }

    fn front_sparse(&mut self, lane: usize, id: usize, pass: NanoTurn) -> Result<(), EngineError> {
        let picking = self.attention.picking().to_vec();
        let raised = self.attention.faults(0..pass.tokens())?;
        let products = &mut self.ops.products;
        products.queue_sparse(id, pass, !picking.is_empty(), &raised)?;
        for own in &picking {
            let raised = self.attention.faults(own.clone())?;
            products.queue_index_queries(id, (pass, own.clone()), &raised)?;
        }
        let keep = |to: DeviceBuffer, from: &DeviceView<'_>| -> Result<(), EngineError> {
            Ok(to.view(0, to.len())?.copy_from(from)?)
        };
        let [queries, index, weights, _] = self.sparse(lane)?;
        let products = &self.ops.products;
        keep(self.planes(lane)?, &products.cache_planes(pass)?)?;
        keep(queries, &products.sparse_places(pass)?[0])?;
        if !picking.is_empty() {
            let [from, their] = products.index_places(pass)?;
            keep(index, &from)?;
            keep(weights, &their)?;
        }
        Ok(())
    }

    /// Take the cache rows of a sparse layer that all cards' rows of the lane left, a card's behind another's, into the cache,
    /// and attend with the lane's own rows.
    pub(crate) fn attend(
        &mut self,
        lane: usize,
        planes: &DeviceView<'_>,
        cache: &CachePlanes<'_>,
    ) -> Result<(), EngineError> {
        let slices = self.slices.get(lane).ok_or_else(invalid)?.clone();
        let mut first = 0;
        for slice in slices.iter().copied().flatten() {
            let rows = self.attention.on_slice(slice)?.len();
            let own = planes.part(first * PLANES, rows * PLANES)?;
            self.attention.store(&own, cache)?;
            first += rows;
        }
        let Some(own) = slices[self.rank] else {
            return Ok(());
        };
        self.attention.on_slice(own)?;
        let places = self.sparse(lane)?;
        let [queries, index, weights, merged] = places.each_ref().map(|at| at.view(0, at.len()));
        let (index, weights) = (index?, weights?);
        let index = (!self.attention.picking().is_empty()).then_some([&index, &weights]);
        self.attention.run([&queries?, &merged?], index, cache)
    }

    /// Run the back of a layer behind the others' work: [`NanoRooms::answers`] or what [`Self::attend`] left, and the
    /// [`NanoRooms::sums`]. The rows of the next layer stand at the scratch start then, for its front.
    pub(crate) fn back(&mut self, lane: usize, id: usize) -> Result<(), EngineError> {
        let (sparse, branch) = branches(id).ok_or_else(invalid)?;
        self.turn_to(lane)?;
        let aside = self.lanes[lane].aside.take().ok_or_else(invalid)?;
        self.ops.take_up(aside)?;
        let rows = self.own(lane);
        let pass = NanoTurn::Block(rows);
        if sparse {
            let [.., merged] = self.sparse(lane)?;
            self.ops.advance((id, false), |ops| {
                let [_, to] = ops.products.sparse_places(pass)?;
                to.write_peer(0, &merged)?;
                ops.output(id, pass)
            })?;
        } else {
            let gate = self.gate(lane)?;
            let gate = gate.view(0, gate.len())?;
            let answers = self.room(lane, self.places().answers_at(), rows * ANSWERS)?;
            let answers = answers.view(0, answers.len())?;
            let program = &self.unpack;
            self.ops.advance((id, false), |ops| {
                ops.finish_heads(id, pass, &gate, |result| {
                    let views = [&answers, result];
                    let grid = nano_heads_unpack_grid(rows, views.map(DeviceView::len));
                    let mut args = views.map(Arg::View).to_vec();
                    args.push(Arg::U32(rows as u32));
                    let queued = program.launch(&grid.ok_or_else(invalid)?, &args, None);
                    queued.map(|_| ()).map_err(error)
                })
            })?;
        }
        match branch {
            0 => Ok(()),
            1 => self.ops.advance((id, true), |ops| {
                let at = ops.products.dense_rows(id, pass)?;
                Ok(Update { at, extra: None })
            }),
            _ => {
                let packet = self.room(lane, Places::HEADS_AT, rows * NANO_PACKET_BYTES)?;
                let sums = self.room(lane, Places::SUMS_AT, rows * 10 * SUM)?;
                self.ops.advance((id, true), |ops| {
                    ops.products.queue_pair(id, pass)?;
                    {
                        let out = ops.products.waiting_sums(lane, rows)?;
                        let packet = packet.view(0, packet.len())?;
                        let sums = sums.view(0, sums.len())?;
                        ops.residual.reduce(id, [&packet, &sums, &out], None)?;
                    }
                    let [at, expanded] = ops.products.expand_rows(id, pass)?;
                    Ok(Update {
                        at,
                        extra: Some(expanded),
                    })
                })
            }
        }
    }

    /// End the lane behind its last layer. The readouts of its rows, until the other lane runs, are what
    /// [`Self::readouts`] names.
    pub(crate) fn end(&mut self) -> Result<(), EngineError> {
        self.ops.close_rows(&[])
    }

    /// Give up a pass that nobody goes on with, between two layers.
    pub(crate) fn forget(&mut self) {
        for lane in &mut self.lanes {
            lane.aside = None;
        }
    }

    pub(crate) fn readouts(
        &self,
        lane: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<DeviceBuffer, EngineError> {
        if rows.is_empty() || rows.end > self.own(lane) {
            return Err(invalid());
        }
        self.ops.products.block_rows(rows)
    }

    /// Wait for the pass, and tell which of the lane's own rows met a value that is no number.
    pub(crate) fn faults(&mut self, lane: usize) -> Result<Vec<bool>, EngineError> {
        let slice = self.slices.get(lane).and_then(|own| own[self.rank]);
        let Some(slice) = slice else {
            return Ok(Vec::new());
        };
        let rows = self.attention.on_slice(slice)?;
        let words = self.attention.fault_words(rows)?;
        let mut bytes = vec![0; words.len()];
        words.view(0, bytes.len())?.read(&mut bytes)?;
        let words = bytes.as_chunks::<4>().0.iter();
        Ok(words.map(|word| *word != [0; 4]).collect())
    }
}

/// Whether a reduction adds so many parts of a sum: it has the lines of a row's ten experts.
fn admit_parts(parts: usize) -> Result<(), EngineError> {
    if !(1..=PARTS).contains(&parts) {
        return Err("a Nano group's sum of more than ten parts".into());
    }
    Ok(())
}

/// The heads of the reductions of `rows` rows whose expert lines are the parts of their sums: a gate of one for each, and none
/// for the rest of ten, which name the first part.
fn sum_heads(rows: usize, parts: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(rows * NANO_PACKET_HEAD);
    for row in 0..rows {
        let gates = (0..PARTS).map(|part| if part < parts { 1_f32 } else { 0. });
        bytes.extend(gates.flat_map(f32::to_le_bytes));
        let line = |part: usize| if part < parts { part * rows + row } else { row };
        let lines = (0..PARTS).map(|part| NANO_LOCAL_ROW + line(part) as u32);
        bytes.extend(lines.flat_map(u32::to_le_bytes));
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every part of every row has a line of its own, and the rest of a row's ten weigh nothing.
    #[test]
    fn a_rows_sum_takes_each_part_once() {
        for (rows, parts) in [(1, 4), (7, 4), (1024, 3), (300, 8)] {
            let heads = sum_heads(rows, parts);
            let mut seen = vec![false; rows * parts];
            for (row, head) in heads.as_chunks::<NANO_PACKET_HEAD>().0.iter().enumerate() {
                let words = head.as_chunks::<4>().0;
                for slot in 0..10 {
                    let gate = f32::from_le_bytes(words[slot]);
                    let line = u32::from_le_bytes(words[10 + slot]) - NANO_LOCAL_ROW;
                    let line = line as usize;
                    assert_eq!(line % rows, row);
                    if slot < parts {
                        assert_eq!((gate, line / rows), (1., slot));
                        assert!(!std::mem::replace(&mut seen[line], true));
                    } else {
                        assert_eq!((gate, line), (0., row));
                    }
                }
            }
            assert!(seen.into_iter().all(|seen| seen));
        }
    }

    #[test]
    fn a_sum_of_more_parts_than_a_row_has_experts_is_refused() {
        assert!((1..=10).all(|parts| admit_parts(parts).is_ok()));
        assert!(admit_parts(0).is_err() && admit_parts(11).is_err());
    }

    /// The parts of a lane's buffer follow each other, and what a sparse layer keeps fits where the heads' inputs go.
    #[test]
    fn a_lanes_places_are_apart() {
        for parts in 1..=8 {
            let at = Places { parts };
            let ends = [
                Places::SUMS_AT + parts * SUM,
                at.sent_at() + INPUTS.max(PLANES + SPARSE.iter().sum::<usize>()),
                at.answers_at() + ANSWERS,
                at.gate_at() + GATE,
                at.picks_at() + NANO_PACKET_HEAD,
            ];
            let starts = [
                at.sent_at(),
                at.answers_at(),
                at.gate_at(),
                at.picks_at(),
                at.row(),
            ];
            assert!(ends.iter().zip(starts).all(|(&end, start)| end <= start));
            let own = [
                at.sent_at(),
                at.answers_at(),
                at.gate_at(),
                PLANES,
                HEAD_INPUTS[0],
            ];
            assert!(own.iter().all(|at| at % 16 == 0));
        }
    }
}
