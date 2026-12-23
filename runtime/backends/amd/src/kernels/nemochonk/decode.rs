// =============================================================================
// File: decode.rs
// Description: One token of a NemoChonk seat over its cards, with packets built at the load and every card at work.
// Example: let logits = decode::step(&mut grid, &model, token, (position, positions))?;
// =============================================================================

//! A step computes what a prompt block of one row computes: the same sums in the same order over the same seat, so its
//! bits are the block's. It differs in how the work reaches the cards:
//!
//! - The router reads the streams from before the attention. So it runs beside the attention's first products, and the
//!   other cards start their experts while the first card still finishes the attention.
//! - One row fills no tile. A matrix takes the program that serves its type's lone row faster ([`lone_product`]).
//! - Every packet that does not follow from the token is built once, at the load ([`Lone`]).
//! - The shared pair runs on the card whose experts end first, and two cards share the readout where the second one had
//!   room for its rows of it.
//! - Results go straight to host memory. Only the attention's partials, which the program stores in small strided
//!   pieces, wait in card memory for one copy.
//!
//! A card runs one plan at a time. Its inputs and results are accessible to the host only when the card is idle.
//! Different cards may run concurrently.

use super::host::{finite, fold_row};
use super::plan::{
    BlockBuffers, DELTA_WORDS, HEAD_RECORD, HEAD_WORDS, HIDDEN_WORDS, HeadPlanes, INPUT_WORDS,
    PARTIAL_HEADS, PARTIAL_POSITIONS, Product, ProductMatrix, ProductPair, RESULT_WORDS,
    RecurrentHome, RecurrentStages, Sheet, Stages, copied_quads, kept, landed, lone_product,
    narrow_products, partial_stage, partial_words, past, recurrent_stages,
};
use super::target::{
    EmbeddingRows, ExpertLayer, Forward, NO_NUMBER, RecurrentLayer, SparseLayer, TargetLayer,
    TokenMixer, Vectors, vector,
};
use super::{
    GATES, LATENT_WORDS, NANO, PAIR_WORDS, QUERY_WORDS, SEAT_POSITIONS, STREAM_WORDS, other,
    refused,
};
use crate::kernels::program::Dispatch;
use std::borrow::Cow;
use std::io;
use std::ops::Range;
use tenta_execution_artifact::NEMOCHONK_EXPERTS;
use tenta_schedule::nemochonk::{expert_route, normalized_latent, read_streams, write_streams};
use tenta_tensor_parallel::nemochonk::target_sparse_row;
use tenta_tensor_parallel::partition::slice_positions;

// The words of a card's input behind the positions. The partials read their query at the first one.
const QUERY_AT: usize = 0;
const ROW: usize = QUERY_AT + QUERY_WORDS;
const SHORTCUT: usize = ROW + STREAM_WORDS;
const LATENT: usize = SHORTCUT + STREAM_WORDS;
/// The row of the shared pair, or of a dense one.
const PAIR: usize = LATENT + LATENT_WORDS;
const REDUCED: usize = PAIR + STREAM_WORDS;
const HEADS: usize = REDUCED + LATENT_WORDS;
const HIDDEN: usize = HEADS + QUERY_WORDS;
/// The input words of a step, behind the positions.
pub(super) const STEP_INPUT: usize = HIDDEN + STREAM_WORDS;
const _: () = assert!(SEAT_POSITIONS + STEP_INPUT <= INPUT_WORDS);

/// Words of a sparse layer's first products: a query, a key, a value and an index row.
const PROJECTED: usize = QUERY_WORDS + 256 + 256 + 128;
/// Words of a stored embedding row, at most: 3,072 in binary32.
const STORED_WORDS: usize = STREAM_WORDS;

// The words of a card's results, in host memory. Those of the partials are the same ones in card memory.
/// The attention's update, and before it a sparse layer's first products.
const ANSWER: usize = 0;
/// The router's scores, then the latent row.
const ROUTED: usize = ANSWER + PROJECTED;
/// The normed heads of a card that is not the first.
const NORMED: usize = ROUTED + NEMOCHONK_EXPERTS + LATENT_WORDS;
const PICKS: usize = NORMED + DELTA_WORDS;
const PAIRED: usize = PICKS + GATES * LATENT_WORDS;
const WIDE: usize = PAIRED + STREAM_WORDS;
/// What the last packet of a plan writes when it only waits for the others.
const CLOSING: usize = WIDE + STREAM_WORDS;
const STORED: usize = CLOSING + 16;
const PARTIALS: usize = STORED + STORED_WORDS;
const LOGITS: usize = PARTIALS + SEAT_POSITIONS / PARTIAL_POSITIONS * PARTIAL_HEADS * HEAD_RECORD;
/// The result words of a step.
pub(super) const STEP_RESULTS: usize = LOGITS + NANO.vocabulary;
const _: () = assert!(STEP_RESULTS <= RESULT_WORDS);

/// The activations of a step: ten experts and the shared pair. A dense pair uses the same words alone.
pub(super) const STEP_HIDDEN: usize = (GATES + 1) * PAIR_WORDS;
const _: () = assert!(STEP_HIDDEN <= HIDDEN_WORDS && NANO.feed_forward <= STEP_HIDDEN);

/// How many experts another card finishes before the first one has finished the attention ahead of its own.
const LEAD: usize = 2;

/// A bound on the host memory of the packets [`Lone`] keeps, for each card. The load refuses more.
pub(super) const PLAN_BYTES: u64 = 1 << 20;

/// One residual row.
type Row = [f32; STREAM_WORDS];

/// The card addresses of one card's step. The results in card memory are the buffers' own.
#[derive(Clone, Copy, Debug)]
pub(super) struct Desk {
    pub(super) buffers: BlockBuffers,
    /// The results in host memory.
    pub(super) host: u64,
    pub(super) table: u64,
}

impl Desk {
    fn input(&self, word: usize) -> u64 {
        past(self.buffers.input, SEAT_POSITIONS + word)
    }
    fn host(&self, word: usize) -> u64 {
        past(self.host, word)
    }
    fn lone(&self, matrix: ProductMatrix, input: u64, output: u64) -> io::Result<Dispatch> {
        let product = Product {
            matrix,
            input,
            output,
        };
        lone_product(self.table, product, false)
    }
    /// An up projection with its activation at word `middle` of the activations, and its down projection.
    fn pair(
        &self,
        pair: &ProductPair,
        input: u64,
        middle: usize,
        output: u64,
    ) -> io::Result<[Dispatch; 2]> {
        let middle = past(self.buffers.hidden, middle);
        let up = Product {
            matrix: pair.up,
            input,
            output: middle,
        };
        Ok([
            lone_product(self.table, up, true)?,
            self.lone(pair.down, middle, output)?,
        ])
    }
    /// The packets of a plan whose results lie where the host or a later plan reads them. The last packet waits for
    /// all others: where the last stage has several, that is one more that copies four words.
    fn closed(&self, mut stages: Stages) -> io::Result<Vec<Dispatch>> {
        if stages.last().is_some_and(|stage| stage.len() > 1) {
            let last = copied_quads(self.host(CLOSING), self.buffers.input, 1)?;
            stages.push(vec![last]);
        }
        kept(stages)
    }
}

/// The plans of a recurrent layer.
struct RecurrentTurn {
    /// The first card's products and the router, where another card waits for the router alone.
    early: Option<Vec<Dispatch>>,
    /// Each card's own heads, the first card's after `early`. A card that steps all heads also multiplies the output.
    steps: Vec<Vec<Dispatch>>,
    /// The output product, where the heads lie on several cards.
    output: Option<Vec<Dispatch>>,
}

enum Front {
    Recurrent(RecurrentTurn),
    /// The products over the residual row, and the output product.
    Sparse([Vec<Dispatch>; 2]),
}

enum Rear {
    None,
    Dense(Vec<Dispatch>),
    /// The shared pair on each card, and the way back from the experts' width.
    Routed(Vec<Vec<Dispatch>>, Vec<Dispatch>),
}

struct Turn {
    front: Front,
    rear: Rear,
}

/// One card's rows of the readout.
struct Readout {
    rank: usize,
    words: usize,
    plan: Vec<Dispatch>,
}

/// The packets of a step that do not follow from its token or its position.
pub(super) struct Lone {
    desks: Vec<Desk>,
    /// The tile records those packets name, for each card's table. A prompt writes over them.
    records: Vec<Vec<u8>>,
    turns: Vec<Turn>,
    readout: Vec<Readout>,
}

/// What [`Lone`] is built with: each card's addresses and the records its packets name.
struct Builder<'a> {
    desks: &'a [Desk],
    sheets: Vec<Sheet>,
}

impl Builder<'_> {
    fn desk(&self, rank: usize) -> io::Result<&Desk> {
        self.desks
            .get(rank)
            .ok_or_else(|| refused("a one-row plan on no card"))
    }
    /// The router and the way into the experts' width, on the first card.
    fn router(&self, layer: &Forward) -> io::Result<Vec<Dispatch>> {
        let Forward::Routed(layer) = layer else {
            return Ok(Vec::new());
        };
        let desk = self.desk(0)?;
        let [router, narrow] = layer.inputs;
        let (from, to) = (desk.input(SHORTCUT), desk.host(ROUTED));
        Ok(vec![
            desk.lone(router, from, to)?,
            desk.lone(narrow, from, past(to, router.rows))?,
        ])
    }
    /// The products of one card's heads over the residual row. Each run of matrix rows is a packet of its own.
    fn heads(&mut self, rank: usize, home: &RecurrentHome) -> io::Result<Vec<Dispatch>> {
        let desk = *self.desk(rank)?;
        let planes = HeadPlanes::of(&home.heads);
        let [query, key, value, beta, gate] = &home.inputs;
        let placed = |runs: &[&Vec<ProductMatrix>], mut word: usize| {
            let mut list = Vec::new();
            for &matrix in runs.iter().copied().flatten() {
                list.push(Product {
                    matrix,
                    input: desk.input(ROW),
                    output: past(home.planes, word),
                });
                word += matrix.rows;
            }
            list
        };
        let mixed = placed(&[query, key, value], planes.projected.first);
        let gate = placed(&[gate], planes.gate.first);
        let mut stage = Vec::new();
        for product in mixed.into_iter().chain(gate) {
            stage.push(lone_product(desk.table, product, false)?);
        }
        // The runs of the strengths are a few words long and share a line, so they are tiles of one packet.
        let strengths = placed(&[beta], planes.beta.first);
        stage.push(if let &[whole] = strengths.as_slice() {
            lone_product(desk.table, whole, false)?
        } else {
            self.sheets
                .get_mut(rank)
                .and_then(|sheet| narrow_products(sheet, &strengths, false).transpose())
                .ok_or_else(|| refused("a card without its strengths"))??
        });
        Ok(stage)
    }
    fn recurrent(
        &mut self,
        layer: &RecurrentLayer,
        forward: &Forward,
    ) -> io::Result<RecurrentTurn> {
        let near = *self.desk(0)?;
        let first = layer
            .homes
            .first()
            .ok_or_else(|| refused("a recurrent layer on no card"))?;
        let normed = past(first.planes, HeadPlanes::of(&first.heads).normed.first);
        let output = near.lone(layer.output, normed, near.host(ANSWER))?;
        let shared = layer.homes.len() > 1;
        let mut early = None;
        let mut steps = Vec::with_capacity(layer.homes.len());
        for (rank, home) in layer.homes.iter().enumerate() {
            let desk = *self.desk(rank)?;
            // The normed heads of another card go straight to the host.
            let buffers = BlockBuffers {
                results: desk.host(NORMED),
                ..desk.buffers
            };
            let RecurrentStages { mixed, stepped } =
                recurrent_stages(1, buffers, home, &mut Sheet::at(desk.table))?;
            let mut products = self.heads(rank, home)?;
            let router = if rank == 0 {
                self.router(forward)?
            } else {
                Vec::new()
            };
            // No other card steps heads: they can start their experts once the router has answered.
            let ahead = !router.is_empty() && !shared && self.desks.len() > 1;
            products.extend(router);
            let mut stages = Vec::new();
            if ahead {
                early = Some(desk.closed(vec![products])?);
            } else {
                stages.push(products);
            }
            // The block's own products are the first stage, which `heads` replaces.
            stages.extend(mixed.into_iter().skip(1).chain(stepped));
            if !shared {
                stages.push(vec![output.clone()]);
            }
            steps.push(desk.closed(stages)?);
        }
        let output = shared
            .then(|| near.closed(vec![vec![output]]))
            .transpose()?;
        Ok(RecurrentTurn {
            early,
            steps,
            output,
        })
    }
    fn sparse(&self, layer: &SparseLayer, forward: &Forward) -> io::Result<[Vec<Dispatch>; 2]> {
        let desk = self.desk(0)?;
        let mut stage = Vec::with_capacity(layer.inputs.len() + 2);
        let mut word = ANSWER;
        for matrix in layer.inputs {
            stage.push(desk.lone(matrix, desk.input(ROW), desk.host(word))?);
            word += matrix.rows;
        }
        if word != ANSWER + PROJECTED {
            return Err(refused("a sparse layer projects another row"));
        }
        stage.extend(self.router(forward)?);
        let output = desk.lone(layer.output, desk.input(HEADS), desk.host(ANSWER))?;
        Ok([desk.closed(vec![stage])?, desk.closed(vec![vec![output]])?])
    }
    fn rear(&self, forward: &Forward) -> io::Result<Rear> {
        let pair = |rank: usize, pair: &ProductPair, middle: usize| {
            let desk = self.desk(rank)?;
            if pair.up.rank != rank || middle + pair.up.rows > STEP_HIDDEN {
                return Err(refused("a pair on another card, or past its activations"));
            }
            let packets = desk.pair(pair, desk.input(PAIR), middle, desk.host(PAIRED))?;
            desk.closed(packets.map(|packet| vec![packet]).into())
        };
        Ok(match forward {
            Forward::None => Rear::None,
            Forward::Dense(dense) => Rear::Dense(pair(0, dense, 0)?),
            Forward::Routed(layer) => {
                let shared = layer.shared.iter().enumerate();
                let shared = shared.map(|(rank, own)| pair(rank, own, GATES * PAIR_WORDS));
                let shared = shared.collect::<io::Result<Vec<_>>>()?;
                if shared.len() != self.desks.len() {
                    return Err(refused("a card without the shared pair"));
                }
                let desk = self.desk(0)?;
                let widen = desk.lone(layer.widen, desk.input(REDUCED), desk.host(WIDE))?;
                Rear::Routed(shared, desk.closed(vec![vec![widen]])?)
            }
        })
    }
}

impl Lone {
    /// The packets over the layers of a loaded target. `readout` holds each card's rows of the output matrix, in the
    /// order of the vocabulary.
    ///
    /// # Errors
    ///
    /// A matrix off its card or no program can read, or packets past [`PLAN_BYTES`].
    pub(super) fn of(
        layers: &[TargetLayer],
        desks: Vec<Desk>,
        readout: &[ProductMatrix],
    ) -> io::Result<Self> {
        let sheets = desks.iter().map(|desk| Sheet::lone(desk.table)).collect();
        let mut builder = Builder {
            desks: &desks,
            sheets,
        };
        let mut turns = Vec::with_capacity(layers.len());
        for TargetLayer { attention, forward } in layers {
            let front = match attention {
                TokenMixer::Recurrent(layer) => {
                    Front::Recurrent(builder.recurrent(layer, forward)?)
                }
                TokenMixer::Sparse(layer) => Front::Sparse(builder.sparse(layer, forward)?),
            };
            let rear = builder.rear(forward)?;
            turns.push(Turn { front, rear });
        }
        if readout.iter().map(|matrix| matrix.rows).sum::<usize>() != NANO.vocabulary {
            return Err(refused("a readout of another vocabulary"));
        }
        let readout = readout.iter().map(|&matrix| {
            let desk = builder.desk(matrix.rank)?;
            let packet = desk.lone(matrix, desk.input(HIDDEN), desk.host(LOGITS))?;
            Ok::<_, io::Error>(Readout {
                rank: matrix.rank,
                words: matrix.rows,
                plan: desk.closed(vec![vec![packet]])?,
            })
        });
        let readout = readout.collect::<io::Result<Vec<_>>>()?;
        let records = builder.sheets.iter().map(Sheet::bytes).collect();
        let lone = Self {
            desks,
            records,
            turns,
            readout,
        };
        if lone.bytes() > PLAN_BYTES * lone.desks.len() as u64 {
            return Err(refused("the packets of a one-token step pass their price"));
        }
        Ok(lone)
    }

    fn plans(&self) -> impl Iterator<Item = &Vec<Dispatch>> {
        let turns = self.turns.iter().flat_map(|turn| {
            let mut all: Vec<&Vec<Dispatch>> = Vec::new();
            match &turn.front {
                Front::Recurrent(turn) => {
                    all.extend(turn.early.iter().chain(&turn.steps).chain(&turn.output));
                }
                Front::Sparse(plans) => all.extend(plans),
            }
            match &turn.rear {
                Rear::None => {}
                Rear::Dense(plan) => all.push(plan),
                Rear::Routed(shared, widen) => all.extend(shared.iter().chain([widen])),
            }
            all
        });
        turns.chain(self.readout.iter().map(|part| &part.plan))
    }

    /// The host memory the packets and their records take.
    pub(super) fn bytes(&self) -> u64 {
        let packets = self.plans().map(|plan| {
            let arguments = plan.iter().map(|packet| packet.arguments.capacity());
            plan.capacity() * size_of::<Dispatch>()
                + arguments.sum::<usize>() * size_of::<(usize, u64)>()
        });
        let records = self.records.iter().map(Vec::capacity);
        (packets.sum::<usize>() + records.sum::<usize>()) as u64
    }
}

/// What a step needs of the cards. A card has one plan in flight at most, and it is idle whenever the host writes to
/// it.
pub(super) trait Cards {
    /// Puts tile records at the start of a card's table.
    fn record(&mut self, rank: usize, records: &[u8]) -> io::Result<()>;
    /// Writes a card's input, `word` words behind the positions.
    fn write(&mut self, rank: usize, word: usize, row: &[f32]) -> io::Result<()>;
    /// Writes words of a card's recurrent planes.
    fn plane(&mut self, rank: usize, word: usize, row: &[f32]) -> io::Result<()>;
    /// Stores a position's key, value and index codes as the card's row `local`.
    fn store(&mut self, rank: usize, local: usize, codes: &[u8; 640]) -> io::Result<()>;
    fn submit(&mut self, rank: usize, plan: &[Dispatch]) -> io::Result<()>;
    /// Returns once the plan in flight on a card has completed or failed.
    fn land(&mut self, rank: usize, plan: &[Dispatch]) -> io::Result<()>;
    /// Words of each card's results in host memory. Every nonempty span requires an idle card.
    fn results(&mut self, spans: &[Range<usize>]) -> io::Result<Vec<&[f32]>>;
}

/// What a step reads and does not change.
#[derive(Clone, Copy)]
pub(super) struct Model<'a> {
    pub(super) layers: &'a [TargetLayer],
    pub(super) vectors: &'a [Vectors],
    pub(super) embedding: &'a EmbeddingRows,
    pub(super) lone: &'a Lone,
}

/// Runs `token` at `position` of a seat of `positions` and answers its vocabulary row. The cards are idle when this
/// returns, also behind an error. After an error the layers hold different prefixes, so the caller fences the seat.
///
/// # Errors
///
/// A card's refusal or failure, or a value that is no number.
pub(super) fn step<C: Cards>(
    cards: &mut C,
    model: Model<'_>,
    token: u32,
    seat: (usize, usize),
) -> io::Result<Vec<f32>> {
    let mut walk = Walk {
        cards,
        flights: model.lone.desks.iter().map(|_| None).collect(),
        model,
        seat,
    };
    let mut outcome = walk.token(token);
    for rank in 0..walk.flights.len() {
        let landed = walk.idle(rank);
        outcome = outcome.and_then(|row| landed.map(|()| row));
    }
    outcome
}

/// The picks of a step, over the cards that hold them.
struct Picked {
    weights: [f32; GATES],
    latent: Vec<f32>,
    /// The card of each gate's expert, and its place among that card's results.
    places: [(usize, usize); GATES],
    counts: Vec<usize>,
    /// The plans not yet sent.
    plans: Vec<Option<Vec<Dispatch>>>,
}

/// The residual reads and writes of one layer, or of the readout behind the last one.
struct Residual<'a> {
    vectors: &'a [Vectors],
    id: usize,
}

impl Residual<'_> {
    fn read(&self, streams: &[Row; 3], mix: &str, gain: &str) -> io::Result<Row> {
        let mix = vector(self.vectors, self.id, mix, 3)?;
        let gain = vector(self.vectors, self.id, gain, STREAM_WORDS)?;
        read_streams(streams.each_ref().map(|row| row.as_slice()), mix, gain)
            .ok_or_else(|| refused("a residual row is no number"))
    }
    fn write(&self, streams: &mut [Row; 3], mix: &str, gain: &str, row: &[f32]) -> io::Result<()> {
        let mix = vector(self.vectors, self.id, mix, 9)?;
        let gain = vector(self.vectors, self.id, gain, 3)?;
        *streams = write_streams(streams.each_ref().map(|row| row.as_slice()), mix, gain, row)
            .ok_or_else(|| refused("a residual row is no number"))?;
        Ok(())
    }
}

struct Walk<'a, 'c, C: Cards> {
    cards: &'c mut C,
    model: Model<'a>,
    /// The plan in flight on each card.
    flights: Vec<Option<Cow<'a, [Dispatch]>>>,
    /// The token's position, and the seat's window.
    seat: (usize, usize),
}

impl<'a, C: Cards> Walk<'a, '_, C> {
    /// Waits for the plan in flight on a card, if there is one.
    fn idle(&mut self, rank: usize) -> io::Result<()> {
        match self.flights.get_mut(rank).and_then(Option::take) {
            Some(plan) => self.cards.land(rank, &plan),
            None => Ok(()),
        }
    }
    /// Submits a plan with its input rows, once the card is idle.
    fn send(
        &mut self,
        rank: usize,
        rows: &[(usize, &[f32])],
        plan: impl Into<Cow<'a, [Dispatch]>>,
    ) -> io::Result<()> {
        self.idle(rank)?;
        for &(word, row) in rows {
            self.cards.write(rank, word, row)?;
        }
        let plan = plan.into();
        self.cards.submit(rank, &plan)?;
        self.flights[rank] = Some(plan);
        Ok(())
    }
    /// The words of a result whose plan has completed, all of them numbers.
    fn row(&mut self, rank: usize, first: usize, words: usize) -> io::Result<&[f32]> {
        let mut spans = vec![0..0; self.flights.len()];
        self.idle(rank)?;
        spans[rank] = first..first + words;
        let row = self.cards.results(&spans)?.swap_remove(rank);
        if row.len() != words || !finite(row) {
            return Err(refused(NO_NUMBER));
        }
        Ok(row)
    }

    fn token(&mut self, token: u32) -> io::Result<Vec<f32>> {
        let Model {
            layers,
            vectors,
            lone,
            ..
        } = self.model;
        for (rank, records) in lone.records.iter().enumerate() {
            self.cards.record(rank, records)?;
        }
        let mut streams = [self.embedding(token)?; 3];
        for (id, (layer, turn)) in layers.iter().zip(&lone.turns).enumerate() {
            let residual = Residual { vectors, id };
            // The experts' shortcut is read here: the attention's update must not reach it.
            let routed = match &layer.forward {
                Forward::Routed(routed) => {
                    let gain = "ffn_pre_exp_norm.weight";
                    let shortcut = residual.read(&streams, "hc_moe_read.weight", gain)?;
                    Some((routed.as_ref(), shortcut))
                }
                _ => None,
            };
            let x = residual.read(&streams, "hc_attn_read.weight", "attn_norm.weight")?;
            let mut rows = vec![(ROW, x.as_slice())];
            if let Some((_, shortcut)) = &routed {
                rows.push((SHORTCUT, shortcut));
            }
            let routed = routed.as_ref().map(|&(layer, _)| layer);
            let (update, mut picked) = match (&turn.front, &layer.attention) {
                (Front::Recurrent(turn), TokenMixer::Recurrent(layer)) => {
                    self.recurrent(turn, layer, &rows, routed)?
                }
                (Front::Sparse(turn), TokenMixer::Sparse(layer)) => {
                    self.sparse(turn, layer, &rows, routed)?
                }
                _ => return Err(refused("an attention with another one's packets")),
            };
            if let Some(picked) = &mut picked {
                for rank in 0..self.flights.len() {
                    self.experts(picked, rank)?;
                }
            }
            let (mix, gain) = ("hc_attn_mix.weight", "hc_attn_write.weight");
            residual.write(&mut streams, mix, gain, &update)?;
            let read = |streams: &[Row; 3]| {
                residual.read(streams, "hc_ffn_read.weight", "ffn_norm.weight")
            };
            let update = match (&turn.rear, routed.zip(picked)) {
                (Rear::None, None) => continue,
                (Rear::Dense(plan), None) => {
                    self.send(0, &[(PAIR, &read(&streams)?)], plan)?;
                    self.idle(0)?;
                    self.row(0, PAIRED, STREAM_WORDS)?.to_vec()
                }
                (Rear::Routed(shared, widen), Some((layer, picked))) => {
                    self.routed((shared, widen), layer, &read(&streams)?, &picked)?
                }
                _ => return Err(refused("a feed-forward with another one's packets")),
            };
            let (mix, gain) = ("hc_ffn_mix.weight", "hc_ffn_write.weight");
            residual.write(&mut streams, mix, gain, &update)?;
        }
        let id = NANO.layers;
        let hidden =
            Residual { vectors, id }.read(&streams, "hc_head_read.weight", "output_norm.weight")?;
        for part in &lone.readout {
            self.send(part.rank, &[(HIDDEN, &hidden)], &part.plan)?;
        }
        let mut logits = Vec::with_capacity(NANO.vocabulary);
        for part in &lone.readout {
            self.idle(part.rank)?;
            logits.extend_from_slice(self.row(part.rank, LOGITS, part.words)?);
        }
        Ok(logits)
    }

    /// The token's embedding. The first card copies the stored row to the host, which reads card memory itself at tens
    /// of megabytes a second.
    fn embedding(&mut self, token: u32) -> io::Result<Row> {
        let EmbeddingRows {
            address,
            stride,
            decoder,
        } = self.model.embedding;
        let desk = self.model.lone.desks[0];
        let quads = stride.div_ceil(16);
        if quads * 4 > STORED_WORDS {
            return Err(refused("a stored embedding past its words"));
        }
        let from = address + u64::from(token) * *stride as u64;
        let copy = copied_quads(desk.host(STORED), from, quads)?;
        self.send(0, &[], desk.closed(vec![vec![copy]])?)?;
        self.idle(0)?;
        // The words are stored bits, not numbers yet.
        let mut spans = vec![0..0; self.flights.len()];
        spans[0] = STORED..STORED + quads * 4;
        let stored = self.cards.results(&spans)?.swap_remove(0);
        let bytes = stored.iter().flat_map(|word| word.to_bits().to_le_bytes());
        let bytes = bytes.take(*stride).collect::<Vec<_>>();
        let mut row = [0.; STREAM_WORDS];
        decoder
            .decode(&bytes, &mut row)
            .ok_or_else(|| refused("a token embedding is no number"))?;
        Ok(row)
    }

    /// Reads the router's answer and builds each card's experts: all ups, then all downs.
    fn pick(&mut self, layer: &ExpertLayer) -> io::Result<Picked> {
        let Model { lone, .. } = self.model;
        let desks = &lone.desks;
        let row = self.row(0, ROUTED, NEMOCHONK_EXPERTS + LATENT_WORDS)?;
        let (scores, latent) = row.split_at(NEMOCHONK_EXPERTS);
        let (experts, weights) = expert_route(scores, &layer.bias)
            .ok_or_else(|| refused("a row without its experts"))?;
        let latent = latent.to_vec();
        let mut stages = vec![[Vec::new(), Vec::new()]; desks.len()];
        let mut places = [(0, 0); GATES];
        for (place, expert) in places.iter_mut().zip(experts) {
            let astray = || refused("an expert on no card");
            let pair = layer.experts.get(expert).ok_or_else(astray)?;
            let rank = pair.up.rank;
            let (desk, [ups, downs]) = desks
                .get(rank)
                .zip(stages.get_mut(rank))
                .ok_or_else(astray)?;
            let slot = ups.len();
            let output = desk.host(PICKS + slot * LATENT_WORDS);
            let [up, down] = desk.pair(pair, desk.input(LATENT), slot * PAIR_WORDS, output)?;
            ups.push(up);
            downs.push(down);
            *place = (rank, slot);
        }
        let counts = stages.iter().map(|[ups, _]| ups.len()).collect();
        let plans = desks.iter().zip(stages).map(|(desk, stages)| {
            let any = !stages[0].is_empty();
            any.then(|| desk.closed(stages.into())).transpose()
        });
        Ok(Picked {
            weights,
            latent,
            places,
            counts,
            plans: plans.collect::<io::Result<_>>()?,
        })
    }
    /// Starts a card's experts, if it has any that have not started.
    fn experts(&mut self, picked: &mut Picked, rank: usize) -> io::Result<()> {
        match picked.plans.get_mut(rank).and_then(Option::take) {
            Some(plan) => self.send(rank, &[(LATENT, &picked.latent)], plan),
            None => Ok(()),
        }
    }

    /// The recurrent attention, and the picks behind the router that ran beside it. `rows` are the first card's inputs,
    /// the residual row first.
    fn recurrent(
        &mut self,
        turn: &'a RecurrentTurn,
        layer: &RecurrentLayer,
        rows: &[(usize, &[f32])],
        routed: Option<&ExpertLayer>,
    ) -> io::Result<(Vec<f32>, Option<Picked>)> {
        let &[(_, x), ..] = rows else {
            return Err(refused("an attention over no row"));
        };
        let mut first = rows;
        if let Some(early) = &turn.early {
            self.send(0, rows, early)?;
            first = &[];
        }
        // Beside the early products, where there are any.
        let exponents = layer.decays.exponents(x);
        for (rank, (plan, home)) in turn.steps.iter().zip(&layer.homes).enumerate() {
            self.idle(rank)?;
            let rates = HeadPlanes::of(&home.heads).rates.first;
            self.cards
                .plane(rank, rates, &exponents[home.heads.clone()])?;
            self.send(rank, if rank == 0 { first } else { &rows[..1] }, plan)?;
        }
        if let (Some(output), Some(near)) = (&turn.output, layer.homes.first()) {
            self.idle(0)?;
            let normed = HeadPlanes::of(&near.heads).normed.first;
            for (rank, home) in layer.homes.iter().enumerate().skip(1) {
                self.idle(rank)?;
                let words = home.heads.len() * HEAD_WORDS;
                let row = self.row(rank, NORMED, words)?.to_vec();
                self.cards
                    .plane(0, normed + home.heads.start * HEAD_WORDS, &row)?;
            }
            self.send(0, &[], output)?;
        } else if turn.early.is_none() {
            // One plan holds the router and the whole attention.
            self.idle(0)?;
        }
        let picked = self.ahead(routed)?;
        self.idle(0)?;
        Ok((self.row(0, ANSWER, STREAM_WORDS)?.to_vec(), picked))
    }

    /// The picks behind the router's answer, with the experts of every other card started. Those cards have nothing
    /// left to do for the attention.
    fn ahead(&mut self, routed: Option<&ExpertLayer>) -> io::Result<Option<Picked>> {
        let Some(layer) = routed else {
            return Ok(None);
        };
        let mut picked = self.pick(layer)?;
        for rank in 1..self.flights.len() {
            self.experts(&mut picked, rank)?;
        }
        Ok(Some(picked))
    }

    /// The sparse attention: the position is stored, then each card reads its part of the positions up to it.
    fn sparse(
        &mut self,
        [front, output]: &'a [Vec<Dispatch>; 2],
        layer: &SparseLayer,
        rows: &[(usize, &[f32])],
        routed: Option<&ExpertLayer>,
    ) -> io::Result<(Vec<f32>, Option<Picked>)> {
        let ranks = self.flights.len();
        self.send(0, rows, front)?;
        self.idle(0)?;
        let projected = self.row(0, ANSWER, PROJECTED)?;
        let (query, rest) = projected.split_at(QUERY_WORDS);
        let codes = layer
            .norm
            .stored_row(&rest[..256], &rest[256..512], &rest[512..])
            .ok_or_else(|| refused("a cache row is no number"))?;
        let query = query.to_vec();
        let (position, positions) = self.seat;
        let (owner, local) =
            target_sparse_row(layer.id, position, positions, ranks).map_err(other)?;
        self.idle(owner)?;
        self.cards.store(owner, local, &codes)?;
        let visible = position + 1;
        let mut spans = Vec::with_capacity(ranks);
        for rank in 0..ranks {
            let words = partial_words(rank, ranks, visible);
            spans.push(PARTIALS..PARTIALS + words);
            if words == 0 {
                continue;
            }
            let home = layer.homes.get(rank).copied().flatten();
            let home = home.ok_or_else(|| refused("a position on no card"))?;
            let desk = self.model.lone.desks[rank];
            let buffers = BlockBuffers {
                results: past(desk.buffers.results, PARTIALS),
                ..desk.buffers
            };
            let stage = partial_stage((rank, ranks), buffers, home, &[(visible, 0)])?;
            let plan = landed(vec![stage], desk.host(PARTIALS), buffers.results, words)?;
            self.send(rank, &[(QUERY_AT, &query)], plan)?;
        }
        // Finish each result buffer before borrowing the partials. Start
        // experts on the other cards as soon as the fold releases the rows.
        for rank in 0..ranks {
            self.idle(rank)?;
        }
        let raw = self.cards.results(&spans)?;
        let parts = raw.iter().enumerate();
        let parts = parts.map(|(rank, &raw)| (slice_positions(visible, rank, ranks), raw));
        let mut heads = vec![0.; QUERY_WORDS];
        fold_row(&parts.collect::<Vec<_>>(), &mut heads)
            .ok_or_else(|| refused("the attention partials are malformed"))?;
        let picked = self.ahead(routed)?;
        self.send(0, &[(HEADS, &heads)], output)?;
        self.idle(0)?;
        Ok((self.row(0, ANSWER, STREAM_WORDS)?.to_vec(), picked))
    }

    /// The routed feed-forward behind its started experts. The picks are reduced in gate order, whichever cards ran
    /// them.
    fn routed(
        &mut self,
        (shared, widen): (&'a [Vec<Dispatch>], &'a [Dispatch]),
        layer: &ExpertLayer,
        y: &[f32],
        picked: &Picked,
    ) -> io::Result<Vec<f32>> {
        let cards = self.flights.len();
        // The first card starts its experts last. Every card's copy of the pair gives the same bits.
        let load = |rank: usize| match rank {
            0 => (picked.counts[0] + LEAD, 1),
            _ => (picked.counts[rank], 0),
        };
        let paired = (0..cards).min_by_key(|&rank| load(rank)).unwrap_or(0);
        self.send(paired, &[(PAIR, y)], shared[paired].as_slice())?;
        for rank in 0..cards {
            self.idle(rank)?;
        }
        let spans = picked.counts.iter();
        let spans = spans.map(|&count| PICKS..PICKS + count * LATENT_WORDS);
        let raw = self.cards.results(&spans.collect::<Vec<_>>())?;
        let mut ordered: [&[f32]; GATES] = [&[]; GATES];
        for (row, &(rank, slot)) in ordered.iter_mut().zip(&picked.places) {
            *row = raw[rank]
                .get(slot * LATENT_WORDS..(slot + 1) * LATENT_WORDS)
                .filter(|row| finite(row))
                .ok_or_else(|| refused(NO_NUMBER))?;
        }
        let latent = normalized_latent(&picked.weights, &ordered, &layer.gain)
            .ok_or_else(|| refused(NO_NUMBER))?;
        self.send(0, &[(REDUCED, &latent)], widen)?;
        self.idle(paired)?;
        let mut sum = self.row(paired, PAIRED, STREAM_WORDS)?.to_vec();
        self.idle(0)?;
        for (sum, y) in sum.iter_mut().zip(self.row(0, WIDE, STREAM_WORDS)?) {
            *sum += y;
        }
        if !finite(&sum) {
            return Err(refused("a routed block does not reduce"));
        }
        Ok(sum)
    }
}
