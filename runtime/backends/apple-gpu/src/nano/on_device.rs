// =============================================================================
// File: nano/on_device.rs
// Description: A NemoChonk Nano pass with no turn of the host: the routes, the picks and the attention are taken on the
//              device, a prompt's rows multiplied on the matrix units and a decode row's by the exact products.
// Example: let seconds = passes.run(device, &parts, arena, held, asked, RowKind::Prompt)?;
// =============================================================================

//! A block has two lanes, its attention with the shared branch behind it and its routed experts, which share no slot but
//! the status word. Their steps run side by side: a barrier stands between two steps, none inside one. Every write of the
//! streams reads the rows of the operations behind it, the next block's among them.
//!
//! A prompt's matrices read FP16 rows on the units ([`super::units`]), a decode row's `f32` rows as the exact pass's do;
//! the head keeps the exact product for both, and the recurrence the exact pass's kernels. The streams, the routes and
//! the sparse attention are `f32` ([`super::turns`]), where the exact pass adds a row's energy channel by channel and
//! takes routes and attention on the host, the attention in binary64.
//!
//! Nobody reads what a prompt's rows but the last leave behind the last block, so its attention answers for that row
//! alone, and for none where no logits are asked.

use std::collections::VecDeque;

use crate::device::{
    BatchSet, MetalBatch, MetalBuffer, MetalDevice, MetalDispatch, MetalView, MetalViewMut,
};
use crate::error::MetalError;
use crate::nano_price::{
    BLOCKS, LIMIT, NORM_BYTES, PROMPT_ROWS, RECURRENT_BLOCKS, RECURRENT_HEADS, ROUTE_PICKS,
    SPARSE_BLOCKS, STEP_ROWS, TILE_JOBS, extents, wide, wide_bytes,
};
use crate::refusal::AppleRefusal;

use super::pass::{
    ATTENTION_READ, ATTENTION_WRITE, Asked, EXPERT_READ, FEED_READ, FEED_WRITE, NanoHeld, Parts,
    Stop, site, watched,
};
use super::plan::{
    NanoAttention, NanoBranch, NanoFeed, NanoPlace, NanoPlan, Recurrent, RoutedFeed, Sparse,
    StreamsRead, StreamsWrite,
};
use super::products::{Inputs, NanoTiles, Run};
use super::turns::{Advanced, NanoTurns, PassSpan, ResidualReading, RowKind, listed};
use super::units::{NanoUnits, UnitAnswer, UnitMatrix, tiles_of};

/// Where a seat's buffers stand in the pass's set, behind the pass's own: a matrix and a history for every recurrent
/// block, then its extents.
const STATE_AT: usize = wide::COUNT;
const EXTENTS_AT: usize = STATE_AT + 2 * RECURRENT_BLOCKS;
/// Blocks of a command buffer, but for the first: the device starts on that one while the host encodes the rest.
const COMMITTED: usize = 8;

/// One dispatch, built as it is encoded.
type Build<'s> =
    Box<dyn for<'c> FnOnce(BatchSet<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's>;

fn build<'s, F>(dispatch: F) -> Build<'s>
where
    F: for<'c> FnOnce(BatchSet<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's,
{
    Box::new(dispatch)
}

/// The seat's first `held` extents in the pass's set.
fn places(held: usize) -> Vec<usize> {
    (EXTENTS_AT..EXTENTS_AT + held).collect()
}

/// Consecutive rows of a pass.
#[derive(Clone, Copy)]
struct Rows {
    first: usize,
    count: usize,
}

/// An update of the streams, or two whose sum is one: their slots, and where their rows begin there.
struct Wrote {
    residual: StreamsWrite,
    slots: Vec<usize>,
    first: usize,
    site: u32,
}

/// Steps in order. What a step holds may run beside one another.
type Lane<'s> = VecDeque<Vec<Build<'s>>>;

/// The most rows of a pass, a divisor of [`PROMPT_ROWS`].
pub(super) const fn most_rows(kind: RowKind) -> usize {
    match kind {
        RowKind::Prompt => PROMPT_ROWS,
        RowKind::Decode => STEP_ROWS,
    }
}

struct Kernels {
    units: NanoUnits,
    turns: NanoTurns,
    /// The gain, then the bias, of every sparse block's index query norm.
    norms: MetalBuffer,
}

/// The passes of one load, their kernels and their slots ([`wide`]).
pub(super) struct NanoOnDevice {
    kernels: Kernels,
    room: Vec<MetalBuffer>,
}

/// One pass as its dispatches see it.
#[derive(Clone, Copy)]
struct Pass<'s> {
    own: &'s Kernels,
    parts: &'s Parts,
    arena: &'s MetalBuffer,
    span: PassSpan,
    kind: RowKind,
    head: bool,
}

/// A row an operation reads from the streams: its slot and its site.
type Asking = (StreamsRead, usize, u32);

impl<'s> Pass<'s> {
    const fn rows(self) -> Rows {
        Rows {
            first: 0,
            count: self.span.rows,
        }
    }

    /// A matrix as the units read it.
    fn stored(self, part: NanoPlace) -> UnitMatrix<'s> {
        UnitMatrix {
            part,
            arena: self.arena,
            book: self.parts.tiles.book(part.code),
        }
    }

    /// A block's matrix times every row of `x`.
    fn matrix(self, part: NanoPlace, slots: [usize; 2], answer: UnitAnswer) -> Vec<Build<'s>> {
        self.matrix_of(part, slots, answer, self.rows())
    }

    /// A block's matrix times some rows of `x`, answered where they lie: FP16 ones on the units, or a decode pass's `f32`
    /// ones, which it keeps in the slots of a prompt's.
    fn matrix_of(
        self,
        part: NanoPlace,
        [x, y]: [usize; 2],
        answer: UnitAnswer,
        rows: Rows,
    ) -> Vec<Build<'s>> {
        if self.kind == RowKind::Decode {
            return vec![self.product(part, [x, y], answer, rows)];
        }
        tiles_of(rows.count)
            .map(|(first, count, wide)| {
                let run = (rows.first + first, count, wide);
                build(move |set| {
                    let ([x], [y]) = set.slots([x], [y])?;
                    let own = self.stored(part);
                    let x = MetalView::new(x, 0, x.byte_len())?;
                    self.own.units.rows(own, (x, y), run, answer)
                })
            })
            .collect()
    }

    /// The exact product of some `f32` rows of `x`, answered in `f32` where they lie.
    fn product(
        self,
        part: NanoPlace,
        [x, y]: [usize; 2],
        answer: UnitAnswer,
        Rows { first, count }: Rows,
    ) -> Build<'s> {
        build(move |set| {
            let ([x], [y]) = set.slots([x], [y])?;
            let [read, written] = [part.width * 4, part.rows * 4];
            let sides = (
                MetalView::new(x, first * read, count * read)?,
                MetalViewMut::new(y, first * written, count * written)?,
            );
            let square = answer != UnitAnswer::Sums;
            self.parts
                .tiles
                .product(part, self.arena, sides, Inputs::Rows(count), square)
        })
    }

    /// Some rows of the streams advanced, where an update is given, and what is `asked` read from them, from the start of
    /// its slot on.
    fn advance(
        self,
        rows: Rows,
        wrote: Option<Wrote>,
        asked: Vec<Asking>,
        kind: RowKind,
    ) -> Build<'s> {
        build(move |set| {
            let updates = wrote.iter().flat_map(|own| own.slots.iter().copied());
            let updates = updates.collect::<Vec<_>>();
            let written = [wide::STREAMS, wide::STATUS].into_iter();
            let written = written.chain(asked.iter().map(|own| own.1));
            let (updates, written) = set.slots_listed(&updates, &written.collect::<Vec<_>>())?;
            let mut written = written.into_iter();
            let (Some(streams), Some(status)) = (written.next(), written.next()) else {
                unreachable!("a slot a name");
            };
            let readings = asked
                .into_iter()
                .zip(written)
                .map(|((reading, _, site), out)| {
                    Ok::<_, MetalError>(ResidualReading {
                        mix: reading.mix,
                        gain: reading.gain.view(self.arena)?,
                        out,
                        site,
                    })
                });
            let advanced = wrote.map(|own| Advanced {
                residual: own.residual,
                updates,
                first: own.first,
                site: own.site,
            });
            self.own.turns.advance(
                (rows.first, rows.count),
                streams,
                status,
                advanced,
                readings.collect::<Result<_, _>>()?,
                kind,
            )
        })
    }

    /// What `block` reads before its two lanes, or behind the last block the head's one row, as `f32`.
    fn asks(self, plan: &NanoPlan, block: usize) -> (Vec<Asking>, RowKind) {
        let Some(own) = plan.blocks.get(block) else {
            let head = (plan.head, wide::INPUT_HALF, site(BLOCKS, 0));
            return (vec![head], RowKind::Decode);
        };
        let mut asked = vec![(own.read, wide::INPUT_HALF, site(block, ATTENTION_READ))];
        if let Some(routed) = own.routed() {
            // the experts read the streams before the attention's update reaches them
            asked.push((routed.read, wide::SHORTCUT_HALF, site(block, EXPERT_READ)));
        }
        (asked, self.kind)
    }

    /// From INPUT_HALF to UPDATE through the recurrence, whose matrix and history are the `at`th; `asked` are the rows
    /// anybody reads the update of.
    fn recurrent(
        self,
        lane: &mut Lane<'s>,
        own: &'s Recurrent,
        at: usize,
        asked: Option<Rows>,
        site: u32,
    ) {
        let rows = self.span.rows;
        let [q, k, v, beta, alpha, gate] = own.project;
        let mut project = Vec::new();
        // the few rows of the rates' matrices go first: behind the others the device would wait for them alone
        for (part, out) in [
            (beta, wide::BETA),
            (alpha, wide::ALPHA),
            (k, wide::KEY),
            (v, wide::VALUE),
            (q, wide::QUERY_ROWS),
            (gate, wide::GATE),
        ] {
            project.extend(self.matrix(part, [wide::INPUT_HALF, out], UnitAnswer::Sums));
        }
        lane.push_back(project);
        let (matrix, history) = (STATE_AT + 2 * at, STATE_AT + 2 * at + 1);
        lane.push_back(vec![
            build(move |set| {
                let (inputs, [history, mixed]) = set.slots(
                    [wide::QUERY_ROWS, wide::KEY, wide::VALUE],
                    [history, wide::MIXED],
                )?;
                let weights = own.convolution.view(self.arena)?;
                self.parts
                    .rows
                    .convolution(rows, inputs, weights, history, mixed)
            }),
            build(move |set| {
                let (inputs, [rates]) = set.slots([wide::ALPHA, wide::BETA], [wide::RATES])?;
                let sides = [own.bias.view(self.arena)?, own.decay.view(self.arena)?];
                self.parts.rows.rates(rows, inputs, sides, rates)
            }),
        ]);
        lane.push_back(vec![build(move |set| {
            let ([mixed, rates], [matrix, out]) =
                set.slots([wide::MIXED, wide::RATES], [matrix, wide::CORRECTED])?;
            let heads = RECURRENT_HEADS as u32;
            self.parts
                .delta
                .nano_delta_f32(rows as u32, heads, mixed, rates, matrix, out)
        })]);
        let Some(asked) = asked else { return };
        lane.push_back(vec![build(move |set| {
            let (inputs, [out, status]) = set.slots(
                [wide::CORRECTED, wide::GATE],
                [wide::ATTENDED_HALF, wide::STATUS],
            )?;
            let norm = own.norm.view(self.arena)?;
            let watch = (self.kind == RowKind::Prompt).then_some((status, site));
            self.parts.rows.gate(rows, inputs, norm, out, watch)
        })]);
        let slots = [wide::ATTENDED_HALF, wide::UPDATE];
        lane.push_back(self.matrix_of(own.output, slots, UnitAnswer::Sums, asked));
    }

    /// From INPUT_HALF to UPDATE through sparse block `at`: the rows' codes join the seat's extents, and each row attends to
    /// the positions up to itself, past [`LIMIT`] to those its index picks.
    fn sparse(self, lane: &mut Lane<'s>, own: &'s Sparse, at: usize, site: u32) {
        let span = self.span;
        let listed = span.base >= LIMIT;
        let held = extents(span.end());
        let [q, k, v, index] = own.project;
        let mut project = Vec::new();
        let asked = listed.then_some((own.gate, wide::INDEX_GATE));
        let sides = [
            (q, wide::QUERY_ROWS),
            (k, wide::KEY),
            (v, wide::VALUE),
            (index, wide::INDEX),
        ];
        for (part, out) in sides.into_iter().chain(asked) {
            project.extend(self.matrix(part, [wide::INPUT_HALF, out], UnitAnswer::Sums));
        }
        if listed {
            project.push(build(move |set| {
                let ([input], [normed]) = set.slots([wide::INPUT_HALF], [wide::NORMED])?;
                let norms = (&self.own.norms, at);
                self.own
                    .turns
                    .norm(span.rows, input, norms, normed, self.kind)
            }));
        }
        lane.push_back(project);
        let mut store = vec![build(move |set| {
            let (sides, [extent, status]) = set.slots(
                [wide::KEY, wide::VALUE, wide::INDEX],
                [EXTENTS_AT + span.base / LIMIT, wide::STATUS],
            )?;
            let own = &own.key_norm;
            self.own
                .turns
                .cache(span, sides, (extent, at), own, status, site)
        })];
        if listed {
            let slots = [wide::NORMED, wide::INDEX_QUERY];
            store.extend(self.matrix(own.ask, slots, UnitAnswer::Sums));
        }
        lane.push_back(store);
        if listed {
            for wave in span.waves() {
                let first = wave.start;
                lane.push_back(
                    wave.clone()
                        .map(|extent| {
                            build(move |set| {
                                let ([stored, query, gate], [scores]) = set.slots(
                                    [EXTENTS_AT + extent, wide::INDEX_QUERY, wide::INDEX_GATE],
                                    [wide::SCORED],
                                )?;
                                self.own.turns.score(
                                    span,
                                    (stored, at),
                                    [query, gate],
                                    scores,
                                    extent,
                                    extent - first,
                                )
                            })
                        })
                        .collect(),
                );
                lane.push_back(vec![build(move |set| {
                    let ([], out) = set.slots([], [wide::SCORED, wide::PICKED, wide::STATUS])?;
                    self.own.turns.pick(span, &wave, out, site)
                })]);
            }
        }
        match self.kind {
            RowKind::Prompt => lane.push_back(vec![build(move |set| {
                let (sides, out, stored) = set.slots_and_places(
                    [wide::QUERY_ROWS, wide::PICKED],
                    [wide::ATTENDED_HALF, wide::STATUS],
                    &places(held),
                )?;
                let turns = &self.own.turns;
                turns.attend(span, sides, (stored, at), listed, out, site)
            })]),
            RowKind::Decode => lane.extend([
                vec![build(move |set| {
                    let (sides, [scores], stored) = set.slots_and_places(
                        [wide::QUERY_ROWS, wide::PICKED],
                        [wide::WEIGHED],
                        &places(held),
                    )?;
                    let turns = &self.own.turns;
                    turns.weigh(span, sides, (stored, at), listed, scores)
                })],
                vec![build(move |set| {
                    let (sides, [sums], stored) = set.slots_and_places(
                        [wide::WEIGHED, wide::PICKED],
                        [wide::GATHERED],
                        &places(held),
                    )?;
                    let turns = &self.own.turns;
                    turns.gather(span, sides, (stored, at), listed, sums)
                })],
                vec![build(move |set| {
                    let ([sums], out) =
                        set.slots([wide::GATHERED], [wide::ATTENDED_HALF, wide::STATUS])?;
                    self.own.turns.join(span, sums, out, site)
                })],
            ]),
        }
        lane.push_back(self.matrix(
            own.output,
            [wide::ATTENDED_HALF, wide::UPDATE],
            UnitAnswer::Sums,
        ));
    }

    /// The jobs of one expert bank, `down` the second: listed by the device in tiles of [`TILE_JOBS`], or a decode row's, a
    /// tile each.
    fn jobs(self, banks: [NanoPlace; 2], down: bool) -> Vec<Build<'s>> {
        let part = banks[usize::from(down)];
        let jobs = self.span.rows * ROUTE_PICKS;
        if self.kind == RowKind::Decode {
            // a slot's input is its row's, then its own
            let ([x, y], picks) = if down {
                ([wide::EXPERT_UP_HALF, wide::EXPERT_DOWN], 1)
            } else {
                ([wide::LATENT, wide::EXPERT_UP_HALF], ROUTE_PICKS)
            };
            return vec![build(move |set| {
                let ([x, list], [y]) = set.slots([x, wide::TILES], [y])?;
                let bytes = y.byte_len();
                let sides = (
                    MetalView::new(x, 0, x.byte_len())?,
                    MetalViewMut::new(y, 0, bytes)?,
                );
                let from = Inputs::Jobs {
                    list,
                    run: Run::single(jobs),
                    picks,
                    slots: jobs,
                };
                self.parts
                    .tiles
                    .product(part, self.arena, sides, from, !down)
            })];
        }
        let ([x, y], answer) = if down {
            ([wide::EXPERT_UP_HALF, wide::EXPERT_DOWN], UnitAnswer::Sums)
        } else {
            let answer = UnitAnswer::read_by(banks[1]);
            ([wide::JOBS_HALF, wide::EXPERT_UP_HALF], answer)
        };
        (0..TILE_JOBS.len())
            .map(|height| {
                build(move |set| {
                    let ([x, tiles, grids], [y]) = set.slots([x, wide::TILES, wide::GRIDS], [y])?;
                    let (first, grid) = listed(down, height);
                    let tiles = (tiles, first, height);
                    let own = self.stored(part);
                    self.own
                        .units
                        .jobs(own, (x, y), tiles, (grids, grid), jobs, answer)
                })
            })
            .collect()
    }

    /// **The routed experts, from SHORTCUT_HALF to EXPANDED.**
    fn experts(self, lane: &mut Lane<'s>, own: &'s RoutedFeed, site: u32) {
        let rows = self.span.rows;
        let sides = [(own.reduce, wide::LATENT), (own.router, wide::ROUTER)];
        let asked = sides.into_iter().flat_map(|(part, out)| {
            self.matrix(part, [wide::SHORTCUT_HALF, out], UnitAnswer::Sums)
        });
        lane.push_back(asked.collect());
        let named = match self.kind {
            RowKind::Prompt => wide::ORDER,
            RowKind::Decode => wide::TILES,
        };
        lane.push_back(vec![build(move |set| {
            let out = [named, wide::WEIGHTS, wide::COUNTS, wide::STATUS];
            let ([scores], out) = set.slots([wide::ROUTER], out)?;
            let turns = &self.own.turns;
            turns.route(rows, scores, out, &own.bias, site, self.kind)
        })]);
        if self.kind == RowKind::Prompt {
            lane.push_back(vec![build(move |set| {
                let out = [wide::STARTS, wide::TILES, wide::GRIDS];
                let ([counts], out) = set.slots([wide::COUNTS], out)?;
                self.own.turns.start(counts, out, own.experts)
            })]);
            lane.push_back(vec![build(move |set| {
                let (from, out) = set.slots(
                    [wide::ORDER, wide::STARTS, wide::LATENT],
                    [wide::COUNTS, wide::JOBS_HALF, wide::PLACES, wide::STATUS],
                )?;
                self.own.turns.lay(rows, from, out, own.experts[0], site)
            })]);
        }
        lane.push_back(self.jobs(own.experts, false));
        lane.push_back(self.jobs(own.experts, true));
        lane.push_back(vec![build(move |set| {
            let gain = own.gain.view(self.arena)?;
            let ([reduced, weights, places], out) = set.slots(
                [wide::EXPERT_DOWN, wide::WEIGHTS, wide::PLACES],
                [wide::MERGED_HALF, wide::STATUS],
            )?;
            let answers = [reduced, weights];
            self.own
                .turns
                .merge(rows, answers, places, gain, out, site, self.kind)
        })]);
        lane.push_back(self.matrix(
            own.expand,
            [wide::MERGED_HALF, wide::EXPANDED],
            UnitAnswer::Sums,
        ));
    }

    /// The two lanes of a block, and the write behind both, which reads the next block's rows.
    fn block(
        self,
        plan: &'s NanoPlan,
        block: usize,
        (recurrent, sparse): (usize, usize),
    ) -> ([Lane<'s>; 2], Option<Build<'s>>) {
        let own = &plan.blocks[block];
        let (mut lane, mut beside) = (Lane::new(), Lane::new());
        // of the last block one row is read, or none
        let last = Rows {
            first: self.span.rows - 1,
            count: 1,
        };
        let asked = match (block + 1 == BLOCKS, self.head) {
            (false, _) => Some(self.rows()),
            (true, head) => head.then_some(last),
        };
        if let Some(routed) = own.routed() {
            self.experts(&mut beside, routed, site(block, EXPERT_READ));
        }
        let reading = site(block, ATTENTION_READ);
        match &own.attention {
            NanoAttention::Recurrent(own) => {
                self.recurrent(&mut lane, own, recurrent, asked, reading);
            }
            NanoAttention::Sparse(own) => self.sparse(&mut lane, own, sparse, reading),
        }
        let Some(asked) = asked else {
            return ([lane, beside], None);
        };
        let wrote = Wrote {
            residual: own.write,
            slots: vec![wide::UPDATE],
            first: asked.first,
            site: site(block, ATTENTION_WRITE),
        };
        let (behind, kind) = self.asks(plan, block + 1);
        let Some(feed) = &own.feed else {
            lane.push_back(vec![self.advance(asked, Some(wrote), behind, kind)]);
            return ([lane, beside], None);
        };
        let reading = (feed.read, wide::FEED_HALF, site(block, FEED_READ));
        lane.push_back(vec![self.advance(
            asked,
            Some(wrote),
            vec![reading],
            self.kind,
        )]);
        let slots = self.feed(&mut lane, feed, asked.count);
        let wrote = Wrote {
            residual: feed.write,
            slots,
            first: 0,
            site: site(block, FEED_WRITE),
        };
        let last = self.advance(asked, Some(wrote), behind, kind);
        ([lane, beside], Some(last))
    }

    /// The first `count` rows of FEED_HALF through a block's branch, and the slots whose sum is its update.
    fn feed(self, lane: &mut Lane<'s>, feed: &'s NanoFeed, count: usize) -> Vec<usize> {
        // a dense branch has no experts, and borrows their slot
        let ([up, down], between, slots) = match &feed.branch {
            NanoBranch::Dense(own) => (*own, wide::EXPERT_UP_HALF, vec![wide::SHARED]),
            NanoBranch::Routed(own) => (
                own.shared,
                wide::SHARED_UP_HALF,
                vec![wide::SHARED, wide::EXPANDED],
            ),
        };
        let rows = Rows { first: 0, count };
        let sides = [wide::FEED_HALF, between];
        lane.push_back(self.matrix_of(up, sides, UnitAnswer::Activations, rows));
        let sides = [between, wide::SHARED];
        lane.push_back(self.matrix_of(down, sides, UnitAnswer::Sums, rows));
        slots
    }

    /// The logits of the last row, which INPUT_HALF begins with.
    fn logits(self, plan: &'s NanoPlan) -> Build<'s> {
        let slots = [wide::INPUT_HALF, wide::LOGITS];
        let one = Rows { first: 0, count: 1 };
        self.product(plan.output, slots, UnitAnswer::Sums, one)
    }
}

impl NanoOnDevice {
    /// **Compiles the passes and holds the units to their definition**, with the slots of [`PROMPT_ROWS`] rows.
    ///
    /// # Errors
    ///
    /// A device without the matrix units, or one that adds in another order.
    pub(super) fn compile(
        device: &MetalDevice,
        plan: &NanoPlan,
        tiles: &NanoTiles,
    ) -> Result<Self, MetalError> {
        // the head's product is the exact one
        let parts = plan.matrices().into_iter();
        let parts = parts.filter(|(part, _)| *part != plan.output);
        let units = NanoUnits::compile(device, parts, &UnitAnswer::TEXT, tiles)?;
        let mut norms = device.allocate(NORM_BYTES)?;
        let sparse = plan
            .blocks
            .iter()
            .filter_map(|block| match &block.attention {
                NanoAttention::Sparse(own) => Some(&own.query_norm),
                NanoAttention::Recurrent(_) => None,
            });
        let values = sparse
            .flatten()
            .flatten()
            .map(|&value| (value as f32).to_bits());
        norms.write(&super::words(values))?;
        Ok(Self {
            kernels: Kernels {
                units,
                turns: NanoTurns::compile(device)?,
                norms,
            },
            room: (0..wide::COUNT)
                .map(|slot| device.allocate(wide_bytes(slot)))
                .collect::<Result<_, _>>()?,
        })
    }

    /// Where a pass's rows begin: their three streams.
    pub(super) fn streams(&mut self) -> &mut [u8] {
        self.room[wide::STREAMS].as_bytes_mut()
    }

    /// The logits the last pass left.
    pub(super) fn logits(&self) -> &[u8] {
        self.room[wide::LOGITS].as_bytes()
    }

    /// **Runs one pass** whose rows' streams lie in [`Self::streams`] already, as [`super::pass::run`] does.
    ///
    /// # Errors
    ///
    /// As there.
    pub(super) fn run(
        &mut self,
        device: &MetalDevice,
        parts: &Parts,
        arena: &MetalBuffer,
        held: NanoHeld<'_>,
        asked: Asked,
        kind: RowKind,
    ) -> Result<f64, Stop> {
        let span = PassSpan {
            base: asked.base,
            rows: asked.rows,
        };
        // a pass lies in one window of its rows, so in one extent, on one side of the index's limit
        if span.rows == 0
            || span.rows > most_rows(kind)
            || span.base / PROMPT_ROWS != (span.end() - 1) / PROMPT_ROWS
            || held.state.len() != RECURRENT_BLOCKS
            || held.extents.len() < extents(span.end())
        {
            return Err(Stop::Refused(AppleRefusal::OutOfRange));
        }
        let Self { kernels, room } = self;
        // the seat's buffers stand in the pass's set while it runs
        room.extend(held.state.drain(..).flatten());
        room.append(held.extents);
        let ended = watched(room, wide::STATUS, |room| {
            room[wide::COUNTS].as_bytes_mut().fill(0);
            let pass = Pass {
                own: kernels,
                parts,
                arena,
                span,
                kind,
                head: asked.head,
            };
            walk(device, pass, room)
        });
        held.extents.extend(room.drain(EXTENTS_AT..));
        let mut state = room.drain(STATE_AT..);
        while let (Some(matrix), Some(history)) = (state.next(), state.next()) {
            held.state.push([matrix, history]);
        }
        ended
    }
}

/// Encodes one step: a barrier, then what it holds. Under `apple-profile` nothing runs beside another dispatch, for a
/// kernel's time is its own there.
fn encode<'s>(
    batch: &mut MetalBatch<'s>,
    step: impl IntoIterator<Item = Build<'s>>,
) -> Result<(), MetalError> {
    let apart = crate::device::profiling();
    step.into_iter()
        .enumerate()
        .try_for_each(|(at, dispatch)| batch.encode_beside(at > 0 && !apart, dispatch))
}

/// The pass itself. An early return drops the batch, which commits and waits.
fn walk<'s>(
    device: &'s MetalDevice,
    pass: Pass<'s>,
    room: &'s mut [MetalBuffer],
) -> Result<f64, Stop> {
    let plan = &pass.parts.plan;
    let mut batch = device.batch_with(room, true)?;
    let (asked, kind) = pass.asks(plan, 0);
    encode(&mut batch, [pass.advance(pass.rows(), None, asked, kind)])?;
    let (mut recurrent, mut sparse) = (0, 0);
    for (block, own) in plan.blocks.iter().enumerate() {
        let ([mut lane, mut beside], last) = pass.block(plan, block, (recurrent, sparse));
        match own.attention {
            NanoAttention::Recurrent(_) => recurrent += 1,
            NanoAttention::Sparse(_) => sparse += 1,
        }
        while !lane.is_empty() || !beside.is_empty() {
            let mut step = lane.pop_front().unwrap_or_default();
            step.extend(beside.pop_front().unwrap_or_default());
            encode(&mut batch, step)?;
        }
        encode(&mut batch, last)?;
        if block % COMMITTED == 0 {
            batch.flush()?;
        }
    }
    if pass.head {
        encode(&mut batch, [pass.logits(plan)])?;
    }
    let (_, spans) = batch.finish_spans()?;
    Ok(spans.iter().sum())
}

const _: () =
    assert!(LIMIT.is_multiple_of(PROMPT_ROWS) && SPARSE_BLOCKS + RECURRENT_BLOCKS == BLOCKS);
