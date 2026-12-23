// =============================================================================
// File: nano/on_device.rs
// Description: A NemoChonk Nano pass with no turn of the host: the routes, the picks and the attention are taken on the
//              device, a prompt's rows multiplied on the matrix units and a decode row's by the exact products.
// Example: let seconds = passes.run(device, &parts, arena, held, asked, RowKind::Prompt)?;
// =============================================================================

//! A block has two lanes, its attention with the shared branch behind it and its routed experts, which share no slot but
//! the status word. Their steps run side by side: a barrier stands between two steps, none inside one.
//!
//! A prompt's matrices read FP16 rows on the units ([`super::units`]), a decode row's `f32` rows as the exact pass's do.
//! The router, the rates, the index and the head keep the exact products for both, and the streams, the norms and the
//! recurrence the exact pass's kernels. The routes and the sparse attention are `f32` ([`super::turns`]) where the exact
//! pass takes them on the host, the attention in binary64.

use std::collections::VecDeque;

use crate::device::{
    BatchSet, MetalBatch, MetalBuffer, MetalDevice, MetalDispatch, MetalView, MetalViewMut,
};
use crate::error::MetalError;
use crate::nano_price::{
    BLOCKS, LIMIT, MODEL_WIDTH, NORM_BYTES, PROMPT_ROWS, RECURRENT_BLOCKS, RECURRENT_HEADS,
    ROUTE_PICKS, SPARSE_BLOCKS, STEP_ROWS, VOCABULARY, extents, wide, wide_bytes,
};
use crate::refusal::AppleRefusal;

use super::pass::{
    ATTENTION_READ, ATTENTION_WRITE, Asked, EXPERT_READ, FEED_READ, FEED_WRITE, NanoHeld, Parts,
    Stop, site, watched,
};
use super::plan::{
    NanoAttention, NanoBranch, NanoPlace, NanoPlan, PlannedBlock, Recurrent, RoutedFeed, Sparse,
    StreamsRead, StreamsWrite,
};
use super::products::{Inputs, Run};
use super::turns::{GRIDS, NanoTurns, PassSpan, RowKind};
use super::units::{NanoUnits, UnitAnswer, tiles_of};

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
}

impl<'s> Pass<'s> {
    /// A block's matrix times the rows of `x`: FP16 ones on the units, or `f32` ones, which a decode pass keeps in the
    /// slots of a prompt's FP16 rows but where it has them already.
    fn matrix(self, part: NanoPlace, [x, y]: [usize; 2], answer: UnitAnswer) -> Vec<Build<'s>> {
        if self.kind == RowKind::Decode {
            let x = match x {
                wide::INPUT_HALF => wide::INPUT,
                wide::SHORTCUT_HALF => wide::SHORTCUT,
                other => other,
            };
            return vec![self.product(part, [x, y], answer)];
        }
        tiles_of(self.span.rows)
            .map(|run| {
                build(move |set| {
                    let ([x], [y]) = set.slots([x], [y])?;
                    self.own.units.rows(part, self.arena, (x, y), run, answer)
                })
            })
            .collect()
    }

    fn exact(self, part: NanoPlace, slots: [usize; 2]) -> Build<'s> {
        self.product(part, slots, UnitAnswer::Sums)
    }

    /// The exact product of the `f32` rows of `x`, answered in `f32`.
    fn product(self, part: NanoPlace, [x, y]: [usize; 2], answer: UnitAnswer) -> Build<'s> {
        build(move |set| {
            let ([x], [y]) = set.slots([x], [y])?;
            let bytes = y.byte_len();
            let sides = (
                MetalView::new(x, 0, x.byte_len())?,
                MetalViewMut::new(y, 0, bytes)?,
            );
            let (rows, square) = (
                Inputs::Rows(self.span.rows),
                answer == UnitAnswer::Activations,
            );
            self.parts
                .tiles
                .product(part, self.arena, sides, rows, square)
        })
    }

    /// The streams mixed into `out`, and into `half` in FP16 for the units.
    fn read(self, reading: StreamsRead, [out, half]: [usize; 2], site: u32) -> Build<'s> {
        build(move |set| {
            let ([streams], [out, half, status]) =
                set.slots([wide::STREAMS], [out, half, wide::STATUS])?;
            let gain = reading.gain.view(self.arena)?;
            let rows = self.span.rows;
            let half = (self.kind == RowKind::Prompt).then_some(half);
            self.parts
                .rows
                .read(rows, streams, reading.mix, gain, site, [out, status], half)
        })
    }

    fn write<const N: usize>(
        self,
        residual: StreamsWrite,
        updates: [usize; N],
        site: u32,
    ) -> Build<'s> {
        build(move |set| {
            let (updates, [streams, status]) = set.slots(updates, [wide::STREAMS, wide::STATUS])?;
            let rows = self.span.rows;
            self.parts
                .rows
                .write(rows, streams, &updates, residual, site, status)
        })
    }

    /// From INPUT to UPDATE through the recurrence, whose matrix and history are the `at`th.
    fn recurrent(self, lane: &mut Lane<'s>, own: &'s Recurrent, at: usize, site: u32) {
        let rows = self.span.rows;
        let [q, k, v, beta, alpha, gate] = own.project;
        let mut project = Vec::new();
        for (part, out) in [
            (k, wide::KEY),
            (v, wide::VALUE),
            (q, wide::QUERY),
            (gate, wide::GATE),
        ] {
            project.extend(self.matrix(part, [wide::INPUT_HALF, out], UnitAnswer::Sums));
        }
        project.push(self.exact(beta, [wide::INPUT, wide::BETA]));
        project.push(self.exact(alpha, [wide::INPUT, wide::ALPHA]));
        lane.push_back(project);
        let (matrix, history) = (STATE_AT + 2 * at, STATE_AT + 2 * at + 1);
        lane.push_back(vec![
            build(move |set| {
                let (inputs, [history, mixed]) = set.slots(
                    [wide::QUERY, wide::KEY, wide::VALUE],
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
        lane.push_back(vec![build(move |set| {
            let (inputs, [out, status]) = set.slots(
                [wide::CORRECTED, wide::GATE],
                [wide::ATTENDED_HALF, wide::STATUS],
            )?;
            let norm = own.norm.view(self.arena)?;
            let watch = (self.kind == RowKind::Prompt).then_some((status, site));
            self.parts.rows.gate(rows, inputs, norm, out, watch)
        })]);
        lane.push_back(self.matrix(
            own.output,
            [wide::ATTENDED_HALF, wide::UPDATE],
            UnitAnswer::Sums,
        ));
    }

    /// From INPUT to UPDATE through sparse block `at`: the rows' codes join the seat's extents, and each row attends to
    /// the positions up to itself, past [`LIMIT`] to those its index picks.
    fn sparse(self, lane: &mut Lane<'s>, own: &'s Sparse, at: usize, site: u32) {
        let span = self.span;
        let listed = span.base >= LIMIT;
        let held = extents(span.end());
        let [q, k, v, index] = own.project;
        let mut project = Vec::new();
        for (part, out) in [(q, wide::QUERY), (k, wide::KEY), (v, wide::VALUE)] {
            project.extend(self.matrix(part, [wide::INPUT_HALF, out], UnitAnswer::Sums));
        }
        project.push(self.exact(index, [wide::INPUT, wide::INDEX]));
        if listed {
            project.push(self.exact(own.gate, [wide::INPUT, wide::INDEX_GATE]));
            project.push(build(move |set| {
                let ([input], [normed]) = set.slots([wide::INPUT], [wide::NORMED])?;
                self.own
                    .turns
                    .norm(span.rows, input, (&self.own.norms, at), normed)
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
            store.push(self.exact(own.ask, [wide::NORMED, wide::INDEX_QUERY]));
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
                    [wide::QUERY, wide::PICKED],
                    [wide::ATTENDED_HALF, wide::STATUS],
                    &places(held),
                )?;
                let turns = &self.own.turns;
                turns.attend(span, sides, (stored, at), listed, out, site)
            })]),
            RowKind::Decode => lane.extend([
                vec![build(move |set| {
                    let (sides, [scores], stored) = set.slots_and_places(
                        [wide::QUERY, wide::PICKED],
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

    /// The jobs of one expert bank, `down` the second: listed by the device in tiles of both heights, or a decode row's, a
    /// tile each.
    fn jobs(self, part: NanoPlace, down: bool) -> Vec<Build<'s>> {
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
            (
                [wide::JOBS_HALF, wide::EXPERT_UP_HALF],
                UnitAnswer::Activations,
            )
        };
        [true, false]
            .into_iter()
            .map(|tall| {
                build(move |set| {
                    let ([x, tiles, grids], [y]) = set.slots([x, wide::TILES, wide::GRIDS], [y])?;
                    let grid = (grids, GRIDS[usize::from(down)][usize::from(!tall)]);
                    self.own
                        .units
                        .jobs(part, self.arena, (x, y), (tiles, tall), grid, jobs, answer)
                })
            })
            .collect()
    }

    /// **The routed experts, from SHORTCUT to EXPANDED.**
    fn experts(self, lane: &mut Lane<'s>, own: &'s RoutedFeed, site: u32) {
        let rows = self.span.rows;
        let mut asked = self.matrix(
            own.reduce,
            [wide::SHORTCUT_HALF, wide::LATENT],
            UnitAnswer::Sums,
        );
        asked.push(self.exact(own.router, [wide::SHORTCUT, wide::ROUTER]));
        lane.push_back(asked);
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
                self.own.turns.start(counts, out)
            })]);
            lane.push_back(vec![build(move |set| {
                let (from, out) = set.slots(
                    [wide::ORDER, wide::STARTS, wide::LATENT],
                    [wide::COUNTS, wide::JOBS_HALF, wide::PLACES, wide::STATUS],
                )?;
                self.own.turns.lay(rows, from, out, site)
            })]);
        }
        let [up, down] = own.experts;
        lane.push_back(self.jobs(up, false));
        lane.push_back(self.jobs(down, true));
        lane.push_back(vec![build(move |set| {
            let gain = own.gain.view(self.arena)?;
            if self.kind == RowKind::Decode {
                let (from, [merged]) =
                    set.slots([wide::EXPERT_DOWN, wide::WEIGHTS], [wide::MERGED_HALF])?;
                return self.parts.rows.latent(rows, from, gain, merged);
            }
            let (from, out) = set.slots(
                [wide::EXPERT_DOWN, wide::PLACES, wide::WEIGHTS],
                [wide::MERGED_HALF, wide::STATUS],
            )?;
            self.own.turns.merge(rows, from, gain, out, site)
        })]);
        lane.push_back(self.matrix(
            own.expand,
            [wide::MERGED_HALF, wide::EXPANDED],
            UnitAnswer::Sums,
        ));
    }

    /// The two lanes of a block, and the write behind both.
    fn block(
        self,
        block: usize,
        own: &'s PlannedBlock,
        (recurrent, sparse): (usize, usize),
    ) -> ([Lane<'s>; 2], Option<Build<'s>>) {
        let (mut lane, mut beside) = (Lane::new(), Lane::new());
        let [reading, routing, wrote] =
            [ATTENTION_READ, EXPERT_READ, ATTENTION_WRITE].map(|at| site(block, at));
        lane.push_back(vec![self.read(
            own.read,
            [wide::INPUT, wide::INPUT_HALF],
            reading,
        )]);
        if let Some(routed) = own.routed() {
            // the experts read the streams before the attention's update reaches them
            let slots = [wide::SHORTCUT, wide::SHORTCUT_HALF];
            beside.push_back(vec![self.read(routed.read, slots, routing)]);
            self.experts(&mut beside, routed, routing);
        }
        match &own.attention {
            NanoAttention::Recurrent(own) => self.recurrent(&mut lane, own, recurrent, reading),
            NanoAttention::Sparse(own) => self.sparse(&mut lane, own, sparse, reading),
        }
        lane.push_back(vec![self.write(own.write, [wide::UPDATE], wrote)]);
        let Some(feed) = &own.feed else {
            return ([lane, beside], None);
        };
        let [reading, writing] = [FEED_READ, FEED_WRITE].map(|at| site(block, at));
        // the units read no `f32` row of the branch, and the attention has read its input
        let slots = match self.kind {
            RowKind::Prompt => [wide::INPUT, wide::FEED_HALF],
            RowKind::Decode => [wide::FEED_HALF, wide::INPUT],
        };
        lane.push_back(vec![self.read(feed.read, slots, reading)]);
        // a dense branch has no experts, and borrows their slot
        let ([up, down], between, routed) = match &feed.branch {
            NanoBranch::Dense(own) => (*own, wide::EXPERT_UP_HALF, false),
            NanoBranch::Routed(own) => (own.shared, wide::SHARED_UP_HALF, true),
        };
        lane.push_back(self.matrix(up, [wide::FEED_HALF, between], UnitAnswer::Activations));
        lane.push_back(self.matrix(down, [between, wide::SHARED], UnitAnswer::Sums));
        let last = if routed {
            self.write(feed.write, [wide::SHARED, wide::EXPANDED], writing)
        } else {
            self.write(feed.write, [wide::SHARED], writing)
        };
        ([lane, beside], Some(last))
    }

    /// The logits of the last row.
    fn head(self, plan: &'s NanoPlan) -> [Build<'s>; 2] {
        let slots = [wide::INPUT, wide::INPUT_HALF];
        [
            self.read(plan.head, slots, site(BLOCKS, 0)),
            build(move |set| {
                let ([hidden], [logits]) = set.slots([wide::INPUT], [wide::LOGITS])?;
                const ROW: usize = MODEL_WIDTH * 4;
                let sides = (
                    MetalView::new(hidden, (self.span.rows - 1) * ROW, ROW)?,
                    MetalViewMut::new(logits, 0, VOCABULARY * 4)?,
                );
                self.parts
                    .tiles
                    .product(plan.output, self.arena, sides, Inputs::Rows(1), false)
            }),
        ]
    }
}

impl NanoOnDevice {
    /// **Compiles the passes and holds the units to their definition**, with the slots of [`PROMPT_ROWS`] rows.
    ///
    /// # Errors
    ///
    /// A device without the matrix units, or one that adds in another order.
    pub(super) fn compile(device: &MetalDevice, plan: &NanoPlan) -> Result<Self, MetalError> {
        let units = NanoUnits::compile(device)?;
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
            };
            walk(device, pass, room, asked.head)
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
    head: bool,
) -> Result<f64, Stop> {
    let plan = &pass.parts.plan;
    let mut batch = device.batch_with(room, true)?;
    let (mut recurrent, mut sparse) = (0, 0);
    for (block, own) in plan.blocks.iter().enumerate() {
        let ([mut lane, mut beside], last) = pass.block(block, own, (recurrent, sparse));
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
    if head {
        for dispatch in pass.head(plan) {
            encode(&mut batch, [dispatch])?;
        }
    }
    let (_, spans) = batch.finish_spans()?;
    Ok(spans.iter().sum())
}

const _: () =
    assert!(LIMIT.is_multiple_of(PROMPT_ROWS) && SPARSE_BLOCKS + RECURRENT_BLOCKS == BLOCKS);
