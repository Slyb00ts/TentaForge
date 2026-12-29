// =============================================================================
// File: nano_residual.rs
// Description: The three residual streams of a Nano row or prompt block, kept on the coordinator.
// Example: ops.open(&tokens, pass, &mut uploads)?; ops.advance((0, false), |ops| ops.recur(0))?;
// =============================================================================

use super::super::error;
use super::super::products::{CodedTurn, NanoTurn, ROW_AT, shortcut_at};
use super::branches;
use super::picks::CardPicks;
use super::{Answers, Gains, MODEL, NanoOperators, RowToken, Update, WIDTH};
use crate::driver::{Arg, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap, Stream};
use crate::emitter::kernels::nemochonk::residual::{
    EXPERT_WIDTH as LATENT, NANO_KEEP, NANO_PACKET_BYTES, NANO_READ_BYTES, NANO_WRITE_BYTES,
    ResidualRows, TurnRows, nano_coded_residual_grid, nano_latent, nano_latent_grid, nano_residual,
    nano_residual_grid,
};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::{EngineError, target_of};
use crate::row_staging::Uploads;
use std::ops::Range;
use std::sync::Arc;
use tenta_execution_artifact::NEMOCHONK_EXPERTS as EXPERTS;

const ROW: usize = 4 * WIDTH;
/// Launches, read records and routed layers of one row through 40 layers.
const TURNS: usize = 73;
const READS: usize = 101;
const ROUTED: usize = 28;
/// The bytes of the streams of a decode row. A row's streams are all that crosses from a stage of a span to the next.
pub(in crate::nano_arena) const STREAMS: usize = ResidualRows::F32.bytes();
const CONSTANTS: usize = STREAMS + NANO_PACKET_BYTES;

/// The streams and the reduction packet of one row, then the constants. A
/// prompt block keeps its own streams and packet in the block scratch.
pub(super) const WORK: usize = CONSTANTS
    + TURNS * NANO_WRITE_BYTES
    + READS * NANO_READ_BYTES
    + ROUTED * 4 * (LATENT + EXPERTS);

/// A layer and whether its feed-forward branch is meant.
pub(super) type ResidualSource = (usize, bool);
/// The coefficient and gain names of one stream combination.
type Pair = (Option<usize>, [&'static str; 2]);

/// The host half of `target_hidden` between two operators: write one update,
/// then read the rows that the next operators start from. The first turn
/// starts the streams from the embedding and has no source.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Turn {
    source: Option<ResidualSource>,
    write: Option<Pair>,
    reads: Vec<Pair>,
}

/// Every turn of one row through `layers` in order. A routed layer reads its expert shortcut
/// beside the attention input, before the attention update. Where the layers end before the model's do, the last turn
/// writes the streams and leaves the read to the stage that runs the next layer. The prediction head behind the model's last
/// layer reads its own.
fn turns(layers: Range<usize>) -> Option<Vec<Turn>> {
    let mut turns = Vec::with_capacity(TURNS);
    let mut source = None;
    let mut write = None;
    let last = layers.end >= MODEL.layers;
    for id in layers {
        let (_, branch) = branches(id)?;
        let mut reads = vec![(Some(id), ["hc_attn_read.weight", "attn_norm.weight"])];
        if branch == 2 {
            reads.push((Some(id), ["hc_moe_read.weight", "ffn_pre_exp_norm.weight"]));
        }
        turns.push(Turn {
            source,
            write,
            reads,
        });
        source = Some((id, false));
        write = Some((Some(id), ["hc_attn_mix.weight", "hc_attn_write.weight"]));
        if branch != 0 {
            turns.push(Turn {
                source,
                write,
                reads: vec![(Some(id), ["hc_ffn_read.weight", "ffn_norm.weight"])],
            });
            source = Some((id, true));
            write = Some((Some(id), ["hc_ffn_mix.weight", "hc_ffn_write.weight"]));
        }
    }
    let head = last.then_some((None, ["hc_head_read.weight", "output_norm.weight"]));
    turns.push(Turn {
        source,
        write,
        reads: head.into_iter().collect(),
    });
    Some(turns)
}

/// The parts of a decode row between its attentions through `layers`, as places in [`turns`], and the layer whose
/// attention follows each. A part behind an attention begins with the turn that takes its update.
pub(super) fn parts(layers: Range<usize>) -> Option<Vec<(Range<usize>, Option<usize>)>> {
    let turns = turns(layers)?;
    let mut parts = Vec::new();
    let mut start = 0;
    for (index, turn) in turns.iter().enumerate() {
        if let Some((id, false)) = turn.source
            && branches(id)?.0
        {
            parts.push((start..index, Some(id)));
            start = index;
        }
    }
    parts.push((start..turns.len(), None));
    Some(parts)
}

/// One turn's records in the work buffer.
struct Step {
    source: Option<ResidualSource>,
    write: usize,
    read: usize,
    reads: usize,
}

/// The work buffer is an alias of room that the recurrence owns and pays for.
pub(super) struct Residual {
    steps: Vec<Step>,
    /// Where a routed layer's gain lies, and behind it the correction of every expert.
    gains: [Option<usize>; MODEL.layers + 1],
    turn: Arc<LoadedKernel>,
    /// The turns over streams in BF16, where a prompt's products read codes: the one that leaves its rows whole, and the one
    /// that leaves them in codes.
    prompt: Option<[Arc<LoadedKernel>; 2]>,
    latent: Arc<LoadedKernel>,
    work: DeviceBuffer,
    /// Whether the last turn leaves the row of the head.
    head: bool,
}

/// A prompt block between two of its operators: the last turn it took.
pub(super) struct AsideRows {
    turn: usize,
    pass: NanoTurn,
}

fn invalid() -> EngineError {
    EngineError::from("invalid Nano residual pass")
}

fn append(
    constants: &mut Vec<u8>,
    vectors: &Gains,
    layer: Option<usize>,
    key: &str,
    count: usize,
) -> Result<(), EngineError> {
    let row = vectors
        .get(layer.unwrap_or(MODEL.layers))
        .and_then(|v| v.get(key))
        .filter(|v| v.len() == count)
        .ok_or("missing Nano residual gain")?;
    constants.extend(row.iter().flat_map(|v| v.to_le_bytes()));
    Ok(())
}

impl Residual {
    /// Copy every stream coefficient and gain that the turns through `layers` use. The host
    /// vectors were decoded and checked before.
    pub(super) fn bind(
        work: DeviceBuffer,
        vectors: &Gains,
        layers: Range<usize>,
        codes: bool,
    ) -> Result<Self, EngineError> {
        let mut constants = Vec::with_capacity(WORK - CONSTANTS);
        let mut steps = Vec::with_capacity(TURNS);
        for turn in turns(layers.clone()).ok_or_else(invalid)? {
            let write = CONSTANTS + constants.len();
            if let Some((layer, [mix, gain])) = turn.write {
                append(&mut constants, vectors, layer, mix, 9)?;
                append(&mut constants, vectors, layer, gain, 3)?;
            } else {
                constants.extend([0; NANO_WRITE_BYTES]);
            }
            let read = CONSTANTS + constants.len();
            for &(layer, [coefficients, gain]) in &turn.reads {
                append(&mut constants, vectors, layer, coefficients, 3)?;
                constants.extend([0; 4]);
                append(&mut constants, vectors, layer, gain, WIDTH)?;
            }
            steps.push(Step {
                source: turn.source,
                write,
                read,
                reads: turn.reads.len(),
            });
        }
        let mut gains = [None; MODEL.layers + 1];
        for (id, slot) in gains.iter_mut().enumerate() {
            if layers.contains(&id) && branches(id).ok_or_else(invalid)?.1 == 2 {
                *slot = Some(CONSTANTS + constants.len());
                append(
                    &mut constants,
                    vectors,
                    Some(id),
                    "ffn_routed_norm.weight",
                    LATENT,
                )?;
                append(
                    &mut constants,
                    vectors,
                    Some(id),
                    "exp_probs_b.bias",
                    EXPERTS,
                )?;
            }
        }
        // A stage of a span leaves the room of the other layers' constants unused.
        let whole = layers == (0..MODEL.layers);
        let full = CONSTANTS + constants.len() == WORK && steps.len() == TURNS;
        if work.len() != WORK || CONSTANTS + constants.len() > WORK || whole != full {
            return Err(invalid());
        }
        let card = work.card();
        let target = target_of(card)?;
        let modules = ModuleMap::new();
        let load = |kernel: Result<PtxKernel, EmitError>| {
            let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
            modules
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(error)
        };
        let turn = load(nano_residual(target, TurnRows::Whole(ResidualRows::F32)))?;
        let prompt = if codes {
            let [whole, coded] = [TurnRows::Whole(ResidualRows::Bf16), TurnRows::Coded]
                .map(|leaves| load(nano_residual(target, leaves)));
            Some([whole?, coded?])
        } else {
            None
        };
        let latent = load(nano_latent(target))?;
        work.view(CONSTANTS, constants.len())?.write(&constants)?;
        Ok(Self {
            steps,
            gains,
            turn,
            prompt,
            latent,
            work,
            head: layers.end == MODEL.layers,
        })
    }

    /// The streams of one decode row.
    fn streams(&self) -> Result<DeviceView<'_>, EngineError> {
        Ok(self.work.view(0, STREAMS)?)
    }

    /// Where the packet of one decode row's reduction goes.
    pub(super) fn packet(&self) -> Result<DeviceView<'_>, EngineError> {
        Ok(self.work.view(STREAMS, NANO_PACKET_BYTES)?)
    }

    /// Queue one turn of every row that the views hold. A row's updates may lie
    /// where its own first row goes. With `coded` the rows go there, and the second one nowhere else.
    fn queue(
        &self,
        index: usize,
        (streams, lie): (&DeviceView<'_>, ResidualRows),
        [update, extra]: [&DeviceView<'_>; 2],
        [row, kept]: [&DeviceView<'_>; 2],
        coded: Option<&CodedTurn<'_>>,
        terms: u32,
    ) -> Result<(), EngineError> {
        let step = self.steps.get(index).ok_or_else(invalid)?;
        let write = self.work.view(step.write, NANO_WRITE_BYTES)?;
        let read = self.work.view(step.read, step.reads * NANO_READ_BYTES)?;
        let reads = step.reads as u32;
        if let Some(coded) = coded {
            let [own, others] = &coded.codes;
            let kept = &coded.kept;
            let raised = &coded.raised;
            let views = [
                streams, update, extra, &write, &read, row, kept, own, others, raised,
            ];
            let grid = nano_coded_residual_grid(views.map(|v| v.len()), terms, reads);
            let mut args = views.map(Arg::View).to_vec();
            args.extend([terms, reads, u32::from(coded.whole)].map(Arg::U32));
            let [_, program] = self.prompt.as_ref().ok_or_else(invalid)?;
            let grid = grid.ok_or_else(invalid)?;
            return program.launch(&grid, &args, None).map_err(error);
        }
        let views = [streams, update, extra, &write, &read, row, kept];
        let grid = nano_residual_grid(lie, views.map(|v| v.len()), terms, reads);
        let grid = grid.ok_or_else(invalid)?;
        let mut args = views.map(Arg::View).to_vec();
        args.extend([Arg::U32(terms), Arg::U32(reads)]);
        let program = match lie {
            ResidualRows::F32 => &self.turn,
            ResidualRows::Bf16 => &self.prompt.as_ref().ok_or_else(invalid)?[0],
        };
        program.launch(&grid, &args, None).map_err(error)
    }

    /// The correction that every expert of a routed layer has in the choice.
    pub(super) fn correction(&self, id: usize) -> Result<DeviceView<'_>, EngineError> {
        let gain = self.gains.get(id).copied().flatten().ok_or_else(invalid)?;
        Ok(self.work.view(gain + 4 * LATENT, 4 * EXPERTS)?)
    }

    /// Queue the weighted, normalized sum of ten expert rows for every latent
    /// row of `out`. The packet has the weights and the peers' rows, and the
    /// coordinator's own are already on the card.
    pub(super) fn reduce(
        &self,
        id: usize,
        [target, local, out]: [&DeviceView<'_>; 3],
        stream: Option<&Stream>,
    ) -> Result<(), EngineError> {
        let gain = self.gains.get(id).copied().flatten().ok_or_else(invalid)?;
        let gain = self.work.view(gain, 4 * LATENT)?;
        let views = [target, local, &gain, out];
        let grid = nano_latent_grid(views.map(|v| v.len())).ok_or_else(invalid)?;
        self.latent
            .launch(&grid, &views.map(Arg::View), stream)
            .map_err(error)
    }
}

/// A target row or a prompt block whose streams stay on the coordinator.
/// Everything between open and close is queued on default streams, and the
/// operators wait only where the host decides something. A nonfinite value
/// stays in its row's streams until a host read refuses it or the scores carry
/// it. An error leaves the operators failed. The caller must invalidate the
/// seat then.
impl NanoOperators {
    /// Take the tokens of a decode pass, whose parts follow. A later stage of a span starts from the streams that the
    /// stage before left, whatever the tokens are.
    pub(super) fn open(
        &mut self,
        tokens: &[RowToken],
        pass: NanoTurn,
        uploads: &mut Uploads,
    ) -> Result<(), EngineError> {
        if self.lookup.is_some() {
            return self.look_up(tokens, pass, uploads);
        }
        if self.failed {
            return Err(invalid());
        }
        self.failed = true;
        Ok(())
    }

    /// Queue the first operator inputs from streams that stand.
    fn resume(&self, pass: NanoTurn) -> Result<(), EngineError> {
        let row = self.products.rows(ROW_AT, pass)?;
        self.queue_turn(0, pass, [&row; 2], NANO_KEEP)
    }

    /// The streams of a pass as a buffer, for the copies between the stages of a span. It must not outlive these
    /// operators.
    pub(super) fn pass_streams(&self, pass: NanoTurn) -> Result<DeviceBuffer, EngineError> {
        match pass {
            NanoTurn::Row => Ok(self.residual.work.alias(0, STREAMS)?),
            NanoTurn::Rows(_) | NanoTurn::Block(_) => self.products.streams_alias(pass),
        }
    }

    /// The bytes of them.
    pub(super) fn stream_bytes(&self, pass: NanoTurn) -> usize {
        pass.tokens() * self.products.stream_rows(pass).bytes()
    }

    /// Queue one part of a decode row: the turn that its first operator waits for, then every operator with the turn
    /// behind it, up to the next attention. The update that the first turn takes is the token's row, the streams of the
    /// stage before or what the attention before the part left. The launches are the same ones for every token and every position.
    pub(super) fn queue_part(
        &mut self,
        part: &Range<usize>,
        pass: NanoTurn,
    ) -> Result<(), EngineError> {
        let source = |index: usize| self.residual.steps.get(index).map(|step| step.source);
        let sources: Option<Vec<_>> = part.clone().map(source).collect();
        for (index, source) in part.clone().zip(sources.ok_or_else(invalid)?) {
            let update = match source {
                None => {
                    let row = match (&self.lookup, pass) {
                        (Some(lookup), NanoTurn::Row) => Some(lookup.output.view(0, ROW)?),
                        (Some(_), _) => Some(self.products.rows(ROW_AT, pass)?),
                        // the head's rows stand where the join left them
                        _ if self.weights.part.is_head() => Some(self.products.rows(ROW_AT, pass)?),
                        _ => None,
                    };
                    match row {
                        Some(row) => self.queue_turn(index, pass, [&row; 2], 0)?,
                        None => self.resume(pass)?,
                    }
                    self.queue_ahead(index, part, pass)?;
                    continue;
                }
                Some((id, true)) => match pass {
                    NanoTurn::Row => self.finish_feed_forward(id)?,
                    _ => self.queue_feed_forward_pass(id, pass)?,
                },
                Some((id, false)) if branches(id).is_some_and(|(sparse, _)| sparse) => {
                    // The attention stood between the shortcut row and this part.
                    self.lead_experts(id, pass)?;
                    self.output(id, pass)?
                }
                Some((id, false)) => match pass {
                    NanoTurn::Row => self.queue_recurrent(id)?,
                    _ => self.queue_recurrent_rows(id, pass, || Ok(()))?,
                },
            };
            self.follow(index, pass, &update)?;
            self.queue_ahead(index, part, pass)?;
        }
        Ok(())
    }

    /// Queue the experts of a layer ahead of the rest of its feed-forward branch.
    fn lead_experts(&mut self, id: usize, pass: NanoTurn) -> Result<(), EngineError> {
        match pass {
            NanoTurn::Row => self.queue_experts(id),
            NanoTurn::Rows(_) => self.queue_experts_rows(id, pass),
            NanoTurn::Block(_) => Err(invalid()),
        }
    }

    /// Start the experts of a decode pass behind the turn that read their rows, where the same part goes on with the layer's
    /// attention operator. They need nothing of it.
    fn queue_ahead(
        &mut self,
        index: usize,
        part: &Range<usize>,
        pass: NanoTurn,
    ) -> Result<(), EngineError> {
        let next = index + 1;
        let source = self.residual.steps.get(next).and_then(|step| step.source);
        match source {
            Some((id, false)) if part.contains(&next) => self.lead_experts(id, pass),
            _ => Ok(()),
        }
    }

    /// Queue the turn that takes the update of the operator before it.
    fn follow(&self, index: usize, pass: NanoTurn, update: &Update) -> Result<(), EngineError> {
        let first = self.products.rows(update.at, pass)?;
        let second = self
            .products
            .rows(update.extra.unwrap_or(update.at), pass)?;
        let terms = 1 + u32::from(update.extra.is_some());
        self.queue_turn(index, pass, [&first, &second], terms)
    }

    /// `open` for the consecutive tokens of a prompt block.
    pub(super) fn open_rows(
        &mut self,
        tokens: &[RowToken],
        uploads: &mut Uploads,
    ) -> Result<(), EngineError> {
        let pass = NanoTurn::Block(tokens.len());
        if self.lookup.is_some() {
            self.look_up(tokens, pass, uploads)?;
            let source = self.products.rows(ROW_AT, pass)?;
            self.queue_turn(0, pass, [&source; 2], 0)?;
        } else if self.failed {
            return Err(invalid());
        } else {
            self.resume(pass)?;
            self.failed = true;
        }
        self.turn = Some((0, pass));
        Ok(())
    }

    /// `open_rows` for a block whose embedded rows stand at the start of its scratch.
    pub(super) fn open_embedded(&mut self, rows: usize) -> Result<(), EngineError> {
        if self.failed || self.turn.is_some() {
            return Err(invalid());
        }
        let pass = NanoTurn::Block(rows);
        let source = self.products.rows(ROW_AT, pass)?;
        self.queue_turn(0, pass, [&source; 2], 0)?;
        self.failed = true;
        self.turn = Some((0, pass));
        Ok(())
    }

    /// Queue one turn of a pass. The next operator inputs go to its scratch.
    fn queue_turn(
        &self,
        index: usize,
        pass: NanoTurn,
        updates: [&DeviceView<'_>; 2],
        terms: u32,
    ) -> Result<(), EngineError> {
        let row = self.products.rows(ROW_AT, pass)?;
        let kept = self.products.rows(shortcut_at(pass), pass)?;
        let streams = match pass {
            NanoTurn::Row => self.residual.streams()?,
            NanoTurn::Rows(_) | NanoTurn::Block(_) => self.products.streams(pass)?,
        };
        // The operator that waits for the turn says how it reads its rows.
        let next = self.residual.steps.get(index + 1);
        let next = next.and_then(|step| step.source);
        let coded = next.map(|next| self.products.coded_rows(next, pass));
        let coded = coded.transpose()?.flatten();
        self.residual.queue(
            index,
            (&streams, self.products.stream_rows(pass)),
            updates,
            [&row, &kept],
            coded.as_ref(),
            terms,
        )
    }

    /// The operators of a pass in the order that [`Self::advance`] takes them.
    pub(super) fn operators(&self) -> Vec<ResidualSource> {
        let steps = self.residual.steps.iter();
        steps.filter_map(|step| step.source).collect()
    }

    /// Run the operator that the streams wait for, write its update and read
    /// the next inputs. Any other operator is refused before it runs. It must
    /// leave as many rows as the pass was opened with.
    pub(super) fn advance(
        &mut self,
        source: ResidualSource,
        operator: impl FnOnce(&mut Self) -> Result<Update, EngineError>,
    ) -> Result<(), EngineError> {
        let (last, pass) = self.turn.take().ok_or_else(invalid)?;
        let next = last + 1;
        if self.residual.steps.get(next).and_then(|s| s.source) != Some(source) {
            return Err(invalid());
        }
        let update = operator(self)?;
        self.follow(next, pass, &update)?;
        self.turn = Some((next, pass));
        Ok(())
    }

    /// Put a prompt block aside between two operators. Its rows and streams stay in the block scratch, which no decode row
    /// uses, so decode rows may run until [`Self::take_up`].
    pub(super) fn put_aside(&mut self) -> Result<AsideRows, EngineError> {
        match self.turn.take() {
            Some((turn, pass @ NanoTurn::Block(_))) => {
                self.failed = false;
                Ok(AsideRows { turn, pass })
            }
            _ => Err(invalid()),
        }
    }

    /// Go on with the block that [`Self::put_aside`] left, behind the same turn.
    pub(super) fn take_up(&mut self, aside: AsideRows) -> Result<(), EngineError> {
        if self.failed || self.turn.is_some() {
            return Err(invalid());
        }
        self.failed = true;
        self.turn = Some((aside.turn, aside.pass));
        Ok(())
    }

    /// The rows of a pass whose turns are all queued.
    fn ended(&mut self) -> Option<NanoTurn> {
        let (turn, pass) = self.turn.take()?;
        (turn + 1 == self.residual.steps.len()).then_some(pass)
    }

    /// End the rows of a decode pass behind their last part. The answers stay on the coordinator, unwaited, and carry every
    /// earlier nonfinite value. A stage of a span before the last leaves the streams. Answers what stands: scores that nobody
    /// asked for stay behind a pass of more rows than the short codes serve.
    pub(super) fn close(
        &mut self,
        pass: NanoTurn,
        answers: Answers,
    ) -> Result<Answers, EngineError> {
        let mut stand = Answers::Nothing;
        if self.residual.head && answers != Answers::Nothing {
            stand = Answers::Scores;
            match pass {
                _ if answers == Answers::Records && self.picks()?.shortens(pass.tokens()) => {
                    let readouts = self.products.readouts(pass)?;
                    self.picks()?.queue_records(&readouts, pass.tokens())?;
                    stand = Answers::Records;
                }
                NanoTurn::Row => self.score()?,
                _ => {
                    self.products.queue_scores_rows(pass)?;
                    self.picks()?.queue(true, pass.tokens())?;
                }
            }
        }
        self.failed = false;
        Ok(stand)
    }

    /// The most rows of a pass that ends with its records alone.
    pub(super) fn short_rows(&self) -> usize {
        self.picks().map_or(0, CardPicks::short_rows)
    }

    /// The scores of a single-row pass that ended with its record alone. No other pass ran since.
    pub(super) fn score_row_late(&mut self) -> Result<(), EngineError> {
        self.score()
    }

    /// The scores of a pass that ended with its records alone. No other pass ran since.
    pub(super) fn score_rows_late(&mut self, pass: NanoTurn) -> Result<(), EngineError> {
        self.products.queue_scores_rows(pass)?;
        self.picks()?.queue(true, pass.tokens())
    }

    /// End a prompt block and leave the scores of the rows at `ends` as `close` does.
    pub(super) fn close_rows(&mut self, ends: &[usize]) -> Result<(), EngineError> {
        let Some(NanoTurn::Block(tokens)) = self.ended() else {
            return Err(invalid());
        };
        if self.residual.head && !ends.is_empty() {
            self.products.hand_rows(tokens, ends)?;
            if ends.len() == 1 {
                self.score()?;
            } else {
                self.products
                    .queue_scores_rows(NanoTurn::Rows(ends.len()))?;
                self.picks()?.queue(true, ends.len())?;
            }
        }
        self.failed = false;
        Ok(())
    }

    /// The update of a sparse layer from the merged rows that its attention left.
    pub(super) fn output(&mut self, id: usize, pass: NanoTurn) -> Result<Update, EngineError> {
        let at = match pass {
            NanoTurn::Row => self.products.output(id)?,
            _ => self.products.output_rows(id, pass)?,
        };
        Ok(Update { at, extra: None })
    }

    fn score(&mut self) -> Result<(), EngineError> {
        self.products.queue_scores()?;
        self.picks()?.queue(false, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::Driver;
    use crate::emitter::kernels::nemochonk::residual::NANO_LOCAL_ROW;
    use std::cell::RefCell;
    use tenta_schedule::nemochonk as schedule;

    #[derive(Debug, PartialEq)]
    enum Event {
        Vector(Option<usize>, &'static str),
        Operator(ResidualSource),
    }

    fn count(key: &str) -> usize {
        match key {
            k if k.contains("_mix.") => 9,
            "exp_probs_b.bias" => EXPERTS,
            k if k.starts_with("hc_") => 3,
            "ffn_routed_norm.weight" => LATENT,
            _ => WIDTH,
        }
    }

    fn whole() -> Vec<Turn> {
        turns(0..MODEL.layers).unwrap()
    }

    /// The stages of a span take the turns of one card: the turn at a boundary is written by one stage and read by the
    /// next.
    #[test]
    fn stages_split_a_turn_at_every_boundary() {
        for ends in [&[1, 2, 40][..], &[13, 27, 40], &[10, 20, 30, 40]] {
            let mut joined: Vec<Turn> = Vec::new();
            let mut start = 0;
            for &end in ends {
                let mut stage = turns(start..end).unwrap().into_iter();
                let first = stage.next().unwrap();
                assert!(first.source.is_none() && first.write.is_none());
                assert!(!first.reads.is_empty());
                match joined.last_mut() {
                    Some(last) => {
                        assert!(last.reads.is_empty() && last.write.is_some());
                        last.reads = first.reads;
                    }
                    None => joined.push(first),
                }
                joined.extend(stage);
                start = end;
            }
            assert_eq!(joined, whole(), "{ends:?}");
        }
    }

    /// The constants and the operators in the order of the device pass.
    fn planned() -> Vec<Event> {
        let mut planned = Vec::new();
        for turn in whole() {
            planned.extend(turn.source.map(Event::Operator));
            for (layer, keys) in turn.write.into_iter().chain(turn.reads) {
                planned.extend(keys.map(|key| Event::Vector(layer, key)));
            }
        }
        planned
    }

    /// The device pass takes the constants and the operators in exactly the
    /// order of the schedule's own pass over the same layers.
    #[test]
    fn turns_follow_the_schedule_of_the_target_row() {
        let events = RefCell::new(Vec::new());
        let row = vec![0.25_f32; WIDTH];
        let update = || Ok::<_, &str>(vec![0.5; WIDTH]);
        schedule::target_hidden(
            &row,
            |layer, key| {
                events.borrow_mut().push(Event::Vector(layer, key));
                Ok(&row[..count(key)])
            },
            |id, sparse, _| {
                assert_eq!(branches(id).unwrap().0, sparse);
                events.borrow_mut().push(Event::Operator((id, false)));
                update()
            },
            |id, _, shortcut| {
                assert_eq!(branches(id).unwrap().1 == 2, shortcut.is_some());
                events.borrow_mut().push(Event::Operator((id, true)));
                update()
            },
            || "refused",
        )
        .unwrap();
        assert_eq!(planned(), events.into_inner());
    }

    /// A prompt block takes the same turns, and its operators see every row.
    #[test]
    fn turns_follow_the_schedule_of_a_prompt_block() {
        let events = RefCell::new(Vec::new());
        let rows = vec![0.25_f32; 2 * WIDTH];
        let updates = || Ok::<_, &str>(vec![0.5; 2 * WIDTH]);
        schedule::target_rows(
            &rows,
            1..2,
            |layer, key| {
                events.borrow_mut().push(Event::Vector(layer, key));
                Ok(&rows[..count(key)])
            },
            |id, _, x, wanted| {
                assert_eq!([x.len(), wanted.len()], [2 * WIDTH, 2]);
                events.borrow_mut().push(Event::Operator((id, false)));
                updates()
            },
            |id, x, _| {
                assert_eq!(x.len(), 2 * WIDTH);
                events.borrow_mut().push(Event::Operator((id, true)));
                updates()
            },
            || "refused",
        )
        .unwrap();
        assert_eq!(planned(), events.into_inner());
    }

    /// The parts and the attentions between them are the turns of a stage in their order, however the layers are cut, and
    /// no part holds an attention.
    #[test]
    fn the_parts_of_a_row_are_its_turns_between_the_attentions() {
        let sparse = |id: usize| branches(id).unwrap().0;
        for cuts in [vec![0, 40], vec![0, 14, 27, 40], (0..=40).collect()] {
            for layers in cuts.windows(2).map(|cut| cut[0]..cut[1]) {
                let turns = turns(layers.clone()).unwrap();
                let parts = parts(layers.clone()).unwrap();
                let (mut next, mut attention) = (0, None);
                for (part, following) in &parts {
                    assert_eq!(part.start, next);
                    for (index, turn) in turns.iter().enumerate().take(part.end).skip(part.start) {
                        let taken = attention.take();
                        match turn.source {
                            Some((id, false)) if sparse(id) => assert_eq!(taken, Some(id)),
                            source => {
                                assert!(taken.is_none() && source.is_none() == (index == 0));
                            }
                        }
                    }
                    assert!(attention.is_none());
                    (next, attention) = (part.end, *following);
                }
                assert!(attention.is_none());
                assert_eq!(next, turns.len());
                let attentions = parts.iter().filter_map(|(_, id)| *id);
                assert!(attentions.eq(layers.filter(|&id| sparse(id))));
            }
        }
    }

    #[test]
    fn the_work_holds_every_record_of_the_turns() {
        let turns = whole();
        assert_eq!(turns.len(), TURNS);
        assert_eq!(turns.iter().map(|t| t.reads.len()).sum::<usize>(), READS);
        assert!(turns.iter().all(|t| (1..=2).contains(&t.reads.len())));
        assert!(turns.iter().skip(1).all(|t| t.write.is_some()));
        assert!(turns[0].write.is_none() && turns[0].source.is_none());
        let routed = |id: &usize| branches(*id).unwrap().1 == 2;
        assert_eq!((0..MODEL.layers).filter(routed).count(), ROUTED);
        assert_eq!(WORK, 1_399_888 + 57_344);
        for bytes in [
            STREAMS,
            NANO_PACKET_BYTES,
            NANO_WRITE_BYTES,
            NANO_READ_BYTES,
        ] {
            assert!(bytes.is_multiple_of(16));
        }
    }

    struct Noise(u32);

    impl Noise {
        fn row(&mut self, count: usize, range: f32) -> Vec<f32> {
            (0..count)
                .map(|_| {
                    self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((self.0 >> 8) as f32 / (1 << 23) as f32 - 1.) * range
                })
                .collect()
        }
    }

    fn bytes(row: &[f32]) -> Vec<u8> {
        row.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn read(view: &DeviceView<'_>) -> Vec<f32> {
        let mut raw = vec![0; view.len()];
        view.read(&mut raw).unwrap();
        let words = raw.as_chunks::<4>().0;
        words.iter().map(|w| f32::from_le_bytes(*w)).collect()
    }

    /// The streams as FP32, however they lie.
    fn stood(view: &DeviceView<'_>, lie: ResidualRows) -> Vec<f32> {
        if lie == ResidualRows::F32 {
            return read(view);
        }
        let mut raw = vec![0; view.len()];
        view.read(&mut raw).unwrap();
        let halves = raw.as_chunks::<2>().0.iter();
        halves
            .map(|h| f32::from_bits(u32::from(u16::from_le_bytes(*h)) << 16))
            .collect()
    }

    /// The nearest BF16 value, the even one of two.
    fn rounded(value: f32) -> f32 {
        let bits = value.to_bits();
        f32::from_bits((bits + 0x7fff + (bits >> 16 & 1)) & 0xffff_0000)
    }

    fn same(a: &[f32], b: &[f32]) -> bool {
        a.iter()
            .map(|v| v.to_bits())
            .eq(b.iter().map(|v| v.to_bits()))
    }

    fn vectors(noise: &mut Noise) -> Gains {
        let mut gains = vec![std::collections::BTreeMap::new(); MODEL.layers + 1];
        for turn in whole() {
            for (layer, keys) in turn.write.into_iter().chain(turn.reads) {
                for key in keys {
                    gains[layer.unwrap_or(MODEL.layers)]
                        .insert(key.to_owned(), noise.row(count(key), 0.75));
                }
            }
        }
        for (id, gain) in gains.iter_mut().take(MODEL.layers).enumerate() {
            if branches(id).unwrap().1 == 2 {
                for key in ["ffn_routed_norm.weight", "exp_probs_b.bias"] {
                    gain.insert(key.to_owned(), noise.row(count(key), 2.));
                }
            }
        }
        gains
    }

    /// Every turn and every routed reduction of `tokens` rows, bit for bit
    /// against the host functions of each row alone, with updates where the
    /// operators leave them. Streams that lie in BF16 are rounded once a turn, before their rows are read.
    fn check_pass(
        residual: &Residual,
        gains: &Gains,
        noise: &mut Noise,
        (tokens, lie): (usize, ResidualRows),
    ) {
        let card = residual.work.card();
        let room = card.alloc(tokens * (96 * 1024 + ROW)).unwrap();
        let rows = |at: usize| room.view(tokens * at, tokens * ROW).unwrap();
        let [row, kept] = [0, 96 * 1024].map(rows);
        let halves = lie == ResidualRows::Bf16;
        let own = card.alloc((tokens * STREAMS) >> u32::from(halves)).unwrap();
        let [streams, target] = if tokens == 1 && !halves {
            [residual.streams().unwrap(), residual.packet().unwrap()]
        } else {
            // A block's packet lies clear of its rows, as in the block scratch.
            let packet = room.view(tokens * 61_440, tokens * NANO_PACKET_BYTES);
            [own.view(0, own.len()).unwrap(), packet.unwrap()]
        };
        let get =
            |layer: Option<usize>, key: &str| gains[layer.unwrap_or(MODEL.layers)][key].as_slice();
        let mut old = vec![[[0.; WIDTH]; 3]; tokens];
        // The dense, GDP, sparse and routed places of one row and of a block.
        let places = if tokens == 1 {
            [[61_440; 2], [6_144; 2], [16_384; 2], [46_080, 3_072]]
        } else {
            [[61_440; 2], [0; 2], [16_384; 2], [33_792, 49_152]]
        };
        for (index, turn) in whole().iter().enumerate() {
            let place = places[index % 4];
            let updates = place.map(|at| {
                let update = noise.row(tokens * WIDTH, 3.);
                rows(at).write(&bytes(&update)).unwrap();
                update
            });
            let [first, second] = place.map(rows);
            let paired = place[0] != place[1];
            // One place holds what was written there last.
            let mut update = updates[usize::from(!paired)].clone();
            let terms = turn.write.map_or(0, |_| 1 + u32::from(paired));
            if terms == 2 {
                for (a, b) in update.iter_mut().zip(&updates[1]) {
                    *a += b;
                }
            }
            for (old, update) in old.iter_mut().zip(update.as_chunks::<WIDTH>().0) {
                *old = if let Some((layer, [mix, gain])) = turn.write {
                    let from = old.each_ref().map(|s| s.as_slice());
                    schedule::write_streams(from, get(layer, mix), get(layer, gain), update)
                        .unwrap()
                } else {
                    [*update; 3]
                };
                if halves {
                    let values = old.as_flattened_mut().iter_mut();
                    values.for_each(|value| *value = rounded(*value));
                }
            }
            residual
                .queue(
                    index,
                    (&streams, lie),
                    [&first, &second],
                    [&row, &kept],
                    None,
                    terms,
                )
                .unwrap();
            let now = old.as_flattened().as_flattened();
            let left = stood(&streams, lie);
            assert!(same(&left, now), "streams {index} of {tokens}, {lie:?}");
            for (&(layer, [coefficients, gain]), view) in turn.reads.iter().zip([&row, &kept]) {
                let expected: Vec<f32> = old
                    .iter()
                    .flat_map(|streams| {
                        let now = streams.each_ref().map(|s| s.as_slice());
                        schedule::read_streams(now, get(layer, coefficients), get(layer, gain))
                            .unwrap()
                    })
                    .collect();
                assert!(same(&read(view), &expected), "{index} {gain} of {tokens}");
            }
        }

        let local = card.alloc(tokens * 10 * 4 * LATENT).unwrap();
        let local = local.view(0, local.len()).unwrap();
        let out = room.view(0, tokens * 4 * LATENT).unwrap();
        for id in (0..MODEL.layers).filter(|&id| branches(id).unwrap().1 == 2) {
            let [mut heads, mut own, mut peers] = [const { Vec::new() }; 3];
            let mut expected = Vec::new();
            for token in 0..tokens {
                let rows: [Vec<f32>; 10] = std::array::from_fn(|_| noise.row(LATENT, 2.));
                let mut weights: [f32; 10] = noise.row(10, 0.4).try_into().unwrap();
                weights = weights.map(f32::abs);
                weights[(id + token) % 10] = 0.;
                heads.extend(bytes(&weights));
                // The layer and the row pick which rows are the coordinator's own.
                for (gate, row) in rows.iter().enumerate() {
                    let (side, base) = if ((id * 37 + token * 101 + 11) >> gate) & 1 == 0 {
                        (&mut own, NANO_LOCAL_ROW)
                    } else {
                        (&mut peers, 0)
                    };
                    heads.extend((base + (side.len() / (4 * LATENT)) as u32).to_le_bytes());
                    side.extend(bytes(row));
                }
                schedule::routed_output(
                    &weights,
                    &rows.each_ref().map(|r| r.as_slice()),
                    get(Some(id), "ffn_routed_norm.weight"),
                    &[0.; WIDTH],
                    |x| {
                        expected.extend_from_slice(x);
                        Ok(vec![0.; WIDTH])
                    },
                    || "refused",
                )
                .unwrap();
            }
            local.write(&own).unwrap();
            let packet = [heads, peers].concat();
            target.write(&packet).unwrap();
            residual.reduce(id, [&target, &local, &out], None).unwrap();
            assert!(same(&read(&out), &expected), "latent {id} of {tokens}");
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn turns_and_reductions_are_the_schedules_bits() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let mut noise = Noise(142);
        let gains = vectors(&mut noise);
        let work = card.alloc(WORK).unwrap();
        let residual = Residual::bind(work, &gains, 0..MODEL.layers, true).unwrap();
        for lie in [ResidualRows::F32, ResidualRows::Bf16] {
            for tokens in [1, 2, 7, 64] {
                check_pass(&residual, &gains, &mut noise, (tokens, lie));
            }
        }
    }

    /// The host would refuse this row at once. On the card it stays visible
    /// until the next host read, whatever the operators do in between.
    #[test]
    #[ignore = "opens card 0"]
    fn a_refused_read_stays_in_the_streams() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let mut noise = Noise(7);
        let gains = vectors(&mut noise);
        let work = card.alloc(WORK).unwrap();
        let residual = Residual::bind(work, &gains, 0..MODEL.layers, false).unwrap();
        let streams = residual.streams().unwrap();
        let scratch = card.alloc(shortcut_at(NanoTurn::Row) + ROW).unwrap();
        let row = scratch.view(ROW_AT, ROW).unwrap();
        let kept = scratch.view(shortcut_at(NanoTurn::Row), ROW).unwrap();
        let turn = |index: usize, terms: u32| {
            residual
                .queue(
                    index,
                    (&streams, ResidualRows::F32),
                    [&row; 2],
                    [&row, &kept],
                    None,
                    terms,
                )
                .unwrap();
        };
        for bad in [1e30, f32::MAX, f32::INFINITY, f32::NAN] {
            for at in [0, 511, 512, WIDTH - 1] {
                let mut update = noise.row(WIDTH, 1.);
                update[at] = bad;
                row.write(&bytes(&update)).unwrap();
                turn(0, 0);
                for index in 1..TURNS {
                    row.write(&bytes(&noise.row(WIDTH, 1.))).unwrap();
                    turn(index, 1);
                }
                assert!(!read(&row).iter().all(|v| v.is_finite()), "{bad} {at}");
            }
        }
    }
}
