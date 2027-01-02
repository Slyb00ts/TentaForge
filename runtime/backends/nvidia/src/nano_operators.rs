// =============================================================================
// File: nano_operators.rs
// Description: Nano token embedding, immutable gains and routed feed-forward.
// Example: operators.open(&tokens, pass, &mut uploads)?;
// =============================================================================

use super::products::{EXPANDED_AT, GateRoute, NanoTurn, ROW_AT, SHORTCUT_AT};
use super::routed::Latents;
use super::tables::{self, LaneTable, LaneTables};
use super::{NanoArenas, NanoExperts, NanoFeedForward, branches, error};
use crate::driver::{
    Arg, CLASS_GRANULE, DeviceBuffer, DeviceView, DriverError, LoadedKernel, ModuleMap, Stream,
};
use crate::emitter::kernels::nano_product::{
    PLACED_ROW, TOKEN_SOURCE, nano_bank_reads, nano_embedding, nano_embedding_grid,
    nano_embedding_reads, nano_matrix_reads,
};
use crate::emitter::kernels::nemochonk::residual::NANO_PACKET_HEAD;
use crate::engine::{EngineError, target_of};
use crate::row_staging::Uploads;
use std::collections::BTreeMap;
use std::sync::Arc;
use tenta_core_types::ModelShape;
use tenta_execution_artifact::{ManifestTensorDescriptor, NanoRowGeometry};

#[path = "nano_recurrence.rs"]
mod recurrence;
use recurrence::Recurrence;
pub(in crate::nano_arena) use recurrence::{UNSURE_ROWS, unsure_bytes};

#[path = "nano_residual.rs"]
mod residual;
use residual::Residual;
pub(super) use residual::STREAMS;

#[path = "nano_picks.rs"]
mod picks;
use picks::CardPicks;

#[path = "nano_short.rs"]
mod short;
use short::ShortPicks;

/// What a decode pass leaves of its rows' scores: nothing, the greedy record of each, or all of them and that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Answers {
    Nothing,
    Records,
    Scores,
}

const MODEL: ModelShape = ModelShape::nemochonk_nano();
const WIDTH: usize = MODEL.hidden;
type Gains = Vec<BTreeMap<String, Vec<f32>>>;

/// Where a row of a pass takes its token from, or what it is instead of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowToken {
    Id(u32),
    /// The device address of a word that holds it once the pass runs. A number that is no token is read as the last one.
    Word(u64),
    /// A picture's row: the address, on the card of the first layer, of its values in half precision.
    Placed(u64),
}

impl RowToken {
    /// Whether it may be a row of the target.
    pub(super) fn admits(self) -> bool {
        match self {
            Self::Id(token) => (token as usize) < MODEL.vocabulary,
            Self::Word(at) => at != 0 && at.is_multiple_of(4),
            Self::Placed(at) => at != 0 && at & PLACED_ROW == 0,
        }
    }
}

/// Sends bytes to a place on the card.
type Put<'a> = dyn FnMut(&DeviceView<'_>, &[u8]) -> Result<(), DriverError> + 'a;

struct Lookup {
    function: Arc<LoadedKernel>,
    code: u32,
    /// Bytes of a token's row, and where the matrix starts.
    stride: usize,
    offset: usize,
    /// The embedding of a decode row alone, and behind it where the rows of the next pass find their tokens.
    output: DeviceBuffer,
    /// Most rows of a pass.
    most: usize,
    map: Option<LaneTable>,
}

fn debit(left: &mut u64, bytes: usize) -> Result<(), EngineError> {
    *left = u64::try_from(bytes)
        .ok()
        .and_then(|b| b.checked_next_multiple_of(CLASS_GRANULE))
        .and_then(|b| left.checked_sub(b))
        .ok_or("Nano workspace budget exhausted")?;
    Ok(())
}

impl Lookup {
    fn bind(
        weights: &NanoArenas,
        m: &[ManifestTensorDescriptor],
        left: &mut u64,
        tables: &LaneTables,
    ) -> Result<Self, EngineError> {
        let t = m
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .ok_or("missing Nano embedding")?;
        let g = t.nano_row_geometry().map_err(error)?;
        let (rank, start, len) = weights.resident(t.span, t.offset, g.rows)?;
        let whole = [g.columns, g.rows] == [WIDTH, MODEL.vocabulary].map(|n| n as u64);
        if rank != 0 || len != t.length || !whole {
            return Err("invalid Nano embedding placement".into());
        }
        let card = weights.buffers[rank].card();
        let code = g.ggml_type;
        let most = weights.prompt().rows;
        debit(left, Self::work(most))?;
        let kernel = nano_embedding(target_of(card)?, code);
        let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
        let function = ModuleMap::new()
            .load(card, &kernel.descriptor, &kernel.image)
            .map_err(error)?;
        Ok(Self {
            function,
            code,
            stride: usize::try_from(g.stride).map_err(error)?,
            offset: usize::try_from(start).map_err(error)?,
            output: card.alloc(Self::work(most))?,
            most,
            map: if code == 12 { tables.of(code)? } else { None },
        })
    }

    /// Bytes for passes of at most `rows` rows.
    const fn work(rows: usize) -> usize {
        4 * WIDTH + rows * (TOKEN_SOURCE + 4)
    }

    /// The same embeddings for passes of at most `most` rows that run beside this lookup's own.
    fn beside(&self, most: usize) -> Result<Self, EngineError> {
        Ok(Self {
            function: Arc::clone(&self.function),
            output: self.output.card().alloc(Self::work(most))?,
            most,
            map: self.map.clone(),
            ..*self
        })
    }

    /// Queue the embeddings of a pass's rows into `out`. `put` sends their tokens ahead of the launch on `stream`.
    fn queue(
        &self,
        arena: &DeviceBuffer,
        tokens: &[RowToken],
        out: &DeviceView<'_>,
        put: &mut Put<'_>,
        stream: Option<&Stream>,
    ) -> Result<(), EngineError> {
        let invalid = || EngineError::from("invalid Nano lookup");
        let rows = tokens.len();
        if rows > self.most || !tokens.iter().all(|token| token.admits()) {
            return Err(invalid());
        }
        let map = self.map.as_ref().map(LaneTable::view).transpose()?;
        let table = map.as_ref().map_or(0, DeviceView::len);
        let sources = self.output.view(4 * WIDTH, rows * TOKEN_SOURCE)?;
        let bytes = [self.stride, sources.len(), out.len(), table];
        let grid = nano_embedding_grid(self.code, rows, bytes).ok_or_else(invalid)?;
        let ids = self.output.view(4 * WIDTH + sources.len(), 4 * rows)?;
        let mut sent = Vec::with_capacity(sources.len() + ids.len());
        for (row, token) in tokens.iter().enumerate() {
            let at = match *token {
                RowToken::Id(_) => ids.address() + 4 * row as u64,
                RowToken::Word(at) => at,
                RowToken::Placed(at) => at | PLACED_ROW,
            };
            sent.extend(at.to_le_bytes());
        }
        for token in tokens {
            let id = match *token {
                RowToken::Id(id) => id,
                RowToken::Word(_) | RowToken::Placed(_) => 0,
            };
            sent.extend(id.to_le_bytes());
        }
        put(&self.output.view(4 * WIDTH, sent.len())?, &sent)?;
        let matrix = arena.view(self.offset, MODEL.vocabulary * self.stride)?;
        let mut args = vec![Arg::View(&matrix), Arg::View(&sources), Arg::View(out)];
        args.extend(map.as_ref().map(Arg::View));
        args.push(Arg::U32(MODEL.vocabulary as u32));
        self.function.launch(&grid, &args, stream).map_err(error)
    }
}

/// Where one operator left its update in the scratch of its pass, a decode
/// row's or a prompt block's. A routed branch leaves two places whose sum is
/// the update.
struct Update {
    at: usize,
    extra: Option<usize>,
}

fn row_fits(row: &[f32]) -> bool {
    row.len() == WIDTH && row.iter().all(|v| v.is_finite())
}

/// All operators refer to one authenticated target. Host allowance covers
/// decoded vector payloads separately from per-device work and lookup tables.
/// A target row or prompt block in progress keeps `failed` set and names its
/// last turn and its rows. Only its own next call goes on, and a drop in
/// between waits for the card.
pub struct NanoOperators {
    weights: Arc<NanoArenas>,
    gains: Gains,
    /// The embedding, on the card of the first layer.
    lookup: Option<Lookup>,
    residual: Residual,
    recurrence: Recurrence,
    /// The picks, on the card of the head.
    picks: Option<CardPicks>,
    products: NanoFeedForward,
    experts: NanoExperts,
    turn: Option<(usize, NanoTurn)>,
    failed: bool,
}

pub(super) fn gain(rows: u64, name: &str) -> bool {
    rows == 1 || name.ends_with(".hc_attn_mix.weight") || name.ends_with(".hc_ffn_mix.weight")
}

/// Refuse a tensor whose type no program of its place reads. The price of a target asks this of every tensor, so that such a
/// file is refused before the card or the host has given any memory for it.
pub(super) fn readable(name: &str, shape: &NanoRowGeometry) -> Result<(), EngineError> {
    let code = shape.ggml_type;
    // The norms of the index and the convolution are read in the file's FP32, where the other vectors are decoded first.
    let raw =
        name.ends_with(".ssm_conv1d.weight") || (shape.rows == 1 && name.contains(".indexer."));
    let read = if raw {
        code == 0
    } else if gain(shape.rows, name) {
        matches!(code, 0 | 30)
    } else if name == "token_embd.weight" {
        nano_embedding_reads(code)
    } else if name.ends_with("_exps.weight") {
        nano_bank_reads(code)
    } else {
        nano_matrix_reads(code)
    };
    if read {
        return Ok(());
    }
    Err(EngineError(format!(
        "no Nano program on this card reads {name} in type {code}"
    )))
}

fn vector<'a>(gains: &'a Gains, index: usize, key: &str) -> Result<&'a [f32], EngineError> {
    let row = gains.get(index).and_then(|gains| gains.get(key));
    row.map(Vec::as_slice)
        .ok_or_else(|| "missing Nano vector".into())
}

fn vectors(
    weights: &NanoArenas,
    m: &[ManifestTensorDescriptor],
    left: &mut u64,
) -> Result<Gains, EngineError> {
    let mut gains = vec![BTreeMap::new(); MODEL.layers + 1];
    let scope = weights.scope(m);
    for t in m {
        let g = t.nano_row_geometry().map_err(error)?;
        if !gain(g.rows, &t.name) || !scope.holds(t.span, t.offset) {
            continue;
        }
        let (layer, key) = if let Some(rest) = t.name.strip_prefix("blk.") {
            let (n, key) = rest.split_once('.').ok_or("invalid Nano gain name")?;
            (n.parse::<usize>().map_err(error)?, key)
        } else {
            (MODEL.layers, t.name.as_str())
        };
        let count = g
            .rows
            .checked_mul(g.columns)
            .ok_or("Nano vector overflow")?;
        *left = left
            .checked_sub(count.checked_mul(4).ok_or("Nano vector size")?)
            .ok_or("Nano vector budget exhausted")?;
        let mut bytes = vec![0; usize::try_from(t.length).map_err(error)?];
        if weights.read(t.span, t.offset, &mut bytes)? != 0 {
            return Err("invalid Nano constant placement".into());
        }
        let data: Vec<f32> = match g.ggml_type {
            0 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            30 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                .collect(),
            _ => return Err("unsupported Nano constant type".into()),
        };
        if data.len() as u64 != count || !data.iter().all(|v| v.is_finite()) {
            return Err("invalid Nano constant".into());
        }
        if gains
            .get_mut(layer)
            .ok_or("invalid Nano vector index")?
            .insert(key.to_owned(), data)
            .is_some()
        {
            return Err("duplicate Nano gain".into());
        }
    }
    Ok(gains)
}

impl NanoOperators {
    pub fn bind(
        weights: Arc<NanoArenas>,
        m: &[ManifestTensorDescriptor],
        device: &[u64],
        mut host: u64,
    ) -> Result<(Self, Vec<u64>, u64), EngineError> {
        if device.is_empty() || device.len() != weights.buffers.len() {
            return Err("unbound Nano operators".into());
        }
        let mut gains = vectors(&weights, m, &mut host)?;
        if weights.part.is_head() {
            session::one_stream(&mut gains)?;
        }
        let mut left = device.to_vec();
        let cards = weights.buffers.iter().zip(&mut left).enumerate();
        let tables = cards.map(|(rank, (buffer, left))| {
            LaneTables::bind(
                buffer.card(),
                &tables::encodings(weights.scope(m), rank)?,
                left,
            )
        });
        let tables = tables.collect::<Result<Vec<_>, _>>()?;
        let (experts, mut left) = if weights.owned {
            (NanoExperts::elsewhere(Arc::clone(&weights)), left)
        } else {
            NanoExperts::bind(weights.clone(), m, &left, &tables)?
        };
        let recurrence = Recurrence::bind(&weights, m, &gains, &mut left[0])?;
        let residual = Residual::bind(
            recurrence.residual_room()?,
            &gains,
            weights.layers(),
            weights.prompt().codes.is_some(),
        )?;
        let lookup = if weights.embeds() {
            Some(Lookup::bind(&weights, m, &mut left[0], &tables[0])?)
        } else {
            None
        };
        let (products, remainder) = NanoFeedForward::bind(weights.clone(), m, left[0], &tables[0])?;
        left[0] = remainder;
        let picks = if weights.scores() {
            debit(&mut left[0], picks::WORK)?;
            let short = if weights.part.screens(weights.copies)
                && m.iter().any(|t| {
                    t.nano_row_geometry()
                        .is_ok_and(|shape| short::shortens(&t.name, &shape))
                }) {
                for bytes in short::WORK {
                    debit(&mut left[0], bytes)?;
                }
                Some(ShortPicks::bind(products.vocabulary()?)?)
            } else {
                None
            };
            Some(CardPicks::bind(
                products.scores()?,
                products.scores_rows()?,
                short,
            )?)
        } else {
            None
        };
        Ok((
            Self {
                weights,
                gains,
                lookup,
                recurrence,
                residual,
                picks,
                products,
                experts,
                turn: None,
                failed: false,
            },
            left,
            host,
        ))
    }

    fn lookup(&self) -> Result<&Lookup, EngineError> {
        let lookup = self.lookup.as_ref();
        lookup.ok_or_else(|| "this Nano stage embeds no token".into())
    }

    fn picks(&self) -> Result<&CardPicks, EngineError> {
        let picks = self.picks.as_ref();
        picks.ok_or_else(|| "this Nano stage has no head".into())
    }

    /// Queue the embeddings of a pass's rows, a decode row's to its own place and those of several to the start of their
    /// scratch.
    fn look_up(
        &mut self,
        tokens: &[RowToken],
        pass: NanoTurn,
        uploads: &mut Uploads,
    ) -> Result<(), EngineError> {
        let l = self.lookup()?;
        if self.failed || pass.tokens() != tokens.len() || !self.products.admits(pass) {
            return Err("invalid Nano lookup".into());
        }
        let out = match pass {
            NanoTurn::Row => l.output.view(0, 4 * WIDTH)?,
            NanoTurn::Rows(_) | NanoTurn::Block(_) => self.products.rows(ROW_AT, pass)?,
        };
        let put = &mut |view: &DeviceView<'_>, bytes: &[u8]| uploads.put(view, bytes);
        let queued = l.queue(&self.weights.buffers[0], tokens, &out, put, None);
        self.failed = true;
        queued
    }

    pub fn vector(&self, layer: Option<usize>, key: &str) -> Result<&[f32], EngineError> {
        let index = match layer {
            Some(i) if i <= MODEL.layers => i,
            None => MODEL.layers,
            _ => return Err("invalid Nano vector index".into()),
        };
        vector(&self.gains, index, key)
    }

    pub fn feed_forward(
        &mut self,
        id: usize,
        row: &[f32],
        shortcut: Option<&[f32]>,
    ) -> Result<[f32; WIDTH], EngineError> {
        let invalid = || EngineError::from("invalid Nano branch input");
        let (_, branch) = branches(id).ok_or_else(invalid)?;
        let routed = match (branch, shortcut) {
            (1, None) => None,
            (2, Some(x)) if row_fits(x) => Some(x),
            _ => return Err(invalid()),
        };
        if self.failed || !row_fits(row) {
            return Err(invalid());
        }
        self.failed = true;
        self.products.load(ROW_AT, row)?;
        if let Some(x) = routed {
            self.products.load(SHORTCUT_AT, x)?;
        }
        let update = self.queue_feed_forward(id)?;
        let mut out = self.products.fetch(update.at)?;
        if let Some(at) = update.extra {
            for (sum, v) in out.iter_mut().zip(self.products.fetch(at)?) {
                *sum += v;
            }
        }
        if !row_fits(&out) {
            return Err(invalid());
        }
        self.failed = false;
        Ok(out)
    }

    /// Queue one feed-forward branch and leave its update on the coordinator.
    /// The row at the scratch start feeds the dense or the shared branch, and
    /// the shortcut row feeds the router.
    fn queue_feed_forward(&mut self, id: usize) -> Result<Update, EngineError> {
        self.queue_experts(id)?;
        self.finish_feed_forward(id)
    }

    /// Queue the expert branch of a routed layer from the shortcut row before its attention, where one card with every expert
    /// picks them itself and forks so early. Nothing is queued for any other layer or target.
    fn queue_experts(&mut self, id: usize) -> Result<(), EngineError> {
        let routed = branches(id).is_some_and(|(_, branch)| branch == 2);
        if !routed || !self.experts.early() {
            return Ok(());
        }
        self.fork_experts(id)
    }

    /// Queue the choice of the experts and their pairs beside what the default stream runs next, and with an early fork the
    /// rest of the branch too.
    fn fork_experts(&mut self, id: usize) -> Result<(), EngineError> {
        let target = self.residual.packet()?;
        let correction = self.residual.correction(id)?;
        let head = target.part(0, NANO_PACKET_HEAD)?;
        let scores = if self.experts.early() {
            let side = self.experts.side()?;
            side.fork()?;
            self.products.queue_router(id, side.stream()?.as_deref())?
        } else {
            let scores = self.products.queue_router(id, None)?;
            self.experts.side()?.fork()?;
            scores
        };
        self.experts
            .choose((id, 1), [&scores, &correction, &head])?;
        if self.experts.early() {
            self.sum_experts(id)?;
        }
        self.experts.side()?.end()
    }

    /// Queue the sum of the experts' rows and its expansion where the branch runs.
    fn sum_experts(&mut self, id: usize) -> Result<(), EngineError> {
        let (target, latent) = (self.residual.packet()?, self.products.latent()?);
        let local = self.experts.local(1)?;
        let side = if self.experts.early() {
            self.experts.side()?.stream()?
        } else {
            None
        };
        self.residual
            .reduce(id, [&target, &local, &latent], side.as_deref())?;
        self.products.expand(id, side.as_deref())?;
        Ok(())
    }

    /// [`Self::queue_experts`] for the decode rows of a pass.
    fn queue_experts_rows(&mut self, id: usize, pass: NanoTurn) -> Result<(), EngineError> {
        let routed = branches(id).is_some_and(|(_, branch)| branch == 2);
        if !routed || !self.experts.early() {
            return Ok(());
        }
        self.fork_experts_rows(id, pass)
    }

    /// [`Self::fork_experts`] for the decode rows of a pass.
    fn fork_experts_rows(&mut self, id: usize, pass: NanoTurn) -> Result<(), EngineError> {
        let rows = pass.tokens();
        let correction = self.residual.correction(id)?;
        let [scores, packet] = if self.experts.early() {
            let side = self.experts.side()?;
            side.fork()?;
            let stream = side.stream()?;
            self.products
                .queue_router_rows(id, pass, stream.as_deref())?
        } else {
            let router = self.products.queue_router_rows(id, pass, None)?;
            self.experts.side()?.fork()?;
            router
        };
        let heads = packet.part(0, rows * NANO_PACKET_HEAD)?;
        self.experts
            .choose((id, rows), [&scores, &correction, &heads])?;
        if self.experts.early() {
            self.sum_experts_rows(id, pass)?;
        }
        self.experts.side()?.end()
    }

    /// [`Self::sum_experts`] for the decode rows of a pass.
    fn sum_experts_rows(&mut self, id: usize, pass: NanoTurn) -> Result<(), EngineError> {
        let local = self.experts.local(pass.tokens())?;
        let [target, latents] = self.products.reduction(pass)?;
        let side = if self.experts.early() {
            self.experts.side()?.stream()?
        } else {
            None
        };
        self.residual
            .reduce(id, [&target, &local, &latents], side.as_deref())?;
        self.products.expand_beside(id, pass, side.as_deref())?;
        Ok(())
    }

    /// Queue the rest of a feed-forward branch behind [`Self::queue_experts`]. Where the host picks the experts, the
    /// router's scores and latent row and the peers' expert rows cross to it.
    fn finish_feed_forward(&mut self, id: usize) -> Result<Update, EngineError> {
        let invalid = || EngineError::from("invalid Nano branch input");
        match branches(id).ok_or_else(invalid)?.1 {
            1 => {
                let at = self.products.dense(id)?;
                return Ok(Update { at, extra: None });
            }
            2 => {}
            _ => return Err(invalid()),
        }
        let (at, expanded) = if self.experts.chooses() {
            let early = self.experts.early();
            if !early {
                self.fork_experts(id)?;
            }
            let shared = self.products.queue_shared(id)?;
            self.experts.side()?.join()?;
            if !early {
                self.sum_experts(id)?;
            }
            (shared, EXPANDED_AT)
        } else {
            let target = self.residual.packet()?;
            let bias = self.gains[id].get("exp_probs_b.bias").ok_or_else(invalid)?;
            let ((order, weights), latent, shared) = self.products.route(id, bias)?;
            let latent = latent.as_slice().try_into().map_err(|_| invalid())?;
            target.write(&self.experts.gather(id, &order, latent, &weights)?)?;
            let (local, latent) = (self.experts.local(1)?, self.products.latent()?);
            self.residual.reduce(id, [&target, &local, &latent], None)?;
            (shared, self.products.expand(id, None)?)
        };
        Ok(Update {
            at,
            extra: Some(expanded),
        })
    }
}
impl Drop for NanoOperators {
    fn drop(&mut self) {
        // Scores may be queued and unread, and kept rows beside them.
        let _ = self.settle_kept();
        let _ = self.weights.buffers[0].card().synchronize();
    }
}

/// The picks of the rows of a wide pass whose slices wait for their experts, and where a plan rounds its rows, whose word was
/// raised by then. No expert may read such a row.
#[derive(Default)]
struct SlicePicks {
    routes: Vec<GateRoute>,
    raised: Vec<bool>,
}

#[path = "nano_context.rs"]
mod context;
#[path = "nano_owned.rs"]
mod owned;
pub(crate) use owned::{HEAD_INPUTS, LANES, NanoOwner, NanoRooms, PLANES};
#[path = "nano_passes.rs"]
mod passes;
#[path = "nano_session.rs"]
mod session;
pub(in crate::nano_arena) use session::HEAD_TOKENS;
pub(crate) use session::HeadPick;
pub use session::{HEAD_ROWS, NanoSession, SeatRows, nano_head_bytes, nano_head_ends_drafts};
#[path = "nano_span.rs"]
mod span;
pub(crate) use span::PageCopy;
#[cfg(test)]
pub(super) use span::tests as span_tests;
pub(crate) use span::{Drafts, READOUT};
pub use span::{GROUP_ROWS, HeadInput, NanoSpan, ROUND_ROWS, Readout, SpanRow, SpanRun, SpanToken};
pub(super) use span::{GROUP_SLOTS, beside, pinned};

impl NanoOperators {
    /// Queue the router of a routed layer's block, whose rows are there before its attention operator. The host then
    /// chooses the experts while the coordinator runs that operator and the shared branch.
    fn queue_router_rows(&mut self, id: usize, tokens: usize) -> Result<(), EngineError> {
        let pass = NanoTurn::Block(tokens);
        self.products.score_rows(id, pass, !self.experts.coded(id))
    }

    /// `queue_feed_forward` for a prompt block whose router is queued. The coordinator runs the shared branch while the
    /// host picks the experts of every row and packs them by matrix.
    fn queue_feed_forward_rows(&mut self, id: usize, tokens: usize) -> Result<Update, EngineError> {
        let invalid = || EngineError::from("invalid Nano branch block");
        let pass = NanoTurn::Block(tokens);
        match branches(id).ok_or_else(invalid)?.1 {
            1 => {
                let at = self.products.dense_rows(id, pass)?;
                return Ok(Update { at, extra: None });
            }
            2 => {}
            _ => return Err(invalid()),
        }
        let bias = self.gains[id].get("exp_probs_b.bias").ok_or_else(invalid)?;
        let coded = self.experts.coded(id);
        let routed = self.products.route_rows(id, pass, bias)?;
        let (routes, weights): (Vec<_>, Vec<_>) = routed.routes.into_iter().unzip();
        let [target, latents] = self.products.reduction(pass)?;
        let packet = if let Some(rows) = self.products.rounded_latents(tokens)? {
            self.experts
                .gather_rounded(id, &routes, &rows, &weights, &routed.raised)?
        } else {
            let latent = if coded {
                let (plane, coding) = self.products.latents(tokens)?.ok_or_else(invalid)?;
                Latents::Card(plane, coding)
            } else {
                Latents::Host(routed.latents.ok_or_else(invalid)?)
            };
            self.experts
                .gather_block(&target, id, &routes, &latent, &weights)?
        };
        let local = self.experts.local(tokens)?;
        target.write(&packet)?;
        self.residual
            .reduce(id, [&target, &local, &latents], None)?;
        let [at, expanded] = self.products.expand_rows(id, pass)?;
        Ok(Update {
            at,
            extra: Some(expanded),
        })
    }

    /// Whether the slices of a prompt pass read the experts of the layer together.
    fn joins(&self, id: usize) -> bool {
        self.experts.joins(id)
    }

    /// Queue what of a routed layer's feed-forward a slice of `rows` rows runs before the experts, and bring the picks of its rows
    /// behind those of the slices before. Its router is queued, and [`Self::join_experts`] takes the picks of every slice of the pass.
    fn begin_feed_forward(
        &mut self,
        id: usize,
        rows: usize,
        picks: &mut SlicePicks,
    ) -> Result<(), EngineError> {
        let bias = self.gains[id].get("exp_probs_b.bias");
        let bias = bias.ok_or("invalid Nano branch slice")?;
        let pass = NanoTurn::Block(rows);
        let routed = self.products.route_rows(id, pass, bias)?;
        self.products.wait_for_experts(id, pass)?;
        picks.routes.extend(routed.routes);
        picks.raised.extend(routed.raised);
        Ok(())
    }

    /// Queue the experts of every row of a pass, whose slices of so many rows [`Self::begin_feed_forward`] began, and the sums
    /// that each row takes away. Nothing of the pass stays in the experts' room.
    fn join_experts(
        &mut self,
        id: usize,
        slices: &[usize],
        picks: &SlicePicks,
    ) -> Result<(), EngineError> {
        let all = picks.routes.len();
        let own = |(slice, &rows): (usize, &usize)| {
            let first = slices[..slice].iter().sum::<usize>();
            (slice, first, rows)
        };
        for (slice, first, rows) in slices.iter().enumerate().map(own) {
            let latents = self.products.waiting_latents(slice, rows)?;
            self.experts.place_latents([first, all], &latents)?;
        }
        let (routes, weights): (Vec<_>, Vec<_>) = picks.routes.iter().copied().unzip();
        self.experts.join(id, &routes, &weights, &picks.raised)?;
        for (slice, first, rows) in slices.iter().enumerate().map(own) {
            let sums = self.products.waiting_sums(slice, rows)?;
            let [packet, lines] = self.experts.joined([first, all], rows)?;
            self.residual.reduce(id, [&packet, &lines, &sums], None)?;
        }
        Ok(())
    }

    /// Queue the rest of the feed-forward of a slice of `rows` rows behind the experts of its pass.
    fn end_feed_forward(&mut self, id: usize, rows: usize) -> Result<Update, EngineError> {
        let pass = NanoTurn::Block(rows);
        let [at, expanded] = self.products.expand_rows(id, pass)?;
        Ok(Update {
            at,
            extra: Some(expanded),
        })
    }

    /// `finish_feed_forward` for the decode rows of a pass on one card with every expert, which picks those of each row.
    fn queue_feed_forward_pass(
        &mut self,
        id: usize,
        pass: NanoTurn,
    ) -> Result<Update, EngineError> {
        let invalid = || EngineError::from("invalid Nano branch pass");
        match branches(id).ok_or_else(invalid)?.1 {
            1 => {
                let at = self.products.dense_rows(id, pass)?;
                return Ok(Update { at, extra: None });
            }
            2 if self.experts.chooses() => {}
            _ => return Err(invalid()),
        }
        let early = self.experts.early();
        if !early {
            self.fork_experts_rows(id, pass)?;
        }
        let at = self.products.queue_shared_rows(id, pass)?;
        self.experts.side()?.join()?;
        if !early {
            self.sum_experts_rows(id, pass)?;
        }
        let expanded = self.products.expanded(pass);
        Ok(Update {
            at,
            extra: Some(expanded),
        })
    }
}
