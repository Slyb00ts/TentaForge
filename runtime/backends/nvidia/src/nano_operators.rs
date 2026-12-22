// =============================================================================
// File: nano_operators.rs
// Description: Nano token embedding, immutable gains and routed feed-forward.
// Example: let embedding = operators.embedding(token)?;
// =============================================================================

use super::products::{ROW_AT, SHORTCUT_AT};
use super::{NanoArenas, NanoExperts, NanoFeedForward, Projection, error};
use crate::driver::{Arg, CLASS_GRANULE, DeviceBuffer, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_product::{
    nano_embedding_q6, nano_embedding_q6_grid, nano_packed_embedding, nano_packed_embedding_grid,
};
use crate::engine::{EngineError, target_of};
use crate::kernel::LaunchConfig;
use std::collections::BTreeMap;
use std::sync::Arc;
use tenta_core_types::ModelShape;
use tenta_execution_artifact::{ExecutionManifest, nemochonk_branches};

#[path = "nano_recurrence.rs"]
mod recurrence;
use recurrence::Recurrence;

#[path = "nano_residual.rs"]
mod residual;
use residual::Residual;

const MODEL: ModelShape = ModelShape::nemochonk_nano();
const WIDTH: usize = MODEL.hidden;
type Gains = Vec<BTreeMap<String, Vec<f32>>>;

struct Lookup {
    function: Arc<LoadedKernel>,
    grid: LaunchConfig,
    stride: usize,
    offset: usize,
    rows: usize,
    output: DeviceBuffer,
    map: Option<DeviceBuffer>,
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
        m: &ExecutionManifest,
        left: &mut u64,
    ) -> Result<Self, EngineError> {
        let t = m
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .ok_or("missing Nano embedding")?;
        let g = t.nano_row_geometry().map_err(error)?;
        let (rank, start, len) = weights.resident(t.span, t.offset, g.rows)?;
        if rank != 0 || len != t.length || g.columns != WIDTH as u64 {
            return Err("invalid Nano embedding placement".into());
        }
        let stride = usize::try_from(g.stride).map_err(error)?;
        let card = weights.buffers[rank].card();
        let target = target_of(card)?;
        let code = g.ggml_type;
        let size = WIDTH * 4;
        debit(left, size)?;
        let map = if code == 12 {
            let registry = tenta_quant::NumericRegistry::with_standard_formats().map_err(error)?;
            let raw = tenta_quant::packed_lanes::compile(&registry, code)
                .ok_or("missing Nano lookup map")?;
            debit(left, raw.len())?;
            let buffer = card.alloc(raw.len())?;
            buffer.write(&raw)?;
            Some(buffer)
        } else {
            None
        };
        let (kernel, grid) = if code == 14 {
            (
                nano_embedding_q6(target),
                nano_embedding_q6_grid([stride, size]),
            )
        } else {
            (
                nano_packed_embedding(target, code),
                nano_packed_embedding_grid(
                    code,
                    [stride, size, map.as_ref().map_or(0, |m| m.len())],
                ),
            )
        };
        let grid = grid.ok_or("unsupported Nano embedding")?;
        let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
        let function = ModuleMap::new()
            .load(card, &kernel.descriptor, &kernel.image)
            .map_err(error)?;
        Ok(Self {
            function,
            grid,
            stride,
            offset: usize::try_from(start).map_err(error)?,
            rows: usize::try_from(g.rows).map_err(error)?,
            output: card.alloc(size)?,
            map,
        })
    }
}

/// Where one operator left its update in the coordinator's scratch. A routed
/// branch leaves two rows whose sum is the update.
struct Update {
    at: usize,
    extra: Option<usize>,
}

fn row_fits(row: &[f32]) -> bool {
    row.len() == WIDTH && row.iter().all(|v| v.is_finite())
}

/// All operators refer to one authenticated target. Host allowance covers
/// decoded vector payloads separately from per-device work and lookup tables.
/// A target row in progress keeps `failed` set and names its last turn. Only
/// its own next call goes on, and a drop in between waits for the card.
pub struct NanoOperators {
    weights: Arc<NanoArenas>,
    gains: Arc<Gains>,
    lookup: Lookup,
    residual: Residual,
    recurrence: Recurrence,
    products: NanoFeedForward,
    experts: NanoExperts,
    turn: Option<usize>,
    failed: bool,
}

fn gain(rows: u64, name: &str) -> bool {
    rows == 1 || name.ends_with(".hc_attn_mix.weight") || name.ends_with(".hc_ffn_mix.weight")
}

fn vectors(
    weights: &NanoArenas,
    m: &ExecutionManifest,
    left: &mut u64,
) -> Result<Gains, EngineError> {
    let mut gains = vec![BTreeMap::new(); MODEL.layers + 1];
    for t in &m.tensors {
        let g = t.nano_row_geometry().map_err(error)?;
        if !gain(g.rows, &t.name) {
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
        m: &ExecutionManifest,
        device: &[u64],
        mut host: u64,
    ) -> Result<(Self, Vec<u64>, u64), EngineError> {
        if device.is_empty()
            || device.len() != weights.buffers.len()
            || m.content_address().map_err(error)? != weights.address
        {
            return Err("unbound Nano operators".into());
        }
        let gains = vectors(&weights, m, &mut host)?;
        let (experts, mut left) = NanoExperts::bind(weights.clone(), m, device)?;
        let recurrence = Recurrence::bind(&weights, m, &gains, &mut left[0])?;
        let residual = Residual::bind(recurrence.residual_room()?, &gains)?;
        let lookup = Lookup::bind(&weights, m, &mut left[0])?;
        let (products, remainder) = NanoFeedForward::bind(weights.clone(), m, left[0])?;
        left[0] = remainder;
        Ok((
            Self {
                weights,
                gains: Arc::new(gains),
                lookup,
                recurrence,
                residual,
                products,
                experts,
                turn: None,
                failed: false,
            },
            left,
            host,
        ))
    }

    pub fn embedding(&mut self, token: usize) -> Result<[f32; WIDTH], EngineError> {
        self.look_up(token)?;
        let mut bytes = [0u8; WIDTH * 4];
        self.lookup.output.view(0, 4 * WIDTH)?.read(&mut bytes)?;
        let out: [f32; WIDTH] =
            std::array::from_fn(|i| f32::from_le_bytes(bytes.as_chunks::<4>().0[i]));
        if !row_fits(&out) {
            return Err("nonfinite Nano embedding".into());
        }
        self.failed = false;
        Ok(out)
    }

    /// Queue one lookup and leave its row on the coordinator.
    fn look_up(&mut self, token: usize) -> Result<(), EngineError> {
        let l = &self.lookup;
        if self.failed || token >= l.rows {
            return Err("invalid Nano lookup".into());
        }
        let start = token
            .checked_mul(l.stride)
            .and_then(|b| l.offset.checked_add(b))
            .ok_or("Nano embedding offset")?;
        let src = self.weights.buffers[0].view(start, l.stride)?;
        let dst = l.output.view(0, 4 * WIDTH)?;
        let mut args = vec![Arg::View(&src), Arg::View(&dst)];
        if let Some(map) = &l.map {
            args.push(Arg::Ptr(map));
        }
        self.failed = true;
        l.function.launch(&l.grid, &args, None).map_err(error)
    }

    pub fn vector(&self, layer: Option<usize>, key: &str) -> Result<&[f32], EngineError> {
        let index = match layer {
            Some(i) if i < MODEL.layers => i,
            None => MODEL.layers,
            _ => return Err("invalid Nano vector index".into()),
        };
        self.gains[index]
            .get(key)
            .map(Vec::as_slice)
            .ok_or_else(|| "missing Nano vector".into())
    }

    pub fn feed_forward(
        &mut self,
        id: usize,
        row: &[f32],
        shortcut: Option<&[f32]>,
    ) -> Result<[f32; WIDTH], EngineError> {
        let invalid = || EngineError::from("invalid Nano branch input");
        let (_, branch) = nemochonk_branches(id).ok_or_else(invalid)?;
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
    /// the shortcut row feeds the router. Only the router's scores and latent
    /// row and the peers' expert rows cross to the host, which picks the
    /// experts.
    fn queue_feed_forward(&mut self, id: usize) -> Result<Update, EngineError> {
        use tenta_schedule::nemochonk as schedule;
        let invalid = || EngineError::from("invalid Nano branch input");
        match nemochonk_branches(id).ok_or_else(invalid)?.1 {
            1 => {
                let at = self.products.dense(id)?;
                return Ok(Update { at, extra: None });
            }
            2 => {}
            _ => return Err(invalid()),
        }
        let bias = self.gains[id].get("exp_probs_b.bias").ok_or_else(invalid)?;
        let [scores, latent]: [Vec<f32>; 2] =
            self.products.route(id)?.try_into().map_err(|_| invalid())?;
        let (order, weights) = schedule::expert_route(&scores, bias).ok_or_else(invalid)?;
        let latent = latent.as_slice().try_into().map_err(|_| invalid())?;
        let packet = self.experts.gather(id, &order, latent, &weights)?;
        self.residual.reduce(
            id,
            &packet,
            &self.experts.local()?,
            &self.products.latent()?,
        )?;
        let [at, expanded] = self.products.expand(id)?;
        Ok(Update {
            at,
            extra: Some(expanded),
        })
    }
}
impl Drop for NanoOperators {
    fn drop(&mut self) {
        if self.failed {
            let _ = self.lookup.output.card().synchronize();
        }
    }
}

#[path = "nano_context.rs"]
mod context;
#[path = "nano_session.rs"]
mod session;
pub use session::NanoSession;

impl NanoOperators {
    /// `embedding` for the rows of a prompt block, gathered on the card and read once.
    pub(super) fn embedding_rows(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        let l = &self.lookup;
        if self.failed || tokens.iter().any(|&t| t as usize >= l.rows) {
            return Err("invalid Nano lookup".into());
        }
        let mut places = Vec::with_capacity(tokens.len());
        for (i, &token) in tokens.iter().enumerate() {
            let start = (token as usize)
                .checked_mul(l.stride)
                .and_then(|b| l.offset.checked_add(b))
                .ok_or("Nano embedding offset")?;
            let src = self.weights.buffers[0].view(start, l.stride)?;
            places.push((src, self.products.block_row(i)?));
        }
        self.failed = true;
        for (src, dst) in &places {
            let mut args = vec![Arg::View(src), Arg::View(dst)];
            if let Some(map) = &l.map {
                args.push(Arg::Ptr(map));
            }
            l.function.launch(&l.grid, &args, None).map_err(error)?;
        }
        let out = self.products.block_rows(tokens.len())?;
        if !out.iter().all(|v| v.is_finite()) {
            return Err("nonfinite Nano embedding".into());
        }
        self.failed = false;
        Ok(out)
    }

    /// `feed_forward` for the rows of a prompt block, `[tokens, hidden]` in and out. The coordinator runs
    /// the shared branch while the experts are packed and run.
    pub(super) fn feed_forward_rows(
        &mut self,
        id: usize,
        x: &[f32],
        shortcut: Option<&[f32]>,
    ) -> Result<Vec<f32>, EngineError> {
        use tenta_schedule::nemochonk as schedule;
        use tenta_schedule::routed::RoutedOrder;
        let invalid = || EngineError::from("invalid Nano branch block");
        let (_, branch) = nemochonk_branches(id).ok_or_else(invalid)?;
        let tokens = x.len() / WIDTH;
        if self.failed
            || x.len() != tokens * WIDTH
            || !(2..=self.products.most_rows()).contains(&tokens)
            || !x.iter().all(|v| v.is_finite())
        {
            return Err(invalid());
        }
        let shortcut = match (branch, shortcut) {
            (1, None) => {
                self.failed = true;
                let output = self.products.run_rows(id, x)?;
                self.failed = false;
                return Ok(output);
            }
            (2, Some(rows)) if rows.len() == x.len() && rows.iter().all(|v| v.is_finite()) => rows,
            _ => return Err(invalid()),
        };
        let bias = self.gains[id].get("exp_probs_b.bias").ok_or_else(invalid)?;
        let gain = self.gains[id]
            .get("ffn_routed_norm.weight")
            .ok_or_else(invalid)?;
        self.failed = true;
        let [scores, latent]: [Vec<f32>; 2] = self
            .products
            .route_rows(id, shortcut, x)?
            .try_into()
            .map_err(|_| invalid())?;
        let (routes, weights): (Vec<_>, Vec<_>) = scores
            .chunks_exact(scores.len() / tokens)
            .map(|row| schedule::expert_route(row, bias))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(invalid)?
            .into_iter()
            .unzip();
        let (values, shared) = self.experts.beside_block(id, &routes, &latent, || {
            self.products.shared_rows(id, tokens)
        })?;
        // The experts already answer in gate order, so every slot is its own position.
        let slots = u32::try_from(values.len()).map_err(error)?;
        let slots: Vec<_> = (0..slots).collect();
        let plan = RoutedOrder {
            order: slots.clone(),
            slot_of: slots,
            offsets: Vec::new(),
            work: Vec::new(),
        };
        let out = schedule::routed_rows(
            &weights,
            &plan,
            values.as_flattened(),
            gain,
            shared,
            |rows| {
                self.products
                    .project_rows(id, Projection::Expand, rows)?
                    .pop()
                    .ok_or_else(invalid)
            },
            invalid,
        )?;
        self.failed = false;
        Ok(out)
    }
}
