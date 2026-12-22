// =============================================================================
// File: nano_experts.rs
// Description: Execute Nano expert pairs on their rank and restore gate order.
// Example: let rows = experts.run(layer, &selection, &latent)?;
// =============================================================================

use super::{NanoArenas, products::BLOCK_ROWS};
use crate::driver::{Arg, CLASS_GRANULE, DeviceBuffer, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_product::{down_descriptors, experts, nano_up, pack_experts};
use crate::engine::{EngineError, target_of};
use crate::kernel::LaunchConfig;
use crate::nano_cache::MIN_SLOTS as ROUTES;
use std::collections::BTreeMap;
use std::sync::Arc;
use tenta_execution_artifact::{ExecutionManifest, nemochonk_branches};
use tenta_quant::NumericRegistry;
use tenta_tensor_parallel::{nemochonk::expert_dispatch, partition::floor_partition};

const EXPERT_WIDTH: usize = 768;
const INNER: usize = 4096;

const HEADER: usize = 16;
const MAX_INPUT: usize = BLOCK_ROWS * (2 * HEADER * ROUTES + 4 * EXPERT_WIDTH + 4 * ROUTES * INNER);
const MAX_RESULT: usize = BLOCK_ROWS * ROUTES * 4 * EXPERT_WIDTH;
pub(super) const WORK: usize = MAX_INPUT + MAX_RESULT;

/// `offset` and `bytes` name what a launch indexes: a rank's whole share of
/// the bank, or its slots when `source` names the host copy behind them.
struct Bank {
    code: u32,
    offset: usize,
    bytes: usize,
    source: Option<Source>,
    function: Arc<LoadedKernel>,
    table: Option<Arc<DeviceBuffer>>,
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

/// The expert slots of a cached target and the stream that fills them. The
/// stream is of the blocking kind, so a fill runs after the launches queued
/// before it and before the launches queued behind. It is `Send` but not
/// `Sync`. The mutex gives `Sync` back to the types that hold it, and is never
/// locked, because only an exclusive borrow reaches the stream. The stream
/// comes first: it waits for queued fills when it drops, before the slots go.
struct Cache {
    stream: std::sync::Mutex<crate::driver::Stream>,
    slots: crate::nano_cache::Bound<DeviceBuffer>,
}

impl Cache {
    /// Take the slots of a cached target for good. A whole target has none.
    fn bind(arenas: &NanoArenas) -> Result<Option<Self>, EngineError> {
        let Some(store) = &arenas.experts else {
            return Ok(None);
        };
        let layers = (0..tenta_core_types::ModelShape::nemochonk_nano().layers)
            .filter(|&layer| nemochonk_branches(layer).is_some_and(|(_, branch)| branch == 2));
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
            slots,
        }))
    }

    /// Queue both banks of every expert that the pending pass misses.
    fn fill(
        &mut self,
        hosts: &[crate::driver::PinnedBuffer],
        pair: [&Bank; 2],
    ) -> Result<(), EngineError> {
        let stream: &crate::driver::Stream = self
            .stream
            .get_mut()
            .map_err(|_| "poisoned Nano fill stream")?;
        let fills = self.slots.fills().ok_or("no pending Nano expert pass")?;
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

/// One synchronous row. Outputs retain gate order and have not yet been
/// weighted. Module residency is outside the supplied per-card allowances.
/// The cache comes first: its stream waits for queued fills when it drops,
/// and only then may the arenas release the banks that those fills read.
pub struct NanoExperts {
    cache: Option<Cache>,
    arenas: Arc<NanoArenas>,
    ranks: Vec<Rank>,
    failed: bool,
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
    pub fn bind(
        arenas: Arc<NanoArenas>,
        manifest: &ExecutionManifest,
        allowances: &[u64],
    ) -> Result<(Self, Vec<u64>), EngineError> {
        if manifest.content_address().map_err(super::error)? != arenas.address
            || allowances.len() != arenas.buffers.len()
        {
            return Err("unbound Nano experts".into());
        }
        // First, so that a second binding is refused before it has any effect.
        let cache = Cache::bind(&arenas)?;
        let mut left = allowances.to_vec();
        let mut ranks = Vec::new();
        let registry = NumericRegistry::with_standard_formats().map_err(super::error)?;
        let modules = ModuleMap::new();
        let cuts = floor_partition(512, left.len()).map_err(super::error)?;
        for (rank, cut) in cuts.iter().enumerate() {
            let card = arenas.buffers[rank].card();
            let target = target_of(card)?;
            price(&mut left[rank], WORK)?;
            let mut layers = BTreeMap::new();
            let mut tables = BTreeMap::new();
            for layer in 0..tenta_core_types::ModelShape::nemochonk_nano().layers {
                if nemochonk_branches(layer).ok_or("missing Nano layer")?.1 != 2 {
                    continue;
                }
                let mut bank = |up: bool| -> Result<Bank, EngineError> {
                    let (direction, rows, cols) = if up {
                        ("up", INNER, EXPERT_WIDTH)
                    } else {
                        ("down", EXPERT_WIDTH, INNER)
                    };
                    let name = format!("blk.{layer}.ffn_{direction}_exps.weight");
                    let t = manifest
                        .tensors
                        .iter()
                        .find(|t| t.name == name)
                        .ok_or("missing Nano expert tensor")?;
                    let shape = arenas
                        .layout
                        .geometry(t.span, t.offset)
                        .map_err(super::error)?;
                    if shape.columns != cols as u64 || shape.rows != (512 * rows) as u64 {
                        return Err("wrong Nano expert shape".into());
                    }
                    let (owner, start, length) = arenas
                        .layout
                        .locate_rows(
                            t.span,
                            t.offset,
                            (cut.start * rows) as u64,
                            (cut.len() * rows) as u64,
                        )
                        .map_err(super::error)?;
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
                    let image = if up {
                        nano_up(target, code, true)
                    } else {
                        experts(target, code)
                    }
                    .map_err(|e| EngineError(format!("{e:?}")))?;
                    let function = modules
                        .load(card, &image.descriptor, &image.image)
                        .map_err(super::error)?;
                    let table = if (12..=23).contains(&code) {
                        if let std::collections::btree_map::Entry::Vacant(slot) = tables.entry(code)
                        {
                            let data = tenta_quant::packed_lanes::compile(&registry, code)
                                .ok_or("missing Nano expert table")?;
                            price(&mut left[rank], data.len())?;
                            let buf = card.alloc(data.len())?;
                            buf.write(&data)?;
                            slot.insert(Arc::new(buf));
                        }
                        Some(Arc::clone(&tables[&code]))
                    } else {
                        None
                    };
                    Ok(Bank {
                        code,
                        offset: usize::try_from(start).map_err(super::error)?,
                        bytes: usize::try_from(length).map_err(super::error)?,
                        source,
                        function,
                        table,
                    })
                };
                layers.insert(layer, [bank(true)?, bank(false)?]);
            }
            ranks.push(Rank {
                layers,
                work: card.alloc(WORK)?,
            });
        }
        Ok((
            Self {
                cache,
                arenas,
                ranks,
                failed: false,
            },
            left,
        ))
    }

    pub fn run(
        &mut self,
        layer: usize,
        route: &[usize; ROUTES],
        latent: &[f32; EXPERT_WIDTH],
    ) -> Result<[[f32; EXPERT_WIDTH]; ROUTES], EngineError> {
        self.beside(layer, route, latent, || Ok(()))
            .map(|(rows, ())| rows)
    }

    /// Enqueue every expert pair, then wait for independent coordinator
    /// work. Outstanding peer reads must drain even if that work fails.
    /// The coordinator's pair comes last. Its packet copy waits for the work
    /// already queued there, and the peers start meanwhile.
    pub(super) fn beside<T>(
        &mut self,
        layer: usize,
        route: &[usize; ROUTES],
        latent: &[f32; EXPERT_WIDTH],
        shared: impl FnOnce() -> Result<T, EngineError>,
    ) -> Result<([[f32; EXPERT_WIDTH]; ROUTES], T), EngineError> {
        if self.failed || !latent.iter().all(|v| v.is_finite()) {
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
            let header = HEADER * n;
            let split = header + 4 * EXPERT_WIDTH;
            let mut bytes = vec![0; split + header];
            let activation = 4 * n * INNER;
            let out = 4 * n * EXPERT_WIDTH;
            let u = pack_experts(
                up.code,
                EXPERT_WIDTH as u32,
                up.bytes as u64,
                &ids,
                latent,
                activation,
                &mut bytes[..split],
            )
            .ok_or("invalid Nano expert up packet")?;
            let d = down_descriptors(
                down.code,
                down.bytes as u64,
                &ids,
                activation,
                out,
                &mut bytes[split..],
            )
            .ok_or("invalid Nano expert down packet")?;
            packets.push((rank, bytes, split, header, activation, out, u, d));
        }
        self.failed = true;
        let result = (|| {
            for (rank, bytes, split, header, activation, out, u, d) in packets.iter().rev() {
                let local = &self.ranks[*rank];
                let [up, down] = &local.layers[&layer];
                if let (Some(cache), Some(store)) = (&mut self.cache, &self.arenas.experts) {
                    cache.fill(&store.banks, [up, down])?;
                }
                let indexed = match &self.cache {
                    Some(cache) => cache.slots.memory(),
                    None => &self.arenas.buffers[*rank],
                };
                local.work.view(0, bytes.len())?.write(bytes)?;
                let launch =
                    |bank: &Bank, grid: &LaunchConfig, x, y, n, m| -> Result<(), EngineError> {
                        let weights = indexed.view(bank.offset, bank.bytes)?;
                        let input = local.work.view(x, n)?;
                        let output = local.work.view(y, m)?;
                        let width = if x == 0 { EXPERT_WIDTH } else { INNER };
                        let mut args = vec![
                            Arg::View(&weights),
                            Arg::View(&input),
                            Arg::View(&output),
                            Arg::U32(width as u32),
                        ];
                        if let Some(table) = &bank.table {
                            args.push(Arg::Ptr(table));
                        }
                        bank.function
                            .launch(grid, &args, None)
                            .map_err(super::error)
                    };
                launch(up, u, 0, bytes.len(), *split, *activation)?;
                launch(down, d, *split, MAX_INPUT, header + activation, *out)?;
            }
            let independent = shared()?;
            let mut rows = [[0f32; EXPERT_WIDTH]; ROUTES];
            for (rank, _, _, _, _, out, _, _) in packets {
                let mut bytes = vec![0; out];
                self.ranks[rank]
                    .work
                    .view(MAX_INPUT, out)?
                    .read(&mut bytes)?;
                for (job, row) in jobs[rank]
                    .iter()
                    .zip(bytes.as_chunks::<{ 4 * EXPERT_WIDTH }>().0)
                {
                    for (dst, word) in rows[job.destination].iter_mut().zip(row.as_chunks::<4>().0)
                    {
                        *dst = f32::from_le_bytes(*word);
                    }
                }
            }
            if !rows.iter().flatten().all(|v| v.is_finite()) {
                return Err(EngineError("nonfinite Nano expert result".into()));
            }
            Ok((rows, independent))
        })();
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

    pub(super) fn beside_block<T>(
        &mut self,
        layer: usize,
        routes: &[[usize; ROUTES]],
        latent: &[f32],
        shared: impl FnOnce() -> Result<T, EngineError>,
    ) -> Result<(Vec<[f32; EXPERT_WIDTH]>, T), EngineError> {
        if self.failed
            || !(1..=BLOCK_ROWS).contains(&routes.len())
            || latent.len() != routes.len() * EXPERT_WIDTH
            || !latent.iter().all(|v| v.is_finite())
        {
            return Err("invalid Nano expert pass".into());
        }
        let mut jobs = expert_dispatch(routes, self.ranks.len()).map_err(super::error)?;
        if let Some(cache) = &mut self.cache {
            let [local] = jobs.as_mut_slice() else {
                return Err("invalid cached rank count".into());
            };
            let ids = cache
                .slots
                .plan_block(layer, local.iter().map(|job| job.local_expert))
                .ok_or("cannot hold the routed block")?;
            self.failed = true;
            for (job, slot) in local.iter_mut().zip(ids) {
                job.local_expert = slot;
            }
        }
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
            use crate::emitter::kernels::nano_product::block_descriptors;
            let header = HEADER * n;
            let payload = 4 * latent.len();
            let split = header + payload;
            let mut bytes = vec![0; split + header];
            let activation = 4 * n * INNER;
            let out = 4 * n * EXPERT_WIDTH;
            if bytes.len() + activation > MAX_INPUT || out > MAX_RESULT {
                return Err("expert packet overflow".into());
            }
            let uj = list
                .iter()
                .map(|j| (j.local_expert, j.destination / ROUTES))
                .collect::<Vec<_>>();
            let dj = list
                .iter()
                .enumerate()
                .map(|(i, j)| (j.local_expert, i))
                .collect::<Vec<_>>();
            let u = block_descriptors(
                up.code,
                (EXPERT_WIDTH as u32, INNER as u32),
                up.bytes as u64,
                &uj,
                payload,
                activation,
                &mut bytes[..header],
            )
            .ok_or("invalid block up")?;
            for (dst, x) in bytes[header..split]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(latent)
            {
                dst.copy_from_slice(&x.to_le_bytes());
            }
            let d = block_descriptors(
                down.code,
                (INNER as u32, EXPERT_WIDTH as u32),
                down.bytes as u64,
                &dj,
                activation,
                out,
                &mut bytes[split..],
            )
            .ok_or("invalid block down")?;
            packets.push((rank, bytes, split, header, activation, out, u, d));
        }
        self.failed = true;
        let result = (|| {
            for (rank, bytes, split, header, activation, out, u, d) in packets.iter().rev() {
                let local = &self.ranks[*rank];
                let [up, down] = &local.layers[&layer];
                local.work.view(0, bytes.len())?.write(bytes)?;
                if let (Some(cache), Some(store)) = (&mut self.cache, &self.arenas.experts) {
                    cache.fill(&store.banks, [up, down])?;
                }
                let indexed = match &self.cache {
                    Some(cache) => cache.slots.memory(),
                    None => &self.arenas.buffers[*rank],
                };
                let launch =
                    |bank: &Bank, grid: &LaunchConfig, x, y, n, m| -> Result<(), EngineError> {
                        let weights = indexed.view(bank.offset, bank.bytes)?;
                        let input = local.work.view(x, n)?;
                        let output = local.work.view(y, m)?;
                        let width = if x == 0 { EXPERT_WIDTH } else { INNER };
                        let mut args = vec![
                            Arg::View(&weights),
                            Arg::View(&input),
                            Arg::View(&output),
                            Arg::U32(width as u32),
                        ];
                        if let Some(table) = &bank.table {
                            args.push(Arg::Ptr(table));
                        }
                        bank.function
                            .launch(grid, &args, None)
                            .map_err(super::error)
                    };
                launch(up, u, 0, bytes.len(), *split, *activation)?;
                launch(down, d, *split, MAX_INPUT, header + activation, *out)?;
            }
            let independent = shared()?;
            let mut rows = vec![[f32::NAN; EXPERT_WIDTH]; ROUTES * routes.len()];
            for (rank, _, _, _, _, out, _, _) in packets {
                let mut bytes = vec![0; out];
                self.ranks[rank]
                    .work
                    .view(MAX_INPUT, out)?
                    .read(&mut bytes)?;
                for (job, row) in jobs[rank]
                    .iter()
                    .zip(bytes.as_chunks::<{ 4 * EXPERT_WIDTH }>().0)
                {
                    for (dst, word) in rows[job.destination].iter_mut().zip(row.as_chunks::<4>().0)
                    {
                        *dst = f32::from_le_bytes(*word);
                    }
                }
            }
            if !rows.iter().flatten().all(|v| v.is_finite()) {
                return Err(EngineError("nonfinite Nano expert result".into()));
            }
            Ok((rows, independent))
        })();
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
