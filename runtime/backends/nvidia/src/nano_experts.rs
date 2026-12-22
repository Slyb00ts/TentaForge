// =============================================================================
// File: nano_experts.rs
// Description: Execute Nano expert pairs on their rank and restore gate order.
// Example: let rows = experts.run(layer, &selection, &latent)?;
// =============================================================================

use super::{NanoArenas, products::PromptShape};
use crate::driver::{Arg, CLASS_GRANULE, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_prefill::experts::{
    Matrices, TILE, expert_tiles, shares_tiles, side_by_side, tile_descriptors, tile_header,
    tile_table_aligned, tile_views,
};
use crate::emitter::kernels::nano_product::{
    block_descriptors, down_descriptors, experts, nano_up, pack_experts,
};
use crate::emitter::kernels::nemochonk::residual::{
    EXPERT_WIDTH, NANO_LOCAL_ROW, NANO_PACKET_BYTES, NANO_PACKET_HEAD,
};
use crate::engine::{EngineError, target_of};
use crate::kernel::LaunchConfig;
use crate::nano_cache::MIN_SLOTS as ROUTES;
use std::collections::BTreeMap;
use std::sync::Arc;
use tenta_execution_artifact::{ExecutionManifest, nemochonk_branches};
use tenta_quant::NumericRegistry;
use tenta_tensor_parallel::nemochonk::{ExpertJob, expert_dispatch};
use tenta_tensor_parallel::partition::floor_partition;

const INNER: usize = 4096;

const HEADER: usize = 16;
/// Bytes of one row's packets and activations. A tile's descriptor is the
/// longest, and a launch has at most one for each pick.
const ROW_INPUT: usize = 2 * TILE * ROUTES + 4 * EXPERT_WIDTH + 4 * ROUTES * INNER;
/// The expert rows of one row. A rank's room holds those of a whole block, and
/// the reduction takes exactly those of its pass.
const ROW_RESULT: usize = ROUTES * 4 * EXPERT_WIDTH;
const _: () = assert!(ROW_RESULT == NANO_PACKET_BYTES - NANO_PACKET_HEAD);
/// Bytes on each rank for a block of `rows`: the inputs, then the results.
pub(super) const fn work(rows: usize) -> usize {
    rows * (ROW_INPUT + ROW_RESULT)
}
const _: () = assert!(TILE >= HEADER);
/// The packets of a cached target are charged as two granules.
const _: () = assert!((work(PromptShape::CACHED.rows) as u64).div_ceil(CLASS_GRANULE) == 2);

/// `offset` and `bytes` name what a launch indexes: a rank's whole share of
/// the bank, or its slots when `source` names the host copy behind them.
struct Bank {
    code: u32,
    columns: u32,
    rows: u32,
    offset: usize,
    bytes: usize,
    source: Option<Source>,
    function: Arc<LoadedKernel>,
    /// The prompt block's program, for an encoding that has one. It reads a matrix once for several tokens.
    tiles: Option<Arc<LoadedKernel>>,
    table: Option<Arc<DeviceBuffer>>,
}

impl Bank {
    /// Descriptor bytes of a prompt block's jobs, each a matrix and an input row.
    fn header(&self, jobs: &[(usize, usize)]) -> usize {
        if self.tiles.is_some() {
            tile_header(jobs)
        } else {
            HEADER * jobs.len()
        }
    }

    /// Address a prompt block's jobs over `input` bytes of rows and `output` bytes of lines.
    fn address(
        &self,
        jobs: &[(usize, usize)],
        [input, output]: [usize; 2],
        descriptors: &mut [u8],
    ) -> Option<LaunchConfig> {
        let (ggml, columns, rows) = (self.code, self.columns, self.rows);
        let bytes = self.bytes as u64;
        if self.tiles.is_some() {
            let from = Matrices {
                ggml,
                columns,
                rows,
                bytes,
            };
            tile_descriptors(from, jobs, [input, output], descriptors)
        } else {
            let shape = (columns, rows);
            block_descriptors(ggml, shape, bytes, jobs, input, output, descriptors)
        }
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
    /// Most rows of one block, which every rank's work was allocated for.
    rows: usize,
    failed: bool,
}

/// Whether the host may have picked these weights. The reduction checks none.
fn gates(weights: &[[f32; ROUTES]]) -> bool {
    let mut weights = weights.iter().flatten();
    weights.all(|w| w.is_finite() && *w >= 0.)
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
        let most = arenas.prompt().rows;
        for (rank, cut) in cuts.iter().enumerate() {
            let card = arenas.buffers[rank].card();
            let target = target_of(card)?;
            price(&mut left[rank], work(most))?;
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
                    let tiles = if shares_tiles(code) {
                        let image = expert_tiles(target, code, cols as u32, up)
                            .map_err(|e| EngineError(format!("{e:?}")))?;
                        let loaded = modules.load(card, &image.descriptor, &image.image);
                        Some(loaded.map_err(super::error)?)
                    } else {
                        None
                    };
                    let table = if (12..=23).contains(&code) {
                        if let std::collections::btree_map::Entry::Vacant(slot) = tables.entry(code)
                        {
                            let data = tenta_quant::packed_lanes::compile(&registry, code)
                                .ok_or("missing Nano expert table")?;
                            price(&mut left[rank], data.len())?;
                            let buf = card.alloc(data.len())?;
                            if shares_tiles(code) && !tile_table_aligned(code, buf.address()) {
                                return Err("unaligned Nano expert lane table".into());
                            }
                            buf.write(&data)?;
                            slot.insert(Arc::new(buf));
                        }
                        Some(Arc::clone(&tables[&code]))
                    } else {
                        None
                    };
                    Ok(Bank {
                        code,
                        columns: cols as u32,
                        rows: rows as u32,
                        offset: usize::try_from(start).map_err(super::error)?,
                        bytes: usize::try_from(length).map_err(super::error)?,
                        source,
                        function,
                        tiles,
                        table,
                    })
                };
                layers.insert(layer, [bank(true)?, bank(false)?]);
            }
            ranks.push(Rank {
                layers,
                work: card.alloc(work(most))?,
            });
        }
        Ok((
            Self {
                cache,
                arenas,
                ranks,
                rows: most,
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
        let jobs = self.submit(layer, route, latent)?;
        let result = (|| -> Result<_, EngineError> {
            let mut rows = [[0f32; EXPERT_WIDTH]; ROUTES];
            for (rank, list) in jobs.iter().enumerate() {
                let bytes = self.read(rank, list.len())?;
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

    /// `gather` for the rows of a prompt block. The latent rows are in token
    /// order.
    pub(super) fn gather_block(
        &mut self,
        layer: usize,
        routes: &[[usize; ROUTES]],
        latent: &[f32],
        weights: &[[f32; ROUTES]],
    ) -> Result<Vec<u8>, EngineError> {
        if weights.len() != routes.len() || !gates(weights) {
            return Err("invalid Nano gate weights".into());
        }
        let jobs = self.submit_block(layer, routes, latent)?;
        let result = self.packet(&jobs, weights);
        self.settle(result)
    }

    /// The packet that nano_latent reduces for the queued jobs of a pass: the
    /// gate weights of each row and the place of every gate slot's expert row,
    /// then the peers' expert rows, which this waits for. The coordinator's own
    /// stay in its work buffer, where the reduction on the same stream reads
    /// them. A nonfinite value there stays nonfinite through the reduction.
    fn packet(
        &self,
        jobs: &[Vec<ExpertJob>],
        weights: &[[f32; ROUTES]],
    ) -> Result<Vec<u8>, EngineError> {
        let mut places = vec![[0u32; ROUTES]; weights.len()];
        let slots = places.as_flattened_mut();
        let mut rows = Vec::new();
        for (rank, list) in jobs.iter().enumerate() {
            let first = if rank == 0 {
                NANO_LOCAL_ROW
            } else {
                (rows.len() / (4 * EXPERT_WIDTH)) as u32
            };
            for (place, job) in (first..).zip(list) {
                *slots
                    .get_mut(job.destination)
                    .ok_or("misplaced Nano expert row")? = place;
            }
            if rank != 0 {
                rows.extend(self.read(rank, list.len())?);
            }
        }
        let mut packet = Vec::with_capacity(weights.len() * NANO_PACKET_HEAD + rows.len());
        for (weights, places) in weights.iter().zip(&places) {
            packet.extend(weights.iter().flat_map(|w| w.to_le_bytes()));
            packet.extend(places.iter().flat_map(|p| p.to_le_bytes()));
        }
        packet.extend(rows);
        Ok(packet)
    }

    /// Where a rank's results start in its work, behind the widest inputs.
    fn results(&self) -> usize {
        self.rows * ROW_INPUT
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
        let results = self.results();
        self.failed = true;
        let result = (|| -> Result<(), EngineError> {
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
                launch(down, d, *split, results, header + activation, *out)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.drain();
        }
        result.map(|()| jobs)
    }

    /// Wait for one rank's rows and refuse a nonfinite value.
    fn read(&self, rank: usize, count: usize) -> Result<Vec<u8>, EngineError> {
        let mut bytes = vec![0; count * 4 * EXPERT_WIDTH];
        if count > 0 {
            self.ranks[rank]
                .work
                .view(self.results(), bytes.len())?
                .read(&mut bytes)?;
        }
        let words = bytes.as_chunks::<4>().0;
        if !words.iter().all(|w| f32::from_le_bytes(*w).is_finite()) {
            return Err("nonfinite Nano expert result".into());
        }
        Ok(bytes)
    }

    /// Reopen the lane after a pass, or wait for every rank after an error. A
    /// gathered pass may still run on the coordinator. Its fills are queued
    /// before every later read of their slots, and its directory is planned
    /// again only for a later row or block, which starts after this one was read
    /// whole.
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

    /// `submit` for the rows of a prompt block. The latent rows are in token order, and the answer has each
    /// rank's jobs in the order of the lines they write.
    fn submit_block(
        &mut self,
        layer: usize,
        routes: &[[usize; ROUTES]],
        latent: &[f32],
    ) -> Result<Vec<Vec<ExpertJob>>, EngineError> {
        if self.failed
            || !(1..=self.rows).contains(&routes.len())
            || latent.len() != routes.len() * EXPERT_WIDTH
            || !latent.iter().all(|v| v.is_finite())
        {
            return Err("invalid Nano expert pass".into());
        }
        let results = self.results();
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
        for (rank, list) in jobs.iter_mut().enumerate() {
            if list.is_empty() {
                continue;
            }
            let [up, down] = self.ranks[rank]
                .layers
                .get(&layer)
                .ok_or("no Nano expert bank for layer")?;
            // Recency has already followed the gate order. The picks of an expert name one place in the bank,
            // its slot or the expert itself, so they come together in token order.
            if up.tiles.is_some() || down.tiles.is_some() {
                side_by_side(list, |job| job.local_expert);
            }
            // An up job reads the latent row of its token, a down job the line that its own position wrote.
            let latents: Vec<_> = list
                .iter()
                .map(|j| (j.local_expert, j.destination / ROUTES))
                .collect();
            let lines: Vec<_> = list
                .iter()
                .enumerate()
                .map(|(i, j)| (j.local_expert, i))
                .collect();
            let n = list.len();
            let payload = 4 * latent.len();
            let header = up.header(&latents);
            let split = header + payload;
            let mut bytes = vec![0; split + down.header(&lines)];
            let activation = 4 * n * INNER;
            let out = 4 * n * EXPERT_WIDTH;
            if bytes.len() + activation > results || out > self.rows * ROW_RESULT {
                return Err("expert packet overflow".into());
            }
            let u = up
                .address(&latents, [payload, activation], &mut bytes[..header])
                .ok_or("invalid block up")?;
            for (dst, x) in bytes[header..split]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(latent)
            {
                dst.copy_from_slice(&x.to_le_bytes());
            }
            let d = down
                .address(&lines, [activation, out], &mut bytes[split..])
                .ok_or("invalid block down")?;
            packets.push((rank, bytes, split, activation, out, u, d));
        }
        self.failed = true;
        let result = (|| -> Result<(), EngineError> {
            for (rank, bytes, split, activation, out, u, d) in packets.iter().rev() {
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
                let launch = |bank: &Bank,
                              grid: &LaunchConfig,
                              [x, n]: [usize; 2],
                              [y, m]: [usize; 2]|
                 -> Result<(), EngineError> {
                    let weights = indexed.view(bank.offset, bank.bytes)?;
                    let input = local.work.view(x, n)?;
                    let output = local.work.view(y, m)?;
                    let views = [weights.address(), input.address(), output.address()];
                    // A tile takes the rows of a matrix, a grouped job its columns.
                    let (function, extent) = match &bank.tiles {
                        Some(tiles) if tile_views(bank.code, views) => (tiles, bank.rows),
                        Some(_) => return Err("unaligned Nano expert tile".into()),
                        None => (&bank.function, bank.columns),
                    };
                    let mut args = vec![
                        Arg::View(&weights),
                        Arg::View(&input),
                        Arg::View(&output),
                        Arg::U32(extent),
                    ];
                    if let Some(table) = &bank.table {
                        args.push(Arg::Ptr(table));
                    }
                    function.launch(grid, &args, None).map_err(super::error)
                };
                // The activations follow the packet, so the down descriptors stand right before them.
                let filled = bytes.len();
                launch(up, u, [0, *split], [filled, *activation])?;
                let input = [*split, filled - *split + *activation];
                launch(down, d, input, [results, *out])?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.drain();
        }
        result.map(|()| jobs)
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
