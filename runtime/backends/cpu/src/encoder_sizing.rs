// =============================================================================
// File: encoder_sizing.rs
// Description: Checked native CPU encoder allocation lists for placement, separate FP16 cache bytes and conservative worker promises.
// Example: let list = working(PoolMode::Seats, &shape, seats, positions, chunk, page)?;
// =============================================================================

use crate::encoder_int::IntFormat;
use crate::encoder_load::CpuResidentError;
use crate::memory_budget::charge;
use crate::placement::PoolMode;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    KvBlockBytesRepr, ModelShapeRepr, WorkingSetRepr, WorkspacePolicyRepr,
};

/// **The request scratches a text encoder load holds** (ADR-0016 amendment of 2026-11-05, owner decision of the same day): a request takes one for the length of its encode and gives
/// it back, a seat holds nothing between requests, so the scratch is charged for the requests the CPU runs at once (its pool runs one at a time; two let a second begin while the
/// first's output is read), not for every seat. A request that finds none is refused `BUSY` and may be retried. **Under one budget** (ABI 50,
/// [`PoolMode::OneBudget`]) the seats are an id bound that costs no memory, so a load holds the scratches of the requests the CPU runs at once
/// (two) whatever its ids: the working set has no slope in the seats.
pub(crate) const fn request_scratches(mode: PoolMode, seats: u32) -> u32 {
    if matches!(mode, PoolMode::OneBudget) || seats > crate::capability::ENCODER_REQUESTS_AT_ONCE {
        crate::capability::ENCODER_REQUESTS_AT_ONCE
    } else if seats == 0 {
        1
    } else {
        seats
    }
}

fn extent(a: u64, b: u64) -> Result<u64, CpuResidentError> {
    a.checked_mul(b)
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder sizing overflow"))
}

fn sum(a: u64, b: u64) -> Result<u64, CpuResidentError> {
    a.checked_add(b)
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder sizing overflow"))
}

fn charged(bytes: u64, page: u64) -> Result<u64, CpuResidentError> {
    charge(bytes, page).map_err(|error| CpuResidentError::invalid(error.to_string()))
}

pub(crate) fn admit(
    shape: &ModelShapeRepr,
    function: GroupFunction,
) -> Result<(), CpuResidentError> {
    shape
        .admit_for(function)
        .map_err(|e| CpuResidentError::invalid(e.to_string()))?;
    if !shape.hidden.is_multiple_of(256)
        || !shape.feed_forward.is_multiple_of(256)
        || shape.hidden > 8192
        || shape.feed_forward < shape.hidden
        || shape.feed_forward > 65536
        || shape.layers > 64
        || shape
            .query_heads
            .checked_mul(shape.head_dim)
            .is_none_or(|q| q > shape.feed_forward)
        || shape.recurrence_present != 0
    {
        return Err(CpuResidentError::invalid(
            "CPU encoder unsupported geometry",
        ));
    }
    Ok(())
}

pub(crate) fn kv(
    shape: &ModelShapeRepr,
    key: u32,
    value: u32,
) -> Result<KvBlockBytesRepr, CpuResidentError> {
    admit(shape, GroupFunction::GetKvBlockBytes)?;
    if key != KvBlockBytesRepr::ENCODING_FP16 || value != KvBlockBytesRepr::ENCODING_FP16 {
        return Err(CpuResidentError::invalid("CPU encoder cache is FP16/FP16"));
    }
    let bytes = extent(extent(shape.kv_elements, 16)?, 2)?;
    Ok(KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding: key,
        value_encoding: value,
        block_positions: 16,
        cache_layers: shape.layers,
        key_bytes_per_block: bytes,
        value_bytes_per_block: bytes,
        key_slack_bytes: 0,
        value_slack_bytes: 0,
        most_pool_bytes: 0,
    })
}

/// **The formats a product's input may be quantised to, and whether it may take the exact path**: one of them for a
/// program (its plane's), several where the begin cannot yet tell which (the manifest names the formats its planes have,
/// not which plane has which, and the plan that may choose the exact path comes after it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProductFormats(u8);

impl ProductFormats {
    const EXACT: u8 = 1 << 4;
    const ALL_INT: [IntFormat; 4] = [IntFormat::Q4, IntFormat::Q5, IntFormat::Q6, IntFormat::Q8];

    const fn bit(format: IntFormat) -> u8 {
        match format {
            IntFormat::Q4 => 1,
            IntFormat::Q5 => 1 << 1,
            IntFormat::Q6 => 1 << 2,
            IntFormat::Q8 => 1 << 3,
        }
    }

    /// One format, or the exact path (`None`).
    pub(crate) const fn of(format: Option<IntFormat>) -> Self {
        match format {
            Some(format) => Self(Self::bit(format)),
            None => Self(Self::EXACT),
        }
    }

    /// Either of the two.
    pub(crate) const fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// The integer formats among them.
    pub(crate) fn ints(self) -> impl Iterator<Item = IntFormat> {
        Self::ALL_INT
            .into_iter()
            .filter(move |format| self.0 & Self::bit(*format) != 0)
    }

    /// Whether the exact path is among them.
    pub(crate) const fn may_be_exact(self) -> bool {
        self.0 & Self::EXACT != 0
    }

    /// **What a manifest's weight planes may be computed in, in integers**: the formats of its weight tensors
    /// (`encoder_int::format_of_encoding`), and the exact path where a tensor's encoding has no integer product (an affine
    /// plane).
    pub(crate) fn of_manifest(manifest: &tenta_execution_artifact::ExecutionManifest) -> Self {
        manifest
            .tensors
            .iter()
            .filter(|tensor| tensor.span == 0)
            .map(|tensor| Self::of(crate::encoder_int::format_of_encoding(tensor.encoding)))
            .fold(Self(0), Self::or)
    }
}

/// **One product of a layer as its allocations see it**: the formats its input may be quantised to (the exact path quantises
/// nothing and decodes its weight rows into the decoded-plane scratch), and its plane's outputs and columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EncoderProduct {
    pub formats: ProductFormats,
    pub width: usize,
    pub columns: usize,
}

/// **A layer's products and attention widths**, as [`crate::encoder::CpuEncoderProgram::encode_sequences`] runs them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LayerProducts {
    pub qkv: [EncoderProduct; 3],
    pub output: EncoderProduct,
    pub gate: EncoderProduct,
    pub up: EncoderProduct,
    pub down: EncoderProduct,
    /// EmbeddingGemma 2's per-layer input products: the input (over the embedding rows), the gate and the projection.
    pub per_layer: Option<[EncoderProduct; 3]>,
    pub query: usize,
    pub key: usize,
    pub head_dim: usize,
}

/// **What sizes a running request's allocations**: the widths of its scratch (the largest query and key rows of any layer,
/// the decoded-plane scratch) and every layer's products.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RequestWidths {
    pub hidden: usize,
    pub feed_forward: usize,
    pub query: usize,
    pub key: usize,
    pub decoded: usize,
    pub feed_tile: usize,
    pub layers: Vec<LayerProducts>,
}

impl RequestWidths {
    /// **What the shape alone says**: every layer the shape's and every product's input quantised to `formats`, the
    /// decoded-plane scratch the head's row unless a product may take the exact path (then the largest plane: `F >= H`,
    /// `Q <= F`). What only the program knows (EmbeddingGemma 2's per-layer products and layer kinds, which plane has which
    /// format) the seal sizes from the program ([`crate::encoder::CpuEncoderProgram::request_widths`]).
    pub(crate) fn of_shape(
        shape: &ModelShapeRepr,
        formats: ProductFormats,
    ) -> Result<Self, CpuResidentError> {
        let size = |value: u64| {
            usize::try_from(value).map_err(|_| CpuResidentError::invalid("CPU encoder width"))
        };
        let h = size(shape.hidden)?;
        let f = size(shape.feed_forward)?;
        let q = size(extent(shape.query_heads, shape.head_dim)?)?;
        let k = size(shape.kv_elements)?;
        let product = |width, columns| EncoderProduct {
            formats,
            width,
            columns,
        };
        Ok(Self {
            hidden: h,
            feed_forward: f,
            query: q,
            key: k,
            decoded: if formats.may_be_exact() {
                h * f.max(q)
            } else {
                h
            },
            feed_tile: crate::encoder::FEED_TILE_ROWS,
            layers: vec![LayerProducts {
                qkv: [product(q, h), product(k, h), product(k, h)],
                output: product(h, q),
                gate: product(f, h),
                up: product(f, h),
                down: product(h, f),
                per_layer: None,
                query: q,
                key: k,
                head_dim: size(shape.head_dim)?,
            }],
        })
    }
}

/// **What the planning word prices in `compute`** from the shape: in integers every product at `Q8` blocks (the frozen
/// cells' format), else every product on the exact path.
pub(crate) const fn planned_formats(compute: crate::encoder_int::Compute) -> ProductFormats {
    match compute {
        crate::encoder_int::Compute::Int => ProductFormats::of(Some(IntFormat::Q8)),
        crate::encoder_int::Compute::Exact => ProductFormats::of(None),
    }
}

/// **What one running request holds** beside its cache: the twelve buffers of its scratch, held from the seal, and the most
/// its pass allocates beside them at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RequestDemand {
    pub scratch: u64,
    pub transients: u64,
}

impl RequestDemand {
    /// The whole of it.
    pub(crate) fn total(self) -> Result<u64, CpuResidentError> {
        sum(self.scratch, self.transients)
    }
}

/// The twelve buffers a request scratch allocates (`CpuEncoderScratch::new`).
pub(crate) const SCRATCH_BUFFERS: u64 = 12;

pub(crate) fn io(error: std::io::Error) -> CpuResidentError {
    CpuResidentError::invalid(error.to_string())
}

/// **One small table of a pass** (a `Vec` of pieces, formats or jobs): a page, as the ledger charges an allocation.
fn table(page: u64) -> u64 {
    page
}

/// **A group of products over one input** (`matrix_group`): its quantised inputs, held by the group's cache (one set a
/// format: at most as many as it has products, the largest of the formats they may have), and the most its products
/// allocate at once beside them: where every product may be computed in integers, the formats and jobs tables, each job's
/// column split and each running task; where one may take the exact path, each product in turn (an integer one's running tasks, an exact one's
/// table of task slices). A product whose formats are one of each is bounded by the larger.
fn group(
    products: &[EncoderProduct],
    rows: usize,
    page: u64,
    single: bool,
) -> Result<(u64, u64), CpuResidentError> {
    let columns = products.first().map_or(0, |p| p.columns);
    let union = products
        .iter()
        .fold(ProductFormats(0), |all, p| all.or(p.formats));
    let mut sets = Vec::new();
    for format in union.ints() {
        sets.push(crate::encoder_int::activation_bytes(rows, columns, format, page).map_err(io)?);
    }
    sets.sort_unstable_by(|a, b| b.cmp(a));
    let mut held = if sets.is_empty() { 0 } else { table(page) };
    for set in sets.into_iter().take(products.len()) {
        held = sum(held, set)?;
    }
    // the largest task of a product over the integer formats it may have
    let task = |p: &EncoderProduct| -> Result<u64, CpuResidentError> {
        let mut largest = 0;
        for format in p.formats.ints() {
            largest = largest.max(
                crate::encoder_int::task_bytes(format, p.width, p.columns, rows, page)
                    .map_err(io)?,
            );
        }
        Ok(largest)
    };
    let tasks = |p: &EncoderProduct| {
        p.width
            .div_ceil(crate::encoder_int::task_block(p.width, p.columns, rows))
    };
    let work = |p: &EncoderProduct| rows.saturating_mul(p.width).saturating_mul(p.columns);
    let mut running = 0;
    // every product in integers: one fork-join over all their tasks
    if products.iter().all(|p| p.formats.ints().next().is_some()) {
        let (mut largest, mut count, mut total) = (0, 0, 0usize);
        for p in products {
            largest = largest.max(task(p)?);
            count += tasks(p);
            total = total.saturating_add(work(p));
        }
        let at_once = crate::encoder_int::tasks_at_once(total, rows, count) as u64;
        // a group of several products tables its formats and its jobs; one product is its own job; every job's output is a
        // column split, whose claimed columns are one table (`tenta_cpu_simd::ColumnSplit`)
        let tables = if single { 0 } else { 2 * table(page) } + products.len() as u64 * table(page);
        running = running.max(sum(tables, extent(at_once, largest)?)?);
    }
    // one may take the exact path: each product in turn
    if products.iter().any(|p| p.formats.may_be_exact()) {
        let mut largest = 0;
        for p in products {
            // its running tasks and its job's column split
            let integer = sum(
                extent(
                    crate::encoder_int::tasks_at_once(work(p), rows, tasks(p)) as u64,
                    task(p)?,
                )?,
                table(page),
            )?;
            let exact = if p.formats.may_be_exact() {
                table(page)
            } else {
                0
            };
            largest = largest.max(integer.max(exact));
        }
        running = running.max(sum(if single { 0 } else { table(page) }, largest)?);
    }
    Ok((held, running))
}

/// **The rotation's tables** over `rows` rows of `query` query and `key` key values: its pieces and each running task's sines
/// and cosines.
fn rotation(rows: usize, query: usize, key: usize, page: u64) -> u64 {
    if rows * query < crate::encoder_kernels::ROWWISE_MIN_ELEMENTS {
        table(page)
    } else {
        let per_task = rows
            .div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 4)
            .max(1);
        let pieces = rows.div_ceil(per_task);
        let macs = (rows * (query + key)).saturating_mul(crate::encoder_kernels::ELEMENT_MACS);
        table(page)
            + crate::encoder_kernels::participants(macs, usize::MAX).min(pieces) as u64
                * table(page)
    }
}

/// **What one running request of `rows` positions allocates** (`capacity` its scratch's, `cache` the most its pass holds,
/// at most `capacity`): its scratch's twelve buffers (`CpuEncoderScratch::new`) and the most every stage of a layer
/// allocates beside them at once, the largest over the layers: the quantised inputs of `Q`, `K` and `V`, held for the
/// whole layer, beside the products' tasks, the rotation's tables, the attention's widened rows, key columns and score
/// rows, the output projection's inputs, the feed-forward tile's inputs and the per-layer products where a layer has them,
/// each allocation page charged, and the pass's table of sequences.
pub(crate) fn request_demand(
    widths: &RequestWidths,
    capacity: u64,
    cache: u64,
    page: u64,
) -> Result<RequestDemand, CpuResidentError> {
    let size = |value: u64| {
        usize::try_from(value).map_err(|_| CpuResidentError::invalid("CPU encoder positions"))
    };
    let (capacity, rows) = (size(capacity)?, size(cache.min(capacity))?);
    let h = widths.hidden;
    let hidden = extent(capacity as u64, h as u64)?;
    let query = extent(capacity as u64, widths.query as u64)?;
    let key = extent(capacity as u64, widths.key as u64)?;
    let tile = capacity.min(widths.feed_tile);
    let feed = extent(tile as u64, widths.feed_forward as u64)?;
    let lengths = [
        hidden,
        hidden,
        hidden,
        hidden,
        query,
        query,
        key,
        key,
        feed,
        feed,
        widths.decoded as u64,
        h.max(tenta_device::plugin::repr::ENCODE_MAX_SELECTED) as u64,
    ];
    let scratch = lengths
        .into_iter()
        .try_fold(0u64, |total, n| sum(total, charged(extent(n, 4)?, page)?))?;
    let mut transients = 0u64;
    let tile = rows.min(widths.feed_tile);
    for layer in &widths.layers {
        let (hold, qkv) = group(&layer.qkv, rows, page, false)?;
        let attention = crate::encoder_kernels::attention_bytes(
            rows,
            layer.query,
            layer.key,
            layer.head_dim,
            page,
        )
        .map_err(io)?;
        let (output_held, output) = group(&[layer.output], rows, page, true)?;
        let (feed_held, gate_up) = group(&[layer.gate, layer.up], tile, page, false)?;
        let (down_held, down) = group(&[layer.down], tile, page, true)?;
        let mut stages = vec![
            qkv,
            rotation(rows, layer.query, layer.key, page),
            attention,
            sum(output_held, output)?,
            sum(feed_held, gate_up)?,
            sum(sum(feed_held, down_held)?, down)?,
        ];
        if let Some(products) = layer.per_layer {
            for product in products {
                let (held, running) = group(&[product], rows, page, true)?;
                stages.push(sum(held, running)?);
            }
        }
        let peak = stages.into_iter().max().unwrap_or(0);
        transients = transients.max(sum(hold, peak)?);
    }
    Ok(RequestDemand {
        scratch,
        // the pass's table of its sequences' spans, held from its start to its end
        transients: sum(transients, table(page))?,
    })
}

/// **The working set of `seats` encoder seats of `positions` positions priced from the shape** (group 18, and group 24
/// without the model's resident metadata): [`program_working`] over the widths the shape alone says
/// ([`RequestWidths::of_shape`]) in `compute` ([`planned_formats`]).
pub(crate) fn working(
    mode: PoolMode,
    compute: crate::encoder_int::Compute,
    shape: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk: u64,
    page: u64,
) -> Result<WorkingSetRepr, CpuResidentError> {
    admit(shape, GroupFunction::WorkingSetBytes)?;
    program_working(
        mode,
        &RequestWidths::of_shape(shape, planned_formats(compute))?,
        shape,
        (seats, positions, chunk),
        page,
    )
}

/// **The working set of `seats` encoder seats of `positions` positions whose running requests allocate for `widths`**
/// (group 24 beside the model's resident metadata, `widths` the sealed program's,
/// [`crate::encoder::sealed_request_widths`]; or the shape's, [`working`]): what the running requests
/// ([`request_scratches`]) allocate, the caches being the pool's. Under [`PoolMode::OneBudget`] the seats are an id bound:
/// any number is answered, and the answer does not depend on it. `bytes`, `budgeted` and `pass_scratch_bytes` are the
/// requests' scratches and their passes' allocations, what the seal reserves for them (the owner's decision of
/// 2026-11-16: a reservation is its allocations; `encoder_load::program_need` less the caches); `allocations` the
/// scratches' buffers (a pass's own come and go within it).
pub(crate) fn program_working(
    mode: PoolMode,
    widths: &RequestWidths,
    shape: &ModelShapeRepr,
    (seats, positions, chunk): (u64, u64, u64),
    page: u64,
) -> Result<WorkingSetRepr, CpuResidentError> {
    admit(shape, GroupFunction::WorkingSetBytes)?;
    // a served window past the encoder's is sized at the encoder's (`encoder_load::begin`)
    let positions = positions.min(crate::capability::ENCODER_WINDOW);
    if seats == 0
        || (mode == PoolMode::Seats && seats > 32)
        || positions == 0
        || positions > 8192
        || positions > shape.context
        || chunk == 0
        || chunk > 8192
    {
        return Err(CpuResidentError::invalid("CPU encoder working geometry"));
    }
    let demand = request_demand(widths, positions, positions, page)?;
    // one scratch for each request that runs at once, not one for each seat
    let requests = u64::from(request_scratches(
        mode,
        u32::try_from(seats).unwrap_or(u32::MAX),
    ));
    // (the figure the request scratches hold, checked as before)
    extent(demand.total()?, requests)?;
    // ABI 51: every byte is a pass's (its scratch and what it allocates while it runs, C1.3), one entry a request that
    // runs at once of its scratch's twelve buffers; the prepared Q8 tiles are sized at the begin from the room the pool
    // leaves, so this word answers none of them (`weights_prepared_bytes` zero)
    crate::memory_budget::priced(&tenta_pool_runtime::WorkingParts {
        pass_scratch: vec![demand.total()?; usize::try_from(requests).unwrap_or(usize::MAX)],
        allocations: Some(extent(SCRATCH_BUFFERS, requests)?),
        ..tenta_pool_runtime::WorkingParts::default()
    })
}

pub(crate) fn cache_charge(
    shape: &ModelShapeRepr,
    positions: u64,
    page: u64,
) -> Result<u64, CpuResidentError> {
    admit(shape, GroupFunction::GetKvBlockBytes)?;
    let positions = positions.min(crate::capability::ENCODER_WINDOW);
    if positions == 0 || positions > 8192 || positions > shape.context {
        return Err(CpuResidentError::invalid("CPU encoder cache positions"));
    }
    charged(
        extent(
            extent(extent(positions.div_ceil(16), 16)?, shape.layers)?,
            extent(shape.kv_elements, 4)?,
        )?,
        page,
    )
}

/// [`fit_pool`]'s refusal where not one cache block fits. Its words name its group 39 code (memory), which
/// `name_the_window_limit` keeps: the tests and the golden read this constant, never a copy.
pub(crate) const FITS_NO_BLOCK: &str =
    "CPU full workspace fits no KV block in the memory it is given";
/// [`fit_pool`]'s refusal where the chosen window does not fit. Its words name memory too.
pub(crate) const RESIDENT_EXCEEDS: &str = "CPU complete resident exceeds available budget";

/// The budget bounds the complete new resident reservation; fitting changes only the KV pool.
pub(crate) fn fit_pool(
    shape: &ModelShapeRepr,
    policy: &WorkspacePolicyRepr,
    model: u64,
    per_seat_working: u64,
    room: u64,
    page: u64,
) -> Result<(u64, u64), CpuResidentError> {
    policy
        .admit()
        .map_err(|error| CpuResidentError::invalid(error.to_string()))?;
    admit(shape, GroupFunction::BeginModelLoad)?;
    // the scratch is charged per running request, not per seat; the pool the host plans with stays `seats` seats of blocks
    let seats = u64::from(request_scratches(
        crate::placement::pool_mode(policy),
        policy.seats,
    ));
    if policy.seats > 32
        || policy.selected_context > 8192
        || policy.selected_context > shape.context
    {
        return Err(CpuResidentError::invalid("CPU encoder pool geometry"));
    }
    let selected = policy.selected_context;
    let fixed = sum(model, extent(per_seat_working, seats)?)?;
    let limit = if policy.pool_kind == WorkspacePolicyRepr::POOL_FIT_BUDGET {
        room.min(policy.pool_value)
    } else {
        room
    };
    let workspace = |positions| -> Result<u64, CpuResidentError> {
        extent(
            sum(per_seat_working, cache_charge(shape, positions, page)?)?,
            seats,
        )
    };
    // **under one budget the caches are what a sequence holds** (ABI 50): the running requests' caches are drawn from `P`, the
    // scratches beside them are the working set, and the window is the largest whose caches `P` holds
    let budget = crate::placement::one_budget(policy);
    let fits = |positions| -> Result<bool, CpuResidentError> {
        let caches = extent(cache_charge(shape, positions, page)?, seats)?;
        Ok(sum(model, workspace(positions)?)? <= limit && budget.is_none_or(|p| caches <= p))
    };
    let positions = match policy.pool_kind {
        WorkspacePolicyRepr::POOL_WHOLE => selected,
        WorkspacePolicyRepr::POOL_POSITIONS => selected.min(policy.pool_value),
        WorkspacePolicyRepr::POOL_FIT_DEVICE
        | WorkspacePolicyRepr::POOL_FIT_BUDGET
        | WorkspacePolicyRepr::POOL_ONE_BUDGET => {
            if fixed >= limit || !fits(selected.min(16))? {
                return Err(CpuResidentError::busy(FITS_NO_BLOCK));
            }
            let mut lower = 1;
            let mut upper = selected.div_ceil(16);
            while lower < upper {
                let middle = lower + (upper - lower).div_ceil(2);
                if fits(extent(middle, 16)?.min(selected))? {
                    lower = middle;
                } else {
                    upper = middle - 1;
                }
            }
            extent(lower, 16)?.min(selected)
        }
        _ => return Err(CpuResidentError::invalid("CPU encoder pool policy")),
    };
    if !fits(positions)? {
        return Err(CpuResidentError::busy(RESIDENT_EXCEEDS));
    }
    Ok((positions, workspace(positions)?))
}

/// **The prepared Q8 tiles' promise** (ADR-0016 amendment of 2026-11-05, proposed): the page charge of the re-laid tiles of every Q8 plane of the manifest's weight span, 296 bytes for each
/// 272-byte block, plus one page of slack for each tensor's tile cut. Zero when the model has no Q8 plane.
pub(crate) fn prepared_tiles(
    manifest: &tenta_execution_artifact::ExecutionManifest,
    page: u64,
) -> Result<u64, CpuResidentError> {
    if !cfg!(target_arch = "x86_64") {
        return Ok(0);
    }
    let mut total = 0u64;
    for tensor in manifest
        .tensors
        .iter()
        .filter(|t| t.span == 0 && t.encoding == 6)
    {
        let tiles = extent(tensor.length / 272, 296)?;
        total = sum(total, sum(charged(tiles, page)?, page)?)?;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_core_types::{ContentHash, SchemaId};
    use tenta_device::plugin::repr::{ContentHashRepr, ModelSnapshotRepr, ProfileRefRepr};
    use tenta_device::plugin::status::Status;

    const INT: crate::encoder_int::Compute = crate::encoder_int::Compute::Int;

    fn gemma() -> ModelShapeRepr {
        ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: 24,
            hidden: 512,
            feed_forward: 2048,
            query_heads: 4,
            kv_heads: 1,
            head_dim: 512,
            kv_elements: 512,
            rotary_dim: 512,
            rope_base_bits: 1e6_f32.to_bits(),
            epsilon_bits: 1e-6_f32.to_bits(),
            context: 262144,
            vocabulary: 262144,
            recurrence_present: 0,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        }
    }

    fn policy(kind: u32, value: u64) -> WorkspacePolicyRepr {
        WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: kind,
            pool_reserved: 0,
            pool_value: value,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_WHOLE,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 2,
            seats_reserved: 0,
            selected_context: 512,
            prefill_chunk_tokens: 512,
        }
    }

    fn snapshot(name: &str, shape: ModelShapeRepr) -> ModelSnapshotRepr {
        let profiles = tenta_execution_artifact::resident_profiles().expect("registered profiles");
        let profile = profiles.iter().find(|p| p.name == name).expect("profile");
        let body = ContentHashRepr::of(&profile.body_hash).expect("body");
        let schema = ContentHashRepr::of(&profile.schema_ref).expect("schema");
        let hash = ContentHashRepr::of(&ContentHash::new(
            SchemaId::new("cpu-sizing-control", 1).expect("schema"),
            [7; 32],
        ))
        .expect("hash");
        let snapshot = ModelSnapshotRepr {
            struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
            source_artifact_hash: hash,
            source_artifact_length: 1,
            profile: ProfileRefRepr::new(name, profile.version, body, schema).expect("profile ref"),
            shape_hash: hash,
            shape,
            pinned_model_hash: hash,
            pinned_processors_hash: hash,
            pinned_configuration_hash: hash,
            snapshot_hash: hash,
        };
        snapshot.admit().expect("framed snapshot");
        snapshot
    }

    /// **A request scratch is its twelve buffers** (`CpuEncoderScratch::new`): the four hidden-width rows, the query and
    /// attention rows, the key and value rows, the feed-forward tile's two planes, the decoded-plane scratch (the largest
    /// plane on the exact path, the head's row where every plane is computed in integers) and the head's row, each
    /// allocated and page charged; and the working set is what the running requests allocate, every byte a pass's.
    ///
    /// **Mutation caught:** a buffer the figure counts that is not allocated (the per-layer input rows it once held), or
    /// one it misses.
    #[test]
    fn a_request_scratch_is_its_twelve_buffers() {
        let shape = gemma();
        for (compute, decoded) in [
            (crate::encoder_int::Compute::Exact, 512 * 2048),
            (crate::encoder_int::Compute::Int, 512),
        ] {
            for positions in [1_u64, 256, 512] {
                let lengths = [
                    positions * 512,
                    positions * 512,
                    positions * 512,
                    positions * 512,
                    positions * 2048,
                    positions * 2048,
                    positions * 512,
                    positions * 512,
                    positions * 2048,
                    positions * 2048,
                    decoded,
                    512,
                ];
                let buffers: Vec<Vec<f32>> = lengths
                    .into_iter()
                    .map(|length| vec![0.0; length as usize])
                    .collect();
                let actual = buffers
                    .iter()
                    .map(|buffer| (buffer.capacity() as u64 * 4).div_ceil(4096) * 4096)
                    .sum::<u64>();
                let widths =
                    RequestWidths::of_shape(&shape, planned_formats(compute)).expect("widths");
                let demand = request_demand(&widths, positions, positions, 4096).expect("demand");
                assert_eq!(demand.scratch, actual, "{compute:?} {positions}");
                let report = working(
                    PoolMode::Seats,
                    compute,
                    &shape,
                    1,
                    positions,
                    positions,
                    4096,
                )
                .expect("working");
                let total = demand.total().expect("total");
                assert_eq!(
                    (
                        report.allocations,
                        report.bytes,
                        report.budgeted,
                        report.pass_scratch_bytes,
                        report.code_bytes
                    ),
                    (12, total, total, total, 0),
                    "{compute:?} {positions}"
                );
            }
        }
        assert_eq!(
            request_demand(
                &RequestWidths::of_shape(&shape, ProductFormats::of(None)).expect("widths"),
                1,
                1,
                4096
            )
            .expect("demand")
            .scratch,
            4_255_744
        );
        let block = kv(&shape, 1, 1).expect("FP16 block");
        assert_eq!(
            (
                block.cache_layers,
                block.key_bytes_per_block,
                block.value_bytes_per_block
            ),
            (24, 16_384, 16_384)
        );
        assert_eq!(cache_charge(&shape, 1, 4096).expect("first block"), 786_432);
        assert_eq!(
            cache_charge(&shape, 17, 4096).expect("second block"),
            1_572_864
        );
    }

    /// **Under one budget an encoder's ids cost nothing and its caches come from `P`** (ABI 50; the
    /// memory plan's A8 and A15): the working set is the two running requests' scratches at one id,
    /// at 1,024 ids (past the 32 the other kinds answer) and at any count between, equal to the
    /// `Seats` answer at two seats; the begin's fit holds the two requests' caches to `P` (the
    /// largest window whose caches it holds, a block at a time) beside the room, the same for one
    /// id and for 32, and refuses `BUSY` a `P` that holds no block.
    ///
    /// **Mutation caught:** the scratches counted by the ids under one budget, the seat bound kept
    /// in the planning word, or `P` not bounding the caches.
    #[test]
    fn under_one_budget_an_encoders_ids_cost_nothing_and_its_caches_come_from_p() {
        let shape = gemma();
        let one = working(PoolMode::OneBudget, INT, &shape, 1, 512, 512, 4096).expect("one id");
        for ids in [2, 33, 1024] {
            assert_eq!(
                working(PoolMode::OneBudget, INT, &shape, ids, 512, 512, 4096).expect("ids"),
                one,
                "{ids} ids"
            );
        }
        assert_eq!(
            one,
            working(PoolMode::Seats, INT, &shape, 2, 512, 512, 4096).expect("two seats")
        );
        assert!(working(PoolMode::Seats, INT, &shape, 1024, 512, 512, 4096).is_err());
        let model = 128 << 20;
        let per = one.bytes / 2;
        let two_blocks = 2 * cache_charge(&shape, 32, 4096).expect("two blocks");
        let mut request = policy(WorkspacePolicyRepr::POOL_ONE_BUDGET, two_blocks);
        for ids in [1, 32] {
            request.seats = ids;
            assert_eq!(
                fit_pool(&shape, &request, model, per, u64::MAX, 4096).expect("two blocks"),
                (32, 2 * per + two_blocks),
                "{ids} ids"
            );
        }
        request.pool_value = two_blocks - 1;
        assert_eq!(
            fit_pool(&shape, &request, model, per, u64::MAX, 4096)
                .expect("one block")
                .0,
            16
        );
        request.pool_value = 2 * cache_charge(&shape, 16, 4096).expect("a block") - 1;
        assert_eq!(
            fit_pool(&shape, &request, model, per, u64::MAX, 4096)
                .expect_err("no block")
                .status(),
            Status::BUSY
        );
        // the room still bounds the whole: `P` does not lend the model room it does not have
        request.pool_value = 1 << 40;
        assert_eq!(
            fit_pool(
                &shape,
                &request,
                model,
                per,
                model + 2 * per + two_blocks,
                4096
            )
            .expect("the room's two blocks")
            .0,
            32
        );
    }

    /// **The working-set word reads the widths of the program a seal builds from the resident metadata alone** (ABI 58):
    /// for the literal Llama encoder and the literal EmbeddingGemma 2 encoder (two attention kinds, the per-layer
    /// products), in the exact and the integer modes, [`crate::encoder::sealed_request_widths`] over the metadata equals
    /// the sealed program's own widths ([`crate::encoder::CpuEncoderProgram::request_widths`] after the seal's cut of its
    /// decoded-plane scratch), so the word's figure is the seal's at every window.
    ///
    /// **Mutation caught:** a product, a layer kind's widths or the per-layer products left out of the metadata's
    /// geometry, the decoded-plane scratch cut by another rule than the seal's, or the plan's planes read at another
    /// stride.
    #[test]
    fn the_word_reads_the_sealed_programs_widths_from_the_metadata() {
        use tenta_execution_artifact::ResidentProfileKind;
        let literals = [
            (
                ResidentProfileKind::LlamaBidirectional,
                crate::encoder::tests::literal(),
            ),
            (
                ResidentProfileKind::GemmaEmbedding2,
                crate::encoder_gemma_tests::gemma_literal(),
            ),
        ];
        for (kind, (metadata, _, constants)) in literals {
            for compute in [
                crate::encoder_int::Compute::Exact,
                crate::encoder_int::Compute::Int,
            ] {
                let mut program =
                    crate::encoder::CpuEncoderProgram::new(kind, metadata.clone(), &constants)
                        .expect("a program");
                program.compute = compute;
                program.cut_decoded_scratch().expect("the seal's cut");
                let sealed = program.request_widths().expect("the program's widths");
                let priced = crate::encoder::sealed_request_widths(kind, &metadata, compute)
                    .expect("the metadata's widths");
                assert_eq!(priced, sealed, "{kind:?} {compute:?}");
            }
        }
    }

    #[test]
    fn whole_budget_fit_preserves_selected_working_and_all_seats_at_the_one_block_frontier() {
        let shape = gemma();
        let model = 128 << 20;
        let per = working(PoolMode::Seats, INT, &shape, 1, 512, 512, 4096)
            .expect("working")
            .bytes;
        let fixed = model + 2 * per;
        let budget = fixed + 3_145_728;
        let request = policy(WorkspacePolicyRepr::POOL_FIT_BUDGET, budget);
        let fit = fit_pool(&shape, &request, model, per, u64::MAX, 4096).expect("two blocks");
        assert_eq!(fit, (32, 2 * per + 3_145_728));
        assert_eq!(model + fit.1, budget);
        let mut smaller = request;
        smaller.pool_value = budget - 1;
        assert_eq!(
            fit_pool(&shape, &smaller, model, per, u64::MAX, 4096)
                .expect("one block")
                .0,
            16
        );
        smaller.pool_value = fixed + 1_572_864 - 1;
        assert_eq!(
            fit_pool(&shape, &smaller, model, per, u64::MAX, 4096)
                .expect_err("no block")
                .status(),
            Status::BUSY
        );
        let device = policy(WorkspacePolicyRepr::POOL_FIT_DEVICE, 0);
        assert_eq!(
            fit_pool(&shape, &device, model, per, budget, 4096).expect("device room"),
            fit
        );
        assert_eq!(
            fit_pool(&shape, &request, model, per, fixed + 1_572_864, 4096)
                .expect("existing promises reduce room")
                .0,
            16
        );
        let whole = policy(WorkspacePolicyRepr::POOL_WHOLE, 0);
        assert_eq!(
            fit_pool(&shape, &whole, model, per, budget, 4096)
                .expect_err("whole cannot shrink")
                .status(),
            Status::BUSY
        );
        let explicit = policy(WorkspacePolicyRepr::POOL_POSITIONS, 17);
        assert_eq!(
            fit_pool(&shape, &explicit, model, per, budget, 4096)
                .expect("explicit last partial block")
                .0,
            17
        );
    }

    #[test]
    fn a_served_window_past_the_encoders_is_sized_at_the_encoders() {
        let mut shape = gemma();
        shape.context = 262_144;
        let whole = working(PoolMode::Seats, INT, &shape, 1, 8192, 256, 4096)
            .expect("the encoder's own window");
        let wider = working(PoolMode::Seats, INT, &shape, 1, 262_144, 256, 4096)
            .expect("a served window past it");
        assert_eq!(wider.bytes, whole.bytes);
        assert_eq!(
            cache_charge(&shape, 262_144, 4096).expect("wider"),
            cache_charge(&shape, 8192, 4096).expect("whole"),
        );
        // the clamp is the window, not a licence: no positions and no seats are still refused
        assert!(working(PoolMode::Seats, INT, &shape, 1, 0, 256, 4096).is_err());
        assert!(working(PoolMode::Seats, INT, &shape, 33, 262_144, 256, 4096).is_err());
    }

    #[test]
    fn cache_only_budget_and_hostile_dimensions_refuse_without_wrapping() {
        let mut shape = gemma();
        shape.layers = 16;
        shape.hidden = 2048;
        shape.feed_forward = 8192;
        shape.query_heads = 32;
        shape.kv_heads = 8;
        shape.head_dim = 64;
        shape.rotary_dim = 64;
        let per = working(PoolMode::Seats, INT, &shape, 1, 8192, 8192, 4096)
            .expect("working")
            .bytes;
        let mut request = policy(WorkspacePolicyRepr::POOL_FIT_BUDGET, 64 << 20);
        request.selected_context = 8192;
        request.seats = 1;
        assert_eq!(
            fit_pool(&shape, &request, 0, per, u64::MAX, 4096)
                .expect_err("scratch alone exceeds cache-only budget")
                .status(),
            Status::BUSY
        );
        assert_eq!(
            fit_pool(&shape, &request, u64::MAX, per, u64::MAX, 4096)
                .expect_err("checked total")
                .status(),
            Status::INVALID
        );
        shape.hidden = 1 << 61;
        assert_eq!(
            working(PoolMode::Seats, INT, &shape, 1, 1, 1, 4096)
                .expect_err("hostile hidden")
                .status(),
            Status::INVALID
        );
        assert_eq!(
            cache_charge(&gemma(), 1, 3000)
                .expect_err("invalid page")
                .status(),
            Status::INVALID
        );
    }

    /// **The begin reserves the most any program it can seal allocates** (owner decision of 2026-11-16, fix of the same
    /// day): for a manifest of `Q8_0` planes the larger of the planning word's figure in integers and on the exact path (the
    /// plan, which may choose either, comes after the begin), the profile moving nothing; for an affine manifest the exact
    /// path's; and for a manifest of two K-quant formats, two activation sets a group and the larger tile.
    ///
    /// **Mutation caught:** the begin sized at the integer path alone, the exact path missed, an affine manifest priced in
    /// integers, or one activation set where a group can hold two.
    #[test]
    fn the_begin_reserves_the_most_any_program_it_can_seal_allocates() {
        let shape = gemma();
        let q8 = ProductFormats::of(Some(IntFormat::Q8));
        for name in ["amd-gemma-embedding2", "amd-llama-bidirectional"] {
            let model = snapshot(name, shape);
            for positions in [1, 256, 512, 8192] {
                let planned = |compute| {
                    working(
                        PoolMode::OneBudget,
                        compute,
                        &shape,
                        1,
                        positions,
                        256,
                        4096,
                    )
                    .expect("the planning word")
                    .budgeted
                        / 2
                };
                assert_eq!(
                    crate::encoder_load::working_bound(&model, q8, positions, 4096)
                        .expect("the begin's figure"),
                    planned(INT).max(planned(crate::encoder_int::Compute::Exact)),
                    "{name} {positions}"
                );
            }
        }
        let model = snapshot("amd-gemma-embedding2", shape);
        let exact = RequestWidths::of_shape(&shape, ProductFormats::of(None)).expect("widths");
        assert_eq!(
            crate::encoder_load::working_bound(&model, ProductFormats::of(None), 512, 4096)
                .expect("affine"),
            request_demand(&exact, 512, 512, 4096)
                .expect("exact")
                .total()
                .expect("total"),
            "an affine manifest reserves the exact path"
        );
        let two =
            ProductFormats::of(Some(IntFormat::Q5)).or(ProductFormats::of(Some(IntFormat::Q6)));
        let q6 = ProductFormats::of(Some(IntFormat::Q6));
        let figure = |formats| {
            request_demand(
                &RequestWidths::of_shape(&shape, formats).expect("widths"),
                512,
                512,
                4096,
            )
            .expect("demand")
            .transients
        };
        assert!(
            // the larger format alone has the larger set and the larger tile: only the second set tells them apart
            figure(two) > figure(q6),
            "a group that may hold two formats holds two activation sets"
        );
        let mut shape = shape;
        shape.layers = 16;
        shape.hidden = 2048;
        shape.feed_forward = 8192;
        shape.query_heads = 32;
        shape.kv_heads = 8;
        shape.head_dim = 64;
        shape.rotary_dim = 64;
        let model = snapshot("amd-llama-bidirectional", shape);
        let working = crate::encoder_load::working_bound(
            &model,
            ProductFormats::of(Some(IntFormat::Q8)),
            8192,
            4096,
        )
        .expect("Nemotron");
        let parameters_and_bookkeeping = 1_312_980_992 + 311_296 + 4_120_576;
        let mut request = policy(WorkspacePolicyRepr::POOL_WHOLE, 0);
        request.selected_context = 8192;
        let (_, two) = fit_pool(
            &shape,
            &request,
            parameters_and_bookkeeping,
            working,
            4 << 30,
            4096,
        )
        .expect("two seats of the whole window");
        assert!(parameters_and_bookkeeping + two < 4 << 30);
        request.seats = 32;
        let (_, many) = fit_pool(
            &shape,
            &request,
            parameters_and_bookkeeping,
            working,
            4 << 30,
            4096,
        )
        .expect("thirty-two seats of the whole window");
        assert_eq!(
            many, two,
            "the scratch is charged for the running requests, not the seats"
        );
        request.seats = 1;
        let (_, workspace) = fit_pool(
            &shape,
            &request,
            parameters_and_bookkeeping,
            working,
            4 << 30,
            4096,
        )
        .expect("one seat");
        assert_eq!(
            workspace,
            working + cache_charge(&shape, 8192, 4096).expect("a cache")
        );
    }

    #[test]
    fn actual_begin_shortage_refunds_parser_promise_and_valid_retry_keeps_distinct_windows() {
        let _lock = crate::host::plugin_lock();
        crate::host::reset();
        let mut backend = crate::executor::backend();
        let fixture = crate::encoder_load::tests::fixture(&mut backend);
        let figures = crate::placement::PlacementFigures {
            total: Some(16 << 30),
            available: Some(8 << 30),
            page: Some(crate::placement::page_bytes()),
            kernel_reserve: Some(4096),
        };
        let before = backend
            .placement_report(fixture.device, &figures)
            .expect("before")
            .device_free;
        let mut policy = fixture.policy;
        policy.pool_kind = WorkspacePolicyRepr::POOL_FIT_BUDGET;
        policy.pool_value = 1;
        let address = ContentHashRepr::of(&fixture.manifest.content_address().expect("address"))
            .expect("hash");
        let error = crate::encoder_load::begin(
            &mut backend,
            fixture.device,
            &fixture.context,
            &fixture.snapshot,
            &policy,
            &address,
            &fixture.bytes,
        )
        .expect_err("complete-workspace shortage");
        // the refusal says why first, then names the limit (seats, window, working set, model, room, the largest window that fits)
        assert_eq!(error.status(), Status::BUSY);
        // through the real begin: the record reads memory (the host waits for room on it)
        let mut record = tenta_device::plugin::refusal::DeviceRefusalRecord::new();
        assert!(error.note_on(&mut record));
        assert_eq!(
            record.last().code,
            tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
            "{}",
            error.reason
        );
        assert!(
            error.reason.starts_with(FITS_NO_BLOCK)
                && error.reason.contains("seat(s) of a")
                && error.reason.contains("the window fits"),
            "{}",
            error.reason
        );
        assert_eq!(
            backend
                .placement_report(fixture.device, &figures)
                .expect("after refusal")
                .device_free,
            before
        );
        assert!(backend.residents().loads.is_empty() && backend.residents().workspaces.is_empty());
        let mut hostile = fixture.snapshot;
        hostile.shape.hidden = 1 << 61;
        let error = crate::encoder_load::begin(
            &mut backend,
            fixture.device,
            &fixture.context,
            &hostile,
            &fixture.policy,
            &address,
            &fixture.bytes,
        )
        .expect_err("hostile geometry");
        assert_eq!(
            (error.status(), error.reason.as_str()),
            (Status::INVALID, "CPU encoder unsupported geometry")
        );
        assert_eq!(
            backend
                .placement_report(fixture.device, &figures)
                .expect("after hostile shape")
                .device_free,
            before
        );
        policy.pool_kind = WorkspacePolicyRepr::POOL_POSITIONS;
        let pair = crate::encoder_load::begin(
            &mut backend,
            fixture.device,
            &fixture.context,
            &fixture.snapshot,
            &policy,
            &address,
            &fixture.bytes,
        )
        .expect("valid retry");
        let record = &backend.residents().loads[&pair.load.0.raw];
        assert_eq!((record.working_positions, record.positions), (2, 1));
        assert_eq!(
            record.workspace_reserved,
            crate::encoder_load::working_bound(
                &fixture.snapshot,
                ProductFormats::of_manifest(&fixture.manifest),
                2,
                crate::placement::page_bytes()
            )
            .expect("fixture demand")
                + cache_charge(&fixture.snapshot.shape, 1, crate::placement::page_bytes())
                    .expect("cache")
        );
        crate::encoder_load::abort(&mut backend, pair.load, pair.workspace, &fixture.context)
            .expect("release retry");
        drop(backend);
        crate::host::reset();
    }
}
