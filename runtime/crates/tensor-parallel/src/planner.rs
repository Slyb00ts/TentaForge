// =============================================================================
// File: planner.rs
// Description: The planner's contract (ADR-0049 decision 9): a topology description in — devices,
//              measured links, nodes — and for one model and context target out: fast-link
//              islands, a tensor degree and attention layout per island, pipeline stages only
//              when the model fits no island, data-parallel replicas otherwise, every choice
//              printed. Fit first, then measured pass times; never a predicted speed.
// Example: let plan = plan(&PlanInputs { topology, model, context, measured_passes: vec![] })?;
// =============================================================================

//! **The rule.** For each island, the smallest tensor degree whose busiest card holds its weight
//! shard, the replicated tensors, the working set, its share of the recurrent state and the
//! context target's cache — the attention layout chosen by that cache: query heads when they fit
//! (no merge exchange), the key-head × sequence grid otherwise (ADR-0049 decision 3). A group is
//! widened past that only while a **measured** pass at the wider degree is faster; with no
//! measurement it stays the smallest that fits. The island's remaining devices form further
//! groups of the same degree (data-parallel replicas). Only when the model fits no island at any
//! degree are islands composed as pipeline stages, each stage a tensor group inside its island.
//!
//! **What it refuses.** Mixed GPU targets (owner ruling O5: kernels are per target and the
//! row-exact rule needs one program per family); a malformed description (an unknown or repeated
//! device, a link to itself, a peer-mapped link across machines, a measurement that is not a
//! finite positive number); and a model no composition holds. Mixed memory is allowed: a group
//! follows its smallest card.
//!
//! **A declared composition** ([`plan_declared`], slice S24-11) is what the serving road runs
//! today: `--devices` names a tensor group or a pipeline, and the planner plans it over the same
//! topology — islands, layout, busiest-card bytes, the `hardware=` label — reporting its fit rather
//! than enforcing it (the backend's placement ledger admits the load). [`Residency::Ledger`] is
//! that road's residency since S24-4: a card of a group holds what the backend places on it, by
//! the one rule both read ([`crate::residency`]) — a hybrid model's shards and every replicated
//! tensor, a dense model's feed-forward shards and every other tensor (S24-5). The engines' widest
//! group ([`ModelSpec::served_degree`]: either engine any group the span admits, since S24-5 and
//! S24-6) bounds a plan as the model's units do.
//!
//! **What it is not yet.** A reader of the backend's startup link measurement (S24-9 measures every
//! pair of a loaded group and chooses its exchange algorithm in the backend; the figures reach the
//! planner only as `link` lines of a description until the ABI revision, S24-12), the cross-machine
//! transport (S24-13), a serving composition that runs more than the
//! plan's first replica, and the ABI revision that carries a plan's span (S24-12). Per-layer
//! bytes are taken as uniform across layers when a pipeline divides them, which a model's own
//! manifest will replace. Every composition of more than two devices, across machines, with a
//! sliced grid or a group at sharded residency (which no card has run) is printed
//! `hardware=unverified` (decision 1).

use crate::error::{TensorParallelError, TensorParallelResult};
use crate::partition::{
    AttentionLayout, TensorUnits, f16_row_bytes, fp8_row_bytes, grid_layout, kv_bytes_per_position,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// **One device of the topology.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceSpec {
    /// Unique in the topology; groups list their devices in increasing id (rank order).
    pub id: u32,
    /// The machine the device is in.
    pub node: u32,
    /// The GPU target (`gfx1201`): one per topology.
    pub target: String,
    /// Device memory the model may use, bytes.
    pub memory_bytes: u64,
}

/// **How two devices reach each other.**
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LinkKind {
    /// Same machine, each maps the other's memory: an island edge.
    PeerMapped,
    /// Same machine through host memory (a refused peer mapping): never an island edge.
    HostStaged,
    /// Different machines.
    Network,
    /// Same machine, and nobody has probed whether the pair maps each other's memory (the host
    /// reads no peer-mapping fact before the backend opens the cards; the backend maps each pair at
    /// load and keeps a host seam where a mapping is refused). **Never an island edge**: a link
    /// that is not known to be fast is planned as if it were not.
    Unprobed,
}

impl LinkKind {
    /// The word a topology description and a plan line spell the kind with.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::PeerMapped => "peer",
            Self::HostStaged => "host",
            Self::Network => "network",
            Self::Unprobed => "unprobed",
        }
    }

    /// The kind a description spells `word`, or `None`.
    #[must_use]
    pub fn of_name(word: &str) -> Option<Self> {
        [
            Self::PeerMapped,
            Self::HostStaged,
            Self::Network,
            Self::Unprobed,
        ]
        .into_iter()
        .find(|kind| kind.name() == word)
    }
}

/// **A link's figures as the operator's description declares them** (one signalled hop and a one-way
/// rate). Since slice S24-9 the AMD backend measures every pair of a group it loads at startup and
/// prints the figures in this description's own `link` grammar (`exchange::link_line`), which an
/// operator can hand back to `--topology`; the host's planner runs before any card is open, so it
/// reads them from the description and never measures them itself (carrying them over the ABI is
/// S24-12's). The planner chooses nothing by them; the backend chooses its exchange algorithm from
/// its own measured exchange times (`exchange::ExchangeChoice`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkFigures {
    /// One signalled hop, microseconds.
    pub latency_us: f64,
    /// Bytes a microsecond one way.
    pub bytes_per_us: f64,
}

/// **One link between two devices**: its kind, and its figures when a description declares them.
/// Absent figures are a fact the plan prints (`figures_absent`), never ones the planner makes up:
/// the planner reads no link cost to choose anything, and without a pass time it never widens a
/// group past the smallest that fits (the conservative default).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkSpec {
    pub a: u32,
    pub b: u32,
    pub kind: LinkKind,
    pub figures: Option<LinkFigures>,
}

/// **The topology description** (ADR-0049 section 6.1): devices and their links. A pair with no
/// link is unreachable from each other.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TopologySpec {
    pub devices: Vec<DeviceSpec>,
    pub links: Vec<LinkSpec>,
}

/// The format of the attention cache, which decides its bytes a position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheRows {
    F16,
    Fp8,
}

/// **One layer of a model, as a stage weighs it**: its weight bytes, and whether it holds a key
/// and value cache (an attention layer) or a recurrent state only. The span's ledger
/// (`tenta_serving::stages`) and the planner read the same figures through [`stage_weights`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageLayer {
    pub weight_bytes: u64,
    pub cached: bool,
}

/// **The weights outside every layer, and which stage keeps which** (multi-GPU slice E2): what
/// every stage keeps (the output norm and the rest), the head only the last stage keeps, the
/// embedding the first keeps — and the last as well when `embedding_on_last` (a hybrid model, whose
/// drafter gathers from it, or a head tied to the embedding).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageTail {
    pub shared: u64,
    pub head: u64,
    pub embedding: u64,
    pub embedding_on_last: bool,
    /// Extra cache rows per block owned by the last stage, outside the target layers.
    pub last_cache_rows: u64,
}

impl StageTail {
    /// A tail every stage keeps whole, of `bytes`.
    #[must_use]
    pub const fn whole(bytes: u64) -> Self {
        Self {
            shared: bytes,
            head: 0,
            embedding: 0,
            embedding_on_last: false,
            last_cache_rows: 0,
        }
    }

    /// The cache rows held by a stage, including any rows its tail needs.
    #[must_use]
    pub const fn cache_rows(&self, cached_layers: u64, last: bool) -> u64 {
        if last {
            cached_layers.saturating_add(self.last_cache_rows)
        } else {
            cached_layers
        }
    }

    /// The bytes of the tail the stage that is `first` and/or `last` keeps.
    #[must_use]
    pub const fn bytes(&self, first: bool, last: bool) -> u64 {
        let mut bytes = self.shared;
        if last {
            bytes = bytes.saturating_add(self.head);
        }
        if first || (last && self.embedding_on_last) {
            bytes = bytes.saturating_add(self.embedding);
        }
        bytes
    }
}

/// **What the stage holding `range` of `layers` keeps**: its layers' weight bytes plus the part of
/// `tail` it reads (the first stage begins at layer 0, the last ends at the last layer), and how
/// many cache rows it owns. The span's ledger and the planner share this rule.
#[must_use]
pub fn stage_weights(layers: &[StageLayer], tail: &StageTail, range: &Range<usize>) -> (u64, u64) {
    let held = layers.get(range.clone()).unwrap_or_default();
    let weights = held
        .iter()
        .fold(0_u64, |sum, layer| sum.saturating_add(layer.weight_bytes));
    let cached = held.iter().filter(|layer| layer.cached).count() as u64;
    let last = range.end >= layers.len();
    let kept = tail.bytes(range.start == 0, last);
    (weights.saturating_add(kept), tail.cache_rows(cached, last))
}

/// **A model's layers and tail as they are**, when its manifest is at hand: the planner then counts
/// each stage's own layers, its cached layers and the tail it keeps, as the span's ledger does,
/// instead of spreading the totals evenly by layer count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerProfile {
    pub layers: Vec<StageLayer>,
    pub tail: StageTail,
}

/// **The model, as placement sees it.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSpec {
    /// Layers, for dividing a pipeline.
    pub layers: usize,
    /// Full-attention layers among them.
    pub attention_layers: usize,
    /// Weight bytes every tensor degree divides (feed-forward, recurrent value rows, contraction
    /// shards, the vocabulary head).
    pub split_weight_bytes: u64,
    /// Weight bytes every card of a group holds whole (embedding, norms, recurrent query and key
    /// rows, convolution, attention output projection).
    pub replicated_weight_bytes: u64,
    /// The working set a card holds whatever the degree (exchange slots, scratch, signals).
    pub working_bytes: u64,
    /// One seat's recurrent state over every recurrent layer, divided by the degree.
    pub recurrent_state_bytes_per_seat: u64,
    /// The units bounding a group's width, and the attention's heads.
    pub units: TensorUnits,
    /// Elements of one attention head.
    pub head_dim: usize,
    pub cache: CacheRows,
    /// What a card of a group of two or more holds for the exchange beside the model.
    pub group_bytes: GroupBytes,
    /// What a card of a group holds of the model: its shards (ADR-0049 S24-4) or the whole of it
    /// (the serving road today).
    pub residency: Residency,
    /// The layers and tail as the manifest states them, when known; under
    /// [`Residency::Ledger`] a one-card stage is then weighed by [`stage_weights`]. `None` spreads
    /// `split_weight_bytes`, `replicated_weight_bytes` and `attention_layers` evenly.
    pub profile: Option<LayerProfile>,
    /// **The widest tensor group the serving engines run this model in** (ADR-0049): both engines
    /// sum any group the span admits by the rank tree (slices S24-5 and S24-6), so a served model's
    /// is the span's thirty-two (ABI 24; eight before it). The planner never chooses a wider group
    /// and refuses a declared one by name. A dry run of the design plans what the rules allow:
    /// [`MAX_TENSOR_RANKS`](crate::partition::MAX_TENSOR_RANKS).
    pub served_degree: usize,
}

/// **What a card of a tensor group holds for the exchange** beside its share of the model: the
/// pair's slots, signals and head buffer, and two more receive slots for every sender past the
/// pair's one. A card alone holds none of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupBytes {
    pub pair: u64,
    pub per_sender_past_pair: u64,
}

impl GroupBytes {
    /// The bytes a card of a group of `degree` holds for the exchange.
    #[must_use]
    pub fn of(&self, degree: usize) -> u64 {
        if degree < 2 {
            return 0;
        }
        let extra = u64::try_from(degree - 2).unwrap_or(u64::MAX);
        self.pair
            .saturating_add(extra.saturating_mul(self.per_sender_past_pair))
    }
}

/// **What a card of a tensor group holds of the model.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Residency {
    /// The rule ADR-0049 plans for, as a model of it a description can declare without a manifest
    /// (dry runs): a card holds `1/N` of the split weights and of the recurrent state, its
    /// attention layout's share of the cache, and every replicated tensor.
    Sharded,
    /// **The serving road (ADR-0049 slice S24-4): a card holds what the backend places on it**, by
    /// the rule both read off the model's manifest ([`crate::residency::ShardModel`]): a hybrid
    /// model's rank its shards and every replicated tensor (`sharded`), and since slice S24-5 a
    /// dense model's rank too (its feed-forward shards); `sharded` false is a rank that holds the
    /// whole model. `group_weight_bytes[d - 2]` is the
    /// weight bytes the busiest card of a group of `d` holds (a degree past the list, or one whose
    /// figure is zero, has no share);
    /// a card alone holds its stage's layers and tail ([`stage_weights`]). The cache is the whole
    /// cache at the backend's own figure a block (`cache_bytes_per_block` for one cached layer, a
    /// block `block_positions` positions), the recurrent state whole. `group_layouts[d - 2]` is the
    /// attention layout a group of `d` runs on the serving road, by the residency rule the backend
    /// cuts it by (`residency::attention_split`: its key-head shares, the grid past the key heads
    /// since slice S24-8, or whole by name); a degree past the list is printed as query heads.
    Ledger {
        group_weight_bytes: Vec<u64>,
        sharded: bool,
        cache_bytes_per_block: u64,
        block_positions: u64,
        group_layouts: Vec<AttentionLayout>,
    },
}

/// **The context the deployment declares it must hold**: positions a seat and seats at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextTarget {
    pub positions: u64,
    pub seats: u64,
}

/// **A measured pass at a tensor degree** on this machine (`--diagnostics gpu-stamps` or a timed pass at
/// startup). The only speed the planner reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassMeasurement {
    pub degree: usize,
    pub pass_us: f64,
}

/// **Everything the planner decides from.**
#[derive(Clone, Debug, PartialEq)]
pub struct PlanInputs {
    pub topology: TopologySpec,
    pub model: ModelSpec,
    pub context: ContextTarget,
    pub measured_passes: Vec<PassMeasurement>,
}

/// **One pipeline stage**: a tensor group of one island and the layers it runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagePlan {
    pub island: usize,
    /// The group's devices in rank order.
    pub devices: Vec<u32>,
    pub layout: AttentionLayout,
    pub layers: Range<usize>,
    /// The busiest card's bytes, as the fit check counted them.
    pub card_bytes: u64,
    /// Whether the busiest card's bytes fit its smallest device: always for a planned stage; a
    /// declared one ([`plan_declared`]) says what it found, because there the byte ledger of the
    /// backend's own placement reports decides.
    pub fits: bool,
}

impl StagePlan {
    /// The stage's tensor degree.
    #[must_use]
    pub fn degree(&self) -> usize {
        self.devices.len()
    }
}

/// **One data-parallel replica**: its stages in layer order (one stage when it fits an island).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicaPlan {
    pub stages: Vec<StagePlan>,
}

/// **The planner's answer.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParallelPlan {
    /// Every island, its devices in increasing id.
    pub islands: Vec<Vec<u32>>,
    pub replicas: Vec<ReplicaPlan>,
    /// Devices no replica uses.
    pub idle: Vec<u32>,
    /// The plan as the startup lines print it.
    pub lines: Vec<String>,
}

fn malformed(reason: String) -> TensorParallelError {
    TensorParallelError::Topology { reason }
}

/// Refuses a malformed description and mixed GPU targets; answers the devices by id.
fn admit(topology: &TopologySpec) -> TensorParallelResult<BTreeMap<u32, &DeviceSpec>> {
    let Some(first) = topology.devices.first() else {
        return Err(malformed("no devices".to_string()));
    };
    let mut devices = BTreeMap::new();
    for device in &topology.devices {
        if device.target != first.target {
            return Err(malformed(format!(
                "mixed GPU targets {} and {} (owner ruling O5)",
                first.target, device.target
            )));
        }
        if devices.insert(device.id, device).is_some() {
            return Err(malformed(format!("device {} named twice", device.id)));
        }
    }
    let mut pairs = BTreeSet::new();
    for link in &topology.links {
        let (Some(a), Some(b)) = (devices.get(&link.a), devices.get(&link.b)) else {
            return Err(malformed(format!(
                "a link {}-{} to an unknown device",
                link.a, link.b
            )));
        };
        if link.a == link.b {
            return Err(malformed(format!("device {} linked to itself", link.a)));
        }
        if !pairs.insert((link.a.min(link.b), link.a.max(link.b))) {
            return Err(malformed(format!(
                "link {}-{} described twice",
                link.a, link.b
            )));
        }
        let same_node = a.node == b.node;
        if (link.kind == LinkKind::Network) == same_node {
            return Err(malformed(format!(
                "a {} link {}-{} between devices of {} machine",
                link.kind.name(),
                link.a,
                link.b,
                if same_node { "one" } else { "different" }
            )));
        }
        let measured = |value: f64| value.is_finite() && value > 0.0;
        if let Some(measurement) = link.figures
            && (!measured(measurement.latency_us) || !measured(measurement.bytes_per_us))
        {
            return Err(malformed(format!(
                "link {}-{} with a measurement that is not a finite positive number",
                link.a, link.b
            )));
        }
    }
    Ok(devices)
}

/// **The islands**: per machine, devices taken in increasing id, each joining the first island
/// whose every member it has a peer-mapped link to. Deterministic, and every pair inside an
/// island is a peer-mapped link (as probed or described; no link figure is read).
fn islands(devices: &BTreeMap<u32, &DeviceSpec>, links: &[LinkSpec]) -> Vec<Vec<u32>> {
    let peer: BTreeSet<(u32, u32)> = links
        .iter()
        .filter(|link| link.kind == LinkKind::PeerMapped)
        .map(|link| (link.a.min(link.b), link.a.max(link.b)))
        .collect();
    let linked = |a: u32, b: u32| peer.contains(&(a.min(b), a.max(b)));
    let mut islands: Vec<(u32, Vec<u32>)> = Vec::new();
    for device in devices.values() {
        let home = islands.iter_mut().find(|(node, members)| {
            *node == device.node && members.iter().all(|member| linked(*member, device.id))
        });
        match home {
            Some((_, members)) => members.push(device.id),
            None => islands.push((device.node, vec![device.id])),
        }
    }
    islands.into_iter().map(|(_, members)| members).collect()
}

/// `ceil(numerator / denominator)` of a byte figure, refusing an overflow.
fn ceil_div(numerator: u128, denominator: u128) -> TensorParallelResult<u64> {
    u64::try_from(numerator.div_ceil(denominator.max(1))).map_err(|_| {
        TensorParallelError::Overflow {
            what: "a card's bytes",
        }
    })
}

/// **The busiest card's bytes** for `layers` of the model on a group of `degree` in `layout`, or
/// `None` when the layout has no share for every card.
fn card_bytes(
    model: &ModelSpec,
    context: &ContextTarget,
    degree: usize,
    layout: AttentionLayout,
    layers: &Range<usize>,
) -> TensorParallelResult<Option<u64>> {
    let overflow = || TensorParallelError::Overflow {
        what: "a card's bytes",
    };
    if let Residency::Ledger {
        group_weight_bytes,
        cache_bytes_per_block,
        block_positions,
        ..
    } = &model.residency
    {
        return ledger_card_bytes(
            model,
            context,
            degree,
            layers,
            (group_weight_bytes, *cache_bytes_per_block, *block_positions),
        );
    }
    let (held, all) = (layers.len() as u128, model.layers.max(1) as u128);
    let degree_wide = degree.max(1) as u128;
    let split = ceil_div(
        u128::from(model.split_weight_bytes)
            .checked_mul(held)
            .ok_or_else(overflow)?,
        all.checked_mul(degree_wide).ok_or_else(overflow)?,
    )?;
    let replicated = ceil_div(
        u128::from(model.replicated_weight_bytes)
            .checked_mul(held)
            .ok_or_else(overflow)?,
        all,
    )?;
    let recurrent = ceil_div(
        u128::from(model.recurrent_state_bytes_per_seat)
            .checked_mul(u128::from(context.seats))
            .and_then(|bytes| bytes.checked_mul(held))
            .ok_or_else(overflow)?,
        all.checked_mul(degree_wide).ok_or_else(overflow)?,
    )?;
    let attention_layers = ceil_div(
        (model.attention_layers as u128)
            .checked_mul(held)
            .ok_or_else(overflow)?,
        all,
    )?;
    let attention_layers =
        usize::try_from(attention_layers).map_err(|_| TensorParallelError::Overflow {
            what: "attention layers",
        })?;
    let per_position = match model.cache {
        CacheRows::F16 => kv_bytes_per_position(
            model.units.query_heads,
            model.units.key_heads,
            model.head_dim,
            attention_layers,
            degree,
            layout,
            f16_row_bytes,
        ),
        CacheRows::Fp8 => kv_bytes_per_position(
            model.units.query_heads,
            model.units.key_heads,
            model.head_dim,
            attention_layers,
            degree,
            layout,
            fp8_row_bytes(model.head_dim),
        ),
    };
    let Some(per_position) = per_position else {
        return Ok(None);
    };
    let cache = (per_position * context.positions as f64 * context.seats as f64).ceil();
    if !cache.is_finite() || cache >= u64::MAX as f64 {
        return Err(TensorParallelError::Overflow {
            what: "the context's cache",
        });
    }
    let total = [
        split,
        replicated,
        recurrent,
        model.working_bytes,
        model.group_bytes.of(degree),
        cache as u64,
    ]
    .into_iter()
    .try_fold(0_u64, u64::checked_add)
    .ok_or(TensorParallelError::Overflow {
        what: "a card's bytes",
    })?;
    Ok(Some(total))
}

/// **The busiest card's bytes under [`Residency::Ledger`]**: its weights — a card alone its
/// stage's layers and tail, a card of a group of two or more the ledger's busiest figure for that
/// degree (of `layers`' share of the model when they are not all of it) — the whole cache of their
/// attention layers at the backend's own block figure, the whole recurrent state, the working set
/// and a group's exchange. `None` when a group is wider than the query heads (the query-head layout
/// needs one a card) or than the degrees the ledger holds.
fn ledger_card_bytes(
    model: &ModelSpec,
    context: &ContextTarget,
    degree: usize,
    layers: &Range<usize>,
    (group_weight_bytes, cache_bytes_per_block, block_positions): (&[u64], u64, u64),
) -> TensorParallelResult<Option<u64>> {
    let attends = model.units.key_heads > 0 && model.attention_layers > 0;
    if attends && degree > model.units.query_heads {
        return Ok(None);
    }
    let overflow = || TensorParallelError::Overflow {
        what: "a card's bytes",
    };
    let (held, all) = (layers.len() as u128, model.layers.max(1) as u128);
    let profiled = model
        .profile
        .as_ref()
        .map(|profile| stage_weights(&profile.layers, &profile.tail, layers));
    let weights = if degree > 1 {
        // a degree whose figure is zero is one the backend cannot split the model over (a gap in the list)
        let Some(group) = group_weight_bytes
            .get(degree - 2)
            .filter(|bytes| **bytes > 0)
        else {
            return Ok(None);
        };
        match &model.profile {
            // **A group holding part of the layers** (a pipeline of groups) keeps its layers' share
            // of the busiest card's layer bytes and the part of the tail its stage reads, whole —
            // the head on the last stage, the embedding on the first — as a card alone does
            // (`stage_weights`); the busiest card holds every tail tensor whole, so its layer bytes
            // are its figure less the whole tail (the S24-4 review's L3: the tail was prorated by
            // the layer fraction with the layers)
            Some(profile) => {
                let tail_whole = profile.tail.bytes(true, true);
                let kept = profile
                    .tail
                    .bytes(layers.start == 0, layers.end >= profile.layers.len());
                let layer_bytes = |range: &Range<usize>| {
                    profile
                        .layers
                        .get(range.clone())
                        .unwrap_or_default()
                        .iter()
                        .fold(0_u128, |sum, layer| sum + u128::from(layer.weight_bytes))
                };
                let (stage, every) = (layer_bytes(layers), layer_bytes(&(0..profile.layers.len())));
                ceil_div(
                    u128::from(group.saturating_sub(tail_whole))
                        .checked_mul(stage)
                        .ok_or_else(overflow)?,
                    every.max(1),
                )?
                .checked_add(kept)
                .ok_or_else(overflow)?
            }
            None => ceil_div(
                u128::from(*group).checked_mul(held).ok_or_else(overflow)?,
                all,
            )?,
        }
    } else {
        match profiled {
            Some((weights, _)) => weights,
            None => ceil_div(
                u128::from(model.split_weight_bytes)
                    .checked_add(u128::from(model.replicated_weight_bytes))
                    .and_then(|bytes| bytes.checked_mul(held))
                    .ok_or_else(overflow)?,
                all,
            )?,
        }
    };
    let recurrent = ceil_div(
        u128::from(model.recurrent_state_bytes_per_seat)
            .checked_mul(u128::from(context.seats))
            .and_then(|bytes| bytes.checked_mul(held))
            .ok_or_else(overflow)?,
        all,
    )?;
    let cache = if attends {
        let attention_layers = match profiled {
            Some((_, cached)) => cached,
            None => ceil_div(
                (model.attention_layers as u128)
                    .checked_mul(held)
                    .ok_or_else(overflow)?,
                all,
            )?,
        };
        let blocks = ceil_div(
            u128::from(context.positions)
                .checked_mul(u128::from(context.seats))
                .ok_or_else(overflow)?,
            u128::from(block_positions.max(1)),
        )?;
        u128::from(blocks)
            .checked_mul(u128::from(cache_bytes_per_block))
            .and_then(|bytes| bytes.checked_mul(u128::from(attention_layers)))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(TensorParallelError::Overflow {
                what: "the context's cache",
            })?
    } else {
        0
    };
    let total = [
        weights,
        recurrent,
        model.working_bytes,
        model.group_bytes.of(degree),
        cache,
    ]
    .into_iter()
    .try_fold(0_u64, u64::checked_add)
    .ok_or_else(overflow)?;
    Ok(Some(total))
}

/// The layout and busiest-card bytes of `layers` on `degree` cards of `memory` bytes each, or
/// `None` when no layout fits: query heads first (no merge exchange), the grid otherwise; a model
/// without full attention has no cache to lay out.
fn fit(
    model: &ModelSpec,
    context: &ContextTarget,
    degree: usize,
    memory: u64,
    layers: &Range<usize>,
) -> TensorParallelResult<Option<(AttentionLayout, u64)>> {
    let layouts = if model.units.key_heads == 0 || model.attention_layers == 0 {
        vec![AttentionLayout::NoAttention]
    } else if let Some(layout) = ledger_layout(model, degree) {
        vec![layout]
    } else if degree > 1 && model.residency == Residency::Sharded {
        vec![
            AttentionLayout::QueryHeads,
            grid_layout(model.units.key_heads, degree)?,
        ]
    } else {
        vec![AttentionLayout::QueryHeads]
    };
    for layout in layouts {
        if let Some(bytes) = card_bytes(model, context, degree, layout, layers)?
            && bytes <= memory
        {
            return Ok(Some((layout, bytes)));
        }
    }
    Ok(None)
}

/// An island's devices with the most memory first (ties by id): a group of `degree` takes the
/// first `degree`, so it follows the largest smallest card the island offers.
fn by_memory(island: &[u32], devices: &BTreeMap<u32, &DeviceSpec>) -> Vec<(u32, u64)> {
    let mut ordered: Vec<(u32, u64)> = island
        .iter()
        .filter_map(|id| devices.get(id).map(|device| (*id, device.memory_bytes)))
        .collect();
    ordered.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    ordered
}

/// The widest group an island may form: its size, bounded by the model's units and by the widest
/// group the serving engines run it in.
fn widest(model: &ModelSpec, island: &[u32]) -> usize {
    island.len().min(model.max_degree())
}

impl ModelSpec {
    /// **The widest tensor group of this model the planner forms**: its units' bound
    /// ([`TensorUnits::max_degree`]) and [`Self::served_degree`], at least one card.
    #[must_use]
    pub fn max_degree(&self) -> usize {
        self.units.max_degree().min(self.served_degree).max(1)
    }
}

/// **The smallest degree at which `layers` fit an island's best devices**, then widened while a
/// measured pass is faster: `(degree, layout, card bytes)`.
fn island_degree(
    inputs: &PlanInputs,
    island: &[u32],
    devices: &BTreeMap<u32, &DeviceSpec>,
    layers: &Range<usize>,
) -> TensorParallelResult<Option<(usize, AttentionLayout, u64)>> {
    let ordered = by_memory(island, devices);
    let memory_of = |degree: usize| {
        ordered
            .get(..degree)
            .and_then(|group| group.iter().map(|(_, memory)| *memory).min())
            .unwrap_or(0)
    };
    let widest = widest(&inputs.model, island);
    let mut chosen = None;
    for degree in 1..=widest {
        if let Some((layout, bytes)) = fit(
            &inputs.model,
            &inputs.context,
            degree,
            memory_of(degree),
            layers,
        )? {
            chosen = Some((degree, layout, bytes));
            break;
        }
    }
    let Some(mut current) = chosen else {
        return Ok(None);
    };
    // widen only while a measured pass is faster
    let measured = |degree: usize| {
        inputs
            .measured_passes
            .iter()
            .find(|pass| pass.degree == degree)
            .map(|pass| pass.pass_us)
    };
    let mut wider: Vec<usize> = inputs
        .measured_passes
        .iter()
        .map(|pass| pass.degree)
        .filter(|degree| *degree > current.0 && *degree <= widest)
        .collect();
    wider.sort_unstable();
    wider.dedup();
    for degree in wider {
        let (Some(now), Some(next)) = (measured(current.0), measured(degree)) else {
            break;
        };
        if next >= now {
            break;
        }
        match fit(
            &inputs.model,
            &inputs.context,
            degree,
            memory_of(degree),
            layers,
        )? {
            Some((layout, bytes)) => current = (degree, layout, bytes),
            None => break,
        }
    }
    Ok(Some(current))
}

/// One group an island forms: its devices in rank order, its layout and busiest-card bytes.
type IslandGroup = (Vec<u32>, AttentionLayout, u64);

/// The smallest degree from 1 at which `layers` fit the first devices of `ordered` (most memory
/// first): what a group of what is left of an island can be.
fn smallest_fit(
    inputs: &PlanInputs,
    ordered: &[(u32, u64)],
    layers: &Range<usize>,
) -> TensorParallelResult<Option<usize>> {
    for degree in 1..=ordered.len().min(inputs.model.max_degree()) {
        let memory = ordered
            .get(..degree)
            .and_then(|group| group.iter().map(|(_, memory)| *memory).min())
            .unwrap_or(0);
        if fit(&inputs.model, &inputs.context, degree, memory, layers)?.is_some() {
            return Ok(Some(degree));
        }
    }
    Ok(None)
}

/// **The groups an island's devices form**: groups of `degree`, largest memory first, each in rank
/// order and kept only when its smallest card still fits; then the devices left over form further
/// replicas at the smallest degree that fits them (degree 1 when one card holds the model), and so
/// on until nothing fits. What is left after that is idle (ADR-0049 decision 9).
fn island_groups(
    inputs: &PlanInputs,
    island: &[u32],
    devices: &BTreeMap<u32, &DeviceSpec>,
    degree: usize,
    layers: &Range<usize>,
) -> TensorParallelResult<(Vec<IslandGroup>, Vec<u32>)> {
    let mut left = by_memory(island, devices);
    let mut degree = degree;
    let mut groups = Vec::new();
    loop {
        let mut rest = Vec::new();
        for chunk in left.chunks(degree.max(1)) {
            let memory = chunk.iter().map(|(_, memory)| *memory).min().unwrap_or(0);
            let fits = if chunk.len() == degree {
                fit(&inputs.model, &inputs.context, degree, memory, layers)?
            } else {
                None
            };
            match fits {
                Some((layout, bytes)) => {
                    let mut ids: Vec<u32> = chunk.iter().map(|(id, _)| *id).collect();
                    ids.sort_unstable();
                    groups.push((ids, layout, bytes));
                }
                None => rest.extend_from_slice(chunk),
            }
        }
        if rest.is_empty() || rest.len() == left.len() {
            let mut idle: Vec<u32> = rest.into_iter().map(|(id, _)| id).collect();
            idle.sort_unstable();
            return Ok((groups, idle));
        }
        match smallest_fit(inputs, &rest, layers)? {
            Some(smaller) => {
                degree = smaller;
                left = rest;
            }
            None => {
                let mut idle: Vec<u32> = rest.into_iter().map(|(id, _)| id).collect();
                idle.sort_unstable();
                return Ok((groups, idle));
            }
        }
    }
}

/// **Plans the model over the topology** (ADR-0049 decision 9).
///
/// # Errors
///
/// A malformed topology, mixed GPU targets, a model of no layers, or a model no composition holds.
pub fn plan(inputs: &PlanInputs) -> TensorParallelResult<ParallelPlan> {
    let devices = admit(&inputs.topology)?;
    admit_model(&inputs.model)?;
    admit_passes(&inputs.measured_passes)?;
    let islands = islands(&devices, &inputs.topology.links);
    let whole = 0..inputs.model.layers;
    let mut replicas = Vec::new();
    let mut idle: Vec<u32> = Vec::new();
    let mut unfit: Vec<usize> = Vec::new();
    for (index, island) in islands.iter().enumerate() {
        match island_degree(inputs, island, &devices, &whole)? {
            Some((degree, _, _)) => {
                let (groups, rest) = island_groups(inputs, island, &devices, degree, &whole)?;
                idle.extend(rest);
                for (group, layout, card_bytes) in groups {
                    replicas.push(ReplicaPlan {
                        stages: vec![StagePlan {
                            island: index,
                            devices: group,
                            layout,
                            layers: whole.clone(),
                            card_bytes,
                            fits: true,
                        }],
                    });
                }
            }
            None => unfit.push(index),
        }
    }
    if replicas.is_empty() && inputs.model.residency != Residency::Sharded {
        // **The serving road's residency**: a model no group of an island holds at the ledger's
        // figures — its shards, or a dense model's whole arena — is divided by stages, one device a
        // stage, inside a machine as across machines (the E1/E2 road), consecutive stages linked
        let mut units: Vec<Vec<u32>> = devices.keys().map(|id| vec![*id]).collect();
        units.sort_by_key(|unit| unit.first().copied());
        let mut remaining: Vec<usize> = (0..units.len()).collect();
        while let Some(mut replica) = pipeline(inputs, &units, &devices, &mut remaining)? {
            for stage in &mut replica.stages {
                let first = stage.devices.first().copied();
                stage.island = islands
                    .iter()
                    .position(|island| first.is_some_and(|id| island.contains(&id)))
                    .unwrap_or(0);
            }
            replicas.push(replica);
        }
        if replicas.is_empty() {
            return Err(TensorParallelError::DoesNotFit {
                reason: format!(
                    "{} layers fit no card and no pipeline over {} devices, every card holding \
                     a group's whole model",
                    inputs.model.layers,
                    devices.len()
                ),
            });
        }
        let used: BTreeSet<u32> = replicas
            .iter()
            .flat_map(|replica| replica.stages.iter())
            .flat_map(|stage| stage.devices.iter().copied())
            .collect();
        idle = devices
            .keys()
            .copied()
            .filter(|id| !used.contains(id))
            .collect();
        unfit.clear();
    }
    if replicas.is_empty() {
        // the model fits no island: pipeline stages across islands, largest islands first
        unfit.sort_by(|a, b| {
            let (left, right) = (islands.get(*a), islands.get(*b));
            right.map(Vec::len).cmp(&left.map(Vec::len)).then(a.cmp(b))
        });
        while let Some(replica) = pipeline(inputs, &islands, &devices, &mut unfit)? {
            // a stage's island devices past its group are idle
            for stage in &replica.stages {
                if let Some(island) = islands.get(stage.island) {
                    idle.extend(island.iter().filter(|id| !stage.devices.contains(id)));
                }
            }
            replicas.push(replica);
        }
        if replicas.is_empty() {
            return Err(TensorParallelError::DoesNotFit {
                reason: format!(
                    "{} layers fit no island of {} and no pipeline over {} islands",
                    inputs.model.layers,
                    islands.iter().map(Vec::len).max().unwrap_or(0),
                    islands.len()
                ),
            });
        }
    }
    for index in unfit {
        if let Some(island) = islands.get(index) {
            idle.extend(island.iter().copied());
        }
    }
    idle.sort_unstable();
    let lines = lines(inputs, &devices, &islands, &replicas, &idle, Rule::Planned);
    Ok(ParallelPlan {
        islands,
        replicas,
        idle,
        lines,
    })
}

/// `stages` consecutive layer ranges of `layers` by the floor rule, for any number of stages (a
/// pipeline is not a tensor group and is not bounded by its width).
fn layer_ranges(layers: usize, stages: usize) -> TensorParallelResult<Vec<Range<usize>>> {
    let bound = |stage: usize| -> TensorParallelResult<usize> {
        usize::try_from((stage as u128) * (layers as u128) / (stages.max(1) as u128)).map_err(
            |_| TensorParallelError::Overflow {
                what: "a layer range",
            },
        )
    };
    (0..stages)
        .map(|stage| Ok(bound(stage)?..bound(stage + 1)?))
        .collect()
}

/// Whether some measured link joins a device of island `a` to a device of island `b`: a pipeline's
/// consecutive stages hand their hidden rows across it.
fn linked(islands: &[Vec<u32>], links: &[LinkSpec], a: usize, b: usize) -> bool {
    let (Some(a), Some(b)) = (islands.get(a), islands.get(b)) else {
        return false;
    };
    links.iter().any(|link| {
        (a.contains(&link.a) && b.contains(&link.b)) || (a.contains(&link.b) && b.contains(&link.a))
    })
}

/// **One pipeline replica** over the fewest of the `remaining` islands (largest first) whose
/// stages each fit, the layers divided by the floor rule. The stages form a chain: each next island
/// is the first remaining one with a measured link to the one before, so two consecutive stages
/// always have a link to hand their rows over. The islands it uses leave `remaining`. `None` when
/// no chain of the remaining islands holds the model.
fn pipeline(
    inputs: &PlanInputs,
    islands: &[Vec<u32>],
    devices: &BTreeMap<u32, &DeviceSpec>,
    remaining: &mut Vec<usize>,
) -> TensorParallelResult<Option<ReplicaPlan>> {
    let links = &inputs.topology.links;
    for stages in 2..=remaining.len() {
        if stages > inputs.model.layers {
            break;
        }
        let Some(&first) = remaining.first() else {
            break;
        };
        let mut chain = vec![first];
        while chain.len() < stages {
            let Some(&last) = chain.last() else {
                break;
            };
            let next = remaining
                .iter()
                .copied()
                .find(|island| !chain.contains(island) && linked(islands, links, last, *island));
            match next {
                Some(island) => chain.push(island),
                None => break,
            }
        }
        if chain.len() < stages {
            // no longer chain of linked islands exists from the first one
            break;
        }
        let ranges = layer_ranges(inputs.model.layers, stages)?;
        let mut planned = Vec::with_capacity(stages);
        for (index, layers) in chain.iter().zip(ranges) {
            let Some(island) = islands.get(*index) else {
                break;
            };
            match island_degree(inputs, island, devices, &layers)? {
                Some((degree, layout, card_bytes)) => {
                    let mut group: Vec<u32> = by_memory(island, devices)
                        .into_iter()
                        .take(degree)
                        .map(|(id, _)| id)
                        .collect();
                    group.sort_unstable();
                    planned.push(StagePlan {
                        island: *index,
                        devices: group,
                        layout,
                        layers,
                        card_bytes,
                        fits: true,
                    });
                }
                None => break,
            }
        }
        if planned.len() == stages {
            remaining.retain(|island| !chain.contains(island));
            return Ok(Some(ReplicaPlan { stages: planned }));
        }
    }
    Ok(None)
}

/// Refuses a model of no layers, and a layer profile that does not have the model's layers.
fn admit_model(model: &ModelSpec) -> TensorParallelResult<()> {
    if model.layers == 0 {
        return Err(TensorParallelError::Empty { what: "a model" });
    }
    if let Some(profile) = &model.profile
        && profile.layers.len() != model.layers
    {
        return Err(malformed(format!(
            "a layer profile of {} layers for a model of {}",
            profile.layers.len(),
            model.layers
        )));
    }
    Ok(())
}

/// Refuses a pass measurement that is not a finite positive time at a degree of one or more.
fn admit_passes(passes: &[PassMeasurement]) -> TensorParallelResult<()> {
    for pass in passes {
        if pass.degree == 0 || !pass.pass_us.is_finite() || pass.pass_us <= 0.0 {
            return Err(malformed(format!(
                "a pass measurement at degree {} of {} us",
                pass.degree, pass.pass_us
            )));
        }
    }
    Ok(())
}

/// **A composition the operator declared** rather than one the planner chose: what `--devices`
/// names on the serving road today (ADR-0049 decision 8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Declared {
    /// One tensor group of these devices, in rank order, over every layer (`--devices` with
    /// `--span tensor`, ABI 23 group 25).
    TensorGroup(Vec<u32>),
    /// One device a stage, in stage order; stage `i` ends at layer `ends[i]` (`--devices` alone,
    /// the layers divided by the host's split or `--split`).
    Pipeline { devices: Vec<u32>, ends: Vec<usize> },
}

/// Which rule a plan's lines say chose it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Planned,
    Declared,
}

/// **The layout the serving road runs a group of `degree` in** ([`Residency::Ledger`]'s
/// `group_layouts`, the residency rule's), `None` for one card, a degree the ledger does not list
/// or another residency.
fn ledger_layout(model: &ModelSpec, degree: usize) -> Option<AttentionLayout> {
    match &model.residency {
        Residency::Ledger { group_layouts, .. } if degree > 1 => {
            group_layouts.get(degree - 2).copied()
        }
        _ => None,
    }
}

/// The attention layout a declared group of `degree` runs: none without attention, the residency
/// rule's under the serving road's [`Residency::Ledger`] (slice S24-8 fixed its label), and under
/// [`Residency::Sharded`] the layout the fit picks, query heads when none fits.
fn declared_layout(
    model: &ModelSpec,
    context: &ContextTarget,
    degree: usize,
    memory: u64,
    layers: &Range<usize>,
) -> TensorParallelResult<AttentionLayout> {
    if model.units.key_heads == 0 || model.attention_layers == 0 {
        return Ok(AttentionLayout::NoAttention);
    }
    if let Some(layout) = ledger_layout(model, degree) {
        return Ok(layout);
    }
    if model.residency != Residency::Sharded {
        return Ok(AttentionLayout::QueryHeads);
    }
    Ok(fit(model, context, degree, memory, layers)?
        .map_or(AttentionLayout::QueryHeads, |(layout, _)| layout))
}

/// **Plans the composition the operator declared** over the topology (ADR-0049 decision 8):
/// the same admission (a malformed description and mixed GPU targets are refused), islands, layout
/// and busiest-card bytes as [`plan`], for a tensor group or a pipeline the operator named instead
/// of one the planner chose. Its fit is reported, not enforced (`fit=yes|no`): on the serving road
/// the byte ledger of the backend's own placement reports is what admits or refuses the load.
/// Devices of the topology the declaration does not name are idle in this plan.
///
/// # Errors
///
/// A malformed topology or declaration (no device, an unknown or repeated one, layer ends that do
/// not divide the model into one non-empty range a device), mixed GPU targets, a model of no
/// layers, or a group with no query head for every card.
pub fn plan_declared(
    inputs: &PlanInputs,
    declared: &Declared,
) -> TensorParallelResult<ParallelPlan> {
    let devices = admit(&inputs.topology)?;
    let model = &inputs.model;
    admit_model(model)?;
    admit_passes(&inputs.measured_passes)?;
    let named = match declared {
        Declared::TensorGroup(group) => group,
        Declared::Pipeline { devices, .. } => devices,
    };
    if named.is_empty() {
        return Err(malformed("a declared composition of no device".to_string()));
    }
    let mut seen = BTreeSet::new();
    for id in named {
        if !devices.contains_key(id) {
            return Err(malformed(format!(
                "the declared composition names device {id}, which the topology does not"
            )));
        }
        if !seen.insert(*id) {
            return Err(malformed(format!(
                "the declared composition names device {id} twice"
            )));
        }
    }
    let islands = islands(&devices, &inputs.topology.links);
    let island_of = |id: u32| {
        islands
            .iter()
            .position(|island| island.contains(&id))
            .unwrap_or(0)
    };
    let memory_of = |ids: &[u32]| {
        ids.iter()
            .filter_map(|id| devices.get(id).map(|device| device.memory_bytes))
            .min()
            .unwrap_or(0)
    };
    let stage = |ids: Vec<u32>, layers: Range<usize>| -> TensorParallelResult<StagePlan> {
        let memory = memory_of(&ids);
        let layout = declared_layout(model, &inputs.context, ids.len(), memory, &layers)?;
        let Some(card_bytes) = card_bytes(model, &inputs.context, ids.len(), layout, &layers)?
        else {
            return Err(malformed(format!(
                "a declared group of {} devices has no {} share for every card ({} query heads \
                 over {} key heads)",
                ids.len(),
                layout.label(),
                model.units.query_heads,
                model.units.key_heads
            )));
        };
        Ok(StagePlan {
            island: ids.first().map_or(0, |id| island_of(*id)),
            devices: ids,
            layout,
            layers,
            card_bytes,
            fits: card_bytes <= memory,
        })
    };
    let stages = match declared {
        Declared::TensorGroup(group) if group.len() > model.served_degree.max(1) => {
            return Err(TensorParallelError::NotServed {
                ranks: group.len(),
                served: model.served_degree.max(1),
            });
        }
        Declared::TensorGroup(group) => vec![stage(group.clone(), 0..model.layers)?],
        Declared::Pipeline { devices: ids, ends } => {
            let ordered = ends.windows(2).all(|pair| matches!(pair, [a, b] if a < b));
            if ends.len() != ids.len()
                || ends.first().is_none_or(|first| *first == 0)
                || ends.last() != Some(&model.layers)
                || !ordered
            {
                return Err(malformed(format!(
                    "declared layer ends {ends:?} do not divide {} layers into one non-empty \
                     range for each of {} devices",
                    model.layers,
                    ids.len()
                )));
            }
            let mut start = 0;
            let mut stages = Vec::with_capacity(ids.len());
            for (id, end) in ids.iter().zip(ends) {
                stages.push(stage(vec![*id], start..*end)?);
                start = *end;
            }
            stages
        }
    };
    let replicas = vec![ReplicaPlan { stages }];
    let idle: Vec<u32> = devices
        .keys()
        .copied()
        .filter(|id| !seen.contains(id))
        .collect();
    let lines = lines(inputs, &devices, &islands, &replicas, &idle, Rule::Declared);
    Ok(ParallelPlan {
        islands,
        replicas,
        idle,
        lines,
    })
}

/// The plan's startup lines: one for the topology, one for its links, one an island, one a
/// stage, one for a declared group that spans islands, one for idle.
fn lines(
    inputs: &PlanInputs,
    devices: &BTreeMap<u32, &DeviceSpec>,
    islands: &[Vec<u32>],
    replicas: &[ReplicaPlan],
    idle: &[u32],
    rule: Rule,
) -> Vec<String> {
    let list = |ids: &[u32]| ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    let target = inputs
        .topology
        .devices
        .first()
        .map_or("", |device| device.target.as_str());
    let mut lines = vec![format!(
        "topology devices={} target={target} islands={} replicas={} context={}x{} residency={} rule={}",
        inputs.topology.devices.len(),
        islands.len(),
        replicas.len(),
        inputs.context.seats,
        inputs.context.positions,
        match &inputs.model.residency {
            Residency::Sharded | Residency::Ledger { sharded: true, .. } => "sharded",
            Residency::Ledger { sharded: false, .. } => "whole-model-a-card",
        },
        match rule {
            Rule::Planned => "fit-then-measured",
            Rule::Declared => "declared",
        },
    )];
    lines.push(links_line(&inputs.topology.links, &inputs.measured_passes));
    for (index, island) in islands.iter().enumerate() {
        lines.push(format!("island {index} devices={}", list(island)));
    }
    for (index, replica) in replicas.iter().enumerate() {
        // verified only for what the pair has run: at most two devices, one machine, the
        // query-head attention
        let used: Vec<u32> = replica
            .stages
            .iter()
            .flat_map(|stage| stage.devices.iter().copied())
            .collect();
        let nodes: BTreeSet<u32> = used
            .iter()
            .filter_map(|id| devices.get(id).map(|device| device.node))
            .collect();
        // and never a grid with sequence slices, whose merge has not been measured
        let sliced = replica.stages.iter().any(
            |stage| matches!(stage.layout, AttentionLayout::Grid { slices, .. } if slices > 1),
        );
        // and never a group of the declared model of sharded residency, whose figures no card
        // placed: the pair has run at the ledger's residency, its shards (S24-4)
        let sharded_group = inputs.model.residency == Residency::Sharded
            && replica.stages.iter().any(|stage| stage.degree() > 1);
        let hardware = if used.len() <= 2 && nodes.len() <= 1 && !sliced && !sharded_group {
            "verified"
        } else {
            "unverified"
        };
        for (stage, plan) in replica.stages.iter().enumerate() {
            lines.push(format!(
                "replica {index} stage {stage} island={} devices={} tp={} layout={} layers={}..{} \
                 card_bytes={} fit={} hardware={}",
                plan.island,
                list(&plan.devices),
                plan.degree(),
                plan.layout.label(),
                plan.layers.start,
                plan.layers.end,
                plan.card_bytes,
                if plan.fits { "yes" } else { "no" },
                hardware,
            ));
            let spanned: BTreeSet<usize> = plan
                .devices
                .iter()
                .filter_map(|id| islands.iter().position(|island| island.contains(id)))
                .collect();
            if plan.degree() > 1 && spanned.len() > 1 {
                lines.push(format!(
                    "replica {index} stage {stage} spans islands={}: not every pair of its \
                     devices is a probed peer link; the backend maps each pair at load and keeps \
                     a host seam where a mapping is refused",
                    spanned
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                ));
            }
        }
    }
    if replicas.len() > 1 {
        lines.push(format!(
            "replicas 1..{} are the plan's: `tenta serve --span replicas` loads every replica in \
             one process behind one name (ADR-0061); every other road runs replica 0 alone",
            replicas.len() - 1
        ));
    }
    if !idle.is_empty() {
        lines.push(format!("idle devices={}", list(idle)));
    }
    lines
}

/// **The links line**: how many pairs of each kind, how many carry figures a description declared
/// (none is measured by this process), how many pass times were declared, and the rule that stands
/// in for what is absent.
fn links_line(links: &[LinkSpec], passes: &[PassMeasurement]) -> String {
    let count = |kind: LinkKind| links.iter().filter(|link| link.kind == kind).count();
    let declared = links.iter().filter(|link| link.figures.is_some()).count();
    let mut line = format!(
        "links pairs={} peer={} host={} network={} unprobed={} figures_declared={} \
         figures_absent={} passes_declared={}",
        links.len(),
        count(LinkKind::PeerMapped),
        count(LinkKind::HostStaged),
        count(LinkKind::Network),
        count(LinkKind::Unprobed),
        declared,
        links.len() - declared,
        passes.len(),
    );
    if declared < links.len() || passes.is_empty() {
        line.push_str(
            " default=conservative: an unprobed link is no island edge, no link cost is assumed, \
             and no group widens past the smallest that fits without a pass time",
        );
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// Qwen 3.8 27B as placement sees it (TF-P02-026 E3, the design note's shapes): 64 layers, 16
    /// of them full attention over 4 key heads of 256, 68 feed-forward and 24 recurrent units. The
    /// byte figures are round numbers of the right size, not the manifest's.
    fn qwen() -> ModelSpec {
        ModelSpec {
            layers: 64,
            attention_layers: 16,
            split_weight_bytes: 16 * GIB,
            replicated_weight_bytes: 3 * GIB,
            working_bytes: GIB,
            recurrent_state_bytes_per_seat: 151 << 20,
            units: TensorUnits {
                feed_forward: 68,
                recurrent: 24,
                query_heads: 24,
                key_heads: 4,
            },
            head_dim: 256,
            cache: CacheRows::F16,
            group_bytes: GroupBytes::default(),
            residency: Residency::Sharded,
            profile: None,
            served_degree: crate::partition::MAX_TENSOR_RANKS,
        }
    }

    fn link(a: u32, b: u32, kind: LinkKind) -> LinkSpec {
        LinkSpec {
            a,
            b,
            kind,
            figures: Some(LinkFigures {
                latency_us: if kind == LinkKind::PeerMapped {
                    13.6
                } else {
                    900.0
                },
                bytes_per_us: 27_000.0,
            }),
        }
    }

    /// `machines` machines of `cards` cards of `memory` bytes each, every pair inside a machine
    /// peer-mapped, every pair across machines a network link.
    fn machines(machines: u32, cards: u32, memory: u64) -> TopologySpec {
        let devices: Vec<DeviceSpec> = (0..machines * cards)
            .map(|id| DeviceSpec {
                id,
                node: id / cards,
                target: "gfx1201".to_string(),
                memory_bytes: memory,
            })
            .collect();
        let mut links = Vec::new();
        for a in 0..machines * cards {
            for b in a + 1..machines * cards {
                let kind = if a / cards == b / cards {
                    LinkKind::PeerMapped
                } else {
                    LinkKind::Network
                };
                links.push(link(a, b, kind));
            }
        }
        TopologySpec { devices, links }
    }

    fn inputs(topology: TopologySpec, positions: u64, seats: u64) -> PlanInputs {
        PlanInputs {
            topology,
            model: qwen(),
            context: ContextTarget { positions, seats },
            measured_passes: Vec::new(),
        }
    }

    fn passes(figures: &[(usize, f64)]) -> Vec<PassMeasurement> {
        figures
            .iter()
            .map(|(degree, pass_us)| PassMeasurement {
                degree: *degree,
                pass_us: *pass_us,
            })
            .collect()
    }

    fn shape(plan: &ParallelPlan) -> Vec<Vec<usize>> {
        plan.replicas
            .iter()
            .map(|replica| replica.stages.iter().map(StagePlan::degree).collect())
            .collect()
    }

    /// **One machine of two: a model one card holds is two replicas; a measured faster pair is one
    /// group of two**, by query heads (no merge exchange). Fit first, then measurement, never a
    /// prediction.
    #[test]
    fn a_pair_is_two_replicas_until_a_measured_pass_says_otherwise() {
        let plan = plan(&inputs(machines(1, 2, 32 * GIB), 65_536, 1)).unwrap();
        assert_eq!(plan.islands, vec![vec![0, 1]]);
        assert_eq!(shape(&plan), vec![vec![1], vec![1]]);
        assert!(plan.idle.is_empty());
        let mut measured = inputs(machines(1, 2, 32 * GIB), 65_536, 1);
        measured.measured_passes = passes(&[(1, 40_000.0), (2, 25_000.0)]);
        let plan = super::plan(&measured).unwrap();
        assert_eq!(shape(&plan), vec![vec![2]]);
        let stage = &plan.replicas[0].stages[0];
        assert_eq!(stage.devices, vec![0, 1]);
        assert_eq!(stage.layout, AttentionLayout::QueryHeads);
        assert!(
            plan.lines
                .iter()
                .any(|line| line.contains("tp=2 layout=query-heads")
                    && line.contains("hardware=unverified"))
        );
        // verified only at the residencies the pair has run: the ledger's, its shards (S24-4) or
        // a dense model's whole arena (S24-11)
        for sharded in [true, false] {
            measured.model.residency = Residency::Ledger {
                group_weight_bytes: vec![if sharded { 11 * GIB } else { 21 * GIB }],
                sharded,
                cache_bytes_per_block: 64 << 10,
                block_positions: 16,
                group_layouts: Vec::new(),
            };
            assert!(super::plan(&measured).unwrap().lines.iter().any(|line| {
                line.contains("tp=2 layout=query-heads") && line.contains("hardware=verified")
            }));
        }
        measured.model = qwen();
        // a measurement that is not faster does not widen
        measured.measured_passes = passes(&[(1, 40_000.0), (2, 41_000.0)]);
        assert_eq!(
            shape(&super::plan(&measured).unwrap()),
            vec![vec![1], vec![1]]
        );
    }

    /// **The context that fits decides the attention layout**: a target one card cannot cache
    /// takes the smallest group whose busiest card holds it, and at three cards only the grid's
    /// `1/N` cache fits where the query-head layout's half does not (ADR-0049 decision 3).
    #[test]
    fn the_context_target_picks_the_smallest_group_and_the_grid() {
        // 64 KiB a position: 256 Ki positions x 4 seats is 64 GiB of cache on one card
        let plan = plan(&inputs(machines(1, 8, 32 * GIB), 262_144, 4)).unwrap();
        let stage = &plan.replicas[0].stages[0];
        assert_eq!(stage.degree(), 3);
        assert_eq!(
            stage.layout,
            AttentionLayout::Grid {
                key_groups: 1,
                slices: 3
            }
        );
        assert!(stage.card_bytes <= 32 * GIB);
        // two replicas of three, two cards idle
        assert_eq!(shape(&plan), vec![vec![3], vec![3]]);
        assert_eq!(plan.idle.len(), 2);
        assert!(
            plan.lines.iter().any(
                |line| line.contains("layout=grid-1x3") && line.contains("hardware=unverified")
            )
        );
        // the query-head layout at three holds half the cache a card and does not fit
        let model = qwen();
        let context = ContextTarget {
            positions: 262_144,
            seats: 4,
        };
        let bytes = card_bytes(&model, &context, 3, AttentionLayout::QueryHeads, &(0..64))
            .unwrap()
            .unwrap();
        assert!(bytes > 32 * GIB);
    }

    /// **The model's units bound a group, not the machine**: on 32 cards a model one card holds is
    /// 32 replicas; measured passes widening it stop at 24 cards (Qwen 3.8's recurrent units), and
    /// the eight devices past that are never forced into the group: each holds the model alone, so
    /// they are eight more replicas of one card (review L4), not idle.
    #[test]
    fn a_group_is_bounded_by_the_models_units() {
        let plan = plan(&inputs(machines(1, 32, 32 * GIB), 8_192, 1)).unwrap();
        assert_eq!(plan.replicas.len(), 32);
        let mut wide = inputs(machines(1, 32, 32 * GIB), 8_192, 1);
        wide.measured_passes = passes(&[(1, 40.0), (8, 20.0), (24, 15.0), (32, 10.0)]);
        let plan = super::plan(&wide).unwrap();
        let mut expected = vec![vec![24]];
        expected.extend(vec![vec![1]; 8]);
        assert_eq!(shape(&plan), expected);
        assert!(plan.idle.is_empty());
        // leftovers too small for the model alone form the smallest group that fits them: with a
        // context one card cannot cache, the eight past 24 become groups of the smallest degree
        // that holds it, and what is left idles
        let mut big = inputs(machines(1, 32, 32 * GIB), 262_144, 4);
        big.measured_passes = passes(&[(3, 40.0), (24, 15.0)]);
        let plan = super::plan(&big).unwrap();
        assert_eq!(shape(&plan), vec![vec![24], vec![3], vec![3]]);
        assert_eq!(plan.idle.len(), 2);
    }

    /// **The engines' widest group bounds a plan as the units do** (ADR-0049 slices S24-5 and
    /// S24-6): with passes measured faster up to eight cards, a model served in groups of two (the
    /// hybrid engine before S24-6) is four pairs and never wider, a declared group of three of it is
    /// refused by name, and a model served in groups of any size (both engines since S24-6) widens
    /// to eight and a declared group of three of it plans.
    ///
    /// **Mutation caught:** `served_degree` ignored by the planner's widening or by a declared
    /// group.
    #[test]
    fn the_engines_widest_group_bounds_a_plan() {
        let mut measured = inputs(machines(1, 8, 32 * GIB), 8_192, 1);
        measured.measured_passes = passes(&[(1, 40.0), (2, 25.0), (4, 15.0), (8, 10.0)]);
        measured.model.served_degree = 2;
        assert_eq!(shape(&plan(&measured).unwrap()), vec![vec![2]; 4]);
        assert_eq!(
            plan_declared(&measured, &Declared::TensorGroup(vec![0, 1, 2])).unwrap_err(),
            TensorParallelError::NotServed {
                ranks: 3,
                served: 2
            }
        );
        assert!(plan_declared(&measured, &Declared::TensorGroup(vec![0, 1])).is_ok());
        measured.model.served_degree = 8;
        assert_eq!(shape(&plan(&measured).unwrap()), vec![vec![8]]);
        let three = plan_declared(&measured, &Declared::TensorGroup(vec![0, 1, 2])).unwrap();
        assert_eq!(three.replicas[0].stages[0].degree(), 3);
        assert!(
            three
                .lines
                .iter()
                .any(|line| line.contains("tp=3") && line.contains("hardware=unverified"))
        );
    }

    /// **Four machines of eight** (the owner's question, ADR-0049 section 6.3): a model one card
    /// holds is never pipelined across machines. Without measurements it is 32 replicas of one
    /// card; with passes measured faster up to eight, four replicas each a tensor group of eight,
    /// one a machine, and no stage crosses a machine.
    #[test]
    fn four_machines_of_eight_are_replicas_not_pipeline_stages() {
        let plan = plan(&inputs(machines(4, 8, 32 * GIB), 8_192, 1)).unwrap();
        assert_eq!(plan.islands.len(), 4);
        assert_eq!(plan.replicas.len(), 32);
        let mut measured = inputs(machines(4, 8, 32 * GIB), 8_192, 1);
        measured.measured_passes = passes(&[(1, 40.0), (2, 25.0), (4, 15.0), (8, 10.0)]);
        let plan = super::plan(&measured).unwrap();
        assert_eq!(shape(&plan), vec![vec![8]; 4]);
        for (index, replica) in plan.replicas.iter().enumerate() {
            let stage = &replica.stages[0];
            assert_eq!(stage.island, index);
            assert_eq!(stage.layers, 0..64);
            assert!(stage.devices.iter().all(|id| *id / 8 == index as u32));
            // grid 4x2 holds 1/8 of the cache; query heads (1 key head a card) would hold 1/4,
            // and both fit, so query heads are chosen (no merge exchange)
            assert_eq!(stage.layout, AttentionLayout::QueryHeads);
        }
    }

    /// **A model no machine holds is pipelined across machines, each stage a tensor group inside
    /// its machine**: 400 GiB of split weights over four machines of eight 32 GiB cards is two
    /// replicas of two stages, the layers halved, each stage the smallest group whose card holds
    /// its half (seven: 200 GiB / 7 and the replicated half), the eighth card of each machine
    /// idle. Widening a stage is a measured pass's decision, as for a single group.
    #[test]
    fn a_model_no_island_holds_is_pipelined_across_islands() {
        let mut big = inputs(machines(4, 8, 32 * GIB), 8_192, 1);
        big.model.split_weight_bytes = 400 * GIB;
        let plan = plan(&big).unwrap();
        assert_eq!(shape(&plan), vec![vec![7, 7], vec![7, 7]]);
        for replica in &plan.replicas {
            assert_eq!(replica.stages[0].layers, 0..32);
            assert_eq!(replica.stages[1].layers, 32..64);
            assert_ne!(replica.stages[0].island, replica.stages[1].island);
        }
        assert_eq!(plan.idle.len(), 4);
        assert!(
            plan.lines
                .iter()
                .all(|line| !line.contains("hardware=verified"))
        );
        // and one no composition holds is refused by name
        big.model.split_weight_bytes = 4_000 * GIB;
        assert!(matches!(
            super::plan(&big),
            Err(TensorParallelError::DoesNotFit { .. })
        ));
    }

    /// **Mixed memory is allowed and a group follows its smallest card**: a 32 GiB and a 16 GiB
    /// card; a model of 21 GiB fits only the larger card alone (the smaller idles), and a measured
    /// faster pair splits it so the 16 GiB card holds its half.
    #[test]
    fn mixed_memory_follows_the_smallest_card() {
        let mut topology = machines(1, 2, 32 * GIB);
        topology.devices[1].memory_bytes = 16 * GIB;
        let mut mixed = inputs(topology, 8_192, 1);
        mixed.model.split_weight_bytes = 17 * GIB;
        let plan = plan(&mixed).unwrap();
        assert_eq!(shape(&plan), vec![vec![1]]);
        assert_eq!(plan.replicas[0].stages[0].devices, vec![0]);
        assert_eq!(plan.idle, vec![1]);
        mixed.measured_passes = passes(&[(1, 40.0), (2, 30.0)]);
        let plan = super::plan(&mixed).unwrap();
        assert_eq!(shape(&plan), vec![vec![2]]);
        assert!(plan.replicas[0].stages[0].card_bytes <= 16 * GIB);
    }

    /// **A pair whose peer mapping is refused is two islands**: never one tensor group (its every
    /// pair runs through the host); a model either card holds is two replicas, one neither holds
    /// is a two-stage pipeline over the host seam.
    #[test]
    fn a_refused_peer_pair_is_two_islands() {
        let mut topology = machines(1, 2, 32 * GIB);
        topology.links = vec![link(0, 1, LinkKind::HostStaged)];
        let plan = plan(&inputs(topology.clone(), 8_192, 1)).unwrap();
        assert_eq!(plan.islands, vec![vec![0], vec![1]]);
        assert_eq!(shape(&plan), vec![vec![1], vec![1]]);
        let mut big = inputs(topology, 8_192, 1);
        big.model.split_weight_bytes = 40 * GIB;
        assert_eq!(shape(&super::plan(&big).unwrap()), vec![vec![1, 1]]);
    }

    /// **The planner refuses a malformed description and mixed GPU targets by name.**
    #[test]
    fn a_malformed_topology_and_mixed_targets_are_refused() {
        let refused = |topology: TopologySpec| {
            matches!(
                plan(&inputs(topology, 8_192, 1)),
                Err(TensorParallelError::Topology { .. })
            )
        };
        let mut mixed = machines(1, 2, 32 * GIB);
        mixed.devices[1].target = "gfx1100".to_string();
        assert!(refused(mixed));
        assert!(refused(TopologySpec::default()));
        let mut repeated = machines(1, 2, 32 * GIB);
        repeated.devices[1].id = 0;
        assert!(refused(repeated));
        let mut unknown = machines(1, 2, 32 * GIB);
        unknown.links.push(link(0, 9, LinkKind::PeerMapped));
        assert!(refused(unknown));
        let mut itself = machines(1, 2, 32 * GIB);
        itself.links = vec![link(1, 1, LinkKind::PeerMapped)];
        assert!(refused(itself));
        let mut twice = machines(1, 2, 32 * GIB);
        twice.links.push(link(1, 0, LinkKind::HostStaged));
        assert!(refused(twice));
        let mut across = machines(2, 1, 32 * GIB);
        across.links = vec![link(0, 1, LinkKind::PeerMapped)];
        assert!(refused(across));
        let mut within = machines(1, 2, 32 * GIB);
        within.links = vec![link(0, 1, LinkKind::Network)];
        assert!(refused(within));
        let mut unmeasured = machines(1, 2, 32 * GIB);
        unmeasured.links[0].figures = Some(LinkFigures {
            latency_us: f64::NAN,
            bytes_per_us: 1.0,
        });
        assert!(refused(unmeasured));
        let mut pass = inputs(machines(1, 2, 32 * GIB), 8_192, 1);
        pass.measured_passes = passes(&[(0, 1.0)]);
        assert!(plan(&pass).is_err());
    }

    /// **Every plan places each device once**: over machines of 1 to 64 cards and context
    /// targets from one card's to more than eight cards', every device is in exactly one stage or
    /// idle, every stage's busiest card fits its smallest device, and no group is wider than the
    /// model's units.
    #[test]
    fn every_plan_places_each_device_once() {
        for cards in 1..=64 {
            for (positions, seats) in [(8_192, 1), (262_144, 4), (1_048_576, 4)] {
                let inputs = inputs(machines(1, cards, 32 * GIB), positions, seats);
                let Ok(plan) = plan(&inputs) else {
                    continue;
                };
                let mut seen: Vec<u32> = plan.idle.clone();
                for replica in &plan.replicas {
                    for stage in &replica.stages {
                        assert!(stage.degree() <= qwen().units.max_degree());
                        assert!(stage.card_bytes <= 32 * GIB);
                        seen.extend(&stage.devices);
                    }
                }
                seen.sort_unstable();
                assert_eq!(seen, (0..cards).collect::<Vec<u32>>(), "{cards} cards");
            }
        }
    }

    /// **Consecutive pipeline stages need a link between their islands** (review M3): two
    /// one-card machines with no link are never one pipeline, and a chain follows the links (a
    /// machine linked only to the last stage joins after it).
    #[test]
    fn a_pipeline_needs_a_link_between_consecutive_stages() {
        let mut big = inputs(machines(2, 1, 32 * GIB), 8_192, 1);
        big.model.split_weight_bytes = 40 * GIB;
        big.topology.links.clear();
        assert!(matches!(
            plan(&big),
            Err(TensorParallelError::DoesNotFit { .. })
        ));
        // three machines linked 0-2 and 2-1 only: the chain is 0, 2, 1
        let mut chain = inputs(machines(3, 1, 32 * GIB), 8_192, 1);
        chain.model.split_weight_bytes = 70 * GIB;
        chain.topology.links = vec![link(0, 2, LinkKind::Network), link(2, 1, LinkKind::Network)];
        let plan = super::plan(&chain).unwrap();
        let order: Vec<u32> = plan.replicas[0]
            .stages
            .iter()
            .map(|stage| stage.devices[0])
            .collect();
        assert_eq!(order, vec![0, 2, 1]);
    }

    /// **A pipeline of more than 64 stages plans** (review L8): it is not a tensor group, so the
    /// tensor bound does not apply to its stage count. Seventy one-card machines in a linked chain
    /// and a model that needs almost all of them.
    #[test]
    fn a_pipeline_of_more_than_64_stages_plans() {
        let mut big = inputs(machines(70, 1, 32 * GIB), 1_024, 1);
        big.topology.links = (0..69)
            .map(|id| link(id, id + 1, LinkKind::Network))
            .collect();
        big.model.layers = 140;
        big.model.split_weight_bytes = 2_100 * GIB;
        let plan = plan(&big).unwrap();
        assert!(plan.replicas[0].stages.len() > 64, "{:?}", shape(&plan));
        assert_eq!(plan.replicas[0].stages.last().unwrap().layers.end, 140);
        big.model.split_weight_bytes = 4_000 * GIB;
        assert!(matches!(
            super::plan(&big),
            Err(TensorParallelError::DoesNotFit { .. })
        ));
    }

    /// **A model without full attention plans** (review L6): no key heads means no cache a
    /// position, and the layout is `none`.
    #[test]
    fn a_model_without_attention_plans() {
        let mut dense = inputs(machines(1, 2, 32 * GIB), 262_144, 4);
        dense.model.units.key_heads = 0;
        dense.model.units.query_heads = 0;
        dense.model.attention_layers = 0;
        let plan = plan(&dense).unwrap();
        assert_eq!(shape(&plan), vec![vec![1], vec![1]]);
        assert_eq!(
            plan.replicas[0].stages[0].layout,
            AttentionLayout::NoAttention
        );
        assert!(plan.lines.iter().any(|line| line.contains("layout=none")));
        // key heads but no attention layer: the same
        let mut no_layers = inputs(machines(1, 2, 32 * GIB), 262_144, 4);
        no_layers.model.attention_layers = 0;
        assert!(super::plan(&no_layers).is_ok());
    }

    /// **`hardware=verified` only for what has really been measured** (review L7): a grid with
    /// sequence slices is unverified even on two cards, and a pair across two machines is too.
    #[test]
    fn verified_is_only_what_the_pair_measured() {
        let mut across = inputs(machines(2, 1, 32 * GIB), 8_192, 1);
        across.model.split_weight_bytes = 40 * GIB;
        let plan = plan(&across).unwrap();
        assert_eq!(shape(&plan), vec![vec![1, 1]]);
        assert!(
            plan.lines
                .iter()
                .any(|line| line.contains("hardware=unverified"))
        );
        // eight key heads over a pair whose cache only the 1/2-slice grid holds
        let mut sliced = inputs(machines(1, 2, 32 * GIB), 262_144, 2);
        sliced.model.units.query_heads = 3;
        sliced.model.units.key_heads = 1;
        sliced.model.head_dim = 1024;
        let plan = super::plan(&sliced).unwrap();
        let stage = &plan.replicas[0].stages[0];
        assert_eq!(
            stage.layout,
            AttentionLayout::Grid {
                key_groups: 1,
                slices: 2
            }
        );
        assert!(
            plan.lines
                .iter()
                .any(|line| line.contains("hardware=unverified"))
        );
    }

    /// **The survivors of the first review's mutation run** (review L11): an island candidate
    /// must have a peer link to every member, not the first only; a link's bandwidth must be a
    /// finite positive measurement; and an equal measured pass does not widen a group.
    #[test]
    fn the_first_reviews_surviving_mutants_are_killed() {
        let mut triangle = machines(1, 3, 32 * GIB);
        triangle.links = vec![
            link(0, 1, LinkKind::PeerMapped),
            link(0, 2, LinkKind::PeerMapped),
            link(1, 2, LinkKind::HostStaged),
        ];
        let plan = plan(&inputs(triangle, 8_192, 1)).unwrap();
        assert_eq!(plan.islands, vec![vec![0, 1], vec![2]]);
        for bytes_per_us in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
            let mut topology = machines(1, 2, 32 * GIB);
            topology.links[0].figures = Some(LinkFigures {
                latency_us: 1.0,
                bytes_per_us,
            });
            assert!(matches!(
                super::plan(&inputs(topology, 8_192, 1)),
                Err(TensorParallelError::Topology { .. })
            ));
        }
        let mut equal = inputs(machines(1, 2, 32 * GIB), 65_536, 1);
        equal.measured_passes = passes(&[(1, 40_000.0), (2, 40_000.0)]);
        assert_eq!(shape(&super::plan(&equal).unwrap()), vec![vec![1], vec![1]]);
    }

    /// Qwen 3.8 under the serving road's ledger, at the backend's block figure (16 positions,
    /// 64 KiB a cached layer: the F16 cache's 4 key heads of 256) and the pair's exchange bytes: a
    /// card of a pair holding the whole model and half of the 4 GiB of contraction splits it
    /// repacks (a dense model's residency).
    fn replicated() -> ModelSpec {
        ledger(19 * GIB + 2 * GIB, false)
    }

    /// The same at a ledger whose busiest card of a pair holds `pair` bytes of weights.
    fn ledger(pair: u64, sharded: bool) -> ModelSpec {
        ModelSpec {
            residency: Residency::Ledger {
                group_weight_bytes: vec![pair],
                sharded,
                cache_bytes_per_block: 16 * 4 * 256 * 2 * 2,
                block_positions: 16,
                group_layouts: Vec::new(),
            },
            group_bytes: GroupBytes {
                pair: 256 << 20,
                per_sender_past_pair: 128 << 20,
            },
            ..qwen()
        }
    }

    /// **A group holding part of the layers keeps the tail its stage reads, whole** (ABI 23
    /// slice S24-12a; the S24-4 review's L3): a pipeline of groups' first stage holds its layers'
    /// share of the busiest card's layer bytes and the embedding, its last stage its share and the
    /// head, every stage the shared tail — not the tail prorated by the layer fraction with the
    /// layers. A group over every layer is charged the ledger's figure exactly, as before.
    ///
    /// **Mutation caught:** the tail prorated with the layers again, or the head charged on the
    /// first stage.
    #[test]
    fn a_group_of_part_of_the_layers_keeps_its_stages_tail_whole() {
        const LAYER: u64 = 300 << 20;
        let tail = StageTail {
            shared: 10 << 20,
            head: 1_200 << 20,
            embedding: 1_300 << 20,
            embedding_on_last: false,
            last_cache_rows: 0,
        };
        let layers: Vec<StageLayer> = (0..64)
            .map(|layer| StageLayer {
                weight_bytes: LAYER,
                cached: (layer + 1) % 4 == 0,
            })
            .collect();
        // the busiest card of a pair: half of every layer and the whole tail
        let pair = 64 * LAYER / 2 + tail.bytes(true, true);
        let mut model = ledger(pair, true);
        model.profile = Some(LayerProfile { layers, tail });
        let empty = ContextTarget {
            positions: 0,
            seats: 0,
        };
        let fixed = model.working_bytes + model.group_bytes.of(2);
        let card = |range: Range<usize>| {
            card_bytes(&model, &empty, 2, AttentionLayout::KeyHeads, &range)
                .unwrap()
                .unwrap()
        };
        assert_eq!(card(0..64), pair + fixed);
        assert_eq!(
            card(0..32),
            32 * LAYER / 2 + tail.shared + tail.embedding + fixed
        );
        assert_eq!(
            card(32..64),
            32 * LAYER / 2 + tail.shared + tail.head + fixed
        );
        assert_eq!(card(16..48), 32 * LAYER / 2 + tail.shared + fixed);
    }

    /// **The pair the serving road runs is the planner's pair** (slice S24-11): declared on one
    /// machine of two, it is the stage the planner itself chooses when a measured pass says the
    /// pair is faster — the same devices in rank order, query heads, every layer, verified on
    /// hardware — under the serving road's whole-model residency and under sharded residency.
    #[test]
    fn the_declared_pair_is_the_planners_pair() {
        for model in [qwen(), replicated()] {
            let mut measured = inputs(machines(1, 2, 32 * GIB), 8_192, 1);
            measured.model = model;
            let declared = plan_declared(&measured, &Declared::TensorGroup(vec![0, 1])).unwrap();
            measured.measured_passes = passes(&[(1, 40_000.0), (2, 25_000.0)]);
            let planned = plan(&measured).unwrap();
            assert_eq!(declared.replicas, planned.replicas);
            assert_eq!(declared.islands, planned.islands);
            assert!(declared.idle.is_empty());
            let stage = &declared.replicas[0].stages[0];
            assert_eq!(stage.devices, vec![0, 1]);
            assert_eq!(stage.layout, AttentionLayout::QueryHeads);
            assert_eq!(stage.layers, 0..64);
            assert!(
                declared
                    .lines
                    .iter()
                    .any(|line| line.contains("rule=declared"))
            );
            assert!(
                declared
                    .lines
                    .iter()
                    .any(|line| line.contains("tp=2 layout=query-heads")
                        && line.contains("fit=yes")
                        && line.contains(if measured.model.residency == Residency::Sharded {
                            "hardware=unverified"
                        } else {
                            "hardware=verified"
                        }))
            );
        }
    }

    /// **A whole-model ledger never chooses a group for fit**: a card of a pair holds the whole
    /// model, its whole cache and its half of the repacked splits and the exchange, more than a card
    /// alone; so a model one card holds is replicas until a measured pass widens it, and one no
    /// card holds is a pipeline, never a group. One card's bytes are the whole model, the working
    /// set and the cache at the backend's block figure; a pair's are the ledger's pair figure and
    /// the pair's exchange.
    #[test]
    fn the_serving_residency_counts_the_whole_model_on_every_card() {
        let model = replicated();
        let context = ContextTarget {
            positions: 8_192,
            seats: 1,
        };
        let one = card_bytes(&model, &context, 1, AttentionLayout::QueryHeads, &(0..64))
            .unwrap()
            .unwrap();
        let cache = 8_192 / 16 * (16 * 4 * 256 * 2 * 2) * 16;
        assert_eq!(one, 19 * GIB + GIB + (151 << 20) + cache);
        let two = card_bytes(&model, &context, 2, AttentionLayout::QueryHeads, &(0..64))
            .unwrap()
            .unwrap();
        assert_eq!(two, one + 2 * GIB + (256 << 20));
        // wider than the query heads has no share
        assert_eq!(
            card_bytes(&model, &context, 25, AttentionLayout::QueryHeads, &(0..64)).unwrap(),
            None
        );
        let mut whole = inputs(machines(1, 2, 32 * GIB), 8_192, 1);
        whole.model = model.clone();
        assert_eq!(shape(&plan(&whole).unwrap()), vec![vec![1], vec![1]]);
        // a ledger of ranks that hold the whole model: 43 GiB and half of 4 GiB of repacked steps
        whole.model = ModelSpec {
            split_weight_bytes: 40 * GIB,
            ..ledger(43 * GIB + 2 * GIB, false)
        };
        let big = plan(&whole).unwrap();
        assert_eq!(shape(&big), vec![vec![1, 1]]);
        assert!(big.lines[0].contains("residency=whole-model-a-card"));
        // a degree the ledger holds no figure for has no share
        assert_eq!(
            card_bytes(&model, &context, 3, AttentionLayout::QueryHeads, &(0..64)).unwrap(),
            None
        );
    }

    /// **A sharded ledger chooses a group for fit** (ADR-0049 slice S24-4): a model one 16 GiB
    /// card does not hold, whose busiest card of a pair holds 11 GiB of its shards, is one pair —
    /// not two stages — and the pair's bytes are the ledger's figure, the working set, the
    /// recurrent state, the exchange and the cache.
    ///
    /// **Mutation caught:** the pair charged the whole model (it would pipeline), or the exchange
    /// left out.
    #[test]
    fn a_sharded_ledger_fits_a_pair_where_one_card_does_not() {
        let model = ledger(11 * GIB, true);
        let context = ContextTarget {
            positions: 8_192,
            seats: 1,
        };
        let cache = 8_192 / 16 * (16 * 4 * 256 * 2 * 2) * 16;
        assert_eq!(
            card_bytes(&model, &context, 2, AttentionLayout::QueryHeads, &(0..64))
                .unwrap()
                .unwrap(),
            11 * GIB + GIB + (151 << 20) + (256 << 20) + cache
        );
        let mut small = inputs(machines(1, 2, 16 * GIB), 8_192, 1);
        small.model = model;
        small.topology.links = vec![link(0, 1, LinkKind::PeerMapped)];
        let planned = plan(&small).unwrap();
        assert_eq!(shape(&planned), vec![vec![2]]);
        assert!(planned.lines[0].contains("residency=sharded"));
    }

    /// **A declared pipeline is planned stage by stage at the declared ends**, one device a stage;
    /// a declared group that is not one island says so; what the declaration does not name idles.
    #[test]
    fn a_declared_pipeline_and_a_group_across_islands_plan() {
        let mut topology = machines(1, 3, 32 * GIB);
        topology.links = vec![
            link(0, 1, LinkKind::HostStaged),
            link(0, 2, LinkKind::PeerMapped),
            link(1, 2, LinkKind::PeerMapped),
        ];
        let described = inputs(topology, 8_192, 1);
        let pipeline = plan_declared(
            &described,
            &Declared::Pipeline {
                devices: vec![1, 0],
                ends: vec![30, 64],
            },
        )
        .unwrap();
        assert_eq!(shape(&pipeline), vec![vec![1, 1]]);
        let stages = &pipeline.replicas[0].stages;
        assert_eq!(
            (stages[0].devices.clone(), stages[0].layers.clone()),
            (vec![1], 0..30)
        );
        assert_eq!(
            (stages[1].devices.clone(), stages[1].layers.clone()),
            (vec![0], 30..64)
        );
        assert_eq!(pipeline.idle, vec![2]);
        let group = plan_declared(&described, &Declared::TensorGroup(vec![0, 1])).unwrap();
        assert!(
            group
                .lines
                .iter()
                .any(|line| line.contains("spans islands=0,1"))
        );
        // rank order is the declaration's, not the ids'
        let reversed = plan_declared(&described, &Declared::TensorGroup(vec![1, 0])).unwrap();
        assert_eq!(reversed.replicas[0].stages[0].devices, vec![1, 0]);
    }

    /// **A declaration the topology does not hold is refused by name**: no device, an unknown or
    /// repeated one, ends that are not one non-empty increasing range a device ending at the last
    /// layer, a group with no query head a card.
    #[test]
    fn a_malformed_declaration_is_refused() {
        let described = inputs(machines(1, 2, 32 * GIB), 8_192, 1);
        let refused = |declared: Declared| {
            matches!(
                plan_declared(&described, &declared),
                Err(TensorParallelError::Topology { .. })
            )
        };
        assert!(refused(Declared::TensorGroup(Vec::new())));
        assert!(refused(Declared::TensorGroup(vec![0, 7])));
        assert!(refused(Declared::TensorGroup(vec![0, 0])));
        for ends in [
            vec![64],
            vec![0, 64],
            vec![30, 63],
            vec![40, 30],
            vec![30, 30],
        ] {
            assert!(refused(Declared::Pipeline {
                devices: vec![0, 1],
                ends,
            }));
        }
        let mut narrow = described.clone();
        narrow.model = replicated();
        narrow.model.units.query_heads = 1;
        assert!(matches!(
            plan_declared(&narrow, &Declared::TensorGroup(vec![0, 1])),
            Err(TensorParallelError::Topology { .. })
        ));
    }

    /// **An unprobed link is no island edge, and an unmeasured link plans and is said**: two cards
    /// of one machine whose peer mapping nobody probed are two islands, and the links line names
    /// the conservative default. A declared fit that fails is reported, not refused.
    #[test]
    fn an_unprobed_or_unmeasured_link_is_planned_conservatively() {
        let mut topology = machines(1, 2, 32 * GIB);
        topology.links = vec![LinkSpec {
            a: 0,
            b: 1,
            kind: LinkKind::Unprobed,
            figures: None,
        }];
        let mut described = inputs(topology, 8_192, 1);
        described.measured_passes = passes(&[(1, 40_000.0), (2, 25_000.0)]);
        let planned = plan(&described).unwrap();
        assert_eq!(planned.islands, vec![vec![0], vec![1]]);
        assert_eq!(shape(&planned), vec![vec![1], vec![1]]);
        assert!(planned.lines.iter().any(|line| line.contains("unprobed=1")
            && line.contains("figures_absent=1")
            && line.contains("default=conservative")));
        described.context.positions = 1 << 30;
        let declared = plan_declared(&described, &Declared::TensorGroup(vec![0, 1])).unwrap();
        assert!(!declared.replicas[0].stages[0].fits);
        assert!(declared.lines.iter().any(|line| line.contains("fit=no")));
        // an unprobed link across machines is malformed: across machines is the network
        let mut across = machines(2, 1, 32 * GIB);
        across.links = vec![LinkSpec {
            a: 0,
            b: 1,
            kind: LinkKind::Unprobed,
            figures: None,
        }];
        assert!(plan(&inputs(across, 8_192, 1)).is_err());
    }
}
