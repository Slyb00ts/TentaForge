// =============================================================================
// File: partition.rs
// Description: The partition core of universal N-card tensor parallelism (ADR-0049 decisions 2-5):
//              how a model's products, heads, positions and vocabulary divide between any number
//              of cards of one tensor group, the one order in which the partial sums of a
//              contraction split are combined, the exchange's algorithms and its E4M3 codes, and a
//              labelled latency prediction. Pure arithmetic; it decides bits, so every backend's
//              own split functions are held to it.
// Example: let shares = floor_partition(68, 3)?; // [0..22, 22..45, 45..68]
// =============================================================================

//! **Why the rules live here and not in a backend.** They decide bits: which card computes which
//! rows, heads, positions and contraction steps, and in which order the cards' partial sums are
//! added. They are pure arithmetic, so they are fixed and tested on the CPU for every card count
//! from one to [`MAX_TENSOR_RANKS`] before any kernel or queue is written for more than two cards.
//! A backend (`tenta-backend-amd`) implements them in its own types; these functions are the
//! reference its tests are held to, and since slices S24-1, S24-4 and S24-5 the AMD backend reads
//! the partitions, the residency rule and the rank tree's adds ([`rank_tree_adds`]) from here. The
//! pair's partitions, exchange and bits are unchanged by them.
//!
//! The rules (ADR-0049, accepted 2026-10-19):
//!
//! 1. **Floor partition.** A dimension of `units` indivisible units (a 256-row unit of a
//!    feed-forward, two value heads of a recurrence, a 128-row tile of the head, a query head) is
//!    divided so that rank `r` holds `[floor(r·units/N), floor((r+1)·units/N))`. Shares differ by
//!    at most one unit, and for two cards and an even count this is today's halves.
//! 2. **Rank-tree sum.** The `N` partial sums of a contraction split are combined by one balanced
//!    binary tree over the rank indices, the same on every card, whatever exchange carried them:
//!    `(p0 + p1)` for two cards (today's sum, since two operands commute), `((p0 + p1) + p2)` for
//!    three, `((p0 + p1) + (p2 + p3))` for four. The collectives crate's
//!    `LevelFold::RankTree` is the same order, which is how the group runtime executes it.
//! 3. **Canonical depth.** A depth `d` ([`CANONICAL_DEPTH`], three) cuts every contraction a group
//!    splits into `2^d` canonical leaves at `floor(i·steps/2^d)`; a card holding several leaves
//!    combines them by the same tree ([`canonical_pieces`]). With depth `d`, card counts
//!    `1, 2, 4, .., 2^d` answer the same bits; every other count answers the same bits across runs
//!    of its own topology only. The AMD MXFP4 products cut their sums by this rule since slice
//!    S24-3 (`product::cut_word`), and [`rank_partial`] is its CPU reference.
//! 4. **Attention grid.** `g = gcd(N, key_heads)` key-head groups of `s = N / g` cards, ranks
//!    `[k·s, (k+1)·s)` forming group `k`; inside a group card `c` holds every `s`-th 16-position
//!    block (block `b` belongs to slice `b mod s`). No key head and no position is held twice.

use crate::error::{TensorParallelError, TensorParallelResult};
use std::ops::Range;

/// **The widest tensor group this core partitions.** Not a bound on devices: ADR-0049 requires at
/// least 32 devices and several machines, which the planner composes from tensor groups, pipeline
/// stages and data-parallel replicas (the collectives crate admits up to `MEMBER_CEILING` members).
/// What bounds one tensor group in practice is the model's units (Qwen 3.8: 24 query heads and 24
/// two-head recurrent units), far below this.
pub const MAX_TENSOR_RANKS: usize = 64;

/// Columns of one contraction step of every tiled product (`kernels::split::BLOCK_COLUMNS`).
pub const STEP_COLUMNS: usize = 256;

/// Positions of one paged cache block: the unit the attention grid slices the sequence by.
pub const GRID_BLOCK_POSITIONS: usize = 16;

/// Dependency signals one AQL barrier-AND packet waits on (the AMD backend's `aql` module).
pub const BARRIER_AND_DEPENDENCIES: usize = 5;

fn admit_ranks(ranks: usize) -> TensorParallelResult<()> {
    if (1..=MAX_TENSOR_RANKS).contains(&ranks) {
        Ok(())
    } else {
        Err(TensorParallelError::GroupSize {
            ranks,
            limit: MAX_TENSOR_RANKS,
        })
    }
}

/// `floor(rank · units / ranks)`, in checked arithmetic.
fn floor_bound(rank: usize, units: usize, ranks: usize) -> TensorParallelResult<usize> {
    rank.checked_mul(units)
        .map(|product| product / ranks)
        .ok_or(TensorParallelError::Overflow {
            what: "a partition bound",
        })
}

/// **Rule 1: the share of `units` each of `ranks` cards holds**, contiguous and in rank order,
/// rank `r` holding `[floor(r·units/ranks), floor((r+1)·units/ranks))`.
///
/// # Errors
///
/// Refused for a group outside `1..=MAX_TENSOR_RANKS` or fewer units than cards (a card with
/// nothing to compute would still have to meet every exchange).
pub fn floor_partition(units: usize, ranks: usize) -> TensorParallelResult<Vec<Range<usize>>> {
    admit_ranks(ranks)?;
    if units < ranks {
        return Err(TensorParallelError::TooFewUnits { units, ranks });
    }
    (0..ranks)
        .map(|rank| Ok(floor_bound(rank, units, ranks)?..floor_bound(rank + 1, units, ranks)?))
        .collect()
}

/// **Whether a pair runs a split today**: its two shares are equal (ADR-0049, interim). A pair of
/// cards runs exactly the halves it always cut — an odd count of units is not split, as the pair's
/// `contraction_half`, `row_half` and `HeadSplit::of` refused it — because MXFP4's one-card cut
/// (`product::cut_sum`) equalled the pair only at the middle of an even step count. Since the
/// canonical depth (S24-3) a pair's halves of any count are whole subtrees of one card's leaves, so
/// this no longer guards the bits; it is kept so the pair's partitions and speed do not move, and
/// lifting it is a change of its own. Any other group size answers `true`.
#[must_use]
pub fn pair_runs_today(shares: &[Range<usize>]) -> bool {
    match shares {
        [first, second] => first.len() == second.len(),
        _ => true,
    }
}

/// **The slices an exchange of `length` elements is cut into, one a rank**, by the same floor
/// rule but admitting empty slices: rank `r` owns `[floor(r·length/N), floor((r+1)·length/N))`,
/// which is empty exactly when the two bounds are equal. In an exchange narrower than its group the
/// empty slices are spread over the ranks, not gathered at either end (two elements over four
/// ranks leave ranks 0 and 2 empty); an empty slice is a legal exchange, not a missing unit.
///
/// # Errors
///
/// Refused for a group outside `1..=MAX_TENSOR_RANKS`.
pub fn exchange_slices(length: usize, ranks: usize) -> TensorParallelResult<Vec<Range<usize>>> {
    admit_ranks(ranks)?;
    (0..ranks)
        .map(|rank| Ok(floor_bound(rank, length, ranks)?..floor_bound(rank + 1, length, ranks)?))
        .collect()
}

/// The greatest common divisor, for the unit of a split.
pub(crate) const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let rest = a % b;
        a = b;
        b = rest;
    }
    a
}

/// The least common multiple of two positive sizes, refusing one that overflows.
fn lcm(a: usize, b: usize) -> TensorParallelResult<usize> {
    (a / gcd(a, b))
        .checked_mul(b)
        .ok_or(TensorParallelError::Overflow {
            what: "the unit of a split",
        })
}

/// **The rows each card computes of a feed-forward's gate and up products, which are also the
/// contraction columns of its down product**: units of `lcm(row_tile, STEP_COLUMNS)` rows, so a
/// card's gate and up rows are whole tiles of their product and its down columns whole steps.
///
/// # Errors
///
/// Refused when the width is not whole units or does not give every card one.
pub fn feed_forward_shares(
    width: usize,
    row_tile: usize,
    ranks: usize,
) -> TensorParallelResult<Vec<Range<usize>>> {
    if row_tile == 0 {
        return Err(TensorParallelError::Empty {
            what: "a product tile",
        });
    }
    let unit = lcm(row_tile, STEP_COLUMNS)?;
    if width == 0 || !width.is_multiple_of(unit) {
        return Err(TensorParallelError::NotWholeUnits {
            what: "a feed-forward",
            size: width,
            unit,
        });
    }
    Ok(floor_partition(width / unit, ranks)?
        .into_iter()
        .map(|share| share.start * unit..share.end * unit)
        .collect())
}

/// **The rows each card computes of a row-split product whose tiles are whole** (the vocabulary
/// head and the drafter's head, ADR-0049 decision 2): rule 1 over `ceil(rows / tile)` tiles, the
/// last tile clipped to `rows`. A row of logits depends on its own weights alone, so the split is
/// bit-identical to one card.
///
/// # Errors
///
/// Refused for no rows, no tile, or fewer tiles than cards.
pub fn row_tile_shares(
    rows: usize,
    tile: usize,
    ranks: usize,
) -> TensorParallelResult<Vec<Range<usize>>> {
    if rows == 0 || tile == 0 {
        return Err(TensorParallelError::Empty {
            what: "a row-split product",
        });
    }
    Ok(floor_partition(rows.div_ceil(tile), ranks)?
        .into_iter()
        .map(|share| {
            share.start.saturating_mul(tile).min(rows)..share.end.saturating_mul(tile).min(rows)
        })
        .collect())
}

/// **The bytes of one card's contraction shard**: a product of `bytes` over `steps` whole
/// contraction steps (each step the same bytes), of which the card holds the steps `share`. The
/// `1/N` shard a host reserves for a rank, replacing the pair's `length / 2`.
///
/// # Errors
///
/// Refused for no steps, bytes that are not whole steps, or a share past the steps.
pub fn contraction_shard_bytes(
    bytes: u64,
    steps: usize,
    share: &Range<usize>,
) -> TensorParallelResult<u64> {
    let whole = u64::try_from(steps).map_err(|_| TensorParallelError::Overflow {
        what: "a step count",
    })?;
    if whole == 0 {
        return Err(TensorParallelError::Empty {
            what: "a contraction",
        });
    }
    if !bytes.is_multiple_of(whole) {
        return Err(TensorParallelError::NotWholeUnits {
            what: "a contraction's bytes",
            size: usize::try_from(bytes).unwrap_or(usize::MAX),
            unit: steps,
        });
    }
    if share.start > share.end || share.end > steps {
        return Err(TensorParallelError::RankOutsideGroup {
            rank: share.end,
            ranks: steps,
        });
    }
    let held = u64::try_from(share.len())
        .map_err(|_| TensorParallelError::Overflow { what: "a share" })?;
    (bytes / whole)
        .checked_mul(held)
        .ok_or(TensorParallelError::Overflow {
            what: "a shard's bytes",
        })
}

/// **The indivisible units of one model's split dimensions**: what bounds the width of a tensor
/// group of it (ADR-0049 decision 2: *a tensor group is bounded by the model's units, not by the
/// machine*).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorUnits {
    /// Feed-forward units (`lcm(row tile, 256)` rows): 68 for Qwen 3.8.
    pub feed_forward: usize,
    /// Recurrent units (value heads whose output columns are whole steps), zero for a model with
    /// no recurrent layer: 24 for Qwen 3.8.
    pub recurrent: usize,
    /// Query heads of the full attention: 24 for Qwen 3.8. The query-head layout needs one a
    /// card; the grid does not.
    pub query_heads: usize,
    /// Key heads of the full attention: 4 for Qwen 3.8.
    pub key_heads: usize,
}

impl TensorUnits {
    /// **The widest tensor group of this model**: one feed-forward unit and one recurrent unit a
    /// card (attention divides at any width under the grid). Never past [`MAX_TENSOR_RANKS`].
    #[must_use]
    pub fn max_degree(&self) -> usize {
        let recurrent = if self.recurrent == 0 {
            usize::MAX
        } else {
            self.recurrent
        };
        self.feed_forward.min(recurrent).min(MAX_TENSOR_RANKS)
    }
}

/// **One card's attention**: the query heads it attends and the key heads it projects, caches and
/// reads for them. A key head shared by two cards is held by both (its cache is replicated).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionShare {
    pub query: Range<usize>,
    pub key: Range<usize>,
}

/// **The attention of `query_heads` over `key_heads` divided by query heads** (rule 1 over the
/// query heads), each card holding the key heads its query heads read. When the cards divide the
/// key heads this is the key-head split of TF-P02-095 S13 (no replication); otherwise a key head
/// whose query heads lie on two cards is held by both. Every query head's arithmetic is the one
/// card's, so no bit changes.
///
/// # Errors
///
/// Refused when the query heads are not whole groups of the key heads, or are fewer than the cards.
pub fn attention_shares(
    query_heads: usize,
    key_heads: usize,
    ranks: usize,
) -> TensorParallelResult<Vec<AttentionShare>> {
    if key_heads == 0 || !query_heads.is_multiple_of(key_heads) {
        return Err(TensorParallelError::NotWholeUnits {
            what: "query heads",
            size: query_heads,
            unit: key_heads,
        });
    }
    let group = query_heads / key_heads;
    Ok(floor_partition(query_heads, ranks)?
        .into_iter()
        .map(|query| {
            let key = query.start / group..(query.end - 1) / group + 1;
            AttentionShare { query, key }
        })
        .collect())
}

/// **The attention of `query_heads` over `key_heads` divided by key heads** (ADR-0049 rule 1 over
/// units of one key head and the query heads that read it, slice S24-7): rank `r` holds key heads
/// `[floor(r·key_heads/N), floor((r+1)·key_heads/N))` and their query heads, so no key head is held
/// twice and every query head's arithmetic is one card's. Shares differ by at most one key head:
/// four key heads over three cards are `1, 1, 2`. For a count of cards that divides the key heads
/// this is [`attention_shares`] (the pair's TF-P02-095 S13 split); the busiest card never holds
/// more key heads than under [`attention_shares`], which duplicates the key heads a share of query
/// heads cut through.
///
/// # Errors
///
/// Refused when the query heads are not whole groups of the key heads, and
/// [`TensorParallelError::AttentionNeedsGrid`] for more cards than key heads: a card with no key
/// head of its own is the key-head × sequence-slice grid's ([`grid_shares`], slice S24-8).
pub fn key_head_shares(
    query_heads: usize,
    key_heads: usize,
    ranks: usize,
) -> TensorParallelResult<Vec<AttentionShare>> {
    admit_ranks(ranks)?;
    if key_heads == 0 || !query_heads.is_multiple_of(key_heads) {
        return Err(TensorParallelError::NotWholeUnits {
            what: "query heads",
            size: query_heads,
            unit: key_heads,
        });
    }
    if ranks > key_heads {
        return Err(TensorParallelError::AttentionNeedsGrid { key_heads, ranks });
    }
    let group = query_heads / key_heads;
    Ok(floor_partition(key_heads, ranks)?
        .into_iter()
        .map(|key| AttentionShare {
            query: key.start * group..key.end * group,
            key,
        })
        .collect())
}

/// **How many cards hold each key head** under [`attention_shares`]: one everywhere when the cards
/// divide the key heads.
#[must_use]
pub fn key_head_holders(shares: &[AttentionShare], key_heads: usize) -> Vec<usize> {
    (0..key_heads)
        .map(|head| {
            shares
                .iter()
                .filter(|share| share.key.contains(&head))
                .count()
        })
        .collect()
}

/// **One run of a card's value heads the delta rule walks in one dispatch** (the backend's
/// `schedule::tensor::HeadRun`): a run that starts part-way through the key heads is told of the
/// key heads left and has its key and query pointers moved past `key_shift` of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueHeadRun {
    pub first: usize,
    pub heads: usize,
    pub key_shift: usize,
    pub key_heads: usize,
}

/// **One card's value heads of a recurrence**, in runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecurrenceShare {
    pub heads: Range<usize>,
    pub runs: Vec<ValueHeadRun>,
}

/// **The value heads of a recurrence divided between the cards** (rule 1 over units of value heads
/// whose output columns are whole contraction steps of the output projection), with the runs the
/// delta rule walks. The key head of value head `v` is `v mod key_heads`, as the program computes
/// it; the runs are `HeadSplit::of`'s loop over a share of any length.
///
/// # Errors
///
/// Refused for a recurrence of no heads, a state whose heads never make a whole step, or value
/// heads that are not whole units or do not give every card one.
pub fn recurrence_shares(
    value_heads: usize,
    key_heads: usize,
    state: usize,
    ranks: usize,
) -> TensorParallelResult<Vec<RecurrenceShare>> {
    if value_heads == 0 || key_heads == 0 || state == 0 {
        return Err(TensorParallelError::Empty {
            what: "a recurrence",
        });
    }
    let unit = lcm(state, STEP_COLUMNS)? / state;
    if !value_heads.is_multiple_of(unit) {
        return Err(TensorParallelError::NotWholeUnits {
            what: "value heads",
            size: value_heads,
            unit,
        });
    }
    Ok(floor_partition(value_heads / unit, ranks)?
        .into_iter()
        .map(|share| {
            let heads = share.start * unit..share.end * unit;
            RecurrenceShare {
                runs: head_runs(heads.clone(), key_heads),
                heads,
            }
        })
        .collect())
}

/// The delta rule's runs over `heads`, as `schedule::tensor::HeadSplit::of` cuts them.
fn head_runs(heads: Range<usize>, key_heads: usize) -> Vec<ValueHeadRun> {
    let mut runs = Vec::new();
    let mut head = heads.start;
    while head < heads.end {
        let shift = head % key_heads;
        let take = if shift == 0 {
            heads.end - head
        } else {
            (key_heads - shift).min(heads.end - head)
        };
        runs.push(ValueHeadRun {
            first: head,
            heads: take,
            key_shift: shift,
            key_heads: key_heads - shift,
        });
        head += take;
    }
    runs
}

/// **Rule 2: the balanced binary tree over the rank indices**, split at the upper middle, so two
/// operands are `(a + b)`, three `((a + b) + c)` and four `((a + b) + (c + d))`.
#[must_use]
pub fn rank_tree_sum(values: &[f32]) -> f32 {
    match values {
        [] => 0.0,
        [only] => *only,
        _ => {
            let (low, high) = values.split_at(values.len().div_ceil(2));
            rank_tree_sum(low) + rank_tree_sum(high)
        }
    }
}

/// **One operand of a rank-tree add**: rank `r`'s partial, or the result of an earlier add.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeOperand {
    /// The partial of this rank (its leaf).
    Leaf(usize),
    /// The result of the add at this index of the plan.
    Node(usize),
}

/// **One two-operand add of the rank tree**: `left + right`, in that order. Its result is
/// [`TreeOperand::Node`] of its own index in the plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeAdd {
    pub left: TreeOperand,
    pub right: TreeOperand,
}

/// **Rule 2 as a sequence of two-operand adds** a device runs one after another: the balanced tree
/// of [`rank_tree_sum`] over `ranks` leaves, split at the upper middle, each subtree's adds before
/// the add that combines it, so every operand of an add is a leaf or an earlier add. The last add
/// is the root; a group of one has no add. Every card of a group runs the same plan over the same
/// partials, its own at its rank's leaf, so every card holds the same bits.
///
/// Two cards: `[L0 + L1]`. Three: `[L0 + L1, N0 + L2]`. Four: `[L0 + L1, L2 + L3, N0 + N1]`.
///
/// # Errors
///
/// Refused for a group outside `1..=MAX_TENSOR_RANKS`.
pub fn rank_tree_adds(ranks: usize) -> TensorParallelResult<Vec<TreeAdd>> {
    fn walk(leaves: std::ops::Range<usize>, adds: &mut Vec<TreeAdd>) -> TreeOperand {
        if leaves.len() == 1 {
            return TreeOperand::Leaf(leaves.start);
        }
        let middle = leaves.start + leaves.len().div_ceil(2);
        let left = walk(leaves.start..middle, adds);
        let right = walk(middle..leaves.end, adds);
        adds.push(TreeAdd { left, right });
        TreeOperand::Node(adds.len() - 1)
    }
    admit_ranks(ranks)?;
    let mut adds = Vec::with_capacity(ranks - 1);
    walk(0..ranks, &mut adds);
    Ok(adds)
}

/// The rank-tree sum of one element across every partial.
fn element_tree_sum(partials: &[Vec<f32>], element: usize) -> f32 {
    let values: Vec<f32> = partials
        .iter()
        .map(|partial| partial.get(element).copied().unwrap_or(0.0))
        .collect();
    rank_tree_sum(&values)
}

/// **The deepest canonical depth this core computes**: `2^8` leaves. ADR-0049 rules `d = 3`; the
/// bound refuses a depth whose leaves could not be allocated before anything is allocated.
pub const MAX_CANONICAL_DEPTH: u32 = 8;

/// **The canonical depth the products cut their contraction sums at** (ADR-0049 owner ruling O1,
/// slice S24-3): `2^3` leaves, so one card and every group of 2, 4 and 8 cards answer the same bits
/// for every contraction split. A documented knob of the ADR; the AMD backend cuts at this depth
/// unless a diagnostic run names another.
pub const CANONICAL_DEPTH: u32 = 3;

/// **The steps at which a contraction of `steps` is cut into `leaves` canonical leaves** (rule 3):
/// `floor(i·steps/leaves)` for `i` in `0..=leaves`.
///
/// # Errors
///
/// Refused for no leaves, more than `2^MAX_CANONICAL_DEPTH`, or a bound that overflows.
pub fn leaf_bounds(steps: usize, leaves: usize) -> TensorParallelResult<Vec<usize>> {
    if leaves == 0 {
        return Err(TensorParallelError::Empty {
            what: "a canonical cut",
        });
    }
    if leaves > 1 << MAX_CANONICAL_DEPTH {
        return Err(TensorParallelError::GroupSize {
            ranks: leaves,
            limit: 1 << MAX_CANONICAL_DEPTH,
        });
    }
    (0..=leaves)
        .map(|leaf| floor_bound(leaf, steps, leaves))
        .collect()
}

/// Whether a group of `ranks` answers the canonical depth's bits: a power of two no larger than
/// the depth's leaves. False for a depth past [`MAX_CANONICAL_DEPTH`], which no product cuts.
#[must_use]
pub const fn depth_aligned(ranks: usize, depth: u32) -> bool {
    depth <= MAX_CANONICAL_DEPTH && ranks.is_power_of_two() && ranks <= 1 << depth
}

/// **The depth a contraction of `steps` is cut at**: `depth`, or the deepest whose leaves are all
/// at least one step, so no piece is empty (a contraction of five steps is cut at depth two). Zero
/// for a contraction of no step.
#[must_use]
pub const fn effective_depth(steps: usize, depth: u32) -> u32 {
    if steps == 0 {
        return 0;
    }
    let deepest = steps.ilog2();
    if depth < deepest { depth } else { deepest }
}

/// **The pieces a card sums its share of a contraction in** (rule 3, ADR-0049 slice S24-3): the
/// steps of each piece, in order. A share that is an aligned run of canonical leaves — its bounds
/// are leaf bounds of [`effective_depth`], it holds a power of two of leaves and starts at a
/// multiple of that count, so its leaves are one subtree of the canonical tree — is summed leaf by
/// leaf and the leaves combined by the balanced tree ([`rank_tree_sum`]), which repeats the
/// subtree one card computes; any other share is one piece, summed from zero. One card holds every
/// leaf; a card of a group of 2, 4 or 8 holds 4, 2 or 1 leaves at depth three, so the rank tree
/// over the cards then repeats one card's upper levels. The AMD products are told these pieces
/// (`product::cut_word`), and the CPU reference ([`rank_partial`]) sums them, from this one rule.
///
/// # Errors
///
/// Refused for an empty share, a share past the contraction's end, or a depth past
/// [`MAX_CANONICAL_DEPTH`].
pub fn canonical_pieces(
    steps: usize,
    share: &Range<usize>,
    depth: u32,
) -> TensorParallelResult<Vec<usize>> {
    if depth > MAX_CANONICAL_DEPTH {
        return Err(TensorParallelError::GroupSize {
            ranks: usize::try_from(depth).unwrap_or(usize::MAX),
            limit: MAX_CANONICAL_DEPTH as usize,
        });
    }
    if share.is_empty() || share.end > steps {
        return Err(TensorParallelError::Empty {
            what: "a contraction share inside its steps",
        });
    }
    let bounds = leaf_bounds(steps, 1 << effective_depth(steps, depth))?;
    // every leaf holds a step, so the bounds rise strictly and a bound names one leaf
    let first = bounds.iter().position(|bound| *bound == share.start);
    let last = bounds.iter().position(|bound| *bound == share.end);
    if let (Some(first), Some(last)) = (first, last) {
        let held = last - first;
        if held.is_power_of_two() && first % held == 0 {
            return Ok(bounds
                .get(first..=last)
                .unwrap_or(&[])
                .windows(2)
                .map(|pair| pair.get(1).copied().unwrap_or(0) - pair.first().copied().unwrap_or(0))
                .collect());
        }
    }
    Ok(vec![share.len()])
}

/// The sequential single-precision sum of `values[range]`: what a product accumulates over the
/// steps it walks, each step's contribution one value here.
fn sequential(values: &[f32], range: Range<usize>) -> f32 {
    values
        .get(range)
        .unwrap_or(&[])
        .iter()
        .fold(0.0, |sum, value| sum + value)
}

/// **One card's partial of a contraction split `ranks` ways at canonical depth `depth`**, from the
/// per-step contributions `steps` of one output element: its floor share of the steps, cut into
/// the pieces [`canonical_pieces`] names, each summed from zero and combined by the balanced tree.
///
/// # Errors
///
/// As [`floor_partition`], a rank outside the group, or a depth past [`MAX_CANONICAL_DEPTH`].
pub fn rank_partial(
    steps: &[f32],
    ranks: usize,
    rank: usize,
    depth: u32,
) -> TensorParallelResult<f32> {
    let shares = floor_partition(steps.len(), ranks)?;
    let share = shares
        .get(rank)
        .cloned()
        .ok_or(TensorParallelError::RankOutsideGroup { rank, ranks })?;
    let mut start = share.start;
    let values: Vec<f32> = canonical_pieces(steps.len(), &share, depth)?
        .into_iter()
        .map(|length| {
            let piece = sequential(steps, start..start + length);
            start += length;
            piece
        })
        .collect();
    Ok(rank_tree_sum(&values))
}

/// **A contraction's value as a group of `ranks` answers it**: every card's partial, then the rank
/// tree (rule 2).
///
/// # Errors
///
/// As [`rank_partial`].
pub fn group_contraction(steps: &[f32], ranks: usize, depth: u32) -> TensorParallelResult<f32> {
    let partials = (0..ranks)
        .map(|rank| rank_partial(steps, ranks, rank, depth))
        .collect::<TensorParallelResult<Vec<f32>>>()?;
    Ok(rank_tree_sum(&partials))
}

/// **How an all-reduce moves the partials** (ADR-0049 decision 5). Either way every card ends
/// with the rank-tree sum, so the choice is made from measured link costs and never changes a
/// bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeAlgorithm {
    /// Every card writes its whole partial into every other card and sums all `N` itself.
    OneShot,
    /// Reduce-scatter then all-gather: card `s` receives every card's slice `s`, sums it, and
    /// writes the sum into every other card.
    TwoShot,
}

impl ExchangeAlgorithm {
    /// The algorithm's name on the startup line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::OneShot => "one-shot",
            Self::TwoShot => "two-shot",
        }
    }
}

/// **Rule 2 run as an exchange**: the rows each card holds after an all-reduce of `partials` (one
/// per rank, equal lengths) by `algorithm`. A model of the data movement, not of the device: what
/// it checks is that the owner of a slice adds its own partial at its rank's place. The group
/// runtime (`group`) is held to it.
///
/// # Errors
///
/// Refused for no partials, too many, or partials of different lengths.
pub fn all_reduce(
    partials: &[Vec<f32>],
    algorithm: ExchangeAlgorithm,
) -> TensorParallelResult<Vec<Vec<f32>>> {
    let ranks = partials.len();
    admit_ranks(ranks)?;
    let length = partials.first().map_or(0, Vec::len);
    if partials.iter().any(|partial| partial.len() != length) {
        return Err(TensorParallelError::MismatchedPartials);
    }
    match algorithm {
        ExchangeAlgorithm::OneShot => Ok((0..ranks)
            .map(|_| {
                (0..length)
                    .map(|element| element_tree_sum(partials, element))
                    .collect()
            })
            .collect()),
        ExchangeAlgorithm::TwoShot => {
            // reduce-scatter: the owner of each slice sums every card's copy of it
            let mut reduced = vec![0.0_f32; length];
            for slice in exchange_slices(length, ranks)? {
                for element in slice {
                    if let Some(out) = reduced.get_mut(element) {
                        *out = element_tree_sum(partials, element);
                    }
                }
            }
            // all-gather: every card copies every owner's sum
            Ok((0..ranks).map(|_| reduced.clone()).collect())
        }
    }
}

/// Features that share one scale in the compressed exchange (TF-P02-095 S19).
pub const E4M3_BLOCK: usize = 16;

/// The largest finite E4M3 (FN) value.
pub const EXCHANGE_E4M3_MAX: f32 = 448.0;

/// The value of an E4M3 (FN) code of a non-negative number, `code < 127`.
fn e4m3_value(code: u8) -> f32 {
    let exponent = i32::from(code >> 3);
    let mantissa = f32::from(code & 7);
    if exponent == 0 {
        mantissa / 8.0 * 2.0_f32.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2.0_f32.powi(exponent - 7)
    }
}

/// The nearest E4M3 code of `x`'s magnitude, ties to the even code, after a clamp to ±448; the
/// sign in the top bit.
fn e4m3_code(x: f32) -> u8 {
    let magnitude = x.abs().min(EXCHANGE_E4M3_MAX);
    let mut best = 0_u8;
    let mut distance = f32::INFINITY;
    for code in 0..127_u8 {
        let gap = (e4m3_value(code) - magnitude).abs();
        if gap < distance || (gap == distance && code % 2 == 0) {
            best = code;
            distance = gap;
        }
    }
    if x.is_sign_negative() && best != 0 {
        best | 0x80
    } else {
        best
    }
}

/// **The least block maximum the compressed exchange scales by**: the single `0x0da24260`
/// (about `1.0e-30`) the sixteen-token MXFP4 product floors a block's largest magnitude at
/// (`gemm_mxfp4::compressed_exchange`, `v_max_num_f32 .., 0x0da24260, ..`), so a block of zeros has
/// a finite scale whose reciprocal is finite.
pub const EXCHANGE_SCALE_FLOOR: f32 = f32::from_bits(0x0da2_4260);

/// **One partial as the compressed exchange carries it** (TF-P02-095 S19): E4M3 codes under one
/// single-precision scale per [`E4M3_BLOCK`] features.
///
/// **The kernel's arithmetic, measured equal on the card** (ADR-0049 slice S24-9, which settled the
/// question this function recorded): the scale is the block's largest magnitude floored at
/// [`EXCHANGE_SCALE_FLOOR`] **times the single nearest `1/448`** — not `max/448`, a division whose
/// result differs in its last bit for about half of all blocks — and each code is the value times
/// the scale's reciprocal, clamped to ±448 and narrowed to the nearest E4M3 code, ties to even. On
/// the pair's card the sixteen-token product's 5,120 blocks (81,920 codes) of a real `ffn_down`
/// tile answered this arithmetic bit for bit, scales and codes; the earlier `max/448` differed in
/// 2,794 of the 5,120 scales and so in 39,529 decoded values, while every code agreed
/// (`evidence/TF-P02-026/universal-tp-s24-9-exchange-20261022`). Taken here as the correctly rounded
/// `1/scale`; the kernel's `v_rcp_f32` is the hardware's own approximation, which agreed on every
/// code measured and is not proven equal in general.
///
/// **What the card was not measured on**: a negative value that rounds to a zero code (the crate
/// answers code 0, the hardware's conversion may answer the negative zero `0x80`), and a block
/// that is not finite. **A block holding a value that is not finite keeps it not finite** here:
/// its scale is NaN, so every value of the block decodes to NaN and the receiver's non-finite
/// refusal fires exactly as it does for the exact exchange, instead of the clamp to 448 turning an
/// overflow into a plausible number. The kernel's `v_max_num_f32` skips a NaN instead; a device
/// exchange of a non-finite partial is not held to this function.
#[must_use]
pub fn e4m3_encode(partial: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut codes = Vec::with_capacity(partial.len());
    let mut scales = Vec::with_capacity(partial.len().div_ceil(E4M3_BLOCK));
    for block in partial.chunks(E4M3_BLOCK) {
        let finite = block.iter().all(|x| x.is_finite());
        let largest = block.iter().fold(0.0_f32, |most, x| most.max(x.abs()));
        let scale = if finite {
            largest.max(EXCHANGE_SCALE_FLOOR) * (1.0 / EXCHANGE_E4M3_MAX)
        } else {
            f32::NAN
        };
        scales.push(scale);
        let inverse = 1.0 / scale;
        for x in block {
            codes.push(if finite { e4m3_code(x * inverse) } else { 0 });
        }
    }
    (codes, scales)
}

/// The single-precision values a compressed partial decodes to: code times its block's scale.
#[must_use]
pub fn e4m3_decode(codes: &[u8], scales: &[f32]) -> Vec<f32> {
    codes
        .iter()
        .enumerate()
        .map(|(at, code)| {
            let value = e4m3_value(code & 0x7f);
            let signed = if code & 0x80 != 0 { -value } else { value };
            signed * scales.get(at / E4M3_BLOCK).copied().unwrap_or(0.0)
        })
        .collect()
}

/// **The compressed all-reduce**: every card decodes every card's codes, its own included, and
/// takes the rank-tree sum, so every card holds the same bits.
///
/// # Errors
///
/// As [`all_reduce`].
pub fn compressed_all_reduce(
    partials: &[Vec<f32>],
    algorithm: ExchangeAlgorithm,
) -> TensorParallelResult<Vec<Vec<f32>>> {
    let decoded: Vec<Vec<f32>> = partials
        .iter()
        .map(|partial| {
            let (codes, scales) = e4m3_encode(partial);
            e4m3_decode(&codes, &scales)
        })
        .collect();
    all_reduce(&decoded, algorithm)
}

/// **The barrier-AND packets a queue publishes to wait on `dependencies` signals**: five a packet,
/// chained.
#[must_use]
pub const fn gate_packets(dependencies: usize) -> usize {
    dependencies.div_ceil(BARRIER_AND_DEPENDENCIES)
}

/// **A latency prediction for the exchange, not a measurement** (ADR-0049 appendix): one
/// cross-card signal hop and the rate a card writes its peers at. Nothing chooses by it: the
/// planner chooses by measured links. The pair's own figures (TF-P02-026 E3-0) only calibrate the
/// formula.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkModel {
    /// One barrier-AND signal hop between two cards, microseconds (13.6 measured).
    pub signal_us: f64,
    /// Bytes a card writes into its peers a microsecond (27,000: 5.2 MB in 192 µs).
    pub bytes_per_us: f64,
}

/// The pair's measured link (E3-0, S12): 13.6 µs a signal hop, 27 GB/s a card. The only link
/// measured so far; it says nothing about any other machine.
pub const MEASURED_PAIR_LINK: LinkModel = LinkModel {
    signal_us: 13.6,
    bytes_per_us: 27_000.0,
};

impl LinkModel {
    /// **Microseconds one all-reduce of `bytes` a card takes over `ranks` cards** by `algorithm`,
    /// with every card's writes serialised on its own link and the fabric behind it not blocking.
    #[must_use]
    pub fn cost_us(&self, algorithm: ExchangeAlgorithm, ranks: usize, bytes: usize) -> f64 {
        if ranks < 2 {
            return 0.0;
        }
        let (peers, bytes) = (ranks as f64 - 1.0, bytes as f64);
        match algorithm {
            ExchangeAlgorithm::OneShot => self.signal_us + peers * bytes / self.bytes_per_us,
            ExchangeAlgorithm::TwoShot => {
                2.0 * self.signal_us + 2.0 * peers / ranks as f64 * bytes / self.bytes_per_us
            }
        }
    }

    /// The cheaper algorithm for `bytes` over `ranks`, one-shot on a tie.
    #[must_use]
    pub fn choose(&self, ranks: usize, bytes: usize) -> ExchangeAlgorithm {
        if self.cost_us(ExchangeAlgorithm::TwoShot, ranks, bytes)
            < self.cost_us(ExchangeAlgorithm::OneShot, ranks, bytes)
        {
            ExchangeAlgorithm::TwoShot
        } else {
            ExchangeAlgorithm::OneShot
        }
    }
}

/// **The pool every card of a group cuts**: the cards share one block table, so it is the least
/// any card holds, each card's block costing what its own key heads cost.
#[must_use]
pub fn group_pool_blocks(free: &[u64], per_block: &[u64]) -> u64 {
    free.iter()
        .zip(per_block)
        .map(|(free, block)| free / (*block).max(1))
        .min()
        .unwrap_or(0)
}

/// **How a group lays its attention out** (ADR-0049 decision 3): by query heads alone, or as a
/// grid of key-head groups by sequence slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionLayout {
    /// Every card attends a share of the query heads over every position, holding the key heads
    /// those read; a key head whose query heads lie on two cards is held by both.
    QueryHeads,
    /// `key_groups` groups of cards each hold `key_heads / key_groups` key heads; inside a group
    /// each of `slices` cards holds every `slices`-th block of positions and attends its own, and
    /// the slices' flash-decoding partials (maximum, denominator, accumulator) are merged.
    Grid { key_groups: usize, slices: usize },
    /// **The key-head shares the serving engines run up to the key heads** (ADR-0049 slice S24-7):
    /// every card its floor share of the key heads and the query heads that read them, no key head
    /// held twice (the query-head layout without duplication where the cards divide the key heads).
    KeyHeads,
    /// **Every card attends every head and caches every key head**: the serving engines' layout
    /// where a split has no program, a cache or a diagnostic keeps it whole
    /// (`residency::WholeAttention`).
    Whole,
    /// The model has no full attention (no key heads or no attention layers): no cache a
    /// position to lay out.
    NoAttention,
}

impl AttentionLayout {
    /// The layout's spelling on the startup line: `query-heads`, `key-heads`, `whole` or
    /// `grid-gxs`.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::QueryHeads => "query-heads".to_string(),
            Self::Grid { key_groups, slices } => format!("grid-{key_groups}x{slices}"),
            Self::KeyHeads => "key-heads".to_string(),
            Self::Whole => "whole".to_string(),
            Self::NoAttention => "none".to_string(),
        }
    }
}

/// **The grid layout of `ranks` cards over `key_heads`**: the key heads split as far as the cards
/// divide them (`gcd`), the rest of the factor in sequence slices, so no key head and no position
/// is held twice for any card count.
///
/// # Errors
///
/// Refused for a group outside `1..=MAX_TENSOR_RANKS` or no key heads.
pub fn grid_layout(key_heads: usize, ranks: usize) -> TensorParallelResult<AttentionLayout> {
    admit_ranks(ranks)?;
    if key_heads == 0 {
        return Err(TensorParallelError::Empty {
            what: "an attention",
        });
    }
    let key_groups = gcd(key_heads, ranks);
    Ok(AttentionLayout::Grid {
        key_groups,
        slices: ranks / key_groups,
    })
}

/// **One card's place in the attention grid**: its key-head group and the key and query heads
/// that group holds, and its sequence slice inside the group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GridShare {
    /// The key-head group, `rank / slices`.
    pub key_group: usize,
    /// The sequence slice inside the group, `rank mod slices`: the card holds every block `b`
    /// with `b mod slices == slice`.
    pub slice: usize,
    /// The slices of the group.
    pub slices: usize,
    /// The key heads the group (and so this card) caches and reads.
    pub key: Range<usize>,
    /// The query heads the group attends: those reading its key heads.
    pub query: Range<usize>,
}

/// **Every card's place in the grid of `ranks` over `query_heads` and `key_heads`** (rule 4): group
/// `k` is ranks `[k·s, (k+1)·s)`, holding key heads `[k·key_heads/g, (k+1)·key_heads/g)` and the
/// query heads that share them. The slices' flash-decoding partials merge by the rank tree over
/// the group's ranks in slice order ([`grid_group_ranks`]).
///
/// # Errors
///
/// As [`grid_layout`], or query heads that are not whole groups of the key heads.
pub fn grid_shares(
    query_heads: usize,
    key_heads: usize,
    ranks: usize,
) -> TensorParallelResult<Vec<GridShare>> {
    let AttentionLayout::Grid { key_groups, slices } = grid_layout(key_heads, ranks)? else {
        return Err(TensorParallelError::Empty {
            what: "a grid layout",
        });
    };
    if !query_heads.is_multiple_of(key_heads) {
        return Err(TensorParallelError::NotWholeUnits {
            what: "query heads",
            size: query_heads,
            unit: key_heads,
        });
    }
    let (keys, group) = (key_heads / key_groups, query_heads / key_heads);
    Ok((0..ranks)
        .map(|rank| {
            let key_group = rank / slices;
            let key = key_group * keys..(key_group + 1) * keys;
            GridShare {
                key_group,
                slice: rank % slices,
                slices,
                query: key.start * group..key.end * group,
                key,
            }
        })
        .collect())
}

/// The ranks of key-head group `key_group` of a grid with `slices` slices, in slice order: the
/// order its slices' partials merge in.
#[must_use]
pub const fn grid_group_ranks(key_group: usize, slices: usize) -> Range<usize> {
    key_group * slices..(key_group + 1) * slices
}

/// **The sequence slice that holds cache block `block`** of a grid with `slices` slices: blocks
/// interleave, so the slices stay balanced at every context length.
#[must_use]
pub const fn block_slice(block: usize, slices: usize) -> usize {
    if slices == 0 { 0 } else { block % slices }
}

/// **How many of the first `blocks` cache blocks slice `slice` of `slices` holds**: the blocks
/// `slice, slice + slices, ..` below `blocks`. Slices differ by at most one block.
#[must_use]
pub const fn slice_blocks(blocks: usize, slice: usize, slices: usize) -> usize {
    if slices == 0 || slice >= slices || blocks <= slice {
        0
    } else {
        (blocks - slice).div_ceil(slices)
    }
}

/// **How many of the first `positions` positions of a seat slice `slice` of `slices` holds**
/// (ADR-0049 slice S24-8): its whole blocks below the block `positions` stands in, and that block's
/// first positions when the block is the slice's own. A slice's positions are a prefix of its
/// compacted cache in position order, so a query at position `q` attends exactly the first
/// `slice_positions(q + 1, ..)` positions of every slice's cache: the reach a decode or verify row
/// is handed on a card of a grid. One slice holds every position.
#[must_use]
pub const fn slice_positions(positions: usize, slice: usize, slices: usize) -> usize {
    if slices <= 1 {
        return positions;
    }
    let full = positions / GRID_BLOCK_POSITIONS;
    let part = positions % GRID_BLOCK_POSITIONS;
    let whole = slice_blocks(full, slice, slices) * GRID_BLOCK_POSITIONS;
    if part > 0 && full % slices == slice {
        whole + part
    } else {
        whole
    }
}

/// **The row of the card's compacted cache position `position` takes in a group of `slices` sequence slices**
/// (ADR-0049 amendment of 2026-12-12, decision 1): a table block holds `16 · slices` positions and each card its own
/// sixteen rows of it, so the position's row is sixteen times its table block plus its place in its sixteen,
/// `16 · (position / (16 · slices)) + position % 16`, on the card whose slice holds it ([`slice_owns`]). The one map AMD's
/// row entries and NVIDIA's head preparation write a card's pool by. One slice: the position itself.
#[must_use]
pub const fn slice_compact_row(position: usize, slices: usize) -> usize {
    if slices <= 1 {
        return position;
    }
    position / (GRID_BLOCK_POSITIONS * slices) * GRID_BLOCK_POSITIONS
        + position % GRID_BLOCK_POSITIONS
}

/// **Whether slice `slice` of `slices` holds position `position`**: its sixteen-position block is the slice's own
/// ([`block_slice`]'s rule over the position's block). One slice holds every position.
#[must_use]
pub const fn slice_owns(position: usize, slice: usize, slices: usize) -> bool {
    slices <= 1 || (position / GRID_BLOCK_POSITIONS) % slices == slice
}

/// **The words of one slice's record of a row and head** (ADR-0049 amendment of 2026-12-12, the sequence split): the
/// head's `head_dim` unnormalized accumulator elements, the slice's running maximum, its total and two words of padding,
/// all `f32`. Records lie `[head][row][record]`, head-major, in every slice alike, the layout the hybrid grid's
/// `attention_flash_wide::GRID_RECORD` holds at 256 (1,040 bytes) and a 512-wide head's at 2,064.
#[must_use]
pub const fn slice_record_words(head_dim: usize) -> usize {
    head_dim + 4
}

/// **One sequence slice's partial softmax of a row and head**: what a slice program leaves instead of the attended row.
#[derive(Clone, Debug, PartialEq)]
pub struct SliceRecord {
    /// The unnormalized accumulator, `head_dim` elements: each value row weighed by its score's exponential against
    /// [`Self::maximum`].
    pub accumulator: Vec<f32>,
    /// The slice's running maximum score (minus infinity or the largest finite negative for a slice that holds no
    /// position the row reaches).
    pub maximum: f32,
    /// The sum of the slice's weights against [`Self::maximum`].
    pub total: f32,
}

/// **The one combine of a row and head's slice records, in ascending slice order** (ADR-0049 amendment of 2026-12-12;
/// the hybrid grid's `AttentionGridMerge`, the fold of the wide decode attention over slices): the largest maximum `M`,
/// clamped to the largest finite negative so an empty slice weighs nothing; then, slice by slice from the first, its
/// weight `w = 2^((m − M)·factor)`, `total = fma(w, t, total)` and each accumulator element `a = fma(w, a_s, a)`; one
/// reciprocal of the total and a multiply. `factor` is `log2 e` for records whose maxima are natural and one for
/// records whose scores already carry `log2 e`.
///
/// The answer is a function of the row's own records and their order alone, never of the batch, so a row's bits are
/// the same alone and inside any batch on every road that combines by it. One slice merged is that slice's own
/// normalized row bit for bit where its weight is exactly one. A device's base-two exponential and reciprocal are its
/// own, so this host form is the definition's reference, its bits a device's only where they share the instructions'
/// rounding: bits are equal within an architecture, not across.
///
/// # Errors
///
/// No record, or records of different widths.
pub fn combine_slice_records(
    records: &[SliceRecord],
    factor: f32,
) -> TensorParallelResult<Vec<f32>> {
    let SliceRecord {
        accumulator, total, ..
    } = fold_slice_records(records, factor)?;
    let reciprocal = total.recip();
    Ok(accumulator
        .into_iter()
        .map(|sum| reciprocal * sum)
        .collect())
}

/// Merge in physical slice order without normalizing. A tiled attention
/// producer must retain the mass and peak when forwarding a rank's record.
pub(crate) fn fold_slice_records(
    records: &[SliceRecord],
    factor: f32,
) -> TensorParallelResult<SliceRecord> {
    fold_borrowed(
        records
            .iter()
            .map(|r| (r.accumulator.as_slice(), r.maximum, r.total)),
        factor,
    )
}

/// Fold in physical order directly over the producer's records. The iterator
/// revisits the same words for the weighted pass after finding the peak.
pub(crate) fn fold_borrowed<'a>(
    records: impl Iterator<Item = (&'a [f32], f32, f32)> + Clone,
    factor: f32,
) -> TensorParallelResult<SliceRecord> {
    let mut peaks = records.clone();
    let (first, peak, _) = peaks.next().ok_or(TensorParallelError::Empty {
        what: "a row's slice records",
    })?;
    let width = first.len();
    let mut largest = f32::NEG_INFINITY.max(peak);
    for (row, maximum, _) in peaks {
        if row.len() != width {
            return Err(TensorParallelError::MismatchedPartials);
        }
        largest = largest.max(maximum);
    }
    largest = largest.max(-f32::MAX);
    let mut total = 0.0_f32;
    let mut accumulator = vec![0.0_f32; width];
    for (row, maximum, mass) in records {
        let weight = ((maximum - largest) * factor).exp2();
        total = weight.mul_add(mass, total);
        for (sum, &element) in accumulator.iter_mut().zip(row) {
            *sum = weight.mul_add(element, *sum);
        }
    }
    Ok(SliceRecord {
        accumulator,
        maximum: largest,
        total,
    })
}

/// **The query heads one unit of the attention output projection's contraction holds**: the fewest
/// query heads whose columns are whole [`STEP_COLUMNS`]-column steps, `lcm(head_dim, 256) /
/// head_dim` — one head of 256 (Qwen 3.8), two of 128 (Bielik 7B). A card of a grid projects whole
/// units of its key-head group's query heads (ADR-0049 slice S24-8).
#[must_use]
pub const fn output_unit_heads(head_dim: usize) -> usize {
    if head_dim == 0 {
        return 1;
    }
    STEP_COLUMNS / gcd(head_dim, STEP_COLUMNS)
}

/// **One card's attention under ADR-0049 decision 3** (slices S24-7 and S24-8): the query heads it
/// attends, the key heads it caches and reads, the query heads whose columns of the attention
/// output projection it projects, and its sequence slice.
///
/// - **A group of at most as many cards as key heads** holds the key-head shares
///   ([`key_head_shares`]): every card its floor share of the key heads over every position, and
///   it projects the query heads it attends (`output == query`, one slice).
/// - **A group of more cards than key heads** is the grid ([`grid_shares`]): `g = gcd(N, key heads)`
///   key-head groups of `s = N / g` cards, group `k` the ranks `[k·s, (k+1)·s)`. Every card of a
///   group caches the group's key heads for the blocks of its slice (`block mod s`) and attends the
///   group's query heads over them; the `s` partial softmaxes of a query head are merged by the one
///   card of the group that projects it, in slice order. The group's query heads are divided
///   between its `s` cards for the output projection by rule 1 over units of
///   [`output_unit_heads`]; a card whose share is empty (more slices than units) projects nothing.
///
/// No key head and no position is held twice within a key-head group, and every query head's
/// output column is projected by exactly one card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionPlace {
    /// The query heads this card attends.
    pub query: Range<usize>,
    /// The key heads this card caches and reads.
    pub key: Range<usize>,
    /// The query heads whose output projection columns this card projects (and, on a grid, whose
    /// slices' partials it merges).
    pub output: Range<usize>,
    /// This card's sequence slice inside its key-head group (zero without a grid).
    pub slice: usize,
    /// The slices of its key-head group (one without a grid).
    pub slices: usize,
    /// The ranks of its key-head group, in slice order.
    pub group: Range<usize>,
}

impl AttentionPlace {
    /// Whether this card's key-head group cuts the sequence into slices.
    #[must_use]
    pub const fn sliced(&self) -> bool {
        self.slices > 1
    }
}

/// **Every card's [`AttentionPlace`] for `ranks` cards over `query_heads` heads of `head_dim`
/// reading `key_heads`** (ADR-0049 decision 3; S24-7 below the key heads, the grid of S24-8 past
/// them). Defined for every group from one card to [`MAX_TENSOR_RANKS`].
///
/// # Errors
///
/// A group outside `1..=MAX_TENSOR_RANKS`, no key heads, query heads that are not whole groups of
/// the key heads, or a key-head group's query heads that are not whole units of the output
/// projection ([`output_unit_heads`]).
pub fn attention_places(
    query_heads: usize,
    key_heads: usize,
    head_dim: usize,
    ranks: usize,
) -> TensorParallelResult<Vec<AttentionPlace>> {
    admit_ranks(ranks)?;
    if key_heads == 0 {
        return Err(TensorParallelError::Empty {
            what: "an attention",
        });
    }
    if ranks <= key_heads {
        return Ok(key_head_shares(query_heads, key_heads, ranks)?
            .into_iter()
            .enumerate()
            .map(|(rank, share)| AttentionPlace {
                output: share.query.clone(),
                query: share.query,
                key: share.key,
                slice: 0,
                slices: 1,
                group: rank..rank + 1,
            })
            .collect());
    }
    grid_places(
        query_heads,
        key_heads,
        head_dim,
        ranks,
        ranks / gcd(ranks, key_heads),
    )
}

/// **Every card's [`AttentionPlace`] on a grid of `slices` sequence slices** (ADR-0049 decision 3):
/// `ranks / slices` key-head groups, group `k` the ranks `[k·s, (k+1)·s)`, holding key heads
/// `[k·key_heads/g, (k+1)·key_heads/g)` and the query heads that share them; each group's query
/// heads divided between its slices for the output projection by rule 1 over units of
/// [`output_unit_heads`]. [`attention_places`] takes `slices = N / gcd(N, key_heads)` past the key
/// heads; a diagnostic may ask for a grid of other slices (`grid_slices`, so a pair can run
/// the grid's merge on two real cards).
///
/// # Errors
///
/// A group outside `1..=MAX_TENSOR_RANKS`, slices that do not divide the group, key-head groups
/// that do not divide the key heads, query heads that are not whole groups of the key heads, or a
/// key-head group's query heads that are not whole units of the output projection.
pub fn grid_places(
    query_heads: usize,
    key_heads: usize,
    head_dim: usize,
    ranks: usize,
    slices: usize,
) -> TensorParallelResult<Vec<AttentionPlace>> {
    admit_ranks(ranks)?;
    if key_heads == 0 || slices == 0 {
        return Err(TensorParallelError::Empty {
            what: "a grid's key heads or slices",
        });
    }
    if !ranks.is_multiple_of(slices) {
        return Err(TensorParallelError::NotWholeUnits {
            what: "a grid's cards",
            size: ranks,
            unit: slices,
        });
    }
    let key_groups = ranks / slices;
    if !key_heads.is_multiple_of(key_groups) {
        return Err(TensorParallelError::NotWholeUnits {
            what: "a grid's key heads",
            size: key_heads,
            unit: key_groups,
        });
    }
    if !query_heads.is_multiple_of(key_heads) {
        return Err(TensorParallelError::NotWholeUnits {
            what: "query heads",
            size: query_heads,
            unit: key_heads,
        });
    }
    let (keys, group) = (key_heads / key_groups, query_heads / key_heads);
    let unit = output_unit_heads(head_dim);
    let heads = keys * group;
    if !heads.is_multiple_of(unit) {
        return Err(TensorParallelError::NotWholeUnits {
            what: "a key-head group's query heads",
            size: heads,
            unit,
        });
    }
    let units = heads / unit;
    (0..ranks)
        .map(|rank| {
            let (key_group, slice) = (rank / slices, rank % slices);
            let key = key_group * keys..(key_group + 1) * keys;
            let query = key.start * group..key.end * group;
            let first = floor_bound(slice, units, slices)?;
            let last = floor_bound(slice + 1, units, slices)?;
            Ok(AttentionPlace {
                output: query.start + first * unit..query.start + last * unit,
                group: grid_group_ranks(key_group, slices),
                query,
                key,
                slice,
                slices,
            })
        })
        .collect()
}

/// **The cache bytes the most loaded card holds a context position**, over `layers` attention
/// layers of `key_heads` heads of `head_dim`, with `row_bytes(elements)` the bytes of one key or
/// value row of that many elements (the cache's encoding), for `ranks` cards in `layout`. A grid
/// card holds `1 / slices` of the positions (whole 16-position blocks, interleaved), so the figure
/// is per position of the context, amortised. `None` when the layout has no share for every card
/// or the row's elements overflow.
#[must_use]
pub fn kv_bytes_per_position(
    query_heads: usize,
    key_heads: usize,
    head_dim: usize,
    layers: usize,
    ranks: usize,
    layout: AttentionLayout,
    row_bytes: impl Fn(usize) -> f64,
) -> Option<f64> {
    let (heads, slices) = match layout {
        AttentionLayout::QueryHeads => {
            let shares = attention_shares(query_heads, key_heads, ranks).ok()?;
            (shares.iter().map(|share| share.key.len()).max()?, 1)
        }
        AttentionLayout::Grid { key_groups, slices } => {
            if key_groups == 0 || slices == 0 || !key_heads.is_multiple_of(key_groups) {
                return None;
            }
            (key_heads / key_groups, slices)
        }
        AttentionLayout::KeyHeads => {
            let shares = key_head_shares(query_heads, key_heads, ranks).ok()?;
            (shares.iter().map(|share| share.key.len()).max()?, 1)
        }
        AttentionLayout::Whole => (key_heads, 1),
        AttentionLayout::NoAttention => return Some(0.0),
    };
    Some(2.0 * layers as f64 * row_bytes(heads.checked_mul(head_dim)?) / slices as f64)
}

/// A half-precision cache row: two bytes an element.
#[must_use]
pub fn f16_row_bytes(elements: usize) -> f64 {
    2.0 * elements as f64
}

/// The FP8 E4M3 cache row of TF-P02-095 S14: a byte an element and one f32 scale a key head of
/// `head_dim` elements.
pub fn fp8_row_bytes(head_dim: usize) -> impl Fn(usize) -> f64 {
    move |elements| elements as f64 + 4.0 * (elements / head_dim.max(1)) as f64
}

#[cfg(test)]
mod tests {
    /// **The position map and the reach agree** (ADR-0049 amendment of 2026-12-12): over every position of a few table
    /// blocks, the slice that owns a position holds it at a row no other of its positions takes, its rows are a prefix
    /// of its compact cache in position order (`slice_positions` of the position is its row), and every position is
    /// owned by one slice. **Mutation.** Drop the `% 16` of `slice_compact_row`: two positions share a row.
    #[test]
    fn the_compact_rows_are_the_slices_reach() {
        for slices in [1, 2, 4] {
            for slice in 0..slices {
                let mut rows = Vec::new();
                for position in 0..16 * slices * 5 + 7 {
                    let owners = (0..slices)
                        .filter(|&other| super::slice_owns(position, other, slices))
                        .count();
                    assert_eq!(owners, 1, "position {position} of {slices}");
                    if super::slice_owns(position, slice, slices) {
                        let row = super::slice_compact_row(position, slices);
                        assert_eq!(row, super::slice_positions(position, slice, slices));
                        assert!(!rows.contains(&row), "row {row} twice");
                        rows.push(row);
                    }
                }
                assert!(rows.windows(2).all(|pair| pair[1] == pair[0] + 1));
            }
        }
    }

    /// **A pair runs only equal halves; other group sizes are not judged here.**
    #[test]
    fn a_pair_runs_only_equal_halves() {
        assert!(pair_runs_today(&floor_partition(68, 2).unwrap()));
        assert!(!pair_runs_today(&floor_partition(43, 2).unwrap()));
        assert!(pair_runs_today(&floor_partition(43, 3).unwrap()));
        assert!(pair_runs_today(&floor_partition(5, 1).unwrap()));
    }

    use super::*;

    /// Qwen 3.8 27B's shapes (TF-P02-026 E3, TF-P02-095 S13).
    const HIDDEN: usize = 5120;
    const FEED_FORWARD: usize = 17_408;
    const VALUE_HEADS: usize = 48;
    const KEY_HEADS_RECURRENT: usize = 16;
    const STATE: usize = 128;
    const QUERY_HEADS: usize = 24;
    const KEY_HEADS: usize = 4;
    const VOCABULARY: usize = 248_320;
    const MXFP4_TILE: usize = 128;

    /// A deterministic generator, so a failing case names its seed.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// A value over `2^-10 .. 2^10` of either sign, so a sum's order shows in its bits (S9).
        fn spread(&mut self) -> f32 {
            let exponent = (self.next() % 21) as i32 - 10;
            let mantissa = 1.0 + (self.next() % 1_000_000) as f32 / 1_000_000.0;
            let sign = if self.next().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            sign * mantissa * 2.0_f32.powi(exponent)
        }
    }

    /// **Every share is contiguous, in rank order, covers each unit once and differs from the
    /// others by at most one unit**, for every group from one card to eight and counts with every
    /// remainder. Mutation caught: a share computed as `units / ranks` with the remainder dropped,
    /// or given to the last card alone.
    #[test]
    fn a_floor_partition_covers_every_unit_once_and_balances() {
        for ranks in 1..=MAX_TENSOR_RANKS {
            for units in ranks..ranks * 7 + 5 {
                let shares = floor_partition(units, ranks).unwrap();
                assert_eq!(shares.len(), ranks);
                assert_eq!(shares.first().unwrap().start, 0);
                assert_eq!(shares.last().unwrap().end, units);
                for pair in shares.windows(2) {
                    assert_eq!(pair[0].end, pair[1].start);
                }
                let sizes: Vec<usize> = shares.iter().map(ExactSizeIterator::len).collect();
                let (least, most) = (sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
                assert!(
                    *least >= 1 && most - least <= 1,
                    "{units} over {ranks}: {sizes:?}"
                );
            }
        }
        assert!(floor_partition(3, 4).is_err());
        assert!(floor_partition(8, 0).is_err());
        assert!(floor_partition(64, MAX_TENSOR_RANKS + 1).is_err());
    }

    /// **Two cards and an even count are today's halves**, so moving the pair to the general rule
    /// moves no row, head or step of it.
    #[test]
    fn two_cards_split_as_the_pair_does_today() {
        assert_eq!(
            feed_forward_shares(FEED_FORWARD, MXFP4_TILE, 2).unwrap(),
            vec![0..8704, 8704..FEED_FORWARD]
        );
        let recurrence = recurrence_shares(VALUE_HEADS, KEY_HEADS_RECURRENT, STATE, 2).unwrap();
        assert_eq!(recurrence[0].heads, 0..24);
        assert_eq!(recurrence[1].heads, 24..48);
        // the second card's runs as E3 recorded them: heads 24..31 told of eight key heads with
        // their pointers moved eight on, then heads 32..47 from a key-head boundary
        assert_eq!(
            recurrence[1].runs,
            vec![
                ValueHeadRun {
                    first: 24,
                    heads: 8,
                    key_shift: 8,
                    key_heads: 8
                },
                ValueHeadRun {
                    first: 32,
                    heads: 16,
                    key_shift: 0,
                    key_heads: 16
                },
            ]
        );
        assert_eq!(
            recurrence[0].runs,
            vec![ValueHeadRun {
                first: 0,
                heads: 24,
                key_shift: 0,
                key_heads: 16
            }]
        );
        let attention = attention_shares(QUERY_HEADS, KEY_HEADS, 2).unwrap();
        assert_eq!(
            attention,
            vec![
                AttentionShare {
                    query: 0..12,
                    key: 0..2
                },
                AttentionShare {
                    query: 12..24,
                    key: 2..4
                },
            ]
        );
        // the rank tree of two is either card's `partial + received`
        let mut rng = Rng(7);
        for _ in 0..10_000 {
            let (a, b) = (rng.spread(), rng.spread());
            assert_eq!(rank_tree_sum(&[a, b]).to_bits(), (a + b).to_bits());
            assert_eq!(rank_tree_sum(&[a, b]).to_bits(), (b + a).to_bits());
        }
    }

    /// **A feed-forward share is whole tiles of its gate and up products and whole steps of its
    /// down product**, for every group, and the head's rows are whole tiles. The figures the
    /// design note quotes for three, four and eight cards.
    #[test]
    fn feed_forward_and_head_shares_are_whole_tiles_and_steps() {
        for ranks in 1..=MAX_TENSOR_RANKS {
            for share in feed_forward_shares(FEED_FORWARD, MXFP4_TILE, ranks).unwrap() {
                assert!(
                    share.start.is_multiple_of(MXFP4_TILE)
                        && share.len().is_multiple_of(MXFP4_TILE)
                );
                assert!(
                    share.start.is_multiple_of(STEP_COLUMNS)
                        && share.len().is_multiple_of(STEP_COLUMNS)
                );
            }
            let tiles = floor_partition(VOCABULARY / MXFP4_TILE, ranks).unwrap();
            assert_eq!(tiles.last().unwrap().end * MXFP4_TILE, VOCABULARY);
        }
        let steps = |ranks| -> Vec<usize> {
            feed_forward_shares(FEED_FORWARD, MXFP4_TILE, ranks)
                .unwrap()
                .iter()
                .map(|share| share.len() / STEP_COLUMNS)
                .collect()
        };
        assert_eq!(steps(3), vec![22, 23, 23]);
        assert_eq!(steps(4), vec![17, 17, 17, 17]);
        assert_eq!(steps(8), vec![8, 9, 8, 9, 8, 9, 8, 9]);
        assert!(feed_forward_shares(FEED_FORWARD + 128, MXFP4_TILE, 2).is_err());
    }

    /// **Every value head is walked once, by one card, with the key head the program gives it**:
    /// within a run the program reads key head `key_shift + (head - first) mod key_heads`, which
    /// must be the model's `head mod key_heads`. Every share's output columns are whole steps of
    /// the output projection. Mutation caught: a run told of every key head after a shift, or a
    /// run that crosses the end of the key heads.
    #[test]
    fn every_value_head_is_walked_once_with_its_key_head() {
        for (value_heads, key_heads, state) in [
            (VALUE_HEADS, KEY_HEADS_RECURRENT, STATE),
            (32, 16, 128),
            (64, 16, 128),
            (40, 8, 256),
        ] {
            for ranks in 1..=MAX_TENSOR_RANKS {
                let Ok(shares) = recurrence_shares(value_heads, key_heads, state, ranks) else {
                    // fewer units than cards: refused by name, never a card without heads
                    assert!(value_heads * state / lcm(state, STEP_COLUMNS).unwrap() < ranks);
                    continue;
                };
                let mut walked = vec![0_usize; value_heads];
                for share in &shares {
                    assert!((share.len_of_columns(state)).is_multiple_of(STEP_COLUMNS));
                    let mut next = share.heads.start;
                    for run in &share.runs {
                        assert_eq!(run.first, next, "runs follow one another");
                        assert_eq!(run.key_shift + run.key_heads, key_heads);
                        let walked_run = &mut walked[run.first..run.first + run.heads];
                        for (offset, count) in walked_run.iter_mut().enumerate() {
                            let head = run.first + offset;
                            let program = run.key_shift + offset % run.key_heads;
                            assert_eq!(program, head % key_heads, "head {head} over {ranks}");
                            *count += 1;
                        }
                        next += run.heads;
                    }
                    assert_eq!(next, share.heads.end);
                }
                assert!(walked.iter().all(|count| *count == 1));
            }
        }
    }

    impl RecurrenceShare {
        fn len_of_columns(&self, state: usize) -> usize {
            self.heads.len() * state
        }
    }

    /// **Attention divides by query heads; a key head shared by two cards is held by both.** Every
    /// query head is attended once by a card that holds its key head; when the cards divide the
    /// key heads no key head is held twice. The replication the design note tabulates.
    #[test]
    fn attention_divides_by_query_heads_and_holds_the_key_heads_they_read() {
        for ranks in 1..=MAX_TENSOR_RANKS {
            let Ok(shares) = attention_shares(QUERY_HEADS, KEY_HEADS, ranks) else {
                // past one query head a card the attention has no unit for every card
                assert!(ranks > QUERY_HEADS);
                continue;
            };
            let group = QUERY_HEADS / KEY_HEADS;
            let mut attended = [0_usize; QUERY_HEADS];
            for share in &shares {
                for head in share.query.clone() {
                    assert!(share.key.contains(&(head / group)));
                    attended[head] += 1;
                }
            }
            assert!(attended.iter().all(|count| *count == 1));
            let holders = key_head_holders(&shares, KEY_HEADS);
            if KEY_HEADS.is_multiple_of(ranks) {
                assert!(
                    holders.iter().all(|count| *count == 1),
                    "{ranks}: {holders:?}"
                );
            }
        }
        let keys = |ranks| -> Vec<usize> {
            attention_shares(QUERY_HEADS, KEY_HEADS, ranks)
                .unwrap()
                .iter()
                .map(|share| share.key.len())
                .collect()
        };
        assert_eq!(keys(3), vec![2, 2, 2]);
        assert_eq!(keys(4), vec![1, 1, 1, 1]);
        assert_eq!(keys(5), vec![1, 2, 2, 2, 1]);
        assert_eq!(keys(6), vec![1, 2, 1, 1, 2, 1]);
        assert_eq!(keys(8), vec![1; 8]);
        // the total key-head caches the group holds, against one card's four (ADR-0049, O2)
        let caches = |ranks| -> usize {
            key_head_holders(
                &attention_shares(QUERY_HEADS, KEY_HEADS, ranks).unwrap(),
                KEY_HEADS,
            )
            .iter()
            .sum()
        };
        assert_eq!(
            [2, 3, 4, 5, 6, 7, 8, 12, 24].map(caches),
            [4, 6, 4, 8, 8, 9, 8, 12, 24]
        );
        assert_eq!(
            key_head_holders(
                &attention_shares(QUERY_HEADS, KEY_HEADS, 3).unwrap(),
                KEY_HEADS
            ),
            vec![1, 2, 2, 1]
        );
        assert!(attention_shares(QUERY_HEADS, 5, 2).is_err());
    }

    /// **Attention divides by key heads up to one a card** (ADR-0049 slice S24-7): every key head
    /// is held by exactly one card with every query head that reads it, shares differ by at most one
    /// key head, the pair's and four cards' shares are the query-head split's, and the busiest card
    /// never holds more key heads than under it. Past one key head a card the grid is named.
    /// Shares written out for Qwen 3.8 (24 over 4) and Bielik 7B (32 over 8).
    ///
    /// **Mutation caught:** a share cut over the query heads (three cards would cut key heads 1 and
    /// 2 in two and hold them twice), the query range taken from the key range without the group
    /// (a card would attend another card's heads), or the grid refusal dropped (a card of no key
    /// head would compute nothing and still meet every exchange).
    #[test]
    fn attention_divides_by_key_heads_without_holding_one_twice() {
        for (query_heads, key_heads) in [(QUERY_HEADS, KEY_HEADS), (32, 8), (16, 8), (64, 8)] {
            let group = query_heads / key_heads;
            for ranks in 1..=MAX_TENSOR_RANKS {
                let shares = match key_head_shares(query_heads, key_heads, ranks) {
                    Ok(shares) => shares,
                    Err(error) => {
                        assert!(ranks > key_heads, "{ranks} over {key_heads}");
                        assert_eq!(
                            error,
                            TensorParallelError::AttentionNeedsGrid { key_heads, ranks }
                        );
                        assert!(error.to_string().contains("S24-8"));
                        continue;
                    }
                };
                assert_eq!(shares.len(), ranks);
                let mut held = vec![0_usize; key_heads];
                let mut attended = vec![0_usize; query_heads];
                for share in &shares {
                    assert!(!share.key.is_empty());
                    assert_eq!(share.query, share.key.start * group..share.key.end * group);
                    for head in share.key.clone() {
                        held[head] += 1;
                    }
                    for head in share.query.clone() {
                        assert!(share.key.contains(&(head / group)));
                        attended[head] += 1;
                    }
                }
                assert!(held.iter().all(|count| *count == 1), "{ranks}: {held:?}");
                assert!(attended.iter().all(|count| *count == 1));
                let sizes: Vec<usize> = shares.iter().map(|share| share.key.len()).collect();
                assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1);
                if let Ok(queries) = attention_shares(query_heads, key_heads, ranks) {
                    let busiest = |shares: &[AttentionShare]| {
                        shares.iter().map(|share| share.key.len()).max().unwrap()
                    };
                    assert!(busiest(&shares) <= busiest(&queries), "{ranks}");
                    if key_heads.is_multiple_of(ranks) {
                        assert_eq!(shares, queries, "{ranks} divides the key heads");
                    }
                }
            }
        }
        let keys = |query_heads, key_heads, ranks| -> Vec<(usize, usize)> {
            key_head_shares(query_heads, key_heads, ranks)
                .unwrap()
                .iter()
                .map(|share| (share.key.len(), share.query.len()))
                .collect()
        };
        assert_eq!(keys(24, 4, 2), vec![(2, 12), (2, 12)]);
        assert_eq!(keys(24, 4, 3), vec![(1, 6), (1, 6), (2, 12)]);
        assert_eq!(keys(24, 4, 4), vec![(1, 6); 4]);
        assert_eq!(keys(32, 8, 3), vec![(2, 8), (3, 12), (3, 12)]);
        assert_eq!(keys(32, 8, 5), vec![(1, 4), (2, 8), (1, 4), (2, 8), (2, 8)]);
        assert_eq!(keys(32, 8, 8), vec![(1, 4); 8]);
        assert!(key_head_shares(24, 5, 2).is_err());
    }

    /// **The rank tree's shapes**, written out: what every kernel that adds the partials must add.
    #[test]
    fn the_rank_tree_has_the_shapes_the_rule_names() {
        let mut rng = Rng(11);
        for _ in 0..10_000 {
            let v: Vec<f32> = (0..8).map(|_| rng.spread()).collect();
            assert_eq!(rank_tree_sum(&v[..1]).to_bits(), v[0].to_bits());
            assert_eq!(
                rank_tree_sum(&v[..3]).to_bits(),
                ((v[0] + v[1]) + v[2]).to_bits()
            );
            assert_eq!(
                rank_tree_sum(&v[..4]).to_bits(),
                ((v[0] + v[1]) + (v[2] + v[3])).to_bits()
            );
            assert_eq!(
                rank_tree_sum(&v[..5]).to_bits(),
                (((v[0] + v[1]) + v[2]) + (v[3] + v[4])).to_bits()
            );
            assert_eq!(
                rank_tree_sum(&v).to_bits(),
                (((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]))).to_bits()
            );
        }
    }

    /// Runs a plan of [`rank_tree_adds`] over `leaves` the way a device runs it: one add after
    /// another, each into a slot of its own.
    fn run_adds(adds: &[TreeAdd], leaves: &[f32]) -> f32 {
        let mut nodes: Vec<f32> = Vec::with_capacity(adds.len());
        let read = |operand: TreeOperand, nodes: &[f32]| match operand {
            TreeOperand::Leaf(rank) => leaves[rank],
            TreeOperand::Node(index) => nodes[index],
        };
        for add in adds {
            let value = read(add.left, &nodes) + read(add.right, &nodes);
            nodes.push(value);
        }
        nodes.last().copied().unwrap_or(leaves[0])
    }

    /// **The device's plan of adds is rule 2, bit for bit**, for every group of 1 to 64 cards: run
    /// one add after another it answers [`rank_tree_sum`]; it has `N − 1` adds, each operand a leaf
    /// or an earlier add, every leaf read exactly once; and the shapes written out by hand for two
    /// to five cards.
    ///
    /// **Mutation caught:** the split at the lower middle (five cards would add `(p0 + p1) +
    /// ((p2 + p3) + p4)`), the operands swapped, or a node read before it is written.
    #[test]
    fn the_device_plan_of_adds_is_the_rank_tree() {
        use TreeOperand::{Leaf, Node};
        let add = |left, right| TreeAdd { left, right };
        assert!(rank_tree_adds(1).unwrap().is_empty());
        assert_eq!(rank_tree_adds(2).unwrap(), [add(Leaf(0), Leaf(1))]);
        assert_eq!(
            rank_tree_adds(3).unwrap(),
            [add(Leaf(0), Leaf(1)), add(Node(0), Leaf(2))]
        );
        assert_eq!(
            rank_tree_adds(4).unwrap(),
            [
                add(Leaf(0), Leaf(1)),
                add(Leaf(2), Leaf(3)),
                add(Node(0), Node(1))
            ]
        );
        assert_eq!(
            rank_tree_adds(5).unwrap(),
            [
                add(Leaf(0), Leaf(1)),
                add(Node(0), Leaf(2)),
                add(Leaf(3), Leaf(4)),
                add(Node(1), Node(2))
            ]
        );
        assert!(rank_tree_adds(0).is_err());
        assert!(rank_tree_adds(MAX_TENSOR_RANKS + 1).is_err());
        let mut rng = Rng(23);
        for ranks in 1..=MAX_TENSOR_RANKS {
            let adds = rank_tree_adds(ranks).unwrap();
            assert_eq!(adds.len(), ranks - 1);
            let mut seen = vec![0_usize; ranks];
            for (index, add) in adds.iter().enumerate() {
                for operand in [add.left, add.right] {
                    match operand {
                        Leaf(rank) => seen[rank] += 1,
                        Node(earlier) => assert!(earlier < index, "{ranks}: node read early"),
                    }
                }
            }
            assert!(
                ranks == 1 || seen.iter().all(|count| *count == 1),
                "{ranks}"
            );
            for _ in 0..200 {
                let leaves: Vec<f32> = (0..ranks).map(|_| rng.spread()).collect();
                assert_eq!(
                    run_adds(&adds, &leaves).to_bits(),
                    rank_tree_sum(&leaves).to_bits(),
                    "{ranks} cards"
                );
            }
        }
    }

    /// The per-step contributions of `elements` output elements of a contraction of `steps`.
    fn contributions(rng: &mut Rng, elements: usize, steps: usize) -> Vec<Vec<f32>> {
        (0..elements)
            .map(|_| (0..steps).map(|_| rng.spread()).collect())
            .collect()
    }

    /// **Rule 3: at canonical depth `d` the groups of 1, 2, 4, .. 2^d cards answer the same bits**,
    /// over contractions whose steps leave remainders (Qwen 3.8's `ffn_down` of 68 steps and
    /// `ssm_out` of 24, and odd counts). Mutation caught: a card's leaves cut over its own share
    /// rather than at the global bounds, or the ranks combined left to right.
    #[test]
    fn a_canonical_depth_makes_its_power_of_two_groups_answer_one_cards_bits() {
        let mut rng = Rng(23);
        for steps in [68, 24, 37, 17, 8] {
            for element in contributions(&mut rng, 200, steps) {
                for depth in 0..=5_u32 {
                    let one = group_contraction(&element, 1, depth).unwrap();
                    for ranks in [2, 4, 8, 16, 32] {
                        if depth_aligned(ranks, depth) && ranks <= steps {
                            let group = group_contraction(&element, ranks, depth).unwrap();
                            assert_eq!(group.to_bits(), one.to_bits(), "{steps} {depth} {ranks}");
                        }
                    }
                }
            }
        }
    }

    /// **The pieces each card sums are the canonical leaves it holds, as an aligned subtree, and a
    /// share that is not one is a single piece** (ADR-0049 slice S24-3). Mutation caught: leaves
    /// cut over a card's own share rather than at the global bounds, a run of leaves that is not
    /// aligned taken as a subtree (`[17, 51)` of 68 steps holds leaves 2 to 5, not one subtree), a
    /// contraction shorter than its leaves cut into empty pieces.
    #[test]
    fn a_card_sums_the_canonical_leaves_it_holds_as_one_subtree() {
        let pieces = |steps, share: Range<usize>| canonical_pieces(steps, &share, 3).unwrap();
        assert_eq!(pieces(68, 0..68), [8, 9, 8, 9, 8, 9, 8, 9]);
        assert_eq!(pieces(68, 0..34), [8, 9, 8, 9]);
        assert_eq!(pieces(68, 34..68), [8, 9, 8, 9]);
        assert_eq!(pieces(68, 17..34), [8, 9]);
        assert_eq!(pieces(68, 59..68), [9]);
        assert_eq!(pieces(68, 17..51), [34]);
        assert_eq!(pieces(68, 0..22), [22]);
        assert_eq!(pieces(24, 0..24), [3; 8]);
        // Qwen 3.8's attention output over three cards' key heads (1, 1, 2 of 4): every share a
        // subtree
        assert_eq!(pieces(24, 0..6), [3, 3]);
        assert_eq!(pieces(24, 12..24), [3, 3, 3, 3]);
        // five steps: depth two, so no leaf is empty
        assert_eq!(pieces(5, 0..5), [1, 1, 1, 2]);
        assert_eq!(pieces(1, 0..1), [1]);
        assert_eq!(canonical_pieces(68, &(0..68), 1).unwrap(), [34, 34]);
        assert_eq!(canonical_pieces(68, &(0..68), 0).unwrap(), [68]);
        assert!(canonical_pieces(68, &(60..70), 3).is_err());
        assert!(canonical_pieces(68, &(5..5), 3).is_err());
    }

    /// **At the canonical depth three, one card and the groups of two, four and eight answer the
    /// same bits for every contraction, and every group from one card to 64 answers the same bits
    /// on every run** (ADR-0049 ruling O1, slice S24-3): over `ffn_down`'s 68 steps, the 24 of
    /// `ssm_out` and the attention output, a 5,120-column plane's 20, and other counts. One card's
    /// value is the explicit eight-leaf tree `((P0 + P1) + (P2 + P3)) + ((P4 + P5) + (P6 + P7))` of
    /// the leaves `floor(i·S/8)`, each summed from zero. Mutation caught: the tree combined left to
    /// right, a group of four cutting its leaves over its own share, the depth taken as two.
    #[test]
    fn at_depth_three_one_two_four_and_eight_cards_answer_one_cards_bits() {
        let mut rng = Rng(41);
        for steps in [68, 24, 20, 37, 17, 9, 8, 64, 100] {
            let bounds = leaf_bounds(steps, 8).unwrap();
            for element in contributions(&mut rng, 100, steps) {
                let one = group_contraction(&element, 1, CANONICAL_DEPTH).unwrap();
                let leaf = |i: usize| sequential(&element, bounds[i]..bounds[i + 1]);
                let tree = ((leaf(0) + leaf(1)) + (leaf(2) + leaf(3)))
                    + ((leaf(4) + leaf(5)) + (leaf(6) + leaf(7)));
                assert_eq!(one.to_bits(), tree.to_bits(), "{steps}");
                for ranks in 1..=steps.min(MAX_TENSOR_RANKS) {
                    let group = group_contraction(&element, ranks, CANONICAL_DEPTH).unwrap();
                    assert_eq!(
                        group.to_bits(),
                        group_contraction(&element, ranks, CANONICAL_DEPTH)
                            .unwrap()
                            .to_bits(),
                        "{steps} steps over {ranks}"
                    );
                    if [1, 2, 4, 8].contains(&ranks) {
                        assert_eq!(group.to_bits(), one.to_bits(), "{steps} steps over {ranks}");
                    }
                }
            }
        }
    }

    /// **Depth one is today's MXFP4 cut**: one card sums the steps before the middle and from it,
    /// then adds the two (`product::cut_sum`), which is the pair's sum.
    #[test]
    fn depth_one_is_the_cut_sum_one_card_runs_today() {
        let mut rng = Rng(5);
        for steps in [68, 24] {
            for element in contributions(&mut rng, 500, steps) {
                let middle = steps / 2;
                let cut = sequential(&element, 0..middle) + sequential(&element, middle..steps);
                assert_eq!(
                    group_contraction(&element, 1, 1).unwrap().to_bits(),
                    cut.to_bits()
                );
                assert_eq!(
                    group_contraction(&element, 2, 1).unwrap().to_bits(),
                    cut.to_bits()
                );
            }
        }
    }

    /// **A count the depth does not align answers its own bits, the same on every run, and in
    /// general not one card's**: three cards against one at depth one over `ffn_down`'s 68 steps
    /// differ in most elements, which is why the contract for those counts is per topology.
    #[test]
    fn three_cards_are_deterministic_but_not_one_cards_bits() {
        let mut rng = Rng(31);
        let elements = contributions(&mut rng, 2_000, 68);
        let mut differ = 0;
        for element in &elements {
            let three = group_contraction(element, 3, 1).unwrap();
            assert_eq!(
                group_contraction(element, 3, 1).unwrap().to_bits(),
                three.to_bits()
            );
            if three.to_bits() != group_contraction(element, 1, 1).unwrap().to_bits() {
                differ += 1;
            }
        }
        assert!(
            differ > elements.len() / 2,
            "{differ} of {} differ",
            elements.len()
        );
    }

    /// **Both algorithms give every card the rank-tree sum, bit for bit**, for every group and
    /// lengths that leave remainders; so a pass may change algorithm with its width and keep the
    /// row-exact rule. Mutation caught: an owner that adds its own slice first.
    #[test]
    fn one_shot_and_two_shot_give_every_card_the_same_bits() {
        let mut rng = Rng(41);
        for ranks in 1..=MAX_TENSOR_RANKS {
            // a whole hidden row up to eight cards; wider groups at lengths with remainders
            let widest = if ranks <= 8 { 5120 + 3 } else { 2 * ranks + 3 };
            for length in [1, 7, 16, 100, widest] {
                let partials: Vec<Vec<f32>> = (0..ranks)
                    .map(|_| (0..length).map(|_| rng.spread()).collect())
                    .collect();
                let one = all_reduce(&partials, ExchangeAlgorithm::OneShot).unwrap();
                let two = all_reduce(&partials, ExchangeAlgorithm::TwoShot).unwrap();
                for card in one.iter().chain(&two) {
                    for (element, value) in card.iter().enumerate() {
                        assert_eq!(
                            value.to_bits(),
                            element_tree_sum(&partials, element).to_bits()
                        );
                    }
                }
            }
        }
        // an owner that put its own partial first would differ from the rule at three cards
        let mut rng = Rng(43);
        let mut differ = 0;
        for _ in 0..1_000 {
            let p: Vec<f32> = (0..3).map(|_| rng.spread()).collect();
            if ((p[2] + p[0]) + p[1]).to_bits() != rank_tree_sum(&p).to_bits() {
                differ += 1;
            }
        }
        assert!(differ > 0);
    }

    /// **The compressed exchange keeps every card on the same bits** (each card decodes its own
    /// codes too) and stays within E4M3's rounding of each partial. The error grows with the
    /// number of partials, which is why each card count is its own lossy profile.
    #[test]
    fn the_compressed_exchange_is_symmetric_and_within_its_rounding() {
        let mut rng = Rng(53);
        for ranks in [1, 2, 3, 4, 5, 8, 16, 32] {
            // a whole hidden row up to eight cards, a few blocks of one beyond (the encoder's scan
            // is the test's cost, not the rule's)
            let width = if ranks <= 8 {
                HIDDEN
            } else {
                4 * E4M3_BLOCK + 3
            };
            let partials: Vec<Vec<f32>> = (0..ranks)
                .map(|_| (0..width).map(|_| rng.spread()).collect())
                .collect();
            let one = compressed_all_reduce(&partials, ExchangeAlgorithm::OneShot).unwrap();
            let two = compressed_all_reduce(&partials, ExchangeAlgorithm::TwoShot).unwrap();
            for card in one.iter().chain(&two) {
                assert_eq!(card, &one[0]);
            }
            for partial in &partials {
                let (codes, scales) = e4m3_encode(partial);
                let decoded = e4m3_decode(&codes, &scales);
                for (at, (x, y)) in partial.iter().zip(&decoded).enumerate() {
                    let scale = scales[at / E4M3_BLOCK];
                    let bound = x.abs() / 16.0 * (1.0 + 1e-5) + scale * 2.0_f32.powi(-9);
                    assert!((x - y).abs() <= bound, "{x} -> {y} under {scale}");
                }
            }
        }
        assert_eq!(e4m3_code(448.0), 126);
        assert_eq!(e4m3_code(1000.0), 126);
        assert_eq!(e4m3_value(126), 448.0);
        assert_eq!(e4m3_code(-1.0), 0x80 | 56);
    }

    /// **A queue waits on its peers with one barrier-AND packet up to six cards** and chains a
    /// second from seven: five dependency signals a packet.
    #[test]
    fn a_gate_on_more_than_five_peers_takes_a_second_packet() {
        assert_eq!(gate_packets(1), 1);
        assert_eq!(gate_packets(5), 1);
        assert_eq!(gate_packets(6), 2);
        assert_eq!(gate_packets(7), 2);
        assert_eq!(gate_packets(31), 7);
    }

    /// **The prediction's formula reproduces the pair's measured exchange**, and fed the pair's link
    /// it picks one-shot for small partials and two-shot for wide ones. A check of the formula, not
    /// a claim about any group larger than the pair.
    #[test]
    fn the_prediction_matches_the_pair_and_chooses_by_size() {
        let link = MEASURED_PAIR_LINK;
        let eight_rows = 8 * HIDDEN * 4;
        let pair = link.cost_us(ExchangeAlgorithm::OneShot, 2, eight_rows);
        assert!(
            (pair - 18.3).abs() < 2.0,
            "the pair measured 18.3 us, the model {pair}"
        );
        for ranks in 2..=4 {
            assert_eq!(link.choose(ranks, eight_rows), ExchangeAlgorithm::OneShot);
        }
        assert_eq!(link.choose(8, 32 * HIDDEN * 4), ExchangeAlgorithm::TwoShot);
        for ranks in 3..=MAX_TENSOR_RANKS {
            assert_eq!(
                link.choose(ranks, 256 * HIDDEN * 4),
                ExchangeAlgorithm::TwoShot
            );
        }
        assert_eq!(link.choose(2, 256 * HIDDEN * 4), ExchangeAlgorithm::OneShot);
        assert_eq!(link.cost_us(ExchangeAlgorithm::TwoShot, 1, eight_rows), 0.0);
    }

    /// **Per-card cache bytes a position, the figure that decides the context that fits**
    /// (ADR-0049 decision 2): Qwen 3.8's 16 attention layers, 4 key heads of 256. One card holds
    /// 64 KiB a position in half precision; the query-head layout holds 1/2, 1/2, 1/4, 1/4 of it at
    /// 2, 3, 4, 8 cards and nothing past 24; the grid holds exactly `1/N` at every count, and the
    /// grid's cards together hold one card's bytes (no key head and no position twice).
    #[test]
    fn the_grid_holds_one_nth_of_the_cache_a_card_and_query_heads_do_not() {
        let one = 2.0 * 16.0 * 4.0 * 256.0 * 2.0;
        let query = |ranks| {
            kv_bytes_per_position(
                24,
                4,
                256,
                16,
                ranks,
                AttentionLayout::QueryHeads,
                f16_row_bytes,
            )
        };
        let grid = |ranks| {
            let layout = grid_layout(4, ranks).unwrap();
            kv_bytes_per_position(24, 4, 256, 16, ranks, layout, f16_row_bytes).unwrap()
        };
        assert_eq!(query(1), Some(one));
        assert_eq!(
            [2, 3, 4, 8].map(|ranks| query(ranks).unwrap() / one),
            [0.5, 0.5, 0.25, 0.25]
        );
        assert_eq!(query(25), None);
        for ranks in 1..=MAX_TENSOR_RANKS {
            assert!((grid(ranks) * ranks as f64 - one).abs() < 1e-6, "{ranks}");
            if let Some(query) = query(ranks) {
                assert!(grid(ranks) <= query);
            }
        }
        assert_eq!(
            grid_layout(4, 6).unwrap(),
            AttentionLayout::Grid {
                key_groups: 2,
                slices: 3
            }
        );
        assert_eq!(
            grid_layout(4, 3).unwrap(),
            AttentionLayout::Grid {
                key_groups: 1,
                slices: 3
            }
        );
        assert_eq!(
            grid_layout(4, 8).unwrap(),
            AttentionLayout::Grid {
                key_groups: 4,
                slices: 2
            }
        );
        // the FP8 cache: 1,040 bytes a 1,024-element row, 0.508 of the half-precision one (S14)
        let fp8 = kv_bytes_per_position(
            24,
            4,
            256,
            16,
            1,
            AttentionLayout::QueryHeads,
            fp8_row_bytes(256),
        );
        assert_eq!(fp8, Some(2.0 * 16.0 * 1040.0));
    }

    /// **One tensor group's width is bounded by the model, not by the machine**: Qwen 3.8 gives 68
    /// feed-forward units, 24 recurrent units and 24 query heads, so a group of 25 or more cards has
    /// no recurrent or attention unit for every card and is refused by name. Devices past that are
    /// the planner's to compose as pipeline stages or replicas (ADR-0049 decision 9).
    #[test]
    fn a_tensor_group_wider_than_the_models_units_is_refused() {
        for ranks in [24, 32] {
            let fits = ranks <= 24;
            assert_eq!(
                recurrence_shares(VALUE_HEADS, KEY_HEADS_RECURRENT, STATE, ranks).is_ok(),
                fits
            );
            assert_eq!(
                attention_shares(QUERY_HEADS, KEY_HEADS, ranks).is_ok(),
                fits
            );
            assert!(feed_forward_shares(FEED_FORWARD, MXFP4_TILE, ranks).is_ok());
        }
        assert!(feed_forward_shares(FEED_FORWARD, MXFP4_TILE, 69).is_err());
    }

    /// **The group's pool is the least any card holds at its own block's cost**: three cards that
    /// each cache two of four key heads, one with less room.
    #[test]
    fn the_pool_is_the_least_any_card_holds() {
        let block = 16 * 2 * 256 * 2 * 2; // 16 positions, two key heads, key and value, f16
        assert_eq!(
            group_pool_blocks(&[30 << 30, 20 << 30, 30 << 30], &[block, block, block]),
            (20 << 30) / block
        );
        // five cards: one key head on the end cards, two on the others
        assert_eq!(
            group_pool_blocks(&[10 << 30; 5], &[block / 2, block, block, block, block / 2]),
            (10 << 30) / block
        );
        assert_eq!(group_pool_blocks(&[], &[]), 0);
    }

    // ---- property tests over every group of 1 to 64 cards (S24-1) -------------------------

    /// **Every share is exactly the floor formula**, for every group and unit counts that leave
    /// every remainder, including counts no group divides (primes, `N·k ± 1`): what a backend's
    /// own split function is compared with, value for value.
    #[test]
    fn every_share_is_the_floor_formula_for_every_group() {
        let mut rng = Rng(97);
        for ranks in 1..=MAX_TENSOR_RANKS {
            let mut counts = vec![
                ranks,
                ranks + 1,
                2 * ranks - 1,
                2 * ranks + 1,
                68,
                1940,
                997,
            ];
            counts.extend((0..8).map(|_| ranks + (rng.next() % 5000) as usize));
            for units in counts.into_iter().filter(|units| *units >= ranks) {
                let shares = floor_partition(units, ranks).unwrap();
                for (rank, share) in shares.iter().enumerate() {
                    assert_eq!(share.start, rank * units / ranks, "{units} over {ranks}");
                    assert_eq!(
                        share.end,
                        (rank + 1) * units / ranks,
                        "{units} over {ranks}"
                    );
                }
                let sizes: Vec<usize> = shares.iter().map(ExactSizeIterator::len).collect();
                assert_eq!(sizes.iter().sum::<usize>(), units);
                assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1);
            }
            // an exchange narrower than its group leaves empty slices, never a missing element
            for length in [0, 1, ranks.saturating_sub(1), ranks, 3 * ranks + 2] {
                let slices = exchange_slices(length, ranks).unwrap();
                assert_eq!(slices.len(), ranks);
                assert_eq!(slices.last().unwrap().end, length);
                for pair in slices.windows(2) {
                    assert_eq!(pair[0].end, pair[1].start);
                }
            }
        }
        assert!(exchange_slices(4, 0).is_err());
        assert!(exchange_slices(4, MAX_TENSOR_RANKS + 1).is_err());
    }

    /// **Row-tile shares cover the rows once in whole tiles, the last clipped**, for every group
    /// and row counts that are and are not whole tiles; the vocabulary head's 1,940 tiles split as
    /// the design note tabulates.
    #[test]
    fn row_tile_shares_cover_the_rows_once_in_whole_tiles() {
        for ranks in 1..=MAX_TENSOR_RANKS {
            for rows in [
                VOCABULARY,
                VOCABULARY + 17,
                128 * ranks,
                128 * ranks + 1,
                7_777,
            ] {
                let Ok(shares) = row_tile_shares(rows, MXFP4_TILE, ranks) else {
                    assert!(rows.div_ceil(MXFP4_TILE) < ranks);
                    continue;
                };
                assert_eq!(shares.first().unwrap().start, 0);
                assert_eq!(shares.last().unwrap().end, rows);
                for pair in shares.windows(2) {
                    assert_eq!(pair[0].end, pair[1].start);
                    assert!(pair[0].start.is_multiple_of(MXFP4_TILE));
                    assert!(pair[0].len().is_multiple_of(MXFP4_TILE));
                }
            }
        }
        let tiles = |ranks| -> Vec<usize> {
            row_tile_shares(VOCABULARY, MXFP4_TILE, ranks)
                .unwrap()
                .iter()
                .map(|share| share.len() / MXFP4_TILE)
                .collect()
        };
        assert_eq!(tiles(3), vec![646, 647, 647]);
        assert_eq!(tiles(4), vec![485; 4]);
        assert_eq!(tiles(8), vec![242, 243, 242, 243, 242, 243, 242, 243]);
        assert!(row_tile_shares(0, MXFP4_TILE, 1).is_err());
        assert!(row_tile_shares(100, 0, 1).is_err());
    }

    /// **A group's contraction shards add to the whole product, and two cards hold today's
    /// halves**: the `1/N` shard bytes a host reserves for each rank, over `ffn_down`'s 68 steps
    /// and `ssm_out`'s 24.
    #[test]
    fn contraction_shards_add_to_the_whole_product() {
        for (steps, bytes) in [(68_usize, 68 * 5120 * 128_u64), (24, 24 * 5120 * 128)] {
            for ranks in 1..=steps.min(MAX_TENSOR_RANKS) {
                let total: u64 = floor_partition(steps, ranks)
                    .unwrap()
                    .iter()
                    .map(|share| contraction_shard_bytes(bytes, steps, share).unwrap())
                    .sum();
                assert_eq!(total, bytes, "{steps} steps over {ranks}");
            }
            let halves = floor_partition(steps, 2).unwrap();
            assert_eq!(
                contraction_shard_bytes(bytes, steps, &halves[0]).unwrap(),
                bytes / 2
            );
        }
        assert!(contraction_shard_bytes(100, 3, &(0..1)).is_err());
        assert!(contraction_shard_bytes(96, 3, &(2..4)).is_err());
        assert!(contraction_shard_bytes(96, 0, &(0..0)).is_err());
    }

    /// **A model's widest tensor group is its fewest units**: Qwen 3.8's 24 recurrent units bound
    /// it below its 68 feed-forward units; a model without recurrence is bounded by its
    /// feed-forward, and nothing past `MAX_TENSOR_RANKS`.
    #[test]
    fn the_widest_group_is_the_fewest_units() {
        let qwen = TensorUnits {
            feed_forward: FEED_FORWARD / STEP_COLUMNS,
            recurrent: VALUE_HEADS / 2,
            query_heads: QUERY_HEADS,
            key_heads: KEY_HEADS,
        };
        assert_eq!(qwen.max_degree(), 24);
        let dense = TensorUnits {
            recurrent: 0,
            ..qwen
        };
        assert_eq!(dense.max_degree(), MAX_TENSOR_RANKS);
        let small = TensorUnits {
            feed_forward: 12,
            recurrent: 0,
            ..qwen
        };
        assert_eq!(small.max_degree(), 12);
        // every degree up to the bound partitions every split dimension
        for ranks in 1..=qwen.max_degree() {
            assert!(feed_forward_shares(FEED_FORWARD, MXFP4_TILE, ranks).is_ok());
            assert!(recurrence_shares(VALUE_HEADS, KEY_HEADS_RECURRENT, STATE, ranks).is_ok());
            assert!(grid_shares(QUERY_HEADS, KEY_HEADS, ranks).is_ok());
        }
    }

    /// **Attention by query heads covers every query head once with its key head, for every
    /// group and several shapes**, including key-head counts the groups do not divide.
    #[test]
    fn query_head_attention_covers_every_shape_and_group() {
        for (query_heads, key_heads) in [(24, 4), (32, 8), (16, 16), (40, 8), (64, 4), (28, 4)] {
            let group = query_heads / key_heads;
            for ranks in 1..=MAX_TENSOR_RANKS {
                let Ok(shares) = attention_shares(query_heads, key_heads, ranks) else {
                    assert!(ranks > query_heads);
                    continue;
                };
                let mut attended = vec![0_usize; query_heads];
                for share in &shares {
                    assert!(!share.key.is_empty() && share.key.end <= key_heads);
                    for head in share.query.clone() {
                        assert!(share.key.contains(&(head / group)));
                        attended[head] += 1;
                    }
                }
                assert!(attended.iter().all(|count| *count == 1));
                if key_heads.is_multiple_of(ranks) {
                    assert!(key_head_holders(&shares, key_heads).iter().all(|c| *c == 1));
                }
            }
        }
    }

    /// **The grid holds every key head and every cache block exactly once a group, and every
    /// card the same share within one block**, for every group of 1 to 64 cards and several
    /// shapes; with `s = 1` it is the query-head layout without duplication (S13 at two cards).
    /// Mutation caught: a slice of `block / slices`, or key groups taken by `rank mod g`.
    #[test]
    fn the_grid_holds_every_key_head_and_block_once() {
        for (query_heads, key_heads) in [(24, 4), (32, 8), (16, 16), (40, 8), (64, 4), (12, 3)] {
            let group = query_heads / key_heads;
            for ranks in 1..=MAX_TENSOR_RANKS {
                let shares = grid_shares(query_heads, key_heads, ranks).unwrap();
                let AttentionLayout::Grid { key_groups, slices } =
                    grid_layout(key_heads, ranks).unwrap()
                else {
                    unreachable!("grid_layout answers a grid")
                };
                assert_eq!(key_groups * slices, ranks);
                assert_eq!(key_groups, gcd(key_heads, ranks));
                for blocks in [0, 1, slices, 3 * slices + 1, 257] {
                    // (key head, block) -> holders
                    let mut held = vec![vec![0_usize; blocks]; key_heads];
                    for (rank, share) in shares.iter().enumerate() {
                        assert_eq!(share.slices, slices);
                        assert!(grid_group_ranks(share.key_group, slices).contains(&rank));
                        assert_eq!(share.query, share.key.start * group..share.key.end * group);
                        for head in share.key.clone() {
                            for (block, holders) in held[head].iter_mut().enumerate() {
                                if block_slice(block, slices) == share.slice {
                                    *holders += 1;
                                }
                            }
                        }
                        let count = slice_blocks(blocks, share.slice, slices);
                        let expected = (0..blocks)
                            .filter(|block| block_slice(*block, slices) == share.slice)
                            .count();
                        assert_eq!(count, expected, "{blocks} blocks, slice {}", share.slice);
                        assert!(count.abs_diff(blocks / slices) <= 1);
                    }
                    assert!(held.iter().flatten().all(|holders| *holders == 1));
                }
                if slices == 1 {
                    let query = attention_shares(query_heads, key_heads, ranks).unwrap();
                    for (grid, by_query) in shares.iter().zip(&query) {
                        assert_eq!(grid.query, by_query.query);
                        assert_eq!(grid.key, by_query.key);
                    }
                }
            }
        }
        assert_eq!(
            grid_layout(4, 2).unwrap(),
            AttentionLayout::Grid {
                key_groups: 2,
                slices: 1
            }
        );
        assert_eq!(AttentionLayout::QueryHeads.label(), "query-heads");
        assert_eq!(grid_layout(4, 6).unwrap().label(), "grid-2x3");
        assert!(grid_shares(25, 4, 2).is_err());
    }

    /// **The rank tree is the same for every group size the property tests reach**, against an
    /// independent left-to-right description of the balanced tree (a stack of pairwise merges by
    /// level would differ at non-powers of two, which is the point of naming the upper-middle
    /// split): rank `r`'s value enters at its own leaf.
    #[test]
    fn the_rank_tree_puts_each_rank_at_its_own_leaf() {
        let mut rng = Rng(101);
        for ranks in 1..=MAX_TENSOR_RANKS {
            let values: Vec<f32> = (0..ranks).map(|_| rng.spread()).collect();
            let tree = rank_tree_sum(&values);
            // swapping two ranks' partials changes the sum's bits for some input (order matters),
            // but the tree of the same values in the same order never changes
            assert_eq!(rank_tree_sum(&values).to_bits(), tree.to_bits());
            let two_halves = if ranks > 1 {
                let (low, high) = values.split_at(ranks.div_ceil(2));
                rank_tree_sum(low) + rank_tree_sum(high)
            } else {
                values[0]
            };
            assert_eq!(two_halves.to_bits(), tree.to_bits());
        }
    }

    /// **The encoder's scale is the kernel's** (ADR-0049 S24-9, measured on the card): the block's
    /// largest magnitude, floored, times the single nearest `1/448` — never `max/448` — and its
    /// largest value lands on the largest code. Mutation caught: the division, which answers
    /// another last bit for the block found here, and a missing floor, under which a block of
    /// zeros scaled by zero.
    #[test]
    fn the_exchange_scale_is_the_kernels_product_by_the_rounded_reciprocal() {
        let top = (1..10_000)
            .map(|i| i as f32 * 0.37)
            .find(|top| (top / 448.0).to_bits() != (top * (1.0f32 / 448.0)).to_bits())
            .unwrap();
        let mut block = [0.25_f32; 16];
        block[5] = -top;
        block[9] = top * 0.5;
        let (codes, scales) = e4m3_encode(&block);
        assert_eq!(scales[0].to_bits(), (top * (1.0f32 / 448.0)).to_bits());
        assert_ne!(scales[0].to_bits(), (top / 448.0).to_bits());
        assert_eq!(codes[5], 0x80 | 126);
        let (codes, scales) = e4m3_encode(&[0.0; 16]);
        assert_eq!(
            scales[0].to_bits(),
            (EXCHANGE_SCALE_FLOOR * (1.0f32 / 448.0)).to_bits()
        );
        assert!(scales[0] > 0.0 && (1.0 / scales[0]).is_finite());
        assert!(codes.iter().all(|code| *code == 0));
        assert!(
            e4m3_decode(&codes, &scales)
                .iter()
                .all(|value| *value == 0.0)
        );
    }

    /// **A value that is not finite stays not finite through the E4M3 codes** (review M1): NaN
    /// and both infinities make their whole block decode to NaN, so the receiver's non-finite
    /// refusal fires as for the exact exchange; the other blocks are unaffected. Mutation caught:
    /// the clamp to 448 (`NaN.min(448)` is 448) and a `max` fold that skips NaN.
    #[test]
    fn a_non_finite_value_stays_non_finite_through_the_codes() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut partial: Vec<f32> = (0..40).map(|i| i as f32 - 20.0).collect();
            partial[17] = bad;
            let (codes, scales) = e4m3_encode(&partial);
            assert!(scales[1].is_nan(), "{bad}");
            let decoded = e4m3_decode(&codes, &scales);
            assert!(decoded[16..32].iter().all(|x| x.is_nan()), "{bad}");
            assert!(
                decoded[..16]
                    .iter()
                    .chain(&decoded[32..])
                    .all(|x| x.is_finite())
            );
        }
    }

    /// **E4M3 codes round to nearest with ties to the even code** (review L11): halfway between
    /// codes 56 (1.0) and 57 (1.125) goes to 56, halfway between 57 and 58 (1.25) goes to 58, and
    /// the same in the subnormal range (codes 1 and 2, and 2 and 3).
    #[test]
    fn e4m3_ties_go_to_the_even_code() {
        assert_eq!(e4m3_value(56), 1.0);
        assert_eq!(e4m3_value(57), 1.125);
        assert_eq!(e4m3_value(58), 1.25);
        assert_eq!(e4m3_code(1.0625), 56);
        assert_eq!(e4m3_code(1.1875), 58);
        assert_eq!(e4m3_code(-1.0625), 0x80 | 56);
        let (one, two, three) = (e4m3_value(1), e4m3_value(2), e4m3_value(3));
        assert_eq!(e4m3_code((one + two) / 2.0), 2);
        assert_eq!(e4m3_code((two + three) / 2.0), 2);
        // not a tie: the nearer code, odd or even
        assert_eq!(e4m3_code(1.1), 57);
    }

    /// **Hostile arguments are typed refusals, never a panic, an overflow or an abort** (review
    /// L10): a cut of no leaves or of more than `2^MAX_CANONICAL_DEPTH`, a depth past the bound, a
    /// split unit whose least common multiple overflows, a cache row whose elements overflow.
    #[test]
    fn hostile_arguments_are_refused_by_type() {
        assert!(leaf_bounds(68, 0).is_err());
        assert!(leaf_bounds(68, usize::MAX).is_err());
        assert!(leaf_bounds(usize::MAX, 8).is_err());
        assert_eq!(
            leaf_bounds(68, 8).unwrap(),
            vec![0, 8, 17, 25, 34, 42, 51, 59, 68]
        );
        assert!(!depth_aligned(2, 64));
        assert!(!depth_aligned(2, u32::MAX));
        assert!(depth_aligned(8, 3) && !depth_aligned(16, 3) && !depth_aligned(3, 3));
        assert!(rank_partial(&[1.0; 8], 2, 0, 200).is_err());
        assert!(group_contraction(&[1.0; 8], 2, u32::MAX).is_err());
        assert!(feed_forward_shares(usize::MAX, usize::MAX - 1, 2).is_err());
        assert!(recurrence_shares(48, 16, usize::MAX - 1, 2).is_err());
        assert!(row_tile_shares(usize::MAX, usize::MAX / 2, 2).is_ok());
        assert_eq!(
            kv_bytes_per_position(
                4,
                4,
                usize::MAX,
                1,
                1,
                AttentionLayout::QueryHeads,
                f16_row_bytes
            ),
            None
        );
        assert!(contraction_shard_bytes(u64::MAX, 1, &(0..1)).is_ok());
    }

    /// **Every card has a place for every group from one card to 64** (ADR-0049 slice S24-8), for
    /// Qwen 3.8 (24 heads of 256 over 4), Bielik 7B (32 of 128 over 8) and three other shapes: at
    /// most as many cards as key heads, the key-head shares (one slice, the card projects what it
    /// attends); past them the grid of `gcd(N, key heads)` key-head groups by `N / gcd` slices, where
    /// within a group every card caches the group's key heads, attends the group's query heads and
    /// projects a floor share of them in whole output units, no two cards of a group project the same
    /// head, and every query head is projected exactly once in the group. Every key head is cached
    /// by exactly the cards of its group, each block of positions by exactly one card of the group.
    ///
    /// **Mutation caught:** a grid of `N / key heads` slices (a remainder lost), slices not in rank
    /// order inside a group, a grid card projecting its whole group's heads (the rank tree would add
    /// each head `s` times), an output share that is not whole steps, or the key-head shares changed.
    #[test]
    fn every_group_has_an_attention_place_for_every_card() {
        for (query_heads, key_heads, head_dim) in [
            (24, 4, 256),
            (32, 8, 128),
            (16, 2, 128),
            (64, 8, 128),
            (40, 8, 128),
        ] {
            let unit = output_unit_heads(head_dim);
            for ranks in 1..=MAX_TENSOR_RANKS {
                let places = match attention_places(query_heads, key_heads, head_dim, ranks) {
                    Ok(places) => places,
                    // refused by name only where a key-head group's query heads are not whole
                    // output units (five heads of 128 a key head, grouped by one key head)
                    Err(TensorParallelError::NotWholeUnits {
                        what,
                        size,
                        unit: held,
                    }) => {
                        assert_eq!(what, "a key-head group's query heads");
                        assert!(ranks > key_heads && held == unit && !size.is_multiple_of(unit));
                        continue;
                    }
                    Err(error) => {
                        panic!("{query_heads}/{key_heads}/{head_dim} at {ranks}: {error}")
                    }
                };
                assert_eq!(places.len(), ranks);
                if ranks <= key_heads {
                    let shares = key_head_shares(query_heads, key_heads, ranks).unwrap();
                    for (place, share) in places.iter().zip(&shares) {
                        assert_eq!((&place.query, &place.key), (&share.query, &share.key));
                        assert_eq!(place.output, place.query);
                        assert_eq!(place.slices, 1);
                    }
                    continue;
                }
                let groups = gcd(ranks, key_heads);
                let slices = ranks / groups;
                let mut projected = vec![0_usize; query_heads];
                let mut cached = vec![0_usize; key_heads];
                for (rank, place) in places.iter().enumerate() {
                    assert_eq!(place.slices, slices, "{ranks}");
                    assert_eq!(place.slice, rank % slices);
                    assert_eq!(place.group, grid_group_ranks(rank / slices, slices));
                    assert_eq!(place.key.len(), key_heads / groups);
                    assert_eq!(
                        place.query,
                        place.key.start * (query_heads / key_heads)
                            ..place.key.end * (query_heads / key_heads)
                    );
                    assert!(place.query.start <= place.output.start);
                    assert!(place.output.end <= place.query.end);
                    assert!(place.output.len().is_multiple_of(unit));
                    assert!(
                        (place.output.len() * head_dim).is_multiple_of(STEP_COLUMNS),
                        "an output share of whole steps"
                    );
                    for head in place.output.clone() {
                        projected[head] += 1;
                    }
                    for head in place.key.clone() {
                        cached[head] += 1;
                    }
                }
                assert!(projected.iter().all(|count| *count == 1), "{ranks}");
                assert!(cached.iter().all(|count| *count == slices), "{ranks}");
                // the output shares of a group differ by at most one unit
                for group in places.chunks(slices) {
                    let sizes: Vec<usize> = group.iter().map(|place| place.output.len()).collect();
                    assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= unit);
                }
            }
        }
        // the layouts written out (Qwen 3.8): the grid's key-head groups and output shares
        let written = |ranks: usize| -> (usize, usize, Vec<usize>, Vec<usize>) {
            let places = attention_places(24, 4, 256, ranks).unwrap();
            (
                places.len() / places[0].slices,
                places[0].slices,
                places.iter().map(|place| place.key.len()).collect(),
                places.iter().map(|place| place.output.len()).collect(),
            )
        };
        assert_eq!(written(5), (1, 5, vec![4; 5], vec![4, 5, 5, 5, 5]));
        assert_eq!(written(6), (2, 3, vec![2; 6], vec![4; 6]));
        assert_eq!(written(7), (1, 7, vec![4; 7], vec![3, 3, 4, 3, 4, 3, 4]));
        assert_eq!(written(8), (4, 2, vec![1; 8], vec![3; 8]));
        assert_eq!(written(24), (4, 6, vec![1; 24], vec![1; 24]));
        // a slice with no unit to project: placed, with an empty output (the residency rule keeps
        // such a group's attention whole by name)
        assert_eq!(written(25).3.iter().filter(|heads| **heads == 0).count(), 1);
        // Bielik 7B (eight key heads of 128, output units of two heads), past its key heads
        let bielik = |ranks: usize| -> Vec<usize> {
            attention_places(32, 8, 128, ranks)
                .unwrap()
                .iter()
                .map(|place| place.output.len())
                .collect()
        };
        assert_eq!(output_unit_heads(128), 2);
        assert_eq!(output_unit_heads(256), 1);
        assert_eq!(bielik(9), vec![2, 4, 4, 4, 2, 4, 4, 4, 4]);
        assert_eq!(bielik(16), vec![2; 16]);
        assert_eq!(bielik(12), vec![2, 2, 4, 2, 2, 4, 2, 2, 4, 2, 2, 4]);
        // the diagnostic's grid: a pair as one key-head group of two slices
        let pair = grid_places(24, 4, 256, 2, 2).unwrap();
        assert_eq!(
            pair.iter()
                .map(|place| place.output.clone())
                .collect::<Vec<_>>(),
            [0..12, 12..24]
        );
        assert!(pair.iter().all(|place| place.key == (0..4)));
        assert!(grid_places(24, 4, 256, 3, 2).is_err());
        assert!(grid_places(24, 4, 256, 6, 1).is_err());
    }

    /// **A slice holds the positions of its blocks, in order**: walking positions one by one and
    /// counting those whose block is the slice's own is [`slice_positions`], for every slice count
    /// to eight and every reach to 1,000, and the slices together hold every position once.
    ///
    /// **Mutation caught:** the partial block counted on every slice or on none, the whole blocks
    /// counted from block one, or the slice's blocks taken as a contiguous range.
    #[test]
    fn a_slice_holds_the_positions_of_its_blocks_in_order() {
        for slices in 1..=8 {
            let mut counts = vec![0_usize; slices];
            for positions in 0..1_000 {
                let total: usize = (0..slices)
                    .map(|slice| slice_positions(positions, slice, slices))
                    .sum();
                assert_eq!(total, positions);
                for (slice, count) in counts.iter().enumerate() {
                    assert_eq!(slice_positions(positions, slice, slices), *count);
                }
                counts[block_slice(positions / GRID_BLOCK_POSITIONS, slices)] += 1;
            }
        }
        assert_eq!(slice_positions(37, 0, 3), 16);
        assert_eq!(slice_positions(37, 1, 3), 16);
        assert_eq!(slice_positions(37, 2, 3), 5);
        assert_eq!(slice_positions(49, 0, 3), 17);
    }
}
