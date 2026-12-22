// =============================================================================
// File: routed.rs
// Description: The class-5 routed record and its order (ADR-0068 amendment of 2026-12-08, decision 3 and 6; ADR-0066
//              §1): the router rule (an f32 softmax over every expert, the top k of the probabilities with ties to the
//              lower index, renormalised), the slot order of a pass (experts ascending, rows ascending inside an
//              expert), the work list's cut into groups of tokens, and the combine order (a row's experts ascending
//              from +0, then the shared expert's gated output). Every backend's route, group, grouped product and
//              combine kernels follow these host functions bit for bit.
// Example: let order = routed_order(&ids, 8, 256, 16)?; let y = combine(&order, &weights, &o, 2048, &shared, &gates)?;
// =============================================================================

//! **Written once for every backend** (the owner's word of 2026-12-08, relayed by the coordinator: a scheduling
//! decision is the planner's). A routed feed-forward of schedule class 5 computes, for a pass of `m` rows:
//!
//! 1. **The router.** Each row's `experts` logits ([`router_logits`]: an `f32` product summed in ascending input
//!    order from `+0`, every product and sum rounded, nothing fused), then [`route_row`]: the largest logit `mx`
//!    (a NaN is never larger), `e_i = f32(tenta_exp(f64(f32(l_i - mx))))`, `Z` their sum in ascending expert order
//!    from `+0`, `p_i = f32(e_i / Z)`; the top `k` of the `p_i` (a number above every NaN, a larger value first, the
//!    lower index on ties); the chosen in ascending expert order, `Zk` the sum of their `p` in that order from `+0`,
//!    and each weight `f32(p_i / Zk)`.
//! 2. **The slot order** ([`routed_order`]). The pass has `k m` slots, slot `row k + rank` the row's `rank`-th
//!    chosen expert (ascending). Sorted by expert ascending and, inside an expert, by row ascending (a counting sort,
//!    stable over the slots' own order): `order[s]` is the slot at sorted position `s`, `slot_of[row k + rank]` its
//!    position, `offsets[e]` an expert's first position (`offsets[experts]` the slots).
//! 3. **The work cut.** Each expert's positions in groups of `tokens` (a grouped product's token tile): the work list,
//!    experts ascending, each expert's groups ascending, an item `(expert, first position, count)`.
//! 4. **The combine** ([`combine_row`], [`combine`]). For each row and output channel, `y = +0`, then for each rank in
//!    ascending order (so experts ascending) `y = y + f32(w_rank * o[slot_of(row, rank)][c])`, then
//!    `y = y + f32(gate_row * shared[row][c])`: every product and sum rounded to `f32`, nothing fused.
//!
//! A slot's expert product depends on its own row and expert only, so any grouping of slots gives the same bits;
//! the combine fixes the one order that matters, so a row's output is its own alone and in any batch.

use tenta_numerics::tenta_exp;

/// The schedule class of a routed-stream model (profile kind 14, ADR-0068).
pub const ROUTED_STREAM_SCHEDULE_CLASS: u32 = 5;

/// **A class-5 layer's routed feed-forward**: the counts and widths the order and the combine read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedStreamRecord {
    /// Routed experts of the layer (Qwen4-35B-A3B: 256).
    pub experts: usize,
    /// Experts a row chooses (8).
    pub top_k: usize,
    /// The block input's width, the router's and the down product's (2,048).
    pub hidden: usize,
    /// One expert's width: the gate and up products' rows, the down product's inputs (512).
    pub width: usize,
}

impl RoutedStreamRecord {
    /// Qwen4-35B-A3B's routed block (ADR-0068 amendment of 2026-12-08).
    #[must_use]
    pub const fn qwen4_35b_a3b() -> Self {
        Self {
            experts: 256,
            top_k: 8,
            hidden: 2048,
            width: 512,
        }
    }

    /// The slots of a pass of `rows` rows.
    #[must_use]
    pub const fn slots(&self, rows: usize) -> usize {
        rows * self.top_k
    }

    /// The record is consistent: at least one expert chosen, no more than there are, widths not zero.
    #[must_use]
    pub const fn admissible(&self) -> bool {
        self.top_k >= 1 && self.top_k <= self.experts && self.hidden > 0 && self.width > 0
    }
}

/// Why a routed order or combine is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedRefusal {
    /// `top_k` or `experts` is zero, `top_k` above `experts`, or a token tile of zero.
    BadShape,
    /// The ids are not a whole number of rows of `top_k`.
    NotWholeRows,
    /// An id at or above the expert count.
    ExpertOutOfRange { slot: usize, expert: u32 },
    /// A row's ids are not strictly ascending (an expert chosen twice, or not in the router's order).
    NotAscending { row: usize },
    /// A buffer of another length than the shape gives.
    Length,
}

/// **A router's logits for one row**: `logits[e] = sum_j f32(router[e][j] * x[j])`, the products and the sums
/// rounded to `f32`, summed in ascending `j` from `+0` (`router` is `experts` rows of `x.len()`, expert after expert,
/// ggml's `ffn_gate_inp` layout). The shared expert's gate logit is the same product of its one row.
#[must_use]
pub fn router_logits(router: &[f32], x: &[f32]) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    router
        .chunks_exact(x.len())
        .map(|row| dot_ascending(row, x))
        .collect()
}

/// `sum_j f32(a[j] * b[j])` in ascending `j` from `+0`, nothing fused.
#[must_use]
pub fn dot_ascending(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0_f32, |sum, (w, v)| sum + w * v)
}

/// **One row's route**: its chosen experts in ascending index and their weights.
#[derive(Clone, Debug, PartialEq)]
pub struct RouterPick {
    pub experts: Vec<u32>,
    pub weights: Vec<f32>,
}

/// `a` ranks above `b` in the top-`k` selection: a number above every NaN, a larger value first, the lower index on
/// ties (`-0` and `+0` are equal).
#[must_use]
pub fn ranks_above(a: (usize, f32), b: (usize, f32)) -> bool {
    match (a.1.is_nan(), b.1.is_nan()) {
        (false, true) => true,
        (true, false) => false,
        (true, true) => a.0 < b.0,
        (false, false) => a.1 > b.1 || (a.1 == b.1 && a.0 < b.0),
    }
}

/// **The softmax over every expert** of the router rule: `mx` the largest logit (a NaN is never larger, `-inf` where
/// none is a number), `e_i = f32(tenta_exp(f64(f32(l_i - mx))))`, `Z` their sum in ascending index from `+0`, and
/// `p_i = f32(e_i / Z)`. Non-finite logits follow IEEE arithmetic.
#[must_use]
pub fn softmax_all(logits: &[f32]) -> Vec<f32> {
    let top = logits.iter().fold(
        f32::NEG_INFINITY,
        |held, &v| if v > held { v } else { held },
    );
    let exponentials: Vec<f32> = logits
        .iter()
        .map(|&v| tenta_exp(f64::from(v - top)) as f32)
        .collect();
    let total = exponentials.iter().fold(0.0_f32, |sum, &e| sum + e);
    exponentials.iter().map(|&e| e / total).collect()
}

/// **The router rule** (ADR-0066 §1 with `scoring = softmax`, `softmax_scope = all-experts`, `normalise_topk = true`,
/// scale 1; the family's, ADR-0068 amendment of 2026-12-08, decision 3): [`softmax_all`] of the logits, the top
/// `top_k` probabilities by [`ranks_above`], the chosen in ascending expert index, `Zk` the sum of their
/// probabilities in that order from `+0`, each weight `f32(p_i / Zk)`. A `top_k` above the logits' count chooses
/// them all.
#[must_use]
pub fn route_row(logits: &[f32], top_k: usize) -> RouterPick {
    let probabilities = softmax_all(logits);
    let mut chosen: Vec<(usize, f32)> = Vec::with_capacity(top_k + 1);
    for candidate in probabilities.iter().copied().enumerate() {
        let at = chosen
            .iter()
            .position(|held| ranks_above(candidate, *held))
            .unwrap_or(chosen.len());
        if at < top_k {
            chosen.insert(at, candidate);
            chosen.truncate(top_k);
        }
    }
    chosen.sort_by_key(|(index, _)| *index);
    let total = chosen.iter().fold(0.0_f32, |sum, (_, p)| sum + p);
    RouterPick {
        experts: chosen.iter().map(|(index, _)| *index as u32).collect(),
        weights: chosen.iter().map(|(_, p)| p / total).collect(),
    }
}

/// **One item of the work list**: `count` sorted positions from `first`, all of `expert`'s, at most a token tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertWork {
    pub expert: u32,
    pub first: u32,
    pub count: u32,
}

/// **A pass's routed order** ([`routed_order`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutedOrder {
    /// `order[s]`: the slot (`row * top_k + rank`) at sorted position `s`.
    pub order: Vec<u32>,
    /// `slot_of[row * top_k + rank]`: the slot's sorted position.
    pub slot_of: Vec<u32>,
    /// `offsets[e]`: expert `e`'s first sorted position; `offsets[experts]` is the slots.
    pub offsets: Vec<u32>,
    /// The work list: experts ascending, each expert's positions in groups of the token tile, ascending.
    pub work: Vec<ExpertWork>,
}

/// **The most work items a pass of `slots` slots over `experts` experts cut by `tokens` can give**:
/// `sum_e ceil(c_e / tokens) <= floor((slots + min(experts, slots) (tokens - 1)) / tokens)`. A grouped product is
/// launched over this many blocks, those past the list's own count leaving at once.
#[must_use]
pub const fn max_work_items(slots: usize, experts: usize, tokens: usize) -> usize {
    if tokens == 0 {
        return 0;
    }
    let busy = if experts < slots { experts } else { slots };
    (slots + busy * (tokens - 1)) / tokens
}

/// **The routed order of a pass** from its ids (`rows * top_k`, each row's chosen experts strictly ascending, as
/// [`route_row`] writes them): the counting sort by expert, rows ascending inside an expert, and the work list cut
/// into groups of `tokens` (a grouped product's token tile, `8 g` on NVIDIA).
///
/// # Errors
/// [`RoutedRefusal`] for a bad shape, ids not of whole rows, an id out of range, or a row not strictly ascending.
pub fn routed_order(
    ids: &[u32],
    top_k: usize,
    experts: usize,
    tokens: usize,
) -> Result<RoutedOrder, RoutedRefusal> {
    if top_k == 0 || experts == 0 || top_k > experts || tokens == 0 {
        return Err(RoutedRefusal::BadShape);
    }
    let tile = u32::try_from(tokens).map_err(|_| RoutedRefusal::BadShape)?;
    if u32::try_from(ids.len()).is_err() || u32::try_from(experts).is_err() {
        return Err(RoutedRefusal::BadShape);
    }
    if !ids.len().is_multiple_of(top_k) {
        return Err(RoutedRefusal::NotWholeRows);
    }
    let mut counts = vec![0u32; experts];
    for (row, chosen) in ids.chunks_exact(top_k).enumerate() {
        let mut last: Option<u32> = None;
        for (rank, &expert) in chosen.iter().enumerate() {
            let Some(count) = counts.get_mut(expert as usize) else {
                return Err(RoutedRefusal::ExpertOutOfRange {
                    slot: row * top_k + rank,
                    expert,
                });
            };
            if last.is_some_and(|held| held >= expert) {
                return Err(RoutedRefusal::NotAscending { row });
            }
            last = Some(expert);
            *count += 1;
        }
    }
    let mut offsets = Vec::with_capacity(experts + 1);
    let mut running = 0u32;
    for &count in &counts {
        offsets.push(running);
        running += count;
    }
    offsets.push(running);
    // the stable placement: each expert's next free position, slots taken in their own (row, rank) order
    let mut next: Vec<u32> = offsets.iter().take(experts).copied().collect();
    let mut order = vec![0u32; ids.len()];
    let mut slot_of = vec![0u32; ids.len()];
    for (slot, &expert) in ids.iter().enumerate() {
        let Some(at) = next.get_mut(expert as usize) else {
            return Err(RoutedRefusal::Length);
        };
        let position = *at;
        *at += 1;
        if let Some(entry) = order.get_mut(position as usize) {
            *entry = slot as u32;
        }
        if let Some(entry) = slot_of.get_mut(slot) {
            *entry = position;
        }
    }
    let mut work = Vec::new();
    for (expert, (&first, &count)) in offsets.iter().zip(&counts).enumerate() {
        let mut done = 0u32;
        while done < count {
            work.push(ExpertWork {
                expert: expert as u32,
                first: first + done,
                count: (count - done).min(tile),
            });
            done += (count - done).min(tile);
        }
    }
    Ok(RoutedOrder {
        order,
        slot_of,
        offsets,
        work,
    })
}

/// **One row's combine** into `out` (`width` channels): `y = +0`, then each rank's `f32(weights[rank] *
/// routed[rank][c])` in rank order (the ranks' experts ascending), then `f32(gate * shared[c])`, every sum rounded,
/// nothing fused. `gate` is the shared expert's gate factor as the backend computes it (`sigmoid` of the gate's
/// logit, [`dot_ascending`] of its row).
///
/// # Errors
/// [`RoutedRefusal::Length`] when the slices disagree in length.
pub fn combine_row(
    weights: &[f32],
    routed: &[&[f32]],
    shared: &[f32],
    gate: f32,
    out: &mut [f32],
) -> Result<(), RoutedRefusal> {
    if weights.len() != routed.len()
        || shared.len() != out.len()
        || routed.iter().any(|o| o.len() != out.len())
    {
        return Err(RoutedRefusal::Length);
    }
    for (c, y) in out.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for (w, o) in weights.iter().zip(routed) {
            sum += w * o.get(c).copied().unwrap_or(0.0);
        }
        *y = sum + gate * shared.get(c).copied().unwrap_or(0.0);
    }
    Ok(())
}

/// **A pass's combine**: for every row, [`combine_row`] of its ranks' outputs `o` (`[slots][width]` in sorted
/// position order, as a grouped product writes them), its `weights` (`[rows][top_k]`), its shared output (`shared`,
/// `[rows][width]`) and its gate factor (`gates[row]`). Returns `[rows][width]`.
///
/// # Errors
/// [`RoutedRefusal::Length`] for buffers of other lengths than the order gives.
pub fn combine(
    order: &RoutedOrder,
    weights: &[f32],
    o: &[f32],
    width: usize,
    shared: &[f32],
    gates: &[f32],
) -> Result<Vec<f32>, RoutedRefusal> {
    let rows = gates.len();
    let slots = order.slot_of.len();
    if rows == 0 || width == 0 || !slots.is_multiple_of(rows) {
        return Err(RoutedRefusal::Length);
    }
    let top_k = slots / rows;
    if weights.len() != slots || o.len() != slots * width || shared.len() != rows * width {
        return Err(RoutedRefusal::Length);
    }
    let mut out = vec![0.0_f32; rows * width];
    for (row, ((y, own), (row_weights, gate))) in out
        .chunks_exact_mut(width)
        .zip(shared.chunks_exact(width))
        .zip(weights.chunks_exact(top_k).zip(gates))
        .enumerate()
    {
        let mut routed: Vec<&[f32]> = Vec::with_capacity(top_k);
        for rank in 0..top_k {
            let position = order
                .slot_of
                .get(row * top_k + rank)
                .copied()
                .ok_or(RoutedRefusal::Length)? as usize;
            routed.push(
                o.get(position * width..(position + 1) * width)
                    .ok_or(RoutedRefusal::Length)?,
            );
        }
        combine_row(row_weights, &routed, own, *gate, y)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unit(&mut self) -> f32 {
            ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn random_ids(rows: usize, top_k: usize, experts: usize, rng: &mut Rng) -> Vec<u32> {
        let mut ids = Vec::new();
        for _ in 0..rows {
            let mut row: Vec<u32> = Vec::new();
            while row.len() < top_k {
                let e = (rng.next() % experts as u64) as u32;
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            row.sort_unstable();
            ids.extend(row);
        }
        ids
    }

    /// The router rule: the softmax's own arithmetic, the top k by probability with ties to the lower index, the
    /// chosen ascending, renormalised by their ascending sum.
    #[test]
    fn the_router_rule_is_softmax_then_top_k_then_renormalised() {
        let logits = [0.5_f32, 2.0, -1.0, 2.0, 1.5, 0.0];
        let route = route_row(&logits, 3);
        // 2.0 twice: both chosen, then 1.5
        assert_eq!(route.experts, vec![1, 3, 4]);
        let p = softmax_all(&logits);
        let mx = 2.0_f32;
        let e: Vec<f32> = logits
            .iter()
            .map(|&l| tenta_exp(f64::from(l - mx)) as f32)
            .collect();
        let z = e.iter().fold(0.0_f32, |s, &v| s + v);
        for (pi, ei) in p.iter().zip(&e) {
            assert_eq!(pi.to_bits(), (ei / z).to_bits());
        }
        let zk = (0.0_f32 + p[1]) + p[3] + p[4];
        let want = [p[1] / zk, p[3] / zk, p[4] / zk];
        for (got, want) in route.weights.iter().zip(want) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        // ties to the lower index: equal logits, the first k chosen
        let flat = route_row(&[1.0; 8], 3);
        assert_eq!(flat.experts, vec![0, 1, 2]);
        // a NaN logit: every probability NaN, the lowest indices chosen
        let nan = route_row(&[1.0, f32::NAN, 3.0, 2.0], 2);
        assert_eq!(nan.experts, vec![0, 1]);
        assert!(nan.weights.iter().all(|w| w.is_nan()));
    }

    /// The selection is on the probabilities: two logits that round to the same probability tie, and the lower index
    /// wins, even where the higher one's logit was larger.
    #[test]
    fn the_selection_reads_the_probabilities_not_the_logits() {
        // two logits whose exponentials land on the same subnormal: the larger logit loses the tie
        let low = -59.0_f32;
        let high = f32::from_bits(low.to_bits() - 2);
        let mut logits = vec![-200.0_f32; 16];
        logits[2] = 40.0;
        logits[5] = low;
        logits[9] = high;
        assert!(logits[9] > logits[5]);
        let p = softmax_all(&logits);
        assert!(p[5] > 0.0);
        assert_eq!(p[5].to_bits(), p[9].to_bits());
        let route = route_row(&logits, 2);
        assert_eq!(route.experts, vec![2, 5]);
    }

    /// The router's logits: a plain ascending chain, nothing fused.
    #[test]
    fn the_router_logits_are_an_ascending_chain() {
        let mut rng = Rng(7);
        let x: Vec<f32> = (0..64).map(|_| rng.unit()).collect();
        let router: Vec<f32> = (0..64 * 5).map(|_| rng.unit()).collect();
        let logits = router_logits(&router, &x);
        assert_eq!(logits.len(), 5);
        for (e, logit) in logits.iter().enumerate() {
            let mut sum = 0.0_f32;
            for j in 0..64 {
                let product = router[e * 64 + j] * x[j];
                sum += product;
            }
            assert_eq!(logit.to_bits(), sum.to_bits());
        }
    }

    /// The order: experts ascending, rows ascending inside an expert, `order` and `slot_of` inverse, the offsets the
    /// counts' prefix, the work list each expert's positions cut into tiles, and every bound of the item count.
    #[test]
    fn the_order_sorts_by_expert_then_row_and_cuts_the_work() {
        let mut rng = Rng(0x5eed);
        for (rows, top_k, experts, tokens) in [
            (1usize, 8usize, 256usize, 8usize),
            (7, 8, 256, 16),
            (128, 8, 256, 32),
            (33, 2, 4, 8),
            (64, 4, 8, 8),
        ] {
            let ids = random_ids(rows, top_k, experts, &mut rng);
            let order = routed_order(&ids, top_k, experts, tokens).unwrap();
            let slots = rows * top_k;
            assert_eq!(order.order.len(), slots);
            assert_eq!(order.offsets.len(), experts + 1);
            assert_eq!(order.offsets[experts] as usize, slots);
            for (position, &slot) in order.order.iter().enumerate() {
                assert_eq!(order.slot_of[slot as usize] as usize, position);
            }
            let key = |position: usize| {
                let slot = order.order[position] as usize;
                (ids[slot], slot / top_k)
            };
            for position in 1..slots {
                assert!(key(position - 1) < key(position), "sorted by (expert, row)");
            }
            for e in 0..experts {
                for position in order.offsets[e]..order.offsets[e + 1] {
                    assert_eq!(ids[order.order[position as usize] as usize] as usize, e);
                }
            }
            let mut covered = 0u32;
            for item in &order.work {
                assert!(item.count >= 1 && item.count as usize <= tokens);
                assert_eq!(item.first, covered, "the items follow one another");
                let end = order.offsets[item.expert as usize + 1];
                assert!(item.first + item.count <= end);
                covered += item.count;
            }
            assert_eq!(covered as usize, slots);
            assert!(order.work.len() <= max_work_items(slots, experts, tokens));
        }
    }

    /// The bound of the item count is reached: as many experts as slots, one slot each.
    #[test]
    fn the_item_bound_is_tight() {
        let ids: Vec<u32> = (0..16).collect();
        let order = routed_order(&ids, 8, 256, 8).unwrap();
        assert_eq!(order.work.len(), 16);
        assert_eq!(max_work_items(16, 256, 8), 16);
        assert_eq!(max_work_items(1024, 256, 8), (1024 + 256 * 7) / 8);
        assert_eq!(max_work_items(4, 256, 0), 0);
    }

    #[test]
    fn a_bad_route_is_refused() {
        assert_eq!(
            routed_order(&[3, 2], 2, 4, 8),
            Err(RoutedRefusal::NotAscending { row: 0 })
        );
        assert_eq!(
            routed_order(&[1, 1], 2, 4, 8),
            Err(RoutedRefusal::NotAscending { row: 0 })
        );
        assert_eq!(
            routed_order(&[0, 4], 2, 4, 8),
            Err(RoutedRefusal::ExpertOutOfRange { slot: 1, expert: 4 })
        );
        assert_eq!(
            routed_order(&[0, 1, 2], 2, 4, 8),
            Err(RoutedRefusal::NotWholeRows)
        );
        assert_eq!(routed_order(&[0, 1], 2, 1, 8), Err(RoutedRefusal::BadShape));
        assert_eq!(routed_order(&[0, 1], 2, 4, 0), Err(RoutedRefusal::BadShape));
        #[cfg(target_pointer_width = "64")]
        {
            let outside = 1_usize << 32;
            assert_eq!(
                routed_order(&[0], 1, 1, outside),
                Err(RoutedRefusal::BadShape)
            );
            assert_eq!(
                routed_order(&[0], 1, outside, 8),
                Err(RoutedRefusal::BadShape)
            );
        }
        let widest = routed_order(&[0, 0], 1, 1, u32::MAX as usize).unwrap();
        assert_eq!(widest.work.len(), 1);
        assert_eq!(widest.work[0].count, 2);
    }

    /// The combine: ranks ascending from +0, the shared expert's term last; a row's output is its own in any batch.
    #[test]
    fn the_combine_adds_the_ranks_in_order_then_the_shared_term() {
        let mut rng = Rng(99);
        let (rows, top_k, experts, width) = (9usize, 4usize, 16usize, 24usize);
        let ids = random_ids(rows, top_k, experts, &mut rng);
        let order = routed_order(&ids, top_k, experts, 8).unwrap();
        let weights: Vec<f32> = (0..rows * top_k).map(|_| rng.unit()).collect();
        let o: Vec<f32> = (0..rows * top_k * width)
            .map(|_| rng.unit() * 1e3)
            .collect();
        let shared: Vec<f32> = (0..rows * width).map(|_| rng.unit()).collect();
        let gates: Vec<f32> = (0..rows).map(|_| rng.unit()).collect();
        let y = combine(&order, &weights, &o, width, &shared, &gates).unwrap();
        for row in 0..rows {
            for c in 0..width {
                let mut sum = 0.0_f32;
                for rank in 0..top_k {
                    let position = order.slot_of[row * top_k + rank] as usize;
                    let term = weights[row * top_k + rank] * o[position * width + c];
                    sum += term;
                }
                let term = gates[row] * shared[row * width + c];
                sum += term;
                assert_eq!(y[row * width + c].to_bits(), sum.to_bits());
            }
            // the row alone: its own order, its own outputs
            let alone_ids = &ids[row * top_k..(row + 1) * top_k];
            let alone = routed_order(alone_ids, top_k, experts, 8).unwrap();
            let mut alone_o = vec![0.0_f32; top_k * width];
            for rank in 0..top_k {
                let from = order.slot_of[row * top_k + rank] as usize;
                let to = alone.slot_of[rank] as usize;
                alone_o[to * width..(to + 1) * width]
                    .copy_from_slice(&o[from * width..(from + 1) * width]);
            }
            let alone_y = combine(
                &alone,
                &weights[row * top_k..(row + 1) * top_k],
                &alone_o,
                width,
                &shared[row * width..(row + 1) * width],
                &gates[row..=row],
            )
            .unwrap();
            assert_eq!(
                alone_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                y[row * width..(row + 1) * width]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
        assert_eq!(
            combine(&order, &weights, &o[1..], width, &shared, &gates),
            Err(RoutedRefusal::Length)
        );
    }
}
