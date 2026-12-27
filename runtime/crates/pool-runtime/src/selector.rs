// Role: the DFlash 2 selector's walk on the host, one definition for every backend (ADR-0069: a mechanism the
//       backends share lives here, never in a backend). A drafter's device pass answers each proposal row's sixteen
//       top candidates and the row's selector state; the walk chooses the path from the anchor.
// Callers: AMD's and NVIDIA's DFlash 2 drafters (the hybrid engine, the stream engine, the dense engine's layered
//          drafter); the Apple GPU's hybrid drafter.
// Example: let paths = walk_paths(&anchors, want, rank, (&indices, &values), &hidden, (&predecessor, &successor));

//! **The DFlash 2 selector's walk** (the reference's `CandidateSelector.select`): from each request's anchor, at each
//! proposal row, each of the row's [`SELECTOR_TOP_K`] candidates is scored by its logit plus
//! `Σ_r pred[previous][r] · h[r] · succ[candidate][r]` over the two `BF16` codebooks `[vocabulary, rank]` and the row's
//! hidden state of `rank` values; the chosen candidate is the next token and the next row's predecessor. The greedy
//! walk ([`walk_paths`]) chooses by [`greedy_choice`]; a drawn walk (ABI 46, [`walk_paths_drawn`]) draws each row's
//! proposal from its candidates' scores and answers what it was drawn from.

use tenta_device::plugin::repr::{DraftProposalRepr, SamplingParamsRepr};

/// **The candidates a proposal row offers the walk**: the selector's top sixteen (the published drafters' `top_k`).
pub const SELECTOR_TOP_K: usize = 16;

/// **The selector's greedy walk** ([`walk_paths_choosing`] under [`greedy_choice`]): for each anchor, `want` rows of
/// [`SELECTOR_TOP_K`] candidates (`indices`, `values`), each row's hidden state (`rank` values) and the two `BF16`
/// codebooks `[vocabulary, rank]` as their little-endian bytes; a path stops at a row that chooses nothing.
#[must_use]
pub fn walk_paths(
    anchors: &[u32],
    want: usize,
    rank: usize,
    (indices, values): (&[u32], &[f32]),
    hidden: &[f32],
    (predecessor, successor): (&[u8], &[u8]),
) -> Vec<Vec<u32>> {
    walk_paths_choosing(
        anchors,
        want,
        rank,
        (indices, values),
        hidden,
        (predecessor, successor),
        &mut |_, _, candidates, scores| greedy_choice(candidates, scores),
    )
}

/// **A drawn walk's paths and, for each request walked under a draw, the record of each of its proposals** (ABI 46).
pub type DrawnPaths = (Vec<Vec<u32>>, Vec<Option<Vec<DraftProposalRepr>>>);

/// **[`walk_paths`] with each request under its draw** (ABI 46): a request with a draw takes at each row the candidate
/// [`DraftProposalRepr::drawn`] draws from the row's scores, under the draw moved to the row ([`SamplingParamsRepr::at_row`]),
/// and answers the row's record; one without a draw, or past `draws`, walks greedily and answers none.
///
/// **The scores are drawn from as the walk made them**: no scale of the target's is laid over them. Counted for Muse Glimmer
/// at T = 0.7 (one M5 Max, 1,968 rows, 2026-12-26): a draft drawn so is kept 0.734 of the time, and 0.449 with the scores
/// under the model's own logit scale of 0.196.
#[must_use]
pub fn walk_paths_drawn(
    anchors: &[u32],
    draws: &[Option<SamplingParamsRepr>],
    want: usize,
    rank: usize,
    candidates: (&[u32], &[f32]),
    hidden: &[f32],
    codebooks: (&[u8], &[u8]),
) -> DrawnPaths {
    let draw_of = |slot: usize| draws.get(slot).copied().flatten();
    let mut records: Vec<Option<Vec<DraftProposalRepr>>> = (0..anchors.len())
        .map(|slot| draw_of(slot).map(|_| Vec::with_capacity(want)))
        .collect();
    let paths = walk_paths_choosing(
        anchors,
        want,
        rank,
        candidates,
        hidden,
        codebooks,
        &mut |slot, proposal, ids, scores| {
            let Some(draw) = draw_of(slot) else {
                return greedy_choice(ids, scores);
            };
            let record = DraftProposalRepr::drawn(ids, scores, &draw.at_row(proposal as u64))?;
            if let Some(Some(list)) = records.get_mut(slot) {
                list.push(record);
            }
            Some(record.token)
        },
    );
    (paths, records)
}

/// **The draw each seat drafts under and what its last walk was made from** (ABI 46, `draft_sampled`), every backend's one
/// book. A draft runs ahead of its seat's ask, at a position the seat has not told yet, so a seat's draw is kept as the
/// counter's distance from the position; a draft walked under another draw than the seat's own now is never served.
#[derive(Clone, Debug, Default)]
pub struct DrawnDrafts {
    /// A seat's draw, its `position` the counter of a proposal less the position it is judged at; `None` drafts greedily.
    draws: Vec<Option<SamplingParamsRepr>>,
    walks: Vec<Option<Walk>>,
}

/// A seat's last walk: where it began, the draw it was made under and its proposals' records.
#[derive(Clone, Debug)]
struct Walk {
    position: usize,
    anchor: u32,
    draw: Option<SamplingParamsRepr>,
    records: Vec<DraftProposalRepr>,
}

impl DrawnDrafts {
    /// **`seat` drafts under `draw` from now on**: the position its next draft is judged from and the parameters of that
    /// draft's first proposal; `None` drafts greedily.
    pub fn set(&mut self, seat: usize, draw: Option<(usize, SamplingParamsRepr)>) {
        let kept = draw.map(|(position, params)| SamplingParamsRepr {
            position: params.position.wrapping_sub(position as u64),
            ..params
        });
        put(&mut self.draws, seat, kept);
    }

    /// The parameters of the first proposal of a draft of `seat` judged from `position`.
    #[must_use]
    pub fn at(&self, seat: usize, position: usize) -> Option<SamplingParamsRepr> {
        let draw = self.draws.get(seat).copied().flatten()?;
        Some(draw.at_row(position as u64))
    }

    /// **`seat` was walked from `position` after `anchor`** under its draw, `records` a drawn walk's (none where another
    /// card of a group walked).
    pub fn walked(
        &mut self,
        (seat, position, anchor): (usize, usize, u32),
        records: Option<Vec<DraftProposalRepr>>,
    ) {
        let walk = Walk {
            position,
            anchor,
            draw: self.at(seat, position),
            records: records.unwrap_or_default(),
        };
        put(&mut self.walks, seat, Some(walk));
    }

    /// **Whether a draft made ahead for `seat` from `position` after `anchor` stands under the draw it drafts under now**:
    /// a seat never walked is one whose drafter proposes without a walk, so it stands for a greedy seat alone.
    #[must_use]
    pub fn stands(&self, seat: usize, position: usize, anchor: u32) -> bool {
        let draw = self.at(seat, position);
        match self.walks.get(seat).and_then(Option::as_ref) {
            Some(walk) if walk.position == position && walk.anchor == anchor => walk.draw == draw,
            _ => draw.is_none(),
        }
    }

    /// **The records of `seat`'s last walk**, where it was drawn from `position` after `anchor` under the seat's draw.
    #[must_use]
    pub fn records(
        &self,
        seat: usize,
        position: usize,
        anchor: u32,
    ) -> Option<&[DraftProposalRepr]> {
        let walk = self.walks.get(seat)?.as_ref()?;
        (walk.draw.is_some() && self.stands(seat, position, anchor)).then_some(&walk.records)
    }

    /// **`tokens` as the records a `draft_sampled` answers**: each its record of the seat's last walk, and a proposal made
    /// without one the point mass on its token. `out` takes as many as it holds; the count written.
    pub fn answer(
        &self,
        (seat, position, anchor): (usize, usize, u32),
        tokens: &[u32],
        out: &mut [DraftProposalRepr],
    ) -> usize {
        let records = self.records(seat, position, anchor).unwrap_or_default();
        for (at, (record, token)) in out.iter_mut().zip(tokens).enumerate() {
            *record = records
                .get(at)
                .filter(|held| held.token == *token)
                .copied()
                .unwrap_or_else(|| DraftProposalRepr::point(*token));
        }
        tokens.len().min(out.len())
    }
}

/// `value` at `seat`, the list grown to it.
fn put<T: Clone>(list: &mut Vec<Option<T>>, seat: usize, value: Option<T>) {
    if list.len() <= seat {
        list.resize(seat + 1, None);
    }
    if let Some(slot) = list.get_mut(seat) {
        *slot = value;
    }
}

/// **The greedy walk's choice among a row's candidates**: the first candidate of the largest score. **Neither a NaN nor
/// negative infinity ever wins** (the coordinator, 2026-12-19; a NaN goes to the no-token pick, and a candidate at
/// negative infinity is a masked word or a top list's filler): such a score is passed over, and a row with no candidate
/// left chooses nothing.
#[must_use]
pub fn greedy_choice(candidates: &[u32], scores: &[f32]) -> Option<u32> {
    let mut best: Option<(f32, u32)> = None;
    for (score, candidate) in scores.iter().zip(candidates) {
        if score.is_nan() || *score == f32::NEG_INFINITY {
            continue;
        }
        if best.is_none_or(|(top, _)| *score > top) {
            best = Some((*score, *candidate));
        }
    }
    best.map(|(_, chosen)| chosen)
}

/// **[`walk_paths`] with each row's proposal chosen by `choose`** (the request's slot, the proposal's row, the row's
/// sixteen candidates and their scores): the greedy walk takes [`greedy_choice`], a drawn walk (ABI 46) draws among
/// them; the choice is the next row's predecessor, and **a row that chooses nothing ends its path** (no later row is
/// proposed from a predecessor it did not follow).
///
/// **Every candidate's codebook row is fetched before the walk starts, and a row's sixteen sums run side by side** (L11
/// of AMD's long-context round levers, 2026-11-08): the walk runs on the host between the draft's completion and the
/// next verify pass, and the codebooks (254 MB for Qwen's) are far out of the host's caches, so one candidate row after
/// another was a memory latency each. The candidates are known before the walk (only the predecessor follows the path),
/// so their rows are read first, all at once; each candidate's sum still adds its rank terms one after another in rank
/// order from `0.0` ([`candidate_scores`]), so every score is the bits the sequential walk gives.
#[allow(clippy::type_complexity)]
fn walk_paths_choosing(
    anchors: &[u32],
    want: usize,
    rank: usize,
    (indices, values): (&[u32], &[f32]),
    hidden: &[f32],
    (predecessor, successor): (&[u8], &[u8]),
    choose: &mut dyn FnMut(usize, usize, &[u32], &[f32; SELECTOR_TOP_K]) -> Option<u32>,
) -> Vec<Vec<u32>> {
    let row_bytes = 2 * rank;
    let table_row = |token: u32| -> std::ops::Range<usize> {
        let at = token as usize * row_bytes;
        at..at + row_bytes
    };
    let widen = |bytes: &[u8; 2]| f32::from_bits(u32::from(u16::from_le_bytes(*bytes)) << 16);
    let rows = anchors.len() * want;
    // one read a cache line of every candidate's successor row, none waiting for another
    let mut fetched = 0_u8;
    for candidate in indices.iter().take(rows * SELECTOR_TOP_K) {
        if let Some(codes) = successor.get(table_row(*candidate)) {
            for byte in codes.iter().step_by(64) {
                fetched = fetched.wrapping_add(*byte);
            }
        }
    }
    std::hint::black_box(fetched);
    let mut weighted = vec![0.0_f32; rank];
    // the row's candidates' successor codes, rank-major: `codes[r * 16 + k]`
    let mut codes = vec![0.0_f32; rank * SELECTOR_TOP_K];
    let mut paths = Vec::with_capacity(anchors.len());
    for (slot, anchor) in anchors.iter().enumerate() {
        let mut previous = *anchor;
        let mut path = Vec::with_capacity(want);
        for proposal in 0..want {
            let row = slot * want + proposal;
            let candidates_of_row = row * SELECTOR_TOP_K..(row + 1) * SELECTOR_TOP_K;
            // (a row past what the pass answered, or a token past the codebooks, chooses nothing)
            let (Some(h), Some(codes_of_previous), Some(candidates), Some(logits)) = (
                hidden.get(row * rank..(row + 1) * rank),
                predecessor.get(table_row(previous)),
                indices.get(candidates_of_row.clone()),
                values.get(candidates_of_row),
            ) else {
                break;
            };
            for (weight, (h, code)) in weighted
                .iter_mut()
                .zip(h.iter().zip(codes_of_previous.as_chunks::<2>().0))
            {
                *weight = widen(code) * h;
            }
            let mut answered = true;
            for (k, candidate) in candidates.iter().enumerate() {
                let Some(codes_of_candidate) = successor.get(table_row(*candidate)) else {
                    answered = false;
                    break;
                };
                for (column, code) in codes
                    .as_chunks_mut::<SELECTOR_TOP_K>()
                    .0
                    .iter_mut()
                    .zip(codes_of_candidate.as_chunks::<2>().0)
                {
                    if let Some(at) = column.get_mut(k) {
                        *at = widen(code);
                    }
                }
            }
            if !answered {
                break;
            }
            let scores = candidate_scores(&weighted, &codes, logits);
            let Some(chosen) = choose(slot, proposal, candidates, &scores) else {
                break;
            };
            path.push(chosen);
            previous = chosen;
        }
        paths.push(path);
    }
    paths
}

/// **A proposal row's sixteen scores**: candidate `k`'s logit `values[k]` plus `Σ_r weighted[r] · codes[r * 16 + k]`,
/// each sum started from `0.0` and added in rank order, the sixteen sums side by side, each one's terms in the order
/// the walk has always added them.
fn candidate_scores(weighted: &[f32], codes: &[f32], values: &[f32]) -> [f32; SELECTOR_TOP_K] {
    let mut pairwise = [0.0_f32; SELECTOR_TOP_K];
    for (weight, codes) in weighted.iter().zip(codes.as_chunks::<SELECTOR_TOP_K>().0) {
        for (sum, code) in pairwise.iter_mut().zip(codes) {
            *sum += weight * code;
        }
    }
    let mut scores = [0.0_f32; SELECTOR_TOP_K];
    for ((score, value), sum) in scores.iter_mut().zip(values).zip(pairwise) {
        *score = value + sum;
    }
    scores
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A draft is served only under the draw it was walked under**: a seat's draw follows its position, a draft made ahead
    /// for it stands at that place alone, another request's draw or a greedy ask drops it, and a proposal without a record
    /// is answered as the point mass on its token.
    ///
    /// **Mutation caught:** the counter kept as it came and not as its distance, the seed or the temperature not compared,
    /// a drawn draft served to a greedy ask, or a greedy one to a drawn ask.
    #[test]
    fn a_draft_is_served_only_under_the_draw_it_was_walked_under() {
        let draw = |seed, position| SamplingParamsRepr {
            temperature: 0.7,
            top_p: 1.0,
            seed,
            position,
            ..SamplingParamsRepr::default()
        };
        let mut book = DrawnDrafts::default();
        assert!(
            book.stands(2, 40, 7),
            "a seat nobody walked drafts greedily"
        );
        book.set(2, Some((40, draw(9, 1_040))));
        assert_eq!(book.at(2, 43), Some(draw(9, 1_043)));
        assert!(!book.stands(2, 40, 7), "no walk under the draw yet");
        let record = DraftProposalRepr::drawn(&[5, 6], &[1.0, 1.0], &draw(9, 1_043)).unwrap();
        book.walked((2, 43, 7), Some(vec![record]));
        assert!(book.stands(2, 43, 7) && !book.stands(2, 44, 7) && !book.stands(2, 43, 8));
        let mut out = [DraftProposalRepr::default(); 3];
        assert_eq!(book.answer((2, 43, 7), &[record.token, 9], &mut out), 2);
        assert_eq!(out[..2], [record, DraftProposalRepr::point(9)]);
        for other in [draw(8, 1_043), draw(9, 1_044)] {
            book.set(2, Some((43, other)));
            assert!(!book.stands(2, 43, 7) && book.records(2, 43, 7).is_none());
        }
        book.set(2, None);
        assert!(!book.stands(2, 43, 7), "a drawn draft is no greedy ask's");
        book.walked((2, 43, 7), None);
        assert!(book.stands(2, 43, 7) && book.records(2, 43, 7).is_none());
        book.set(2, Some((43, draw(9, 1_043))));
        assert!(!book.stands(2, 43, 7), "a greedy draft is no drawn ask's");
    }

    /// A pseudo-random word of `seed` at `at` (splitmix64).
    fn pseudo(seed: u64, at: usize) -> u64 {
        let mut x = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((at as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    fn bytes(table: &[u16]) -> Vec<u8> {
        table.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    const fn bf16(value: f32) -> u16 {
        (value.to_bits() >> 16) as u16
    }

    /// **The walk every backend ran before this one** (NVIDIA's `engine::walk_paths`, the Apple GPU's and the sequential
    /// reading of AMD's): one candidate after another, each sum from `0.0` in rank order, the first of the largest score
    /// kept; on finite rows the shared walk must answer its bits.
    #[allow(clippy::type_complexity)]
    fn sequential(
        anchors: &[u32],
        want: usize,
        rank: usize,
        (indices, values): (&[u32], &[f32]),
        hidden: &[f32],
        (predecessor, successor): (&[u8], &[u8]),
    ) -> Vec<Vec<u32>> {
        let code = |table: &[u8], token: u32, r: usize| {
            let at = 2 * (token as usize * rank + r);
            f32::from_bits(u32::from(u16::from_le_bytes([table[at], table[at + 1]])) << 16)
        };
        let mut paths = Vec::new();
        for (slot, anchor) in anchors.iter().enumerate() {
            let mut previous = *anchor;
            let mut path = Vec::new();
            for proposal in 0..want {
                let row = slot * want + proposal;
                let h = &hidden[row * rank..(row + 1) * rank];
                let weighted: Vec<f32> = (0..rank)
                    .map(|r| code(predecessor, previous, r) * h[r])
                    .collect();
                let mut best: Option<(f32, u32)> = None;
                for k in 0..SELECTOR_TOP_K {
                    let candidate = indices[row * SELECTOR_TOP_K + k];
                    let mut pairwise = 0.0_f32;
                    for (r, weight) in weighted.iter().enumerate() {
                        pairwise += weight * code(successor, candidate, r);
                    }
                    let score = values[row * SELECTOR_TOP_K + k] + pairwise;
                    if best.is_none_or(|(top, _)| score > top) {
                        best = Some((score, candidate));
                    }
                }
                if let Some((_, chosen)) = best {
                    path.push(chosen);
                    previous = chosen;
                }
            }
            paths.push(path);
        }
        paths
    }

    /// **On finite rows the shared walk is the bits of the walk every backend ran** ([`sequential`]; AMD's side-by-side
    /// walk, NVIDIA's and the Apple GPU's one candidate after another): over tables whose small integer codes make many
    /// scores equal (the first candidate must win) and over random tables, ranks of 1 to 256.
    ///
    /// **Mutation caught:** a sum started from another value, its terms added in another order, a later equal score
    /// winning, or a predecessor taken from another row of the path.
    #[test]
    fn on_finite_rows_the_walk_is_the_bits_of_the_walk_before_it() {
        for seed in 0..60u64 {
            let (vocabulary, rank, want) = (97_usize, [1, 8, 33, 256][(seed % 4) as usize], 7);
            let anchors: Vec<u32> = (0..1 + seed % 4)
                .map(|at| (pseudo(seed, 9_000 + at as usize) % vocabulary as u64) as u32)
                .collect();
            let integers = seed % 2 == 0;
            let value = |at: usize, salt: u64| {
                let word = pseudo(seed + salt, at);
                if integers {
                    (word % 3) as f32 - 1.0
                } else {
                    (word % 20_001) as f32 / 1_000.0 - 10.0
                }
            };
            let predecessor: Vec<u16> = (0..vocabulary * rank)
                .map(|at| bf16(value(at, 1)))
                .collect();
            let successor: Vec<u16> = (0..vocabulary * rank)
                .map(|at| bf16(value(at, 2)))
                .collect();
            let rows = anchors.len() * want;
            let hidden: Vec<f32> = (0..rows * rank).map(|at| value(at, 3)).collect();
            let values: Vec<f32> = (0..rows * SELECTOR_TOP_K).map(|at| value(at, 4)).collect();
            let indices: Vec<u32> = (0..rows * SELECTOR_TOP_K)
                .map(|at| (pseudo(seed + 5, at) % vocabulary as u64) as u32)
                .collect();
            let tables = (bytes(&predecessor), bytes(&successor));
            let codebooks = (&tables.0[..], &tables.1[..]);
            let shared = walk_paths(
                &anchors,
                want,
                rank,
                (&indices, &values),
                &hidden,
                codebooks,
            );
            assert!(shared.iter().all(|path| path.len() == want), "seed {seed}");
            assert_eq!(
                shared,
                sequential(
                    &anchors,
                    want,
                    rank,
                    (&indices, &values),
                    &hidden,
                    codebooks
                ),
                "seed {seed}"
            );
        }
    }

    /// **The walk is the reference's greedy path**, against a direct `f64` reading of `CandidateSelector.select` at
    /// temperature zero on random tables: each row's choice conditions the next row's predecessor, and the bilinear term
    /// can overrule the logits.
    ///
    /// **Mutation caught:** the pairwise term left out (the logits' own order), or the predecessor not followed.
    #[test]
    fn the_walk_is_the_references_greedy_path() {
        let (vocabulary, rank, want, anchors) = (64_usize, 8_usize, 7_usize, [5_u32, 40]);
        let uniform = |at: usize, salt: u64| (pseudo(salt, at) % 2001) as f32 / 1000.0 - 1.0;
        let predecessor: Vec<u16> = (0..vocabulary * rank)
            .map(|at| bf16(3.0 * uniform(at, 1)))
            .collect();
        let successor: Vec<u16> = (0..vocabulary * rank)
            .map(|at| bf16(3.0 * uniform(at, 2)))
            .collect();
        let rows = anchors.len() * want;
        let hidden: Vec<f32> = (0..rows * rank).map(|at| uniform(at, 3)).collect();
        let values: Vec<f32> = (0..rows * SELECTOR_TOP_K)
            .map(|at| uniform(at, 4))
            .collect();
        let indices: Vec<u32> = (0..rows * SELECTOR_TOP_K)
            .map(|at| (pseudo(5, at) % vocabulary as u64) as u32)
            .collect();
        let paths = walk_paths(
            &anchors,
            want,
            rank,
            (&indices, &values),
            &hidden,
            (&bytes(&predecessor), &bytes(&successor)),
        );
        let widen = |bits: u16| f64::from(f32::from_bits(u32::from(bits) << 16));
        let mut overruled = 0;
        for (slot, anchor) in anchors.iter().enumerate() {
            let mut previous = *anchor as usize;
            for proposal in 0..want {
                let row = slot * want + proposal;
                let scores: Vec<f64> = (0..SELECTOR_TOP_K)
                    .map(|k| {
                        let candidate = indices[row * SELECTOR_TOP_K + k] as usize;
                        f64::from(values[row * SELECTOR_TOP_K + k])
                            + (0..rank)
                                .map(|r| {
                                    widen(predecessor[previous * rank + r])
                                        * f64::from(hidden[row * rank + r])
                                        * widen(successor[candidate * rank + r])
                                })
                                .sum::<f64>()
                    })
                    .collect();
                let best = (0..SELECTOR_TOP_K)
                    .fold(0, |best, k| if scores[k] > scores[best] { k } else { best });
                let unary = (0..SELECTOR_TOP_K).fold(0, |best, k| {
                    if values[row * SELECTOR_TOP_K + k] > values[row * SELECTOR_TOP_K + best] {
                        k
                    } else {
                        best
                    }
                });
                overruled += usize::from(best != unary);
                let chosen = indices[row * SELECTOR_TOP_K + best];
                assert_eq!(
                    paths[slot].get(proposal),
                    Some(&chosen),
                    "slot {slot} row {proposal}"
                );
                previous = chosen as usize;
            }
        }
        assert!(
            overruled > 0,
            "the tables never overruled a logit; the test proves less"
        );
    }

    /// **A row's sixteen scores are the bits of sixteen sums made one after another**: each candidate's terms added in
    /// rank order from `0.0`, then its logit, over ranks that make the order of the additions show in the rounding.
    ///
    /// **Mutation caught:** the terms of a sum added in another order, a sum started from another value, or the logit
    /// added first.
    #[test]
    fn a_rows_scores_are_the_sequential_sums_bits() {
        let mut moved = 0;
        for seed in 0..200u64 {
            let rank = [1, 3, 64, 256][(seed % 4) as usize];
            let value = |at: usize, salt: u64| {
                let word = pseudo(seed + salt, at);
                ((word % 2_000_001) as f32 / 1_000.0 - 1_000.0)
                    * if word.is_multiple_of(5) { 1e-4 } else { 1.0 }
            };
            let weighted: Vec<f32> = (0..rank).map(|at| value(at, 1)).collect();
            let codes: Vec<f32> = (0..rank * SELECTOR_TOP_K).map(|at| value(at, 2)).collect();
            let values: Vec<f32> = (0..SELECTOR_TOP_K).map(|at| value(at, 3)).collect();
            let scores = candidate_scores(&weighted, &codes, &values);
            for k in 0..SELECTOR_TOP_K {
                let mut pairwise = 0.0_f32;
                let mut backward = 0.0_f32;
                for r in 0..rank {
                    pairwise += weighted[r] * codes[r * SELECTOR_TOP_K + k];
                    let back = rank - 1 - r;
                    backward += weighted[back] * codes[back * SELECTOR_TOP_K + k];
                }
                assert_eq!(
                    scores[k].to_bits(),
                    (values[k] + pairwise).to_bits(),
                    "seed {seed} candidate {k}"
                );
                moved += usize::from((values[k] + backward).to_bits() != scores[k].to_bits());
            }
        }
        assert!(
            moved > 100,
            "the order of the additions never showed; the test proves less"
        );
    }

    /// **Neither a NaN nor negative infinity wins the greedy choice**: a first NaN or `-inf` is passed over for the
    /// largest number, a tie keeps the first, and a row of no number, of negative infinities or of both chooses nothing.
    ///
    /// **Mutation caught:** the NaN check dropped (a first NaN becomes the best, as `score > NaN` is false for every later
    /// candidate), or the `-inf` check dropped (a filler word chosen from a row of nothing else).
    #[test]
    fn neither_a_nan_nor_negative_infinity_wins() {
        let candidates = [7, 8, 9, 10];
        let nan = f32::NAN;
        let low = f32::NEG_INFINITY;
        assert_eq!(greedy_choice(&candidates, &[nan, 1.0, 3.0, 3.0]), Some(9));
        assert_eq!(greedy_choice(&candidates, &[2.0, nan, -1.0, 0.5]), Some(7));
        assert_eq!(greedy_choice(&candidates, &[low, -5.0, low, -6.0]), Some(8));
        assert_eq!(greedy_choice(&candidates, &[nan; 4]), None);
        assert_eq!(greedy_choice(&candidates, &[low; 4]), None);
        assert_eq!(greedy_choice(&candidates, &[low, nan, nan, low]), None);
    }

    /// **A row of no candidate ends its path, and every other path walks on**: two anchors over three rows each, the
    /// second row of the first path all NaN (a NaN hidden state), the first row of the second path all `-inf` (every
    /// candidate masked); the first path proposes its first row's token alone, the second none, and the same tables with
    /// finite rows walk both paths whole.
    ///
    /// **Mutation caught:** a row that chose nothing skipped and the path walked on from the predecessor it did not
    /// follow (the walk before, which proposed a later row's token in an earlier row's place), or a stop ending every
    /// path.
    #[test]
    fn a_row_of_no_candidate_ends_its_path() {
        let (vocabulary, rank, want, anchors) = (32_usize, 4_usize, 3_usize, [3_u32, 11]);
        let value = |at: usize, salt: u64| (pseudo(salt, at) % 2001) as f32 / 1000.0 - 1.0;
        let predecessor: Vec<u16> = (0..vocabulary * rank)
            .map(|at| bf16(value(at, 1)))
            .collect();
        let successor: Vec<u16> = (0..vocabulary * rank)
            .map(|at| bf16(value(at, 2)))
            .collect();
        let tables = (bytes(&predecessor), bytes(&successor));
        let codebooks = (&tables.0[..], &tables.1[..]);
        let rows = anchors.len() * want;
        let mut hidden: Vec<f32> = (0..rows * rank).map(|at| value(at, 3)).collect();
        let mut values: Vec<f32> = (0..rows * SELECTOR_TOP_K).map(|at| value(at, 4)).collect();
        let indices: Vec<u32> = (0..rows * SELECTOR_TOP_K)
            .map(|at| (pseudo(5, at) % vocabulary as u64) as u32)
            .collect();
        let whole = walk_paths(
            &anchors,
            want,
            rank,
            (&indices, &values),
            &hidden,
            codebooks,
        );
        assert!(whole.iter().all(|path| path.len() == want));
        // the first path's second row: a NaN hidden state makes every score NaN
        hidden[rank..2 * rank].fill(f32::NAN);
        // the second path's first row (row `want`): every candidate masked
        values[want * SELECTOR_TOP_K..(want + 1) * SELECTOR_TOP_K].fill(f32::NEG_INFINITY);
        let cut = walk_paths(
            &anchors,
            want,
            rank,
            (&indices, &values),
            &hidden,
            codebooks,
        );
        assert_eq!(cut, vec![vec![whole[0][0]], Vec::new()]);
    }

    /// **A drawn walk's record holds what the row was drawn from, and the next row follows the drawn token**: three
    /// requests, the second without a draw. Each drawn proposal is [`DraftProposalRepr::drawn`] of the scores the walk
    /// gives behind the path's own tokens, under the draw of its own position; the undrawn request walks greedily; and
    /// a cold draw is the greedy walk.
    ///
    /// **Mutations caught:** every row drawn at the first row's counter; the next row scored behind the greedy token; the
    /// records of one request answered for another; a draw laid over a request that has none.
    #[test]
    fn a_drawn_walk_follows_its_own_draws_and_records_them() {
        let (vocabulary, rank, want, anchors) = (64_usize, 8_usize, 5_usize, [3_u32, 11, 40]);
        let value = |at: usize, salt: u64| (pseudo(salt, at) % 2001) as f32 / 1000.0 - 1.0;
        let table = |salt: u64| {
            let words: Vec<u16> = (0..vocabulary * rank)
                .map(|at| bf16(value(at, salt)))
                .collect();
            bytes(&words)
        };
        let (predecessor, successor) = (table(1), table(2));
        let codebooks = (&predecessor[..], &successor[..]);
        let rows = anchors.len() * want;
        let hidden: Vec<f32> = (0..rows * rank).map(|at| value(at, 3)).collect();
        let values: Vec<f32> = (0..rows * SELECTOR_TOP_K).map(|at| value(at, 4)).collect();
        // (a row's candidates are distinct, as a top list's are)
        let indices: Vec<u32> = (0..rows)
            .flat_map(|row| {
                let first = pseudo(5, row) % vocabulary as u64;
                (0..SELECTOR_TOP_K as u64).map(move |k| ((first + 3 * k) % 64) as u32)
            })
            .collect();
        let greedy = walk_paths(
            &anchors,
            want,
            rank,
            (&indices, &values),
            &hidden,
            codebooks,
        );
        let mut strayed = 0;
        for seed in 1..40_u64 {
            let draw = SamplingParamsRepr {
                temperature: 0.7,
                top_p: 0.95,
                seed,
                position: 100 + seed,
                ..SamplingParamsRepr::default()
            };
            let draws = [Some(draw), None, Some(draw)];
            let (paths, records) = walk_paths_drawn(
                &anchors,
                &draws,
                want,
                rank,
                (&indices, &values),
                &hidden,
                codebooks,
            );
            assert_eq!(paths[1], greedy[1], "a request without a draw");
            assert!(records[1].is_none());
            for slot in [0, 2] {
                let list = records[slot].as_ref().expect("a drawn request's records");
                assert_eq!((paths[slot].len(), list.len()), (want, want));
                // the scores of each row behind the drawn path, read back through a walk forced onto it
                let mut seen = Vec::new();
                let path = &paths[slot];
                let _ = walk_paths_choosing(
                    &anchors,
                    want,
                    rank,
                    (&indices, &values),
                    &hidden,
                    codebooks,
                    &mut |at, proposal, ids, scores| {
                        if at == slot {
                            seen.push((ids.to_vec(), *scores));
                        }
                        path.get(proposal).copied()
                    },
                );
                for (row, ((ids, scores), record)) in seen.iter().zip(list).enumerate() {
                    let own = DraftProposalRepr::drawn(ids, scores, &draw.at_row(row as u64));
                    assert_eq!(Some(*record), own, "seed {seed} slot {slot} row {row}");
                    assert_eq!(record.token, path[row]);
                }
                strayed += usize::from(*path != greedy[slot]);
            }
        }
        assert!(
            strayed > 20,
            "the draws hardly left the greedy path: {strayed}"
        );
    }
}
