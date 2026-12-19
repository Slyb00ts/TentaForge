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
//! walk ([`walk_paths`]) chooses by [`greedy_choice`]; a drawn walk (ABI 46) chooses each row by its own rule
//! ([`walk_paths_choosing`]).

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
pub fn walk_paths_choosing(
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
}
