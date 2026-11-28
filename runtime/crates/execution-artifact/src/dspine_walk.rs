// =============================================================================
// File: dspine_walk.rs
// Description: The DSpine drafter's serial walk over its host tables (TF-P02-104, design note section 3.5): from the anchor, each proposal row's message from its sender's packed row, each candidate's refined score, and the best candidate as the next row's sender. Backend-free: the AMD and the Apple GPU drafters walk by this one definition.
// Example: let walked = walk_block(&rows, anchor, &tables)?;
// =============================================================================

//! **What the walk reads**: the walk's two host tables, built once per drafter beside the
//! target's head by the backend (every token's packed sender `TSV[v] = [G_p e; A e]`,
//! `e = sqrt(C) codebook[v]`, and its score row `TG[v] = W_4^T (w ⊙ E[v])`, both BF16), the gate's
//! bias, and per proposal row what the drafter's pass left: its sixteen candidates ascending by id,
//! each one's base logit, the row's packed receiver query and its bridge `rms`.
//!
//! **What it answers** (`evidence/TF-P02-104/amd-dspine-drafter-design-20261108.md`, section 3.5):
//! each row's message `M = sigmoid(q + TSV_g[sender] + b) * TSV_v[sender]` in `f64`, each
//! candidate's score `base[c] + rms (M . TG[c])` rounded to `f32`, the first lane holding the
//! largest, and that candidate the next row's sender. A seat's walk reads its own rows and the
//! shared tables only, so seats walk independently and each answers the bits it would alone.

use std::io;

/// Candidates a proposal row hands the walk: the head's sixteen largest logits.
pub const WALK_CANDIDATES: usize = 16;

fn refused(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// **The walk's host tables** (design note section 3.5), built once at load by the backend: every
/// token's packed sender `[G_p e; A e]` (the publisher's `TSV`, `BF16 [vocabulary, 2 rank]`) and
/// its score row `W_4^T (w ⊙ E[v])` (`TG`, `BF16 [vocabulary, rank]`), and the gate's bias.
pub struct WalkTables {
    pub senders: Vec<u16>,
    pub scores: Vec<u16>,
    pub gate_bias: Vec<f32>,
    pub rank: usize,
}

/// One proposal row as the drafter leaves it for the walk: its sixteen candidates ascending by
/// id, each one's base logit `E[c] . (w ⊙ raw)`, the row's packed query and its bridge `rms`.
pub struct WalkRow<'a> {
    pub candidates: [u32; WALK_CANDIDATES],
    pub bases: [f32; WALK_CANDIDATES],
    pub query: &'a [f32],
    pub rms: f32,
}

/// **One block's walk**: each proposal, and each row's candidates and refined scores.
#[derive(Clone, Debug, PartialEq)]
pub struct Walked {
    pub proposals: Vec<u32>,
    pub candidates: Vec<[u32; WALK_CANDIDATES]>,
    pub scores: Vec<[f32; WALK_CANDIDATES]>,
}

/// **A proposal row's refined scores as the target head's logits** (ABI 46's drawn walk): a refined
/// score is `E[c] . (w ⊙ (raw + rms W_4 M))`, the head's logit of the refined row before its final
/// RMS normalization (section 3.5 drops that positive factor, which the greedy walk's argmax
/// ignores), so it is a logit times the row's norm. A draw and its judge read the candidates'
/// distribution at the request's temperature, so each score is divided by `norm`, the row's pre-write
/// norm `sqrt(rms^2 + eps)` (the factor a backend scales the bases back by); the refined row's own
/// norm differs from it by the write alone. Without it the drafter's distribution at T = 1 is the
/// logits' at T = 1 / norm, a point mass.
#[must_use]
pub fn drawn_logits(scores: &[f32; WALK_CANDIDATES], norm: f64) -> [f32; WALK_CANDIDATES] {
    scores.map(|score| (f64::from(score) / norm) as f32)
}

/// `value` rounded to BF16, to the nearest and a tie to the even; every NaN is `0x7fc0`.
#[must_use]
pub fn bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return 0x7fc0;
    }
    let rounding = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

/// A BF16 word widened exactly to `f32`.
#[must_use]
pub fn widened(word: u16) -> f32 {
    f32::from_bits(u32::from(word) << 16)
}

/// **A token's code as the bridge writes it for the anchor row**: `sqrt(code) * codebook[token]`,
/// each BF16 entry of the host table (`BF16 [vocabulary, code]` little-endian) widened and scaled in
/// `f32`. The draft pass writes it as the anchor's code row and the sender table is built over it,
/// so `TSV[anchor]` is that row's packed product.
pub fn anchor_code(codebook: &[u8], code: usize, token: u32) -> io::Result<Vec<f32>> {
    let start = token as usize * code * 2;
    let words = codebook
        .get(start..start + code * 2)
        .ok_or_else(|| refused(format!("token {token} is outside the codebook")))?;
    let scale = (code as f32).sqrt();
    Ok(words
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| widened(u16::from_le_bytes(*word)) * scale)
        .collect())
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

/// **The serial walk of one block** (design note section 3.5): from the anchor, each row's message
/// `M = sigmoid(q + TSV_g[sender] + b) * TSV_v[sender]`, each candidate's score `base[c] + rms (M .
/// TG[c])`, the first lane holding the largest, and that candidate the next row's sender.
pub fn walk_block(rows: &[WalkRow<'_>], anchor: u32, tables: &WalkTables) -> io::Result<Walked> {
    walk_block_choosing(rows, anchor, tables, |_, candidates, scores| {
        // the first lane holding the largest
        let mut best = (scores[0], candidates[0]);
        for (score, candidate) in scores.iter().zip(candidates).skip(1) {
            if *score > best.0 {
                best = (*score, *candidate);
            }
        }
        best.1
    })
}

/// **[`walk_block`] with the proposal of each row chosen by `choose`** (row index, the row's
/// candidates, their refined scores): the greedy walk takes the first lane holding the largest
/// score, a sampled walk draws among the candidates (ABI 46); the choice is the next row's sender.
pub fn walk_block_choosing(
    rows: &[WalkRow<'_>],
    anchor: u32,
    tables: &WalkTables,
    mut choose: impl FnMut(usize, &[u32; WALK_CANDIDATES], &[f32; WALK_CANDIDATES]) -> u32,
) -> io::Result<Walked> {
    let rank = tables.rank;
    let mut sender = anchor;
    let mut walked = Walked {
        proposals: Vec::with_capacity(rows.len()),
        candidates: Vec::with_capacity(rows.len()),
        scores: Vec::with_capacity(rows.len()),
    };
    let mut message = vec![0.0_f64; rank];
    for (index, row) in rows.iter().enumerate() {
        let packed = tables
            .senders
            .get(sender as usize * 2 * rank..(sender as usize + 1) * 2 * rank)
            .ok_or_else(|| refused(format!("sender {sender} is outside the table")))?;
        if row.query.len() != rank || tables.gate_bias.len() != rank {
            return Err(refused("a query or a gate bias of another rank"));
        }
        let (gates, values) = packed.split_at(rank);
        for (((slot, query), (gate, bias)), value) in message
            .iter_mut()
            .zip(row.query)
            .zip(gates.iter().zip(&tables.gate_bias))
            .zip(values)
        {
            let gate = sigmoid(f64::from(*query) + f64::from(widened(*gate)) + f64::from(*bias));
            *slot = gate * f64::from(widened(*value));
        }
        let mut scores = [0.0_f32; WALK_CANDIDATES];
        for ((score, candidate), base) in scores.iter_mut().zip(&row.candidates).zip(&row.bases) {
            let table = tables
                .scores
                .get(*candidate as usize * rank..(*candidate as usize + 1) * rank)
                .ok_or_else(|| refused(format!("candidate {candidate} is outside the table")))?;
            let refined: f64 = message
                .iter()
                .zip(table)
                .map(|(m, t)| m * f64::from(widened(*t)))
                .sum();
            *score = (f64::from(*base) + f64::from(row.rms) * refined) as f32;
        }
        sender = choose(index, &row.candidates, &scores);
        walked.proposals.push(sender);
        walked.candidates.push(row.candidates);
        walked.scores.push(scores);
    }
    Ok(walked)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The drawn walk's scores are the head's logits of the refined row over its pre-write norm**:
    /// from explicit tensors (a hidden width of four, rank two, sixteen candidates), the refined row
    /// `raw + rms W_4 M` with `M` the sender's message, and `E[c] . (w ⊙ refined) / sqrt(mean(raw^2) +
    /// eps)` against the walk's score through [`drawn_logits`]; and where the write is small beside the
    /// row, the logits of the refined row normalized by its own norm (the reference's sampled table,
    /// `serial_rs_table`) within the write's share.
    ///
    /// **Mutation caught:** the scores read undivided (a factor of the norm off), the norm taken
    /// without the epsilon or squared.
    #[test]
    #[allow(clippy::needless_range_loop)] // `r`, `h` and `c` name the tensors' axes the formulas sum over
    fn the_drawn_scores_are_the_heads_logits_of_the_refined_row() {
        let (hidden, rank, eps) = (4_usize, 2_usize, 1e-6_f64);
        let w = [1.0_f64, 0.5, 2.0, 1.0];
        let raw = [48.0_f64, -32.0, 16.0, 64.0];
        // W_4 [hidden, rank]: the write is small beside the row
        let write = [
            [1.0 / 64.0, 0.0],
            [0.0, 1.0 / 32.0],
            [1.0 / 128.0, 1.0 / 64.0],
            [1.0 / 32.0, -1.0 / 64.0],
        ];
        let embedding = |c: usize| -> [f64; 4] {
            [
                (c % 4) as f64 - 1.0,
                (c / 4) as f64 * 0.5,
                1.0 - (c % 3) as f64,
                0.25 * c as f64,
            ]
        };
        let rms = (raw.iter().map(|x| x * x).sum::<f64>() / hidden as f64).sqrt();
        let norm = (rms * rms + eps).sqrt();
        // one sender (token 0) whose gates are open, so M is its value
        let value = [1.0_f64, -2.0];
        let mut senders = vec![0_u16; 16 * 2 * rank];
        senders[..2 * rank].copy_from_slice(&[bf16(40.0), bf16(40.0), bf16(1.0), bf16(-2.0)]);
        let mut table = Vec::new();
        for c in 0..16 {
            let e = embedding(c);
            for r in 0..rank {
                let tg: f64 = (0..hidden).map(|h| write[h][r] * w[h] * e[h]).sum();
                assert_eq!(f64::from(widened(bf16(tg as f32))), tg, "an exact table");
                table.push(bf16(tg as f32));
            }
        }
        let tables = WalkTables {
            senders,
            scores: table,
            gate_bias: vec![0.0; rank],
            rank,
        };
        let candidates: [u32; WALK_CANDIDATES] = std::array::from_fn(|c| c as u32);
        let bases: [f32; WALK_CANDIDATES] = std::array::from_fn(|c| {
            let e = embedding(c);
            (0..hidden).map(|h| e[h] * w[h] * raw[h]).sum::<f64>() as f32
        });
        let query = [0.0_f32; 2];
        let row = WalkRow {
            candidates,
            bases,
            query: &query,
            rms: rms as f32,
        };
        let walked = walk_block(&[row], 0, &tables).expect("walked");
        let drawn = drawn_logits(&walked.scores[0], norm);
        let refined: Vec<f64> = (0..hidden)
            .map(|h| raw[h] + rms * (0..rank).map(|r| write[h][r] * value[r]).sum::<f64>())
            .collect();
        let own = (refined.iter().map(|x| x * x).sum::<f64>() / hidden as f64 + eps).sqrt();
        for c in 0..WALK_CANDIDATES {
            let e = embedding(c);
            let logit: f64 = (0..hidden).map(|h| e[h] * w[h] * refined[h]).sum();
            let over_prewrite = logit / norm;
            assert!(
                (f64::from(drawn[c]) - over_prewrite).abs() <= 1e-5 * over_prewrite.abs().max(1.0),
                "candidate {c}: {} against {over_prewrite}",
                drawn[c]
            );
            let normalized = logit / own;
            assert!(
                (f64::from(drawn[c]) - normalized).abs() <= 0.05 * normalized.abs().max(1.0),
                "candidate {c}: {} against the normalized refined row's {normalized}",
                drawn[c]
            );
        }
    }

    /// A vocabulary of 32 tokens at rank 2: token `v`'s sender gates are open (`TSV_g` large) and its
    /// value is `[v, 1]`; token `v`'s score row is `[1, -v]`.
    fn tables() -> WalkTables {
        let rank = 2;
        let mut senders = Vec::new();
        let mut scores = Vec::new();
        for token in 0..32 {
            senders.extend([bf16(40.0), bf16(40.0), bf16(token as f32), bf16(1.0)]);
            scores.extend([bf16(1.0), bf16(-(token as f32))]);
        }
        WalkTables {
            senders,
            scores,
            gate_bias: vec![0.0; rank],
            rank,
        }
    }

    #[test]
    fn the_walk_scores_each_candidate_by_its_senders_message_and_chains_the_choice() {
        let tables = tables();
        let query = [0.0_f32, 0.0];
        let candidates: [u32; 16] = std::array::from_fn(|lane| lane as u32);
        // row one from anchor 3: M = [3, 1], S[c] = base[c] + 2 (3 - c); bases favour lane 5 by 20
        let mut bases = [0.0_f32; 16];
        bases[5] = 20.0;
        let first = WalkRow {
            candidates,
            bases,
            query: &query,
            rms: 2.0,
        };
        // row two: its sender is row one's choice, 5: M = [5, 1], S[c] = 5 - c, so lane 0
        let second = WalkRow {
            candidates,
            bases: [0.0; 16],
            query: &query,
            rms: 1.0,
        };
        let walked = walk_block(&[first, second], 3, &tables).expect("walked");
        assert_eq!(walked.proposals, vec![5, 0]);
        assert_eq!(walked.scores[0][5], 20.0 + 2.0 * (3.0 - 5.0));
        assert_eq!(walked.scores[1][0], 5.0);
    }

    /// **A chosen candidate is the next row's sender** (ABI 46's drawn walk): choosing lane 7 at
    /// row one makes row two's message token 7's, and the greedy walk is the chooser of the first
    /// largest score.
    #[test]
    fn the_chosen_candidate_is_the_next_rows_sender() {
        let tables = tables();
        let query = [0.0_f32, 0.0];
        let candidates: [u32; 16] = std::array::from_fn(|lane| lane as u32);
        let row = |rms: f32| WalkRow {
            candidates,
            bases: [0.0; 16],
            query: &query,
            rms,
        };
        let rows = [row(1.0), row(1.0)];
        let mut seen = Vec::new();
        let walked = walk_block_choosing(&rows, 3, &tables, |index, ids, scores| {
            seen.push((index, scores[0]));
            ids[7]
        })
        .expect("walked");
        assert_eq!(walked.proposals, vec![7, 7]);
        // row two's scores come from sender 7's message: S[0] = 7 - 0
        assert_eq!(seen, vec![(0, 3.0), (1, 7.0)]);
        let greedy = walk_block(&rows, 3, &tables).expect("walked");
        assert_eq!(greedy.proposals, vec![0, 0]);
    }

    #[test]
    fn a_tie_goes_to_the_lowest_lane_and_a_sender_outside_the_table_is_refused() {
        let tables = tables();
        let query = [0.0_f32, 0.0];
        // every candidate the same id: equal scores, so lane 0
        let row = WalkRow {
            candidates: [7; 16],
            bases: [1.0; 16],
            query: &query,
            rms: 1.0,
        };
        let walked = walk_block(std::slice::from_ref(&row), 0, &tables).expect("walked");
        assert_eq!(walked.proposals, vec![7]);
        assert!(walk_block(std::slice::from_ref(&row), 32, &tables).is_err());
    }

    /// **The anchor's code is the codebook row widened and scaled by `sqrt(code)`**, and a token past
    /// the table is refused.
    #[test]
    fn the_anchor_code_is_the_scaled_codebook_row() {
        let codebook: Vec<u8> = [1.0_f32, -0.5, 0.25, 2.0]
            .iter()
            .flat_map(|value| bf16(*value).to_le_bytes())
            .collect();
        assert_eq!(
            anchor_code(&codebook, 4, 0).expect("a code"),
            [2.0, -1.0, 0.5, 4.0]
        );
        assert!(anchor_code(&codebook, 4, 1).is_err());
        assert!(anchor_code(&codebook, 2, 1).is_ok());
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(widened(bf16(1.0 + 1.0 / 256.0)), 1.0);
        assert_eq!(widened(bf16(1.0 + 3.0 / 256.0)), 1.0 + 4.0 / 256.0);
        assert_eq!(bf16(f32::NAN), 0x7fc0);
    }
}
