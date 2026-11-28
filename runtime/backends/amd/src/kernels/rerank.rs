// =============================================================================
// File: rerank.rs
// Description: The lossy decode mode's approximate head with an exact rerank (TF-P02-095 S19, after
//              the reference design's int2 head with an exact BF16 rerank): the MXFP4 copy of the
//              vocabulary head answers every logit, each slice's sixteen largest are taken, and
//              each of those is given the BF16 head's own logit.
// Example: let plan = rerank_plan(&geometry, logits, normed, head, scratch);
// =============================================================================

//! **Why.** A verify pass of the pair reads its BF16 vocabulary half (1.27 GB a card) once a round,
//! about 2.2 ms at the card's stream rate. Its MXFP4 copy is a quarter of the bytes. The rows the
//! host reads then hold MXFP4 logits everywhere except on the candidates the rerank touched: every
//! slice's sixteen largest, which hold the BF16 head's own logit (single-precision activation,
//! single-precision sum). Every other logit of the row is then set to negative infinity, so a row
//! holds exactly its candidates' BF16 logits: the greedy choice (the card's argmax, the host's
//! walk, a draft's selector) is the largest BF16 logit among the candidates, which is the BF16
//! head's own choice whenever that token is among a slice's sixteen largest MXFP4 logits. An
//! approximate logit outside the candidates can never win (S20 review: before the mask, a
//! non-candidate the MXFP4 head overestimated could).
//!
//! **The plan**: `F32Top16` over each row's slices (one dispatch a row, the slices its
//! workgroups), then a copy of negative infinity over every row's slice of the vocabulary, then
//! [`Program::Bf16Rerank`] over every candidate of every row, which writes the exact logit beside
//! the candidate and over the masked one in the row.

use crate::kernels::program::{Dispatch, Program};

/// Candidates `F32Top16` answers a slice: the rerank reads them sixteen a slice.
pub const SLICE_CANDIDATES: usize = 16;
/// The longest slice `F32Top16` holds in its registers (`kernel-forge`'s `RESIDENT_ELEMENTS`).
pub const RESIDENT_SLICE: usize = 8_192;
/// Workgroup of the rerank: four waves, a candidate each (`kernel-forge`'s `rerank::THREADS`).
pub const RERANK_THREADS: usize = 128;
/// Steps a batch of the rerank's loads covers; a row's steps are a whole number of them.
pub const RERANK_BATCH_STEPS: usize = 4;
/// Where the rerank reads its words (`kernel-forge`'s `rerank` arguments).
pub const RERANK_VALUES_ARGUMENT: usize = 0;
pub const RERANK_INDICES_ARGUMENT: usize = 8;
pub const RERANK_ACTIVATION_ARGUMENT: usize = 16;
pub const RERANK_WEIGHTS_ARGUMENT: usize = 24;
pub const RERANK_STEPS_ARGUMENT: usize = 32;
pub const RERANK_CANDIDATE_SHIFT_ARGUMENT: usize = 36;
pub const RERANK_SLICE_ARGUMENT: usize = 40;
pub const RERANK_SCATTER_ARGUMENT: usize = 48;
pub const RERANK_SCATTER_STRIDE_ARGUMENT: usize = 56;

/// **The slices a head row of `rows` is cut into**: the fewest, a power of two, whose slices are
/// whole multiples of four of at most [`RESIDENT_SLICE`] elements. `None` when no power of two up
/// to sixty-four cuts it so.
pub fn slices_of(rows: usize) -> Option<usize> {
    (0..=6).map(|shift| 1usize << shift).find(|slices| {
        rows.is_multiple_of(*slices)
            && (rows / slices).is_multiple_of(4)
            && rows / slices <= RESIDENT_SLICE
    })
}

/// The buffers a rerank of `rows` rows of `slices` slices writes: the candidates' indices and their
/// values, `u32` and `f32` `[rows, slices, 16]`.
pub fn candidate_bytes(rows: usize, slices: usize) -> usize {
    rows * slices * SLICE_CANDIDATES * 4
}

/// **One head's rerank**, as the plan of a pass ends it.
#[derive(Clone, Copy, Debug)]
pub struct Rerank {
    /// The approximate logits: row `r` at `logits + r * logits_stride` bytes, `vocabulary` of them.
    pub logits: u64,
    pub logits_stride: usize,
    pub vocabulary: usize,
    pub rows: usize,
    /// The half-precision activation tile the head read (row `r` its token `r`).
    pub activation: u64,
    /// The resident BF16 head over the same `vocabulary` rows, and the steps of 256 a row holds.
    pub weights: u64,
    pub steps: usize,
    /// Where the candidates' indices and values go ([`candidate_bytes`] each).
    pub indices: u64,
    pub values: u64,
    /// `vocabulary` single-precision negative infinities, copied over each row before the rerank
    /// writes its candidates back.
    pub mask: u64,
}

/// Bytes the copy of one row's mask moves a workgroup (`CopyFlat`'s quads of sixteen bytes).
const MASK_QUAD_BYTES: usize = crate::kernels::chunk::COPY_QUAD_BYTES;
const MASK_QUADS_PER_WORKGROUP: usize = crate::kernels::chunk::COPY_QUADS_PER_WORKGROUP;

/// The bytes of a mask of `vocabulary` logits ([`Rerank::mask`]): whole quads.
#[must_use]
pub const fn mask_bytes(vocabulary: usize) -> usize {
    (vocabulary * 4).next_multiple_of(MASK_QUAD_BYTES)
}

/// **The rerank's dispatches**, or `None` when the head's rows cannot be sliced or its steps are not
/// whole batches: a top sixteen of every slice (one dispatch a row, the first waiting), the mask
/// over every row (the first copy waiting for every scan), then the rerank of every candidate,
/// which waits for them all.
pub fn rerank_plan(rerank: &Rerank) -> Option<Vec<Dispatch>> {
    let slices = slices_of(rerank.vocabulary)?;
    if rerank.rows == 0
        || !rerank.steps.is_multiple_of(RERANK_BATCH_STEPS)
        || !(rerank.vocabulary * 4).is_multiple_of(MASK_QUAD_BYTES)
    {
        return None;
    }
    let slice = rerank.vocabulary / slices;
    let per_row = slices * SLICE_CANDIDATES;
    let mut plan = Vec::with_capacity(rerank.rows + 1);
    for row in 0..rerank.rows {
        plan.push(Dispatch {
            program: Program::F32Top16,
            barrier: row == 0,
            workgroups: slices as u32,
            arguments: vec![
                (0, rerank.indices + (row * per_row * 4) as u64),
                (8, rerank.values + (row * per_row * 4) as u64),
                (16, rerank.logits + (row * rerank.logits_stride) as u64),
                (24, (slice as u64) | ((slice as u64) << 32)),
            ],
        });
    }
    let quads = rerank.vocabulary * 4 / MASK_QUAD_BYTES;
    for row in 0..rerank.rows {
        plan.push(Dispatch {
            program: Program::CopyFlat,
            barrier: row == 0,
            workgroups: quads.div_ceil(MASK_QUADS_PER_WORKGROUP) as u32,
            arguments: vec![
                (0, rerank.logits + (row * rerank.logits_stride) as u64),
                (8, rerank.mask),
                (16, quads as u64),
            ],
        });
    }
    let candidates = rerank.rows * per_row;
    plan.push(Dispatch {
        program: Program::Bf16Rerank,
        barrier: true,
        workgroups: (candidates / (RERANK_THREADS / 32)) as u32,
        arguments: vec![
            (RERANK_VALUES_ARGUMENT, rerank.values),
            (RERANK_INDICES_ARGUMENT, rerank.indices),
            (RERANK_ACTIVATION_ARGUMENT, rerank.activation),
            (RERANK_WEIGHTS_ARGUMENT, rerank.weights),
            (
                RERANK_STEPS_ARGUMENT,
                rerank.steps as u64 | (u64::from(per_row.trailing_zeros()) << 32),
            ),
            (RERANK_SLICE_ARGUMENT, slice as u64),
            (RERANK_SCATTER_ARGUMENT, rerank.logits),
            (RERANK_SCATTER_STRIDE_ARGUMENT, rerank.logits_stride as u64),
        ],
    });
    Some(plan)
}

/// **The reranks' arithmetic, restated on the host** (the card tests' references): a candidate's
/// base logit as `Bf16Rerank` and `Q6Rerank` compute it, bit for bit where no operand or partial sum
/// is subnormal (the programs run with single-precision subnormals flushed).
#[cfg(test)]
pub(crate) mod reference {
    pub(crate) use crate::kernels::gemm::Q6_BLOCK_BYTES;
    use crate::kernels::gemm::{HALF_LANE_ORDER, half_value};
    use crate::kernels::resident::INTERLEAVE;

    /// **The sum of `weights` times `activations` in a rerank's order**: lane `l` of a wave adds
    /// elements `16 (l mod 16) + 8 (l / 16) + HALF_LANE_ORDER[p]` of every 256-value step, `p` and the
    /// steps ascending, by one fused multiply-add each (`activation * weight + sum`); the lanes are
    /// then folded by the permutation network as lane zero sees it (neighbours, pairs, the half-row
    /// mirror, the row mirror, then the other row's lane zero).
    pub(crate) fn lane_sum(weights: &[f32], activations: &[f32]) -> f32 {
        assert_eq!(weights.len(), activations.len());
        let mut lanes = [0.0_f32; 32];
        for (lane, sum) in lanes.iter_mut().enumerate() {
            let first = 16 * (lane % 16) + 8 * (lane / 16);
            for step in 0..weights.len() / 256 {
                for order in HALF_LANE_ORDER {
                    let at = 256 * step + first + order;
                    *sum = activations[at].mul_add(weights[at], *sum);
                }
            }
        }
        let fold = |lanes: [f32; 32], partner: fn(usize) -> usize| {
            std::array::from_fn::<f32, 32, _>(|lane| lanes[lane] + lanes[partner(lane)])
        };
        let lanes = fold(lanes, |lane| lane ^ 1);
        let lanes = fold(lanes, |lane| lane ^ 2);
        let lanes = fold(lanes, |lane| (lane & !7) | (7 - (lane & 7)));
        let lanes = fold(lanes, |lane| (lane & !15) | (15 - (lane & 15)));
        lanes[0] + lanes[16]
    }

    /// **Row `row` of a resident `Q6_K` head** (rows in groups of 32, each 256-value step the whole
    /// 210-byte block) of `steps` steps, decoded by the registry (`dequantize_row_q6_K`'s values).
    pub(crate) fn q6_row(head: &[u8], row: usize, steps: usize) -> Vec<f32> {
        use tenta_quant::{
            BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry,
            RegisteredSemanticRef, ScalarByteOrder, decode_block, standard_alias,
        };
        let registry = NumericRegistry::with_standard_formats().expect("the registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-q6-k").expect("the Q6_K alias"))
                .expect("the Q6_K body"),
        )
        .expect("the Q6_K reference");
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: steps as u64,
            input_bytes: (steps * Q6_BLOCK_BYTES) as u64,
            output_elements: (steps * 256) as u64,
        });
        let mut values = Vec::with_capacity(steps * 256);
        for step in 0..steps {
            let at = (row / INTERLEAVE) * steps * INTERLEAVE * Q6_BLOCK_BYTES
                + step * INTERLEAVE * Q6_BLOCK_BYTES
                + (row % INTERLEAVE) * Q6_BLOCK_BYTES;
            let mut words = [0_u32; 256];
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: &head[at..at + Q6_BLOCK_BYTES],
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut words,
                &mut budget,
            )
            .expect("a Q6_K block");
            values.extend(words.iter().map(|bits| f32::from_bits(*bits)));
        }
        values
    }

    /// **`rows` rows of a stored `Q6_K` tensor laid out as a resident head**: block `(row, step)` at
    /// `(row / 32) steps 32 210 + step 32 210 + (row mod 32) 210`, every byte as stored.
    pub(crate) fn q6_resident(stored: &[u8], rows: usize, steps: usize) -> Vec<u8> {
        let mut resident = vec![0_u8; rows.next_multiple_of(INTERLEAVE) * steps * Q6_BLOCK_BYTES];
        for row in 0..rows {
            for step in 0..steps {
                let from = (row * steps + step) * Q6_BLOCK_BYTES;
                let at = (row / INTERLEAVE) * steps * INTERLEAVE * Q6_BLOCK_BYTES
                    + step * INTERLEAVE * Q6_BLOCK_BYTES
                    + (row % INTERLEAVE) * Q6_BLOCK_BYTES;
                resident[at..at + Q6_BLOCK_BYTES]
                    .copy_from_slice(&stored[from..from + Q6_BLOCK_BYTES]);
            }
        }
        resident
    }

    /// **Token `token`'s row of a half-precision activation tile** of `columns`
    /// (`gemm::reference_half_activation_tile`'s layout), each half widened.
    pub(crate) fn tile_row(tile: &[u8], token: usize, columns: usize) -> Vec<f32> {
        let steps = columns / 256;
        (0..columns)
            .map(|column| {
                let (step, inner) = (column / 256, column % 256);
                let at = ((token / 16) * steps + step) * 8192
                    + (inner / 16) * 512
                    + ((inner % 16) / 8) * 256
                    + (token % 16) * 16
                    + 2 * HALF_LANE_ORDER[inner % 8];
                half_value(u16::from_le_bytes([tile[at], tile[at + 1]]))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The host's reading of the half tile is the tile's writing, inverted** (the card tests read the
    /// weighted pre-write rows back through it): every value of 32 rows of 512 columns, each a distinct
    /// half, comes back at its own token and column.
    #[test]
    fn the_tile_reader_inverts_the_tile_writer() {
        let rows: Vec<Vec<f32>> = (0..32)
            .map(|token| {
                (0..512)
                    .map(|column| (token * 512 + column) as f32 / 64.0)
                    .collect()
            })
            .collect();
        let tile =
            crate::kernels::gemm::reference_half_activation_tile(&rows, 512).expect("a tile");
        for (token, row) in rows.iter().enumerate() {
            let back = reference::tile_row(&tile, token, 512);
            for (column, value) in row.iter().enumerate() {
                let expected =
                    crate::kernels::gemm::half_value(crate::kernels::gemm::half_bits(*value));
                assert_eq!(back[column], expected, "token {token} column {column}");
            }
        }
    }

    #[test]
    fn a_pair_cards_head_half_is_cut_into_resident_slices() {
        assert_eq!(slices_of(124_160), Some(16));
        assert_eq!(slices_of(248_320), Some(32));
        assert_eq!(slices_of(8_192), Some(1));
        assert_eq!(slices_of(6), None);
    }

    #[test]
    fn the_plan_scans_every_row_then_reranks_every_candidate() {
        let plan = rerank_plan(&Rerank {
            logits: 0x1000,
            logits_stride: 248_320 * 4,
            vocabulary: 124_160,
            rows: 8,
            activation: 0x2000,
            weights: 0x3000,
            steps: 20,
            indices: 0x4000,
            values: 0x5000,
            mask: 0x6000,
        })
        .expect("a plan");
        assert_eq!(plan.len(), 17);
        assert!(plan[0].barrier && !plan[1].barrier);
        // every row masked after every scan, before the rerank
        for row in 0..8 {
            let copy = &plan[8 + row];
            assert_eq!(copy.program, Program::CopyFlat);
            assert_eq!(copy.barrier, row == 0);
            assert!(
                copy.arguments
                    .contains(&(0, 0x1000 + (row * 248_320 * 4) as u64))
            );
            assert!(copy.arguments.contains(&(8, 0x6000)));
            assert!(copy.arguments.contains(&(16, (124_160 * 4 / 16) as u64)));
        }
        assert!(plan[16].barrier);
        assert_eq!(plan[16].program, Program::Bf16Rerank);
        // eight rows of sixteen slices of sixteen candidates, four a workgroup
        assert_eq!(plan[16].workgroups, 8 * 256 / 4);
    }

    /// **The rerank plan's packed arguments** (S20 review): each row's scan reads its own row and
    /// writes its own candidates, the slice length packed twice, and the rerank packs the
    /// candidates' shift beside the steps.
    #[test]
    fn the_plans_arguments_place_every_row_and_pack_the_candidate_shift() {
        let rerank = Rerank {
            logits: 0x10_0000,
            logits_stride: 248_320 * 4,
            vocabulary: 248_320,
            rows: 3,
            activation: 0x2000,
            weights: 0x3000,
            steps: 20,
            indices: 0x4000,
            values: 0x5000,
            mask: 0x6000,
        };
        let plan = rerank_plan(&rerank).expect("a plan");
        let slice = 248_320 / 32;
        let per_row = 32 * SLICE_CANDIDATES;
        for (row, scan) in plan.iter().take(3).enumerate() {
            assert_eq!(scan.program, Program::F32Top16);
            assert_eq!(scan.workgroups, 32);
            assert!(
                scan.arguments
                    .contains(&(0, 0x4000 + (row * per_row * 4) as u64))
            );
            assert!(
                scan.arguments
                    .contains(&(8, 0x5000 + (row * per_row * 4) as u64))
            );
            assert!(
                scan.arguments
                    .contains(&(16, 0x10_0000 + (row * 248_320 * 4) as u64))
            );
            assert!(
                scan.arguments
                    .contains(&(24, slice as u64 | ((slice as u64) << 32)))
            );
        }
        let last = plan.last().expect("the rerank");
        assert!(last.arguments.contains(&(
            RERANK_STEPS_ARGUMENT,
            20 | (u64::from(per_row.trailing_zeros()) << 32)
        )));
        assert!(
            last.arguments
                .contains(&(RERANK_SLICE_ARGUMENT, slice as u64))
        );
        assert!(
            last.arguments
                .contains(&(RERANK_SCATTER_ARGUMENT, 0x10_0000))
        );
        assert!(
            last.arguments
                .contains(&(RERANK_SCATTER_STRIDE_ARGUMENT, 248_320 * 4))
        );
        assert_eq!(
            last.workgroups as usize,
            3 * per_row / (RERANK_THREADS / 32)
        );
        // steps that are not whole batches, no rows, or an unsliceable head refuse
        assert!(
            rerank_plan(&Rerank {
                steps: 21,
                ..rerank
            })
            .is_none()
        );
        assert!(rerank_plan(&Rerank { rows: 0, ..rerank }).is_none());
        assert!(
            rerank_plan(&Rerank {
                vocabulary: 6,
                ..rerank
            })
            .is_none()
        );
    }
}
