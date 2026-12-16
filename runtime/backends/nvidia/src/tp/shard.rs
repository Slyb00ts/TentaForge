// =============================================================================
// File: shard.rs
// Description: What one rank of a tensor group of the hybrid Qwen 3.8 holds: its plan (feed-forward rows, value
//              heads and the key heads they read, query and key/value heads), its `EngineShape`, and a
//              `WeightSource` that answers its slice of every tensor of the whole model's source.
// Example: let plans = plans(&shape, 4)?; let shard = ShardSource { inner: &mut source, shape, plan: &plans[1] };
// =============================================================================

use std::ops::Range;

use tenta_tensor_parallel::residency::{OwnHeadsShape, OwnHeadsShare};

use crate::emitter::kernels::mxfp4_gemm_s8::CANONICAL_PIECES;
use crate::engine::{EngineError, EngineShape, Mxfp4Weight, WeightSource};

type R<T> = Result<T, EngineError>;

/// Rows of the product's tile: a row share is whole tiles.
pub(crate) const ROW_TILE: usize = 16;
/// Elements a piece of a split contraction is a multiple of (the product's four-block turn).
const PIECE_GRANULE: usize = 128;

fn refused(what: String) -> EngineError {
    EngineError(what)
}

/// One rank's share of the model: the shared rule's own-heads share
/// ([`tenta_tensor_parallel::residency::OwnHeadsShape::shares`]), held to whole canonical pieces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RankPlan {
    pub share: OwnHeadsShare,
}

impl RankPlan {
    /// The shape the rank's engine runs: the whole model's with its own heads and feed-forward width.
    pub fn shape(&self, whole: &EngineShape) -> EngineShape {
        let share = &self.share;
        EngineShape {
            q_heads: share.query_heads.len() as u32,
            kv_heads: share.kv_heads.len() as u32,
            key_heads: share.key_heads.len() as u32,
            value_heads: share.value_heads.len() as u32,
            feed_forward: share.feed_forward.len() as u32,
            ..*whole
        }
    }
}

/// The whole model as the shared residency rule's own-heads cut reads it.
pub(crate) fn own_heads_shape(shape: &EngineShape) -> OwnHeadsShape {
    OwnHeadsShape {
        layers: shape.layers,
        interval: shape.interval,
        hidden: shape.hidden as usize,
        feed_forward: shape.feed_forward as usize,
        vocabulary: shape.vocabulary as usize,
        query_heads: shape.q_heads as usize,
        kv_heads: shape.kv_heads as usize,
        head_dim: shape.head_dim as usize,
        recurrence: tenta_tensor_parallel::residency::RecurrenceFacts {
            value_heads: shape.value_heads as usize,
            key_heads: shape.key_heads as usize,
            state: shape.width as usize,
        },
        taps: shape.taps as usize,
        row_tile: ROW_TILE,
    }
}

/// Refuses a share of a split contraction of `k` elements that is not rank `rank`'s whole canonical pieces: the
/// `rank`-th of `ranks` equal slices, each piece of `k / 8` a multiple of the product's granule.
fn whole_pieces(what: &str, share: &Range<usize>, k: usize, rank: usize, ranks: usize) -> R<()> {
    let pieces = CANONICAL_PIECES as usize;
    let canonical = rank * k / ranks..(rank + 1) * k / ranks;
    if !k.is_multiple_of(pieces * PIECE_GRANULE) || *share != canonical {
        return Err(refused(format!(
            "{what}: rank {rank} of {ranks} holds columns {share:?} of {k}, not its whole canonical pieces \
             {canonical:?}"
        )));
    }
    Ok(())
}

fn partition(e: tenta_tensor_parallel::error::TensorParallelError) -> EngineError {
    EngineError(format!("{e:?}"))
}

/// Every rank's plan for a group of `ranks` cards (2, 4 or 8, so each holds whole pieces of the canonical eight):
/// the shared rule's own-heads shares (the feed-forward by `feed_forward_shares`, the recurrence by
/// `recurrence_shares`, the attention by `key_head_shares`, so the cards must divide the key/value heads, the head by
/// `row_tile_shares`), each split contraction held to whole pieces.
///
/// # Errors
/// A group size the canonical depth does not divide, or a dimension the partition core refuses or that does not
/// cut into whole canonical pieces.
pub(crate) fn plans(shape: &EngineShape, ranks: usize) -> R<Vec<RankPlan>> {
    if !matches!(ranks, 2 | 4 | 8) {
        return Err(refused(format!(
            "a group of {ranks} cards does not hold whole pieces of the canonical {CANONICAL_PIECES}"
        )));
    }
    let model = own_heads_shape(shape);
    model
        .shares(ranks)
        .map_err(partition)?
        .into_iter()
        .map(|share| {
            let rank = share.rank;
            whole_pieces(
                "ffn_down",
                &share.feed_forward,
                model.feed_forward,
                rank,
                ranks,
            )?;
            whole_pieces(
                "ssm_out",
                &share.value_rows(&model),
                model.recurrence.value_heads * model.recurrence.state,
                rank,
                ranks,
            )?;
            whole_pieces(
                "attn_output",
                &share.output_columns(&model),
                model.query_heads * model.head_dim,
                rank,
                ranks,
            )?;
            Ok(RankPlan { share })
        })
        .collect()
}

/// The rows `ranges` of `w`, in order.
fn rows(w: &Mxfp4Weight, ranges: &[Range<usize>]) -> R<Mxfp4Weight> {
    let (row_data, row_scale) = (w.k as usize / 2, w.k as usize / 32);
    let mut out = Mxfp4Weight {
        data: Vec::new(),
        scale: Vec::new(),
        k: w.k,
        n: 0,
    };
    for range in ranges {
        if range.end > w.n as usize {
            return Err(refused(format!(
                "rows {range:?} of a matrix of {} rows",
                w.n
            )));
        }
        out.data
            .extend_from_slice(&w.data[range.start * row_data..range.end * row_data]);
        out.scale
            .extend_from_slice(&w.scale[range.start * row_scale..range.end * row_scale]);
        out.n += range.len() as u32;
    }
    Ok(out)
}

/// The contraction columns `range` (whole 32-element blocks) of every row of `w`.
fn columns(w: &Mxfp4Weight, range: &Range<usize>) -> R<Mxfp4Weight> {
    let k = w.k as usize;
    if !range.start.is_multiple_of(32) || !range.end.is_multiple_of(32) || range.end > k {
        return Err(refused(format!(
            "columns {range:?} of a contraction of {k} are not whole blocks"
        )));
    }
    let (row_data, row_scale) = (k / 2, k / 32);
    let mut out = Mxfp4Weight {
        data: Vec::with_capacity(w.n as usize * range.len() / 2),
        scale: Vec::with_capacity(w.n as usize * range.len() / 32),
        k: range.len() as u32,
        n: w.n,
    };
    for row in 0..w.n as usize {
        let (data, scale) = (row * row_data, row * row_scale);
        out.data
            .extend_from_slice(&w.data[data + range.start / 2..data + range.end / 2]);
        out.scale
            .extend_from_slice(&w.scale[scale + range.start / 32..scale + range.end / 32]);
    }
    Ok(out)
}

/// `w` with zero rows appended up to `n` (a zero code times any finite scale is zero; the rows are never read).
fn pad_rows(mut w: Mxfp4Weight, n: u32) -> Mxfp4Weight {
    let extra = n.saturating_sub(w.n) as usize;
    w.data.resize(w.data.len() + extra * w.k as usize / 2, 0);
    w.scale.resize(w.scale.len() + extra * w.k as usize / 32, 0);
    w.n = w.n.max(n);
    w
}

fn expect_rows(name: &str, w: &Mxfp4Weight, n: usize) -> R<()> {
    if w.n as usize == n {
        Ok(())
    } else {
        Err(refused(format!(
            "{name} has {} rows where the shape names {n}",
            w.n
        )))
    }
}

/// The rank's slice of every tensor of `inner` (the whole model, `shape`), as [`RankPlan`] cuts it; every tensor
/// the plan does not split (embedding, head, norms, `ssm_norm`) whole.
pub(crate) struct ShardSource<'a> {
    pub inner: &'a mut dyn WeightSource,
    pub shape: EngineShape,
    pub plan: &'a RankPlan,
}

/// The part of a tensor name after `blk.<layer>.`, or the whole name.
fn suffix(name: &str) -> &str {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .map_or(name, |(_, rest)| rest)
}

impl WeightSource for ShardSource<'_> {
    /// A launch word every rank reads whole (a cached layer's static scales are the layer's, not a head's).
    fn scalar(&mut self, name: &str) -> R<Option<f32>> {
        self.inner.scalar(name)
    }

    /// The rank's shard's `(k, n)` from the whole tensor's, cut as [`Self::mxfp4`], [`Self::bf16`] and [`Self::f32s`]
    /// cut it, without reading it: rows the share's rows, columns its columns, `ssm_alpha` and `ssm_beta` padded to
    /// a whole tile, a vector's channels or heads the share's.
    fn dims(&mut self, name: &str) -> R<(u32, u32)> {
        let (k, n) = self.inner.dims(name)?;
        let shape = self.shape;
        let model = own_heads_shape(&shape);
        let share = &self.plan.share;
        let length = |ranges: &[Range<usize>]| ranges.iter().map(Range::len).sum::<usize>();
        let narrow = |value: usize| {
            u32::try_from(value).map_err(|_| refused(format!("{name}: a shard past 32 bits")))
        };
        let rows = |ranges: &[Range<usize>]| -> R<(u32, u32)> {
            if ranges.iter().any(|range| range.end > n as usize) {
                return Err(refused(format!("rows {ranges:?} of a matrix of {n} rows")));
            }
            Ok((k, narrow(length(ranges))?))
        };
        let columns = |range: &Range<usize>| -> R<(u32, u32)> {
            if !range.start.is_multiple_of(32)
                || !range.end.is_multiple_of(32)
                || range.end > k as usize
            {
                return Err(refused(format!(
                    "columns {range:?} of a contraction of {k} are not whole blocks"
                )));
            }
            Ok((narrow(range.len())?, n))
        };
        match suffix(name) {
            "ffn_gate.weight" | "ffn_up.weight" => rows(std::slice::from_ref(&share.feed_forward)),
            "ffn_down.weight" => columns(&share.feed_forward),
            "attn_qkv.weight" => rows(&share.qkv_rows(&model)),
            "attn_gate.weight" => rows(&[share.value_rows(&model)]),
            "ssm_alpha.weight" | "ssm_beta.weight" => {
                let (k, own) = rows(std::slice::from_ref(&share.value_heads))?;
                Ok((
                    k,
                    own.max((share.value_heads.len() as u32).next_multiple_of(ROW_TILE as u32)),
                ))
            }
            "ssm_out.weight" => columns(&share.value_rows(&model)),
            "attn_q.weight" => rows(&[share.query_rows(&model)]),
            "attn_k.weight" | "attn_v.weight" => rows(&[share.kv_rows(&model)]),
            "attn_output.weight" => columns(&share.output_columns(&model)),
            "output.weight" => rows(std::slice::from_ref(&share.head)),
            // the file's `(taps, channels)`: the rank's channels, taps whole
            "ssm_conv1d.weight" => Ok((k, narrow(length(&share.qkv_rows(&model)))?)),
            "ssm_a" | "ssm_dt.bias" => Ok((narrow(share.value_heads.len())?, 1)),
            _ => Ok((k, n)),
        }
    }

    fn mxfp4(&mut self, name: &str) -> R<Mxfp4Weight> {
        let w = self.inner.mxfp4(name)?;
        let shape = self.shape;
        let model = own_heads_shape(&shape);
        let share = &self.plan.share;
        let width = shape.width as usize;
        let head_dim = shape.head_dim as usize;
        let inner = shape.value_heads as usize * width;
        match suffix(name) {
            "ffn_gate.weight" | "ffn_up.weight" => {
                expect_rows(name, &w, shape.feed_forward as usize)?;
                rows(&w, std::slice::from_ref(&share.feed_forward))
            }
            "ffn_down.weight" => columns(&w, &share.feed_forward),
            "attn_qkv.weight" => {
                expect_rows(name, &w, 2 * shape.key_heads as usize * width + inner)?;
                rows(&w, &share.qkv_rows(&model))
            }
            "attn_gate.weight" => {
                expect_rows(name, &w, inner)?;
                rows(&w, &[share.value_rows(&model)])
            }
            "ssm_alpha.weight" | "ssm_beta.weight" => {
                expect_rows(name, &w, shape.value_heads as usize)?;
                let own = rows(&w, std::slice::from_ref(&share.value_heads))?;
                Ok(pad_rows(
                    own,
                    (share.value_heads.len() as u32).next_multiple_of(ROW_TILE as u32),
                ))
            }
            "ssm_out.weight" => columns(&w, &share.value_rows(&model)),
            "attn_q.weight" => {
                expect_rows(name, &w, shape.q_heads as usize * 2 * head_dim)?;
                rows(&w, &[share.query_rows(&model)])
            }
            "attn_k.weight" | "attn_v.weight" => {
                expect_rows(name, &w, shape.kv_heads as usize * head_dim)?;
                rows(&w, &[share.kv_rows(&model)])
            }
            "attn_output.weight" => columns(&w, &share.output_columns(&model)),
            _ => Ok(w),
        }
    }

    fn bf16(&mut self, name: &str) -> R<Vec<u8>> {
        let whole = self.inner.bf16(name)?;
        if name != "output.weight" {
            return Ok(whole);
        }
        // `[vocabulary][hidden]`: the rank's rows; the last tile may be clipped
        let row = self.shape.hidden as usize * 2;
        if whole.len() != self.shape.vocabulary as usize * row {
            return Err(refused(format!(
                "{name} holds {} bytes, not {} rows of {row}",
                whole.len(),
                self.shape.vocabulary
            )));
        }
        let head = &self.plan.share.head;
        Ok(whole[head.start * row..head.end * row].to_vec())
    }

    fn f32s(&mut self, name: &str) -> R<Vec<u8>> {
        let whole = self.inner.f32s(name)?;
        let share = &self.plan.share;
        let values = &share.value_heads;
        match suffix(name) {
            "ssm_conv1d.weight" => {
                // `[channel][tap]`: the rank's channels, taps whole
                let taps = self.shape.taps as usize * 4;
                let channels = 2 * (self.shape.key_heads * self.shape.width) as usize
                    + (self.shape.value_heads * self.shape.width) as usize;
                if whole.len() != channels * taps {
                    return Err(refused(format!(
                        "{name} holds {} bytes, not {channels} channels of {taps}",
                        whole.len()
                    )));
                }
                Ok(share
                    .qkv_rows(&own_heads_shape(&self.shape))
                    .iter()
                    .flat_map(|range| &whole[range.start * taps..range.end * taps])
                    .copied()
                    .collect())
            }
            "ssm_a" | "ssm_dt.bias" => {
                if whole.len() != self.shape.value_heads as usize * 4 {
                    return Err(refused(format!(
                        "{name} holds {} bytes, not one f32 a value head",
                        whole.len()
                    )));
                }
                Ok(whole[values.start * 4..values.end * 4].to_vec())
            }
            _ => Ok(whole),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// The hybrid Qwen 3.8 27B's shape.
    fn qwen38_27b() -> EngineShape {
        EngineShape {
            layers: 64,
            hidden: 5120,
            q_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            rotary_dim: 64,
            rope_base: 1.0e7,
            eps: 1.0e-6,
            width: 128,
            key_heads: 16,
            value_heads: 48,
            taps: 4,
            interval: 4,
            vocabulary: 248_320,
            feed_forward: 17_408,
        }
    }

    #[test]
    fn four_ranks_of_the_27b_hold_whole_pieces_of_every_split_contraction() {
        let shape = qwen38_27b();
        let plans = plans(&shape, 4).unwrap();
        for (rank, plan) in plans.iter().enumerate() {
            assert_eq!(plan.share.feed_forward, 4352 * rank..4352 * (rank + 1));
            assert_eq!(plan.share.value_heads, 12 * rank..12 * (rank + 1));
            assert_eq!(plan.share.query_heads, 6 * rank..6 * (rank + 1));
            assert_eq!(plan.share.kv_heads, rank..rank + 1);
            let local = plan.shape(&shape);
            assert_eq!(
                (
                    local.q_heads,
                    local.kv_heads,
                    local.key_heads,
                    local.value_heads
                ),
                (6, 1, 12, 12)
            );
            assert_eq!(local.feed_forward, 4352);
            assert_eq!(plan.share.head, 62_080 * rank..62_080 * (rank + 1));
        }
        // value head v reads key head v mod 16: rank 1's heads 12..24 read 12..16 then 0..8, all distinct
        assert_eq!(
            plans[1].share.key_heads,
            [12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(plans[3].share.key_heads, (4..16).collect::<Vec<_>>());
        assert!(super::plans(&shape, 3).is_err());
        // eight cards cannot divide four key/value heads
        assert!(super::plans(&shape, 8).is_err());
        assert_eq!(
            super::plans(&shape, 2).unwrap()[1].share.value_heads,
            24..48
        );
    }

    /// `len` bytes, each a function of `name` and its offset.
    fn bytes(name: &str, len: usize) -> Vec<u8> {
        let seed = name
            .bytes()
            .fold(0u64, |h, b| h.wrapping_mul(131).wrapping_add(u64::from(b)));
        (0..len)
            .map(|i| {
                (seed
                    .wrapping_add(i as u64)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    >> 56) as u8
            })
            .collect()
    }

    /// In-memory tensors of a small hybrid model, every byte a function of its name and offset.
    struct Fake {
        mxfp4: BTreeMap<String, (u32, u32)>,
        f32s: BTreeMap<String, usize>,
    }

    impl WeightSource for Fake {
        fn scalar(&mut self, _name: &str) -> R<Option<f32>> {
            Ok(None)
        }
        /// The dims a GGUF states: a matrix `(k, n)`, the head `(hidden, vocabulary)`, the conv `(taps, channels)`,
        /// a vector `(length, 1)`.
        fn dims(&mut self, name: &str) -> R<(u32, u32)> {
            if let Some(&(k, n)) = self.mxfp4.get(name) {
                return Ok((k, n));
            }
            if name == "output.weight" || name == "token_embd.weight" {
                return Ok((1024, 64));
            }
            let len = *self.f32s.get(name).ok_or("unknown")? as u32 / 4;
            Ok(if name.ends_with("ssm_conv1d.weight") {
                (4, len / 4)
            } else {
                (len, 1)
            })
        }

        fn mxfp4(&mut self, name: &str) -> R<Mxfp4Weight> {
            let &(k, n) = self.mxfp4.get(name).ok_or("unknown")?;
            Ok(Mxfp4Weight {
                data: bytes(&format!("{name}d"), (k * n / 2) as usize),
                scale: bytes(&format!("{name}s"), (k * n / 32) as usize),
                k,
                n,
            })
        }

        fn bf16(&mut self, name: &str) -> R<Vec<u8>> {
            // the head and the embedding of a 64-entry vocabulary over a hidden width of 1024
            Ok(bytes(name, 64 * 1024 * 2))
        }

        fn f32s(&mut self, name: &str) -> R<Vec<u8>> {
            let len = *self.f32s.get(name).ok_or("unknown")?;
            Ok(bytes(name, len))
        }
    }

    fn small() -> (EngineShape, Fake) {
        let shape = EngineShape {
            layers: 4,
            hidden: 1024,
            q_heads: 8,
            kv_heads: 4,
            head_dim: 128,
            rotary_dim: 64,
            rope_base: 1.0e7,
            eps: 1.0e-6,
            width: 128,
            key_heads: 4,
            value_heads: 16,
            taps: 4,
            interval: 4,
            vocabulary: 64,
            feed_forward: 2048,
        };
        let (h, w) = (shape.hidden, shape.width);
        let inner = shape.value_heads * w;
        let mut mxfp4 = BTreeMap::new();
        let mut f32s = BTreeMap::new();
        for (name, k, n) in [
            ("blk.0.ffn_gate.weight", h, shape.feed_forward),
            ("blk.0.ffn_up.weight", h, shape.feed_forward),
            ("blk.0.ffn_down.weight", shape.feed_forward, h),
            ("blk.0.attn_qkv.weight", h, 2 * shape.key_heads * w + inner),
            ("blk.0.attn_gate.weight", h, inner),
            ("blk.0.ssm_alpha.weight", h, shape.value_heads),
            ("blk.0.ssm_beta.weight", h, shape.value_heads),
            ("blk.0.ssm_out.weight", inner, h),
            ("blk.3.attn_q.weight", h, shape.q_heads * 2 * shape.head_dim),
            ("blk.3.attn_k.weight", h, shape.kv_heads * shape.head_dim),
            ("blk.3.attn_v.weight", h, shape.kv_heads * shape.head_dim),
            (
                "blk.3.attn_output.weight",
                shape.q_heads * shape.head_dim,
                h,
            ),
        ] {
            mxfp4.insert(name.to_string(), (k, n));
        }
        let channels = (2 * shape.key_heads * w + inner) as usize;
        f32s.insert("blk.0.ssm_conv1d.weight".into(), channels * 4 * 4);
        f32s.insert("blk.0.ssm_a".into(), shape.value_heads as usize * 4);
        f32s.insert("blk.0.ssm_dt.bias".into(), shape.value_heads as usize * 4);
        f32s.insert("blk.0.attn_norm.weight".into(), h as usize * 4);
        (shape, Fake { mxfp4, f32s })
    }

    fn row(w: &Mxfp4Weight, r: usize) -> (Vec<u8>, Vec<u8>) {
        let (d, s) = (w.k as usize / 2, w.k as usize / 32);
        (
            w.data[r * d..(r + 1) * d].to_vec(),
            w.scale[r * s..(r + 1) * s].to_vec(),
        )
    }

    /// **A shard's dims are what its cut reads**: every tensor of the small model, on every rank of a group of four,
    /// has the `(k, n)` the cut gives it (a matrix's, a vector's elements as `k * n`), without reading it.
    ///
    /// **Mutation.** Drop the padding of `ssm_alpha` to a whole tile: its rows differ from the cut's.
    #[test]
    fn a_shards_dims_are_what_its_cut_reads() {
        let (shape, mut fake) = small();
        let plans = plans(&shape, 4).unwrap();
        let names: Vec<String> = fake.mxfp4.keys().chain(fake.f32s.keys()).cloned().collect();
        for plan in &plans {
            let mut shard = ShardSource {
                inner: &mut fake,
                shape,
                plan,
            };
            for name in &names {
                let (k, n) = shard.dims(name).unwrap();
                if name.ends_with(".weight") && !name.contains("norm") && !name.contains("conv1d") {
                    let w = shard.mxfp4(name).unwrap();
                    assert_eq!((k, n), (w.k, w.n), "{name}");
                } else {
                    let bytes = shard.f32s(name).unwrap();
                    assert_eq!(k as usize * n as usize * 4, bytes.len(), "{name}");
                }
            }
            let (k, n) = shard.dims("output.weight").unwrap();
            assert_eq!(
                k as usize * n as usize * 2,
                shard.bf16("output.weight").unwrap().len()
            );
        }
    }

    #[test]
    fn the_ranks_shards_put_together_are_the_whole_tensors() {
        let (shape, mut fake) = small();
        let ranks = 4;
        let plans = plans(&shape, ranks).unwrap();
        let shards = |fake: &mut Fake, name: &str| -> Vec<Mxfp4Weight> {
            plans
                .iter()
                .map(|plan| {
                    ShardSource {
                        inner: &mut *fake,
                        shape,
                        plan,
                    }
                    .mxfp4(name)
                    .unwrap()
                })
                .collect()
        };
        let concat_rows = |parts: &[Mxfp4Weight]| Mxfp4Weight {
            data: parts.iter().flat_map(|p| p.data.clone()).collect(),
            scale: parts.iter().flat_map(|p| p.scale.clone()).collect(),
            k: parts[0].k,
            n: parts.iter().map(|p| p.n).sum(),
        };
        let concat_columns = |parts: &[Mxfp4Weight]| {
            let n = parts[0].n as usize;
            let mut out = Mxfp4Weight {
                data: Vec::new(),
                scale: Vec::new(),
                k: parts.iter().map(|p| p.k).sum(),
                n: n as u32,
            };
            for r in 0..n {
                for p in parts {
                    let (d, s) = row(p, r);
                    out.data.extend(d);
                    out.scale.extend(s);
                }
            }
            out
        };
        for name in [
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.attn_gate.weight",
            "blk.3.attn_q.weight",
            "blk.3.attn_k.weight",
            "blk.3.attn_v.weight",
        ] {
            assert_eq!(
                concat_rows(&shards(&mut fake, name)),
                fake.mxfp4(name).unwrap(),
                "{name}"
            );
        }
        for name in [
            "blk.0.ffn_down.weight",
            "blk.0.ssm_out.weight",
            "blk.3.attn_output.weight",
        ] {
            let parts = shards(&mut fake, name);
            assert!(
                parts.iter().all(|p| p.k == parts[0].k),
                "{name}: equal slices"
            );
            assert_eq!(concat_columns(&parts), fake.mxfp4(name).unwrap(), "{name}");
        }
        // the coefficient products: the own rows, then zero rows to a whole tile
        for name in ["blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight"] {
            let parts = shards(&mut fake, name);
            let own: Vec<Mxfp4Weight> = parts
                .iter()
                .zip(&plans)
                .map(|(p, plan)| {
                    let heads = plan.share.value_heads.len();
                    let padding = rows(p, std::slice::from_ref(&(heads..p.n as usize))).unwrap();
                    assert_eq!(p.n, 16, "{name}: padded to a tile");
                    assert!(padding.data.iter().chain(&padding.scale).all(|&b| b == 0));
                    rows(p, std::slice::from_ref(&(0..heads))).unwrap()
                })
                .collect();
            assert_eq!(concat_rows(&own), fake.mxfp4(name).unwrap(), "{name}");
        }
        // attn_qkv: every rank's value rows together are the whole value rows, and its query and key rows are the
        // whole matrix's rows of the key heads its value heads read
        let name = "blk.0.attn_qkv.weight";
        let whole = fake.mxfp4(name).unwrap();
        let w = shape.width as usize;
        let key_span = shape.key_heads as usize * w;
        let parts = shards(&mut fake, name);
        let mut values = Vec::new();
        for (part, plan) in parts.iter().zip(&plans) {
            let local_keys = plan.share.key_heads.len();
            assert_eq!(part.n as usize, 3 * local_keys * w);
            for (j, &head) in plan.share.key_heads.iter().enumerate() {
                for e in 0..w {
                    assert_eq!(row(part, j * w + e), row(&whole, head * w + e));
                    assert_eq!(
                        row(part, local_keys * w + j * w + e),
                        row(&whole, key_span + head * w + e)
                    );
                }
            }
            values.extend((2 * local_keys * w..part.n as usize).map(|r| row(part, r)));
        }
        let want: Vec<_> = (2 * key_span..whole.n as usize)
            .map(|r| row(&whole, r))
            .collect();
        assert_eq!(values, want);
        // the per-head vectors and the convolution's value channels
        for name in ["blk.0.ssm_a", "blk.0.ssm_dt.bias"] {
            let joined: Vec<u8> = plans
                .iter()
                .flat_map(|plan| {
                    ShardSource {
                        inner: &mut fake,
                        shape,
                        plan,
                    }
                    .f32s(name)
                    .unwrap()
                })
                .collect();
            assert_eq!(joined, fake.f32s(name).unwrap(), "{name}");
        }
        let name = "blk.0.ssm_conv1d.weight";
        let whole = fake.f32s(name).unwrap();
        let taps = 16;
        let mut values = Vec::new();
        for plan in &plans {
            let part = ShardSource {
                inner: &mut fake,
                shape,
                plan,
            }
            .f32s(name)
            .unwrap();
            let local_keys = plan.share.key_heads.len();
            for (j, &head) in plan.share.key_heads.iter().enumerate() {
                let at = |c: usize| c * taps..(c + 1) * taps;
                for e in 0..w {
                    assert_eq!(part[at(j * w + e)], whole[at(head * w + e)]);
                    assert_eq!(
                        part[at(local_keys * w + j * w + e)],
                        whole[at(key_span + head * w + e)]
                    );
                }
            }
            values.extend_from_slice(&part[2 * local_keys * w * taps..]);
        }
        assert_eq!(values, whole[2 * key_span * taps..]);
        // the head's rows together are the head; the embedding is whole
        let joined: Vec<u8> = plans
            .iter()
            .flat_map(|plan| {
                ShardSource {
                    inner: &mut fake,
                    shape,
                    plan,
                }
                .bf16("output.weight")
                .unwrap()
            })
            .collect();
        assert_eq!(joined, fake.bf16("output.weight").unwrap());
        assert_eq!(plans[1].share.head, 16..32);
        // what the plan does not split is whole
        let plan = &plans[2];
        let mut source = ShardSource {
            inner: &mut fake,
            shape,
            plan,
        };
        let (norm, embedding) = (
            source.f32s("blk.0.attn_norm.weight").unwrap(),
            source.bf16("token_embd.weight").unwrap(),
        );
        assert_eq!(norm, fake.f32s("blk.0.attn_norm.weight").unwrap());
        assert_eq!(embedding, fake.bf16("token_embd.weight").unwrap());
    }

    /// Zero tensors of the whole 27B, by their GGUF names, each the size the engine reads.
    struct Zeros27b(EngineShape);

    impl Zeros27b {
        fn matrix_shape(&self, name: &str) -> (u32, u32) {
            let s = self.0;
            let (h, w) = (s.hidden, s.width);
            let inner = s.value_heads * w;
            match suffix(name) {
                "ffn_gate.weight" | "ffn_up.weight" => (h, s.feed_forward),
                "ffn_down.weight" => (s.feed_forward, h),
                "attn_qkv.weight" => (h, 2 * s.key_heads * w + inner),
                "attn_gate.weight" => (h, inner),
                "ssm_alpha.weight" | "ssm_beta.weight" => (h, s.value_heads),
                "ssm_out.weight" => (inner, h),
                "attn_q.weight" => (h, s.q_heads * 2 * s.head_dim),
                "attn_k.weight" | "attn_v.weight" => (h, s.kv_heads * s.head_dim),
                "attn_output.weight" => (s.q_heads * s.head_dim, h),
                other => panic!("no MXFP4 tensor {other}"),
            }
        }
    }

    impl WeightSource for Zeros27b {
        fn scalar(&mut self, _name: &str) -> R<Option<f32>> {
            Ok(None)
        }
        fn mxfp4(&mut self, name: &str) -> R<Mxfp4Weight> {
            let (k, n) = self.matrix_shape(name);
            Ok(Mxfp4Weight {
                data: vec![0; (k as usize / 2) * n as usize],
                scale: vec![0; (k as usize / 32) * n as usize],
                k,
                n,
            })
        }

        fn bf16(&mut self, _name: &str) -> R<Vec<u8>> {
            Ok(vec![
                0;
                self.0.vocabulary as usize * self.0.hidden as usize * 2
            ])
        }

        fn f32s(&mut self, name: &str) -> R<Vec<u8>> {
            let s = self.0;
            let channels = 2 * s.key_heads * s.width + s.value_heads * s.width;
            let floats = match suffix(name) {
                "attn_norm.weight" | "post_attention_norm.weight" | "output_norm.weight" => {
                    s.hidden
                }
                "ssm_conv1d.weight" => channels * s.taps,
                "ssm_a" | "ssm_dt.bias" => s.value_heads,
                "ssm_norm.weight" => s.width,
                "attn_q_norm.weight" | "attn_k_norm.weight" => s.head_dim,
                other => panic!("no f32 tensor {other}"),
            };
            Ok(vec![0; floats as usize * 4])
        }
    }

    /// **What a rank of the 27B loads is the shared rule's own-heads answer** (`tenta_tensor_parallel::residency`,
    /// one rule for the host's ledger, the planner and this backend): at two and four cards each rank's plan is the
    /// rule's share, and the bytes [`ShardSource`] answers for every tensor the engine loads — one recurrent layer
    /// (layer 0) times 48, one attention layer (layer 3) times 16, the embedding, the head and the output norm — are
    /// the rule's [`RankWeightBytes`](tenta_tensor_parallel::residency::RankWeightBytes): MXFP4 rows, the zero rows
    /// of `ssm_alpha`/`ssm_beta` to a whole tile, BF16 and f32 apart (a pair's card 10,828,960,768 bytes, a card of
    /// four 6,687,228,416).
    #[test]
    fn a_ranks_shards_of_the_27b_are_the_residency_rules_bytes() {
        let shape = qwen38_27b();
        let model = own_heads_shape(&shape);
        for (ranks, total) in [(2, 10_560_001_024_u64), (4, 6_687_228_416)] {
            let plans = plans(&shape, ranks).unwrap();
            let shares = model.shares(ranks).unwrap();
            for (plan, share) in plans.iter().zip(&shares) {
                assert_eq!(plan.share, *share);
                let mut zeros = Zeros27b(shape);
                let mut source = ShardSource {
                    inner: &mut zeros,
                    shape,
                    plan,
                };
                let (mut mxfp4, mut padding, mut f32s) = ([0_u64; 2], [0_u64; 2], [0_u64; 2]);
                for (kind, layer) in [(0, 0), (1, 3)] {
                    let n = |s: &str| format!("blk.{layer}.{s}");
                    let planes: &[&str] = if kind == 0 {
                        &["attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out"]
                    } else {
                        &["attn_q", "attn_k", "attn_v", "attn_output"]
                    };
                    for plane in ["ffn_gate", "ffn_up", "ffn_down"].iter().chain(planes) {
                        let w = source.mxfp4(&n(&format!("{plane}.weight"))).unwrap();
                        let bytes = (w.data.len() + w.scale.len()) as u64;
                        if matches!(*plane, "ssm_alpha" | "ssm_beta") {
                            let real = (share.value_heads.len()
                                * (w.k as usize / 2 + w.k as usize / 32))
                                as u64;
                            mxfp4[kind] += real;
                            padding[kind] += bytes - real;
                        } else {
                            mxfp4[kind] += bytes;
                        }
                    }
                    let vectors: &[&str] = if kind == 0 {
                        &[
                            "ssm_conv1d.weight",
                            "ssm_a",
                            "ssm_dt.bias",
                            "ssm_norm.weight",
                        ]
                    } else {
                        &["attn_q_norm.weight", "attn_k_norm.weight"]
                    };
                    for vector in ["attn_norm.weight", "post_attention_norm.weight"]
                        .iter()
                        .chain(vectors)
                    {
                        f32s[kind] += source.f32s(&n(vector)).unwrap().len() as u64;
                    }
                }
                let bf16 = (source.bf16("token_embd.weight").unwrap().len()
                    + source.bf16("output.weight").unwrap().len())
                    as u64;
                let output_norm = source.f32s("output_norm.weight").unwrap().len() as u64;
                let loaded = tenta_tensor_parallel::residency::RankWeightBytes {
                    mxfp4: 48 * mxfp4[0] + 16 * mxfp4[1],
                    padding: 48 * padding[0] + 16 * padding[1],
                    bf16,
                    f32: 48 * f32s[0] + 16 * f32s[1] + output_norm,
                };
                assert_eq!(
                    loaded,
                    model.rank_weight_bytes(share).unwrap(),
                    "rank {} of {ranks}",
                    share.rank
                );
                assert_eq!(loaded.total(), total);
            }
        }
    }
}
