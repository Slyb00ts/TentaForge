// =============================================================================
// File: stack.rs
// Description: One MiniCPM-4 stack of the oracle: its layers' weights and its pass, bidirectional within equal segments (the local encoder, the DiT) or causal over a seat's keys and values (the two LMs).
// Example: let hidden = stack.forward(&x, tokens, Mixing::Segments { length: 11 })?;
// =============================================================================

use super::math::{attend, linear_new, rms_norm, rotate, silu};
use crate::shape::StackShape;
use crate::weights::{GgufTensors, WeightMatrix};
use tenta_tts::TtsRefusal;
use tenta_tts::voxcpm2::tables::rope_angles;

/// One decoder layer's weights.
pub struct StackLayer {
    attn_norm: Vec<f32>,
    q: WeightMatrix,
    k: WeightMatrix,
    v: WeightMatrix,
    o: WeightMatrix,
    ffn_norm: Vec<f32>,
    gate: WeightMatrix,
    up: WeightMatrix,
    down: WeightMatrix,
}

/// **A stack's weights**: its layers, its final norm and the rotation's factors.
pub struct Stack {
    pub shape: StackShape,
    layers: Vec<StackLayer>,
    output_norm: Vec<f32>,
    theta: f32,
    factors: Vec<f32>,
}

/// One seat's keys and values of a causal stack, a layer at a time, `positions × kv_width` each.
#[derive(Clone, Debug, Default)]
pub struct StackCache {
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
    pub positions: usize,
}

/// How a pass's tokens see each other.
pub enum Mixing<'a> {
    /// Every token sees every token of its segment of `length` (the local encoder's 5, the DiT's 11);
    /// positions count from zero within a segment.
    Segments { length: usize },
    /// The tokens follow the seat's cache at its next positions, each seeing the cache and the tokens before it.
    Causal { cache: &'a mut StackCache },
}

impl Stack {
    /// Reads a stack's weights.
    ///
    /// # Errors
    ///
    /// A tensor absent or of another shape.
    pub fn load(
        file: &mut GgufTensors,
        shape: &StackShape,
        theta: f32,
        factors: &[f32],
    ) -> Result<Self, TtsRefusal> {
        let stem = shape.stem;
        let width = shape.width;
        let mut layers = Vec::with_capacity(shape.layers);
        for layer in 0..shape.layers {
            let name = |part: &str| format!("{stem}.blk.{layer}.{part}.weight");
            layers.push(StackLayer {
                attn_norm: file.floats(&name("attn_norm"), &[width])?,
                q: file.matrix(&name("attn_q"), shape.q_width(), width)?,
                k: file.matrix(&name("attn_k"), shape.kv_width(), width)?,
                v: file.matrix(&name("attn_v"), shape.kv_width(), width)?,
                o: file.matrix(&name("attn_output"), width, shape.q_width())?,
                ffn_norm: file.floats(&name("ffn_norm"), &[width])?,
                gate: file.matrix(&name("ffn_gate"), shape.ffn, width)?,
                up: file.matrix(&name("ffn_up"), shape.ffn, width)?,
                down: file.matrix(&name("ffn_down"), width, shape.ffn)?,
            });
        }
        Ok(Self {
            shape: shape.clone(),
            layers,
            output_norm: file.floats(&format!("{stem}.output_norm.weight"), &[width])?,
            theta,
            factors: factors.to_vec(),
        })
    }

    /// An empty cache for one seat.
    #[must_use]
    pub fn new_cache(&self) -> StackCache {
        StackCache {
            keys: vec![Vec::new(); self.shape.layers],
            values: vec![Vec::new(); self.shape.layers],
            positions: 0,
        }
    }

    /// **The stack's pass** over `tokens` rows of `x`: every layer, then the final norm.
    #[must_use]
    pub fn forward(&self, x: &[f32], tokens: usize, mut attention: Mixing<'_>) -> Vec<f32> {
        let shape = &self.shape;
        let width = shape.width;
        let (q_width, kv_width) = (shape.q_width(), shape.kv_width());
        let start = match &attention {
            Mixing::Causal { cache } => cache.positions,
            Mixing::Segments { .. } => 0,
        };
        let position_of = |token: usize| match &attention {
            Mixing::Segments { length } => token % (*length).max(1),
            Mixing::Causal { .. } => start + token,
        };
        let angles: Vec<(Vec<f32>, Vec<f32>)> = if shape.rope {
            (0..tokens)
                .map(|token| rope_angles(position_of(token), self.theta, &self.factors))
                .collect()
        } else {
            Vec::new()
        };
        let mut hidden = x.to_vec();
        let mut normed = vec![0.0f32; tokens * width];
        for (index, layer) in self.layers.iter().enumerate() {
            rms_norm(&hidden, &layer.attn_norm, shape.eps, &mut normed);
            let mut q = linear_new(&normed, tokens, &layer.q, None);
            let mut k = linear_new(&normed, tokens, &layer.k, None);
            let v = linear_new(&normed, tokens, &layer.v, None);
            for ((token_q, token_k), (cos, sin)) in q
                .chunks_exact_mut(q_width)
                .zip(k.chunks_exact_mut(kv_width))
                .zip(angles.iter())
            {
                rotate(token_q, shape.head_dim, cos, sin);
                rotate(token_k, shape.head_dim, cos, sin);
            }
            let mut mixed = vec![0.0f32; tokens * q_width];
            match &mut attention {
                Mixing::Segments { length } => {
                    let length = (*length).max(1);
                    for ((keys, values), (queries, outs)) in k
                        .chunks(length * kv_width)
                        .zip(v.chunks(length * kv_width))
                        .zip(
                            q.chunks(length * q_width)
                                .zip(mixed.chunks_mut(length * q_width)),
                        )
                    {
                        let count = keys.len() / kv_width.max(1);
                        for (query, out) in queries
                            .chunks_exact(q_width)
                            .zip(outs.chunks_exact_mut(q_width))
                        {
                            attend(
                                query,
                                keys,
                                values,
                                count,
                                shape.heads,
                                shape.kv_heads,
                                shape.head_dim,
                                out,
                            );
                        }
                    }
                }
                Mixing::Causal { cache } => {
                    let (Some(keys), Some(values)) =
                        (cache.keys.get_mut(index), cache.values.get_mut(index))
                    else {
                        continue;
                    };
                    keys.extend_from_slice(&k);
                    values.extend_from_slice(&v);
                    for (token, (query, out)) in q
                        .chunks_exact(q_width)
                        .zip(mixed.chunks_exact_mut(q_width))
                        .enumerate()
                    {
                        let count = start + token + 1;
                        attend(
                            query,
                            keys,
                            values,
                            count,
                            shape.heads,
                            shape.kv_heads,
                            shape.head_dim,
                            out,
                        );
                    }
                }
            }
            let projected = linear_new(&mixed, tokens, &layer.o, None);
            for (h, p) in hidden.iter_mut().zip(&projected) {
                *h += p;
            }
            rms_norm(&hidden, &layer.ffn_norm, shape.eps, &mut normed);
            let gate = linear_new(&normed, tokens, &layer.gate, None);
            let up = linear_new(&normed, tokens, &layer.up, None);
            let product: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
            let down = linear_new(&product, tokens, &layer.down, None);
            for (h, d) in hidden.iter_mut().zip(&down) {
                *h += d;
            }
        }
        if let Mixing::Causal { cache } = attention {
            cache.positions += tokens;
        }
        let mut out = vec![0.0f32; tokens * width];
        rms_norm(&hidden, &self.output_norm, shape.eps, &mut out);
        out
    }
}
