// =============================================================================
// File: encoder.rs
// Description: Independent CPU forward execution of verified Q8/affine Qwen3 and bidirectional Llama/Gemma encoder plans, with one decoded plane and caller-owned FP16 cache and F32 workspace.
// Example: program.encode(&weights, &tokens, CpuEncoderOutput::MeanHidden, &mut scratch)?;
// =============================================================================

use crate::encoder_kernels::{self as kernels, Attention};
use crate::encoder_weights;
use std::io;
use tenta_execution_artifact::{ResidentMetadata, ResidentMetadataSource, ResidentProfileKind};
use tenta_schedule::mixed::{MixedPlan, mixed_geometry, mixed_plan};
use tenta_schedule::plane::{Kind, Plane};

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

fn elements(rows: usize, columns: usize) -> io::Result<usize> {
    rows.checked_mul(columns)
        .ok_or_else(|| invalid("CPU encoder extent overflow"))
}

fn buffer<T: Clone + Default>(length: usize) -> io::Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(length).map_err(io::Error::other)?;
    values.resize(length, T::default());
    Ok(values)
}

pub(crate) struct CpuEncoderProgram {
    pub metadata: ResidentMetadata,
    pub plan: MixedPlan,
    pub has_vocabulary_head: bool,
    pub decoded_elements: usize,
    /// What the load's plan chose for the matrix products.
    pub compute: crate::encoder_int::Compute,
    /// The model's prepared Q8 tiles, when its begin reserved room for them (ADR-0016 amendment of 2026-11-05, proposed).
    pub prepared: Option<std::sync::Arc<crate::encoder_int::PreparedWeights>>,
    /// The rows of the feed-forward computed at a time ([`FEED_TILE_ROWS`]; a test sets the window's length to run the whole-plane path).
    pub feed_tile: usize,
}

pub(crate) enum CpuEncoderOutput<'a> {
    LastHidden,
    MeanHidden,
    SelectedLogits(&'a [u32]),
}

/// **The bytes of one resident step a CPU encoder product reads**, a plane's kind's stride as the plan admits it
/// ([`mixed_plan`], [`mixed_geometry`]); zero for a kind the CPU does not compute.
fn step_bytes(kind: Kind) -> usize {
    match kind {
        Kind::Q8 => 272,
        Kind::Q4 => 144,
        Kind::Q5 => 176,
        Kind::Q6 => 210,
        Kind::Affine(setting) if matches!(setting.bits(), 4 | 8) && setting.group() == 64 => {
            setting.step_bytes()
        }
        _ => 0,
    }
}

/// **What a CPU text encoder admits of its metadata before it plans it**: a text encoder profile without a recurrence,
/// destinations the CPU computes, and affine planes of the settings it computes (scales and biases `F32`, `BF16` or `F16`).
fn admit_metadata(kind: ResidentProfileKind, metadata: &ResidentMetadata) -> io::Result<()> {
    if !matches!(
        kind,
        ResidentProfileKind::Qwen3Dense
            | ResidentProfileKind::LlamaBidirectional
            | ResidentProfileKind::GemmaEmbedding2
    ) || metadata.shape.recurrence.is_some()
        || metadata.sources.iter().any(|s| {
            !matches!(
                s.destination_encoding,
                0 | 3 | 6 | 7 | 8 | 185 | tenta_core_types::encoding_code::Q5_K_RESIDENT
            )
        })
    {
        return Err(invalid(
            "CPU encoder profile or destination is not computed",
        ));
    }
    for source in &metadata.sources {
        if source.destination_encoding != 185 {
            continue;
        }
        if !matches!(
            kind,
            ResidentProfileKind::Qwen3Dense | ResidentProfileKind::GemmaEmbedding2
        ) {
            return Err(invalid(
                "CPU affine destination requires dense Qwen3 or the Gemma encoder",
            ));
        }
        if tenta_execution_artifact::is_affine_sidecar(source) {
            // The resident step carries every scale and bias as `f32`: an `F16` or `BF16`
            // source widens exactly when the producer lays the step out (TF-P02-089).
            if !matches!(source.source_encoding, 0..=2) {
                return Err(invalid(
                    "CPU affine scale and bias require an F32, BF16 or F16 source",
                ));
            }
        } else {
            let setting = tenta_schedule::dense::affine_of(
                source,
                tenta_execution_artifact::AffineScaleEncoding::F32,
            )?;
            if !matches!(setting.bits(), 4 | 8) || setting.group() != 64 {
                return Err(invalid("CPU affine setting is not computed"));
            }
        }
    }
    Ok(())
}

/// **What a CPU text encoder admits of its plan**: the profile's attention (bidirectional unless dense Qwen3), its head
/// norms (unless a Llama encoder) and an embedding table the gather reads.
fn admit_plan(kind: ResidentProfileKind, plan: &MixedPlan) -> io::Result<()> {
    if plan.bidirectional != (kind != ResidentProfileKind::Qwen3Dense)
        || plan.head_norms != (kind != ResidentProfileKind::LlamaBidirectional)
        || !matches!(
            plan.embedding_kind,
            Kind::Q8 | Kind::Q4 | Kind::Q5 | Kind::Q6 | Kind::Affine(_)
        )
    {
        return Err(invalid("CPU encoder attention/head/embedding association"));
    }
    Ok(())
}

/// Every layer plane of a plan, in its layers' order: `Q`, `K`, `V`, the output, the feed-forward's three and
/// EmbeddingGemma 2's per-layer input, gate and projection.
fn layer_planes(plan: &MixedPlan) -> impl Iterator<Item = Plane> + '_ {
    plan.layers.iter().flat_map(|layer| {
        let gemma = layer.gemma.as_ref();
        [
            layer.query,
            layer.key,
            layer.value,
            layer.output,
            Some(layer.ffn_gate),
            Some(layer.ffn_up),
            Some(layer.ffn_down),
            gemma.map(|g| g.input),
            gemma.map(|g| g.gate),
            gemma.map(|g| g.projection),
        ]
        .into_iter()
        .flatten()
    })
}

/// The values of the largest layer plane: the decoded-plane scratch of a program that may decode one.
fn largest_plane(plan: &MixedPlan) -> io::Result<usize> {
    let largest = layer_planes(plan).try_fold(0usize, |largest, plane| {
        elements(plane.rows, plane.columns).map(|n| largest.max(n))
    })?;
    if largest == 0 {
        return Err(invalid("CPU encoder has no layer plane"));
    }
    Ok(largest)
}

/// Whether every layer plane is computed in integers: the mode is integer and each plane's format has an integer
/// product. Then no matrix reads the decoded-plane scratch.
fn every_plane_in_integers(
    metadata: &ResidentMetadata,
    plan: &MixedPlan,
    compute: crate::encoder_int::Compute,
) -> io::Result<bool> {
    if compute != crate::encoder_int::Compute::Int {
        return Ok(false);
    }
    for plane in layer_planes(plan) {
        let (source, _) = locate(metadata, plane)?;
        if crate::encoder_int::format_of(source).is_none() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// **The decoded-plane scratch a sealed program holds** (ADR-0016 amendment of 2026-11-05): the head's one row where every
/// plane is computed in integers (no matrix decodes a plane), else the largest layer plane.
fn decoded_scratch(
    metadata: &ResidentMetadata,
    plan: &MixedPlan,
    compute: crate::encoder_int::Compute,
) -> io::Result<usize> {
    if every_plane_in_integers(metadata, plan, compute)? {
        Ok(plan.shape.hidden)
    } else {
        largest_plane(plan)
    }
}

/// The widest query row of any layer kind (the scratch's query and attention rows).
fn query_width(metadata: &ResidentMetadata, plan: &MixedPlan) -> usize {
    let s = plan.shape;
    metadata
        .attention_kinds
        .iter()
        .map(|a| a.query_heads as usize * a.head_dim as usize)
        .max()
        .unwrap_or(s.query_heads * s.head_dim)
}

/// The widest key row of any layer kind (the scratch's key and value rows and the cache's).
fn key_width(metadata: &ResidentMetadata, plan: &MixedPlan) -> usize {
    metadata
        .attention_kinds
        .iter()
        .map(|a| a.kv_heads as usize * a.head_dim as usize)
        .max()
        .unwrap_or(plan.shape.kv_elements)
}

/// **What sizes a running request's allocations**, read off a plan as [`CpuEncoderProgram::encode_sequences`] runs it:
/// each product's format in `compute` (`None` where it takes the exact path) and its plane's geometry, EmbeddingGemma 2's
/// per-layer products, every layer kind's attention widths, and the scratch's widths (`decoded` its decoded-plane
/// scratch, `feed_tile` the feed-forward's rows at a time).
fn widths_of(
    metadata: &ResidentMetadata,
    plan: &MixedPlan,
    compute: crate::encoder_int::Compute,
    decoded: usize,
    feed_tile: usize,
) -> io::Result<crate::encoder_sizing::RequestWidths> {
    use crate::encoder_sizing::{EncoderProduct, LayerProducts, RequestWidths};
    let s = plan.shape;
    let product = |plane: Plane| -> io::Result<EncoderProduct> {
        let (source, _) = locate(metadata, plane)?;
        Ok(EncoderProduct {
            formats: crate::encoder_sizing::ProductFormats::of(
                if compute == crate::encoder_int::Compute::Int {
                    crate::encoder_int::format_of(source)
                } else {
                    None
                },
            ),
            width: plane.rows,
            columns: plane.columns,
        })
    };
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(plan.layers.len())
        .map_err(io::Error::other)?;
    for layer in &plan.layers {
        let (query, key, head_dim) = layer.gemma.as_ref().map_or(
            (s.query_heads * s.head_dim, s.kv_elements, s.head_dim),
            |g| {
                let a = &g.attention;
                (
                    a.query_heads as usize * a.head_dim as usize,
                    a.kv_heads as usize * a.head_dim as usize,
                    a.head_dim as usize,
                )
            },
        );
        layers.push(LayerProducts {
            qkv: [
                product(required(layer.query)?)?,
                product(required(layer.key)?)?,
                product(required(layer.value)?)?,
            ],
            output: product(required(layer.output)?)?,
            gate: product(layer.ffn_gate)?,
            up: product(layer.ffn_up)?,
            down: product(layer.ffn_down)?,
            per_layer: match layer.gemma.as_ref() {
                Some(g) => Some([product(g.input)?, product(g.gate)?, product(g.projection)?]),
                None => None,
            },
            query,
            key,
            head_dim,
        });
    }
    Ok(RequestWidths {
        hidden: s.hidden,
        feed_forward: s.feed_forward,
        query: query_width(metadata, plan),
        key: key_width(metadata, plan),
        decoded,
        feed_tile,
        layers,
    })
}

/// **The widths a running request of the program a seal builds from `metadata` in `compute` allocates for** (ABI 58: what
/// the working-set word prices beside the metadata, before any load): the metadata admitted as [`CpuEncoderProgram::new`]
/// admits it, its plan's geometry ([`mixed_geometry`], the planes [`mixed_plan`] builds, without the constants), the
/// decoded-plane scratch the seal cuts ([`CpuEncoderProgram::cut_decoded_scratch`]) and the feed-forward's tile, so the
/// figure is [`CpuEncoderProgram::request_widths`]' of that seal's program.
///
/// # Errors
///
/// `InvalidInput` or `InvalidData` for metadata no CPU text encoder program is built from.
pub(crate) fn sealed_request_widths(
    kind: ResidentProfileKind,
    metadata: &ResidentMetadata,
    compute: crate::encoder_int::Compute,
) -> io::Result<crate::encoder_sizing::RequestWidths> {
    admit_metadata(kind, metadata)?;
    let plan = mixed_geometry(metadata, step_bytes)?;
    admit_plan(kind, &plan)?;
    let decoded = decoded_scratch(metadata, &plan, compute)?;
    widths_of(metadata, &plan, compute, decoded, FEED_TILE_ROWS)
}

impl CpuEncoderProgram {
    /// Whether every layer plane is computed in integers: the mode is integer and each plane's format has an integer product. Then no matrix reads the decoded-plane scratch.
    #[cfg(test)]
    pub(crate) fn computes_every_plane_in_integers(&self) -> io::Result<bool> {
        every_plane_in_integers(&self.metadata, &self.plan, self.compute)
    }

    /// **The seal's cut of the decoded-plane scratch** to what the program's compute mode reads ([`decoded_scratch`]): the
    /// head's one row where every plane is computed in integers.
    pub(crate) fn cut_decoded_scratch(&mut self) -> io::Result<()> {
        self.decoded_elements = decoded_scratch(&self.metadata, &self.plan, self.compute)?;
        Ok(())
    }

    /// **What sizes a running request's allocations**, read off the program as [`Self::encode_sequences`] runs it
    /// ([`widths_of`] over its plan, compute mode, decoded-plane scratch and feed-forward tile).
    pub(crate) fn request_widths(&self) -> io::Result<crate::encoder_sizing::RequestWidths> {
        widths_of(
            &self.metadata,
            &self.plan,
            self.compute,
            self.decoded_elements,
            self.feed_tile,
        )
    }

    /// A fresh activation cache for one group of matrices, reading the model's prepared tiles.
    fn activation_cache(&self) -> crate::encoder_int::ActivationCache {
        crate::encoder_int::ActivationCache::new(self.compute, self.prepared.clone())
    }

    pub(crate) fn new(
        kind: ResidentProfileKind,
        metadata: ResidentMetadata,
        constants: &[u8],
    ) -> io::Result<Self> {
        admit_metadata(kind, &metadata)?;
        let mut plan = mixed_plan(&metadata, constants, step_bytes)?;
        admit_plan(kind, &plan)?;
        let decoded_elements = largest_plane(&plan)?;
        // **the vector arena held at its length**: the plan grows it value by value, so its allocation can be up to twice
        // what it holds; the program keeps an exact copy, the same values in the same order (as the hybrid's does)
        let mut vectors = Vec::new();
        vectors
            .try_reserve_exact(plan.vector_values.len())
            .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e.to_string()))?;
        vectors.extend_from_slice(&plan.vector_values);
        plan.vector_values = vectors;
        Ok(Self {
            metadata,
            plan,
            decoded_elements,
            compute: crate::encoder_int::Compute::of_load(None),
            prepared: None,
            feed_tile: FEED_TILE_ROWS,
            has_vocabulary_head: kind != ResidentProfileKind::GemmaEmbedding2,
        })
    }

    fn norm(&self, offset: u64, width: usize) -> io::Result<&[f32]> {
        let offset = usize::try_from(offset).map_err(|_| invalid("CPU norm offset"))?;
        self.plan
            .vector_values
            .get(
                offset
                    ..offset
                        .checked_add(width)
                        .ok_or_else(|| invalid("CPU norm extent"))?,
            )
            .ok_or_else(|| invalid("CPU norm is outside verified vector arena"))
    }

    /// **One sequence**: [`Self::encode_sequences`] of a pass of one.
    #[cfg(test)]
    pub(crate) fn encode<'a>(
        &self,
        weights: &[u8],
        tokens: &[u32],
        output: CpuEncoderOutput<'_>,
        scratch: &'a mut CpuEncoderScratch,
    ) -> io::Result<&'a [f32]> {
        let mut length = 0;
        self.encode_sequences(weights, &[(tokens, output)], scratch, &mut |_, answer| {
            length = answer.len();
        })?;
        Ok(&scratch.result[..length])
    }

    /// **Several sequences in one pass**: their rows ride the matrices together (every weight tile is unpacked once for all of them), while the position-dependent
    /// stages (rotation, attention) and the output run on each sequence's own rows, so a sequence's answer has the bits it has alone. `answer` receives each
    /// sequence's output in order, borrowed from the scratch until it returns.
    pub(crate) fn encode_sequences(
        &self,
        weights: &[u8],
        sequences: &[(&[u32], CpuEncoderOutput<'_>)],
        scratch: &mut CpuEncoderScratch,
        answer: &mut dyn FnMut(usize, &[f32]),
    ) -> io::Result<()> {
        let mut spans: Vec<(usize, usize)> = Vec::new();
        spans
            .try_reserve_exact(sequences.len())
            .map_err(io::Error::other)?;
        let mut rows = 0_usize;
        for (tokens, _) in sequences {
            if tokens.is_empty() {
                return Err(invalid("CPU encoder token framing or capacity"));
            }
            let end = rows
                .checked_add(tokens.len())
                .ok_or_else(|| invalid("CPU encoder token framing or capacity"))?;
            spans.push((rows, end));
            rows = end;
        }
        let shape = self.plan.shape;
        let h = shape.hidden;
        if rows == 0
            || rows > scratch.capacity
            || rows > scratch.cache_capacity
            || sequences
                .iter()
                .any(|(tokens, _)| tokens.iter().any(|&id| id as usize >= self.plan.vocabulary))
        {
            return Err(invalid("CPU encoder token framing or capacity"));
        }
        for (_, output) in sequences {
            if let CpuEncoderOutput::SelectedLogits(ids) = output {
                if !self.has_vocabulary_head {
                    return Err(invalid("this embedding schedule has no vocabulary head"));
                }
                if ids.is_empty()
                    || ids.len() > scratch.result.len()
                    || ids.iter().any(|&id| id as usize >= self.plan.vocabulary)
                {
                    return Err(invalid("CPU selected vocabulary geometry"));
                }
            }
        }
        let embedding = self
            .metadata
            .sources
            .get(self.metadata.embedding_source_index as usize)
            .ok_or_else(|| invalid("CPU embedding source"))?;
        for (row, &token) in sequences
            .iter()
            .flat_map(|(tokens, _)| tokens.iter())
            .enumerate()
        {
            encoder_weights::decode_rows(
                embedding,
                weights,
                token as usize,
                1,
                &mut scratch.raw[row * h..(row + 1) * h],
            )?;
        }
        let gemma = self
            .plan
            .layers
            .first()
            .and_then(|layer| layer.gemma.as_ref());
        let embedding_scale =
            gemma.map_or(Ok(1.0), |g| self.norm(g.embedding_scale, 1).map(|v| v[0]))?;
        for (to, &from) in scratch.hidden[..rows * h]
            .iter_mut()
            .zip(&scratch.raw[..rows * h])
        {
            *to = from * embedding_scale;
        }
        for (ordinal, layer) in self.plan.layers.iter().enumerate() {
            scratch.normalized[..rows * h].copy_from_slice(&scratch.hidden[..rows * h]);
            kernels::normalize(
                &mut scratch.normalized[..rows * h],
                h,
                Some(self.norm(layer.attn_norm, h)?),
                shape.epsilon,
            )?;
            let (qh, kh, hd, rotary, radius, score_scale, split, table) =
                if let Some(g) = &layer.gemma {
                    let a = &g.attention;
                    (
                        a.query_heads as usize,
                        a.kv_heads as usize,
                        a.head_dim as usize,
                        a.rotary_dim as usize,
                        (a.window_radius != 0).then_some(a.window_radius as usize),
                        f32::from_bits(a.score_scale_bits),
                        true,
                        Some(g.rope_table),
                    )
                } else {
                    (
                        shape.query_heads,
                        shape.kv_heads,
                        shape.head_dim,
                        shape.rotary_dim,
                        None,
                        (shape.head_dim as f32).sqrt().recip(),
                        self.plan.head_norms,
                        self.plan.rope_table,
                    )
                };
            let q = elements(qh, hd)?;
            let k = elements(kh, hd)?;
            // Q, K and V read one input: it is quantised once
            let mut shared = self.activation_cache();
            matrix_group(
                &self.metadata,
                weights,
                &mut [
                    (required(layer.query)?, &mut scratch.query[..rows * q]),
                    (required(layer.key)?, &mut scratch.key[..rows * k]),
                    (required(layer.value)?, &mut scratch.value[..rows * k]),
                ],
                &scratch.normalized[..rows * h],
                rows,
                &mut scratch.decoded,
                &mut shared,
            )?;
            if self.plan.head_norms {
                kernels::normalize(
                    &mut scratch.query[..rows * q],
                    hd,
                    Some(self.norm(layer.q_norm, hd)?),
                    shape.epsilon,
                )?;
                kernels::normalize(
                    &mut scratch.key[..rows * k],
                    hd,
                    Some(self.norm(layer.k_norm, hd)?),
                    shape.epsilon,
                )?;
            }
            if layer.gemma.is_some() {
                kernels::normalize(&mut scratch.value[..rows * k], hd, None, shape.epsilon)?;
            }
            let mut rates = [0.0_f64; 256];
            if rotary / 2 > rates.len() {
                return Err(invalid("CPU encoder rotary width"));
            }
            if let Some(table) = table {
                for (rate, pair) in rates[..rotary / 2]
                    .iter_mut()
                    .zip(self.norm(table, rotary)?.as_chunks::<2>().0.iter())
                {
                    *rate = (f64::from(pair[0]) + f64::from(pair[1])) * std::f64::consts::TAU;
                }
            } else {
                for (pair, rate) in rates[..rotary / 2].iter_mut().enumerate() {
                    *rate = f64::from(shape.rope_base).powf(-2.0 * pair as f64 / rotary as f64);
                }
            }
            for &(from, to) in &spans {
                kernels::rotate_pair(
                    &mut scratch.query[from * q..to * q],
                    qh,
                    &mut scratch.key[from * k..to * k],
                    kh,
                    hd,
                    &rates[..rotary / 2],
                    split,
                )?;
            }
            let layer_cache =
                ordinal * scratch.cache_capacity.div_ceil(16) * 16 * scratch.kv_width * 2;
            let (all_key, all_value) = scratch.kv[layer_cache
                ..layer_cache + scratch.cache_capacity.div_ceil(16) * 16 * scratch.kv_width * 2]
                .split_at_mut(scratch.cache_capacity.div_ceil(16) * 16 * scratch.kv_width);
            kernels::to_half(&mut all_key[..rows * k], &scratch.key[..rows * k]);
            kernels::to_half(&mut all_value[..rows * k], &scratch.value[..rows * k]);
            for &(from, to) in &spans {
                kernels::attention(
                    &scratch.query[from * q..to * q],
                    &all_key[from * k..to * k],
                    &all_value[from * k..to * k],
                    Attention {
                        rows: to - from,
                        query_heads: qh,
                        kv_heads: kh,
                        head_dim: hd,
                        radius,
                        bidirectional: self.plan.bidirectional,
                        scale: score_scale,
                    },
                    &mut scratch.attention[from * q..to * q],
                )?;
            }
            matrix(
                &self.metadata,
                weights,
                required(layer.output)?,
                &scratch.attention[..rows * q],
                rows,
                &mut scratch.decoded,
                &mut self.activation_cache(),
                &mut scratch.projected[..rows * h],
            )?;
            if let Some(g) = &layer.gemma {
                kernels::normalize(
                    &mut scratch.projected[..rows * h],
                    h,
                    Some(self.norm(g.post_attention_norm, h)?),
                    shape.epsilon,
                )?;
            }
            add(
                &mut scratch.hidden[..rows * h],
                &scratch.projected[..rows * h],
            )?;
            scratch.normalized[..rows * h].copy_from_slice(&scratch.hidden[..rows * h]);
            kernels::normalize(
                &mut scratch.normalized[..rows * h],
                h,
                Some(self.norm(layer.post_norm, h)?),
                shape.epsilon,
            )?;
            // the feed-forward by tiles of rows: gate and up read one input (quantised once for the tile), the activation and the down projection follow, the tile's rows of `projected` filled
            for first in (0..rows).step_by(self.feed_tile) {
                let tile = self.feed_tile.min(rows - first);
                let feed = tile * shape.feed_forward;
                let mut shared = self.activation_cache();
                matrix_group(
                    &self.metadata,
                    weights,
                    &mut [
                        (layer.ffn_gate, &mut scratch.gate[..feed]),
                        (layer.ffn_up, &mut scratch.up[..feed]),
                    ],
                    &scratch.normalized[first * h..(first + tile) * h],
                    tile,
                    &mut scratch.decoded,
                    &mut shared,
                )?;
                kernels::gated(
                    &mut scratch.gate[..feed],
                    &scratch.up[..feed],
                    if layer.gemma.is_some() {
                        kernels::GatedActivation::Gelu
                    } else {
                        kernels::GatedActivation::Silu
                    },
                )?;
                matrix(
                    &self.metadata,
                    weights,
                    layer.ffn_down,
                    &scratch.gate[..feed],
                    tile,
                    &mut scratch.decoded,
                    &mut self.activation_cache(),
                    &mut scratch.projected[first * h..(first + tile) * h],
                )?;
            }
            if let Some(g) = &layer.gemma {
                kernels::normalize(
                    &mut scratch.projected[..rows * h],
                    h,
                    Some(self.norm(g.post_feed_norm, h)?),
                    shape.epsilon,
                )?;
            }
            add(
                &mut scratch.hidden[..rows * h],
                &scratch.projected[..rows * h],
            )?;
            if let Some(g) = &layer.gemma {
                matrix(
                    &self.metadata,
                    weights,
                    g.input,
                    &scratch.raw[..rows * h],
                    rows,
                    &mut scratch.decoded,
                    &mut self.activation_cache(),
                    &mut scratch.projected[..rows * h],
                )?;
                kernels::normalize(
                    &mut scratch.projected[..rows * h],
                    h,
                    Some(self.norm(g.input_norm, h)?),
                    shape.epsilon,
                )?;
                matrix(
                    &self.metadata,
                    weights,
                    g.gate,
                    &scratch.hidden[..rows * h],
                    rows,
                    &mut scratch.decoded,
                    &mut self.activation_cache(),
                    &mut scratch.normalized[..rows * h],
                )?;
                kernels::gated(
                    &mut scratch.normalized[..rows * h],
                    &scratch.projected[..rows * h],
                    kernels::GatedActivation::Gelu,
                )?;
                matrix(
                    &self.metadata,
                    weights,
                    g.projection,
                    &scratch.normalized[..rows * h],
                    rows,
                    &mut scratch.decoded,
                    &mut self.activation_cache(),
                    &mut scratch.projected[..rows * h],
                )?;
                kernels::normalize(
                    &mut scratch.projected[..rows * h],
                    h,
                    Some(self.norm(g.post_input_norm, h)?),
                    shape.epsilon,
                )?;
                add(
                    &mut scratch.hidden[..rows * h],
                    &scratch.projected[..rows * h],
                )?;
                let scalar = self.norm(g.scalar, 1)?[0];
                for value in &mut scratch.hidden[..rows * h] {
                    *value *= scalar;
                }
            }
        }
        kernels::normalize(
            &mut scratch.hidden[..rows * h],
            h,
            Some(self.norm(self.plan.output_norm, h)?),
            shape.epsilon,
        )?;
        for (index, ((_, output), &(from, to))) in sequences.iter().zip(&spans).enumerate() {
            let length = match output {
                CpuEncoderOutput::LastHidden => {
                    scratch.result[..h].copy_from_slice(&scratch.hidden[(to - 1) * h..to * h]);
                    h
                }
                CpuEncoderOutput::MeanHidden => {
                    for column in 0..h {
                        let sum: f64 = scratch.hidden[from * h..to * h]
                            .chunks_exact(h)
                            .map(|row| f64::from(row[column]))
                            .sum();
                        scratch.result[column] = (sum / (to - from) as f64) as f32;
                    }
                    h
                }
                CpuEncoderOutput::SelectedLogits(ids) => {
                    let source = &self.metadata.sources[self.metadata.head_source_index as usize];
                    for (index, &id) in ids.iter().enumerate() {
                        encoder_weights::decode_rows(
                            source,
                            weights,
                            id as usize,
                            1,
                            &mut scratch.decoded[..h],
                        )?;
                        kernels::product(
                            &scratch.decoded[..h],
                            h,
                            &scratch.hidden[(to - 1) * h..to * h],
                            1,
                            &mut scratch.result[index..index + 1],
                        )?;
                    }
                    ids.len()
                }
            };
            if scratch.result[..length].iter().any(|x| !x.is_finite()) {
                return Err(invalid("CPU encoder output is nonfinite"));
            }
            answer(index, &scratch.result[..length]);
        }
        Ok(())
    }
}

fn required(plane: Option<Plane>) -> io::Result<Plane> {
    plane.ok_or_else(|| invalid("CPU encoder attention plane absent"))
}

/// The source of a plane and the first weight row it starts at, checked to be whole interleave groups.
fn locate(
    metadata: &ResidentMetadata,
    plane: Plane,
) -> io::Result<(&ResidentMetadataSource, usize)> {
    let source: &ResidentMetadataSource = metadata
        .sources
        .iter()
        .find(|s| {
            s.destination_span == 0
                && plane.offset >= s.destination_offset
                && plane
                    .offset
                    .checked_add(plane.bytes as u64)
                    .is_some_and(|end| end <= s.destination_offset + s.destination_length)
        })
        .ok_or_else(|| invalid("CPU plane outside verified source"))?;
    let row_bytes = (plane.columns / plane.kind.block_columns()) * plane.block_bytes;
    let first = usize::try_from(plane.offset - source.destination_offset)
        .map_err(|_| invalid("CPU plane slice"))?;
    if row_bytes == 0 || first % (row_bytes * 32) != 0 {
        return Err(invalid("CPU plane slice is not a whole interleave group"));
    }
    Ok((source, first / row_bytes))
}

/// **Planes that read one input, computed as one pool step** (`Q`, `K` and `V`; gate and up): in the integer mode the tiles of every plane are the tasks of a single fork-join, a tile's
/// bits being the same wherever it runs; otherwise each plane is its own [`matrix`].
#[allow(clippy::too_many_arguments)]
fn matrix_group(
    metadata: &ResidentMetadata,
    weights: &[u8],
    parts: &mut [(Plane, &mut [f32])],
    inputs: &[f32],
    rows: usize,
    decoded: &mut [f32],
    shared: &mut crate::encoder_int::ActivationCache,
) -> io::Result<()> {
    let mut formats = Vec::new();
    formats
        .try_reserve_exact(parts.len())
        .map_err(io::Error::other)?;
    let mut all_int = shared.compute() == crate::encoder_int::Compute::Int;
    for (plane, _) in parts.iter() {
        let (source, _) = locate(metadata, *plane)?;
        match crate::encoder_int::format_of(source) {
            Some(format) if all_int => formats.push(format),
            _ => all_int = false,
        }
    }
    if !all_int {
        for (plane, output) in parts.iter_mut() {
            matrix(
                metadata, weights, *plane, inputs, rows, decoded, shared, output,
            )?;
        }
        return Ok(());
    }
    for (index, (plane, _)) in parts.iter().enumerate() {
        shared.get(inputs, rows, plane.columns, formats[index])?;
    }
    let mut jobs = Vec::new();
    jobs.try_reserve_exact(parts.len())
        .map_err(io::Error::other)?;
    for (index, (plane, output)) in parts.iter_mut().enumerate() {
        let (source, first_row) = locate(metadata, *plane)?;
        let activations = shared
            .held(formats[index])
            .ok_or_else(|| invalid("CPU activations were not quantised"))?;
        jobs.push(
            crate::encoder_int::Job::new(
                source,
                weights,
                first_row,
                plane.rows,
                activations,
                output,
                None,
            )?
            .with_prepared(shared.prepared()),
        );
    }
    crate::encoder_int::product_group(&jobs)
}

#[allow(clippy::too_many_arguments)]
fn matrix(
    metadata: &ResidentMetadata,
    weights: &[u8],
    plane: Plane,
    inputs: &[f32],
    rows: usize,
    decoded: &mut [f32],
    shared: &mut crate::encoder_int::ActivationCache,
    output: &mut [f32],
) -> io::Result<()> {
    let source: &ResidentMetadataSource = metadata
        .sources
        .iter()
        .find(|s| {
            s.destination_span == 0
                && plane.offset >= s.destination_offset
                && plane
                    .offset
                    .checked_add(plane.bytes as u64)
                    .is_some_and(|end| end <= s.destination_offset + s.destination_length)
        })
        .ok_or_else(|| invalid("CPU plane outside verified source"))?;
    let row_bytes = (plane.columns / plane.kind.block_columns()) * plane.block_bytes;
    let first = usize::try_from(plane.offset - source.destination_offset)
        .map_err(|_| invalid("CPU plane slice"))?;
    if row_bytes == 0 || first % (row_bytes * 32) != 0 {
        return Err(invalid("CPU plane slice is not a whole interleave group"));
    }
    // the integer path (quantised activations, integer dots against the weights' own codes) where the mode asks for it and the format has one
    if shared.compute() == crate::encoder_int::Compute::Int
        && let Some(format) = crate::encoder_int::format_of(source)
    {
        let first_row = first / row_bytes;
        let prepared = shared.prepared_handle();
        let activations = shared.get(inputs, rows, plane.columns, format)?;
        return crate::encoder_int::product_int(
            source,
            weights,
            first_row,
            plane.rows,
            activations,
            output,
            prepared.as_deref(),
        );
    }
    let count = elements(plane.rows, plane.columns)?;
    let decoded = decoded
        .get_mut(..count)
        .ok_or_else(|| invalid("CPU decoded plane capacity"))?;
    // the plane is decoded a few rows at a time inside the product (each worker into its own slice of the scratch), never as a whole
    let first_row = first / row_bytes;
    kernels::product_decoding(
        &|row, rows, into| {
            encoder_weights::decode_rows(source, weights, first_row + row, rows, into)
        },
        plane.rows,
        plane.columns,
        inputs,
        rows,
        output,
        decoded,
    )
}

fn add(into: &mut [f32], from: &[f32]) -> io::Result<()> {
    if into.len() != from.len() {
        return Err(invalid("CPU residual geometry"));
    }
    crate::encoder_kernels::add_rows(into, from);
    if crate::encoder_kernels::any_nonfinite(into) {
        return Err(invalid("CPU residual is nonfinite"));
    }
    Ok(())
}

/// **Rows of the feed-forward computed at a time** (ADR-0016 amendment of 2026-11-05): the gate and up planes, which were `positions x feed_forward` floats each (537 MB for the two at 8,192
/// positions of a 1B encoder), hold this many rows. A row of the feed-forward depends on its own row of the input alone, and the products' reduction order does not depend on the
/// number of rows, so no bit moves with the tile.
pub(crate) const FEED_TILE_ROWS: usize = 512;

pub(crate) struct CpuEncoderScratch {
    pub capacity: usize,
    pub cache_capacity: usize,
    kv_width: usize,
    hidden: Vec<f32>,
    raw: Vec<f32>,
    normalized: Vec<f32>,
    projected: Vec<f32>,
    query: Vec<f32>,
    attention: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    decoded: Vec<f32>,
    result: Vec<f32>,
    kv: Vec<u16>,
}

impl CpuEncoderScratch {
    pub(crate) fn clear_cache(&mut self) {
        self.kv.fill(0);
    }
    pub(crate) fn allocation_lengths(
        program: &CpuEncoderProgram,
        capacity: usize,
        cache_capacity: usize,
    ) -> io::Result<[usize; 13]> {
        let s = program.plan.shape;
        if capacity == 0
            || capacity > s.context.min(8192)
            || cache_capacity == 0
            || cache_capacity > capacity
        {
            return Err(invalid("CPU encoder workspace positions"));
        }
        let (q, k) = (
            query_width(&program.metadata, &program.plan),
            key_width(&program.metadata, &program.plan),
        );
        let h = elements(capacity, s.hidden)?;
        // the feed-forward's two planes hold one tile of rows, not the window (ADR-0016 amendment of 2026-11-05)
        let f = elements(capacity.min(program.feed_tile), s.feed_forward)?;
        Ok([
            h,
            h,
            h,
            h,
            elements(capacity, q)?,
            elements(capacity, q)?,
            elements(capacity, k)?,
            elements(capacity, k)?,
            f,
            f,
            program.decoded_elements,
            s.hidden
                .max(tenta_device::plugin::repr::ENCODE_MAX_SELECTED),
            elements(elements(cache_capacity.div_ceil(16) * 16, k)?, s.layers * 2)?,
        ])
    }

    pub(crate) fn planned_charge(
        program: &CpuEncoderProgram,
        capacity: usize,
        cache_capacity: usize,
        page: u64,
    ) -> io::Result<u64> {
        Self::charge_list(
            Self::allocation_lengths(program, capacity, cache_capacity)?,
            page,
        )
    }

    fn charge_list(lengths: [usize; 13], page: u64) -> io::Result<u64> {
        lengths
            .into_iter()
            .enumerate()
            .try_fold(0u64, |sum, (i, n)| {
                let bytes = (n as u64)
                    .checked_mul(if i == 12 { 2 } else { 4 })
                    .ok_or_else(|| invalid("CPU buffer list overflow"))?;
                let cost = crate::memory_budget::charge(bytes, page)
                    .map_err(|_| invalid("CPU buffer page charge"))?;
                sum.checked_add(cost)
                    .ok_or_else(|| invalid("CPU buffer list overflow"))
            })
    }

    pub(crate) fn charged_bytes(&self, page: u64) -> io::Result<u64> {
        Self::charge_list(
            [
                self.hidden.capacity(),
                self.raw.capacity(),
                self.normalized.capacity(),
                self.projected.capacity(),
                self.query.capacity(),
                self.attention.capacity(),
                self.key.capacity(),
                self.value.capacity(),
                self.gate.capacity(),
                self.up.capacity(),
                self.decoded.capacity(),
                self.result.capacity(),
                self.kv.capacity(),
            ],
            page,
        )
    }

    pub(crate) fn new(
        program: &CpuEncoderProgram,
        capacity: usize,
        cache_capacity: usize,
    ) -> io::Result<Self> {
        let shape = program.plan.shape;
        if capacity == 0
            || capacity > shape.context.min(8192)
            || cache_capacity == 0
            || cache_capacity > capacity
        {
            return Err(invalid("CPU encoder workspace positions"));
        }
        let (q, k) = (
            query_width(&program.metadata, &program.plan),
            key_width(&program.metadata, &program.plan),
        );
        let hidden = elements(capacity, shape.hidden)?;
        let feed = elements(capacity.min(program.feed_tile), shape.feed_forward)?;
        Ok(Self {
            capacity,
            cache_capacity,
            kv_width: k,
            hidden: buffer(hidden)?,
            raw: buffer(hidden)?,
            normalized: buffer(hidden)?,
            projected: buffer(hidden)?,
            query: buffer(elements(capacity, q)?)?,
            attention: buffer(elements(capacity, q)?)?,
            key: buffer(elements(capacity, k)?)?,
            value: buffer(elements(capacity, k)?)?,
            gate: buffer(feed)?,
            up: buffer(feed)?,
            decoded: buffer(program.decoded_elements)?,
            result: buffer(
                shape
                    .hidden
                    .max(tenta_device::plugin::repr::ENCODE_MAX_SELECTED),
            )?,
            kv: buffer(elements(
                elements(cache_capacity.div_ceil(16) * 16, k)?,
                shape.layers * 2,
            )?)?,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// **`buffer` writes every byte it makes** (the invariant the CPU's placement report rests on: what the ledger backs
    /// is resident at once, so the report never falls below the live room through the backend's own holdings): 64 MiB
    /// made raises the process's resident memory by at least 48 MiB.
    ///
    /// **Mutation caught:** the helper answering a zeroed allocation the kernel has not faulted in.
    #[test]
    #[cfg(target_os = "linux")]
    fn a_buffer_is_written_when_it_is_made() {
        const BYTES: u64 = 64 << 20;
        assert!(crate::placement::written_at_once(BYTES, || {
            buffer::<f32>((BYTES / 4) as usize).expect("a buffer")
        }));
    }
    use tenta_core_types::{ContentHash, ModelShape, SchemaId};
    use tenta_execution_artifact::{
        ResidentLayerMetadata, ResidentNormReference, ResidentPlaneReference,
    };

    fn source(name: &str, rows: u32, offset: u64, constants: bool) -> ResidentMetadataSource {
        let hash = ContentHash::new(
            SchemaId::new("cpu-encoder-literal", 1).expect("schema"),
            [0; 32],
        );
        ResidentMetadataSource {
            name: name.to_owned(),
            source_artifact_hash: hash.clone(),
            source_byte_offset: 0,
            source_byte_length: if constants {
                1024
            } else {
                u64::from(rows) * 272
            },
            source_dimensions: if constants {
                vec![256]
            } else {
                vec![256, u64::from(rows)]
            },
            source_encoding: if constants { 0 } else { 5 },
            source_content_hash: hash,
            destination_span: u32::from(constants),
            destination_offset: offset,
            destination_length: if constants {
                1024
            } else {
                u64::from(rows) * 272
            },
            destination_rows: rows,
            destination_columns: if constants { 1 } else { 256 },
            destination_groups: rows.div_ceil(32),
            destination_encoding: if constants { 0 } else { 6 },
            destination_group_shift: if constants { 0 } else { 5 },
            destination_row_padding: 0,
            destination_block_bytes: if constants { 4 } else { 272 },
            destination_alignment: 256,
        }
    }

    pub(crate) fn literal() -> (ResidentMetadata, Vec<u8>, Vec<u8>) {
        let mut sources = Vec::new();
        let mut weights = Vec::new();
        let mut planes = Vec::new();
        for (role, name) in [
            (0, "attn_q"),
            (1, "attn_k"),
            (2, "attn_v"),
            (3, "attn_output"),
            (9, "ffn_gate"),
            (10, "ffn_up"),
            (11, "ffn_down"),
        ] {
            let index = sources.len() as u32;
            sources.push(source(
                &format!("blk.0.{name}.weight"),
                256,
                weights.len() as u64,
                false,
            ));
            weights.resize(weights.len() + 256 * 272, 0x80);
            planes.push(ResidentPlaneReference {
                field_role: role,
                source_index: index,
            });
        }
        sources.push(source(
            "token_embd.weight",
            128,
            weights.len() as u64,
            false,
        ));
        let embedding_start = weights.len();
        weights.resize(weights.len() + 128 * 272, 0x81);
        for block in weights[..embedding_start].as_chunks_mut::<272>().0 {
            for scale in block[..16].as_chunks_mut::<2>().0 {
                scale.copy_from_slice(&0x3c00_u16.to_le_bytes());
            }
        }
        for block in weights[embedding_start..].as_chunks_mut::<272>().0 {
            for scale in block[..16].as_chunks_mut::<2>().0 {
                scale.copy_from_slice(&0x3c00_u16.to_le_bytes());
            }
        }
        sources.push(source("blk.0.attn_norm.weight", 256, 0, true));
        sources.push(source("blk.0.ffn_norm.weight", 256, 1024, true));
        sources.push(source("output_norm.weight", 256, 2048, true));
        let constants = (0..768).flat_map(|_| 1.0_f32.to_le_bytes()).collect();
        let metadata = ResidentMetadata {
            metadata_version: 1,
            model_snapshot_hash: ContentHash::new(
                SchemaId::new("cpu-literal-model", 1).expect("schema"),
                [0; 32],
            ),
            architecture_name: "llama".to_owned(),
            shape: ModelShape {
                kv_layout: None,
                moe: None,
                stream: None,
                layers: 1,
                hidden: 256,
                feed_forward: 256,
                query_heads: 4,
                kv_heads: 4,
                head_dim: 64,
                kv_elements: 256,
                rotary_dim: 64,
                rope_base: 500000.0,
                epsilon: 1e-5,
                context: 128,
                vocabulary: 128,
                recurrence: None,
            },
            attention_kinds: Vec::new(),
            embedding_scale_bits: 1.0_f32.to_bits(),
            per_layer_input: 0,
            speech: None,
            voice: None,
            vision: None,
            audio: None,
            routed_stream: None,
            post_norm: None,
            gemma4: None,
            vox: None,
            nemochonk: None,
            muse_glimmer: None,
            moe: None,
            sources,
            layers: vec![ResidentLayerMetadata {
                layer_ordinal: 0,
                layer_kind: 2,
                planes,
                norms: vec![
                    ResidentNormReference {
                        field_role: 12,
                        source_index: 8,
                        destination_offset: 0,
                        destination_length: 1024,
                    },
                    ResidentNormReference {
                        field_role: 13,
                        source_index: 9,
                        destination_offset: 1024,
                        destination_length: 1024,
                    },
                ],
            }],
            head_source_index: 7,
            output_norm_source_index: 10,
            embedding_source_index: 7,
            schedule_class: 1,
            regions: Vec::new(),
        };
        (metadata, weights, constants)
    }

    /// **The feed-forward in tiles of rows is the whole-plane feed-forward, bit for bit** (ADR-0016 amendment of 2026-11-05, permanent): a small Llama-shaped encoder with random `Q8_0` planes,
    /// window lengths on both sides of every tile boundary (1 row to 1,100, tiles of 1, 17, 64 and the production 512 rows), in the exact and the integer compute modes, the last-token and the
    /// mean outputs. The whole-plane run is the tile as long as the window (the path before the amendment).
    ///
    /// **Mutation caught:** a tile that reads or writes the wrong rows of the normalised input or of the projection, a tail tile shorter than the others mishandled, a gate or up plane
    /// reused across tiles without being refilled, a row quantised with the rows of another tile.
    #[test]
    fn the_feed_forward_in_tiles_is_the_whole_plane_bit_for_bit() {
        let (mut metadata, mut weights, constants) = literal();
        metadata.shape.context = 8192;
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for block in weights.as_chunks_mut::<272>().0 {
            for scale in block[..16].as_chunks_mut::<2>().0 {
                scale.copy_from_slice(&0x2800_u16.to_le_bytes());
            }
            for byte in &mut block[16..] {
                *byte = (next() >> 24) as u8;
            }
        }
        for compute in [
            crate::encoder_int::Compute::Exact,
            crate::encoder_int::Compute::Int,
        ] {
            let mut program = CpuEncoderProgram::new(
                ResidentProfileKind::LlamaBidirectional,
                metadata.clone(),
                &constants,
            )
            .expect("plan");
            program.compute = compute;
            for length in [1_usize, 2, 7, 16, 17, 63, 64, 65, 129, 511, 512, 513, 1_100] {
                let tokens: Vec<u32> = (0..length).map(|i| ((i * 37 + 11) % 128) as u32).collect();
                let mut run = |tile: usize| -> (Vec<u32>, Vec<u32>) {
                    program.feed_tile = tile;
                    let mut scratch =
                        CpuEncoderScratch::new(&program, length, length).expect("workspace");
                    let last = program
                        .encode(
                            &weights,
                            &tokens,
                            CpuEncoderOutput::LastHidden,
                            &mut scratch,
                        )
                        .expect("last")
                        .iter()
                        .map(|value| value.to_bits())
                        .collect();
                    let mean = program
                        .encode(
                            &weights,
                            &tokens,
                            CpuEncoderOutput::MeanHidden,
                            &mut scratch,
                        )
                        .expect("mean")
                        .iter()
                        .map(|value| value.to_bits())
                        .collect();
                    (last, mean)
                };
                let whole = run(length);
                assert_ne!(whole.0, vec![0; whole.0.len()], "a live model");
                for tile in [1_usize, 17, 64, FEED_TILE_ROWS] {
                    assert_eq!(
                        run(tile),
                        whole,
                        "{compute:?}: {length} positions, tile {tile}"
                    );
                }
            }
        }
    }

    #[test]
    fn zero_plane_literal_preserves_residual_pooling_and_selected_head_and_refuses_before_scratch()
    {
        let (metadata, weights, constants) = literal();
        let mut program = CpuEncoderProgram::new(
            ResidentProfileKind::LlamaBidirectional,
            metadata.clone(),
            &constants,
        )
        .expect("plan");
        let mut scratch = CpuEncoderScratch::new(&program, 2, 2).expect("workspace");
        let last = program
            .encode(&weights, &[0], CpuEncoderOutput::LastHidden, &mut scratch)
            .expect("last")
            .to_vec();
        let expected = (1.0_f64 + 1e-5).sqrt().recip() as f32;
        assert!(last.iter().all(|value| (*value - expected).abs() < 1e-6));
        let mean = program
            .encode(
                &weights,
                &[1, 0],
                CpuEncoderOutput::MeanHidden,
                &mut scratch,
            )
            .expect("mean");
        assert_eq!(mean, last);
        let selected = program
            .encode(
                &weights,
                &[0],
                CpuEncoderOutput::SelectedLogits(&[0, 1]),
                &mut scratch,
            )
            .expect("selected");
        assert!(
            selected
                .iter()
                .all(|value| (*value - expected * 256.0).abs() < 1e-3)
        );
        scratch.hidden.fill(77.0);
        scratch.result.fill(-66.0);
        program.has_vocabulary_head = false;
        let error = program
            .encode(
                &weights,
                &[0],
                CpuEncoderOutput::SelectedLogits(&[0]),
                &mut scratch,
            )
            .expect_err("no head");
        assert_eq!(
            error.to_string(),
            "this embedding schedule has no vocabulary head"
        );
        assert!(scratch.hidden.iter().all(|value| *value == 77.0));
        assert!(scratch.result.iter().all(|value| *value == -66.0));
        assert!(
            program
                .encode(&weights, &[128], CpuEncoderOutput::LastHidden, &mut scratch)
                .is_err()
        );
        assert!(
            CpuEncoderProgram::new(ResidentProfileKind::Qwen3Dense, metadata, &constants).is_err()
        );
    }

    /// **A request's reservation is its allocations** (owner decision of 2026-11-16, ADR-0016 amendment of that date): a real
    /// encode of the literal encoder with random `Q8_0` planes, in the exact and the integer modes, one sequence of 1 to
    /// 4,096 positions and a pass of four sequences, measured by the lib tests' allocator at every allocation's page charge:
    /// the scratch allocates exactly what [`crate::encoder_sizing::request_demand`] names it beside its cache, and the most
    /// the pass allocates at once past it is never more than the figure's transients, and short of them only by the tasks
    /// the pool did not run at once (a page a missing table, the tiles of the participants it did not grant).
    ///
    /// Run alone (the meter counts every thread): `cargo test --release -p tenta-backend-cpu --lib
    /// a_requests_reservation_is_its_allocations -- --ignored --exact` with the module path.
    ///
    /// **Mutation caught:** a stage of the pass the figure leaves out (the attention's widened rows or key columns, the
    /// held inputs of `Q`, `K` and `V`, a feed-forward tile's inputs, the tasks' tiles), or a scratch buffer counted that
    /// is not allocated.
    #[test]
    #[ignore = "counts every thread's allocations: run alone"]
    fn a_requests_reservation_is_its_allocations() {
        use crate::ffi::allocation_meter::{PAGE, mark, peak_since};
        let (mut metadata, mut weights, constants) = literal();
        metadata.shape.context = 8192;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for block in weights.as_chunks_mut::<272>().0 {
            for scale in block[..16].as_chunks_mut::<2>().0 {
                scale.copy_from_slice(&0x2800_u16.to_le_bytes());
            }
            for byte in &mut block[16..] {
                *byte = (next() >> 24) as u8;
            }
        }
        for compute in [
            crate::encoder_int::Compute::Exact,
            crate::encoder_int::Compute::Int,
        ] {
            let mut program = CpuEncoderProgram::new(
                ResidentProfileKind::LlamaBidirectional,
                metadata.clone(),
                &constants,
            )
            .expect("plan");
            program.compute = compute;
            program.cut_decoded_scratch().expect("planes");
            for (length, sequences) in [
                (1_usize, 1_usize),
                (2, 1),
                (17, 1),
                (64, 1),
                (513, 1),
                (1_100, 1),
                (4_096, 1),
                (4_096, 4),
            ] {
                let demand = crate::encoder_sizing::request_demand(
                    &program.request_widths().expect("widths"),
                    length as u64,
                    length as u64,
                    PAGE,
                )
                .expect("demand");
                let before = mark();
                let mut scratch =
                    CpuEncoderScratch::new(&program, length, length).expect("workspace");
                let cache = (length.div_ceil(16) * 16 * 256 * 2 * 2) as u64;
                assert_eq!(
                    peak_since(before),
                    demand.scratch + cache.div_ceil(PAGE) * PAGE,
                    "{compute:?} {length}: the scratch is its twelve buffers and its cache"
                );
                let tokens: Vec<u32> = (0..length).map(|i| ((i * 37 + 11) % 128) as u32).collect();
                let cut = length / sequences;
                let pass: Vec<(&[u32], CpuEncoderOutput<'_>)> = tokens
                    .chunks(cut)
                    .map(|chunk| (chunk, CpuEncoderOutput::MeanHidden))
                    .collect();
                // the first pass of a size starts what a process starts once (the shared pool, the cache sizes it reads):
                // the second is the request's own
                program
                    .encode_sequences(&weights, &pass, &mut scratch, &mut |_, _| {})
                    .expect("warm-up");
                let during = mark();
                program
                    .encode_sequences(&weights, &pass, &mut scratch, &mut |_, _| {})
                    .expect("encode");
                let measured = peak_since(during);
                println!(
                    "tenta-cpu encoder_transients compute={compute:?} positions={length} sequences={sequences} measured={measured} priced={} short={}",
                    demand.transients,
                    demand.transients as i128 - measured as i128
                );
                assert!(
                    measured <= demand.transients,
                    "{compute:?} {length} x {sequences}: the pass allocated {measured} bytes at once, the figure prices {}",
                    demand.transients
                );
            }
        }
    }

    /// **An integer-only model never reads the decoded-plane scratch** (the reservation arithmetic of the seal rests on it): the program run with a scratch cut to the head's one row and
    /// filled with NaN answers the bits of the full scratch, and a model in the float mode is not integer-only.
    #[test]
    fn an_integer_only_model_never_reads_the_decoded_plane_scratch() {
        let (metadata, weights, constants) = literal();
        let mut full = CpuEncoderProgram::new(
            ResidentProfileKind::LlamaBidirectional,
            metadata,
            &constants,
        )
        .expect("plan");
        full.compute = crate::encoder_int::Compute::Exact;
        assert!(!full.computes_every_plane_in_integers().expect("planes"));
        full.compute = crate::encoder_int::Compute::Int;
        assert!(full.computes_every_plane_in_integers().expect("planes"));
        let full_elements = full.decoded_elements;
        let mut scratch = CpuEncoderScratch::new(&full, 2, 2).expect("workspace");
        let outputs = |program: &CpuEncoderProgram, scratch: &mut CpuEncoderScratch| {
            [
                program
                    .encode(&weights, &[0], CpuEncoderOutput::LastHidden, scratch)
                    .expect("last")
                    .to_vec(),
                program
                    .encode(&weights, &[1, 0], CpuEncoderOutput::MeanHidden, scratch)
                    .expect("mean")
                    .to_vec(),
                program
                    .encode(
                        &weights,
                        &[0],
                        CpuEncoderOutput::SelectedLogits(&[0, 1]),
                        scratch,
                    )
                    .expect("selected")
                    .to_vec(),
            ]
        };
        let reference = outputs(&full, &mut scratch);
        let mut cut = full;
        cut.cut_decoded_scratch().expect("planes");
        assert!(cut.decoded_elements < full_elements);
        let mut poisoned = CpuEncoderScratch::new(&cut, 2, 2).expect("workspace");
        assert_eq!(poisoned.decoded.len(), cut.decoded_elements);
        poisoned.decoded.fill(f32::NAN);
        let got = outputs(&cut, &mut poisoned);
        for (want, have) in reference.iter().zip(&got) {
            assert!(
                want.iter()
                    .map(|v| v.to_bits())
                    .eq(have.iter().map(|v| v.to_bits())),
                "the cut scratch changed a bit"
            );
        }
        // the control: the float mode does read the decoded plane, so the same cut scratch is refused there
        cut.compute = crate::encoder_int::Compute::Exact;
        assert!(
            cut.encode(&weights, &[0], CpuEncoderOutput::LastHidden, &mut poisoned)
                .is_err(),
            "the float mode needs the whole plane"
        );
    }

    #[test]
    fn qwen_causal_head_norms_and_tied_selected_rows_reach_the_native_forward() {
        let (mut metadata, mut weights, mut constants) = literal();
        metadata.architecture_name = "qwen3".to_owned();
        metadata.layers[0].layer_kind = 0;
        for (role, name) in [(14, "attn_q_norm"), (15, "attn_k_norm")] {
            let index = metadata.sources.len() as u32;
            let offset = constants.len() as u64;
            metadata
                .sources
                .push(source(&format!("blk.0.{name}.weight"), 64, offset, true));
            metadata.layers[0].norms.push(ResidentNormReference {
                field_role: role,
                source_index: index,
                destination_offset: offset,
                destination_length: 256,
            });
            constants.extend((0..64).flat_map(|_| 1.0_f32.to_le_bytes()));
        }
        for source in metadata.sources.iter().take(4) {
            let start = source.destination_offset as usize;
            for row in 0..256 {
                weights[start + row * 272 + 16 + row] = 0x81;
            }
        }
        let embedding =
            metadata.sources[metadata.embedding_source_index as usize].destination_offset as usize;
        for row in 0..2 {
            for column in 0..256 {
                let value = if row == 0 {
                    column % 7 + 1
                } else {
                    column % 11 + 1
                };
                weights[embedding + row * 272 + 16 + column] = value as u8 ^ 0x80;
            }
        }
        let mut program =
            CpuEncoderProgram::new(ResidentProfileKind::Qwen3Dense, metadata, &constants)
                .expect("Qwen native plan");
        assert!(
            !program.plan.bidirectional && program.plan.head_norms && program.has_vocabulary_head
        );
        assert_eq!(
            program.plan.head.offset,
            program.metadata.sources[program.metadata.embedding_source_index as usize]
                .destination_offset
        );
        let mut scratch = CpuEncoderScratch::new(&program, 4, 4).expect("Qwen scratch");
        let causal = program
            .encode(
                &weights,
                &[0, 1],
                CpuEncoderOutput::MeanHidden,
                &mut scratch,
            )
            .expect("causal mean")
            .to_vec();
        // sequences packed into one pass answer with the bits each has alone
        let alone_last = program
            .encode(
                &weights,
                &[1, 0, 1],
                CpuEncoderOutput::LastHidden,
                &mut scratch,
            )
            .expect("alone last")
            .to_vec();
        let mut answers: Vec<Vec<f32>> = Vec::new();
        program
            .encode_sequences(
                &weights,
                &[
                    (&[0, 1][..], CpuEncoderOutput::MeanHidden),
                    (&[1, 0, 1][..], CpuEncoderOutput::LastHidden),
                ][..1],
                &mut scratch,
                &mut |_, answer| answers.push(answer.to_vec()),
            )
            .expect("pack of one");
        program
            .encode_sequences(
                &weights,
                &[
                    (&[0, 1][..], CpuEncoderOutput::MeanHidden),
                    (&[1][..], CpuEncoderOutput::LastHidden),
                ],
                &mut scratch,
                &mut |_, answer| answers.push(answer.to_vec()),
            )
            .expect("packed pass");
        let alone_one = program
            .encode(&weights, &[1], CpuEncoderOutput::LastHidden, &mut scratch)
            .expect("alone one")
            .to_vec();
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&answers[0]), bits(&causal));
        assert_eq!(bits(&answers[1]), bits(&causal));
        assert_eq!(bits(&answers[2]), bits(&alone_one));
        assert!(!alone_last.is_empty());
        program.plan.bidirectional = true;
        let foreign_mask = program
            .encode(
                &weights,
                &[0, 1],
                CpuEncoderOutput::MeanHidden,
                &mut scratch,
            )
            .expect("wrong mask control")
            .to_vec();
        assert!(
            causal
                .iter()
                .zip(&foreign_mask)
                .any(|(a, b)| (*a - *b).abs() > 1e-5)
        );
        program.plan.bidirectional = false;
        program.plan.head_norms = false;
        let missing_norms = program
            .encode(
                &weights,
                &[0, 1],
                CpuEncoderOutput::MeanHidden,
                &mut scratch,
            )
            .expect("omitted norms control")
            .to_vec();
        assert!(
            causal
                .iter()
                .zip(&missing_norms)
                .any(|(a, b)| (*a - *b).abs() > 1e-5)
        );
        program.plan.head_norms = true;
        let hidden = program
            .encode(
                &weights,
                &[0, 1],
                CpuEncoderOutput::LastHidden,
                &mut scratch,
            )
            .expect("last state")
            .to_vec();
        let expected: Vec<f32> = (0..2)
            .map(|row| {
                hidden
                    .iter()
                    .enumerate()
                    .map(|(column, &value)| {
                        let weight = if row == 0 {
                            column % 7 + 1
                        } else {
                            column % 11 + 1
                        };
                        f64::from(value) * weight as f64
                    })
                    .sum::<f64>() as f32
            })
            .collect();
        let selected = program
            .encode(
                &weights,
                &[0, 1],
                CpuEncoderOutput::SelectedLogits(&[1, 0]),
                &mut scratch,
            )
            .expect("tied head rows");
        for (actual, expected) in selected.iter().zip([expected[1], expected[0]]) {
            assert!((*actual - expected).abs() < 1e-3);
        }
        assert!((selected[0] - selected[1]).abs() > 100.0);
    }
}
