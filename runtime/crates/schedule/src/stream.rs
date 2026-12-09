// =============================================================================
// File: stream.rs
// Description: The mixed plan of a llama.cpp `qwen4exp` GGUF (profile `qwen4-exp` version 2, schedule class 5,
//              ADR-0068 amendment of 2026-12-08) for an engine that keeps its matrices in its own resident layout: every
//              tensor of the shared list (`tenta_execution_artifact::StreamTensors`) given its place in the engine's
//              arena by the engine's format recipes, or its place in the vector arena, the merged GDN matrices cut into
//              the planes the mixed layer names, and the stream's gated residual reads, the shared expert and the
//              n-gram layer beside them.
// Example: let plan = stream_plan(&metadata, &recipes, kernel_block_bytes)?;
// =============================================================================

//! **The file's bytes arrive as the metadata places them** (row-major, as stored) and an engine whose products read
//! another layout re-lays each tensor as it lands: [`StreamDestination`] names, for every source (or rows of one),
//! where its bytes go and in which layout, as a [`ResidentMetadataSource`] whose `source_*` fields are the part of the
//! file it reads and whose `destination_*` fields are the engine's (`transcode::write_resident_tensor` reads exactly
//! that record). Vectors (`F32`, and a `BF16` record narrower than a 256-column step: the n-gram convolution's taps)
//! go to the vector arena as `f32`, whose values the plan cannot know before the weights land: it reserves them as
//! zeros and the engine writes them at the place each destination names.
//!
//! **The mixed layer's planes stay the Qwen hybrid's**: a GDN layer's `qkv` and `gate` are the two row ranges of
//! `attn_qkv_gate` (`[q k v | z]`), its `beta` and `alpha` the two of `ssm_beta_alpha` (`[beta | alpha]`); a QSA
//! layer's `query` is `attn_q` (each head's query, then its gate), and every layer's feed-forward is the routed block
//! (the experts' three stacks, the router in the vector arena, renormalised top-k) with the shared expert beside it.

use std::io;

use tenta_core_types::ModelShape;
use tenta_execution_artifact::{
    ResidentFormatRecipe, ResidentMetadata, ResidentMetadataSource, STREAM_GGUF_BF16,
    STREAM_GGUF_F32, STREAM_SCHEDULE_CLASS, STREAM_WEIGHT_ALIGNMENT, StreamFigures, StreamGateUp,
    StreamMixerTensors, StreamResidualTensors, StreamTensor, StreamTensors,
};

use crate::dense::plane_of;
use crate::manifest::ArenaSource;
use crate::mixed::{Layer, MixedPlan, RoutedLayer};
use crate::plane::{Kind, Plane};

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Where a destination's bytes land.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamTarget {
    /// The weights arena, at the record's `destination_offset`, in its layout.
    Arena,
    /// The vector arena, as `f32` values from `offset` (an index of values); `bf16` when the source stores `BF16`.
    Vector { offset: u64, bf16: bool },
}

/// **One destination**: a source (or rows of one) and where it lands.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamDestination {
    /// The source's index in the metadata.
    pub source: u32,
    /// The bytes of the source this destination reads: `(first byte, bytes)` relative to the source's start.
    pub bytes: (u64, u64),
    pub target: StreamTarget,
    /// The record `transcode::write_resident_tensor` reads: the source's fields narrowed to [`Self::bytes`], the
    /// destination the engine's (for [`StreamTarget::Arena`]).
    pub record: ResidentMetadataSource,
}

/// A gated residual read's arena places.
#[derive(Clone, Copy, Debug)]
pub struct StreamRead {
    /// The norm over the stream (`stream_width` values in the vector arena).
    pub norm: u64,
    pub down_inject: Plane,
    pub up: Plane,
}

/// What a routed-stream layer adds to a mixed layer.
#[derive(Clone, Copy, Debug)]
pub struct StreamLayerParts {
    pub attn: StreamRead,
    pub ffn: StreamRead,
    /// The shared expert's gate vector (`hidden` values in the vector arena).
    pub shared_gate: u64,
    /// The shared expert's `gate`, `up` and `down`.
    pub shared: [Plane; 3],
    /// A sparse-attention layer's indexer, `None` on a recurrent layer.
    pub index: Option<StreamIndex>,
}

/// **A sparse-attention layer's indexer places** (ADR-0068 §9, [`crate::qsa`]): its query heads' and its raw key's
/// products and the two norms' gains (the file's stored `1 + w`, `index_head_dim` values each in the vector arena).
#[derive(Clone, Copy, Debug)]
pub struct StreamIndex {
    pub query: Plane,
    pub key: Plane,
    pub query_norm: u64,
    pub key_norm: u64,
}

/// The n-gram layer's places.
#[derive(Clone, Copy, Debug)]
pub struct StreamNgram {
    pub layer: usize,
    pub key: Plane,
    pub value: Plane,
    /// The convolution's taps (`table_conv_kernel x stream_width` values, tap-major as the file stores them).
    pub conv: u64,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
}

/// **The routed-stream part of a mixed plan.**
#[derive(Clone, Debug)]
pub struct StreamParts {
    pub figures: StreamFigures,
    pub layers: Vec<StreamLayerParts>,
    pub ngram: StreamNgram,
    pub final_mix: StreamRead,
    /// Every destination, in the metadata's source order (a source cut in parts once a part).
    pub destinations: Vec<StreamDestination>,
}

/// Builds the plan's arena as destinations are named.
struct Placer<'a> {
    metadata: &'a ResidentMetadata,
    recipes: &'a [ResidentFormatRecipe],
    kernel_stride: fn(Kind) -> usize,
    arena: u64,
    vectors: u64,
    destinations: Vec<StreamDestination>,
}

impl<'a> Placer<'a> {
    fn index_of(&self, tensor: &StreamTensor) -> io::Result<(u32, &'a ResidentMetadataSource)> {
        let metadata: &'a ResidentMetadata = self.metadata;
        let source = tensor
            .source(&metadata.sources)
            .map_err(|refusal| invalid(refusal.to_string()))?;
        let index = metadata
            .sources
            .iter()
            .position(|candidate| std::ptr::eq(candidate, source))
            .and_then(|at| u32::try_from(at).ok())
            .ok_or_else(|| invalid(format!("{} has no index", tensor.name)))?;
        Ok((index, source))
    }

    /// A vector's place: its values in the vector arena.
    fn vector(&mut self, tensor: &StreamTensor) -> io::Result<u64> {
        let (index, source) = self.index_of(tensor)?;
        let bf16 = match source.source_encoding {
            STREAM_GGUF_F32 => false,
            STREAM_GGUF_BF16 => true,
            other => {
                return Err(invalid(format!(
                    "{} is a vector stored in encoding {other}, neither F32 nor BF16",
                    tensor.name
                )));
            }
        };
        let offset = self.vectors;
        self.vectors += tensor.values();
        self.destinations.push(StreamDestination {
            source: index,
            bytes: (0, source.source_byte_length),
            target: StreamTarget::Vector { offset, bf16 },
            record: source.clone(),
        });
        Ok(offset)
    }

    /// A matrix's rows `rows` (all of them where `None`), laid out by the engine's recipe for its encoding, as a plane.
    fn plane(&mut self, tensor: &StreamTensor, rows: Option<(u64, u64)>) -> io::Result<Plane> {
        let (index, source) = self.index_of(tensor)?;
        let recipe = self
            .recipes
            .iter()
            .find(|recipe| recipe.source_encoding == source.source_encoding)
            .ok_or_else(|| {
                invalid(format!(
                    "{} is stored in encoding {}, which this engine lays out by no recipe",
                    tensor.name, source.source_encoding
                ))
            })?;
        let (first, last) = rows.unwrap_or((0, tensor.n * tensor.outer));
        let (k, real) = (tensor.k, last - first);
        let elements = u64::from(recipe.block_elements);
        if k == 0 || !k.is_multiple_of(elements) || real == 0 {
            return Err(invalid(format!(
                "{}'s rows of {k} are not whole {elements}-element blocks",
                tensor.name
            )));
        }
        // a source row's bytes, from the source's own length (its encoding's blocks)
        let all_rows = tensor.n * tensor.outer;
        let row_bytes = source.source_byte_length / all_rows;
        if row_bytes * all_rows != source.source_byte_length {
            return Err(invalid(format!(
                "{}'s bytes are not whole rows",
                tensor.name
            )));
        }
        let multiple = u64::from(recipe.row_padding_multiple.max(1));
        // a stack of experts pads each expert's rows (each expert one plane); a matrix its rows
        let (planes, rows_each) = if tensor.outer > 1 && rows.is_none() {
            (tensor.outer, tensor.n)
        } else {
            (1, real)
        };
        let stored_each = rows_each.next_multiple_of(multiple);
        if planes > 1 && stored_each != rows_each {
            return Err(invalid(format!(
                "{}'s experts of {rows_each} rows are not whole groups of {multiple}",
                tensor.name
            )));
        }
        let stored = stored_each * planes;
        let steps = k / elements;
        let length = stored * steps * u64::from(recipe.block_bytes);
        let offset = self.arena.next_multiple_of(STREAM_WEIGHT_ALIGNMENT);
        self.arena = offset + length;
        let mut record = source.clone();
        record.source_byte_offset = source.source_byte_offset + first * row_bytes;
        record.source_byte_length = real * row_bytes;
        record.source_dimensions = vec![k, real];
        record.destination_offset = offset;
        record.destination_length = length;
        let narrow = |value: u64| {
            u32::try_from(value)
                .map_err(|_| invalid(format!("{}: a width past 32 bits", tensor.name)))
        };
        record.destination_rows = narrow(stored)?;
        record.destination_columns = narrow(k)?;
        // the groups a one-row product answers: the real rows' (the padding a tile pass covers is no weight a step
        // streams; a 260-row stream read stored as 384 reads nine groups, not twelve)
        record.destination_groups = narrow(real.div_ceil(32))?;
        record.destination_encoding = recipe.destination_encoding;
        record.destination_group_shift = recipe.group_shift;
        record.destination_row_padding = narrow(stored - real)?;
        record.destination_block_bytes = recipe.block_bytes;
        let mut plane = plane_of(&record, self.kernel_stride)?;
        if planes > 1 {
            // one expert's plane; `bytes` the whole stack (the routed block reads expert `e` at `e` planes past it)
            plane.rows =
                usize::try_from(rows_each).map_err(|_| invalid("rows past a usize".to_owned()))?;
            plane.groups = plane.rows.div_ceil(32);
        }
        self.destinations.push(StreamDestination {
            source: index,
            bytes: (first * row_bytes, real * row_bytes),
            target: StreamTarget::Arena,
            record,
        });
        Ok(plane)
    }

    fn read(&mut self, tensors: &StreamResidualTensors) -> io::Result<StreamRead> {
        Ok(StreamRead {
            norm: self.vector(&tensors.norm)?,
            down_inject: self.plane(&tensors.down_inject, None)?,
            up: self.plane(&tensors.up, None)?,
        })
    }
}

/// **The values a routed-stream plan's vector arena holds**, from the tensor list alone: each layer's two read norms,
/// its mixer's vectors (a GDN layer's convolution, `A`, time-step bias and norm; a QSA layer's query and key norms and
/// its indexer's two), its router and shared gate, then the n-gram layer's convolution and three norms and the final
/// mixer's norm — the vectors [`stream_plan`] places, in its order. A cut is sized by it before any file is read, and
/// [`stream_plan`] refuses a plan whose arena it does not describe.
#[must_use]
pub fn stream_vector_values(tensors: &StreamTensors) -> u64 {
    let layers: u64 = tensors
        .layers
        .iter()
        .map(|layer| {
            let mixer = match &layer.mixer {
                StreamMixerTensors::Gdn(g) => {
                    g.conv.values() + g.a.values() + g.dt_bias.values() + g.norm.values()
                }
                StreamMixerTensors::Qsa(q) => {
                    q.q_norm.values()
                        + q.k_norm.values()
                        + q.index_q_norm.values()
                        + q.index_k_norm.values()
                }
            };
            layer.attn.norm.values()
                + mixer
                + layer.ffn.norm.values()
                + layer.routed.router.values()
                + layer.routed.shared_gate.values()
        })
        .sum();
    let g = &tensors.ngram;
    layers
        + g.conv.values()
        + g.norm_key.values()
        + g.norm_query.values()
        + g.norm_conv.values()
        + tensors.final_mix.norm.values()
}

/// **The mixed plan of a `qwen4exp` GGUF**: the shared tensor list placed by the engine's `recipes` (one a source
/// encoding the engine keeps a matrix in) at its `kernel_stride`.
///
/// # Errors
///
/// `InvalidData` for metadata that is not schedule class 5's GGUF member, a tensor the list refuses (missing, in an
/// encoding outside its own, of other dimensions), or a matrix whose encoding has no recipe here.
pub fn stream_plan(
    metadata: &ResidentMetadata,
    recipes: &[ResidentFormatRecipe],
    kernel_stride: fn(Kind) -> usize,
) -> io::Result<MixedPlan> {
    if metadata.schedule_class != STREAM_SCHEDULE_CLASS {
        return Err(invalid(format!(
            "schedule class {} is not the routed-stream one",
            metadata.schedule_class
        )));
    }
    let shape: ModelShape = metadata.shape;
    let recurrence = shape
        .recurrence
        .ok_or_else(|| invalid("a routed-stream shape names its recurrence".to_owned()))?;
    let tensors = StreamTensors::of_sources(&shape, &metadata.sources)
        .and_then(|tensors| tensors.admit(&metadata.sources).map(|()| tensors))
        .map_err(|refusal| invalid(refusal.to_string()))?;
    let f = tensors.figures;
    let mut placer = Placer {
        metadata,
        recipes,
        kernel_stride,
        arena: 0,
        vectors: 0,
        destinations: Vec::new(),
    };
    let mut layers = Vec::with_capacity(f.layers);
    let mut stream_layers = Vec::with_capacity(f.layers);
    for named in &tensors.layers {
        let attn = placer.read(&named.attn)?;
        let mut layer = Layer {
            query: None,
            key: None,
            value: None,
            output: None,
            qkv: None,
            gate: None,
            alpha: None,
            beta: None,
            ssm_out: None,
            ffn_gate: attn.up,
            ffn_up: attn.up,
            ffn_down: attn.up,
            attn_norm: 0,
            post_norm: 0,
            q_norm: 0,
            k_norm: 0,
            ssm_norm: 0,
            conv: 0,
            ssm_a: 0,
            dt_bias: 0,
            gemma: None,
            routed: None,
        };
        let mut index = None;
        match &named.mixer {
            StreamMixerTensors::Gdn(g) => {
                let (channels, inner, heads) = (f.channels(), f.inner(), f.value_heads);
                layer.qkv = Some(placer.plane(&g.qkv_gate, Some((0, channels)))?);
                layer.gate = Some(placer.plane(&g.qkv_gate, Some((channels, channels + inner)))?);
                layer.beta = Some(placer.plane(&g.beta_alpha, Some((0, heads)))?);
                layer.alpha = Some(placer.plane(&g.beta_alpha, Some((heads, 2 * heads)))?);
                layer.conv = placer.vector(&g.conv)?;
                layer.ssm_a = placer.vector(&g.a)?;
                layer.dt_bias = placer.vector(&g.dt_bias)?;
                layer.ssm_norm = placer.vector(&g.norm)?;
                layer.ssm_out = Some(placer.plane(&g.out, None)?);
            }
            StreamMixerTensors::Qsa(q) => {
                layer.query = Some(placer.plane(&q.q, None)?);
                layer.key = Some(placer.plane(&q.k, None)?);
                layer.value = Some(placer.plane(&q.v, None)?);
                layer.q_norm = placer.vector(&q.q_norm)?;
                layer.k_norm = placer.vector(&q.k_norm)?;
                layer.output = Some(placer.plane(&q.out, None)?);
                // the indexer's weights, read by the sparse attention's selection
                index = Some(StreamIndex {
                    query: placer.plane(&q.index_q, None)?,
                    key: placer.plane(&q.index_k, None)?,
                    query_norm: placer.vector(&q.index_q_norm)?,
                    key_norm: placer.vector(&q.index_k_norm)?,
                });
            }
        }
        let ffn = placer.read(&named.ffn)?;
        let r = &named.routed;
        let router = placer.vector(&r.router)?;
        let shared_gate = placer.vector(&r.shared_gate)?;
        let (gate, up) = match &r.gate_up {
            StreamGateUp::Split { gate, up } => {
                (placer.plane(gate, None)?, placer.plane(up, None)?)
            }
            StreamGateUp::Merged(merged) => {
                return Err(invalid(format!(
                    "{} merges the experts' gate and up; this plan reads them as two stacks",
                    merged.name
                )));
            }
        };
        let down = placer.plane(&r.down, None)?;
        let shared = [
            placer.plane(&r.shared[0], None)?,
            placer.plane(&r.shared[1], None)?,
            placer.plane(&r.shared[2], None)?,
        ];
        let plane_bytes = |plane: &Plane| RoutedLayer::plane_bytes_of(plane);
        layer.ffn_gate = gate;
        layer.ffn_up = up;
        layer.ffn_down = down;
        layer.routed = Some(RoutedLayer {
            router,
            experts: usize::try_from(f.experts)
                .map_err(|_| invalid("experts past a usize".to_owned()))?,
            top_k: usize::try_from(f.top_k)
                .map_err(|_| invalid("top k past a usize".to_owned()))?,
            width: usize::try_from(f.expert_width)
                .map_err(|_| invalid("an expert past a usize".to_owned()))?,
            normalise: true,
            scale: 1.0,
            gate_plane_bytes: plane_bytes(&gate),
            up_plane_bytes: plane_bytes(&up),
            down_plane_bytes: plane_bytes(&down),
        });
        layers.push(layer);
        stream_layers.push(StreamLayerParts {
            attn,
            ffn,
            shared_gate,
            shared,
            index,
        });
    }
    let g = &tensors.ngram;
    let ngram = StreamNgram {
        layer: f.table_layer,
        key: placer.plane(&g.key, None)?,
        value: placer.plane(&g.value, None)?,
        conv: placer.vector(&g.conv)?,
        norm_key: placer.vector(&g.norm_key)?,
        norm_query: placer.vector(&g.norm_query)?,
        norm_conv: placer.vector(&g.norm_conv)?,
    };
    let final_mix = placer.read(&tensors.final_mix)?;
    let head = placer.plane(&tensors.head, None)?;
    let embedding = placer.plane(&tensors.embedding, None)?;
    let embedding_record = placer
        .destinations
        .last()
        .map(|destination| destination.record.clone())
        .ok_or_else(|| invalid("the embedding has no destination".to_owned()))?;
    // every source of the file is read (the table's tensor is no source)
    let mut read = vec![false; metadata.sources.len()];
    for destination in &placer.destinations {
        if let Some(slot) = read.get_mut(destination.source as usize) {
            *slot = true;
        }
    }
    if let Some(unread) = metadata
        .sources
        .iter()
        .zip(&read)
        .find_map(|(source, read)| (!read).then_some(&source.name))
    {
        return Err(invalid(format!(
            "{unread} is a source no part of the plan reads"
        )));
    }
    // the arena's sources stay the metadata's (where the host writes them); the engine re-lays each as it lands
    let arena_sources: Vec<ArenaSource> = metadata
        .sources
        .iter()
        .enumerate()
        .map(|(index, source)| ArenaSource {
            index: index as u32,
            offset: source.destination_offset,
            length: source.destination_length,
        })
        .collect();
    if placer.vectors != stream_vector_values(&tensors) {
        return Err(invalid(format!(
            "the plan's vector arena holds {} values and the tensor list's {}",
            placer.vectors,
            stream_vector_values(&tensors)
        )));
    }
    let vector_values = vec![
        0.0_f32;
        usize::try_from(placer.vectors)
            .map_err(|_| invalid("vectors past a usize".to_owned()))?
    ];
    Ok(MixedPlan {
        shape,
        recurrence,
        bidirectional: false,
        head_norms: true,
        rope_table: None,
        layers,
        head,
        output_norm: 0,
        embedding_offset: embedding.offset,
        embedding_row_bytes: crate::manifest::embedding_row_bytes(&embedding_record)?,
        embedding_kind: embedding.kind,
        embedding_group_shift: embedding.group_shift,
        vocabulary: usize::try_from(f.vocabulary)
            .map_err(|_| invalid("vocabulary past a usize".to_owned()))?,
        arena_bytes: placer.arena.next_multiple_of(STREAM_WEIGHT_ALIGNMENT),
        vector_values,
        arena_sources,
        stream: Some(Box::new(StreamParts {
            figures: f,
            layers: stream_layers,
            ngram,
            final_mix,
            destinations: placer.destinations,
        })),
    })
}

/// What one landed destination answers: its bytes re-laid for the weights arena, or its values for the vector arena.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamLanded {
    Arena { offset: u64, bytes: Vec<u8> },
    Vector { offset: u64, values: Vec<f32> },
}

/// **The file's bytes re-laid as they land**: each write the host makes at the metadata's arena offsets is copied
/// into the destinations it covers, and a destination whose bytes are all in answers its re-laid form at once (its
/// buffer then dropped, so a load holds at most the destinations still being written).
#[derive(Debug)]
pub struct StreamLanding {
    destinations: Vec<StreamDestination>,
    /// Each destination's first byte in the host's arena, ascending; the index into `destinations`.
    starts: Vec<(u64, usize)>,
    buffers: Vec<Option<Vec<u8>>>,
    filled: Vec<u64>,
    landed: usize,
}

impl StreamLanding {
    /// The landing of `parts`' destinations, written at `metadata`'s arena offsets.
    ///
    /// # Errors
    ///
    /// `InvalidData` when a destination names a source the metadata lacks, or two destinations read one byte.
    pub fn new(parts: &StreamParts, metadata: &ResidentMetadata) -> io::Result<Self> {
        let mut starts = Vec::with_capacity(parts.destinations.len());
        for (at, destination) in parts.destinations.iter().enumerate() {
            let source = metadata
                .sources
                .get(destination.source as usize)
                .ok_or_else(|| invalid("a destination names no source".to_owned()))?;
            starts.push((source.destination_offset + destination.bytes.0, at));
        }
        starts.sort_unstable();
        for pair in starts.windows(2) {
            if let [(start, at), (next, _)] = pair {
                let length = parts.destinations.get(*at).map_or(0, |d| d.bytes.1);
                if start + length > *next {
                    return Err(invalid("two destinations read one byte".to_owned()));
                }
            }
        }
        let count = parts.destinations.len();
        Ok(Self {
            destinations: parts.destinations.clone(),
            starts,
            buffers: vec![None; count],
            filled: vec![0; count],
            landed: 0,
        })
    }

    /// Whether every destination has landed.
    #[must_use]
    pub fn whole(&self) -> bool {
        self.landed == self.destinations.len()
    }

    /// **Lands one write** of `bytes` at the host's arena `offset`: the destinations it completes, re-laid.
    ///
    /// # Errors
    ///
    /// `InvalidData` for a write past every destination's bytes, a destination written past its length, or a re-lay the
    /// transcoder refuses.
    pub fn land(&mut self, offset: u64, bytes: &[u8]) -> io::Result<Vec<StreamLanded>> {
        let end = offset + bytes.len() as u64;
        let mut answered = Vec::new();
        let mut covered = 0_u64;
        let first = self
            .starts
            .partition_point(|(start, _)| *start <= offset)
            .saturating_sub(1);
        for &(start, at) in self.starts.get(first..).unwrap_or_default() {
            if start >= end {
                break;
            }
            let Some(destination) = self.destinations.get(at) else {
                continue;
            };
            let length = destination.bytes.1;
            let (from, to) = (offset.max(start), end.min(start + length));
            if from >= to {
                continue;
            }
            covered += to - from;
            let slot = self
                .buffers
                .get_mut(at)
                .ok_or_else(|| invalid("a destination has no buffer".to_owned()))?;
            let buffer = slot.get_or_insert_with(|| vec![0; length as usize]);
            let (into, out) = ((from - start) as usize, (from - offset) as usize);
            let span = (to - from) as usize;
            buffer
                .get_mut(into..into + span)
                .zip(bytes.get(out..out + span))
                .map(|(into, from)| into.copy_from_slice(from))
                .ok_or_else(|| invalid("a write lies past its destination".to_owned()))?;
            let filled = self
                .filled
                .get_mut(at)
                .ok_or_else(|| invalid("a destination has no count".to_owned()))?;
            *filled += to - from;
            if *filled > length {
                return Err(invalid("a destination was written twice".to_owned()));
            }
            if *filled == length {
                let buffer = slot.take().unwrap_or_default();
                answered.push(relay(destination, &buffer)?);
                self.landed += 1;
            }
        }
        if covered != bytes.len() as u64 {
            return Err(invalid(format!(
                "a write of {} bytes at {offset} covers {covered} bytes of the plan's destinations",
                bytes.len()
            )));
        }
        Ok(answered)
    }
}

/// One whole destination's bytes, re-laid.
fn relay(destination: &StreamDestination, bytes: &[u8]) -> io::Result<StreamLanded> {
    match destination.target {
        StreamTarget::Arena => {
            let length = usize::try_from(destination.record.destination_length)
                .map_err(|_| invalid("a destination past a usize".to_owned()))?;
            let mut out = vec![0_u8; length];
            let written = tenta_execution_artifact::write_resident_tensor(
                &destination.record,
                bytes,
                &mut out,
            )
            .map_err(|refusal| invalid(refusal.to_string()))?;
            if written != length {
                return Err(invalid(format!(
                    "{} re-laid {written} of {length} bytes",
                    destination.record.name
                )));
            }
            Ok(StreamLanded::Arena {
                offset: destination.record.destination_offset,
                bytes: out,
            })
        }
        StreamTarget::Vector { offset, bf16 } => {
            let values = if bf16 {
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
                    .collect()
            } else {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect()
            };
            Ok(StreamLanded::Vector { offset, values })
        }
    }
}
