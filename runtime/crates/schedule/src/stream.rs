// =============================================================================
// File: stream.rs
// Description: The mixed plan of a routed-stream member kept as stored (profile `qwen4-exp` version 3, schedule class 5,
//              ADR-0068 amendments of 2026-12-08 and 2026-12-09) for an engine that keeps its matrices in its own
//              resident layout: every tensor of the shared list (`tenta_execution_artifact::StreamTensors`), a llama.cpp
//              `qwen4exp` GGUF's or an MLX release's, given its place in the engine's arena by the engine's format
//              recipes, or its place in the vector arena as the value a kernel reads, a merged pair cut into the planes
//              the mixed layer names and a split pair joined where the engine reads one plane, and the stream's gated
//              residual reads, the shared expert and the n-gram layer beside them.
// Example: let plan = stream_plan(&metadata, &recipes, kernel_block_bytes, &[StreamForm::LlamaCpp], StreamAffineHeaders::Widened, StreamRouter::Widened)?;
// =============================================================================

//! **The file's bytes arrive as the metadata places them** (row-major, as stored) and an engine whose products read
//! another layout re-lays each tensor as it lands: [`StreamDestination`] names, for every source (or rows of one),
//! where its bytes go and in which layout, as a [`ResidentMetadataSource`] whose `source_*` fields are the part of the
//! file it reads and whose `destination_*` fields are the engine's (`transcode::write_resident_tensor` reads exactly
//! that record; an MLX affine matrix's codes, scales and biases land together and are written by
//! `write_affine_resident`). Vectors go to the vector arena as `f32`, whose values the plan cannot know before the
//! weights land: it reserves them as zeros and the engine writes them at the place each destination names, each the
//! value a kernel reads (llama.cpp's convention: a release's zero-centred gain `w` lands as `1 + w`, its `A_log` as
//! `−exp(A_log)`, `StreamConvention`).
//!
//! **The mixed layer's planes stay the Qwen hybrid's**: a GDN layer's `qkv` and `gate` are the two row ranges of
//! `attn_qkv_gate` (`[q k v | z]`) or its two records, its `beta` and `alpha` the two of `ssm_beta_alpha`
//! (`[beta | alpha]`) or its two records; a gated residual's `down` and `inject` are one plane (`[down | inject]`, a
//! split pair's two records one after the other in it); a QSA layer's `query` is `attn_q` (each head's query, then its
//! gate), its indexer's query and key `q_proj` and `k_proj` or the two row ranges of the joined `qk_proj`; and every
//! layer's feed-forward is the routed block (the experts' three stacks, the router in the vector arena, renormalised
//! top-k) with the shared expert beside it. The prediction block's sources are set aside: no pass reads them yet.

use std::io;

use tenta_core_types::ModelShape;
use tenta_core_types::encoding_code::{MLX_AFFINE_RESIDENT, MLX_AFFINE_SOURCE};
use tenta_execution_artifact::{
    AffineResident, AffineScaleEncoding, AffineSource, ResidentFormatRecipe, ResidentMetadata,
    ResidentMetadataSource, STREAM_GGUF_BF16, STREAM_GGUF_F16, STREAM_GGUF_F32,
    STREAM_SCHEDULE_CLASS, STREAM_WEIGHT_ALIGNMENT, StreamAffine, StreamFigures, StreamForm,
    StreamGateUp, StreamMetadata, StreamMixerTensors, StreamPair, StreamResidualTensors,
    StreamTensor, StreamTensors, StreamVectorRead,
};
use tenta_ngram::{AffineParameter, RowEncoding};

use crate::dense::{plane_of, plane_of_kind};
use crate::manifest::ArenaSource;
use crate::mixed::{Layer, MixedPlan, RoutedLayer};
use crate::plane::{Kind, Plane};

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Where a destination's bytes land.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StreamTarget {
    /// The weights arena, at the record's `destination_offset`, in its layout.
    Arena,
    /// **The vector arena from word `offset` (an index of 4-byte values), the source's bytes as stored**: a release's
    /// `BF16` router under [`StreamRouter::AsStored`], two values a word (the first in the low half), the last word's
    /// high half zero where the values are odd.
    Kept { offset: u64 },
    /// The vector arena, as `f32` values from `offset` (an index of values): the source's rows of `width` values in
    /// `encoding`, each value as `read` turns it into what a kernel reads.
    Vector {
        offset: u64,
        encoding: RowEncoding,
        width: u64,
        read: StreamVectorRead,
    },
}

/// **The width an MLX affine plane's `(scale, bias)` pairs land in**: the engine's, as its kernels read them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamAffineHeaders {
    /// Every pair widened to `f32` exactly (the resident layout's default).
    Widened,
    /// Each pair in the release's own width (the native-format rule): a `BF16` or `F16` release's pairs as stored,
    /// an `F32` release's as `f32`; at a group of 128 every pair `f32` (a half header there would take the `f32` one's
    /// eight bytes once its codes are aligned).
    AsStored,
}

/// **The width a release's router lands in**: the engine's, as its route kernels read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamRouter {
    /// Every value widened to `f32` exactly (the vector arena's default).
    Widened,
    /// A `BF16` router as stored (the native-format rule, [`StreamTarget::Kept`]; its layer's
    /// [`RoutedLayer::router_bf16`]), every other router widened: the kernels widen each value exactly, so the logits
    /// keep their bits and the router's bytes halve.
    AsStored,
}

/// **An MLX affine matrix's scales and biases** beside its codes: each `(source, (first byte, bytes))` of the rows the
/// destination reads, their encoding (`F32`, `BF16` or `F16`) and, for a plane, the resident layout they land in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamParameters {
    pub scales: (u32, (u64, u64)),
    pub biases: (u32, (u64, u64)),
    pub encoding: u32,
    /// The plane's layout (its setting and header width); `None` for a vector, which lands as `f32` values.
    pub resident: Option<AffineResident>,
}

/// **One destination**: a source (or rows of one) and where it lands.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamDestination {
    /// The source's index in the metadata.
    pub source: u32,
    /// The bytes of the source this destination reads: `(first byte, bytes)` relative to the source's start.
    pub bytes: (u64, u64),
    /// An MLX affine matrix's scales and biases, read with its codes; `None` for every other encoding.
    pub parameters: Option<StreamParameters>,
    pub target: StreamTarget,
    /// The record `transcode::write_resident_tensor` reads: the source's fields narrowed to [`Self::bytes`], the
    /// destination the engine's (for [`StreamTarget::Arena`]).
    pub record: ResidentMetadataSource,
}

impl StreamDestination {
    /// `(source, (first byte, bytes))` of each part the destination reads: its codes or its one record, then an affine
    /// matrix's scales and biases.
    #[must_use]
    pub fn parts(&self) -> Vec<(u32, (u64, u64))> {
        let mut parts = vec![(self.source, self.bytes)];
        if let Some(parameters) = &self.parameters {
            parts.extend([parameters.scales, parameters.biases]);
        }
        parts
    }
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
/// products and the two norms' gains (`1 + w` as a kernel reads them, `index_head_dim` values each in the vector arena).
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
    /// The convolution's taps (`table_conv_kernel x stream_width` values, a channel's taps together, as the file stores
    /// them).
    pub conv: u64,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
}

/// **The routed-stream part of a mixed plan.**
#[derive(Clone, Debug)]
pub struct StreamParts {
    pub figures: StreamFigures,
    /// The conventions the file's tensors follow: a kernel parameter where the two differ beyond a vector's values (the
    /// Gated DeltaNet's value heads, tiled by llama.cpp's converter and grouped by key head in the checkpoint).
    pub form: StreamForm,
    pub layers: Vec<StreamLayerParts>,
    pub ngram: StreamNgram,
    pub final_mix: StreamRead,
    /// Every destination, in the order the plan names them (a source cut in parts once a part).
    pub destinations: Vec<StreamDestination>,
    /// The sources no part of the plan reads, set aside as they land: the prediction block's (no pass reads it yet).
    pub aside: Vec<u32>,
}

/// A tensor's source as the plan reads it: its index, its record and, for an MLX affine matrix, its setting.
struct Resolved<'a> {
    index: u32,
    source: &'a ResidentMetadataSource,
    affine: Option<StreamAffine>,
}

/// Builds the plan's arena as destinations are named.
struct Placer<'a> {
    metadata: &'a ResidentMetadata,
    form: StreamForm,
    recipes: &'a [ResidentFormatRecipe],
    kernel_stride: fn(Kind) -> usize,
    headers: StreamAffineHeaders,
    router: StreamRouter,
    arena: u64,
    vectors: u64,
    /// The values [`stream_vector_values`] counts that a router kept as stored does not take a word of.
    kept: u64,
    destinations: Vec<StreamDestination>,
}

/// The `(first byte, bytes)` of rows `first .. last` of a source whose `rows` rows are `bytes` long together.
fn rows_of(name: &str, bytes: u64, rows: u64, (first, last): (u64, u64)) -> io::Result<(u64, u64)> {
    let row = bytes / rows.max(1);
    if rows == 0 || row * rows != bytes {
        return Err(invalid(format!("{name}'s bytes are not whole rows")));
    }
    Ok((first * row, (last - first) * row))
}

impl<'a> Placer<'a> {
    fn resolve(&self, tensor: &StreamTensor) -> io::Result<Resolved<'a>> {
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
        let affine = tensor
            .affine(&metadata.sources)
            .map_err(|refusal| invalid(refusal.to_string()))?;
        Ok(Resolved {
            index,
            source,
            affine,
        })
    }

    /// **An affine matrix's scales and biases for rows `range` of its `rows`**.
    fn parameters(
        &self,
        tensor: &StreamTensor,
        affine: &StreamAffine,
        rows: u64,
        range: (u64, u64),
    ) -> io::Result<StreamParameters> {
        let part = |at: usize| -> io::Result<(u32, (u64, u64))> {
            let source =
                self.metadata.sources.get(at).ok_or_else(|| {
                    invalid(format!("{}'s parameters have no source", tensor.name))
                })?;
            let index =
                u32::try_from(at).map_err(|_| invalid("a source index past 32 bits".to_owned()))?;
            Ok((
                index,
                rows_of(&source.name, source.source_byte_length, rows, range)?,
            ))
        };
        Ok(StreamParameters {
            scales: part(affine.scales)?,
            biases: part(affine.biases)?,
            encoding: affine.parameter,
            resident: None,
        })
    }

    /// **A router's place**: under [`StreamRouter::AsStored`] a `BF16` router as stored, its values two a word of the
    /// vector arena (`true`), else [`Self::vector`]'s (`false`).
    fn router(&mut self, tensor: &StreamTensor) -> io::Result<(u64, bool)> {
        let resolved = self.resolve(tensor)?;
        let kept = self.router == StreamRouter::AsStored
            && resolved.affine.is_none()
            && resolved.source.source_encoding == STREAM_GGUF_BF16
            && tensor.convention.read_under(self.form) == StreamVectorRead::AsStored;
        if !kept {
            return Ok((self.vector(tensor)?, false));
        }
        let values = tensor.values();
        if resolved.source.source_byte_length != 2 * values {
            return Err(invalid(format!(
                "{}: {} bytes are not {values} BF16 values",
                tensor.name, resolved.source.source_byte_length
            )));
        }
        let words = values.div_ceil(2);
        let offset = self.vectors;
        self.vectors += words;
        self.kept += values - words;
        self.destinations.push(StreamDestination {
            source: resolved.index,
            bytes: (0, resolved.source.source_byte_length),
            parameters: None,
            target: StreamTarget::Kept { offset },
            record: resolved.source.clone(),
        });
        Ok((offset, true))
    }

    /// A vector's place: its values in the vector arena, as a kernel reads them.
    fn vector(&mut self, tensor: &StreamTensor) -> io::Result<u64> {
        let resolved = self.resolve(tensor)?;
        let source = resolved.source;
        let rows = tensor.n * tensor.outer;
        let (encoding, width, parameters) = match &resolved.affine {
            Some(affine) => {
                let parameter = match affine.parameter {
                    STREAM_GGUF_F32 => AffineParameter::F32,
                    STREAM_GGUF_BF16 => AffineParameter::Bf16,
                    _ => AffineParameter::F16,
                };
                let encoding = u8::try_from(affine.bits)
                    .ok()
                    .zip(u16::try_from(affine.group).ok())
                    .and_then(|(bits, group)| RowEncoding::mlx_affine(bits, group, parameter))
                    .ok_or_else(|| invalid(format!("{} names no MLX row", tensor.name)))?;
                let parameters = self.parameters(tensor, affine, rows, (0, rows))?;
                (encoding, tensor.k, Some(parameters))
            }
            None => {
                let encoding = match source.source_encoding {
                    STREAM_GGUF_F32 => RowEncoding::F32,
                    STREAM_GGUF_BF16 => RowEncoding::Bf16,
                    STREAM_GGUF_F16 => RowEncoding::F16,
                    other => {
                        return Err(invalid(format!(
                            "{} is a vector stored in encoding {other}, none of F32, BF16, F16 or MLX affine",
                            tensor.name
                        )));
                    }
                };
                (encoding, tensor.values(), None)
            }
        };
        let offset = self.vectors;
        self.vectors += tensor.values();
        self.destinations.push(StreamDestination {
            source: resolved.index,
            bytes: (0, source.source_byte_length),
            parameters,
            target: StreamTarget::Vector {
                offset,
                encoding,
                width,
                read: tensor.convention.read_under(self.form),
            },
            record: source.clone(),
        });
        Ok(offset)
    }

    /// The engine's recipe for a resolved source: its encoding's, an affine matrix's the row of its setting.
    fn recipe(
        &self,
        tensor: &StreamTensor,
        resolved: &Resolved<'_>,
    ) -> io::Result<ResidentFormatRecipe> {
        let encoding = resolved.source.source_encoding;
        let found = match &resolved.affine {
            None => self
                .recipes
                .iter()
                .find(|recipe| recipe.source_encoding == encoding),
            Some(affine) => {
                let layout = usize::try_from(affine.group)
                    .ok()
                    .and_then(|group| AffineResident::new(affine.bits, group).ok())
                    .ok_or_else(|| invalid(format!("{} names no MLX setting", tensor.name)))?;
                self.recipes.iter().find(|recipe| {
                    recipe.source_encoding == MLX_AFFINE_SOURCE
                        && recipe.destination_encoding == MLX_AFFINE_RESIDENT
                        && recipe.scale_prefix_bytes as usize == layout.header_bytes()
                        && recipe.value_bytes as usize == layout.code_bytes()
                })
            }
        };
        found.cloned().ok_or_else(|| {
            invalid(format!(
                "{} is stored in encoding {encoding}{}, which this engine lays out by no recipe",
                tensor.name,
                resolved
                    .affine
                    .map(|affine| format!(" ({} bits, group {})", affine.bits, affine.group))
                    .unwrap_or_default()
            ))
        })
    }

    /// A matrix's rows `rows` (all of them where `None`), laid out by the engine's recipe for its encoding, as a plane.
    fn plane(&mut self, tensor: &StreamTensor, rows: Option<(u64, u64)>) -> io::Result<Plane> {
        self.stacked(&[(tensor, rows)])
    }

    /// **Records laid one after another as one plane** (a split pair the engine reads as one product: `[down | inject]`):
    /// every part in one recipe, of one contraction, each but the last whole groups of the recipe's row padding, so the
    /// next part's rows begin where the plane's resident layout begins a group.
    fn stacked(&mut self, parts: &[(&StreamTensor, Option<(u64, u64)>)]) -> io::Result<Plane> {
        let offset = self.arena.next_multiple_of(STREAM_WEIGHT_ALIGNMENT);
        let narrow = |name: &str, value: u64| {
            u32::try_from(value).map_err(|_| invalid(format!("{name}: a width past 32 bits")))
        };
        let mut cursor = offset;
        let mut shared: Option<(ResidentFormatRecipe, u64)> = None;
        let mut whole: Option<ResidentMetadataSource> = None;
        let (mut stored_total, mut real_total) = (0_u64, 0_u64);
        let mut experts = None;
        let mut plane_layout: Option<AffineResident> = None;
        for (at, (tensor, rows)) in parts.iter().enumerate() {
            let resolved = self.resolve(tensor)?;
            let mut recipe = self.recipe(tensor, &resolved)?;
            // an affine plane's layout: its setting, its pairs in the width the engine keeps them
            let layout = match &resolved.affine {
                Some(affine) => {
                    // a half header keeps its step on whole 8-byte words only at groups of at most 64 (at 128 its four
                    // bytes would be the `f32` header's eight once aligned, so it saves nothing there and is widened)
                    let header = match self.headers {
                        StreamAffineHeaders::AsStored if affine.group <= 64 => {
                            scale_encoding(affine.parameter)
                        }
                        _ => AffineScaleEncoding::F32,
                    };
                    let layout = usize::try_from(affine.group)
                        .ok()
                        .and_then(|group| AffineResident::new(affine.bits, group).ok())
                        .ok_or_else(|| invalid(format!("{} names no MLX setting", tensor.name)))?
                        .with_header(header);
                    recipe.block_bytes = u32::try_from(layout.step_bytes())
                        .map_err(|_| invalid("a step past 32 bits".to_owned()))?;
                    recipe.scale_prefix_bytes = u32::try_from(layout.header_bytes())
                        .map_err(|_| invalid("a header past 32 bits".to_owned()))?;
                    Some(layout)
                }
                None => None,
            };
            match (&plane_layout, at) {
                (_, 0) => plane_layout = layout,
                (held, _) if *held != layout => {
                    return Err(invalid(format!(
                        "{} is not in the affine layout of the record before it; the plan reads them as one plane",
                        tensor.name
                    )));
                }
                _ => {}
            }
            match &shared {
                Some((first, k)) if *first != recipe || *k != tensor.k => {
                    return Err(invalid(format!(
                        "{} is not in the layout and width of the record before it; the plan reads them as one plane",
                        tensor.name
                    )));
                }
                Some(_) => {}
                None => shared = Some((recipe.clone(), tensor.k)),
            }
            let all_rows = tensor.n * tensor.outer;
            let (first, last) = rows.unwrap_or((0, all_rows));
            let (k, real) = (tensor.k, last - first);
            let elements = u64::from(recipe.block_elements);
            if k == 0 || !k.is_multiple_of(elements) || real == 0 {
                return Err(invalid(format!(
                    "{}'s rows of {k} are not whole {elements}-element blocks",
                    tensor.name
                )));
            }
            let source = resolved.source;
            let bytes = rows_of(
                &tensor.name,
                source.source_byte_length,
                all_rows,
                (first, last),
            )?;
            let multiple = u64::from(recipe.row_padding_multiple.max(1));
            // a stack of experts pads each expert's rows (each expert one plane); a matrix its rows
            let (planes, rows_each) = if parts.len() == 1 && tensor.outer > 1 && rows.is_none() {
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
            if at + 1 < parts.len() && stored_each != rows_each {
                return Err(invalid(format!(
                    "{}'s {rows_each} rows are not whole groups of {multiple}; the record after it cannot begin a \
                     group of the plane",
                    tensor.name
                )));
            }
            if planes > 1 {
                experts = Some(rows_each);
            }
            let stored = stored_each * planes;
            let length = stored * (k / elements) * u64::from(recipe.block_bytes);
            let mut record = source.clone();
            record.source_byte_offset = source.source_byte_offset + bytes.0;
            record.source_byte_length = bytes.1;
            // an affine matrix's record keeps its code words a row (what the affine setting is read from)
            let columns = if resolved.affine.is_some() {
                bytes.1 / real / 4
            } else {
                k
            };
            record.source_dimensions = vec![columns, real];
            record.destination_offset = cursor;
            record.destination_length = length;
            record.destination_rows = narrow(&tensor.name, stored)?;
            record.destination_columns = narrow(&tensor.name, k)?;
            // the groups a one-row product answers: the real rows' (the padding a tile pass covers is no weight a step
            // streams; a 260-row stream read stored as 384 reads nine groups, not twelve)
            record.destination_groups = narrow(&tensor.name, real.div_ceil(32))?;
            record.destination_encoding = recipe.destination_encoding;
            record.destination_group_shift = recipe.group_shift;
            record.destination_row_padding = narrow(&tensor.name, stored - real)?;
            record.destination_block_bytes = recipe.block_bytes;
            let parameters = match &resolved.affine {
                Some(affine) => Some(StreamParameters {
                    resident: layout,
                    ..self.parameters(tensor, affine, all_rows, (first, last))?
                }),
                None => None,
            };
            if whole.is_none() {
                whole = Some(record.clone());
            }
            self.destinations.push(StreamDestination {
                source: resolved.index,
                bytes,
                parameters,
                target: StreamTarget::Arena,
                record,
            });
            cursor += length;
            stored_total += stored;
            real_total += real;
        }
        let mut whole = whole.ok_or_else(|| invalid("a plane of no record".to_owned()))?;
        let name = whole.name.clone();
        self.arena = cursor;
        whole.destination_offset = offset;
        whole.destination_length = cursor - offset;
        whole.destination_rows = narrow(&name, stored_total)?;
        whole.destination_groups = narrow(&name, real_total.div_ceil(32))?;
        whole.destination_row_padding = narrow(&name, stored_total - real_total)?;
        let mut plane = match plane_layout {
            Some(layout) => plane_of_kind(&whole, Kind::Affine(layout), self.kernel_stride)?,
            None => plane_of(&whole, self.kernel_stride)?,
        };
        if let Some(rows_each) = experts {
            // one expert's plane; `bytes` the whole stack (the routed block reads expert `e` at `e` planes past it)
            plane.rows =
                usize::try_from(rows_each).map_err(|_| invalid("rows past a usize".to_owned()))?;
            plane.groups = plane.rows.div_ceil(32);
        }
        Ok(plane)
    }

    /// **A pair the engine reads as one product**: the merged record, or the two laid one after the other.
    fn joined(&mut self, pair: &StreamPair) -> io::Result<Plane> {
        match pair {
            StreamPair::Merged(merged) => self.plane(merged, None),
            StreamPair::Split { first, second } => self.stacked(&[(first, None), (second, None)]),
        }
    }

    /// **A pair the engine reads as two products**: the merged record's two row ranges (the first's `rows` rows, then
    /// the rest), or the two records.
    fn apart(&mut self, pair: &StreamPair, rows: u64) -> io::Result<(Plane, Plane)> {
        match pair {
            StreamPair::Merged(merged) => {
                let all = merged.n * merged.outer;
                Ok((
                    self.plane(merged, Some((0, rows)))?,
                    self.plane(merged, Some((rows, all)))?,
                ))
            }
            StreamPair::Split { first, second } => {
                Ok((self.plane(first, None)?, self.plane(second, None)?))
            }
        }
    }

    fn read(&mut self, tensors: &StreamResidualTensors) -> io::Result<StreamRead> {
        Ok(StreamRead {
            norm: self.vector(&tensors.norm)?,
            down_inject: self.joined(&tensors.down_inject)?,
            up: self.plane(&tensors.up, None)?,
        })
    }
}

/// **The values a routed-stream plan's vector arena holds**, from the tensor list alone: each layer's two read norms,
/// its mixer's vectors (a GDN layer's convolution, `A`, time-step bias and norm; a QSA layer's query and key norms and
/// its indexer's two), its router and shared gate, then the n-gram layer's convolution and three norms and the final
/// mixer's norm — the vectors [`stream_plan`] places, in its order. A cut is sized by it before any file is read, and
/// [`stream_plan`] refuses a plan whose arena it does not describe. A router kept as stored ([`StreamRouter::AsStored`])
/// takes half its values' words of it, so this is the arena's size under [`StreamRouter::Widened`] and its bound
/// otherwise.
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

/// Whether `name` is a source of a block past the decoder's `layers` (the prediction block).
fn in_prediction_block(name: &str, layers: usize) -> bool {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(digits, _)| digits.parse::<usize>().ok())
        .is_some_and(|block| block >= layers)
}

/// **The mixed plan of a routed-stream member kept as stored**: the shared tensor list, in the form the stream block
/// records (llama.cpp's where the metadata carries no block), placed by the engine's `recipes` (one a source encoding,
/// or an MLX affine setting, the engine keeps a matrix in) at its `kernel_stride`, an MLX affine plane's pairs in
/// `headers`' width and a router in `router`'s.
///
/// # Errors
///
/// `InvalidData` for metadata that is not schedule class 5's stored member, a tensor the list refuses (missing, in an
/// encoding outside its own, of other dimensions), a matrix whose encoding has no recipe here, or a split pair the engine
/// reads as one plane whose records do not stack.
#[allow(clippy::too_many_lines)]
pub fn stream_plan(
    metadata: &ResidentMetadata,
    recipes: &[ResidentFormatRecipe],
    kernel_stride: fn(Kind) -> usize,
    reads: &[StreamForm],
    headers: StreamAffineHeaders,
    router: StreamRouter,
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
    let form = metadata
        .routed_stream
        .as_ref()
        .and_then(StreamMetadata::form)
        .unwrap_or(StreamForm::LlamaCpp);
    if !reads.contains(&form) {
        return Err(invalid(format!(
            "the image stores {form:?}'s form, which this engine's kernels do not read (they read {reads:?}): the \
             checkpoint's value heads are grouped by key head where llama.cpp's are tiled"
        )));
    }
    let tensors = StreamTensors::of_sources(&shape, form, &metadata.sources)
        .and_then(|tensors| tensors.admit(&metadata.sources).map(|()| tensors))
        .map_err(|refusal| invalid(refusal.to_string()))?;
    let f = tensors.figures;
    let mut placer = Placer {
        metadata,
        form,
        recipes,
        kernel_stride,
        headers,
        router,
        arena: 0,
        vectors: 0,
        kept: 0,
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
                let (qkv, gate) = placer.apart(&g.qkv_gate, f.channels())?;
                let (beta, alpha) = placer.apart(&g.beta_alpha, f.value_heads)?;
                layer.qkv = Some(qkv);
                layer.gate = Some(gate);
                layer.beta = Some(beta);
                layer.alpha = Some(alpha);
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
                let (query, key) = placer.apart(&q.index_qk, f.index_heads * f.index_width)?;
                index = Some(StreamIndex {
                    query,
                    key,
                    query_norm: placer.vector(&q.index_q_norm)?,
                    key_norm: placer.vector(&q.index_k_norm)?,
                });
            }
        }
        let ffn = placer.read(&named.ffn)?;
        let r = &named.routed;
        let (router, router_bf16) = placer.router(&r.router)?;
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
            router_bf16,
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
    // every source of the file is read (the table's tensor is no source), but the prediction block's, set aside
    let mut read = vec![false; metadata.sources.len()];
    for destination in &placer.destinations {
        for (source, _) in destination.parts() {
            if let Some(slot) = read.get_mut(source as usize) {
                *slot = true;
            }
        }
    }
    let mut aside = Vec::new();
    for (at, (source, read)) in metadata.sources.iter().zip(&read).enumerate() {
        if *read {
            continue;
        }
        if !in_prediction_block(&source.name, f.layers) {
            return Err(invalid(format!(
                "{} is a source no part of the plan reads",
                source.name
            )));
        }
        aside.push(
            u32::try_from(at).map_err(|_| invalid("a source index past 32 bits".to_owned()))?,
        );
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
    if placer.vectors + placer.kept != stream_vector_values(&tensors) {
        return Err(invalid(format!(
            "the plan's vector arena holds {} values ({} more kept two a word) and the tensor list's {}",
            placer.vectors,
            placer.kept,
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
            form,
            layers: stream_layers,
            ngram,
            final_mix,
            destinations: placer.destinations,
            aside,
        })),
    })
}

/// What one landed destination answers: its bytes re-laid for the weights arena, or its values for the vector arena.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamLanded {
    Arena {
        offset: u64,
        bytes: Vec<u8>,
    },
    Vector {
        offset: u64,
        values: Vec<f32>,
    },
    /// [`StreamTarget::Kept`]'s bytes, whole words, written at word `offset` of the vector arena as they are.
    Kept {
        offset: u64,
        bytes: Vec<u8>,
    },
}

/// One part a write may cover: its first byte and length in the host's arena, its destination (`None` for a source set
/// aside) and the part's place in that destination's [`StreamDestination::parts`].
#[derive(Clone, Copy, Debug)]
struct Part {
    start: u64,
    length: u64,
    destination: Option<usize>,
    part: usize,
}

/// **The file's bytes re-laid as they land**: each write the host makes at the metadata's arena offsets is copied
/// into the destination parts it covers, and a destination whose parts are all in answers its re-laid form at once (its
/// buffers then dropped, so a load holds at most the destinations still being written). A write to a source set aside
/// is taken and dropped.
#[derive(Debug)]
pub struct StreamLanding {
    destinations: Vec<StreamDestination>,
    /// Every part, by its first byte in the host's arena, ascending.
    parts: Vec<Part>,
    buffers: Vec<Vec<Option<Vec<u8>>>>,
    filled: Vec<u64>,
    landed: usize,
}

impl StreamLanding {
    /// The landing of `parts`' destinations, written at `metadata`'s arena offsets.
    ///
    /// # Errors
    ///
    /// `InvalidData` when a destination names a source the metadata lacks, or two parts read one byte.
    pub fn new(parts: &StreamParts, metadata: &ResidentMetadata) -> io::Result<Self> {
        let start_of = |source: u32, first: u64| {
            metadata
                .sources
                .get(source as usize)
                .map(|record| record.destination_offset + first)
                .ok_or_else(|| invalid("a destination names no source".to_owned()))
        };
        let mut all = Vec::new();
        let mut buffers = Vec::with_capacity(parts.destinations.len());
        for (at, destination) in parts.destinations.iter().enumerate() {
            let named = destination.parts();
            for (part, (source, (first, length))) in named.iter().enumerate() {
                all.push(Part {
                    start: start_of(*source, *first)?,
                    length: *length,
                    destination: Some(at),
                    part,
                });
            }
            buffers.push(vec![None; named.len()]);
        }
        for source in &parts.aside {
            let length = metadata
                .sources
                .get(*source as usize)
                .map(|record| record.destination_length)
                .ok_or_else(|| invalid("a source set aside is not the metadata's".to_owned()))?;
            all.push(Part {
                start: start_of(*source, 0)?,
                length,
                destination: None,
                part: 0,
            });
        }
        all.sort_unstable_by_key(|part| part.start);
        if all
            .windows(2)
            .any(|pair| matches!(pair, [left, right] if left.start + left.length > right.start))
        {
            return Err(invalid("two destinations read one byte".to_owned()));
        }
        let count = parts.destinations.len();
        Ok(Self {
            destinations: parts.destinations.clone(),
            parts: all,
            buffers,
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
            .parts
            .partition_point(|part| part.start <= offset)
            .saturating_sub(1);
        for at in first..self.parts.len() {
            let Some(part) = self.parts.get(at).copied() else {
                break;
            };
            if part.start >= end {
                break;
            }
            let (from, to) = (offset.max(part.start), end.min(part.start + part.length));
            if from >= to {
                continue;
            }
            covered += to - from;
            let Some(destination) = part.destination else {
                continue;
            };
            let slot = self
                .buffers
                .get_mut(destination)
                .and_then(|parts| parts.get_mut(part.part))
                .ok_or_else(|| invalid("a destination has no buffer".to_owned()))?;
            let buffer = slot.get_or_insert_with(|| vec![0; part.length as usize]);
            let (into, out) = ((from - part.start) as usize, (from - offset) as usize);
            let span = (to - from) as usize;
            buffer
                .get_mut(into..into + span)
                .zip(bytes.get(out..out + span))
                .map(|(into, from)| into.copy_from_slice(from))
                .ok_or_else(|| invalid("a write lies past its destination".to_owned()))?;
            let record = self
                .destinations
                .get(destination)
                .ok_or_else(|| invalid("a part names no destination".to_owned()))?;
            let total: u64 = record.parts().iter().map(|(_, (_, length))| length).sum();
            let filled = self
                .filled
                .get_mut(destination)
                .ok_or_else(|| invalid("a destination has no count".to_owned()))?;
            *filled += to - from;
            if *filled > total {
                return Err(invalid("a destination was written twice".to_owned()));
            }
            if *filled == total {
                let parts: Vec<Vec<u8>> = self
                    .buffers
                    .get_mut(destination)
                    .map(|parts| {
                        parts
                            .iter_mut()
                            .map(|part| part.take().unwrap_or_default())
                            .collect()
                    })
                    .unwrap_or_default();
                answered.push(relay(record, &parts)?);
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

/// The affine scale encoding of a parameter source's code.
fn scale_encoding(code: u32) -> AffineScaleEncoding {
    match code {
        STREAM_GGUF_F32 => AffineScaleEncoding::F32,
        STREAM_GGUF_BF16 => AffineScaleEncoding::Bf16,
        _ => AffineScaleEncoding::F16,
    }
}

/// One whole destination's parts (its codes or its one record, then an affine matrix's scales and biases), re-laid.
fn relay(destination: &StreamDestination, parts: &[Vec<u8>]) -> io::Result<StreamLanded> {
    let record = &destination.record;
    let part = |at: usize| {
        parts
            .get(at)
            .map(Vec::as_slice)
            .ok_or_else(|| invalid(format!("{} landed without its parts", record.name)))
    };
    match destination.target {
        StreamTarget::Kept { offset } => {
            let mut bytes = part(0)?.to_vec();
            bytes.resize(bytes.len().next_multiple_of(4), 0);
            Ok(StreamLanded::Kept { offset, bytes })
        }
        StreamTarget::Arena => {
            let length = usize::try_from(record.destination_length)
                .map_err(|_| invalid("a destination past a usize".to_owned()))?;
            let mut out = vec![0_u8; length];
            let written = match &destination.parameters {
                Some(parameters) => {
                    let narrow = |value: u32| {
                        usize::try_from(value)
                            .map_err(|_| invalid("a width past a usize".to_owned()))
                    };
                    tenta_execution_artifact::write_affine_resident(
                        &AffineSource {
                            layout: parameters.resident.ok_or_else(|| {
                                invalid(format!("{} names no affine layout", record.name))
                            })?,
                            rows: narrow(record.destination_rows)?
                                - narrow(record.destination_row_padding)?,
                            columns: narrow(record.destination_columns)?,
                            words: part(0)?,
                            scales: part(1)?,
                            biases: part(2)?,
                            encoding: scale_encoding(parameters.encoding),
                        },
                        &mut out,
                    )
                }
                None => tenta_execution_artifact::write_resident_tensor(record, part(0)?, &mut out),
            }
            .map_err(|refusal| invalid(refusal.to_string()))?;
            if written != length {
                return Err(invalid(format!(
                    "{} re-laid {written} of {length} bytes",
                    record.name
                )));
            }
            Ok(StreamLanded::Arena {
                offset: record.destination_offset,
                bytes: out,
            })
        }
        StreamTarget::Vector {
            offset,
            encoding,
            width,
            read,
        } => {
            let width =
                usize::try_from(width).map_err(|_| invalid("a vector past a usize".to_owned()))?;
            let row_parts = encoding
                .row_parts(width)
                .map_err(|error| invalid(format!("{}: {error}", record.name)))?;
            let stored: Vec<&[u8]> = (0..row_parts.len()).map(part).collect::<io::Result<_>>()?;
            let rows = stored
                .first()
                .zip(row_parts.first())
                .map_or(0, |(bytes, row)| bytes.len() / (*row).max(1));
            let mut values = vec![0.0_f32; rows * width];
            let mut row = Vec::with_capacity(row_parts.iter().sum());
            for (at, out) in values.chunks_mut(width.max(1)).enumerate() {
                row.clear();
                for (bytes, size) in stored.iter().zip(&row_parts) {
                    row.extend_from_slice(bytes.get(at * size..(at + 1) * size).ok_or_else(
                        || invalid(format!("{}'s parts are not {rows} rows", record.name)),
                    )?);
                }
                encoding
                    .decode(&row, out)
                    .map_err(|error| invalid(format!("{}: {error}", record.name)))?;
            }
            for value in &mut values {
                *value = read.apply(*value);
            }
            Ok(StreamLanded::Vector { offset, values })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(name: &str, encoding: u32) -> ResidentMetadataSource {
        ResidentMetadataSource {
            name: name.to_owned(),
            source_artifact_hash: tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::of_source("tentaforge-model-source").expect("a schema"),
                [1; 32],
            ),
            source_byte_offset: 0,
            source_byte_length: 0,
            source_dimensions: Vec::new(),
            source_encoding: encoding,
            source_content_hash: tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::of_source("tentaforge-model-source").expect("a schema"),
                [2; 32],
            ),
            destination_span: 0,
            destination_offset: 0,
            destination_length: 0,
            destination_rows: 0,
            destination_columns: 0,
            destination_groups: 0,
            destination_encoding: encoding,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: 0,
            destination_alignment: 4_096,
        }
    }

    fn vector(
        encoding: RowEncoding,
        width: u64,
        read: StreamVectorRead,
        parameters: Option<StreamParameters>,
    ) -> StreamDestination {
        StreamDestination {
            source: 0,
            bytes: (0, 0),
            parameters,
            target: StreamTarget::Vector {
                offset: 7,
                encoding,
                width,
                read,
            },
            record: record("v", STREAM_GGUF_F32),
        }
    }

    fn landed(destination: &StreamDestination, parts: &[Vec<u8>]) -> Vec<f32> {
        match relay(destination, parts).expect("relaid") {
            StreamLanded::Vector { offset, values } => {
                assert_eq!(offset, 7);
                values
            }
            other => panic!("a vector, not {other:?}"),
        }
    }

    /// **A router kept as stored lands its own bytes in whole words** (`StreamTarget::Kept`): three `BF16` values as
    /// stored, the last word's high half zero.
    #[test]
    fn a_kept_router_lands_its_own_bytes_in_whole_words() {
        let destination = StreamDestination {
            source: 0,
            bytes: (0, 6),
            parameters: None,
            target: StreamTarget::Kept { offset: 9 },
            record: record("blk.0.ffn_gate_inp.weight", STREAM_GGUF_BF16),
        };
        let stored = vec![0x80_u8, 0x3f, 0x00, 0xc0, 0x49, 0x40];
        match relay(&destination, std::slice::from_ref(&stored)).expect("relaid") {
            StreamLanded::Kept { offset, bytes } => {
                assert_eq!(offset, 9);
                assert_eq!(&bytes[..6], &stored[..]);
                assert_eq!(&bytes[6..], &[0, 0]);
            }
            other => panic!("kept bytes, not {other:?}"),
        }
    }

    /// **A vector lands as a kernel reads it** (ADR-0068 amendment of 2026-12-09, decision 4): a release's zero-centred
    /// `BF16` gain `w` as `1 + w`, its `F32` `A_log` as `−exp(A_log)`, a llama.cpp file's values as stored, and a
    /// release's one-row MLX affine gate (8 bits a group of 64, `BF16` parameters) decoded `scale · code + bias` a group.
    ///
    /// **Mutation caught.** The convention applied under llama.cpp's form or skipped under the checkpoint's; the scales
    /// and biases parts swapped; a group's parameters read from the other group.
    #[test]
    fn vectors_land_as_a_kernel_reads_them() {
        use tenta_execution_artifact::{StreamConvention, StreamForm};
        let bf16 = |values: &[f32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        };
        let f32s = |values: &[f32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        let centred = StreamConvention::ZeroCentred.read_under(StreamForm::Checkpoint);
        assert_eq!(centred, StreamVectorRead::PlusOne);
        assert_eq!(
            StreamConvention::ZeroCentred.read_under(StreamForm::LlamaCpp),
            StreamVectorRead::AsStored
        );
        assert_eq!(
            landed(
                &vector(RowEncoding::Bf16, 3, centred, None),
                &[bf16(&[0.5, -0.25, 0.0])]
            ),
            [1.5, 0.75, 1.0]
        );
        let decay = StreamConvention::LogDecay.read_under(StreamForm::Checkpoint);
        let values = landed(
            &vector(RowEncoding::F32, 2, decay, None),
            &[f32s(&[0.0, std::f32::consts::LN_2])],
        );
        assert_eq!(values[0], -1.0);
        assert!((values[1] + 2.0).abs() < 1e-6, "{values:?}");
        assert_eq!(
            landed(
                &vector(RowEncoding::F32, 2, StreamVectorRead::AsStored, None),
                &[f32s(&[-3.0, 0.5])]
            ),
            [-3.0, 0.5]
        );
        let encoding = RowEncoding::mlx_affine(8, 64, AffineParameter::Bf16).expect("a setting");
        let codes: Vec<u8> = (0..128_u32).map(|at| (at % 251) as u8).collect();
        let parameters = StreamParameters {
            scales: (1, (0, 4)),
            biases: (2, (0, 4)),
            encoding: STREAM_GGUF_BF16,
            resident: None,
        };
        let values = landed(
            &vector(encoding, 128, StreamVectorRead::AsStored, Some(parameters)),
            &[codes, bf16(&[0.5, 0.25]), bf16(&[-1.0, 2.0])],
        );
        assert_eq!(values[3], 0.5 * 3.0 - 1.0);
        assert_eq!(values[64 + 5], 0.25 * 69.0 + 2.0);
    }

    /// **A source of the prediction block is told by its block number** past the decoder's layers.
    #[test]
    fn the_prediction_block_is_told_by_its_number() {
        assert!(in_prediction_block("blk.40.nextn.eh_proj.weight", 40));
        assert!(!in_prediction_block("blk.39.attn_q.weight", 40));
        assert!(!in_prediction_block("output.weight", 40));
    }
}
