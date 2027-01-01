// =============================================================================
// File: load.rs
// Description: Brings Nano's tensors to the cards of a tensor group and lays every matrix anew for the chain.
// Example: let mut load = GroupLoad::open(&context, &address, metadata, &cards)?; let shares = load.finish(manifest)?;
// =============================================================================

use super::places::*;
use super::wide::RowsLoad;
#[cfg(test)]
use super::wide::{WideExperts, WideLayer, WideMixer};
use crate::driver::{Arg, Card, DeviceBuffer, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_chain::{
    CONSTANTS, HEAD, READ, RowForm, TILE, TileKind, nano_chain_arrange, nano_chain_arrange_bf16,
    nano_chain_arrange_grid,
};
use crate::emitter::kernels::nemochonk::int8::{int8_threads, int8_threads_grid};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::{EngineError, target_of};
use crate::nano_arena::threaded;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use tenta_core_types::ContentHash;
use tenta_execution_artifact::{
    COMPONENT_CONSTANTS, COMPONENT_METADATA, COMPONENT_WEIGHTS, ExecutionManifest, MAX_CHUNK_BYTES,
    NanoMtpHead, NanoRowGeometry, ResidentMetadataContext, chunk_hash, nemochonk_branches,
};
use tenta_tensor_parallel::nemochonk::group::{
    NanoSplit, PartColumns, group_parts, nano_head_inputs, nano_shared_whole, nano_split,
    part_columns,
};
#[cfg(test)]
use tenta_tensor_parallel::nemochonk::pass::NanoPassShares;
use tenta_tensor_parallel::nemochonk::{NanoRankLayout, NanoUpload};
use tenta_tensor_parallel::{TensorParallelError, TensorParallelResult};

fn error(e: impl std::fmt::Display) -> EngineError {
    EngineError(e.to_string())
}

/// The bytes that a card lays anew at a time.
const STAGED: usize = 256 << 20;
const Q8: u32 = 8;
const BF16: u32 = 30;
const FP4: u32 = 39;

/// The tiles that a matrix of a type of the file is laid in.
const fn kind_of(ggml_type: u32) -> Option<TileKind> {
    match ggml_type {
        Q8 => Some(TileKind::Q8),
        BF16 => Some(TileKind::Bf16),
        FP4 => Some(TileKind::Fp4),
        _ => None,
    }
}

/// Where the tensors go: a buffer a card, and in host memory the token embeddings and what only the load reads.
struct Arenas {
    cards: Vec<DeviceBuffer>,
    beside: [Vec<u8>; 2],
}

impl Arenas {
    fn of(layout: &NanoRankLayout, cards: &[Arc<Card>]) -> Result<Self, EngineError> {
        let size = |n: u64| usize::try_from(n).map_err(error);
        let buffers = cards.iter().zip(layout.arena_bytes());
        let buffers = buffers.map(|(card, &bytes)| Ok(card.alloc(size(bytes)?)?));
        Ok(Self {
            cards: buffers.collect::<Result<_, EngineError>>()?,
            beside: [
                vec![0; size(layout.aside_bytes())?],
                vec![0; size(layout.loading_bytes())?],
            ],
        })
    }
}

type Writer = fn(&mut Arenas, usize, u64, &[u8]) -> Result<(), String>;

fn write(arenas: &mut Arenas, rank: usize, at: u64, bytes: &[u8]) -> Result<(), String> {
    let at = usize::try_from(at).map_err(|e| e.to_string())?;
    match arenas.cards.get(rank) {
        Some(card) => card
            .view(at, bytes.len())
            .and_then(|view| view.write(bytes))
            .map_err(|e| e.to_string()),
        None => {
            let arena = arenas.beside.get_mut(rank - arenas.cards.len());
            let to = arena.and_then(|arena| arena.get_mut(at..at + bytes.len()));
            to.map(|to| to.copy_from_slice(bytes))
                .ok_or_else(|| "a Nano tensor outside its host arena".into())
        }
    }
}

/// An authenticated load of a tensor group.
pub struct GroupLoad {
    upload: NanoUpload<'static, Arenas, Writer>,
    /// What every card holds whole for its own rows of a prompt, where the group has a pass of such rows.
    rows: Option<RowsLoad>,
}

/// What a card holds of a loaded group.
pub(super) struct Held {
    pub share: Share,
    pub weights: DeviceBuffer,
    /// Their addresses stand in the share, as those of the weights do: the constants, and where the share is of the model the
    /// matrices that the card has whole.
    pub _beside: Vec<DeviceBuffer>,
}

/// The token embeddings, the file's rows of `Q8_0` or `BF16`.
pub(super) struct Embeddings {
    bytes: Vec<u8>,
    stride: usize,
    kind: TileKind,
}

impl Embeddings {
    /// Rows of `Q8_0` that a test reads.
    #[cfg(test)]
    pub fn of_rows(bytes: Vec<u8>, stride: usize) -> Self {
        Self {
            bytes,
            stride,
            kind: TileKind::Q8,
        }
    }

    fn of(tensors: &Tensors<'_>, bytes: Vec<u8>) -> Result<Self, EngineError> {
        let (_, table) = tensors
            .get("token_embd.weight")
            .ok_or("missing Nano embeddings")?;
        let kind = kind_of(table.ggml_type).filter(|kind| *kind != TileKind::Fp4);
        let kind = kind.ok_or("Nano embeddings of another encoding than Q8_0 and BF16")?;
        let stride = usize::try_from(table.stride).map_err(error)?;
        if table.columns != WIDTH as u64 || stride != WIDTH / TILE * kind.bytes() / 16 {
            return Err("Nano embeddings of another width".into());
        }
        Ok(Self {
            bytes,
            stride,
            kind,
        })
    }

    /// The row of a token as numbers.
    pub fn row(&self, token: u32, to: &mut [f32]) -> Result<(), EngineError> {
        let at = token as usize * self.stride;
        let row = self.bytes.get(at..at + self.stride);
        let row = row.ok_or("a token past the Nano vocabulary")?;
        if self.kind == TileKind::Bf16 {
            for (value, &word) in to.iter_mut().zip(row.as_chunks().0) {
                *value = f32::from_bits(u32::from(u16::from_le_bytes(word)) << 16);
            }
            return Ok(());
        }
        let blocks = row.as_chunks::<34>().0;
        for (block, to) in blocks.iter().zip(to.as_chunks_mut::<32>().0) {
            let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            for (value, &code) in to.iter_mut().zip(&block[2..]) {
                *value = scale * f32::from(code as i8);
            }
        }
        Ok(())
    }

    /// The rows of these tokens, one behind the other, as the bytes that a card reads.
    pub fn rows(&self, tokens: &[u32], to: &mut [u8]) -> Result<(), EngineError> {
        let mut numbers = [0_f32; WIDTH];
        for (&token, to) in tokens
            .iter()
            .zip(to.as_chunks_mut::<{ 4 * WIDTH }>().0.iter_mut())
        {
            self.row(token, &mut numbers)?;
            for (to, number) in to.as_chunks_mut::<4>().0.iter_mut().zip(&numbers) {
                *to = number.to_le_bytes();
            }
        }
        Ok(())
    }
}

/// What a card holds for a wide pass without the chain: its layers, its share of the matrices and its constants.
#[cfg(test)]
pub(super) type WideHeld = (Vec<WideLayer>, [DeviceBuffer; 2]);

impl GroupLoad {
    /// The form that the rows of a pass have for this file, or none where a matrix has a kind that no chain multiplies
    /// ([`form_of_kinds`]).
    pub(crate) fn form(manifest: &ExecutionManifest) -> Option<RowForm> {
        let kinds = manifest.tensors.iter().map(|tensor| {
            let shape = tensor.nano_row_geometry().ok()?;
            Some((tensor.name.as_str(), shape.ggml_type))
        });
        form_of_kinds(&kinds.collect::<Option<Vec<_>>>()?)
    }

    /// Whether a group runs the file.
    pub fn takes(manifest: &ExecutionManifest) -> bool {
        Self::form(manifest).is_some()
    }

    pub fn open(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        cards: &[Arc<Card>],
    ) -> Result<Self, EngineError> {
        Self::open_by(context, address, metadata, cards, layouts_of)
    }

    /// A load of what the wide pass reads alone, by shares that need not be equal: the chain has no such shares.
    #[cfg(test)]
    pub(super) fn open_shares(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        cards: &[Arc<Card>],
        shares: &NanoPassShares,
    ) -> Result<Self, EngineError> {
        Self::open_by(context, address, metadata, cards, |manifest, limits| {
            let own = NanoRankLayout::of_units(manifest, limits, shares).map_err(error)?;
            let least = limits.iter().copied().min().unwrap_or(0);
            let rows = NanoRankLayout::of_rows(manifest, least).map_err(error)?;
            Ok((own, Some(rows)))
        })
    }

    fn open_by(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        cards: &[Arc<Card>],
        layouts: impl FnOnce(&ExecutionManifest, &[u64]) -> Result<GroupLayouts, EngineError>,
    ) -> Result<Self, EngineError> {
        let free = cards.iter().map(|card| card.free_memory());
        let limits = free.collect::<Result<Vec<_>, _>>()?;
        let mut rows = None;
        let cut = |manifest: &ExecutionManifest| {
            let own;
            (own, rows) = layouts(manifest, &limits)
                .map_err(|e| TensorParallelError::Residency { reason: e.0 })?;
            Ok(own)
        };
        let mut load =
            NanoUpload::open_with(context, address, metadata, cut, write as Writer, |layout| {
                Arenas::of(layout, cards).map_err(|e| e.to_string())
            })
            .map_err(error)?;
        for (i, piece) in metadata.chunks(MAX_CHUNK_BYTES).enumerate() {
            let hash = chunk_hash(piece).map_err(error)?;
            let at = (i * MAX_CHUNK_BYTES) as u64;
            load.put(COMPONENT_METADATA, at, piece, &hash)
                .map_err(error)?;
        }
        let upload = load.into_payload().map_err(error)?;
        let rows = rows.map(|layout| -> Result<_, EngineError> {
            let [bytes] = layout.arena_bytes() else {
                return Err("a Nano layout of other cards".into());
            };
            let bytes = usize::try_from(*bytes).map_err(error)?;
            let buffers = cards.iter().map(|card| Ok(card.alloc(bytes)?));
            Ok(RowsLoad {
                buffers: buffers.collect::<Result<_, EngineError>>()?,
                layout: Arc::new(layout),
                address: address.clone(),
            })
        });
        Ok(Self {
            upload,
            rows: rows.transpose()?,
        })
    }

    pub fn put(
        &mut self,
        component: u32,
        at: u64,
        bytes: &[u8],
        hash: &ContentHash,
    ) -> Result<(), EngineError> {
        self.upload.put(component, at, bytes, hash).map_err(error)?;
        let span = match component {
            COMPONENT_WEIGHTS => 0,
            COMPONENT_CONSTANTS => 1,
            _ => return Ok(()),
        };
        let Some(RowsLoad {
            buffers, layout, ..
        }) = &self.rows
        else {
            return Ok(());
        };
        let put = |_: usize, local: u64, own: &[u8]| {
            let local = usize::try_from(local).map_err(|e| e.to_string())?;
            buffers.iter().try_for_each(|buffer| {
                let to = buffer.view(local, own.len()).map_err(|e| e.to_string())?;
                to.write(own).map_err(|e| e.to_string())
            })
        };
        layout.write_verified(span, at, bytes, put).map_err(error)
    }

    /// Lay the matrices anew and gather the constants of every card.
    pub(super) fn finish(
        mut self,
        manifest: &ExecutionManifest,
    ) -> Result<(Vec<Held>, Embeddings, Option<RowsLoad>), EngineError> {
        let (layout, Arenas { cards, beside }) = self.upload.finish().map_err(error)?;
        let [embeddings, numbers] = beside;
        let tensors = tensors_of(manifest)?;
        let ranks = cards.len();
        let whole_layout = self.rows.as_ref().map(|rows| Arc::clone(&rows.layout));
        let layouts = Layouts {
            own: &layout,
            rows: whole_layout.as_deref(),
        };
        let (_, room) = Laying::dry(&tensors, layouts, Laying::share)?;
        let held = cards.into_iter().enumerate().map(|(rank, weights)| {
            // Decode reads its share even if the wide pass never opens or is dropped. Keep the allocation
            // with the share and lend the whole matrix to the wide pass.
            let lent = self
                .rows
                .as_mut()
                .and_then(|rows| rows.buffers.get_mut(rank));
            let whole = lent.map(|whole| {
                let view = whole.alias(0, whole.len())?;
                Ok::<_, EngineError>(std::mem::replace(whole, view))
            });
            let whole = whole.transpose()?;
            let source = (layouts, numbers.as_slice());
            let held = (&weights, whole.as_ref());
            let mut laying = Laying::new(&tensors, source, (rank, ranks), held, room)?;
            laying.lay_whole()?;
            let share = laying.share()?;
            let constants = laying.seal()?;
            Ok(Held {
                share,
                _beside: [constants].into_iter().chain(whole).collect(),
                weights,
            })
        });
        let held = held.collect::<Result<Vec<_>, EngineError>>()?;
        Ok((held, Embeddings::of(&tensors, embeddings)?, self.rows))
    }

    /// Lay what the wide pass reads of every card's share by `shares`. The buffers hold it.
    #[cfg(test)]
    pub(super) fn finish_shares(
        self,
        manifest: &ExecutionManifest,
        shares: &NanoPassShares,
    ) -> Result<(Vec<WideHeld>, Embeddings, RowsLoad), EngineError> {
        let whole = self.rows.ok_or("no whole Nano matrices")?;
        let (layout, Arenas { cards, beside }) = self.upload.finish().map_err(error)?;
        let [embeddings, numbers] = beside;
        let tensors = tensors_of(manifest)?;
        let ranks = cards.len();
        let mut held = Vec::with_capacity(ranks);
        for (rank, weights) in cards.into_iter().enumerate() {
            let heads = shares.ranks()[rank].heads.clone();
            // the constants of the heads alone
            let layouts = Layouts {
                own: &layout,
                rows: Some(&whole.layout),
            };
            let (_, room) = Laying::dry(&tensors, layouts, |laying| {
                let recurrent =
                    |&index: &usize| matches!(nemochonk_branches(index), Some((false, _)));
                let mut layers = (0..LAYERS).filter(recurrent);
                layers.try_for_each(|index| laying.heads(index, heads.clone()).map(drop))
            })?;
            let source = (layouts, numbers.as_slice());
            let held_by = (&weights, whole.buffers.get(rank));
            let mut laying = Laying::new(&tensors, source, (rank, ranks), held_by, room)?;
            laying.lay_whole()?;
            let mut layers = Vec::with_capacity(LAYERS);
            for index in 0..LAYERS {
                let (sparse, branch) =
                    nemochonk_branches(index).ok_or("a layer past the Nano model")?;
                let before = layers.iter();
                let own = |layer: &&WideLayer| matches!(layer.mixer, WideMixer::Sparse { .. });
                let number = before.filter(own).count();
                let mixer = if sparse {
                    WideMixer::Sparse { number }
                } else {
                    let mut inputs = [0; 3];
                    for (at, name) in inputs.iter_mut().zip(["q", "k", "v"]) {
                        *at = laying
                            .matrix(&format!("blk.{index}.attn_{name}.weight"))?
                            .at;
                    }
                    WideMixer::Heads {
                        inputs,
                        constants: laying.heads(index, heads.clone())?,
                        record: (index - number) * heads.len() * HEAD,
                    }
                };
                let experts = if branch == 2 {
                    let answers = laying.parts(&format!("blk.{index}.ffn_down_exps.weight"))?;
                    Some(WideExperts {
                        units: laying
                            .matrix(&format!("blk.{index}.ffn_up_exps.weight"))?
                            .at,
                        answers: answers.into_iter().map(|part| part.at).collect(),
                    })
                } else {
                    None
                };
                layers.push(WideLayer { mixer, experts });
            }
            let constants = laying.seal()?;
            held.push((layers, [weights, constants]));
        }
        Ok((held, Embeddings::of(&tensors, embeddings)?, whole))
    }
}

/// Where the shares of a group's cards lie, and what every card has whole beside them.
pub(super) type GroupLayouts = (NanoRankLayout, Option<NanoRankLayout>);

/// The layouts of a group for this file, over cards that have so many bytes each. A prompt of codes has a pass whose rows belong to
/// one card, which reads whole matrices, and the card's share of the group's sums is a part of them. Rows of numbers all run in
/// the chain, so every matrix is divided.
///
/// # Errors
/// A file that no group runs, or cards that have no room for their shares.
pub(super) fn layouts_of(
    manifest: &ExecutionManifest,
    limits: &[u64],
) -> Result<GroupLayouts, EngineError> {
    let form =
        GroupLoad::form(manifest).ok_or("a Nano file of matrices that no group multiplies")?;
    if form == RowForm::Numbers {
        let own = NanoRankLayout::of_divided_group(manifest, limits).map_err(error)?;
        return Ok((own, None));
    }
    let least = limits.iter().copied().min().unwrap_or(0);
    let rows = NanoRankLayout::of_rows(manifest, least).map_err(error)?;
    let own = NanoRankLayout::of_group(manifest, limits).map_err(error)?;
    Ok((own, Some(rows)))
}

/// The share of the first card of a group, laid nowhere: its matrices have the shapes of a loaded one and its addresses begin
/// at zero. It says what the jobs of a pass take, which is the same on every card. With it the bytes of a card's constants.
/// `rows` is the layout of what a card has whole.
pub(super) fn share_of(
    manifest: &ExecutionManifest,
    layout: &NanoRankLayout,
    rows: Option<&NanoRankLayout>,
) -> Result<(Share, usize), EngineError> {
    let layouts = Layouts { own: layout, rows };
    let (share, room) = Laying::dry(&tensors_of(manifest)?, layouts, Laying::share)?;
    Ok((share, room.bytes()))
}

/// The share of the prediction head of the first card, laid nowhere, as [`share_of`] is of the model.
pub(super) fn share_of_head(
    head: &NanoMtpHead,
    layout: &NanoRankLayout,
    output: Matrix,
) -> Result<((Share, Join), usize), EngineError> {
    let named = named_of(head);
    let tensors = image_tensors(&named);
    let layouts = Layouts {
        own: layout,
        rows: None,
    };
    let (held, room) = Laying::dry(&tensors, layouts, |laying| laying.head(output))?;
    Ok((held, room.bytes()))
}

/// A tensor of the head's image: its name among the model's, its place and its shape.
type Named = (String, u64, NanoRowGeometry);

fn named_of(head: &NanoMtpHead) -> Vec<Named> {
    let tensors = head.tensors().into_iter();
    tensors
        .map(|(name, at, shape)| (format!("blk.{LAYERS}.{name}"), at, shape))
        .collect()
}

/// The form of the rows that go into a head's matrices.
pub(super) fn head_form(head: &NanoMtpHead) -> RowForm {
    form_of(&image_tensors(&named_of(head)))
}

fn image_tensors(named: &[Named]) -> Tensors<'_> {
    let tensors = named.iter();
    tensors
        .map(|(name, at, shape)| (name.as_str(), ((0, *at), *shape)))
        .collect()
}

/// Every tensor of the file with its address and shape.
fn tensors_of(manifest: &ExecutionManifest) -> Result<Tensors<'_>, EngineError> {
    let tensors = manifest.tensors.iter().map(|tensor| {
        let shape = tensor.nano_row_geometry().map_err(error)?;
        Ok((tensor.name.as_str(), ((tensor.span, tensor.offset), shape)))
    });
    tensors.collect()
}

/// A card's share of the prediction head: its layer as a share of one, and what stands in front of it.
pub(super) struct HeldHead {
    pub held: Held,
    pub join: Join,
}

/// Bring the prediction head to the cards, whose own shares of the model give its output matrix. `image` is what
/// [`NanoMtpHead::tensors`] has the places of.
pub(super) fn head_of(
    head: &NanoMtpHead,
    image: &[u8],
    cards: &[(&Arc<Card>, Matrix)],
) -> Result<Vec<HeldHead>, EngineError> {
    let layout = NanoRankLayout::of_head_group(head, cards.len()).map_err(error)?;
    let named = named_of(head);
    let tensors = image_tensors(&named);
    let own = cards.iter().map(|(card, _)| Arc::clone(card));
    let mut arenas = Arenas::of(&layout, &own.collect::<Vec<_>>())?;
    for (_, at, shape) in &named {
        let start = usize::try_from(*at).map_err(error)?;
        let end = start + usize::try_from(shape.bytes()).map_err(error)?;
        let bytes = image.get(start..end).ok_or("a short Nano head image")?;
        for (index, piece) in bytes.chunks(MAX_CHUNK_BYTES).enumerate() {
            let at = at + (index * MAX_CHUNK_BYTES) as u64;
            let put = |rank: usize, local: u64, own: &[u8]| write(&mut arenas, rank, local, own);
            layout.write_verified(0, at, piece, put).map_err(error)?;
        }
    }
    let [_, numbers] = &arenas.beside;
    let held = arenas.cards.into_iter().zip(cards).enumerate();
    held.map(|(rank, (weights, (_, output)))| {
        let layouts = Layouts {
            own: &layout,
            rows: None,
        };
        let (_, room) = Laying::dry(&tensors, layouts, |laying| laying.head(*output))?;
        let (source, place) = ((layouts, numbers.as_slice()), (rank, cards.len()));
        let mut laying = Laying::new(&tensors, source, place, (&weights, None), room)?;
        let (share, join) = laying.head(*output)?;
        let constants = laying.seal()?;
        Ok(HeldHead {
            held: Held {
                share,
                weights,
                _beside: vec![constants],
            },
            join,
        })
    })
    .collect()
}

type Tensors<'a> = BTreeMap<&'a str, ((u32, u64), NanoRowGeometry)>;

/// The form of the rows over tensors of these names and types: codes where the projections are `Q8_0`, numbers where they are
/// `BF16`, as the token embeddings and the output matrix are then. The experts are `MXFP4` beside either, and may be `Q8_0`
/// beside the first.
fn form_of_kinds(tensors: &[(&str, u32)]) -> Option<RowForm> {
    let meets = |form: &RowForm| {
        tensors.iter().all(|(name, kind)| {
            let of = |asks: fn(&str) -> TensorParallelResult<bool>| asks(name).unwrap_or(false);
            let projects = of(nano_shared_whole) || of(nano_head_inputs);
            let kinds: &[u32] = match form {
                RowForm::Codes if projects => &[Q8],
                RowForm::Codes => &[0, Q8, BF16, FP4],
                RowForm::Numbers if name.ends_with("_exps.weight") => &[FP4],
                RowForm::Numbers
                    if projects || ["token_embd.weight", "output.weight"].contains(name) =>
                {
                    &[BF16]
                }
                RowForm::Numbers => &[0, BF16],
            };
            kinds.contains(kind)
        })
    };
    [RowForm::Codes, RowForm::Numbers].into_iter().find(meets)
}

/// The form of the rows that go into these matrices: codes where there is `Q8_0` among them.
fn form_of(tensors: &Tensors<'_>) -> RowForm {
    if tensors.values().any(|(_, shape)| shape.ggml_type == Q8) {
        RowForm::Codes
    } else {
        RowForm::Numbers
    }
}

/// Where a card's tensors lie: its share of the group's, and for the model's layers what every card has whole.
#[derive(Clone, Copy)]
struct Layouts<'a> {
    own: &'a NanoRankLayout,
    rows: Option<&'a NanoRankLayout>,
}

/// One card's matrices on their way to tiles.
struct Laying<'a> {
    tensors: &'a Tensors<'a>,
    /// The form of the rows that the matrices are laid for.
    form: RowForm,
    layouts: Layouts<'a>,
    rank: usize,
    ranks: usize,
    /// Where they lie. A price has none: its addresses begin at zero and its numbers are zero.
    ground: Option<Ground<'a>>,
    /// What the constants' buffer will have behind the rates.
    constants: Vec<u8>,
    /// The bytes of the rates that are laid.
    rated: usize,
}

/// What the constants of a card take: the bytes of the rates of all layers, which lie first, and those of all others.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Room {
    rates: usize,
    others: usize,
}

impl Room {
    const fn bytes(self) -> usize {
        self.rates + self.others
    }
}

/// The card's side of a [`Laying`].
struct Ground<'a> {
    weights: &'a DeviceBuffer,
    /// What the card has whole, where the load has it.
    whole: Option<&'a DeviceBuffer>,
    /// What the load reads and no card holds.
    numbers: &'a [u8],
    /// They are as long as what a dry run laid.
    constants: DeviceBuffer,
    room: Room,
    staged: DeviceBuffer,
    /// The programs for the projections and for `MXFP4`.
    programs: [Arc<LoadedKernel>; 2],
}

/// Which of a card's buffers has a matrix.
#[derive(Clone, Copy)]
enum Lies {
    Weights,
    Whole,
    Constants,
}

impl Ground<'_> {
    fn buffer(&self, of: Lies) -> Result<&DeviceBuffer, EngineError> {
        match of {
            Lies::Weights => Ok(self.weights),
            Lies::Whole => (self.whole).ok_or_else(|| "no whole Nano matrices".into()),
            Lies::Constants => Ok(&self.constants),
        }
    }
}

impl<'a> Laying<'a> {
    /// What `lay` answers for the first card where nothing lies anywhere, and the room of the constants that it asked for. That is
    /// the same on every card.
    fn dry<T>(
        tensors: &'a Tensors<'a>,
        layouts: Layouts<'a>,
        lay: impl FnOnce(&mut Self) -> Result<T, EngineError>,
    ) -> Result<(T, Room), EngineError> {
        let mut own = Self {
            tensors,
            form: form_of(tensors),
            layouts,
            rank: 0,
            ranks: layouts.own.arena_bytes().len(),
            ground: None,
            constants: Vec::new(),
            rated: 0,
        };
        let laid = lay(&mut own)?;
        Ok((laid, own.taken()))
    }

    fn taken(&self) -> Room {
        Room {
            rates: self.rated,
            others: self.constants.len(),
        }
    }

    fn new(
        tensors: &'a Tensors<'a>,
        (layouts, numbers): (Layouts<'a>, &'a [u8]),
        (rank, ranks): (usize, usize),
        (weights, whole): (&'a DeviceBuffer, Option<&'a DeviceBuffer>),
        room: Room,
    ) -> Result<Self, EngineError> {
        let card = weights.card();
        let target = target_of(card)?;
        let modules = ModuleMap::new();
        let form = form_of(tensors);
        let load = |kernel: Result<PtxKernel, EmitError>| {
            let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
            modules
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(error)
        };
        Ok(Self {
            tensors,
            form,
            layouts,
            rank,
            ranks,
            ground: Some(Ground {
                weights,
                whole,
                numbers,
                constants: card.alloc(room.bytes())?,
                room,
                staged: card.alloc(STAGED)?,
                programs: [
                    load(match form {
                        RowForm::Codes => int8_threads(target),
                        RowForm::Numbers => nano_chain_arrange_bf16(target),
                    })?,
                    load(nano_chain_arrange(target, form))?,
                ],
            }),
            constants: Vec::new(),
            rated: 0,
        })
    }

    fn tensor(&self, name: &str) -> Result<((u32, u64), NanoRowGeometry), EngineError> {
        let found = self.tensors.get(name).copied();
        found.ok_or_else(|| EngineError(format!("missing Nano tensor {name}")))
    }

    /// Lay `rows` rows of a matrix that begin at `at` of a buffer anew, in place: the tiles of 16 rows take the bytes of
    /// their blocks.
    fn arrange(
        &self,
        of: Lies,
        at: usize,
        rows: usize,
        tiles: usize,
        kind: TileKind,
    ) -> Result<Matrix, EngineError> {
        let buffer = self.ground.as_ref().map(|ground| ground.buffer(of));
        let buffer = buffer.transpose()?;
        let start = buffer.map_or(0, DeviceBuffer::address) + at as u64;
        let matrix = Matrix::new(start, [rows, tiles], kind);
        if !self.form.takes(kind) {
            return Err("a Nano matrix that the rows of its group do not meet".into());
        }
        let unit = matrix.unit;
        let units = rows / 16;
        if !rows.is_multiple_of(16) || unit > STAGED {
            return Err("a Nano matrix that is no whole tiles".into());
        }
        let Some((ground, buffer)) = self.ground.as_ref().zip(buffer) else {
            return Ok(matrix);
        };
        let step = STAGED / unit;
        for first in (0..units).step_by(step) {
            let count = step.min(units - first);
            let own = buffer.alias(at + first * unit, count * unit)?;
            let staged = ground.staged.alias(0, count * unit)?;
            staged.copy_from(&own, count * unit)?;
            let rows = count * 16;
            let mut args = vec![Arg::Ptr(&staged), Arg::Ptr(&own)];
            let grid = if kind == TileKind::Q8 {
                args.push(Arg::U32((tiles * TILE) as u32));
                int8_threads_grid([tiles * TILE, rows].map(|n| n as u32))
            } else {
                args.extend([unit / 16, tiles, rows].map(|n| Arg::U32(n as u32)));
                nano_chain_arrange_grid(rows, tiles)
            };
            ground.programs[usize::from(kind == TileKind::Fp4)]
                .launch(
                    &grid.ok_or("a Nano matrix that is no whole pieces")?,
                    &args,
                    None,
                )
                .map_err(error)?;
        }
        Ok(matrix)
    }

    /// Lay every matrix anew that the card has whole and that a prompt reads in codes. The card's own rows and its share of the
    /// group's sums read them so.
    fn lay_whole(&self) -> Result<(), EngineError> {
        let Some(rows) = self.layouts.rows else {
            return Ok(());
        };
        let size = |n: u64| usize::try_from(n).map_err(error);
        for (name, ((span, start), shape)) in self.tensors {
            if threaded(name, shape) && nano_shared_whole(name).map_err(error)? {
                let at = rows.whole(0, *span, *start).map_err(error)?;
                let tiles = size(shape.columns)? / TILE;
                self.arrange(
                    Lies::Whole,
                    size(at)?,
                    size(shape.rows)?,
                    tiles,
                    TileKind::Q8,
                )?;
            }
        }
        Ok(())
    }

    /// The card's parts of a matrix that it has whole.
    fn shared(&self, rows: &NanoRankLayout, name: &str) -> Result<Vec<Matrix>, EngineError> {
        let ((span, start), shape) = self.tensor(name)?;
        if !threaded(name, &shape) {
            return Err(EngineError(format!("no Nano chain over the whole {name}")));
        }
        let size = |n: u64| usize::try_from(n).map_err(error);
        let at = rows.whole(0, span, start).map_err(error)?;
        let ground = self.ground.as_ref();
        let base = ground
            .map(|ground| ground.buffer(Lies::Whole))
            .transpose()?;
        let [count, columns] = [size(shape.rows)?, size(shape.columns)?];
        let base = base.map_or(0, DeviceBuffer::address);
        let whole = Matrix::new(base + at, [count, columns / TILE], TileKind::Q8);
        Ok(match nano_split(name, &shape).map_err(error)? {
            NanoSplit::Every => vec![whole],
            NanoSplit::Rows { of } if of == shape.rows => {
                let own = count / self.ranks;
                vec![whole.part(self.rank * own..(self.rank + 1) * own, 0..columns)]
            }
            NanoSplit::Columns => {
                let parts = group_parts(self.ranks).map_err(error)?;
                let own = parts
                    .get(self.rank)
                    .ok_or("a rank outside its Nano group")?;
                let cuts = part_columns(columns).map_err(error)?;
                let cuts = cuts.get(own.clone()).ok_or("missing Nano parts")?;
                let part = |cut: &PartColumns| whole.part(0..count, cut.stored.clone());
                cuts.iter().map(part).collect()
            }
            _ => return Err(EngineError(format!("no share of the whole {name}"))),
        })
    }

    /// The card's parts of a matrix, one where only its rows are divided.
    fn parts(&self, name: &str) -> Result<Vec<Matrix>, EngineError> {
        if let Some(rows) = self.layouts.rows
            && nano_shared_whole(name).map_err(error)?
        {
            return self.shared(rows, name);
        }
        let ((span, start), _) = self.tensor(name)?;
        let layout = self.layouts.own;
        let share = layout.share(self.rank, span, start).map_err(error)?;
        let of = share.shape.ggml_type;
        let kind = kind_of(of)
            .ok_or_else(|| EngineError(format!("no Nano chain for {name} of type {of}")))?;
        let size = |n: u64| usize::try_from(n).map_err(error);
        let (at, rows, tiles) = (
            size(share.at)?,
            size(share.shape.rows)?,
            size(share.shape.columns)? / TILE,
        );
        let bytes = size(share.shape.rows * share.shape.stride)?;
        (0..share.blocks)
            .map(|block| self.arrange(Lies::Weights, at + block * bytes, rows, tiles, kind))
            .collect()
    }

    fn matrix(&self, name: &str) -> Result<Matrix, EngineError> {
        match self.parts(name)?.as_slice() {
            [one] => Ok(*one),
            _ => Err(EngineError(format!("{name} has parts"))),
        }
    }

    /// The bytes of a tensor that the load alone reads.
    fn bytes(&self, name: &str) -> Result<(NanoRowGeometry, Vec<u8>), EngineError> {
        let ((span, start), shape) = self.tensor(name)?;
        let at = self.layouts.own.loading(span, start).map_err(error)?;
        let at = usize::try_from(at).map_err(error)?;
        let count = usize::try_from(shape.bytes()).map_err(error)?;
        let Some(ground) = &self.ground else {
            return Ok((shape, vec![0; count]));
        };
        let own = ground.numbers.get(at..at + count);
        Ok((
            shape,
            own.ok_or("a Nano load without its numbers")?.to_vec(),
        ))
    }

    /// The numbers of a tensor that the constants are made of.
    ///
    /// The prediction head has one stream, so its file names no weights of streams: they let the turns of three carry one, with
    /// every update on the first.
    fn numbers(&self, name: &str) -> Result<Vec<f32>, EngineError> {
        if !self.tensors.contains_key(name) && !self.tensors.contains_key("output.weight") {
            if name.ends_with("_mix.weight") {
                return Ok(vec![1., 0., 0., 0., 1., 0., 0., 0., 1.]);
            } else if name.contains("hc_") {
                return Ok(vec![1., 0., 0.]);
            }
        }
        let (shape, bytes) = self.bytes(name)?;
        match shape.ggml_type {
            0 => Ok(bytes
                .as_chunks()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect()),
            BF16 => {
                let words = bytes.as_chunks().0.iter().map(|&b| u16::from_le_bytes(b));
                Ok(words
                    .map(|word| f32::from_bits(u32::from(word) << 16))
                    .collect())
            }
            other => Err(EngineError(format!(
                "{name} has type {other}, no plain numbers"
            ))),
        }
    }

    /// Put bytes among the constants. The answer is their address on the card.
    fn put(&mut self, bytes: impl IntoIterator<Item = u8>) -> u64 {
        let at = self.constants.len().next_multiple_of(256);
        self.constants.resize(at, 0);
        self.constants.extend(bytes);
        let ground = self.ground.as_ref();
        ground.map_or(0, |ground| {
            ground.constants.address() + ground.room.rates as u64
        }) + at as u64
    }

    fn vector(&mut self, name: &str) -> Result<u64, EngineError> {
        let numbers = self.numbers(name)?;
        Ok(self.put(numbers.into_iter().flat_map(f32::to_le_bytes)))
    }

    /// The constants of a turn: the writer's weights and gains, then the weights and gains of the reads.
    fn turn(
        &mut self,
        writer: Option<[String; 2]>,
        reads: &[[String; 2]],
    ) -> Result<u64, EngineError> {
        let mut numbers = vec![0_f32; TURN / 4];
        if let Some([mix, gain]) = writer {
            let (mix, gain) = (self.numbers(&mix)?, self.numbers(&gain)?);
            numbers[..9].copy_from_slice(mix.get(..9).ok_or("a Nano writer of other weights")?);
            numbers[9..12].copy_from_slice(gain.get(..3).ok_or("a Nano writer of other gains")?);
        }
        for (i, [weights, gains]) in reads.iter().enumerate() {
            let (weights, gains) = (self.numbers(weights)?, self.numbers(gains)?);
            if (weights.len(), gains.len()) != (3, WIDTH) {
                return Err("a Nano read of other weights".into());
            }
            let at = 16 + i * READ / 4;
            numbers[at..at + 3].copy_from_slice(&weights);
            numbers[at + 4..at + 4 + WIDTH].copy_from_slice(&gains);
        }
        Ok(self.put(numbers.into_iter().flat_map(f32::to_le_bytes)))
    }

    /// The read of the output matrix behind the model's last layer and behind the prediction head, or those in front of the layer
    /// that follows.
    fn behind(layer: usize) -> Vec<[String; 2]> {
        let norm = match layer + 1 {
            LAYERS => "output_norm.weight".into(),
            next if next < LAYERS => return Self::reads(next),
            _ => format!("blk.{LAYERS}.nextn.shared_head_norm.weight"),
        };
        vec![["hc_head_read.weight".into(), norm]]
    }

    /// The reads in front of a layer. The prediction head is the one behind the model's last.
    fn reads(layer: usize) -> Vec<[String; 2]> {
        let own = |name: &str| format!("blk.{layer}.{name}.weight");
        let mut reads = vec![[own("hc_attn_read"), own("attn_norm")]];
        if layer == LAYERS || matches!(nemochonk_branches(layer), Some((_, 2))) {
            reads.push([own("hc_moe_read"), own("ffn_pre_exp_norm")]);
        }
        reads
    }

    /// Lay every matrix and gather the constants.
    fn share(&mut self) -> Result<Share, EngineError> {
        let first = self.turn(None, &Self::reads(0))?;
        let mut layers = Vec::with_capacity(LAYERS);
        let mut kinds = [0_usize; 2];
        for index in 0..LAYERS {
            let (sparse, branch) =
                nemochonk_branches(index).ok_or("a layer past the Nano model")?;
            let [heads, others] = &mut kinds;
            let kind = if sparse { others } else { heads };
            layers.push(self.layer(index, sparse, branch, *kind)?);
            *kind += 1;
        }
        let output = self.matrix("output.weight")?;
        Ok(Share {
            ranks: self.ranks,
            rank: self.rank,
            layers,
            first,
            output,
        })
    }

    /// The prediction head's layer as a share of its own, whose words are the model's, and what stands in front of it.
    fn head(&mut self, output: Matrix) -> Result<(Share, Join), EngineError> {
        if !self.form.takes(output.kind) {
            return Err("a Nano head whose matrices are of another kind than the model's".into());
        }
        let name = |own: &str| format!("blk.{LAYERS}.{own}.weight");
        let write = [name("hc_attn_mix"), name("hc_attn_write")];
        let first = self.turn(Some(write), &Self::reads(LAYERS))?;
        let join = Join {
            gains: [
                self.vector(&name("nextn.enorm"))?,
                self.vector(&name("nextn.hnorm"))?,
            ],
            matrix: self.matrix(&name("nextn.eh_proj"))?,
        };
        let share = Share {
            ranks: self.ranks,
            rank: self.rank,
            layers: vec![self.layer(LAYERS, true, 2, 0)?],
            first,
            output,
        };
        Ok((share, join))
    }

    /// Bring the constants to the card.
    fn seal(self) -> Result<DeviceBuffer, EngineError> {
        let taken = self.taken();
        let ground = self.ground.ok_or("Nano constants without a card")?;
        // the last byte that is written is the buffer's last
        if taken != ground.room || ground.constants.len() != taken.bytes() {
            return Err("Nano constants of another size than their room".into());
        }
        let to = ground.constants.view(taken.rates, self.constants.len())?;
        to.write(&self.constants)?;
        ground.weights.card().synchronize()?;
        Ok(ground.constants)
    }

    fn layer(
        &mut self,
        index: usize,
        sparse: bool,
        branch: u32,
        number: usize,
    ) -> Result<Layer, EngineError> {
        let name = |name: &str| format!("blk.{index}.{name}");
        let weight = |own: &str| name(&format!("{own}.weight"));
        let mixer = if sparse {
            let query = self.matrix(&weight("attn_q"))?;
            if ![1, self.ranks].contains(&(QUERY_HEADS * CHANNELS / query.rows.max(1))) {
                return Err("Nano queries of other heads".into());
            }
            let inputs = [
                self.matrix(&weight("attn_k"))?,
                self.matrix(&weight("attn_v"))?,
                self.matrix(&weight("indexer.attn_k"))?,
                query,
            ];
            let mut norm = self.numbers(&weight("indexer.k_norm"))?;
            norm.extend(self.numbers(&name("indexer.k_norm.bias"))?);
            // the norm of the queries' input, then the rows of the queries' weights
            let mut asks = self.numbers(&weight("indexer.q_norm"))?;
            asks.extend(self.numbers(&name("indexer.q_norm.bias"))?);
            asks.extend(self.numbers(&weight("indexer.proj"))?);
            if asks.len() != 6 * WIDTH {
                return Err("a Nano selection of other queries".into());
            }
            Mixer::Sparse {
                inputs,
                output: self.parts(&weight("attn_output"))?,
                norm: self.put(norm.into_iter().flat_map(f32::to_le_bytes)),
                queries: self.matrix(&weight("indexer.attn_q_b"))?,
                asks: self.put(asks.into_iter().flat_map(f32::to_le_bytes)),
                number,
            }
        } else {
            Mixer::Heads {
                inputs: [
                    self.matrix(&weight("attn_q"))?,
                    self.matrix(&weight("attn_k"))?,
                    self.matrix(&weight("attn_v"))?,
                    self.matrix(&weight("attn_gate"))?,
                    self.rates(index)?,
                ],
                output: self.parts(&weight("attn_output"))?,
                constants: {
                    let own = HEADS / self.ranks;
                    self.heads(index, self.rank * own..(self.rank + 1) * own)?
                },
                record: number * HEADS / self.ranks * HEAD,
            }
        };
        let after = Self::behind(index);
        let feed = match branch {
            0 => None,
            1 => Some(Feed {
                up: self.matrix(&weight("ffn_up"))?,
                down: self.parts(&weight("ffn_down"))?,
                routed: None,
            }),
            _ => Some(Feed {
                up: self.matrix(&weight("ffn_up_shexp"))?,
                down: self.parts(&weight("ffn_down_shexp"))?,
                routed: Some(self.routed(index)?),
            }),
        };
        let write = |kind: &str| {
            Some([
                weight(&format!("hc_{kind}_mix")),
                weight(&format!("hc_{kind}_write")),
            ])
        };
        let turns = if feed.is_some() {
            let pair = [[weight("hc_ffn_read"), weight("ffn_norm")]];
            [
                self.turn(write("attn"), &pair)?,
                self.turn(write("ffn"), &after)?,
            ]
        } else {
            [self.turn(write("attn"), &after)?; 2]
        };
        Ok(Layer { mixer, feed, turns })
    }

    fn routed(&mut self, index: usize) -> Result<Routed, EngineError> {
        let weight = |own: &str| format!("blk.{index}.{own}.weight");
        // the router's numbers are 16 bits long, in whatever type the file has them
        let router = self.numbers(&weight("ffn_gate_inp"))?;
        if router.len() != EXPERTS * WIDTH || router.iter().any(|x| x.to_bits() & 0xffff != 0) {
            return Err("a Nano router that is not BF16".into());
        }
        Ok(Routed {
            router: self.put(
                router
                    .into_iter()
                    .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()),
            ),
            biases: self.vector(&format!("blk.{index}.exp_probs_b.bias"))?,
            down: self.matrix(&weight("ffn_latent_down"))?,
            up: self.matrix(&weight("ffn_latent_up"))?,
            gains: self.vector(&weight("ffn_routed_norm"))?,
            units: self.matrix(&weight("ffn_up_exps"))?,
            answers: self.parts(&weight("ffn_down_exps"))?,
        })
    }

    /// The rows of the recurrence's own rate and of its corrections' as one matrix.
    fn rates(&mut self, index: usize) -> Result<Matrix, EngineError> {
        let (own, mut rows) = self.bytes(&format!("blk.{index}.ssm_alpha.weight"))?;
        let (other, more) = self.bytes(&format!("blk.{index}.ssm_beta.weight"))?;
        rows.extend(more);
        let kind = kind_of(own.ggml_type).filter(|kind| *kind != TileKind::Fp4);
        let kind = kind.filter(|_| other.ggml_type == own.ggml_type);
        let kind = kind.ok_or("Nano rates of another encoding than Q8_0 or BF16")?;
        if rows.len() != 4 * HEADS / 16 * (WIDTH / TILE) * kind.bytes() {
            return Err("Nano rates of another size".into());
        }
        let start = self.rated;
        self.rated += rows.len();
        if let Some(ground) = &self.ground {
            if self.rated > ground.room.rates {
                return Err("Nano rates of more layers than their room".into());
            }
            ground.constants.view(start, rows.len())?.write(&rows)?;
        }
        self.arrange(Lies::Constants, start, 4 * HEADS, WIDTH / TILE, kind)
    }

    /// The constants of these heads: the taps of their inputs, the gains of their values, the bias and the decay.
    fn heads(&mut self, index: usize, own: Range<usize>) -> Result<u64, EngineError> {
        let weight = |own: &str| format!("blk.{index}.{own}");
        let taps = self.numbers(&weight("ssm_conv1d.weight"))?;
        let gains = self.numbers(&weight("ssm_norm.weight"))?;
        let bias = self.numbers(&weight("ssm_dt.bias"))?;
        let decay = self.numbers(&weight("ssm_a.weight"))?;
        let planes = (0..4).map(|plane| (plane * HEADS * KEY, KEY));
        let planes = planes.chain((0..3).map(|plane| ((4 * KEY + plane * VALUE) * HEADS, VALUE)));
        let planes = planes.collect::<Vec<_>>();
        let mut numbers = Vec::with_capacity(own.len() * CONSTANTS / 4);
        for head in own.clone() {
            for &(plane, width) in &planes {
                let at = 4 * (plane + head * width);
                numbers.extend(taps.get(at..at + 4 * width).ok_or("missing Nano taps")?);
            }
            let values = head * VALUE..(head + 1) * VALUE;
            numbers.extend(gains.get(values).ok_or("missing Nano gains")?);
            let rate = bias
                .get(head)
                .zip(decay.get(head))
                .ok_or("missing Nano rate")?;
            numbers.extend([*rate.0, *rate.1, 0., 0.]);
        }
        if numbers.len() * 4 != own.len() * CONSTANTS {
            return Err("Nano heads of other constants".into());
        }
        Ok(self.put(numbers.into_iter().flat_map(f32::to_le_bytes)))
    }
}

#[cfg(test)]
mod tests {
    use super::{BF16, FP4, Q8, RowForm, form_of_kinds};

    /// A file has one form of rows or none, and the names alone say which before a card gives any memory.
    ///
    /// **Mutation caught:** a file with one projection of another kind that opens as either form, whose chain would read that
    /// matrix's bytes as the other's.
    #[test]
    fn a_file_has_the_rows_of_its_projections_or_none() {
        const F32: u32 = 0;
        const F16: u32 = 1;
        let of = |own, experts| {
            vec![
                ("token_embd.weight", own),
                ("output.weight", own),
                ("output_norm.weight", F32),
                ("blk.0.attn_q.weight", own),
                ("blk.0.attn_gate.weight", own),
                ("blk.0.attn_output.weight", own),
                ("blk.0.ffn_up.weight", own),
                ("blk.0.ssm_alpha.weight", F32),
                ("blk.3.attn_q.weight", own),
                ("blk.3.ffn_latent_up.weight", own),
                ("blk.3.ffn_gate_inp.weight", BF16),
                ("blk.3.ffn_up_exps.weight", experts),
                ("blk.3.ffn_down_exps.weight", experts),
            ]
        };
        assert_eq!(form_of_kinds(&of(Q8, FP4)), Some(RowForm::Codes));
        assert_eq!(form_of_kinds(&of(Q8, Q8)), Some(RowForm::Codes));
        assert_eq!(form_of_kinds(&of(BF16, FP4)), Some(RowForm::Numbers));
        for (own, experts) in [(BF16, BF16), (BF16, Q8), (F16, FP4), (F32, FP4), (FP4, FP4)] {
            assert_eq!(
                form_of_kinds(&of(own, experts)),
                None,
                "{own} and {experts}"
            );
        }
        // one matrix of another kind, wherever it is
        for (own, other) in [(BF16, Q8), (BF16, F16), (Q8, F16)] {
            for at in 0..of(own, FP4).len() {
                let mut tensors = of(own, FP4);
                tensors[at].1 = other;
                assert_eq!(
                    form_of_kinds(&tensors),
                    None,
                    "{} in {other}",
                    tensors[at].0
                );
            }
        }
        for at in [3, 4, 5, 6, 8, 9] {
            let mut tensors = of(Q8, FP4);
            tensors[at].1 = BF16;
            assert_eq!(form_of_kinds(&tensors), None, "{} in BF16", tensors[at].0);
        }
    }
}
