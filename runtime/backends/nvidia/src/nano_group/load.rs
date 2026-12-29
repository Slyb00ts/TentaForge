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
    CONSTANTS, HEAD, READ, TILE, nano_chain_arrange, nano_chain_arrange_grid,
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
use tenta_tensor_parallel::TensorParallelResult;
use tenta_tensor_parallel::nemochonk::group::{
    NanoSplit, PartColumns, group_parts, nano_head_inputs, nano_shared_whole, nano_split,
    part_columns,
};
#[cfg(test)]
use tenta_tensor_parallel::nemochonk::pass::NanoPassShares;
use tenta_tensor_parallel::nemochonk::{NanoRankLayout, NanoUpload};

fn error(e: impl std::fmt::Display) -> EngineError {
    EngineError(e.to_string())
}

/// The bytes that a card lays anew at a time.
const STAGED: usize = 256 << 20;
const Q8: u32 = 8;
const FP4: u32 = 39;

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
    /// What every card holds whole for its own rows of a prompt.
    rows: RowsLoad,
}

/// What a card holds of a loaded group.
pub(super) struct Held {
    pub share: Share,
    pub weights: DeviceBuffer,
    /// Their addresses stand in the share, as those of the weights do: the constants, and where the share is of the model the
    /// matrices that the card has whole.
    pub _beside: Vec<DeviceBuffer>,
}

/// The token embeddings, `Q8_0` rows of the file.
pub(super) struct Embeddings {
    bytes: Vec<u8>,
    stride: usize,
}

impl Embeddings {
    /// Rows of `Q8_0` that a test reads.
    #[cfg(test)]
    pub fn of_rows(bytes: Vec<u8>, stride: usize) -> Self {
        Self { bytes, stride }
    }

    fn of(tensors: &Tensors<'_>, bytes: Vec<u8>) -> Result<Self, EngineError> {
        let (_, table) = tensors
            .get("token_embd.weight")
            .ok_or("missing Nano embeddings")?;
        if table.ggml_type != Q8 || table.columns != WIDTH as u64 {
            return Err("Nano embeddings of another encoding than Q8_0".into());
        }
        let stride = usize::try_from(table.stride).map_err(error)?;
        Ok(Self { bytes, stride })
    }

    /// The row of a token as numbers.
    pub fn row(&self, token: u32, to: &mut [f32]) -> Result<(), EngineError> {
        let at = token as usize * self.stride;
        let row = self.bytes.get(at..at + self.stride);
        let blocks = row
            .ok_or("a token past the Nano vocabulary")?
            .as_chunks::<34>()
            .0;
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
    /// Whether every matrix of the file has a kind that the chain multiplies: `Q8_0`, or `MXFP4` for the experts. What a prompt's rows
    /// read from the same copy is `Q8_0`.
    pub fn takes(manifest: &ExecutionManifest) -> bool {
        manifest.tensors.iter().all(|tensor| {
            let of =
                |asks: fn(&str) -> TensorParallelResult<bool>| asks(&tensor.name).unwrap_or(false);
            let both = of(nano_shared_whole) || of(nano_head_inputs);
            let kinds: &[u32] = if both { &[Q8] } else { &[0, Q8, 30, FP4] };
            let shape = tensor.nano_row_geometry();
            shape.is_ok_and(|shape| kinds.contains(&shape.ggml_type))
        })
    }

    pub fn open(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        cards: &[Arc<Card>],
    ) -> Result<Self, EngineError> {
        Self::open_by(context, address, metadata, cards, NanoRankLayout::of_group)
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
            NanoRankLayout::of_units(manifest, limits, shares)
        })
    }

    fn open_by(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        cards: &[Arc<Card>],
        own: impl FnOnce(&ExecutionManifest, &[u64]) -> TensorParallelResult<NanoRankLayout>,
    ) -> Result<Self, EngineError> {
        let free = cards.iter().map(|card| card.free_memory());
        let limits = free.collect::<Result<Vec<_>, _>>()?;
        let mut rows = None;
        let cut = |manifest: &ExecutionManifest| {
            let least = limits.iter().copied().min().unwrap_or(0);
            rows = Some(NanoRankLayout::of_rows(manifest, least)?);
            own(manifest, &limits)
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
        let layout = rows.ok_or("no Nano layout of whole rows")?;
        let [bytes] = layout.arena_bytes() else {
            return Err("a Nano layout of other cards".into());
        };
        let bytes = usize::try_from(*bytes).map_err(error)?;
        let buffers = cards.iter().map(|card| Ok(card.alloc(bytes)?));
        Ok(Self {
            upload,
            rows: RowsLoad {
                buffers: buffers.collect::<Result<_, EngineError>>()?,
                layout: Arc::new(layout),
                address: address.clone(),
            },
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
        let buffers = &self.rows.buffers;
        let put = |_: usize, local: u64, own: &[u8]| {
            let local = usize::try_from(local).map_err(|e| e.to_string())?;
            buffers.iter().try_for_each(|buffer| {
                let to = buffer.view(local, own.len()).map_err(|e| e.to_string())?;
                to.write(own).map_err(|e| e.to_string())
            })
        };
        let layout = &self.rows.layout;
        layout.write_verified(span, at, bytes, put).map_err(error)
    }

    /// Lay the matrices anew and gather the constants of every card.
    pub(super) fn finish(
        mut self,
        manifest: &ExecutionManifest,
    ) -> Result<(Vec<Held>, Embeddings, RowsLoad), EngineError> {
        let (layout, Arenas { cards, beside }) = self.upload.finish().map_err(error)?;
        let [embeddings, numbers] = beside;
        let tensors = tensors_of(manifest)?;
        let ranks = cards.len();
        let layouts = Layouts {
            own: &layout,
            rows: Some(&self.rows.layout),
        };
        let (_, room) = Laying::dry(&tensors, layouts, Laying::share)?;
        let cards = cards.into_iter().zip(&mut self.rows.buffers).enumerate();
        let held = cards.map(|(rank, (weights, whole))| {
            // Decode reads its share even if the wide pass never opens or is dropped. Keep the allocation
            // with the share and lend the whole matrix to the wide pass.
            let view = whole.alias(0, whole.len())?;
            let whole = std::mem::replace(whole, view);
            let source = (layouts, numbers.as_slice());
            let held = (&weights, Some(&whole));
            let mut laying = Laying::new(&tensors, source, (rank, ranks), held, room)?;
            laying.lay_whole()?;
            let share = laying.share()?;
            let constants = laying.seal()?;
            Ok(Held {
                share,
                _beside: vec![constants, whole],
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
                rows: Some(&self.rows.layout),
            };
            let (_, room) = Laying::dry(&tensors, layouts, |laying| {
                let recurrent =
                    |&index: &usize| matches!(nemochonk_branches(index), Some((false, _)));
                let mut layers = (0..LAYERS).filter(recurrent);
                layers.try_for_each(|index| laying.heads(index, heads.clone()).map(drop))
            })?;
            let source = (layouts, numbers.as_slice());
            let held_by = (&weights, self.rows.buffers.get(rank));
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
        Ok((held, Embeddings::of(&tensors, embeddings)?, self.rows))
    }
}

/// The share of the first card of a group, laid nowhere: its matrices have the shapes of a loaded one and its addresses begin
/// at zero. It says what the jobs of a pass take, which is the same on every card. With it the bytes of a card's constants.
/// `rows` is the layout of what a card has whole.
pub(super) fn share_of(
    manifest: &ExecutionManifest,
    layout: &NanoRankLayout,
    rows: &NanoRankLayout,
) -> Result<(Share, usize), EngineError> {
    let layouts = Layouts {
        own: layout,
        rows: Some(rows),
    };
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

/// Where a card's tensors lie: its share of the group's, and for the model's layers what every card has whole.
#[derive(Clone, Copy)]
struct Layouts<'a> {
    own: &'a NanoRankLayout,
    rows: Option<&'a NanoRankLayout>,
}

/// One card's matrices on their way to tiles.
struct Laying<'a> {
    tensors: &'a Tensors<'a>,
    layouts: Layouts<'a>,
    rank: usize,
    ranks: usize,
    /// Where they lie. A price has none: its addresses begin at zero and its numbers are zero.
    ground: Option<Ground<'a>>,
    /// What the constants' buffer will have behind the rates.
    constants: Vec<u8>,
    /// The layers whose rates are laid.
    rated: usize,
}

/// What the constants of a card take: the rates of so many layers, which lie first, and the bytes of all others.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Room {
    rates: usize,
    others: usize,
}

impl Room {
    const fn bytes(self) -> usize {
        self.rates * RATES + self.others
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
    /// The programs for `Q8_0` and for `MXFP4`.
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

/// The bytes of the rates' matrix of a layer.
const RATES: usize = 4 * HEADS * WIDTH / TILE * 34;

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
        let load = |kernel: Result<PtxKernel, EmitError>| {
            let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
            modules
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(error)
        };
        Ok(Self {
            tensors,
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
                    load(int8_threads(target))?,
                    load(nano_chain_arrange(target))?,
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
        fp4: bool,
    ) -> Result<Matrix, EngineError> {
        let buffer = self.ground.as_ref().map(|ground| ground.buffer(of));
        let buffer = buffer.transpose()?;
        let start = buffer.map_or(0, DeviceBuffer::address) + at as u64;
        let matrix = Matrix::new(start, [rows, tiles], fp4);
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
            let grid = if fp4 {
                args.extend([unit / 16, tiles, rows].map(|n| Arg::U32(n as u32)));
                nano_chain_arrange_grid(rows, tiles)
            } else {
                args.push(Arg::U32((tiles * TILE) as u32));
                int8_threads_grid([tiles * TILE, rows].map(|n| n as u32))
            };
            ground.programs[usize::from(fp4)]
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
                self.arrange(Lies::Whole, size(at)?, size(shape.rows)?, tiles, false)?;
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
        let whole = Matrix::new(base + at, [count, columns / TILE], false);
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
        let fp4 = match share.shape.ggml_type {
            Q8 => false,
            FP4 => true,
            other => {
                return Err(EngineError(format!(
                    "no Nano chain for {name} of type {other}"
                )));
            }
        };
        let size = |n: u64| usize::try_from(n).map_err(error);
        let (at, rows, tiles) = (
            size(share.at)?,
            size(share.shape.rows)?,
            size(share.shape.columns)? / TILE,
        );
        let bytes = size(share.shape.rows * share.shape.stride)?;
        (0..share.blocks)
            .map(|block| self.arrange(Lies::Weights, at + block * bytes, rows, tiles, fp4))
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
            30 => {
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
            ground.constants.address() + (ground.room.rates * RATES) as u64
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
        let to = ground
            .constants
            .view(taken.rates * RATES, self.constants.len())?;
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
        let start = self.rated * RATES;
        let mut rows = Vec::with_capacity(RATES);
        for name in ["ssm_alpha", "ssm_beta"] {
            let (shape, bytes) = self.bytes(&format!("blk.{index}.{name}.weight"))?;
            if shape.ggml_type != Q8 {
                return Err("Nano rates of another encoding than Q8_0".into());
            }
            rows.extend(bytes);
        }
        if rows.len() != RATES {
            return Err("Nano rates of another size".into());
        }
        self.rated += 1;
        if let Some(ground) = &self.ground {
            if self.rated > ground.room.rates {
                return Err("Nano rates of more layers than their room".into());
            }
            ground.constants.view(start, RATES)?.write(&rows)?;
        }
        self.arrange(Lies::Constants, start, 4 * HEADS, WIDTH / TILE, false)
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
