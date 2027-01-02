// =============================================================================
// File: nano_arena.rs
// Description: Authenticated Nano target writes into private CUDA rank arenas.
// Example: let weights = upload.finish()?;
// =============================================================================

use crate::driver::{
    CLASS_GRANULE, Card, CardInfo, DeviceBuffer, PinnedBuffer, host_available_memory,
};
use crate::emitter::kernels::nano_product::q8_columns::q8_turns;
use crate::emitter::kernels::nemochonk::int8::{Int8Weights, int8_spans_grid, int8_threads_grid};
use crate::engine::{EngineError, target_of};
use crate::kernel::Target;
use crate::nano_cache::{CachedArenaLayout, Home, Interval, Unbound, sole_card};
use crate::nano_seats::NanoSeatPlaces;
use crate::plugin::runtime_overhead::{registration_growth_bytes, registration_table_bytes};
use crate::span_wave::SPAN_HANDOFF_SLOTS;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use tenta_core_types::ContentHash;
use tenta_execution_artifact::{
    COMPONENT_METADATA, LineOrder, MAX_CHUNK_BYTES, ManifestTensorDescriptor, NANO_MTP_ALIGN,
    NANO_MTP_BLOCK, NANO_MTP_TENSORS, NanoMtpHead, NanoRowGeometry, ResidentMetadataContext,
    chunk_hash, nano_mtp_tensor_name, nemochonk_branches, turn_mxfp4_tiles,
};
use tenta_tensor_parallel::TensorParallelResult;
use tenta_tensor_parallel::nemochonk::{NanoRankLayout, NanoUpload, nano_turns};

type Writer = fn(&mut Arenas, usize, u64, &[u8]) -> Result<(), String>;
type Receiver = NanoUpload<'static, Arenas, Writer>;
const _: () = assert!(crate::nano_cache::GRANULE == CLASS_GRANULE);

fn error(e: impl std::fmt::Display) -> EngineError {
    EngineError(e.to_string())
}

fn debit(bytes: &[u64], limits: &[u64]) -> Result<Vec<u64>, EngineError> {
    if bytes.len() != limits.len() {
        return Err("wrong Nano arena count".into());
    }
    bytes
        .iter()
        .zip(limits)
        .map(|(&length, &limit)| {
            length
                .checked_next_multiple_of(CLASS_GRANULE)
                .and_then(|price| limit.checked_sub(price))
                .ok_or_else(|| EngineError("Nano arena exceeds its rank allowance".into()))
        })
        .collect()
}

/// One zeroed allocation whose fill has completed.
fn zeroed(card: &Arc<Card>, length: u64) -> Result<DeviceBuffer, EngineError> {
    let size = usize::try_from(length).map_err(error)?;
    let buffer = card.alloc(size).map_err(error)?;
    buffer.fill(0).map_err(error)?;
    card.synchronize().map_err(error)?;
    Ok(buffer)
}

/// Destinations of one load. A whole target has one arena per rank. A cached
/// target has one card, whose arena leaves out the expert banks.
struct Arenas {
    buffers: Vec<DeviceBuffer>,
    experts: Option<ExpertStore>,
}

/// The expert banks of a cached target. Each is whole in page-locked host
/// memory. Only an upload writes a bank, so every fill reads authenticated
/// bytes. `slots` holds a bounded number of experts of every bank on the card,
/// and only the one `NanoExperts` that binds the target can reach it.
struct ExpertStore {
    placement: CachedArenaLayout,
    slots: Unbound<DeviceBuffer>,
    banks: Vec<PinnedBuffer>,
}

impl Arenas {
    /// Allocate exactly what the placement was priced for.
    fn cached(card: &Arc<Card>, placement: CachedArenaLayout) -> Result<Self, EngineError> {
        let resident = zeroed(card, placement.resident)?;
        let slots = Unbound::new(zeroed(card, placement.cache)?, placement.slots);
        let mut banks = Vec::with_capacity(placement.banks.len());
        for bank in &placement.banks {
            let size = usize::try_from(bank.length).map_err(error)?;
            banks.push(card.alloc_pinned(size).map_err(error)?);
        }
        Ok(Self {
            buffers: vec![resident],
            experts: Some(ExpertStore {
                placement,
                slots,
                banks,
            }),
        })
    }

    /// Place one authenticated part. It lies inside one interval of its rank.
    fn write(&mut self, rank: usize, offset: u64, bytes: &[u8]) -> Result<(), EngineError> {
        let mut resident = offset;
        if let Some(store) = &mut self.experts {
            let home = store.placement.home(offset, bytes.len() as u64);
            match home.ok_or("Nano write crosses its placement")? {
                Home::Card(at) => resident = at,
                Home::Bank(bank, at) => {
                    let at = usize::try_from(at).map_err(error)?;
                    return store.banks[bank].copy_in(at, bytes).map_err(error);
                }
            }
        }
        let at = usize::try_from(resident).map_err(error)?;
        self.buffers
            .get(rank)
            .ok_or("missing Nano rank")?
            .view(at, bytes.len())
            .and_then(|view| view.write(bytes))
            .map_err(error)
    }
}

/// The layers of the model.
pub(crate) const fn every_layer() -> Range<usize> {
    0..tenta_core_types::ModelShape::nemochonk_nano().layers
}

/// The layer that the model's prediction head is, behind the last of the model's own.
const HEAD_LAYER: usize = NANO_MTP_BLOCK as usize;

/// Whether a layer attends, and which feed-forward branch it has. The prediction head is one more layer of the sparse and
/// routed kind.
fn branches(layer: usize) -> Option<(bool, u32)> {
    if layer == HEAD_LAYER {
        return Some((true, 2));
    }
    nemochonk_branches(layer)
}

/// The part of a target that one session runs: `ranks` cards from rank `origin` of the layout on, and the layers of the
/// model that they run. Cards that share the experts are one part. A span by layers has a part a stage, on one card.
#[derive(Clone, Debug, PartialEq, Eq)]
struct NanoPart {
    origin: usize,
    ranks: usize,
    layers: Range<usize>,
}

impl NanoPart {
    /// The parts of a target over `ranks` cards, whose stages end at `ends` where it is a span.
    fn of(ranks: usize, ends: Option<&[usize]>) -> Vec<Self> {
        let Some(ends) = ends else {
            return vec![Self {
                origin: 0,
                ranks,
                layers: every_layer(),
            }];
        };
        let starts = std::iter::once(0).chain(ends.iter().copied());
        starts
            .zip(ends)
            .enumerate()
            .map(|(origin, (start, &end))| Self {
                origin,
                ranks: 1,
                layers: start..end,
            })
            .collect()
    }

    /// One GB10 with the whole target and the plan that permits prepared copies.
    /// A stage may own the scores without owning the rest of the target.
    const fn screens(&self, copies: NanoCopies) -> bool {
        copies.turned && self.ranks == 1 && self.first() && self.last()
    }

    /// Whether the part embeds the tokens.
    const fn first(&self) -> bool {
        self.layers.start == 0
    }

    /// Whether the part holds the head behind the last layer.
    const fn last(&self) -> bool {
        self.layers.end == every_layer().end
    }

    /// Whether the part is the model's prediction head, whose rows come from its own join and go to the target's scores.
    const fn is_head(&self) -> bool {
        self.layers.start == HEAD_LAYER
    }

    /// The part's own number of a rank of the layout.
    fn rank(&self, rank: usize) -> Option<usize> {
        rank.checked_sub(self.origin)
            .filter(|&rank| rank < self.ranks)
    }
}

/// Whether a load turns the experts' down banks by columns. The activation leaves a sixth to a fifth of their columns alive,
/// and an exact pass is bound by what it reads on the GB10. Decode rows that read 16-bit codes, an RTX 3090's and those a
/// plan asks for, have no program over a turned bank.
const fn turns_banks(target: Target, coded_turns: bool) -> bool {
    matches!(target, Target::Sm121a) && !coded_turns
}

/// Whether a plan's card holds a second copy of some down matrices, turned by columns, for its decode rows: those of
/// [`turns_banks`], whose products are exact and bound by what they read.
pub(crate) const fn turns_downs(target: Target, coded_turns: bool) -> bool {
    turns_banks(target, coded_turns)
}

/// The second copies of coordinator matrices that a card holds beside the file's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NanoCopies {
    /// The down matrices of [`turns_downs`], for a decode row.
    pub turned: bool,
    /// Every matrix that [`spanned`] names, with one scale for 128 columns, for a prompt under the coded plan.
    pub spans: bool,
}

/// Whether a matrix is one that a card copies with one scale a span: a `Q8_0` projection of a layer of the target that a
/// prompt reads in codes.
fn spanned(name: &str, shape: &NanoRowGeometry) -> bool {
    coded(name, shape).is_some_and(|grid| int8_spans_grid(grid).is_some())
}

/// Whether a matrix that a card of a tensor group holds whole lies in the order of the lanes that read it
/// ([`int8_threads`]): the group's load lays it so, for the card's own rows of a prompt and for its share of the group's sums.
///
/// [`int8_threads`]: crate::emitter::kernels::nemochonk::int8::int8_threads
pub(crate) fn threaded(name: &str, shape: &NanoRowGeometry) -> bool {
    coded(name, shape).is_some_and(|grid| int8_threads_grid(grid).is_some())
}

/// Whether a matrix is a projection of a layer of the target that a prompt may read in codes.
fn projects(name: &str) -> bool {
    let own = |rest: &str| {
        let (layer, matrix) = rest.split_once('.')?;
        let layer = layer.parse::<usize>().ok()?;
        let matrix = matrix.strip_suffix(".weight")?;
        Some(layer < HEAD_LAYER && products::codes(matrix))
    };
    name.strip_prefix("blk.").and_then(own).unwrap_or(false)
}

/// The columns and rows of a `Q8_0` projection of a layer of the target that a prompt reads in codes.
fn coded(name: &str, shape: &NanoRowGeometry) -> Option<[u32; 2]> {
    let grid = [shape.columns, shape.rows].map(|n| u32::try_from(n).unwrap_or(0));
    (projects(name) && shape.ggml_type == 8).then_some(grid)
}

/// **The matrices of a file that the codes of a plan reach.** Only some encodings have a program over rows of codes
/// ([`Int8Weights`]). The BF16 matrices of a release have none, so of such a file the experts alone read codes, and nothing is
/// copied for a prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NanoCodeReach {
    /// The projections that a prompt reads in INT8 codes.
    pub(crate) projections: usize,
    /// Those of them that a load may copy with one scale a span.
    pub(crate) spans: usize,
    /// The layers whose experts read codes, in both banks.
    pub(crate) experts: usize,
    /// The matrices beside the experts that a decode row reads in 16-bit codes.
    pub(crate) turns: usize,
}

impl NanoCodeReach {
    pub(crate) fn of(tensors: &[ManifestTensorDescriptor]) -> Self {
        let shape = |t: &ManifestTensorDescriptor| {
            let shape = t.nano_row_geometry().ok()?;
            Int8Weights::of(shape.ggml_type).map(|_| shape)
        };
        let reads = |name: &str| tensors.iter().any(|t| t.name == name && shape(t).is_some());
        let mut own = Self::default();
        for t in tensors {
            let Some(shape) = shape(t).filter(|_| t.name != "token_embd.weight") else {
                continue;
            };
            if t.name.contains("_exps.") {
                let up = t.name.contains("_up_exps.");
                own.experts += usize::from(up && reads(&t.name.replace("_up_", "_down_")));
                continue;
            }
            own.turns += 1;
            own.projections += usize::from(projects(&t.name));
            own.spans += usize::from(spanned(&t.name, &shape));
        }
        own
    }

    /// Whether a decode row reads 16-bit codes of the experts on a card of `target`.
    pub(crate) fn turns_experts(&self, target: Option<Target>) -> bool {
        self.experts > 0 && target.is_some_and(routed::codes_picks)
    }
}

/// Whether a matrix is one that such a card copies: the `Q8_0` down projection of a dense layer or of a shared branch. The
/// activation in front of it leaves a quarter of the values of the first and half of the second. A prompt reads the file's
/// rows, since one of its rows is seldom zero where all the others are.
fn turned_down(name: &str, shape: &NanoRowGeometry) -> bool {
    let down = [".ffn_down.weight", ".ffn_down_shexp.weight"];
    let [columns, rows] = [shape.columns, shape.rows].map(|n| u32::try_from(n).unwrap_or(0));
    down.iter().any(|end| name.ends_with(end)) && shape.ggml_type == 8 && q8_turns(columns, rows)
}

/// What a session is priced from.
#[derive(Clone, Copy)]
struct NanoScope<'a> {
    tensors: &'a [ManifestTensorDescriptor],
    layout: &'a NanoRankLayout,
    part: &'a NanoPart,
    copies: NanoCopies,
}

impl NanoScope<'_> {
    /// Whether the part holds the tensor that starts at `offset`.
    fn holds(&self, span: u32, offset: u64) -> bool {
        let place = self.layout.locate(span, offset);
        place.is_ok_and(|(rank, ..)| self.part.rank(rank).is_some())
    }
}

/// Internal receiver constructed only after pricing the target and seat.
struct NanoArenaUpload {
    receiver: Receiver,
    address: ContentHash,
    /// Whether the experts' down banks are turned by columns on their way.
    turns: bool,
}

impl NanoArenaUpload {
    fn open_checked<T>(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        cut: impl FnOnce(&ExecutionManifest) -> TensorParallelResult<NanoRankLayout>,
        turns: bool,
        allocate: impl FnOnce(&NanoRankLayout) -> Result<(Arenas, T), EngineError>,
    ) -> Result<(Self, T), EngineError> {
        let mut price = None;
        let writer: Writer = |arenas, rank, offset, bytes| {
            arenas.write(rank, offset, bytes).map_err(|e| e.to_string())
        };
        let mut receiver =
            NanoUpload::open_with(context, address, metadata, cut, writer, |layout| {
                let (arenas, charge) = allocate(layout).map_err(|e| e.to_string())?;
                price = Some(charge);
                Ok(arenas)
            })
            .map_err(error)?;
        if turns {
            receiver = receiver.turning(LineOrder::Plain);
        }
        for (i, piece) in metadata.chunks(MAX_CHUNK_BYTES).enumerate() {
            receiver
                .put(
                    COMPONENT_METADATA,
                    (i * MAX_CHUNK_BYTES) as u64,
                    piece,
                    &chunk_hash(piece).map_err(error)?,
                )
                .map_err(error)?;
        }
        Ok((
            Self {
                address: address.clone(),
                turns,
                receiver: receiver.into_payload().map_err(error)?,
            },
            price.ok_or("missing Nano arena price")?,
        ))
    }

    fn put(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: &ContentHash,
    ) -> Result<(), EngineError> {
        self.receiver
            .put(component, offset, bytes, hash)
            .map_err(error)
    }

    /// Seal the weights, each part with its own. `prompt` are the plan's prompt passes, and `coded_turns` its choice of the
    /// decode's arithmetic.
    fn finish(
        self,
        prompt: PromptShape,
        coded_turns: bool,
        copies: NanoCopies,
        parts: impl IntoIterator<Item = NanoPart>,
    ) -> Result<Vec<NanoArenas>, EngineError> {
        let (layout, Arenas { buffers, experts }) = self.receiver.finish().map_err(error)?;
        for buffer in &buffers {
            buffer.card().synchronize()?;
        }
        let layout = Arc::new(layout);
        // A cached target is one part, which takes the only store.
        let (mut buffers, mut experts) = (buffers.into_iter(), experts);
        parts
            .into_iter()
            .map(|part| {
                let own: Vec<_> = buffers.by_ref().take(part.ranks).collect();
                if own.len() != part.ranks {
                    return Err("a Nano part without its cards".into());
                }
                Ok(NanoArenas {
                    prompt,
                    turns: coded_turns.then_some(Int8Codes::Sixteen),
                    turned: self.turns,
                    copies,
                    layout: Arc::clone(&layout),
                    part,
                    buffers: own,
                    experts: experts.take(),
                    address: self.address.clone(),
                    narrowed: Mutex::default(),
                    owned: false,
                })
            })
            .collect()
    }
}

/// The upper half of every little-endian F32 word, where all the lower halves are zero.
fn upper_halves(words: &[u8]) -> Option<Vec<u8>> {
    let words = words.as_chunks::<4>().0;
    let exact = words.iter().all(|w| w[..2] == [0; 2]);
    exact.then(|| words.iter().flat_map(|w| [w[2], w[3]]).collect())
}

/// Only a complete, authenticated load can expose a rank-local view. The
/// layout addresses logical arenas. A cached target keeps those addresses, and
/// `home` alone knows where their bytes stand. Ranks count from the first of
/// the part whose buffers these are.
pub struct NanoArenas {
    layout: Arc<NanoRankLayout>,
    part: NanoPart,
    address: ContentHash,
    buffers: Vec<DeviceBuffer>,
    experts: Option<ExpertStore>,
    /// The prompt blocks of this form. Its seat is priced and bound for them.
    prompt: PromptShape,
    /// The codes that the products of a decode row read, where the plan asks for any.
    turns: Option<Int8Codes>,
    /// Whether the load turned the experts' down banks, those that `nano_turns` names.
    turned: bool,
    /// The copies that the seats' operators make.
    copies: NanoCopies,
    /// Where the coordinator's F32 matrices that a binding asked about lie, and whether each holds BF16 values since.
    narrowed: Mutex<BTreeMap<u64, bool>>,
    /// Whether they are what a card of a tensor group holds whole for its own rows of a prompt: neither the embeddings, nor
    /// the experts, nor the scores.
    owned: bool,
}

/// The tensors of the model's prediction head as its image has them, under the names that a file gives them. The host has
/// checked the bytes of the whole image, so none of them has a hash of its own here.
fn head_tensors(head: &NanoMtpHead) -> Result<Vec<ManifestTensorDescriptor>, EngineError> {
    let known: BTreeMap<_, _> = NANO_MTP_TENSORS.into_iter().collect();
    let tensors = head.tensors().into_iter();
    let tensors = tensors.map(|(name, offset, geometry)| {
        let dimensions = known.get(name).ok_or("unknown Nano head tensor")?;
        Ok(ManifestTensorDescriptor {
            role: 0,
            name: nano_mtp_tensor_name(name),
            dimensions: dimensions.to_vec(),
            encoding: geometry.encoding().map_err(error)?,
            span: 0,
            offset,
            length: geometry.bytes(),
            alignment: NANO_MTP_ALIGN,
            chunks: Vec::new(),
            hash: chunk_hash(name.as_bytes()).map_err(error)?,
            provenance: String::new(),
        })
    });
    tensors.collect()
}

impl NanoArenas {
    /// The part that a prediction head is.
    const fn head_part() -> NanoPart {
        NanoPart {
            origin: 0,
            ranks: 1,
            layers: HEAD_LAYER..HEAD_LAYER + 1,
        }
    }

    /// Place the image of the model's prediction head on a card. Its rows are decode rows, which read the codes that the
    /// target's `turns` do.
    fn of_head(
        card: &Arc<Card>,
        head: &NanoMtpHead,
        image: &[u8],
        turns: Option<Int8Codes>,
    ) -> Result<Self, EngineError> {
        let layout = NanoRankLayout::of_head(head).map_err(error)?;
        let bytes = usize::try_from(layout.arena_bytes()[0]).map_err(error)?;
        let image = image.get(..bytes).ok_or("a short Nano head image")?;
        let buffer = card.alloc(bytes)?;
        let turned = turns_banks(target_of(card)?, turns.is_some());
        if turned {
            let mut image = image.to_vec();
            for tensor in head_tensors(head)? {
                let shape = tensor.nano_row_geometry().map_err(error)?;
                if nano_turns(&tensor.name, shape.ggml_type) {
                    let [start, length] = [tensor.offset, tensor.length].map(|n| n as usize);
                    let own = image.get_mut(start..start + length);
                    let own = own.ok_or("a Nano head bank past its image")?;
                    let rows = own.to_vec();
                    turn_mxfp4_tiles(LineOrder::Plain, &rows, shape.columns as usize, own)
                        .map_err(error)?;
                }
            }
            buffer.write(&image)?;
        } else {
            buffer.write(image)?;
        }
        Ok(Self {
            layout: Arc::new(layout),
            part: Self::head_part(),
            address: chunk_hash(&head.encode()).map_err(error)?,
            buffers: vec![buffer],
            experts: None,
            prompt: PromptShape::HEAD,
            turns,
            turned,
            copies: NanoCopies::default(),
            narrowed: Mutex::default(),
            owned: false,
        })
    }

    /// The matrices that a card of a group of `ranks` holds whole for its own rows of a prompt, which `layout`
    /// ([`NanoRankLayout::of_rows`]) has put into `buffer`. `address` is the manifest's.
    fn of_rows(
        layout: &Arc<NanoRankLayout>,
        address: &ContentHash,
        buffer: DeviceBuffer,
        ranks: usize,
    ) -> Self {
        Self {
            layout: Arc::clone(layout),
            part: NanoPart {
                origin: 0,
                ranks: 1,
                layers: every_layer(),
            },
            address: address.clone(),
            buffers: vec![buffer],
            experts: None,
            prompt: PromptShape::owned(ranks),
            turns: None,
            turned: false,
            copies: NanoCopies::default(),
            narrowed: Mutex::default(),
            owned: true,
        }
    }

    /// Whether these weights embed the tokens, and whether they score the words.
    const fn embeds(&self) -> bool {
        self.part.first() && !self.owned
    }

    const fn scores(&self) -> bool {
        self.part.last() && !self.owned
    }

    pub fn layout(&self) -> &NanoRankLayout {
        &self.layout
    }

    fn prompt(&self) -> PromptShape {
        self.prompt
    }

    fn turns(&self) -> Option<Int8Codes> {
        self.turns
    }

    /// The layers that these weights are of.
    fn layers(&self) -> Range<usize> {
        self.part.layers.clone()
    }

    fn scope<'a>(&'a self, tensors: &'a [ManifestTensorDescriptor]) -> NanoScope<'a> {
        NanoScope {
            tensors,
            layout: &self.layout,
            part: &self.part,
            copies: self.copies,
        }
    }

    /// Rank, offset and byte count of complete rows of a tensor in its rank's logical arena.
    fn locate_rows(
        &self,
        (span, start): (u32, u64),
        first: u64,
        count: u64,
    ) -> Result<(usize, u64, u64), EngineError> {
        let rows = self.layout.locate_rows(span, start, first, count);
        let (rank, local, bytes) = rows.map_err(error)?;
        let rank = self
            .part
            .rank(rank)
            .ok_or("a Nano tensor of another part")?;
        Ok((rank, local, bytes))
    }

    /// Copy an authenticated interval without granting write access to weights.
    pub fn read(&self, span: u32, offset: u64, output: &mut [u8]) -> Result<usize, EngineError> {
        let (rank, local, available) = self.layout.locate(span, offset).map_err(error)?;
        let rank = self
            .part
            .rank(rank)
            .ok_or("a Nano tensor of another part")?;
        let length = output.len();
        if length == 0 || length as u64 > available {
            return Err("Nano view crosses a rank cut".into());
        }
        match self.home(local, length as u64)? {
            Home::Card(at) => {
                let narrowed = self.narrowed.lock().map_err(error)?;
                if rank == 0 && narrowed.get(&at) == Some(&true) {
                    return Err("a narrowed Nano matrix has no F32 bytes".into());
                }
                let at = usize::try_from(at).map_err(error)?;
                self.buffers[rank].view(at, length)?.read(output)?;
            }
            Home::Bank(bank, at) => {
                let at = usize::try_from(at).map_err(error)?;
                let bytes = self
                    .experts
                    .as_ref()
                    .and_then(|store| store.banks[bank].as_slice().get(at..)?.get(..length))
                    .ok_or("Nano view leaves its expert bank")?;
                output.copy_from_slice(bytes);
            }
        }
        Ok(rank)
    }

    /// Store the F32 matrix of `bytes` at `at` of the coordinator's buffer as BF16 in the first half of its place, if that
    /// keeps every value, and tell whether it lies there so. Every later caller gets the first one's answer.
    fn narrow(&self, at: u64, bytes: u64) -> Result<bool, EngineError> {
        let mut narrowed = self.narrowed.lock().map_err(error)?;
        if let Some(&known) = narrowed.get(&at) {
            return Ok(known);
        }
        let [start, length] = [at, bytes].map(usize::try_from);
        let (start, length) = (start.map_err(error)?, length.map_err(error)?);
        let mut words = vec![0; length];
        self.buffers[0].view(start, length)?.read(&mut words)?;
        let halves = upper_halves(&words);
        if let Some(halves) = &halves {
            self.buffers[0].view(start, halves.len())?.write(halves)?;
        }
        narrowed.insert(at, halves.is_some());
        Ok(halves.is_some())
    }

    /// Where a range of one rank's logical arena stands.
    fn home(&self, local: u64, length: u64) -> Result<Home, EngineError> {
        match &self.experts {
            None => Ok(Home::Card(local)),
            Some(store) => store
                .placement
                .home(local, length)
                .ok_or_else(|| "Nano view crosses its placement".into()),
        }
    }

    /// Rank, buffer offset and byte count of a whole tensor that a kernel
    /// reads from its rank's arena. A cached expert bank is not one.
    fn resident(&self, span: u32, start: u64, rows: u64) -> Result<(usize, u64, u64), EngineError> {
        let (rank, local, bytes) = self.locate_rows((span, start), 0, rows)?;
        match self.home(local, bytes)? {
            Home::Card(at) => Ok((rank, at, bytes)),
            Home::Bank(..) => Err("Nano expert bank is not resident".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_serving::producer::{ManifestProducer, OriginalModelProduction, WeightBridges};

    #[test]
    fn only_a_complete_target_on_one_card_prepares_a_greedy_screen() {
        let copies = NanoCopies {
            turned: true,
            spans: true,
        };
        let target = NanoPart::of(1, None);
        assert!(target[0].screens(copies));
        assert!(!target[0].screens(NanoCopies::default()));
        assert!(!NanoPart::of(2, None)[0].screens(copies));
        for stage in NanoPart::of(2, Some(&[1, every_layer().end])) {
            assert!(!stage.screens(copies));
        }
    }

    /// The host's own reading of the target's file in the encoding of that name.
    pub(super) fn retained_target(encoding: &str) -> OriginalModelProduction {
        read_target(&format!(
            "whole/NemoChonk-Nano-95B-A7B-Preview-{encoding}.gguf"
        ))
    }

    /// The host's own reading of the target at that place among the test models: a file, or the directory of the release.
    pub(super) fn read_target(place: &str) -> OriginalModelProduction {
        let path = std::path::Path::new(tenta_test_models::path(place));
        let schema = ManifestProducer::decoder_binding_schema().unwrap();
        let mut original = OriginalModelProduction::prepare(
            tenta_serving::moe_artifact::RoutedEngine::Declared,
            tenta_serving::products::ProductTable::of_backend(
                tenta_serving::graph::NVIDIA_REALIZATION_ID,
                WeightBridges::NONE,
            ),
        );
        assert!(ManifestProducer::admit_and_produce(
            &mut original,
            path,
            &schema
        ));
        original
    }

    pub(super) fn seat(positions: usize) -> NanoSeatPlan {
        NanoSeatPlan {
            places: NanoSeatPlaces::alone(positions),
            coded_prompt: false,
            coded_turns: false,
            copies: NanoCopies::default(),
            tries: false,
            ends: None,
            slices: 1,
        }
    }

    #[test]
    fn a_turned_bank_needs_exact_decode_inputs() {
        let mut plan = seat(256);
        for coded in [false, true] {
            plan.coded_turns = coded;
            for turned in [false, true] {
                plan.copies.turned = turned;
                assert_eq!(plan.check_decode().is_ok(), !(coded && turned));
            }
        }
    }

    /// The figures are those of the measured 182-slot run, except that the
    /// metadata now stays on the card, the page tables carry their bound, a
    /// prompt block has the exact products' 256 rows and the card picks the token.
    #[test]
    #[ignore = "reads the retained Nano Q3 target"]
    fn a_cached_target_is_priced_to_the_byte_and_refused_one_short() {
        let original = retained_target("UD-Q3_K_XL");
        let manifest = original.produced().unwrap().manifest();
        let card = CardInfo {
            ordinal: 0,
            name: String::new(),
            compute_capability: (8, 6),
            multiprocessors: 82,
            total_memory: 24 << 30,
            pci_domain: 0,
            pci_bus: 1,
            pci_device: 0,
            integrated: false,
        };
        let seen = |visible, slots, card: &CardInfo, limit, host| {
            let seat = seat(512);
            NanoCachedPlan { seat, slots }.required_bytes(manifest, card, visible, limit, host)
        };
        let price = |slots, card: &CardInfo, limit, host| seen(1, slots, card, limit, host);
        let (device, host) = price(182, &card, u64::MAX, u64::MAX).unwrap();
        assert_eq!((device, host), (20_868_759_552, 45_528_342_524));
        assert_eq!(price(182, &card, device, host).unwrap(), (device, host));
        assert!(price(182, &card, device - 1, host).is_err());
        assert!(price(182, &card, device, host - 1).is_err());
        assert!(price(183, &card, device, u64::MAX).is_err());
        assert!(price(10, &card, device, host).unwrap().0 < device);
        for slots in [0, 9, 513] {
            assert!(price(slots, &card, u64::MAX, u64::MAX).is_err());
        }
        // Another visible card would owe page tables that nobody has priced.
        for visible in [0, 2, 4] {
            assert!(seen(visible, 182, &card, u64::MAX, u64::MAX).is_err());
        }
        // No measured page tables, then one memory for both allowances.
        let mut other = card.clone();
        other.compute_capability = (8, 9);
        assert!(price(182, &other, u64::MAX, u64::MAX).is_err());
        let mut other = card;
        other.integrated = true;
        assert!(price(182, &other, u64::MAX, u64::MAX).is_err());
    }

    #[test]
    #[ignore = "reads the retained Nano MXFP4 target"]
    fn manifest_reservation_checks_every_card_and_host_before_upload() {
        let original = retained_target("MXFP4");
        let manifest = original.produced().unwrap().manifest();
        for ends in [None, Some(vec![20, 40]), Some(vec![10, 20, 30, 40])] {
            let cards = ends.as_ref().map_or(1, Vec::len);
            let plan = NanoSeatPlan { ends, ..seat(128) };
            let (limits, host) = plan
                .required_bytes(manifest, &vec![u64::MAX; cards], u64::MAX)
                .unwrap();
            assert_eq!(limits.len(), cards);
            assert_eq!(
                plan.required_bytes(manifest, &limits, host).unwrap(),
                (limits.clone(), host)
            );
            assert!(plan.required_bytes(manifest, &limits, host - 1).is_err());
            for card in 0..cards {
                let mut short = limits.clone();
                short[card] -= 1;
                assert!(plan.required_bytes(manifest, &short, host).is_err());
            }
        }
        // The experts of one stage lie on one card.
        let shared = seat(128).required_bytes(manifest, &[u64::MAX; 2], u64::MAX);
        assert!(shared.is_err());
    }

    #[test]
    fn a_matrix_is_narrowed_only_without_loss() {
        let bytes = |values: [f32; 3]| values.map(f32::to_le_bytes).concat();
        let exact = [1.5, -0.007_812_5, 0.];
        let halves = upper_halves(&bytes(exact)).unwrap();
        let back = halves.as_chunks::<2>().0.iter();
        let back: Vec<_> = back
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect();
        assert_eq!(back, exact);
        assert!(upper_halves(&bytes([1.5, 0.1, 0.])).is_none());
    }

    #[test]
    fn charge_each_rank_before_allocating_any_arena() {
        let g = CLASS_GRANULE;
        let sizes = [g + 1, 2 * g, 1];
        assert_eq!(debit(&sizes, &[2 * g, 2 * g + 1, g]).unwrap(), [0, 1, 0]);
        for rank in 0..3 {
            let mut limits = [2 * g, 2 * g, g];
            limits[rank] -= 1;
            assert!(debit(&sizes, &limits).is_err());
        }
        assert!(debit(&[u64::MAX], &[u64::MAX]).is_err());
        assert!(debit(&sizes, &[3 * g]).is_err());
    }
}

#[cfg(test)]
#[path = "nano_raw_tests.rs"]
pub(crate) mod raw_tests;

#[path = "nano_products.rs"]
mod products;
use crate::emitter::kernels::nemochonk::int8::Int8Codes;
pub(crate) use products::NanoHeadPlanes;
pub use products::{NanoFeedForward, Projection};
use products::{PromptShape, handoff_bytes};

#[path = "nano_bf16.rs"]
mod bf16;
use bf16::Bf16Domain;

#[path = "nano_experts.rs"]
mod routed;
pub use routed::NanoExperts;

#[path = "nano_side.rs"]
mod side;
#[path = "nano_tables.rs"]
mod tables;

#[path = "nano_operators.rs"]
mod operators;
pub(crate) use operators::{
    Drafts, HEAD_INPUTS, HeadPick, LANES, NanoOwner, NanoRooms, PLANES, PageCopy, READOUT,
};
pub use operators::{
    GROUP_ROWS, HEAD_ROWS, HeadInput, NanoOperators, NanoSession, NanoSpan, ROUND_ROWS, Readout,
    RowToken, SeatRows, SpanRow, SpanRun, SpanToken, nano_head_bytes, nano_head_ends_drafts,
};
use operators::{GROUP_SLOTS, HEAD_TOKENS, STREAMS, unsure_bytes};

/// Every loaded form is `Send` and `Sync`. A part that is only `Send`, such as
/// the stream of a cached target, must not take either away from callers.
const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<NanoSession>();
    shared::<NanoOperators>();
    shared::<NanoExperts>();
    shared::<NanoArenas>();
    shared::<NanoTargetUpload>();
};

use tenta_execution_artifact::ExecutionManifest;

/// The seats of a target. The caller budgets code, staging and the memory that the seats take as they grow separately.
pub struct NanoSeatPlan {
    pub places: NanoSeatPlaces,
    /// Whether the linear projections of a prompt read INT8 activations (ADR-0050 amendment of 2026-12-22). The rows
    /// of a decode step never do.
    pub coded_prompt: bool,
    /// Whether the products of a decode row read 16-bit ones (ADR-0050 amendment of 2026-12-23), which changes no price.
    pub coded_turns: bool,
    /// The copies that the card holds, which take room beside the weights.
    pub copies: NanoCopies,
    /// Whether rows may be taken back again, which takes a room for their inputs on every card and, on the first, one for the
    /// tokens of the head that drafts them.
    pub tries: bool,
    /// The layers that the stages of a span by layers end at, a card each. `None` runs every layer on one card.
    pub ends: Option<Vec<usize>>,
    /// The most blocks of a lone prompt that read a layer's experts together, on one card. A span has none: its stages are
    /// busy with the blocks one after the other.
    pub slices: usize,
}

/// What one part takes of its cards beside the weights and of the host: the allowances before it, and after.
struct Reserve {
    part: NanoPart,
    before: (Vec<u64>, u64),
    after: (Vec<u64>, u64),
}

/// The card bytes that a later stage of a span takes for the streams of the stage before: the slots of the prompt passes
/// and those of the decode groups.
const fn inbox_bytes(prompt: PromptShape) -> u64 {
    slot_bytes(prompt.streams().bytes() * prompt.rows, SPAN_HANDOFF_SLOTS)
        + slot_bytes(STREAMS * GROUP_ROWS, GROUP_SLOTS)
}

const fn slot_bytes(bytes: usize, slots: usize) -> u64 {
    slots as u64 * (bytes as u64).next_multiple_of(CLASS_GRANULE)
}

impl NanoSeatPlan {
    /// The greedy screen recomputes candidates in the order of the native
    /// product. A coded head and a turned bank cannot share this plan.
    fn check_decode(&self) -> Result<(), EngineError> {
        if self.coded_turns && self.copies.turned {
            return Err("turned Nano banks require exact decode inputs".into());
        }
        Ok(())
    }

    /// The layout of the plan's cards, each within its limit.
    fn layout(
        &self,
        manifest: &ExecutionManifest,
        limits: &[u64],
    ) -> TensorParallelResult<NanoRankLayout> {
        match &self.ends {
            None => NanoRankLayout::new(manifest, limits),
            Some(ends) => NanoRankLayout::of_stages(manifest, ends, limits),
        }
    }

    /// The bytes of each card's weights.
    pub(crate) fn weight_bytes(
        &self,
        manifest: &ExecutionManifest,
        limits: &[u64],
    ) -> Result<Vec<u64>, EngineError> {
        let layout = self.layout(manifest, limits).map_err(error)?;
        Ok(layout.arena_bytes().to_vec())
    }

    /// The prompt passes of a target that is not cached.
    fn prompt(&self) -> PromptShape {
        let one = self.ends.as_ref().is_none_or(|ends| ends.len() == 1);
        PromptShape::of(false, self.coded_prompt).sliced(if one { self.slices } else { 1 })
    }

    /// The bytes that a later stage takes for the streams of the stage before.
    pub(crate) fn inbox_bytes(&self) -> u64 {
        inbox_bytes(self.prompt())
    }

    /// Price the seats' work of every part over `device`, what the weights leave of each card. The parts share the host.
    fn reserve(
        &self,
        manifest: &ExecutionManifest,
        layout: &NanoRankLayout,
        device: &[u64],
        mut host: u64,
        prompt: PromptShape,
    ) -> Result<Vec<Reserve>, EngineError> {
        self.check_decode()?;
        NanoPart::of(device.len(), self.ends.as_deref())
            .into_iter()
            .map(|part| {
                let cards = device.get(part.origin..part.origin + part.ranks);
                let mut before = (cards.ok_or("a Nano part without its cards")?.to_vec(), host);
                if !part.first() {
                    before.0 = debit(&[inbox_bytes(prompt)], &before.0)?;
                }
                let recurrent = part.layers.len() - crate::nano_seats::sparse_layers(&part.layers);
                let tokens = HEAD_TOKENS.into_iter().filter(|_| part.first());
                let tried = tokens
                    .chain([unsure_bytes(recurrent)])
                    .filter(|_| self.tries);
                let tried = tried.map(|bytes| bytes as u64);
                for bytes in operators::beside(part.first(), part.last()).chain(tried) {
                    before.0 = debit(&[bytes], &before.0)?;
                }
                let scope = NanoScope {
                    tensors: &manifest.tensors,
                    layout,
                    part: &part,
                    copies: self.copies,
                };
                let after = NanoSession::workspace(scope, (&before.0, host), &self.places, prompt)?;
                host = after.1;
                Ok(Reserve {
                    part,
                    before,
                    after,
                })
            })
            .collect()
    }

    /// The host buffers that the target registers, one entry a registration. Every card maps them all, those of the other
    /// stages of a span too, so each owes the page tables of the whole list.
    pub(crate) fn registered_pieces(&self) -> Vec<u64> {
        let cards = self.ends.as_ref().map_or(1, Vec::len);
        NanoPart::of(cards, self.ends.as_deref())
            .iter()
            .flat_map(|part| operators::pinned(self.prompt(), part.last()))
            .collect()
    }

    /// Estimate per-rank device bytes and host vector and sparse workspace bytes for this target and seat.
    /// Refuse if any allowance is too small. The estimate excludes modules, driver
    /// overhead and transfer buffers. It allocates no device memory and does not
    /// authenticate the artifact. Upload repeats the checks with verified metadata.
    pub fn required_bytes(
        &self,
        manifest: &ExecutionManifest,
        limits: &[u64],
        host: u64,
    ) -> Result<(Vec<u64>, u64), EngineError> {
        self.priced(manifest, limits, host, self.prompt())
    }

    /// [`Self::required_bytes`] for prompt passes of that shape.
    fn priced(
        &self,
        manifest: &ExecutionManifest,
        limits: &[u64],
        host: u64,
        prompt: PromptShape,
    ) -> Result<(Vec<u64>, u64), EngineError> {
        let layout = self.layout(manifest, limits).map_err(error)?;
        let after_weights = debit(layout.arena_bytes(), limits)?;
        let parts = self.reserve(manifest, &layout, &after_weights, host, prompt)?;
        let free = parts.last().ok_or("a Nano target of no part")?.after.1;
        let after = parts.into_iter().flat_map(|part| part.after.0);
        let charges = limits
            .iter()
            .zip(after)
            .map(|(&limit, left)| {
                limit
                    .checked_sub(left)
                    .ok_or("Nano reservation exceeds limit")
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((
            charges,
            host.checked_sub(free)
                .ok_or("Nano host reservation exceeds limit")?,
        ))
    }
}

/// An explicit request to run a target from one card that holds only `slots`
/// experts of every bank, with all banks page-locked on the host. The process
/// must see no other card, because each card would pay for those banks. Nothing
/// selects this form for a caller, and a refusal never becomes another form.
pub(crate) struct NanoCachedPlan {
    pub(crate) seat: NanoSeatPlan,
    pub(crate) slots: usize,
}

/// One price of a cached target and its seat, and the placement it pays for.
struct CachedPrice {
    placement: CachedArenaLayout,
    parts: Vec<Reserve>,
    charge: (u64, u64),
}

impl NanoCachedPlan {
    /// Device and host bytes of the target and its seat on one card: resident
    /// weights and metadata, slots, the page tables of the page-locked banks,
    /// the banks themselves, their directories and the decoded vectors.
    /// Refuse if an allowance is too small, or if `visible`, the number of
    /// cards that the driver shows this process, is not one. As for a whole
    /// target, modules, driver overhead and transfer buffers belong to the
    /// caller, nothing is allocated, and an upload repeats the checks with
    /// verified metadata.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "no serving road requests a cached target yet")
    )]
    pub(crate) fn required_bytes(
        &self,
        manifest: &ExecutionManifest,
        card: &CardInfo,
        visible: u32,
        limit: u64,
        host: u64,
    ) -> Result<(u64, u64), EngineError> {
        let layout = NanoRankLayout::new(manifest, &[u64::MAX]).map_err(error)?;
        let price = self.price(manifest, &layout, card, visible, limit, host)?;
        Ok(price.charge)
    }

    /// The dry run and the upload share this price. The layout gives logical
    /// addresses only, so the allowances are checked here and nowhere else.
    fn price(
        &self,
        manifest: &ExecutionManifest,
        layout: &NanoRankLayout,
        card: &CardInfo,
        visible: u32,
        limit: u64,
        host: u64,
    ) -> Result<CachedPrice, EngineError> {
        sole_card(visible)?;
        let &[total] = layout.arena_bytes() else {
            return Err("a cached Nano target takes exactly one card".into());
        };
        if card.integrated {
            return Err("a cached Nano target needs separate card and host memory".into());
        }
        let tensors = manifest.tensors.iter().map(|t| {
            let experts = t.name.ends_with("_exps.weight");
            (t.span, t.offset, t.length, experts)
        });
        let sections = manifest
            .sections
            .iter()
            .map(|s| (s.span, s.offset, s.length, false));
        let mut intervals = Vec::new();
        for (span, offset, length, experts) in tensors.chain(sections) {
            let (_, start, available) = layout.locate(span, offset).map_err(error)?;
            if available != length {
                return Err("Nano interval crosses a rank cut".into());
            }
            intervals.push(Interval {
                start,
                length,
                experts,
            });
        }
        let placement = CachedArenaLayout::new(total, intervals, self.slots)?;
        let handoff = handoff_bytes(PromptShape::of(true, self.seat.coded_prompt).rows) as u64;
        let banks = || {
            let banks = placement.banks.iter().map(|bank| bank.length);
            banks.chain([handoff])
        };
        // A zero means that nobody measured this architecture's page tables.
        if registration_table_bytes(Some(card.compute_capability), banks(), 0) == 0 {
            return Err("unmeasured page tables of page-locked memory on this card".into());
        }
        // The bound holds whatever else the process has registered. It is
        // owed once, because this card is the only one the process sees.
        let tables = registration_growth_bytes(banks());
        let (device, vectors) = placement.debit(limit, host, tables)?;
        let prompt = PromptShape::of(true, self.seat.coded_prompt);
        let parts = self
            .seat
            .reserve(manifest, layout, &[device], vectors, prompt)?;
        let charge = match &parts[..] {
            [
                Reserve {
                    after: (left, vectors),
                    ..
                },
            ] => left
                .first()
                .and_then(|&left| limit.checked_sub(left))
                .zip(host.checked_sub(*vectors)),
            _ => None,
        };
        Ok(CachedPrice {
            placement,
            parts,
            charge: charge.ok_or("cached Nano reservation exceeds its allowances")?,
        })
    }
}

/// Refuse a charge that the card or the host cannot hold now. Page-locked
/// memory is never reclaimed, so an unknown host figure is a refusal too.
fn physical_room(card: &Card, (device, host): (u64, u64)) -> Result<(), EngineError> {
    let free = card.measured_free_memory()?;
    let available = host_available_memory().ok_or("unknown host memory for Nano experts")?;
    if free < device || available < host {
        return Err(EngineError(format!(
            "no room for a cached Nano target: {free} of {device} card bytes, \
             {available} of {host} host bytes"
        )));
    }
    Ok(())
}

/// One authenticated transfer and its immutable reservation. No borrowed
/// model metadata or host pointers survive the opening call.
pub struct NanoTargetUpload {
    upload: NanoArenaUpload,
    plan: NanoSeatPlan,
    /// The prompt passes that the parts are priced for.
    prompt: PromptShape,
    parts: Vec<Reserve>,
    /// The bounds of the weights that the prompt's products ask for.
    domain: Option<Bf16Domain>,
    /// A chunk was refused, so the load is over.
    refused: bool,
}

impl NanoTargetUpload {
    pub fn open(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        cards: &[Arc<Card>],
        limits: &[u64],
        host: u64,
        plan: NanoSeatPlan,
    ) -> Result<Self, EngineError> {
        let prompt = plan.prompt();
        let form = (plan, prompt, None);
        Self::open_as(context, address, metadata, cards, (limits, host), form)
    }

    /// [`Self::open`] for prompt passes of that shape, whose products may bound the weights.
    fn open_as(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        cards: &[Arc<Card>],
        (limits, host): (&[u64], u64),
        (plan, prompt, domain): (NanoSeatPlan, PromptShape, Option<Bf16Domain>),
    ) -> Result<Self, EngineError> {
        let manifest = context.manifest.ok_or("missing Nano target manifest")?;
        if cards.len() != limits.len()
            || cards.iter().enumerate().any(|(i, c)| {
                cards[..i]
                    .iter()
                    .any(|other| other.info().ordinal == c.info().ordinal)
            })
        {
            return Err("invalid Nano arena card set".into());
        }
        let cut = |manifest: &ExecutionManifest| plan.layout(manifest, limits);
        let targets = cards.iter().map(|card| target_of(card));
        let targets = targets.collect::<Result<Vec<_>, _>>()?;
        let turned = |target| turns_banks(target, plan.coded_turns);
        let turns = targets.into_iter().all(turned);
        let (upload, parts) =
            NanoArenaUpload::open_checked(context, address, metadata, cut, turns, |layout| {
                let sizes = layout.arena_bytes();
                let left = debit(sizes, limits)?;
                let parts = plan.reserve(manifest, layout, &left, host, prompt)?;
                let mut buffers = Vec::with_capacity(cards.len());
                for (card, &length) in cards.iter().zip(sizes) {
                    buffers.push(zeroed(card, length)?);
                }
                let arenas = Arenas {
                    buffers,
                    experts: None,
                };
                Ok((arenas, parts))
            })?;
        Ok(Self {
            upload,
            plan,
            prompt,
            parts,
            domain,
            refused: false,
        })
    }

    /// `open` for an explicit cached plan on the only card that the process
    /// sees. The whole charge is checked against both allowances, then against
    /// what the card and the host have free, before the first allocation.
    /// `finish` binds the seat against the same price.
    #[expect(dead_code, reason = "no serving road requests a cached target yet")]
    pub(crate) fn open_cached(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        card: &Arc<Card>,
        limit: u64,
        host: u64,
        plan: NanoCachedPlan,
    ) -> Result<Self, EngineError> {
        let manifest = context.manifest.ok_or("missing Nano target manifest")?;
        let visible = card.driver().device_count()?;
        // The layout holds logical addresses, so its own limit is open.
        let cut = |manifest: &ExecutionManifest| NanoRankLayout::new(manifest, &[u64::MAX]);
        let turns = turns_banks(target_of(card)?, plan.seat.coded_turns);
        let (upload, parts) =
            NanoArenaUpload::open_checked(context, address, metadata, cut, turns, |layout| {
                let price = plan.price(manifest, layout, card.info(), visible, limit, host)?;
                physical_room(card, price.charge)?;
                let arenas = Arenas::cached(card, price.placement)?;
                Ok((arenas, price.parts))
            })?;
        Ok(Self {
            upload,
            prompt: PromptShape::of(true, plan.seat.coded_prompt),
            plan: plan.seat,
            parts,
            domain: None,
            refused: false,
        })
    }

    pub fn put(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: &ContentHash,
    ) -> Result<(), EngineError> {
        if self.refused {
            return Err("a Nano load after a refused chunk".into());
        }
        self.refused = true;
        self.upload.put(component, offset, bytes, hash)?;
        // the bytes are the file's from here on, and no program has read one
        if let Some(domain) = &self.domain {
            domain.check(component, offset, bytes)?;
        }
        self.refused = false;
        Ok(())
    }

    /// Bind the seats over their parts, in the order of their layers: one, or one a stage of a span.
    pub fn finish(self, manifest: &ExecutionManifest) -> Result<NanoSpan, EngineError> {
        if self.refused {
            return Err("a Nano load after a refused chunk".into());
        }
        if manifest.content_address().map_err(error)? != self.upload.address {
            return Err("wrong Nano target seal address".into());
        }
        let cuts: Vec<_> = self.parts.iter().map(|part| part.part.clone()).collect();
        let (coded, copies) = (self.plan.coded_turns, self.plan.copies);
        let weights = (self.upload).finish(self.prompt, coded, copies, cuts)?;
        let mut sessions = Vec::with_capacity(weights.len());
        for (weights, part) in weights.into_iter().zip(&self.parts) {
            let (device, host) = &part.before;
            let (session, left, host) = NanoSession::bind(
                Arc::new(weights),
                manifest,
                (device, *host),
                self.plan.places,
            )?;
            if (left, host) != part.after {
                return Err("Nano target reservation changed at seal".into());
            }
            sessions.push(session);
        }
        let mut span = NanoSpan::new(sessions)?;
        if self.prompt.rounds {
            span.prove_states();
        }
        Ok(span)
    }
}
