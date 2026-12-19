// =============================================================================
// File: held/mod.rs
// Description: What an engine's weights and step buffers hold on the card (the memory contract's C6): a build gives every
//              buffer of a granule or more an allocation of its own, which takes its size rounded to the driver's 2 MiB
//              granule, and lays every smaller one (norms, scales, the step's ids and positions) end to end in one
//              reservation of its kind mapped as it grows, which takes their 256-byte aligned sum rounded once; the
//              placement ledger answers the weights' count and `weights_on_card_bytes` prices it from the resident
//              metadata before the load, as the working set prices the step buffers by the same rule. The driver packs
//              small allocations of every caller into shared granules, so what one of its own would take is no function of
//              the allocation.
// Example: let weights = Held::open(card, HeldKind::Weights); ...; let (bytes, small) = weights.close();
// =============================================================================

use std::cell::RefCell;
use std::sync::Arc;

use crate::driver::{Card, DeviceBuffer, GrowableBuffer};

mod drafter;
mod steps;
mod tails;
pub(crate) use drafter::{drafter_alloc, drafter_upload};
pub(crate) use steps::{step_upload, step_zeros};
pub(crate) use tails::{StepTails, TailRule, held_at_the_floor};

/// A discrete card's allocation granule: an allocation of at least this many bytes is its own, and takes whole granules
/// there. It is also what a kind's reservation of small buffers maps by, on every card.
pub(crate) const GRANULE: u64 = 2 << 20;
/// **The granule a card that shares the host's memory rounds an allocation to** (the GB10): 64 KiB. Measured through
/// NVML's count of the process's card memory (`Card::audit_fall`), 378 of the Qwen 3.8 27B's 384 named allocations took
/// their bytes rounded up to 64 KiB and 6 took less (a page, or exactly their bytes), the same request not always the
/// same way; so this prices an allocation at or past what it takes, over by less than 64 KiB, and never to the byte
/// (`evidence/TF-P02-104/nvidia-gb10-allocation-granule-20261119.md`). **Measured on the GB10 alone**: another
/// integrated device whose driver rounds coarser would be priced under what it takes, by under 2 MiB a large buffer.
/// Nothing in a served process checks that today; the post-load check against the driver's count of the process does
/// once it lands.
pub(crate) const INTEGRATED_GRANULE: u64 = 64 << 10;

/// **The granule the driver rounds an allocation of its own to**, by what the card is: its `integrated` reading where the
/// driver answers (`CardInfo::integrated` on a card in hand; the host's `backend::card_shares_host_memory` before any
/// card is opened), else the architecture's `Target::shares_host_memory`, else discrete, so a card nothing could be read
/// of is priced at the discrete granule, over and never under. A discrete sm_121a card the driver reads as discrete is a
/// discrete card.
pub(crate) const fn allocation_granule(integrated: bool) -> u64 {
    if integrated {
        INTEGRATED_GRANULE
    } else {
        GRANULE
    }
}
/// The alignment of a small weight in the reservation they share.
const SMALL_ALIGN: u64 = 256;
/// The address range a kind's reservation of small buffers takes: more than any model's.
const SMALL_RESERVATION: usize = 1 << 30;

struct Tally {
    card: Arc<Card>,
    large: u64,
    small: Option<(GrowableBuffer, DeviceBuffer)>,
    at: u64,
    /// **Every buffer of the count packed end to end** ([`Held::open_packed`]): a large one too lies in the reservation,
    /// at 256 bytes, where it would be an allocation of its own rounded to the granule.
    packed: bool,
}

/// **What a count holds**: the weights (the ledger's), the step buffers (the working set's pass scratch) or a DFlash
/// drafter's attach (its fixed part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeldKind {
    Weights,
    Steps,
    Drafter,
}

thread_local! {
    static OPEN: RefCell<[Option<Tally>; 3]> = const { RefCell::new([None, None, None]) };
}

/// **The bytes buffers of `sizes` (each a buffer's bytes) of one kind take on the card**: a buffer of 2 MiB or more its
/// own allocation, rounded to the card's allocation granule (2 MiB on a discrete card, 64 KiB on an `integrated` one);
/// the smaller ones end to end at 256 bytes, their sum rounded once to the 2 MiB their reservation maps by.
#[must_use]
pub fn held_bytes(sizes: impl IntoIterator<Item = u64>, integrated: bool) -> u64 {
    held_allocations(sizes, integrated).into_iter().sum()
}

/// **The allocations buffers of `sizes` of one kind make on the card, each at what it takes** ([`held_bytes`] is their
/// sum): every buffer of 2 MiB or more its own, rounded to the card's allocation granule, then the one reservation the
/// smaller ones lie in end to end at 256 bytes, rounded to the 2 MiB it maps by (none where every buffer is large).
#[must_use]
pub(crate) fn held_allocations(sizes: impl IntoIterator<Item = u64>, integrated: bool) -> Vec<u64> {
    let granule = allocation_granule(integrated);
    let (mut allocations, mut small) = (Vec::new(), 0);
    for bytes in sizes {
        let bytes = bytes.max(16);
        if bytes >= GRANULE {
            allocations.push(bytes.div_ceil(granule) * granule);
        } else {
            small += bytes.div_ceil(SMALL_ALIGN) * SMALL_ALIGN;
        }
    }
    if small > 0 {
        allocations.push(small.div_ceil(GRANULE) * GRANULE);
    }
    allocations
}

/// **The bytes the hybrid engine's weights take on one card**, priced from the manifest's `tensors` (each one's name,
/// source dimensions, resident encoding and resident length) before the load, as the build uploads them, every one packed
/// end to end in one reservation ([`packed_bytes`], [`Held::open_packed`]): an `f32` vector its bytes, a K-quant matrix its real rows (the
/// resident rows less their padding) and a 16-byte scale, a Q8 matrix its real rows' codes and an `f32` scale a 32-code
/// block, the embedding and the head their rows alone; with the embedding
/// in host memory (`host_embedding_rows`, the engine's step rows) its rows stay off the card and the stage's identity
/// rows are uploaded in their place; a model whose head is
/// its `Q6_K` embedding's rows (no `output.weight`) uploads those rows a second time, as the head; an MXFP4 matrix its
/// codes (half a byte a value) and its E8M0 scales (a byte a block of 32), the same lengths in either architecture's
/// repack; a BF16 table (the embedding, the head) its values at two bytes, and a BF16 matrix besides them its values and
/// the 16-byte scale its arm uploads. `None` for a profile the hybrid engine on one card does not run and for a record
/// of an encoding this pricing does not model (NVFP4, FP8): the manifest's arena prices them. `copy` is the scope of
/// the load-time `Q8_0` copy the plan asks (plan role 26's bits, zero none), which Gemma 4's program holds in place of
/// (its layers' matrices) or beside (its tied head) the release's `BF16` rows.
#[must_use]
pub fn weights_on_card_bytes(
    profile: &str,
    tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
    host_embedding_rows: Option<usize>,
    integrated: bool,
    copy: u64,
) -> Option<u64> {
    use tenta_core_types::encoding_code::{BF16_RESIDENT, MXFP4_RESIDENT, Q5_K_RESIDENT};
    if crate::plugin::encoder_profile(profile) {
        return encoder_weights(tensors, integrated);
    }
    if crate::plugin::post_norm_profile(profile) {
        return crate::post_norm::weight_sizes(tensors).map(|sizes| held_bytes(sizes, integrated));
    }
    if crate::plugin::dense_card_profile(profile) {
        return dense_weights(tensors, integrated);
    }
    // the `qwen4-exp` stream engine (`stream::NvidiaStreamEngine::cut`)
    if profile == tenta_execution_artifact::ROUTED_STREAM_PROFILE_NAME {
        return crate::stream::weight_sizes(tensors).map(packed_bytes);
    }
    // Gemma 4's program of the dense engine (`dense::DenseEngine::from_gemma4`)
    if profile == tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME {
        return crate::dense::gemma4_weight_sizes(tensors, copy)
            .map(|sizes| held_bytes(sizes, integrated));
    }
    // Muse Glimmer's program of the dense engine (`dense::DenseEngine::cut_muse_glimmer`): its one-run planes
    if profile == tenta_execution_artifact::MUSE_GLIMMER_TEXT_PROFILE_NAME {
        return crate::dense::muse_glimmer::muse_glimmer_weight_sizes(tensors)
            .map(|sizes| held_bytes(sizes, integrated));
    }
    if !crate::plugin::hybrid_card_profile(profile) {
        return None;
    }
    let mut sizes = Vec::with_capacity(tensors.len() * 2);
    for source in tensors {
        let embedding = source.name == "token_embd.weight";
        // a Q8 embedding is uploaded whole whatever the host asks (the build's Q8 table arm); any other is read where it
        // lies, in mapped host pages, and takes nothing of the card
        if embedding && source.encoding != 6 && host_embedding_rows.is_some() {
            continue;
        }
        match source.encoding {
            0 | 3 | 4 => sizes.push(source.length),
            // a Q8 matrix (`weight_cut`'s Q8 arm): its tile-major codes, a byte a value of the real rows, and its scales
            6 => {
                let [k, n] = [0, 1].map(|axis| source.dimensions.get(axis).copied());
                let values = n? * k?;
                sizes.push(values);
                sizes.push(values / 32 * 4);
            }
            7 | 8 | Q5_K_RESIDENT => {
                let block = match source.encoding {
                    7 => 144,
                    8 => 210,
                    _ => 176,
                };
                let [k, n] = [0, 1].map(|axis| source.dimensions.get(axis).copied());
                sizes.push(n? * (k? / 256) * block);
                if !embedding && source.name != "output.weight" {
                    sizes.push(16);
                }
            }
            // an MXFP4 matrix (`weight_cut`'s MXFP4 arm): its codes and a scale byte a block of 32
            MXFP4_RESIDENT => {
                let [k, n] = [0, 1].map(|axis| source.dimensions.get(axis).copied());
                let values = n? * k?;
                sizes.push(values / 2);
                sizes.push(values / 32);
            }
            // a BF16 table read whole (the embedding's and the head's arms), or a BF16 matrix and its 16-byte scale
            BF16_RESIDENT => {
                let [k, n] = [0, 1].map(|axis| source.dimensions.get(axis).copied());
                sizes.push(n? * k? * 2);
                if !embedding && source.name != "output.weight" {
                    sizes.push(16);
                }
            }
            _ => return None,
        }
    }
    // a model with no head of its own reads its Q6_K embedding's rows as the head, uploaded beside the embedding
    if !tensors.iter().any(|source| source.name == "output.weight")
        && let Some(embedding) = tensors
            .iter()
            .find(|source| source.name == "token_embd.weight" && matches!(source.encoding, 4 | 8))
    {
        let [k, n] = [0, 1].map(|axis| embedding.dimensions.get(axis).copied());
        sizes.push(n? * (k? / 256) * 210);
    }
    Some(packed_bytes(sizes))
}

/// **The bytes the dense decoder's weights take on its card** (`dense::DenseEngine::from_source`), as its build uploads them
/// ([`held_bytes`]): a layer's `q`, `k` and `v` joined into one matrix a run of one encoding, its gate and up the same
/// (`dense::joined`), its output and down matrices and its two `f32` norms; then the embedding's rows, the head's and the
/// output norm. A K-quant matrix (`Q4_K`, `Q6_K`, the ggml rows the profile records) is its rows' blocks. `None` for a model with no layer, a layer
/// missing a tensor or a tensor of another encoding (the manifest's arena prices it).
fn dense_weights(
    tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
    integrated: bool,
) -> Option<u64> {
    let tensor = |name: &str| tensors.iter().find(|source| source.name == name);
    // a K-quant matrix as the profile records it (ggml rows: `Q4_K` 3, `Q6_K` 4): its block's bytes, the key a run joins
    // by, and its rows' blocks
    let kquant = |name: &str| -> Option<(u64, u64)> {
        let source = tensor(name)?;
        let block = match source.encoding {
            3 => 144,
            4 => 210,
            _ => return None,
        };
        let [k, n] = [0, 1].map(|axis| source.dimensions.get(axis).copied());
        Some((block, n? * (k? / 256) * block))
    };
    let vector = |name: &str| {
        tensor(name)
            .filter(|source| source.encoding == 0)
            .map(|source| source.length)
    };
    let layers = tensors
        .iter()
        .filter_map(|source| {
            source
                .name
                .strip_prefix("blk.")?
                .split('.')
                .next()?
                .parse::<usize>()
                .ok()
        })
        .max()?
        + 1;
    let mut sizes = Vec::with_capacity(layers * 7 + 3);
    for layer in 0..layers {
        let name = |part: &str| format!("blk.{layer}.{part}");
        for group in [
            &["attn_q.weight", "attn_k.weight", "attn_v.weight"][..],
            &["ffn_gate.weight", "ffn_up.weight"][..],
        ] {
            // the build's runs: a matrix joins the one before it where both are of one encoding
            let mut runs: Vec<(u64, u64)> = Vec::new();
            for part in group {
                let (encoding, bytes) = kquant(&name(part))?;
                match runs.last_mut() {
                    Some(last) if last.0 == encoding => last.1 += bytes,
                    _ => runs.push((encoding, bytes)),
                }
            }
            sizes.extend(runs.into_iter().map(|(_, bytes)| bytes));
        }
        sizes.push(kquant(&name("attn_output.weight"))?.1);
        sizes.push(kquant(&name("ffn_down.weight"))?.1);
        sizes.push(vector(&name("attn_norm.weight"))?);
        sizes.push(vector(&name("ffn_norm.weight"))?);
    }
    sizes.push(kquant("token_embd.weight")?.1);
    sizes.push(kquant("output.weight")?.1);
    sizes.push(vector("output_norm.weight")?);
    Some(held_bytes(sizes, integrated))
}

/// **The bytes a whole-input encoder's weights take on its card** (`NvidiaEncoderEngine::from_source`): a `Q8_0` matrix
/// (the embedding among them) its codes and an `f32` scale a block of 32, an `f32` vector its bytes, the rotary divisors
/// and the one-value scalars read on the host; `None` for a model with an affine or a K-quant matrix (the manifest's
/// arena prices it).
fn encoder_weights(
    tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
    integrated: bool,
) -> Option<u64> {
    let mut sizes = Vec::with_capacity(tensors.len() * 2);
    for source in tensors {
        match source.encoding {
            0 if source.name == "rope_freqs.weight" || source.length == 4 => {}
            0 => sizes.push(source.length),
            6 => {
                let [k, n] = [0, 1].map(|axis| source.dimensions.get(axis).copied());
                let values = n? * k?;
                sizes.extend([values, values / 32 * 4]);
            }
            _ => return None,
        }
    }
    Some(held_bytes(sizes, integrated))
}

/// **A count of one kind for one build on this thread**: open while the build allocates its buffers of that kind.
pub(crate) struct Held(HeldKind);

impl Held {
    /// Opens the count of `kind` for a build on `card`.
    pub(crate) fn open(card: &Arc<Card>, kind: HeldKind) -> Self {
        Self::opened(card, kind, false)
    }

    /// **Opens the count of `kind` for a build on `card` with every buffer packed** end to end at 256 bytes in one
    /// reservation mapped by 2 MiB granules ([`packed_bytes`] prices it), large ones too: the hybrid engine's weights,
    /// where an allocation of its own a matrix wasted up to a granule each (297 MB of the Qwen 3.8 27B Q4_K_M's 430
    /// matrices on a 3090, `evidence/TF-P02-104/nvidia-27b-128k-budget-sm86-20261214.md`).
    pub(crate) fn open_packed(card: &Arc<Card>, kind: HeldKind) -> Self {
        Self::opened(card, kind, true)
    }

    fn opened(card: &Arc<Card>, kind: HeldKind, packed: bool) -> Self {
        OPEN.with(|open| {
            open.borrow_mut()[kind as usize] = Some(Tally {
                card: Arc::clone(card),
                large: 0,
                small: None,
                at: 0,
                packed,
            });
        });
        Self(kind)
    }

    /// **What the count has taken so far**: its large buffers at their allocations' bytes and its small ones at the
    /// bytes of the reservation they have used (each to 256 bytes). **Not the unit [`Self::close`] answers in**, which
    /// counts the small buffers at the reservation's mapped granules: a part read here and taken off the closed count
    /// leaves the rest holding the reservation's rounding, under one granule. A build reads it before and after a group of allocations to name that
    /// group's part of the kind (a seats-mode engine's seat caches among its step buffers).
    pub(crate) fn taken(&self) -> u64 {
        OPEN.with(|open| {
            open.borrow()[self.0 as usize]
                .as_ref()
                .map_or(0, |tally| tally.large + tally.at)
        })
    }

    /// Closes the count: the bytes the build's buffers of its kind take on the card, and the reservation its small ones
    /// lie in, which the engine keeps while it lives.
    pub(crate) fn close(self) -> (u64, Option<GrowableBuffer>) {
        OPEN.with(|open| {
            open.borrow_mut()[self.0 as usize]
                .take()
                .map_or((0, None), |tally| {
                    let small = tally.small.map(|(reservation, _)| reservation);
                    let mapped = small
                        .as_ref()
                        .map_or(0, |small| small.mapped_bytes() as u64);
                    (tally.large + mapped, small)
                })
        })
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        OPEN.with(|open| {
            open.borrow_mut()[self.0 as usize].take();
        });
    }
}

#[cfg(test)]
thread_local! {
    /// The small buffers of this thread's builds still to map before one is refused ([`RefuseSmallMap`]); `None` for
    /// no refusal.
    static SMALL_MAPS_BEFORE_REFUSAL: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Whether the small buffer about to be mapped is the one the test's switch refuses; counts the others down.
#[cfg(test)]
fn small_map_refuses_now() -> bool {
    SMALL_MAPS_BEFORE_REFUSAL.with(|left| match left.get() {
        Some(0) => true,
        Some(more) => {
            left.set(Some(more - 1));
            false
        }
        None => false,
    })
}

/// **A test's switch that makes one small buffer's map of this thread's builds answer as a full card's room pre-check
/// does** ([`crate::driver::ROOM_PRECHECK_SHORT`], which no serving road reaches on a card the host's plan admits):
/// the map after `mapped_first` small buffers, so the reservation exists and holds mapped ranges when it is refused.
/// Reset when the guard drops, whatever the build did.
#[cfg(test)]
pub(crate) struct RefuseSmallMap;

#[cfg(test)]
impl RefuseSmallMap {
    #[must_use = "the switch is reset when the guard drops"]
    pub(crate) fn after(mapped_first: usize) -> Self {
        SMALL_MAPS_BEFORE_REFUSAL.with(|left| left.set(Some(mapped_first)));
        Self
    }
}

#[cfg(test)]
impl Drop for RefuseSmallMap {
    fn drop(&mut self) {
        SMALL_MAPS_BEFORE_REFUSAL.with(|left| left.set(None));
    }
}

/// **A buffer of `size` bytes of `kind` on `card`**, where a build on this thread counts that kind: a range of the kind's
/// reservation of small buffers for one smaller than a granule (mapped, so zeroed), `None` for a larger one (counted, the
/// caller allocates it) and where no count of the kind is open.
fn counted(
    card: &Arc<Card>,
    kind: HeldKind,
    size: usize,
    reserve: fn(&Arc<Card>) -> Result<GrowableBuffer, crate::driver::DriverError>,
) -> super::R<Option<DeviceBuffer>> {
    counted_as(card, kind, size, reserve, false)
}

/// [`counted`], where `packed` places a buffer of any size in the kind's reservation, end to end at 256 bytes.
fn counted_as(
    card: &Arc<Card>,
    kind: HeldKind,
    size: usize,
    reserve: fn(&Arc<Card>) -> Result<GrowableBuffer, crate::driver::DriverError>,
    packed: bool,
) -> super::R<Option<DeviceBuffer>> {
    OPEN.with(|open| -> super::R<Option<DeviceBuffer>> {
        let mut open = open.borrow_mut();
        let Some(tally) = open[kind as usize]
            .as_mut()
            .filter(|tally| Arc::ptr_eq(&tally.card, card))
        else {
            return Ok(None);
        };
        let packed = packed || tally.packed;
        if !packed && size as u64 >= GRANULE {
            let granule = allocation_granule(card.info().integrated);
            tally.large += (size as u64).div_ceil(granule) * granule;
            return Ok(None);
        }
        if tally.small.is_none() {
            // a packed count's reservation holds every buffer of it, so it takes the packed range whoever asks first
            let reserve = if tally.packed {
                reserve_packed
            } else {
                reserve
            };
            let reservation = reserve(card).map_err(super::fail)?;
            let view = reservation.buffer();
            tally.small = Some((reservation, view));
        }
        let at = tally.at as usize;
        let (reservation, view) = tally.small.as_mut().ok_or("the small buffers")?;
        // the test's switch: this small buffer's map answers as a full card's room pre-check does, with the
        // reservation made and the buffers before it mapped
        #[cfg(test)]
        if small_map_refuses_now() {
            return Err(super::fail(crate::driver::DriverError {
                call: "cuMemCreate",
                code: -1,
                name: crate::driver::ROOM_PRECHECK_SHORT.into(),
                log: String::new(),
            }));
        }
        reservation.map(at, size).map_err(super::fail)?;
        tally.at = (tally.at + size as u64).next_multiple_of(SMALL_ALIGN);
        view.alias(at, size).map(Some).map_err(super::fail)
    })
}

/// **`bytes` uploaded as a weight on `card`**, counted where a build on this thread counts its weights.
///
/// # Errors
/// A driver refusal.
pub(crate) fn upload_weight(card: &Arc<Card>, bytes: &[u8]) -> super::R<DeviceBuffer> {
    let buffer = weight_of(card, bytes.len())?;
    buffer.write(bytes).map_err(super::fail)?;
    Ok(buffer)
}

/// **A weight of `bytes` bytes on `card`, not yet written**, counted as [`upload_weight`] counts one: what a build cut
/// at a load's first weights write allocates, its bytes placed as the load's writes arrive (`weight_fill`).
///
/// # Errors
/// A driver refusal.
pub(crate) fn weight_of(card: &Arc<Card>, bytes: usize) -> super::R<DeviceBuffer> {
    match counted(card, HeldKind::Weights, bytes.max(16), reserve_small)? {
        Some(range) => Ok(range),
        None => card.alloc(bytes.max(16)).map_err(super::fail),
    }
}

/// **A weight of `bytes` bytes on `card` packed end to end with the build's other weights** (at 256 bytes, in one
/// reservation mapped by 2 MiB granules), where [`weight_of`] gives a buffer of 2 MiB or more its own allocation rounded to
/// the granule. A build that takes every weight so wastes under one granule in all, where its own allocations waste up to
/// one each: about 0.5 GB of Qwen4-35B-A3B's 1,200 large buffers. The engine prices it by [`packed_bytes`].
///
/// # Errors
/// A driver refusal.
pub(crate) fn packed_weight_of(card: &Arc<Card>, bytes: usize) -> super::R<DeviceBuffer> {
    match counted_as(card, HeldKind::Weights, bytes.max(16), reserve_packed, true)? {
        Some(range) => Ok(range),
        None => card.alloc(bytes.max(16)).map_err(super::fail),
    }
}

/// The address range a build's packed weights reserve: more than any card holds.
const PACKED_RESERVATION: usize = 256 << 30;

/// The reservation a build's packed weights lie in ([`packed_weight_of`]).
fn reserve_packed(card: &Arc<Card>) -> Result<GrowableBuffer, crate::driver::DriverError> {
    card.reserve_growable(PACKED_RESERVATION, GRANULE as usize)
}

/// **The bytes weights of `sizes` take packed** ([`packed_weight_of`]): end to end at 256 bytes, rounded once to the 2 MiB
/// their reservation maps by.
#[must_use]
pub(crate) fn packed_bytes(sizes: impl IntoIterator<Item = u64>) -> u64 {
    let total: u64 = sizes
        .into_iter()
        .map(|bytes| bytes.max(16).div_ceil(SMALL_ALIGN) * SMALL_ALIGN)
        .sum();
    total.div_ceil(GRANULE) * GRANULE
}

/// The reservation a kind's small buffers lie in (the weights' here, the step buffers' in [`steps`], so the memory audit
/// names each by its own caller).
fn reserve_small(card: &Arc<Card>) -> Result<GrowableBuffer, crate::driver::DriverError> {
    card.reserve_growable(SMALL_RESERVATION, GRANULE as usize)
}

/// **An engine's weights and step buffers as accounts of the card's ledger** (ADR-0069 step 2a): a `Weights` account
/// holding `weights` bytes and a `Fixed` account holding `steps`: **every holding fixed at the build that is not a
/// weight**, which is the step buffers (the working set's pass scratch) and, on an engine whose workspace is cut for its
/// seats at the build (Whisper, the vision tower: seats-mode today), the seats' caches and regions too, which the host
/// prices outside the working set. Such an engine names that part of the count (`seat_caches_bytes`) so a check compares
/// like with like; they become records of a `Pool` account only when the workspace is cut under one budget and drawn a
/// seat, a later slice. Each account is mapped at once, in the card's class granule. They take nothing of the one budget `P` and refuse nothing under the
/// card's rule (the driver refuses what it cannot give): they record what the engine holds, given back when they drop.
pub(crate) fn class_accounts(
    card: &Arc<Card>,
    weights: u64,
    steps: u64,
) -> Vec<tenta_cache::device_ledger::Account> {
    use tenta_cache::device_ledger::{AccountClass, OwnerKey};
    [
        (AccountClass::Weights, weights),
        (AccountClass::Fixed, steps),
    ]
    .into_iter()
    // a class the build holds nothing of opens no account
    .filter(|(_, bytes)| *bytes > 0)
    .filter_map(|(class, bytes)| {
        let account = card
            .ledger()
            .open(OwnerKey::UNNAMED, class, crate::driver::CLASS_GRANULE)
            .ok()?;
        if let Ok(grant) = account.request(bytes) {
            account.mapped(grant);
        }
        Some(account)
    })
    .collect()
}

impl super::Engine {
    /// **The bytes the engine's weights hold on the card** (the host's rows of an embedding or weights kept off the card
    /// are not among them).
    #[must_use]
    pub const fn weights_on_card_bytes(&self) -> u64 {
        self.weights_held
    }
}

/// **How far a build's count may stand above the card's own reading of it in a card test**: some allocations take
/// less than the granule they are counted at, not reproducibly ([`INTEGRATED_GRANULE`]'s note), so the bound is a
/// granule a large buffer, taken here for 256 of them.
#[cfg(test)]
pub(crate) const COUNT_OVER_READING: u64 = 256 * INTEGRATED_GRANULE;

/// **How far the card's reading may stand above a build's count**: a buffer the count missed shows only on this side,
/// so it is held tightly, to the two reservations of small buffers' rounding (a granule each).
#[cfg(test)]
pub(crate) const READING_OVER_COUNT: u64 = 2 * GRANULE;

/// **A card test's check of a build's count against what the card took**, `before` the reading
/// ([`Card::audit_before`]) taken before the build: on a card that shares the host's memory the reading is the card
/// memory NVML counts for this process, and it may pass `counted` by at most [`READING_OVER_COUNT`] and stand under
/// it by at most [`COUNT_OVER_READING`]. On a discrete card the fall of its free memory is compared and printed, never
/// failed (it can hold more than the build); skipped by name where the reading did not rise (NVML answered nothing, or an older sample: a build takes
/// something). **The test must be the card's only process and run alone** (`--test-threads=1`): the reading is the
/// process's, not the build's.
#[cfg(test)]
pub(crate) fn check_count_against_the_card(card: &Arc<Card>, before: Option<u64>, counted: u64) {
    let taken = before.map(|before| card.audit_fall(before));
    eprintln!(
        "counted={counted} card_took={taken:?} integrated={}",
        card.info().integrated
    );
    match taken {
        Some(taken) if card.info().integrated && taken > 0 => assert!(
            taken <= counted + READING_OVER_COUNT && counted <= taken + COUNT_OVER_READING,
            "the build counted {counted} bytes and the card took {taken}"
        ),
        Some(_) if card.info().integrated => skipped!(
            "the count against the card: this process's card memory did not rise over the build (NVML answered \
             nothing for it, or an older sample)"
        ),
        // a discrete card's free memory moves with more than the build (the kernels' modules where the driver counts
        // them on the card, other processes): compared and said, never failed (on the 3090, sm_86, it was the count to
        // the byte)
        Some(taken) => eprintln!(
            "the count against a discrete card's fall, not asserted: {}",
            if taken == counted {
                "equal to the byte".to_owned()
            } else {
                format!(
                    "the card's fall differs by {} bytes",
                    taken.abs_diff(counted)
                )
            }
        ),
        None => {
            skipped!("the count against the card: the card's free memory could not be read")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GRANULE, held_bytes, weights_on_card_bytes};
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::producer::ManifestProducer;

    /// A weight of a granule or more takes whole granules; the smaller ones are laid end to end at 256 bytes and their
    /// sum rounded once, whatever their order.
    #[test]
    fn large_weights_round_each_and_small_ones_once() {
        assert_eq!(held_bytes([GRANULE], false), GRANULE);
        assert_eq!(super::packed_bytes([GRANULE + 1, GRANULE + 1]), 3 * GRANULE);
        assert_eq!(super::packed_bytes([16, 300]), GRANULE);
        assert_eq!(held_bytes([GRANULE + 1], false), 2 * GRANULE);
        assert_eq!(held_bytes([16, 16, 16], false), GRANULE);
        let small = [300, 70_000, 16, 1_048_576, 1_048_000];
        let mut reversed = small;
        reversed.reverse();
        assert_eq!(held_bytes(small, false), held_bytes(reversed, false));
        assert_eq!(held_bytes(small, false), 2 * GRANULE);
        assert_eq!(held_bytes([GRANULE, 16], false), 2 * GRANULE);
    }

    /// **A card that shares the host's memory rounds a large buffer to 64 KiB, and nothing else moves**: the same
    /// buffers are large (2 MiB or more), the small ones' sum still rounds once to the 2 MiB their reservation maps by,
    /// and the price is never past the discrete card's.
    ///
    /// **Mutation caught:** the integrated card priced at the discrete granule, the small buffers' sum rounded to
    /// 64 KiB, or the threshold of a large buffer moved with the granule.
    #[test]
    fn an_integrated_card_rounds_a_large_buffer_to_its_own_granule() {
        const FINE: u64 = 64 << 10;
        assert_eq!(held_bytes([GRANULE], true), GRANULE);
        assert_eq!(held_bytes([GRANULE + 1], true), GRANULE + FINE);
        assert_eq!(held_bytes([208_588_800], true), 208_601_088);
        assert_eq!(held_bytes([208_588_800], false), 209_715_200);
        // a buffer under 2 MiB is small on both cards, whatever the granule
        assert_eq!(held_bytes([GRANULE - 1], true), GRANULE);
        assert_eq!(held_bytes([16, 16, 16], true), GRANULE);
        assert_eq!(held_bytes([GRANULE + 1, 16], true), 2 * GRANULE + FINE);
        for sizes in [
            vec![3 * GRANULE + 5, 70_000, 9 * GRANULE],
            vec![GRANULE, 16],
        ] {
            assert!(held_bytes(sizes.clone(), true) <= held_bytes(sizes, false));
        }
    }

    /// Profiles none of the hybrid engine on one card, the dense decoder and the encoder runs are priced by the manifest's
    /// arena (`None`), and so is a dense model with no layer (the dense profile here).
    #[test]
    fn another_engines_profile_is_not_priced_here() {
        assert_eq!(
            weights_on_card_bytes("amd-dense-native", &[], None, false, 0),
            None
        );

        // the whole-input encoders are priced by the encoder's own rule
        assert_eq!(
            weights_on_card_bytes("amd-qwen3-dense", &[], None, false, 0),
            Some(0)
        );
        assert_eq!(
            weights_on_card_bytes("amd-qwen38-mixed", &[], None, false, 0),
            Some(0)
        );
    }

    /// **The dense decoder's weights are priced as its build joins and uploads them** (`dense::DenseEngine`): Bielik 7B
    /// `Q4_K_M`'s 40 layers (gate and up joined, the output matrix, two norms; where `v` and down are `Q6_K`, the file's
    /// 20 layers of more bits, `q` and `k` are joined and `v` is alone, elsewhere `q`, `k` and `v` are one matrix), its
    /// `Q4_K` embedding, `Q6_K` head and output norm, at **4,502,978,560 bytes on the GB10, its
    /// build's count of a served start** (`evidence/TF-P02-104/gb10-dense-vram-parts-20261126.md`), and each allocation at
    /// a discrete card's 2 MiB beside it.
    /// **Mutations caught:** every matrix uploaded alone (no joined runs); the manifest's arena (`None`, the figure before).
    #[test]
    fn a_dense_models_weights_are_priced_as_its_build_joins_them() {
        let tensor = |name: String, dimensions: Vec<u64>, encoding: u32| {
            let length = match encoding {
                3 => dimensions[1] * (dimensions[0] / 256) * 144,
                4 => dimensions[1] * (dimensions[0] / 256) * 210,
                _ => dimensions[0] * 4,
            };
            tenta_execution_artifact::ManifestTensorDescriptor {
                role: 0,
                name,
                dimensions,
                encoding,
                span: 0,
                offset: 0,
                length,
                alignment: 256,
                chunks: Vec::new(),
                hash: tenta_core_types::hash::ContentHash::new(
                    tenta_core_types::hash::SchemaId::new("tentaforge-model-tensor", 2)
                        .expect("a schema"),
                    [0; 32],
                ),
                provenance: "fixture".to_owned(),
            }
        };
        let (hidden, kv, ffn, vocabulary) = (4_096, 1_024, 11_264, 32_128);
        let mut tensors = vec![
            tensor("token_embd.weight".into(), vec![hidden, vocabulary], 3),
            tensor("output.weight".into(), vec![hidden, vocabulary], 4),
            tensor("output_norm.weight".into(), vec![hidden], 0),
        ];
        for layer in 0..40 {
            let name = |part: &str| format!("blk.{layer}.{part}");
            // llama.cpp's `Q4_K_M` layers of more bits, as Bielik's file holds them
            let more = if !(5..35).contains(&layer) || (layer - 5) % 3 == 2 {
                4
            } else {
                3
            };
            tensors.extend([
                tensor(name("attn_q.weight"), vec![hidden, hidden], 3),
                tensor(name("attn_k.weight"), vec![hidden, kv], 3),
                tensor(name("attn_v.weight"), vec![hidden, kv], more),
                tensor(name("attn_output.weight"), vec![hidden, hidden], 3),
                tensor(name("ffn_gate.weight"), vec![hidden, ffn], 3),
                tensor(name("ffn_up.weight"), vec![hidden, ffn], 3),
                tensor(name("ffn_down.weight"), vec![ffn, hidden], more),
                tensor(name("attn_norm.weight"), vec![hidden], 0),
                tensor(name("ffn_norm.weight"), vec![hidden], 0),
            ]);
        }
        assert_eq!(
            weights_on_card_bytes("amd-dense-native", &tensors, None, true, 0),
            Some(4_502_978_560)
        );
        assert_eq!(
            weights_on_card_bytes("amd-dense-native", &tensors, None, false, 0),
            Some(4_674_551_808)
        );
        // a layer missing a matrix is the arena's to price
        tensors.retain(|source| source.name != "blk.7.ffn_down.weight");
        assert_eq!(
            weights_on_card_bytes("amd-dense-native", &tensors, None, true, 0),
            None
        );
    }

    /// **Gemma 4's text weights are priced as its program uploads them** (`dense::DenseEngine::from_gemma4`): a `Q4_0`
    /// matrix its nibbles (16 bytes a block of 32) and its `f16` scales (2 bytes a block) as two buffers, the `Q6_K` word
    /// table interleaved in whole groups of 32 rows (E2B's 262,144 rows stay at their stored bytes), the `F16` per-layer
    /// projection and every `F32` vector as stored, and neither the full layers' `rope_freqs` nor a layer's output scale,
    /// which the host reads; a record of an encoding the program does not read is the arena's to price.
    ///
    /// **Mutations caught:** a `Q4_0` matrix priced as one buffer at its stored bytes, or the two host-read vectors uploaded.
    #[test]
    fn gemma4_texts_weights_are_priced_as_its_program_uploads_them() {
        use tenta_execution_artifact::{GEMMA4_F16, GEMMA4_F32, GEMMA4_Q6_K};
        let q4_0 = tenta_core_types::encoding_code::Q4_0_SOURCE;
        let tensor = |name: &str, dimensions: Vec<u64>, encoding: u32| {
            let values: u64 = dimensions.iter().product();
            let length = match encoding {
                _ if encoding == q4_0 => values / 32 * 18,
                GEMMA4_Q6_K => values / 256 * 210,
                GEMMA4_F16 => values * 2,
                _ => values * 4,
            };
            tenta_execution_artifact::ManifestTensorDescriptor {
                role: 0,
                name: name.to_owned(),
                dimensions,
                encoding,
                span: 0,
                offset: 0,
                length,
                alignment: 256,
                chunks: Vec::new(),
                hash: tenta_core_types::hash::ContentHash::new(
                    tenta_core_types::hash::SchemaId::new("tentaforge-model-tensor", 2)
                        .expect("a schema"),
                    [0; 32],
                ),
                provenance: "fixture".to_owned(),
            }
        };
        let mut tensors = vec![
            tensor("token_embd.weight", vec![1_536, 262_144], GEMMA4_Q6_K),
            tensor(
                "per_layer_model_proj.weight",
                vec![1_536, 8_960],
                GEMMA4_F16,
            ),
            tensor("rope_freqs.weight", vec![256], GEMMA4_F32),
            tensor("output_norm.weight", vec![1_536], GEMMA4_F32),
            tensor("blk.0.attn_q.weight", vec![1_536, 2_048], q4_0),
            tensor("blk.0.attn_norm.weight", vec![1_536], GEMMA4_F32),
            tensor("blk.0.layer_output_scale.weight", vec![1], GEMMA4_F32),
        ];
        let blocks = 1_536 * 2_048 / 32;
        let expected = held_bytes(
            [
                262_144 * 6 * 210,
                1_536 * 8_960 * 2,
                1_536 * 4,
                blocks * 16,
                blocks * 2,
                1_536 * 4,
            ],
            false,
        );
        assert_eq!(
            weights_on_card_bytes(
                tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME,
                &tensors,
                None,
                false,
                0
            ),
            Some(expected)
        );
        tensors.push(tensor("blk.0.ffn_up.weight", vec![1_536, 6_144], 3));
        assert_eq!(
            weights_on_card_bytes(
                tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME,
                &tensors,
                None,
                false,
                0
            ),
            None
        );
    }

    /// **EmbeddingGemma 2 Q8_0's weights and step buffers are priced at what the card test measured them to hold** (one
    /// 3090, the memory audit's falls, `plugin::memory_parts_tests`): weights 306,184,192 B (the manifest's arena names
    /// 287,862,060: its Q8 scales are half precision there, `f32` on the card), step buffers 1,337,982,976 B at its
    /// longest input of 8,192 positions under the integer product (the pricing word, which sees a shape alone, prices a
    /// dense decoder's 1,732,952,064); a decoder profile is not the encoder's to price.
    #[test]
    #[ignore = "reads the EmbeddingGemma 2 Q8_0 file"]
    fn the_encoders_weights_and_steps_are_priced_as_the_card_holds_them() {
        let path = std::env::var_os("TENTA_EMBEDDINGGEMMA2").map_or_else(
            || {
                std::path::PathBuf::from(tenta_test_models::path(
                    "bench/embeddinggemma-2-Q8_0-canonical.gguf",
                ))
            },
            std::path::PathBuf::from,
        );
        if !path.exists() {
            skipped!("{} is not here", path.display());
            return;
        }
        let mut admission = ModelAdmissionBody::prepare();
        assert!(AdmittedModel::admit(&mut admission, &path), "admitted");
        let model = admission.model().expect("the admitted model");
        let schema = ManifestProducer::decoder_binding_schema().expect("the binding schema");
        let produced = ManifestProducer::produce(model, &schema).expect("the manifest");
        let profile = &produced.manifest().profile.name;
        assert_eq!(
            weights_on_card_bytes(profile, &produced.manifest().tensors, None, false, 0),
            Some(306_184_192)
        );
        let plan = [tenta_device::plugin::repr::PrecisionRoleRepr::request(
            tenta_device::plugin::repr::precision_role::POOL_ACCOUNTING,
            tenta_device::plugin::repr::PrecisionRoleRepr::REQUIRED,
            tenta_device::plugin::repr::PrecisionRoleRepr::NATIVE,
            [1, 0, 0, 0],
        )];
        let steps = |name: &str| {
            crate::plugin::encoder_step_allocations(
                name,
                produced.resident_metadata(),
                produced.manifest(),
                262_144,
                &plan,
                false,
            )
            .map(|allocations| allocations.iter().sum::<u64>())
        };
        assert_eq!(steps(profile), Some(1_337_982_976));
        assert_eq!(steps("amd-qwen38-mixed"), None);
        assert_eq!(steps("amd-dense-native"), None);
    }

    /// The SHA-256 of the 27B Q4_K_M file [`the_27b_q4_k_m_weights_are_priced_as_the_card_holds_them`]'s figures were
    /// measured on (`<test models>/bench/Qwen3.8-27B-Q4_K_M.gguf` on the 3090 box).
    const PRICED_27B_Q4_K_M: [u8; 32] = [
        0xe0, 0x00, 0x82, 0xf7, 0x79, 0xfa, 0x38, 0x5c, 0xee, 0x8c, 0x68, 0xa3, 0xec, 0x88, 0x33,
        0xa7, 0x57, 0x78, 0xcc, 0x87, 0x27, 0x22, 0x40, 0xb9, 0x42, 0xf7, 0x4e, 0x0b, 0x82, 0x43,
        0xe5, 0x20,
    ];

    /// **The 27B Q4_K_M's weights are priced at what the card holds** (one 3090, the served start's `vram_parts` line,
    /// `evidence/TF-P02-104/nvidia-27b-128k-budget-sm86-20261214.md`): packed end to end in one reservation, 16,538,140,672
    /// bytes, 297,795,584 fewer than each matrix's own allocation took; with the embedding in mapped host memory its
    /// table takes nothing of the card, 15,823,011,840 (llama.cpp's model buffer of the same file: 15,821,250,560).
    #[test]
    #[ignore = "reads the Qwen 3.8 27B Q4_K_M file"]
    fn the_27b_q4_k_m_weights_are_priced_as_the_card_holds_them() {
        let path = std::env::var_os("TENTA_QWEN38_27B").map_or_else(
            || std::path::PathBuf::from(tenta_test_models::path("bench/Qwen3.8-27B-Q4_K_M.gguf")),
            std::path::PathBuf::from,
        );
        if !path.exists() {
            skipped!("{} is not here", path.display());
            return;
        }
        let mut admission = ModelAdmissionBody::prepare();
        assert!(AdmittedModel::admit(&mut admission, &path), "admitted");
        let model = admission.model().expect("the admitted model");
        // the figures are this one file's quantization mix (another 27B Q4_K_M, its Q8_0 matrices among them, has others)
        let source = model.source_artifact_hash().expect("the file's hash");
        if source.digest() != &PRICED_27B_Q4_K_M {
            skipped!(
                "{} is {source}, not the file the figures were measured on",
                path.display()
            );
            return;
        }
        let schema = ManifestProducer::decoder_binding_schema().expect("the binding schema");
        let produced = ManifestProducer::produce(model, &schema).expect("the manifest");
        let profile = &produced.manifest().profile.name;
        assert_eq!(produced.weight_arena_bytes(), 16_583_331_840);
        assert_eq!(
            weights_on_card_bytes(profile, &produced.manifest().tensors, None, false, 0),
            Some(16_538_140_672)
        );
        let host =
            weights_on_card_bytes(profile, &produced.manifest().tensors, Some(256), false, 0)
                .expect("priced");
        eprintln!("host_embedding={host}");
        assert_eq!(host, 15_823_011_840);
    }
}
