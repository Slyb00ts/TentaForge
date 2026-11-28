// =============================================================================
// File: stage.rs
// Description: A streamed layer staged for a device (ADR-0040): every 1 MiB leaf of every tensor compared
//              with the manifest before a byte reaches the slot, the gaps zeroed, and the first
//              fault kept for every later step.
// Example: stage_into(&unit, read, slot)?;
// =============================================================================

use std::io;

use tenta_execution_artifact::ChunkDigest;

/// The most threads a staged layer's leaves are hashed on, and a load's weights write is verified
/// on (ADR-0035).
pub const MAX_VERIFY_THREADS: usize = 16;

/// The threads a staged layer is read from the spill file on: a layer-sized read keeps the drive's
/// queue full with a few (the NVMe design, §3.1).
pub const READ_THREADS: usize = 4;

/// One weights tensor as the manifest describes it: where it lies in the arena, and its leaves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedTensor {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub leaves: Vec<ChunkDigest>,
}

/// **A staged leaf that does not match the manifest** (ADR-0040, ADR-0035's `ModelChunkMismatch`
/// shape): the tensor and the leaf, carried inside an `io::Error` so the plugin can cross it as
/// the typed refusal it is rather than as a lost device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedLeafMismatch {
    pub tensor: String,
    pub leaf: u64,
}

impl std::fmt::Display for StagedLeafMismatch {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "streamed weights leaf {} of tensor {} does not match the manifest",
            self.leaf, self.tensor
        )
    }
}

impl std::error::Error for StagedLeafMismatch {}

/// **The disk tier refused** (ADR-0040): the spill directory refused the backend's unnamed file (the
/// backend does not fall back to another), a layer does not fit the window the backend reported, a
/// run is not the layers it was decided over, a spill read failed, or a submission that read a slot
/// was never seen to complete. Carried inside an `io::Error` so the plugin crosses it as a typed
/// refusal (`WeightTiers`, `INVALID`) and never as a lost device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamingRefused(pub String);

impl std::fmt::Display for StreamingRefused {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for StreamingRefused {}

/// A disk-tier refusal, as the `io::Error` the engines carry.
pub fn refused(message: impl Into<String>) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        StreamingRefused(message.into()),
    )
}

/// Why a stream refuses every step after its first fault.
#[derive(Clone, Debug)]
enum Fault {
    Leaf(StagedLeafMismatch),
    Other(String),
}

impl Fault {
    fn error(&self) -> io::Error {
        match self {
            Self::Leaf(mismatch) => io::Error::new(io::ErrorKind::InvalidData, mismatch.clone()),
            Self::Other(message) => refused(message.clone()),
        }
    }
}

/// **A stream's poisoning, as a value with no card in it**: the first fault is kept and every later
/// step answers it (ADR-0040), so the rule is held by tests that need no card.
#[derive(Clone, Debug, Default)]
pub struct Poison(Option<Fault>);

impl Poison {
    /// The refusal of a poisoned stream, or `Ok` for a healthy one.
    pub fn check(&self) -> io::Result<()> {
        self.0.as_ref().map_or(Ok(()), |fault| Err(fault.error()))
    }

    /// Keeps the first fault `error` carries, and answers the refusal every later step gets.
    pub fn record(&mut self, error: &io::Error) -> io::Error {
        let fault = match error
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<StagedLeafMismatch>())
        {
            Some(mismatch) => Fault::Leaf(mismatch.clone()),
            None => Fault::Other(format!("a streamed layer could not be staged: {error}")),
        };
        self.keep(fault)
    }

    /// Keeps `message` as the fault, when none is kept yet.
    pub fn record_message(&mut self, message: String) -> io::Error {
        self.keep(Fault::Other(message))
    }

    fn keep(&mut self, fault: Fault) -> io::Error {
        self.0.get_or_insert(fault).error()
    }
}

/// One streamed layer: its arena extent, where its bytes start in the spill file, and the tensors
/// inside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskUnit {
    pub start: u64,
    pub end: u64,
    pub file_offset: u64,
    pub tensors: Vec<StagedTensor>,
}

impl DiskUnit {
    /// The unit's length in the arena.
    #[must_use]
    pub const fn length(&self) -> u64 {
        self.end - self.start
    }
}

/// One piece of a staged layer: a leaf of a tensor to hash and copy, or a gap to zero.
enum Piece<'t> {
    Leaf {
        tensor: &'t StagedTensor,
        leaf: usize,
    },
    Gap,
}

/// **Every leaf of every tensor of `unit`, compared with the manifest and copied into `slot`, and
/// every byte of it that is no tensor's zeroed** — out of `bytes`, the unit as read, on up to
/// [`MAX_VERIFY_THREADS`] threads, each owning disjoint pieces of the slot. The first leaf that
/// does not match, in the layer's order, is the refusal.
pub fn stage_into(unit: &DiskUnit, bytes: &[u8], slot: &mut [u8]) -> io::Result<()> {
    if bytes.len() != slot.len() {
        return Err(io::Error::other(
            "a staged layer and its slot differ in length",
        ));
    }
    stage(unit, Some(bytes), slot)
}

/// **[`stage_into`] for a unit read straight into its slot** (a slot the reader can address, as a
/// one-memory device's is): every leaf of `slot` is compared with the manifest where it lies and
/// every byte that is no tensor's is zeroed, with no second buffer of the layer. Until this
/// answers `Ok` the slot holds unchecked bytes, so the caller names it for the device only after;
/// **a refusal leaves the slot all zeros**, so no byte of a layer that did not match stays in it.
///
/// # Errors
/// As [`stage_into`]: the first leaf that does not match, in the layer's order.
pub fn stage_in_place(unit: &DiskUnit, slot: &mut [u8]) -> io::Result<()> {
    let staged = stage(unit, None, slot);
    if staged.is_err() {
        slot.fill(0);
    }
    staged
}

/// The check behind [`stage_into`] (`bytes` the unit as read, copied leaf by leaf) and
/// [`stage_in_place`] (`None`: the slot holds the unit already).
fn stage(unit: &DiskUnit, bytes: Option<&[u8]>, slot: &mut [u8]) -> io::Result<()> {
    let slot_length = slot.len();
    let leaf_bytes = usize::try_from(tenta_execution_artifact::TREE_CHUNK_BYTES)
        .map_err(|_| io::Error::other("a leaf past a word"))?;
    // The layer, cut into pieces in order: every tensor's leaves, and the gaps between them.
    let mut tensors: Vec<&StagedTensor> = unit.tensors.iter().collect();
    tensors.sort_unstable_by_key(|tensor| tensor.offset);
    let mut cuts: Vec<(usize, usize, Piece<'_>)> = Vec::new();
    let mut at = 0_usize;
    for tensor in tensors {
        let from = usize::try_from(tensor.offset - unit.start)
            .map_err(|_| io::Error::other("a tensor offset past a word"))?;
        let length = usize::try_from(tensor.length)
            .map_err(|_| io::Error::other("a tensor length past a word"))?;
        if from < at || from + length > slot_length {
            return Err(io::Error::other(format!(
                "tensor {} overlaps another or runs past its streamed layer",
                tensor.name
            )));
        }
        if from > at {
            cuts.push((at, from, Piece::Gap));
        }
        let leaves = length.div_ceil(leaf_bytes);
        if leaves != tensor.leaves.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                StagedLeafMismatch {
                    tensor: tensor.name.clone(),
                    leaf: leaves.min(tensor.leaves.len()) as u64,
                },
            ));
        }
        for leaf in 0..leaves {
            let start = from + leaf * leaf_bytes;
            cuts.push((
                start,
                (start + leaf_bytes).min(from + length),
                Piece::Leaf { tensor, leaf },
            ));
        }
        at = from + length;
    }
    if at < slot_length {
        cuts.push((at, slot_length, Piece::Gap));
    }
    // The slot, split along the same cuts, so each piece owns its part.
    let mut work = Vec::with_capacity(cuts.len());
    let mut rest = slot;
    let mut cursor = 0;
    for (from, to, piece) in cuts {
        let (head, tail) = rest.split_at_mut(to - cursor);
        let part = head.get_mut(from - cursor..).unwrap_or_default();
        work.push((from, to, piece, part));
        rest = tail;
        cursor = to;
    }
    let threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .clamp(1, MAX_VERIFY_THREADS);
    let mut lanes: Vec<Vec<_>> = (0..threads).map(|_| Vec::new()).collect();
    for (index, item) in work.into_iter().enumerate() {
        if let Some(lane) = lanes.get_mut(index % threads) {
            lane.push((index, item));
        }
    }
    let mismatches: Vec<(usize, StagedLeafMismatch)> = std::thread::scope(|scope| {
        let workers: Vec<_> = lanes
            .into_iter()
            .map(|lane| {
                scope.spawn(move || {
                    let mut found = Vec::new();
                    for (index, (from, to, piece, part)) in lane {
                        match piece {
                            Piece::Gap => part.fill(0),
                            Piece::Leaf { tensor, leaf } => {
                                let source =
                                    bytes.map(|bytes| bytes.get(from..to).unwrap_or_default());
                                let digest: [u8; 32] = <sha2::Sha256 as sha2::Digest>::digest(
                                    source.unwrap_or(&*part),
                                )
                                .into();
                                if tensor.leaves.get(leaf) == Some(&digest) {
                                    if let Some(source) = source {
                                        part.copy_from_slice(source);
                                    }
                                } else {
                                    found.push((
                                        index,
                                        StagedLeafMismatch {
                                            tensor: tensor.name.clone(),
                                            leaf: leaf as u64,
                                        },
                                    ));
                                }
                            }
                        }
                    }
                    found
                })
            })
            .collect();
        // **A lane that panicked is a refusal, never an empty list of mismatches**: its pieces
        // were neither verified nor copied, so the slot must not be named for the card.
        workers
            .into_iter()
            .map(|worker| worker.join().map_err(|_| ()))
            .collect::<Result<Vec<_>, ()>>()
            .map(|found| found.into_iter().flatten().collect())
    })
    .map_err(|()| io::Error::other("a staging lane panicked before its pieces were verified"))?;
    match mismatches.into_iter().min_by_key(|(index, _)| *index) {
        Some((_, mismatch)) => Err(io::Error::new(io::ErrorKind::InvalidData, mismatch)),
        None => Ok(()),
    }
}
