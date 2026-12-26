// =============================================================================
// File: whisper_ggml.rs
// Description: Original bounded Whisper GGML source construction: the actual input, every partial field and the whole outcome stay with one owner (ADR-0012 amendment of 2026-10-08).
// Example: WhisperGgmlConstruction::holding(WhisperGgmlInput::Path { path }, WhisperGgmlLimits::default())
// =============================================================================

//! **One container, read in the order the original loader reads it, and never detached.** The caller
//! moves its actual path or reader and its limits into a [`WhisperGgmlConstruction`] before any file,
//! IO, hashing or allocation effect; [`WhisperGgmlConstruction::read`] then runs the whole grammar
//! once. A completed read and an interrupted one retain the same owner: the input, the first cause
//! (a typed refusal, the original IO error, the allocator's refusal or the original boxed panic),
//! the partial fields, the consumed watermark, the completed declarations and the budget and hash
//! progress. Diagnostics borrow these; nothing is extracted, copied or replaced by a digest.
//!
//! The grammar, little-endian throughout:
//!
//! 1. magic `0x67676d6c`, eleven signed 32-bit hyperparameters;
//! 2. the mel table: two signed dimensions, then that many original `f32` coefficients;
//! 3. the vocabulary: a signed count, then per entry an unsigned length and its **bytes** (not
//!    necessarily UTF-8, possibly empty);
//! 4. tensor frames until exact end of file: rank, name length and storage type as signed 32-bit
//!    integers, `rank` signed dimensions, the name, and the payload straight after it. Storage types
//!    0 (`F32`) and 1 (`F16`) are admitted one tensor at a time; any other refuses before its
//!    payload is consumed or its declaration is published.
//!
//! End of file is legal only between complete tensors and only where the admitted length says so.

use crate::RetainedPanicView;
use sha2::{Digest, Sha256};
use std::any::Any;
use std::collections::TryReserveError;
use std::fmt;
use std::fs::{File, Metadata};
use std::io::{self, Read};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use tenta_execution_artifact::LeafStream;

/// The little-endian magic of the original container.
pub const WHISPER_GGML_MAGIC: u32 = 0x6767_6d6c;

/// Most dimensions a tensor frame carries here; [`WhisperGgmlLimits::rank`] cannot raise it.
const MAX_RANK: usize = 4;
/// Hyperparameters of the original header.
const HYPERPARAMETERS: usize = 11;

/// What the caller hands over: the input the construction owns from then on.
pub enum WhisperGgmlInput<R: Read> {
    /// A reader and the length the caller admits for it. The length bounds admission; the actual
    /// reads and the actual end of file stay authoritative.
    Reader { reader: R, file_len: u64 },
    /// A path the construction opens itself, taking the length from the file's own metadata.
    Path { path: PathBuf },
}

/// The bounds of one read. They are source-reader limits, not a grant of memory to a model load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhisperGgmlLimits {
    /// Source bytes admitted.
    pub source_bytes: u64,
    /// Tensors admitted.
    pub tensors: u64,
    /// Dimensions a tensor may carry (at most four).
    pub rank: u32,
    /// Bytes of one tensor name or vocabulary entry.
    pub string_bytes: u64,
    /// Retained framing, mel, vocabulary and name bytes, collection capacity included, and the
    /// streaming buffer.
    pub retained_bytes: u64,
    /// The streaming buffer: payloads are hashed through it and never copied whole.
    pub buffer_bytes: usize,
}

impl Default for WhisperGgmlLimits {
    fn default() -> Self {
        Self {
            source_bytes: 8 * 1024 * 1024 * 1024,
            tensors: 65_536,
            rank: 4,
            string_bytes: 1024 * 1024,
            retained_bytes: 64 * 1024 * 1024,
            buffer_bytes: 8_192,
        }
    }
}

/// A typed refusal of the container's grammar or of a limit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WhisperGgmlError {
    BadMagic(u32),
    /// A hyperparameter that must be positive is not.
    InvalidHyperparameter {
        index: usize,
        value: i32,
    },
    /// A state width that its head count does not divide.
    HeadDivisibility {
        state_width: i32,
        heads: i32,
    },
    /// A file type outside the initial profile (0 and 1).
    UnsupportedFileType(i32),
    InvalidMel {
        rows: i32,
        columns: i32,
    },
    InvalidVocabularyCount(i32),
    InvalidRank {
        tensor: u64,
        rank: i32,
    },
    InvalidNameLength {
        tensor: u64,
        length: i32,
    },
    InvalidDimension {
        tensor: u64,
        axis: usize,
        value: i32,
    },
    UnsupportedTensorType {
        tensor: u64,
        code: i32,
    },
    /// A tensor name that is empty is refused as a length; this is one that is not UTF-8 or has a NUL.
    InvalidTensorName {
        tensor: u64,
    },
    DuplicateTensorName {
        tensor: u64,
    },
    /// A limit, by name, with what was asked and what was allowed.
    LimitExceeded {
        what: &'static str,
        requested: u64,
        limit: u64,
    },
    /// A checked product or sum that does not fit.
    Overflow(&'static str),
    /// A frame, entry or payload that would run past the admitted length, refused before it is read
    /// or allocated.
    PastAdmittedLength {
        section: &'static str,
        needed: u64,
        remaining: u64,
    },
    /// The reader ended before the admitted length did.
    Truncated {
        section: &'static str,
        consumed: u64,
        admitted: u64,
    },
    /// The reader still had bytes where the admitted length ended.
    BeyondAdmittedLength {
        admitted: u64,
    },
}

impl fmt::Display for WhisperGgmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Whisper GGML source refused: {self:?}")
    }
}

impl std::error::Error for WhisperGgmlError {}

/// Where a read stopped, without the cause: the cause is borrowed through
/// [`WhisperGgmlConstruction::refusal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhisperGgmlInterrupted {
    /// A typed refusal, an IO error or an allocation refusal.
    Source,
    /// A panic out of the reader, retained whole.
    Panic,
    /// The read was entered again; nothing was done.
    Reentry,
}

/// A borrowed view of the first cause.
pub enum WhisperGgmlRefusalView<'a> {
    Format(&'a WhisperGgmlError),
    Io(&'a io::Error),
    Allocation(&'a TryReserveError),
    Panic(RetainedPanicView<'a>),
}

impl fmt::Debug for WhisperGgmlRefusalView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(error) => fmt::Debug::fmt(error, f),
            Self::Io(error) => f.debug_tuple("Io").field(error).finish(),
            Self::Allocation(error) => f.debug_tuple("Allocation").field(error).finish(),
            Self::Panic(_) => f.write_str("Panic"),
        }
    }
}

/// The original eleven hyperparameters, as signed integers in their original order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhisperHyperparameters {
    pub vocabulary: i32,
    pub audio_context: i32,
    pub audio_state: i32,
    pub audio_heads: i32,
    pub audio_layers: i32,
    pub text_context: i32,
    pub text_state: i32,
    pub text_heads: i32,
    pub text_layers: i32,
    pub mel_bands: i32,
    /// The original file-type word: the file type, plus 1000 times the quantization version.
    pub file_type_word: i32,
}

impl WhisperHyperparameters {
    /// The file type alone.
    #[must_use]
    pub const fn file_type(&self) -> i32 {
        self.file_type_word % 1000
    }

    /// The quantization-version component of the file-type word.
    #[must_use]
    pub const fn quantization_version(&self) -> i32 {
        self.file_type_word / 1000
    }
}

/// A span of the original source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhisperSpan {
    pub offset: u64,
    pub bytes: u64,
}

/// The mel table with its exact coefficient bytes.
#[derive(Debug)]
pub struct WhisperMel {
    pub rows: i32,
    pub columns: i32,
    /// The coefficients' span in the source.
    pub payload: WhisperSpan,
    /// Its digest as a source tensor's (`tentaforge-model-source`/2).
    pub payload_digest: [u8; 32],
    /// The original `f32` little-endian bytes, unmodified.
    pub coefficients: Vec<u8>,
}

/// The ordered byte vocabulary, in original token-id order.
#[derive(Debug)]
pub struct WhisperVocabulary {
    /// The stored count (independent of the declared vocabulary size).
    pub count: i32,
    /// The count, every length and every entry's bytes.
    pub framing: WhisperSpan,
    pub framing_sha256: Option<[u8; 32]>,
    /// Bytes of entries so far.
    pub token_bytes: u64,
    /// Original byte strings: empty and non-UTF-8 entries are kept as they are.
    pub entries: Vec<Vec<u8>>,
}

/// A tensor storage type admitted by the initial profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhisperStorageType {
    F32,
    F16,
}

impl WhisperStorageType {
    /// The original type code.
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
        }
    }

    const fn element_bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

/// One complete tensor declaration: a frame, its payload span and the payload's digest.
#[derive(Debug)]
pub struct WhisperTensor {
    pub name: String,
    pub rank: usize,
    /// Original signed dimensions in storage order; the first `rank` are meaningful.
    dimensions: [i32; MAX_RANK],
    pub storage: WhisperStorageType,
    pub frame_offset: u64,
    pub payload: WhisperSpan,
    /// Its digest as a source tensor's (`tentaforge-model-source`/2).
    pub payload_digest: [u8; 32],
}

impl WhisperTensor {
    /// The dimensions as stored, never transposed or flattened.
    #[must_use]
    pub fn dimensions(&self) -> &[i32] {
        &self.dimensions[..self.rank]
    }
}

/// The tensor whose frame has begun and whose payload has not finished.
#[derive(Debug)]
pub struct WhisperPartialTensor {
    pub index: u64,
    pub frame_offset: u64,
    pub rank: usize,
    pub storage: Option<WhisperStorageType>,
    pub name_bytes: Vec<u8>,
    pub payload: Option<WhisperSpan>,
    /// Payload bytes hashed so far.
    pub hashed: u64,
}

/// Everything the read has retained: partial while interrupted, whole when complete.
#[derive(Debug, Default)]
pub struct WhisperGgmlSource {
    hyperparameters: Option<WhisperHyperparameters>,
    mel: Option<WhisperMel>,
    vocabulary: Option<WhisperVocabulary>,
    tensors: Vec<WhisperTensor>,
    /// Indices into `tensors`, ordered by name, for the uniqueness check.
    by_name: Vec<usize>,
    current: Option<WhisperPartialTensor>,
    consumed: u64,
    whole_sha256: Option<[u8; 32]>,
    retained: u64,
}

impl WhisperGgmlSource {
    #[must_use]
    pub const fn hyperparameters(&self) -> Option<&WhisperHyperparameters> {
        self.hyperparameters.as_ref()
    }

    #[must_use]
    pub const fn mel(&self) -> Option<&WhisperMel> {
        self.mel.as_ref()
    }

    #[must_use]
    pub const fn vocabulary(&self) -> Option<&WhisperVocabulary> {
        self.vocabulary.as_ref()
    }

    /// The complete tensors, in file order.
    #[must_use]
    pub fn tensors(&self) -> &[WhisperTensor] {
        &self.tensors
    }

    /// The tensor being read when the read stopped, if any.
    #[must_use]
    pub const fn partial_tensor(&self) -> Option<&WhisperPartialTensor> {
        self.current.as_ref()
    }

    /// Source bytes consumed and hashed so far.
    #[must_use]
    pub const fn consumed(&self) -> u64 {
        self.consumed
    }

    /// The whole source's SHA-256, once the read completed.
    #[must_use]
    pub const fn whole_sha256(&self) -> Option<[u8; 32]> {
        self.whole_sha256
    }

    /// Bytes charged against the retained-bytes limit so far; it never resets.
    #[must_use]
    pub const fn retained_bytes(&self) -> u64 {
        self.retained
    }
}

struct PathInput {
    path: PathBuf,
    file: Option<File>,
    metadata: Option<Metadata>,
    file_len: Option<u64>,
}

#[allow(
    clippy::large_enum_variant,
    reason = "The whole original input stays inline in its owner; boxing it would add an allocation outside the retained-bytes accounting"
)]
enum OriginalInput<R> {
    Reader { reader: R, file_len: u64 },
    Path(PathInput),
}

enum Cause {
    Format(WhisperGgmlError),
    Io(io::Error),
    Allocation(TryReserveError),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Initial,
    Entered,
    Complete,
}

/// The original input and every part of its reading, in one owner.
pub struct WhisperGgmlConstruction<R: Read> {
    input: OriginalInput<R>,
    limits: WhisperGgmlLimits,
    phase: Phase,
    interrupted: Option<WhisperGgmlInterrupted>,
    cause: Option<Cause>,
    panic: Option<Box<dyn Any + Send>>,
    /// The first interrupted read the reader reported and the read retried over.
    transient: Option<io::Error>,
    reentries: u32,
    buffer: Vec<u8>,
    whole: Sha256,
    tap: Option<Sha256>,
    /// The leaves of the payload being read.
    payload: Option<LeafStream>,
    source: WhisperGgmlSource,
}

/// A complete read: the same owner, with its input.
pub struct WhisperGgmlReady<R: Read> {
    original: WhisperGgmlConstruction<R>,
}

/// The whole outcome of a read, with the same owner either way.
pub enum WhisperGgmlOutcome<R: Read> {
    Ready(WhisperGgmlReady<R>),
    Interrupted(WhisperGgmlConstruction<R>),
}

type Step<T> = Result<T, Cause>;

impl From<WhisperGgmlError> for Cause {
    fn from(error: WhisperGgmlError) -> Self {
        Self::Format(error)
    }
}

impl From<TryReserveError> for Cause {
    fn from(error: TryReserveError) -> Self {
        Self::Allocation(error)
    }
}

impl<R: Read> WhisperGgmlConstruction<R> {
    /// Takes the input and the limits. Nothing is opened, read, hashed or allocated here.
    pub fn holding(input: WhisperGgmlInput<R>, limits: WhisperGgmlLimits) -> Self {
        let input = match input {
            WhisperGgmlInput::Reader { reader, file_len } => {
                OriginalInput::Reader { reader, file_len }
            }
            WhisperGgmlInput::Path { path } => OriginalInput::Path(PathInput {
                path,
                file: None,
                metadata: None,
                file_len: None,
            }),
        };
        Self {
            input,
            limits,
            phase: Phase::Initial,
            interrupted: None,
            cause: None,
            panic: None,
            transient: None,
            reentries: 0,
            buffer: Vec::new(),
            whole: Sha256::new(),
            tap: None,
            payload: None,
            source: WhisperGgmlSource::default(),
        }
    }

    /// **Reads the whole container once.** A second call does nothing and answers
    /// [`WhisperGgmlInterrupted::Reentry`]: it does not reopen, reread, reset the accounting or
    /// publish a new result.
    ///
    /// # Errors
    ///
    /// The first cause stopped the read; [`Self::refusal`] borrows it and [`Self::source`] what was
    /// retained before it.
    pub fn read(&mut self) -> Result<(), WhisperGgmlInterrupted> {
        if self.phase != Phase::Initial {
            self.reentries = self.reentries.saturating_add(1);
            return Err(WhisperGgmlInterrupted::Reentry);
        }
        self.phase = Phase::Entered;
        let outcome = catch_unwind(AssertUnwindSafe(|| self.run()));
        match outcome {
            Ok(Ok(())) => {
                self.phase = Phase::Complete;
                Ok(())
            }
            Ok(Err(cause)) => {
                self.cause = Some(cause);
                self.interrupted = Some(WhisperGgmlInterrupted::Source);
                Err(WhisperGgmlInterrupted::Source)
            }
            Err(payload) => {
                self.panic = Some(payload);
                self.interrupted = Some(WhisperGgmlInterrupted::Panic);
                Err(WhisperGgmlInterrupted::Panic)
            }
        }
    }

    /// Whether the read completed without a cause.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.phase == Phase::Complete && self.interrupted.is_none()
    }

    /// What was retained, partial or whole.
    #[must_use]
    pub const fn source(&self) -> &WhisperGgmlSource {
        &self.source
    }

    /// The first cause, borrowed.
    #[must_use]
    pub fn refusal(&self) -> Option<WhisperGgmlRefusalView<'_>> {
        if let Some(payload) = self.panic.as_deref() {
            return Some(WhisperGgmlRefusalView::Panic(RetainedPanicView::new(
                payload,
            )));
        }
        match self.cause.as_ref()? {
            Cause::Format(error) => Some(WhisperGgmlRefusalView::Format(error)),
            Cause::Io(error) => Some(WhisperGgmlRefusalView::Io(error)),
            Cause::Allocation(error) => Some(WhisperGgmlRefusalView::Allocation(error)),
        }
    }

    /// The first interrupted read the reader reported, which the read retried over.
    #[must_use]
    pub const fn transient_io(&self) -> Option<&io::Error> {
        self.transient.as_ref()
    }

    /// How many times the read was entered again after its first entry.
    #[must_use]
    pub const fn reentries(&self) -> u32 {
        self.reentries
    }

    /// The original reader, when the input is one.
    #[must_use]
    pub const fn original_reader(&self) -> Option<&R> {
        match &self.input {
            OriginalInput::Reader { reader, .. } => Some(reader),
            OriginalInput::Path(_) => None,
        }
    }

    /// The original path, when the input is one.
    #[must_use]
    pub fn original_path(&self) -> Option<&std::path::Path> {
        match &self.input {
            OriginalInput::Reader { .. } => None,
            OriginalInput::Path(input) => Some(&input.path),
        }
    }

    /// The opened original file, when the input is a path and it has been opened.
    #[must_use]
    pub const fn original_file(&self) -> Option<&File> {
        match &self.input {
            OriginalInput::Reader { .. } => None,
            OriginalInput::Path(input) => input.file.as_ref(),
        }
    }

    /// The length the read admitted, once known.
    #[must_use]
    pub const fn admitted_len(&self) -> Option<u64> {
        match &self.input {
            OriginalInput::Reader { file_len, .. } => Some(*file_len),
            OriginalInput::Path(input) => input.file_len,
        }
    }

    /// The same owner as a whole outcome: ready when it completed, interrupted otherwise.
    #[must_use]
    pub fn into_ready(self) -> WhisperGgmlOutcome<R> {
        if self.is_complete() {
            WhisperGgmlOutcome::Ready(WhisperGgmlReady { original: self })
        } else {
            WhisperGgmlOutcome::Interrupted(self)
        }
    }
}

impl<R: Read> WhisperGgmlReady<R> {
    #[must_use]
    pub const fn source(&self) -> &WhisperGgmlSource {
        &self.original.source
    }

    #[must_use]
    pub const fn original_reader(&self) -> Option<&R> {
        self.original.original_reader()
    }

    #[must_use]
    pub fn original_path(&self) -> Option<&std::path::Path> {
        self.original.original_path()
    }

    #[must_use]
    pub const fn original_file(&self) -> Option<&File> {
        self.original.original_file()
    }

    #[must_use]
    pub const fn transient_io(&self) -> Option<&io::Error> {
        self.original.transient_io()
    }
}

impl<R: Read> WhisperGgmlOutcome<R> {
    #[must_use]
    pub const fn source(&self) -> &WhisperGgmlSource {
        match self {
            Self::Ready(ready) => ready.source(),
            Self::Interrupted(construction) => construction.source(),
        }
    }

    #[must_use]
    pub fn refusal(&self) -> Option<WhisperGgmlRefusalView<'_>> {
        match self {
            Self::Ready(_) => None,
            Self::Interrupted(construction) => construction.refusal(),
        }
    }
}

/// What a fixed little-endian field is read as.
fn le_i32(bytes: [u8; 4]) -> i32 {
    i32::from_le_bytes(bytes)
}

impl<R: Read> WhisperGgmlConstruction<R> {
    fn limit_error(what: &'static str, requested: u64, limit: u64) -> Cause {
        Cause::Format(WhisperGgmlError::LimitExceeded {
            what,
            requested,
            limit,
        })
    }

    /// Charges `bytes` against the retained-bytes limit before they are allocated. The charge never
    /// resets, so a refusal leaves exactly what was spent.
    fn charge(&mut self, bytes: u64) -> Step<()> {
        let total = self
            .source
            .retained
            .checked_add(bytes)
            .ok_or(WhisperGgmlError::Overflow("retained bytes"))?;
        if total > self.limits.retained_bytes {
            return Err(Self::limit_error(
                "retained bytes",
                total,
                self.limits.retained_bytes,
            ));
        }
        self.source.retained = total;
        Ok(())
    }

    /// Opens a path input and learns its length; checks the admitted length against the limit.
    fn admit(&mut self) -> Step<u64> {
        let file_len = match &mut self.input {
            OriginalInput::Reader { file_len, .. } => *file_len,
            OriginalInput::Path(input) => {
                let file = File::open(&input.path).map_err(Cause::Io)?;
                input.file = Some(file);
                let metadata = input
                    .file
                    .as_ref()
                    .map(File::metadata)
                    .transpose()
                    .map_err(Cause::Io)?;
                let len = metadata.as_ref().map(Metadata::len).unwrap_or_default();
                input.metadata = metadata;
                input.file_len = Some(len);
                len
            }
        };
        if file_len > self.limits.source_bytes {
            return Err(Self::limit_error(
                "source bytes",
                file_len,
                self.limits.source_bytes,
            ));
        }
        Ok(file_len)
    }

    fn input_read(&mut self, count: usize) -> io::Result<usize> {
        let destination = &mut self.buffer[..count];
        match &mut self.input {
            OriginalInput::Reader { reader, .. } => reader.read(destination),
            OriginalInput::Path(input) => match input.file.as_ref() {
                Some(mut file) => file.read(destination),
                None => Err(io::Error::other("the original file is not open")),
            },
        }
    }

    /// Reads up to `want` bytes (at most the buffer) into the buffer, retrying an interrupted read
    /// and keeping its first cause. Everything read is hashed into the whole digest and, when a
    /// section is being tapped, into that section's digest. Answers 0 only at the reader's end.
    fn chunk(&mut self, want: usize) -> Step<usize> {
        let count = want.min(self.buffer.len());
        let got = loop {
            match self.input_read(count) {
                Ok(got) => break got,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                    if self.transient.is_none() {
                        self.transient = Some(error);
                    }
                }
                Err(error) => return Err(Cause::Io(error)),
            }
        };
        if got > count {
            return Err(Cause::Io(io::Error::other(
                "a reader reported more bytes than the buffer holds",
            )));
        }
        let bytes = &self.buffer[..got];
        if let Some(tap) = self.tap.as_mut() {
            tap.update(bytes);
        }
        match self.payload.as_mut() {
            // A payload is hashed twice, into the whole digest and its own: the two digests are
            // independent, so a large chunk feeds them on two threads.
            Some(payload) if got >= 256 * 1024 => {
                let whole = &mut self.whole;
                std::thread::scope(|scope| {
                    scope.spawn(|| payload.update(bytes));
                    whole.update(bytes);
                });
            }
            Some(payload) => {
                self.whole.update(bytes);
                payload.update(bytes);
            }
            None => self.whole.update(bytes),
        }
        self.source.consumed += got as u64;
        Ok(got)
    }

    /// The digest of the payload of `bytes` bytes that was just read.
    fn payload_digest(&mut self, bytes: u64) -> Step<[u8; 32]> {
        let leaves = self.payload.take().unwrap_or_default().finish();
        tenta_execution_artifact::source_tree_digest(bytes, &leaves)
            .map_err(|_| WhisperGgmlError::Overflow("payload digest").into())
    }

    fn remaining(&self, admitted: u64) -> u64 {
        admitted.saturating_sub(self.source.consumed)
    }

    /// Refuses a read of `needed` bytes that would run past the admitted length.
    fn require(&self, admitted: u64, section: &'static str, needed: u64) -> Step<()> {
        let remaining = self.remaining(admitted);
        if needed > remaining {
            return Err(WhisperGgmlError::PastAdmittedLength {
                section,
                needed,
                remaining,
            }
            .into());
        }
        Ok(())
    }

    fn truncated(&self, admitted: u64, section: &'static str) -> Cause {
        WhisperGgmlError::Truncated {
            section,
            consumed: self.source.consumed,
            admitted,
        }
        .into()
    }

    /// Reads exactly `N` bytes (`N` at most the buffer).
    fn fixed<const N: usize>(&mut self, admitted: u64, section: &'static str) -> Step<[u8; N]> {
        self.require(admitted, section, N as u64)?;
        let mut out = [0_u8; N];
        let mut have = 0;
        while have < N {
            let got = self.chunk(N - have)?;
            if got == 0 {
                return Err(self.truncated(admitted, section));
            }
            out[have..have + got].copy_from_slice(&self.buffer[..got]);
            have += got;
        }
        Ok(out)
    }

    /// Reads `len` bytes into `target`, whose capacity the caller already reserved and charged.
    fn append(
        &mut self,
        admitted: u64,
        section: &'static str,
        target: &mut Vec<u8>,
        len: u64,
    ) -> Step<()> {
        self.require(admitted, section, len)?;
        let mut left = len;
        while left > 0 {
            let want = usize::try_from(left).unwrap_or(usize::MAX);
            let got = self.chunk(want)?;
            if got == 0 {
                return Err(self.truncated(admitted, section));
            }
            target.extend_from_slice(&self.buffer[..got]);
            left -= got as u64;
        }
        Ok(())
    }

    /// Reads `len` payload bytes through the buffer, hashing them and keeping none.
    fn stream(&mut self, admitted: u64, section: &'static str, len: u64) -> Step<()> {
        self.require(admitted, section, len)?;
        let mut left = len;
        while left > 0 {
            let want = usize::try_from(left).unwrap_or(usize::MAX);
            let got = self.chunk(want)?;
            if got == 0 {
                return Err(self.truncated(admitted, section));
            }
            left -= got as u64;
            if let Some(current) = self.source.current.as_mut() {
                current.hashed += got as u64;
            }
        }
        Ok(())
    }

    fn reserve_bytes(&mut self, len: u64) -> Step<Vec<u8>> {
        self.charge(len)?;
        let len = usize::try_from(len).map_err(|_| WhisperGgmlError::Overflow("byte count"))?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len)?;
        Ok(bytes)
    }

    fn run(&mut self) -> Step<()> {
        let admitted = self.admit()?;
        // The streaming buffer is part of the retained bound and is allocated through the allocator's
        // fallible road.
        let capacity = self.limits.buffer_bytes.max(16);
        self.charge(capacity as u64)?;
        let mut buffer = Vec::new();
        buffer.try_reserve_exact(capacity)?;
        buffer.resize(capacity, 0);
        self.buffer = buffer;
        self.header(admitted)?;
        self.mel(admitted)?;
        self.vocabulary(admitted)?;
        self.tensors(admitted)?;
        let whole = self.whole.clone().finalize();
        self.source.whole_sha256 = Some(whole.into());
        Ok(())
    }

    fn header(&mut self, admitted: u64) -> Step<()> {
        let magic = u32::from_le_bytes(self.fixed::<4>(admitted, "magic")?);
        if magic != WHISPER_GGML_MAGIC {
            return Err(WhisperGgmlError::BadMagic(magic).into());
        }
        let mut words = [0_i32; HYPERPARAMETERS];
        for word in &mut words {
            *word = le_i32(self.fixed::<4>(admitted, "hyperparameters")?);
        }
        // Every geometry field is positive; the file-type word may be zero.
        for (index, value) in words.iter().enumerate().take(HYPERPARAMETERS - 1) {
            if *value <= 0 {
                return Err(WhisperGgmlError::InvalidHyperparameter {
                    index,
                    value: *value,
                }
                .into());
            }
        }
        let [
            vocabulary,
            audio_context,
            audio_state,
            audio_heads,
            audio_layers,
            text_context,
            text_state,
            text_heads,
            text_layers,
            mel_bands,
            file_type_word,
        ] = words;
        for (state_width, heads) in [(audio_state, audio_heads), (text_state, text_heads)] {
            if state_width % heads != 0 {
                return Err(WhisperGgmlError::HeadDivisibility { state_width, heads }.into());
            }
        }
        let hyperparameters = WhisperHyperparameters {
            vocabulary,
            audio_context,
            audio_state,
            audio_heads,
            audio_layers,
            text_context,
            text_state,
            text_heads,
            text_layers,
            mel_bands,
            file_type_word,
        };
        if file_type_word < 0 || !matches!(hyperparameters.file_type(), 0 | 1) {
            return Err(WhisperGgmlError::UnsupportedFileType(file_type_word).into());
        }
        self.source.hyperparameters = Some(hyperparameters);
        Ok(())
    }

    fn mel(&mut self, admitted: u64) -> Step<()> {
        let rows = le_i32(self.fixed::<4>(admitted, "mel dimensions")?);
        let columns = le_i32(self.fixed::<4>(admitted, "mel dimensions")?);
        if rows <= 0 || columns <= 0 {
            return Err(WhisperGgmlError::InvalidMel { rows, columns }.into());
        }
        let bytes = u64::from(rows.unsigned_abs())
            .checked_mul(u64::from(columns.unsigned_abs()))
            .and_then(|elements| elements.checked_mul(4))
            .ok_or(WhisperGgmlError::Overflow("mel bytes"))?;
        self.require(admitted, "mel coefficients", bytes)?;
        let mut coefficients = self.reserve_bytes(bytes)?;
        let offset = self.source.consumed;
        self.payload = Some(LeafStream::default());
        let result = self.append(admitted, "mel coefficients", &mut coefficients, bytes);
        let digest = self.payload_digest(bytes);
        result?;
        let digest = digest?;
        self.source.mel = Some(WhisperMel {
            rows,
            columns,
            payload: WhisperSpan { offset, bytes },
            payload_digest: digest,
            coefficients,
        });
        Ok(())
    }

    fn vocabulary(&mut self, admitted: u64) -> Step<()> {
        let framing_offset = self.source.consumed;
        self.tap = Some(Sha256::new());
        let result = self.vocabulary_framing(admitted, framing_offset);
        let digest = self.tap.take().map(|tap| tap.finalize());
        result?;
        if let Some(vocabulary) = self.source.vocabulary.as_mut() {
            vocabulary.framing.bytes = self.source.consumed - framing_offset;
            vocabulary.framing_sha256 = digest.map(Into::into);
        }
        Ok(())
    }

    fn vocabulary_framing(&mut self, admitted: u64, framing_offset: u64) -> Step<()> {
        let count = le_i32(self.fixed::<4>(admitted, "vocabulary count")?);
        if count < 0 {
            return Err(WhisperGgmlError::InvalidVocabularyCount(count).into());
        }
        let entries = u64::from(count.unsigned_abs());
        // Each entry is at least its own length word.
        self.require(admitted, "vocabulary", entries.saturating_mul(4))?;
        let outer = entries
            .checked_mul(std::mem::size_of::<Vec<u8>>() as u64)
            .ok_or(WhisperGgmlError::Overflow("vocabulary table"))?;
        self.charge(outer)?;
        let mut table: Vec<Vec<u8>> = Vec::new();
        table.try_reserve_exact(
            usize::try_from(entries)
                .map_err(|_| WhisperGgmlError::Overflow("vocabulary entries"))?,
        )?;
        self.source.vocabulary = Some(WhisperVocabulary {
            count,
            framing: WhisperSpan {
                offset: framing_offset,
                bytes: 0,
            },
            framing_sha256: None,
            token_bytes: 0,
            entries: table,
        });
        for _ in 0..entries {
            let length = u64::from(u32::from_le_bytes(
                self.fixed::<4>(admitted, "vocabulary entry length")?,
            ));
            if length > self.limits.string_bytes {
                return Err(Self::limit_error(
                    "vocabulary entry bytes",
                    length,
                    self.limits.string_bytes,
                ));
            }
            let mut entry = self.reserve_bytes(length)?;
            self.append(admitted, "vocabulary entry", &mut entry, length)?;
            if let Some(vocabulary) = self.source.vocabulary.as_mut() {
                vocabulary.token_bytes += length;
                vocabulary.entries.push(entry);
            }
        }
        Ok(())
    }

    fn tensors(&mut self, admitted: u64) -> Step<()> {
        loop {
            if self.source.consumed == admitted {
                // The admitted length ends here; the reader must too.
                let got = self.chunk_probe()?;
                if got != 0 {
                    return Err(WhisperGgmlError::BeyondAdmittedLength { admitted }.into());
                }
                return Ok(());
            }
            self.tensor(admitted)?;
        }
    }

    /// Reads one byte beyond the admitted end without keeping it in any digest, to learn whether the
    /// reader has more than it was admitted to have.
    fn chunk_probe(&mut self) -> Step<usize> {
        loop {
            match self.input_read(1) {
                Ok(got) => return Ok(got),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                    if self.transient.is_none() {
                        self.transient = Some(error);
                    }
                }
                Err(error) => return Err(Cause::Io(error)),
            }
        }
    }

    fn tensor(&mut self, admitted: u64) -> Step<()> {
        let index = self.source.tensors.len() as u64;
        let frame_offset = self.source.consumed;
        if index >= self.limits.tensors {
            return Err(Self::limit_error("tensors", index + 1, self.limits.tensors));
        }
        let rank = le_i32(self.fixed::<4>(admitted, "tensor frame")?);
        let name_length = le_i32(self.fixed::<4>(admitted, "tensor frame")?);
        let code = le_i32(self.fixed::<4>(admitted, "tensor frame")?);
        let rank_limit = self.limits.rank.min(MAX_RANK as u32);
        if rank < 1 || rank.unsigned_abs() > rank_limit {
            return Err(WhisperGgmlError::InvalidRank {
                tensor: index,
                rank,
            }
            .into());
        }
        let rank = rank.unsigned_abs() as usize;
        if name_length < 1 {
            return Err(WhisperGgmlError::InvalidNameLength {
                tensor: index,
                length: name_length,
            }
            .into());
        }
        let name_bytes = u64::from(name_length.unsigned_abs());
        if name_bytes > self.limits.string_bytes {
            return Err(Self::limit_error(
                "tensor name bytes",
                name_bytes,
                self.limits.string_bytes,
            ));
        }
        self.source.current = Some(WhisperPartialTensor {
            index,
            frame_offset,
            rank,
            storage: None,
            name_bytes: Vec::new(),
            payload: None,
            hashed: 0,
        });
        // A type this profile does not admit refuses before its dimensions, name or payload.
        let storage = match code {
            0 => WhisperStorageType::F32,
            1 => WhisperStorageType::F16,
            _ => {
                return Err(WhisperGgmlError::UnsupportedTensorType {
                    tensor: index,
                    code,
                }
                .into());
            }
        };
        let mut dimensions = [0_i32; MAX_RANK];
        let mut elements: u64 = 1;
        for (axis, slot) in dimensions.iter_mut().enumerate().take(rank) {
            let value = le_i32(self.fixed::<4>(admitted, "tensor dimensions")?);
            if value <= 0 {
                return Err(WhisperGgmlError::InvalidDimension {
                    tensor: index,
                    axis,
                    value,
                }
                .into());
            }
            *slot = value;
            elements = elements
                .checked_mul(u64::from(value.unsigned_abs()))
                .ok_or(WhisperGgmlError::Overflow("tensor elements"))?;
        }
        let payload_bytes = elements
            .checked_mul(storage.element_bytes())
            .ok_or(WhisperGgmlError::Overflow("tensor payload bytes"))?;
        let frame_rest = name_bytes
            .checked_add(payload_bytes)
            .ok_or(WhisperGgmlError::Overflow("tensor frame"))?;
        // The whole of the rest of the frame must fit the admitted length before the name is
        // allocated or any payload byte is read.
        self.require(admitted, "tensor frame", frame_rest)?;
        let mut name = self.reserve_bytes(name_bytes)?;
        let append = self.append(admitted, "tensor name", &mut name, name_bytes);
        if let Some(current) = self.source.current.as_mut() {
            current.storage = Some(storage);
            current.name_bytes = name;
        }
        append?;
        let name = {
            let current = self
                .source
                .current
                .as_ref()
                .map(|current| current.name_bytes.as_slice())
                .unwrap_or_default();
            let valid = std::str::from_utf8(current)
                .ok()
                .filter(|text| !text.as_bytes().contains(&0));
            valid
                .map(str::to_owned)
                .ok_or(WhisperGgmlError::InvalidTensorName { tensor: index })?
        };
        let position = self.source.by_name.binary_search_by(|probe| {
            self.source.tensors[*probe]
                .name
                .as_bytes()
                .cmp(name.as_bytes())
        });
        let Err(position) = position else {
            return Err(WhisperGgmlError::DuplicateTensorName { tensor: index }.into());
        };
        // The declaration keeps the name once more; the item and its ordered index are charged with
        // the collections' capacity in `grow_tensors`.
        self.charge(name.len() as u64)?;
        let payload_offset = self.source.consumed;
        if let Some(current) = self.source.current.as_mut() {
            current.payload = Some(WhisperSpan {
                offset: payload_offset,
                bytes: payload_bytes,
            });
        }
        self.grow_tensors()?;
        self.payload = Some(LeafStream::default());
        let streamed = self.stream(admitted, "tensor payload", payload_bytes);
        let digest = self.payload_digest(payload_bytes);
        streamed?;
        let digest = digest?;
        let tensor = WhisperTensor {
            name,
            rank,
            dimensions,
            storage,
            frame_offset,
            payload: WhisperSpan {
                offset: payload_offset,
                bytes: payload_bytes,
            },
            payload_digest: digest,
        };
        self.source.tensors.push(tensor);
        self.source
            .by_name
            .insert(position, self.source.tensors.len() - 1);
        self.source.current = None;
        Ok(())
    }

    /// Makes room for one more tensor, by doubling and charging the growth first, so the collection's
    /// capacity is counted and the limit is reached before an allocation that would pass it.
    fn grow_tensors(&mut self) -> Step<()> {
        let len = self.source.tensors.len();
        if len < self.source.tensors.capacity() && len < self.source.by_name.capacity() {
            return Ok(());
        }
        let bound = usize::try_from(self.limits.tensors).unwrap_or(usize::MAX);
        let next = (len.max(4) * 2).min(bound.max(len + 1));
        let item = std::mem::size_of::<WhisperTensor>() + std::mem::size_of::<usize>();
        let growth = next
            .saturating_sub(self.source.tensors.capacity())
            .saturating_mul(item);
        self.charge(growth as u64)?;
        self.source
            .tensors
            .try_reserve_exact(next - self.source.tensors.len())?;
        self.source
            .by_name
            .try_reserve_exact(next - self.source.by_name.len())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Builds a container: eleven hyperparameters, a 2x3 mel, a vocabulary and tensor frames.
    struct Builder {
        bytes: Vec<u8>,
    }

    impl Builder {
        fn header(mut self, words: [i32; 11]) -> Self {
            self.bytes
                .extend_from_slice(&WHISPER_GGML_MAGIC.to_le_bytes());
            for word in words {
                self.bytes.extend_from_slice(&word.to_le_bytes());
            }
            self
        }

        fn mel(mut self, rows: i32, columns: i32, fill: u8) -> Self {
            self.bytes.extend_from_slice(&rows.to_le_bytes());
            self.bytes.extend_from_slice(&columns.to_le_bytes());
            let bytes = rows.max(0) as usize * columns.max(0) as usize * 4;
            self.bytes
                .extend((0..bytes).map(|at| fill.wrapping_add(at as u8)));
            self
        }

        fn vocabulary(mut self, entries: &[&[u8]]) -> Self {
            self.bytes
                .extend_from_slice(&(entries.len() as i32).to_le_bytes());
            for entry in entries {
                self.bytes
                    .extend_from_slice(&(entry.len() as u32).to_le_bytes());
                self.bytes.extend_from_slice(entry);
            }
            self
        }

        fn tensor(mut self, name: &[u8], code: i32, dimensions: &[i32], payload: &[u8]) -> Self {
            self.bytes
                .extend_from_slice(&(dimensions.len() as i32).to_le_bytes());
            self.bytes
                .extend_from_slice(&(name.len() as i32).to_le_bytes());
            self.bytes.extend_from_slice(&code.to_le_bytes());
            for dimension in dimensions {
                self.bytes.extend_from_slice(&dimension.to_le_bytes());
            }
            self.bytes.extend_from_slice(name);
            self.bytes.extend_from_slice(payload);
            self
        }

        fn raw(mut self, bytes: &[u8]) -> Self {
            self.bytes.extend_from_slice(bytes);
            self
        }

        fn build(self) -> Vec<u8> {
            self.bytes
        }
    }

    const WORDS: [i32; 11] = [100, 10, 8, 2, 1, 12, 8, 4, 1, 3, 1];

    fn start() -> Builder {
        Builder { bytes: Vec::new() }
            .header(WORDS)
            .mel(2, 3, 7)
            .vocabulary(&[b"a", b"", &[0xff, 0xa1], b"abc"])
    }

    /// A good file: an F32 matrix, an F16 vector and a rank-3 F16 convolution weight.
    fn good() -> Vec<u8> {
        start()
            .tensor(b"w", 0, &[2, 2], &[1; 16])
            .tensor(b"b", 1, &[3], &[2; 6])
            .tensor(b"conv", 1, &[3, 2, 2], &[3; 24])
            .build()
    }

    fn construction(bytes: &[u8]) -> WhisperGgmlConstruction<Cursor<Vec<u8>>> {
        construction_with(bytes, WhisperGgmlLimits::default())
    }

    fn construction_with(
        bytes: &[u8],
        limits: WhisperGgmlLimits,
    ) -> WhisperGgmlConstruction<Cursor<Vec<u8>>> {
        WhisperGgmlConstruction::holding(
            WhisperGgmlInput::Reader {
                reader: Cursor::new(bytes.to_vec()),
                file_len: bytes.len() as u64,
            },
            limits,
        )
    }

    fn refused(bytes: &[u8]) -> WhisperGgmlError {
        refused_with(bytes, WhisperGgmlLimits::default())
    }

    fn refused_with(bytes: &[u8], limits: WhisperGgmlLimits) -> WhisperGgmlError {
        let mut read = construction_with(bytes, limits);
        assert_eq!(read.read(), Err(WhisperGgmlInterrupted::Source));
        match read.refusal() {
            Some(WhisperGgmlRefusalView::Format(error)) => error.clone(),
            other => panic!("a typed refusal, not {other:?}"),
        }
    }

    fn sha(bytes: &[u8]) -> [u8; 32] {
        Sha256::digest(bytes).into()
    }

    /// A payload's digest, its bytes taken in one piece.
    fn source_digest(bytes: &[u8]) -> [u8; 32] {
        let leaves = tenta_execution_artifact::chunk_leaves(bytes);
        tenta_execution_artifact::source_tree_digest(bytes.len() as u64, &leaves).expect("a digest")
    }

    #[test]
    fn a_whole_file_is_read_and_every_declaration_is_retained() {
        let bytes = good();
        let mut read = construction(&bytes);
        read.read().expect("a good file");
        assert!(read.is_complete());
        let source = read.source();
        let hyperparameters = source.hyperparameters().expect("hyperparameters");
        assert_eq!(hyperparameters.vocabulary, 100);
        assert_eq!(hyperparameters.file_type(), 1);
        assert_eq!(hyperparameters.quantization_version(), 0);
        let mel = source.mel().expect("mel");
        assert_eq!((mel.rows, mel.columns), (2, 3));
        assert_eq!(
            mel.payload,
            WhisperSpan {
                offset: 56,
                bytes: 24
            }
        );
        assert_eq!(mel.coefficients, bytes[56..80]);
        assert_eq!(mel.payload_digest, source_digest(&bytes[56..80]));
        let vocabulary = source.vocabulary().expect("vocabulary");
        assert_eq!(vocabulary.count, 4);
        assert_eq!(vocabulary.entries[1], b"");
        assert_eq!(vocabulary.entries[2], [0xff, 0xa1]);
        assert_eq!(vocabulary.token_bytes, 6);
        assert_eq!(vocabulary.framing.offset, 80);
        let framing = vocabulary.framing.bytes as usize;
        assert_eq!(framing, 4 + 4 * 4 + 6);
        assert_eq!(
            vocabulary.framing_sha256,
            Some(sha(&bytes[80..80 + framing]))
        );
        let tensors = source.tensors();
        assert_eq!(tensors.len(), 3);
        assert_eq!(tensors[0].name, "w");
        assert_eq!(tensors[0].dimensions(), [2, 2]);
        assert_eq!(tensors[0].storage, WhisperStorageType::F32);
        assert_eq!(tensors[0].payload.bytes, 16);
        assert_eq!(tensors[2].dimensions(), [3, 2, 2]);
        assert_eq!(tensors[2].storage, WhisperStorageType::F16);
        assert_eq!(tensors[2].payload.bytes, 24);
        let end = tensors[2].payload.offset + tensors[2].payload.bytes;
        assert_eq!(end, bytes.len() as u64);
        assert_eq!(
            tensors[1].payload_digest,
            source_digest(&bytes[tensors[1].payload.offset as usize..][..6])
        );
        assert_eq!(source.consumed(), bytes.len() as u64);
        assert_eq!(source.whole_sha256(), Some(sha(&bytes)));
        assert!(source.partial_tensor().is_none());
    }

    #[test]
    fn the_mixed_types_a_rank_three_weight_and_byte_vocabulary_are_not_normalized() {
        // Names keep their original bytes and their order; dimensions keep their storage order.
        let bytes = good();
        let mut read = construction(&bytes);
        read.read().expect("a good file");
        let names: Vec<_> = read
            .source()
            .tensors()
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        assert_eq!(names, ["w", "b", "conv"]);
        assert_eq!(read.source().tensors()[2].dimensions(), [3, 2, 2]);
        let entries = &read.source().vocabulary().expect("vocabulary").entries;
        assert!(std::str::from_utf8(&entries[2]).is_err());
        assert!(entries[1].is_empty());
    }

    #[test]
    fn a_ready_outcome_keeps_the_same_reader_and_its_transient_cause() {
        struct Flaky {
            cursor: Cursor<Vec<u8>>,
            interrupted: bool,
        }
        impl Read for Flaky {
            fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
                if !self.interrupted {
                    self.interrupted = true;
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "original transient",
                    ));
                }
                self.cursor.read(destination)
            }
        }
        let bytes = good();
        let mut read = WhisperGgmlConstruction::holding(
            WhisperGgmlInput::Reader {
                reader: Flaky {
                    cursor: Cursor::new(bytes.clone()),
                    interrupted: false,
                },
                file_len: bytes.len() as u64,
            },
            WhisperGgmlLimits::default(),
        );
        read.read().expect("a retried read completes");
        let WhisperGgmlOutcome::Ready(ready) = read.into_ready() else {
            panic!("a complete read is ready");
        };
        assert_eq!(
            ready.transient_io().map(io::Error::kind),
            Some(io::ErrorKind::Interrupted)
        );
        let reader = ready.original_reader().expect("the original reader");
        assert_eq!(reader.cursor.position(), bytes.len() as u64);
        assert_eq!(ready.source().whole_sha256(), Some(sha(&bytes)));
    }

    #[test]
    #[cfg(unix)]
    fn a_path_input_is_opened_by_the_read_and_kept_with_its_length() {
        use std::os::unix::fs::FileExt;
        let path = std::env::temp_dir().join(format!(
            "tentaforge-whisper-path-{}-{}",
            std::process::id(),
            std::thread::current()
                .name()
                .expect("named test")
                .replace("::", "-")
        ));
        let bytes = good();
        std::fs::write(&path, &bytes).expect("a source file");
        let mut read = WhisperGgmlConstruction::<io::Empty>::holding(
            WhisperGgmlInput::Path { path: path.clone() },
            WhisperGgmlLimits::default(),
        );
        assert!(read.original_file().is_none(), "holding opens nothing");
        read.read().expect("a good path");
        assert_eq!(read.admitted_len(), Some(bytes.len() as u64));
        assert_eq!(read.original_path(), Some(path.as_path()));
        std::fs::remove_file(&path).expect("unlink the source");
        let WhisperGgmlOutcome::Ready(ready) = read.into_ready() else {
            panic!("a complete read is ready");
        };
        let file = ready.original_file().expect("the opened original file");
        let mut head = [0_u8; 4];
        file.read_exact_at(&mut head, 0)
            .expect("the unlinked descriptor reads");
        assert_eq!(u32::from_le_bytes(head), WHISPER_GGML_MAGIC);
    }

    #[test]
    fn invalid_header_fields_are_refused_by_name() {
        let mut bytes = good();
        bytes[0] ^= 1;
        assert!(matches!(refused(&bytes), WhisperGgmlError::BadMagic(_)));
        let mut words = WORDS;
        words[2] = 0;
        let bytes = Builder { bytes: Vec::new() }.header(words).build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::InvalidHyperparameter { index: 2, value: 0 }
        );
        let mut words = WORDS;
        words[4] = -1;
        let bytes = Builder { bytes: Vec::new() }.header(words).build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::InvalidHyperparameter {
                index: 4,
                value: -1
            }
        );
        let mut words = WORDS;
        words[3] = 3; // 8 % 3
        let bytes = Builder { bytes: Vec::new() }.header(words).build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::HeadDivisibility {
                state_width: 8,
                heads: 3
            }
        );
        let mut words = WORDS;
        words[7] = 3; // text 8 % 3
        let bytes = Builder { bytes: Vec::new() }.header(words).build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::HeadDivisibility {
                state_width: 8,
                heads: 3
            }
        );
        let mut words = WORDS;
        words[10] = 2;
        let bytes = Builder { bytes: Vec::new() }.header(words).build();
        assert_eq!(refused(&bytes), WhisperGgmlError::UnsupportedFileType(2));
        let mut words = WORDS;
        words[10] = -1;
        let bytes = Builder { bytes: Vec::new() }.header(words).build();
        assert_eq!(refused(&bytes), WhisperGgmlError::UnsupportedFileType(-1));
    }

    #[test]
    fn the_quantization_version_is_part_of_the_retained_file_type_word() {
        let mut words = WORDS;
        words[10] = 2001; // file type 1, quantization version 2
        let bytes = Builder { bytes: Vec::new() }
            .header(words)
            .mel(1, 1, 0)
            .vocabulary(&[])
            .build();
        let mut read = construction(&bytes);
        read.read().expect("a file with a quantization version");
        let hyperparameters = read.source().hyperparameters().expect("hyperparameters");
        assert_eq!(hyperparameters.file_type_word, 2001);
        assert_eq!(hyperparameters.file_type(), 1);
        assert_eq!(hyperparameters.quantization_version(), 2);
    }

    #[test]
    fn invalid_mel_vocabulary_and_tensor_fields_are_refused() {
        let base = Builder { bytes: Vec::new() }.header(WORDS);
        let bytes = base.mel(0, 3, 0).build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::InvalidMel {
                rows: 0,
                columns: 3
            }
        );
        let bytes = Builder { bytes: Vec::new() }
            .header(WORDS)
            .raw(&2_i32.to_le_bytes())
            .raw(&(-5_i32).to_le_bytes())
            .build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::InvalidMel {
                rows: 2,
                columns: -5
            }
        );
        let bytes = Builder { bytes: Vec::new() }
            .header(WORDS)
            .mel(1, 1, 0)
            .raw(&(-1_i32).to_le_bytes())
            .build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::InvalidVocabularyCount(-1)
        );
        for (rank, error) in [
            (0_i32, WhisperGgmlError::InvalidRank { tensor: 0, rank: 0 }),
            (
                -2,
                WhisperGgmlError::InvalidRank {
                    tensor: 0,
                    rank: -2,
                },
            ),
            (5, WhisperGgmlError::InvalidRank { tensor: 0, rank: 5 }),
        ] {
            let mut frame = Vec::new();
            frame.extend_from_slice(&rank.to_le_bytes());
            frame.extend_from_slice(&1_i32.to_le_bytes());
            frame.extend_from_slice(&0_i32.to_le_bytes());
            let bytes = start().raw(&frame).build();
            assert_eq!(refused(&bytes), error);
        }
        let mut frame = Vec::new();
        frame.extend_from_slice(&1_i32.to_le_bytes());
        frame.extend_from_slice(&0_i32.to_le_bytes());
        frame.extend_from_slice(&0_i32.to_le_bytes());
        let bytes = start().raw(&frame).build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::InvalidNameLength {
                tensor: 0,
                length: 0
            }
        );
        let bytes = start().tensor(b"x", 0, &[0], &[]).build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::InvalidDimension {
                tensor: 0,
                axis: 0,
                value: 0
            }
        );
        let bytes = start().tensor(b"x", 0, &[2, -3], &[]).build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::InvalidDimension {
                tensor: 0,
                axis: 1,
                value: -3
            }
        );
    }

    #[test]
    fn an_unknown_storage_type_refuses_before_its_payload_is_consumed() {
        for code in [2, 6, 8, 99, -1] {
            let bytes = start().tensor(b"q", code, &[32], &[9; 64]).build();
            let mut read = construction(&bytes);
            assert_eq!(read.read(), Err(WhisperGgmlInterrupted::Source));
            assert_eq!(
                read.refusal().map(|view| format!("{view:?}")),
                Some(format!(
                    "{:?}",
                    WhisperGgmlError::UnsupportedTensorType { tensor: 0, code }
                ))
            );
            // the frame's fixed prefix is the last thing consumed: not the dimension, the name or the
            // payload; and no declaration was published
            assert_eq!(read.source().consumed(), bytes.len() as u64 - 64 - 4 - 1);
            assert!(read.source().tensors().is_empty());
            let partial = read
                .source()
                .partial_tensor()
                .expect("the tensor in progress");
            assert_eq!(partial.hashed, 0);
            assert!(partial.storage.is_none());
        }
    }

    #[test]
    fn tensor_names_have_their_own_policy_and_must_be_unique() {
        let bytes = start().tensor(&[b'a', 0], 0, &[1], &[0; 4]).build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::InvalidTensorName { tensor: 0 }
        );
        let bytes = start().tensor(&[0xff, 0xfe], 0, &[1], &[0; 4]).build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::InvalidTensorName { tensor: 0 }
        );
        let bytes = start()
            .tensor(b"same", 0, &[1], &[0; 4])
            .tensor(b"other", 0, &[1], &[0; 4])
            .tensor(b"same", 1, &[2], &[0; 4])
            .build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::DuplicateTensorName { tensor: 2 }
        );
        // the partial name is retained with the first cause
        let mut read = construction(&bytes);
        let _ = read.read();
        assert_eq!(read.source().tensors().len(), 2);
        assert_eq!(
            read.source().partial_tensor().expect("partial").name_bytes,
            b"same"
        );
    }

    #[test]
    fn truncation_at_every_boundary_refuses_and_keeps_the_prefix() {
        let bytes = good();
        let mut kinds = std::collections::HashSet::new();
        for cut in 0..bytes.len() {
            let mut read = WhisperGgmlConstruction::holding(
                WhisperGgmlInput::Reader {
                    reader: Cursor::new(bytes[..cut].to_vec()),
                    file_len: bytes.len() as u64,
                },
                WhisperGgmlLimits::default(),
            );
            assert_eq!(
                read.read(),
                Err(WhisperGgmlInterrupted::Source),
                "cut {cut}"
            );
            let Some(WhisperGgmlRefusalView::Format(error)) = read.refusal() else {
                panic!("a typed refusal at cut {cut}");
            };
            let WhisperGgmlError::Truncated {
                consumed, admitted, ..
            } = error
            else {
                panic!("truncation at cut {cut}, not {error:?}");
            };
            assert_eq!(*consumed, cut as u64);
            assert_eq!(*admitted, bytes.len() as u64);
            assert_eq!(read.source().consumed(), cut as u64);
            assert!(read.source().whole_sha256().is_none());
            kinds.insert(std::mem::discriminant(error));
        }
        assert_eq!(kinds.len(), 1);
    }

    #[test]
    fn an_admitted_length_that_cuts_a_frame_is_refused_before_it_is_read() {
        let bytes = good();
        // admit two bytes of a frame past the last tensor: an incomplete trailing frame
        let mut with_tail = bytes.clone();
        with_tail.extend_from_slice(&[1, 0]);
        let error = refused(&with_tail);
        assert!(
            matches!(
                error,
                WhisperGgmlError::PastAdmittedLength {
                    section: "tensor frame",
                    needed: 4,
                    remaining: 2
                }
            ),
            "{error:?}"
        );
        // admit one byte less than a payload needs
        let mut read = WhisperGgmlConstruction::holding(
            WhisperGgmlInput::Reader {
                reader: Cursor::new(bytes.clone()),
                file_len: bytes.len() as u64 - 1,
            },
            WhisperGgmlLimits::default(),
        );
        assert_eq!(read.read(), Err(WhisperGgmlInterrupted::Source));
        assert!(matches!(
            read.refusal(),
            Some(WhisperGgmlRefusalView::Format(
                WhisperGgmlError::PastAdmittedLength { .. }
            ))
        ));
        assert_eq!(
            read.source().tensors().len(),
            2,
            "the last tensor was never read"
        );
    }

    #[test]
    fn bytes_beyond_the_admitted_length_are_refused() {
        let bytes = good();
        let mut read = WhisperGgmlConstruction::holding(
            WhisperGgmlInput::Reader {
                reader: Cursor::new([bytes.clone(), vec![0xaa; 9]].concat()),
                file_len: bytes.len() as u64,
            },
            WhisperGgmlLimits::default(),
        );
        assert_eq!(read.read(), Err(WhisperGgmlInterrupted::Source));
        assert!(matches!(
            read.refusal(),
            Some(WhisperGgmlRefusalView::Format(
                WhisperGgmlError::BeyondAdmittedLength { .. }
            ))
        ));
        assert_eq!(read.source().tensors().len(), 3, "the declarations stay");
        assert!(
            read.source().whole_sha256().is_none(),
            "no completed-source claim"
        );
    }

    #[test]
    fn limits_refuse_before_the_allocation_they_guard() {
        let bytes = good();
        let tight = |change: fn(&mut WhisperGgmlLimits)| {
            let mut limits = WhisperGgmlLimits::default();
            change(&mut limits);
            refused_with(&bytes, limits)
        };
        assert!(matches!(
            tight(|l| l.source_bytes = 10),
            WhisperGgmlError::LimitExceeded {
                what: "source bytes",
                ..
            }
        ));
        assert!(matches!(
            tight(|l| l.tensors = 2),
            WhisperGgmlError::LimitExceeded {
                what: "tensors",
                requested: 3,
                limit: 2
            }
        ));
        assert!(matches!(
            tight(|l| l.rank = 2),
            WhisperGgmlError::InvalidRank { rank: 3, .. }
        ));
        assert!(matches!(
            tight(|l| l.string_bytes = 1),
            WhisperGgmlError::LimitExceeded {
                what: "vocabulary entry bytes",
                requested: 2,
                limit: 1
            }
        ));
        assert!(matches!(
            tight(|l| l.string_bytes = 3),
            WhisperGgmlError::LimitExceeded {
                what: "tensor name bytes",
                requested: 4,
                limit: 3
            }
        ));
        assert!(matches!(
            tight(|l| l.retained_bytes = 100),
            WhisperGgmlError::LimitExceeded {
                what: "retained bytes",
                ..
            }
        ));
        // a hostile vocabulary count asks for far more than the budget before one byte is reserved
        let hostile = Builder { bytes: Vec::new() }
            .header(WORDS)
            .mel(1, 1, 0)
            .raw(&(1_i32 << 30).to_le_bytes())
            .raw(&[0_u8; 64])
            .build();
        let mut read = WhisperGgmlConstruction::holding(
            WhisperGgmlInput::Reader {
                reader: Cursor::new(hostile.clone()),
                file_len: 1 << 33,
            },
            WhisperGgmlLimits::default(),
        );
        assert_eq!(read.read(), Err(WhisperGgmlInterrupted::Source));
        assert!(matches!(
            read.refusal(),
            Some(WhisperGgmlRefusalView::Format(
                WhisperGgmlError::LimitExceeded {
                    what: "retained bytes",
                    ..
                }
            ))
        ));
        assert!(
            read.source().retained_bytes() <= WhisperGgmlLimits::default().retained_bytes,
            "no oversized backing was charged"
        );
        // a tensor whose payload cannot exist in the admitted length does not allocate a name
        let bytes = start()
            .tensor(b"big", 0, &[i32::MAX, i32::MAX], &[])
            .build();
        let mut read = construction(&bytes);
        let _ = read.read();
        assert!(matches!(
            read.refusal(),
            Some(WhisperGgmlRefusalView::Format(
                WhisperGgmlError::PastAdmittedLength { .. }
            ))
        ));
        assert!(
            read.source()
                .partial_tensor()
                .expect("partial")
                .name_bytes
                .is_empty()
        );
    }

    #[test]
    fn products_that_overflow_are_refused_by_name() {
        // rank 4 of i32::MAX overflows u64 elements * 2 only past three axes; force the product
        let bytes = start()
            .tensor(b"huge", 1, &[i32::MAX, i32::MAX, i32::MAX, i32::MAX], &[])
            .build();
        assert_eq!(
            refused(&bytes),
            WhisperGgmlError::Overflow("tensor elements")
        );
        // a mel table whose coefficients cannot fit the admitted length is refused before its
        // backing is reserved
        let bytes = Builder { bytes: Vec::new() }
            .header(WORDS)
            .raw(&i32::MAX.to_le_bytes())
            .raw(&i32::MAX.to_le_bytes())
            .build();
        let mut read = construction(&bytes);
        let _ = read.read();
        assert!(matches!(
            read.refusal(),
            Some(WhisperGgmlRefusalView::Format(
                WhisperGgmlError::PastAdmittedLength {
                    section: "mel coefficients",
                    ..
                }
            ))
        ));
        assert!(read.source().mel().is_none());
    }

    #[test]
    fn the_streaming_buffer_is_bounded_and_every_size_hashes_the_same() {
        let bytes = good();
        let whole = sha(&bytes);
        for buffer_bytes in [16, 17, 64, 8_192, 1 << 20] {
            let limits = WhisperGgmlLimits {
                buffer_bytes,
                ..WhisperGgmlLimits::default()
            };
            let mut read = construction_with(&bytes, limits);
            read.read().expect("a good file");
            assert_eq!(
                read.source().whole_sha256(),
                Some(whole),
                "buffer {buffer_bytes}"
            );
            assert!(read.source().retained_bytes() >= buffer_bytes.max(16) as u64);
        }
    }

    #[test]
    fn an_original_io_error_a_short_reader_and_a_panic_keep_their_cause_and_progress() {
        struct Failing {
            cursor: Cursor<Vec<u8>>,
            after: u64,
        }
        impl Read for Failing {
            fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
                if self.cursor.position() >= self.after {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "original io",
                    ));
                }
                self.cursor.read(destination)
            }
        }
        let bytes = good();
        let mut read = WhisperGgmlConstruction::holding(
            WhisperGgmlInput::Reader {
                reader: Failing {
                    cursor: Cursor::new(bytes.clone()),
                    after: 100,
                },
                file_len: bytes.len() as u64,
            },
            WhisperGgmlLimits::default(),
        );
        assert_eq!(read.read(), Err(WhisperGgmlInterrupted::Source));
        let Some(WhisperGgmlRefusalView::Io(error)) = read.refusal() else {
            panic!("the original io error");
        };
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            read.source().vocabulary().is_some(),
            "progress before the error stays"
        );
        assert!(read.source().consumed() >= 100);

        struct Panicking {
            cursor: Cursor<Vec<u8>>,
        }
        impl Read for Panicking {
            fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
                if self.cursor.position() >= 90 {
                    std::panic::panic_any(0x5a5a_u32);
                }
                self.cursor.read(destination)
            }
        }
        let mut read = WhisperGgmlConstruction::holding(
            WhisperGgmlInput::Reader {
                reader: Panicking {
                    cursor: Cursor::new(bytes.clone()),
                },
                file_len: bytes.len() as u64,
            },
            WhisperGgmlLimits::default(),
        );
        assert_eq!(read.read(), Err(WhisperGgmlInterrupted::Panic));
        let Some(WhisperGgmlRefusalView::Panic(view)) = read.refusal() else {
            panic!("the original boxed panic");
        };
        assert_eq!(view.downcast_ref::<u32>(), Some(&0x5a5a_u32));
        assert!(read.source().hyperparameters().is_some());
        assert!(read.original_reader().is_some(), "the reader stays owned");
        let WhisperGgmlOutcome::Interrupted(held) = read.into_ready() else {
            panic!("a panic is an interruption");
        };
        assert!(held.refusal().is_some());
    }

    #[test]
    fn an_allocation_refusal_is_the_allocators_own_and_keeps_the_progress() {
        // With every limit lifted, a mel table of nearly 2^64 bytes is a request no allocator can
        // grant: the refusal is the real `TryReserveError`, retained with what was read before it.
        let bytes = Builder { bytes: Vec::new() }
            .header(WORDS)
            .raw(&i32::MAX.to_le_bytes())
            .raw(&i32::MAX.to_le_bytes())
            .build();
        let limits = WhisperGgmlLimits {
            source_bytes: u64::MAX,
            retained_bytes: u64::MAX,
            ..WhisperGgmlLimits::default()
        };
        let mut read = WhisperGgmlConstruction::holding(
            WhisperGgmlInput::Reader {
                reader: Cursor::new(bytes.clone()),
                file_len: u64::MAX,
            },
            limits,
        );
        assert_eq!(read.read(), Err(WhisperGgmlInterrupted::Source));
        assert!(matches!(
            read.refusal(),
            Some(WhisperGgmlRefusalView::Allocation(_))
        ));
        assert!(read.source().hyperparameters().is_some());
        assert!(read.source().mel().is_none());
        assert_eq!(read.source().consumed(), bytes.len() as u64);
        assert!(
            read.source().retained_bytes() > 1 << 62,
            "the attempted charge stays; the accounting never resets"
        );
    }

    #[test]
    fn reentry_does_nothing_and_resets_nothing() {
        struct Counting {
            cursor: Cursor<Vec<u8>>,
            reads: std::rc::Rc<std::cell::Cell<u32>>,
        }
        impl Read for Counting {
            fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
                self.reads.set(self.reads.get() + 1);
                self.cursor.read(destination)
            }
        }
        for broken in [false, true] {
            let mut bytes = good();
            if broken {
                bytes.truncate(100);
            }
            let reads = std::rc::Rc::new(std::cell::Cell::new(0));
            let mut read = WhisperGgmlConstruction::holding(
                WhisperGgmlInput::Reader {
                    reader: Counting {
                        cursor: Cursor::new(bytes.clone()),
                        reads: std::rc::Rc::clone(&reads),
                    },
                    file_len: good().len() as u64,
                },
                WhisperGgmlLimits::default(),
            );
            let first = read.read();
            assert_eq!(first.is_err(), broken);
            let (calls, consumed, retained) = (
                reads.get(),
                read.source().consumed(),
                read.source().retained_bytes(),
            );
            assert_eq!(read.read(), Err(WhisperGgmlInterrupted::Reentry));
            assert_eq!(read.read(), Err(WhisperGgmlInterrupted::Reentry));
            assert_eq!(read.reentries(), 2);
            assert_eq!(reads.get(), calls, "no reread");
            assert_eq!(read.source().consumed(), consumed);
            assert_eq!(
                read.source().retained_bytes(),
                retained,
                "no accounting reset"
            );
            assert_eq!(read.is_complete(), !broken);
            assert_eq!(
                read.refusal().is_some(),
                broken,
                "the first cause stays the cause"
            );
        }
    }

    /// The real pinned source: every declaration is compared with the independent walk. Run by
    /// hand, as `WHISPER_GGML_BASE=<ggml-base.bin> WHISPER_GGML_DUMP=<out.jsonl> cargo test --release
    /// -p tenta-model-formats --lib the_pinned_base_source -- --ignored`; the dump is compared with
    /// the walk by `evidence/TF-P02-090/compare_walk.py`.
    #[test]
    #[ignore = "reads the 148 MB pinned ggml-base.bin; run by hand"]
    fn the_pinned_base_source_is_read_to_exact_eof() {
        use std::fmt::Write as _;
        let path =
            std::env::var("WHISPER_GGML_BASE").expect("WHISPER_GGML_BASE names ggml-base.bin");
        let mut read = WhisperGgmlConstruction::<io::Empty>::holding(
            WhisperGgmlInput::Path { path: path.into() },
            WhisperGgmlLimits::default(),
        );
        read.read().expect("the pinned base file");
        let admitted = read.admitted_len().expect("admitted length");
        let source = read.source();
        assert_eq!(source.consumed(), admitted);
        let mut dump = String::new();
        let hyperparameters = source.hyperparameters().expect("hyperparameters");
        let h = hyperparameters;
        let words = [
            h.vocabulary,
            h.audio_context,
            h.audio_state,
            h.audio_heads,
            h.audio_layers,
            h.text_context,
            h.text_state,
            h.text_heads,
            h.text_layers,
            h.mel_bands,
            h.file_type_word,
        ];
        writeln!(dump, "{{\"kind\":\"header\",\"hyperparameters\":{words:?},\"source_bytes\":{admitted},\"source_sha256\":\"{}\"}}", hex(&source.whole_sha256().expect("digest"))).expect("dump");
        let mel = source.mel().expect("mel");
        writeln!(dump, "{{\"kind\":\"mel\",\"shape\":[{},{}],\"payload_offset\":{},\"payload_bytes\":{},\"payload_sha256\":\"{}\"}}", mel.rows, mel.columns, mel.payload.offset, mel.payload.bytes, hex(&mel.payload_digest)).expect("dump");
        let vocabulary = source.vocabulary().expect("vocabulary");
        let empty: Vec<usize> = vocabulary
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.is_empty())
            .map(|(i, _)| i)
            .collect();
        let invalid = vocabulary
            .entries
            .iter()
            .filter(|e| std::str::from_utf8(e).is_err())
            .count();
        let longest = vocabulary.entries.iter().map(Vec::len).max().unwrap_or(0);
        writeln!(dump, "{{\"kind\":\"vocabulary\",\"framing_offset\":{},\"framing_bytes\":{},\"framing_sha256\":\"{}\",\"count\":{},\"token_bytes\":{},\"max_token_bytes\":{longest},\"empty\":{empty:?},\"invalid_utf8\":{invalid}}}", vocabulary.framing.offset, vocabulary.framing.bytes, hex(&vocabulary.framing_sha256.expect("framing digest")), vocabulary.count, vocabulary.token_bytes).expect("dump");
        for tensor in source.tensors() {
            writeln!(dump, "{{\"kind\":\"tensor\",\"name\":{:?},\"rank\":{},\"dimensions\":{:?},\"type\":{},\"frame_offset\":{},\"payload_offset\":{},\"payload_bytes\":{},\"payload_digest\":\"{}\"}}", tensor.name, tensor.rank, tensor.dimensions(), tensor.storage.code(), tensor.frame_offset, tensor.payload.offset, tensor.payload.bytes, hex(&tensor.payload_digest)).expect("dump");
        }
        writeln!(
            dump,
            "{{\"kind\":\"end\",\"tensors\":{},\"consumed\":{},\"retained_bytes\":{}}}",
            source.tensors().len(),
            source.consumed(),
            source.retained_bytes()
        )
        .expect("dump");
        if let Ok(out) = std::env::var("WHISPER_GGML_DUMP") {
            std::fs::write(out, dump).expect("write the dump");
        }
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }
}
