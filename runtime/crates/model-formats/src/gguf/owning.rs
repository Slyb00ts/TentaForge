// =============================================================================
// File: owning.rs
// Description: Original GGUF input, partial read ownership and typed whole outcomes.
// Example: GgufReadConstruction::holding(GgufReadInput::Path { path }, limits)
// =============================================================================

use super::*;
use std::any::Any;
use std::collections::TryReserveError;
use std::fs::Metadata;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::string::FromUtf8Error;
use tenta_execution_artifact::{
    ChunkDigest, LeafStream, SourceExtent, TREE_CHUNK_BYTES, file_tree_digest, source_tree_digest,
};

pub enum GgufReadInput<R: Read> {
    Reader { reader: R, file_len: u64 },
    Path { path: PathBuf },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectoryInterrupted {
    Receiver,
    Panic,
    Reentry,
    InvalidReply,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectoryReceiverRefused;

pub struct GgufDirectoryView<'a> {
    pub file: Option<&'a File>,
    pub tensors: &'a [TensorDescriptor],
    pub data_offset: u64,
    pub watermark: &'a StreamWatermark,
}

pub trait GgufDirectoryReceiver {
    fn receive(&mut self, view: GgufDirectoryView<'_>) -> Result<(), DirectoryReceiverRefused>;
    fn refusal(&self) -> Option<&(dyn std::error::Error + 'static)>;
}

/// A caught panic payload, retained whole by the body that caught it and lent out opaquely.
///
/// The payload stays where ADR-0035 first-cause retention put it; this view only borrows it. It
/// does not hand the payload out as `&(dyn Any + Send)`, because a public erased position is one a
/// `MeasuredPathToken` could inhabit and be recovered from by `downcast` (TF-P02-042). Only this
/// crate's own tests read the value back.
#[derive(Clone, Copy)]
pub struct RetainedPanicView<'a> {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the payload is lent, never read back, outside this crate's own tests (TF-P02-042)"
        )
    )]
    payload: &'a (dyn Any + Send),
}

impl<'a> RetainedPanicView<'a> {
    /// Lends a payload the caller itself retains.
    #[must_use]
    pub const fn new(payload: &'a (dyn Any + Send)) -> Self {
        Self { payload }
    }

    /// Reads the payload back as `T`, for this crate's tests.
    ///
    /// This must never become `pub` or lose `#[cfg(test)]`: the caller chooses `T`, so a public
    /// copy would hand a `MeasuredPathToken` back to anyone naming it (TF-P02-042, and the
    /// generic-return rule in `tenta-telemetry` refuses exactly that shape).
    #[cfg(test)]
    pub(crate) fn downcast_ref<T: Any>(&self) -> Option<&'a T> {
        self.payload.downcast_ref::<T>()
    }
}

impl fmt::Debug for RetainedPanicView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RetainedPanicView")
    }
}

pub enum OriginalDirectoryRefusalView<'a> {
    Receiver(&'a (dyn std::error::Error + 'static)),
    Panic(RetainedPanicView<'a>),
    Reentry,
    InvalidReply,
}

pub struct OriginalDirectoryBody {
    pub(crate) entered: bool,
    pub(crate) returned: bool,
    pub(crate) delivered: Option<DirectoryInterrupted>,
    pub(crate) panic: Option<Box<dyn Any + Send>>,
}

impl OriginalDirectoryBody {
    pub const fn holding() -> Self {
        Self {
            entered: false,
            returned: false,
            delivered: None,
            panic: None,
        }
    }
    pub fn interruption(&self) -> Option<DirectoryInterrupted> {
        self.delivered
    }
    pub fn panic(&self) -> Option<RetainedPanicView<'_>> {
        self.panic.as_deref().map(RetainedPanicView::new)
    }
    pub fn entered(&self) -> bool {
        self.entered
    }
    pub fn returned(&self) -> bool {
        self.returned
    }
}

pub struct OriginalDirectoryTarget<'a> {
    receiver: &'a mut dyn GgufDirectoryReceiver,
    body: &'a mut OriginalDirectoryBody,
}

impl<'a> OriginalDirectoryTarget<'a> {
    pub fn holding(
        receiver: &'a mut dyn GgufDirectoryReceiver,
        body: &'a mut OriginalDirectoryBody,
    ) -> Self {
        Self { receiver, body }
    }

    pub fn refusal(&self) -> Option<OriginalDirectoryRefusalView<'_>> {
        match self.body.delivered? {
            DirectoryInterrupted::Receiver => self
                .receiver
                .refusal()
                .map(OriginalDirectoryRefusalView::Receiver),
            DirectoryInterrupted::Panic => {
                self.body.panic().map(OriginalDirectoryRefusalView::Panic)
            }
            DirectoryInterrupted::Reentry => Some(OriginalDirectoryRefusalView::Reentry),
            DirectoryInterrupted::InvalidReply => Some(OriginalDirectoryRefusalView::InvalidReply),
        }
    }

    fn enter(&mut self, view: GgufDirectoryView<'_>) -> Result<(), DirectoryInterrupted> {
        if let Some(cause) = self.body.delivered {
            return Err(cause);
        }
        if self.body.entered {
            self.body.delivered = Some(DirectoryInterrupted::Reentry);
            return Err(DirectoryInterrupted::Reentry);
        }
        self.body.entered = true;
        match catch_unwind(AssertUnwindSafe(|| match self.receiver.receive(view) {
            Ok(()) => Ok(()),
            Err(DirectoryReceiverRefused) => Err(if self.receiver.refusal().is_some() {
                DirectoryInterrupted::Receiver
            } else {
                DirectoryInterrupted::InvalidReply
            }),
        })) {
            Ok(Ok(())) => {
                self.body.returned = true;
                Ok(())
            }
            Ok(Err(cause)) => {
                self.body.returned = true;
                self.body.delivered = Some(cause);
                Err(cause)
            }
            Err(payload) => {
                self.body.panic = Some(payload);
                self.body.delivered = Some(DirectoryInterrupted::Panic);
                Err(DirectoryInterrupted::Panic)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufReadInterrupted {
    Source,
    Directory(DirectoryInterrupted),
    Panic,
    Reentry,
}

pub enum GgufRefusalView<'a> {
    Format(&'a GgufError),
    Io(&'a io::Error),
    Utf8(&'a FromUtf8Error),
    Allocation(&'a TryReserveError),
    Panic(RetainedPanicView<'a>),
    Directory(DirectoryInterrupted),
    Reentry,
}

impl fmt::Debug for GgufRefusalView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(e) => fmt::Debug::fmt(e, f),
            Self::Io(e) => f.debug_tuple("Io").field(e).finish(),
            Self::Utf8(_) => f.write_str("InvalidUtf8"),
            Self::Allocation(e) => f.debug_tuple("Allocation").field(e).finish(),
            Self::Panic(_) => f.write_str("Panic"),
            Self::Directory(e) => f.debug_tuple("Directory").field(e).finish(),
            Self::Reentry => f.write_str("Reentry"),
        }
    }
}

impl fmt::Display for GgufRefusalView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(cause) => fmt::Display::fmt(cause, f),
            Self::Io(cause) => fmt::Display::fmt(cause, f),
            Self::Utf8(_) => fmt::Display::fmt(&GgufError::InvalidUtf8, f),
            Self::Allocation(cause) => fmt::Display::fmt(cause, f),
            Self::Panic(_) => f.write_str("GGUF read panic"),
            Self::Directory(cause) => write!(f, "GGUF directory interruption: {cause:?}"),
            Self::Reentry => f.write_str("GGUF read reentry"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadPhase {
    Initial,
    Entered,
    Complete,
}

struct PathInput {
    path: PathBuf,
    file: Option<File>,
    metadata: Option<Metadata>,
    file_len: Option<u64>,
    buffer: Vec<u8>,
    capacity: usize,
    pos: usize,
    filled: usize,
    physical_offset: u64,
}

impl PathInput {
    fn holding(path: PathBuf, capacity: usize) -> Self {
        Self {
            path,
            file: None,
            metadata: None,
            file_len: None,
            buffer: Vec::new(),
            capacity,
            pos: 0,
            filled: 0,
            physical_offset: 0,
        }
    }
}

#[allow(
    clippy::large_enum_variant,
    reason = "Whole original custody stays inline; boxing would add an allocation forbidden by the owning-GGUF contract"
)]
enum OriginalInput<R> {
    Reader { reader: R, file_len: u64 },
    Path(PathInput),
}

pub struct GgufReadConstruction<R: Read> {
    input: OriginalInput<R>,
    limits: GgufLimits,
    phase: ReadPhase,
    interrupted: Option<GgufReadInterrupted>,
    state: ReadState,
    document: Option<GgufDocument>,
}

struct CompletedPathInput {
    #[cfg_attr(
        not(all(test, unix)),
        expect(
            dead_code,
            reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
        )
    )]
    path: PathBuf,
    file: File,
    #[cfg_attr(
        not(all(test, unix)),
        expect(
            dead_code,
            reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
        )
    )]
    metadata: Metadata,
    #[cfg_attr(
        not(all(test, unix)),
        expect(
            dead_code,
            reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
        )
    )]
    file_len: u64,
    #[cfg_attr(
        not(all(test, unix)),
        expect(
            dead_code,
            reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
        )
    )]
    buffer: Vec<u8>,
    #[cfg_attr(
        not(all(test, unix)),
        expect(
            dead_code,
            reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
        )
    )]
    capacity: usize,
    #[cfg_attr(
        not(all(test, unix)),
        expect(
            dead_code,
            reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
        )
    )]
    pos: usize,
    #[cfg_attr(
        not(all(test, unix)),
        expect(
            dead_code,
            reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
        )
    )]
    filled: usize,
    #[cfg_attr(
        not(all(test, unix)),
        expect(
            dead_code,
            reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
        )
    )]
    physical_offset: u64,
}

#[allow(
    clippy::large_enum_variant,
    reason = "Whole original custody stays inline; boxing would add an allocation forbidden by the owning-GGUF contract"
)]
enum CompletedInput<R> {
    Reader { reader: R, file_len: u64 },
    Path(CompletedPathInput),
}

struct GgufReadCompleted<R> {
    input: CompletedInput<R>,
    limits: GgufLimits,
    state: ReadState,
    document: GgufDocument,
}

pub(crate) struct CompletedPathRead {
    input: CompletedPathInput,
    #[cfg_attr(
        not(all(test, unix)),
        expect(
            dead_code,
            reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
        )
    )]
    limits: GgufLimits,
    #[cfg_attr(
        not(all(test, unix)),
        expect(
            dead_code,
            reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
        )
    )]
    state: ReadState,
    document: GgufDocument,
}

pub(crate) enum PathReadCompletion {
    Ready(CompletedPathRead),
    WrongInput(GgufReadReady<io::Empty>),
}

impl CompletedPathRead {
    pub(crate) const fn file(&self) -> &File {
        &self.input.file
    }
    pub(crate) const fn document(&self) -> &GgufDocument {
        &self.document
    }
}

pub struct GgufReadReady<R: Read> {
    original: GgufReadCompleted<R>,
}

pub enum GgufReadOutcome<R: Read> {
    Ready(GgufReadReady<R>),
    Interrupted(GgufReadConstruction<R>),
}

impl<R: Read> GgufReadConstruction<R> {
    pub(crate) fn directory_source(
        &mut self,
    ) -> Result<Option<(PathBuf, GgufLimits, bool)>, GgufReadInterrupted> {
        let OriginalInput::Path(path) = &self.input else {
            return Ok(None);
        };
        let result = (|| -> io::Result<_> {
            if !path.path.metadata()?.is_dir() {
                return Ok(super::nano_pair::names_two_members(&path.path)
                    .then(|| (path.path.clone(), self.limits, false)));
            }
            let release = match path.path.join("config.json").metadata() {
                Ok(metadata) => metadata.is_file(),
                Err(e) if e.kind() == io::ErrorKind::NotFound => false,
                Err(e) => return Err(e),
            };
            Ok(Some((path.path.clone(), self.limits, release)))
        })();
        result.map_err(|cause| {
            self.state.error = Some(GgufError::Io(cause));
            self.interrupted = Some(GgufReadInterrupted::Source);
            GgufReadInterrupted::Source
        })
    }

    pub(super) fn acquire_regular(&mut self, discovered: &Metadata) -> io::Result<()> {
        let OriginalInput::Path(path) = &mut self.input else {
            return Err(io::Error::other("expected path reader"));
        };
        let mut options = File::options();
        options.read(true);
        // O_NOFOLLOW | O_NONBLOCK. A racing FIFO must not block acquisition.
        #[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
        {
            use std::os::unix::fs::OpenOptionsExt;
            #[cfg(target_os = "macos")]
            options.custom_flags(0x100 | 0x4);
            #[cfg(any(target_os = "linux", target_os = "android"))]
            options.custom_flags(0o400000 | 0o4000);
        }
        let file = path.file.insert(options.open(&path.path)?);
        let opened = file.metadata()?;
        let named = path.path.symlink_metadata()?;
        if !opened.is_file()
            || !named.is_file()
            || !discovered.is_file()
            || opened.len() != discovered.len()
        {
            return Err(io::Error::other("expected regular Nano member"));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if (opened.dev(), opened.ino()) != (named.dev(), named.ino())
                || (opened.dev(), opened.ino()) != (discovered.dev(), discovered.ino())
            {
                return Err(io::Error::other("Nano member changed during open"));
            }
        }
        Ok(())
    }

    pub(super) const fn parsed_order(&self) -> GgufByteOrder {
        self.state.byte_order
    }

    pub(crate) fn parser_entered(&self) -> bool {
        self.state.parser_entered
    }

    pub fn holding(input: GgufReadInput<R>, limits: GgufLimits) -> Self {
        let input = match input {
            GgufReadInput::Reader { reader, file_len } => {
                OriginalInput::Reader { reader, file_len }
            }
            GgufReadInput::Path { path } => OriginalInput::Path(PathInput::holding(path, 8192)),
        };
        Self {
            input,
            limits,
            phase: ReadPhase::Initial,
            interrupted: None,
            state: ReadState::new(),
            document: None,
        }
    }

    pub fn document(&self) -> Option<&GgufDocument> {
        self.document.as_ref()
    }
    pub fn refusal(&self) -> Option<GgufRefusalView<'_>> {
        self.state.refusal(self.interrupted)
    }
    pub fn is_complete(&self) -> bool {
        self.phase == ReadPhase::Complete && self.interrupted.is_none()
    }

    pub fn into_ready(self) -> GgufReadOutcome<R> {
        let input_complete = match &self.input {
            OriginalInput::Reader { .. } => true,
            OriginalInput::Path(path) => {
                path.file.is_some()
                    && path.metadata.is_some()
                    && path.file_len.is_some()
                    && path.buffer.len() == path.capacity
            }
        };
        if !self.is_complete() || self.document.is_none() || !input_complete {
            return GgufReadOutcome::Interrupted(self);
        }
        let Self {
            input,
            limits,
            phase,
            interrupted,
            state,
            document,
        } = self;
        let Some(document) = document else {
            return GgufReadOutcome::Interrupted(Self {
                input,
                limits,
                phase,
                interrupted,
                state,
                document: None,
            });
        };
        let input = match input {
            OriginalInput::Reader { reader, file_len } => {
                CompletedInput::Reader { reader, file_len }
            }
            OriginalInput::Path(mut path) => {
                match (path.file.take(), path.metadata.take(), path.file_len.take()) {
                    (Some(file), Some(metadata), Some(file_len)) => {
                        CompletedInput::Path(CompletedPathInput {
                            path: path.path,
                            file,
                            metadata,
                            file_len,
                            buffer: path.buffer,
                            capacity: path.capacity,
                            pos: path.pos,
                            filled: path.filled,
                            physical_offset: path.physical_offset,
                        })
                    }
                    (file, metadata, file_len) => {
                        path.file = file;
                        path.metadata = metadata;
                        path.file_len = file_len;
                        return GgufReadOutcome::Interrupted(Self {
                            input: OriginalInput::Path(path),
                            limits,
                            phase,
                            interrupted,
                            state,
                            document: Some(document),
                        });
                    }
                }
            }
        };
        GgufReadOutcome::Ready(GgufReadReady {
            original: GgufReadCompleted {
                input,
                limits,
                state,
                document,
            },
        })
    }
}

impl GgufReadReady<std::fs::File> {
    /// Borrow the completed stream without transferring the original custody.
    pub(crate) fn retained_file(&mut self) -> Option<(&GgufDocument, &mut std::fs::File)> {
        let CompletedInput::Reader { reader, file_len } = &mut self.original.input else {
            return None;
        };
        (*file_len == self.original.document.file_len())
            .then_some((&self.original.document, reader))
    }
}

impl<R: Read> GgufReadReady<R> {
    pub const fn document(&self) -> &GgufDocument {
        &self.original.document
    }
}

impl<R: Read> GgufReadOutcome<R> {
    pub fn document(&self) -> Option<&GgufDocument> {
        match self {
            Self::Ready(r) => Some(r.document()),
            Self::Interrupted(r) => r.document(),
        }
    }
    pub fn refusal(&self) -> Option<GgufRefusalView<'_>> {
        match self {
            Self::Ready(_) => None,
            Self::Interrupted(r) => r.refusal(),
        }
    }
}

struct PendingMetadata {
    key: Option<String>,
    value_type: Option<ValueType>,
    value: Option<MetadataValue>,
    array: Option<MetadataArray>,
}

struct PendingTensor {
    name: Option<String>,
    rank: Option<u32>,
    raw_type: Option<u32>,
    dimensions: Vec<u64>,
    elements: u64,
    quantization: Option<QuantizationType>,
    relative_offset: Option<u64>,
    byte_len: Option<u64>,
}

struct ArrayFrame {
    value: MetadataArray,
    element_type: ValueType,
    elements: u64,
    next: u64,
    depth: u32,
}

struct ReadState {
    parser_entered: bool,
    /// Stop once the directory is read and its ranges checked: [`GgufHeader::read`] reads no payload.
    header_only: bool,
    position: u64,
    prefix_position: u64,
    version: u32,
    byte_order: GgufByteOrder,
    metadata_values: u64,
    array_elements: u64,
    string_bytes: u64,
    scalar: [u8; 8],
    scalar_length: usize,
    prefix: usize,
    pending_bytes: Vec<u8>,
    utf8: Option<Result<String, FromUtf8Error>>,
    last_reply: Option<Result<usize, io::Error>>,
    transient: Option<io::Error>,
    terminal_io: Option<io::Error>,
    allocation: Option<TryReserveError>,
    error: Option<GgufError>,
    panic: Option<Box<dyn Any + Send>>,
    keys: BTreeSet<String>,
    names: BTreeSet<String>,
    metadata: Vec<MetadataEntry>,
    arrays: Vec<(String, MetadataArray)>,
    tensors: Vec<TensorDescriptor>,
    pending_metadata: PendingMetadata,
    pending_tensor: PendingTensor,
    array_header: (u32, Option<ValueType>, Option<u64>),
    array_frames: Vec<ArrayFrame>,
    alignment: Option<u64>,
    data_offset: Option<u64>,
    ranges: Vec<(u64, u64)>,
    validation_ranges: Vec<(u64, u64, usize)>,
    watermark: Option<StreamWatermark>,
    /// The tensors in the order of their bytes.
    order: Vec<usize>,
    pipeline: LeafPipeline,
}

impl ReadState {
    fn new() -> Self {
        Self {
            parser_entered: false,
            header_only: false,
            position: 0,
            prefix_position: 0,
            version: 0,
            byte_order: GgufByteOrder::Little,
            metadata_values: 0,
            array_elements: 0,
            string_bytes: 0,
            scalar: [0; 8],
            scalar_length: 0,
            prefix: 0,
            pending_bytes: Vec::new(),
            utf8: None,
            last_reply: None,
            transient: None,
            terminal_io: None,
            allocation: None,
            error: None,
            panic: None,
            keys: BTreeSet::new(),
            names: BTreeSet::new(),
            metadata: Vec::new(),
            arrays: Vec::new(),
            tensors: Vec::new(),
            pending_metadata: PendingMetadata {
                key: None,
                value_type: None,
                value: None,
                array: None,
            },
            pending_tensor: PendingTensor {
                name: None,
                rank: None,
                raw_type: None,
                dimensions: Vec::new(),
                elements: 1,
                quantization: None,
                relative_offset: None,
                byte_len: None,
            },
            array_header: (0, None, None),
            array_frames: Vec::new(),
            alignment: None,
            data_offset: None,
            ranges: Vec::new(),
            validation_ranges: Vec::new(),
            watermark: None,
            order: Vec::new(),
            pipeline: LeafPipeline::new(),
        }
    }

    fn refusal(&self, interruption: Option<GgufReadInterrupted>) -> Option<GgufRefusalView<'_>> {
        match interruption? {
            GgufReadInterrupted::Directory(cause) => {
                return Some(GgufRefusalView::Directory(cause));
            }
            GgufReadInterrupted::Reentry => return Some(GgufRefusalView::Reentry),
            GgufReadInterrupted::Panic => {
                return self
                    .panic
                    .as_deref()
                    .map(|payload| GgufRefusalView::Panic(RetainedPanicView::new(payload)))
                    .or_else(|| self.pipeline.first_panic());
            }
            GgufReadInterrupted::Source => {}
        }
        if let Some(cause) = self.allocation.as_ref() {
            return Some(GgufRefusalView::Allocation(cause));
        }
        if let Some(Err(cause)) = self.utf8.as_ref() {
            return Some(GgufRefusalView::Utf8(cause));
        }
        self.error.as_ref().map(|cause| match cause {
            GgufError::Io(cause) => GgufRefusalView::Io(cause),
            _ => GgufRefusalView::Format(cause),
        })
    }
}

impl<R: Read> OriginalInput<R> {
    fn file(&self) -> Option<&File> {
        match self {
            Self::Reader { .. } => None,
            Self::Path(path) => path.file.as_ref(),
        }
    }

    fn file_len(&self) -> Option<u64> {
        match self {
            Self::Reader { file_len, .. } => Some(*file_len),
            Self::Path(path) => path.file_len,
        }
    }

    fn prepare(&mut self, state: &mut ReadState) -> Result<(), GgufError> {
        let Self::Path(path) = self else {
            return Ok(());
        };
        if path.file.is_none() {
            path.file = Some(File::open(&path.path).map_err(GgufError::Io)?);
        }
        let file = path
            .file
            .as_ref()
            .ok_or(GgufError::InvalidMetadata("missing opened file"))?;
        match file.metadata() {
            Ok(metadata) => path.metadata = Some(metadata),
            Err(cause) => return Err(GgufError::Io(cause)),
        }
        path.file_len = path.metadata.as_ref().map(Metadata::len);
        if let Err(cause) = path.buffer.try_reserve_exact(path.capacity) {
            state.allocation = Some(cause);
            return Err(GgufError::InvalidMetadata("read buffer allocation"));
        }
        path.buffer.resize(path.capacity, 0);
        Ok(())
    }

    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Reader { reader, .. } => reader.read(destination),
            Self::Path(path) => {
                let file = path
                    .file
                    .as_mut()
                    .ok_or_else(|| io::Error::other("missing opened file"))?;
                if path.pos == path.filled && destination.len() >= path.capacity {
                    let reply = file.read(destination);
                    if let Ok(count) = reply.as_ref() {
                        path.physical_offset += *count as u64;
                    }
                    return reply;
                }
                if path.pos == path.filled {
                    let reply = file.read(&mut path.buffer);
                    let count = reply?;
                    path.physical_offset += count as u64;
                    path.pos = 0;
                    path.filled = count;
                }
                let count = (path.filled - path.pos).min(destination.len());
                destination[..count].copy_from_slice(&path.buffer[path.pos..path.pos + count]);
                path.pos += count;
                Ok(count)
            }
        }
    }
}

struct CountingReader<'a, R> {
    input: &'a mut OriginalInput<R>,
    state: &'a mut ReadState,
    limits: GgufLimits,
    file_len: u64,
}

impl<R: Read> CountingReader<'_, R> {
    fn charge_values(&mut self, count: u64) -> Result<(), GgufError> {
        self.state.metadata_values = self
            .state
            .metadata_values
            .checked_add(count)
            .ok_or(GgufError::ArithmeticOverflow)?;
        enforce_limit(
            "metadata values",
            self.state.metadata_values,
            self.limits.metadata_values,
        )
    }

    fn prefix_read(&mut self, length: usize, scalar: bool) -> Result<(), GgufError> {
        self.state.prefix = 0;
        self.state.scalar_length = if scalar { length } else { 0 };
        while self.state.prefix < length {
            let start = self.state.prefix;
            self.state.last_reply = Some(if scalar {
                self.input.read(&mut self.state.scalar[start..length])
            } else {
                self.input
                    .read(&mut self.state.pending_bytes[start..length])
            });
            match self.state.last_reply.as_ref() {
                Some(Ok(0)) => return Err(GgufError::Truncated),
                Some(Ok(count)) => {
                    let count = *count;
                    if count > length - start {
                        return Err(GgufError::InvalidMetadata(
                            "reader returned an invalid count",
                        ));
                    }
                    let end = start + count;
                    let bytes = if scalar {
                        &self.state.scalar[start..end]
                    } else {
                        &self.state.pending_bytes[start..end]
                    };
                    self.state.pipeline.beside.update(bytes);
                    self.state.prefix_position = self
                        .state
                        .prefix_position
                        .checked_add(count as u64)
                        .ok_or(GgufError::ArithmeticOverflow)?;
                    self.state.prefix = end;
                }
                Some(Err(cause)) if cause.kind() == io::ErrorKind::Interrupted => {
                    if self.state.transient.is_none()
                        && let Some(Err(cause)) = self.state.last_reply.take()
                    {
                        self.state.transient = Some(cause);
                    }
                }
                Some(Err(_)) => {
                    if let Some(Err(cause)) = self.state.last_reply.take() {
                        return Err(if cause.kind() == io::ErrorKind::UnexpectedEof {
                            self.state.terminal_io = Some(cause);
                            GgufError::Truncated
                        } else {
                            GgufError::Io(cause)
                        });
                    }
                }
                None => return Err(GgufError::InvalidMetadata("missing read reply")),
            }
        }
        self.state.position = self
            .state
            .position
            .checked_add(length as u64)
            .ok_or(GgufError::ArithmeticOverflow)?;
        Ok(())
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        self.prefix_read(N, true)?;
        let mut bytes = [0; N];
        bytes.copy_from_slice(&self.state.scalar[..N]);
        Ok(bytes)
    }

    fn ensure_available(&self, bytes: u64) -> Result<(), GgufError> {
        let end = self
            .state
            .position
            .checked_add(bytes)
            .ok_or(GgufError::ArithmeticOverflow)?;
        if end > self.file_len {
            return Err(GgufError::Truncated);
        }
        Ok(())
    }
    fn ensure_advance(&self, bytes: u64, name: &'static str, limit: u64) -> Result<(), GgufError> {
        enforce_limit(
            name,
            self.state
                .position
                .checked_add(bytes)
                .ok_or(GgufError::ArithmeticOverflow)?,
            limit,
        )
    }
    fn read_bytes(&mut self, length: u64) -> Result<Vec<u8>, GgufError> {
        self.state.pending_bytes = vec![0; to_usize(length)?];
        self.prefix_read(self.state.pending_bytes.len(), false)?;
        Ok(std::mem::take(&mut self.state.pending_bytes))
    }
    fn read_string_bytes_bounded(
        &mut self,
        string_limit: u64,
        position_limit: u64,
    ) -> Result<Vec<u8>, GgufError> {
        self.ensure_advance(8, "metadata bytes", position_limit)?;
        let length = self.read_u64()?;
        enforce_limit("string bytes", length, string_limit)?;
        self.state.string_bytes = self
            .state
            .string_bytes
            .checked_add(length)
            .ok_or(GgufError::ArithmeticOverflow)?;
        enforce_limit(
            "aggregate string bytes",
            self.state.string_bytes,
            self.limits.aggregate_string_bytes,
        )?;
        self.ensure_advance(length, "metadata bytes", position_limit)?;
        self.ensure_available(length)?;
        self.read_bytes(length)
    }
    fn read_string_bounded(
        &mut self,
        string_limit: u64,
        position_limit: u64,
    ) -> Result<String, GgufError> {
        let bytes = self.read_string_bytes_bounded(string_limit, position_limit)?;
        self.state.utf8 = Some(String::from_utf8(bytes));
        if matches!(self.state.utf8, Some(Err(_))) {
            return Err(GgufError::InvalidUtf8);
        }
        match self.state.utf8.take() {
            Some(Ok(value)) => Ok(value),
            _ => Err(GgufError::InvalidUtf8),
        }
    }
    fn skip_exact(&mut self, mut bytes: u64) -> Result<(), GgufError> {
        while bytes != 0 {
            let chunk = bytes.min(64 * 1024);
            self.state.pending_bytes = vec![0; to_usize(chunk)?];
            self.prefix_read(self.state.pending_bytes.len(), false)?;
            self.state.pending_bytes.clear();
            bytes -= chunk;
        }
        Ok(())
    }
}

impl<R: Read> CountingReader<'_, R> {
    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_i8(&mut self) -> Result<i8, GgufError> {
        Ok(i8::from_le_bytes(self.read_array()?))
    }

    fn read_u16(&mut self) -> Result<u16, GgufError> {
        let bytes = self.read_array()?;
        Ok(match self.state.byte_order {
            GgufByteOrder::Little => u16::from_le_bytes(bytes),
            GgufByteOrder::Big => u16::from_be_bytes(bytes),
        })
    }

    fn read_i16(&mut self) -> Result<i16, GgufError> {
        let bytes = self.read_array()?;
        Ok(match self.state.byte_order {
            GgufByteOrder::Little => i16::from_le_bytes(bytes),
            GgufByteOrder::Big => i16::from_be_bytes(bytes),
        })
    }

    fn read_u32(&mut self) -> Result<u32, GgufError> {
        let bytes = self.read_array()?;
        Ok(match self.state.byte_order {
            GgufByteOrder::Little => u32::from_le_bytes(bytes),
            GgufByteOrder::Big => u32::from_be_bytes(bytes),
        })
    }

    fn read_i32(&mut self) -> Result<i32, GgufError> {
        let bytes = self.read_array()?;
        Ok(match self.state.byte_order {
            GgufByteOrder::Little => i32::from_le_bytes(bytes),
            GgufByteOrder::Big => i32::from_be_bytes(bytes),
        })
    }

    fn read_f32(&mut self) -> Result<f32, GgufError> {
        let bytes = self.read_array()?;
        Ok(match self.state.byte_order {
            GgufByteOrder::Little => f32::from_le_bytes(bytes),
            GgufByteOrder::Big => f32::from_be_bytes(bytes),
        })
    }

    fn read_u64(&mut self) -> Result<u64, GgufError> {
        let bytes = self.read_array()?;
        Ok(match self.state.byte_order {
            GgufByteOrder::Little => u64::from_le_bytes(bytes),
            GgufByteOrder::Big => u64::from_be_bytes(bytes),
        })
    }

    fn read_i64(&mut self) -> Result<i64, GgufError> {
        let bytes = self.read_array()?;
        Ok(match self.state.byte_order {
            GgufByteOrder::Little => i64::from_le_bytes(bytes),
            GgufByteOrder::Big => i64::from_be_bytes(bytes),
        })
    }

    fn read_f64(&mut self) -> Result<f64, GgufError> {
        let bytes = self.read_array()?;
        Ok(match self.state.byte_order {
            GgufByteOrder::Little => f64::from_le_bytes(bytes),
            GgufByteOrder::Big => f64::from_be_bytes(bytes),
        })
    }
}

fn read_metadata_value<R: Read>(
    reader: &mut CountingReader<'_, R>,
    value_type: ValueType,
    limits: GgufLimits,
) -> Result<(), GgufError> {
    if value_type != ValueType::Array {
        reader.charge_values(1)?;
    }
    if let Some(bytes) = value_type.scalar_bytes() {
        reader.ensure_advance(bytes, "metadata bytes", limits.metadata_bytes)?;
    }
    let value = match value_type {
        ValueType::Uint8 => MetadataValue::Unsigned(reader.read_u8()? as u64),
        ValueType::Int8 => MetadataValue::Signed(reader.read_i8()? as i64),
        ValueType::Uint16 => MetadataValue::Unsigned(reader.read_u16()? as u64),
        ValueType::Int16 => MetadataValue::Signed(reader.read_i16()? as i64),
        ValueType::Uint32 => MetadataValue::Unsigned(reader.read_u32()? as u64),
        ValueType::Int32 => MetadataValue::Signed(reader.read_i32()? as i64),
        ValueType::Float32 => MetadataValue::Float32Bits(reader.read_u32()?),
        ValueType::Bool => match reader.read_u8()? {
            0 => MetadataValue::Bool(false),
            1 => MetadataValue::Bool(true),
            _ => return Err(GgufError::InvalidMetadata("invalid boolean")),
        },
        ValueType::String => {
            let bytes =
                reader.read_string_bytes_bounded(limits.string_bytes, limits.metadata_bytes)?;
            reader.state.utf8 = Some(String::from_utf8(bytes));
            match reader.state.utf8.take() {
                Some(Ok(value)) => MetadataValue::String(value),
                Some(Err(cause)) => MetadataValue::Bytes(cause.into_bytes().into_boxed_slice()),
                None => return Err(GgufError::InvalidMetadata("missing string reply")),
            }
        }
        ValueType::Array => {
            let array = read_metadata_array(reader, limits, 0)?;
            let value = MetadataValue::Array {
                element_type: array.element_type(),
                elements: array.len(),
            };
            reader.state.pending_metadata.array = Some(array);
            value
        }
        ValueType::Uint64 => MetadataValue::Unsigned(reader.read_u64()?),
        ValueType::Int64 => MetadataValue::Signed(reader.read_i64()?),
        ValueType::Float64 => MetadataValue::Float(reader.read_f64()?),
    };
    reader.state.pending_metadata.value = Some(value);
    Ok(())
}

fn read_metadata_array<R: Read>(
    reader: &mut CountingReader<'_, R>,
    limits: GgufLimits,
    depth: u32,
) -> Result<MetadataArray, GgufError> {
    reader.state.array_header = (depth, None, None);
    if depth >= limits.metadata_depth {
        return Err(GgufError::LimitExceeded {
            name: "metadata depth",
            value: u64::from(depth) + 1,
            limit: u64::from(limits.metadata_depth),
        });
    }
    reader.charge_values(1)?;
    reader.ensure_advance(12, "metadata bytes", limits.metadata_bytes)?;
    let element_type = ValueType::parse(reader.read_u32()?)?;
    reader.state.array_header.1 = Some(element_type);
    if element_type == ValueType::Array && reader.state.version != 3 {
        return Err(GgufError::NestedArraysVersionPending(reader.state.version));
    }
    let elements = reader.read_u64()?;
    reader.state.array_header.2 = Some(elements);
    enforce_limit("array element count", elements, limits.array_elements)?;
    reader.state.array_elements = reader
        .state
        .array_elements
        .checked_add(elements)
        .ok_or(GgufError::ArithmeticOverflow)?;
    enforce_limit(
        "aggregate array elements",
        reader.state.array_elements,
        limits.aggregate_array_elements,
    )?;
    let minimum_values = reader
        .state
        .metadata_values
        .checked_add(elements)
        .ok_or(GgufError::ArithmeticOverflow)?;
    enforce_limit("metadata values", minimum_values, limits.metadata_values)?;
    let minimum = match element_type {
        ValueType::Array => 12,
        ValueType::String => 8,
        _ => element_type
            .scalar_bytes()
            .ok_or(GgufError::InvalidMetadata("invalid array element type"))?,
    };
    let bytes = elements
        .checked_mul(minimum)
        .ok_or(GgufError::ArithmeticOverflow)?;
    reader.ensure_advance(bytes, "metadata bytes", limits.metadata_bytes)?;
    reader.ensure_available(bytes)?;
    let count = to_usize(elements)?;
    let value = match element_type {
        ValueType::Array => MetadataArray::Array(array_capacity(count)),
        ValueType::String => MetadataArray::String(Vec::new()),
        ValueType::Uint8 => MetadataArray::Uint8(array_capacity(count)),
        ValueType::Int8 => MetadataArray::Int8(array_capacity(count)),
        ValueType::Uint16 => MetadataArray::Uint16(array_capacity(count)),
        ValueType::Int16 => MetadataArray::Int16(array_capacity(count)),
        ValueType::Uint32 => MetadataArray::Uint32(array_capacity(count)),
        ValueType::Int32 => MetadataArray::Int32(array_capacity(count)),
        ValueType::Float32 => MetadataArray::Float32(array_capacity(count)),
        ValueType::Bool => MetadataArray::Bool(array_capacity(count)),
        ValueType::Uint64 => MetadataArray::Uint64(array_capacity(count)),
        ValueType::Int64 => MetadataArray::Int64(array_capacity(count)),
        ValueType::Float64 => MetadataArray::Float64(array_capacity(count)),
    };
    reader.state.array_frames.push(ArrayFrame {
        value,
        element_type,
        elements,
        next: 0,
        depth,
    });
    if element_type != ValueType::Array {
        reader.charge_values(elements)?;
    }
    for _ in 0..elements {
        match element_type {
            ValueType::Array => {
                let child = read_metadata_array(reader, limits, depth + 1)?;
                if let Some(ArrayFrame {
                    value: MetadataArray::Array(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(child);
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing array parent"));
                }
            }
            ValueType::String => {
                let bytes =
                    reader.read_string_bytes_bounded(limits.string_bytes, limits.metadata_bytes)?;
                if let Some(ArrayFrame {
                    value: MetadataArray::String(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(bytes.into_boxed_slice());
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing string array"));
                }
            }
            ValueType::Uint8 => {
                let value = reader.read_u8()?;
                if let Some(ArrayFrame {
                    value: MetadataArray::Uint8(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(value);
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing scalar array"));
                }
            }
            ValueType::Int8 => {
                let value = reader.read_i8()?;
                if let Some(ArrayFrame {
                    value: MetadataArray::Int8(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(value);
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing scalar array"));
                }
            }
            ValueType::Uint16 => {
                let value = reader.read_u16()?;
                if let Some(ArrayFrame {
                    value: MetadataArray::Uint16(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(value);
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing scalar array"));
                }
            }
            ValueType::Int16 => {
                let value = reader.read_i16()?;
                if let Some(ArrayFrame {
                    value: MetadataArray::Int16(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(value);
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing scalar array"));
                }
            }
            ValueType::Uint32 => {
                let value = reader.read_u32()?;
                if let Some(ArrayFrame {
                    value: MetadataArray::Uint32(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(value);
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing scalar array"));
                }
            }
            ValueType::Int32 => {
                let value = reader.read_i32()?;
                if let Some(ArrayFrame {
                    value: MetadataArray::Int32(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(value);
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing scalar array"));
                }
            }
            ValueType::Float32 => {
                let value = reader.read_f32()?;
                if let Some(ArrayFrame {
                    value: MetadataArray::Float32(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(value);
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing scalar array"));
                }
            }
            ValueType::Bool => {
                let value = match reader.read_u8()? {
                    0 => false,
                    1 => true,
                    _ => return Err(GgufError::InvalidMetadata("invalid boolean")),
                };
                if let Some(ArrayFrame {
                    value: MetadataArray::Bool(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(value);
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing scalar array"));
                }
            }
            ValueType::Uint64 => {
                let value = reader.read_u64()?;
                if let Some(ArrayFrame {
                    value: MetadataArray::Uint64(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(value);
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing scalar array"));
                }
            }
            ValueType::Int64 => {
                let value = reader.read_i64()?;
                if let Some(ArrayFrame {
                    value: MetadataArray::Int64(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(value);
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing scalar array"));
                }
            }
            ValueType::Float64 => {
                let value = reader.read_f64()?;
                if let Some(ArrayFrame {
                    value: MetadataArray::Float64(values),
                    next,
                    ..
                }) = reader.state.array_frames.last_mut()
                {
                    values.push(value);
                    *next += 1;
                } else {
                    return Err(GgufError::InvalidMetadata("missing scalar array"));
                }
            }
        }
        record_array_item();
    }
    match reader.state.array_frames.pop() {
        Some(frame)
            if frame.next == frame.elements
                && frame.depth == depth
                && frame.element_type == element_type =>
        {
            Ok(frame.value)
        }
        Some(frame) => {
            reader.state.array_frames.push(frame);
            Err(GgufError::InvalidMetadata("incomplete array"))
        }
        None => Err(GgufError::InvalidMetadata("missing array frame")),
    }
}

fn parse<R: Read>(
    original: &mut GgufReadConstruction<R>,
    directory: Option<DirectoryLoan<'_, '_>>,
) -> Result<(), ReadFailure> {
    original.state.parser_entered = true;
    let limits = original.limits;
    enforce_limit(
        "metadata depth configuration",
        u64::from(limits.metadata_depth),
        64,
    )?;
    let file_len = original
        .input
        .file_len()
        .ok_or(GgufError::InvalidMetadata("missing input length"))?;
    let mut reader = CountingReader {
        input: &mut original.input,
        state: &mut original.state,
        limits,
        file_len,
    };
    if reader.read_array::<4>()? != GGUF_MAGIC {
        return Err(GgufError::InvalidMagic.into());
    }
    let version_bytes = reader.read_array::<4>()?;
    let (little_version, big_version) = (
        u32::from_le_bytes(version_bytes),
        u32::from_be_bytes(version_bytes),
    );
    let (version, byte_order) = match (little_version, big_version) {
        (2 | 3, _) => (little_version, GgufByteOrder::Little),
        (_, 3) => (3, GgufByteOrder::Big),
        (_, 2) => return Err(GgufError::UnsupportedVersionByteOrder(2).into()),
        _ => return Err(GgufError::UnsupportedVersion(little_version).into()),
    };
    reader.state.version = version;
    reader.state.byte_order = byte_order;
    let tensor_count = reader.read_u64()?;
    let metadata_count = reader.read_u64()?;
    enforce_limit("tensor count", tensor_count, limits.tensors)?;
    enforce_limit(
        "metadata entry count",
        metadata_count,
        limits.metadata_entries,
    )?;
    let metadata_minimum = metadata_count
        .checked_mul(14)
        .ok_or(GgufError::ArithmeticOverflow)?;
    reader.ensure_advance(metadata_minimum, "metadata bytes", limits.metadata_bytes)?;
    reader.ensure_available(metadata_minimum)?;
    reader
        .state
        .metadata
        .reserve_exact(to_usize(metadata_count)?);
    for _ in 0..metadata_count {
        reader.state.pending_metadata.key =
            Some(reader.read_string_bounded(limits.string_bytes, limits.metadata_bytes)?);
        let key = reader
            .state
            .pending_metadata
            .key
            .as_ref()
            .ok_or(GgufError::InvalidMetadata("missing metadata key"))?;
        // The key grammar is the reader's original one: a key is any valid UTF-8 string within the
        // string and metadata byte limits that is neither empty nor a duplicate. No segment, case
        // or charset rule applies; real writers emit keys outside the specification's
        // `lower_snake_case` text (llama.cpp names architectures such as `gemma4-assistant`), and
        // refusing them is not a decision this reader has taken.
        if key.is_empty() {
            return Err(GgufError::InvalidMetadata("empty metadata key").into());
        }
        if !reader.state.keys.insert(key.clone()) {
            return Err(GgufError::DuplicateMetadataKey(key.clone()).into());
        }
        reader.ensure_advance(4, "metadata bytes", limits.metadata_bytes)?;
        let value_type = ValueType::parse(reader.read_u32()?)?;
        reader.state.pending_metadata.value_type = Some(value_type);
        read_metadata_value(&mut reader, value_type, limits)?;
        enforce_limit(
            "metadata bytes",
            reader.state.position,
            limits.metadata_bytes,
        )?;
        if let Some(array) = reader.state.pending_metadata.array.take() {
            let key = reader
                .state
                .pending_metadata
                .key
                .as_ref()
                .ok_or(GgufError::InvalidMetadata("missing array key"))?;
            reader.state.arrays.push((key.clone(), array));
        }
        let key = reader
            .state
            .pending_metadata
            .key
            .take()
            .ok_or(GgufError::InvalidMetadata("missing metadata key"))?;
        let value = reader
            .state
            .pending_metadata
            .value
            .take()
            .ok_or(GgufError::InvalidMetadata("missing metadata value"))?;
        reader.state.metadata.push(MetadataEntry {
            key,
            value_type,
            value,
        });
        reader.state.pending_metadata.value_type = None;
    }
    let tensor_minimum = tensor_count
        .checked_mul(25)
        .ok_or(GgufError::ArithmeticOverflow)?;
    reader.ensure_advance(tensor_minimum, "metadata bytes", limits.metadata_bytes)?;
    reader.ensure_available(tensor_minimum)?;
    reader.state.tensors.reserve_exact(to_usize(tensor_count)?);
    for _ in 0..tensor_count {
        reader.state.pending_tensor.name =
            Some(reader.read_string_bounded(limits.string_bytes, limits.metadata_bytes)?);
        let name = reader
            .state
            .pending_tensor
            .name
            .as_ref()
            .ok_or(GgufError::InvalidTensor("missing tensor name"))?;
        if name.is_empty() {
            return Err(GgufError::InvalidTensor("empty tensor name").into());
        }
        if name.len() > 64 || name.contains('\0') {
            return Err(GgufError::InvalidTensor("invalid tensor name").into());
        }
        if !reader.state.names.insert(name.clone()) {
            return Err(GgufError::DuplicateTensorName(name.clone()).into());
        }
        reader.ensure_advance(4, "metadata bytes", limits.metadata_bytes)?;
        let dimension_count = reader.read_u32()?;
        reader.state.pending_tensor.rank = Some(dimension_count);
        if dimension_count > limits.tensor_dimensions {
            return Err(GgufError::InvalidTensor("invalid dimension count").into());
        }
        let descriptor_bytes = u64::from(dimension_count)
            .checked_mul(8)
            .and_then(|bytes| bytes.checked_add(12))
            .ok_or(GgufError::ArithmeticOverflow)?;
        reader.ensure_advance(descriptor_bytes, "metadata bytes", limits.metadata_bytes)?;
        reader
            .state
            .pending_tensor
            .dimensions
            .reserve_exact(dimension_count as usize);
        reader.state.pending_tensor.elements = 1;
        for _ in 0..dimension_count {
            let dimension = reader.read_u64()?;
            reader.state.pending_tensor.dimensions.push(dimension);
        }
        let raw_type = reader.read_u32()?;
        reader.state.pending_tensor.raw_type = Some(raw_type);
        let quantization = QuantizationType::parse(raw_type)?;
        reader.state.pending_tensor.quantization = Some(quantization);
        let relative_offset = reader.read_u64()?;
        reader.state.pending_tensor.relative_offset = Some(relative_offset);
        if reader.state.pending_tensor.dimensions.contains(&0) {
            reader.state.pending_tensor.elements = 0;
        } else {
            for dimension in &reader.state.pending_tensor.dimensions {
                reader.state.pending_tensor.elements = reader
                    .state
                    .pending_tensor
                    .elements
                    .checked_mul(*dimension)
                    .ok_or(GgufError::ArithmeticOverflow)?;
            }
        }
        let (block_elements, block_bytes) = quantization.storage();
        if reader
            .state
            .pending_tensor
            .dimensions
            .first()
            .copied()
            .unwrap_or(1)
            % block_elements
            != 0
        {
            return Err(GgufError::InvalidTensor(
                "innermost dimension is not divisible by the storage block",
            )
            .into());
        }
        let byte_len = reader
            .state
            .pending_tensor
            .elements
            .checked_div(block_elements)
            .and_then(|blocks| blocks.checked_mul(block_bytes))
            .ok_or(GgufError::ArithmeticOverflow)?;
        reader.state.pending_tensor.byte_len = Some(byte_len);
        let name = reader
            .state
            .pending_tensor
            .name
            .take()
            .ok_or(GgufError::InvalidTensor("missing tensor name"))?;
        let dimensions = std::mem::take(&mut reader.state.pending_tensor.dimensions);
        reader.state.tensors.push(TensorDescriptor {
            name,
            dimensions,
            quantization,
            relative_offset,
            byte_len,
        });
        reader.state.pending_tensor.rank = None;
        reader.state.pending_tensor.raw_type = None;
        reader.state.pending_tensor.quantization = None;
        reader.state.pending_tensor.relative_offset = None;
        reader.state.pending_tensor.byte_len = None;
    }
    let alignment = metadata_alignment(&reader.state.metadata)?;
    reader.state.alignment = Some(alignment);
    let data_offset = align_up(reader.state.position, alignment)?;
    reader.state.data_offset = Some(data_offset);
    enforce_limit("metadata bytes", data_offset, limits.metadata_bytes)?;
    if data_offset > file_len {
        return Err(GgufError::Truncated.into());
    }
    reader.skip_exact(data_offset - reader.state.position)?;
    reader.validate_ranges(data_offset, alignment)?;
    for tensor in &reader.state.tensors {
        let start = data_offset
            .checked_add(tensor.relative_offset)
            .ok_or(GgufError::ArithmeticOverflow)?;
        reader.state.ranges.push((start, start + tensor.byte_len));
    }
    reader.state.watermark = Some(Arc::new(AtomicU64::new(reader.state.position)));
    if reader.state.header_only {
        return Ok(());
    }
    if let Some(target) = directory {
        let watermark = reader
            .state
            .watermark
            .as_ref()
            .ok_or(GgufError::InvalidMetadata("missing watermark"))?;
        let view = GgufDirectoryView {
            file: reader.input.file(),
            tensors: &reader.state.tensors,
            data_offset,
            watermark,
        };
        match target {
            DirectoryLoan::Reader(target) => target.enter(view),
            DirectoryLoan::Frozen(target) => target.enter(
                view,
                crate::recognise::family_of_metadata(&reader.state.metadata),
            ),
        }
        .map_err(ReadFailure::Directory)?;
    }
    reader.consume_to_end()?;
    if reader.state.position != file_len {
        return Err(GgufError::LengthMismatch {
            declared: file_len,
            observed: reader.state.position,
        }
        .into());
    }
    let digests = reader.digests()?;
    original.document = Some(GgufDocument {
        version,
        byte_order,
        file_len,
        data_offset,
        digest: digests.file,
        tensor_digests: digests.tensors,
        tensor_leaves: digests.leaves,
        metadata: std::mem::take(&mut reader.state.metadata),
        arrays: std::mem::take(&mut reader.state.arrays),
        tensors: std::mem::take(&mut reader.state.tensors),
    });
    Ok(())
}

enum ReadFailure {
    Format(GgufError),
    Directory(DirectoryInterrupted),
    WorkerPanic,
}
impl From<GgufError> for ReadFailure {
    fn from(error: GgufError) -> Self {
        Self::Format(error)
    }
}

impl GgufDocument {
    pub fn read<R: Read>(
        original: &mut GgufReadConstruction<R>,
        directory: Option<&mut OriginalDirectoryTarget<'_>>,
    ) -> Result<(), GgufReadInterrupted> {
        if let Some(cause) = original.interrupted {
            return Err(cause);
        }
        if original.phase != ReadPhase::Initial {
            original.interrupted = Some(GgufReadInterrupted::Reentry);
            return Err(GgufReadInterrupted::Reentry);
        }
        original.phase = ReadPhase::Entered;
        match catch_unwind(AssertUnwindSafe(|| {
            original.input.prepare(&mut original.state)?;
            parse(original, directory.map(DirectoryLoan::Reader))
        })) {
            Ok(Ok(())) => {
                original.phase = ReadPhase::Complete;
                Ok(())
            }
            Ok(Err(ReadFailure::Format(cause))) => {
                original.state.error = Some(cause);
                original.interrupted = Some(GgufReadInterrupted::Source);
                Err(GgufReadInterrupted::Source)
            }
            Ok(Err(ReadFailure::Directory(cause))) => {
                original.interrupted = Some(GgufReadInterrupted::Directory(cause));
                Err(GgufReadInterrupted::Directory(cause))
            }
            Ok(Err(ReadFailure::WorkerPanic)) => {
                original.interrupted = Some(GgufReadInterrupted::Panic);
                Err(GgufReadInterrupted::Panic)
            }
            Err(payload) => {
                original.state.panic = Some(payload);
                original.interrupted = Some(GgufReadInterrupted::Panic);
                Err(GgufReadInterrupted::Panic)
            }
        }
    }
}

impl GgufHeader {
    /// **Reads a file's header and tensor directory alone** (ADR-0070): the metadata, the tensors' names, types,
    /// dimensions and ranges, checked under `limits` and against the file's length, and no payload byte, so no digest.
    /// What a start-up decision reads to recognise a model before its admission hashes the file whole.
    ///
    /// # Errors
    ///
    /// The reader's refusal, as [`GgufDocument::read`] gives it.
    pub fn read<R: Read>(
        original: &mut GgufReadConstruction<R>,
    ) -> Result<Self, GgufReadInterrupted> {
        if let Some(cause) = original.interrupted {
            return Err(cause);
        }
        if original.phase != ReadPhase::Initial {
            original.interrupted = Some(GgufReadInterrupted::Reentry);
            return Err(GgufReadInterrupted::Reentry);
        }
        original.phase = ReadPhase::Entered;
        original.state.header_only = true;
        let reply = catch_unwind(AssertUnwindSafe(|| {
            original.input.prepare(&mut original.state)?;
            parse(original, None)
        }));
        let failure = match reply {
            Ok(Ok(())) => {
                original.phase = ReadPhase::Complete;
                let file_len = original.input.file_len().unwrap_or(0);
                let state = &mut original.state;
                return Ok(Self {
                    version: state.version,
                    file_len,
                    data_offset: state.data_offset.unwrap_or(0),
                    metadata: std::mem::take(&mut state.metadata),
                    arrays: std::mem::take(&mut state.arrays),
                    tensors: std::mem::take(&mut state.tensors),
                });
            }
            Ok(Err(ReadFailure::Format(cause))) => {
                original.state.error = Some(cause);
                GgufReadInterrupted::Source
            }
            Ok(Err(ReadFailure::Directory(cause))) => GgufReadInterrupted::Directory(cause),
            Ok(Err(ReadFailure::WorkerPanic)) => GgufReadInterrupted::Panic,
            Err(payload) => {
                original.state.panic = Some(payload);
                GgufReadInterrupted::Panic
            }
        };
        original.interrupted = Some(failure);
        Err(failure)
    }
}

impl<R: Read> CountingReader<'_, R> {
    fn validate_ranges(&mut self, data_offset: u64, alignment: u64) -> Result<(), GgufError> {
        self.state
            .validation_ranges
            .reserve_exact(self.state.tensors.len());
        for (index, tensor) in self.state.tensors.iter().enumerate() {
            if tensor.relative_offset % alignment != 0 {
                return Err(GgufError::InvalidTensor("unaligned tensor offset"));
            }
            let start = data_offset
                .checked_add(tensor.relative_offset)
                .ok_or(GgufError::ArithmeticOverflow)?;
            let end = start
                .checked_add(tensor.byte_len)
                .ok_or(GgufError::ArithmeticOverflow)?;
            if end > self.file_len {
                return Err(GgufError::TensorOutOfFile(tensor.name.clone()));
            }
            self.state.validation_ranges.push((start, end, index));
        }
        self.state
            .validation_ranges
            .sort_unstable_by_key(|range| range.0);
        let mut previous: Option<(u64, u64, usize)> = None;
        for range in &self.state.validation_ranges {
            if range.0 == range.1 {
                continue;
            }
            if let Some(prior) = previous
                && prior.1 > range.0
            {
                return Err(GgufError::OverlappingTensors {
                    first: self.state.tensors[prior.2].name.clone(),
                    second: self.state.tensors[range.2].name.clone(),
                });
            }
            previous = Some(*range);
        }
        Ok(())
    }
}

/// A stretch of the payload that ends where a leaf does, and the leaves in it: the place of each among all of the tensors', in
/// file order, and its bytes here.
struct Filled {
    bytes: Vec<u8>,
    length: usize,
    offset: u64,
    leaves: Vec<(usize, std::ops::Range<usize>)>,
}

/// One of the threads that hash the tensors' leaves.
struct LeafWorker {
    digests: Vec<(usize, ChunkDigest)>,
    current: Option<Filled>,
    panic: Option<Box<dyn Any + Send>>,
    join_panic: Option<Box<dyn Any + Send>>,
    entered: bool,
    returned: bool,
    #[cfg(test)]
    panic_after_receive: bool,
}

impl LeafWorker {
    const fn new() -> Self {
        Self {
            digests: Vec::new(),
            current: None,
            panic: None,
            join_panic: None,
            entered: false,
            returned: false,
            #[cfg(test)]
            panic_after_receive: false,
        }
    }

    fn run(
        &mut self,
        filled: &std::sync::Mutex<mpsc::Receiver<Filled>>,
        release: &mpsc::Sender<Filled>,
        stopped: &std::sync::atomic::AtomicBool,
    ) {
        self.entered = true;
        let reply = catch_unwind(AssertUnwindSafe(|| {
            loop {
                // a worker that panicked holds no lock: it hashes outside of it
                let next = filled.lock().map(|own| own.recv());
                let Ok(Ok(own)) = next else {
                    return;
                };
                let own = self.current.insert(own);
                #[cfg(test)]
                if self.panic_after_receive {
                    std::panic::panic_any(29_u64);
                }
                for (at, range) in &own.leaves {
                    let digest = Sha256::digest(&own.bytes[range.clone()]).into();
                    self.digests.push((*at, digest));
                }
                if let Some(own) = self.current.take() {
                    let _ = release.send(own);
                }
            }
        }));
        match reply {
            Ok(()) => self.returned = true,
            Err(payload) => {
                self.panic = Some(payload);
                stopped.store(true, AtomicOrdering::Release);
            }
        }
    }
}

/// **The payload's one pass**: the reading thread fills stretches that end where a leaf does, any free worker hashes the leaves of
/// one, and what no tensor holds is hashed where it is read. So neither the number of workers nor how the file answers a
/// read is seen in a digest.
struct LeafPipeline {
    workers: Vec<LeafWorker>,
    /// The leaves of the runs of bytes no tensor holds, hashed as they are read.
    beside: LeafStream,
    /// The stretch being read, there after a refusal too.
    filling: Option<Filled>,
    last_read: Option<Result<usize, io::Error>>,
    transient: Option<io::Error>,
    panic: Option<Box<dyn Any + Send>>,
    stopped: std::sync::atomic::AtomicBool,
    /// Tests: how many workers hash, in place of the host's figure.
    #[cfg(test)]
    threads: Option<usize>,
    #[cfg(test)]
    fail_second_spawn: bool,
}

impl LeafPipeline {
    fn new() -> Self {
        Self {
            workers: Vec::new(),
            beside: LeafStream::default(),
            filling: None,
            last_read: None,
            transient: None,
            panic: None,
            stopped: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            threads: None,
            #[cfg(test)]
            fail_second_spawn: false,
        }
    }

    fn first_panic(&self) -> Option<GgufRefusalView<'_>> {
        let workers = self.workers.iter();
        self.panic
            .as_deref()
            .or_else(|| {
                { workers }.find_map(|own| own.panic.as_deref().or(own.join_panic.as_deref()))
            })
            .map(|payload| GgufRefusalView::Panic(RetainedPanicView::new(payload)))
    }

    fn threads(&self) -> usize {
        #[cfg(test)]
        if let Some(own) = self.threads {
            return own;
        }
        tenta_execution_artifact::leaf_threads()
    }

    /// Tests: whether threads hashed here, and every one of them ended on its own.
    #[cfg(test)]
    fn hashed(&self) -> bool {
        !self.workers.is_empty() && self.workers.iter().all(|own| own.entered && own.returned)
    }
}

/// What the next bytes of the payload are.
enum Piece {
    Leaf { at: usize, length: usize },
    Beside { length: usize, ends: bool },
}

/// The leaves of the tensors in file order and what lies between them, from the payload's first byte.
struct Pieces<'a> {
    ranges: &'a [(u64, u64)],
    order: &'a [usize],
    file_len: u64,
    position: u64,
    leaf: usize,
}

impl Pieces<'_> {
    /// Whether a tensor, an empty one too, begins at the next byte.
    fn at_a_tensor(&self) -> bool {
        let next = { self.order.first() }.and_then(|own| self.ranges.get(*own));
        next.is_some_and(|own| own.0 <= self.position)
    }

    /// The next piece of at most `room` bytes, or none where the file ends or a leaf has no room.
    fn next(&mut self, room: usize) -> Option<Piece> {
        while let Some(&(_, end)) = { self.order.first() }.and_then(|own| self.ranges.get(*own))
            && end <= self.position
        {
            self.order = &self.order[1..];
        }
        let next = { self.order.first() }.and_then(|own| self.ranges.get(*own));
        let (start, end) = next.copied().unwrap_or((self.file_len, self.file_len));
        let piece = if self.position < start {
            let left = usize::try_from(start - self.position).unwrap_or(usize::MAX);
            Piece::Beside {
                length: left.min(room),
                ends: left <= room,
            }
        } else {
            let past = (self.position - start) % TREE_CHUNK_BYTES;
            let length =
                usize::try_from((end - self.position).min(TREE_CHUNK_BYTES - past)).ok()?;
            if length > room {
                return None;
            }
            let at = self.leaf;
            Piece::Leaf { at, length }
        };
        match piece {
            Piece::Beside { length: 0, .. } | Piece::Leaf { length: 0, .. } => return None,
            Piece::Beside { length, .. } => self.position += length as u64,
            Piece::Leaf { length, .. } => {
                self.position += length as u64;
                self.leaf += 1;
            }
        }
        Some(piece)
    }
}

impl<R: Read> CountingReader<'_, R> {
    /// Fills `filled` up to `wanted` bytes, or to the source's end. A refusal leaves what was read there.
    fn fill(
        input: &mut OriginalInput<R>,
        (last_read, transient): (
            &mut Option<Result<usize, io::Error>>,
            &mut Option<io::Error>,
        ),
        filled: &mut Filled,
        wanted: usize,
    ) -> Result<(), GgufError> {
        while filled.length < wanted {
            let reply = last_read.insert(input.read(&mut filled.bytes[filled.length..wanted]));
            match reply {
                Ok(0) => break,
                Ok(count) if *count <= wanted - filled.length => filled.length += *count,
                Ok(_) => {
                    return Err(GgufError::InvalidMetadata(
                        "reader returned an invalid count",
                    ));
                }
                Err(cause) => {
                    let again = cause.kind() == io::ErrorKind::Interrupted;
                    let Some(Err(cause)) = last_read.take() else {
                        return Err(GgufError::InvalidMetadata("missing payload read reply"));
                    };
                    if !again {
                        return Err(GgufError::Io(cause));
                    }
                    transient.get_or_insert(cause);
                }
            }
        }
        Ok(())
    }

    fn consume_to_end(&mut self) -> Result<(), ReadFailure> {
        const BUFFER_BYTES: usize = 4 * TREE_CHUNK_BYTES as usize;
        let state = &mut *self.state;
        state.order.extend(0..state.ranges.len());
        let ranges = &state.ranges;
        state
            .order
            .sort_unstable_by_key(|index| ranges.get(*index).copied());
        let lengths = state.ranges.iter().map(|(start, end)| end - start);
        let count = to_usize(lengths.map(|own| own.div_ceil(TREE_CHUNK_BYTES)).sum())?;
        let threads = state.pipeline.threads().clamp(1, count.max(1));
        let LeafPipeline {
            workers,
            beside,
            filling,
            last_read,
            transient,
            panic,
            stopped,
            #[cfg(test)]
            fail_second_spawn,
            ..
        } = &mut state.pipeline;
        #[cfg(test)]
        let fail_second_spawn = *fail_second_spawn;
        workers.extend((0..threads).map(|_| LeafWorker::new()));
        let mut pieces = Pieces {
            ranges: &state.ranges,
            order: &state.order,
            file_len: self.file_len,
            position: state.position,
            leaf: 0,
        };
        if pieces.at_a_tensor() {
            beside.cut();
        }
        // every stretch there is has room in the channel, so the reading thread never waits to hand one over
        let buffers = threads + 2;
        let (send, receive) = mpsc::sync_channel::<Filled>(buffers);
        let receive = std::sync::Mutex::new(receive);
        let (release, released) = mpsc::channel::<Filled>();
        let stopped = &*stopped;
        let mut read_error = None;
        let joined = std::thread::scope(|scope| {
            let mut spawned = Vec::with_capacity(threads);
            let reply = catch_unwind(AssertUnwindSafe(|| {
                for (at, own) in workers.iter_mut().enumerate() {
                    #[cfg(test)]
                    if at == 1 && fail_second_spawn {
                        std::panic::panic_any("second worker spawn frontier");
                    }
                    let _ = at;
                    let (receive, release) = (&receive, release.clone());
                    spawned.push(scope.spawn(move || own.run(receive, &release, stopped)));
                }
                // with every worker gone nobody gives a stretch back, and the wait for one ends
                drop(release);
                let (mut made, mut spare) = (0, None::<Filled>);
                while !stopped.load(AtomicOrdering::Acquire) {
                    let own = match spare.take().map_or_else(|| released.try_recv(), Ok) {
                        Ok(own) => own,
                        Err(_) if made < buffers => {
                            made += 1;
                            Filled {
                                bytes: vec![0; BUFFER_BYTES],
                                length: 0,
                                offset: 0,
                                leaves: Vec::new(),
                            }
                        }
                        Err(_) => match released.recv() {
                            Ok(own) => own,
                            Err(_) => break,
                        },
                    };
                    let own = filling.insert(own);
                    (own.offset, own.length) = (state.position, 0);
                    own.leaves.clear();
                    let (mut wanted, mut runs) = (0, Vec::new());
                    while let Some(piece) = pieces.next(BUFFER_BYTES - wanted) {
                        wanted += match piece {
                            Piece::Leaf { at, length } => {
                                own.leaves.push((at, wanted..wanted + length));
                                length
                            }
                            Piece::Beside { length, ends } => {
                                runs.push((wanted..wanted + length, ends));
                                length
                            }
                        };
                    }
                    // behind the last piece a source may still answer bytes, which its length does not know
                    let whole = wanted > 0;
                    let asked = if whole { wanted } else { BUFFER_BYTES };
                    if let Err(cause) = Self::fill(self.input, (last_read, transient), own, asked) {
                        read_error = Some(cause);
                        break;
                    }
                    let Some(position) = state.position.checked_add(own.length as u64) else {
                        read_error = Some(GgufError::ArithmeticOverflow);
                        break;
                    };
                    state.position = position;
                    if let Some(watermark) = state.watermark.as_ref() {
                        watermark.store(position, AtomicOrdering::Release);
                    }
                    if own.length < asked {
                        break;
                    }
                    for (run, ends) in runs {
                        beside.update(&own.bytes[run]);
                        if ends {
                            beside.cut();
                        }
                    }
                    let own = filling.take();
                    if let Some(own) = own {
                        if own.leaves.is_empty() {
                            spare = Some(own);
                        } else if send.send(own).is_err() {
                            break;
                        }
                    }
                }
            }));
            if let Err(payload) = reply {
                *panic = Some(payload);
            }
            // the workers end behind the last stretch
            drop(send);
            { spawned.into_iter() }
                .map(|own| own.join())
                .collect::<Vec<_>>()
        });
        for (own, reply) in workers.iter_mut().zip(joined) {
            own.join_panic = reply.err();
        }
        beside.cut();
        if let Some(error) = read_error {
            return Err(ReadFailure::Format(error));
        }
        if state.pipeline.first_panic().is_some() {
            return Err(ReadFailure::WorkerPanic);
        }
        Ok(())
    }

    /// The digests over the leaves the pass left: each tensor's leaves and digest, in the directory's order, and the file's.
    fn digests(&mut self) -> Result<Digests, GgufError> {
        const BROKEN: GgufError =
            GgufError::InvalidMetadata("the leaves of the payload do not match it");
        let state = &mut *self.state;
        let mut all = { state.pipeline.workers.iter_mut() }
            .flat_map(|own| std::mem::take(&mut own.digests))
            .collect::<Vec<_>>();
        all.sort_unstable_by_key(|own| own.0);
        if all.iter().enumerate().any(|(at, own)| at != own.0) {
            return Err(BROKEN);
        }
        let mut rest = all.into_iter().map(|own| own.1);
        let mut tensors = vec![(Vec::new(), [0; 32]); state.ranges.len()];
        let mut extents = Vec::with_capacity(state.ranges.len());
        for index in &state.order {
            let (offset, end) = *state.ranges.get(*index).ok_or(BROKEN)?;
            let length = end - offset;
            let own = { rest.by_ref() }
                .take(to_usize(length.div_ceil(TREE_CHUNK_BYTES))?)
                .collect::<Vec<_>>();
            let digest = source_tree_digest(length, &own).map_err(|_| BROKEN)?;
            extents.push(SourceExtent {
                offset,
                length,
                digest,
            });
            *tensors.get_mut(*index).ok_or(BROKEN)? = (own, digest);
        }
        let beside = std::mem::take(&mut state.pipeline.beside).finish();
        let file = file_tree_digest(self.file_len, &beside, &extents).map_err(|_| BROKEN)?;
        let (leaves, digests) = tensors.into_iter().unzip();
        Ok(Digests {
            file,
            tensors: digests,
            leaves,
        })
    }
}

/// What a file is admitted with.
struct Digests {
    file: [u8; 32],
    tensors: Vec<[u8; 32]>,
    leaves: Vec<Vec<ChunkDigest>>,
}

enum DirectoryLoan<'call, 'target> {
    Reader(&'call mut OriginalDirectoryTarget<'target>),
    Frozen(&'call mut super::frozen::OriginalFrozenDirectoryTarget<'target>),
}

pub(crate) enum FrozenInputFailure {
    Read(GgufReadInterrupted),
}

pub(crate) fn read_frozen(
    original: &mut GgufReadConstruction<io::Empty>,
    directory: Option<&mut super::frozen::OriginalFrozenDirectoryTarget<'_>>,
) -> Result<(), FrozenInputFailure> {
    if let Some(cause) = original.interrupted {
        return Err(FrozenInputFailure::Read(cause));
    }
    if original.phase != ReadPhase::Initial {
        original.interrupted = Some(GgufReadInterrupted::Reentry);
        return Err(FrozenInputFailure::Read(GgufReadInterrupted::Reentry));
    }
    original.phase = ReadPhase::Entered;
    if let OriginalInput::Path(path) = &mut original.input {
        path.capacity = 1024 * 1024;
    }
    let reply = catch_unwind(AssertUnwindSafe(|| {
        original.input.prepare(&mut original.state)?;
        parse(original, directory.map(DirectoryLoan::Frozen))
    }));
    match reply {
        Ok(Ok(())) => {
            original.phase = ReadPhase::Complete;
            Ok(())
        }
        Ok(Err(ReadFailure::Format(cause))) => {
            original.state.error = Some(cause);
            original.interrupted = Some(GgufReadInterrupted::Source);
            Err(FrozenInputFailure::Read(GgufReadInterrupted::Source))
        }
        Ok(Err(ReadFailure::Directory(cause))) => {
            original.interrupted = Some(GgufReadInterrupted::Directory(cause));
            Err(FrozenInputFailure::Read(GgufReadInterrupted::Directory(
                cause,
            )))
        }
        Ok(Err(ReadFailure::WorkerPanic)) => {
            original.interrupted = Some(GgufReadInterrupted::Panic);
            Err(FrozenInputFailure::Read(GgufReadInterrupted::Panic))
        }
        Err(payload) => {
            original.state.panic = Some(payload);
            original.interrupted = Some(GgufReadInterrupted::Panic);
            Err(FrozenInputFailure::Read(GgufReadInterrupted::Panic))
        }
    }
}

impl GgufReadReady<io::Empty> {
    pub(crate) const fn path_file(&self) -> Option<&File> {
        match &self.original.input {
            CompletedInput::Path(path) => Some(&path.file),
            _ => None,
        }
    }
    pub(crate) fn is_path(&self) -> bool {
        matches!(self.original.input, CompletedInput::Path(_))
    }
    pub(crate) fn into_path(self) -> PathReadCompletion {
        let GgufReadCompleted {
            input,
            limits,
            state,
            document,
        } = self.original;
        match input {
            CompletedInput::Path(input) => PathReadCompletion::Ready(CompletedPathRead {
                input,
                limits,
                state,
                document,
            }),
            input => PathReadCompletion::WrongInput(Self {
                original: GgufReadCompleted {
                    input,
                    limits,
                    state,
                    document,
                },
            }),
        }
    }
}

impl<R: Read> GgufReadConstruction<R> {
    #[cfg(test)]
    pub(super) fn fixture_document_mut(&mut self) -> Option<&mut GgufDocument> {
        self.document.as_mut()
    }
}

#[cfg(test)]
mod ownership_tests {
    use super::*;
    use std::io::Cursor;
    use std::sync::atomic::AtomicUsize;

    fn metadata_file(keys: &[&[u8]]) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&(keys.len() as u64).to_le_bytes());
        for key in keys {
            bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
            bytes.extend_from_slice(key);
            bytes.extend_from_slice(&(ValueType::Uint32 as u32).to_le_bytes());
            bytes.extend_from_slice(&17_u32.to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes
    }

    #[test]
    fn ready_keeps_the_original_reader_backing_transient_cause_and_lifetime() {
        struct RetainedReader {
            cursor: Cursor<Vec<u8>>,
            dropped: Arc<std::sync::atomic::AtomicBool>,
            interrupted: bool,
        }
        impl Read for RetainedReader {
            fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
                if !self.interrupted {
                    self.interrupted = true;
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "original transient cause",
                    ));
                }
                self.cursor.read(destination)
            }
        }
        impl Drop for RetainedReader {
            fn drop(&mut self) {
                self.dropped.store(true, AtomicOrdering::Relaxed);
            }
        }
        let bytes = metadata_file(&[b"a"]);
        let file_len = bytes.len() as u64;
        let backing = bytes.as_ptr();
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: RetainedReader {
                    cursor: Cursor::new(bytes),
                    dropped: Arc::clone(&dropped),
                    interrupted: false,
                },
                file_len,
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut original, None).expect("complete original reader");
        let cause = std::ptr::from_ref(
            original
                .state
                .transient
                .as_ref()
                .expect("actual transient IO")
                .get_ref()
                .expect("original boxed IO payload"),
        );
        let GgufReadOutcome::Ready(ready) = original.into_ready() else {
            panic!("whole completed reader");
        };
        let CompletedInput::Reader {
            reader,
            file_len: retained_len,
        } = &ready.original.input
        else {
            panic!("same reader input");
        };
        assert_eq!(reader.cursor.get_ref().as_ptr(), backing);
        assert_eq!(reader.cursor.position(), file_len);
        assert_eq!(*retained_len, file_len);
        let retained_cause = ready.original.state.transient.as_ref().expect("same IO");
        assert_eq!(retained_cause.kind(), io::ErrorKind::Interrupted);
        assert!(std::ptr::eq(
            cause,
            std::ptr::from_ref(retained_cause.get_ref().expect("same boxed IO payload")),
        ));
        assert!(!dropped.load(AtomicOrdering::Relaxed));
        drop(ready);
        assert!(dropped.load(AtomicOrdering::Relaxed));
    }

    #[test]
    #[cfg(unix)]
    fn completed_path_keeps_the_same_backing_metadata_and_parser_progress() {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::FileExt;

        let path = std::env::temp_dir().join(format!(
            "tentaforge-completed-custody-{}-{}",
            std::process::id(),
            std::thread::current()
                .name()
                .expect("named test")
                .replace("::", "-")
        ));
        let mut bytes = metadata_file(&[b"a"]);
        bytes.extend_from_slice(b"original");
        std::fs::write(&path, &bytes).expect("original source");
        let mut original = GgufReadConstruction::<io::Empty>::holding(
            GgufReadInput::Path { path: path.clone() },
            GgufLimits {
                metadata_depth: 17,
                ..GgufLimits::default()
            },
        );
        GgufDocument::read(&mut original, None).expect("complete path source");
        let OriginalInput::Path(input) = &original.input else {
            panic!("original path input");
        };
        let path_backing = input.path.as_os_str().as_encoded_bytes().as_ptr();
        let buffer_backing = input.buffer.as_ptr();
        let buffer_progress = (
            input.capacity,
            input.pos,
            input.filled,
            input.physical_offset,
        );
        let descriptor = input.file.as_ref().expect("opened original").as_raw_fd();
        let position = original.state.position;
        let watermark = Arc::as_ptr(original.state.watermark.as_ref().expect("actual watermark"));
        let GgufReadOutcome::Ready(ready) = original.into_ready() else {
            panic!("whole completed path source");
        };
        let CompletedInput::Path(input) = &ready.original.input else {
            panic!("same completed path input");
        };
        assert_eq!(
            input.path.as_os_str().as_encoded_bytes().as_ptr(),
            path_backing
        );
        assert_eq!(input.buffer.as_ptr(), buffer_backing);
        assert_eq!(input.metadata.len(), bytes.len() as u64);
        assert_eq!(input.file_len, bytes.len() as u64);
        assert_eq!(input.file.as_raw_fd(), descriptor);
        std::fs::remove_file(&path).expect("unlink retained source");
        let PathReadCompletion::Ready(completed) = ready.into_path() else {
            panic!("same whole typed path completion");
        };
        assert_eq!(completed.input.path, path);
        assert_eq!(completed.input.buffer.as_ptr(), buffer_backing);
        assert_eq!(completed.input.buffer.len(), 8192);
        assert_eq!(completed.input.metadata.len(), bytes.len() as u64);
        assert_eq!(completed.input.file_len, bytes.len() as u64);
        assert_eq!(
            (
                completed.input.capacity,
                completed.input.pos,
                completed.input.filled,
                completed.input.physical_offset,
            ),
            buffer_progress,
        );
        assert_eq!(completed.input.file.as_raw_fd(), descriptor);
        assert_eq!(completed.limits.metadata_depth, 17);
        assert_eq!(completed.state.position, position);
        assert_eq!(
            Arc::as_ptr(completed.state.watermark.as_ref().expect("same watermark")),
            watermark,
        );
        let mut retained_bytes = [0; 8];
        completed
            .file()
            .read_exact_at(&mut retained_bytes, completed.document().data_offset())
            .expect("read original unlinked descriptor");
        assert_eq!(&retained_bytes, b"original");
    }

    #[test]
    fn later_truncated_record_retains_prior_metadata_and_original_prefix() {
        let full = metadata_file(&[b"a", b"b"]);
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: Cursor::new(full[..55].to_vec()),
                file_len: full.len() as u64,
            },
            GgufLimits::default(),
        );
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        assert!(matches!(
            original.refusal(),
            Some(GgufRefusalView::Format(GgufError::Truncated))
        ));
        assert_eq!(original.state.metadata[0].key, "a");
        assert_eq!(original.state.pending_metadata.key.as_deref(), Some("b"));
        assert_eq!(original.state.prefix, 1);
        assert_eq!(original.state.position, 54);
        assert_eq!(original.state.prefix_position, 55);
        let prior = original.state.metadata.as_ptr();
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        assert_eq!(prior, original.state.metadata.as_ptr());
        assert_eq!(original.state.prefix_position, 55);
        assert!(matches!(
            original.into_ready(),
            GgufReadOutcome::Interrupted(_)
        ));
    }

    #[test]
    fn malformed_semantic_utf8_retains_exact_bytes_and_prior_record() {
        let bytes = metadata_file(&[b"a", &[0xff, 0x80]]);
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                file_len: bytes.len() as u64,
                reader: Cursor::new(bytes),
            },
            GgufLimits::default(),
        );
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        let Some(GgufRefusalView::Utf8(cause)) = original.refusal() else {
            panic!("original UTF8 cause");
        };
        assert_eq!(cause.as_bytes(), [0xff, 0x80]);
        let actual_bytes = cause.as_bytes().as_ptr();
        assert_eq!(original.state.metadata[0].key, "a");
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        let Some(GgufRefusalView::Utf8(cause)) = original.refusal() else {
            panic!("same original UTF8 cause");
        };
        assert_eq!(actual_bytes, cause.as_bytes().as_ptr());
    }

    struct PrefixIo {
        read: bool,
        calls: Arc<AtomicUsize>,
    }
    impl Read for PrefixIo {
        fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
            self.calls.fetch_add(1, AtomicOrdering::Relaxed);
            if !self.read {
                self.read = true;
                destination[0] = b'G';
                Ok(1)
            } else {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "original prefix read cause",
                ))
            }
        }
    }

    #[test]
    fn terminal_io_keeps_successful_prefix_and_raw_cause_without_reentry() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: PrefixIo {
                    read: false,
                    calls: Arc::clone(&calls),
                },
                file_len: 32,
            },
            GgufLimits::default(),
        );
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        let Some(GgufRefusalView::Io(cause)) = original.refusal() else {
            panic!("actual original IO cause");
        };
        assert_eq!(cause.kind(), io::ErrorKind::PermissionDenied);
        let pointer = std::ptr::from_ref(cause);
        assert_eq!(original.state.scalar[0], b'G');
        assert_eq!(
            (
                original.state.prefix,
                original.state.position,
                original.state.prefix_position
            ),
            (1, 0, 1)
        );
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        let Some(GgufRefusalView::Io(cause)) = original.refusal() else {
            panic!("same original IO cause");
        };
        assert_eq!(pointer, std::ptr::from_ref(cause));
        assert_eq!(calls.load(AtomicOrdering::Relaxed), 2);
    }

    struct Counted {
        cursor: Cursor<Vec<u8>>,
        delivered: Arc<AtomicUsize>,
    }
    impl Read for Counted {
        fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
            let count = self.cursor.read(destination)?;
            self.delivered.fetch_add(count, AtomicOrdering::Relaxed);
            Ok(count)
        }
    }

    struct RefusingDirectory {
        error: Option<io::Error>,
        invalid: bool,
        panic: bool,
    }
    impl GgufDirectoryReceiver for RefusingDirectory {
        fn receive(&mut self, _: GgufDirectoryView<'_>) -> Result<(), DirectoryReceiverRefused> {
            if self.panic {
                std::panic::panic_any(17_u64);
            }
            if !self.invalid {
                self.error = Some(io::Error::other("original directory cause"));
            }
            Err(DirectoryReceiverRefused)
        }
        fn refusal(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.error
                .as_ref()
                .map(|cause| cause as &(dyn std::error::Error + 'static))
        }
    }

    #[test]
    fn raw_directory_refusal_and_invalid_reply_stop_before_payload_read() {
        for invalid in [false, true] {
            let mut bytes = metadata_file(&[]);
            bytes.extend_from_slice(b"payload");
            let delivered = Arc::new(AtomicUsize::new(0));
            let mut original = GgufReadConstruction::holding(
                GgufReadInput::Reader {
                    file_len: bytes.len() as u64,
                    reader: Counted {
                        cursor: Cursor::new(bytes),
                        delivered: Arc::clone(&delivered),
                    },
                },
                GgufLimits::default(),
            );
            let mut receiver = RefusingDirectory {
                error: None,
                invalid,
                panic: false,
            };
            let mut body = OriginalDirectoryBody::holding();
            let mut target = OriginalDirectoryTarget::holding(&mut receiver, &mut body);
            let expected = if invalid {
                DirectoryInterrupted::InvalidReply
            } else {
                DirectoryInterrupted::Receiver
            };
            assert_eq!(
                GgufDocument::read(&mut original, Some(&mut target)),
                Err(GgufReadInterrupted::Directory(expected))
            );
            if invalid {
                assert!(matches!(
                    target.refusal(),
                    Some(OriginalDirectoryRefusalView::InvalidReply)
                ));
            } else {
                let Some(OriginalDirectoryRefusalView::Receiver(cause)) = target.refusal() else {
                    panic!("actual receiver error");
                };
                assert_eq!(cause.to_string(), "original directory cause");
            }
            assert_eq!(delivered.load(AtomicOrdering::Relaxed), 32);
            assert_eq!(
                GgufDocument::read(&mut original, Some(&mut target)),
                Err(GgufReadInterrupted::Directory(expected))
            );
            assert_eq!(delivered.load(AtomicOrdering::Relaxed), 32);
            assert_eq!(body.interruption(), Some(expected));
        }
    }

    #[test]
    fn directory_panic_remains_in_caller_body_after_target_borrow_ends() {
        let mut bytes = metadata_file(&[]);
        bytes.extend_from_slice(b"payload");
        let delivered = Arc::new(AtomicUsize::new(0));
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                file_len: bytes.len() as u64,
                reader: Counted {
                    cursor: Cursor::new(bytes),
                    delivered: Arc::clone(&delivered),
                },
            },
            GgufLimits::default(),
        );
        let mut receiver = RefusingDirectory {
            error: None,
            invalid: false,
            panic: true,
        };
        let mut body = OriginalDirectoryBody::holding();
        let mut target = OriginalDirectoryTarget::holding(&mut receiver, &mut body);
        assert_eq!(
            GgufDocument::read(&mut original, Some(&mut target)),
            Err(GgufReadInterrupted::Directory(DirectoryInterrupted::Panic))
        );
        assert_eq!(
            body.panic()
                .and_then(|payload| payload.downcast_ref::<u64>()),
            Some(&17)
        );
        assert_eq!(delivered.load(AtomicOrdering::Relaxed), 32);
        assert!(body.entered());
        assert!(!body.returned());
    }

    #[test]
    fn completed_source_reentry_preserves_document_but_cannot_select_ready() {
        let bytes = metadata_file(&[]);
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                file_len: bytes.len() as u64,
                reader: Cursor::new(bytes),
            },
            GgufLimits::default(),
        );
        assert_eq!(GgufDocument::read(&mut original, None), Ok(()));
        let document = std::ptr::from_ref(original.document().expect("actual complete document"));
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Reentry)
        );
        assert_eq!(
            document,
            std::ptr::from_ref(original.document().expect("same complete document"))
        );
        assert!(matches!(
            original.into_ready(),
            GgufReadOutcome::Interrupted(_)
        ));
    }

    struct PayloadFailure {
        cursor: Cursor<Vec<u8>>,
        panic: bool,
    }
    impl Read for PayloadFailure {
        fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
            if self.cursor.position() == self.cursor.get_ref().len() as u64 {
                if self.panic {
                    std::panic::panic_any(41_u64);
                }
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "payload cause",
                ));
            }
            self.cursor.read(destination)
        }
    }

    #[test]
    fn payload_prefix_is_retained_without_hash_dispatch_or_watermark_commit() {
        for panic in [false, true] {
            let mut bytes = metadata_file(&[]);
            bytes.extend_from_slice(b"abc");
            let mut original = GgufReadConstruction::holding(
                GgufReadInput::Reader {
                    file_len: 36,
                    reader: PayloadFailure {
                        cursor: Cursor::new(bytes),
                        panic,
                    },
                },
                GgufLimits::default(),
            );
            let expected = if panic {
                GgufReadInterrupted::Panic
            } else {
                GgufReadInterrupted::Source
            };
            assert_eq!(GgufDocument::read(&mut original, None), Err(expected));
            assert!(original.document().is_none());
            assert_eq!(original.state.position, 32);
            assert_eq!(
                original
                    .state
                    .watermark
                    .as_ref()
                    .expect("directory watermark")
                    .load(AtomicOrdering::Acquire),
                32
            );
            let pipeline = &original.state.pipeline;
            let filling = pipeline.filling.as_ref().expect("the stretch being read");
            assert_eq!(filling.length, 3);
            assert_eq!(&filling.bytes[..3], b"abc");
            assert!(pipeline.hashed());
            if panic {
                let Some(GgufRefusalView::Panic(cause)) = original.refusal() else {
                    panic!("raw payload panic");
                };
                assert_eq!(cause.downcast_ref::<u64>(), Some(&41));
            } else {
                let Some(GgufRefusalView::Io(cause)) = original.refusal() else {
                    panic!("raw payload IO");
                };
                assert_eq!(cause.to_string(), "payload cause");
            }
            let backing = |original: &GgufReadConstruction<PayloadFailure>| {
                let filling = original.state.pipeline.filling.as_ref();
                filling.expect("the stretch being read").bytes.as_ptr()
            };
            let before = backing(&original);
            assert_eq!(GgufDocument::read(&mut original, None), Err(expected));
            assert_eq!(before, backing(&original));
        }
    }

    /// A worker keeps the stretch it was hashing and its panic, ends the pass, and gives back what others wait for.
    #[test]
    fn a_worker_keeps_the_stretch_and_the_panic_of_its_entered_operation() {
        // a leaf that is not in the stretch is a panic of the hashing itself, the other one of the test's
        for (leaf, injected) in [(0..2, false), (0..1, true)] {
            let mut pipeline = LeafPipeline::new();
            let mut worker = LeafWorker::new();
            worker.panic_after_receive = injected;
            let (send, receive) = mpsc::sync_channel(1);
            let (release, released) = mpsc::channel();
            let bytes = vec![7];
            let pointer = bytes.as_ptr();
            let filled = Filled {
                bytes,
                length: 1,
                offset: 0,
                leaves: vec![(0, leaf)],
            };
            send.send(filled).expect("the worker's message");
            drop(send);
            let receive = std::sync::Mutex::new(receive);
            std::thread::scope(|scope| {
                let own = scope.spawn(|| worker.run(&receive, &release, &pipeline.stopped));
                own.join().expect("the worker keeps its own panic");
            });
            assert!(worker.entered && !worker.returned && worker.digests.is_empty());
            let current = worker.current.as_ref().expect("the stretch it received");
            assert_eq!(
                (current.bytes.as_ptr(), &current.bytes[..]),
                (pointer, &[7][..])
            );
            let cause = worker.panic.as_deref().expect("its panic");
            assert_eq!(cause.downcast_ref::<u64>(), injected.then_some(&29));
            assert!(pipeline.stopped.load(AtomicOrdering::Acquire));
            assert!(released.try_recv().is_err());
            pipeline.workers.push(worker);
            assert!(pipeline.first_panic().is_some() && !pipeline.hashed());
        }
    }

    #[test]
    fn path_buffer_policies_preserve_length_then_allocation_then_depth_order() {
        let path = std::env::temp_dir().join(format!(
            "tentaforge-owning-buffer-{}-{}",
            std::process::id(),
            std::thread::current()
                .name()
                .unwrap_or("test")
                .replace("::", "-")
        ));
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("new source file");
        file.set_len(32).expect("short source length");
        let limits = GgufLimits {
            metadata_depth: 65,
            ..GgufLimits::default()
        };
        let mut ordinary = GgufReadConstruction::<io::Empty>::holding(
            GgufReadInput::Path { path: path.clone() },
            limits,
        );
        assert_eq!(
            GgufDocument::read(&mut ordinary, None),
            Err(GgufReadInterrupted::Source)
        );
        let OriginalInput::Path(input) = &ordinary.input else {
            panic!("original path input");
        };
        assert!(input.file.is_some() && input.metadata.is_some());
        assert_eq!(input.buffer.len(), 8192);
        assert_eq!(input.physical_offset, 0);
        let mut frozen = GgufReadConstruction::<io::Empty>::holding(
            GgufReadInput::Path { path: path.clone() },
            limits,
        );
        assert!(matches!(
            read_frozen(&mut frozen, None),
            Err(FrozenInputFailure::Read(GgufReadInterrupted::Source))
        ));
        let OriginalInput::Path(input) = &frozen.input else {
            panic!("frozen path input");
        };
        assert_eq!(input.buffer.len(), 1024 * 1024);
        assert_eq!(input.physical_offset, 0);
        assert!(matches!(
            frozen.refusal(),
            Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                name: "metadata depth configuration",
                value: 65,
                limit: 64
            }))
        ));
        drop(ordinary);
        drop(frozen);
        drop(file);
        std::fs::remove_file(path).expect("remove source file");
    }

    #[test]
    fn failed_nested_child_keeps_prior_child_in_the_original_parent_frame() {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        bytes.push(b'a');
        bytes.extend_from_slice(&(ValueType::Array as u32).to_le_bytes());
        bytes.extend_from_slice(&(ValueType::Array as u32).to_le_bytes());
        bytes.extend_from_slice(&2_u64.to_le_bytes());
        bytes.extend_from_slice(&(ValueType::Uint8 as u32).to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        bytes.push(7);
        bytes.extend_from_slice(&99_u32.to_le_bytes());
        bytes.resize(96, 0);
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                file_len: bytes.len() as u64,
                reader: Cursor::new(bytes),
            },
            GgufLimits::default(),
        );
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        assert!(matches!(
            original.refusal(),
            Some(GgufRefusalView::Format(GgufError::UnsupportedValueType(99)))
        ));
        assert_eq!(original.state.pending_metadata.key.as_deref(), Some("a"));
        assert_eq!(original.state.array_frames.len(), 1);
        let frame = &original.state.array_frames[0];
        assert_eq!((frame.depth, frame.next, frame.elements), (0, 1, 2));
        let MetadataArray::Array(children) = &frame.value else {
            panic!("original nested parent");
        };
        assert_eq!(children, &[MetadataArray::Uint8(vec![7])]);
        let backing = children.as_ptr();
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        let MetadataArray::Array(children) = &original.state.array_frames[0].value else {
            panic!("same parent");
        };
        assert_eq!(backing, children.as_ptr());
        assert!(original.document().is_none());
    }

    #[test]
    fn failed_second_tensor_keeps_completed_directory_and_pending_shape() {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u64.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        for (name, kind) in [(b'a', 0_u32), (b'b', 99_u32)] {
            bytes.extend_from_slice(&1_u64.to_le_bytes());
            bytes.push(name);
            bytes.extend_from_slice(&1_u32.to_le_bytes());
            bytes.extend_from_slice(&1_u64.to_le_bytes());
            bytes.extend_from_slice(&kind.to_le_bytes());
            bytes.extend_from_slice(&0_u64.to_le_bytes());
        }
        bytes.resize(128, 0);
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                file_len: bytes.len() as u64,
                reader: Cursor::new(bytes),
            },
            GgufLimits::default(),
        );
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        assert!(matches!(
            original.refusal(),
            Some(GgufRefusalView::Format(GgufError::UnsupportedTensorType(
                99
            )))
        ));
        assert_eq!(original.state.tensors.len(), 1);
        assert_eq!(original.state.tensors[0].name, "a");
        assert_eq!(original.state.tensors[0].dimensions, [1]);
        assert_eq!(original.state.pending_tensor.name.as_deref(), Some("b"));
        assert_eq!(original.state.pending_tensor.dimensions, [1]);
        assert!(original.state.watermark.is_none());
        assert!(original.document().is_none());
        let backing = original.state.tensors.as_ptr();
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        assert_eq!(backing, original.state.tensors.as_ptr());
    }

    #[test]
    fn retained_buffer_drains_refills_and_bypasses_like_the_original_std_reader() {
        use std::io::Seek;
        for capacity in [8192, 1024 * 1024] {
            let path = std::env::temp_dir().join(format!(
                "tentaforge-buffer-equivalence-{}-{capacity}-{}",
                std::process::id(),
                std::thread::current()
                    .name()
                    .unwrap_or("test")
                    .replace("::", "-")
            ));
            let bytes: Vec<u8> = (0..capacity * 3 + 53)
                .map(|index| (index % 251) as u8)
                .collect();
            std::fs::write(&path, &bytes).expect("actual buffer source bytes");
            let mut input =
                OriginalInput::<io::Empty>::Path(PathInput::holding(path.clone(), capacity));
            let OriginalInput::Path(state) = &mut input else {
                panic!("path input");
            };
            state.capacity = capacity;
            input
                .prepare(&mut ReadState::new())
                .expect("retained buffer preparation");
            let mut reference = io::BufReader::with_capacity(
                capacity,
                File::open(&path).expect("original standard buffer"),
            );
            for length in [4, 5, capacity - 9, capacity * 2, 13, 80] {
                let mut actual = vec![0xaa; length];
                let mut expected = vec![0xaa; length];
                let count = input.read(&mut actual).expect("owning buffer read");
                let expected_count = reference.read(&mut expected).expect("std buffer read");
                assert_eq!(count, expected_count);
                assert_eq!(actual, expected);
                let OriginalInput::Path(state) = &input else {
                    panic!("same path body");
                };
                assert_eq!(
                    state.physical_offset,
                    reference
                        .get_mut()
                        .stream_position()
                        .expect("physical std offset")
                );
                assert_eq!(state.filled - state.pos, reference.buffer().len());
            }
            drop(input);
            drop(reference);
            std::fs::remove_file(path).expect("remove buffer source");
        }
    }

    fn key_refusal(keys: &[&[u8]]) -> Option<String> {
        key_refusal_within(keys, GgufLimits::default())
    }

    fn key_refusal_within(keys: &[&[u8]], limits: GgufLimits) -> Option<String> {
        let bytes = metadata_file(keys);
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                file_len: bytes.len() as u64,
                reader: Cursor::new(bytes),
            },
            limits,
        );
        match GgufDocument::read(&mut original, None) {
            Ok(_) => {
                let document = original.document().expect("whole document");
                let read: Vec<&[u8]> = document
                    .metadata_entries()
                    .iter()
                    .map(|entry| entry.key.as_bytes())
                    .collect();
                assert_eq!(read, keys);
                None
            }
            Err(_) => Some(format!(
                "{:?}",
                original.refusal().expect("original refusal")
            )),
        }
    }

    /// The reader's original key grammar (before the `44464043` handoff snapshot): any valid
    /// UTF-8 key within the string and metadata byte limits that is neither empty nor a
    /// duplicate. Every key below was read by that reader; most were refused by the segment rule
    /// the universal GGUF source work added without a decision.
    #[test]
    fn keys_the_original_reader_accepted_are_read_whole() {
        assert_eq!(
            key_refusal(&[
                // Specification index segments, as the frozen Bielik 11B bench file carries them.
                b"general.base_model.count",
                b"general.base_model.0.name",
                b"general.dataset.0.name",
                b"4arch.block_count",
                // `-` in an architecture prefix, as llama.cpp writes it (mtp-gemma-4-12B).
                b"gemma4-assistant.block_count",
                b"command-r.context_length",
                // Upper case, leading `_`, empty segments, a space, non-ASCII, a NUL.
                b"general.Base_model",
                b"TOKENIZER.CHAT_TEMPLATE.Tool-Use",
                b"_private",
                b"general._0",
                b"general..name",
                b"general.",
                b".general",
                b".",
                b"general.base model",
                "general.zażółć".as_bytes(),
                b"a\0b",
            ]),
            None
        );
        // Length is bounded only by the string limit, not by the specification's 65,535 bytes.
        assert_eq!(key_refusal(&[&[b'a'; 65_536]]), None);
        let four = GgufLimits {
            string_bytes: 4,
            ..GgufLimits::default()
        };
        assert_eq!(key_refusal_within(&[b"Ab-_"], four), None);
    }

    /// The original refusals and their order: the string limit before UTF-8, UTF-8 before the
    /// empty check, the empty check before the duplicate check.
    #[test]
    fn key_refusals_keep_the_original_kinds_and_order() {
        let four = GgufLimits {
            string_bytes: 4,
            ..GgufLimits::default()
        };
        let too_long = "LimitExceeded { name: \"string bytes\", value: 5, limit: 4 }";
        assert_eq!(
            key_refusal_within(&[b"abcde"], four).as_deref(),
            Some(too_long)
        );
        assert_eq!(
            key_refusal_within(&[&[0xff; 5]], four).as_deref(),
            Some(too_long)
        );
        assert_eq!(key_refusal(&[&[0xff]]).as_deref(), Some("InvalidUtf8"));
        assert_eq!(
            key_refusal(&[b"general.\xc3", b"general.\xc3"]).as_deref(),
            Some("InvalidUtf8")
        );
        let empty = "InvalidMetadata(\"empty metadata key\")";
        assert_eq!(key_refusal(&[b""]).as_deref(), Some(empty));
        assert_eq!(key_refusal(&[b"", b""]).as_deref(), Some(empty));
        assert_eq!(key_refusal(&[b"a", b""]).as_deref(), Some(empty));
        for key in [
            &b"general.base_model.0.name"[..],
            b"gemma4-assistant.block_count",
            b"General..Name",
        ] {
            assert_eq!(
                key_refusal(&[key, b"x", key]),
                Some(format!(
                    "DuplicateMetadataKey({:?})",
                    std::str::from_utf8(key).expect("UTF-8 key")
                )),
                "{key:?}"
            );
        }
    }

    fn bench_file(name: &str) -> std::path::PathBuf {
        let path = std::path::Path::new(tenta_test_models::path("bench")).join(name);
        assert!(
            path.is_file(),
            "{} is absent: this ignored test needs the frozen bench file and must not pass without it",
            path.display()
        );
        path
    }

    /// Opens the frozen Bielik 11B bench file in place and checks that the reader admits its
    /// `general.base_model.0.*` keys. Reads the whole 6.7 GB file; fails when the file is absent.
    #[test]
    #[ignore = "reads the 6.7 GB frozen bench file <test models>/bench/bielik-11b-Q4_K_M.gguf"]
    fn frozen_bielik_11b_bench_file_is_read_whole() {
        let path = bench_file("bielik-11b-Q4_K_M.gguf");
        let mut original = GgufReadConstruction::<io::Empty>::holding(
            GgufReadInput::Path { path },
            GgufLimits::default(),
        );
        let result = GgufDocument::read(&mut original, None);
        assert!(result.is_ok(), "{:?}", original.refusal());
        let document = original.document().expect("whole document");
        let profile = crate::releases::BIELIK_11B_Q4_K_M;
        assert_eq!(document.file_len(), profile.file_len());
        assert_eq!(document.tensors().len(), profile.tensor_count());
        assert!(
            document
                .metadata_entries()
                .iter()
                .any(|entry| entry.key == "general.base_model.0.name")
        );
    }

    /// Opens the three frozen Gemma 4 12B bench files in place under the default limits. Their
    /// tokenizers carry about 1.3 million array elements, which the 4,000,000 aggregate default
    /// (ADR-0012 aggregate-limit amendment, 2026-10-03) admits; mtp-gemma-4-12B's 21
    /// `gemma4-assistant.*` keys are read under the original key grammar. Reads about 14 GB;
    /// fails when a file is absent.
    #[test]
    #[ignore = "reads the three frozen Gemma 4 12B bench files from <test models>/bench"]
    fn frozen_gemma_4_12b_bench_files_are_read_whole() {
        for (name, file_len, entries, arrays, elements, assistant_keys) in [
            (
                "gemma-4-12b-it-Q4_K_M.gguf",
                7_121_861_440,
                58,
                8,
                1_301_438,
                0,
            ),
            (
                "gemma-4-12B-qat-Q4_K_XL.gguf",
                6_716_356_800,
                48,
                7,
                1_301_436,
                0,
            ),
            (
                "mtp-gemma-4-12B-Q4_0.gguf",
                253_708_800,
                44,
                6,
                1_301_346,
                21,
            ),
        ] {
            let mut original = GgufReadConstruction::<io::Empty>::holding(
                GgufReadInput::Path {
                    path: bench_file(name),
                },
                GgufLimits::default(),
            );
            let result = GgufDocument::read(&mut original, None);
            assert!(result.is_ok(), "{name}: {:?}", original.refusal());
            let document = original.document().expect("whole document");
            assert_eq!(document.file_len(), file_len, "{name}");
            assert_eq!(document.metadata_entries().len(), entries, "{name}");
            assert_eq!(document.arrays().count(), arrays, "{name}");
            assert_eq!(
                document.arrays().map(|(_, array)| array.len()).sum::<u64>(),
                elements,
                "{name}"
            );
            assert_eq!(
                document
                    .metadata_entries()
                    .iter()
                    .filter(|entry| entry.key.starts_with("gemma4-assistant."))
                    .count(),
                assistant_keys,
                "{name}"
            );
        }
    }

    #[test]
    fn duplicate_key_and_name_keep_the_first_owned_record() {
        let bytes = metadata_file(&[b"a", b"a"]);
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                file_len: bytes.len() as u64,
                reader: Cursor::new(bytes),
            },
            GgufLimits::default(),
        );
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        assert!(
            matches!(original.refusal(), Some(GgufRefusalView::Format(GgufError::DuplicateMetadataKey(key))) if key == "a")
        );
        assert_eq!(original.state.metadata.len(), 1);
        assert_eq!(original.state.metadata[0].key, "a");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u64.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        for _ in 0..2 {
            bytes.extend_from_slice(&1_u64.to_le_bytes());
            bytes.push(b'a');
            bytes.extend_from_slice(&1_u32.to_le_bytes());
            bytes.extend_from_slice(&1_u64.to_le_bytes());
            bytes.extend_from_slice(&0_u32.to_le_bytes());
            bytes.extend_from_slice(&0_u64.to_le_bytes());
        }
        bytes.resize(128, 0);
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                file_len: bytes.len() as u64,
                reader: Cursor::new(bytes),
            },
            GgufLimits::default(),
        );
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        assert!(
            matches!(original.refusal(), Some(GgufRefusalView::Format(GgufError::DuplicateTensorName(name))) if name == "a")
        );
        assert_eq!(original.state.tensors.len(), 1);
        assert_eq!(original.state.tensors[0].name, "a");
        let backing = original.state.tensors.as_ptr();
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Source)
        );
        assert_eq!(backing, original.state.tensors.as_ptr());
    }
}

#[cfg(test)]
mod complete_empty_tests {
    use super::*;
    use std::io::Cursor;

    fn read(bytes: Vec<u8>, limits: GgufLimits) -> GgufReadConstruction<Cursor<Vec<u8>>> {
        let mut owner = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                file_len: bytes.len() as u64,
                reader: Cursor::new(bytes),
            },
            limits,
        );
        let _ = GgufDocument::read(&mut owner, None);
        owner
    }
    fn hex(bytes: [u8; 32]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }
    fn literal(dimensions: &[u64], kind: u32, offset: u64) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.push(b'a');
        bytes.extend_from_slice(&(dimensions.len() as u32).to_le_bytes());
        for extent in dimensions {
            bytes.extend_from_slice(&extent.to_le_bytes());
        }
        bytes.extend_from_slice(&kind.to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        bytes
    }
    /// The plain digest of a tensor of one leaf, or that of nothing, which has none.
    fn leaf_or_nothing(document: &GgufDocument, index: usize) -> String {
        let leaves = document.tensor_leaves(index).expect("the tensor's slot");
        assert!(leaves.len() < 2);
        hex(leaves
            .first()
            .copied()
            .unwrap_or_else(|| Sha256::digest([]).into()))
    }
    fn admitted_as_read_again(document: &GgufDocument, bytes: &[u8]) {
        let (file, tensors) = super::super::digests_of(document, bytes);
        assert_eq!(document.digest(), file);
        for (index, (own, leaves)) in tensors.into_iter().enumerate() {
            assert_eq!(document.tensor_digest(index), Some(own), "{index}");
            assert_eq!(document.tensor_leaves(index), Some(&leaves[..]), "{index}");
        }
    }
    /// Tensors of several leaves and of part of one, listed out of file order: one, three and every thread of the host give the
    /// digests of the file read in one piece, whether a read answers 777 bytes, a leaf and some or all that is asked for.
    #[test]
    fn neither_the_workers_nor_the_reads_are_seen_in_a_digest() {
        struct Short(Cursor<Vec<u8>>, usize);
        impl Read for Short {
            fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
                let most = buffer.len().min(self.1);
                self.0.read(&mut buffer[..most])
            }
        }
        let (bytes, ..) = super::super::tests::three_tensor_file();
        for threads in [Some(1), Some(3), None] {
            for most in [777, (1 << 20) + 5, usize::MAX] {
                let input = GgufReadInput::Reader {
                    file_len: bytes.len() as u64,
                    reader: Short(Cursor::new(bytes.clone()), most),
                };
                let mut original = GgufReadConstruction::holding(input, GgufLimits::default());
                original.state.pipeline.threads = threads;
                assert_eq!(GgufDocument::read(&mut original, None), Ok(()));
                assert!(original.state.pipeline.hashed());
                admitted_as_read_again(original.document().expect("the file"), &bytes);
            }
        }
    }
    /// The second of the threads cannot be started: the first ends, and the panic is the refusal's.
    #[test]
    fn a_failed_start_of_a_worker_ends_the_one_that_runs() {
        // two leaves, for no more threads start than there are
        let mut bytes = literal(&[1 << 19], 0, 0);
        bytes.resize(bytes.len() + (2 << 20), 0);
        let input = GgufReadInput::Reader {
            file_len: bytes.len() as u64,
            reader: Cursor::new(bytes),
        };
        let mut original = GgufReadConstruction::holding(input, GgufLimits::default());
        original.state.pipeline.threads = Some(2);
        original.state.pipeline.fail_second_spawn = true;
        assert_eq!(
            GgufDocument::read(&mut original, None),
            Err(GgufReadInterrupted::Panic)
        );
        let [first, second] = &original.state.pipeline.workers[..] else {
            panic!("two workers");
        };
        assert!(first.entered && first.returned && !second.entered);
        assert!(original.state.pipeline.filling.is_none());
        let Some(GgufRefusalView::Panic(cause)) = original.refusal() else {
            panic!("the panic of the start");
        };
        assert_eq!(
            cause.downcast_ref::<&str>(),
            Some(&"second worker spawn frontier")
        );
        assert!(matches!(
            original.into_ready(),
            GgufReadOutcome::Interrupted(_)
        ));
    }
    #[test]
    fn independently_frozen_scalar_and_empty_literal_matrix() {
        let table = include_str!("../../tests/fixtures/gguf-complete-empty/expectations.tsv");
        for line in table.lines() {
            let fields: Vec<_> = line.split('\t').collect();
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/gguf-complete-empty")
                .join(fields[0]);
            let bytes = std::fs::read(path).expect("frozen literal");
            let owner = read(bytes.clone(), GgufLimits::default());
            let document = owner
                .document()
                .unwrap_or_else(|| panic!("{}: {:?}", fields[0], owner.refusal()));
            let descriptor = &document.tensors()[0];
            let dims: Vec<u64> = fields[2]
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().unwrap())
                .collect();
            assert_eq!(descriptor.dimensions, dims, "{}", fields[0]);
            assert_eq!(
                descriptor.quantization.ggml_type(),
                fields[1].parse::<u32>().unwrap()
            );
            assert_eq!(document.data_offset(), fields[3].parse::<u64>().unwrap());
            assert_eq!(descriptor.byte_len, fields[4].parse::<u64>().unwrap());
            assert!(owner.state.pipeline.hashed());
            // the table's digests are the plain ones: the file's, and the tensor's, which is its one leaf where it has bytes
            assert_eq!(hex(Sha256::digest(&bytes).into()), fields[5]);
            assert_eq!(leaf_or_nothing(document, 0), fields[6]);
            admitted_as_read_again(document, &bytes);
            assert_eq!(
                descriptor.quantization.is_intermediate(),
                matches!(descriptor.quantization.ggml_type(), 9 | 15)
            );
        }
    }
    #[test]
    fn shape_error_frontier_retains_all_original_fields() {
        for kind in [0, 4, 5, 31, 32, 33, 36, 37, 38, 43, u32::MAX] {
            let mut owner = read(literal(&[u64::MAX, 2], kind, 0), GgufLimits::default());
            assert!(owner.document().is_none());
            assert_eq!(owner.state.pending_tensor.dimensions, [u64::MAX, 2]);
            assert_eq!(owner.state.pending_tensor.rank, Some(2));
            assert_eq!(owner.state.pending_tensor.raw_type, Some(kind));
            match owner.refusal() {
                Some(GgufRefusalView::Format(GgufError::ArithmeticOverflow)) => assert_eq!(kind, 0),
                Some(GgufRefusalView::Format(GgufError::RemovedTensorType(raw))) => {
                    assert_eq!(*raw, kind)
                }
                Some(GgufRefusalView::Format(GgufError::UnsupportedTensorType(raw))) => {
                    assert_eq!(*raw, kind)
                }
                other => panic!("unexpected frontier {other:?}"),
            }
            if kind == 0 {
                assert_eq!(owner.state.pending_tensor.relative_offset, Some(0));
            }
            let ptr = owner.state.pending_tensor.dimensions.as_ptr();
            assert_eq!(
                GgufDocument::read(&mut owner, None),
                Err(GgufReadInterrupted::Source)
            );
            assert_eq!(ptr, owner.state.pending_tensor.dimensions.as_ptr());
        }
    }
    #[test]
    fn rank_caps_storage_rows_and_empty_offset_checks_remain_independent() {
        let limits = GgufLimits {
            tensor_dimensions: 0,
            ..GgufLimits::default()
        };
        let mut scalar = literal(&[], 0, 0);
        scalar.extend_from_slice(&[0; 4]);
        assert!(read(scalar, limits).document().is_some());
        for (dims, kind, offset) in [
            (vec![0], 0, 0),
            (vec![], 2, 0),
            (vec![31, 0], 2, 0),
            (vec![0], 0, 1),
            (vec![0], 0, 32),
            (vec![0], 0, u64::MAX - 31),
            (vec![1, 1, 1, 1, 0], 0, 0),
        ] {
            let owner = read(
                literal(&dims, kind, offset),
                if dims == [0] && offset == 0 {
                    limits
                } else {
                    GgufLimits::default()
                },
            );
            assert!(owner.document().is_none(), "{dims:?} {kind} {offset}");
        }
    }
    #[test]
    fn literal_truncation_at_every_descriptor_byte_refuses_before_directory() {
        let bytes = literal(&[u64::MAX, 2, 0], 0, 0);
        for end in 0..bytes.len() {
            let owner = read(bytes[..end].to_vec(), GgufLimits::default());
            assert!(owner.document().is_none(), "{end}");
            assert!(owner.state.watermark.is_none(), "{end}");
            assert!(owner.state.pipeline.workers.is_empty(), "{end}");
        }
    }
    #[test]
    fn empty_intervals_never_hide_nonempty_overlap() {
        let mut owner = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: Cursor::new(vec![0; 256]),
                file_len: 256,
            },
            GgufLimits::default(),
        );
        for (name, offset, length) in [("a", 0, 64), ("empty", 32, 0), ("b", 32, 64)] {
            owner.state.tensors.push(TensorDescriptor {
                name: name.into(),
                dimensions: vec![length / 4],
                quantization: QuantizationType::F32,
                relative_offset: offset,
                byte_len: length,
            });
        }
        let mut reader = CountingReader {
            input: &mut owner.input,
            state: &mut owner.state,
            file_len: 256,
            limits: GgufLimits::default(),
        };
        assert!(
            matches!(reader.validate_ranges(32,32),Err(GgufError::OverlappingTensors { first,second }) if first=="a" && second=="b")
        );
    }
    #[test]
    fn frozen_negative_literals_select_original_exact_refusals() {
        for line in
            include_str!("../../tests/fixtures/gguf-complete-empty/negative-expectations.tsv")
                .lines()
        {
            let f: Vec<_> = line.split('\t').collect();
            let bytes = std::fs::read(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/gguf-complete-empty")
                    .join(f[0]),
            )
            .expect("negative literal");
            assert_eq!(hex(Sha256::digest(&bytes).into()), f[4]);
            let owner = read(
                bytes,
                GgufLimits {
                    tensor_dimensions: f[2].parse().unwrap(),
                    metadata_bytes: f[3].parse().unwrap(),
                    ..GgufLimits::default()
                },
            );
            if f[1] == "utf8" {
                let Some(GgufRefusalView::Utf8(error)) = owner.refusal() else {
                    panic!("actual UTF8 owner");
                };
                assert_eq!(error.as_bytes(), &[0xff]);
                assert!(owner.state.watermark.is_none());
                continue;
            }
            let Some(GgufRefusalView::Format(error)) = owner.refusal() else {
                panic!("{}: {:?}", f[0], owner.refusal());
            };
            let actual = match error {
                GgufError::InvalidTensor(
                    "innermost dimension is not divisible by the storage block",
                ) => "row",
                GgufError::InvalidTensor("invalid dimension count") => "rank",
                GgufError::InvalidTensor("unaligned tensor offset") => "unaligned",
                GgufError::InvalidTensor("empty tensor name")
                | GgufError::InvalidTensor("invalid tensor name") => "name",
                GgufError::DuplicateTensorName(_) => "duplicate",
                GgufError::InvalidUtf8 => "utf8",
                GgufError::ArithmeticOverflow => "overflow",
                GgufError::RemovedTensorType(_) => "removed",
                GgufError::UnsupportedTensorType(_) => "unknown",
                GgufError::TensorOutOfFile(_) => "bounds",
                GgufError::LimitExceeded { .. } => "limit",
                GgufError::UnsupportedVersion(_) | GgufError::UnsupportedVersionByteOrder(_) => {
                    "version"
                }
                other => panic!("{}: {other:?}", f[0]),
            };
            assert_eq!(actual, f[1], "{}", f[0]);
            if f[0] == "rank-u32-max.gguf" {
                assert_eq!(owner.state.pending_tensor.rank, Some(u32::MAX));
                assert_eq!(owner.state.pending_tensor.raw_type, None);
                assert!(owner.state.pending_tensor.dimensions.is_empty());
            }
            if f[0] == "name-length-u64-max.gguf" {
                assert!(matches!(
                    error,
                    GgufError::LimitExceeded {
                        name: "string bytes",
                        value: u64::MAX,
                        limit: 16_777_216
                    }
                ));
            }
            if actual == "unaligned" || actual == "bounds" {
                assert_eq!(owner.state.tensors.len(), 1);
                assert_eq!(owner.state.tensors[0].dimensions, [0]);
                assert_eq!(
                    owner.state.tensors[0].relative_offset,
                    if actual == "unaligned" { 1 } else { 32 }
                );
                assert_eq!(owner.state.tensors[0].byte_len, 0);
            }
            if actual == "duplicate" {
                assert_eq!(owner.state.tensors.len(), 1);
                assert_eq!(owner.state.tensors[0].name, "a");
                assert_eq!(owner.state.tensors[0].dimensions, []);
                assert_eq!(owner.state.pending_tensor.name.as_deref(), Some("a"));
            }
            assert!(owner.state.watermark.is_none());
        }
    }
    #[test]
    fn frozen_empty_range_permutations_preserve_every_original_hash_slot() {
        for line in
            include_str!("../../tests/fixtures/gguf-complete-empty/range-expectations.tsv").lines()
        {
            let f: Vec<_> = line.split('\t').collect();
            let bytes = std::fs::read(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/gguf-complete-empty")
                    .join(f[0]),
            )
            .expect("range literal");
            let owner = read(bytes.clone(), GgufLimits::default());
            if f[1] == "overlap" {
                assert!(
                    matches!(owner.refusal(),Some(GgufRefusalView::Format(GgufError::OverlappingTensors {first,second})) if first=="a" && second=="c")
                );
                continue;
            }
            let doc = owner
                .document()
                .unwrap_or_else(|| panic!("{}: {:?}", f[0], owner.refusal()));
            assert_eq!(hex(Sha256::digest(&bytes).into()), f[2]);
            for (index, expected) in f[3].split(',').enumerate() {
                assert_eq!(
                    leaf_or_nothing(doc, index),
                    expected,
                    "{} slot{index}",
                    f[0]
                );
            }
            admitted_as_read_again(doc, &bytes);
        }
    }
    struct FrontierReader {
        bytes: Cursor<Vec<u8>>,
        stop: u64,
        mode: u8,
        interrupted: bool,
    }
    impl Read for FrontierReader {
        fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
            if self.bytes.position() == self.stop {
                match self.mode {
                    0 => return Ok(0),
                    1 => {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            "original shape IO cause",
                        ));
                    }
                    2 if !self.interrupted => {
                        self.interrupted = true;
                        return Err(io::Error::new(
                            io::ErrorKind::Interrupted,
                            "original transient",
                        ));
                    }
                    3 => std::panic::panic_any(701u64),
                    _ => {}
                }
            }
            let max = if self.bytes.position() < self.stop {
                (self.stop - self.bytes.position()) as usize
            } else {
                destination.len()
            };
            let length = destination.len().min(max).min(3);
            self.bytes.read(&mut destination[..length])
        }
    }
    #[test]
    fn every_new_shape_field_prefix_retains_the_same_owner_and_first_cause() {
        let bytes = literal(&[u64::MAX, 2, 0], 0, 0);
        for stop in 37..=72 {
            for mode in [0, 1, 2, 3] {
                let mut owner = GgufReadConstruction::holding(
                    GgufReadInput::Reader {
                        file_len: bytes.len() as u64,
                        reader: FrontierReader {
                            bytes: Cursor::new(bytes.clone()),
                            stop,
                            mode,
                            interrupted: false,
                        },
                    },
                    GgufLimits::default(),
                );
                let result = GgufDocument::read(&mut owner, None);
                if mode == 2 {
                    assert_eq!(result, Ok(()));
                    assert!(owner.document().is_some());
                    assert_eq!(
                        owner
                            .state
                            .transient
                            .as_ref()
                            .expect("actual original transient")
                            .to_string(),
                        "original transient"
                    );
                    assert!(owner.state.pipeline.hashed());
                    admitted_as_read_again(owner.document().expect("original document"), &bytes);
                    continue;
                }
                assert!(owner.document().is_none());
                assert!(owner.state.watermark.is_none());
                assert_eq!(owner.state.pending_tensor.name.as_deref(), Some("a"));
                assert_eq!(owner.state.pending_tensor.rank, Some(3));
                let complete = ((stop - 37) / 8).min(3) as usize;
                assert_eq!(
                    owner.state.pending_tensor.dimensions,
                    &[u64::MAX, 2, 0][..complete]
                );
                assert_eq!(
                    owner.state.pending_tensor.raw_type,
                    if stop >= 65 { Some(0) } else { None }
                );
                assert_eq!(
                    owner.state.pending_tensor.quantization,
                    if stop >= 65 {
                        Some(QuantizationType::F32)
                    } else {
                        None
                    }
                );
                assert_eq!(owner.state.pending_tensor.relative_offset, None);
                assert_eq!(owner.state.pending_tensor.elements, 1);
                let field_start = if stop < 61 {
                    37 + ((stop - 37) / 8) * 8
                } else if stop < 65 {
                    61
                } else {
                    65
                };
                assert_eq!(owner.state.position, field_start);
                assert_eq!(owner.state.prefix_position, stop);
                assert_eq!(owner.state.prefix, (stop - field_start) as usize);
                assert_eq!(
                    &owner.state.scalar[..owner.state.prefix],
                    &bytes[field_start as usize..stop as usize]
                );
                match owner.refusal() {
                    Some(GgufRefusalView::Format(GgufError::Truncated)) => assert_eq!(mode, 0),
                    Some(GgufRefusalView::Io(error)) => {
                        assert_eq!(mode, 1);
                        assert_eq!(error.to_string(), "original shape IO cause");
                    }
                    Some(GgufRefusalView::Panic(payload)) => {
                        assert_eq!(mode, 3);
                        assert_eq!(payload.downcast_ref::<u64>(), Some(&701));
                    }
                    other => panic!("{stop} {mode}: {other:?}"),
                }
                let ptr = owner.state.pending_tensor.dimensions.as_ptr();
                let panic_ptr = owner
                    .state
                    .panic
                    .as_ref()
                    .map(|payload| std::ptr::from_ref(&**payload));
                let cause_ptr = owner.state.error.as_ref().map(std::ptr::from_ref);
                assert_eq!(GgufDocument::read(&mut owner, None), result);
                assert_eq!(
                    cause_ptr,
                    owner.state.error.as_ref().map(std::ptr::from_ref)
                );
                if let Some(pointer) = panic_ptr {
                    assert!(std::ptr::eq(
                        pointer,
                        std::ptr::from_ref(
                            &**owner.state.panic.as_ref().expect("same original Box")
                        )
                    ));
                }
                assert_eq!(owner.state.pending_tensor.dimensions.as_ptr(), ptr);
            }
        }
    }
    #[test]
    fn exact_minimum_and_alignment_caps_retain_the_original_limit_values() {
        let mut bytes = literal(&[], 0, 0);
        bytes.extend_from_slice(&[1, 2, 3, 4]);
        for cap in [24, 48, 49, 63, 64] {
            let owner = read(
                bytes.clone(),
                GgufLimits {
                    metadata_bytes: cap,
                    ..GgufLimits::default()
                },
            );
            if cap == 64 {
                assert!(owner.document().is_some());
                continue;
            }
            let expected = if cap < 49 { 49 } else { 64 };
            assert!(
                matches!(owner.refusal(),Some(GgufRefusalView::Format(GgufError::LimitExceeded {name:"metadata bytes",value,limit})) if *value==expected && *limit==cap)
            );
            assert_eq!(owner.state.position, if cap < 49 { 24 } else { 49 });
        }
        let mut rank4 = literal(&[1, 1, 1, 1], 0, 0);
        rank4.extend_from_slice(&[0; 4]);
        assert!(read(rank4, GgufLimits::default()).document().is_some());
    }
    #[test]
    fn type_and_offset_truncation_precede_nonempty_overflow_without_losing_pending_words() {
        for dimensions in [[u64::MAX, 2], [1u64 << 63, 2]] {
            let bytes = literal(&dimensions, 0, 0);
            for stop in 37..65 {
                let mut owner = GgufReadConstruction::holding(
                    GgufReadInput::Reader {
                        file_len: bytes.len() as u64,
                        reader: FrontierReader {
                            bytes: Cursor::new(bytes.clone()),
                            stop,
                            mode: 0,
                            interrupted: false,
                        },
                    },
                    GgufLimits::default(),
                );
                assert_eq!(
                    GgufDocument::read(&mut owner, None),
                    Err(GgufReadInterrupted::Source)
                );
                assert!(matches!(
                    owner.refusal(),
                    Some(GgufRefusalView::Format(GgufError::Truncated))
                ));
                assert_eq!(owner.state.pending_tensor.rank, Some(2));
                let complete = ((stop - 37) / 8).min(2) as usize;
                assert_eq!(
                    owner.state.pending_tensor.dimensions,
                    &dimensions[..complete]
                );
                assert_eq!(
                    owner.state.pending_tensor.raw_type,
                    if stop >= 57 { Some(0) } else { None }
                );
                assert_eq!(owner.state.pending_tensor.relative_offset, None);
                assert_eq!(owner.state.pending_tensor.elements, 1);
            }
        }
    }
    #[test]
    fn wide_unsigned_nonempty_geometry_has_no_signed_source_ceiling() {
        let owner = read(literal(&[1u64 << 63], 2, 0), GgufLimits::default());
        assert!(
            matches!(owner.refusal(),Some(GgufRefusalView::Format(GgufError::TensorOutOfFile(name))) if name=="a")
        );
        assert_eq!(owner.state.tensors[0].dimensions, [1u64 << 63]);
        assert_eq!(owner.state.tensors[0].byte_len, ((1u64 << 63) / 32) * 18);
    }
    #[test]
    fn complete_empty_prior_record_and_invalid_next_record_keep_actual_owners() {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        for (name, dimensions) in [(b'a', vec![0]), (b'b', vec![u64::MAX, 2])] {
            bytes.extend_from_slice(&1u64.to_le_bytes());
            bytes.push(name);
            bytes.extend_from_slice(&(dimensions.len() as u32).to_le_bytes());
            for dimension in dimensions {
                bytes.extend_from_slice(&dimension.to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes());
        }
        bytes.resize(128, 0);
        let mut owner = read(bytes, GgufLimits::default());
        assert!(matches!(
            owner.refusal(),
            Some(GgufRefusalView::Format(GgufError::ArithmeticOverflow))
        ));
        assert_eq!(owner.state.tensors.len(), 1);
        assert_eq!(owner.state.tensors[0].name, "a");
        assert_eq!(owner.state.tensors[0].dimensions, [0]);
        assert_eq!(owner.state.tensors[0].byte_len, 0);
        assert_eq!(owner.state.pending_tensor.name.as_deref(), Some("b"));
        assert_eq!(owner.state.pending_tensor.rank, Some(2));
        assert_eq!(owner.state.pending_tensor.raw_type, Some(0));
        assert_eq!(
            owner.state.pending_tensor.quantization,
            Some(QuantizationType::F32)
        );
        assert_eq!(owner.state.pending_tensor.relative_offset, Some(0));
        assert_eq!(owner.state.pending_tensor.dimensions, [u64::MAX, 2]);
        let prior = owner.state.tensors.as_ptr();
        let pending = owner.state.pending_tensor.dimensions.as_ptr();
        let cause = std::ptr::from_ref(
            owner
                .state
                .error
                .as_ref()
                .expect("original arithmetic cause"),
        );
        assert_eq!(
            GgufDocument::read(&mut owner, None),
            Err(GgufReadInterrupted::Source)
        );
        assert_eq!(prior, owner.state.tensors.as_ptr());
        assert_eq!(pending, owner.state.pending_tensor.dimensions.as_ptr());
        assert_eq!(
            cause,
            std::ptr::from_ref(owner.state.error.as_ref().expect("same cause"))
        );
    }
    #[test]
    fn rank_prefixes_keep_pending_rank_absent_until_complete_and_preserve_raw_cause() {
        let bytes = literal(&[0], 0, 0);
        for stop in 33..37 {
            for mode in [0, 1, 3] {
                let mut owner = GgufReadConstruction::holding(
                    GgufReadInput::Reader {
                        file_len: bytes.len() as u64,
                        reader: FrontierReader {
                            bytes: Cursor::new(bytes.clone()),
                            stop,
                            mode,
                            interrupted: false,
                        },
                    },
                    GgufLimits::default(),
                );
                let result = GgufDocument::read(&mut owner, None);
                assert!(result.is_err());
                assert!(owner.document().is_none());
                assert_eq!(owner.state.pending_tensor.name.as_deref(), Some("a"));
                assert_eq!(owner.state.pending_tensor.rank, None);
                assert_eq!(owner.state.pending_tensor.raw_type, None);
                assert!(owner.state.pending_tensor.dimensions.is_empty());
                assert_eq!(owner.state.position, 33);
                assert_eq!(owner.state.prefix, (stop - 33) as usize);
                assert_eq!(owner.state.prefix_position, stop);
                assert_eq!(
                    &owner.state.scalar[..owner.state.prefix],
                    &bytes[33..stop as usize]
                );
                match owner.refusal() {
                    Some(GgufRefusalView::Format(GgufError::Truncated)) => assert_eq!(mode, 0),
                    Some(GgufRefusalView::Io(error)) => {
                        assert_eq!(mode, 1);
                        assert_eq!(error.to_string(), "original shape IO cause");
                    }
                    Some(GgufRefusalView::Panic(cause)) => {
                        assert_eq!(mode, 3);
                        assert_eq!(cause.downcast_ref::<u64>(), Some(&701));
                    }
                    other => panic!("{other:?}"),
                }
                assert_eq!(GgufDocument::read(&mut owner, None), result);
                assert_eq!(owner.state.pending_tensor.rank, None);
            }
        }
    }
    #[test]
    fn original_name_tensor_and_aggregate_limits_still_precede_shape_effects() {
        let bytes = literal(&[0], 0, 0);
        for (limits, name) in [
            (
                GgufLimits {
                    tensors: 0,
                    ..GgufLimits::default()
                },
                "tensor count",
            ),
            (
                GgufLimits {
                    string_bytes: 0,
                    ..GgufLimits::default()
                },
                "string bytes",
            ),
            (
                GgufLimits {
                    aggregate_string_bytes: 0,
                    ..GgufLimits::default()
                },
                "aggregate string bytes",
            ),
        ] {
            let owner = read(bytes.clone(), limits);
            assert!(
                matches!(owner.refusal(),Some(GgufRefusalView::Format(GgufError::LimitExceeded {name:actual,value:1,limit:0})) if *actual==name)
            );
            assert!(owner.state.pending_tensor.rank.is_none());
            assert!(owner.state.watermark.is_none());
        }
    }
    #[test]
    fn header_name_and_padding_prefixes_preserve_original_backing_and_worker_frontiers() {
        let bytes = literal(&[u64::MAX, 2, 0], 0, 0);
        for stop in (0..37).chain(73..96) {
            for mode in [0, 1, 2, 3] {
                let mut owner = GgufReadConstruction::holding(
                    GgufReadInput::Reader {
                        file_len: bytes.len() as u64,
                        reader: FrontierReader {
                            bytes: Cursor::new(bytes.clone()),
                            stop,
                            mode,
                            interrupted: false,
                        },
                    },
                    GgufLimits::default(),
                );
                let result = GgufDocument::read(&mut owner, None);
                if mode == 2 {
                    assert_eq!(result, Ok(()));
                    assert_eq!(
                        owner
                            .state
                            .transient
                            .as_ref()
                            .expect("original transient")
                            .to_string(),
                        "original transient"
                    );
                    admitted_as_read_again(owner.document().expect("same document"), &bytes);
                    assert!(owner.state.pipeline.hashed());
                    continue;
                }
                assert!(result.is_err());
                assert!(owner.document().is_none());
                assert!(owner.state.watermark.is_none());
                assert!(owner.state.pipeline.workers.is_empty());
                assert_eq!(owner.state.pending_tensor.rank, None);
                assert_eq!(owner.state.pending_tensor.raw_type, None);
                assert_eq!(owner.state.pending_tensor.relative_offset, None);
                let field_start = if stop < 4 {
                    0
                } else if stop < 8 {
                    4
                } else if stop < 16 {
                    8
                } else if stop < 24 {
                    16
                } else if stop < 32 {
                    24
                } else if stop < 33 {
                    32
                } else if stop < 37 {
                    33
                } else {
                    73
                };
                assert_eq!(owner.state.position, field_start);
                assert_eq!(owner.state.prefix_position, stop);
                assert_eq!(owner.state.prefix, (stop - field_start) as usize);
                let pending = if stop == 32 || stop >= 73 {
                    &owner.state.pending_bytes[..owner.state.prefix]
                } else {
                    &owner.state.scalar[..owner.state.prefix]
                };
                assert_eq!(pending, &bytes[field_start as usize..stop as usize]);
                if stop >= 73 {
                    assert_eq!(owner.state.tensors.len(), 1);
                    assert_eq!(owner.state.tensors[0].dimensions, [u64::MAX, 2, 0]);
                    assert_eq!(owner.state.tensors[0].relative_offset, 0);
                    assert_eq!(owner.state.tensors[0].byte_len, 0);
                    assert_eq!(owner.state.data_offset, Some(96));
                    assert_eq!(owner.state.pending_tensor.name, None);
                } else {
                    assert!(owner.state.tensors.is_empty());
                    assert_eq!(
                        owner.state.pending_tensor.name.as_deref(),
                        if stop >= 33 { Some("a") } else { None }
                    );
                }
                match owner.refusal() {
                    Some(GgufRefusalView::Format(GgufError::Truncated)) => assert_eq!(mode, 0),
                    Some(GgufRefusalView::Io(error)) => {
                        assert_eq!(mode, 1);
                        assert_eq!(error.to_string(), "original shape IO cause");
                    }
                    Some(GgufRefusalView::Panic(payload)) => {
                        assert_eq!(mode, 3);
                        assert_eq!(payload.downcast_ref::<u64>(), Some(&701));
                    }
                    other => panic!("{stop} {mode}: {other:?}"),
                }
                let backing = owner.state.pending_bytes.as_ptr();
                let tensor_backing = owner.state.tensors.as_ptr();
                let cause = owner.state.error.as_ref().map(std::ptr::from_ref);
                let panic = owner.state.panic.as_ref().map(|p| std::ptr::from_ref(&**p));
                assert_eq!(GgufDocument::read(&mut owner, None), result);
                assert_eq!(backing, owner.state.pending_bytes.as_ptr());
                assert_eq!(tensor_backing, owner.state.tensors.as_ptr());
                assert_eq!(cause, owner.state.error.as_ref().map(std::ptr::from_ref));
                if let Some(ptr) = panic {
                    assert!(std::ptr::eq(
                        ptr,
                        std::ptr::from_ref(
                            &**owner.state.panic.as_ref().expect("same raw panic Box")
                        )
                    ));
                }
            }
        }
    }
    #[test]
    fn prior_empty_record_and_every_second_record_prefix_keep_separate_original_bodies() {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        for (name, dimensions) in [(b'a', vec![0]), (b'b', vec![u64::MAX, 2, 0])] {
            bytes.extend_from_slice(&1u64.to_le_bytes());
            bytes.push(name);
            bytes.extend_from_slice(&(dimensions.len() as u32).to_le_bytes());
            for dimension in dimensions {
                bytes.extend_from_slice(&dimension.to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes());
        }
        bytes.resize(128, 0);
        for stop in 70..106 {
            for mode in [0, 1, 2, 3] {
                let mut owner = GgufReadConstruction::holding(
                    GgufReadInput::Reader {
                        file_len: bytes.len() as u64,
                        reader: FrontierReader {
                            bytes: Cursor::new(bytes.clone()),
                            stop,
                            mode,
                            interrupted: false,
                        },
                    },
                    GgufLimits::default(),
                );
                let result = GgufDocument::read(&mut owner, None);
                if mode == 2 {
                    assert_eq!(result, Ok(()));
                    let doc = owner.document().expect("same completed pair");
                    assert_eq!(doc.tensors().len(), 2);
                    assert_eq!(doc.tensors()[1].dimensions, [u64::MAX, 2, 0]);
                    assert_eq!(doc.tensor_leaves(0), Some(&[][..]));
                    admitted_as_read_again(doc, &bytes);
                    assert!(owner.state.pipeline.hashed());
                    continue;
                }
                assert!(result.is_err());
                assert_eq!(owner.state.tensors.len(), 1);
                assert_eq!(owner.state.tensors[0].name, "a");
                assert_eq!(owner.state.tensors[0].dimensions, [0]);
                assert_eq!(owner.state.tensors[0].byte_len, 0);
                assert_eq!(owner.state.pending_tensor.name.as_deref(), Some("b"));
                assert_eq!(owner.state.pending_tensor.rank, Some(3));
                let complete = ((stop - 70) / 8).min(3) as usize;
                assert_eq!(
                    owner.state.pending_tensor.dimensions,
                    &[u64::MAX, 2, 0][..complete]
                );
                assert_eq!(
                    owner.state.pending_tensor.raw_type,
                    if stop >= 98 { Some(0) } else { None }
                );
                assert_eq!(
                    owner.state.pending_tensor.quantization,
                    if stop >= 98 {
                        Some(QuantizationType::F32)
                    } else {
                        None
                    }
                );
                assert_eq!(owner.state.pending_tensor.relative_offset, None);
                assert_eq!(owner.state.pending_tensor.elements, 1);
                assert!(owner.state.watermark.is_none());
                assert!(owner.state.pipeline.workers.is_empty());
                match owner.refusal() {
                    Some(GgufRefusalView::Format(GgufError::Truncated)) => assert_eq!(mode, 0),
                    Some(GgufRefusalView::Io(error)) => {
                        assert_eq!(mode, 1);
                        assert_eq!(error.to_string(), "original shape IO cause");
                    }
                    Some(GgufRefusalView::Panic(cause)) => {
                        assert_eq!(mode, 3);
                        assert_eq!(cause.downcast_ref::<u64>(), Some(&701));
                    }
                    other => panic!("{other:?}"),
                }
                let prior = owner.state.tensors.as_ptr();
                let pending = owner.state.pending_tensor.dimensions.as_ptr();
                let cause = owner.state.error.as_ref().map(std::ptr::from_ref);
                let panic = owner.state.panic.as_ref().map(|p| std::ptr::from_ref(&**p));
                assert_eq!(GgufDocument::read(&mut owner, None), result);
                assert_eq!(prior, owner.state.tensors.as_ptr());
                assert_eq!(pending, owner.state.pending_tensor.dimensions.as_ptr());
                assert_eq!(cause, owner.state.error.as_ref().map(std::ptr::from_ref));
                if let Some(ptr) = panic {
                    assert!(std::ptr::eq(
                        ptr,
                        std::ptr::from_ref(&**owner.state.panic.as_ref().expect("same Box"))
                    ));
                }
            }
        }
    }
}
