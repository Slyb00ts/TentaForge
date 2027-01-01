// =============================================================================
// File: admitted.rs
// Description: Immutable bounded tensor payload access after exact frozen GGUF admission.
// Example: FrozenGguf::open(&mut original, None)
// =============================================================================

use crate::gguf::frozen::{
    FrozenGgufConstruction, FrozenInterrupted, FrozenOutcome, OriginalFrozenDirectoryTarget,
};
use crate::{
    GgufDocument, GgufError, ProfileError, TensorDescriptor, declared_rms_norm_epsilon,
    declared_rope_frequency_base, validate_frozen,
};
use std::fmt;
use std::fs::File;
use std::io;

/// Positional file I/O where `std::os::unix::fs::FileExt` does not exist: the same words over
/// `seek_read` and `seek_write`, which move a cursor that nothing here reads.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) mod positional {
    use std::fs::File;
    use std::io;
    use std::os::windows::fs::FileExt as WindowsFileExt;

    pub(crate) trait AdmittedFileExt {
        fn read_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<usize>;
        fn write_at(&self, buffer: &[u8], offset: u64) -> io::Result<usize>;

        fn read_exact_at(&self, mut buffer: &mut [u8], mut offset: u64) -> io::Result<()> {
            while !buffer.is_empty() {
                match self.read_at(buffer, offset) {
                    Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
                    Ok(read) => {
                        buffer = buffer.split_at_mut(read).1;
                        offset += read as u64;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(error),
                }
            }
            Ok(())
        }

        fn write_all_at(&self, mut buffer: &[u8], mut offset: u64) -> io::Result<()> {
            while !buffer.is_empty() {
                match self.write_at(buffer, offset) {
                    Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero)),
                    Ok(written) => {
                        buffer = buffer.split_at(written).1;
                        offset += written as u64;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(error),
                }
            }
            Ok(())
        }
    }

    impl AdmittedFileExt for File {
        fn read_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<usize> {
            self.seek_read(buffer, offset)
        }
        fn write_at(&self, buffer: &[u8], offset: u64) -> io::Result<usize> {
            self.seek_write(buffer, offset)
        }
    }
}
#[cfg(windows)]
use positional::AdmittedFileExt as FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

pub const MAX_PAYLOAD_READ_BYTES: usize = 16 * 1024 * 1024;

/// **An admitted model's bytes, read at the document's offsets** ([`FrozenGguf::admitted_bytes`]): its GGUF file, or a
/// release directory's virtual stream.
pub enum AdmittedBytes {
    File(File),
    Release(crate::ReleaseFiles),
}

impl AdmittedBytes {
    /// **The files these bytes are read from, each with the length it was admitted at**, in the order
    /// [`crate::FileStretch::file`] names them: a release's shards at the lengths their headers were read at (a read
    /// refuses any other), or the GGUF file at its length now (its own reads hold it to none).
    ///
    /// # Errors
    ///
    /// The GGUF file's `fstat`.
    pub fn files(&self) -> io::Result<Vec<(&File, u64)>> {
        Ok(match self {
            Self::File(file) => vec![(file, file.metadata()?.len())],
            Self::Release(files) => files.files().collect(),
        })
    }

    /// **Every stretch of these bytes that lies in a file as it is**, in stream order: the whole GGUF file, or a
    /// release's ([`crate::ReleaseFiles::stretches`]).
    ///
    /// # Errors
    ///
    /// The GGUF file's `fstat`.
    pub fn stretches(&self) -> io::Result<Vec<crate::FileStretch>> {
        Ok(match self {
            Self::File(file) => vec![crate::FileStretch {
                start: 0,
                length: file.metadata()?.len(),
                file: 0,
                offset: 0,
            }],
            Self::Release(files) => files.stretches(),
        })
    }
}

impl tenta_ngram::PositionalRead for AdmittedBytes {
    fn read_exact_at(&self, into: &mut [u8], at: u64) -> io::Result<()> {
        match self {
            Self::File(file) => tenta_ngram::PositionalRead::read_exact_at(file, into, at),
            Self::Release(files) => files.read_exact_at(into, at),
        }
    }
}

pub struct FrozenGguf {
    original: FrozenCompleted,
}

/// **What an admitted model's bytes are read from**: one GGUF file, or a release directory's shards.
enum FrozenRead {
    Pair(Box<crate::gguf::nano_pair::NanoPair>, Box<GgufDocument>),
    Path(Box<crate::gguf::owning::CompletedPathRead>),
    Release {
        document: Box<GgufDocument>,
        files: crate::ReleaseFiles,
    },
}

impl FrozenRead {
    const fn document(&self) -> &GgufDocument {
        match self {
            Self::Pair(_, doc) => doc,
            Self::Path(read) => read.document(),
            Self::Release { document, .. } => document,
        }
    }
    const fn files(&self) -> WeightFiles<'_> {
        match self {
            Self::Pair(pair, _) => WeightFiles::Pair(pair.view()),
            Self::Path(read) => WeightFiles::File(read.file()),
            Self::Release { files, .. } => WeightFiles::Release(files),
        }
    }
}

/// **The bytes a payload read reaches**: the admitted file, whose length is checked unchanged at every read, or a
/// release's virtual stream, whose shards are.
#[derive(Clone, Copy, Debug)]
enum WeightFiles<'a> {
    Pair(crate::gguf::nano_pair::View<'a>),
    File(&'a File),
    Release(&'a crate::ReleaseFiles),
}

impl WeightFiles<'_> {
    fn read_exact_at(
        self,
        destination: &mut [u8],
        offset: u64,
        admitted_len: u64,
    ) -> Result<(), PayloadError> {
        match self {
            Self::Pair(pair) => pair.read(offset, destination),
            Self::File(file) => {
                let current_len = file.metadata().map_err(PayloadError::Io)?.len();
                if current_len != admitted_len {
                    return Err(PayloadError::FileLengthMismatch {
                        expected: admitted_len,
                        actual: current_len,
                    });
                }
                file.read_exact_at(destination, offset)
                    .map_err(PayloadError::Io)
            }
            Self::Release(files) => files
                .read_exact_at(destination, offset)
                .map_err(PayloadError::Io),
        }
    }
}

struct FrozenCompleted {
    read: FrozenRead,
    rope_frequency_base: f32,
    rms_norm_epsilon: f32,
    recognised: crate::RecognisedModel,
    #[expect(
        dead_code,
        reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
    )]
    entered: bool,
    #[expect(
        dead_code,
        reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
    )]
    complete: bool,
    #[expect(
        dead_code,
        reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
    )]
    interruption: Option<FrozenInterrupted>,
    #[expect(
        dead_code,
        reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
    )]
    profile_error: Option<ProfileError>,
    #[expect(
        dead_code,
        reason = "Completed original custody is retained by the owning-GGUF contract; payload loans do not inspect it"
    )]
    panic: Option<Box<dyn std::any::Any + Send>>,
}

#[derive(Clone, Copy, Debug)]
pub struct FrozenPayloadSource<'owner> {
    file: WeightFiles<'owner>,
    document: &'owner GgufDocument,
    recognised: &'owner crate::RecognisedModel,
    rope_frequency_base: f32,
    rms_norm_epsilon: f32,
}

impl FrozenGguf {
    /// Borrow the authenticated Nano directory and original handles for a verified transfer.
    pub fn nano_target(&self) -> Result<crate::NanoTargetSource<'_>, String> {
        if let FrozenRead::Pair(pair, _) = &self.original.read {
            return pair.target();
        }
        if let FrozenRead::Release { document, files } = &self.original.read {
            return crate::NanoTargetSource::from_release(document, files);
        }
        let FrozenRead::Path(read) = &self.original.read else {
            return Err("expected a retained Nano source".into());
        };
        crate::NanoTargetSource::from_retained("target", vec![(read.document(), read.file())])
    }
}

impl FrozenGguf {
    pub fn open(
        original: &mut FrozenGgufConstruction,
        directory: Option<&mut OriginalFrozenDirectoryTarget<'_>>,
    ) -> Result<(), FrozenInterrupted> {
        if let Some(cause) = original.interruption {
            return Err(cause);
        }
        if original.entered {
            original.interruption = Some(FrozenInterrupted::Reentry);
            return Err(FrozenInterrupted::Reentry);
        }
        original.entered = true;
        let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some((path, limits, release)) = original
                .read
                .as_mut()
                .ok_or(FrozenInterrupted::Reentry)?
                .directory_source()
                .map_err(FrozenInterrupted::Read)?
            {
                if release {
                    return open_release(original, &path);
                }
                original.pair = Some(Box::new(crate::gguf::nano_pair::NanoPair::new(
                    path, limits,
                )));
                original.read = None;
            }
            let document = if let Some(pair) = original.pair.as_mut() {
                match pair.open(directory) {
                    Ok(doc) => &**original.joined.insert(Box::new(doc)),
                    Err(reason) => {
                        if let Some(cause) = pair.failed {
                            return Err(FrozenInterrupted::Read(cause));
                        }
                        original.profile_error =
                            Some(ProfileError::Recognition(crate::RecognitionError::Key {
                                key: "split.count".to_owned(),
                                reason,
                            }));
                        return Err(FrozenInterrupted::Profile);
                    }
                }
            } else {
                let read = original.read.as_mut().ok_or(FrozenInterrupted::Reentry)?;
                match crate::gguf::owning::read_frozen(read, directory) {
                    Ok(()) => {}
                    Err(crate::gguf::owning::FrozenInputFailure::Read(cause)) => {
                        return Err(FrozenInterrupted::Read(cause));
                    }
                }
                read.document().ok_or(FrozenInterrupted::Reentry)?
            };
            {
                // ADR-0070: the file is what its own metadata says, never a pinned length or digest
                let family = match validate_frozen(document) {
                    Ok(recognised) => {
                        let family = recognised.family;
                        original.recognised = Some(recognised);
                        family
                    }
                    Err(cause) => {
                        original.profile_error = Some(cause);
                        return Err(FrozenInterrupted::Profile);
                    }
                };
                match declared_rope_frequency_base(document, family) {
                    Ok(value) => original.rope_frequency_base = Some(value),
                    Err(cause) => {
                        original.profile_error = Some(cause);
                        return Err(FrozenInterrupted::Profile);
                    }
                }
                match declared_rms_norm_epsilon(document, family) {
                    Ok(value) => original.rms_norm_epsilon = Some(value),
                    Err(cause) => {
                        original.profile_error = Some(cause);
                        return Err(FrozenInterrupted::Profile);
                    }
                }
            }
            if original.pair.is_some() {
                original.complete = true;
                return Ok(());
            }
            let Some(read) = original.read.take() else {
                return Err(FrozenInterrupted::Reentry);
            };
            match read.into_ready() {
                crate::GgufReadOutcome::Ready(ready) => original.ready = Some(ready),
                crate::GgufReadOutcome::Interrupted(read) => {
                    original.read = Some(read);
                    return Err(FrozenInterrupted::Reentry);
                }
            }
            original.complete = true;
            Ok(())
        }));
        match reply {
            Ok(Ok(())) => Ok(()),
            Ok(Err(cause)) => {
                original.interruption = Some(cause);
                Err(cause)
            }
            Err(payload) => {
                original.panic = Some(payload);
                original.interruption = Some(FrozenInterrupted::Panic);
                Err(FrozenInterrupted::Panic)
            }
        }
    }

    pub const fn payload_source(&self) -> FrozenPayloadSource<'_> {
        FrozenPayloadSource {
            file: self.original.read.files(),
            document: self.original.read.document(),
            recognised: &self.original.recognised,
            rope_frequency_base: self.original.rope_frequency_base,
            rms_norm_epsilon: self.original.rms_norm_epsilon,
        }
    }
}

/// **Opens a release directory** (`crate::release`): its document read and recognised by its own metadata, as a
/// GGUF file's is; no directory is lent to an early pass, which reads one file.
fn open_release(
    original: &mut FrozenGgufConstruction,
    path: &std::path::Path,
) -> Result<(), FrozenInterrupted> {
    let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (document, files) = match crate::read_release(path) {
            Ok(read) => read,
            Err(cause) => {
                original.release_error = Some(cause);
                return Err(FrozenInterrupted::Release);
            }
        };
        let family = match validate_frozen(&document) {
            Ok(recognised) => {
                let family = recognised.family;
                original.recognised = Some(recognised);
                family
            }
            Err(cause) => {
                original.profile_error = Some(cause);
                return Err(FrozenInterrupted::Profile);
            }
        };
        match declared_rope_frequency_base(&document, family) {
            Ok(value) => original.rope_frequency_base = Some(value),
            Err(cause) => {
                original.profile_error = Some(cause);
                return Err(FrozenInterrupted::Profile);
            }
        }
        match declared_rms_norm_epsilon(&document, family) {
            Ok(value) => original.rms_norm_epsilon = Some(value),
            Err(cause) => {
                original.profile_error = Some(cause);
                return Err(FrozenInterrupted::Profile);
            }
        }
        original.release = Some((document, files));
        original.complete = true;
        Ok(())
    }));
    match reply {
        Ok(Ok(())) => Ok(()),
        Ok(Err(cause)) => {
            original.interruption = Some(cause);
            Err(cause)
        }
        Err(payload) => {
            original.panic = Some(payload);
            original.interruption = Some(FrozenInterrupted::Panic);
            Err(FrozenInterrupted::Panic)
        }
    }
}

impl FrozenGgufConstruction {
    pub fn into_ready(mut self) -> FrozenOutcome {
        if self.is_complete() && self.pair.is_some() {
            return match (
                self.pair.take(),
                self.joined.take(),
                self.rope_frequency_base,
                self.rms_norm_epsilon,
                self.recognised.take(),
            ) {
                (Some(pair), Some(doc), Some(rope), Some(rms), Some(recognised)) => {
                    FrozenOutcome::Ready(FrozenGguf {
                        original: FrozenCompleted {
                            read: FrozenRead::Pair(pair, doc),
                            rope_frequency_base: rope,
                            rms_norm_epsilon: rms,
                            recognised,
                            entered: self.entered,
                            complete: self.complete,
                            interruption: self.interruption,
                            profile_error: self.profile_error,
                            panic: self.panic,
                        },
                    })
                }
                (pair, joined, _, _, recognised) => {
                    self.pair = pair;
                    self.joined = joined;
                    self.recognised = recognised;
                    FrozenOutcome::Interrupted(self)
                }
            };
        }
        if self.is_complete()
            && let Some((document, files)) = self.release.take()
        {
            return match (
                self.rope_frequency_base,
                self.rms_norm_epsilon,
                self.recognised.take(),
            ) {
                (Some(rope), Some(rms), Some(recognised)) => FrozenOutcome::Ready(FrozenGguf {
                    original: FrozenCompleted {
                        read: FrozenRead::Release {
                            document: Box::new(document),
                            files,
                        },
                        rope_frequency_base: rope,
                        rms_norm_epsilon: rms,
                        recognised,
                        entered: self.entered,
                        complete: self.complete,
                        interruption: self.interruption,
                        profile_error: self.profile_error,
                        panic: self.panic,
                    },
                }),
                (_, _, recognised) => {
                    self.recognised = recognised;
                    self.release = Some((document, files));
                    FrozenOutcome::Interrupted(self)
                }
            };
        }
        if !self.is_complete()
            || self.ready.as_ref().is_none_or(|ready| !ready.is_path())
            || self.rope_frequency_base.is_none()
            || self.rms_norm_epsilon.is_none()
            || self.recognised.is_none()
        {
            return FrozenOutcome::Interrupted(self);
        }
        let Self {
            read,
            ready,
            entered,
            complete,
            rope_frequency_base,
            rms_norm_epsilon,
            recognised,
            interruption,
            profile_error,
            panic,
            release_path,
            release,
            release_error,
            pair,
            joined,
        } = self;
        match (ready, rope_frequency_base, rms_norm_epsilon, recognised) {
            (Some(ready), Some(rope), Some(rms), Some(recognised)) => match ready.into_path() {
                crate::gguf::owning::PathReadCompletion::Ready(read) => {
                    FrozenOutcome::Ready(FrozenGguf {
                        original: FrozenCompleted {
                            read: FrozenRead::Path(Box::new(read)),
                            rope_frequency_base: rope,
                            rms_norm_epsilon: rms,
                            recognised,
                            entered,
                            complete,
                            interruption,
                            profile_error,
                            panic,
                        },
                    })
                }
                crate::gguf::owning::PathReadCompletion::WrongInput(ready) => {
                    FrozenOutcome::Interrupted(Self {
                        read,
                        ready: Some(ready),
                        entered,
                        complete,
                        rope_frequency_base: Some(rope),
                        rms_norm_epsilon: Some(rms),
                        recognised: Some(recognised),
                        interruption,
                        profile_error,
                        panic,
                        release_path,
                        release,
                        release_error,
                        pair,
                        joined,
                    })
                }
            },
            (ready, rope_frequency_base, rms_norm_epsilon, recognised) => {
                FrozenOutcome::Interrupted(Self {
                    read,
                    ready,
                    entered,
                    complete,
                    rope_frequency_base,
                    rms_norm_epsilon,
                    recognised,
                    interruption,
                    profile_error,
                    panic,
                    release_path,
                    release,
                    release_error,
                    pair,
                    joined,
                })
            }
        }
    }
}

impl<'owner> FrozenPayloadSource<'owner> {
    /// **The model the file is recognised as by its own metadata** (ADR-0070).
    pub const fn recognised(&self) -> &'owner crate::RecognisedModel {
        self.recognised
    }

    /// The file's content identity as the retained document was admitted (`gguf-artifact`/2).
    pub const fn digest(&self) -> [u8; 32] {
        self.document.digest()
    }

    /// The exact length captured while the retained document was admitted.
    pub const fn file_len(&self) -> u64 {
        self.document.file_len()
    }

    /// Reads one bounded range of the admitted artifact into caller-owned storage.
    ///
    /// The retained descriptor is checked again before every read. This keeps reads on the
    /// original file after a path replacement and catches truncation or growth of that retained
    /// file; content changes at the same length are left for later artifact hash verification.
    pub fn read_into(&self, offset: u64, destination: &mut [u8]) -> Result<(), PayloadError> {
        checked_read_range(offset, destination.len(), self.file_len())?;
        self.file
            .read_exact_at(destination, offset, self.file_len())
    }

    /// The rotary frequency base **this file declares**, proven at admission to be the one the
    /// frozen identity expects. Every rotary table in this workspace is built from this value; no
    /// caller may hold its own literal, because a caller that did once built Bielik's table from
    /// half the declared base and nothing compared the two.
    pub const fn rope_frequency_base(&self) -> f32 {
        self.rope_frequency_base
    }

    /// The query-head count **this file declares**.
    ///
    /// Read on demand rather than at admission, because it is a shape and not part of the frozen
    /// identity: there is no expected value to check it against, and the file it came out of is
    /// already proven by its digest. A file whose metadata does not carry it, or carries it as
    /// something other than an unsigned integer, is a refusal — this reader does not guess a head
    /// count.
    pub fn attention_head_count(&self) -> Result<u32, PayloadError> {
        self.unsigned("attention.head_count")
    }

    /// **Every width this file declares, in the one form an engine takes.**
    ///
    /// `TF-P02-055`: the accessors below answer one question each and were read one at a time by
    /// two engines that each assembled their own struct out of them. This assembles it once, under
    /// the architecture prefix the profile names, and a model with no recurrence is a schedule of
    /// full attention rather than a separate kind of thing.
    pub fn shape(&self) -> Result<tenta_core_types::ModelShape, PayloadError> {
        // a `qwen4exp` file's shape is its own reader's (the residual stream, the routed block and the table)
        if self.recognised.family == tenta_core_types::ModelFamily::Qwen4Exp {
            return crate::read_qwen4exp(self.document)
                .map(|model| model.shape)
                .map_err(|error| PayloadError::Shape(error.to_string()));
        }
        crate::read_shape(self.document, self.recognised.family)
            .map_err(|error| PayloadError::Shape(error.to_string()))
    }

    /// The longest context **this file declares**, which is what a command that names none takes.
    pub fn context_length(&self) -> Result<u32, PayloadError> {
        self.unsigned("context_length")
    }

    /// The model width **this file declares**.
    pub fn embedding_length(&self) -> Result<u32, PayloadError> {
        self.unsigned("embedding_length")
    }

    /// The elements one cache position occupies: grouped key heads times the length of one.
    ///
    /// Computed rather than read, because no GGUF key carries the product. Both factors are the
    /// file's own and the multiplication is checked, so a file declaring something absurd is a
    /// refusal rather than a wrapped number.
    pub fn kv_elements(&self) -> Result<u32, PayloadError> {
        if self.recognised.family == tenta_core_types::ModelFamily::NemoChonkNano {
            // The checked per-layer table selects one KV head on sparse blocks.
            return u32::try_from(self.shape()?.kv_elements)
                .map_err(|_| PayloadError::ArithmeticOverflow);
        }
        let heads = self.unsigned("attention.head_count_kv")?;
        let key_length = self.unsigned("attention.key_length")?;
        heads
            .checked_mul(key_length)
            .ok_or_else(|| PayloadError::MetadataOutOfRange {
                key: "the product of the grouped key head count and the key length".to_owned(),
            })
    }

    /// One unsigned value of the recognised family's key `<arch>.<suffix>`, refused when absent or of another kind.
    fn unsigned(&self, suffix: &str) -> Result<u32, PayloadError> {
        let key = self.recognised.family.key(suffix);
        match self.document.metadata(&key) {
            Some(crate::MetadataValue::Unsigned(value)) => {
                u32::try_from(*value).map_err(|_| PayloadError::MetadataOutOfRange { key })
            }
            _ => Err(PayloadError::MetadataMissing { key }),
        }
    }

    /// The RMS-normalization epsilon **this file declares**, proven at admission to be the one the
    /// frozen identity expects. Beside the rotary base and for the same reason: an engine that held
    /// its own literal held one that was right for one family and wrong for the other.
    pub const fn rms_norm_epsilon(&self) -> f32 {
        self.rms_norm_epsilon
    }

    pub const fn document(&self) -> &'owner GgufDocument {
        self.document
    }

    pub fn tensor(&self, name: &str) -> Result<TensorPayload<'owner>, PayloadError> {
        let descriptor = self
            .document
            .tensors()
            .iter()
            .find(|tensor| tensor.name == name)
            .ok_or_else(|| PayloadError::UnknownTensor(name.to_owned()))?;
        Ok(TensorPayload {
            file: self.file,
            admitted_file_len: self.file_len(),
            data_offset: self.document.data_offset(),
            descriptor,
        })
    }
}

#[cfg(feature = "fixture")]
pub mod test_support {
    use super::{FrozenGgufConstruction, FrozenOutcome};
    use crate::GgufReadReady;
    use std::io;

    /// Retains the actual fixture path input and all read progress in the frozen fixture.
    pub fn frozen(
        read: GgufReadReady<io::Empty>,
        family: tenta_core_types::ModelFamily,
    ) -> FrozenOutcome {
        // the fixture's own recognition where its document is a whole model, else `family` with no tensor (a fixture
        // of a few keys)
        let recognised = crate::recognise(read.document()).unwrap_or(crate::RecognisedModel {
            family,
            blocks: 0,
            decoder_layers: 0,
            hidden: 0,
            vocabulary: 0,
            tensors: Vec::new(),
            lineage: crate::Lineage::default(),
            suppressed: Vec::new(),
        });
        FrozenGgufConstruction {
            read: None,
            pair: None,
            joined: None,
            ready: Some(read),
            entered: true,
            complete: true,
            rope_frequency_base: Some(1.0),
            rms_norm_epsilon: Some(1.0),
            recognised: Some(recognised),
            interruption: None,
            profile_error: None,
            panic: None,
            release_path: None,
            release: None,
            release_error: None,
        }
        .into_ready()
    }
}

impl FrozenGguf {
    /// **A reader of its own on the admitted bytes**, for a reader that reads a region of them in place on threads of
    /// its own (a routed-stream model's n-gram table, ABI 78): the admitted GGUF file's descriptor cloned, or a release
    /// directory's virtual stream over its shards opened anew, read at the document's offsets either way.
    ///
    /// # Errors
    ///
    /// The system's refusal to duplicate a descriptor.
    pub fn admitted_bytes(&self) -> io::Result<AdmittedBytes> {
        match &self.original.read {
            FrozenRead::Pair(..) => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Nano sets require authenticated tensor reads",
            )),
            FrozenRead::Path(read) => read.file().try_clone().map(AdmittedBytes::File),
            FrozenRead::Release { files, .. } => files.try_clone().map(AdmittedBytes::Release),
        }
    }

    /// One metadata value of the admitted file, by key (read-only).
    pub fn metadata(&self, key: &str) -> Option<&crate::MetadataValue> {
        self.payload_source().document().metadata(key)
    }
    pub const fn digest(&self) -> [u8; 32] {
        self.payload_source().digest()
    }
    pub const fn file_len(&self) -> u64 {
        self.payload_source().file_len()
    }
    pub fn read_into(&self, offset: u64, destination: &mut [u8]) -> Result<(), PayloadError> {
        self.payload_source().read_into(offset, destination)
    }
    pub const fn rope_frequency_base(&self) -> f32 {
        self.payload_source().rope_frequency_base()
    }
    pub fn attention_head_count(&self) -> Result<u32, PayloadError> {
        self.payload_source().attention_head_count()
    }
    pub fn shape(&self) -> Result<tenta_core_types::ModelShape, PayloadError> {
        self.payload_source().shape()
    }
    pub fn context_length(&self) -> Result<u32, PayloadError> {
        self.payload_source().context_length()
    }
    pub fn embedding_length(&self) -> Result<u32, PayloadError> {
        self.payload_source().embedding_length()
    }
    pub fn kv_elements(&self) -> Result<u32, PayloadError> {
        self.payload_source().kv_elements()
    }
    pub const fn rms_norm_epsilon(&self) -> f32 {
        self.payload_source().rms_norm_epsilon()
    }
    /// **The model the file is recognised as by its own metadata** (ADR-0070).
    pub const fn recognised(&self) -> &crate::RecognisedModel {
        &self.original.recognised
    }
    pub const fn document(&self) -> &GgufDocument {
        self.original.read.document()
    }
    /// Materialize the original Nano release's prediction block from the already admitted source.
    ///
    /// # Errors
    ///
    /// A different source or a change to any retained shard length or to the head's derived bytes.
    pub fn nano_prediction(&self) -> io::Result<Vec<u8>> {
        match &self.original.read {
            FrozenRead::Release { files, .. } => files.nano_prediction(),
            _ => Err(io::Error::other(
                "the Nano prediction block requires its original release",
            )),
        }
    }

    /// The domain of the source's content identity. Only the original two-member owner has a set's, and only NemoChonk
    /// Nano's original release one of its own; every other release is identified as an artifact.
    pub const fn source_domain(&self) -> &'static str {
        match &self.original.read {
            FrozenRead::Pair(..) => "gguf-set",
            FrozenRead::Release { files, .. } if files.nano().is_some() => {
                tenta_execution_artifact::NEMOCHONK_RELEASE_SOURCE
            }
            FrozenRead::Path(_) | FrozenRead::Release { .. } => "gguf-artifact",
        }
    }
    /// Whether the model was admitted from a release directory rather than a GGUF file.
    pub const fn is_release(&self) -> bool {
        matches!(self.original.read, FrozenRead::Release { .. })
    }
    pub fn tensor(&self, name: &str) -> Result<TensorPayload<'_>, PayloadError> {
        self.payload_source().tensor(name)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TensorPayload<'a> {
    file: WeightFiles<'a>,
    admitted_file_len: u64,
    data_offset: u64,
    descriptor: &'a TensorDescriptor,
}

impl TensorPayload<'_> {
    pub const fn descriptor(&self) -> &TensorDescriptor {
        self.descriptor
    }

    /// Validates a complete tensor extent without applying the per-read chunk limit.
    pub fn validate_extent(&self, offset: u64, length: usize) -> Result<(), PayloadError> {
        let relative_end = checked_extent(offset, length, self.descriptor.byte_len).map_err(
            |error| match error {
                PayloadError::SourceRangeOutOfBounds => PayloadError::TensorRangeOutOfBounds,
                other => other,
            },
        )?;
        let absolute_end = self
            .data_offset
            .checked_add(self.descriptor.relative_offset)
            .and_then(|start| start.checked_add(relative_end))
            .ok_or(PayloadError::ArithmeticOverflow)?;
        if absolute_end > self.admitted_file_len {
            return Err(PayloadError::TensorRangeOutOfBounds);
        }
        Ok(())
    }

    /// Validates one bounded tensor read without touching the retained descriptor.
    pub fn validate_range(&self, offset: u64, length: usize) -> Result<(), PayloadError> {
        if length == 0 || length > MAX_PAYLOAD_READ_BYTES {
            return Err(PayloadError::ReadLimitExceeded(length));
        }
        self.validate_extent(offset, length)
    }

    pub fn read_into(&self, offset: u64, destination: &mut [u8]) -> Result<(), PayloadError> {
        self.validate_range(offset, destination.len())?;
        let absolute = self
            .data_offset
            .checked_add(self.descriptor.relative_offset)
            .and_then(|start| start.checked_add(offset))
            .ok_or(PayloadError::ArithmeticOverflow)?;
        self.file
            .read_exact_at(destination, absolute, self.admitted_file_len)
    }
}

fn checked_extent(offset: u64, length: usize, bound: u64) -> Result<u64, PayloadError> {
    if length == 0 {
        return Err(PayloadError::ReadLimitExceeded(0));
    }
    let length = u64::try_from(length).map_err(|_| PayloadError::ArithmeticOverflow)?;
    let end = offset
        .checked_add(length)
        .ok_or(PayloadError::ArithmeticOverflow)?;
    if end > bound {
        return Err(PayloadError::SourceRangeOutOfBounds);
    }
    Ok(end)
}

fn checked_read_range(offset: u64, length: usize, bound: u64) -> Result<u64, PayloadError> {
    if length > MAX_PAYLOAD_READ_BYTES {
        return Err(PayloadError::ReadLimitExceeded(length));
    }
    checked_extent(offset, length, bound)
}

#[derive(Debug)]
pub enum PayloadError {
    Io(io::Error),
    Gguf(GgufError),
    Profile(ProfileError),
    FileLengthMismatch {
        expected: u64,
        actual: u64,
    },
    /// A width the shape needs is missing, or two declarations of it disagree.
    Shape(String),
    UnknownTensor(String),
    ReadLimitExceeded(usize),
    SourceRangeOutOfBounds,
    TensorRangeOutOfBounds,
    ArithmeticOverflow,
    /// A metadata key this reader needs is absent, or carries a value of the wrong kind.
    MetadataMissing {
        key: String,
    },
    /// A metadata key carries a value the type it has to become cannot hold.
    MetadataOutOfRange {
        key: String,
    },
}

impl fmt::Display for PayloadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for PayloadError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GgufLimits;
    use crate::QuantizationType;
    use crate::{GgufReadConstruction, GgufReadInput, GgufReadOutcome, GgufReadReady};
    use std::fs::{OpenOptions, remove_file};
    use std::io::Cursor;
    use std::io::Write;

    fn parsed(bytes: &[u8]) -> GgufReadReady<Cursor<Vec<u8>>> {
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: Cursor::new(bytes.to_vec()),
                file_len: bytes.len() as u64,
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut original, None).expect("tiny GGUF document");
        match original.into_ready() {
            GgufReadOutcome::Ready(ready) => ready,
            GgufReadOutcome::Interrupted(_) => panic!("complete tiny GGUF source"),
        }
    }

    fn empty_document(payload: &[u8]) -> (Vec<u8>, GgufReadReady<Cursor<Vec<u8>>>) {
        let mut bytes = Vec::with_capacity(32 + payload.len());
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.resize(32, 0);
        bytes.extend_from_slice(payload);
        let original = parsed(&bytes);
        (bytes, original)
    }

    fn admitted<'a>(file: &'a File, document: &'a GgufDocument) -> FrozenPayloadSource<'a> {
        // a payload loan reads no recognition: a model of no tensor stands for it
        static NONE: crate::RecognisedModel = crate::RecognisedModel {
            family: tenta_core_types::ModelFamily::LlamaDense,
            blocks: 0,
            decoder_layers: 0,
            hidden: 0,
            vocabulary: 0,
            tensors: Vec::new(),
            lineage: crate::Lineage {
                base_models: Vec::new(),
                names: Vec::new(),
            },
            suppressed: Vec::new(),
        };
        FrozenPayloadSource {
            file: WeightFiles::File(file),
            document,
            recognised: &NONE,
            rope_frequency_base: 1.0,
            rms_norm_epsilon: 1.0,
        }
    }

    fn temporary_path(label: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "tentaforge-admitted-{label}-{}-{}",
            std::process::id(),
            std::thread::current()
                .name()
                .unwrap_or("test")
                .replace("::", "-")
        ))
    }

    fn retained_file(
        label: &str,
        bytes: &[u8],
    ) -> (std::path::PathBuf, File, GgufReadReady<Cursor<Vec<u8>>>) {
        let path = temporary_path(label);
        let mut file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("temporary file");
        file.write_all(bytes).expect("temporary bytes");
        let document = parsed(bytes);
        (path, file, document)
    }

    #[test]
    fn admitted_identity_is_the_retained_document_identity() {
        let (bytes, document) = empty_document(b"payload");
        let path = temporary_path("identity");
        let mut file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("temporary file");
        file.set_len(bytes.len() as u64).expect("size file");
        file.write_all(&bytes).expect("temporary bytes");
        let model = admitted(&file, document.document());
        assert_eq!(model.digest(), document.document().digest());
        assert_eq!(model.file_len(), document.document().file_len());
        remove_file(path).expect("remove temporary file");
    }

    #[test]
    fn whole_artifact_ranges_are_bounded_and_leave_failures_untouched() {
        let (bytes, _) = empty_document(b"0123456789");
        let (path, file, document) = retained_file("whole-range", &bytes);
        let model = admitted(&file, document.document());
        let mut destination = [0xaa; 4];
        model.read_into(34, &mut destination).expect("exact range");
        assert_eq!(destination, *b"2345");

        let mut unchanged = [0xaa; 4];
        assert!(matches!(
            model.read_into(0, &mut unchanged[..0]),
            Err(PayloadError::ReadLimitExceeded(0))
        ));
        assert_eq!(unchanged, [0xaa; 4]);

        let mut unchanged = vec![0xaa; MAX_PAYLOAD_READ_BYTES + 1];
        assert!(matches!(
            model.read_into(0, &mut unchanged),
            Err(PayloadError::ReadLimitExceeded(_))
        ));
        assert!(unchanged.iter().all(|byte| *byte == 0xaa));

        let mut unchanged = [0xaa; 2];
        assert!(matches!(
            model.read_into(u64::MAX, &mut unchanged),
            Err(PayloadError::ArithmeticOverflow)
        ));
        assert_eq!(unchanged, [0xaa; 2]);

        let mut unchanged = [0xaa; 2];
        assert!(matches!(
            model.read_into(bytes.len() as u64 - 1, &mut unchanged),
            Err(PayloadError::SourceRangeOutOfBounds)
        ));
        assert_eq!(unchanged, [0xaa; 2]);
        drop(file);
        remove_file(path).expect("remove temporary file");
    }

    #[test]
    fn retained_descriptor_survives_path_replacement() {
        let (original_bytes, _) = empty_document(b"original");
        let (path, file, document) = retained_file("replacement", &original_bytes);
        let model = admitted(&file, document.document());
        let replacement_path = temporary_path("replacement-new");
        std::fs::write(&replacement_path, {
            let mut bytes = original_bytes.clone();
            bytes[32..].copy_from_slice(b"replaced");
            bytes
        })
        .expect("replacement file");
        let old_path = temporary_path("replacement-old");
        std::fs::rename(&path, &old_path).expect("move retained path");
        std::fs::rename(&replacement_path, &path).expect("install replacement path");

        let mut destination = [0; 8];
        model
            .read_into(32, &mut destination)
            .expect("retained range");
        assert_eq!(&destination, b"original");
        drop(file);
        remove_file(old_path).expect("remove retained file");
        remove_file(path).expect("remove replacement file");
    }

    #[test]
    fn retained_length_mismatch_refuses_truncation_and_growth() {
        let (bytes, _) = empty_document(b"payload");
        let (path, file, document) = retained_file("length", &bytes);
        let model = admitted(&file, document.document());
        let mut destination = [0xaa; 1];
        file.set_len(bytes.len() as u64 - 1).expect("truncate file");
        assert!(matches!(
            model.read_into(32, &mut destination),
            Err(PayloadError::FileLengthMismatch { .. })
        ));
        assert_eq!(destination, [0xaa; 1]);
        file.set_len(bytes.len() as u64 + 1).expect("grow file");
        assert!(matches!(
            model.read_into(32, &mut destination),
            Err(PayloadError::FileLengthMismatch { .. })
        ));
        assert_eq!(destination, [0xaa; 1]);
        drop(file);
        remove_file(path).expect("remove temporary file");
    }

    #[test]
    fn tensor_length_mismatch_refuses_truncation_and_growth() {
        let path = temporary_path("tensor-length");
        let mut file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("temporary file");
        file.write_all(&[0, 1, 2, 3]).expect("temporary bytes");
        let descriptor = TensorDescriptor {
            name: "weight".to_owned(),
            dimensions: vec![4],
            quantization: QuantizationType::F32,
            relative_offset: 0,
            byte_len: 4,
        };
        let admitted_file_len = file.metadata().expect("temporary metadata").len();
        let payload = TensorPayload {
            file: WeightFiles::File(&file),
            admitted_file_len,
            data_offset: 0,
            descriptor: &descriptor,
        };
        let mut destination = [0xaa; 1];
        file.set_len(admitted_file_len - 1).expect("truncate file");
        assert!(matches!(
            payload.read_into(0, &mut destination),
            Err(PayloadError::FileLengthMismatch { .. })
        ));
        assert_eq!(destination, [0xaa; 1]);
        file.set_len(admitted_file_len + 1).expect("grow file");
        assert!(matches!(
            payload.read_into(0, &mut destination),
            Err(PayloadError::FileLengthMismatch { .. })
        ));
        assert_eq!(destination, [0xaa; 1]);
        drop(file);
        remove_file(path).expect("remove temporary file");
    }

    #[test]
    fn tensor_ranges_are_bounded_on_the_same_file_descriptor() {
        let path = std::env::temp_dir().join(format!(
            "tentaforge-payload-{}-{}",
            std::process::id(),
            std::thread::current()
                .name()
                .unwrap_or("test")
                .replace("::", "-")
        ));
        let mut file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("temporary file");
        file.write_all(&[0, 1, 2, 3, 4, 5, 6, 7])
            .expect("temporary bytes");
        let descriptor = TensorDescriptor {
            name: "weight".to_owned(),
            dimensions: vec![4],
            quantization: QuantizationType::F32,
            relative_offset: 2,
            byte_len: 4,
        };
        let admitted_file_len = file.metadata().expect("temporary metadata").len();
        let payload = TensorPayload {
            file: WeightFiles::File(&file),
            admitted_file_len,
            data_offset: 0,
            descriptor: &descriptor,
        };
        let mut bytes = [0; 2];
        payload.read_into(1, &mut bytes).expect("range");
        assert_eq!(bytes, [3, 4]);
        let mut unchanged = [0xaa; 2];
        assert!(matches!(
            payload.read_into(3, &mut unchanged),
            Err(PayloadError::TensorRangeOutOfBounds)
        ));
        assert_eq!(unchanged, [0xaa; 2]);
        let mut unchanged = vec![0xaa; MAX_PAYLOAD_READ_BYTES + 1];
        assert!(matches!(
            payload.read_into(0, &mut unchanged),
            Err(PayloadError::ReadLimitExceeded(_))
        ));
        assert!(unchanged.iter().all(|byte| *byte == 0xaa));
        drop(file);
        remove_file(path).expect("remove temporary file");
    }

    #[test]
    fn tensor_offset_overflow_is_refused_before_io() {
        let path = temporary_path("tensor-overflow");
        let file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("temporary file");
        let descriptor = TensorDescriptor {
            name: "weight".to_owned(),
            dimensions: vec![1],
            quantization: QuantizationType::F32,
            relative_offset: 0,
            byte_len: u64::MAX,
        };
        let payload = TensorPayload {
            file: WeightFiles::File(&file),
            admitted_file_len: 0,
            data_offset: 0,
            descriptor: &descriptor,
        };
        let mut destination = [0xaa; 1];
        assert!(matches!(
            payload.read_into(u64::MAX, &mut destination),
            Err(PayloadError::ArithmeticOverflow)
        ));
        assert_eq!(destination, [0xaa; 1]);
        drop(file);
        remove_file(path).expect("remove temporary file");
    }

    #[test]
    fn tensor_io_errors_are_propagated_after_validation() {
        let path = temporary_path("tensor-write-only");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&6u64.to_le_bytes());
        bytes.extend_from_slice(b"weight");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.resize(64, 0);
        bytes.extend_from_slice(&[1, 2, 3, 4]);
        let document = parsed(&bytes);
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .expect("write-only temporary file");
        file.write_all(&bytes).expect("actual GGUF bytes");
        let model = admitted(&file, document.document());
        let payload = model.tensor("weight").expect("actual F32 tensor");
        payload.validate_range(0, 1).expect("valid source extent");
        assert_eq!(
            file.metadata().expect("file metadata").len(),
            model.file_len()
        );
        let mut control = [0xaa; 1];
        let expected = file
            .read_at(&mut control, document.document().data_offset())
            .expect_err("write-only descriptor refuses an actual OS read");
        assert_eq!(control, [0xaa; 1]);
        let mut destination = [0xaa; 1];
        let error = payload
            .read_into(0, &mut destination)
            .expect_err("write-only descriptor is an I/O error");
        let PayloadError::Io(error) = error else {
            panic!("valid source range must reach the retained descriptor I/O error");
        };
        assert_eq!(error.kind(), expected.kind());
        assert_eq!(error.raw_os_error(), expected.raw_os_error());
        assert_eq!(destination, [0xaa; 1]);
        drop(file);
        remove_file(path).expect("remove temporary file");
    }

    #[test]
    fn whole_artifact_io_errors_are_propagated_after_validation() {
        let path = temporary_path("whole-write-only");
        let (bytes, document) = empty_document(b"payload");
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .expect("write-only temporary file");
        file.write_all(&bytes).expect("actual GGUF bytes");
        let model = admitted(&file, document.document());
        checked_read_range(0, 1, model.file_len()).expect("valid source extent");
        assert_eq!(
            file.metadata().expect("file metadata").len(),
            model.file_len()
        );
        let mut control = [0xaa; 1];
        let expected = file
            .read_at(&mut control, 0)
            .expect_err("write-only descriptor refuses an actual OS read");
        assert_eq!(control, [0xaa; 1]);
        let mut destination = [0xaa; 1];
        let error = model
            .read_into(0, &mut destination)
            .expect_err("write-only descriptor is an I/O error");
        let PayloadError::Io(error) = error else {
            panic!("valid source range must reach the retained descriptor I/O error");
        };
        assert_eq!(error.kind(), expected.kind());
        assert_eq!(error.raw_os_error(), expected.raw_os_error());
        assert_eq!(destination, [0xaa; 1]);
        drop(file);
        remove_file(path).expect("remove temporary file");
    }
}
