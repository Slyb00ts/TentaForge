// =============================================================================
// File: frozen.rs
// Description: Whole frozen GGUF construction and original directory receiver loans.
// Example: FrozenGgufConstruction::holding(path, limits)
// =============================================================================

use super::owning::{
    DirectoryInterrupted, DirectoryReceiverRefused, GgufDirectoryView, GgufReadConstruction,
    GgufReadInput, GgufReadInterrupted, GgufRefusalView, OriginalDirectoryBody,
    OriginalDirectoryRefusalView, RetainedPanicView,
};
use crate::{GgufDocument, GgufLimits, ProfileError, StreamWatermark, TensorDescriptor};
use std::any::Any;
use std::fmt;
use std::fs::File;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

pub struct FrozenDirectoryView<'a> {
    /// **The family the header's `general.architecture` names**, before the payload is read (ADR-0070); `None` where it
    /// names none this engine recognises, which the whole file's recognition then refuses by name.
    pub family: Option<tenta_core_types::ModelFamily>,
    pub file: &'a File,
    pub tensors: &'a [TensorDescriptor],
    pub data_offset: u64,
    pub watermark: &'a StreamWatermark,
}

pub trait FrozenDirectoryReceiver {
    fn receive(&mut self, view: FrozenDirectoryView<'_>) -> Result<(), DirectoryReceiverRefused>;
    fn refusal(&self) -> Option<&(dyn std::error::Error + 'static)>;
}

pub struct OriginalFrozenDirectoryTarget<'a> {
    receiver: &'a mut dyn FrozenDirectoryReceiver,
    body: &'a mut OriginalDirectoryBody,
}

impl<'a> OriginalFrozenDirectoryTarget<'a> {
    pub fn holding(
        receiver: &'a mut dyn FrozenDirectoryReceiver,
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
    pub(crate) fn enter(
        &mut self,
        view: GgufDirectoryView<'_>,
        family: Option<tenta_core_types::ModelFamily>,
    ) -> Result<(), DirectoryInterrupted> {
        if let Some(cause) = self.body.delivered {
            return Err(cause);
        }
        if self.body.entered {
            self.body.delivered = Some(DirectoryInterrupted::Reentry);
            return Err(DirectoryInterrupted::Reentry);
        }
        self.body.entered = true;
        let Some(file) = view.file else {
            self.body.delivered = Some(DirectoryInterrupted::InvalidReply);
            return Err(DirectoryInterrupted::InvalidReply);
        };
        let view = FrozenDirectoryView {
            family,
            file,
            tensors: view.tensors,
            data_offset: view.data_offset,
            watermark: view.watermark,
        };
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
pub enum FrozenInterrupted {
    Read(GgufReadInterrupted),
    /// A release directory the door does not read (`crate::release`).
    Release,
    Profile,
    Panic,
    Reentry,
}

pub enum FrozenRefusalView<'a> {
    Io(&'a io::Error),
    Read(GgufRefusalView<'a>),
    Release(&'a crate::ReleaseError),
    Profile(&'a ProfileError),
    Panic(RetainedPanicView<'a>),
    Reentry,
}

impl<'a> FrozenRefusalView<'a> {
    fn read<R: io::Read>(original: &'a GgufReadConstruction<R>) -> Option<Self> {
        match original.refusal()? {
            GgufRefusalView::Io(cause) if !original.parser_entered() => Some(Self::Io(cause)),
            cause => Some(Self::Read(cause)),
        }
    }
}

impl fmt::Display for FrozenRefusalView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(cause) => write!(f, "Io({cause:?})"),
            Self::Read(
                cause @ (GgufRefusalView::Format(_)
                | GgufRefusalView::Io(_)
                | GgufRefusalView::Utf8(_)),
            ) => write!(f, "Gguf({cause:?})"),
            Self::Read(cause) => fmt::Display::fmt(cause, f),
            Self::Release(cause) => write!(f, "Release({cause})"),
            Self::Profile(cause) => write!(f, "Profile({cause:?})"),
            Self::Panic(_) => f.write_str("frozen GGUF open panic"),
            Self::Reentry => f.write_str("frozen GGUF open reentry"),
        }
    }
}

pub struct FrozenGgufConstruction {
    pub(crate) pair: Option<Box<super::nano_pair::NanoPair>>,
    pub(crate) joined: Option<Box<GgufDocument>>,
    pub(crate) read: Option<GgufReadConstruction<io::Empty>>,
    pub(crate) ready: Option<crate::GgufReadReady<io::Empty>>,
    pub(crate) entered: bool,
    pub(crate) complete: bool,
    pub(crate) rope_frequency_base: Option<f32>,
    pub(crate) rms_norm_epsilon: Option<f32>,
    pub(crate) recognised: Option<crate::RecognisedModel>,
    pub(crate) interruption: Option<FrozenInterrupted>,
    pub(crate) profile_error: Option<ProfileError>,
    pub(crate) panic: Option<Box<dyn Any + Send>>,
    /// A release directory to read in place of a GGUF file (`crate::release`), until it is read.
    pub(crate) release_path: Option<PathBuf>,
    /// The release's document and bytes, once read.
    pub(crate) release: Option<(GgufDocument, crate::ReleaseFiles)>,
    pub(crate) release_error: Option<crate::ReleaseError>,
}

impl FrozenGgufConstruction {
    /// Holds a GGUF file, or a release directory ([`crate::is_release_directory`]) read by its own metadata.
    pub fn holding(path: PathBuf, limits: GgufLimits) -> Self {
        Self {
            pair: None,
            joined: None,
            read: Some(GgufReadConstruction::holding(
                GgufReadInput::Path { path },
                limits,
            )),
            release_path: None,
            release: None,
            release_error: None,
            ready: None,
            entered: false,
            complete: false,
            rope_frequency_base: None,
            rms_norm_epsilon: None,
            recognised: None,
            interruption: None,
            profile_error: None,
            panic: None,
        }
    }
    pub fn document(&self) -> Option<&GgufDocument> {
        if let Some(joined) = self.joined.as_deref() {
            Some(joined)
        } else if let Some((document, _)) = self.release.as_ref() {
            Some(document)
        } else if let Some(ready) = self.ready.as_ref() {
            Some(ready.document())
        } else {
            self.read.as_ref().and_then(GgufReadConstruction::document)
        }
    }
    pub fn refusal(&self) -> Option<FrozenRefusalView<'_>> {
        if let Some(cause) = self.pair.as_ref().and_then(|pair| pair.discovery.as_ref()) {
            return Some(FrozenRefusalView::Io(cause));
        }
        match self.interruption? {
            FrozenInterrupted::Read(_) => self
                .read
                .as_ref()
                .or_else(|| self.pair.as_ref()?.current.as_ref())
                .and_then(FrozenRefusalView::read),
            FrozenInterrupted::Release => {
                self.release_error.as_ref().map(FrozenRefusalView::Release)
            }
            FrozenInterrupted::Profile => {
                self.profile_error.as_ref().map(FrozenRefusalView::Profile)
            }
            FrozenInterrupted::Panic => self
                .panic
                .as_deref()
                .map(|payload| FrozenRefusalView::Panic(RetainedPanicView::new(payload))),
            FrozenInterrupted::Reentry => Some(FrozenRefusalView::Reentry),
        }
    }
    pub fn is_complete(&self) -> bool {
        self.complete && self.interruption.is_none()
    }
}

#[allow(
    clippy::large_enum_variant,
    reason = "Whole original custody stays inline; boxing would add an allocation forbidden by the owning-GGUF contract"
)]
pub enum FrozenOutcome {
    Ready(crate::FrozenGguf),
    Interrupted(FrozenGgufConstruction),
}

impl FrozenOutcome {
    pub fn document(&self) -> Option<&GgufDocument> {
        match self {
            Self::Ready(ready) => Some(ready.document()),
            Self::Interrupted(original) => original.document(),
        }
    }
    pub fn refusal(&self) -> Option<FrozenRefusalView<'_>> {
        match self {
            Self::Ready(_) => None,
            Self::Interrupted(original) => original.refusal(),
        }
    }
}

#[cfg(test)]
mod refusal_tests {
    use super::*;

    #[test]
    fn preflight_io_keeps_original_context_and_raw_object_through_outcome() {
        let path = std::env::temp_dir().join(format!(
            "tentaforge-frozen-missing-{}-{}",
            std::process::id(),
            std::thread::current()
                .name()
                .unwrap_or("test")
                .replace("::", "-")
        ));
        assert!(!path.exists());
        let mut original = FrozenGgufConstruction::holding(path, GgufLimits::default());
        assert!(crate::FrozenGguf::open(&mut original, None).is_err());
        let Some(FrozenRefusalView::Io(cause)) = original.refusal() else {
            panic!("actual File-open IO");
        };
        assert_eq!(cause.kind(), io::ErrorKind::NotFound);
        let pointer = std::ptr::from_ref(cause);
        let raw_os_error = cause.raw_os_error();
        let text = format!("Io({cause:?})");
        assert_eq!(
            original.refusal().expect("borrowed refusal").to_string(),
            text
        );
        assert!(crate::FrozenGguf::open(&mut original, None).is_err());
        let Some(FrozenRefusalView::Io(cause)) = original.refusal() else {
            panic!("same File-open body");
        };
        assert_eq!(std::ptr::from_ref(cause), pointer);
        let outcome = original.into_ready();
        let Some(FrozenRefusalView::Io(cause)) = outcome.refusal() else {
            panic!("same File-open IO");
        };
        assert_eq!(cause.kind(), io::ErrorKind::NotFound);
        assert_eq!(cause.raw_os_error(), raw_os_error);
        let FrozenOutcome::Interrupted(body) = &outcome else {
            panic!("whole interrupted body");
        };
        let Some(GgufRefusalView::Io(raw)) = body.read.as_ref().expect("retained source").refusal()
        else {
            panic!("actual retained raw IO");
        };
        assert!(std::ptr::eq(raw, cause));
        assert_eq!(
            outcome.refusal().expect("retained refusal").to_string(),
            text
        );
    }

    #[test]
    fn parser_format_cause_keeps_original_gguf_context_and_file() {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!(
            "tentaforge-frozen-invalid-magic-{}-{}",
            std::process::id(),
            std::thread::current()
                .name()
                .unwrap_or("test")
                .replace("::", "-")
        ));
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .expect("actual source file");
        file.set_len(4096).expect("length-only sparse source");
        file.write_all(b"NOPE").expect("invalid source magic");
        let mut original = FrozenGgufConstruction::holding(path.clone(), GgufLimits::default());
        assert!(crate::FrozenGguf::open(&mut original, None).is_err());
        let Some(FrozenRefusalView::Read(GgufRefusalView::Format(cause))) = original.refusal()
        else {
            panic!("actual parser format cause");
        };
        assert!(matches!(cause, crate::GgufError::InvalidMagic));
        let pointer = std::ptr::from_ref(cause);
        assert_eq!(
            original
                .refusal()
                .expect("borrowed parser refusal")
                .to_string(),
            "Gguf(InvalidMagic)"
        );
        let source = original.read.as_ref().expect("whole read source");
        assert!(source.parser_entered());
        assert!(crate::FrozenGguf::open(&mut original, None).is_err());
        let Some(FrozenRefusalView::Read(GgufRefusalView::Format(cause))) = original.refusal()
        else {
            panic!("same parser body");
        };
        assert_eq!(std::ptr::from_ref(cause), pointer);
        let outcome = original.into_ready();
        let Some(FrozenRefusalView::Read(GgufRefusalView::Format(cause))) = outcome.refusal()
        else {
            panic!("same parser cause");
        };
        assert!(matches!(cause, crate::GgufError::InvalidMagic));
        let FrozenOutcome::Interrupted(body) = &outcome else {
            panic!("whole interrupted parser body");
        };
        let Some(GgufRefusalView::Format(raw)) = body
            .read
            .as_ref()
            .expect("retained parser source")
            .refusal()
        else {
            panic!("actual retained parser cause");
        };
        assert!(std::ptr::eq(raw, cause));
        assert_eq!(
            outcome
                .refusal()
                .expect("retained parser refusal")
                .to_string(),
            "Gguf(InvalidMagic)"
        );
        drop(outcome);
        drop(file);
        std::fs::remove_file(path).expect("remove invalid source");
    }

    struct ParserIo;
    impl io::Read for ParserIo {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "original parser IO",
            ))
        }
    }

    #[test]
    fn parsed_io_view_keeps_gguf_context_and_borrows_the_actual_error() {
        let mut source = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: ParserIo,
                file_len: 32,
            },
            GgufLimits::default(),
        );
        assert!(GgufDocument::read(&mut source, None).is_err());
        let Some(GgufRefusalView::Io(raw)) = source.refusal() else {
            panic!("actual parsed IO");
        };
        let expected = format!("Gguf(Io({raw:?}))");
        let Some(FrozenRefusalView::Read(GgufRefusalView::Io(cause))) =
            FrozenRefusalView::read(&source)
        else {
            panic!("original parsed IO context");
        };
        assert!(std::ptr::eq(raw, cause));
        assert_eq!(
            FrozenRefusalView::read(&source)
                .expect("actual borrowed source")
                .to_string(),
            expected
        );
        assert!(GgufDocument::read(&mut source, None).is_err());
        assert_eq!(
            FrozenRefusalView::read(&source)
                .expect("sticky actual source")
                .to_string(),
            expected
        );
    }

    #[test]
    fn semantic_utf8_view_keeps_original_invalid_utf8_context_and_bytes() {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!(
            "tentaforge-frozen-invalid-utf8-{}-{}",
            std::process::id(),
            std::thread::current()
                .name()
                .unwrap_or("test")
                .replace("::", "-")
        ));
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        bytes.extend_from_slice(&2_u64.to_le_bytes());
        bytes.extend_from_slice(&[0xff, 0x80]);
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .expect("actual malformed source");
        file.set_len(4096).expect("length-only sparse source");
        file.write_all(&bytes)
            .expect("original malformed UTF8 bytes");
        let mut original = FrozenGgufConstruction::holding(path.clone(), GgufLimits::default());
        assert!(crate::FrozenGguf::open(&mut original, None).is_err());
        let Some(FrozenRefusalView::Read(GgufRefusalView::Utf8(cause))) = original.refusal() else {
            panic!("actual malformed UTF8 cause");
        };
        assert_eq!(cause.as_bytes(), [0xff, 0x80]);
        let pointer = cause.as_bytes().as_ptr();
        assert_eq!(
            original.refusal().expect("source refusal").to_string(),
            "Gguf(InvalidUtf8)"
        );
        let outcome = original.into_ready();
        let Some(FrozenRefusalView::Read(GgufRefusalView::Utf8(cause))) = outcome.refusal() else {
            panic!("same UTF8 cause");
        };
        assert_eq!(pointer, cause.as_bytes().as_ptr());
        assert_eq!(
            outcome
                .refusal()
                .expect("retained source refusal")
                .to_string(),
            "Gguf(InvalidUtf8)"
        );
        drop(outcome);
        drop(file);
        std::fs::remove_file(path).expect("remove malformed source");
    }

    #[test]
    fn profile_view_preserves_the_original_debug_context_of_real_validation() {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.resize(32, 0);
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: io::Cursor::new(bytes),
                file_len: 32,
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut original, None).expect("complete source document");
        let cause = crate::validate_frozen(original.document().expect("retained document"))
            .expect_err("a document of no model is refused by its recognition");
        let view = FrozenRefusalView::Profile(&cause);
        assert_eq!(view.to_string(), format!("Profile({cause:?})"));
        let FrozenRefusalView::Profile(borrowed) = view else {
            panic!("borrowed actual profile cause");
        };
        assert!(std::ptr::eq(&cause, borrowed));
    }
}
