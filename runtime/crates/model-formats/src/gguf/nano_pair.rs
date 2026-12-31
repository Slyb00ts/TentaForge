// =============================================================================
// File: nano_pair.rs
// Description: Keep two ordered Nano GGUF originals behind a checked address space.
// Example: GgufHeader::nano_pair(directory, GgufLimits::default())
// =============================================================================

use super::{
    GgufDocument, GgufHeader, GgufLimits, GgufMetadata, GgufReadConstruction, GgufReadInput,
    GgufReadOutcome, GgufReadReady, MetadataEntry, TensorDescriptor,
};
use crate::{NanoTargetSource, PayloadError, validate_nemochonk_directory};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use tenta_ngram::PositionalRead;

type Read = GgufReadConstruction<io::Empty>;
type Ready = GgufReadReady<io::Empty>;

const FIRST_MEMBER: &str = "-00001-of-00002.gguf";
const SECOND_MEMBER: &str = "-00002-of-00002.gguf";

/// The name that the two members share, where `path` ends as a first member's name does.
fn shared_name(path: &Path) -> Option<&str> {
    path.file_name()?
        .to_str()?
        .strip_suffix(FIRST_MEMBER)
        .filter(|name| !name.is_empty())
}

/// Whether a path names a file kept in two members: the directory that holds them and nothing else, or the first member,
/// which has the second beside it.
#[must_use]
pub fn names_two_members(path: &Path) -> bool {
    path.is_dir() || shared_name(path).is_some()
}

fn members(directory: &Path) -> io::Result<[(PathBuf, std::fs::Metadata); 2]> {
    if let Some(name) = shared_name(directory).filter(|_| !directory.is_dir()) {
        let found = |path: PathBuf| {
            let metadata = path.metadata().map_err(|cause| {
                io::Error::new(cause.kind(), format!("{}: {cause}", path.display()))
            })?;
            if !metadata.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "expected two regular Nano GGUF members",
                ));
            }
            Ok((path, metadata))
        };
        return Ok([
            found(directory.to_owned())?,
            found(directory.with_file_name(format!("{name}{SECOND_MEMBER}")))?,
        ]);
    }
    let mut paths = Vec::with_capacity(2);
    for result in directory.read_dir()?.take(3) {
        let entry = result?;
        if !entry.file_type()?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected two regular Nano GGUF members",
            ));
        }
        let metadata = entry.metadata()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::{DirEntryExt, MetadataExt};
            if metadata.ino() != entry.ino() {
                return Err(io::Error::other("Nano directory entry changed"));
            }
        }
        paths.push((entry.path(), metadata));
    }
    let mut paths: [(PathBuf, std::fs::Metadata); 2] = paths.try_into().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "expected exactly two Nano GGUF members",
        )
    })?;
    paths.sort_by(|a, b| a.0.cmp(&b.0));
    let [(first, _), (second, _)] = &paths;
    let name = shared_name(first)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing first Nano member"))?;
    if *second != directory.join(format!("{name}{SECOND_MEMBER}")) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "mismatched second Nano member",
        ));
    }
    Ok(paths)
}

fn joined_directory(
    first: &dyn GgufMetadata,
    second: &dyn GgufMetadata,
    first_len: u64,
    first_data: u64,
    second_data: u64,
    limits: GgufLimits,
) -> Result<Vec<TensorDescriptor>, String> {
    validate_nemochonk_directory("target", &[first, second])?;
    if (first.tensors().len() + second.tensors().len()) as u64 > limits.tensors {
        return Err("Nano set exceeds tensor limit".into());
    }
    let base = first_len
        .checked_sub(first_data)
        .and_then(|n| n.checked_add(second_data))
        .ok_or("Nano set address overflow")?;
    let mut tensors = first.tensors().to_vec();
    for tensor in second.tensors() {
        let mut item = tensor.clone();
        item.relative_offset = item
            .relative_offset
            .checked_add(base)
            .ok_or("Nano tensor address overflow")?;
        tensors.push(item);
    }
    Ok(tensors)
}

fn member_declaration(entry: &MetadataEntry) -> bool {
    matches!(
        entry.key.as_str(),
        "split.no" | "split.count" | "split.tensors.count"
    )
}

impl GgufHeader {
    /// Read both physical directories for preflight only. No digest is issued here.
    pub fn nano_pair(directory: &Path, limits: GgufLimits) -> Result<Self, String> {
        let mut pair = NanoPair::new(directory.to_owned(), limits);
        pair.acquire().map_err(|e| e.to_string())?;
        let read = |mut original: Read| {
            let header = Self::read(&mut original)
                .map_err(|cause| format!("Nano header failed: {cause:?}"))?;
            if original.parsed_order() != super::GgufByteOrder::Little {
                return Err("expected little-endian Nano member".to_string());
            }
            Ok::<_, String>(header)
        };
        let mut inputs = pair.pending.into_iter();
        let mut first = read(inputs.next().ok_or("missing first Nano member")?)?;
        let second = read(inputs.next().ok_or("missing second Nano member")?)?;
        if first.version != 3 || second.version != 3 {
            return Err("expected two GGUF v3 members".into());
        }
        first.tensors = joined_directory(
            &first,
            &second,
            first.file_len,
            first.data_offset,
            second.data_offset,
            limits,
        )?;
        first.file_len = first
            .file_len
            .checked_add(second.file_len)
            .ok_or("Nano length overflow")?;
        first.metadata.retain(|entry| !member_declaration(entry));
        Ok(first)
    }
}

pub(crate) struct NanoPair {
    directory: PathBuf,
    limits: GgufLimits,
    pub(crate) current: Option<Read>,
    pub(crate) failed: Option<super::GgufReadInterrupted>,
    pub(super) discovery: Option<io::Error>,
    pending: std::collections::VecDeque<Read>,
    completed: Vec<Ready>,
    ranges: Vec<(u64, u64, usize, u64)>,
}

impl NanoPair {
    pub(crate) fn new(directory: PathBuf, limits: GgufLimits) -> Self {
        Self {
            directory,
            limits,
            failed: None,
            current: None,
            discovery: None,
            pending: std::collections::VecDeque::with_capacity(2),
            completed: Vec::with_capacity(2),
            ranges: Vec::new(),
        }
    }

    fn acquire(&mut self) -> io::Result<()> {
        // NanoPair admission needs both directory-entry and open-handle identities.
        if !cfg!(unix) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Nano split admission needs Unix file identities",
            ));
        }
        #[cfg(unix)]
        let before = self.directory.metadata()?;
        for (path, discovered) in members(&self.directory)? {
            self.pending
                .push_back(Read::holding(GgufReadInput::Path { path }, self.limits));
            self.pending
                .back_mut()
                .ok_or_else(|| io::Error::other("missing Nano reader"))?
                .acquire_regular(&discovered)?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let after = self.directory.metadata()?;
            if (before.dev(), before.ino()) != (after.dev(), after.ino()) {
                return Err(io::Error::other("Nano directory replaced"));
            }
        }
        Ok(())
    }

    pub(crate) fn open(
        &mut self,
        directory: Option<&mut super::frozen::OriginalFrozenDirectoryTarget<'_>>,
    ) -> Result<GgufDocument, String> {
        if let Err(cause) = self.acquire() {
            self.discovery = Some(cause);
            self.failed = Some(super::GgufReadInterrupted::Source);
            return Err("could not acquire Nano pair".into());
        }
        self.read_members(directory)
    }

    fn read_members(
        &mut self,
        mut directory: Option<&mut super::frozen::OriginalFrozenDirectoryTarget<'_>>,
    ) -> Result<GgufDocument, String> {
        while let Some(input) = self.pending.pop_front() {
            let read = self.current.insert(input);
            if let Err(super::owning::FrozenInputFailure::Read(cause)) =
                super::owning::read_frozen(read, directory.take())
            {
                self.failed = Some(cause);
                return Err("interrupted Nano GGUF member".into());
            }
            match self
                .current
                .take()
                .ok_or("missing Nano reader")?
                .into_ready()
            {
                GgufReadOutcome::Ready(ready) => self.completed.push(ready),
                GgufReadOutcome::Interrupted(original) => {
                    self.current = Some(original);
                    return Err("incomplete Nano member".into());
                }
            }
        }
        let [one, two] = self.completed.as_slice() else {
            return Err("incomplete Nano set".into());
        };
        let first = one.document();
        let second = two.document();
        if first.version != 3 || second.version != 3 {
            return Err("expected GGUF v3".into());
        }
        let tensors = joined_directory(
            first,
            second,
            first.file_len,
            first.data_offset,
            second.data_offset,
            self.limits,
        )?;
        let set = self.target()?;
        let (file_len, identity) = set.identity();
        let digest = *identity.digest();
        let mut ranges = Vec::with_capacity(tensors.len());
        for entry in set.tensors() {
            let begin = entry.aggregate_offset();
            let end = begin
                .checked_add(entry.tensor().byte_len)
                .ok_or("Nano range overflow")?;
            ranges.push((begin, end, entry.member(), entry.local_offset()));
        }
        ranges.sort_unstable();
        let mut metadata = first.metadata.clone();
        metadata.retain(|entry| !member_declaration(entry));
        let result = GgufDocument {
            version: first.version,
            byte_order: first.byte_order,
            file_len,
            data_offset: first.data_offset,
            digest,
            tensor_digests: [&first.tensor_digests[..], &second.tensor_digests].concat(),
            tensor_leaves: [&first.tensor_leaves[..], &second.tensor_leaves].concat(),
            metadata,
            arrays: first.arrays.clone(),
            tensors,
        };
        self.ranges = ranges;
        Ok(result)
    }

    pub(crate) fn target(&self) -> Result<NanoTargetSource<'_>, String> {
        let mut retained = Vec::with_capacity(2);
        for member in &self.completed {
            retained.push((
                member.document(),
                member.path_file().ok_or("missing Nano file")?,
            ));
        }
        NanoTargetSource::from_retained("target", retained)
    }

    pub(crate) const fn view(&self) -> View<'_> {
        let inputs = match self.completed.as_slice() {
            [one, two] => [
                (one.path_file(), one.document().file_len()),
                (two.path_file(), two.document().file_len()),
            ],
            _ => [(None, 0); 2],
        };
        View {
            inputs,
            ranges: self.ranges.as_slice(),
        }
    }
}

// Reader state and callback custody stay with admission. Workers only borrow
// these two original handles and the verified disjoint interval table.
#[derive(Clone, Copy, Debug)]
pub(crate) struct View<'a> {
    inputs: [(Option<&'a File>, u64); 2],
    ranges: &'a [(u64, u64, usize, u64)],
}

impl View<'_> {
    fn resolve(&self, offset: u64, len: u64) -> Result<(&File, u64), PayloadError> {
        let end = offset
            .checked_add(len)
            .ok_or(PayloadError::ArithmeticOverflow)?;
        let index = self.ranges.partition_point(|r| r.1 <= offset);
        let &(begin, _, member, local) = self
            .ranges
            .get(index)
            .filter(|r| len > 0 && offset >= r.0 && end <= r.1)
            .ok_or(PayloadError::SourceRangeOutOfBounds)?;
        let &(Some(file), expected) = self
            .inputs
            .get(member)
            .ok_or(PayloadError::SourceRangeOutOfBounds)?
        else {
            return Err(PayloadError::SourceRangeOutOfBounds);
        };
        let actual = file.metadata().map_err(PayloadError::Io)?.len();
        if actual != expected {
            return Err(PayloadError::FileLengthMismatch { expected, actual });
        }
        let start = local
            .checked_add(offset - begin)
            .ok_or(PayloadError::ArithmeticOverflow)?;
        Ok((file, start))
    }

    pub(crate) fn read(&self, offset: u64, data: &mut [u8]) -> Result<(), PayloadError> {
        let (file, start) = self.resolve(offset, data.len() as u64)?;
        file.read_exact_at(data, start).map_err(PayloadError::Io)
    }
}

impl std::fmt::Debug for NanoPair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NanoPair")
            .field("members", &self.completed.len())
            .field("ranges", &self.ranges.len())
            .finish()
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::fs;

    struct Reject {
        panic_on_entry: bool,
        calls: usize,
        cause: io::Error,
    }
    impl crate::FrozenDirectoryReceiver for Reject {
        fn receive(
            &mut self,
            view: crate::FrozenDirectoryView<'_>,
        ) -> Result<(), crate::DirectoryReceiverRefused> {
            self.calls += 1;
            assert_eq!(view.file.metadata().unwrap().len(), 32);
            assert!(view.tensors.is_empty());
            assert!(!self.panic_on_entry, "injected receiver panic");
            Err(crate::DirectoryReceiverRefused)
        }
        fn refusal(&self) -> Option<&(dyn std::error::Error + 'static)> {
            Some(&self.cause)
        }
    }
    #[test]
    fn nano_pair_keeps_first_and_failed_second_separate() {
        let directory =
            std::env::temp_dir().join(format!("tenta-nano-pair-{}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        let first = directory.join("test-00001-of-00002.gguf");
        let second = directory.join("test-00002-of-00002.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.resize(32, 0);
        fs::write(&first, &bytes).unwrap();
        let mut incomplete =
            crate::FrozenGgufConstruction::holding(directory.clone(), GgufLimits::default());
        let discovery = |source: &crate::FrozenGgufConstruction| match source.refusal() {
            Some(crate::FrozenRefusalView::Io(e)) => std::ptr::from_ref(e),
            _ => panic!("expected retained discovery error"),
        };
        assert!(crate::FrozenGguf::open(&mut incomplete, None).is_err());
        let raw = discovery(&incomplete);
        assert!(crate::FrozenGguf::open(&mut incomplete, None).is_err());
        assert_eq!(discovery(&incomplete), raw);
        let crate::FrozenOutcome::Interrupted(moved) = incomplete.into_ready() else {
            panic!("unexpected ready")
        };
        assert_eq!(discovery(&moved), raw);
        assert!(members(&directory).is_err());
        assert!(members(&first).is_err());
        fs::write(&second, b"invalid").unwrap();
        let extra = directory.join("extra");
        fs::write(&extra, []).unwrap();
        assert!(members(&directory).is_err());
        // The first member names the two whatever else lies beside them, and the second names nothing.
        let named = members(&first).unwrap().map(|(path, _)| path);
        assert_eq!(named, [first.clone(), second.clone()]);
        assert!(names_two_members(&first) && !names_two_members(&second));
        assert!(crate::GgufHeader::nano_pair(&first, GgufLimits::default()).is_err());
        fs::remove_file(extra).unwrap();
        for panic_on_entry in [false, true] {
            let mut receiver = Reject {
                panic_on_entry,
                calls: 0,
                cause: io::Error::other("reject first"),
            };
            let mut delivery = crate::OriginalDirectoryBody::holding();
            let mut source =
                crate::FrozenGgufConstruction::holding(directory.clone(), GgufLimits::default());
            let mut target =
                crate::OriginalFrozenDirectoryTarget::holding(&mut receiver, &mut delivery);
            let failure = if panic_on_entry {
                crate::DirectoryInterrupted::Panic
            } else {
                crate::DirectoryInterrupted::Receiver
            };
            for _ in 0..2 {
                assert_eq!(
                    crate::FrozenGguf::open(&mut source, Some(&mut target)),
                    Err(crate::FrozenInterrupted::Read(
                        crate::GgufReadInterrupted::Directory(failure)
                    ))
                );
                assert!(target.refusal().is_some());
            }
            assert_eq!(receiver.calls, 1);
            assert_eq!(delivery.interruption(), Some(failure));
            assert_eq!(source.pair.as_ref().unwrap().pending.len(), 1);
        }

        {
            let mut pair = NanoPair::new(directory.clone(), GgufLimits::default());
            assert!(pair.open(None).is_err());
            assert_eq!(pair.completed.len(), 1);
            assert!(pair.current.is_some() && pair.failed.is_some());
            assert!(pair.view().read(0, &mut [0]).is_err());
        }
        let mut opened =
            crate::FrozenGgufConstruction::holding(directory.clone(), GgufLimits::default());
        assert!(crate::FrozenGguf::open(&mut opened, None).is_err());
        let refusal = opened.refusal().unwrap().to_string();
        assert!(crate::FrozenGguf::open(&mut opened, None).is_err());
        assert_eq!(opened.refusal().unwrap().to_string(), refusal);
        assert!(opened.document().is_none());
        drop(opened);
        {
            let file = File::open(&first).unwrap();
            let other = File::open(&second).unwrap();
            let view = View {
                inputs: [(Some(&file), 32), (Some(&other), 7)],
                ranges: &[(0, 4, 0, 0), (32, 39, 1, 0)],
            };
            let mut data = [0; 4];
            view.read(32, &mut data).unwrap();
            assert_eq!(&data, b"inva");
            assert!(view.read(3, &mut data).is_err());
            assert!(view.read(u64::MAX, &mut data).is_err());
            fs::write(&second, b"short").unwrap();
            assert!(matches!(
                view.read(32, &mut data),
                Err(PayloadError::FileLengthMismatch { .. })
            ));
        }
        // Change the second name after acquisition. Both original files are empty valid
        // GGUF documents, so only the later joint model validation should fail.
        fs::write(&second, &bytes).unwrap();
        let mut retained = NanoPair::new(directory.clone(), GgufLimits::default());
        retained.acquire().unwrap();
        fs::rename(&second, directory.join("moved")).unwrap();
        fs::write(&second, b"invalid").unwrap();
        assert!(retained.read_members(None).is_err());
        assert_eq!(retained.completed.len(), 2);
        assert!(retained.failed.is_none());
        drop(retained);
        fs::remove_file(directory.join("moved")).unwrap();
        let mut missing =
            crate::FrozenGgufConstruction::holding(directory.clone(), GgufLimits::default());
        fs::remove_file(first).unwrap();
        fs::remove_file(second).unwrap();
        fs::remove_dir(directory).unwrap();
        fn inspect(view: Option<crate::FrozenRefusalView<'_>>) -> *const io::Error {
            match view {
                Some(crate::FrozenRefusalView::Io(e)) => {
                    assert_eq!(e.kind(), io::ErrorKind::NotFound);
                    std::ptr::from_ref(e)
                }
                _ => panic!("missing original directory IO"),
            }
        }
        assert!(crate::FrozenGguf::open(&mut missing, None).is_err());
        let original = inspect(missing.refusal());
        assert!(crate::FrozenGguf::open(&mut missing, None).is_err());
        assert_eq!(inspect(missing.refusal()), original);
        // The single path reader moves inline into the interrupted outcome.
        let outcome = missing.into_ready();
        let crate::FrozenOutcome::Interrupted(body) = &outcome else {
            panic!("unexpected ready")
        };
        let Some(crate::GgufRefusalView::Io(raw)) = body.read.as_ref().unwrap().refusal() else {
            panic!("lost original cause")
        };
        assert_eq!(inspect(outcome.refusal()), std::ptr::from_ref(raw));
    }
}
