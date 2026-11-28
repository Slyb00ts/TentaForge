// =============================================================================
// File: original_launch_controller.rs
// Description: Owns original installed-manager inputs and retained every-ancestor enforcement observations before interpreting capacity.
// Example: a controller retains original installation, invocation and control inputs, then observes and checks their partition without creating a child.
// =============================================================================

use std::alloc::Layout;
use std::any::Any;
use std::ffi::OsString;
use std::ffi::{CStr, CString};
use std::fs::{File, Metadata};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::panic::{AssertUnwindSafe, catch_unwind};
use tenta_serving::plugin::{
    OriginalDirectoryCensusCause, OriginalDirectoryCensusObservation, OriginalExecutableLoadCause,
    OriginalExecutableLoadObservation, OriginalSourceControlRequestClass,
    OriginalSourceControlRequests, OriginalSourceParentConstruction,
    observe_original_executable_loads, observe_original_launch_directory,
    open_original_launch_child,
};

const CONTROL_INPUT_BYTES: usize = 4096;
const INITIAL_GROUPS: usize = 8;
const DIRECTORY_NAME_OFFSET: usize = 19;
const DIRECTORY_RECORD_ALIGNMENT: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalChildNameCause {
    Empty,
    Slash,
    Dot,
    DotDot,
}

fn validate_child_component(name: &CStr) -> Result<(), OriginalChildNameCause> {
    let bytes = name.to_bytes();
    if bytes.is_empty() {
        return Err(OriginalChildNameCause::Empty);
    }
    if bytes.contains(&b'/') {
        return Err(OriginalChildNameCause::Slash);
    }
    if bytes == b"." {
        return Err(OriginalChildNameCause::Dot);
    }
    if bytes == b".." {
        return Err(OriginalChildNameCause::DotDot);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalDirectoryParseCause {
    UnsupportedPlatform,
    OffsetOutsidePrefix,
    TruncatedHeader,
    RecordExtent,
    RecordAlignment,
    MissingTerminator,
    EmptyName,
    InvalidComponent(OriginalChildNameCause),
    MissingIdentity,
    UnsupportedDotKind,
}

pub struct OriginalDirectoryRecord<'a> {
    original_bytes: &'a [u8],
    name: &'a CStr,
    inode: u64,
    cursor_cookie: i64,
    kind: u8,
    next_offset: usize,
}

impl OriginalDirectoryRecord<'_> {
    pub fn original_bytes(&self) -> &[u8] {
        self.original_bytes
    }
    pub fn name(&self) -> &CStr {
        self.name
    }
    pub fn inode(&self) -> u64 {
        self.inode
    }
    pub fn cursor_cookie(&self) -> i64 {
        self.cursor_cookie
    }
    pub fn kind(&self) -> u8 {
        self.kind
    }
    pub fn next_offset(&self) -> usize {
        self.next_offset
    }
    pub fn is_directory_dot_entry(&self) -> bool {
        self.kind == 4 && matches!(self.name.to_bytes(), b"." | b"..")
    }
}

pub fn interpret_original_directory_record(
    prefix: &[u8],
    offset: usize,
) -> Result<OriginalDirectoryRecord<'_>, OriginalDirectoryParseCause> {
    if !cfg!(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_endian = "little"
    )) {
        return Err(OriginalDirectoryParseCause::UnsupportedPlatform);
    }
    let suffix = prefix
        .get(offset..)
        .ok_or(OriginalDirectoryParseCause::OffsetOutsidePrefix)?;
    if suffix.len() < DIRECTORY_NAME_OFFSET {
        return Err(OriginalDirectoryParseCause::TruncatedHeader);
    }
    let length = usize::from(u16::from_le_bytes([suffix[16], suffix[17]]));
    if length < DIRECTORY_NAME_OFFSET + 2 || length > suffix.len() {
        return Err(OriginalDirectoryParseCause::RecordExtent);
    }
    if !length.is_multiple_of(DIRECTORY_RECORD_ALIGNMENT)
        || !offset.is_multiple_of(DIRECTORY_RECORD_ALIGNMENT)
    {
        return Err(OriginalDirectoryParseCause::RecordAlignment);
    }
    let original_bytes = &suffix[..length];
    let name = CStr::from_bytes_until_nul(&original_bytes[DIRECTORY_NAME_OFFSET..])
        .map_err(|_| OriginalDirectoryParseCause::MissingTerminator)?;
    if name.is_empty() {
        return Err(OriginalDirectoryParseCause::EmptyName);
    }
    if matches!(name.to_bytes(), b"." | b"..") && original_bytes[18] != 4 {
        return Err(OriginalDirectoryParseCause::UnsupportedDotKind);
    }
    if !matches!(name.to_bytes(), b"." | b"..") {
        validate_child_component(name).map_err(OriginalDirectoryParseCause::InvalidComponent)?;
    }
    let mut raw_inode = [0_u8; 8];
    raw_inode.copy_from_slice(&original_bytes[..8]);
    let inode = u64::from_le_bytes(raw_inode);
    if inode == 0 {
        return Err(OriginalDirectoryParseCause::MissingIdentity);
    }
    let mut raw_cookie = [0_u8; 8];
    raw_cookie.copy_from_slice(&original_bytes[8..16]);
    Ok(OriginalDirectoryRecord {
        original_bytes,
        name,
        inode,
        cursor_cookie: i64::from_le_bytes(raw_cookie),
        kind: original_bytes[18],
        next_offset: offset + length,
    })
}

pub struct OriginalDescendantOpenConstruction {
    name: CString,
    directory: Option<File>,
    directory_metadata: Option<Metadata>,
    limit: OriginalControlInput,
    name_checked: bool,
    open_entered: bool,
    first_name_cause: Option<OriginalChildNameCause>,
    first_io: Option<io::Error>,
    panic: Option<Box<dyn Any + Send>>,
    first_cause: Option<OriginalDirectoryCoverageCause>,
}

impl OriginalDescendantOpenConstruction {
    pub const fn holding(name: CString) -> Self {
        Self {
            name,
            directory: None,
            directory_metadata: None,
            limit: OriginalControlInput::pending(),
            name_checked: false,
            open_entered: false,
            first_name_cause: None,
            first_io: None,
            panic: None,
            first_cause: None,
        }
    }

    pub fn validate_before_open(&mut self) -> Result<(), OriginalChildNameCause> {
        if let Some(cause) = self.first_name_cause {
            return Err(cause);
        }
        self.name_checked = true;
        match validate_child_component(&self.name) {
            Ok(()) => Ok(()),
            Err(cause) => {
                self.first_name_cause = Some(cause);
                Err(cause)
            }
        }
    }

    pub fn original_name(&self) -> &CStr {
        &self.name
    }
    pub fn original_directory(&self) -> Option<&File> {
        self.directory.as_ref()
    }
    pub fn original_directory_metadata(&self) -> Option<&Metadata> {
        self.directory_metadata.as_ref()
    }
    pub fn original_limit(&self) -> &OriginalControlInput {
        &self.limit
    }
    pub fn name_checked(&self) -> bool {
        self.name_checked
    }
    pub fn open_entered(&self) -> bool {
        self.open_entered
    }
    pub fn first_name_cause(&self) -> Option<OriginalChildNameCause> {
        self.first_name_cause
    }
    #[expect(
        dead_code,
        reason = "a read-only projection for the manager's command-root consumer (TF-P02-068), which is not built"
    )]
    pub fn first_io(&self) -> Option<&io::Error> {
        self.first_io.as_ref()
    }

    fn open_original(
        &mut self,
        parent: &File,
        expected: Option<&OriginalDirectoryRecord<'_>>,
        read_limit: bool,
    ) -> Result<(), OriginalDirectoryCoverageCause> {
        if let Some(cause) = self.first_cause {
            return Err(cause);
        }
        if self.open_entered {
            return Err(OriginalDirectoryCoverageCause::Reentry);
        }
        self.validate_before_open()
            .map_err(OriginalDirectoryCoverageCause::Name)?;
        if let Some(expected) = expected
            && expected.name() != self.name.as_c_str()
        {
            return Err(OriginalDirectoryCoverageCause::NameMismatch);
        }
        self.open_entered = true;
        let result = catch_unwind(AssertUnwindSafe(|| {
            match open_original_launch_child(parent, &self.name, true) {
                Ok(file) => self.directory = Some(file),
                Err(error) => {
                    self.first_io = Some(error);
                    return Err(OriginalDirectoryCoverageCause::Io);
                }
            }
            let directory = self
                .directory
                .as_ref()
                .ok_or(OriginalDirectoryCoverageCause::Io)?;
            match directory.metadata() {
                Ok(metadata) => self.directory_metadata = Some(metadata),
                Err(error) => {
                    self.first_io = Some(error);
                    return Err(OriginalDirectoryCoverageCause::Io);
                }
            }
            let metadata = self
                .directory_metadata
                .as_ref()
                .ok_or(OriginalDirectoryCoverageCause::Io)?;
            if !metadata.is_dir() {
                return Err(OriginalDirectoryCoverageCause::WrongType);
            }
            if let Some(expected) = expected
                && metadata.ino() != expected.inode()
            {
                return Err(OriginalDirectoryCoverageCause::ChangedIdentity);
            }
            if read_limit {
                match open_original_launch_child(directory, c"memory.max", false) {
                    Ok(file) => self.limit.file = Some(file),
                    Err(error) => {
                        self.first_io = Some(error);
                        return Err(OriginalDirectoryCoverageCause::Io);
                    }
                }
                self.limit.observe();
                self.limit.observe_continuity();
                self.limit
                    .bound()
                    .map_err(OriginalDirectoryCoverageCause::Limit)?;
            }
            Ok(())
        }));
        let result = match result {
            Ok(result) => result,
            Err(payload) => {
                self.panic = Some(payload);
                Err(OriginalDirectoryCoverageCause::Panic)
            }
        };
        if let Err(cause) = result {
            self.first_cause = Some(cause);
        }
        result
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalDirectoryCoverageCause {
    NotObserved,
    Reentry,
    Name(OriginalChildNameCause),
    NameMismatch,
    DuplicateExpectedName,
    DuplicateDirectoryRecord,
    MissingExpectedDirectory,
    UnexpectedDirectory,
    UnsupportedKind,
    WrongType,
    ChangedIdentity,
    Io,
    Panic,
    Census(OriginalDirectoryCensusCause),
    MissingEof,
    Parse(OriginalDirectoryParseCause),
    Limit(PartitionIssue),
    RequestedExtent,
}

pub struct OriginalDirectoryCoverageObservation {
    matched_directories: usize,
    original_child_files: usize,
}

impl OriginalDirectoryCoverageObservation {
    pub fn matched_directories(&self) -> usize {
        self.matched_directories
    }
    pub fn original_child_files(&self) -> usize {
        self.original_child_files
    }
}

pub struct OriginalServiceRequestInventory {
    whole_owner: Layout,
    child_slots: Layout,
    initialized_name_bytes: usize,
}

impl OriginalServiceRequestInventory {
    pub fn whole_owner_layout(&self) -> Layout {
        self.whole_owner
    }
    pub fn child_slots_layout(&self) -> Layout {
        self.child_slots
    }
    pub fn initialized_name_bytes(&self) -> usize {
        self.initialized_name_bytes
    }
    pub fn missing_allocator_and_kernel_backing(&self) -> MissingDeploymentProducer {
        MissingDeploymentProducer::KernelChargeAndAllocatorBacking
    }
}

pub struct OriginalDirectoryCoverageConstruction {
    directory: OriginalDescendantOpenConstruction,
    census: OriginalDirectoryCensusObservation,
    children: Vec<OriginalDescendantOpenConstruction>,
    entered: bool,
    outcome: Result<OriginalDirectoryCoverageObservation, OriginalDirectoryCoverageCause>,
}

impl OriginalDirectoryCoverageConstruction {
    pub const fn holding(name: CString, children: Vec<OriginalDescendantOpenConstruction>) -> Self {
        Self {
            directory: OriginalDescendantOpenConstruction::holding(name),
            census: OriginalDirectoryCensusObservation::holding(),
            children,
            entered: false,
            outcome: Err(OriginalDirectoryCoverageCause::NotObserved),
        }
    }

    pub fn observe_original_children(&mut self, parent: &File) {
        if self.entered {
            return;
        }
        self.entered = true;
        self.outcome = self.observe_from_parent(parent);
    }

    fn observe_from_parent(
        &mut self,
        parent: &File,
    ) -> Result<OriginalDirectoryCoverageObservation, OriginalDirectoryCoverageCause> {
        self.directory
            .validate_before_open()
            .map_err(OriginalDirectoryCoverageCause::Name)?;
        for index in 0..self.children.len() {
            self.children[index]
                .validate_before_open()
                .map_err(OriginalDirectoryCoverageCause::Name)?;
            let name = self.children[index].original_name();
            if self.children[..index]
                .iter()
                .any(|previous| previous.original_name() == name)
            {
                return Err(OriginalDirectoryCoverageCause::DuplicateExpectedName);
            }
        }
        self.directory.open_original(parent, None, false)?;
        let directory = self
            .directory
            .directory
            .as_ref()
            .ok_or(OriginalDirectoryCoverageCause::Io)?;
        observe_original_launch_directory(directory, &mut self.census);
        if let Some(cause) = self.census.cause() {
            return Err(OriginalDirectoryCoverageCause::Census(cause));
        }
        if !self.census.observed_eof() {
            return Err(OriginalDirectoryCoverageCause::MissingEof);
        }
        let prefix = self
            .census
            .initialized_bytes(0)
            .ok_or(OriginalDirectoryCoverageCause::MissingEof)?;
        let mut offset = 0_usize;
        let mut matched = 0_usize;
        while offset < prefix.len() {
            let record = interpret_original_directory_record(prefix, offset)
                .map_err(OriginalDirectoryCoverageCause::Parse)?;
            offset = record.next_offset();
            if record.is_directory_dot_entry() || record.kind() == 8 {
                continue;
            }
            if record.kind() != 4 {
                return Err(OriginalDirectoryCoverageCause::UnsupportedKind);
            }
            let child = self
                .children
                .iter_mut()
                .find(|child| child.original_name() == record.name())
                .ok_or(OriginalDirectoryCoverageCause::UnexpectedDirectory)?;
            if child.open_entered() {
                return Err(OriginalDirectoryCoverageCause::DuplicateDirectoryRecord);
            }
            child.open_original(directory, Some(&record), true)?;
            let actual = child
                .directory_metadata
                .as_ref()
                .ok_or(OriginalDirectoryCoverageCause::Io)?;
            let parent = self
                .directory
                .directory_metadata
                .as_ref()
                .ok_or(OriginalDirectoryCoverageCause::Io)?;
            if actual.dev() != parent.dev() {
                return Err(OriginalDirectoryCoverageCause::ChangedIdentity);
            }
            matched += 1;
        }
        if matched != self.children.len() {
            return Err(OriginalDirectoryCoverageCause::MissingExpectedDirectory);
        }
        Ok(OriginalDirectoryCoverageObservation {
            matched_directories: matched,
            original_child_files: matched
                .checked_mul(2)
                .ok_or(OriginalDirectoryCoverageCause::RequestedExtent)?,
        })
    }

    pub fn outcome(
        &self,
    ) -> Result<&OriginalDirectoryCoverageObservation, OriginalDirectoryCoverageCause> {
        self.outcome.as_ref().map_err(|cause| *cause)
    }

    pub fn original_census(&self) -> &OriginalDirectoryCensusObservation {
        &self.census
    }
    pub fn original_directory_metadata(&self) -> Option<&Metadata> {
        self.directory.directory_metadata.as_ref()
    }
    pub fn original_directory_io(&self) -> Option<&io::Error> {
        self.directory.first_io.as_ref()
    }
    pub fn child_name(&self, index: usize) -> Option<&CStr> {
        self.children
            .get(index)
            .map(OriginalDescendantOpenConstruction::original_name)
    }
    pub fn child_metadata(&self, index: usize) -> Option<&Metadata> {
        self.children
            .get(index)
            .and_then(|child| child.directory_metadata.as_ref())
    }
    pub fn child_io(&self, index: usize) -> Option<&io::Error> {
        self.children
            .get(index)
            .and_then(|child| child.first_io.as_ref())
    }
    pub fn child_limit_prefix(&self, index: usize) -> Option<&[u8]> {
        self.children
            .get(index)
            .map(|child| child.limit.initialized_prefix())
    }
    pub fn child_limit_identity(&self, index: usize) -> Option<&Metadata> {
        self.children
            .get(index)
            .and_then(|child| child.limit.first.before.as_ref())
    }

    pub fn original_service_request_inventory(
        &self,
    ) -> Result<OriginalServiceRequestInventory, OriginalDirectoryCoverageCause> {
        let child_slots =
            Layout::array::<OriginalDescendantOpenConstruction>(self.children.capacity())
                .map_err(|_| OriginalDirectoryCoverageCause::RequestedExtent)?;
        let mut initialized_name_bytes = 0_usize;
        for name in std::iter::once(self.directory.original_name()).chain(
            self.children
                .iter()
                .map(OriginalDescendantOpenConstruction::original_name),
        ) {
            initialized_name_bytes = initialized_name_bytes
                .checked_add(name.to_bytes_with_nul().len())
                .ok_or(OriginalDirectoryCoverageCause::RequestedExtent)?;
        }
        Ok(OriginalServiceRequestInventory {
            whole_owner: Layout::new::<Self>(),
            child_slots,
            initialized_name_bytes,
        })
    }

    pub fn original_census_layout(&self) -> Layout {
        Layout::new::<OriginalDirectoryCensusObservation>()
    }
    pub fn missing_deployment_producers(&self) -> &[MissingDeploymentProducer; 6] {
        &MISSING_DEPLOYMENT
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalReadCause {
    Io,
    Panic,
    InputTooLong,
    ChangedIdentity,
    MissingInput,
    Reentry,
}

struct OriginalReadFrame {
    bytes: [u8; CONTROL_INPUT_BYTES],
    initialized: usize,
    tail: [u8; 1],
    tail_initialized: usize,
    entered: bool,
    returned: bool,
    reached_eof: bool,
    before: Option<Metadata>,
    after: Option<Metadata>,
    first_io: Option<io::Error>,
    panic: Option<Box<dyn Any + Send>>,
    first_cause: Option<OriginalReadCause>,
}

impl OriginalReadFrame {
    const fn holding() -> Self {
        Self {
            bytes: [0; CONTROL_INPUT_BYTES],
            initialized: 0,
            tail: [0],
            tail_initialized: 0,
            entered: false,
            returned: false,
            reached_eof: false,
            before: None,
            after: None,
            first_io: None,
            panic: None,
            first_cause: None,
        }
    }

    fn observe(&mut self, file: &File) {
        if self.entered || self.first_cause.is_some() {
            self.refuse(OriginalReadCause::Reentry);
            return;
        }
        self.entered = true;
        let observed = catch_unwind(AssertUnwindSafe(|| self.read_original(file)));
        if let Err(payload) = observed {
            self.panic = Some(payload);
            self.refuse(OriginalReadCause::Panic);
        }
        self.returned = true;
    }

    fn read_original(&mut self, file: &File) {
        match file.metadata() {
            Ok(metadata) => self.before = Some(metadata),
            Err(error) => {
                self.retain_io(error);
                return;
            }
        }
        while self.initialized < self.bytes.len() {
            match file.read_at(&mut self.bytes[self.initialized..], self.initialized as u64) {
                Ok(0) => {
                    self.reached_eof = true;
                    break;
                }
                Ok(count) => self.initialized += count,
                Err(error) => {
                    self.retain_io(error);
                    return;
                }
            }
        }
        if !self.reached_eof {
            match file.read_at(&mut self.tail, self.initialized as u64) {
                Ok(0) => self.reached_eof = true,
                Ok(count) => {
                    self.tail_initialized = count;
                    self.refuse(OriginalReadCause::InputTooLong);
                }
                Err(error) => {
                    self.retain_io(error);
                    return;
                }
            }
        }
        match file.metadata() {
            Ok(metadata) => self.after = Some(metadata),
            Err(error) => {
                self.retain_io(error);
                return;
            }
        }
        if let (Some(before), Some(after)) = (&self.before, &self.after)
            && !same_identity(before, after)
        {
            self.refuse(OriginalReadCause::ChangedIdentity);
        }
    }

    fn retain_io(&mut self, error: io::Error) {
        if self.first_io.is_none() {
            self.first_io = Some(error);
        }
        self.refuse(OriginalReadCause::Io);
    }

    fn refuse(&mut self, cause: OriginalReadCause) {
        if self.first_cause.is_none() {
            self.first_cause = Some(cause);
        }
    }

    fn bytes(&self) -> Option<&[u8]> {
        (self.returned && self.reached_eof && self.first_cause.is_none())
            .then_some(&self.bytes[..self.initialized])
    }
}

fn same_identity(first: &Metadata, second: &Metadata) -> bool {
    first.dev() == second.dev()
        && first.ino() == second.ino()
        && first.mode() == second.mode()
        && first.uid() == second.uid()
        && first.gid() == second.gid()
}

pub struct OriginalControlInput {
    file: Option<File>,
    first: OriginalReadFrame,
    continuity: OriginalReadFrame,
}

impl OriginalControlInput {
    pub const fn holding(file: File) -> Self {
        Self {
            file: Some(file),
            first: OriginalReadFrame::holding(),
            continuity: OriginalReadFrame::holding(),
        }
    }

    const fn pending() -> Self {
        Self {
            file: None,
            first: OriginalReadFrame::holding(),
            continuity: OriginalReadFrame::holding(),
        }
    }

    fn observe(&mut self) {
        if let Some(file) = self.file.as_ref() {
            self.first.observe(file);
        } else {
            self.first.refuse(OriginalReadCause::MissingInput);
        }
    }

    fn observe_continuity(&mut self) {
        if let Some(file) = self.file.as_ref() {
            self.continuity.observe(file);
        } else {
            self.continuity.refuse(OriginalReadCause::MissingInput);
        }
    }

    pub fn original_file(&self) -> Option<&File> {
        self.file.as_ref()
    }

    pub fn initialized_prefix(&self) -> &[u8] {
        &self.first.bytes[..self.first.initialized]
    }

    pub fn first_io(&self) -> Option<&io::Error> {
        self.first.first_io.as_ref()
    }

    pub fn first_cause(&self) -> Option<OriginalReadCause> {
        self.first.first_cause
    }

    fn unchanged_bytes(&self) -> Result<&[u8], PartitionIssue> {
        let first = self.first.bytes().ok_or(PartitionIssue::InputObservation)?;
        let second = self
            .continuity
            .bytes()
            .ok_or(PartitionIssue::InputObservation)?;
        let first_metadata = self
            .first
            .before
            .as_ref()
            .ok_or(PartitionIssue::InputObservation)?;
        let second_metadata = self
            .continuity
            .before
            .as_ref()
            .ok_or(PartitionIssue::InputObservation)?;
        if !same_identity(first_metadata, second_metadata) || first != second {
            return Err(PartitionIssue::ChangedControl);
        }
        Ok(first)
    }

    fn bound(&self) -> Result<ObservedBound, PartitionIssue> {
        parse_bound(self.unchanged_bytes()?)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservedBound {
    Finite(u64),
    Unlimited,
}

fn parse_bound(input: &[u8]) -> Result<ObservedBound, PartitionIssue> {
    let input = input.strip_suffix(b"\n").unwrap_or(input);
    if input == b"max" {
        return Ok(ObservedBound::Unlimited);
    }
    if input.is_empty() {
        return Err(PartitionIssue::MalformedBound);
    }
    let mut value = 0_u64;
    for &byte in input {
        if !byte.is_ascii_digit() {
            return Err(PartitionIssue::MalformedBound);
        }
        value = value
            .checked_mul(10)
            .and_then(|value| value.checked_add(u64::from(byte - b'0')))
            .ok_or(PartitionIssue::Overflow)?;
    }
    Ok(ObservedBound::Finite(value))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartitionField {
    AncestorLimit,
    ChildLimit,
    Service,
    Sibling(usize),
    DirectCharges,
    OtherPromises,
    ChargeCoverage,
    RootPhysicalCapacity,
    RootOtherDomains,
    RootChargeCoverage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartitionIssue {
    NotObserved,
    InputObservation,
    MalformedBound,
    Overflow,
    Unknown(PartitionField),
    Unlimited(PartitionField),
    ChangedControl,
    ChangedMembership,
    MalformedMembership,
    DuplicateMembership,
    MissingAncestor,
    ChildLimitMismatch,
    InsufficientCapacity,
    Reentry,
}

fn finite(
    input: Option<&OriginalControlInput>,
    field: PartitionField,
) -> Result<u64, PartitionIssue> {
    match input.ok_or(PartitionIssue::Unknown(field))?.bound()? {
        ObservedBound::Finite(value) => Ok(value),
        ObservedBound::Unlimited => Err(PartitionIssue::Unlimited(field)),
    }
}

pub struct OriginalAncestorInputs {
    directory: File,
    directory_before: Option<Metadata>,
    directory_after: Option<Metadata>,
    first_io: Option<io::Error>,
    limit: OriginalControlInput,
    child_limit: OriginalControlInput,
    service_limit: Option<OriginalControlInput>,
    siblings: Vec<OriginalControlInput>,
    direct_charges: Option<OriginalControlInput>,
    other_promises: Option<OriginalControlInput>,
    charge_coverage: Option<OriginalControlInput>,
    membership: OriginalControlInput,
    outcome: Result<AncestorPartitionObservation, PartitionIssue>,
}

pub struct OriginalAncestorSources {
    pub directory: File,
    pub limit: File,
    pub child_limit: File,
    pub service_limit: Option<File>,
    pub siblings: Vec<OriginalControlInput>,
    pub direct_charges: Option<File>,
    pub other_promises: Option<File>,
    pub charge_coverage: Option<File>,
    pub membership: File,
}

impl OriginalAncestorInputs {
    pub fn holding(sources: OriginalAncestorSources) -> Self {
        Self {
            directory: sources.directory,
            directory_before: None,
            directory_after: None,
            first_io: None,
            limit: OriginalControlInput::holding(sources.limit),
            child_limit: OriginalControlInput::holding(sources.child_limit),
            service_limit: sources.service_limit.map(OriginalControlInput::holding),
            siblings: sources.siblings,
            direct_charges: sources.direct_charges.map(OriginalControlInput::holding),
            other_promises: sources.other_promises.map(OriginalControlInput::holding),
            charge_coverage: sources.charge_coverage.map(OriginalControlInput::holding),
            membership: OriginalControlInput::holding(sources.membership),
            outcome: Err(PartitionIssue::NotObserved),
        }
    }

    fn for_each_control(&mut self, mut action: impl FnMut(&mut OriginalControlInput)) {
        action(&mut self.limit);
        action(&mut self.child_limit);
        if let Some(service) = &mut self.service_limit {
            action(service);
        }
        for sibling in &mut self.siblings {
            action(sibling);
        }
        if let Some(direct) = &mut self.direct_charges {
            action(direct);
        }
        if let Some(promises) = &mut self.other_promises {
            action(promises);
        }
        if let Some(coverage) = &mut self.charge_coverage {
            action(coverage);
        }
        action(&mut self.membership);
    }

    fn observe(&mut self) {
        match self.directory.metadata() {
            Ok(metadata) => self.directory_before = Some(metadata),
            Err(error) => self.first_io = Some(error),
        }
        self.for_each_control(OriginalControlInput::observe);
    }

    fn observe_continuity(&mut self) {
        self.for_each_control(OriginalControlInput::observe_continuity);
        match self.directory.metadata() {
            Ok(metadata) => self.directory_after = Some(metadata),
            Err(error) => {
                if self.first_io.is_none() {
                    self.first_io = Some(error);
                }
            }
        }
    }

    fn calculate(&self) -> Result<AncestorPartitionObservation, PartitionIssue> {
        let before = self
            .directory_before
            .as_ref()
            .ok_or(PartitionIssue::InputObservation)?;
        let after = self
            .directory_after
            .as_ref()
            .ok_or(PartitionIssue::InputObservation)?;
        if self.first_io.is_some()
            || !before.is_dir()
            || !after.is_dir()
            || !same_identity(before, after)
        {
            return Err(PartitionIssue::InputObservation);
        }
        check_membership(&self.membership)?;
        let limit = finite(Some(&self.limit), PartitionField::AncestorLimit)?;
        let child_limit = finite(Some(&self.child_limit), PartitionField::ChildLimit)?;
        let mut other = 0_u64;
        for (field, input) in [
            (PartitionField::Service, self.service_limit.as_ref()),
            (PartitionField::DirectCharges, self.direct_charges.as_ref()),
            (PartitionField::OtherPromises, self.other_promises.as_ref()),
            (
                PartitionField::ChargeCoverage,
                self.charge_coverage.as_ref(),
            ),
        ] {
            other = other
                .checked_add(finite(input, field)?)
                .ok_or(PartitionIssue::Overflow)?;
        }
        for (index, sibling) in self.siblings.iter().enumerate() {
            other = other
                .checked_add(finite(Some(sibling), PartitionField::Sibling(index))?)
                .ok_or(PartitionIssue::Overflow)?;
        }
        let available = limit
            .checked_sub(other)
            .ok_or(PartitionIssue::InsufficientCapacity)?;
        if child_limit > available {
            return Err(PartitionIssue::InsufficientCapacity);
        }
        Ok(AncestorPartitionObservation {
            ancestor_limit: limit,
            other_demands: other,
            available,
            child_limit,
        })
    }

    pub fn limit_input(&self) -> &OriginalControlInput {
        &self.limit
    }

    pub fn sibling_inputs(&self) -> &[OriginalControlInput] {
        &self.siblings
    }

    pub fn outcome(&self) -> Result<&AncestorPartitionObservation, PartitionIssue> {
        self.outcome.as_ref().map_err(|cause| *cause)
    }
}

fn check_membership(input: &OriginalControlInput) -> Result<(), PartitionIssue> {
    let first = input
        .first
        .bytes()
        .ok_or(PartitionIssue::InputObservation)?;
    let second = input
        .continuity
        .bytes()
        .ok_or(PartitionIssue::InputObservation)?;
    validate_membership(first)?;
    validate_membership(second)?;
    if first != second {
        return Err(PartitionIssue::ChangedMembership);
    }
    input.unchanged_bytes()?;
    Ok(())
}

fn validate_membership(input: &[u8]) -> Result<(), PartitionIssue> {
    if !input.is_empty() && !input.ends_with(b"\n") {
        return Err(PartitionIssue::MalformedMembership);
    }
    if input.is_empty() {
        return Ok(());
    }
    let records = input
        .strip_suffix(b"\n")
        .ok_or(PartitionIssue::MalformedMembership)?;
    for (index, line) in records.split(|byte| *byte == b'\n').enumerate() {
        let ObservedBound::Finite(pid) =
            parse_bound(line).map_err(|_| PartitionIssue::MalformedMembership)?
        else {
            return Err(PartitionIssue::MalformedMembership);
        };
        if pid == 0 || pid > i32::MAX as u64 {
            return Err(PartitionIssue::MalformedMembership);
        }
        for previous in records.split(|byte| *byte == b'\n').take(index) {
            if parse_bound(previous) == Ok(ObservedBound::Finite(pid)) {
                return Err(PartitionIssue::DuplicateMembership);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AncestorPartitionObservation {
    pub ancestor_limit: u64,
    pub other_demands: u64,
    pub available: u64,
    pub child_limit: u64,
}

pub struct OriginalRootCapacityInputs {
    physical_capacity: Option<OriginalControlInput>,
    other_domains: Option<OriginalControlInput>,
    charge_coverage: Option<OriginalControlInput>,
}

impl OriginalRootCapacityInputs {
    pub fn holding(
        physical_capacity: Option<File>,
        other_domains: Option<File>,
        charge_coverage: Option<File>,
    ) -> Self {
        Self {
            physical_capacity: physical_capacity.map(OriginalControlInput::holding),
            other_domains: other_domains.map(OriginalControlInput::holding),
            charge_coverage: charge_coverage.map(OriginalControlInput::holding),
        }
    }

    fn for_each_control(&mut self, mut action: impl FnMut(&mut OriginalControlInput)) {
        if let Some(capacity) = &mut self.physical_capacity {
            action(capacity);
        }
        if let Some(domains) = &mut self.other_domains {
            action(domains);
        }
        if let Some(coverage) = &mut self.charge_coverage {
            action(coverage);
        }
    }

    fn available(&self) -> Result<u64, PartitionIssue> {
        let capacity = finite(
            self.physical_capacity.as_ref(),
            PartitionField::RootPhysicalCapacity,
        )?;
        let other = finite(
            self.other_domains.as_ref(),
            PartitionField::RootOtherDomains,
        )?;
        let coverage = finite(
            self.charge_coverage.as_ref(),
            PartitionField::RootChargeCoverage,
        )?;
        capacity
            .checked_sub(
                other
                    .checked_add(coverage)
                    .ok_or(PartitionIssue::Overflow)?,
            )
            .ok_or(PartitionIssue::InsufficientCapacity)
    }
}

pub struct OriginalEnforcementConstruction {
    ancestors: Vec<OriginalAncestorInputs>,
    root: OriginalRootCapacityInputs,
    entered: bool,
    continuity_entered: bool,
    calculated: bool,
    first_issue: Option<PartitionIssue>,
    outcome: Result<PartitionArithmeticObservation, PartitionIssue>,
    panic: Option<Box<dyn Any + Send>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartitionArithmeticObservation {
    pub child_limit: u64,
    pub minimum_remaining: u64,
    pub ancestor_count: usize,
}

impl OriginalEnforcementConstruction {
    pub fn holding(
        ancestors: Vec<OriginalAncestorInputs>,
        root: OriginalRootCapacityInputs,
    ) -> Self {
        Self {
            ancestors,
            root,
            entered: false,
            continuity_entered: false,
            calculated: false,
            first_issue: None,
            outcome: Err(PartitionIssue::NotObserved),
            panic: None,
        }
    }

    pub fn observe(&mut self) {
        if self.first_issue.is_some() {
            return;
        }
        if self.entered {
            self.first_issue = Some(PartitionIssue::Reentry);
            self.outcome = Err(PartitionIssue::Reentry);
            return;
        }
        self.entered = true;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            for ancestor in &mut self.ancestors {
                ancestor.observe();
            }
            self.root.for_each_control(OriginalControlInput::observe);
        }));
        if let Err(payload) = outcome {
            self.panic = Some(payload);
            self.first_issue = Some(PartitionIssue::InputObservation);
            self.outcome = Err(PartitionIssue::InputObservation);
        }
    }

    pub fn observe_continuity(&mut self) {
        if self.first_issue.is_some() {
            return;
        }
        if !self.entered || self.continuity_entered {
            self.first_issue = Some(PartitionIssue::Reentry);
            self.outcome = Err(PartitionIssue::Reentry);
            return;
        }
        self.continuity_entered = true;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            for ancestor in &mut self.ancestors {
                ancestor.observe_continuity();
            }
            self.root
                .for_each_control(OriginalControlInput::observe_continuity);
        }));
        if let Err(payload) = outcome {
            self.panic = Some(payload);
            self.first_issue = Some(PartitionIssue::InputObservation);
            self.outcome = Err(PartitionIssue::InputObservation);
        }
    }

    pub fn check_partition(&mut self) {
        if self.first_issue.is_some() {
            return;
        }
        if self.calculated || !self.continuity_entered {
            self.first_issue = Some(PartitionIssue::Reentry);
            self.outcome = Err(PartitionIssue::Reentry);
            return;
        }
        self.calculated = true;
        if self.panic.is_some() {
            return;
        }
        let mut first_issue = None;
        let mut child_limit = None;
        let mut remaining = match self.root.available() {
            Ok(value) => value,
            Err(cause) => {
                first_issue = Some(cause);
                0
            }
        };
        if self.ancestors.is_empty() {
            first_issue.get_or_insert(PartitionIssue::MissingAncestor);
        }
        for (index, ancestor) in self.ancestors.iter_mut().enumerate() {
            ancestor.outcome = ancestor.calculate();
            match ancestor.outcome {
                Ok(observed) => {
                    if index == 0 {
                        match remaining.checked_sub(observed.other_demands) {
                            Some(value) => remaining = value,
                            None => {
                                first_issue.get_or_insert(PartitionIssue::InsufficientCapacity);
                            }
                        }
                    }
                    if let Some(child) = child_limit
                        && child != observed.child_limit
                    {
                        first_issue.get_or_insert(PartitionIssue::ChildLimitMismatch);
                    }
                    child_limit = Some(observed.child_limit);
                    remaining = remaining.min(observed.available);
                }
                Err(cause) => {
                    first_issue.get_or_insert(cause);
                }
            }
        }
        let Some(child_limit) = child_limit else {
            let cause = first_issue.unwrap_or(PartitionIssue::MissingAncestor);
            self.first_issue = Some(cause);
            self.outcome = Err(cause);
            return;
        };
        if child_limit > remaining {
            first_issue.get_or_insert(PartitionIssue::InsufficientCapacity);
        }
        self.first_issue = first_issue;
        self.outcome = match first_issue {
            Some(cause) => Err(cause),
            None => Ok(PartitionArithmeticObservation {
                child_limit,
                minimum_remaining: remaining,
                ancestor_count: self.ancestors.len(),
            }),
        };
    }

    pub fn outcome(&self) -> Result<&PartitionArithmeticObservation, PartitionIssue> {
        self.outcome.as_ref().map_err(|cause| *cause)
    }

    pub fn ancestors(&self) -> &[OriginalAncestorInputs] {
        &self.ancestors
    }
}

pub struct OriginalInstalledDeployment<const PH_CAPACITY: usize> {
    executable: OriginalControlInput,
    policy: OriginalControlInput,
    executable_metadata: Option<Metadata>,
    executable_loads: OriginalExecutableLoadObservation<PH_CAPACITY>,
    installation_directories: Vec<OriginalInstalledDirectoryObservation>,
    first_io: Option<io::Error>,
    panic: Option<Box<dyn Any + Send>>,
    entered: bool,
    outcome: Result<(), OriginalInstallationObservationCause>,
}

impl<const PH_CAPACITY: usize> OriginalInstalledDeployment<PH_CAPACITY> {
    pub fn holding(
        executable: File,
        policy: File,
        installation_directories: Vec<OriginalInstalledDirectoryObservation>,
    ) -> Self {
        Self {
            executable: OriginalControlInput::holding(executable),
            policy: OriginalControlInput::holding(policy),
            executable_metadata: None,
            executable_loads: OriginalExecutableLoadObservation::holding(),
            installation_directories,
            first_io: None,
            panic: None,
            entered: false,
            outcome: Err(OriginalInstallationObservationCause::NotObserved),
        }
    }

    pub fn observe_original_inputs(&mut self) {
        if self.entered {
            return;
        }
        self.entered = true;
        let result = catch_unwind(AssertUnwindSafe(|| {
            let Some(image) = self.executable.original_file() else {
                return;
            };
            match image.metadata() {
                Ok(metadata) => self.executable_metadata = Some(metadata),
                Err(error) => self.first_io = Some(error),
            }
            self.policy.observe();
            for directory in &mut self.installation_directories {
                directory.observe();
            }
            self.policy.observe_continuity();
        }));
        if let Err(payload) = result {
            self.panic = Some(payload);
            self.outcome = Err(OriginalInstallationObservationCause::Panic);
            return;
        }
        self.outcome = self.check_original_inputs();
    }

    pub fn observe_original_executable_loads(&mut self) {
        if !self.entered || self.outcome.is_err() || self.executable_loads.entered() {
            return;
        }
        let Some(image) = self.executable.original_file() else {
            return;
        };
        observe_original_executable_loads(image, &mut self.executable_loads);
        if let Some(cause) = self.executable_loads.cause() {
            self.outcome = Err(OriginalInstallationObservationCause::ExecutableLoads(cause));
        }
    }

    fn check_original_inputs(&self) -> Result<(), OriginalInstallationObservationCause> {
        if self.first_io.is_some() {
            return Err(OriginalInstallationObservationCause::Io);
        }
        let image = self
            .executable_metadata
            .as_ref()
            .ok_or(OriginalInstallationObservationCause::Io)?;
        validate_protected_file(image)?;
        self.policy
            .unchanged_bytes()
            .map_err(|_| OriginalInstallationObservationCause::PolicyObservation)?;
        let policy = self
            .policy
            .first
            .before
            .as_ref()
            .ok_or(OriginalInstallationObservationCause::PolicyObservation)?;
        validate_protected_file(policy)?;
        if self.installation_directories.is_empty() {
            return Err(OriginalInstallationObservationCause::MissingDirectories);
        }
        for directory in &self.installation_directories {
            directory.outcome()?;
        }
        Ok(())
    }

    pub fn observation_outcome(&self) -> Result<(), OriginalInstallationObservationCause> {
        self.outcome
    }
    pub fn original_policy_input(&self) -> &OriginalControlInput {
        &self.policy
    }
    pub fn original_image_metadata(&self) -> Option<&Metadata> {
        self.executable_metadata.as_ref()
    }
    pub fn original_executable_loads(&self) -> &OriginalExecutableLoadObservation<PH_CAPACITY> {
        &self.executable_loads
    }
    #[expect(
        dead_code,
        reason = "a read-only projection for the manager's command-root consumer (TF-P02-068), which is not built"
    )]
    pub fn first_io(&self) -> Option<&io::Error> {
        self.first_io.as_ref()
    }

    pub fn executable(&self) -> Option<&File> {
        self.executable.original_file()
    }
    pub fn policy(&self) -> Option<&File> {
        self.policy.original_file()
    }
    pub fn installation_directories(&self) -> &[OriginalInstalledDirectoryObservation] {
        &self.installation_directories
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalInstallationObservationCause {
    NotObserved,
    Io,
    Panic,
    PolicyObservation,
    WrongFileType,
    WrongOwner,
    WrongMode,
    ChangedIdentity,
    MissingDirectories,
    ExecutableLoads(OriginalExecutableLoadCause),
}

fn validate_protected_file(
    metadata: &Metadata,
) -> Result<(), OriginalInstallationObservationCause> {
    if !metadata.is_file() {
        return Err(OriginalInstallationObservationCause::WrongFileType);
    }
    if metadata.uid() != 0 || metadata.gid() != 0 {
        return Err(OriginalInstallationObservationCause::WrongOwner);
    }
    if metadata.mode() & 0o022 != 0 {
        return Err(OriginalInstallationObservationCause::WrongMode);
    }
    Ok(())
}

pub struct OriginalInstalledDirectoryObservation {
    directory: File,
    before: Option<Metadata>,
    after: Option<Metadata>,
    first_io: Option<io::Error>,
    panic: Option<Box<dyn Any + Send>>,
    entered: bool,
    outcome: Result<(), OriginalInstallationObservationCause>,
}

impl OriginalInstalledDirectoryObservation {
    pub const fn holding(directory: File) -> Self {
        Self {
            directory,
            before: None,
            after: None,
            first_io: None,
            panic: None,
            entered: false,
            outcome: Err(OriginalInstallationObservationCause::NotObserved),
        }
    }

    pub fn observe(&mut self) {
        if self.entered {
            return;
        }
        self.entered = true;
        let result = catch_unwind(AssertUnwindSafe(|| {
            match self.directory.metadata() {
                Ok(metadata) => self.before = Some(metadata),
                Err(error) => {
                    self.first_io = Some(error);
                    return;
                }
            }
            match self.directory.metadata() {
                Ok(metadata) => self.after = Some(metadata),
                Err(error) => self.first_io = Some(error),
            }
        }));
        if let Err(payload) = result {
            self.panic = Some(payload);
            self.outcome = Err(OriginalInstallationObservationCause::Panic);
            return;
        }
        self.outcome = self.check();
    }

    fn check(&self) -> Result<(), OriginalInstallationObservationCause> {
        if self.first_io.is_some() {
            return Err(OriginalInstallationObservationCause::Io);
        }
        let before = self
            .before
            .as_ref()
            .ok_or(OriginalInstallationObservationCause::NotObserved)?;
        let after = self
            .after
            .as_ref()
            .ok_or(OriginalInstallationObservationCause::NotObserved)?;
        if !same_identity(before, after) {
            return Err(OriginalInstallationObservationCause::ChangedIdentity);
        }
        if !before.is_dir() {
            return Err(OriginalInstallationObservationCause::WrongFileType);
        }
        if before.uid() != 0 || before.gid() != 0 {
            return Err(OriginalInstallationObservationCause::WrongOwner);
        }
        if before.mode() & 0o7777 != 0o755 {
            return Err(OriginalInstallationObservationCause::WrongMode);
        }
        Ok(())
    }

    pub fn outcome(&self) -> Result<(), OriginalInstallationObservationCause> {
        self.outcome
    }
    pub fn original_file(&self) -> &File {
        &self.directory
    }
    pub fn original_metadata(&self) -> Option<&Metadata> {
        self.before.as_ref()
    }
    pub fn first_io(&self) -> Option<&io::Error> {
        self.first_io.as_ref()
    }
}

pub struct OriginalInvocation {
    argv: Vec<OsString>,
    environment: Vec<(OsString, OsString)>,
}

impl OriginalInvocation {
    pub fn holding(argv: Vec<OsString>, environment: Vec<(OsString, OsString)>) -> Self {
        Self { argv, environment }
    }
    pub fn argv(&self) -> &[OsString] {
        &self.argv
    }
    pub fn environment(&self) -> &[(OsString, OsString)] {
        &self.environment
    }
}

pub struct OriginalRequestedSite {
    #[expect(
        dead_code,
        reason = "a read-only projection for the manager's command-root consumer (TF-P02-068), which is not built"
    )]
    owner: &'static str,
    layout: Layout,
}

impl OriginalRequestedSite {
    pub const fn holding(owner: &'static str, layout: Layout) -> Self {
        Self { owner, layout }
    }
    #[expect(
        dead_code,
        reason = "a read-only projection for the manager's command-root consumer (TF-P02-068), which is not built"
    )]
    pub fn owner(&self) -> &'static str {
        self.owner
    }
    #[expect(
        dead_code,
        reason = "a read-only projection for the manager's command-root consumer (TF-P02-068), which is not built"
    )]
    pub fn requested_layout(&self) -> Layout {
        self.layout
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissingInitialBasis {
    ExecImageStackTlsLoader,
    AllocatorErrorUnwindRuntime,
    ParserBacking,
    SourceOwnerBacking,
    RowCoreGateBacking,
    SocketSessionInstallationBacking,
    ActorThreadJoinBacking,
    ClosingRetirementBacking,
}

const MISSING_INITIAL_BASIS: [MissingInitialBasis; INITIAL_GROUPS] = [
    MissingInitialBasis::ExecImageStackTlsLoader,
    MissingInitialBasis::AllocatorErrorUnwindRuntime,
    MissingInitialBasis::ParserBacking,
    MissingInitialBasis::SourceOwnerBacking,
    MissingInitialBasis::RowCoreGateBacking,
    MissingInitialBasis::SocketSessionInstallationBacking,
    MissingInitialBasis::ActorThreadJoinBacking,
    MissingInitialBasis::ClosingRetirementBacking,
];

pub struct OriginalInitialControlConstruction {
    enforcement: OriginalEnforcementConstruction,
    requested_sites: [Vec<OriginalRequestedSite>; INITIAL_GROUPS],
    requested_extents: [Result<u64, PartitionIssue>; INITIAL_GROUPS],
    entered: bool,
}

impl OriginalInitialControlConstruction {
    pub fn holding(
        enforcement: OriginalEnforcementConstruction,
        requested_sites: [Vec<OriginalRequestedSite>; INITIAL_GROUPS],
    ) -> Self {
        Self {
            enforcement,
            requested_sites,
            requested_extents: [Err(PartitionIssue::NotObserved); INITIAL_GROUPS],
            entered: false,
        }
    }

    fn plan(&mut self) {
        if self.entered {
            return;
        }
        self.entered = true;
        for (index, sites) in self.requested_sites.iter().enumerate() {
            self.requested_extents[index] = sites.iter().try_fold(0_u64, |total, site| {
                total
                    .checked_add(
                        u64::try_from(site.layout.size()).map_err(|_| PartitionIssue::Overflow)?,
                    )
                    .ok_or(PartitionIssue::Overflow)
            });
        }
    }

    pub fn requested_extents(&self) -> &[Result<u64, PartitionIssue>; INITIAL_GROUPS] {
        &self.requested_extents
    }
    pub fn missing_basis(&self) -> &[MissingInitialBasis; INITIAL_GROUPS] {
        &MISSING_INITIAL_BASIS
    }
    pub fn enforcement(&self) -> &OriginalEnforcementConstruction {
        &self.enforcement
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalControllerCause {
    Reentry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissingDeploymentProducer {
    AuthenticatedInitialNamespaceInstallation,
    OriginalAncestorChainAffiliation,
    OriginalDescendantCensus,
    InstalledExclusiveControlPolicy,
    ExclusiveOriginalDirectoryCursor,
    KernelChargeAndAllocatorBacking,
}

const MISSING_DEPLOYMENT: [MissingDeploymentProducer; 6] = [
    MissingDeploymentProducer::AuthenticatedInitialNamespaceInstallation,
    MissingDeploymentProducer::OriginalAncestorChainAffiliation,
    MissingDeploymentProducer::OriginalDescendantCensus,
    MissingDeploymentProducer::InstalledExclusiveControlPolicy,
    MissingDeploymentProducer::ExclusiveOriginalDirectoryCursor,
    MissingDeploymentProducer::KernelChargeAndAllocatorBacking,
];

pub struct OriginalLaunchControllerConstruction<const PH_CAPACITY: usize> {
    installation: OriginalInstalledDeployment<PH_CAPACITY>,
    invocation: OriginalInvocation,
    initial_controls: OriginalInitialControlConstruction,
    installation_observation_entered: bool,
    executable_observation_entered: bool,
    observation_entered: bool,
    plan_entered: bool,
    first_cause: Option<OriginalControllerCause>,
}

impl<const PH_CAPACITY: usize> OriginalLaunchControllerConstruction<PH_CAPACITY> {
    pub const fn holding(
        installation: OriginalInstalledDeployment<PH_CAPACITY>,
        invocation: OriginalInvocation,
        initial_controls: OriginalInitialControlConstruction,
    ) -> Self {
        Self {
            installation,
            invocation,
            initial_controls,
            installation_observation_entered: false,
            executable_observation_entered: false,
            observation_entered: false,
            plan_entered: false,
            first_cause: None,
        }
    }

    pub fn observe_installation_inputs(&mut self) {
        if self.installation_observation_entered || self.first_cause.is_some() {
            self.refuse(OriginalControllerCause::Reentry);
            return;
        }
        self.installation_observation_entered = true;
        self.installation.observe_original_inputs();
    }

    pub fn observe_original_executable_loads(&mut self) {
        if self.executable_observation_entered || self.first_cause.is_some() {
            self.refuse(OriginalControllerCause::Reentry);
            return;
        }
        if !self.installation_observation_entered
            || self.installation.observation_outcome().is_err()
        {
            return;
        }
        self.executable_observation_entered = true;
        self.installation.observe_original_executable_loads();
    }

    pub fn observe_enforcement(&mut self) {
        if self.observation_entered || self.first_cause.is_some() {
            self.refuse(OriginalControllerCause::Reentry);
            return;
        }
        self.observation_entered = true;
        self.initial_controls.enforcement.observe();
        self.initial_controls.enforcement.observe_continuity();
        self.initial_controls.enforcement.check_partition();
    }

    pub fn plan_initial_controls(&mut self) {
        if self.plan_entered || self.first_cause.is_some() {
            self.refuse(OriginalControllerCause::Reentry);
            return;
        }
        self.plan_entered = true;
        self.initial_controls.plan();
    }

    fn refuse(&mut self, cause: OriginalControllerCause) {
        if self.first_cause.is_none() {
            self.first_cause = Some(cause);
        }
    }
    pub fn installation(&self) -> &OriginalInstalledDeployment<PH_CAPACITY> {
        &self.installation
    }
    pub fn invocation(&self) -> &OriginalInvocation {
        &self.invocation
    }
    pub fn initial_controls(&self) -> &OriginalInitialControlConstruction {
        &self.initial_controls
    }
    pub fn first_cause(&self) -> Option<OriginalControllerCause> {
        self.first_cause
    }
    pub fn missing_deployment_producers(&self) -> &[MissingDeploymentProducer; 6] {
        &MISSING_DEPLOYMENT
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalRowRequestedSiteCause {
    NotObserved,
    OriginalPlanIncomplete,
    WrongRequestClass,
    MissingHeldBodyLayout,
    Overflow,
    ProjectionMismatch,
}

fn original_held_body_request_layout(
    requests: &OriginalSourceControlRequests,
) -> Result<Layout, OriginalRowRequestedSiteCause> {
    if requests.classification() != OriginalSourceControlRequestClass::AlreadyHeldBodies {
        return Err(OriginalRowRequestedSiteCause::WrongRequestClass);
    }
    requests
        .held_body_backing()
        .ok_or(OriginalRowRequestedSiteCause::MissingHeldBodyLayout)
}

pub struct OriginalRowRequestedSiteObservation {
    row_count: usize,
    held_body_requested_extent: u64,
    planned_requested_extent: u64,
}

impl OriginalRowRequestedSiteObservation {
    pub fn row_count(&self) -> usize {
        self.row_count
    }
    pub fn held_body_requested_extent(&self) -> u64 {
        self.held_body_requested_extent
    }
    pub fn planned_requested_extent(&self) -> u64 {
        self.planned_requested_extent
    }
}

pub struct OriginalFiniteRowControlConstruction<B> {
    original: OriginalSourceParentConstruction<B>,
    layouts: [Option<Layout>; 6],
    entered: bool,
    outcome: Result<OriginalRowRequestedSiteObservation, OriginalRowRequestedSiteCause>,
}

impl<B> OriginalFiniteRowControlConstruction<B> {
    pub const fn holding(original: OriginalSourceParentConstruction<B>) -> Self {
        Self {
            original,
            layouts: [None; 6],
            entered: false,
            outcome: Err(OriginalRowRequestedSiteCause::NotObserved),
        }
    }

    pub fn observe_original_sites(&mut self) {
        if self.entered {
            return;
        }
        self.entered = true;
        self.original.plan_original_controls();
        let Some(requests) = self.original.original_control_requests() else {
            self.outcome = Err(OriginalRowRequestedSiteCause::OriginalPlanIncomplete);
            return;
        };
        let held_body_layout = match original_held_body_request_layout(&requests) {
            Ok(layout) => layout,
            Err(cause) => {
                self.outcome = Err(cause);
                return;
            }
        };
        self.layouts = [
            Some(held_body_layout),
            Some(requests.rows_layout()),
            Some(requests.core_layout()),
            Some(requests.endpoint_cause_layout()),
            Some(requests.registration_layout()),
            Some(requests.model_begin_reply_layout()),
        ];
        self.outcome = (|| {
            let mut total = 0_u64;
            for layout in [
                requests.rows_layout(),
                requests.core_layout(),
                requests.endpoint_cause_layout(),
                requests.registration_layout(),
            ] {
                total = total
                    .checked_add(
                        u64::try_from(layout.size())
                            .map_err(|_| OriginalRowRequestedSiteCause::Overflow)?,
                    )
                    .ok_or(OriginalRowRequestedSiteCause::Overflow)?;
            }
            total = total
                .checked_add(
                    u64::try_from(requests.model_begin_reply_layout().size())
                        .map_err(|_| OriginalRowRequestedSiteCause::Overflow)?
                        .checked_mul(
                            u64::try_from(requests.row_count())
                                .map_err(|_| OriginalRowRequestedSiteCause::Overflow)?,
                        )
                        .ok_or(OriginalRowRequestedSiteCause::Overflow)?,
                )
                .ok_or(OriginalRowRequestedSiteCause::Overflow)?;
            if total != requests.requested_bytes() {
                return Err(OriginalRowRequestedSiteCause::ProjectionMismatch);
            }
            Ok(OriginalRowRequestedSiteObservation {
                row_count: requests.row_count(),
                held_body_requested_extent: u64::try_from(held_body_layout.size())
                    .map_err(|_| OriginalRowRequestedSiteCause::Overflow)?,
                planned_requested_extent: requests.requested_bytes(),
            })
        })();
    }

    pub fn original(&self) -> &OriginalSourceParentConstruction<B> {
        &self.original
    }
    pub fn original_layouts(&self) -> &[Option<Layout>; 6] {
        &self.layouts
    }
    pub fn outcome(
        &self,
    ) -> Result<&OriginalRowRequestedSiteObservation, OriginalRowRequestedSiteCause> {
        self.outcome.as_ref().map_err(|cause| *cause)
    }
    pub fn missing_basis(&self) -> MissingInitialBasis {
        MissingInitialBasis::RowCoreGateBacking
    }
}

#[cfg(test)]
mod original_held_request_controls {
    use super::*;

    #[test]
    fn genuine_planned_request_cannot_supply_the_actual_held_body_projection() {
        let invocation = OriginalInvocation::holding(
            vec![
                OsString::from("tenta"),
                OsString::from("--model"),
                OsString::from("original.gguf"),
            ],
            Vec::new(),
        );
        let original_arguments = invocation.argv().as_ptr();
        let requests =
            OriginalSourceControlRequests::for_original_invocation::<[u8; 32]>(invocation.argv())
                .expect("genuine public requested geometry");
        assert_eq!(
            requests.classification(),
            OriginalSourceControlRequestClass::PlannedCapacity
        );
        assert_eq!(requests.held_body_backing(), None);
        assert_eq!(requests.row_count(), 3);
        assert_eq!(
            original_held_body_request_layout(&requests),
            Err(OriginalRowRequestedSiteCause::WrongRequestClass)
        );
        assert_eq!(invocation.argv().as_ptr(), original_arguments);
        assert_eq!(invocation.argv()[0], OsString::from("tenta"));
    }
}
