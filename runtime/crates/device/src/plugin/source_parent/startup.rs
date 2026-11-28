// =============================================================================
// File: startup.rs
// Description: Retains protected launch acquisition inputs and the original ticket read before source-parent publication.
// Example: a command keeps StartupConstruction while acquiring its protected installation ticket.
// =============================================================================

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use sha2::Digest;
use sha2::Sha256;
use std::any::Any;
use std::fs::{File, Metadata};
use std::io;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::io::Read;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessEntryChannelCause {
    Unsupported,
    /// The image carries the static entry profile, but its entry never ran or never finished
    /// (for example an image linked without the selected entry symbol). Never a launch-profile
    /// absence: such an image refuses rather than starting unenforced.
    EntryNotRun,
    MissingDescriptor,
    Syscall,
    Reentry,
}

pub struct ProcessEntryChannelOutcome {
    pub(crate) channel: Option<File>,
    pub(crate) entered: bool,
    pub(crate) returned: bool,
    pub(crate) raw_result: Option<i64>,
    pub(crate) first_cause: Option<ProcessEntryChannelCause>,
}

impl ProcessEntryChannelOutcome {
    pub(crate) const fn holding() -> Self {
        Self {
            channel: None,
            entered: false,
            returned: false,
            raw_result: None,
            first_cause: None,
        }
    }

    pub fn entered(&self) -> bool {
        self.entered
    }

    pub fn returned(&self) -> bool {
        self.returned
    }

    pub fn raw_result(&self) -> Option<i64> {
        self.raw_result
    }

    pub fn cause(&self) -> Option<ProcessEntryChannelCause> {
        self.first_cause
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartupAcquisitionCause {
    Unsupported,
    Entry,
    Reentry,
    Io,
    Panic,
    InstallationPolicy,
    TicketGrammar,
    ChildIdentity,
    InternalGeometry,
    MissingChannel,
    SocketAssociation,
    BootstrapFraming,
    ImageIdentity,
    BootstrapRequest,
    NamespaceAssociation,
}

#[cfg_attr(
    not(all(target_os = "linux", target_arch = "x86_64")),
    allow(dead_code)
)]
pub struct StartupConstruction {
    hello_request: [u8; 128],
    hello_prepared: bool,
    process_entry: Option<ProcessEntryChannelOutcome>,
    original_channel: Option<File>,
    original_image: Option<File>,
    image_metadata: Option<Metadata>,
    image_hash: Option<Sha256>,
    image_buffer: [u8; 8192],
    image_initialized: usize,
    image_read_bytes: u64,
    image_digest: Option<[u8; 32]>,
    image_entered: bool,
    image_returned: bool,
    channel_metadata: Option<Metadata>,
    origin_namespace_metadata: [Option<Metadata>; 3],
    origin_namespace_kinds: [Option<i32>; 3],
    origin_namespaces_entered: bool,
    origin_namespaces_returned: bool,
    child_cgroup_namespace: Option<File>,
    child_cgroup_namespace_metadata: Option<Metadata>,
    child_namespaces: [Option<File>; 3],
    child_namespace_metadata: [Option<Metadata>; 3],
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    socket_observation: OriginalLaunchSocketObservation,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    bootstrap_reply: OriginalLaunchBootstrapReply,
    directories: [Option<File>; 4],
    directory_metadata: [Option<Metadata>; 4],
    ticket: Option<File>,
    ticket_metadata: Option<Metadata>,
    ticket_bytes: [u8; 256],
    ticket_initialized: usize,
    child_pid: u32,
    acquisition_entered: bool,
    acquisition_returned: bool,
    ticket_grammar_validated: bool,
    interrupted_io: Option<io::Error>,
    first_io: Option<io::Error>,
    panic: Option<Box<dyn Any + Send>>,
    first_cause: Option<StartupAcquisitionCause>,
}

impl StartupConstruction {
    pub const fn holding() -> Self {
        Self {
            hello_request: [0; 128],
            hello_prepared: false,
            process_entry: None,
            original_channel: None,
            original_image: None,
            image_metadata: None,
            image_hash: None,
            image_buffer: [0; 8192],
            image_initialized: 0,
            image_read_bytes: 0,
            image_digest: None,
            image_entered: false,
            image_returned: false,
            channel_metadata: None,
            origin_namespace_metadata: [None, None, None],
            origin_namespace_kinds: [None, None, None],
            origin_namespaces_entered: false,
            origin_namespaces_returned: false,
            child_cgroup_namespace: None,
            child_cgroup_namespace_metadata: None,
            child_namespaces: [None, None, None],
            child_namespace_metadata: [None, None, None],
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            socket_observation: OriginalLaunchSocketObservation::holding(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            bootstrap_reply: OriginalLaunchBootstrapReply::holding(),
            directories: [None, None, None, None],
            directory_metadata: [None, None, None, None],
            ticket: None,
            ticket_metadata: None,
            ticket_bytes: [0; 256],
            ticket_initialized: 0,
            child_pid: 0,
            acquisition_entered: false,
            acquisition_returned: false,
            ticket_grammar_validated: false,
            interrupted_io: None,
            first_io: None,
            panic: None,
            first_cause: None,
        }
    }

    fn refuse(&mut self, cause: StartupAcquisitionCause) {
        if self.first_cause.is_none() {
            self.first_cause = Some(cause);
        }
    }

    #[cfg_attr(
        not(all(target_os = "linux", target_arch = "x86_64")),
        allow(dead_code)
    )]
    fn retain_io(&mut self, cause: io::Error) {
        if self.first_io.is_none() {
            self.first_io = Some(cause);
        }
        self.refuse(StartupAcquisitionCause::Io);
    }

    pub fn acquire_process_entry_channel(&mut self) {
        if self.process_entry.is_some() {
            self.refuse(StartupAcquisitionCause::Reentry);
            return;
        }
        if super::super::ffi::take_process_entry_channel(&mut self.process_entry).is_err() {
            self.refuse(StartupAcquisitionCause::Entry);
            return;
        }
        if self.first_cause.is_some() {
            return;
        }
        if self.original_channel.is_some() {
            self.refuse(StartupAcquisitionCause::Reentry);
            return;
        }
        let Some(original) = self.process_entry.as_mut() else {
            self.refuse(StartupAcquisitionCause::InternalGeometry);
            return;
        };
        if original.first_cause.is_some() {
            self.refuse(StartupAcquisitionCause::Entry);
            return;
        }
        let mut channel = original.channel.take();
        self.retain_original_channel(&mut channel);
    }

    pub fn process_entry_outcome(&self) -> Option<&ProcessEntryChannelOutcome> {
        self.process_entry.as_ref()
    }

    pub fn acquire_original_ticket(&mut self) {
        if self.first_cause.is_some() {
            return;
        }
        if self.acquisition_entered {
            self.refuse(StartupAcquisitionCause::Reentry);
            return;
        }
        self.acquisition_entered = true;
        match catch_unwind(AssertUnwindSafe(|| self.acquire_ticket())) {
            Ok(()) => self.acquisition_returned = true,
            Err(payload) => {
                self.panic = Some(payload);
                self.refuse(StartupAcquisitionCause::Panic);
            }
        }
    }

    pub fn retain_original_channel(&mut self, original: &mut Option<File>) {
        if self.first_cause.is_some() {
            return;
        }
        if self.original_channel.is_some() {
            self.refuse(StartupAcquisitionCause::Reentry);
            return;
        }
        self.original_channel = original.take();
        if self.original_channel.is_none() {
            self.refuse(StartupAcquisitionCause::MissingChannel);
        }
    }

    pub fn observe_original_channel(&mut self) {
        if self.first_cause.is_some() {
            return;
        }
        match catch_unwind(AssertUnwindSafe(|| self.observe_channel())) {
            Ok(()) => {}
            Err(payload) => {
                self.panic = Some(payload);
                self.refuse(StartupAcquisitionCause::Panic);
            }
        }
    }

    pub fn observe_original_image(&mut self) {
        if self.first_cause.is_some() {
            return;
        }
        if self.image_entered {
            self.refuse(StartupAcquisitionCause::Reentry);
            return;
        }
        self.image_entered = true;
        match catch_unwind(AssertUnwindSafe(|| self.observe_image())) {
            Ok(()) => {}
            Err(payload) => {
                self.panic = Some(payload);
                self.refuse(StartupAcquisitionCause::Panic);
            }
        }
    }

    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    fn observe_image(&mut self) {
        self.refuse(StartupAcquisitionCause::Unsupported);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn observe_image(&mut self) {
        if !self.ticket_grammar_validated {
            self.refuse(StartupAcquisitionCause::TicketGrammar);
            return;
        }
        match File::open("/proc/self/exe") {
            Ok(image) => self.original_image = Some(image),
            Err(cause) => {
                self.retain_io(cause);
                return;
            }
        }
        let Some(image) = self.original_image.as_ref() else {
            self.refuse(StartupAcquisitionCause::InternalGeometry);
            return;
        };
        match image.metadata() {
            Ok(metadata) => self.image_metadata = Some(metadata),
            Err(cause) => {
                self.retain_io(cause);
                return;
            }
        }
        if !self.image_metadata.as_ref().is_some_and(Metadata::is_file) {
            self.refuse(StartupAcquisitionCause::ImageIdentity);
            return;
        }
        self.image_hash = Some(Sha256::new());
        loop {
            self.image_initialized = 0;
            let Some(image) = self.original_image.as_mut() else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            let bytes = match image.read(&mut self.image_buffer) {
                Ok(bytes) => bytes,
                Err(cause) if cause.kind() == io::ErrorKind::Interrupted => {
                    if self.interrupted_io.is_none() {
                        self.interrupted_io = Some(cause);
                    }
                    continue;
                }
                Err(cause) => {
                    self.retain_io(cause);
                    return;
                }
            };
            self.image_initialized = bytes;
            if bytes == 0 {
                break;
            }
            let Some(progress) = self.image_read_bytes.checked_add(bytes as u64) else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            self.image_read_bytes = progress;
            let Some(prefix) = self.image_buffer.get(..bytes) else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            let Some(hash) = self.image_hash.as_mut() else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            hash.update(prefix);
        }
        if self.image_metadata.as_ref().map(Metadata::len) != Some(self.image_read_bytes) {
            self.refuse(StartupAcquisitionCause::ImageIdentity);
            return;
        }
        let Some(hash) = self.image_hash.as_ref() else {
            self.refuse(StartupAcquisitionCause::InternalGeometry);
            return;
        };
        self.image_digest = Some(hash.clone().finalize().into());
        if self.ticket_bytes.get(120..152) != self.image_digest.as_ref().map(|digest| &digest[..]) {
            self.refuse(StartupAcquisitionCause::ImageIdentity);
            return;
        }
        self.image_returned = true;
    }

    pub fn prepare_original_hello(&mut self) {
        if self.first_cause.is_some() {
            return;
        }
        if self.hello_prepared {
            self.refuse(StartupAcquisitionCause::Reentry);
            return;
        }
        if !self.image_returned || !self.ticket_grammar_validated {
            self.refuse(StartupAcquisitionCause::BootstrapRequest);
            return;
        }
        let Some(build) = self.image_digest.as_ref() else {
            self.refuse(StartupAcquisitionCause::InternalGeometry);
            return;
        };
        self.hello_request[..8].copy_from_slice(b"TFLCH001");
        self.hello_request[8..10].copy_from_slice(&1_u16.to_le_bytes());
        self.hello_request[10..12].copy_from_slice(&1_u16.to_le_bytes());
        self.hello_request[24..32].copy_from_slice(&1_u64.to_le_bytes());
        self.hello_request[40..72].copy_from_slice(build);
        self.hello_prepared = true;
    }

    pub fn original_hello_request(&self) -> Option<&[u8; 128]> {
        self.hello_prepared.then_some(&self.hello_request)
    }

    pub fn receive_original_bootstrap_reply(&mut self) {
        if self.first_cause.is_some() {
            return;
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            if self.bootstrap_reply.entered {
                self.refuse(StartupAcquisitionCause::Reentry);
                return;
            }
            if !self.socket_observation.returned
                || !self.ticket_grammar_validated
                || !self.hello_prepared
            {
                self.refuse(StartupAcquisitionCause::SocketAssociation);
                return;
            }
            let Some(channel) = self.original_channel.as_ref() else {
                self.refuse(StartupAcquisitionCause::MissingChannel);
                return;
            };
            match catch_unwind(AssertUnwindSafe(|| {
                super::super::ffi::receive_original_launch_reply(
                    channel,
                    &mut self.bootstrap_reply,
                );
            })) {
                Ok(()) => {
                    if self.bootstrap_reply.first_io.is_some() {
                        self.refuse(StartupAcquisitionCause::Io);
                    } else if self.bootstrap_reply.framing_refused()
                        || !self.image_digest.as_ref().is_some_and(|build| {
                            self.bootstrap_reply
                                .original_hello_observations_match(build)
                        })
                    {
                        self.refuse(StartupAcquisitionCause::BootstrapFraming);
                    }
                }
                Err(payload) => {
                    self.panic = Some(payload);
                    self.refuse(StartupAcquisitionCause::Panic);
                }
            }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        self.refuse(StartupAcquisitionCause::Unsupported);
    }

    pub fn observe_original_origin_namespaces(&mut self) {
        if self.first_cause.is_some() {
            return;
        }
        if self.origin_namespaces_entered {
            self.refuse(StartupAcquisitionCause::Reentry);
            return;
        }
        self.origin_namespaces_entered = true;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        match catch_unwind(AssertUnwindSafe(|| self.observe_origin_namespaces())) {
            Ok(()) => {}
            Err(payload) => {
                if self.panic.is_none() {
                    self.panic = Some(payload);
                }
                self.refuse(StartupAcquisitionCause::Panic);
            }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        self.refuse(StartupAcquisitionCause::Unsupported);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn observe_origin_namespaces(&mut self) {
        use std::os::unix::fs::MetadataExt;

        if !self.image_digest.as_ref().is_some_and(|build| {
            self.bootstrap_reply
                .original_hello_observations_match(build)
        }) {
            self.refuse(StartupAcquisitionCause::NamespaceAssociation);
            return;
        }
        match File::open("/proc/self/ns/cgroup") {
            Ok(file) => self.child_cgroup_namespace = Some(file),
            Err(cause) => {
                self.retain_io(cause);
                return;
            }
        }
        let Some(cgroup) = self.child_cgroup_namespace.as_ref() else {
            self.refuse(StartupAcquisitionCause::InternalGeometry);
            return;
        };
        match cgroup.metadata() {
            Ok(metadata) => self.child_cgroup_namespace_metadata = Some(metadata),
            Err(cause) => {
                self.retain_io(cause);
                return;
            }
        }
        for (index, expected_kind) in [0x10000000, 0x02000000, 0x00020000].into_iter().enumerate() {
            let Some(file) = self
                .bootstrap_reply
                .descriptors
                .get(index)
                .and_then(Option::as_ref)
            else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            match file.metadata() {
                Ok(metadata) => match self.origin_namespace_metadata.get_mut(index) {
                    Some(slot) => *slot = Some(metadata),
                    None => {
                        self.refuse(StartupAcquisitionCause::InternalGeometry);
                        return;
                    }
                },
                Err(cause) => {
                    self.retain_io(cause);
                    return;
                }
            }
            match super::super::ffi::observe_original_namespace_kind(file) {
                Ok(kind) => match self.origin_namespace_kinds.get_mut(index) {
                    Some(slot) => *slot = Some(kind),
                    None => {
                        self.refuse(StartupAcquisitionCause::InternalGeometry);
                        return;
                    }
                },
                Err(cause) => {
                    self.retain_io(cause);
                    return;
                }
            }
            let expected = match index {
                0 => self.child_namespace_metadata[0].as_ref(),
                1 => self.child_cgroup_namespace_metadata.as_ref(),
                _ => self.child_namespace_metadata[1].as_ref(),
            };
            let Some(expected) = expected else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            let Some(observed) = self
                .origin_namespace_metadata
                .get(index)
                .and_then(Option::as_ref)
            else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            if self.origin_namespace_kinds.get(index).copied().flatten() != Some(expected_kind)
                || (observed.dev(), observed.ino()) != (expected.dev(), expected.ino())
            {
                self.refuse(StartupAcquisitionCause::NamespaceAssociation);
                return;
            }
        }
        self.origin_namespaces_returned = true;
    }

    /// Whether this image carries no process-entry launch profile at all: the extraction answered
    /// `Unsupported` and nothing else was acquired. Such a start retains that observation and may
    /// only complete the unenforced local source parent; it never authenticates a launch origin.
    pub fn launch_profile_absent(&self) -> bool {
        self.first_cause == Some(StartupAcquisitionCause::Entry)
            && self.process_entry.as_ref().is_some_and(|original| {
                original.first_cause == Some(ProcessEntryChannelCause::Unsupported)
                    && original.channel.is_none()
            })
            && self.original_channel.is_none()
            && !self.acquisition_entered
            && self.first_io.is_none()
            && self.panic.is_none()
    }

    pub fn acquisition_cause(&self) -> Option<StartupAcquisitionCause> {
        self.first_cause
    }

    pub fn interrupted_io(&self) -> Option<&io::Error> {
        self.interrupted_io.as_ref()
    }

    pub fn acquisition_io(&self) -> Option<&io::Error> {
        if let Some(cause) = self.first_io.as_ref() {
            return Some(cause);
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            self.socket_observation
                .first_io
                .as_ref()
                .or(self.bootstrap_reply.first_io.as_ref())
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            None
        }
    }

    pub fn acquisition_panic(&self) -> Option<crate::plugin::RetainedPanicView<'_>> {
        self.panic
            .as_deref()
            .map(crate::plugin::RetainedPanicView::new)
    }

    pub fn ticket_progress(&self) -> usize {
        self.ticket_initialized
    }

    pub fn original_ticket(&self) -> Option<&[u8]> {
        self.ticket_bytes.get(..self.ticket_initialized)
    }

    pub fn ticket_grammar_validated(&self) -> bool {
        self.ticket_grammar_validated && self.first_cause.is_none()
    }

    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    fn observe_channel(&mut self) {
        self.refuse(StartupAcquisitionCause::Unsupported);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn observe_channel(&mut self) {
        use std::os::unix::fs::MetadataExt;

        if self.socket_observation.entered {
            self.refuse(StartupAcquisitionCause::Reentry);
            return;
        }
        let Some(channel) = self.original_channel.as_ref() else {
            self.refuse(StartupAcquisitionCause::MissingChannel);
            return;
        };
        match channel.metadata() {
            Ok(metadata) => self.channel_metadata = Some(metadata),
            Err(cause) => {
                self.retain_io(cause);
                return;
            }
        }
        super::super::ffi::observe_original_launch_socket(channel, &mut self.socket_observation);
        if self.socket_observation.first_io.is_some() {
            self.refuse(StartupAcquisitionCause::Io);
            return;
        }
        let observation = &self.socket_observation;
        if !observation.returned
            || observation.socket_type_bytes != 4
            || observation.socket_domain_bytes != 4
            || observation.peer_bytes != 12
            || observation.peer_pidfd_bytes != 4
            || observation.socket_type != 5
            || observation.socket_domain != 1
            || observation.peer.pid <= 0
            || observation.peer.uid != 0
            || observation.peer_pidfd.is_none()
        {
            self.refuse(StartupAcquisitionCause::SocketAssociation);
            return;
        }
        if !self.ticket_grammar_validated {
            self.refuse(StartupAcquisitionCause::TicketGrammar);
            return;
        }
        let Some(metadata) = self.channel_metadata.as_ref() else {
            self.refuse(StartupAcquisitionCause::InternalGeometry);
            return;
        };
        let words = [
            self.ticket_bytes.get(24..32),
            self.ticket_bytes.get(56..64),
            self.ticket_bytes.get(64..72),
        ];
        let mut values = [0_u64; 3];
        for (word, value) in words.into_iter().zip(values.iter_mut()) {
            let Some(word) = word else {
                if self.first_cause.is_none() {
                    self.first_cause = Some(StartupAcquisitionCause::InternalGeometry);
                }
                return;
            };
            let mut bytes = [0_u8; 8];
            bytes.copy_from_slice(word);
            *value = u64::from_le_bytes(bytes);
        }
        let [parent_pid, device, inode] = values;
        if i64::from(observation.peer.pid) as u64 != parent_pid
            || metadata.dev() != device
            || metadata.ino() != inode
        {
            self.refuse(StartupAcquisitionCause::SocketAssociation);
            return;
        }
        self.retain_child_namespaces();
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn retain_child_namespaces(&mut self) {
        use std::os::unix::fs::MetadataExt;

        let paths = [
            "/proc/self/ns/user",
            "/proc/self/ns/mnt",
            "/proc/self/ns/pid",
        ];
        let ticket_offsets = [96, 104, 112];
        for (index, (path, offset)) in paths.into_iter().zip(ticket_offsets).enumerate() {
            match File::open(path) {
                Ok(file) => {
                    let Some(slot) = self.child_namespaces.get_mut(index) else {
                        self.refuse(StartupAcquisitionCause::InternalGeometry);
                        return;
                    };
                    *slot = Some(file);
                }
                Err(cause) => {
                    self.retain_io(cause);
                    return;
                }
            }
            let Some(file) = self.child_namespaces.get(index).and_then(Option::as_ref) else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            let metadata = match file.metadata() {
                Ok(metadata) => metadata,
                Err(cause) => {
                    self.retain_io(cause);
                    return;
                }
            };
            let Some(slot) = self.child_namespace_metadata.get_mut(index) else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            *slot = Some(metadata);
            let Some(metadata) = slot.as_ref() else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            let Some(word) = self.ticket_bytes.get(offset..offset + 8) else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            let mut bytes = [0_u8; 8];
            bytes.copy_from_slice(word);
            if metadata.ino() != u64::from_le_bytes(bytes) {
                self.refuse(StartupAcquisitionCause::ChildIdentity);
                return;
            }
        }
    }

    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    fn acquire_ticket(&mut self) {
        self.refuse(StartupAcquisitionCause::Unsupported);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn acquire_ticket(&mut self) {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

        const NO_FOLLOW: i32 = 0x20000;
        const DIRECTORY: i32 = 0x10000;
        const CLOSE_ON_EXEC: i32 = 0x80000;

        self.child_pid = std::process::id();
        match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(NO_FOLLOW | DIRECTORY | CLOSE_ON_EXEC)
            .open("/run")
        {
            Ok(file) => {
                if let Some(slot) = self.directories.first_mut() {
                    *slot = Some(file);
                }
            }
            Err(cause) => {
                self.retain_io(cause);
                return;
            }
        }
        let mut pid_name = [0u8; 11];
        let mut remaining = self.child_pid;
        let mut digits = [0u8; 10];
        let mut count = 0;
        loop {
            let Some(slot) = digits.get_mut(count) else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            *slot = b'0' + (remaining % 10) as u8;
            count += 1;
            remaining /= 10;
            if remaining == 0 {
                break;
            }
        }
        for (slot, digit) in pid_name.iter_mut().zip(digits.iter().take(count).rev()) {
            *slot = *digit;
        }
        let Some(pid_name) = pid_name.get(..count + 1) else {
            self.refuse(StartupAcquisitionCause::InternalGeometry);
            return;
        };
        let names: [&[u8]; 3] = [b"tentaforge\0", b"launch\0", pid_name];
        for index in 0..4 {
            let Some(directory) = self.directories.get(index).and_then(Option::as_ref) else {
                self.refuse(StartupAcquisitionCause::InstallationPolicy);
                return;
            };
            match directory.metadata() {
                Ok(metadata) => {
                    if let Some(slot) = self.directory_metadata.get_mut(index) {
                        *slot = Some(metadata);
                    }
                }
                Err(cause) => {
                    self.retain_io(cause);
                    return;
                }
            }
            let Some(metadata) = self.directory_metadata.get(index).and_then(Option::as_ref) else {
                self.refuse(StartupAcquisitionCause::InstallationPolicy);
                return;
            };
            if !metadata.is_dir() || metadata.uid() != 0 || metadata.mode() & 0o7777 != 0o755 {
                self.refuse(StartupAcquisitionCause::InstallationPolicy);
                return;
            }
            let name = if index == 3 {
                b"origin\0".as_slice()
            } else {
                let Some(name) = names.get(index) else {
                    self.refuse(StartupAcquisitionCause::InternalGeometry);
                    return;
                };
                name
            };
            let name = match std::ffi::CStr::from_bytes_with_nul(name) {
                Ok(name) => name,
                Err(_) => {
                    self.refuse(StartupAcquisitionCause::TicketGrammar);
                    return;
                }
            };
            let file =
                match super::super::ffi::open_original_launch_child(directory, name, index != 3) {
                    Ok(file) => file,
                    Err(cause) => {
                        self.retain_io(cause);
                        return;
                    }
                };
            if index == 3 {
                self.ticket = Some(file);
            } else {
                if let Some(slot) = self.directories.get_mut(index + 1) {
                    *slot = Some(file);
                }
            }
        }
        let Some(ticket) = self.ticket.as_mut() else {
            self.refuse(StartupAcquisitionCause::InstallationPolicy);
            return;
        };
        match ticket.metadata() {
            Ok(metadata) => self.ticket_metadata = Some(metadata),
            Err(cause) => {
                self.retain_io(cause);
                return;
            }
        }
        let Some(metadata) = self.ticket_metadata.as_ref() else {
            self.refuse(StartupAcquisitionCause::InstallationPolicy);
            return;
        };
        if !metadata.is_file()
            || metadata.uid() != 0
            || metadata.mode() & 0o7777 != 0o444
            || metadata.len() != 256
        {
            self.refuse(StartupAcquisitionCause::InstallationPolicy);
            return;
        }
        while self.ticket_initialized < self.ticket_bytes.len() {
            let Some(destination) = self.ticket_bytes.get_mut(self.ticket_initialized..) else {
                self.refuse(StartupAcquisitionCause::InternalGeometry);
                return;
            };
            match ticket.read(destination) {
                Ok(0) => {
                    self.refuse(StartupAcquisitionCause::TicketGrammar);
                    return;
                }
                Ok(count) => self.ticket_initialized += count,
                Err(cause) if cause.kind() == io::ErrorKind::Interrupted => {
                    if self.interrupted_io.is_none() {
                        self.interrupted_io = Some(cause);
                    }
                }
                Err(cause) => {
                    self.retain_io(cause);
                    return;
                }
            }
        }
        let bytes = &self.ticket_bytes;
        if bytes.get(..8) != Some(b"TFLORG01".as_slice())
            || bytes.get(8..10) != Some(1_u16.to_le_bytes().as_slice())
            || bytes.get(10..12) != Some(256_u16.to_le_bytes().as_slice())
            || bytes.get(12..16) != Some([0; 4].as_slice())
            || bytes.get(248..256) != Some([0; 8].as_slice())
        {
            self.refuse(StartupAcquisitionCause::TicketGrammar);
            return;
        }
        let Some(child) = bytes.get(32..40) else {
            self.refuse(StartupAcquisitionCause::InternalGeometry);
            return;
        };
        let mut child_pid = [0u8; 8];
        child_pid.copy_from_slice(child);
        if u64::from_le_bytes(child_pid) != u64::from(self.child_pid) {
            self.refuse(StartupAcquisitionCause::ChildIdentity);
            return;
        }
        self.ticket_grammar_validated = true;
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OriginalPeerCredentials {
    pub(crate) pid: i32,
    pub(crate) uid: u32,
    pub(crate) gid: u32,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) struct OriginalLaunchSocketObservation {
    pub(crate) socket_type: i32,
    pub(crate) socket_type_bytes: u32,
    pub(crate) socket_domain: i32,
    pub(crate) socket_domain_bytes: u32,
    pub(crate) peer: OriginalPeerCredentials,
    pub(crate) peer_bytes: u32,
    pub(crate) raw_peer_pidfd: i32,
    pub(crate) peer_pidfd_bytes: u32,
    pub(crate) peer_pidfd: Option<std::fs::File>,
    pub(crate) entered: bool,
    pub(crate) returned: bool,
    pub(crate) first_io: Option<std::io::Error>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl OriginalLaunchSocketObservation {
    pub(crate) const fn holding() -> Self {
        Self {
            socket_type: 0,
            socket_type_bytes: 4,
            socket_domain: 0,
            socket_domain_bytes: 4,
            peer: OriginalPeerCredentials {
                pid: 0,
                uid: 0,
                gid: 0,
            },
            peer_bytes: 12,
            raw_peer_pidfd: -1,
            peer_pidfd_bytes: 4,
            peer_pidfd: None,
            entered: false,
            returned: false,
            first_io: None,
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) struct OriginalLaunchBootstrapReply {
    pub(crate) payload: [u8; 768],
    pub(crate) payload_bytes: usize,
    pub(crate) control: [u8; 32],
    pub(crate) control_bytes: usize,
    pub(crate) descriptors: [Option<File>; 4],
    pub(crate) descriptor_count: usize,
    pub(crate) flags: i32,
    pub(crate) entered: bool,
    pub(crate) returned: bool,
    pub(crate) malformed_control: bool,
    pub(crate) interrupted_io: Option<io::Error>,
    pub(crate) first_io: Option<io::Error>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl OriginalLaunchBootstrapReply {
    pub(crate) fn original_hello_observations_match(&self, build: &[u8; 32]) -> bool {
        if self.framing_refused()
            || self.descriptor_count != 3
            || self.descriptors.iter().flatten().count() != 3
            || &self.payload[..8] != b"TFLCH001"
            || self.payload[8..10] != 1_u16.to_le_bytes()
            || self.payload[10..12] != 1_u16.to_le_bytes()
            || self.payload[12..16] != 4_u32.to_le_bytes()
            || self.payload[16..24].iter().all(|byte| *byte == 0)
            || self.payload[24..32] != 1_u64.to_le_bytes()
            || self.payload[32..48].iter().any(|byte| *byte != 0)
            || self.payload[48..56] != 8_u64.to_le_bytes()
            || self.payload[56..64] != 3_u64.to_le_bytes()
            || &self.payload[64..96] != build
            || self.payload[96..128].iter().any(|byte| *byte != 0)
        {
            return false;
        }
        for (kind, record) in (1_u16..=8).zip(self.payload[128..].as_chunks::<80>().0.iter()) {
            let Some((head, tail)) = record.split_first_chunk::<2>() else {
                return false;
            };
            if *head != kind.to_le_bytes() || tail.iter().any(|byte| *byte != 0) {
                return false;
            }
        }
        true
    }

    pub(crate) fn framing_refused(&self) -> bool {
        !self.returned
            || self.payload_bytes != 768
            || self.malformed_control
            || self.flags & (8 | 32) != 0
    }

    pub(crate) const fn holding() -> Self {
        Self {
            payload: [0; 768],
            payload_bytes: 0,
            control: [0; 32],
            control_bytes: 0,
            descriptors: [None, None, None, None],
            descriptor_count: 0,
            flags: 0,
            entered: false,
            returned: false,
            malformed_control: false,
            interrupted_io: None,
            first_io: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalDirectoryCensusCause {
    Unsupported,
    InitialOffset,
    ChangedOffset,
    Io,
    Overreported,
    Overflow,
    Panic,
}

/// Keeps original directory syscall observations without asserting installed policy or exclusive OFD custody.
pub struct OriginalDirectoryCensusObservation {
    pub(crate) buffers: [[u8; 4096]; 2],
    pub(crate) prefixes: [usize; 2],
    pub(crate) raw_results: [Option<i64>; 2],
    pub(crate) offsets_before: [Option<i64>; 2],
    pub(crate) offsets_after: [Option<i64>; 2],
    pub(crate) entered: bool,
    pub(crate) returned: bool,
    pub(crate) eof: bool,
    pub(crate) first_cause: Option<OriginalDirectoryCensusCause>,
    pub(crate) first_io: Option<io::Error>,
    original_panic: Option<Box<dyn Any + Send>>,
}

impl OriginalDirectoryCensusObservation {
    pub const fn holding() -> Self {
        Self {
            buffers: [[0; 4096]; 2],
            prefixes: [0; 2],
            raw_results: [None; 2],
            offsets_before: [None; 2],
            offsets_after: [None; 2],
            entered: false,
            returned: false,
            eof: false,
            first_cause: None,
            first_io: None,
            original_panic: None,
        }
    }

    pub fn initialized_bytes(&self, read: usize) -> Option<&[u8]> {
        self.buffers
            .get(read)
            .and_then(|bytes| bytes.get(..*self.prefixes.get(read)?))
    }
    pub fn raw_result(&self, read: usize) -> Option<i64> {
        self.raw_results.get(read).copied().flatten()
    }
    pub fn offset_before(&self, read: usize) -> Option<i64> {
        self.offsets_before.get(read).copied().flatten()
    }
    pub fn offset_after(&self, read: usize) -> Option<i64> {
        self.offsets_after.get(read).copied().flatten()
    }
    pub fn entered(&self) -> bool {
        self.entered
    }
    pub fn returned(&self) -> bool {
        self.returned
    }
    pub fn observed_eof(&self) -> bool {
        self.eof
    }
    pub fn cause(&self) -> Option<OriginalDirectoryCensusCause> {
        self.first_cause
    }
    pub fn original_io(&self) -> Option<&io::Error> {
        self.first_io.as_ref()
    }
    pub fn original_panic(&self) -> Option<crate::plugin::RetainedPanicView<'_>> {
        self.original_panic
            .as_deref()
            .map(crate::plugin::RetainedPanicView::new)
    }
}

/// Observes at most two original directory reads; EOF does not establish exclusive or authenticated coverage.
pub fn observe_original_launch_directory(
    directory: &File,
    destination: &mut OriginalDirectoryCensusObservation,
) {
    if destination.entered {
        return;
    }
    destination.entered = true;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let result = catch_unwind(AssertUnwindSafe(|| {
            super::super::ffi::observe_original_launch_directory(directory, destination);
        }));
        if let Err(original) = result {
            destination.original_panic = Some(original);
            if destination.first_cause.is_none() {
                destination.first_cause = Some(OriginalDirectoryCensusCause::Panic);
            }
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = directory;
        destination.first_cause = Some(OriginalDirectoryCensusCause::Unsupported);
    }
    destination.returned = true;
}

/// Opens one validated relative component and returns its original owned file.
pub fn open_original_launch_child(
    directory: &File,
    name: &std::ffi::CStr,
    is_directory: bool,
) -> io::Result<File> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        super::super::ffi::open_original_launch_child(directory, name, is_directory)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (directory, name, is_directory);
        Err(io::ErrorKind::Unsupported.into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalExecutableLoadCause {
    Unsupported,
    Io,
    Panic,
    HeaderEof,
    HeaderGeometry,
    Count,
    Arithmetic,
    TableTruncated,
    ProgramHeaderEof,
    StaticProfile,
    LoadTruncated,
    MemoryGeometry,
    SourceAlignment,
    PageObservation,
    PageAlignment,
}

pub struct OriginalExecutableRead<const N: usize> {
    bytes: [u8; N],
    initialized: usize,
    entered: bool,
    returned: bool,
    last_count: Option<usize>,
    original_io: Option<io::Error>,
    original_interrupted: Option<io::Error>,
}

impl<const N: usize> OriginalExecutableRead<N> {
    fn holding() -> Self {
        Self {
            bytes: [0; N],
            initialized: 0,
            entered: false,
            returned: false,
            last_count: None,
            original_io: None,
            original_interrupted: None,
        }
    }
    pub fn initialized_bytes(&self) -> &[u8] {
        &self.bytes[..self.initialized]
    }
    pub fn entered(&self) -> bool {
        self.entered
    }
    pub fn returned(&self) -> bool {
        self.returned
    }
    pub fn last_count(&self) -> Option<usize> {
        self.last_count
    }
    pub fn original_io(&self) -> Option<&io::Error> {
        self.original_io.as_ref()
    }
    pub fn original_interrupted(&self) -> Option<&io::Error> {
        self.original_interrupted.as_ref()
    }

    #[cfg(unix)]
    #[cfg_attr(
        not(all(target_os = "linux", target_arch = "x86_64")),
        allow(dead_code)
    )]
    fn read(&mut self, file: &File, offset: u64) -> Result<(), OriginalExecutableLoadCause> {
        use std::os::unix::fs::FileExt;
        self.entered = true;
        while self.initialized < N {
            let position = offset
                .checked_add(self.initialized as u64)
                .ok_or(OriginalExecutableLoadCause::Arithmetic)?;
            match file.read_at(&mut self.bytes[self.initialized..], position) {
                Ok(count) => {
                    self.last_count = Some(count);
                    if count == 0 {
                        self.returned = true;
                        return Err(OriginalExecutableLoadCause::HeaderEof);
                    }
                    self.initialized += count;
                }
                Err(original) if original.kind() == io::ErrorKind::Interrupted => {
                    if self.original_interrupted.is_none() {
                        self.original_interrupted = Some(original);
                    }
                }
                Err(original) => {
                    self.original_io = Some(original);
                    self.returned = true;
                    return Err(OriginalExecutableLoadCause::Io);
                }
            }
        }
        self.returned = true;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OriginalExecutableLoadSpan {
    pub file_offset: u64,
    pub file_size: u64,
    pub virtual_address: u64,
    pub memory_size: u64,
    pub source_alignment: u64,
}

pub struct OriginalExecutableLoadObservation<const PH_CAPACITY: usize> {
    header: OriginalExecutableRead<64>,
    program_headers: [OriginalExecutableRead<56>; PH_CAPACITY],
    loads: [Option<OriginalExecutableLoadSpan>; PH_CAPACITY],
    metadata: Option<Metadata>,
    metadata_io: Option<io::Error>,
    original_panic: Option<Box<dyn Any + Send>>,
    entered: bool,
    returned: bool,
    first_cause: Option<OriginalExecutableLoadCause>,
    count: Option<usize>,
    page_size: Option<i32>,
    page_union_bytes: Option<u64>,
}

impl<const PH_CAPACITY: usize> OriginalExecutableLoadObservation<PH_CAPACITY> {
    pub fn holding() -> Self {
        Self {
            header: OriginalExecutableRead::holding(),
            program_headers: std::array::from_fn(|_| OriginalExecutableRead::holding()),
            loads: [None; PH_CAPACITY],
            metadata: None,
            metadata_io: None,
            original_panic: None,
            entered: false,
            returned: false,
            first_cause: None,
            count: None,
            page_size: None,
            page_union_bytes: None,
        }
    }
    pub fn header(&self) -> &OriginalExecutableRead<64> {
        &self.header
    }
    pub fn program_header(&self, index: usize) -> Option<&OriginalExecutableRead<56>> {
        self.program_headers.get(index)
    }
    pub fn load(&self, index: usize) -> Option<&OriginalExecutableLoadSpan> {
        self.loads.get(index).and_then(Option::as_ref)
    }
    pub fn original_metadata(&self) -> Option<&Metadata> {
        self.metadata.as_ref()
    }
    pub fn original_io(&self) -> Option<&io::Error> {
        self.metadata_io.as_ref()
    }
    pub fn original_panic(&self) -> Option<crate::plugin::RetainedPanicView<'_>> {
        self.original_panic
            .as_deref()
            .map(crate::plugin::RetainedPanicView::new)
    }
    pub fn cause(&self) -> Option<OriginalExecutableLoadCause> {
        self.first_cause
    }
    pub fn entered(&self) -> bool {
        self.entered
    }
    pub fn returned(&self) -> bool {
        self.returned
    }
    pub fn program_header_count(&self) -> Option<usize> {
        self.count
    }
    pub fn page_size(&self) -> Option<i32> {
        self.page_size
    }
    pub fn page_union_bytes(&self) -> Option<u64> {
        self.page_union_bytes
    }
}

pub fn observe_original_executable_loads<const PH_CAPACITY: usize>(
    file: &File,
    destination: &mut OriginalExecutableLoadObservation<PH_CAPACITY>,
) {
    if destination.entered {
        return;
    }
    destination.entered = true;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let result = catch_unwind(AssertUnwindSafe(|| {
            observe_executable_loads(file, destination)
        }));
        match result {
            Ok(Err(cause)) => destination.first_cause = Some(cause),
            Err(original) => {
                destination.original_panic = Some(original);
                destination.first_cause = Some(OriginalExecutableLoadCause::Panic);
            }
            Ok(Ok(())) => {}
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = file;
        destination.first_cause = Some(OriginalExecutableLoadCause::Unsupported);
    }
    destination.returned = true;
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn le_u16_at(bytes: &[u8], offset: usize) -> Option<u16> {
    let field = bytes.get(offset..)?.first_chunk::<2>()?;
    Some(u16::from_le_bytes(*field))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn le_u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    let field = bytes.get(offset..)?.first_chunk::<4>()?;
    Some(u32::from_le_bytes(*field))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn le_u64_at(bytes: &[u8], offset: usize) -> Option<u64> {
    let field = bytes.get(offset..)?.first_chunk::<8>()?;
    Some(u64::from_le_bytes(*field))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn observe_executable_loads<const C: usize>(
    file: &File,
    body: &mut OriginalExecutableLoadObservation<C>,
) -> Result<(), OriginalExecutableLoadCause> {
    use OriginalExecutableLoadCause as Cause;
    let file_len = match file.metadata() {
        Ok(original) => {
            let len = original.len();
            body.metadata = Some(original);
            len
        }
        Err(original) => {
            body.metadata_io = Some(original);
            return Err(Cause::Io);
        }
    };
    body.header.read(file, 0)?;
    let h = &body.header.bytes;
    let u16_at = |offset| le_u16_at(h, offset);
    if &h[..4] != b"\x7fELF"
        || h[4] != 2
        || h[5] != 1
        || h[6] != 1
        || u16_at(16) != Some(2)
        || u16_at(18) != Some(62)
        || le_u32_at(h, 20) != Some(1)
        || u16_at(52) != Some(64)
        || u16_at(54) != Some(56)
    {
        return Err(Cause::HeaderGeometry);
    }
    let count = usize::from(u16_at(56).ok_or(Cause::HeaderGeometry)?);
    body.count = Some(count);
    if C == 0 || count == 0 || count == 0xffff || count > C {
        return Err(Cause::Count);
    }
    let table = le_u64_at(h, 32).ok_or(Cause::HeaderGeometry)?;
    let table_end = table
        .checked_add((count as u64).checked_mul(56).ok_or(Cause::Arithmetic)?)
        .ok_or(Cause::Arithmetic)?;
    if table_end > file_len {
        return Err(Cause::TableTruncated);
    }
    #[cfg(feature = "fixture")]
    super::super::fixture::executable_loads::coordinate(
        super::super::fixture::executable_loads::Stage::AfterTablePreflight,
    );
    for index in 0..count {
        #[cfg(feature = "fixture")]
        super::super::fixture::executable_loads::coordinate(
            super::super::fixture::executable_loads::Stage::BeforeProgramHeader(index),
        );
        let offset = table
            .checked_add((index as u64).checked_mul(56).ok_or(Cause::Arithmetic)?)
            .ok_or(Cause::Arithmetic)?;
        let Some(program_header) = body.program_headers.get_mut(index) else {
            return Err(Cause::Count);
        };
        program_header.read(file, offset).map_err(|cause| {
            if cause == Cause::HeaderEof {
                Cause::ProgramHeaderEof
            } else {
                cause
            }
        })?;
        let raw = &program_header.bytes;
        let kind = le_u32_at(raw, 0).ok_or(Cause::HeaderGeometry)?;
        if kind == 2 || kind == 3 {
            return Err(Cause::StaticProfile);
        }
        if kind != 1 {
            continue;
        }
        let word = |offset| le_u64_at(raw, offset).ok_or(Cause::HeaderGeometry);
        let span = OriginalExecutableLoadSpan {
            file_offset: word(8)?,
            virtual_address: word(16)?,
            file_size: word(32)?,
            memory_size: word(40)?,
            source_alignment: word(48)?,
        };
        let Some(load) = body.loads.get_mut(index) else {
            return Err(Cause::Count);
        };
        *load = Some(span);
        let file_end = span
            .file_offset
            .checked_add(span.file_size)
            .ok_or(Cause::Arithmetic)?;
        if file_end > file_len {
            return Err(Cause::LoadTruncated);
        }
        if span.file_size > span.memory_size {
            return Err(Cause::MemoryGeometry);
        }
        span.virtual_address
            .checked_add(span.memory_size)
            .ok_or(Cause::Arithmetic)?;
        let align = span.source_alignment;
        if align > 1
            && (!align.is_power_of_two()
                || span.virtual_address % align != span.file_offset % align)
        {
            return Err(Cause::SourceAlignment);
        }
    }
    let raw_page = super::super::ffi::original_executable_page_size();
    body.page_size = Some(raw_page);
    let page = u64::try_from(raw_page).map_err(|_| Cause::PageObservation)?;
    if !page.is_power_of_two() {
        return Err(Cause::PageObservation);
    }
    let mut intervals = [None; C];
    for (index, span) in body.loads.iter().enumerate().take(count) {
        let Some(span) = span else {
            continue;
        };
        if span.virtual_address % page != span.file_offset % page {
            return Err(Cause::PageAlignment);
        }
        if span.memory_size == 0 {
            continue;
        }
        let end = span
            .virtual_address
            .checked_add(span.memory_size)
            .ok_or(Cause::Arithmetic)?;
        let rounded_end = end.checked_add(page - 1).ok_or(Cause::Arithmetic)? & !(page - 1);
        let Some(interval) = intervals.get_mut(index) else {
            return Err(Cause::Count);
        };
        *interval = Some((span.virtual_address & !(page - 1), rounded_end));
    }
    let mut total = 0u64;
    let mut active: Option<(u64, u64)> = None;
    for _ in 0..count {
        let next = intervals
            .iter()
            .enumerate()
            .filter_map(|(i, x)| x.map(|pair| (i, pair)))
            .min_by_key(|(_, pair)| pair.0);
        let Some((index, (start, end))) = next else {
            break;
        };
        let Some(interval) = intervals.get_mut(index) else {
            return Err(Cause::Count);
        };
        *interval = None;
        match active {
            Some((left, right)) if start <= right => active = Some((left, right.max(end))),
            Some((left, right)) => {
                total = total.checked_add(right - left).ok_or(Cause::Arithmetic)?;
                active = Some((start, end));
            }
            None => active = Some((start, end)),
        }
    }
    if let Some((left, right)) = active {
        total = total.checked_add(right - left).ok_or(Cause::Arithmetic)?;
    }
    body.page_union_bytes = Some(total);
    Ok(())
}
