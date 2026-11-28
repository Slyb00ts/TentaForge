// =============================================================================
// File: operation.rs
// Description: What is handed to the executor: the kind of operation, where it runs, what it
//              depends on, what it touches and which representations it resolved.
// Example: BackendOperation::new(kind, site, request, TraceStage::Decode).using(buffer, mode)
// =============================================================================

use crate::canonical::{CanonicalWriter, schema};
use crate::error::ExecutorResult;
use crate::recovery::BackendOperationKind;
use crate::site::ExecutionSite;
use std::fmt;
use tenta_core_types::{ContentHash, RequestId, StateVersion};
use tenta_memory::{BufferId, EventId, RepresentationGeneration, RepresentationId};
use tenta_telemetry::TraceStage;
use tenta_tensor::AccessMode;

/// One representation, as it was resolved for a submit.
///
/// The generation and the version are part of it because a pin on "the representation" would be a
/// pin on whatever is published now, and the point of the pin is that what was resolved stays
/// resolved until completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResolvedRepresentation {
    representation: RepresentationId,
    generation: RepresentationGeneration,
    version: StateVersion,
}

impl ResolvedRepresentation {
    #[must_use]
    pub const fn new(
        representation: RepresentationId,
        generation: RepresentationGeneration,
        version: StateVersion,
    ) -> Self {
        Self {
            representation,
            generation,
            version,
        }
    }

    #[must_use]
    pub const fn representation(self) -> RepresentationId {
        self.representation
    }

    #[must_use]
    pub const fn generation(self) -> RepresentationGeneration {
        self.generation
    }

    #[must_use]
    pub const fn version(self) -> StateVersion {
        self.version
    }
}

impl fmt::Display for ResolvedRepresentation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} at generation {} version {}",
            self.representation, self.generation, self.version
        )
    }
}

/// One operation to execute.
///
/// It is the argument of every entry point that creates work, including the deduplicated dispatch
/// of the recovery contract, so an operation submitted once and an operation retried through the
/// recovery path are the same value and hash the same way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendOperation {
    kind: BackendOperationKind,
    site: ExecutionSite,
    request: RequestId,
    stage: TraceStage,
    depends_on: Vec<EventId>,
    buffers: Vec<(BufferId, AccessMode)>,
    representations: Vec<ResolvedRepresentation>,
}

impl BackendOperation {
    /// The smallest legal operation: a kind, a place, a request and a trace stage.
    ///
    /// The request is mandatory. An operation without one could fail asynchronously with nowhere
    /// for the failure to be propagated to, which is the "the error ends in a log" shape.
    #[must_use]
    pub const fn new(
        kind: BackendOperationKind,
        site: ExecutionSite,
        request: RequestId,
        stage: TraceStage,
    ) -> Self {
        Self {
            kind,
            site,
            request,
            stage,
            depends_on: Vec::new(),
            buffers: Vec::new(),
            representations: Vec::new(),
        }
    }

    /// Declares a happens-before dependency on the completion of another operation.
    #[must_use]
    pub fn after(mut self, event: EventId) -> Self {
        self.depends_on.push(event);
        self
    }

    /// Declares a buffer this operation touches, and how.
    #[must_use]
    pub fn using(mut self, buffer: BufferId, access: AccessMode) -> Self {
        self.buffers.push((buffer, access));
        self
    }

    /// Declares a representation resolved for this submit. It will be pinned until completion.
    #[must_use]
    pub fn resolving(mut self, representation: ResolvedRepresentation) -> Self {
        self.representations.push(representation);
        self
    }

    #[must_use]
    pub const fn kind(&self) -> BackendOperationKind {
        self.kind
    }

    #[must_use]
    pub const fn site(&self) -> ExecutionSite {
        self.site
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn stage(&self) -> TraceStage {
        self.stage
    }

    #[must_use]
    pub fn depends_on(&self) -> &[EventId] {
        &self.depends_on
    }

    #[must_use]
    pub fn buffers(&self) -> &[(BufferId, AccessMode)] {
        &self.buffers
    }

    #[must_use]
    pub fn representations(&self) -> &[ResolvedRepresentation] {
        &self.representations
    }

    /// The canonical identity of this operation's body.
    ///
    /// Everything that distinguishes two operations goes in, in order: two operations that would
    /// have different effects must not share a start record, because the start record is what a
    /// deduplicated dispatch compares.
    pub fn identity(&self) -> ExecutorResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.kind.encode(&mut writer);
        encode_site(&mut writer, self.site);
        writer.u64(self.request.get());
        writer.text(self.stage.as_str());
        writer.u64(self.depends_on.len() as u64);
        for event in &self.depends_on {
            writer.u64(event.get());
        }
        writer.u64(self.buffers.len() as u64);
        for (buffer, access) in &self.buffers {
            writer.u64(buffer.get());
            writer.tag(match access {
                AccessMode::ReadOnly => 1,
                AccessMode::ReadWrite => 2,
                AccessMode::WriteOnly => 3,
            });
        }
        writer.u64(self.representations.len() as u64);
        for resolved in &self.representations {
            writer
                .u64(resolved.representation().get())
                .u64(resolved.generation().get())
                .u64(resolved.version().get());
        }
        Ok(writer.finish(schema("executor-backend-operation", 1)?))
    }
}

fn encode_site(writer: &mut CanonicalWriter, site: ExecutionSite) {
    match site {
        ExecutionSite::Queue(queue) => {
            writer
                .tag(1)
                .u64(queue.device().get())
                .text(queue.kind().as_str())
                .u32(queue.ordinal());
        }
        ExecutionSite::Transport(link) => {
            writer.tag(2).u64(link.get());
        }
        ExecutionSite::Host => {
            writer.tag(3);
        }
    }
}
