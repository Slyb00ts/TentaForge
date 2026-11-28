// =============================================================================
// File: site.rs
// Description: Where work runs, how two sites relate, and the materialized happens-before edge
//              that carries the fences the relation costs.
// Example: EdgeClass::classify(producer, consumer)
// =============================================================================

use crate::error::{ExecutorRefusal, ExecutorResult, VariantSubject};
use crate::identity::TransportLinkId;
use crate::visibility::{FenceKind, FenceSide};
use std::fmt;
use tenta_core_types::DeviceId;
use tenta_device::QueueKind;
use tenta_memory::EventId;

/// One submission queue, named so a dependency can cross between two of them.
///
/// The device and the kind come from `tenta-device`; the ordinal is what distinguishes two queues
/// of one kind on one device. Nothing here is a ring buffer, a doorbell or a driver handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QueueId {
    device: DeviceId,
    kind: QueueKind,
    ordinal: u32,
}

impl QueueId {
    #[must_use]
    pub const fn new(device: DeviceId, kind: QueueKind, ordinal: u32) -> Self {
        Self {
            device,
            kind,
            ordinal,
        }
    }

    #[must_use]
    pub const fn device(self) -> DeviceId {
        self.device
    }

    #[must_use]
    pub const fn kind(self) -> QueueKind {
        self.kind
    }

    #[must_use]
    pub const fn ordinal(self) -> u32 {
        self.ordinal
    }
}

impl fmt::Display for QueueId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "queue({}, {}, {})",
            self.device, self.kind, self.ordinal
        )
    }
}

/// Where a unit of work runs.
///
/// Three places, because chapter 15 names three: a device queue, a transport, and the host. There
/// is no `Default`: work whose site nobody stated would be ordered against whichever site the
/// caller assumed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ExecutionSite {
    Queue(QueueId),
    Transport(TransportLinkId),
    Host,
}

impl fmt::Display for ExecutionSite {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Queue(queue) => write!(formatter, "{queue}"),
            Self::Transport(link) => write!(formatter, "transport({link})"),
            Self::Host => formatter.write_str("host"),
        }
    }
}

/// How two sites relate, which is what decides the visibility cost of an edge between them.
///
/// The classification below is total over every pair of sites and contains no wildcard arm. A new
/// site kind is a compilation error here, which is the point: the alternative is a new site
/// quietly inheriting the fences of whichever class the wildcard pointed at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum EdgeClass {
    SameQueue,
    CrossQueueSameDevice,
    CrossDevice,
    HostToDevice,
    DeviceToHost,
    HostLocal,
    Transport,
}

impl EdgeClass {
    pub const ALL: [Self; 7] = [
        Self::SameQueue,
        Self::CrossQueueSameDevice,
        Self::CrossDevice,
        Self::HostToDevice,
        Self::DeviceToHost,
        Self::HostLocal,
        Self::Transport,
    ];

    /// Which class an edge from `producer` to `consumer` is.
    #[must_use]
    pub fn classify(producer: ExecutionSite, consumer: ExecutionSite) -> Self {
        match (producer, consumer) {
            (ExecutionSite::Queue(from), ExecutionSite::Queue(to)) => {
                if from == to {
                    Self::SameQueue
                } else if from.device() == to.device() {
                    Self::CrossQueueSameDevice
                } else {
                    Self::CrossDevice
                }
            }
            (ExecutionSite::Host, ExecutionSite::Queue(_)) => Self::HostToDevice,
            (ExecutionSite::Queue(_), ExecutionSite::Host) => Self::DeviceToHost,
            (ExecutionSite::Host, ExecutionSite::Host) => Self::HostLocal,
            (ExecutionSite::Transport(_), ExecutionSite::Transport(_))
            | (ExecutionSite::Transport(_), ExecutionSite::Queue(_))
            | (ExecutionSite::Transport(_), ExecutionSite::Host)
            | (ExecutionSite::Queue(_), ExecutionSite::Transport(_))
            | (ExecutionSite::Host, ExecutionSite::Transport(_)) => Self::Transport,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SameQueue => "same-queue",
            Self::CrossQueueSameDevice => "cross-queue-same-device",
            Self::CrossDevice => "cross-device",
            Self::HostToDevice => "host-to-device",
            Self::DeviceToHost => "device-to-host",
            Self::HostLocal => "host-local",
            Self::Transport => "transport",
        }
    }

    pub fn parse(text: &str) -> ExecutorResult<Self> {
        match text {
            "same-queue" => Ok(Self::SameQueue),
            "cross-queue-same-device" => Ok(Self::CrossQueueSameDevice),
            "cross-device" => Ok(Self::CrossDevice),
            "host-to-device" => Ok(Self::HostToDevice),
            "device-to-host" => Ok(Self::DeviceToHost),
            "host-local" => Ok(Self::HostLocal),
            "transport" => Ok(Self::Transport),
            _ => Err(ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::EdgeClass,
            }),
        }
    }
}

impl fmt::Display for EdgeClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One happens-before edge, after the executor has worked out what it costs.
///
/// The fields are private and there is no public constructor. An edge is something the executor
/// materialized from two registered sites and two declared visibility models; a value a caller
/// assembled would be a claim about ordering rather than a record of one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterializedEdge {
    producer_event: EventId,
    consumer_event: EventId,
    producer: ExecutionSite,
    consumer: ExecutionSite,
    class: EdgeClass,
    produce_fences: Vec<FenceKind>,
    consume_fences: Vec<FenceKind>,
}

impl MaterializedEdge {
    pub(crate) const fn build(
        producer_event: EventId,
        consumer_event: EventId,
        producer: ExecutionSite,
        consumer: ExecutionSite,
        class: EdgeClass,
        produce_fences: Vec<FenceKind>,
        consume_fences: Vec<FenceKind>,
    ) -> Self {
        Self {
            producer_event,
            consumer_event,
            producer,
            consumer,
            class,
            produce_fences,
            consume_fences,
        }
    }

    #[must_use]
    pub const fn producer_event(&self) -> EventId {
        self.producer_event
    }

    #[must_use]
    pub const fn consumer_event(&self) -> EventId {
        self.consumer_event
    }

    #[must_use]
    pub const fn producer(&self) -> ExecutionSite {
        self.producer
    }

    #[must_use]
    pub const fn consumer(&self) -> ExecutionSite {
        self.consumer
    }

    #[must_use]
    pub const fn class(&self) -> EdgeClass {
        self.class
    }

    /// The fences this edge costs on one of its sides.
    #[must_use]
    pub fn fences(&self, side: FenceSide) -> &[FenceKind] {
        match side {
            FenceSide::Produce => &self.produce_fences,
            FenceSide::Consume => &self.consume_fences,
        }
    }
}

impl fmt::Display for MaterializedEdge {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} -> {} ({})",
            self.producer, self.consumer, self.class
        )
    }
}
