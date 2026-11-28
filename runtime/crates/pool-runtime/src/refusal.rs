// =============================================================================
// File: refusal.rs
// Description: What the pool manager refuses (ADR-0069 step 2b-1, plan §3.1 item 4): a step's room short now, a claim the pool can never hold, an import the card cannot place now, and an import waiting for spills landing (both naming the bytes the card lacks); each with its text, which the backend's group 39 record carries byte for byte.
// Example: return Err(D::pool_refusal(PoolRefusal::ImportShort { blocks, bytes_short }));
// =============================================================================

//! **The text is the manager's.** Every refusal here crosses into a backend's own error through
//! [`crate::DeviceErrors::pool_refusal`], and its sentence is part of the group 39 record AMD's
//! golden table pins, so it is written once, here, as AMD writes it today. Where the manager builds
//! the detail from its own state (a step's room, a claim past the pool) it hands the finished
//! sentence over; where the sentence names two figures it is formatted from them by
//! [`std::fmt::Display`].
//!
//! The class stays the backend's: AMD answers the first, third and fourth as the ordinary `BUSY`
//! and the second as `INVALID`, worded (`backends/amd/src/plugin/error.rs`).

use crate::device::Short;
use std::fmt;
use tenta_cache::CapacityRefusal;

/// **A refusal of the pool manager.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PoolRefusal {
    /// **A step's mapping the pool cannot hold now**: nothing mapped, the bytes short named in the
    /// detail (AMD's pool-room payload, `pool_room_short: ...`). `short` is what ended the step's
    /// last backing (ADR-0069 2b-A, ask 7): `Some` where the claim failed after a map's refusal or on
    /// a dry budget ([`crate::Backing::Short`]), `None` where it failed with no backing asked or
    /// possible (a pool cut at its size, blocks held by others, [`crate::Backing::AtExtentBound`]),
    /// or where the caller drops it (AMD). The sentence is `detail` alone either way, so a group 39
    /// record reads the same; a backend that words a refusal from figures reads them here.
    ///
    /// `bytes_short` is the figure the sentence ends with (`bytes_short=<N>`; the CPU's
    /// `records-short bytes=<N>`), typed, so a device that reads the shortage reads this field and
    /// never a figure cut out of the sentence (the 3090's import miss of 2026-11-25: its import
    /// read only a typed shortage as room, the room road's came as a sentence, and the import
    /// answered a miss every turn for 900 s; NVIDIA's reading of this field is its own commit
    /// after this one). **Zero is still a shortage**: one whose bytes spills in flight will cover,
    /// or one that names no figure (the CPU's store refusal), so [`Self::bytes_short`] answers
    /// `Some(0)` for it and a reader takes it as room short by no counted byte. The manager's own
    /// roads build the two from one value ([`Self::room_short`]).
    RoomShort {
        detail: String,
        short: Option<Short>,
        bytes_short: u64,
    },
    /// **A claim the pool can never hold**: more blocks in all than the pool could ever hand out
    /// (AMD's never-holds payload).
    NeverHolds { detail: String },
    /// **An import the card's room cannot place now**: the image's blocks and the bytes the card's
    /// account lacks (AMD's import-room payload).
    ImportShort { blocks: usize, bytes_short: u64 },
    /// **An import waiting for the idle seats' spills in flight**: `landing` blocks are moving to
    /// the host store for an image of `blocks`, and `bytes_short` the bytes the card's account lacks
    /// for the image now, past its free blocks, until they land (AMD `spill_landing:`; zero where
    /// the pool has no extents), so a host reading the device's record reads a room miss.
    Landing {
        landing: usize,
        blocks: usize,
        bytes_short: u64,
    },
    /// **A broken invariant of the engine or the manager** (ADR-0069 2b-A, its review's M2): not the
    /// request's (it never answers "this can never fit") and not the device's loss. The first is a
    /// copy job still pending at a re-cut on a device whose every copy completes at its submission
    /// ([`crate::Jobs::settle_for_recut`]).
    ///
    /// **How it crosses.** The ABI's closed class set has no internal class, so every backend answers
    /// it `INVALID` by name, recorded `OTHER` (AMD `PoolFault`, NVIDIA and the Apple GPU
    /// `NotComputed`, the CPU its `INVALID`): a broken invariant, which the host answers as
    /// `ExecutorRefused` (an HTTP 500) with no fence, no retry and no never-fits reading. **On the CPU
    /// this departs from its convention** that a fault not the request's is `BUSY` recorded `OTHER`
    /// (`piper_voice.rs`): a `BUSY` would be retried, and a broken invariant does not clear by waiting.
    ///
    /// **Its detail never names a code's words** (`tenta_device::plugin::refusal`'s word rules:
    /// "memory", "budget", "does not fit", "exceed", a width, an encoding, a format or a
    /// quantization): NVIDIA's and the Apple GPU's `NotComputed` record their code by the words of the
    /// sentence (`Worded(OTHER)`), and a fault must not record `MEMORY`. Making it structural there
    /// would take a variant of their own in each, not a rule entry.
    Fault { detail: String },
    /// **The block table's own refusal** (a limit it cannot take, a region outside the cache),
    /// carried whole: a backend answers it as the table's, `INVALID`, with the table's payload
    /// (AMD wraps the `CapacityRefusal` itself, which its plugin classifies).
    Table(CapacityRefusal),
}

impl PoolRefusal {
    /// **A room shortage whose sentence ends with its own figure**: `before` is the sentence up to
    /// the figure, and ` bytes_short=<N>` is appended from the value the field carries, so the two
    /// cannot differ.
    #[must_use]
    pub fn room_short(before: fmt::Arguments<'_>, bytes_short: u64, short: Option<Short>) -> Self {
        Self::RoomShort {
            detail: format!("{before} bytes_short={bytes_short}"),
            short,
            bytes_short,
        }
    }

    /// **The bytes a room refusal says the card lacks now**, typed: a step's room, an import's and
    /// an import waiting for spills landing (`Some(0)` where no byte is counted short). `None` for a
    /// refusal that is no shortage.
    #[must_use]
    pub const fn bytes_short(&self) -> Option<u64> {
        match self {
            Self::RoomShort { bytes_short, .. }
            | Self::ImportShort { bytes_short, .. }
            | Self::Landing { bytes_short, .. } => Some(*bytes_short),
            Self::NeverHolds { .. } | Self::Fault { .. } | Self::Table(_) => None,
        }
    }
}

impl fmt::Display for PoolRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RoomShort { detail, .. }
            | Self::NeverHolds { detail }
            | Self::Fault { detail } => formatter.write_str(detail),
            Self::Table(refusal) => refusal.fmt(formatter),
            Self::ImportShort {
                blocks,
                bytes_short,
            } => write!(
                formatter,
                "the card cannot place an image of {blocks} blocks now beside its other workspaces \
                 bytes_short={bytes_short}"
            ),
            Self::Landing {
                landing,
                blocks,
                bytes_short,
            } => write!(
                formatter,
                "spill_landing: {landing} blocks of idle seats are moving to the host store for an \
                 image of {blocks} blocks bytes_short={bytes_short}"
            ),
        }
    }
}

impl std::error::Error for PoolRefusal {}

#[cfg(test)]
mod tests {
    use super::PoolRefusal;

    /// **Each refusal's sentence is AMD's, word for word**: the texts the group 39 records carry
    /// (the backend's own test holds them to the functions that build them today).
    ///
    /// **Mutation caught:** a reworded sentence, a figure swapped, or a detail decorated.
    #[test]
    fn each_refusal_answers_its_sentence() {
        let detail = "pool_room_short: seat 3's step needs 4 blocks".to_owned();
        assert_eq!(
            PoolRefusal::RoomShort {
                detail: detail.clone(),
                short: None,
                bytes_short: 0,
            }
            .to_string(),
            detail
        );
        // the shortfall it carries changes no word of the sentence
        assert_eq!(
            PoolRefusal::RoomShort {
                detail: detail.clone(),
                short: Some(crate::Short::Ledger(tenta_cache::one_budget::Shortfall {
                    asked: 4096,
                    free: 12,
                    why: tenta_cache::one_budget::ShortOf::Cap,
                })),
                bytes_short: 0,
            }
            .to_string(),
            detail
        );
        assert_eq!(
            PoolRefusal::NeverHolds {
                detail: detail.clone()
            }
            .to_string(),
            detail
        );
        assert_eq!(
            PoolRefusal::Fault {
                detail: detail.clone()
            }
            .to_string(),
            detail
        );
        assert_eq!(
            PoolRefusal::ImportShort {
                blocks: 14_080,
                bytes_short: 4096
            }
            .to_string(),
            "the card cannot place an image of 14080 blocks now beside its other workspaces \
             bytes_short=4096"
        );
        assert_eq!(
            PoolRefusal::Landing {
                landing: 64,
                blocks: 900,
                bytes_short: 2048
            }
            .to_string(),
            "spill_landing: 64 blocks of idle seats are moving to the host store for an image of \
             900 blocks bytes_short=2048"
        );
    }

    /// **A room shortage carries the figure its sentence ends with, typed** (the 3090's import
    /// miss of 2026-11-25): the manager's roads build both from one value, and every shortage
    /// answers its bytes through one accessor, a refusal that is no shortage none.
    ///
    /// **Mutation caught:** the field filled with zero, the figure left out of the sentence, or
    /// one of the three shortages dropped from the accessor.
    #[test]
    fn a_room_shortage_carries_its_sentences_figure_typed() {
        let short = PoolRefusal::room_short(
            format_args!("pool_room_short: seat 0's step needs 480 blocks landing=0"),
            536_870_912,
            None,
        );
        assert_eq!(
            short.to_string(),
            "pool_room_short: seat 0's step needs 480 blocks landing=0 bytes_short=536870912"
        );
        assert_eq!(short.bytes_short(), Some(536_870_912));
        assert_eq!(
            PoolRefusal::ImportShort {
                blocks: 8,
                bytes_short: 4096
            }
            .bytes_short(),
            Some(4096)
        );
        assert_eq!(
            PoolRefusal::Landing {
                landing: 2,
                blocks: 8,
                bytes_short: 2048
            }
            .bytes_short(),
            Some(2048)
        );
        for none in [
            PoolRefusal::NeverHolds {
                detail: String::new(),
            },
            PoolRefusal::Fault {
                detail: String::new(),
            },
        ] {
            assert_eq!(none.bytes_short(), None);
        }
        // the manager's four roads build their shortage through the one constructor
        for (road, source) in [
            ("seat_pool", include_str!("seat_pool.rs")),
            ("room_road", include_str!("room_road.rs")),
            ("deep_roads", include_str!("deep_roads.rs")),
            ("write_roads", include_str!("write_roads.rs")),
        ] {
            assert!(source.contains("PoolRefusal::room_short("), "{road}");
            assert!(!source.contains("PoolRefusal::RoomShort {"), "{road}");
        }
    }
}
