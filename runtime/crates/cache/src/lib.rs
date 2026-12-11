// =============================================================================
// File: lib.rs
// Description: The cache runtime: how big a cache is, what a key depends on, whose cache it is, and
//              what a prefix node may hold.
// Example: let position = geometry.position(31_999)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! Chapter 18 describes one runtime holding several unrelated things — key/value state, token
//! prefixes, compiled graphs, kernel modules, autotuning results, grammars — and the useful part of
//! the chapter is what it refuses to do with them. There is no global fingerprint. Each class has
//! its own key with its own dependencies, so a change to one thing invalidates what depends on it
//! and nothing else.
//!
//! ## Why the capacity descriptor is the first module
//!
//! The number of positions a key/value cache holds used to live twice: as a constant, and as a
//! literal at a call site that had its own bound check. They drifted, the check admitted positions
//! the buffers did not have, and a long prompt wrote past every layer's cache into the next layer's.
//! It surfaced as a page fault above thirty-one thousand positions.
//!
//! [`capacity`] is the answer, and it is deliberately the one module of this crate with no
//! dependencies at all. The execution path — `backends/amd` and `tools/tenta` — takes this crate
//! with `default-features = false` and gets the descriptor, the typed position and the refusal,
//! without linking a state runtime it does not need. There is one source of the capacity, one copy
//! of the offset arithmetic, and a position that cannot be built from a raw index outside the
//! descriptor that validates it.
//!
//! ## The rest
//!
//! [`class`] and [`key`] are the seven spaces and the dependencies each one's key may name.
//! [`namespace`] is whose cache an entry is in, and the one policy under which anything crosses:
//! [`namespace::authorize`] is that rule, written once and applied by both readers, and an
//! [`namespace::Admission`] is bound to the one key it was granted for.
//! [`block_radix`] is the serving road's prefix tree (ADR-0052): a radix over whole blocks of
//! token identifiers whose nodes name the backend prefix handles holding them, `std` only like
//! [`capacity`]. [`radix`] is the State Runtime's prefix ledger, holding logical state references and forking through the global
//! State Runtime. Its [`radix::RadixCache::lookup`] is the only way to find a prefix by what it
//! holds, and it authorises before it reads the tree; its [`radix::NodeObservation`] is the
//! generation compare a stale holder loses when it tries to remove or replace a node. [`entry`] is an entry on a medium. [`contiguous`] is the explicit gather, copy and
//! bind for backends that need a dense image, with the cost that decides whether the placement is
//! worth having.
//!
//! ## Two type rules, each with a compilation that must fail
//!
//! A position cannot be assembled from a raw index. The fields are private and there is no
//! constructor beside [`capacity::CacheGeometry::position`]:
//!
//! ```compile_fail
//! use tenta_cache::capacity::CachePosition;
//!
//! fn forge() -> CachePosition {
//!     CachePosition { index: 32_768, geometry: 0 }
//! }
//! ```
//!
//! And a validated position cannot be taken apart into one either, so a caller cannot round-trip
//! around the check:
//!
//! ```compile_fail
//! use tenta_cache::capacity::CachePosition;
//!
//! fn unwrap(position: CachePosition) -> usize {
//!     position.index
//! }
//! ```
//!
//! ## What this crate does not own
//!
//! Identity, versioning, publication and fork of logical state are `TF-P02-012`'s: [`radix`] calls
//! [`tenta_state::runtime::StateRuntime`] and never builds a handle or publishes a version.
//! Replicas, tiers, WAL and encryption are `TF-P02-014`'s: [`entry`] writes through that crate's
//! [`tenta_state::tiering::persistent::BlockStore`]. Encodings and lineage are `TF-P02-013`'s and
//! enter a key as digests this crate does not interpret.

pub mod block_radix;
pub mod capacity;
pub mod device_ledger;
pub mod kv_extents;
pub mod kv_table;
pub mod kv_use;
pub mod one_budget;
pub mod sliced;

#[cfg(feature = "runtime")]
mod canonical;
#[cfg(feature = "runtime")]
pub mod class;
#[cfg(feature = "runtime")]
pub mod contiguous;
#[cfg(feature = "runtime")]
pub mod entry;
#[cfg(feature = "runtime")]
pub mod error;
#[cfg(feature = "runtime")]
pub mod key;
#[cfg(feature = "runtime")]
pub mod namespace;
#[cfg(feature = "runtime")]
pub mod radix;

#[cfg(all(test, feature = "runtime"))]
mod tests;

pub use block_radix::{BlockRadix, BlockRadixHit, BlockRadixRefusal, ChainWeighing};
pub use capacity::{
    BlockTable, BlocksPast, CacheGeometry, CachePosition, CacheRegion, CapacityRefusal,
    CapacityResult, GeometryField, PlannedFill, PlannedShift, PlannedSpill, Renumbered, Shifted,
    ShiftedBlock, Spilled, SpilledBlock, WritesBelow,
};
pub use sliced::{SlicedRows, SlicedTable};

#[cfg(feature = "runtime")]
pub use class::{CacheClass, KeyDependency};
#[cfg(feature = "runtime")]
pub use contiguous::{BlockGather, BoundContiguous, ContiguousImage, MaterializationCost};
#[cfg(feature = "runtime")]
pub use entry::{CACHE_ENTRY_SCHEMA_VERSION, CacheEntry, EntryStore};
#[cfg(feature = "runtime")]
pub use error::{CacheRefusal, CacheResult};
#[cfg(feature = "runtime")]
pub use key::{CACHE_KEY_SCHEMA_VERSION, CacheKey, CacheKeyBuilder};
#[cfg(feature = "runtime")]
pub use namespace::{
    Admission, CacheNamespace, NamespacedCache, ResponseAlignment, SharingPolicy, authorize,
};
#[cfg(feature = "runtime")]
pub use radix::{
    EntryHold, NodeObservation, PrefixBlockId, PrefixLookup, PrefixNode, PrefixNodeId, RadixCache,
};
