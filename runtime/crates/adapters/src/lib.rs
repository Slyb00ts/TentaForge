// =============================================================================
// File: lib.rs
// Description: Adapters as per-request nodes of a signed bundle: fingerprinted by weights, scaling,
//              target modules and composition order, leased rather than shared, and unloaded only
//              when nothing is reading them.
// Example: let lease = cache.lease(&component)?;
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

//! Chapter 26 is short and this crate is what it says:
//!
//! > Adapters are a per-request resource, with hot load/unload, cache, placement and snapshot
//! > isolation. A batch may contain different adapter sets, provided the chosen kernel declares
//! > support for grouped/fused execution. ... The adapter fingerprint covers the weights, scaling,
//! > composition order and target modules. Unload does not remove data that has active leases.
//!
//! The risk this card's own notes name first is treating an adapter as a file loaded beside a
//! model, "because that is what most runtimes do and it is more convenient". So there is no such path here.
//! [`AdapterCache::load`] takes an [`ActivatedBundle`](tenta_model_runtime::ActivatedBundle) —
//! which can only be obtained by verifying a signed envelope — and refuses a descriptor that is not
//! a node of that bundle's DAG, that does not hold the adapter role, that the signature never
//! connected to the target, or whose weights are not the ones the signature covers. Four separate
//! refusals, four separate tests, and none of them can be reached around because there is no second
//! constructor.
//!
//! ## What is here and what belongs to another card
//!
//! Kernels that fuse the base matrix multiply with the adapter delta belong to the kernel cards;
//! this crate only reads a kernel's declaration. The scheduler's decision about which requests to
//! put in one batch belongs to `TF-P02-020`; this crate only answers whether a given batch is
//! admissible, in [`admit_batch`].

pub mod adapter;
pub mod batch;
pub mod cache;
pub mod error;

#[cfg(test)]
mod tests;

pub use adapter::{
    ADAPTER_ROLE_NAME, ADAPTER_ROLE_VERSION, AdapterComposition, AdapterDescriptor,
    AdapterFingerprint, AdapterScaling, adapter_role, adapter_role_id, adapter_role_rule,
    register_adapter_role,
};
pub use batch::{BatchAdapterGrouping, KernelAdapterExecution, admit_batch};
pub use cache::{
    AdapterCache, AdapterLease, AdapterLeaseId, AdapterPayload, AdapterPlacement,
    AdapterWeightSource, MAX_ADAPTER_BYTES, UnloadOutcome, adapter_weights_hash,
};
pub use error::{AdapterRefusal, AdapterResidencyState, AdapterResult};
