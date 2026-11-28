// =============================================================================
// File: encoding.rs
// Description: Admits the cache encoding a run holds against the state encoding profiles that describe it, so a name a board executes is also a contract something signed for.
// Example: admit_cache_encoding("int4", "fp8-e4m3")?
// =============================================================================

//! **Where the capability half of the catalogue meets the contract half.**
//!
//! A backend carries the names and what each one means on its board; `tenta-state` carries the
//! profiles — the storage format's registry entry, the calibration mode, the error contract and a
//! body hash that makes "the same profile" checkable. The two do not know about each other, and
//! that is deliberate: an execution crate that reached the state crate at run time would be the
//! conduit `E139` forbids.
//!
//! This is the joint. A caller asks the board what pair it is running and asks this to admit it.
//! Neither side reads the other's list; both resolve their formats through
//! `tenta_quant::NumericRegistry`, which is what stops a second spelling of `fp8` appearing on one
//! side of the boundary.
//!
//! **Admitting is not selecting.** Nothing here changes what runs. What it changes is whether a run
//! that holds a lossy cache can say what that cache promises — and a name for which nothing was ever
//! written down is refused here rather than executed in silence.

use tenta_quant::NumericRegistry;
use tenta_state::encoding::resident::ResidentEncodings;

/// What one admitted pair of streams promises.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheEncodingContract {
    /// The profile the key stream is written against, and its version.
    pub key_profile: String,
    pub key_version: u32,
    /// The same for the value stream.
    pub value_profile: String,
    pub value_version: u32,
    /// Parts per million of relative error the two profiles promise a step, added.
    pub step_budget_ppm: u64,
    /// The limit the pair may accumulate to, taken as the larger of the two.
    pub limit_ppm: u64,
    /// Whether either stream is lossy at all.
    pub lossy: bool,
}

/// **Admits a pair by the names the board runs it under.**
///
/// The refusal is a string rather than a typed error because every caller of this prints it: a
/// contract nobody wrote for a cache somebody is about to fill is not a condition a program
/// recovers from, it is one an operator reads.
pub fn admit_cache_encoding(keys: &str, values: &str) -> Result<CacheEncodingContract, String> {
    let numerics = NumericRegistry::with_standard_formats()
        .map_err(|error| format!("the standard numeric formats do not load: {error:?}"))?;
    let held = ResidentEncodings::build(&numerics)
        .map_err(|error| format!("the resident encoding profiles do not build: {error:?}"))?;
    let (key, value) = held.resolve(keys, values).map_err(|error| {
        format!(
            "no state encoding profile describes {keys}/{values}, so a cache in it would promise \
             nothing: {error:?}"
        )
    })?;
    let budget = |profile: &tenta_state::encoding::profile::StateEncodingProfile| {
        profile.error_contract().map_or((0, 0), |contract| {
            (
                contract.step_budget().parts_per_million(),
                contract.limit().parts_per_million(),
            )
        })
    };
    let (key_step, key_limit) = budget(key);
    let (value_step, value_limit) = budget(value);
    Ok(CacheEncodingContract {
        key_profile: key.reference().name().to_owned(),
        key_version: key.reference().version(),
        value_profile: value.reference().name().to_owned(),
        value_version: value.reference().version(),
        step_budget_ppm: key_step.saturating_add(value_step),
        limit_ppm: key_limit.max(value_limit),
        lossy: key_limit != 0 || value_limit != 0,
    })
}
