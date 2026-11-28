// =============================================================================
// File: negotiation.rs
// Description: What a plugin may negotiate: static patterns, by full identity. What it may not:
//              a dynamic instance, or a profile the host never allowlisted.
// Example: allowlist.admit(&offer)?
// =============================================================================

//! Chapter 34 draws a line that is easy to lose: *patterns* are negotiated, *instances* are request
//! data. A pattern is a versioned, immutable thing with a body hash — the host can allowlist it,
//! two nodes can agree they mean the same thing, and an artifact can be signed against it. An
//! instance is produced per request and validated against a pattern.
//!
//! A plugin that negotiates an instance is negotiating with itself: the host cannot allowlist an
//! identity that did not exist when the allowlist was written, so admitting one means admitting
//! whatever the plugin makes up next. So it is refused, and the refusal is at negotiation rather
//! than at use, for the same reason the registry's refusals are.
//!
//! Identity is all of it. Two profiles agreeing on name and version and differing in body hash are
//! two profiles; this tree's recurring defect is a reference by name that lets a body change
//! underneath it, and the comparison here is written field by field so that adding a field to
//! [`crate::plugin::repr::ProfileRefRepr`] without comparing it does not silently pass.

use crate::plugin::error::{PluginRefusal, PluginResult, ProfileIdentityField};
use crate::plugin::repr::{ContentHashRepr, ProfileRefRepr};

/// What a plugin offers for negotiation.
///
/// `instance_id` is on the wire deliberately. The rule is not "there is no way to send one" — a
/// plugin can always put a number in a field — it is "sending one is refused, by name, at
/// negotiation". A shape with nowhere to put it would move the same mistake into `body_hash`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct NegotiationOfferRepr {
    pub struct_size: usize,
    pub pattern: ProfileRefRepr,
    pub body: ContentHashRepr,
    /// Zero when the offer is a pattern, which is the only legal value.
    pub instance_id: u64,
}

/// One profile the host allows, in full.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllowlistedProfile {
    pattern: ProfileRefRepr,
    body: ContentHashRepr,
}

impl AllowlistedProfile {
    #[must_use]
    pub const fn new(pattern: ProfileRefRepr, body: ContentHashRepr) -> Self {
        Self { pattern, body }
    }

    #[must_use]
    pub const fn pattern(&self) -> &ProfileRefRepr {
        &self.pattern
    }

    #[must_use]
    pub const fn body(&self) -> &ContentHashRepr {
        &self.body
    }
}

/// The profiles this host will negotiate, and the only thing that decides.
#[derive(Clone, Debug, Default)]
pub struct ProfileAllowlist {
    profiles: Vec<AllowlistedProfile>,
}

impl ProfileAllowlist {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            profiles: Vec::new(),
        }
    }

    pub fn allow(&mut self, profile: AllowlistedProfile) {
        self.profiles.push(profile);
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.profiles.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }

    /// Admits an offer, or names exactly what about it was not allowlisted.
    ///
    /// Matching is by name first because that is what makes the refusal useful: an offer whose name
    /// nobody allowlisted is a different problem from one whose name is known and whose body has
    /// moved, and a caller that gets one refusal for both cannot tell a misconfiguration from a
    /// tampered plugin.
    pub fn admit(&self, offer: &NegotiationOfferRepr) -> PluginResult<AllowlistedProfile> {
        if offer.instance_id != 0 {
            return Err(PluginRefusal::DynamicInstanceIdInNegotiation);
        }
        let offered_name = offer.pattern.name()?;
        for candidate in &self.profiles {
            if candidate.pattern.name()? != offered_name {
                continue;
            }
            // The name matches. From here every difference is an identity mismatch and is named,
            // one field at a time.
            if candidate.pattern.version != offer.pattern.version {
                return Err(PluginRefusal::ProfileIdentityMismatch {
                    field: ProfileIdentityField::Version,
                });
            }
            if candidate.pattern.body_hash != offer.pattern.body_hash {
                return Err(PluginRefusal::ProfileIdentityMismatch {
                    field: ProfileIdentityField::BodyHash,
                });
            }
            if candidate.pattern.schema_ref != offer.pattern.schema_ref {
                return Err(PluginRefusal::ProfileIdentityMismatch {
                    field: ProfileIdentityField::SchemaRef,
                });
            }
            if candidate.body != offer.body {
                return Err(PluginRefusal::ProfileIdentityMismatch {
                    field: ProfileIdentityField::Body,
                });
            }
            return Ok(*candidate);
        }
        Err(PluginRefusal::ProfileNotAllowlisted)
    }
}
