// =============================================================================
// File: resident.rs
// Description: The state encoding profiles this runtime's resident key/value cache is written against, and the registry a caller resolves a catalogue name through before a backend is ever told one.
// Example: ResidentEncodings::build()?.resolve("int4", "fp8-e4m3")?
// =============================================================================

//! **The contract half of the catalogue.**
//!
//! A backend carries the *names* — `fp16`, `int4`, `fp8-e4m3` — and what each one means on its
//! board. That is a capability, and it is where it belongs: an execution crate that depended on
//! this one at run time would be a conduit the workspace's own rule forbids.
//!
//! What a name does not carry is a **contract**: which numeric registry entry the storage is, what
//! the transformation promises, whether it is calibrated, and a body hash that makes "the same
//! profile" checkable rather than assertable. That is this file. A caller resolves the pair it was
//! asked for here, gets two profiles or a refusal, and only then hands the backend the name.
//!
//! **A stream is a profile, and the two streams are two of them.** Chapter 8 makes the selectors
//! independent — a key and a value over the same tokens may be encoded differently — and this card
//! is that premise made real: `int4/fp8-e4m3` is not one encoding but a pair, and a pair is what
//! this registry answers.
//!
//! **Every lossy profile carries an error contract, and the numbers in it are measured.** The
//! budgets below are `TF-P02-067`'s own quality profile, in parts per million of relative error on
//! the negative log-likelihood a model assigns a sequence it did not choose — not a placeholder and
//! not a guess. A profile with no contract is refused at construction by
//! [`StateEncodingProfile::new`], which is what stops a lossy format promising nothing.

use crate::canonical::CanonicalWriter;
use crate::encoding::error_contract::{ErrorBudget, ErrorUnit, StateErrorContract};
use crate::encoding::instance::StateCalibrationMode;
use crate::encoding::profile::{PositionalStage, StateEncodingProfile, StateEncodingProfileRef};
use crate::encoding::registry::StateEncodingProfileRegistry;
use crate::encoding::schema::{
    CodeKind, SelectorKind, StateEncodingSchema, StateEncodingSchemaRef,
};
use crate::error::{StateRefusal, StateResult};
use std::collections::BTreeMap;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_memory::StateBackingRule;
use tenta_quant::NumericRegistry;

/// The schema every resident cache profile is written against, and its version.
pub const RESIDENT_SCHEMA: &str = "resident-kv-cache";
pub const RESIDENT_SCHEMA_VERSION: u32 = 1;

/// The version every profile in this file carries. One number, because they were written together
/// and a caller that resolves one resolves all of them.
pub const RESIDENT_PROFILE_VERSION: u32 = 1;

/// One entry: which stream, which storage format the numeric registry knows it by, and the profile
/// name a caller resolves it under.
///
/// Public because it is the declared catalogue: a reader that wants to know what this runtime holds
/// profiles for, and what each one promises, reads this rather than a listing built somewhere else.
pub struct Entry {
    /// The profile name, which is the stream and the format together.
    pub profile: &'static str,
    /// The numeric registry's alias for the storage format.
    pub storage: &'static str,
    /// Parts per million of relative error one step of this encoding promises, and the limit it may
    /// accumulate to. Zero and zero for a format that loses nothing.
    pub step: u64,
    pub limit: u64,
    /// Why these numbers are these numbers.
    pub measured: &'static str,
}

/// **The profiles of the key stream**, one a format.
pub const KEYS: [Entry; 3] = [
    Entry {
        profile: "resident-key-fp16",
        storage: "fp16",
        step: 0,
        limit: 0,
        measured: "the format every accepted kernel of this tree reads; it is the reference the \
                   others are measured against and loses nothing against itself",
    },
    Entry {
        profile: "resident-key-int4-block32",
        storage: "int4",
        step: 26_000,
        limit: 160_000,
        measured: "evidence/TF-P02-067/quality-profile-of-a-narrow-cache.md: four bits an element under \
                   a half-precision scale a block of thirty-two cost between +2.5% and +15.2% of \
                   the negative log-likelihood across four measurements on two corpora, and the \
                   step budget is the smallest of them",
    },
    Entry {
        profile: "resident-key-fp8-e4m3",
        storage: "fp8-e4m3",
        step: 0,
        limit: 160_000,
        measured: "TF-P02-095 S14, a lossy prototype the AMD hybrid engine runs only when asked \
                   (default off): one byte an element under a single-precision scale a position \
                   and key head. No negative log-likelihood was measured for it, so no step budget \
                   is claimed and the limit is the narrow pair's; its token agreement with the \
                   exact cache is evidence/TF-P02-095/s14-fp8/README.md",
    },
];

/// **The profiles of the value stream.**
pub const VALUES: [Entry; 2] = [
    Entry {
        profile: "resident-value-fp16",
        storage: "fp16",
        step: 0,
        limit: 0,
        measured: "the reference, as above",
    },
    Entry {
        profile: "resident-value-fp8-e4m3",
        storage: "fp8-e4m3",
        step: 0,
        limit: 160_000,
        measured: "evidence/TF-P02-067/quality-profile-of-a-narrow-cache.md: five measurements put the \
                   value stream's own cost at noise around zero — it changed sign across corpora — \
                   so the step budget is zero and the limit is the pair's, which the key stream \
                   spends",
    },
];

/// **The resident cache's profiles, registered and resolvable.**
pub struct ResidentEncodings {
    registry: StateEncodingProfileRegistry,
    schema: StateEncodingSchema,
    /// The references the registration produced, so a lookup carries the body hash it was filed
    /// under rather than recomputing one and hoping the two agree.
    references: BTreeMap<&'static str, StateEncodingProfileRef>,
}

impl ResidentEncodings {
    /// Builds the schema and every profile, and registers them.
    ///
    /// The numeric registry is the caller's, so a process that has extended it keeps its extensions:
    /// a storage alias is resolved through whatever registry the caller admitted, never through a
    /// second one built here.
    pub fn build(numerics: &NumericRegistry) -> StateResult<Self> {
        let schema = Self::build_schema()?;
        let mut registry = StateEncodingProfileRegistry::new();
        registry.register_schema(schema.clone())?;
        let mut references = BTreeMap::new();
        for entry in KEYS.iter().chain(VALUES.iter()) {
            let profile = Self::profile(entry, &schema, numerics)?;
            references.insert(entry.profile, profile.reference().clone());
            registry.register_profile(profile, numerics)?;
        }
        Ok(Self {
            registry,
            schema,
            references,
        })
    }

    /// The profiles for one catalogue pair, named as the numeric registry names the two formats.
    ///
    /// A name this runtime holds no profile for is a refusal and never a fallback: answering a
    /// request for one encoding with another is the failure the whole card refuses.
    pub fn resolve(
        &self,
        keys: &str,
        values: &str,
    ) -> StateResult<(&StateEncodingProfile, &StateEncodingProfile)> {
        let key = Self::entry(&KEYS, keys)?;
        let value = Self::entry(&VALUES, values)?;
        Ok((self.profile_named(key)?, self.profile_named(value)?))
    }

    /// The schema the profiles are written against, for a caller that reports it.
    #[must_use]
    pub const fn schema(&self) -> &StateEncodingSchema {
        &self.schema
    }

    /// How many profiles this runtime registered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.registry.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.registry.is_empty()
    }

    fn entry(entries: &'static [Entry], storage: &str) -> StateResult<&'static Entry> {
        entries
            .iter()
            .find(|entry| entry.storage == storage)
            .ok_or_else(|| StateRefusal::ProfileNotFound {
                name: storage.to_owned(),
            })
    }

    /// **The lookup goes through the registry and not through the map.** The map holds the
    /// reference the registration filed, and the registry compares the whole of it — version, body
    /// hash, schema name, schema version, schema hash — and then checks the body behind that hash
    /// is the body. A lookup that stopped at the map would trust a number this file wrote.
    pub fn profile_named(&self, entry: &Entry) -> StateResult<&StateEncodingProfile> {
        let reference =
            self.references
                .get(entry.profile)
                .ok_or_else(|| StateRefusal::ProfileNotFound {
                    name: entry.profile.to_owned(),
                })?;
        self.registry.resolve(reference)
    }

    fn build_schema() -> StateResult<StateEncodingSchema> {
        StateEncodingSchema::new(
            StateEncodingSchemaRef::new(
                RESIDENT_SCHEMA,
                RESIDENT_SCHEMA_VERSION,
                Self::hash("resident-kv-cache-body")?,
            )?,
            // Half precision is an IEEE float and the packed key is an integer under a block scale.
            // Nothing here is microscaled or algorithmic: `nvfp4` is tier storage on this board and
            // no algorithmic entry has a reader, so admitting either code would let a profile be
            // written that no kernel could execute.
            vec![CodeKind::IeeeFloat, CodeKind::Integer],
            SelectorKind::ALL.to_vec(),
            Self::hash("resident-parameter-schema")?,
            Self::hash("resident-instance-manifest-schema")?,
        )
    }

    fn profile(
        entry: &Entry,
        schema: &StateEncodingSchema,
        numerics: &NumericRegistry,
    ) -> StateResult<StateEncodingProfile> {
        let build = |reference: StateEncodingProfileRef| -> StateResult<StateEncodingProfile> {
            StateEncodingProfile::new(
                reference,
                schema,
                tenta_quant::standard_alias(numerics, entry.storage).map_err(|_| {
                    StateRefusal::ProfileNotFound {
                        name: entry.storage.to_owned(),
                    }
                })?,
                numerics,
                None,
                Self::hash(entry.profile)?,
                // The cache holds the key after its rotary turn, which is what every reader of this
                // tree reads and what the append writes.
                PositionalStage::AfterPositional,
                None,
                Vec::new(),
                StateCalibrationMode::Static,
                Self::contract(entry)?,
                StateBackingRule::Recompute {
                    descriptor: Self::hash("recompute-from-the-prompt")?,
                    deterministic: true,
                },
            )
        };
        // A body hash cannot be known before the body exists, so the profile is built once with a
        // placeholder, digested, and built again with the digest it produced.
        let draft = build(StateEncodingProfileRef::new(
            entry.profile,
            RESIDENT_PROFILE_VERSION,
            Self::hash("placeholder")?,
            schema.reference().clone(),
        )?)?;
        build(StateEncodingProfileRef::new(
            entry.profile,
            RESIDENT_PROFILE_VERSION,
            draft.body_digest()?,
            schema.reference().clone(),
        )?)
    }

    fn contract(entry: &Entry) -> StateResult<Option<StateErrorContract>> {
        if entry.limit == 0 {
            return Ok(None);
        }
        Ok(Some(StateErrorContract::opening(
            crate::encoding::error_contract::StateErrorContractId::new(u64::from(
                Self::identifier(entry.profile),
            ))?,
            ErrorBudget::new(ErrorUnit::RelativeError, entry.step),
            ErrorBudget::new(ErrorUnit::RelativeError, entry.limit),
            None,
        )?))
    }

    /// A stable small identifier for a contract, derived from the profile name so two profiles
    /// cannot share one by accident.
    pub fn identifier(name: &str) -> u32 {
        let mut value = 2_166_136_261u32;
        for byte in name.bytes() {
            value ^= u32::from(byte);
            value = value.wrapping_mul(16_777_619);
        }
        value | 1
    }

    /// **Fallible, because a hash of a fixed label is still a hash of something.** The schema name
    /// and the writer both refuse, and a `.expect` here would be this file asserting that its own
    /// constants are well formed rather than checking it.
    fn hash(label: &str) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text(label);
        let schema = SchemaId::new(RESIDENT_SCHEMA, RESIDENT_SCHEMA_VERSION)
            .map_err(|_| StateRefusal::MalformedSemanticName)?;
        writer
            .hash(schema)
            .map_err(|_| StateRefusal::MalformedSemanticName)
    }
}
