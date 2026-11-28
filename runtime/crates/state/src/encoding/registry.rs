// =============================================================================
// File: registry.rs
// Description: The content-addressed profile registry: one name, one version, one body — and a
//              second one under the same name is a conflict rather than an update.
// Example: registry.resolve(&reference)?
// =============================================================================

use crate::encoding::profile::{ProfileField, StateEncodingProfile, StateEncodingProfileRef};
use crate::encoding::schema::{StateEncodingSchema, StateEncodingSchemaRef};
use crate::error::{StateRefusal, StateResult};
use std::collections::BTreeMap;
use tenta_quant::{NumericRegistry, RegisteredSemanticId, SemanticKind};

/// Every schema and profile this process knows.
///
/// Content-addressed: an entry is filed under its name *and* version, and registering a second body
/// under one of those is [`StateRefusal::ProfileConflict`] naming the field that differs. Chapter
/// 17.3 asks for exactly that — the same identifier with another version or hash is a conflict, not
/// an update in place — because an update in place is how a signed manifest starts describing
/// something else.
#[derive(Clone, Debug, Default)]
pub struct StateEncodingProfileRegistry {
    schemas: BTreeMap<(String, u32), StateEncodingSchema>,
    profiles: BTreeMap<(String, u32), StateEncodingProfile>,
}

impl StateEncodingProfileRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a schema, refusing a second body under one name and version.
    pub fn register_schema(&mut self, schema: StateEncodingSchema) -> StateResult<()> {
        let key = (
            schema.reference().name().to_owned(),
            schema.reference().version(),
        );
        if let Some(existing) = self.schemas.get(&key) {
            if existing.reference().hash() != schema.reference().hash() {
                return Err(StateRefusal::ProfileConflict {
                    name: schema.reference().name().to_owned(),
                    field: ProfileField::SchemaHash,
                });
            }
            if existing != &schema {
                return Err(StateRefusal::ProfileConflict {
                    name: schema.reference().name().to_owned(),
                    field: ProfileField::Body,
                });
            }
            return Ok(());
        }
        self.schemas.insert(key, schema);
        Ok(())
    }

    /// The schema behind a reference, or a refusal.
    pub fn schema(&self, reference: &StateEncodingSchemaRef) -> StateResult<&StateEncodingSchema> {
        let schema = self
            .schemas
            .get(&(reference.name().to_owned(), reference.version()))
            .ok_or_else(|| StateRefusal::ProfileNotFound {
                name: reference.name().to_owned(),
            })?;
        if schema.reference().hash() != reference.hash() {
            return Err(StateRefusal::ProfileConflict {
                name: reference.name().to_owned(),
                field: ProfileField::SchemaHash,
            });
        }
        Ok(schema)
    }

    /// Registers a profile.
    ///
    /// Three checks before anything is stored: the declared body hash is the hash of the body, the
    /// algorithm — if there is one — resolves in the numeric registry as an algorithmic semantic,
    /// and no other body is already registered under this name and version. The second is the one
    /// chapter 17.3 is emphatic about: a name is not a capability, and an algorithmic profile whose
    /// registry entry is missing or of another version is refused *before planning*.
    pub fn register_profile(
        &mut self,
        profile: StateEncodingProfile,
        numerics: &NumericRegistry,
    ) -> StateResult<()> {
        profile.admit_body_hash()?;
        if let Some(algorithm) = profile.algorithm() {
            Self::admit_algorithm(algorithm, numerics)?;
        }
        let key = (
            profile.reference().name().to_owned(),
            profile.reference().version(),
        );
        if let Some(existing) = self.profiles.get(&key) {
            if existing.reference().body_hash() != profile.reference().body_hash() {
                return Err(StateRefusal::ProfileConflict {
                    name: profile.reference().name().to_owned(),
                    field: ProfileField::BodyHash,
                });
            }
            if existing != &profile {
                return Err(StateRefusal::ProfileConflict {
                    name: profile.reference().name().to_owned(),
                    field: ProfileField::Body,
                });
            }
            return Ok(());
        }
        self.profiles.insert(key, profile);
        Ok(())
    }

    /// The profile behind a reference.
    ///
    /// The digest is a bucket and never a proof: after the name-and-version hit the *whole*
    /// reference is compared — version, body hash, schema name, schema version, schema hash — and a
    /// mismatch names the field. A lookup that stopped at the hash would be a lookup that trusts a
    /// number produced by whoever wrote the reference.
    pub fn resolve(
        &self,
        reference: &StateEncodingProfileRef,
    ) -> StateResult<&StateEncodingProfile> {
        let profile = self
            .profiles
            .get(&(reference.name().to_owned(), reference.version()))
            .ok_or_else(|| StateRefusal::ProfileNotFound {
                name: reference.name().to_owned(),
            })?;
        profile.reference().matches(reference)?;
        // And the body behind that hash is the body: the registry verified it at registration, so
        // this comparison is against something checked rather than against a claim.
        profile.admit_body_hash()?;
        Ok(profile)
    }

    /// Whether a name and version are registered at all, for a diagnostic that has to say so.
    #[must_use]
    pub fn contains(&self, name: &str, version: u32) -> bool {
        self.profiles.contains_key(&(name.to_owned(), version))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.profiles.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }

    /// Refuses an algorithm that is not a registered algorithmic semantic.
    ///
    /// KIVI, KVQuant and TurboQuant reach the runtime through this and nowhere else. There is no
    /// enum in this crate with an arm for one, and the refusal happens before a plan exists.
    fn admit_algorithm(
        algorithm: &RegisteredSemanticId,
        numerics: &NumericRegistry,
    ) -> StateResult<()> {
        let entry =
            numerics
                .resolve(algorithm)
                .map_err(|_| StateRefusal::UnregisteredAlgorithm {
                    name: algorithm.name().as_str().to_owned(),
                    version: algorithm.version().get(),
                })?;
        if entry.body().kind() != SemanticKind::Algorithmic {
            return Err(StateRefusal::UnregisteredAlgorithm {
                name: algorithm.name().as_str().to_owned(),
                version: algorithm.version().get(),
            });
        }
        Ok(())
    }
}
