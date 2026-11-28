// =============================================================================
// File: identity.rs
// Description: The three levels of device identity: the hardware, the kind of path that reaches
//              it, and the ephemeral instance of that path in this process.
// Example: AdapterPathId::new(hardware, AdapterPathKind::new("native-amdxdna", 1)?, instance)
// =============================================================================

use crate::error::{DeviceError, DeviceResult};
use std::fmt;
use std::num::NonZeroU64;
use tenta_core_types::{
    CapabilityId, CoreError, IdentityKind, PhysicalDeviceId, Unsupported, UnsupportedReason,
    UnsupportedSubject,
};

/// A durable, versioned name for a *kind* of path to hardware — `native-amdxdna`, `external-xrt`.
///
/// This is the only device-path identity that may appear in a manifest or a compatibility key. It
/// names a contract (which UAPI, which loader, which artifact ABI), not a thing that exists right
/// now, which is exactly what a portable artifact is allowed to require.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AdapterPathKind {
    name: String,
    version: u32,
}

impl AdapterPathKind {
    /// Builds a path kind, refusing anything outside the canonical charset.
    ///
    /// Two spellings of one kind would make an artifact requirement fail to match the path that
    /// implements it, so the charset is closed for the same reason capability names are.
    pub fn new(name: &str, version: u32) -> DeviceResult<Self> {
        let canonical = !name.is_empty()
            && name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-');
        if canonical {
            Ok(Self {
                name: name.to_owned(),
                version,
            })
        } else {
            Err(DeviceError::MalformedAdapterPathKind)
        }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }
}

impl fmt::Display for AdapterPathKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/v{}", self.name, self.version)
    }
}

/// One instance of a path, as this process opened it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AdapterInstanceId(NonZeroU64);

impl AdapterInstanceId {
    /// Builds an instance number, refusing zero the way every identity underneath does.
    pub fn new(raw: u64) -> DeviceResult<Self> {
        NonZeroU64::new(raw)
            .map(Self)
            .ok_or(DeviceError::Core(CoreError::ZeroIdentity {
                kind: IdentityKind::Device,
            }))
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for AdapterInstanceId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0.get())
    }
}

/// A concrete, ephemeral path to one piece of hardware in this runtime.
///
/// It is deliberately *not* an identity anything durable may name. The instance number is meaning-
/// less after the process exits, and the same hardware reached through two paths yields two of
/// these; writing one into an artifact would pin a portable thing to a fact about one boot.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AdapterPathId {
    physical_device: PhysicalDeviceId,
    kind: AdapterPathKind,
    instance: AdapterInstanceId,
}

impl AdapterPathId {
    #[must_use]
    pub const fn new(
        physical_device: PhysicalDeviceId,
        kind: AdapterPathKind,
        instance: AdapterInstanceId,
    ) -> Self {
        Self {
            physical_device,
            kind,
            instance,
        }
    }

    /// The hardware this path reaches. Budgets, limits and telemetry are accounted here.
    #[must_use]
    pub const fn physical_device(&self) -> PhysicalDeviceId {
        self.physical_device
    }

    #[must_use]
    pub const fn kind(&self) -> &AdapterPathKind {
        &self.kind
    }

    #[must_use]
    pub const fn instance(&self) -> AdapterInstanceId {
        self.instance
    }
}

impl fmt::Display for AdapterPathId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}@{}#{}",
            self.kind, self.physical_device, self.instance
        )
    }
}

/// What a portable artifact is allowed to say about the path it needs.
///
/// The type has one constructor and it takes an [`AdapterPathKind`]. There is no constructor, no
/// `From` and no setter that accepts an [`AdapterPathId`], so the ephemeral instance cannot be
/// written into a durable requirement even by accident:
///
/// ```compile_fail
/// use tenta_device::identity::{AdapterPathId, ArtifactCompatibilityRequirement};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let hardware = tenta_core_types::PhysicalDeviceId::new(1)?;
/// # let kind = tenta_device::identity::AdapterPathKind::new("native-amdxdna", 1)?;
/// # let instance = tenta_device::identity::AdapterInstanceId::new(1)?;
/// let path = AdapterPathId::new(hardware, kind, instance);
/// let requirement = ArtifactCompatibilityRequirement::new(path);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArtifactCompatibilityRequirement {
    kind: AdapterPathKind,
}

impl ArtifactCompatibilityRequirement {
    #[must_use]
    pub const fn new(kind: AdapterPathKind) -> Self {
        Self { kind }
    }

    #[must_use]
    pub const fn kind(&self) -> &AdapterPathKind {
        &self.kind
    }

    /// Resolves the durable requirement to a live path, which is the only way it becomes runnable.
    ///
    /// An artifact naming a kind nobody has opened is `Unsupported`, not an error of the artifact:
    /// the same bytes become runnable when the path is present, which is what makes the kind the
    /// portable half of the identity.
    pub fn resolve<'a>(&self, open: &'a [AdapterPathId]) -> DeviceResult<&'a AdapterPathId> {
        if let Some(found) = open.iter().find(|candidate| candidate.kind() == &self.kind) {
            return Ok(found);
        }
        // The refusal is the capability answer, not an error about the artifact: the same bytes
        // become runnable the moment a path of this kind is open, which is what makes the kind
        // the portable half of the identity.
        let capability = CapabilityId::new("adapter-path", &self.kind.name, self.kind.version)?;
        Err(DeviceError::Unsupported(Unsupported::new(
            UnsupportedSubject::Capability(capability),
            UnsupportedReason::NotDeclared,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hardware(raw: u64) -> PhysicalDeviceId {
        PhysicalDeviceId::new(raw).expect("nonzero")
    }

    #[test]
    fn adapter_path_id_is_not_persistable() {
        let kind = AdapterPathKind::new("native-amdxdna", 1).expect("canonical");
        let first = AdapterPathId::new(
            hardware(1),
            kind.clone(),
            AdapterInstanceId::new(1).expect("nonzero"),
        );
        let second = AdapterPathId::new(
            hardware(1),
            kind.clone(),
            AdapterInstanceId::new(2).expect("nonzero"),
        );

        // Two instances of one path kind are different ephemeral identities.
        assert_ne!(first, second);

        // What an artifact may durably require is the kind, and it matches either instance.
        let requirement = ArtifactCompatibilityRequirement::new(kind.clone());
        assert_eq!(requirement.kind(), &kind);
        assert_eq!(
            requirement.resolve(std::slice::from_ref(&second)),
            Ok(&second)
        );

        // With no path of that kind open, the artifact is unsupported rather than runnable.
        let other = AdapterPathKind::new("external-xrt", 1).expect("canonical");
        let elsewhere = ArtifactCompatibilityRequirement::new(other);
        let refusal = elsewhere
            .resolve(std::slice::from_ref(&first))
            .expect_err("no such path is open");
        assert!(matches!(
            refusal,
            DeviceError::Unsupported(ref unsupported)
                if unsupported.reason() == &UnsupportedReason::NotDeclared
        ));

        // And the requirement carries no instance to compare against in the first place.
        let requirement_debug = format!("{requirement:?}");
        assert!(!requirement_debug.contains("instance"));
    }

    #[test]
    fn adapter_path_kind_refuses_a_non_canonical_name() {
        assert_eq!(
            AdapterPathKind::new("Native AMDXDNA", 1),
            Err(DeviceError::MalformedAdapterPathKind)
        );
        assert_eq!(
            AdapterPathKind::new("", 1),
            Err(DeviceError::MalformedAdapterPathKind)
        );
        assert_eq!(
            AdapterPathKind::new("native-amdxdna", 2)
                .expect("canonical")
                .to_string(),
            "native-amdxdna/v2"
        );
    }
}
