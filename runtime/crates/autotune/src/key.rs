// =============================================================================
// File: key.rs
// Description: Chapter 13's eleven-component autotuning cache key, and the five validity conditions
//              derived from it.
// Example: key.identity()?
// =============================================================================

//! Eleven components, one list, and the validity conditions read off the same list rather than a
//! second one. A number measured on one device, one driver, one backend, one power mode and one
//! kernel version says nothing about another, and the way that becomes true rather than documented
//! is that all five are *in the key* — so a different one is a different entry — and
//! [`AutotuneKey::validity`] reads them back out for the check before use.

use crate::canonical::CanonicalWriter;
use crate::error::{AutotuneRefusal, AutotuneResult, ValidityCondition};
use std::fmt;
use tenta_core_types::{ContentHash, PhysicalDeviceId};
use tenta_device::descriptor::HardwareIdentity;
use tenta_device::identity::AdapterPathKind;
use tenta_device::state::{StateEncodingPhase, StateEncodingProfilePattern, StateLayoutClass};
use tenta_kernels::{DriverVersion, StateKernelAccessProfileId, VariantSubject};
use tenta_quant::{
    BackendId, ElementType, ExecutionMode, KernelVersion, QuantSpecId, RegisteredSemanticId,
    SemanticName, ShapeClassId,
};

/// Which of the eleven components something is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum KeyComponent {
    DeviceFingerprint,
    DriverVersion,
    BackendVersion,
    PowerMode,
    KernelVersion,
    ShapeClass,
    DataType,
    Quantization,
    StateAccessProfiles,
    StateEncoding,
    ExecutionMode,
}

impl KeyComponent {
    pub const ALL: [Self; 11] = [
        Self::DeviceFingerprint,
        Self::DriverVersion,
        Self::BackendVersion,
        Self::PowerMode,
        Self::KernelVersion,
        Self::ShapeClass,
        Self::DataType,
        Self::Quantization,
        Self::StateAccessProfiles,
        Self::StateEncoding,
        Self::ExecutionMode,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceFingerprint => "device-fingerprint",
            Self::DriverVersion => "driver-version",
            Self::BackendVersion => "backend-version",
            Self::PowerMode => "power-mode",
            Self::KernelVersion => "kernel-version",
            Self::ShapeClass => "shape-class",
            Self::DataType => "data-type",
            Self::Quantization => "quantization",
            Self::StateAccessProfiles => "state-access-profiles",
            Self::StateEncoding => "state-encoding",
            Self::ExecutionMode => "execution-mode",
        }
    }

    /// Whether a change in this component invalidates an entry that was already taken.
    ///
    /// Total, no wildcard. The five that do are the five in `ADR-0003`'s and chapter 13's list; the
    /// six that do not are the ones that make an entry *about something else* rather than stale —
    /// they are still in the key, so an entry is never consulted for them.
    #[must_use]
    pub const fn validity_condition(self) -> Option<ValidityCondition> {
        match self {
            Self::DeviceFingerprint => Some(ValidityCondition::DeviceFingerprint),
            Self::DriverVersion => Some(ValidityCondition::DriverVersion),
            Self::BackendVersion => Some(ValidityCondition::BackendVersion),
            Self::PowerMode => Some(ValidityCondition::PowerMode),
            Self::KernelVersion => Some(ValidityCondition::KernelVersion),
            Self::ShapeClass
            | Self::DataType
            | Self::Quantization
            | Self::StateAccessProfiles
            | Self::StateEncoding
            | Self::ExecutionMode => None,
        }
    }
}

impl fmt::Display for KeyComponent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What silicon a number was taken on.
///
/// The hardware identity is in it and not only the `PhysicalDeviceId`, because that identifier is
/// this process's numbering: two boots can hand the same number to two cards. This project has a
/// measured reason to care — its two identical R9700s are not interchangeable, one of them faults
/// every eighth run — so a fingerprint that could not tell them apart would be the wrong type.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceFingerprint {
    physical_device: PhysicalDeviceId,
    hardware: HardwareIdentity,
    adapter_path_kind: AdapterPathKind,
}

impl DeviceFingerprint {
    #[must_use]
    pub const fn new(
        physical_device: PhysicalDeviceId,
        hardware: HardwareIdentity,
        adapter_path_kind: AdapterPathKind,
    ) -> Self {
        Self {
            physical_device,
            hardware,
            adapter_path_kind,
        }
    }

    #[must_use]
    pub const fn physical_device(&self) -> PhysicalDeviceId {
        self.physical_device
    }

    #[must_use]
    pub const fn hardware(&self) -> HardwareIdentity {
        self.hardware
    }

    #[must_use]
    pub const fn adapter_path_kind(&self) -> &AdapterPathKind {
        &self.adapter_path_kind
    }

    /// Writes the fingerprint, refusing a hardware identity this build does not recognise.
    ///
    /// Fallible on purpose, and it matches what the sibling crate does with the same upstream
    /// `#[non_exhaustive]` enums (`tenta_kernels`' `key.rs` refuses with `UnknownVariant`). A
    /// wildcard arm writing one constant would give *every* unrecognised identity the same
    /// fingerprint bytes, so two cards the day `tenta-device` grows a fourth form would share an
    /// entry — and the fingerprint is also a validity condition, so that entry would be served for
    /// hardware it was never measured on. An unknown variant is an error, never a value.
    fn encode(&self, writer: &mut CanonicalWriter) -> AutotuneResult<()> {
        writer.u64(self.physical_device.get());
        match self.hardware {
            HardwareIdentity::Pci {
                domain,
                bus,
                device,
                function,
            } => {
                writer.tag(1);
                writer.u32(u32::from(domain));
                writer.u8(bus).u8(device).u8(function);
            }
            HardwareIdentity::Uuid(bytes) => {
                writer.tag(2);
                for byte in bytes {
                    writer.u8(byte);
                }
            }
            HardwareIdentity::Luid(bytes) => {
                writer.tag(3);
                for byte in bytes {
                    writer.u8(byte);
                }
            }
            _ => {
                return Err(AutotuneRefusal::UnknownVariant {
                    subject: VariantSubject::HardwareIdentity,
                });
            }
        }
        writer.text(self.adapter_path_kind.name());
        writer.u32(self.adapter_path_kind.version());
        Ok(())
    }
}

/// Which backend, at which version, produced the kernels a number was measured over.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BackendVersion {
    backend: BackendId,
    version: u32,
}

impl BackendVersion {
    #[must_use]
    pub const fn new(backend: BackendId, version: u32) -> Self {
        Self { backend, version }
    }

    #[must_use]
    pub const fn backend(&self) -> &BackendId {
        &self.backend
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }
}

impl fmt::Display for BackendVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/v{}", self.backend.as_str(), self.version)
    }
}

/// What power profile the device was in.
///
/// A generative descriptor rather than a closed enum of vendor names: chapter 42 forbids the closed
/// shape for this kind of registry-shaped fact, and the set of power profiles is a vendor's, not
/// this runtime's. Two spellings of one profile would be two entries, so the name is canonical.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PowerMode {
    name: SemanticName,
    version: u32,
}

impl PowerMode {
    #[must_use]
    pub const fn new(name: SemanticName, version: u32) -> Self {
        Self { name, version }
    }

    #[must_use]
    pub const fn name(&self) -> &SemanticName {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }
}

impl fmt::Display for PowerMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/v{}", self.name, self.version)
    }
}

/// The state encoding, phase and layout a number was measured against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateEncodingContext {
    profile: StateEncodingProfilePattern,
    phase: StateEncodingPhase,
    layout: StateLayoutClass,
}

impl StateEncodingContext {
    #[must_use]
    pub const fn new(
        profile: StateEncodingProfilePattern,
        phase: StateEncodingPhase,
        layout: StateLayoutClass,
    ) -> Self {
        Self {
            profile,
            phase,
            layout,
        }
    }

    /// Writes the encoding context, refusing a phase or layout class this build does not know.
    ///
    /// Same rule as [`DeviceFingerprint::encode`] and same reason: a shared name for everything
    /// unrecognised is a default, and two future phases hashing alike would file one entry for two
    /// configurations.
    fn encode(&self, writer: &mut CanonicalWriter) -> AutotuneResult<()> {
        writer.text(self.profile.name());
        writer.u32(self.profile.version());
        writer.text(match self.phase {
            StateEncodingPhase::AtRest => "at-rest",
            StateEncodingPhase::InFlight => "in-flight",
            StateEncodingPhase::InUse => "in-use",
            _ => {
                return Err(AutotuneRefusal::UnknownVariant {
                    subject: VariantSubject::StateEncodingPhase,
                });
            }
        });
        writer.text(match self.layout {
            StateLayoutClass::Blocked => "blocked",
            StateLayoutClass::Contiguous => "contiguous",
            StateLayoutClass::Paged => "paged",
            _ => {
                return Err(AutotuneRefusal::UnknownVariant {
                    subject: VariantSubject::StateLayoutClass,
                });
            }
        });
        Ok(())
    }
}

/// The five conditions that invalidate an entry, read off the key rather than declared beside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidityConditions {
    device: DeviceFingerprint,
    driver: DriverVersion,
    backend: BackendVersion,
    power: PowerMode,
    kernel: KernelVersion,
}

impl ValidityConditions {
    /// Compares two sets of conditions, naming the first that differs.
    ///
    /// The order is the order of `ValidityCondition::ALL`, so the answer is deterministic and a
    /// report can group by it.
    pub fn check(&self, current: &Self) -> Result<(), ValidityCondition> {
        if self.device != current.device {
            return Err(ValidityCondition::DeviceFingerprint);
        }
        if self.driver != current.driver {
            return Err(ValidityCondition::DriverVersion);
        }
        if self.backend != current.backend {
            return Err(ValidityCondition::BackendVersion);
        }
        if self.power != current.power {
            return Err(ValidityCondition::PowerMode);
        }
        if self.kernel != current.kernel {
            return Err(ValidityCondition::KernelVersion);
        }
        Ok(())
    }
}

/// Chapter 13's autotuning cache key.
///
/// Fields are private and there is one constructor. There is no `Default`, no builder that can be
/// finished with a component missing, and no ordering — a nearest-key lookup is as wrong here as it
/// is in the kernel registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutotuneKey {
    device: DeviceFingerprint,
    driver: DriverVersion,
    backend: BackendVersion,
    power: PowerMode,
    kernel: KernelVersion,
    shape_class: ShapeClassId,
    data_type: ElementType,
    quantization: Option<QuantSpecId>,
    state_access: Vec<StateKernelAccessProfileId>,
    state_encoding: StateEncodingContext,
    execution_mode: ExecutionMode,
}

impl AutotuneKey {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        device: DeviceFingerprint,
        driver: DriverVersion,
        backend: BackendVersion,
        power: PowerMode,
        kernel: KernelVersion,
        shape_class: ShapeClassId,
        data_type: ElementType,
        quantization: Option<QuantSpecId>,
        state_access: Vec<StateKernelAccessProfileId>,
        state_encoding: StateEncodingContext,
        execution_mode: ExecutionMode,
    ) -> Self {
        Self {
            device,
            driver,
            backend,
            power,
            kernel,
            shape_class,
            data_type,
            quantization,
            state_access,
            state_encoding,
            execution_mode,
        }
    }

    #[must_use]
    pub const fn device(&self) -> &DeviceFingerprint {
        &self.device
    }

    #[must_use]
    pub const fn kernel(&self) -> &KernelVersion {
        &self.kernel
    }

    #[must_use]
    pub const fn shape_class(&self) -> &ShapeClassId {
        &self.shape_class
    }

    #[must_use]
    pub const fn execution_mode(&self) -> ExecutionMode {
        self.execution_mode
    }

    /// The five conditions, derived. There is no second list and no setter.
    #[must_use]
    pub fn validity(&self) -> ValidityConditions {
        ValidityConditions {
            device: self.device.clone(),
            driver: self.driver.clone(),
            backend: self.backend.clone(),
            power: self.power.clone(),
            kernel: self.kernel.clone(),
        }
    }

    /// The first component in which two keys differ, in `KeyComponent::ALL` order.
    ///
    /// Used by the cache to say *why* an entry does not describe a request, rather than answering
    /// "not found" and leaving a caller to guess.
    #[must_use]
    pub fn first_difference(&self, other: &Self) -> Option<KeyComponent> {
        if self.device != other.device {
            return Some(KeyComponent::DeviceFingerprint);
        }
        if self.driver != other.driver {
            return Some(KeyComponent::DriverVersion);
        }
        if self.backend != other.backend {
            return Some(KeyComponent::BackendVersion);
        }
        if self.power != other.power {
            return Some(KeyComponent::PowerMode);
        }
        if self.kernel != other.kernel {
            return Some(KeyComponent::KernelVersion);
        }
        if self.shape_class != other.shape_class {
            return Some(KeyComponent::ShapeClass);
        }
        if self.data_type != other.data_type {
            return Some(KeyComponent::DataType);
        }
        if self.quantization != other.quantization {
            return Some(KeyComponent::Quantization);
        }
        if self.state_access != other.state_access {
            return Some(KeyComponent::StateAccessProfiles);
        }
        if self.state_encoding != other.state_encoding {
            return Some(KeyComponent::StateEncoding);
        }
        if self.execution_mode != other.execution_mode {
            return Some(KeyComponent::ExecutionMode);
        }
        None
    }

    /// The digest the cache files this key under. All eleven components.
    pub fn identity(&self) -> AutotuneResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.tag(1);
        self.device.encode(&mut writer)?;
        writer
            .tag(2)
            .text(self.driver.name().as_str())
            .u32(self.driver.version());
        writer
            .tag(3)
            .text(self.backend.backend().as_str())
            .u32(self.backend.version());
        writer
            .tag(4)
            .text(self.power.name().as_str())
            .u32(self.power.version());
        writer
            .tag(5)
            .text(self.kernel.name().as_str())
            .u32(self.kernel.version());
        writer.tag(6).text(self.shape_class.as_str());
        writer.tag(7);
        encode_element(&mut writer, &self.data_type);
        writer.tag(8);
        match &self.quantization {
            Some(quant) => {
                writer.u8(1).text(&quant.to_string());
            }
            None => {
                writer.u8(0);
            }
        }
        writer.tag(9).count(self.state_access.len());
        for profile in &self.state_access {
            writer.digest(profile.hash());
        }
        writer.tag(10);
        self.state_encoding.encode(&mut writer)?;
        writer.tag(11).u8(match self.execution_mode {
            ExecutionMode::Fast => 1,
            ExecutionMode::Deterministic => 2,
            ExecutionMode::Reference => 3,
        });
        Ok(writer.hash(crate::canonical::schema("autotune-key", 1)?))
    }
}

fn encode_element(writer: &mut CanonicalWriter, element: &ElementType) {
    match element {
        ElementType::Float(float) => {
            writer.tag(1);
            encode_semantic(writer, float.id());
        }
        ElementType::Integer(integer) => {
            writer.tag(2);
            encode_semantic(writer, integer.id());
        }
        ElementType::Quantized(quant) => {
            writer.tag(3);
            writer.text(&quant.to_string());
        }
        ElementType::Boolean => {
            writer.tag(4);
        }
        ElementType::Complex(complex) => {
            writer.tag(5);
            encode_semantic(writer, complex.id());
        }
        ElementType::Custom(custom) => {
            writer.tag(6);
            encode_semantic(writer, custom.id());
        }
    }
}

fn encode_semantic(writer: &mut CanonicalWriter, id: &RegisteredSemanticId) {
    writer.text(id.namespace().as_str());
    writer.text(id.name().as_str());
    writer.u32(id.version().get());
    writer.digest(id.schema_hash());
}
