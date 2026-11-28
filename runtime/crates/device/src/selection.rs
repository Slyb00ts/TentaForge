// =============================================================================
// File: selection.rs
// Description: Choosing a device as a contract that refuses, rather than a convention that falls
//              back to whatever was enumerated first.
// Example: resolve_written(&registry, Some("second"))?
// =============================================================================

use crate::error::{DeviceError, DeviceResult, SelectorRefusal};
use crate::identity::AdapterPathId;
use crate::registry::DeviceRegistry;
use std::fmt;
use std::num::NonZeroUsize;
use tenta_core_types::PhysicalDeviceId;

/// Which device the runtime was asked for.
///
/// The forms are a closed set and the type has no public constructor that skips validation, so
/// there is no way to get from arbitrary text to a resolved device except through [`Self::parse`],
/// and [`Self::parse`] refuses what it does not recognise. That is the whole mechanism: a
/// misspelt selector cannot become a selector, so it cannot become a device either.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceSelector {
    form: SelectorForm,
}

/// What a selector selects by.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SelectorForm {
    /// The device the registry was told is the default. Not "the first one enumerated": if nobody
    /// declared a default, resolving this refuses too.
    DeclaredDefault,
    /// The n-th registered physical device, counted from one, the way the two cards of a machine
    /// are counted when somebody says "the second one".
    Ordinal(NonZeroUsize),
    /// One named piece of hardware.
    Physical(PhysicalDeviceId),
}

impl DeviceSelector {
    #[must_use]
    pub const fn declared_default() -> Self {
        Self {
            form: SelectorForm::DeclaredDefault,
        }
    }

    #[must_use]
    pub const fn ordinal(position: NonZeroUsize) -> Self {
        Self {
            form: SelectorForm::Ordinal(position),
        }
    }

    #[must_use]
    pub const fn physical(device: PhysicalDeviceId) -> Self {
        Self {
            form: SelectorForm::Physical(device),
        }
    }

    #[must_use]
    pub const fn form(&self) -> &SelectorForm {
        &self.form
    }

    /// Reads a selector out of untrusted text.
    ///
    /// Every refusal here is a refusal to choose *any* device. There is deliberately no arm that
    /// maps an unrecognised value onto a default: the failure mode this prevents is a measurement
    /// that reads as one card and was taken on another, which has already happened in this tree.
    pub fn parse(text: &str) -> DeviceResult<Self> {
        if text.is_empty() {
            return Err(DeviceError::Selector(SelectorRefusal::Empty));
        }
        match text {
            "default" => return Ok(Self::declared_default()),
            "first" => return Ok(Self::ordinal(nonzero(1))),
            "second" => return Ok(Self::ordinal(nonzero(2))),
            _ => {}
        }
        if let Some(index) = text.strip_prefix("index:") {
            let position = index
                .parse::<usize>()
                .map_err(|_| DeviceError::Selector(SelectorRefusal::MalformedOrdinal))?;
            let position = NonZeroUsize::new(position)
                .ok_or(DeviceError::Selector(SelectorRefusal::ZeroOrdinal))?;
            return Ok(Self::ordinal(position));
        }
        if text.starts_with("physical-device:") {
            let device = PhysicalDeviceId::parse(text)
                .map_err(|_| DeviceError::Selector(SelectorRefusal::MalformedPhysicalDevice))?;
            return Ok(Self::physical(device));
        }
        Err(DeviceError::Selector(SelectorRefusal::UnknownForm))
    }

    /// Reads a selector out of a written value, where absence means "the declared default".
    ///
    /// Absence and an unrecognised value are different: writing nothing is a decision to use
    /// whatever the registry declares, while writing nonsense is a mistake, and a mistake that
    /// silently becomes the default is the bug this contract exists to prevent.
    pub fn from_written(value: Option<&str>) -> DeviceResult<Self> {
        match value {
            None => Ok(Self::declared_default()),
            Some(text) => Self::parse(text),
        }
    }
}

fn nonzero(value: usize) -> NonZeroUsize {
    // A literal that is not zero. Written this way because the crate denies `unwrap` outside tests
    // and a constant panic is still a panic.
    NonZeroUsize::new(value).unwrap_or(NonZeroUsize::MIN)
}

impl fmt::Display for DeviceSelector {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.form {
            SelectorForm::DeclaredDefault => formatter.write_str("default"),
            SelectorForm::Ordinal(position) => write!(formatter, "index:{position}"),
            SelectorForm::Physical(device) => write!(formatter, "{device}"),
        }
    }
}

/// Where the selector came from, so telemetry can say why this device and not another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SelectionSource {
    /// A selector the operator wrote.
    Written,
    /// An explicit programmatic request.
    Request,
    /// Nobody asked, so the registry's declared default was used.
    DeclaredDefault,
}

impl fmt::Display for SelectionSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Written => "written selector",
            Self::Request => "request",
            Self::DeclaredDefault => "declared default",
        })
    }
}

/// The choice, once it has been made: what was asked, where the question came from, and which path
/// to which hardware answered it.
///
/// This value is carried in the descriptor and in the telemetry of every run. When a run faults,
/// the question is always "which card, reached how", and this is the recorded answer rather than a
/// reconstruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedDeviceSelection {
    selector: DeviceSelector,
    source: SelectionSource,
    adapter: AdapterPathId,
}

impl ResolvedDeviceSelection {
    #[must_use]
    pub const fn new(
        selector: DeviceSelector,
        source: SelectionSource,
        adapter: AdapterPathId,
    ) -> Self {
        Self {
            selector,
            source,
            adapter,
        }
    }

    #[must_use]
    pub const fn selector(&self) -> &DeviceSelector {
        &self.selector
    }

    #[must_use]
    pub const fn source(&self) -> SelectionSource {
        self.source
    }

    #[must_use]
    pub const fn adapter(&self) -> &AdapterPathId {
        &self.adapter
    }

    #[must_use]
    pub const fn physical_device(&self) -> PhysicalDeviceId {
        self.adapter.physical_device()
    }
}

impl fmt::Display for ResolvedDeviceSelection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} selected {} via {} ({})",
            self.source,
            self.physical_device(),
            self.adapter.kind(),
            self.selector
        )
    }
}

/// The one entry point a runtime uses to turn a written selector into an open device.
///
/// It exists so there is exactly one place where the fallback would have to be written, and it is
/// not written there.
pub fn resolve_written(
    registry: &DeviceRegistry,
    value: Option<&str>,
) -> DeviceResult<ResolvedDeviceSelection> {
    let selector = DeviceSelector::from_written(value)?;
    let source = match value {
        Some(_) => SelectionSource::Written,
        None => SelectionSource::DeclaredDefault,
    };
    registry.resolve(&selector, source)
}

/// The entry point for a caller that holds a selector rather than a written value.
///
/// It exists so `SelectionSource::Request` has a producer: a variant that named a path nothing
/// could take was a diagnostic saying "somebody asked for this device" that nobody could ever
/// print. The refusals are the registry's, unchanged — a programmatic request does not get a
/// fallback a written selector does not get.
pub fn resolve_request(
    registry: &DeviceRegistry,
    selector: &DeviceSelector,
) -> DeviceResult<ResolvedDeviceSelection> {
    registry.resolve(selector, SelectionSource::Request)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::{HardwareAccessClass, HardwareIdentity};
    use crate::identity::{AdapterInstanceId, AdapterPathKind};
    use crate::registry::AdapterRegistration;

    fn hardware(raw: u64) -> PhysicalDeviceId {
        PhysicalDeviceId::new(raw).expect("nonzero")
    }

    fn two_identical_cards() -> DeviceRegistry {
        let mut registry = DeviceRegistry::new();
        for (index, function) in [(1_u64, 0_u8), (2, 0)] {
            registry
                .register(AdapterRegistration {
                    physical_device: hardware(index),
                    parent: None,
                    hardware: HardwareIdentity::Pci {
                        domain: 0,
                        bus: if index == 1 { 3 } else { 7 },
                        device: 0,
                        function,
                    },
                    kind: AdapterPathKind::new("native-kfd", 1).expect("canonical"),
                    instance: AdapterInstanceId::new(index).expect("nonzero"),
                    access_class: HardwareAccessClass::DriverDirect,
                    budget_bytes: 32 * 1024 * 1024 * 1024,
                    topology_node: None,
                    bandwidth_domains: Vec::new(),
                    contention_domains: Vec::new(),
                })
                .expect("a fresh device registers");
        }
        registry
            .declare_default(hardware(1))
            .expect("the first card is registered");
        registry
    }

    #[test]
    fn unknown_device_selector_is_refused() {
        let registry = two_identical_cards();

        // The typo that this machine's measurement protocol would actually produce.
        assert_eq!(
            resolve_written(&registry, Some("secodn")),
            Err(DeviceError::Selector(SelectorRefusal::UnknownForm))
        );
        // And it did not open the default card on the way out: the answer is an error, not a
        // resolution naming device one.
        let refusal = resolve_written(&registry, Some("secodn"));
        assert!(refusal.is_err());
        assert!(matches!(refusal, Err(DeviceError::Selector(_))));

        // Neighbouring mistakes are refused for their own stated reasons.
        assert_eq!(
            DeviceSelector::parse(""),
            Err(DeviceError::Selector(SelectorRefusal::Empty))
        );
        assert_eq!(
            DeviceSelector::parse("index:0"),
            Err(DeviceError::Selector(SelectorRefusal::ZeroOrdinal))
        );
        assert_eq!(
            DeviceSelector::parse("index:two"),
            Err(DeviceError::Selector(SelectorRefusal::MalformedOrdinal))
        );
        assert_eq!(
            DeviceSelector::parse("gpu0"),
            Err(DeviceError::Selector(SelectorRefusal::UnknownForm))
        );

        // A `physical-device:` selector whose identity is not an identity gets its own reason: it
        // is not an ordinal, and saying `MalformedOrdinal` told the caller the wrong thing.
        assert_eq!(
            DeviceSelector::parse("physical-device:x"),
            Err(DeviceError::Selector(
                SelectorRefusal::MalformedPhysicalDevice
            ))
        );

        // Five inputs, five distinct reasons.
        let reasons = [
            DeviceSelector::parse(""),
            DeviceSelector::parse("index:0"),
            DeviceSelector::parse("index:two"),
            DeviceSelector::parse("gpu0"),
            DeviceSelector::parse("physical-device:x"),
        ];
        let distinct: Vec<SelectorRefusal> = reasons
            .iter()
            .filter_map(|result| match result {
                Err(DeviceError::Selector(refusal)) => Some(*refusal),
                _ => None,
            })
            .collect();
        assert_eq!(distinct.len(), 5, "five inputs, five refusals");
        for (index, refusal) in distinct.iter().enumerate() {
            for other in &distinct[index + 1..] {
                assert_ne!(refusal, other, "five inputs, five different reasons");
            }
        }

        // A well-formed selector that matches nothing is also a refusal, and a different one, so a
        // caller can tell "you asked wrong" from "it is not here".
        assert_eq!(
            resolve_written(&registry, Some("index:9")),
            Err(DeviceError::SelectorMatchesNothing(
                SelectorRefusal::OrdinalOutOfRange {
                    requested: 9,
                    registered: 2
                }
            ))
        );

        // A well-formed identity nobody registered is `NoSuchDevice`, not a substitution.
        assert_eq!(
            resolve_written(&registry, Some("physical-device:9")),
            Err(DeviceError::SelectorMatchesNothing(
                SelectorRefusal::NoSuchDevice
            ))
        );
    }

    #[test]
    fn every_spelling_of_the_vocabulary_resolves_or_refuses_by_name() {
        // The evidence advertises five spellings; two of them were exercised. These are the other
        // three, on the accept side, through the same entry point a runtime uses.
        let registry = two_identical_cards();

        let by_default = resolve_written(&registry, Some("default")).expect("a default exists");
        assert_eq!(by_default.physical_device(), hardware(1));
        assert_eq!(by_default.selector(), &DeviceSelector::declared_default());
        assert_eq!(by_default.source(), SelectionSource::Written);

        let first = resolve_written(&registry, Some("first")).expect("two are registered");
        assert_eq!(first.physical_device(), hardware(1));
        assert_eq!(first.selector(), &DeviceSelector::ordinal(nonzero(1)));

        let by_index = resolve_written(&registry, Some("index:2")).expect("two are registered");
        assert_eq!(by_index.physical_device(), hardware(2));

        // `physical-device:N` round-trips through `PhysicalDeviceId::parse`, which nothing had
        // checked: the spelling the registry mints is the spelling the selector reads back.
        let named = resolve_written(&registry, Some("physical-device:2"))
            .expect("device two is registered");
        assert_eq!(named.physical_device(), hardware(2));
        assert_eq!(
            named.selector(),
            &DeviceSelector::physical(hardware(2)),
            "the identity survives the parse"
        );
        assert_eq!(hardware(2).to_string(), "physical-device:2");

        // A programmatic request is its own recorded source, and it gets no fallback either.
        let requested =
            resolve_request(&registry, &DeviceSelector::physical(hardware(2))).expect("registered");
        assert_eq!(requested.source(), SelectionSource::Request);
        assert_eq!(requested.physical_device(), hardware(2));
        assert_eq!(
            resolve_request(&registry, &DeviceSelector::physical(hardware(9))),
            Err(DeviceError::SelectorMatchesNothing(
                SelectorRefusal::NoSuchDevice
            ))
        );
    }

    #[test]
    fn resolved_device_is_recorded() {
        let registry = two_identical_cards();
        let resolved = resolve_written(&registry, Some("second")).expect("two are registered");

        assert_eq!(resolved.physical_device(), hardware(2));
        assert_eq!(resolved.source(), SelectionSource::Written);
        assert_eq!(
            resolved.selector(),
            &DeviceSelector::ordinal(nonzero(2)),
            "the resolution keeps what was asked, not only what it found"
        );

        // The same value goes into the descriptor and into the telemetry, so a run can be read
        // back afterwards without knowing what the environment was at the time.
        let telemetry = crate::descriptor::DeviceTelemetry {
            adapter: resolved.adapter().clone(),
            access_class: HardwareAccessClass::DriverDirect,
            selection: resolved.clone(),
            memory_in_use_bytes: 0,
            submissions: 0,
            faults: 0,
        };
        assert_eq!(telemetry.physical_device(), hardware(2));
        assert_eq!(telemetry.selection.physical_device(), hardware(2));
        assert!(telemetry.selection.to_string().contains("written selector"));
        assert!(
            telemetry
                .selection
                .to_string()
                .contains("physical-device:2")
        );

        // Absence is its own source, and it resolves to the declared default rather than to
        // whatever happened to be enumerated first.
        let unset = resolve_written(&registry, None).expect("a default is declared");
        assert_eq!(unset.source(), SelectionSource::DeclaredDefault);
        assert_eq!(unset.physical_device(), hardware(1));
    }

    #[test]
    fn a_registry_without_a_declared_default_refuses_the_default_selector() {
        let mut registry = DeviceRegistry::new();
        registry
            .register(AdapterRegistration {
                physical_device: hardware(1),
                parent: None,
                hardware: HardwareIdentity::Uuid([1; 16]),
                kind: AdapterPathKind::new("native-kfd", 1).expect("canonical"),
                instance: AdapterInstanceId::new(1).expect("nonzero"),
                access_class: HardwareAccessClass::DriverDirect,
                budget_bytes: 1024,
                topology_node: None,
                bandwidth_domains: Vec::new(),
                contention_domains: Vec::new(),
            })
            .expect("a fresh device registers");

        // One device is registered and it is still not silently the default.
        assert_eq!(
            resolve_written(&registry, None),
            Err(DeviceError::SelectorMatchesNothing(
                SelectorRefusal::NoDefaultDeclared
            ))
        );
    }
}
