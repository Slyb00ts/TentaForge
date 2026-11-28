// =============================================================================
// File: environment.rs
// Description: The measurement environment `ARCH-BENCHMARKING` requires recorded — hardware,
//              driver, clock, temperature, background load — where a field nobody read is marked
//              unavailable instead of filled with a number that looks like a measurement.
// Example: let clock = Recorded::Unavailable(UnavailableReason::NotExposedByDriver);
// =============================================================================

use crate::error::{TelemetryError, TelemetryResult};
use std::fmt;

/// Why a field of the environment holds no value.
///
/// A reason is data, so a report can distinguish "this machine has no sensor" from "nobody has
/// written the code that reads it yet". There is no `Default`: a field with no reason is a field
/// nobody thought about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnavailableReason {
    /// The hardware exposes no such counter.
    NoSensor,
    /// The driver on this machine does not report it.
    NotExposedByDriver,
    /// It is readable and this run did not read it.
    NotCollected,
    /// Nothing in this phase produces it; the field is a place in the schema.
    NoProducerYet,
}

impl UnavailableReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoSensor => "no-sensor",
            Self::NotExposedByDriver => "not-exposed-by-driver",
            Self::NotCollected => "not-collected",
            Self::NoProducerYet => "no-producer-yet",
        }
    }
}

impl fmt::Display for UnavailableReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A field that either was measured or explicitly was not.
///
/// There is no `Default` and no `unwrap_or(0)`: a missing temperature must never render as zero
/// degrees, and a missing background load must never render as an idle machine. Reading a value
/// out costs an `Option`, which is the cost of not being able to forget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Recorded<T> {
    Measured(T),
    Unavailable(UnavailableReason),
}

impl<T> Recorded<T> {
    #[must_use]
    pub const fn measured(&self) -> Option<&T> {
        match self {
            Self::Measured(value) => Some(value),
            Self::Unavailable(_) => None,
        }
    }

    #[must_use]
    pub const fn unavailable_reason(&self) -> Option<UnavailableReason> {
        match self {
            Self::Measured(_) => None,
            Self::Unavailable(reason) => Some(*reason),
        }
    }

    #[must_use]
    pub const fn is_available(&self) -> bool {
        matches!(self, Self::Measured(_))
    }
}

impl<T: fmt::Display> fmt::Display for Recorded<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Measured(value) => write!(formatter, "{value}"),
            Self::Unavailable(reason) => write!(formatter, "unavailable({reason})"),
        }
    }
}

/// A bounded, canonical label: lower-case letters, digits, `.`, `:`, `-` and `_`, one to
/// sixty-four characters.
///
/// Every textual field of a record is one of these. The charset has no spaces and the length has a
/// bound, so no field of a measurement can carry a sentence — and therefore none can carry a
/// prompt.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EnvironmentLabel(String);

impl EnvironmentLabel {
    /// Builds the label, refusing anything outside the canonical charset.
    pub fn new(text: &str) -> TelemetryResult<Self> {
        let canonical = !text.is_empty()
            && text.len() <= 64
            && text.chars().all(|character| {
                character.is_ascii_lowercase()
                    || character.is_ascii_digit()
                    || matches!(character, '.' | ':' | '-' | '_')
            });
        if canonical {
            Ok(Self(text.to_owned()))
        } else {
            Err(TelemetryError::MalformedLabel)
        }
    }

    /// Folds text a host reports (a kernel release such as `6.8.0-rc1+`) into the canonical
    /// charset: ASCII lower case, every other character replaced by `_`, cut to sixty-four
    /// characters. `None` only for text with nothing in it, so a reported value is never refused.
    #[must_use]
    pub fn normalized(text: &str) -> Option<Self> {
        let folded: String = text
            .trim()
            .chars()
            .take(64)
            .map(|character| {
                let lower = character.to_ascii_lowercase();
                if lower.is_ascii_lowercase()
                    || lower.is_ascii_digit()
                    || matches!(lower, '.' | ':' | '-' | '_')
                {
                    lower
                } else {
                    '_'
                }
            })
            .collect();
        (!folded.is_empty()).then_some(Self(folded))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for EnvironmentLabel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// A percentage of a resource that was busy, zero through one hundred.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PercentBusy(u8);

impl PercentBusy {
    /// Builds the percentage, refusing anything above one hundred.
    pub fn new(percent: u8) -> TelemetryResult<Self> {
        if percent <= 100 {
            Ok(Self(percent))
        } else {
            Err(TelemetryError::PercentOutOfRange { percent })
        }
    }

    #[must_use]
    pub const fn get(self) -> u8 {
        self.0
    }
}

impl fmt::Display for PercentBusy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}%", self.0)
    }
}

/// Board power draw, in milliwatts.
///
/// **A field this record did not have at all before `TF-P02-038`.** `ADR-0003`'s amendment of
/// 2026-08-24 makes power a condition of a gate cell — the measured mechanism is a board pinned at
/// its 299–300 W cap from the sixteenth second, whose clock then falls `3345 → 3188 MHz` as the
/// hotspot climbs — and the correction written into that amendment the same day says in plain
/// words that this is an addition rather than a promotion: the record had one temperature and no
/// power at all.
///
/// Milliwatts rather than watts, because `hwmon` reports `power1_average` in microwatts and a whole
/// watt would round away the difference between a board at its cap and a board just under it.
/// Refused above two kilowatts: no board of this machine draws that, so a value there is a unit
/// confusion and not a measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PowerMilliwatts(u32);

impl PowerMilliwatts {
    /// The largest draw this type admits: two kilowatts, in milliwatts.
    pub const MOST: u32 = 2_000_000;

    /// Builds the reading, refusing one no board of this machine could have produced.
    pub fn new(milliwatts: u32) -> TelemetryResult<Self> {
        if milliwatts <= Self::MOST {
            Ok(Self(milliwatts))
        } else {
            Err(TelemetryError::PowerOutOfRange { milliwatts })
        }
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for PowerMilliwatts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}.{:03}W", self.0 / 1_000, self.0 % 1_000)
    }
}

/// The three software versions every measurement is stamped with: kernel release, KFD ioctl minor
/// and GPU firmware.
///
/// **Observed provenance only (ADR-0030).** Nothing refuses, rechecks or annotates a number because
/// one of them differs from a remembered value, and two records that differ only in these are
/// directly comparable. A version the host did not report is recorded as unavailable rather than
/// refused: a missing version must never stop a measurement.
///
/// Every field is a positional parameter of the only constructor and every field is private, so a
/// record always states which versions it was produced under or that they were not reported.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostEnvironment {
    kernel_release: Recorded<EnvironmentLabel>,
    kfd_ioctl_minor: Recorded<u32>,
    gpu_firmware: Recorded<u32>,
}

impl HostEnvironment {
    #[must_use]
    pub const fn new(
        kernel_release: Recorded<EnvironmentLabel>,
        kfd_ioctl_minor: Recorded<u32>,
        gpu_firmware: Recorded<u32>,
    ) -> Self {
        Self {
            kernel_release,
            kfd_ioctl_minor,
            gpu_firmware,
        }
    }

    #[must_use]
    pub const fn kernel_release(&self) -> &Recorded<EnvironmentLabel> {
        &self.kernel_release
    }

    #[must_use]
    pub const fn kfd_ioctl_minor(&self) -> Recorded<u32> {
        self.kfd_ioctl_minor
    }

    #[must_use]
    pub const fn gpu_firmware(&self) -> Recorded<u32> {
        self.gpu_firmware
    }
}

impl fmt::Display for HostEnvironment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "kernel={} kfd-minor={} firmware={}",
            self.kernel_release, self.kfd_ioctl_minor, self.gpu_firmware
        )
    }
}

/// One of the eight optional fields of an [`EnvironmentRecord`], as a value a profile can require.
///
/// **This is the shape a "mandatory for a gate cell, optional for an observation" requirement
/// has.** `ADR-0003`'s amendment of 2026-08-24 cites the host triple of `TF-P02-037` as the shape
/// for hotspot temperature and power, and that citation does not generalise: the triple is
/// mandatory by being a non-`Recorded` positional parameter of a type `GateResult` and
/// [`DiagnosticObservation`](crate::record::DiagnosticObservation) both hold, so making a sensor
/// reading mandatory the same way makes it mandatory for a diagnostic run on a machine that has no
/// such sensor — which is the case `Recorded` and [`UnavailableReason::NoSensor`] exist for.
///
/// The requirement therefore sits in `GateResult::admit`, driven by a list the measurement profile
/// declares. A diagnostic caller is
/// told nothing false, a gate cell cannot be admitted with a field its profile requires missing,
/// and `TF-P02-038` adds the fields the amendment names by declaring them in `PARITY_GATE_WARM_SENSORS`
/// rather than by changing a constructor every producer in the tree calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EnvironmentField {
    Hardware,
    Driver,
    ShaderClockMhz,
    /// Hotspot temperature read **at the start** of the cell.
    TemperatureCelsiusAtStart,
    /// Hotspot temperature read **at the end** of the cell.
    TemperatureCelsiusAtEnd,
    /// Board power read at the start of the cell.
    PowerAtStart,
    /// Board power read at the end of the cell.
    PowerAtEnd,
    BackgroundLoad,
}

impl EnvironmentField {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hardware => "hardware",
            Self::Driver => "driver",
            Self::ShaderClockMhz => "shader-clock-mhz",
            Self::TemperatureCelsiusAtStart => "temperature-celsius-at-start",
            Self::TemperatureCelsiusAtEnd => "temperature-celsius-at-end",
            Self::PowerAtStart => "power-at-start",
            Self::PowerAtEnd => "power-at-end",
            Self::BackgroundLoad => "background-load",
        }
    }
}

impl fmt::Display for EnvironmentField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The configuration `ARCH-BENCHMARKING` requires stored beside every measurement: hardware,
/// drivers, clocks, the thermal state and power at both ends of the cell, and background load.
///
/// Every field is a `Recorded`, so the record states which of them this machine could answer.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvironmentRecord {
    host: HostEnvironment,
    hardware: Recorded<EnvironmentLabel>,
    driver: Recorded<EnvironmentLabel>,
    shader_clock_mhz: Recorded<u32>,
    /// The thermal state at the two ends of the cell, not one reading somewhere inside it.
    ///
    /// `ADR-0003` P3 requires the pair: the phenomenon it exists to make visible is a monotonic
    /// drift **through** the cell, and a single reading cannot show a drift. `TF-P02-038` split the
    /// field rather than promoting it, which is what the amendment's own in-place correction says
    /// the work is.
    temperature_celsius_at_start: Recorded<i32>,
    temperature_celsius_at_end: Recorded<i32>,
    power_at_start: Recorded<PowerMilliwatts>,
    power_at_end: Recorded<PowerMilliwatts>,
    background_load: Recorded<PercentBusy>,
}

impl EnvironmentRecord {
    /// Builds the record. The host stamp comes first and is **not** a `Recorded`: the other eight
    /// fields may honestly be unavailable on a machine with no sensor, and these three never can be
    /// — they are read out of `/proc`, `/dev/kfd` and sysfs, and a run that did not read them is a
    /// run whose numbers nobody can place.
    // Nine positional parameters, and every one of them is a field this record must carry.
    // `ARCH-BENCHMARKING` names them all, and the alternative Clippy is asking for — a builder, or
    // a struct of options — is exactly the shape in which a field gets left out: the whole point of
    // this constructor is that a record with an unfilled field does not exist.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn new(
        host: HostEnvironment,
        hardware: Recorded<EnvironmentLabel>,
        driver: Recorded<EnvironmentLabel>,
        shader_clock_mhz: Recorded<u32>,
        temperature_celsius_at_start: Recorded<i32>,
        temperature_celsius_at_end: Recorded<i32>,
        power_at_start: Recorded<PowerMilliwatts>,
        power_at_end: Recorded<PowerMilliwatts>,
        background_load: Recorded<PercentBusy>,
    ) -> Self {
        Self {
            host,
            hardware,
            driver,
            shader_clock_mhz,
            temperature_celsius_at_start,
            temperature_celsius_at_end,
            power_at_start,
            power_at_end,
            background_load,
        }
    }

    /// The kernel release, KFD ioctl minor and firmware this number was produced under.
    #[must_use]
    pub const fn host(&self) -> &HostEnvironment {
        &self.host
    }

    #[must_use]
    pub const fn hardware(&self) -> &Recorded<EnvironmentLabel> {
        &self.hardware
    }

    #[must_use]
    pub const fn driver(&self) -> &Recorded<EnvironmentLabel> {
        &self.driver
    }

    #[must_use]
    pub const fn shader_clock_mhz(&self) -> &Recorded<u32> {
        &self.shader_clock_mhz
    }

    /// The hotspot at the start of the cell.
    #[must_use]
    pub const fn temperature_celsius_at_start(&self) -> &Recorded<i32> {
        &self.temperature_celsius_at_start
    }

    /// The hotspot at the end of the cell.
    #[must_use]
    pub const fn temperature_celsius_at_end(&self) -> &Recorded<i32> {
        &self.temperature_celsius_at_end
    }

    /// Board power at the start of the cell.
    #[must_use]
    pub const fn power_at_start(&self) -> &Recorded<PowerMilliwatts> {
        &self.power_at_start
    }

    /// Board power at the end of the cell.
    #[must_use]
    pub const fn power_at_end(&self) -> &Recorded<PowerMilliwatts> {
        &self.power_at_end
    }

    #[must_use]
    pub const fn background_load(&self) -> &Recorded<PercentBusy> {
        &self.background_load
    }

    /// Whether the named field was measured on this run.
    #[must_use]
    pub const fn is_available(&self, field: EnvironmentField) -> bool {
        match field {
            EnvironmentField::Hardware => self.hardware.is_available(),
            EnvironmentField::Driver => self.driver.is_available(),
            EnvironmentField::ShaderClockMhz => self.shader_clock_mhz.is_available(),
            EnvironmentField::TemperatureCelsiusAtStart => {
                self.temperature_celsius_at_start.is_available()
            }
            EnvironmentField::TemperatureCelsiusAtEnd => {
                self.temperature_celsius_at_end.is_available()
            }
            EnvironmentField::PowerAtStart => self.power_at_start.is_available(),
            EnvironmentField::PowerAtEnd => self.power_at_end.is_available(),
            EnvironmentField::BackgroundLoad => self.background_load.is_available(),
        }
    }

    /// The first of `required` this run could not answer, if any.
    ///
    /// Used by `GateResult::admit` and by nothing else: this is the gate-only half of the
    /// requirement, and a [`DiagnosticObservation`](crate::record::DiagnosticObservation) never
    /// consults it.
    #[must_use]
    pub fn first_missing(&self, required: &[EnvironmentField]) -> Option<EnvironmentField> {
        required
            .iter()
            .copied()
            .find(|field| !self.is_available(*field))
    }

    /// How many of the eight optional fields this run could answer, for a report that wants to say
    /// how much of the environment it actually knows.
    #[must_use]
    pub const fn available_fields(&self) -> u32 {
        self.hardware.is_available() as u32
            + self.driver.is_available() as u32
            + self.shader_clock_mhz.is_available() as u32
            + self.temperature_celsius_at_start.is_available() as u32
            + self.temperature_celsius_at_end.is_available() as u32
            + self.power_at_start.is_available() as u32
            + self.power_at_end.is_available() as u32
            + self.background_load.is_available() as u32
    }
}

impl fmt::Display for EnvironmentRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} hardware={} driver={} clock={} temperature-at-start={} temperature-at-end={} \
             power-at-start={} power-at-end={} background={}",
            self.host,
            self.hardware,
            self.driver,
            self.shader_clock_mhz,
            self.temperature_celsius_at_start,
            self.temperature_celsius_at_end,
            self.power_at_start,
            self.power_at_end,
            self.background_load
        )
    }
}
