// =============================================================================
// File: discovery.rs
// Description: Fail-closed discovery of the machine's RDNA4 cards (found in the KFD topology, addressed by PCI
//              address) through KFD UAPI and sysfs.
// Example: probe_primary().and_then(|profile| validate_primary(&profile))
// =============================================================================

use crate::uapi::{self, KfdIoctlGetVersionArgs};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

// ADR-0030: software versions (kernel release, KFD ioctl minor, MEC/SDMA firmware) are observed
// provenance only. Nothing below pins, compares or rechecks them.
//
// ADR-0030 point 6: a card is found in the KFD topology by what it is (an AMD card of an RDNA4
// target), addressed by its PCI address and checked by vendor and `gfx_target_version`. Every
// number the kernel or the driver assigns to it — KFD `gpu_id`, DRM render minor, context-save and
// control-stack sizes, SIMD/wave geometry — is read from sysfs at start-up and used as observed.
// None of them is compared with a remembered value, and no address is written in this file: a
// machine's cards are where that machine has them (owner, 2026-11-28).

/// Where the driver lists the machine's GPU nodes.
const HOST_TOPOLOGY: &str = "/sys/class/kfd/kfd/topology/nodes";

/// **The RDNA4 cards of this machine, by PCI address, ascending; read once a process.** A slot of
/// [`Device::ALL`] is a position in this list: the first card found is [`Device::First`], the next
/// [`Device::Second`]. A slot the machine has no card for is `None`, and cards past the last slot
/// are not opened by this process.
static HOST_CARDS: std::sync::OnceLock<[Option<&'static str>; Device::COUNT]> =
    std::sync::OnceLock::new();

fn host_cards() -> &'static [Option<&'static str>; Device::COUNT] {
    HOST_CARDS.get_or_init(|| {
        let mut slots = [None; Device::COUNT];
        for (slot, address) in slots.iter_mut().zip(rdna4_cards(Path::new(HOST_TOPOLOGY))) {
            *slot = Some(&*Box::leak(address.into_boxed_str()));
        }
        slots
    })
}

/// **The RDNA4 cards a KFD topology lists**, as PCI addresses in ascending order: every GPU node
/// whose vendor is AMD and whose target is one of [`RDNA4_GFX_TARGET_VERSIONS`]. A node that cannot
/// be read, a CPU node (`gpu_id` zero) and a card of another generation are not cards of this
/// backend; a topology that cannot be read lists none. What is wrong with a card found here is the
/// probe's to say, by name ([`probe`]).
fn rdna4_cards(topology: &Path) -> Vec<String> {
    let mut found: Vec<(u32, u32)> = Vec::new();
    let Ok(nodes) = fs::read_dir(topology) else {
        return Vec::new();
    };
    for node in nodes.filter_map(Result::ok) {
        let path = node.path();
        let is_gpu = fs::read_to_string(path.join("gpu_id"))
            .ok()
            .and_then(|text| text.trim().parse::<u32>().ok())
            .is_some_and(|gpu_id| gpu_id != 0);
        let Ok(text) = fs::read_to_string(path.join("properties")) else {
            continue;
        };
        let properties = parse_properties(&text);
        let value = |name: &str| observed(&properties, name);
        if is_gpu
            && value("vendor_id") == Some(EXPECTED_VENDOR_ID)
            && value("gfx_target_version")
                .is_some_and(|target| RDNA4_GFX_TARGET_VERSIONS.contains(&target))
            && let (Some(domain), Some(location)) = (value("domain"), value("location_id"))
        {
            found.push((domain, location));
        }
    }
    found.sort_unstable();
    found.dedup();
    found
        .into_iter()
        .map(|(domain, location)| {
            format!(
                "{domain:04x}:{:02x}:{:02x}.{}",
                (location >> 8) & 0xff,
                (location >> 3) & 0x1f,
                location & 0x7
            )
        })
        .collect()
}

/// **The addresses a host test places its cards at** where the machine it runs on has no card for
/// a slot (a build machine has none): fixtures of a temporary sysfs tree, never read from a host.
/// They lie in a PCI domain no machine's card is in, so a fixture is never the address of a card
/// the machine does have (a machine with one card answers its own for the first slot and a fixture
/// for the second).
#[cfg(test)]
const FIXTURE_BDF: [&str; Device::COUNT] = ["ffff:03:00.0", "ffff:07:00.0"];

/// What a slot's address reads as where the machine has no card for it.
#[cfg(not(test))]
const ABSENT_BDF: [&str; Device::COUNT] = ["(no RDNA4 card)", "(no second RDNA4 card)"];

/// The position in [`Device::ALL`] of the card [`Device::select`] named.
static SELECTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Which of the machine's cards the runtime is to use: a position in the list the topology gave
/// ([`host_cards`]). A machine with one card has only the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    First,
    Second,
}

impl Device {
    /// How many cards one process opens at most. How many this machine has is
    /// [`Self::present`].
    pub const COUNT: usize = 2;

    /// Every card, once, in the order the runtime acquires them.
    ///
    /// One list, and everything sized per card is sized from it: a card's slot in the process's
    /// render nodes and in its per-card opens is an index into this.
    pub const ALL: [Self; Self::COUNT] = [Self::First, Self::Second];

    /// **A variant added to this enum lands here as a compile error, beside the list.**
    ///
    /// Nothing calls this and its answer is thrown away. Its match is exhaustive, so a third card
    /// does not compile until somebody writes an arm here — next to [`Self::ALL`] and
    /// [`Self::COUNT`], which is where they then have to look.
    ///
    /// **It does not prove membership, and an earlier version of this comment said it did.** An arm
    /// reading `Self::Third => Self::ALL[0]` compiles: the index is in range and nothing compares
    /// the entry it names with `self`. What actually keeps a card that is not in the list from
    /// being given somebody else's slot is that the slot is *looked up* in the list — see
    /// `card_slot` in `crate::submit` — and a card the list does not contain has no slot and is
    /// refused.
    const fn _every_variant_is_listed(self) -> Self {
        match self {
            Self::First => Self::ALL[0],
            Self::Second => Self::ALL[1],
        }
    }

    /// **The card this process runs on**: the one [`Self::select`] named (`tenta --devices <card>`,
    /// or the first card a span lists), the first card until then.
    #[must_use]
    pub fn selected() -> Self {
        Self::ALL[SELECTED.load(std::sync::atomic::Ordering::Relaxed) % Self::COUNT]
    }

    /// **Names the card this process runs on**, before any card is opened: the host's
    /// `--devices <card>` (or a span's first card). Every later [`Self::selected`] answers it.
    pub fn select(self) {
        let position = Self::ALL.iter().position(|card| *card == self).unwrap_or(0);
        SELECTED.store(position, std::sync::atomic::Ordering::Relaxed);
    }

    const fn slot(self) -> usize {
        match self {
            Self::First => 0,
            Self::Second => 1,
        }
    }

    /// **Whether this machine has a card in this slot.**
    #[must_use]
    pub fn is_present(self) -> bool {
        host_cards()[self.slot()].is_some()
    }

    /// **The cards this machine has**, in the order the runtime acquires them: one, two or none.
    #[must_use]
    pub fn present() -> Vec<Self> {
        Self::ALL
            .into_iter()
            .filter(|card| card.is_present())
            .collect()
    }

    /// **The card's PCI address**, as the topology reported it when this process first asked. A
    /// slot the machine has no card for reads as a text that is no address, and every lookup of it
    /// is refused by name ([`DiscoveryError::CardAbsent`]). (A test build answers a fixture address
    /// there instead, so a host test builds its temporary tree on any machine.)
    #[must_use]
    pub fn bdf(self) -> &'static str {
        let slot = self.slot();
        #[cfg(test)]
        let absent = FIXTURE_BDF[slot];
        #[cfg(not(test))]
        let absent = ABSENT_BDF[slot];
        host_cards()[slot].unwrap_or(absent)
    }

    /// The card's PCI address, split into the fields a KFD topology node reports it with.
    pub(crate) fn pci_address(self) -> Result<PciAddress, DiscoveryError> {
        #[cfg(not(test))]
        if !self.is_present() {
            return Err(DiscoveryError::CardAbsent {
                second: self.slot() != 0,
            });
        }
        PciAddress::parse(self.bdf()).ok_or_else(|| {
            DiscoveryError::MalformedProperty(format!(
                "the card selector {} is not a PCI address of the form dddd:bb:dd.f",
                self.bdf()
            ))
        })
    }

    #[must_use]
    pub const fn other(self) -> Self {
        match self {
            Self::First => Self::Second,
            Self::Second => Self::First,
        }
    }
}

/// A PCI address (`domain:bus:device.function`), as amdkfd reports it in a topology node.
///
/// amdkfd writes `domain` as `pci_domain_nr` and `location_id` as `pci_dev_id`, which is
/// `(bus << 8) | devfn` with `devfn = (device << 3) | function`. On this machine `0000:03:00.0`
/// reports `domain 0` and `location_id 768`, and `0000:07:00.0` reports `domain 0` and
/// `location_id 1792`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PciAddress {
    domain: u32,
    bus: u8,
    device: u8,
    function: u8,
}

impl PciAddress {
    /// Parses the canonical Linux spelling `D:BB:DD.F`, and nothing else.
    ///
    /// - the domain is either exactly four lowercase hex digits, or five to eight whose first digit
    ///   is not `0` (a wide domain, spelled without the leading zeros a noncanonical text would add);
    /// - the bus is exactly two lowercase hex digits;
    /// - the device is exactly two lowercase hex digits, at most `1f`;
    /// - the function is exactly one digit `0` to `7`.
    ///
    /// `None` is "malformed": an uppercase digit, a sign, whitespace or a newline anywhere, a
    /// non-ASCII byte, a missing or extra part. Digits are decoded by [`lowercase_hex_digit`], a
    /// closed per-byte table, because the standard radix parser admits uppercase and a leading `+`.
    /// This is the one PCI text parser of the crate (ADR-0031): the card selectors and the opened
    /// identity report both read addresses through it.
    #[must_use]
    pub(crate) fn parse(bdf: &str) -> Option<Self> {
        let (domain, rest) = bdf.split_once(':')?;
        let (bus, rest) = rest.split_once(':')?;
        let (device, function) = rest.split_once('.')?;
        let domain = match domain.as_bytes() {
            digits @ [_, _, _, _] => lowercase_hex(digits)?,
            digits @ [first, ..] if (5..=8).contains(&digits.len()) && *first != b'0' => {
                lowercase_hex(digits)?
            }
            _ => return None,
        };
        let address = Self {
            domain,
            bus: u8::try_from(lowercase_hex(exactly(bus, 2)?)?).ok()?,
            device: u8::try_from(lowercase_hex(exactly(device, 2)?)?).ok()?,
            function: u8::try_from(lowercase_hex(exactly(function, 1)?)?).ok()?,
        };
        (address.device <= 31 && address.function <= 7).then_some(address)
    }

    #[must_use]
    pub(crate) const fn domain(self) -> u32 {
        self.domain
    }

    #[must_use]
    pub(crate) const fn bus(self) -> u8 {
        self.bus
    }

    #[must_use]
    pub(crate) const fn device(self) -> u8 {
        self.device
    }

    #[must_use]
    pub(crate) const fn function(self) -> u8 {
        self.function
    }

    /// The `location_id` amdkfd reports for this address: `(bus << 8) | (device << 3) | function`.
    #[must_use]
    pub(crate) const fn kfd_location_id(self) -> u32 {
        ((self.bus as u32) << 8) | ((self.device as u32) << 3) | self.function as u32
    }
}

/// The bytes of `text` when it is exactly `length` bytes long.
fn exactly(text: &str, length: usize) -> Option<&[u8]> {
    (text.len() == length).then_some(text.as_bytes())
}

/// The value of one lowercase hexadecimal digit: `0`-`9` and `a`-`f`, nothing else.
const fn lowercase_hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

/// The value of lowercase hexadecimal digits. Every caller passes one to eight of them, which is
/// what [`PciAddress::parse`]'s grammar bounds, so the value always fits in 32 bits; the bound is
/// the grammar's and is not restated here.
fn lowercase_hex(digits: &[u8]) -> Option<u32> {
    digits.iter().try_fold(0_u32, |value, &byte| {
        Some((value << 4) | u32::from(lowercase_hex_digit(byte)?))
    })
}

pub const EXPECTED_DRIVER: &str = "amdgpu";
/// **The instruction-set targets this backend emits for: RDNA4, both chips.** `120001` (`gfx1201`)
/// is the larger chip, the Radeon AI PRO R9700 and the RX 9070 family; `120000` (`gfx1200`) is the
/// smaller, the RX 9060 family. The two are one instruction set (GFX12: the same processor features
/// in the compiler's target table), so one emitted program serves both. A card is admitted by its
/// target and never by a list of devices (owner, 2026-11-28); only the R9700 has run here.
pub const RDNA4_GFX_TARGET_VERSIONS: [u32; 2] = [120000, 120001];
pub const EXPECTED_VENDOR_ID: u32 = 0x1002;
/// The card every measurement of this backend was taken on, as it reports itself: fixtures are
/// built from it. Nothing compares a probed card with either number.
pub const R9700_GFX_TARGET_VERSION: u32 = 120001;
pub const R9700_DEVICE_ID: u32 = 0x7551;

/// One card as this process found it.
///
/// Three kinds of field, and the comparison in [`classified`] decides which is which:
///
/// - **Checked**: KFD major, BDF, driver, render-node ownership, topology location against the BDF,
///   gfx target (one of [`RDNA4_GFX_TARGET_VERSIONS`]) and vendor.
/// - **Discovered** (ADR-0030 point 6): `gpu_id`, `domain`, `location_id`, `drm_render_minor`, the
///   SIMD geometry, `cwsr_size` and `ctl_stack_size`. They are what the runtime sends to the kernel;
///   the probe refuses a missing, unparsable or unusable value, and nothing compares them with a
///   remembered one.
/// - **Observed provenance**: kernel release, KFD minor, firmware, PCI revision, wave-front size
///   and the PCI device id (which board of the generation it is: every RDNA4 board is admitted).
///   Nothing the runtime emits or sends depends on them, so they never refuse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetProfile {
    /// Observed provenance only (ADR-0030); `None` when the host did not report it. It also keys
    /// the installed-header search.
    pub kernel_release: Option<String>,
    /// The major version is compared; the minor is observed provenance only (ADR-0030).
    pub kfd_version: KfdIoctlGetVersionArgs,
    pub bdf: String,
    pub driver: String,
    /// Observed only: the emitted code targets `gfx_target_version`, not a silicon stepping.
    /// `None` when the PCI entry did not report a readable revision.
    pub pci_revision: Option<u8>,
    pub render_device_matches_bdf: bool,
    /// Discovered: the KFD identity of the topology node whose PCI location is `bdf`.
    pub gpu_id: u32,
    pub gfx_target_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    /// Discovered: the PCI domain the topology node reports.
    pub domain: u32,
    /// Discovered: the PCI location the topology node reports, `(bus << 8) | devfn`.
    pub location_id: u32,
    /// Discovered: the render node the topology node names, checked to belong to `bdf`.
    pub drm_render_minor: u32,
    /// Observed provenance only (ADR-0030); `None` when the topology does not report it.
    pub fw_version: Option<u32>,
    /// Observed provenance only (ADR-0030); `None` when the topology does not report it.
    pub sdma_fw_version: Option<u32>,
    /// Observed only: nothing the runtime sends uses it.
    pub wave_front_size: Option<u32>,
    pub simd_count: u32,
    pub simd_per_cu: u32,
    pub max_waves_per_simd: u32,
    pub cwsr_size: u32,
    pub ctl_stack_size: u32,
}

#[derive(Debug)]
pub enum DiscoveryError {
    Io(io::Error),
    /// The card is not in this machine: no GPU node of the KFD topology reports its PCI address.
    ///
    /// **This is the refusal a host missing a card meets first**, ahead of every other read this
    /// module names. It names the card and the topology it searched.
    CardNotFound {
        bdf: &'static str,
        topology: PathBuf,
    },
    /// This machine has no RDNA4 card for the slot asked: none at all, or no second one.
    CardAbsent {
        second: bool,
    },
    /// Two GPU nodes of the KFD topology report the same PCI address, so neither can be taken for
    /// the card.
    AmbiguousCard {
        bdf: &'static str,
        first: PathBuf,
        second: PathBuf,
    },
    /// A file a probe reads could not be read.
    ///
    /// The path travels with it, because `std::io::Error` carries none, and a bare errno is what a
    /// host missing one of the two cards used to be told. `bdf` names the card the probe was
    /// **for**, which is not always the card the file belongs to: the topology scan walks every node
    /// looking for one, and a node it could not read may be the other card's or the CPU's. The
    /// message says "while probing" rather than "of" for that reason.
    ///
    /// Shaped like [`crate::uapi::HeaderError::Unreadable`], the same idea in the same crate: the
    /// path is a `PathBuf` and the cause is `error`.
    Unreadable {
        bdf: &'static str,
        path: PathBuf,
        error: String,
    },
    /// A value the runtime needs is missing, unparsable or unusable (for example a zero size).
    ///
    /// `found` is the raw text when there was some, and `None` when the file did not report the
    /// property at all. This is never a comparison with a remembered value (ADR-0030 point 6).
    Property {
        bdf: &'static str,
        path: PathBuf,
        name: &'static str,
        found: Option<String>,
    },
    MalformedProperty(String),
    /// Every checked property that differs, reported all at once. This is the start-up refusal.
    Mismatch(Vec<String>),
}

impl fmt::Display for DiscoveryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "discovery I/O error: {error}"),
            Self::CardNotFound { bdf, topology } => write!(
                formatter,
                "the card {bdf} is not in this machine: no GPU node under {} reports that PCI address",
                topology.display()
            ),
            Self::CardAbsent { second } => write!(
                formatter,
                "this machine has no {}RDNA4 card: {HOST_TOPOLOGY} lists no {}AMD card of target \
                 gfx1200 or gfx1201",
                if *second { "second " } else { "" },
                if *second { "second " } else { "" }
            ),
            Self::AmbiguousCard { bdf, first, second } => write!(
                formatter,
                "the card {bdf} is reported by two KFD topology nodes, {} and {}",
                first.display(),
                second.display()
            ),
            Self::Unreadable { bdf, path, error } => {
                write!(
                    formatter,
                    "while probing the card {bdf}, {} could not be read: {error}",
                    path.display()
                )
            }
            Self::Property {
                bdf,
                path,
                name,
                found,
            } => match found {
                Some(found) => write!(
                    formatter,
                    "while probing the card {bdf}, {} reports {name} {found:?}, which is not a usable value",
                    path.display()
                ),
                None => write!(
                    formatter,
                    "while probing the card {bdf}, {} does not report {name}",
                    path.display()
                ),
            },
            Self::MalformedProperty(property) => {
                write!(formatter, "missing or invalid KFD property: {property}")
            }
            Self::Mismatch(reasons) => {
                write!(formatter, "profile mismatch: {}", reasons.join(", "))
            }
        }
    }
}

impl std::error::Error for DiscoveryError {}

impl DiscoveryError {
    /// The `io::ErrorKind` this refusal keeps when it crosses into an `io::Error`.
    ///
    /// A refusal that came from a file carries the kind that file's read produced — a bare seat
    /// stays `NotFound` — and one this module decided for itself is `Other`, because there is no
    /// underlying operation whose kind it could claim.
    #[must_use]
    pub fn io_kind(&self) -> io::ErrorKind {
        match self {
            Self::Io(error) => error.kind(),
            Self::CardNotFound { .. } | Self::CardAbsent { .. } | Self::Unreadable { .. } => {
                io::ErrorKind::NotFound
            }
            _ => io::ErrorKind::Other,
        }
    }
}

impl From<io::Error> for DiscoveryError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

/// The sysfs directories discovery reads, so a test can hand it a temporary tree.
#[derive(Clone, Debug)]
struct Sysfs {
    topology: PathBuf,
    pci_devices: PathBuf,
    drm_class: PathBuf,
}

impl Sysfs {
    fn host() -> Self {
        Self {
            topology: PathBuf::from(HOST_TOPOLOGY),
            pci_devices: PathBuf::from("/sys/bus/pci/devices"),
            drm_class: PathBuf::from("/sys/class/drm"),
        }
    }
}

/// The KFD topology node of one card, found by its PCI address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardNode {
    /// The topology node directory.
    pub node: PathBuf,
    /// The KFD identity the kernel assigned to the card on this boot.
    pub gpu_id: u32,
    /// The render node the topology names for the card. [`probe`] also checks that it belongs to
    /// the card's PCI device; this lookup alone does not.
    pub drm_render_minor: u32,
}

/// Finds the card's KFD topology node by its PCI address, reading sysfs only.
///
/// Opens no device. It is what a caller uses when it needs the discovered `gpu_id` of a card without
/// probing it — to enumerate it, or to name the other card.
pub fn locate(device: Device) -> Result<CardNode, DiscoveryError> {
    locate_in(&Sysfs::host(), device)
}

fn locate_in(sysfs: &Sysfs, device: Device) -> Result<CardNode, DiscoveryError> {
    let found = find_node(&sysfs.topology, device)?;
    let listing = found.path.join("properties");
    let properties = parse_properties(&found.properties);
    Ok(CardNode {
        drm_render_minor: required(&properties, "drm_render_minor", device, &listing)?,
        node: found.path,
        gpu_id: found.gpu_id,
    })
}

/// **The bytes of `device`'s local memory as its KFD topology node lists them** (its first memory bank's
/// `size_in_bytes`), read without opening the card; `None` where the node or the figure cannot be read.
#[must_use]
pub fn card_memory_bytes(device: Device) -> Option<u64> {
    let node = locate(device).ok()?.node;
    let contents = std::fs::read_to_string(node.join("mem_banks/0/properties")).ok()?;
    parse_properties(&contents)
        .get("size_in_bytes")
        .and_then(|figure| figure.parse().ok())
}

pub fn probe_primary() -> Result<TargetProfile, DiscoveryError> {
    probe(Device::selected())
}

pub fn probe(device: Device) -> Result<TargetProfile, DiscoveryError> {
    let kfd = File::open("/dev/kfd").map_err(|error| DiscoveryError::Unreadable {
        bdf: device.bdf(),
        path: PathBuf::from("/dev/kfd"),
        error: error.to_string(),
    })?;
    let kfd_version = uapi::get_version(&kfd)?;
    // Provenance only (ADR-0030): a host that does not name its kernel still opens the card.
    let kernel_release = fs::read_to_string("/proc/sys/kernel/osrelease")
        .ok()
        .map(|release| release.trim().to_owned())
        .filter(|release| !release.is_empty());
    probe_with(kernel_release, kfd_version, device)
}

/// [`probe`] without opening `/dev/kfd`, for a caller that already holds the KFD version.
pub(crate) fn probe_with(
    kernel_release: Option<String>,
    kfd_version: KfdIoctlGetVersionArgs,
    device: Device,
) -> Result<TargetProfile, DiscoveryError> {
    probe_sysfs(&Sysfs::host(), kernel_release, kfd_version, device)
}

fn probe_sysfs(
    sysfs: &Sysfs,
    kernel_release: Option<String>,
    kfd_version: KfdIoctlGetVersionArgs,
    device: Device,
) -> Result<TargetProfile, DiscoveryError> {
    let mut profile = probe_topology(&sysfs.topology, kernel_release, kfd_version, device)?;
    let pci_path = sysfs.pci_devices.join(device.bdf());
    // **Every read below names the card and the file.** `std::io::Error` carries neither, so a bare
    // `?` here answered "No such file or directory (os error 2)" for a card that is not in the
    // machine — no card, no path, no file.
    let unreadable = |path: &Path, error: io::Error| DiscoveryError::Unreadable {
        bdf: device.bdf(),
        path: path.to_path_buf(),
        error: error.to_string(),
    };
    // The PCI device has to exist before anything is said about it.
    let canonical_pci =
        fs::canonicalize(&pci_path).map_err(|error| unreadable(&pci_path, error))?;
    // Observed only: a revision the entry does not report does not stop the card.
    profile.pci_revision = fs::read_to_string(pci_path.join("revision"))
        .ok()
        .and_then(|revision| u8::from_str_radix(revision.trim().trim_start_matches("0x"), 16).ok());
    let driver_link = pci_path.join("driver");
    profile.driver = fs::read_link(&driver_link)
        .map_err(|error| unreadable(&driver_link, error))?
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| DiscoveryError::MalformedProperty("driver".to_owned()))?
        .to_owned();
    // The render node the topology names has to be this PCI device's, read two ways: the PCI
    // device's own `drm` directory lists exactly that render node, and the DRM class entry of that
    // render node resolves to this PCI device.
    let drm_directory = pci_path.join("drm");
    let mut owned_render_minors = Vec::new();
    for entry in fs::read_dir(&drm_directory).map_err(|error| unreadable(&drm_directory, error))? {
        let entry = entry.map_err(|error| unreadable(&drm_directory, error))?;
        if let Some(minor) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.strip_prefix("renderD"))
        {
            owned_render_minors.push(minor.parse::<u32>().map_err(|_| {
                DiscoveryError::Property {
                    bdf: device.bdf(),
                    path: entry.path(),
                    name: "render node",
                    found: Some(minor.to_owned()),
                }
            })?);
        }
    }
    let render_link = sysfs
        .drm_class
        .join(format!("renderD{}", profile.drm_render_minor))
        .join("device");
    let canonical_render =
        fs::canonicalize(&render_link).map_err(|error| unreadable(&render_link, error))?;
    profile.render_device_matches_bdf =
        owned_render_minors == [profile.drm_render_minor] && canonical_render == canonical_pci;
    Ok(profile)
}

fn probe_topology(
    root: &Path,
    kernel_release: Option<String>,
    kfd_version: KfdIoctlGetVersionArgs,
    device: Device,
) -> Result<TargetProfile, DiscoveryError> {
    let found = find_node(root, device)?;
    let listing = found.path.join("properties");
    let properties = parse_properties(&found.properties);
    let value = |name: &'static str| required(&properties, name, device, &listing);
    let nonzero = |name: &'static str| required_nonzero(&properties, name, device, &listing);
    let simd_count = nonzero("simd_count")?;
    let simd_per_cu = nonzero("simd_per_cu")?;
    let max_waves_per_simd = nonzero("max_waves_per_simd")?;
    // The queue descriptor is written with `simd_count / simd_per_cu - 1` compute units and
    // `simd_per_cu * max_waves_per_simd - 1` waves, so both have to be representable.
    let unusable = |name: &'static str, found: u32| DiscoveryError::Property {
        bdf: device.bdf(),
        path: listing.clone(),
        name,
        found: Some(found.to_string()),
    };
    if simd_count < simd_per_cu {
        return Err(unusable("simd_count", simd_count));
    }
    if simd_per_cu.checked_mul(max_waves_per_simd).is_none() {
        return Err(unusable("max_waves_per_simd", max_waves_per_simd));
    }
    Ok(TargetProfile {
        kernel_release,
        kfd_version,
        bdf: device.bdf().to_owned(),
        driver: String::new(),
        pci_revision: None,
        render_device_matches_bdf: false,
        gpu_id: found.gpu_id,
        gfx_target_version: value("gfx_target_version")?,
        vendor_id: value("vendor_id")?,
        device_id: value("device_id")?,
        domain: value("domain")?,
        location_id: value("location_id")?,
        drm_render_minor: value("drm_render_minor")?,
        fw_version: observed(&properties, "fw_version"),
        sdma_fw_version: observed(&properties, "sdma_fw_version"),
        wave_front_size: observed(&properties, "wave_front_size"),
        simd_count,
        simd_per_cu,
        max_waves_per_simd,
        cwsr_size: nonzero("cwsr_size")?,
        ctl_stack_size: nonzero("ctl_stack_size")?,
    })
}

/// A topology node that reports the card's PCI address, with the text of its `properties`.
struct FoundNode {
    path: PathBuf,
    gpu_id: u32,
    properties: String,
}

/// The one GPU node of the KFD topology whose `domain` and `location_id` are the card's PCI address.
///
/// **Matched by address, never by `gpu_id`, node index or order.** The kernel numbers nodes and
/// assigns `gpu_id` itself, and both can move with a kernel, driver, firmware or BIOS update
/// (ADR-0030 point 6). A node whose `gpu_id` is zero has no GPU (it is a CPU node) and is skipped.
/// Two GPU nodes reporting the same address are refused rather than one of them picked.
fn find_node(root: &Path, device: Device) -> Result<FoundNode, DiscoveryError> {
    let address = device.pci_address()?;
    let unreadable = |path: &Path, error: io::Error| DiscoveryError::Unreadable {
        bdf: device.bdf(),
        path: path.to_path_buf(),
        error: error.to_string(),
    };
    let mut nodes = Vec::new();
    for entry in fs::read_dir(root).map_err(|error| unreadable(root, error))? {
        nodes.push(entry.map_err(|error| unreadable(root, error))?.path());
    }
    nodes.sort();
    let mut found: Option<FoundNode> = None;
    for path in nodes {
        let gpu_id_path = path.join("gpu_id");
        let text =
            fs::read_to_string(&gpu_id_path).map_err(|error| unreadable(&gpu_id_path, error))?;
        let gpu_id = text
            .trim()
            .parse::<u32>()
            .map_err(|_| DiscoveryError::Property {
                bdf: device.bdf(),
                path: gpu_id_path.clone(),
                name: "gpu_id",
                found: Some(text.trim().to_owned()),
            })?;
        if gpu_id == 0 {
            continue;
        }
        let listing = path.join("properties");
        let properties =
            fs::read_to_string(&listing).map_err(|error| unreadable(&listing, error))?;
        let parsed = parse_properties(&properties);
        let domain = required(&parsed, "domain", device, &listing)?;
        let location_id = required(&parsed, "location_id", device, &listing)?;
        if domain != address.domain() || location_id != address.kfd_location_id() {
            continue;
        }
        if let Some(first) = &found {
            return Err(DiscoveryError::AmbiguousCard {
                bdf: device.bdf(),
                first: first.path.clone(),
                second: path,
            });
        }
        found = Some(FoundNode {
            path,
            gpu_id,
            properties,
        });
    }
    found.ok_or_else(|| DiscoveryError::CardNotFound {
        bdf: device.bdf(),
        topology: root.to_path_buf(),
    })
}

fn parse_properties(contents: &str) -> BTreeMap<&str, &str> {
    contents
        .lines()
        .filter_map(|line| line.split_once(' '))
        .collect()
}

/// A provenance-only property: absent or unparsable is recorded as not reported, never refused.
fn observed(properties: &BTreeMap<&str, &str>, name: &str) -> Option<u32> {
    properties.get(name).and_then(|value| value.parse().ok())
}

/// A property the runtime needs: absent or unparsable is a refusal naming the card and the file.
fn required(
    properties: &BTreeMap<&str, &str>,
    name: &'static str,
    device: Device,
    listing: &Path,
) -> Result<u32, DiscoveryError> {
    let raw = properties.get(name);
    raw.and_then(|value| value.parse().ok())
        .ok_or_else(|| DiscoveryError::Property {
            bdf: device.bdf(),
            path: listing.to_path_buf(),
            name,
            found: raw.map(|value| (*value).to_owned()),
        })
}

/// A size or count the runtime sends to the kernel: it must also be nonzero.
fn required_nonzero(
    properties: &BTreeMap<&str, &str>,
    name: &'static str,
    device: Device,
    listing: &Path,
) -> Result<u32, DiscoveryError> {
    match required(properties, name, device, listing)? {
        0 => Err(DiscoveryError::Property {
            bdf: device.bdf(),
            path: listing.to_path_buf(),
            name,
            found: Some("0".to_owned()),
        }),
        value => Ok(value),
    }
}

/// One checked property of a card, with both sides of the comparison.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassifiedProperty {
    name: &'static str,
    observed: String,
    expected: String,
}

impl ClassifiedProperty {
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    #[must_use]
    pub fn observed(&self) -> &str {
        &self.observed
    }

    #[must_use]
    pub fn expected(&self) -> &str {
        &self.expected
    }

    #[must_use]
    pub fn agrees(&self) -> bool {
        self.observed == self.expected
    }
}

impl fmt::Display for ClassifiedProperty {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}: {}, expected {}",
            self.name, self.observed, self.expected
        )
    }
}

/// How many properties start-up checks.
///
/// Twenty-one [`TargetProfile`] fields. Six are observed software versions, the board's device id or
/// unused hardware facts and never compared (ADR-0030), and nine are discovered numbers the kernel
/// or driver assigns (ADR-0030 point 6) and never compared with a remembered value; `kfd_version`
/// contributes only its major, and `domain` with `location_id` form one check against the BDF:
/// seven entries. The array
/// in `classified` is this long, so adding an entry without moving this number is a compilation
/// error in the same way that adding a field without deciding about it is.
pub const CLASSIFIED_PROPERTIES: usize = 7;

/// What a card of another generation is told this backend emits for.
const RDNA4_TARGETS_TEXT: &str = "120000 or 120001 (RDNA4)";

fn classify<T: fmt::Display>(name: &'static str, observed: T, expected: T) -> ClassifiedProperty {
    ClassifiedProperty {
        name,
        observed: observed.to_string(),
        expected: expected.to_string(),
    }
}

/// Every checked property of one card: what the emitted code and the driver interface depend on,
/// and that the discovered node and render node belong to the selected PCI address.
///
/// **The exhaustive destructuring below is the enforcement.** It has no `..`, so a field added to
/// [`TargetProfile`] stops this function compiling until somebody decides whether it is checked.
/// The software versions and the discovered numbers are bound and deliberately not compared.
#[must_use]
pub fn classified(
    profile: &TargetProfile,
    device: Device,
) -> [ClassifiedProperty; CLASSIFIED_PROPERTIES] {
    let TargetProfile {
        kernel_release: _,
        kfd_version,
        bdf,
        driver,
        pci_revision: _,
        render_device_matches_bdf,
        // Discovered (ADR-0030 point 6): used as observed.
        gpu_id: _,
        gfx_target_version,
        vendor_id,
        // Observed provenance: which board of the generation this is. The emitted code depends
        // on the target above, and every board of it is admitted.
        device_id: _,
        domain,
        location_id,
        drm_render_minor: _,
        fw_version: _,
        sdma_fw_version: _,
        wave_front_size: _,
        simd_count: _,
        simd_per_cu: _,
        max_waves_per_simd: _,
        cwsr_size: _,
        ctl_stack_size: _,
    } = profile;

    // Derived from the selected address, not remembered: a selector that is not an address has no
    // location, and that disagrees with any node.
    let expected_location = device.pci_address().map_or_else(
        |_| format!("no PCI location for {}", device.bdf()),
        |address| {
            format!(
                "domain {} location {}",
                address.domain(),
                address.kfd_location_id()
            )
        },
    );

    [
        classify(
            "KFD major",
            kfd_version.major_version,
            uapi::KFD_IOCTL_MAJOR_VERSION,
        ),
        classify("BDF", bdf.as_str(), device.bdf()),
        classify("driver", driver.as_str(), EXPECTED_DRIVER),
        classify("render node identity", *render_device_matches_bdf, true),
        classify(
            "topology location",
            format!("domain {domain} location {location_id}"),
            expected_location,
        ),
        ClassifiedProperty {
            name: "gfx target",
            observed: gfx_target_version.to_string(),
            expected: if RDNA4_GFX_TARGET_VERSIONS.contains(gfx_target_version) {
                gfx_target_version.to_string()
            } else {
                RDNA4_TARGETS_TEXT.to_owned()
            },
        },
        classify("vendor", *vendor_id, EXPECTED_VENDOR_ID),
    ]
}

/// The software versions a measurement record carries, **read off the machine this process
/// probed**.
///
/// Observed provenance only (ADR-0030): nothing compares these with a remembered value.
///
/// It is a plain value rather than a `tenta_telemetry` type because this crate is not a dependent
/// of that one and must not become one: a backend does not need the measurement vocabulary to
/// report what machine it opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostStamp {
    kernel_release: Option<String>,
    kfd_ioctl_minor: u32,
    gpu_firmware: Option<u32>,
}

impl HostStamp {
    /// Reads the stamp off a probed profile. Never refuses: a version the host did not report is
    /// recorded as unavailable, because no version may stop the engine (ADR-0030).
    #[must_use]
    pub fn of(profile: &TargetProfile) -> Self {
        Self {
            kernel_release: profile.kernel_release.clone(),
            kfd_ioctl_minor: profile.kfd_version.minor_version,
            gpu_firmware: profile.fw_version,
        }
    }

    /// The kernel release this process is running on, when the host reported one.
    #[must_use]
    pub fn kernel_release(&self) -> Option<&str> {
        self.kernel_release.as_deref()
    }

    #[must_use]
    pub const fn kfd_ioctl_minor(&self) -> u32 {
        self.kfd_ioctl_minor
    }

    /// The MEC firmware this process is running on, when the topology reported one.
    #[must_use]
    pub const fn gpu_firmware(&self) -> Option<u32> {
        self.gpu_firmware
    }
}

impl fmt::Display for HostStamp {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "kernel={} kfd-minor={} firmware=",
            self.kernel_release.as_deref().unwrap_or("unreported"),
            self.kfd_ioctl_minor
        )?;
        match self.gpu_firmware {
            Some(firmware) => write!(formatter, "{firmware}"),
            None => formatter.write_str("unreported"),
        }
    }
}

pub fn validate_primary(profile: &TargetProfile) -> Result<(), DiscoveryError> {
    validate(profile, Device::selected())
}

/// The start-up gate: every checked property of the card the runtime was pointed at, reported all
/// at once.
///
/// **It is driven by [`classified`] rather than by a second hand-written table**, so a property that
/// is checked at all is a property this function checks, by construction. Software versions and
/// discovered numbers are not among them (ADR-0030).
pub fn validate(profile: &TargetProfile, device: Device) -> Result<(), DiscoveryError> {
    let mismatches: Vec<String> = classified(profile, device)
        .iter()
        .filter(|property| !property.agrees())
        .map(ToString::to_string)
        .collect();
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(DiscoveryError::Mismatch(mismatches))
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// A temporary sysfs: a KFD topology, PCI device entries and DRM class entries, laid out the way
    /// this machine lays them out, so discovery runs on a host with no card in it.
    struct FakeHost {
        root: PathBuf,
        next_node: usize,
    }

    /// One card as a fake topology node reports it. Every number is deliberately unlike what this
    /// machine's kernel assigned today, so a match that only works with today's numbers fails.
    #[derive(Clone)]
    struct FakeCard {
        bdf: &'static str,
        gpu_id: u32,
        domain: u32,
        location_id: u32,
        render_minor: u32,
        vendor_id: u32,
        device_id: u32,
        gfx_target_version: u32,
        cwsr_size: u32,
        ctl_stack_size: u32,
        simd_count: u32,
        simd_per_cu: u32,
        max_waves_per_simd: u32,
        /// Extra `properties` lines, appended verbatim.
        extra: &'static str,
        /// Properties left out of the node.
        omit: &'static [&'static str],
    }

    /// One deliberate change to a fixture card.
    type CardEdit = fn(&mut FakeCard);

    impl FakeCard {
        fn r9700(bdf: &'static str, gpu_id: u32, render_minor: u32) -> Self {
            let address = PciAddress::parse(bdf).expect("a fixture address");
            Self {
                bdf,
                gpu_id,
                domain: address.domain(),
                location_id: address.kfd_location_id(),
                render_minor,
                vendor_id: EXPECTED_VENDOR_ID,
                device_id: R9700_DEVICE_ID,
                gfx_target_version: R9700_GFX_TARGET_VERSION,
                cwsr_size: 1_048_576,
                ctl_stack_size: 8_192,
                simd_count: 64,
                simd_per_cu: 4,
                max_waves_per_simd: 8,
                extra: "fw_version 1\nsdma_fw_version 2\nwave_front_size 16\n",
                omit: &[],
            }
        }
    }

    impl FakeHost {
        fn new(tag: u32) -> Self {
            let root = std::env::temp_dir().join(format!(
                "tenta-sysfs-{}-{tag}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = fs::remove_dir_all(&root);
            for directory in ["topology", "pci", "drm"] {
                fs::create_dir_all(root.join(directory)).expect("a temporary sysfs");
            }
            let mut host = Self { root, next_node: 0 };
            // A CPU node first, the way amdkfd lists it: gpu_id 0 and a zero location.
            host.node("0", "domain 0\nlocation_id 0\ndrm_render_minor 0\n");
            host
        }

        fn sysfs(&self) -> Sysfs {
            Sysfs {
                topology: self.root.join("topology"),
                pci_devices: self.root.join("pci"),
                drm_class: self.root.join("drm"),
            }
        }

        fn node(&mut self, gpu_id: &str, properties: &str) -> PathBuf {
            let node = self.root.join("topology").join(self.next_node.to_string());
            self.next_node += 1;
            fs::create_dir_all(&node).expect("a topology node");
            fs::write(node.join("gpu_id"), format!("{gpu_id}\n")).expect("gpu_id");
            fs::write(node.join("properties"), properties).expect("properties");
            node
        }

        /// The PCI entry of `bdf`, bound to `amdgpu`, owning `renderD<render_minor>`.
        fn pci_device(&self, bdf: &str, render_minor: u32) {
            let pci = self.root.join("pci").join(bdf);
            fs::create_dir_all(pci.join("drm").join(format!("renderD{render_minor}")))
                .expect("a PCI device");
            fs::create_dir_all(self.root.join("drivers").join(EXPECTED_DRIVER)).expect("driver");
            let _ = std::os::unix::fs::symlink(
                self.root.join("drivers").join(EXPECTED_DRIVER),
                pci.join("driver"),
            );
            fs::write(pci.join("revision"), "0xc0\n").expect("revision");
        }

        /// `/sys/class/drm/renderD<minor>/device`, resolving to the PCI entry of `owner`.
        fn render_node(&self, minor: u32, owner: &str) {
            let entry = self.root.join("drm").join(format!("renderD{minor}"));
            fs::create_dir_all(&entry).expect("a DRM class entry");
            let link = entry.join("device");
            let _ = fs::remove_file(&link);
            std::os::unix::fs::symlink(self.root.join("pci").join(owner), link)
                .expect("the render node's device link");
        }

        /// The topology node of a card, and nothing else.
        fn topology_node(&mut self, card: &FakeCard) -> PathBuf {
            let mut properties = String::new();
            for (name, value) in [
                ("domain", card.domain),
                ("location_id", card.location_id),
                ("drm_render_minor", card.render_minor),
                ("vendor_id", card.vendor_id),
                ("device_id", card.device_id),
                ("gfx_target_version", card.gfx_target_version),
                ("cwsr_size", card.cwsr_size),
                ("ctl_stack_size", card.ctl_stack_size),
                ("simd_count", card.simd_count),
                ("simd_per_cu", card.simd_per_cu),
                ("max_waves_per_simd", card.max_waves_per_simd),
            ] {
                if !card.omit.contains(&name) {
                    properties.push_str(&format!("{name} {value}\n"));
                }
            }
            properties.push_str(card.extra);
            self.node(&card.gpu_id.to_string(), &properties)
        }

        /// A whole card: topology node, PCI entry and a render node that belongs to it.
        fn card(&mut self, card: &FakeCard) -> PathBuf {
            let node = self.topology_node(card);
            self.pci_device(card.bdf, card.render_minor);
            self.render_node(card.render_minor, card.bdf);
            node
        }

        fn probe(&self, device: Device) -> Result<TargetProfile, DiscoveryError> {
            probe_sysfs(&self.sysfs(), None, fixture_kfd_version(), device)
        }
    }

    impl Drop for FakeHost {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn fixture_kfd_version() -> KfdIoctlGetVersionArgs {
        KfdIoctlGetVersionArgs {
            major_version: uapi::KFD_IOCTL_MAJOR_VERSION,
            minor_version: 17,
        }
    }

    /// Two cards whose kernel-assigned numbers are all unlike today's, listed in the reverse of
    /// `Device::ALL` order, with a node in another PCI domain at the first card's bus location
    /// between them.
    /// The bus location of `device` in another PCI domain: what a card would report that sits
    /// where `device` does on another root.
    fn in_another_domain(device: Device) -> &'static str {
        let address = device.bdf();
        let domain = PciAddress::parse(address)
            .expect("a slot's address")
            .domain();
        let location = address.split_once(':').expect("a domain and a location").1;
        Box::leak(format!("{:04x}:{location}", domain ^ 1).into_boxed_str())
    }

    fn two_renumbered_cards() -> (FakeHost, PathBuf, PathBuf, PathBuf) {
        let mut host = FakeHost::new(line!());
        let second = host.card(&FakeCard::r9700(Device::Second.bdf(), 11_111, 200));
        let elsewhere = FakeCard::r9700(in_another_domain(Device::First), 33_333, 202);
        let elsewhere = host.card(&elsewhere);
        let first = host.card(&FakeCard::r9700(Device::First.bdf(), 22_222, 201));
        (host, first, second, elsewhere)
    }

    /// **The machine's cards are the RDNA4 cards its topology lists, wherever they sit**, in the
    /// order of their addresses: a card of another generation, a card of another vendor and a CPU
    /// node are not among them, a machine with one card lists one, and a machine with no KFD lists
    /// none. No address is known beforehand.
    ///
    /// **Mutations (run).** The vendor not compared: the other vendor's card is listed. The target
    /// not compared: the RDNA3 card is listed. The bus read from the wrong bits of the location:
    /// the addresses are other addresses.
    #[test]
    fn the_machines_cards_are_the_rdna4_cards_its_topology_lists() {
        let mut host = FakeHost::new(line!());
        host.card(&FakeCard::r9700("0000:2d:00.0", 44_444, 203));
        let mut older = FakeCard::r9700("0000:0a:00.0", 55_555, 204);
        older.gfx_target_version = 110000;
        host.card(&older);
        let mut other_vendor = FakeCard::r9700("0000:0b:00.0", 66_666, 205);
        other_vendor.vendor_id = 0x10de;
        host.card(&other_vendor);
        let mut smaller = FakeCard::r9700("0000:0c:02.1", 77_777, 206);
        smaller.gfx_target_version = 120000;
        smaller.device_id = 0x7590;
        host.card(&smaller);
        host.node("0", "cpu_cores_count 16\n");
        assert_eq!(
            rdna4_cards(&host.sysfs().topology),
            ["0000:0c:02.1", "0000:2d:00.0"]
        );

        let mut single = FakeHost::new(line!());
        single.card(&FakeCard::r9700("0001:41:00.0", 1, 128));
        assert_eq!(rdna4_cards(&single.sysfs().topology), ["0001:41:00.0"]);

        assert!(rdna4_cards(&single.root.join("no-such-topology")).is_empty());
    }

    /// **Each card is found by its PCI address, whatever the kernel numbered it.**
    ///
    /// `gpu_id`, render minor, node order, context-save and control-stack sizes and SIMD geometry
    /// all differ from what this machine reports today, and the two cards come out in the order
    /// opposite to `Device::ALL`. Both resolve to their own nodes, every discovered value is what
    /// their own node says, and start-up accepts both.
    ///
    /// **Mutations.** Match the node by its position among GPU nodes instead of by address: the
    /// cards swap and this fails. Match on `location_id` without `domain`: the node in PCI domain 1
    /// is taken for the first card (ambiguous) and this fails.
    #[test]
    fn each_card_is_found_by_its_pci_address_whatever_the_kernel_numbered_it() {
        let (host, first, second, _elsewhere) = two_renumbered_cards();
        let sysfs = host.sysfs();

        let located = locate_in(&sysfs, Device::First).expect("the first card is located");
        assert_eq!(located.node, first);
        assert_eq!(located.gpu_id, 22_222);
        assert_eq!(located.drm_render_minor, 201);
        let located = locate_in(&sysfs, Device::Second).expect("the second card is located");
        assert_eq!(located.node, second);
        assert_eq!(located.gpu_id, 11_111);
        assert_eq!(located.drm_render_minor, 200);

        for (device, gpu_id, minor) in [(Device::First, 22_222, 201), (Device::Second, 11_111, 200)]
        {
            let profile = host.probe(device).expect("a renumbered card probes");
            assert_eq!(profile.bdf, device.bdf());
            assert_eq!(profile.gpu_id, gpu_id);
            assert_eq!(profile.drm_render_minor, minor);
            assert_eq!(profile.cwsr_size, 1_048_576);
            assert_eq!(profile.ctl_stack_size, 8_192);
            assert_eq!(
                (
                    profile.simd_count,
                    profile.simd_per_cu,
                    profile.max_waves_per_simd
                ),
                (64, 4, 8)
            );
            assert_eq!(profile.pci_revision, Some(0xc0));
            assert!(profile.render_device_matches_bdf, "{device:?}");
            validate(&profile, device).expect("renumbered numbers never refuse start-up");
        }
    }

    /// **A node in another PCI domain is not the card**, even at the same bus location.
    #[test]
    fn a_node_in_another_pci_domain_is_not_the_card() {
        let mut host = FakeHost::new(line!());
        let elsewhere = FakeCard::r9700(in_another_domain(Device::First), 33_333, 202);
        host.card(&elsewhere);
        let refusal = locate_in(&host.sysfs(), Device::First)
            .expect_err("a node in another domain is not the first card");
        assert!(
            matches!(refusal, DiscoveryError::CardNotFound { .. }),
            "{refusal}"
        );
    }

    /// Two GPU nodes reporting one address are refused rather than one of them picked.
    #[test]
    fn two_nodes_reporting_one_address_are_refused() {
        let mut host = FakeHost::new(line!());
        let first = host.card(&FakeCard::r9700(Device::First.bdf(), 22_222, 201));
        let mut twin = FakeCard::r9700(Device::Second.bdf(), 44_444, 203);
        let address = PciAddress::parse(Device::First.bdf()).expect("an address");
        twin.domain = address.domain();
        twin.location_id = address.kfd_location_id();
        let second = host.card(&twin);
        match locate_in(&host.sysfs(), Device::First) {
            Err(DiscoveryError::AmbiguousCard {
                first: one,
                second: other,
                ..
            }) => {
                assert_eq!((one, other), (first, second));
            }
            other => panic!("two nodes for one card were not refused: {other:?}"),
        }
    }

    /// **A card that is not in this machine is refused by name**, and so is a node that cannot be
    /// read.
    ///
    /// This is the refusal a degraded host meets *first*. A temporary topology holding the other
    /// card stands in for the machine, so this runs on a host with no card in it.
    ///
    /// **Mutation.** Drop the BDF or the topology path from the message: this fails.
    #[test]
    fn a_card_this_machine_does_not_have_is_refused_by_name() {
        let mut host = FakeHost::new(line!());
        let second = host.card(&FakeCard::r9700(Device::Second.bdf(), 11_111, 200));
        let sysfs = host.sysfs();

        let refusal = locate_in(&sysfs, Device::First).expect_err("a card that is not there");
        let said = refusal.to_string();
        assert!(
            matches!(refusal, DiscoveryError::CardNotFound { .. }),
            "{said}"
        );
        assert!(
            said.contains(Device::First.bdf()),
            "the refusal does not name the card: {said}"
        );
        assert!(
            said.contains(&sysfs.topology.display().to_string()),
            "the refusal does not name the topology it searched: {said}"
        );
        assert_eq!(refusal.io_kind(), io::ErrorKind::NotFound);
        let refusal = host
            .probe(Device::First)
            .expect_err("probing it is refused too");
        assert!(
            matches!(refusal, DiscoveryError::CardNotFound { .. }),
            "{refusal}"
        );

        // A node it cannot read is named by its path, not by an errno alone.
        fs::remove_file(second.join("gpu_id")).expect("the node is emptied");
        let unreadable = locate_in(&sysfs, Device::Second).expect_err("an unreadable node");
        let said = unreadable.to_string();
        assert!(
            said.contains("gpu_id"),
            "the refusal does not name the file it could not read: {said}"
        );
        assert!(
            said.contains(Device::Second.bdf()),
            "the refusal does not name the card it was probing for: {said}"
        );
    }

    /// **A wrong vendor or a gfx target of another generation is refused**, each on its own and by
    /// name (`110000` is RDNA3).
    ///
    /// **Mutation.** Drop the vendor entry from `classified`: the first case starts and this fails.
    #[test]
    fn a_wrong_vendor_or_gfx_target_is_refused() {
        let cases: [(&str, CardEdit); 2] = [
            ("vendor: ", |card| card.vendor_id = 0x10de),
            ("gfx target: ", |card| card.gfx_target_version = 110000),
        ];
        for (reported, wrong) in cases {
            let mut host = FakeHost::new(line!());
            let mut card = FakeCard::r9700(Device::First.bdf(), 22_222, 201);
            wrong(&mut card);
            host.card(&card);
            let profile = host
                .probe(Device::First)
                .expect("the card is found and read");
            match validate(&profile, Device::First) {
                Err(DiscoveryError::Mismatch(mismatches)) => {
                    assert_eq!(mismatches.len(), 1, "{mismatches:?}");
                    assert!(
                        mismatches
                            .first()
                            .is_some_and(|line| line.starts_with(reported)),
                        "{mismatches:?}"
                    );
                }
                other => panic!("{reported} did not refuse start-up: {other:?}"),
            }
        }
    }

    /// **Every RDNA4 board starts**: the RX 9070 family reports another device id on the R9700's
    /// target, the RX 9060 family the generation's other target (`0x7590` stands for one of its
    /// boards). Neither is refused, and the profile says which board it is.
    ///
    /// **Mutations (run).** The target set cut to the R9700's: the second board is refused. The
    /// device id compared with the R9700's again: both are.
    #[test]
    fn every_rdna4_board_starts() {
        let boards: [(u32, u32); 3] = [
            (R9700_DEVICE_ID, R9700_GFX_TARGET_VERSION),
            (0x7550, 120001),
            (0x7590, 120000),
        ];
        for (device_id, gfx_target_version) in boards {
            let mut host = FakeHost::new(line!());
            let mut card = FakeCard::r9700(Device::First.bdf(), 22_222, 201);
            card.device_id = device_id;
            card.gfx_target_version = gfx_target_version;
            host.card(&card);
            let profile = host
                .probe(Device::First)
                .expect("the card is found and read");
            assert_eq!(profile.device_id, device_id);
            assert_eq!(profile.gfx_target_version, gfx_target_version);
            assert!(
                validate(&profile, Device::First).is_ok(),
                "device {device_id:#x} target {gfx_target_version}"
            );
        }
    }

    /// **A render node that belongs to another PCI device is refused.**
    ///
    /// Three shapes. The topology names the other card's render node; the PCI entry lists the named
    /// render node but the DRM class entry resolves to the other card; the DRM class entry resolves
    /// to this card but the PCI entry does not list it.
    ///
    /// **Mutations.** Drop the DRM class comparison: the second shape starts and this fails. Drop the
    /// PCI `drm` listing comparison: the third shape starts and this fails.
    #[test]
    fn a_render_node_of_another_pci_device_is_refused() {
        let refused = |host: &FakeHost| {
            let profile = host
                .probe(Device::First)
                .expect("the card is found and read");
            assert!(!profile.render_device_matches_bdf);
            match validate(&profile, Device::First) {
                Err(DiscoveryError::Mismatch(mismatches)) => {
                    assert_eq!(mismatches.len(), 1, "{mismatches:?}");
                    assert!(
                        mismatches
                            .first()
                            .is_some_and(|line| line.starts_with("render node identity: ")),
                        "{mismatches:?}"
                    );
                }
                other => panic!("another device's render node was accepted: {other:?}"),
            }
        };

        // 1. The topology names the second card's render node; this card's PCI entry owns another.
        let mut host = FakeHost::new(line!());
        host.card(&FakeCard::r9700(Device::Second.bdf(), 11_111, 200));
        host.topology_node(&FakeCard::r9700(Device::First.bdf(), 22_222, 200));
        host.pci_device(Device::First.bdf(), 201);
        host.render_node(201, Device::First.bdf());
        refused(&host);
        drop(host);

        // 2. The PCI entry lists renderD201, and renderD201 resolves to the second card.
        let mut host = FakeHost::new(line!());
        host.card(&FakeCard::r9700(Device::Second.bdf(), 11_111, 200));
        host.card(&FakeCard::r9700(Device::First.bdf(), 22_222, 201));
        host.render_node(201, Device::Second.bdf());
        refused(&host);
        drop(host);

        // 3. renderD201 resolves to this card, and the PCI entry lists a different render node.
        let mut host = FakeHost::new(line!());
        host.card(&FakeCard::r9700(Device::First.bdf(), 22_222, 201));
        let pci_drm = host.root.join("pci").join(Device::First.bdf()).join("drm");
        fs::remove_dir_all(pci_drm.join("renderD201")).expect("the listed render node");
        fs::create_dir_all(pci_drm.join("renderD209")).expect("another render node");
        refused(&host);
    }

    /// **A value the runtime sends that is missing, unparsable or zero is refused by card and
    /// file**, never compared with a remembered value.
    #[test]
    fn a_missing_or_unusable_required_value_is_refused_by_card_and_file() {
        let cases: [(&str, CardEdit); 7] = [
            ("cwsr_size", |card| card.omit = &["cwsr_size"]),
            ("cwsr_size", |card| card.cwsr_size = 0),
            ("ctl_stack_size", |card| card.ctl_stack_size = 0),
            ("simd_per_cu", |card| card.simd_per_cu = 0),
            ("simd_count", |card| card.simd_count = 1),
            ("drm_render_minor", |card| card.omit = &["drm_render_minor"]),
            ("gfx_target_version", |card| {
                card.omit = &["gfx_target_version"];
            }),
        ];
        for (name, wrong) in cases {
            let mut host = FakeHost::new(line!());
            let mut card = FakeCard::r9700(Device::First.bdf(), 22_222, 201);
            wrong(&mut card);
            let node = host.card(&card);
            let refusal = host.probe(Device::First).expect_err(name);
            let said = refusal.to_string();
            match &refusal {
                DiscoveryError::Property {
                    bdf,
                    path,
                    name: property,
                    ..
                } => {
                    assert_eq!(*bdf, Device::First.bdf());
                    assert_eq!(path, &node.join("properties"));
                    assert_eq!(*property, name);
                }
                other => panic!("{name}: {other:?}"),
            }
            assert!(
                said.contains(Device::First.bdf()) && said.contains("properties"),
                "{said}"
            );
        }

        // A node that does not say where it is cannot be ruled out, so it is refused by name too.
        let mut host = FakeHost::new(line!());
        let mut card = FakeCard::r9700(Device::Second.bdf(), 11_111, 200);
        card.omit = &["domain"];
        host.card(&card);
        assert!(matches!(
            locate_in(&host.sysfs(), Device::First),
            Err(DiscoveryError::Property { name: "domain", .. })
        ));
    }

    /// A topology that reports no firmware versions and no wave front still yields a profile, and a
    /// PCI entry with no revision still probes (ADR-0030).
    #[test]
    fn a_topology_without_observed_values_still_probes() {
        let mut host = FakeHost::new(line!());
        let mut card = FakeCard::r9700(Device::First.bdf(), 22_222, 201);
        card.extra = "sdma_fw_version not-a-number\n";
        host.card(&card);
        fs::remove_file(
            host.root
                .join("pci")
                .join(Device::First.bdf())
                .join("revision"),
        )
        .expect("the revision is removed");

        let profile = host
            .probe(Device::First)
            .expect("missing observed values do not refuse the probe");
        assert_eq!(profile.fw_version, None);
        assert_eq!(profile.sdma_fw_version, None);
        assert_eq!(profile.wave_front_size, None);
        assert_eq!(profile.pci_revision, None);
        assert_eq!(profile.kernel_release, None);
        validate(&profile, Device::First).expect("and start-up accepts it");
    }

    /// amdkfd's `location_id` is `(bus << 8) | (device << 3) | function`.
    #[test]
    fn a_pci_address_encodes_the_location_amdkfd_reports() {
        // The three GPU nodes of this machine, as their `properties` report them.
        for (bdf, location) in [
            ("0000:03:00.0", 768),
            ("0000:07:00.0", 1792),
            ("0000:71:00.0", 28_928),
        ] {
            let address = PciAddress::parse(bdf).expect(bdf);
            assert_eq!((address.domain(), address.kfd_location_id()), (0, location));
        }
        let address = PciAddress::parse("0001:02:1f.7").expect("device and function bits");
        assert_eq!(address.domain(), 1);
        assert_eq!(address.kfd_location_id(), (2 << 8) | (31 << 3) | 7);
        for malformed in [
            "0000:03:00",
            "0000:03:20.0",
            "0000:03:00.8",
            "zzzz:03:00.0",
            "000:03:00.0",
            "0000:003:00.0",
            "0000:03:00.+",
            "0001:02:1F.7",
        ] {
            assert_eq!(PciAddress::parse(malformed), None, "{malformed}");
        }
        for device in Device::ALL {
            device
                .pci_address()
                .expect("both selectors are PCI addresses");
        }
    }

    /// W34 (ADR-0031): the canonical spellings parse, including the zero address and wide domains,
    /// and every field lands in its own accessor.
    ///
    /// Mutations caught: a zero BDF refused; decimal digits; bus and device swapped; the domain
    /// limited to exactly four digits (which would turn a real wide domain into a malformed
    /// retained BDF and so into `DEVICE_LOST` in the identity producer).
    #[test]
    fn a_pci_address_parses_every_canonical_spelling_into_its_fields() {
        // (text, domain, bus, device, function)
        for (bdf, domain, bus, device, function) in [
            ("0000:00:00.0", 0, 0, 0, 0),
            ("0000:03:00.0", 0, 0x03, 0, 0),
            ("0000:07:00.0", 0, 0x07, 0, 0),
            ("0000:71:00.0", 0, 0x71, 0, 0),
            ("0001:02:1f.7", 1, 0x02, 0x1f, 7),
            ("ffff:ff:1f.7", 0xffff, 0xff, 0x1f, 7),
            ("10000:03:00.0", 0x1_0000, 0x03, 0, 0),
            ("ffffffff:03:00.0", 0xffff_ffff, 0x03, 0, 0),
        ] {
            let address = PciAddress::parse(bdf).unwrap_or_else(|| panic!("{bdf} is canonical"));
            assert_eq!(address.domain(), domain, "{bdf} domain");
            assert_eq!(address.bus(), bus, "{bdf} bus");
            assert_eq!(address.device(), device, "{bdf} device");
            assert_eq!(address.function(), function, "{bdf} function");
            assert_eq!(
                address.kfd_location_id(),
                (u32::from(bus) << 8) | (u32::from(device) << 3) | u32::from(function),
                "{bdf} location"
            );
        }
    }

    /// W35 (ADR-0031): everything that is not the canonical spelling is malformed, with no
    /// trimming, no uppercase, no sign and no noncanonical domain width.
    ///
    /// Mutations caught: the standard radix parser retained (admits uppercase and a leading `+`);
    /// trimmed input; a leading-zero wide domain admitted; a nine-digit domain admitted; the device
    /// bound at `ff`; the function bound at `f`.
    #[test]
    fn a_pci_address_refuses_every_noncanonical_spelling() {
        for malformed in [
            "",
            "0000:03:00.0\n",
            " 0000:03:00.0",
            "0000:03:00.0 ",
            "0000:03:00",
            "0000:03:00.07",
            "000:03:00.0",
            "0000:3:00.0",
            "0000:003:00.0",
            "0000:03:0.0",
            "0000-03:00.0",
            "0000:03:00:0",
            "0000:03:20.0",
            "0000:03:00.8",
            "0000:03:00.f",
            "0000:0g:00.0",
            "zzzz:03:00.0",
            "0000:0A:00.0",
            "ABCD:03:00.0",
            "0001:02:1F.7",
            "+000:03:00.0",
            "0000:+3:00.0",
            "0000:03:00.+",
            // A full-width digit zero (U+FF10) in place of the first domain digit.
            "\u{ff10}000:03:00.0",
            "00000:03:00.0",
            "0ffff:03:00.0",
            "100000000:03:00.0",
            // The bytes either side of each digit range (fresh-context review OWN-4): `/` below `0`, `:` above
            // `9`, `` ` `` below `a` and `g` above `f`.
            "/000:03:00.0",
            "000`:03:00.0",
            "0000:0/:00.0",
            "0000:03:0:.0",
            "0000:03:00./",
            "0000:03:1g.0",
        ] {
            assert_eq!(PciAddress::parse(malformed), None, "{malformed:?}");
        }
    }

    /// A profile of one named card with arbitrary discovered numbers: nothing compares them.
    ///
    /// **The card is a parameter because it used to be a process-wide selector, on one side of the comparison
    /// only.** The tests below name the card and run over both.
    fn expected(device: Device) -> TargetProfile {
        let address = device.pci_address().expect("a selector address");
        TargetProfile {
            kernel_release: Some("6.12.0-fixture".to_owned()),
            kfd_version: fixture_kfd_version(),
            bdf: device.bdf().to_owned(),
            driver: EXPECTED_DRIVER.to_owned(),
            pci_revision: Some(0xc3),
            render_device_matches_bdf: true,
            gpu_id: 4_242,
            gfx_target_version: R9700_GFX_TARGET_VERSION,
            vendor_id: EXPECTED_VENDOR_ID,
            device_id: R9700_DEVICE_ID,
            domain: address.domain(),
            location_id: address.kfd_location_id(),
            drm_render_minor: 140,
            fw_version: Some(1_000),
            sdma_fw_version: Some(2_000),
            wave_front_size: Some(64),
            simd_count: 32,
            simd_per_cu: 8,
            max_waves_per_simd: 4,
            cwsr_size: 12_345_678,
            ctl_stack_size: 12_288,
        }
    }

    #[test]
    fn exact_profile_passes() {
        for device in Device::ALL {
            assert!(validate(&expected(device), device).is_ok());
        }
    }

    #[test]
    fn every_critical_mismatch_fails_closed() {
        for device in Device::ALL {
            let mut cases = Vec::new();
            let mut wrong = expected(device);
            wrong.kfd_version.major_version = 2;
            cases.push(wrong);
            let mut wrong = expected(device);
            wrong.bdf = device.other().bdf().to_owned();
            cases.push(wrong);
            let mut wrong = expected(device);
            wrong.driver = "another-driver".to_owned();
            cases.push(wrong);
            let mut wrong = expected(device);
            wrong.render_device_matches_bdf = false;
            cases.push(wrong);
            let mut wrong = expected(device);
            wrong.location_id += 1;
            cases.push(wrong);
            let mut wrong = expected(device);
            wrong.domain += 1;
            cases.push(wrong);
            let mut wrong = expected(device);
            wrong.gfx_target_version = 110000;
            cases.push(wrong);
            let mut wrong = expected(device);
            wrong.vendor_id += 1;
            cases.push(wrong);

            for wrong in cases {
                assert!(matches!(
                    validate(&wrong, device),
                    Err(DiscoveryError::Mismatch(_))
                ));
            }
        }
    }

    /// Every checked property appears once, and the count is the one the code declares.
    #[test]
    fn every_property_is_compared_exactly_once() {
        for device in Device::ALL {
            let properties = classified(&expected(device), device);
            assert_eq!(properties.len(), CLASSIFIED_PROPERTIES);
            let mut names: Vec<&str> = properties.iter().map(ClassifiedProperty::name).collect();
            names.sort_unstable();
            let unique = {
                let mut unique = names.clone();
                unique.dedup();
                unique
            };
            assert_eq!(names, unique, "a property is compared twice");
            // Every one of them agrees on the fixture profile, so it is a clean baseline and any
            // refusal in the tests that follow comes from the mutation.
            assert!(properties.iter().all(ClassifiedProperty::agrees));
        }
    }

    /// The checked set, pinned: what the emitted code and the driver interface depend on, and that
    /// the discovered node belongs to the selected address. No software version and no
    /// kernel-assigned number.
    #[test]
    fn the_compared_properties_are_identity_only() {
        let names: [&str; CLASSIFIED_PROPERTIES] = [
            "KFD major",
            "BDF",
            "driver",
            "render node identity",
            "topology location",
            "gfx target",
            "vendor",
        ];
        let properties = classified(&expected(Device::Second), Device::Second);
        for (property, name) in properties.iter().zip(names) {
            assert_eq!(property.name(), name);
        }
    }

    /// Kernel release, KFD minor and both firmware versions never refuse start-up — moved or not
    /// reported at all, alone or together — and they never mask a real divergence (ADR-0030).
    #[test]
    fn software_versions_never_refuse_startup() {
        let moves: [fn(&mut TargetProfile); 7] = [
            |profile| profile.kernel_release = Some("7.9.1-2-another".to_owned()),
            |profile| profile.kernel_release = None,
            |profile| profile.kfd_version.minor_version += 5,
            |profile| profile.fw_version = profile.fw_version.map(|firmware| firmware + 1),
            |profile| profile.fw_version = None,
            |profile| {
                profile.sdma_fw_version = profile.sdma_fw_version.map(|firmware| firmware + 1)
            },
            |profile| profile.sdma_fw_version = None,
        ];
        for device in Device::ALL {
            let mut all = expected(device);
            for moved in moves {
                let mut profile = expected(device);
                moved(&mut profile);
                validate(&profile, device).expect("a software version does not stop start-up");
                moved(&mut all);
            }
            validate(&all, device).expect("every software version moved at once still starts");

            all.gfx_target_version = 110000;
            match validate(&all, device) {
                Err(DiscoveryError::Mismatch(reported)) => {
                    assert_eq!(reported.len(), 1, "{reported:?}");
                    assert!(
                        reported
                            .first()
                            .is_some_and(|line| line.starts_with("gfx target: ")),
                        "{reported:?}"
                    );
                }
                other => panic!("a wrong gfx target did not refuse startup: {other:?}"),
            }
        }
    }

    /// Every number the kernel or the driver assigns moves, alone and all at once, and start-up
    /// still accepts the card (ADR-0030 point 6). The PCI revision and the wave front are observed.
    #[test]
    fn kernel_assigned_numbers_never_refuse_startup() {
        let moves: [fn(&mut TargetProfile); 10] = [
            |profile| profile.gpu_id = 1,
            |profile| profile.drm_render_minor = 255,
            |profile| profile.cwsr_size = 4_096,
            |profile| profile.ctl_stack_size = 4_096,
            |profile| profile.simd_count = 256,
            |profile| profile.simd_per_cu = 1,
            |profile| profile.max_waves_per_simd = 64,
            |profile| profile.pci_revision = None,
            |profile| profile.pci_revision = Some(0x01),
            |profile| profile.wave_front_size = None,
        ];
        for device in Device::ALL {
            let mut all = expected(device);
            for moved in moves {
                let mut profile = expected(device);
                moved(&mut profile);
                validate(&profile, device).expect("a discovered number does not stop start-up");
                moved(&mut all);
            }
            validate(&all, device).expect("every discovered number moved at once still starts");
        }
    }

    /// Returns the fixture profile with checked property `at` — and only that one — moved.
    ///
    /// Driven off the checked list rather than off a hand-written corpus, so a property added to
    /// `classified` is mutated by the tests below without anybody remembering to add a case.
    fn diverge(device: Device, at: usize) -> TargetProfile {
        let mut wrong = expected(device);
        match classified(&wrong, device)
            .get(at)
            .map(ClassifiedProperty::name)
        {
            Some("KFD major") => wrong.kfd_version.major_version += 1,
            Some("BDF") => wrong.bdf = device.other().bdf().to_owned(),
            Some("driver") => wrong.driver = "another-driver".to_owned(),
            Some("render node identity") => wrong.render_device_matches_bdf = false,
            Some("topology location") => wrong.location_id += 1,
            Some("gfx target") => wrong.gfx_target_version = 110000,
            Some("vendor") => wrong.vendor_id += 1,
            // A property with no mutation here is a property nothing deliberately diverges.
            Some(unknown) => panic!("property `{unknown}` has no deliberate divergence"),
            None => panic!("property {at} is outside the compared set"),
        }
        wrong
    }

    /// `validate` checks every listed property, and it is the same table.
    ///
    /// This test asserts the consequence rather than the implementation: every property is reported
    /// by `validate` when — and only when — it is the one that moved.
    #[test]
    fn validate_compares_every_listed_property() {
        for device in Device::ALL {
            assert!(validate(&expected(device), device).is_ok());
            let mut checked = 0_usize;
            for (at, property) in classified(&expected(device), device).iter().enumerate() {
                let wrong = diverge(device, at);
                let Err(DiscoveryError::Mismatch(reported)) = validate(&wrong, device) else {
                    panic!(
                        "{} is listed and `validate` does not compare it",
                        property.name()
                    );
                };
                assert_eq!(reported.len(), 1, "{}", property.name());
                let reported = reported.first().expect("one mismatch");
                assert!(
                    reported.starts_with(&format!("{}: ", property.name())),
                    "{reported}"
                );
                checked += 1;
            }
            assert_eq!(checked, CLASSIFIED_PROPERTIES);
        }
    }

    /// The stamp carries the versions the machine reported, whatever they are.
    #[test]
    fn the_host_stamp_records_the_observed_versions() {
        for device in Device::ALL {
            let mut profile = expected(device);
            profile.kernel_release = Some("7.2.1-1-cachyos".to_owned());
            profile.kfd_version.minor_version = 24;
            profile.fw_version = Some(3_431);
            validate(&profile, device).expect("moved versions still start");
            let stamp = HostStamp::of(&profile);
            assert_eq!(stamp.kernel_release(), Some("7.2.1-1-cachyos"));
            assert_eq!(stamp.kfd_ioctl_minor(), 24);
            assert_eq!(stamp.gpu_firmware(), Some(3_431));
            assert_eq!(
                stamp.to_string(),
                "kernel=7.2.1-1-cachyos kfd-minor=24 firmware=3431"
            );
        }
    }

    /// A version the host did not report is recorded as unreported; it never refuses the stamp.
    #[test]
    fn a_host_stamp_records_unreported_versions_instead_of_refusing() {
        let device = Device::Second;
        let mut profile = expected(device);
        profile.kernel_release = None;
        profile.kfd_version.minor_version = 0;
        profile.fw_version = None;
        validate(&profile, device).expect("unreported versions still start");
        let stamp = HostStamp::of(&profile);
        assert_eq!(stamp.kernel_release(), None);
        assert_eq!(stamp.gpu_firmware(), None);
        assert_eq!(
            stamp.to_string(),
            "kernel=unreported kfd-minor=0 firmware=unreported"
        );
    }

    #[test]
    fn parser_does_not_invent_missing_properties() {
        let listing = Path::new("/fixture/properties");
        let properties = parse_properties("gpu_id 32448\ngfx_target_version 120001\n");
        assert_eq!(
            required(&properties, "gfx_target_version", Device::First, listing).unwrap(),
            120001
        );
        assert!(matches!(
            required(&properties, "fw_version", Device::First, listing),
            Err(DiscoveryError::Property { found: None, .. })
        ));
    }

    /// Both cards of this machine, found by PCI address in the real sysfs and accepted by start-up.
    ///
    /// Reads `/sys/class/kfd/kfd/topology/nodes`, `/sys/bus/pci/devices` and `/sys/class/drm` only;
    /// it opens no device node and takes no GPU. It is not gated on a feature and is not allowed to
    /// skip on a host that has KFD: one that cannot answer is a refusal, not a pass. A host with no
    /// KFD topology at all (an NVIDIA-only machine running the workspace gate) has no AMD card to
    /// find, and the test returns there. Nothing it reads is compared with a
    /// remembered number; two cards are only required to be two different nodes, and a machine with
    /// one card (or with an AMD card of another generation only) answers for the cards it has.
    #[test]
    fn every_card_of_this_machine_is_found_by_its_pci_address() {
        if !std::path::Path::new("/sys/class/kfd/kfd/topology/nodes").exists() {
            eprintln!("no KFD topology on this host: no AMD card to find");
            return;
        }
        let sysfs = Sysfs::host();
        let mut located = Vec::new();
        for device in Device::present() {
            let profile = probe_sysfs(&sysfs, None, fixture_kfd_version(), device)
                .unwrap_or_else(|error| panic!("{device:?}: {error}"));
            validate(&profile, device).unwrap_or_else(|error| panic!("{device:?}: {error}"));
            let node = locate_in(&sysfs, device).unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(node.gpu_id, profile.gpu_id, "{device:?}");
            assert_eq!(
                node.drm_render_minor, profile.drm_render_minor,
                "{device:?}"
            );
            located.push(node);
        }
        if let [first, second] = located.as_slice() {
            assert_ne!(first.node, second.node, "one node for two cards");
            assert_ne!(first.gpu_id, second.gpu_id, "one gpu_id for two cards");
        }
    }

    #[cfg(all(feature = "amd", target_os = "linux"))]
    #[test]
    fn live_primary_passes_the_startup_checks() {
        if Device::present().is_empty() {
            eprintln!("no RDNA4 card on this host: nothing to check");
            return;
        }
        let profile = probe_primary().expect("read public KFD UAPI and sysfs");
        validate_primary(&profile).expect("an RDNA4 card at the selected PCI address");
    }
}
