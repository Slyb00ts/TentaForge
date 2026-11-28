// =============================================================================
// File: gpu.rs
// Description: GPU load, temperature, power and memory read from the operating system.
// Example: if let Some(sample) = gpu::sample() { println!("{:?}", sample.util); }
// =============================================================================

//! The engine does not report device telemetry, but the operating system does, and it does not
//! need the engine to cooperate. Linux (AMD, the engine's own target): the amdgpu driver's sysfs
//! files give load, temperature, power, clock and VRAM. macOS (Apple GPU): the AGX accelerator's
//! performance statistics in the I/O registry give load, IOReport's energy counters give power and
//! the HID temperature sensors give the die temperature, all without root (see `apple.rs`). The
//! registry's memory figure leaves out mapped weights, so memory stays `None` there. A missing source is `None`,
//! never zero.

use std::path::Path;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuSample {
    pub util: Option<f64>,
    pub temp_c: Option<f64>,
    pub power_w: Option<f64>,
    pub clock_mhz: Option<f64>,
    /// What `temp_c` measures: "GPU", or "SoC die" where only the chip's die sensors are exposed.
    pub temp_scope: &'static str,
    pub mem_used: Option<u64>,
    pub mem_total: Option<u64>,
    pub source: &'static str,
}

/// Parses `ioreg -r -c AGXAccelerator -d 1` (macOS, Apple GPU).
pub fn parse_ioreg(text: &str) -> Option<GpuSample> {
    let stats = text.split("\"PerformanceStatistics\" = {").nth(1)?.split('}').next()?;
    let get = |key: &str| -> Option<f64> {
        let needle = format!("\"{key}\"=");
        let rest = stats.split(&needle).nth(1)?;
        rest.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
    };
    let util = get("Device Utilization %")?;
    // "In use system memory" is only what the driver itself allocated: it leaves out the weights the
    // engine maps, so it is not "what the card holds" and is deliberately not reported as such.
    Some(GpuSample { util: Some(util), source: "ioreg AGXAccelerator", ..Default::default() })
}

fn read_number(path: &Path) -> Option<f64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// Reads every amdgpu card under `drm_root` (`/sys/class/drm`) and combines them: the busiest
/// load, the hottest sensor, the summed power and memory.
pub fn read_amd(drm_root: &Path) -> Option<GpuSample> {
    let mut found: Option<GpuSample> = None;
    for entry in std::fs::read_dir(drm_root).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let device = entry.path().join("device");
        let Some(util) = read_number(&device.join("gpu_busy_percent")) else { continue };
        let mut card = GpuSample { util: Some(util), source: "amdgpu sysfs", temp_scope: "GPU", ..Default::default() };
        card.mem_used = read_number(&device.join("mem_info_vram_used")).map(|b| b as u64);
        card.mem_total = read_number(&device.join("mem_info_vram_total")).map(|b| b as u64);
        if let Ok(hwmons) = std::fs::read_dir(device.join("hwmon")) {
            for hwmon in hwmons.flatten() {
                let dir = hwmon.path();
                card.temp_c = card.temp_c.or(read_number(&dir.join("temp1_input")).map(|m| m / 1000.0));
                card.power_w = card.power_w.or(read_number(&dir.join("power1_average")).or_else(|| read_number(&dir.join("power1_input"))).map(|u| u / 1_000_000.0));
                card.clock_mhz = card.clock_mhz.or(read_number(&dir.join("freq1_input")).map(|hz| hz / 1_000_000.0));
            }
        }
        found = Some(match found {
            None => card,
            Some(a) => GpuSample {
                util: larger(a.util, card.util),
                temp_c: larger(a.temp_c, card.temp_c),
                power_w: sum(a.power_w, card.power_w),
                clock_mhz: larger(a.clock_mhz, card.clock_mhz),
                mem_used: sum(a.mem_used, card.mem_used),
                mem_total: sum(a.mem_total, card.mem_total),
                source: a.source,
                temp_scope: a.temp_scope,
            },
        });
    }
    found
}

/// One graphics card the operating system lists, for the Devices card: what it is and what it holds
/// now. Read from sysfs alone, so it never opens the device (an attached engine owns the card, and
/// a second process on it can fault it).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Card {
    /// The kernel's name, `card0`, `card1`, … (not the engine's device index).
    pub node: String,
    pub pci_slot: String,
    pub vendor_id: u16,
    pub device_id: u16,
    /// The name `pci.ids` gives the device, `None` where this system has no such file or entry.
    pub name: Option<String>,
    pub vram_total: Option<u64>,
    pub vram_used: Option<u64>,
    pub busy_percent: Option<f64>,
}

fn read_hex(path: &Path) -> Option<u16> {
    u16::from_str_radix(std::fs::read_to_string(path).ok()?.trim().trim_start_matches("0x"), 16).ok()
}

/// The device's name in a `pci.ids` text: the line `\t<device>  <name>` inside the block of
/// `<vendor>  <vendor name>`.
pub fn pci_name(ids: &str, vendor: u16, device: u16) -> Option<String> {
    let (vendor, device) = (format!("{vendor:04x}  "), format!("\t{device:04x}  "));
    let mut inside = false;
    for line in ids.lines() {
        if !line.starts_with('\t') && !line.starts_with('#') && !line.is_empty() {
            if inside {
                return None;
            }
            inside = line.starts_with(&vendor);
        } else if inside && let Some(name) = line.strip_prefix(&device) {
            return Some(name.trim().to_owned());
        }
    }
    None
}

/// Every amdgpu card under `drm_root` (`/sys/class/drm`), in node order, named from `pci_ids`.
pub fn amd_cards(drm_root: &Path, pci_ids: Option<&str>) -> Vec<Card> {
    let mut cards: Vec<Card> = std::fs::read_dir(drm_root)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let node = entry.file_name().to_string_lossy().into_owned();
            if !node.starts_with("card") || node.contains('-') {
                return None;
            }
            let device = entry.path().join("device");
            let vendor_id = read_hex(&device.join("vendor"))?;
            if vendor_id != 0x1002 {
                return None;
            }
            let device_id = read_hex(&device.join("device")).unwrap_or(0);
            let pci_slot = std::fs::read_to_string(device.join("uevent")).ok().and_then(|u| u.lines().find_map(|l| l.strip_prefix("PCI_SLOT_NAME=").map(str::to_owned))).unwrap_or_default();
            Some(Card {
                node,
                pci_slot,
                vendor_id,
                device_id,
                name: pci_ids.and_then(|ids| pci_name(ids, vendor_id, device_id)),
                vram_total: read_number(&device.join("mem_info_vram_total")).map(|b| b as u64),
                vram_used: read_number(&device.join("mem_info_vram_used")).map(|b| b as u64),
                busy_percent: read_number(&device.join("gpu_busy_percent")),
            })
        })
        .collect();
    cards.sort_by_key(|c| (c.node.len(), c.node.clone()));
    cards
}

/// This system's cards: amdgpu on Linux (named from `/usr/share/hwdata/pci.ids` or
/// `/usr/share/misc/pci.ids`); none elsewhere, where the backend probe is the only source.
pub fn system_cards() -> Vec<Card> {
    if !cfg!(target_os = "linux") {
        return Vec::new();
    }
    let ids = ["/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids"].iter().find_map(|p| std::fs::read_to_string(p).ok());
    amd_cards(Path::new("/sys/class/drm"), ids.as_deref())
}

fn larger(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    }
}

fn sum<T: std::ops::Add<Output = T>>(a: Option<T>, b: Option<T>) -> Option<T> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a + b),
        (a, b) => a.or(b),
    }
}

/// Reads whatever this platform offers. Keep one per sampling thread: on a Mac it holds the
/// IOReport subscription whose consecutive samples turn energy into watts.
pub struct Sampler {
    #[cfg(target_os = "macos")]
    apple: crate::apple::Sensors,
}

impl Sampler {
    pub fn new() -> Self {
        Sampler {
            #[cfg(target_os = "macos")]
            apple: crate::apple::Sensors::new(),
        }
    }

    pub fn sample(&mut self) -> Option<GpuSample> {
        if cfg!(target_os = "linux") {
            return read_amd(Path::new("/sys/class/drm"));
        }
        #[cfg(target_os = "macos")]
        {
            let out = std::process::Command::new("ioreg").args(["-r", "-c", "AGXAccelerator", "-d", "1"]).stdin(std::process::Stdio::null()).output().ok()?;
            let mut sample = parse_ioreg(&String::from_utf8_lossy(&out.stdout))?;
            let reading = self.apple.read();
            sample.power_w = reading.gpu_power_w;
            sample.temp_c = reading.gpu_temp_c;
            sample.temp_scope = reading.temp_scope;
            sample.source = "ioreg + IOReport + HID sensors";
            return Some(sample);
        }
        #[allow(unreachable_code)]
        None
    }
}

impl Default for Sampler {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ioreg_statistics_give_load_only() {
        let text = r#"+-o AGXAcceleratorG16X  <class AGXAcceleratorG16X>
      "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=5689819136,"Renderer Utilization %"=7,"Device Utilization %"=42,"In use system memory"=1524105216}
    }"#;
        let s = parse_ioreg(text).unwrap();
        assert_eq!((s.util, s.mem_used, s.temp_c, s.power_w), (Some(42.0), None, None, None));
        assert!(parse_ioreg("nothing here").is_none());
    }

    #[test]
    fn amdgpu_sysfs_gives_load_temperature_power_clock_and_vram() {
        let root = std::env::temp_dir().join(format!("tenta-drm-{}", std::process::id()));
        let write = |rel: &str, v: &str| {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, v).unwrap();
        };
        for (card, util, temp, power) in [("card0", "91", "64000", "238000000"), ("card1", "10", "50000", "30000000")] {
            write(&format!("{card}/device/gpu_busy_percent"), util);
            write(&format!("{card}/device/mem_info_vram_used"), "1000");
            write(&format!("{card}/device/mem_info_vram_total"), "4000");
            write(&format!("{card}/device/hwmon/hwmon3/temp1_input"), temp);
            write(&format!("{card}/device/hwmon/hwmon3/power1_average"), power);
            write(&format!("{card}/device/hwmon/hwmon3/freq1_input"), "2410000000");
        }
        write("card0-DP-1/device/gpu_busy_percent", "99"); // a connector, not a card
        let s = read_amd(&root).unwrap();
        assert_eq!((s.util, s.temp_c, s.mem_used, s.mem_total), (Some(91.0), Some(64.0), Some(2000), Some(8000)));
        assert_eq!((s.power_w, s.clock_mhz), (Some(268.0), Some(2410.0)));
        assert!(read_amd(Path::new("/definitely/not/here")).is_none());
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn each_amd_card_is_listed_with_its_name_slot_and_memory() {
        let root = std::env::temp_dir().join(format!("tenta-cards-{}", std::process::id()));
        let write = |rel: &str, v: &str| {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, v).unwrap();
        };
        for (card, device, slot, total) in [("card1", "0x7551", "0000:03:00.0", "34208743424"), ("card0", "0x7551", "0000:07:00.0", "34208743424"), ("card2", "0x164e", "0000:71:00.0", "536870912")] {
            write(&format!("{card}/device/vendor"), "0x1002\n");
            write(&format!("{card}/device/device"), device);
            write(&format!("{card}/device/uevent"), &format!("DRIVER=amdgpu\nPCI_SLOT_NAME={slot}\n"));
            write(&format!("{card}/device/mem_info_vram_total"), total);
            write(&format!("{card}/device/mem_info_vram_used"), "1048576");
        }
        write("card3/device/vendor", "0x10de"); // another vendor's card is not an amdgpu card
        write("card0-DP-1/device/vendor", "0x1002"); // a connector, not a card
        let ids = "# comment\n1000  Broadcom\n\t164e  NetXtreme II\n1002  Advanced Micro Devices, Inc. [AMD/ATI]\n\t164e  Raphael [Radeon 610M]\n\t7551  Navi 48 [Radeon AI PRO R9700]\n1003  ULSI\n";
        let cards = amd_cards(&root, Some(ids));
        let summary: Vec<_> = cards.iter().map(|c| (c.node.as_str(), c.name.as_deref(), c.pci_slot.as_str(), c.vram_total)).collect();
        assert_eq!(summary, [
            ("card0", Some("Navi 48 [Radeon AI PRO R9700]"), "0000:07:00.0", Some(34208743424)),
            ("card1", Some("Navi 48 [Radeon AI PRO R9700]"), "0000:03:00.0", Some(34208743424)),
            ("card2", Some("Raphael [Radeon 610M]"), "0000:71:00.0", Some(536870912)),
        ]);
        assert_eq!(cards[0].vram_used, Some(1048576));
        assert!(amd_cards(&root, None).iter().all(|c| c.name.is_none()), "no pci.ids: no invented name");
        assert_eq!(pci_name(ids, 0x1000, 0x164e).as_deref(), Some("NetXtreme II"), "a device id is looked up under its own vendor");
        std::fs::remove_dir_all(root).ok();
    }
}
