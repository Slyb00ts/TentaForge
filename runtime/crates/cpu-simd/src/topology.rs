// =============================================================================
// File: topology.rs
// Description: The CPU topology the pool sizes and places itself by: the logical CPUs this process may run on, their physical cores, and the L3 cache domains they share, read once from Linux sysfs and procfs.
// Example: let topology = CpuTopology::detect(); let cores = topology.physical_cores();
// =============================================================================

//! **What is read.** `/proc/self/status` (`Cpus_allowed_list`: the CPUs this process may use, so a
//! `taskset` or cgroup cpuset is respected), and per allowed CPU
//! `/sys/devices/system/cpu/cpuN/topology/thread_siblings_list` (its physical core: SMT siblings
//! share one) and `.../cache/indexK/{level,shared_cpu_list}` (its L3 domain: a Zen 4 CCD, an Intel
//! socket). Everything is parsed by pure functions that the tests drive with literal text.
//!
//! **Windows.** `GetLogicalProcessorInformationEx` (declared by hand in `win32.rs`) gives each core's logical processors and each L3 cache's, and `GetProcessAffinityMask` the processors this
//! process may use; [`parse_windows_records`] and [`windows_topology`] turn them into the same facts the Linux reader builds, grouped by the same [`group`]. Processor group 0 only (a machine of
//! more than 64 logical processors is unknown, as it was).
//!
//! **When it is unknown.** Any other operating system, or a file that is missing or malformed,
//! gives one domain with no CPU identities and `available_parallelism` cores: the pool then sizes
//! itself by that count and does not pin.

use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::fs;

/// One L3 cache domain: the allowed logical CPUs that share it and how many physical cores they
/// form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheDomain {
    /// Allowed logical CPU numbers in this domain, ascending. Empty when the topology is unknown.
    pub cpus: Vec<usize>,
    /// Physical cores among `cpus` (SMT siblings counted once).
    pub physical_cores: usize,
}

/// The CPUs this process may use, grouped by L3 domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuTopology {
    domains: Vec<CacheDomain>,
    known: bool,
}

impl CpuTopology {
    /// Reads the running machine's topology (Linux), or the unknown fallback.
    #[must_use]
    pub fn detect() -> CpuTopology {
        detect_linux()
            .or_else(detect_windows)
            .unwrap_or_else(CpuTopology::unknown)
    }

    /// One anonymous domain of `available_parallelism` cores: nothing to pin, nothing to prefer.
    #[must_use]
    pub fn unknown() -> CpuTopology {
        let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        CpuTopology {
            domains: vec![CacheDomain {
                cpus: Vec::new(),
                physical_cores: cores,
            }],
            known: false,
        }
    }

    /// A topology from explicit domains (tests and diagnostics). Domains with no core are dropped
    /// and the rest ordered largest first (stable), as [`CpuTopology::domains`] promises and the
    /// pool's placement relies on; with none left it is [`CpuTopology::unknown`].
    #[must_use]
    pub fn from_domains(domains: Vec<CacheDomain>, known: bool) -> CpuTopology {
        let mut domains: Vec<CacheDomain> = domains
            .into_iter()
            .filter(|domain| domain.physical_cores > 0)
            .collect();
        domains.sort_by_key(|domain| std::cmp::Reverse(domain.physical_cores));
        if domains.is_empty() {
            CpuTopology::unknown()
        } else {
            CpuTopology { domains, known }
        }
    }

    /// The L3 domains, largest first (ties in CPU order).
    #[must_use]
    pub fn domains(&self) -> &[CacheDomain] {
        &self.domains
    }

    /// Whether CPU identities are known (pinning and domain preference are possible).
    #[must_use]
    pub const fn is_known(&self) -> bool {
        self.known
    }

    /// Physical cores across every domain.
    #[must_use]
    pub fn physical_cores(&self) -> usize {
        self.domains
            .iter()
            .map(|domain| domain.physical_cores)
            .sum::<usize>()
            .max(1)
    }
}

/// Parses a Linux CPU list (`0-7,16-23`, `3`, empty) into CPU numbers, ascending and unique.
/// `None` on any malformed part, or a range wider than 65 536 CPUs.
#[must_use]
pub fn parse_cpu_list(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in text
        .trim()
        .split(',')
        .filter(|part| !part.trim().is_empty())
    {
        let part = part.trim();
        let (low, high) = match part.split_once('-') {
            Some((low, high)) => (low.trim().parse().ok()?, high.trim().parse().ok()?),
            None => {
                let cpu: usize = part.parse().ok()?;
                (cpu, cpu)
            }
        };
        if high < low || high - low > 65_536 || high > 1 << 20 {
            return None;
        }
        cpus.extend(low..=high);
    }
    cpus.sort_unstable();
    cpus.dedup();
    Some(cpus)
}

/// The `Cpus_allowed_list` value of a `/proc/<pid>/status` text.
#[must_use]
pub fn allowed_from_status(status: &str) -> Option<Vec<usize>> {
    status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .and_then(parse_cpu_list)
}

/// Groups allowed CPUs into domains, given for each CPU its core key (the lowest SMT sibling) and
/// its L3 key (the lowest CPU sharing its L3). Pure: the tests feed it literal maps.
#[must_use]
pub fn group(
    allowed: &[usize],
    facts: &BTreeMap<usize, (usize, usize)>,
) -> Option<Vec<CacheDomain>> {
    let mut domains: BTreeMap<usize, (Vec<usize>, Vec<usize>)> = BTreeMap::new();
    for cpu in allowed {
        let (core, l3) = facts.get(cpu)?;
        let entry = domains.entry(*l3).or_default();
        entry.0.push(*cpu);
        if !entry.1.contains(core) {
            entry.1.push(*core);
        }
    }
    let mut out: Vec<CacheDomain> = domains
        .into_values()
        .map(|(cpus, cores)| CacheDomain {
            cpus,
            physical_cores: cores.len(),
        })
        .collect();
    // Largest first, stable on the domain's first CPU.
    out.sort_by_key(|domain| std::cmp::Reverse(domain.physical_cores));
    (!out.is_empty()).then_some(out)
}

/// Splits `cpus` into the performance cores and the efficiency cores of a heterogeneous machine (Arm big.LITTLE, e.g. the GB10's Cortex-X925 and A725), by the
/// kernel's `cpu_capacity` (a core within 85 % of the largest capacity is a performance core): `Some((fast, slow))` with both non-empty, else `None` (a
/// uniform machine, or no capacity information).
#[must_use]
pub fn performance_split(cpus: &[usize]) -> Option<(Vec<usize>, Vec<usize>)> {
    let capacities: Vec<(usize, Option<u64>)> =
        cpus.iter().map(|&cpu| (cpu, capacity(cpu))).collect();
    split_by_capacity(&capacities)
}

/// The share of the largest capacity, in percent, at or above which a core is a performance core ([`split_by_capacity`]).
const PERFORMANCE_PERCENT: u64 = 85;

/// **The one rule for the performance cores**, over each CPU's capacity: a core whose capacity is at least 85 % of the largest is a performance core,
/// the rest are efficiency cores. `Some((fast, slow))`, each in the order given, only where both are non-empty; `None` where every core is within 85 %
/// of the largest (a uniform machine), where the list is empty, or where any capacity is unknown (a CPU the kernel states nothing for makes the whole
/// answer unknown, never a guess). Pure: the tests drive it with literal lists.
///
/// **Why 85 % of the largest.** The kernel normalises `cpu_capacity` so the largest core is 1024 and states each core's own measured figure, so the cores
/// of one cluster differ by a few percent (the GB10's fast cluster reads 997, 1017 and 1024: 2.6 % apart) while clusters differ by far more (its slow
/// cluster reads 718 and 731, 70 to 71 % of the largest; Intel hybrid parts' maximum frequencies differ by more than 20 %). A threshold relative to the largest
/// keeps a cluster whole however its members scatter, and 85 % sits with a margin of more than ten points on both sides of the GB10's gap (71 % and
/// 97 %). The slowest core plays no part, so a third, slower cluster cannot pull a middle one into the fast set.
#[must_use]
pub(crate) fn split_by_capacity(
    capacities: &[(usize, Option<u64>)],
) -> Option<(Vec<usize>, Vec<usize>)> {
    let known: Vec<(usize, u64)> = capacities
        .iter()
        .map(|&(cpu, capacity)| Some((cpu, capacity?)))
        .collect::<Option<_>>()?;
    let top = known.iter().map(|&(_, capacity)| capacity).max()?;
    let (fast, slow): (Vec<_>, Vec<_>) = known.iter().partition(|&&(_, capacity)| {
        u128::from(capacity) * 100 >= u128::from(top) * u128::from(PERFORMANCE_PERCENT)
    });
    (!fast.is_empty() && !slow.is_empty()).then(|| {
        (
            fast.into_iter().map(|(cpu, _)| cpu).collect(),
            slow.into_iter().map(|(cpu, _)| cpu).collect(),
        )
    })
}

/// A CPU's capacity: the kernel's `cpu_capacity` where it states one (Arm, RISC-V), else the core's maximum frequency (`cpufreq/cpuinfo_max_freq`: Intel
/// hybrid parts state no capacity, and their core classes differ by far more than 15 %). `None` where neither is readable.
fn capacity(cpu: usize) -> Option<u64> {
    let base = format!("/sys/devices/system/cpu/cpu{cpu}");
    std::fs::read_to_string(format!("{base}/cpu_capacity"))
        .or_else(|_| std::fs::read_to_string(format!("{base}/cpufreq/cpuinfo_max_freq")))
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// **The machine's performance cores**: the online CPUs (`/sys/devices/system/cpu/online`) that [`split_by_capacity`] puts in its fast set, read once a
/// process and kept. `None` on a machine whose cores are one class, where a capacity or the online list cannot be read, and on every system but Linux.
/// The set names the machine's cores, not this process's: a decode's turn narrows its thread to the part of it the process may use ([`crate::FastCoreTurn`]), never widens it.
#[must_use]
pub fn fast_cores() -> Option<&'static [usize]> {
    static FAST: std::sync::OnceLock<Option<Vec<usize>>> = std::sync::OnceLock::new();
    FAST.get_or_init(read_fast_cores).as_deref()
}

#[cfg(target_os = "linux")]
fn read_fast_cores() -> Option<Vec<usize>> {
    let online = parse_cpu_list(&fs::read_to_string("/sys/devices/system/cpu/online").ok()?)?;
    performance_split(&online).map(|(fast, _)| fast)
}

#[cfg(not(target_os = "linux"))]
fn read_fast_cores() -> Option<Vec<usize>> {
    None
}

/// **The core and L3 masks of a Windows machine** from the records `GetLogicalProcessorInformationEx(RelationAll)` writes: for each `RelationProcessorCore` record the mask of the logical
/// processors of that core (its SMT siblings), and for each unified or data `RelationCache` record of level 3 the mask of the processors sharing that cache. Other records are skipped.
/// `None` for a record that overruns the buffer, one smaller than its header, a core or L3 record that does not name exactly one group, or any mask outside processor group 0 (a machine
/// of more than 64 logical processors falls back to the unknown topology). Pure: the tests drive it with built records.
///
/// Layout, as the SDK declares it: a record is `Relationship: u32`, `Size: u32`, then the body. A core's body (`PROCESSOR_RELATIONSHIP`) is `Flags: u8`, `EfficiencyClass: u8`, 20 reserved
/// bytes, `GroupCount: u16`, then `GROUP_AFFINITY { Mask: u64, Group: u16, 3 x u16 }`. A cache's body (`CACHE_RELATIONSHIP`) is `Level: u8`, `Associativity: u8`, `LineSize: u16`,
/// `CacheSize: u32`, `Type: u32`, 18 reserved bytes, `GroupCount: u16`, then the `GROUP_AFFINITY`.
#[must_use]
pub fn parse_windows_records(buffer: &[u8]) -> Option<(Vec<u64>, Vec<u64>)> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    const RELATION_CACHE: u32 = 2;
    const CACHE_UNIFIED: u32 = 0;
    const CACHE_DATA: u32 = 2;
    let u32_at = |bytes: &[u8], at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
    };
    let u16_at = |bytes: &[u8], at: usize| -> Option<u16> {
        Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
    };
    let u64_at = |bytes: &[u8], at: usize| -> Option<u64> {
        Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
    };
    // the one group affinity of a body whose group count sits at `count_at`: its mask, only in group 0
    let one_group_mask = |body: &[u8], count_at: usize| -> Option<u64> {
        if u16_at(body, count_at)? != 1 {
            return None;
        }
        let mask_at = count_at + 2;
        (u16_at(body, mask_at + 8)? == 0).then_some(u64_at(body, mask_at)?)
    };
    let (mut cores, mut l3) = (Vec::new(), Vec::new());
    let mut at = 0;
    while at < buffer.len() {
        let relationship = u32_at(buffer, at)?;
        let size = u32_at(buffer, at + 4)? as usize;
        if size < 8 {
            return None;
        }
        let body = buffer.get(at + 8..at.checked_add(size)?)?;
        match relationship {
            RELATION_PROCESSOR_CORE => cores.push(one_group_mask(body, 22)?),
            RELATION_CACHE => {
                let (level, kind) = (*body.first()?, u32_at(body, 8)?);
                if level == 3 && (kind == CACHE_UNIFIED || kind == CACHE_DATA) {
                    l3.push(one_group_mask(body, 30)?);
                }
            }
            _ => {}
        }
        at += size;
    }
    (!cores.is_empty()).then_some((cores, l3))
}

/// **The topology of a Windows machine** from its core and L3 masks and the process's affinity mask, grouped by the same [`group`] and ordered by the same
/// [`CpuTopology::from_domains`] as Linux's: each allowed logical processor's core is the lowest processor of its core mask and its L3 key the lowest processor of its L3 mask (zero when
/// the machine describes no L3, which puts every processor in one domain, as on Linux). `None` when an allowed processor belongs to no core.
#[must_use]
pub fn windows_topology(cores: &[u64], l3: &[u64], allowed_mask: u64) -> Option<CpuTopology> {
    let lowest = |masks: &[u64], cpu: usize| -> Option<usize> {
        masks
            .iter()
            .find(|mask| *mask >> cpu & 1 == 1)
            .map(|mask| mask.trailing_zeros() as usize)
    };
    let allowed: Vec<usize> = (0..64).filter(|cpu| allowed_mask >> cpu & 1 == 1).collect();
    let mut facts = BTreeMap::new();
    for cpu in &allowed {
        facts.insert(*cpu, (lowest(cores, *cpu)?, lowest(l3, *cpu).unwrap_or(0)));
    }
    let domains = group(&allowed, &facts)?;
    Some(CpuTopology::from_domains(domains, true))
}

#[cfg(windows)]
fn detect_windows() -> Option<CpuTopology> {
    let records = crate::win32::logical_processor_information()?;
    let (cores, l3) = parse_windows_records(&records)?;
    windows_topology(&cores, &l3, crate::win32::process_affinity_mask()?)
}

#[cfg(not(windows))]
fn detect_windows() -> Option<CpuTopology> {
    None
}

#[cfg(target_os = "linux")]
fn detect_linux() -> Option<CpuTopology> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let allowed = allowed_from_status(&status)?;
    let mut facts = BTreeMap::new();
    for cpu in &allowed {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}");
        let siblings = fs::read_to_string(format!("{base}/topology/thread_siblings_list")).ok()?;
        let core = *parse_cpu_list(&siblings)?.first()?;
        let mut l3 = None;
        for index in 0..16 {
            let dir = format!("{base}/cache/index{index}");
            let Ok(level) = fs::read_to_string(format!("{dir}/level")) else {
                break;
            };
            if level.trim() == "3" {
                let shared = fs::read_to_string(format!("{dir}/shared_cpu_list")).ok()?;
                l3 = parse_cpu_list(&shared)?.first().copied();
                break;
            }
        }
        // A CPU sysfs gives no L3 for joins the domain keyed 0: on a machine without described
        // L3 caches every CPU lands in that one domain, which is the "prefer nothing" answer.
        facts.insert(*cpu, (core, l3.unwrap_or(0)));
    }
    let domains = group(&allowed, &facts)?;
    Some(CpuTopology::from_domains(domains, true))
}

#[cfg(not(target_os = "linux"))]
fn detect_linux() -> Option<CpuTopology> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` core record: a mask in group `group`.
    fn core_record(mask: u64, group: u16) -> Vec<u8> {
        let mut body = vec![0_u8; 24 + 16];
        body[0] = 1; // LTP_PC_SMT
        body[22..24].copy_from_slice(&1_u16.to_le_bytes());
        body[24..32].copy_from_slice(&mask.to_le_bytes());
        body[32..34].copy_from_slice(&group.to_le_bytes());
        record(0, &body)
    }

    /// One cache record of `level` and `kind` shared by `mask` of group 0.
    fn cache_record(level: u8, kind: u32, mask: u64) -> Vec<u8> {
        let mut body = vec![0_u8; 32 + 16];
        body[0] = level;
        body[8..12].copy_from_slice(&kind.to_le_bytes());
        body[30..32].copy_from_slice(&1_u16.to_le_bytes());
        body[32..40].copy_from_slice(&mask.to_le_bytes());
        record(2, &body)
    }

    fn record(relationship: u32, body: &[u8]) -> Vec<u8> {
        let mut out = relationship.to_le_bytes().to_vec();
        out.extend_from_slice(&((body.len() + 8) as u32).to_le_bytes());
        out.extend_from_slice(body);
        out
    }

    /// A Ryzen 9 5900X as Windows describes it: twelve cores of two adjacent logical processors, a 32 KB L1 and 512 KB L2 each, two L3 caches of six cores, a package and a group record.
    fn five_nine_hundred_x() -> Vec<u8> {
        let mut buffer = Vec::new();
        for core in 0..12 {
            buffer.extend(core_record(0b11 << (2 * core), 0));
            buffer.extend(cache_record(1, 2, 0b11 << (2 * core)));
            buffer.extend(cache_record(2, 0, 0b11 << (2 * core)));
        }
        buffer.extend(cache_record(3, 0, 0xfff));
        buffer.extend(cache_record(3, 0, 0xfff_000));
        buffer.extend(record(3, &[0_u8; 40])); // RelationProcessorPackage
        buffer.extend(record(4, &[0_u8; 32])); // RelationGroup
        buffer
    }

    #[test]
    fn a_windows_two_ccd_smt_machine_groups_into_two_domains_of_six_cores() {
        let (cores, l3) = parse_windows_records(&five_nine_hundred_x()).expect("records");
        assert_eq!(cores.len(), 12);
        assert_eq!(l3, vec![0xfff, 0xfff_000]);
        let topology = windows_topology(&cores, &l3, (1 << 24) - 1).expect("topology");
        assert!(topology.is_known());
        assert_eq!(topology.physical_cores(), 12);
        assert_eq!(topology.domains().len(), 2);
        assert_eq!(topology.domains()[0].physical_cores, 6);
        assert_eq!(topology.domains()[0].cpus, (0..12).collect::<Vec<_>>());
        assert_eq!(topology.domains()[1].cpus, (12..24).collect::<Vec<_>>());
    }

    #[test]
    fn a_windows_process_affinity_narrows_the_domains() {
        let (cores, l3) = parse_windows_records(&five_nine_hundred_x()).expect("records");
        // the second CCD only
        let second = windows_topology(&cores, &l3, 0xfff_000).expect("topology");
        assert_eq!(second.domains().len(), 1);
        assert_eq!(second.physical_cores(), 6);
        // one thread of every core of the first CCD
        let odd = windows_topology(&cores, &l3, 0x555).expect("topology");
        assert_eq!(odd.domains().len(), 1);
        assert_eq!(odd.domains()[0].physical_cores, 6);
        assert_eq!(odd.domains()[0].cpus.len(), 6);
    }

    #[test]
    fn a_windows_machine_without_a_described_l3_is_one_domain() {
        let mut buffer = Vec::new();
        for core in 0..4 {
            buffer.extend(core_record(0b11 << (2 * core), 0));
        }
        let (cores, l3) = parse_windows_records(&buffer).expect("records");
        let topology = windows_topology(&cores, &l3, 0xff).expect("topology");
        assert_eq!(topology.domains().len(), 1);
        assert_eq!(topology.physical_cores(), 4);
    }

    #[test]
    fn a_malformed_windows_description_is_refused() {
        let good = five_nine_hundred_x();
        // a record that runs past the buffer
        assert_eq!(parse_windows_records(&good[..good.len() - 3]), None);
        // a record smaller than its own header
        let mut small = good.clone();
        small[4..8].copy_from_slice(&4_u32.to_le_bytes());
        assert_eq!(parse_windows_records(&small), None);
        // a core in another processor group (a machine of more than 64 logical processors)
        assert_eq!(parse_windows_records(&core_record(0b11, 1)), None);
        // no core at all
        assert_eq!(parse_windows_records(&cache_record(3, 0, 0xf)), None);
        // an allowed processor that no core record names
        let (cores, l3) = parse_windows_records(&five_nine_hundred_x()).expect("records");
        assert_eq!(windows_topology(&cores, &l3, 1 << 40), None);
        assert_eq!(parse_windows_records(&[]), None);
    }

    #[cfg(windows)]
    #[test]
    fn the_running_windows_machine_describes_itself() {
        let topology = detect_windows().expect("this Windows machine describes its processors");
        assert!(topology.is_known());
        assert!(topology.physical_cores() >= 1);
        assert!(topology.domains().iter().all(|d| !d.cpus.is_empty()));
    }

    #[test]
    fn cpu_lists_parse_like_the_kernel_writes_them() {
        assert_eq!(
            parse_cpu_list("0-3,8,10-11\n"),
            Some(vec![0, 1, 2, 3, 8, 10, 11])
        );
        assert_eq!(parse_cpu_list(""), Some(vec![]));
        assert_eq!(parse_cpu_list("5"), Some(vec![5]));
        assert_eq!(parse_cpu_list("3-1"), None);
        assert_eq!(parse_cpu_list("a"), None);
        assert_eq!(parse_cpu_list("0-99999999"), None);
        assert_eq!(parse_cpu_list("2,2,1"), Some(vec![1, 2]));
    }

    #[test]
    fn the_allowed_list_comes_from_status() {
        let status = "Name:\tx\nCpus_allowed:\tffff\nCpus_allowed_list:\t8-15\nMems_allowed:\t1\n";
        assert_eq!(allowed_from_status(status), Some((8..16).collect()));
        assert_eq!(allowed_from_status("Name: x\n"), None);
    }

    #[test]
    fn a_two_ccd_smt_machine_groups_into_two_domains_of_eight_cores() {
        // Zen 4 7950X: CCD0 cores 0-7 (siblings 16-23), CCD1 cores 8-15 (siblings 24-31).
        let mut facts = BTreeMap::new();
        for cpu in 0..32 {
            let core = cpu % 16;
            let l3 = if core < 8 { 0 } else { 8 };
            facts.insert(cpu, (core, l3));
        }
        let all: Vec<usize> = (0..32).collect();
        let domains = group(&all, &facts).unwrap();
        assert_eq!(domains.len(), 2);
        assert!(
            domains
                .iter()
                .all(|d| d.physical_cores == 8 && d.cpus.len() == 16)
        );
        let topology = CpuTopology::from_domains(domains, true);
        assert_eq!(topology.physical_cores(), 16);

        // `taskset -c 8-11,24-25`: one domain, four cores.
        let restricted = [8, 9, 10, 11, 24, 25];
        let domains = group(&restricted, &facts).unwrap();
        assert_eq!(domains.len(), 1);
        assert_eq!(domains[0].physical_cores, 4);
        // A CPU with no facts is a malformed topology, not a guess.
        assert!(group(&[99], &facts).is_none());
    }

    /// **Explicit domains come out largest first**, ties in the given order, as from detection.
    ///
    /// **Mutation.** Keep the given order: the first domain is the two-core one.
    #[test]
    fn explicit_domains_are_ordered_largest_first() {
        let domain = |first: usize, cores: usize| CacheDomain {
            cpus: (first..first + cores).collect(),
            physical_cores: cores,
        };
        let topology =
            CpuTopology::from_domains(vec![domain(0, 2), domain(2, 6), domain(8, 6)], true);
        let order: Vec<(usize, usize)> = topology
            .domains()
            .iter()
            .map(|d| (d.cpus[0], d.physical_cores))
            .collect();
        assert_eq!(order, [(2, 6), (8, 6), (0, 2)]);
    }

    #[test]
    fn unknown_has_one_anonymous_domain() {
        let unknown = CpuTopology::unknown();
        assert!(!unknown.is_known());
        assert_eq!(unknown.domains().len(), 1);
        assert!(unknown.domains()[0].cpus.is_empty());
        assert!(unknown.physical_cores() >= 1);
        assert!(!CpuTopology::from_domains(vec![], true).is_known());
    }

    #[test]
    fn this_machine_detects_without_error() {
        let topology = CpuTopology::detect();
        assert!(topology.physical_cores() >= 1);
        let logical = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        if topology.is_known() {
            let cpus: usize = topology.domains().iter().map(|d| d.cpus.len()).sum();
            assert!(cpus >= topology.physical_cores());
            assert!(topology.physical_cores() <= logical.max(cpus));
        }
    }

    #[test]
    fn the_performance_split_is_disjoint_and_whole_or_absent() {
        let detected = CpuTopology::detect();
        for domain in detected.domains() {
            if let Some((fast, slow)) = performance_split(&domain.cpus) {
                assert!(!fast.is_empty() && !slow.is_empty());
                assert!(fast.iter().all(|c| !slow.contains(c)));
                assert_eq!(fast.len() + slow.len(), domain.cpus.len());
            }
        }
        assert_eq!(performance_split(&[]), None);
        assert_eq!(performance_split(&[usize::MAX]), None);
    }

    /// Each CPU of `capacities`, numbered from 0, with a known capacity.
    fn known(capacities: &[u64]) -> Vec<(usize, Option<u64>)> {
        capacities
            .iter()
            .enumerate()
            .map(|(cpu, &capacity)| (cpu, Some(capacity)))
            .collect()
    }

    /// **The GB10's own figures** (`cpu_capacity` of cpu0..cpu19 as its kernel states them): the ten cores of 997 to 1024 are the fast set, the
    /// ten of 718 to 731 the slow one. **Mutation caught:** a threshold above 97.4 % of the largest drops cpu15..cpu19 (997) from the fast set; one
    /// below 71.4 % puts the slow cluster in it.
    #[test]
    fn the_gb10s_capacities_split_into_its_two_clusters() {
        let gb10 = [
            718, 731, 731, 731, 731, 731, 1017, 1017, 1017, 1017, 1024, 718, 718, 718, 718, 997,
            997, 997, 997, 997,
        ];
        let (fast, slow) = split_by_capacity(&known(&gb10)).expect("two clusters");
        assert_eq!(fast, vec![6, 7, 8, 9, 10, 15, 16, 17, 18, 19]);
        assert_eq!(slow, vec![0, 1, 2, 3, 4, 5, 11, 12, 13, 14]);
    }

    /// **Three clusters keep only the largest** (a phone's 1024, 800 and 400): a middle cluster is not a performance core however slow the
    /// slowest is. **Mutation caught:** a threshold at the midpoint of the smallest and the largest (712) puts the 800s in the fast set.
    #[test]
    fn three_clusters_keep_only_the_largest() {
        let (fast, slow) =
            split_by_capacity(&known(&[400, 400, 800, 800, 1024, 1000])).expect("a split");
        assert_eq!(fast, vec![4, 5]);
        assert_eq!(slow, vec![0, 1, 2, 3]);
    }

    /// **One class, one core, nothing or an unknown capacity give no split**: equal cores, cores within 15 % of the largest, a single core,
    /// an empty list, and one CPU whose capacity the kernel does not state (the whole answer is unknown, never a guess).
    #[test]
    fn a_uniform_single_empty_or_partly_unknown_list_gives_no_split() {
        assert_eq!(split_by_capacity(&known(&[1024; 8])), None);
        assert_eq!(split_by_capacity(&known(&[1024, 1000, 900, 871])), None);
        assert_eq!(split_by_capacity(&known(&[1024])), None);
        assert_eq!(split_by_capacity(&[]), None);
        let mut partly = known(&[718, 1024, 1024]);
        partly[0].1 = None;
        assert_eq!(split_by_capacity(&partly), None);
        assert_eq!(split_by_capacity(&[(0, None), (1, None)]), None);
    }

    /// **The `cpuinfo_max_freq` fallback (kHz) splits Intel hybrid parts and keeps favoured cores whole**: Turbo Boost Max 3.0's two favoured
    /// cores at 5.8 GHz beside six at 5.5 GHz (95 %) are one class; 5.4 GHz P-cores beside 4.0 GHz E-cores (74 %) give the P-cores.
    #[test]
    fn the_frequency_fallback_splits_hybrid_parts_and_not_favoured_cores() {
        let favoured = known(&[
            5_500_000, 5_800_000, 5_500_000, 5_500_000, 5_800_000, 5_500_000, 5_500_000, 5_500_000,
        ]);
        assert_eq!(split_by_capacity(&favoured), None);
        let mut hybrid = vec![5_400_000; 8];
        hybrid.extend([4_000_000; 16]);
        let (fast, slow) = split_by_capacity(&known(&hybrid)).expect("P and E cores");
        assert_eq!(fast, (0..8).collect::<Vec<_>>());
        assert_eq!(slow, (8..24).collect::<Vec<_>>());
    }

    /// **The boundary is 85 % of the largest, inclusive.**
    #[test]
    fn a_core_at_exactly_85_percent_is_fast() {
        let (fast, slow) = split_by_capacity(&known(&[85, 84, 100])).expect("a split");
        assert_eq!(fast, vec![0, 2]);
        assert_eq!(slow, vec![1]);
    }

    /// **The running machine's fast set is a strict, ascending subset of its online CPUs, or none**, and the same slice on every call.
    #[test]
    fn the_machines_fast_set_is_a_strict_subset_of_its_online_cpus_or_none() {
        let Some(fast) = fast_cores() else {
            return;
        };
        assert!(!fast.is_empty());
        assert!(fast.windows(2).all(|pair| pair[0] < pair[1]));
        let online = parse_cpu_list(
            &std::fs::read_to_string("/sys/devices/system/cpu/online").expect("the online list"),
        )
        .expect("a CPU list");
        assert!(fast.iter().all(|cpu| online.contains(cpu)));
        assert!(fast.len() < online.len());
        assert!(std::ptr::eq(fast, fast_cores().expect("kept")));
    }
}
