// =============================================================================
// File: cores.rs
// Description: Which CPU cores compute a rank's expert misses (ADR-0068 §6.2): a per-machine table of the cores each L3 domain keeps for the host's own threads, the topology probe it is applied to, and one worker group of physical cores a rank, the leader first.
// Example: let groups = MissCores::for_this_machine(2)?; groups.group(1)
// =============================================================================

//! **The rule.** A rank's misses are computed by one group of physical cores inside one L3 domain
//! (a CCD on Zen 4): an expert unit split over cores of one domain reads at the domain's stream rate
//! without crossing the fabric between slices, and the two ranks of a pair, which miss at the same
//! layer at the same time (expert parallelism, ADR-0068 §3), each read their own domain's share of
//! the memory bandwidth instead of contending for one. Rank `r` takes domain `r mod D`; ranks that
//! share a domain split its cores. One logical CPU a physical core (the first of its siblings): a
//! sibling would share the core's load units, which the product saturates.
//!
//! **What the table says.** Each L3 domain keeps its lowest-numbered physical cores for the host's
//! own threads (the serving loop, each card's host thread, the HTTP readers) — `reserved_per_domain`
//! of them. The machines the project measures on are rows of [`MISS_CORE_TABLE`], keyed by the CPU's
//! model name; any other machine gets the probe's rule (all but two cores, ADR-0068 §6.2: one a
//! domain where there are two or more domains, two of the one domain otherwise). Never a setting:
//! a machine whose figures differ is a new row with its own measurement.
//!
//! **Bounds.** A group holds at most [`MAX_GROUP_CORES`] cores (the worker pool's lease, its leader
//! included) and at least one. A machine whose topology cannot be read gets one group of the CPUs
//! `available_parallelism` names, unpinned — the workers then still compute every miss, only slower.

use std::io;

/// The most cores one rank's group holds: the shared pool's lease of eight participants.
pub const MAX_GROUP_CORES: usize = tenta_cpu_simd::pool::MAX_PARTICIPANTS;

/// One machine of the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MissCoreRow {
    /// The CPU's model name as `/proc/cpuinfo` writes it.
    pub model: &'static str,
    /// Physical cores each L3 domain keeps for the host's own threads, its lowest-numbered ones.
    pub reserved_per_domain: usize,
}

/// **The machines measured**: the Ryzen 9 7950X of the AMD pair keeps one core of each CCD for the
/// host's threads, so each rank's group is the other seven cores of its CCD (evidence
/// `evidence/TF-P02-138/tiered-experts-host-side-20261112.md`).
pub const MISS_CORE_TABLE: &[MissCoreRow] = &[MissCoreRow {
    model: "AMD Ryzen 9 7950X 16-Core Processor",
    reserved_per_domain: 1,
}];

/// One L3 domain of the machine: its physical cores, each named by its first logical CPU, ascending.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreDomain {
    pub cores: Vec<usize>,
}

/// **The miss cores of every rank**: one group of logical CPUs a rank, the leader's first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissCores {
    groups: Vec<Vec<usize>>,
    /// Whether the cores came from the table (`true`) or the probe's rule.
    tabled: bool,
}

impl MissCores {
    /// The groups for `ranks` ranks on this machine: its model looked up in [`MISS_CORE_TABLE`], its
    /// domains read from sysfs.
    ///
    /// # Errors
    ///
    /// No rank.
    pub fn for_this_machine(ranks: usize) -> io::Result<Self> {
        let model = cpu_model().unwrap_or_default();
        let domains = probe_domains();
        Self::of(ranks, &model, &domains)
    }

    /// The groups for `ranks` ranks of a machine of CPU model `model` and L3 domains `domains`
    /// (largest first is not assumed: domains keep the order given, which the probe makes the
    /// order of their lowest CPU). An empty domain list is one unpinned group a rank.
    ///
    /// # Errors
    ///
    /// No rank.
    pub fn of(ranks: usize, model: &str, domains: &[CoreDomain]) -> io::Result<Self> {
        if ranks == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "miss cores for no rank",
            ));
        }
        let row = MISS_CORE_TABLE.iter().find(|row| row.model == model.trim());
        let domains: Vec<&CoreDomain> = domains.iter().filter(|d| !d.cores.is_empty()).collect();
        if domains.is_empty() {
            return Ok(Self {
                groups: vec![Vec::new(); ranks],
                tabled: row.is_some(),
            });
        }
        let reserved = row.map_or_else(
            || if domains.len() >= 2 { 1 } else { 2 },
            |row| row.reserved_per_domain,
        );
        let mut groups = vec![Vec::new(); ranks];
        for (index, domain) in domains.iter().enumerate() {
            // The ranks this domain serves, in rank order, and the cores it lends them.
            let sharing: Vec<usize> = (0..ranks).filter(|r| r % domains.len() == index).collect();
            if sharing.is_empty() {
                continue;
            }
            let lent: Vec<usize> = if domain.cores.len() > reserved {
                domain.cores[reserved..].to_vec()
            } else {
                // A domain too small to keep anything still computes: its last core.
                domain.cores[domain.cores.len() - 1..].to_vec()
            };
            for (slot, rank) in sharing.iter().enumerate() {
                let share: Vec<usize> = lent
                    .iter()
                    .enumerate()
                    .filter(|(at, _)| at % sharing.len() == slot)
                    .map(|(_, cpu)| *cpu)
                    .take(MAX_GROUP_CORES)
                    .collect();
                groups[*rank] = if share.is_empty() {
                    lent[slot % lent.len()..][..1].to_vec()
                } else {
                    share
                };
            }
        }
        Ok(Self {
            groups,
            tabled: row.is_some(),
        })
    }

    /// Rank `rank`'s logical CPUs, the leader's first; empty for an unpinned group.
    #[must_use]
    pub fn group(&self, rank: usize) -> &[usize] {
        self.groups.get(rank).map_or(&[], Vec::as_slice)
    }

    /// Ranks.
    #[must_use]
    pub fn ranks(&self) -> usize {
        self.groups.len()
    }

    /// Whether the machine is a row of the table.
    #[must_use]
    pub const fn tabled(&self) -> bool {
        self.tabled
    }
}

/// The CPU's model name (`/proc/cpuinfo`'s first `model name`), when it can be read.
fn cpu_model() -> Option<String> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    text.lines()
        .find(|line| line.starts_with("model name"))
        .and_then(|line| line.split_once(':'))
        .map(|(_, model)| model.trim().to_owned())
}

/// **The machine's L3 domains, read from sysfs**: the CPUs this process may run on
/// (`Cpus_allowed_list`), each physical core named once by its first logical CPU
/// (`thread_siblings_list`), grouped by the L3 cache they share (`cache/index3/shared_cpu_list`),
/// domains in the order of their lowest CPU. Empty when anything is unreadable.
#[must_use]
pub fn probe_domains() -> Vec<CoreDomain> {
    probe_domains_at("/sys/devices/system/cpu").unwrap_or_default()
}

fn probe_domains_at(root: &str) -> Option<Vec<CoreDomain>> {
    use tenta_cpu_simd::topology::{allowed_from_status, parse_cpu_list};
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let allowed = allowed_from_status(&status)?;
    let read = |cpu: usize, leaf: &str| {
        std::fs::read_to_string(format!("{root}/cpu{cpu}/{leaf}"))
            .ok()
            .and_then(|text| parse_cpu_list(&text))
    };
    let mut domains: Vec<(usize, Vec<usize>)> = Vec::new();
    for &cpu in &allowed {
        let siblings = read(cpu, "topology/thread_siblings_list")?;
        // A core is named by its first allowed sibling; the others are skipped.
        if siblings.iter().find(|s| allowed.contains(s)) != Some(&cpu) {
            continue;
        }
        let l3 = read(cpu, "cache/index3/shared_cpu_list").unwrap_or_else(|| allowed.clone());
        let key = l3.first().copied().unwrap_or(0);
        match domains.iter_mut().find(|(k, _)| *k == key) {
            Some((_, cores)) => cores.push(cpu),
            None => domains.push((key, vec![cpu])),
        }
    }
    domains.sort_by_key(|(key, _)| *key);
    Some(
        domains
            .into_iter()
            .map(|(_, mut cores)| {
                cores.sort_unstable();
                CoreDomain { cores }
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn domain(cores: std::ops::Range<usize>) -> CoreDomain {
        CoreDomain {
            cores: cores.collect(),
        }
    }

    /// **The 7950X row: each rank of a pair takes seven cores of its own CCD**, core 0 and core 8
    /// kept for the host; one rank alone takes CCD 0's seven; four ranks split each CCD's seven.
    ///
    /// **Mutation.** Ignore the table's reserve, put both ranks on one domain, or let a group pass
    /// eight cores: a row fails.
    #[test]
    fn the_7950x_gives_each_rank_of_a_pair_its_own_ccd() {
        let model = "AMD Ryzen 9 7950X 16-Core Processor";
        let domains = [domain(0..8), domain(8..16)];
        let pair = MissCores::of(2, model, &domains).expect("a pair");
        assert!(pair.tabled());
        assert_eq!(pair.group(0), &[1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(pair.group(1), &[9, 10, 11, 12, 13, 14, 15]);
        let one = MissCores::of(1, model, &domains).expect("one card");
        assert_eq!(one.group(0), &[1, 2, 3, 4, 5, 6, 7]);
        let four = MissCores::of(4, model, &domains).expect("four ranks");
        assert_eq!(four.group(0), &[1, 3, 5, 7]);
        assert_eq!(four.group(2), &[2, 4, 6]);
        assert_eq!(four.group(1), &[9, 11, 13, 15]);
        assert_eq!(four.group(3), &[10, 12, 14]);
        assert_eq!(four.group(4), &[] as &[usize]);
        assert!(MissCores::of(0, model, &domains).is_err());
    }

    /// **A machine off the table keeps all but two cores**, one a domain with several domains and two
    /// of a single one; a domain of one core still lends it; an unreadable topology is unpinned.
    #[test]
    fn a_machine_off_the_table_keeps_two_cores_for_the_host() {
        let two = MissCores::of(2, "Some CPU", &[domain(0..6), domain(6..12)]).expect("two");
        assert!(!two.tabled());
        assert_eq!(two.group(0), &[1, 2, 3, 4, 5]);
        assert_eq!(two.group(1), &[7, 8, 9, 10, 11]);
        let one = MissCores::of(2, "Some CPU", &[domain(0..12)]).expect("one domain");
        assert_eq!(one.group(0), &[2, 4, 6, 8, 10]);
        assert_eq!(one.group(1), &[3, 5, 7, 9, 11]);
        let tiny = MissCores::of(1, "Some CPU", &[domain(0..1)]).expect("one core");
        assert_eq!(tiny.group(0), &[0]);
        let wide = MissCores::of(1, "Some CPU", &[domain(0..64)]).expect("wide");
        assert_eq!(wide.group(0).len(), MAX_GROUP_CORES);
        let unknown = MissCores::of(2, "", &[]).expect("unknown");
        assert!(unknown.group(0).is_empty() && unknown.group(1).is_empty());
    }

    /// **The probe on this machine** names every allowed physical core once, in domains that do not
    /// overlap (a description of the box, not a gate: it holds on any Linux host).
    #[cfg(target_os = "linux")]
    #[test]
    fn the_probe_names_each_physical_core_once() {
        let domains = probe_domains();
        let mut all: Vec<usize> = domains.iter().flat_map(|d| d.cores.clone()).collect();
        let count = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), count, "a core in two domains: {domains:?}");
    }
}
