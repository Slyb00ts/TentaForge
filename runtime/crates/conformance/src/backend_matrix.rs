// =============================================================================
// File: backend_matrix.rs
// Description: Chapter 36's backend conformance table as data: one row per requirement, with the
//              test that exercised it, the fixture it ran on and what it found.
// Example: matrix.render()
// =============================================================================

//! The card asks for a mapping of `requirement → test → fixture → result`, and for rows that do not
//! apply to be listed with the reason. So a row carries all four, plus how far the call had to
//! travel to exercise it: through the adapter contract, or only by calling the plugin's function
//! table directly.
//!
//! That last field is the one that earns its place. A requirement reachable only through the raw
//! table is a requirement the core cannot exercise on a plugin it hosts in a worker process, and
//! writing that down per row is what turns "the ABI is missing something" from an opinion into a
//! list.

use std::fmt;

/// One area of chapter 36's backend conformance table.
///
/// The list is the subset the card names as applicable to a CPU backend. It is closed and ordered,
/// and the order is the order of the rendered table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConformanceArea {
    Discovery,
    CapabilityVerifier,
    Memory,
    Events,
    Kernels,
    Graphs,
    BindingAbi,
    SlotLifecycle,
    TenantBindings,
    TelemetryHealth,
}

impl ConformanceArea {
    pub const ALL: [Self; 10] = [
        Self::Discovery,
        Self::CapabilityVerifier,
        Self::Memory,
        Self::Events,
        Self::Kernels,
        Self::Graphs,
        Self::BindingAbi,
        Self::SlotLifecycle,
        Self::TenantBindings,
        Self::TelemetryHealth,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Discovery => "Discovery",
            Self::CapabilityVerifier => "Capability verifier",
            Self::Memory => "Memory",
            Self::Events => "Events",
            Self::Kernels => "Kernels",
            Self::Graphs => "Graphs",
            Self::BindingAbi => "Binding ABI",
            Self::SlotLifecycle => "Slot lifecycle",
            Self::TenantBindings => "Tenant bindings",
            Self::TelemetryHealth => "Telemetry/Health",
        }
    }
}

impl fmt::Display for ConformanceArea {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// How far a call has to travel to exercise a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowReach {
    /// Through the hosting-neutral adapter contract, so the row runs in either hosting mode.
    Adapter,
    /// Only by calling the plugin's function table directly, so the row runs in-process and the
    /// reason it cannot travel further is carried with it.
    AbiTableOnly(&'static str),
    /// Not reachable at all, with the reason.
    Unreachable(&'static str),
}

impl RowReach {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Adapter => "adapter",
            Self::AbiTableOnly(_) => "abi-table-only",
            Self::Unreachable(_) => "unreachable",
        }
    }

    /// Why the row cannot travel further, or the empty string when it can.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::Adapter => "",
            Self::AbiTableOnly(reason) | Self::Unreachable(reason) => reason,
        }
    }
}

/// What a row found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowOutcome {
    /// The rule held.
    Held,
    /// The rule did not hold, and this is the refusal code that came back instead.
    Violated(u32),
    /// The backend answered something the rule does not allow and nothing refused it. This is the
    /// outcome that matters most: it means the backend got away with something.
    Unrefused,
    /// The row was not run, with the reason.
    NotRun(&'static str),
}

impl fmt::Display for RowOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Held => formatter.write_str("held"),
            Self::Violated(code) => write!(formatter, "violated(refusal {code})"),
            Self::Unrefused => formatter.write_str("unrefused"),
            Self::NotRun(reason) => write!(formatter, "not-run: {reason}"),
        }
    }
}

/// One row of a backend conformance matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixRow {
    area: ConformanceArea,
    requirement: &'static str,
    test: &'static str,
    fixture: &'static str,
    reach: RowReach,
    outcome: RowOutcome,
}

impl MatrixRow {
    #[must_use]
    pub const fn new(
        area: ConformanceArea,
        requirement: &'static str,
        test: &'static str,
        fixture: &'static str,
        reach: RowReach,
        outcome: RowOutcome,
    ) -> Self {
        Self {
            area,
            requirement,
            test,
            fixture,
            reach,
            outcome,
        }
    }

    #[must_use]
    pub const fn area(&self) -> ConformanceArea {
        self.area
    }

    #[must_use]
    pub const fn requirement(&self) -> &'static str {
        self.requirement
    }

    #[must_use]
    pub const fn test(&self) -> &'static str {
        self.test
    }

    #[must_use]
    pub const fn fixture(&self) -> &'static str {
        self.fixture
    }

    #[must_use]
    pub const fn reach(&self) -> RowReach {
        self.reach
    }

    #[must_use]
    pub const fn outcome(&self) -> RowOutcome {
        self.outcome
    }
}

/// What one backend was found to do, in one hosting mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendConformanceMatrix {
    backend: &'static str,
    hosting: &'static str,
    rows: Vec<MatrixRow>,
}

impl BackendConformanceMatrix {
    #[must_use]
    pub const fn new(backend: &'static str, hosting: &'static str) -> Self {
        Self {
            backend,
            hosting,
            rows: Vec::new(),
        }
    }

    pub fn push(&mut self, row: MatrixRow) {
        self.rows.push(row);
    }

    #[must_use]
    pub fn rows(&self) -> &[MatrixRow] {
        &self.rows
    }

    #[must_use]
    pub const fn backend(&self) -> &'static str {
        self.backend
    }

    #[must_use]
    pub const fn hosting(&self) -> &'static str {
        self.hosting
    }

    /// Whether every row that ran held, and no row was left unrun for a reason nobody stated.
    #[must_use]
    pub fn all_held(&self) -> bool {
        self.rows
            .iter()
            .all(|row| matches!(row.outcome, RowOutcome::Held))
    }

    /// The rows that did not hold.
    #[must_use]
    pub fn failures(&self) -> Vec<MatrixRow> {
        self.rows
            .iter()
            .filter(|row| !matches!(row.outcome, RowOutcome::Held))
            .copied()
            .collect()
    }

    /// The outcomes alone, in order — what two hosting modes have to agree on.
    ///
    /// The hosting mode is deliberately not part of it: comparing matrices including the mode would
    /// compare the one thing that is supposed to differ. The requirement travels with the outcome
    /// so a comparison that passed because both sides ran a shorter table is visible.
    #[must_use]
    pub fn outcomes(&self) -> Vec<(ConformanceArea, &'static str, RowOutcome)> {
        self.rows
            .iter()
            .map(|row| (row.area, row.requirement, row.outcome))
            .collect()
    }

    /// The matrix as the markdown table the evidence carries.
    #[must_use]
    pub fn render(&self) -> String {
        let mut text = format!(
            "### {} — {}\n\n| Area | Requirement | Test | Fixture | Reach | Result |\n|---|---|---|---|---|---|\n",
            self.backend, self.hosting
        );
        for row in &self.rows {
            let reach = if row.reach.reason().is_empty() {
                row.reach.label().to_string()
            } else {
                format!("{} ({})", row.reach.label(), row.reach.reason())
            };
            text.push_str(&format!(
                "| {} | {} | `{}` | {} | {} | {} |\n",
                row.area, row.requirement, row.test, row.fixture, reach, row.outcome
            ));
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(outcome: RowOutcome) -> MatrixRow {
        MatrixRow::new(
            ConformanceArea::Discovery,
            "stable identity",
            "discovery_reports_one_device",
            "cpu-tables",
            RowReach::Adapter,
            outcome,
        )
    }

    #[test]
    fn a_matrix_with_a_failure_does_not_report_all_held() {
        let mut matrix = BackendConformanceMatrix::new("cpu", "in-process");
        matrix.push(row(RowOutcome::Held));
        assert!(matrix.all_held());
        matrix.push(row(RowOutcome::Unrefused));
        assert!(!matrix.all_held());
        assert_eq!(matrix.failures().len(), 1);
    }

    #[test]
    fn a_row_that_was_not_run_is_not_a_row_that_held() {
        let mut matrix = BackendConformanceMatrix::new("cpu", "worker-process");
        matrix.push(row(RowOutcome::NotRun("no adapter method")));
        assert!(!matrix.all_held());
        assert!(matrix.render().contains("not-run: no adapter method"));
    }

    #[test]
    fn outcomes_carry_the_requirement_so_a_shorter_table_is_visible() {
        let mut long = BackendConformanceMatrix::new("cpu", "in-process");
        long.push(row(RowOutcome::Held));
        long.push(MatrixRow::new(
            ConformanceArea::Memory,
            "allocation is zeroed",
            "free_zeroes_the_allocation",
            "cpu-tables",
            RowReach::Adapter,
            RowOutcome::Held,
        ));
        let mut short = BackendConformanceMatrix::new("cpu", "worker-process");
        short.push(row(RowOutcome::Held));
        assert_ne!(long.outcomes(), short.outcomes());
    }

    #[test]
    fn the_rendered_table_names_the_reason_a_row_could_not_travel() {
        let mut matrix = BackendConformanceMatrix::new("cpu", "in-process");
        matrix.push(MatrixRow::new(
            ConformanceArea::Memory,
            "allocation is zeroed",
            "free_zeroes_the_allocation",
            "cpu-tables",
            RowReach::AbiTableOnly("BackendAdapter has no alloc"),
            RowOutcome::Held,
        ));
        let rendered = matrix.render();
        assert!(rendered.contains("abi-table-only (BackendAdapter has no alloc)"));
        assert!(rendered.contains("| Memory | allocation is zeroed |"));
    }
}
