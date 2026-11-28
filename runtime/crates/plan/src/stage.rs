// =============================================================================
// File: stage.rs
// Description: Chapter 10's pipeline as one ordered, closed list — the single source of stage
//              order for the compiler and for the evidence that reports it.
// Example: PipelineStage::ArchitectureBuilder.successor()
// =============================================================================

use std::fmt;

macro_rules! stages {
    ($($name:ident => $text:literal),+ $(,)?) => {
        /// One stage of chapter 10's pipeline, in the order the chapter writes it.
        ///
        /// Deliberately **not** `#[non_exhaustive]` and deliberately generated from one list. The
        /// risk this card names is a pipeline written "by eye" with a stage quietly missing, and a
        /// second list of stages kept somewhere else is how that happens. There is one list; the
        /// enum, [`PipelineStage::ALL`] and the display text all come from it.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum PipelineStage {
            $($name,)+
        }

        impl PipelineStage {
            /// Every stage, in order. The order is the contract: [`Self::successor`] reads it.
            pub const ALL: &'static [Self] = &[$(Self::$name,)+];

            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$name => $text,)+
                }
            }
        }
    };
}

stages! {
    ArchitectureBuilder => "architecture-builder",
    HighIr => "high-ir",
    SemanticVerification => "semantic-verification",
    CanonicalizationAndDecomposition => "canonicalization-and-decomposition",
    CoreIr => "core-ir",
    FusionQuantLayoutShardingCandidates => "fusion-quant-layout-sharding-candidates",
    MidIrRegions => "mid-ir-regions",
    TargetDialectLoweringCandidates => "target-dialect-lowering-candidates",
    PlacementAndPartitionCandidates => "placement-and-partition-candidates",
    KernelSelectionAndAutotuning => "kernel-selection-and-autotuning",
    ExecutionPlanVariants => "execution-plan-variants",
}

impl PipelineStage {
    /// This stage's position in the pipeline.
    #[must_use]
    pub fn index(self) -> usize {
        // `ALL` is generated from the same list as the enum, so every variant is in it. The
        // fallback is `ALL.len()`, which orders an unfound stage after every real one rather than
        // before them; nothing can reach it, and nothing about it is a plausible default.
        Self::ALL
            .iter()
            .position(|stage| *stage == self)
            .unwrap_or(Self::ALL.len())
    }

    /// The stage that must follow this one, or `None` at the end of the pipeline.
    #[must_use]
    pub fn successor(self) -> Option<Self> {
        Self::ALL.get(self.index().saturating_add(1)).copied()
    }
}

impl fmt::Display for PipelineStage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn the_stage_list_is_chapter_tens_list_in_order() {
        // Chapter 10 draws eleven boxes. They are transcribed here from the chapter, not from the
        // enum, so a stage dropped from the enum fails rather than disappearing quietly.
        let from_the_chapter = [
            "architecture-builder",
            "high-ir",
            "semantic-verification",
            "canonicalization-and-decomposition",
            "core-ir",
            "fusion-quant-layout-sharding-candidates",
            "mid-ir-regions",
            "target-dialect-lowering-candidates",
            "placement-and-partition-candidates",
            "kernel-selection-and-autotuning",
            "execution-plan-variants",
        ];
        let declared: Vec<&str> = PipelineStage::ALL
            .iter()
            .map(|stage| stage.as_str())
            .collect();
        assert_eq!(declared, from_the_chapter);
    }

    #[test]
    fn successor_walks_the_list_once_and_stops() {
        let mut walked = Vec::new();
        let mut stage = Some(PipelineStage::ArchitectureBuilder);
        while let Some(current) = stage {
            walked.push(current);
            stage = current.successor();
        }
        assert_eq!(walked, PipelineStage::ALL.to_vec());
        assert_eq!(PipelineStage::ExecutionPlanVariants.successor(), None);
    }

    #[test]
    fn every_stage_has_a_distinct_name_and_position() {
        let names: BTreeSet<&str> = PipelineStage::ALL
            .iter()
            .map(|stage| stage.as_str())
            .collect();
        assert_eq!(names.len(), PipelineStage::ALL.len());
        for (position, stage) in PipelineStage::ALL.iter().enumerate() {
            assert_eq!(stage.index(), position);
        }
    }
}
