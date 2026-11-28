// =============================================================================
// File: drafter_holdings.rs
// Description: Which drafters a target holds when their owner does not (ABI 20 group 22): a DSpine drafter split over a target's tensor group and detached from it is kept, rank by rank, in that target's cards; a drafter whose target was released while it held it has given its image back with it. The executor asks this before an attach moves anything, and tells it of every detach and release.
// Example: let road = holdings.road(target, drafter)?;
// =============================================================================

//! **A detach of a split drafter makes nothing again** (TF-P02-104, 2026-11-20): before, a detach of a
//! DSpine drafter split over a tensor group put the whole drafter back together on its card from the
//! ranks' images (an allocation of the whole image beside a pool that fills the card to `--vram`),
//! and the release right after freed it again. Now every rank stays in the target's cards, detached
//! (it drafts, appends and captures nothing, its rings and housed rows are given back), and this record
//! says so: the drafter attaches again to that target alone, with no copy; an attach to another target
//! is refused [`AmdPluginRefusal::DrafterSplitStaysWithItsGroup`]; the drafter's release has the target
//! drop the ranks; the target's release takes them with it, and a later attach of the drafter is refused
//! [`AmdPluginRefusal::DrafterImageGivenBack`].

use super::error::{AmdPluginRefusal, AmdPluginResult};
use std::collections::{BTreeMap, BTreeSet};

/// **How a drafter attaches to a target**, decided before anything moves ([`DrafterHoldings::road`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttachRoad {
    /// Its owner lends it (the drafter's own image, whole), as every attach did before.
    Lend,
    /// Its ranks are kept detached in this very target: they are attached again where they are.
    AttachKept,
}

/// **The drafters a target holds for their owner** (the executor's record, by raw handle).
#[derive(Debug, Default)]
pub(crate) struct DrafterHoldings {
    /// A split drafter detached from its target and kept there: drafter -> target.
    kept: BTreeMap<u64, u64>,
    /// Drafters whose image went with the target that held it.
    given_back: BTreeSet<u64>,
}

impl DrafterHoldings {
    /// **How `drafter` attaches to `target`**, or why it cannot, asked before anything moves.
    ///
    /// # Errors
    ///
    /// [`AmdPluginRefusal::DrafterImageGivenBack`] for a drafter whose image went with its target;
    /// [`AmdPluginRefusal::DrafterSplitStaysWithItsGroup`] for a split kept in another target.
    pub(crate) fn road(&self, target: u64, drafter: u64) -> AmdPluginResult<AttachRoad> {
        if self.given_back.contains(&drafter) {
            return Err(AmdPluginRefusal::DrafterImageGivenBack);
        }
        match self.kept.get(&drafter) {
            Some(kept_by) if *kept_by == target => Ok(AttachRoad::AttachKept),
            Some(_) => Err(AmdPluginRefusal::DrafterSplitStaysWithItsGroup),
            None => Ok(AttachRoad::Lend),
        }
    }

    /// The drafter whose split `target` keeps detached, if any.
    pub(crate) fn kept_in(&self, target: u64) -> Option<u64> {
        self.kept
            .iter()
            .find(|(_, by)| **by == target)
            .map(|(drafter, _)| *drafter)
    }

    /// `drafter`'s split was detached from `target` and is kept there.
    pub(crate) fn kept(&mut self, drafter: u64, target: u64) {
        self.kept.insert(drafter, target);
    }

    /// `drafter`'s kept split is attached to its target again.
    pub(crate) fn attached_again(&mut self, drafter: u64) {
        self.kept.remove(&drafter);
    }

    /// **`drafter`'s kept split was dropped by its target** (another drafter attached in its place):
    /// its image is given back.
    pub(crate) fn dropped(&mut self, drafter: u64) {
        self.kept.remove(&drafter);
        self.given_back.insert(drafter);
    }

    /// **`target` is released**: every split it keeps goes with it, and so does `attached`, the drafter
    /// attached to it now (its image, whole or split, is in the target's cards).
    pub(crate) fn target_released(&mut self, target: u64, attached: Option<u64>) {
        while let Some(drafter) = self.kept_in(target) {
            self.dropped(drafter);
        }
        if let Some(drafter) = attached {
            self.given_back.insert(drafter);
        }
    }

    /// **`drafter` is released**: forgotten, answering the target that keeps its split, which drops it
    /// now.
    pub(crate) fn drafter_released(&mut self, drafter: u64) -> Option<u64> {
        self.given_back.remove(&drafter);
        self.kept.remove(&drafter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
    use tenta_device::plugin::status::Status;

    const TARGET: u64 = 0x10;
    const OTHER: u64 = 0x11;
    const DRAFTER: u64 = 0x20;

    /// The status and the group 39 record a refusal writes (ABI 42), through the shared note.
    fn record_of(refusal: &AmdPluginRefusal) -> (Status, u32, String) {
        let mut record = tenta_device::plugin::refusal::DeviceRefusalRecord::default();
        assert!(record.note(refusal), "a record of its own");
        let last = record.last();
        let detail = String::from_utf8_lossy(&last.detail[..last.detail_len as usize]).into_owned();
        (refusal.status(), last.code, detail)
    }

    /// **A detached split attaches again to its target alone**: the same target takes the kept road,
    /// another is refused `INVALID` by name with a record of its own (code `OTHER`), and nothing about
    /// the refusal moves the record of holdings.
    ///
    /// **Mutation caught:** a kept split answered `Lend` for another target (the remake's road back), or
    /// the refusal recording nothing.
    #[test]
    fn a_kept_split_attaches_again_to_its_target_alone() {
        let mut holdings = DrafterHoldings::default();
        assert_eq!(holdings.road(TARGET, DRAFTER), Ok(AttachRoad::Lend));
        holdings.kept(DRAFTER, TARGET);
        assert_eq!(holdings.kept_in(TARGET), Some(DRAFTER));
        assert_eq!(holdings.kept_in(OTHER), None);
        assert_eq!(holdings.road(TARGET, DRAFTER), Ok(AttachRoad::AttachKept));
        let refused = holdings.road(OTHER, DRAFTER).expect_err("another target");
        assert_eq!(refused, AmdPluginRefusal::DrafterSplitStaysWithItsGroup);
        let (status, code, detail) = record_of(&refused);
        assert_eq!(status, Status::INVALID);
        assert_eq!(code, Reason::OTHER);
        assert!(
            detail.starts_with("drafter-split-stays-with-its-group: "),
            "{detail}"
        );
        assert_eq!(holdings.road(TARGET, DRAFTER), Ok(AttachRoad::AttachKept));
        holdings.attached_again(DRAFTER);
        assert_eq!(holdings.road(OTHER, DRAFTER), Ok(AttachRoad::Lend));
        assert_eq!(holdings.kept_in(TARGET), None);
    }

    /// **A target released first takes the drafter's image with it**: a split it kept and a drafter
    /// attached to it are both given back, a later attach anywhere is refused `INVALID` by name with a
    /// record of its own, and the drafter's release then answers no target to drop anything and
    /// forgets it.
    ///
    /// **Mutation caught:** the released target's kept split left kept (an attach would reach a target
    /// that is gone), the attached drafter not given back (an attach answered `BUSY` forever, as the
    /// owner holds nothing), or the drafter's release still naming the gone target.
    #[test]
    fn a_target_released_first_gives_the_drafters_image_back() {
        let mut holdings = DrafterHoldings::default();
        holdings.kept(DRAFTER, TARGET);
        holdings.target_released(TARGET, None);
        for target in [TARGET, OTHER] {
            let refused = holdings.road(target, DRAFTER).expect_err("given back");
            assert_eq!(refused, AmdPluginRefusal::DrafterImageGivenBack);
            let (status, code, detail) = record_of(&refused);
            assert_eq!(status, Status::INVALID);
            assert_eq!(code, Reason::OTHER);
            assert!(detail.starts_with("drafter-image-given-back: "), "{detail}");
        }
        assert_eq!(holdings.drafter_released(DRAFTER), None);
        assert_eq!(holdings.road(OTHER, DRAFTER), Ok(AttachRoad::Lend));
        // a drafter attached when its target goes
        holdings.target_released(OTHER, Some(DRAFTER));
        assert_eq!(
            holdings.road(TARGET, DRAFTER),
            Err(AmdPluginRefusal::DrafterImageGivenBack)
        );
        assert_eq!(holdings.drafter_released(DRAFTER), None);
    }

    /// **The drafter's release names the target that keeps its split**, once: that target drops the
    /// ranks, and a second release, or a release of a drafter never split, names nothing.
    ///
    /// **Mutation caught:** the release forgetting the kept entry without naming its target (the ranks
    /// kept until the target's own release), or naming it twice.
    #[test]
    fn the_drafters_release_names_the_target_that_keeps_its_split() {
        let mut holdings = DrafterHoldings::default();
        holdings.kept(DRAFTER, TARGET);
        assert_eq!(holdings.drafter_released(DRAFTER), Some(TARGET));
        assert_eq!(holdings.drafter_released(DRAFTER), None);
        assert_eq!(holdings.kept_in(TARGET), None);
        assert_eq!(holdings.drafter_released(OTHER), None);
        // another drafter attached in place of a kept split gives the kept one back
        holdings.kept(DRAFTER, TARGET);
        holdings.dropped(DRAFTER);
        assert_eq!(holdings.kept_in(TARGET), None);
        assert_eq!(
            holdings.road(TARGET, DRAFTER),
            Err(AmdPluginRefusal::DrafterImageGivenBack)
        );
    }

    /// The body of the function `head` opens in `source`, up to its closing brace at four spaces.
    fn body<'a>(source: &'a str, head: &str) -> &'a str {
        let at = source.find(head).unwrap_or_else(|| panic!("{head}"));
        let rest = &source[at..];
        &rest[..rest
            .find("\n    }\n")
            .unwrap_or_else(|| panic!("{head}'s end"))]
    }

    /// **A detach of a target that holds no drafter changes nothing** (the review's Low of 79cd73db0: a
    /// draft pass that failed gave the drafter back, `settle_draft`, and the host's drop then sends its
    /// own detach to a target that holds none): every step the detach takes is a no-op there. The card's
    /// detach answers `None` before it touches anything, the feed-forwards' halves are two plain
    /// assignments, a kept rank is taken only from a card drafting with a split rank, the model answers
    /// `Nothing`, and the executor keeps nothing for `Nothing`. The behaviour needs a card; this pins the
    /// code that carries it. **Mutation caught:** the card's detach waiting its queues or undrawing rings
    /// before it knows it holds a drafter, a kept rank taken from a card with no split rank (a second
    /// detach would keep `None` over a rank kept earlier), or `Nothing` noting a kept split.
    #[test]
    fn a_detach_of_a_target_holding_no_drafter_changes_nothing() {
        let schedule = include_str!("../kernels/schedule.rs");
        let detach = body(schedule, "    pub fn detach_drafter(&mut self)");
        let first = detach
            .lines()
            .find(|line| line.trim_start().starts_with("let "))
            .expect("the detach's first statement");
        assert_eq!(first.trim(), "let mut drafter = self.drafter.take()?;");
        let mlp = body(schedule, "    pub fn detach_drafter_mlp(&mut self)");
        let statements: Vec<&str> = mlp
            .lines()
            .skip(1)
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .collect();
        assert_eq!(
            statements,
            ["self.drafter_mlp = None;", "self.drafter_mlp_peer = false;"]
        );
        let keep = body(schedule, "    pub(crate) fn keep_detached_rank(&mut self)");
        let check = keep
            .find("if !self.drafts_split_only()")
            .expect("the check");
        assert!(check < keep.find("self.detach_drafter()").expect("the detach"));
        let head = body(schedule, "    pub fn drop_draft_head(&mut self)");
        assert!(head.contains("self.draft_head.take().is_some()"));
        let resident = include_str!("resident.rs");
        let model = body(
            resident,
            "    pub(crate) fn detach_drafter(&mut self) -> DetachedDrafter",
        );
        assert!(model.contains("engine.keep_detached_rank()"));
        assert!(model.contains("map_or(DetachedDrafter::Nothing, DetachedDrafter::Whole)"));
        let executor = include_str!("executor.rs");
        let back = body(executor, "    fn return_drafter(&mut self, model_raw: u64)");
        assert!(back.contains(
            "(resident::DetachedDrafter::Whole(_) | resident::DetachedDrafter::Nothing, _) => {}"
        ));
        let settle = body(executor, "    pub(crate) fn settle_draft(");
        assert!(settle.contains("self.return_drafter(model_raw);"));
        // a detach makes nothing again
        assert!(!resident.contains("fn remake_split_dspine("));
        assert!(!schedule.contains("fn take_lent_dspine("));
    }
}
