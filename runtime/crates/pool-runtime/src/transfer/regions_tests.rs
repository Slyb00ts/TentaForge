// =============================================================================
// File: regions_tests.rs
// Description: Scripted tests of the transfer engine's region words and limits (ADR-0069 step 3, slice 3a-7) over the progress tests' scripted model: a region registered on every card and numbered by the book (a refusal registering nothing), an unregister answering the book's holds before the device is asked and forgetting the region only once the device gave it back, and the limits word over the device's figures.
// Example: cargo test -p tenta-pool-runtime transfer::regions_tests
// =============================================================================

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use super::book::{Move, MoveKind};
use super::progress_tests::Model;
use super::regions::*;
use std::collections::BTreeMap;

/// What the scripted model's region calls answer, and what they were asked.
#[derive(Default)]
pub(super) struct Script {
    pub(super) register_refused: bool,
    pub(super) give_back_busy: bool,
    /// Each region's cards, by the book's id.
    pub(super) kept: BTreeMap<u64, Vec<u64>>,
    pub(super) asked: Vec<String>,
    pub(super) registrable: Option<u64>,
}

impl RegionWords for Model {
    type Grant = (u64, u64);
    type Cards = Vec<u64>;

    fn grant_extent(grant: &(u64, u64)) -> (u64, u64) {
        *grant
    }

    fn register_cards(&mut self, grant: &(u64, u64)) -> Result<Vec<u64>, String> {
        self.words.regions.asked.push(format!("register {grant:?}"));
        if self.words.regions.register_refused {
            return Err("Busy(\"the region could not be registered\")".to_owned());
        }
        Ok(vec![0x8000_0000 + grant.0, 0x9000_0000 + grant.0])
    }

    fn keep_cards(&mut self, id: u64, cards: Vec<u64>) {
        self.words.regions.kept.insert(id, cards);
    }

    fn give_back_cards(&mut self, id: u64) -> Result<(), String> {
        self.words.regions.asked.push(format!("give-back {id}"));
        if self.words.regions.give_back_busy {
            return Err(format!(
                "Busy(\"region {id}'s registration has not retired yet\")"
            ));
        }
        self.words.regions.kept.remove(&id);
        Ok(())
    }

    fn registrable(&self) -> Option<u64> {
        self.words.regions.registrable
    }

    fn region_cards(&self) -> u64 {
        2
    }
}

/// **A region is registered on every card and numbered by the book**: ids from one, each card's
/// registration kept under its id; a refusal registers nothing in the book.
///
/// **Mutation.** Number the region before the device registered it: this fails.
#[test]
fn a_region_is_registered_on_every_card_then_numbered() {
    let mut model = Model::new();
    assert_eq!(
        register_region(&mut model, &(0x7000_0000, 8192)).unwrap(),
        1
    );
    assert_eq!(
        register_region(&mut model, &(0x7100_0000, 4096)).unwrap(),
        2
    );
    assert_eq!(model.book.regions[&2].bytes, 4096);
    assert_eq!(
        model.words.regions.kept[&1],
        vec![0xf000_0000, 0x1_0000_0000]
    );
    model.words.regions.register_refused = true;
    assert!(register_region(&mut model, &(0x7200_0000, 4096)).is_err());
    assert_eq!(model.book.regions.len(), 2, "a refusal registers nothing");
    assert_eq!(model.book.next_region, 2);
}

/// **An unregister answers the book's holds before the device is asked, and forgets the region only
/// once the device gave it back**: a region a move names or a lost queue holds is `BUSY` with no
/// give-back asked; one never registered is `INVALID`; a device give-back still waiting keeps the
/// region in the book; a finished one removes it.
///
/// **Mutation.** Ask the device first, or forget the region before the device gave it back: this
/// fails.
#[test]
fn an_unregister_answers_the_holds_first_and_forgets_last() {
    let mut model = Model::new();
    let id = register_region(&mut model, &(0x7000_0000, 8192)).unwrap();
    model.words.regions.asked.clear();
    model.book.moves.push(Move::new(
        1,
        MoveKind::ExportPrefix { handle: 9 },
        (1, 0, 1),
        (0, 0),
        vec![id],
        0,
    ));
    assert_eq!(
        unregister_region(&mut model, id).unwrap_err(),
        format!("Busy(\"region {id} is named by a transfer in flight\")")
    );
    model.book.moves.clear();
    model.book.hold(&[id]);
    assert!(unregister_region(&mut model, id).is_err());
    model.book.held.clear();
    assert!(
        model.words.regions.asked.is_empty(),
        "the device is never asked"
    );
    assert_eq!(
        unregister_region(&mut model, 7).unwrap_err(),
        "Invalid(\"a region this model never registered\")"
    );
    model.words.regions.give_back_busy = true;
    assert!(unregister_region(&mut model, id).is_err());
    assert!(
        model.book.regions.contains_key(&id),
        "the book keeps it until the device gave it back"
    );
    model.words.regions.give_back_busy = false;
    unregister_region(&mut model, id).unwrap();
    assert!(!model.book.regions.contains_key(&id) && model.words.regions.kept.is_empty());
}

/// **The limits word folds the device's figures**: its bound over the cards a region registers on,
/// the regions registered now, and the windows a seat only where imports come in windows.
#[test]
fn the_limits_fold_the_devices_figures() {
    let mut model = Model::new();
    register_region(&mut model, &(0x7000_0000, 1 << 30)).unwrap();
    model.words.regions.registrable = Some(8 << 30);
    model.words.import.windowed = true;
    let word = transfer_async_limits(&model);
    assert_eq!(
        (word.max_registered_bytes, word.max_import_windows_per_seat),
        (5 << 30, 4)
    );
    model.words.import.windowed = false;
    model.words.regions.registrable = None;
    let word = transfer_async_limits(&model);
    assert_eq!(word.max_import_windows_per_seat, 0);
    assert_eq!(word.max_registered_bytes, !(4096 - 1));
}
