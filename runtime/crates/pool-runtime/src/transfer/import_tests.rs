// =============================================================================
// File: import_tests.rs
// Description: Scripted tests of the transfer engine's prefix import (ADR-0069 step 3, slice 3a-5): the import across a model's cards (every card admits, then prepares, then maps; a first card's failure gives the seat back, a later one fences), and group 44's enqueue_import_prefix over the progress tests' scripted model: its refusals in order, the dense engine's whole image, the mixed engine's chain opened with its first window and continued, the header's misses, the pools short with nothing recorded, a refused window ending the chain.
// Example: cargo test -p tenta-pool-runtime transfer::import_tests
// =============================================================================

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use super::book::MoveKind;
use super::codec::HostSpan;
use super::image::{CardLayout, ENGINE_MIXED, ImageLayout};
use super::import::*;
use super::progress_tests::Model;
use super::words::{CardPart, Sharing};
use std::io;
use tenta_device::plugin::repr::{
    ModelHandle, PrefixShareRepr, PrefixTransferRepr, SecurityEnvelope, TransferSegmentRepr,
    WorkspaceHandle,
};

// ---- import_across over scripted cards --------------------------------------------------------

#[derive(Default)]
struct Card {
    refuse: bool,
    unprepared: bool,
    fail: bool,
    stuck: bool,
    blocks: Vec<u32>,
    log: Vec<&'static str>,
}

impl ImportCards for Card {
    type Seat = u32;
    type Error = io::Error;

    fn admit_import(&self, _: u32, _: usize, _: &CardLayout) -> io::Result<()> {
        if self.refuse {
            Err(io::Error::other("no"))
        } else {
            Ok(())
        }
    }

    fn prepare_import(&mut self, _: &CardLayout, _: ImportRoad) -> io::Result<()> {
        self.log.push("prepare");
        if self.unprepared {
            Err(io::Error::other("no queue"))
        } else {
            Ok(())
        }
    }

    fn map_import(
        &mut self,
        _: u32,
        _: usize,
        _: &CardLayout,
        _: ImportRoad,
    ) -> io::Result<Vec<u32>> {
        self.log.push("map");
        if self.fail {
            return Err(io::Error::other("copy failed"));
        }
        Ok(self.blocks.clone())
    }

    fn release_seat(&mut self, _: u32, _: ImportRoad) -> io::Result<()> {
        self.log.push("release");
        if self.stuck {
            Err(io::Error::other("stuck"))
        } else {
            Ok(())
        }
    }
}

fn layout(cards: usize) -> ImageLayout {
    ImageLayout {
        engine: ENGINE_MIXED,
        positions: 64,
        lanes: Vec::new(),
        cards: (0..cards)
            .map(|_| CardLayout {
                kv_bytes: 8192,
                state_bytes: 4096,
                key_block: 256,
                value_block: 256,
                layers: 2,
                ring: 0,
            })
            .collect(),
    }
}

fn across(a: &mut Card, b: &mut Card) -> ImportStage<io::Error> {
    let mut cards = vec![a, b];
    import_across(&mut cards, 1, 64, &layout(2), &[ImportRoad::Chain; 2])
}

/// **Every card admits, then every card prepares, before any card maps**; a first card that fails
/// gives its seat back (fenced where it cannot); a later card that fails or maps other blocks
/// fences; cards that are not the layout's are unmatched.
///
/// **Mutation.** Prepare inside the map loop, answer a first card's failure as fenced, or take a
/// later card's other blocks: a row moves.
#[test]
fn an_import_asks_every_card_before_any_maps() {
    let card = |blocks: Vec<u32>| Card {
        blocks,
        ..Card::default()
    };
    let (mut a, mut b) = (card(vec![1, 2]), card(vec![1, 2]));
    b.refuse = true;
    assert!(matches!(
        across(&mut a, &mut b),
        ImportStage::AdmitRefused(1, _)
    ));
    assert!(a.log.is_empty(), "nothing prepared or mapped");
    let (mut a, mut b) = (card(vec![1, 2]), card(vec![1, 2]));
    b.unprepared = true;
    assert!(matches!(
        across(&mut a, &mut b),
        ImportStage::PrepareRefused(1, _)
    ));
    assert_eq!(a.log, vec!["prepare"], "no card mapped");
    let (mut a, mut b) = (card(vec![1, 2]), card(vec![1, 2]));
    a.fail = true;
    assert!(matches!(
        across(&mut a, &mut b),
        ImportStage::FirstMapRefused(_)
    ));
    assert_eq!(a.log, vec!["prepare", "map", "release"]);
    a.stuck = true;
    a.log.clear();
    match across(&mut a, &mut b) {
        ImportStage::Fenced(cause) => {
            assert_eq!(cause, "card 0 could not give an import's seat back: stuck");
        }
        other => panic!("{other:?}"),
    }
    let (mut a, mut b) = (card(vec![1, 2]), card(vec![1, 2]));
    b.fail = true;
    assert!(
        matches!(across(&mut a, &mut b), ImportStage::Fenced(cause) if cause == "card 1: copy failed")
    );
    let (mut a, mut b) = (card(vec![1, 2]), card(vec![3, 4]));
    assert!(
        matches!(across(&mut a, &mut b), ImportStage::Fenced(cause) if cause == "card 1 mapped other blocks than card 0")
    );
    let (mut a, mut b) = (card(vec![1, 2]), card(vec![1, 2]));
    assert!(matches!(across(&mut a, &mut b), ImportStage::Done));
    let mut one = vec![&mut a];
    assert!(matches!(
        import_across(&mut one, 1, 64, &layout(2), &[ImportRoad::Chain; 2]),
        ImportStage::Unmatched
    ));
}

// ---- enqueue_import_prefix over the scripted model --------------------------------------------

/// What the scripted model's import calls answer, and what they were asked.
#[derive(Default)]
pub(super) struct Script {
    /// The bytes of region 1 the header is read from.
    pub(super) image: Vec<u8>,
    pub(super) seats: u32,
    pub(super) pending: Option<u32>,
    pub(super) receiving: Option<u32>,
    pub(super) holds: Option<u32>,
    /// The seat nobody acquired, which the word takes itself.
    pub(super) unacquired: Option<u32>,
    pub(super) windowed: bool,
    /// What the dense engine's whole import or the mixed engine's map answers (`None`: done).
    pub(super) begins: Option<Began<String>>,
    /// The card at which a window's job is refused.
    pub(super) window_fails_at: Option<usize>,
    pub(super) asked: Vec<String>,
}

impl PrefixImport for Model {
    fn admit_seat(&self, slot: u32) -> Result<(), String> {
        if slot < self.words.import.seats {
            Ok(())
        } else {
            Err("Invalid(\"a slot outside this workspace's seats\")".to_owned())
        }
    }

    fn admit_not_pending(&self, slot: u32) -> Result<(), String> {
        if self.words.import.pending == Some(slot) {
            Err(format!("pending {slot}"))
        } else {
            Ok(())
        }
    }

    fn receiving_slot(&self) -> Option<u32> {
        self.words.import.receiving
    }

    fn seat_holds_positions(&self, slot: u32) -> bool {
        self.words.import.holds == Some(slot)
    }

    fn seat_held(why: &'static str) -> String {
        format!("seat-held: {why}")
    }

    fn imports_in_windows(&self) -> bool {
        self.words.import.windowed
    }

    fn ensure_seat(&mut self, slot: u32) -> Result<bool, String> {
        self.words.import.asked.push(format!("ensure {slot}"));
        Ok(self.words.import.unacquired == Some(slot))
    }

    fn give_made_seat_back(&mut self, slot: u32) {
        self.words.import.asked.push(format!("unmake {slot}"));
    }

    fn read_header(&mut self, spans: &[HostSpan], into: &mut [u8]) -> usize {
        let mut done = 0;
        for span in super::codec::part_spans(spans, 0, into.len()) {
            let start = span.offset as usize;
            let Some(from) = self.words.import.image.get(start..start + span.bytes) else {
                break;
            };
            into[done..done + span.bytes].copy_from_slice(from);
            done += span.bytes;
        }
        done
    }

    fn miss_no_layout(positions: u64) -> String {
        format!("no-layout {positions}")
    }

    fn miss_header(positions: u64) -> String {
        format!("header {positions}")
    }

    fn miss_length(image_bytes: u64, expected: Option<u64>, positions: u64) -> String {
        format!("length {image_bytes} {expected:?} {positions}")
    }

    fn miss_no_sharing() -> String {
        "no-sharing".to_owned()
    }

    fn pools_short(bytes_short: u64) -> String {
        format!("pools-short {bytes_short}")
    }

    fn begin_whole_import(
        &mut self,
        slot: u32,
        positions: usize,
        parts: &[Vec<HostSpan>],
        ticket: u64,
    ) -> Result<Began<String>, String> {
        self.words.import.asked.push(format!(
            "whole slot={slot} positions={positions} parts={} ticket={ticket}",
            parts.len()
        ));
        Ok(self
            .words
            .import
            .begins
            .clone()
            .unwrap_or(Began::Copying(parts.len())))
    }

    fn map_import_cards(
        &mut self,
        slot: u32,
        positions: usize,
        parsed: &ImageLayout,
    ) -> Result<Began<String>, String> {
        self.words.import.asked.push(format!(
            "map slot={slot} positions={positions} cards={}",
            parsed.cards.len()
        ));
        Ok(self.words.import.begins.clone().unwrap_or(Began::Mapped))
    }

    fn import_window_cards(
        &mut self,
        ticket: u64,
        slot: u32,
        parts: &[CardPart],
    ) -> (usize, Option<String>) {
        self.words.import.asked.push(format!(
            "window ticket={ticket} slot={slot} reaches={}",
            parts.iter().filter(|part| part.is_some()).count()
        ));
        if let Some(card) = self.words.import.window_fails_at {
            return (card, Some(format!("card {card} refused the window")));
        }
        (parts.len(), None)
    }
}

/// The two-card image: a 96-byte header and two parts of 12,288 bytes.
const IMAGE: u64 = 96 + 2 * 12_288;

/// A model with one region holding the two-card image's header, four seats, windows, snapshots.
fn model(sharing: Sharing) -> Model {
    let mut model = Model::new();
    model.book.add_region(0x7000_0000, 1 << 20);
    model.words.layout = Some(layout(2));
    model.words.sharing = Some(sharing);
    model.words.import.image = layout(2).header();
    model.words.import.image.resize(IMAGE as usize, 0);
    model.words.import.seats = 4;
    model.words.import.windowed = true;
    model
}

fn transfer(slot: u32, image_bytes: u64, offset: u64) -> PrefixTransferRepr {
    PrefixTransferRepr {
        struct_size: std::mem::size_of::<PrefixTransferRepr>(),
        share: PrefixShareRepr {
            struct_size: std::mem::size_of::<PrefixShareRepr>(),
            security: SecurityEnvelope {
                security_context: 22,
                tenant: 11,
            },
            device_incarnation: 1,
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot,
            scope: PrefixShareRepr::SCOPE_TENANT,
            handle: 5,
            positions: 64,
            owner_tenant: 11,
            owner_context: 22,
        },
        offset,
        image_bytes,
    }
}

fn segments(offset: u64, length: u64) -> [TransferSegmentRepr; 1] {
    [TransferSegmentRepr {
        region: 1,
        offset,
        length,
    }]
}

/// **A whole image on the dense engine is one job a card, recorded at the seat's positions**: the
/// seat taken, the header read and admitted, every card's spans handed over, the move recorded
/// not chained.
#[test]
fn a_whole_import_on_the_dense_engine_is_one_move() {
    let mut model = model(Sharing::Blocks);
    enqueue_import_prefix(&mut model, &transfer(2, IMAGE, 0), &segments(0, IMAGE), 7).unwrap();
    assert_eq!(
        model.words.import.asked,
        vec![
            "ensure 2".to_owned(),
            "whole slot=2 positions=64 parts=2 ticket=7".to_owned()
        ]
    );
    let each = &model.book.moves[0];
    assert_eq!(
        (
            each.kind,
            each.jobs,
            each.positions,
            each.chained,
            each.missed
        ),
        (MoveKind::ImportPrefix { slot: 2 }, 2, 64, false, false)
    );
}

/// **On the mixed engine the first window opens the seat's chain and later windows continue it**:
/// the map across every card, the chain opened with the first window's job, the move chained; the
/// next window enqueued where the last ended and the chain moved on.
///
/// **Mutation.** Record the first window unchained, or leave the chain's next where it was: this
/// fails.
#[test]
fn a_windowed_import_opens_the_chain_and_continues_it() {
    let mut model = model(Sharing::Snapshots);
    enqueue_import_prefix(&mut model, &transfer(2, IMAGE, 0), &segments(0, 12_288), 7).unwrap();
    assert_eq!(
        model.words.import.asked,
        vec![
            "ensure 2".to_owned(),
            "map slot=2 positions=64 cards=2".to_owned(),
            "window ticket=7 slot=2 reaches=1".to_owned()
        ]
    );
    let chain = &model.book.imports[&2];
    assert_eq!(
        (chain.next, chain.windows.clone(), chain.positions),
        (12_288, vec![7], 64)
    );
    assert!(model.book.moves[0].chained && model.book.moves[0].jobs == 1);
    enqueue_import_prefix(
        &mut model,
        &transfer(2, IMAGE, 12_288),
        &segments(12_288, IMAGE - 12_288),
        8,
    )
    .unwrap();
    let chain = &model.book.imports[&2];
    assert_eq!((chain.next, chain.windows.clone()), (IMAGE, vec![7, 8]));
    let next = &model.book.moves[1];
    assert_eq!(
        (next.offset, next.window, next.chained, next.jobs),
        (12_288, IMAGE - 12_288, true, 2)
    );
}

/// **The import's refusals come in AMD's order and take nothing**: a slot outside the seats, a
/// seat another word holds, a seat receiving a windowed import, a seat holding positions, the
/// fence, a window on a model whose imports are whole; and the pools short (`BUSY`, the bytes
/// named) records no move.
#[test]
fn the_imports_refusals_come_in_order_and_take_nothing() {
    let refused = |model: &mut Model, transfer: PrefixTransferRepr, length: u64| {
        let answer = enqueue_import_prefix(model, &transfer, &segments(0, length), 7).unwrap_err();
        assert!(model.book.moves.is_empty(), "{answer}");
        assert!(
            !model
                .words
                .import
                .asked
                .iter()
                .any(|a| a.starts_with("ensure")),
            "{answer}"
        );
        answer
    };
    let mut m = model(Sharing::Snapshots);
    assert_eq!(
        refused(&mut m, transfer(9, IMAGE, 0), IMAGE),
        "Invalid(\"a slot outside this workspace's seats\")"
    );
    m.words.import.pending = Some(2);
    assert_eq!(refused(&mut m, transfer(2, IMAGE, 0), IMAGE), "pending 2");
    m.words.import.pending = None;
    m.words.import.receiving = Some(2);
    assert_eq!(
        refused(&mut m, transfer(2, IMAGE, 0), IMAGE),
        "Busy(\"seat 2 is receiving a windowed import\")"
    );
    m.words.import.receiving = None;
    m.words.import.holds = Some(2);
    assert_eq!(
        refused(&mut m, transfer(2, IMAGE, 0), IMAGE),
        "seat-held: an image is imported into a seat that holds positions"
    );
    m.words.import.holds = None;
    m.fenced = Some("lost".to_owned());
    assert_eq!(
        refused(&mut m, transfer(2, IMAGE, 0), IMAGE),
        "fenced: lost"
    );
    m.fenced = None;
    m.words.import.windowed = false;
    assert_eq!(
        refused(&mut m, transfer(2, IMAGE, 0), 12_288),
        "Invalid(\"an import window short of its image on a model whose imports are whole\")"
    );
    // the pools short: the seat was taken (ensure), no move recorded
    let mut m = model(Sharing::Snapshots);
    m.words.import.begins = Some(Began::NoRoom { bytes_short: 8192 });
    let answer =
        enqueue_import_prefix(&mut m, &transfer(2, IMAGE, 0), &segments(0, IMAGE), 7).unwrap_err();
    assert_eq!(answer, "pools-short 8192");
    assert!(m.book.moves.is_empty() && m.book.imports.is_empty());
}

/// **An image that is not this model's is a move that answers a miss, nothing mapped**: a header of
/// another layout, an image of another length, a header the spans cannot read, a model that shares
/// no prefix; each recorded missed with its reason and no card asked.
#[test]
fn an_image_that_is_not_this_models_is_a_missed_move() {
    let miss_of = |model: &mut Model, image_bytes: u64| {
        enqueue_import_prefix(
            model,
            &transfer(2, image_bytes, 0),
            &segments(0, image_bytes),
            7,
        )
        .unwrap();
        let each = model.book.moves.pop().unwrap();
        assert!(each.missed && each.jobs == 0);
        assert!(
            !model
                .words
                .import
                .asked
                .iter()
                .any(|a| a.starts_with("map") || a.starts_with("window"))
        );
        each.miss.unwrap()
    };
    let mut m = model(Sharing::Snapshots);
    m.words.import.image[12] = 9; // another engine
    assert_eq!(miss_of(&mut m, IMAGE), "header 64");
    let mut m = model(Sharing::Snapshots);
    assert_eq!(
        miss_of(&mut m, IMAGE + 4096),
        format!("length {} Some({IMAGE}) 64", IMAGE + 4096)
    );
    let mut m = model(Sharing::Snapshots);
    m.words.import.image.truncate(10);
    assert_eq!(miss_of(&mut m, IMAGE), "header 64");
    let mut m = model(Sharing::Snapshots);
    m.words.sharing = None;
    assert_eq!(miss_of(&mut m, IMAGE), "no-sharing");
    let mut m = model(Sharing::Snapshots);
    m.words.layout = None;
    assert_eq!(miss_of(&mut m, IMAGE), "no-layout 64");
}

/// **A first window a card refuses ends the chain**: the cards that began give their jobs up, the
/// chain is dropped and the seat given back empty, and the word refuses with no move recorded.
#[test]
fn a_refused_first_window_ends_the_chain() {
    let mut model = model(Sharing::Snapshots);
    model.words.import.window_fails_at = Some(1);
    let answer = enqueue_import_prefix(&mut model, &transfer(2, IMAGE, 0), &segments(0, IMAGE), 7)
        .unwrap_err();
    assert_eq!(answer, "card 1 refused the window");
    assert_eq!(model.cards[0].abandoned, vec![7]);
    assert!(model.book.imports.is_empty() && model.book.moves.is_empty());
    assert!(
        model.log.contains(&"give-back 2".to_owned()),
        "{:?}",
        model.log
    );
}

/// **A refused import gives back the seat it took itself**: short pools, a first window a card refuses and a device's answer no
/// chain carries leave a seat nobody acquired as it was; one the host acquired stays the host's, and so does a seat whose
/// move answers a miss.
///
/// **Mutation (run).** Return the refusal past the give-back: the seat keeps its id and its record.
#[test]
fn a_refused_import_keeps_no_seat_it_took() {
    type Way = fn(&mut Script);
    let short: Way = |script| script.begins = Some(Began::NoRoom { bytes_short: 8192 });
    let window: Way = |script| script.window_fails_at = Some(1);
    let missed: Way = |script| script.begins = Some(Began::Missed("foreign".to_owned()));
    for (way, refused) in [(short, true), (window, true), (missed, false)] {
        for (unacquired, given) in [(Some(2), refused), (None, false)] {
            let mut model = model(Sharing::Snapshots);
            model.words.import.unacquired = unacquired;
            way(&mut model.words.import);
            let word = transfer(2, IMAGE, 0);
            let answer = enqueue_import_prefix(&mut model, &word, &segments(0, IMAGE), 7);
            assert_eq!(answer.is_err(), refused, "{answer:?}");
            let asked = &model.words.import.asked;
            assert_eq!(asked.contains(&"unmake 2".to_owned()), given, "{asked:?}");
        }
    }
}

/// One scripted rank of [`map_on_every_rank`]: what its map answers, and the words it was asked.
struct ScriptedRank {
    answer: Result<Vec<(u32, usize)>, &'static str>,
    give_back: Result<(), &'static str>,
    words: Vec<&'static str>,
}

fn rank(answer: Result<Vec<(u32, usize)>, &'static str>) -> ScriptedRank {
    ScriptedRank {
        answer,
        give_back: Ok(()),
        words: Vec::new(),
    }
}

fn map_ranks(ranks: &mut [ScriptedRank]) -> RanksMapped<&'static str> {
    map_on_every_rank(
        ranks,
        |_, rank| {
            rank.words.push("map");
            rank.answer.clone()
        },
        |_, rank| {
            rank.words.push("give-back");
            rank.give_back
        },
    )
}

/// **A tensor group's whole image maps on every rank or on none** (ADR-0069 amendment of 2026-12-08): ranks that claim
/// one map are done and give nothing back; a later rank's refusal gives back every claim through its own, last first, and
/// is the ordinary refusal; a rank that claims other runs, or a claim that cannot be given back, fences.
///
/// **Mutation.** Give back only the ranks before the refusing one (its partial claim kept), or let a rank of other runs
/// stand: this fails.
#[test]
fn a_groups_whole_image_maps_on_every_rank_or_none() {
    let runs = vec![(4_u32, 3_usize), (9, 1)];
    let mut ranks = [rank(Ok(runs.clone())), rank(Ok(runs.clone()))];
    assert_eq!(map_ranks(&mut ranks), RanksMapped::Done);
    assert!(ranks.iter().all(|rank| rank.words == ["map"]));

    let mut ranks = [rank(Ok(runs.clone())), rank(Err("room"))];
    assert_eq!(
        map_ranks(&mut ranks),
        RanksMapped::Refused {
            rank: 1,
            error: "room"
        }
    );
    assert_eq!(ranks[0].words, ["map", "give-back"]);
    assert_eq!(ranks[1].words, ["map", "give-back"]);

    // a first rank's refusal holds nothing on any rank, and the rank after it is never asked
    let mut ranks = [rank(Err("room")), rank(Ok(runs.clone()))];
    assert!(matches!(
        map_ranks(&mut ranks),
        RanksMapped::Refused { rank: 0, .. }
    ));
    assert!(ranks[1].words.is_empty());

    let mut ranks = [rank(Ok(runs.clone())), rank(Ok(vec![(5, 4)]))];
    assert!(matches!(map_ranks(&mut ranks), RanksMapped::Fenced(_)));
    assert_eq!(ranks[0].words, ["map", "give-back"]);

    let mut ranks = [rank(Ok(runs.clone())), rank(Err("room"))];
    ranks[0].give_back = Err("lost");
    assert!(matches!(map_ranks(&mut ranks), RanksMapped::Fenced(_)));
}
