// =============================================================================
// File: words_tests.rs
// Description: Scripted tests of the transfer engine's enqueue words (ADR-0069 step 3, slices 3a-4 to 3a-7) over the progress tests' scripted model: the prefix export's refusals in their order, a whole and a windowed export (each card's share, the staged export forgotten before any card, the header written once every card's job is enqueued), a card's refusal giving the jobs up, and the snapshot rings in the header.
// Example: cargo test -p tenta-pool-runtime transfer::words_tests
// =============================================================================

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use super::book::MoveKind;
use super::codec::HostSpan;
use super::image::{CardLayout, ENGINE_MIXED, ImageLayout};
use super::progress_tests::Model;
use super::words::*;
use crate::place::HostRegionId;
use std::collections::BTreeMap;
use tenta_device::plugin::repr::{
    ModelHandle, PrefixShareRepr, PrefixTransferRepr, SecurityEnvelope, TransferSegmentRepr,
    WorkspaceHandle,
};

/// What the scripted model's enqueue calls answer, and what they were asked.
#[derive(Default)]
pub(super) struct Script {
    pub(super) prefixes: BTreeMap<u64, PrefixHeld>,
    pub(super) layout: Option<ImageLayout>,
    pub(super) sharing: Option<Sharing>,
    pub(super) rings: Option<Vec<u32>>,
    /// Each card's drafter part of a dense image (`drafter_parts`), `None` for none.
    pub(super) drafter: Option<Vec<(u64, u32)>>,
    /// The card at which `export_cards` fails (its refusal), `None` for none.
    pub(super) fails_at: Option<usize>,
    /// Whether the header write is refused.
    pub(super) header_refused: bool,
    /// The prefix import's script ([`super::import_tests`]).
    pub(super) import: super::import_tests::Script,
    /// The seat words' script ([`super::seat_words_tests`]).
    pub(super) seat: super::seat_words_tests::Script,
    /// The region words' script ([`super::regions_tests`]).
    pub(super) regions: super::regions_tests::Script,
    pub(super) asked: Vec<String>,
    /// Each header write: its window and bytes.
    pub(super) headers: Vec<((usize, usize), Vec<u8>)>,
}

impl TransferWords for Model {
    fn rename_shared_blocks(&mut self) -> Result<(), String> {
        self.words.asked.push("rename".to_owned());
        Ok(())
    }

    fn prefix(&self, handle: u64) -> Option<PrefixHeld> {
        self.words.prefixes.get(&handle).cloned()
    }

    fn layout(&self, _positions: usize) -> Result<Option<ImageLayout>, String> {
        Ok(self.words.layout.clone())
    }

    fn sharing(&self) -> Option<Sharing> {
        self.words.sharing
    }

    fn snapshot_rings(&mut self, _handle: u64) -> Option<Vec<u32>> {
        self.words.rings.clone()
    }

    fn drafter_parts(&mut self, _handle: u64) -> Option<Vec<(u64, u32)>> {
        self.words.drafter.clone()
    }

    fn forget_staged(&mut self) {
        self.words.asked.push("forget".to_owned());
    }

    fn export_cards(
        &mut self,
        ticket: u64,
        held: &PrefixHeld,
        handle: u64,
        sharing: Sharing,
        (parts, ranges): (&[CardPart], &[(usize, usize)]),
    ) -> Result<(usize, Option<String>), String> {
        self.words.asked.push(format!(
            "export ticket={ticket} handle={handle} blocks={:?} sharing={sharing:?} ranges={ranges:?} parts={}",
            held.blocks,
            parts
                .iter()
                .map(|part| part.as_ref().map_or("none".to_owned(), |(spans, within)| {
                    format!("{}@{within:?}", spans.len())
                }))
                .collect::<Vec<_>>()
                .join(",")
        ));
        if let Some(card) = self.words.fails_at {
            return Ok((card, Some(format!("card {card} refused"))));
        }
        Ok((parts.len(), None))
    }

    fn write_header(
        &mut self,
        _spans: &[HostSpan],
        header: &[u8],
        (offset, window): (usize, usize),
    ) -> Result<u64, String> {
        if self.words.header_refused {
            return Err("busy: the region's slice".to_owned());
        }
        let bytes = header.len().saturating_sub(offset).min(window);
        self.words.asked.push(format!("header {bytes}"));
        self.words.headers.push(((offset, window), header.to_vec()));
        Ok(bytes as u64)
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

fn held(snapshot: bool) -> PrefixHeld {
    PrefixHeld {
        blocks: vec![3, 4, 5, 6],
        positions: 64,
        scope: PrefixShareRepr::SCOPE_TENANT,
        owner: (11, 22),
        snapshot,
    }
}

/// A model with one region of 1 MiB, the two-card layout, a snapshot handle 9.
fn model() -> Model {
    let mut model = Model::new();
    model.book.add_region(0x7000_0000, 1 << 20);
    model.words.prefixes.insert(9, held(true));
    model.words.layout = Some(layout(2));
    model.words.sharing = Some(Sharing::Snapshots);
    model.words.rings = Some(vec![0, 0]);
    model
}

fn transfer(handle: u64, image_bytes: u64, offset: u64) -> PrefixTransferRepr {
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
            slot: 0,
            scope: PrefixShareRepr::SCOPE_TENANT,
            handle,
            positions: 64,
            owner_tenant: 11,
            owner_context: 22,
        },
        offset,
        image_bytes,
    }
}

fn segments(length: u64) -> [TransferSegmentRepr; 1] {
    [TransferSegmentRepr {
        region: 1,
        offset: 0,
        length,
    }]
}

/// The two-card image: a 96-byte header and two parts of 12,288 bytes.
const IMAGE: u64 = 96 + 2 * 12_288;

/// **A whole export gives every card its share, forgets the staged export first and writes the
/// header last**: each card's part is its range of the image at its own addresses, the move is
/// recorded with every card's job and the header's bytes.
///
/// **Mutation.** Write the header before the cards' jobs, or count a card the window does not
/// reach as a job: this fails.
#[test]
fn a_whole_export_gives_each_card_its_share_and_writes_the_header_last() {
    let mut model = model();
    enqueue_export_prefix(&mut model, &transfer(9, IMAGE, 0), &segments(IMAGE), 7).unwrap();
    assert_eq!(
        model.words.asked,
        vec![
            "rename".to_owned(),
            "forget".to_owned(),
            "export ticket=7 handle=9 blocks=[3, 4, 5, 6] sharing=Snapshots ranges=[(96, 12384), (12384, 24672)] parts=1@(0, 12288),1@(0, 12288)".to_owned(),
            "header 96".to_owned(),
        ]
    );
    let each = &model.book.moves[0];
    assert_eq!(
        (each.ticket, each.kind, each.jobs, each.header, each.window),
        (7, MoveKind::ExportPrefix { handle: 9 }, 2, 96, IMAGE)
    );
    // every card's part is cut from the same spans, by region (each card's queue resolves a region
    // at its own address)
    let spans = card_spans(&model, &segments(IMAGE), IMAGE).unwrap();
    assert_eq!(
        spans,
        vec![HostSpan {
            region: HostRegionId(1),
            offset: 0,
            bytes: IMAGE as usize
        }]
    );
}

/// **A window reaches only the cards it covers**: a window inside the second card's part gives the
/// first card no job, writes no header byte, and records one job.
#[test]
fn a_window_reaches_only_the_cards_it_covers() {
    let mut model = model();
    let offset = 16_384;
    enqueue_export_prefix(&mut model, &transfer(9, IMAGE, offset), &segments(4096), 8).unwrap();
    assert!(
        model.words.asked[2].ends_with("parts=none,1@(4000, 8096)"),
        "{:?}",
        model.words.asked
    );
    assert_eq!(model.words.asked[3], "header 0");
    assert_eq!(
        (model.book.moves[0].jobs, model.book.moves[0].header),
        (1, 0)
    );
}

/// **The export's refusals come in AMD's order, with its sentences, before anything moves**: a
/// ticket in flight, a window past the image, a held region (`BUSY`; the fence first on a fenced
/// model), a handle the model does not hold, a scope or positions that do not admit, a model of no
/// layout, the fence, a model that does not share, a snapshot model's handle with no snapshot, an
/// image of another length. None forgets the staged export or asks a card.
///
/// **Mutation.** Move the fence before the layout, drop the scope check, or forget the staged
/// export before the length check: a row fails.
#[test]
fn the_exports_refusals_come_in_order_and_move_nothing() {
    let refused = |model: &mut Model, transfer: PrefixTransferRepr, bytes: u64| {
        let answer = enqueue_export_prefix(model, &transfer, &segments(bytes), 7).unwrap_err();
        assert!(
            !model
                .words
                .asked
                .iter()
                .any(|asked| asked == "forget" || asked.starts_with("export")),
            "{answer}: {:?}",
            model.words.asked
        );
        assert!(model.book.moves.is_empty());
        answer
    };
    let invalid = |why: &str| format!("Invalid({why:?})");
    let mut m = model();
    assert_eq!(
        refused(&mut m, transfer(9, IMAGE, 0), IMAGE + 1),
        invalid("an export window off the alignment or past its image")
    );
    let mut m = model();
    m.book.hold(&[1]);
    assert_eq!(
        refused(&mut m, transfer(9, IMAGE, 0), IMAGE),
        "Busy(\"region 1 is held after a transfer queue was lost\")"
    );
    m.fenced = Some("lost".to_owned());
    assert_eq!(
        refused(&mut m, transfer(9, IMAGE, 0), IMAGE),
        "fenced: lost"
    );
    let mut m = model();
    assert_eq!(
        refused(&mut m, transfer(8, IMAGE, 0), IMAGE),
        invalid("an export of a handle this model does not hold")
    );
    let mut m = model();
    let mut other = transfer(9, IMAGE, 0);
    other.share.owner_tenant = 12;
    assert_eq!(
        refused(&mut m, other, IMAGE),
        invalid("an export the handle's scope or positions do not admit")
    );
    let mut other = transfer(9, IMAGE, 0);
    other.share.positions = 48;
    assert_eq!(
        refused(&mut m, other, IMAGE),
        invalid("an export the handle's scope or positions do not admit")
    );
    let mut m = model();
    m.words.layout = None;
    m.fenced = Some("lost".to_owned());
    assert_eq!(
        refused(&mut m, transfer(9, IMAGE, 0), IMAGE),
        invalid("an export of a model that moves no image"),
        "the layout before the fence"
    );
    let mut m = model();
    m.fenced = Some("lost".to_owned());
    assert_eq!(
        refused(&mut m, transfer(9, IMAGE, 0), IMAGE),
        "fenced: lost"
    );
    let mut m = model();
    m.words.sharing = None;
    assert_eq!(
        refused(&mut m, transfer(9, IMAGE, 0), IMAGE),
        invalid("an export of a model that moves no image")
    );
    let mut m = model();
    m.words.prefixes.insert(9, held(false));
    assert_eq!(
        refused(&mut m, transfer(9, IMAGE, 0), IMAGE),
        invalid("an export of a model that moves no image"),
        "a snapshot model's handle with no snapshot"
    );
    let mut m = model();
    assert_eq!(
        refused(&mut m, transfer(9, IMAGE + 4096, 0), IMAGE + 4096),
        invalid("an export of another image length")
    );
    let mut m = model();
    m.book.moves.push(crate::transfer::book::Move::new(
        7,
        MoveKind::ExportPrefix { handle: 1 },
        (1, 0, 1),
        (0, 0),
        Vec::new(),
        0,
    ));
    assert_eq!(
        enqueue_export_prefix(&mut m, &transfer(9, IMAGE, 0), &segments(IMAGE), 7).unwrap_err(),
        invalid("a transfer ticket already in flight on this model")
    );
}

/// **A card's refusal gives up the jobs the cards before it began and answers the refusal**: no
/// header written, no move recorded.
#[test]
fn a_cards_refusal_gives_the_jobs_up_and_records_nothing() {
    let mut model = model();
    model.words.fails_at = Some(1);
    let answer =
        enqueue_export_prefix(&mut model, &transfer(9, IMAGE, 0), &segments(IMAGE), 7).unwrap_err();
    assert_eq!(answer, "card 1 refused");
    assert_eq!(model.cards[0].abandoned, vec![7]);
    assert!(
        model.cards[1].abandoned.is_empty(),
        "only the cards that began"
    );
    assert!(model.words.headers.is_empty() && model.book.moves.is_empty());
}

/// **A snapshot export's header carries each card's drafter positions** (the ring word, the
/// image's own): the header written is the layout's with every card's ring.
#[test]
fn a_snapshot_exports_header_carries_each_cards_ring() {
    let mut model = model();
    model.words.rings = Some(vec![2_048, 1_024]);
    enqueue_export_prefix(&mut model, &transfer(9, IMAGE, 0), &segments(IMAGE), 7).unwrap();
    let mut expected = layout(2);
    expected.cards[0].ring = 2_048;
    expected.cards[1].ring = 1_024;
    assert_eq!(model.words.headers[0].1, expected.header());
    // a model whose seats rewind keeps its rings as the layout states them
    let mut dense = super::progress_tests::Model::new();
    dense.book.add_region(0x7000_0000, 1 << 20);
    dense.words.prefixes.insert(9, held(false));
    dense.words.layout = Some(layout(2));
    dense.words.sharing = Some(Sharing::Blocks);
    enqueue_export_prefix(&mut dense, &transfer(9, IMAGE, 0), &segments(IMAGE), 7).unwrap();
    assert_eq!(dense.words.headers[0].1, layout(2).header());
}

/// **A dense export's header carries each card's drafter part** (ADR-0054 amendment of 2026-12-11): the model's layout
/// names no state part, a card whose drafter holds the handle's context names its part's bytes and positions, the image
/// is longer by it and each card's range follows, and the length of the image without it is refused before anything
/// moves.
///
/// **Mutation caught:** the drafter parts left out of a dense export's layout (the longer image is refused and the
/// shorter one exported with a header that names no part).
#[test]
fn a_dense_exports_header_carries_each_cards_drafter_part() {
    let dense_layout = || {
        let mut layout = layout(2);
        layout.engine = super::image::ENGINE_DENSE;
        for card in &mut layout.cards {
            card.state_bytes = 0;
        }
        layout
    };
    let mut dense = super::progress_tests::Model::new();
    dense.book.add_region(0x7000_0000, 1 << 20);
    dense.words.prefixes.insert(9, held(false));
    dense.words.layout = Some(dense_layout());
    dense.words.sharing = Some(Sharing::Blocks);
    dense.words.drafter = Some(vec![(4096, 64), (0, 0)]);
    let image = 96 + 8192 + 4096 + 8192;
    assert!(
        enqueue_export_prefix(
            &mut dense,
            &transfer(9, image - 4096, 0),
            &segments(image),
            7
        )
        .is_err()
    );
    assert!(dense.book.moves.is_empty());
    enqueue_export_prefix(&mut dense, &transfer(9, image, 0), &segments(image), 7).unwrap();
    let mut expected = dense_layout();
    expected.cards[0].state_bytes = 4096;
    expected.cards[0].ring = 64;
    assert_eq!(dense.words.headers[0].1, expected.header());
    assert!(
        dense
            .words
            .asked
            .iter()
            .any(|asked| asked.contains("ranges=[(96, 12384), (12384, 20576)]"))
    );
}

/// **A snapshot export's header carries a shared drafter's part past each page** (ADR-0054 amendment of 2026-12-11,
/// Qwen4's drafter on the mixed engine): a card whose drafter holds the handle's context is longer by its part, its
/// drafter positions the handle's, and the next card's range follows; a card that carries none keeps its page and the
/// ring its snapshot names, and the image's length without the part is refused before anything moves.
///
/// **Mutation caught:** the drafter parts read on the dense road alone (a snapshot export of the page alone, its drafter
/// context lost), a part that replaces the page instead of following it, or a card of no part whose ring is cleared.
#[test]
fn a_snapshot_exports_header_carries_a_drafter_part_past_each_page() {
    let mut model = model();
    model.words.rings = Some(vec![0, 12]);
    model.words.drafter = Some(vec![(2048, 64), (0, 0)]);
    let image = IMAGE + 2048;
    assert!(
        enqueue_export_prefix(&mut model, &transfer(9, IMAGE, 0), &segments(image), 7).is_err()
    );
    assert!(model.book.moves.is_empty());
    enqueue_export_prefix(&mut model, &transfer(9, image, 0), &segments(image), 7).unwrap();
    let mut expected = layout(2);
    expected.cards[0].state_bytes = 4096 + 2048;
    expected.cards[0].ring = 64;
    expected.cards[1].ring = 12;
    assert_eq!(model.words.headers[0].1, expected.header());
    assert!(
        model
            .words
            .asked
            .iter()
            .any(|asked| asked.contains("ranges=[(96, 14432), (14432, 26720)]"))
    );
}

/// **A header write that fails after the cards' jobs began gives every begun job up and records no
/// move** (the review of 3a-4: the old body refused without giving them up, so they ran against a
/// move never recorded).
///
/// **Mutation.** Answer the header's refusal with `?`: this fails.
#[test]
fn a_header_refused_after_the_jobs_gives_them_up_and_records_nothing() {
    let mut model = model();
    model.words.header_refused = true;
    let answer =
        enqueue_export_prefix(&mut model, &transfer(9, IMAGE, 0), &segments(IMAGE), 7).unwrap_err();
    assert_eq!(answer, "busy: the region's slice");
    assert_eq!(model.cards[0].abandoned, vec![7]);
    assert_eq!(model.cards[1].abandoned, vec![7]);
    assert!(model.book.moves.is_empty());
}
