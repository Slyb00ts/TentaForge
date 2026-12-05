// =============================================================================
// File: transfer_image.rs
// Description: The transfer image of a prefix handle (ABI 28 group 30, ADR-0054): a header naming
//              the engine, the positions and every card's layout, then each card's key/value bytes
//              and recurrent state; the windows a host reads it in; and the order an import runs in
//              across the cards of a model.
// Example: let layout = ImageLayout::parse(&image).filter(|parsed| *parsed == expected);
// =============================================================================

//! **What the header is for.** The host keeps images it cannot interpret, and an image of another
//! model, another cache encoding or another card count must never be written into a seat: the
//! import compares the whole header with the one this model would write for the same positions,
//! and anything else is a miss with nothing moved. The bytes after it are this backend's.
//!
//! **Layout and version** are the codec's (`tenta_pool_runtime::transfer::image`, `TFPXFER1`
//! version 2, moved byte for byte in slice 3a-1); what stays here is the window copy of group 30's
//! banks road and the order an import runs in across the cards.

use std::io;

use crate::kernels::chunk::Seat;
use crate::plugin::error::{AmdPluginRefusal, device_refusal};

/// **The image's header is `tenta-pool-runtime`'s codec** (ADR-0069 step 3, slice 3a-1): its names
/// keep their paths here.
pub(crate) use tenta_pool_runtime::transfer::{
    CardLayout, ENGINE_DENSE, ENGINE_MIXED, ImageLayout,
};

/// **The window copies of an image's parts are the shared cursor's** (ADR-0069 step 3, slice 3d's
/// crate half: `tenta_pool_runtime::transfer::{copy_window, write_window}`, moved byte for byte).
pub(crate) use tenta_pool_runtime::transfer::{copy_window, write_window};

/// **How a card's part of an import travels** (`tenta_pool_runtime::transfer::ImportRoad`): through
/// the card's banks, window by window (group 30), or as jobs of the card's copy queue straight from
/// the host spans that hold each window of the part (ABI 54 group 44, an import chain opened at the
/// map and fed window by window, ABI 60). A card's four import calls are the shared engine's
/// `ImportCards` (slice 3a-5; AMD's `TransferCard` is deleted).
pub(crate) use tenta_pool_runtime::transfer::{ImportCards, ImportRoad};

/// **What [`import_across`] did**: every card mapped the seat, nothing moved on any card for a
/// reason no room cures (the miss's group 39 record), nothing is held because the first card's room
/// could not place the image now (its room refusal, `bytes_short` named), or the cards no longer
/// hold one state.
#[derive(Debug)]
pub(crate) enum ImportAcross {
    Done,
    Missed(AmdPluginRefusal),
    RoomShort(AmdPluginRefusal),
    Fenced(String),
}

/// **Maps the empty `seat` for an image's parts on every card** and begins each card's import:
/// every card admits its part, then every card prepares its queue, banks and page, before any card
/// moves (a refusal or a failed preparation anywhere is a miss); then each card maps in turn. A
/// first card that fails gives its seat back and the import is a miss, or, where its room could not
/// place the image now, a room short that reaches the host as one (a first card that cannot give
/// the seat back fences the model); a later card that fails, or that mapped other blocks than the
/// first, fences the model.
pub(crate) fn import_across<C>(
    cards: &mut [&mut C],
    seat: Seat,
    positions: usize,
    layout: &ImageLayout,
    roads: &[ImportRoad],
) -> ImportAcross
where
    C: ImportCards<Seat = Seat, Error = io::Error> + ?Sized,
{
    use super::import_miss;
    use tenta_pool_runtime::transfer::ImportStage as Across;
    match tenta_pool_runtime::transfer::import_across(cards, seat, positions, layout, roads) {
        Across::Done => ImportAcross::Done,
        Across::Unmatched => ImportAcross::Missed(import_miss::header(positions as u64)),
        Across::AdmitRefused(index, error) => ImportAcross::Missed(import_miss::card_refused(
            &format!("its part of the image (card {index})"),
            &error,
        )),
        Across::PrepareRefused(index, error) => ImportAcross::Missed(import_miss::card_refused(
            &format!("the import's queue, banks or page (card {index})"),
            &error,
        )),
        Across::FirstMapRefused(error) => match device_refusal(&error) {
            room if import_miss::is_room(&room) => ImportAcross::RoomShort(room),
            _ => ImportAcross::Missed(import_miss::card_refused("the seat's map (card 0)", &error)),
        },
        Across::Fenced(cause) => ImportAcross::Fenced(cause),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    /// A pair's layout for the import's order (the header's own tests are the codec's).
    fn layout() -> ImageLayout {
        let card = |state_bytes, ring| CardLayout {
            kv_bytes: 64,
            state_bytes,
            key_block: 8,
            value_block: 8,
            layers: 2,
            ring,
        };
        ImageLayout {
            engine: ENGINE_MIXED,
            positions: 2048,
            lanes: Vec::new(),
            cards: vec![card(32, 0), card(16, 12)],
        }
    }

    #[derive(Default)]
    struct Scripted {
        refuse: bool,
        unprepared: bool,
        stuck: bool,
        fail: bool,
        room: bool,
        blocks: Vec<u32>,
        imported: usize,
        released: usize,
    }

    impl ImportCards for Scripted {
        type Seat = Seat;
        type Error = io::Error;

        fn admit_import(&self, _: Seat, _: usize, _: &CardLayout) -> io::Result<()> {
            if self.refuse {
                Err(io::Error::other("no"))
            } else {
                Ok(())
            }
        }
        fn prepare_import(&mut self, _: &CardLayout, _: ImportRoad) -> io::Result<()> {
            if self.unprepared {
                Err(io::Error::other("no queue"))
            } else {
                Ok(())
            }
        }
        fn map_import(
            &mut self,
            _: Seat,
            _: usize,
            _: &CardLayout,
            _: ImportRoad,
        ) -> io::Result<Vec<u32>> {
            if self.room {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    crate::kernels::schedule::ImportRoomShort {
                        detail: "the card cannot place an image of 128 blocks now beside its \
                                 other workspaces bytes_short=8192"
                            .to_owned(),
                    },
                ));
            }
            if self.fail {
                return Err(io::Error::other("copy failed"));
            }
            self.imported += 1;
            Ok(self.blocks.clone())
        }
        fn release_seat(&mut self, _: Seat, _: ImportRoad) -> io::Result<()> {
            self.released += 1;
            if self.stuck {
                Err(io::Error::other("stuck"))
            } else {
                Ok(())
            }
        }
    }

    /// **Every card admits and prepares before any card moves; a first card's failure is a miss
    /// that gives the seat back (fenced when it cannot); a later card's failure or other blocks
    /// fence.**
    ///
    /// **Mutation.** Admit or prepare inside the import loop, answer a first card's failure as
    /// `Fenced`, or ignore a refused give-back: a row moves.
    #[test]
    fn an_import_asks_every_card_before_any_moves() {
        let layout = layout();
        let seat = Seat::admitted(1);
        let run = |first: &mut Scripted, second: &mut Scripted| {
            let mut cards: Vec<&mut Scripted> = vec![first, second];
            import_across(
                &mut cards,
                seat,
                2048,
                &layout,
                &[ImportRoad::Banks, ImportRoad::Banks],
            )
        };
        let blocks = vec![4, 5, 6];
        let (mut a, mut b) = (
            Scripted {
                blocks: blocks.clone(),
                ..Scripted::default()
            },
            Scripted {
                blocks: blocks.clone(),
                refuse: true,
                ..Scripted::default()
            },
        );
        assert!(matches!(run(&mut a, &mut b), ImportAcross::Missed(_)));
        assert_eq!(a.imported, 0, "nothing moved on the first card");
        b.refuse = false;
        // a second card whose queue or page the system refuses: a miss, nothing mapped anywhere
        b.unprepared = true;
        assert!(matches!(run(&mut a, &mut b), ImportAcross::Missed(_)));
        assert_eq!(
            (a.imported, a.released),
            (0, 0),
            "nothing moved on the first card"
        );
        b.unprepared = false;
        a.fail = true;
        assert!(matches!(run(&mut a, &mut b), ImportAcross::Missed(_)));
        assert_eq!((a.released, b.imported), (1, 0));
        a.stuck = true;
        assert!(matches!(run(&mut a, &mut b), ImportAcross::Fenced(_)));
        a.stuck = false;
        a.fail = false;
        b.fail = true;
        assert!(matches!(run(&mut a, &mut b), ImportAcross::Fenced(_)));
        b.fail = false;
        b.blocks = vec![4, 5, 7];
        assert!(matches!(run(&mut a, &mut b), ImportAcross::Fenced(_)));
        b.blocks = blocks;
        assert!(matches!(run(&mut a, &mut b), ImportAcross::Done));
    }

    /// **A first card's room short reaches the host as a room miss, every other miss names its
    /// reason with no room**: card 0's `ImportRoomShort` at its map gives the seat back and answers
    /// [`ImportAcross::RoomShort`] with its own sentence (group 39 `memory`, `bytes_short=`), where it
    /// was a bare miss; a card that refuses its part, one whose queue is refused, and a first card's
    /// failed map are misses whose record is `other`.
    ///
    /// **Mutation.** Answer card 0's room as `Missed` (the road before): the first assertion fails;
    /// read a non-room map failure as room: the last one fails.
    #[test]
    fn a_first_cards_room_short_is_a_room_miss_and_every_other_miss_names_no_room() {
        use crate::plugin::reason::record_of;
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        let layout = layout();
        let seat = Seat::admitted(1);
        let run = |first: &mut Scripted, second: &mut Scripted| {
            let mut cards: Vec<&mut Scripted> = vec![first, second];
            import_across(
                &mut cards,
                seat,
                2048,
                &layout,
                &[ImportRoad::Chain, ImportRoad::Chain],
            )
        };
        let code = |refusal: &AmdPluginRefusal| record_of(refusal).map(|record| record.code);
        let (mut a, mut b) = (
            Scripted {
                room: true,
                ..Scripted::default()
            },
            Scripted::default(),
        );
        match run(&mut a, &mut b) {
            ImportAcross::RoomShort(room) => {
                assert_eq!(
                    room,
                    AmdPluginRefusal::ImportRoomShort(
                        "the card cannot place an image of 128 blocks now beside its other \
                         workspaces bytes_short=8192"
                            .to_owned()
                    )
                );
                assert_eq!(code(&room), Some(Reason::MEMORY));
            }
            other => panic!("card 0's room is a room short: {other:?}"),
        }
        assert_eq!((a.released, b.imported), (1, 0), "the seat given back");
        a.room = false;
        for (first, second) in [
            (
                Scripted::default(),
                Scripted {
                    refuse: true,
                    ..Scripted::default()
                },
            ),
            (
                Scripted::default(),
                Scripted {
                    unprepared: true,
                    ..Scripted::default()
                },
            ),
            (
                Scripted {
                    fail: true,
                    ..Scripted::default()
                },
                Scripted::default(),
            ),
        ] {
            let (mut first, mut second) = (first, second);
            match run(&mut first, &mut second) {
                ImportAcross::Missed(miss) => {
                    assert!(
                        matches!(miss, AmdPluginRefusal::ImportMissed(_)),
                        "{miss:?}"
                    );
                    assert_eq!(code(&miss), Some(Reason::OTHER));
                }
                other => panic!("a miss: {other:?}"),
            }
        }
    }
}
