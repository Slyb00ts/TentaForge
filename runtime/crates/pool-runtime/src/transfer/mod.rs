// =============================================================================
// File: mod.rs
// Description: The shared transfer engine's codec (ADR-0069 step 3, slice 3a-1): the pieces of an image's key/value part over a device's Resolve, their clip to a window, the span cut into copies, a card's part of the host's spans, and the two image headers (TFPXFER1 for a prefix, TFSIAM01 for a seat).
// Example: let (pieces, kv) = image_pieces(&resolve, &arenas, &block_runs(&blocks), (key, value))?;
// =============================================================================

//! **What moved here, byte for byte** (`evidence/TF-P02-104/adr0069-step3-transfer-engine-20261120.md` §5, row
//! 3a-1): AMD's image codec. A device states where its blocks lie ([`crate::Resolve::pieces`]); the codec lays them
//! out in an image and cuts the copies between them and the host's spans. Nothing here holds a move: the book of
//! moves, tickets, windows and holds stays AMD's until slice 3a-2.
//!
//! - [`codec`]: [`image_pieces`] (every attention layer's keys of every run, then its values), [`clip_pieces`] (a
//!   window of a part), [`span_copies`] (the copies, cut at the spans' edges and at [`copy_cut`]), [`part_spans`],
//!   [`card_ranges`], [`window_cut`] and [`device_window_part`] (a card's window of the image's spans).
//! - [`image`]: the prefix image's header, [`ImageLayout`] (`TFPXFER1`).
//! - [`seat`]: the seat image's header (`TFSIAM01`).
//! - [`ranks`]: the image of a prefix one engine keeps over N cards.
//!
//! **A copy names places, never addresses**: its host side a region ([`crate::Loc::Region`]: the book's region id and
//! the byte's offset in it, which each card's queue resolves at its own registration of the region), its card side the
//! piece's block or record ([`crate::Loc::Block`], [`crate::Loc::Record`]), which the card's queue resolves through the
//! engine's resolve when the copy is submitted.

pub mod bank_stream;
pub mod book;
pub mod codec;
pub mod cursor;
pub mod image;
pub mod import;
pub mod progress;
pub mod ranks;
pub mod regions;
pub mod seat;
pub mod seat_words;
pub mod words;

pub use bank_stream::{
    BankStream, LANDING_STREAM, STREAM_BANK_BYTES, STREAM_BANKS, StreamBanks, StreamOf,
    land_export, land_import,
};
pub use book::{
    Book, BookLimits, BookRefusal, BookRegion, ExportChainStep, HeaderIo, ImportChain,
    ImportChainStep, Move, MoveKind, SeatChain, chain_step, fold_state, import_step, move_record,
    read_regions, registered_bytes_most, write_header_window, write_regions,
};
pub use codec::{
    CodecError, CopyDirection, HostSpan, ImagePiece, arena_pieces, block_runs, card_ranges,
    clip_pieces, copy_cut, device_window_part, image_pieces, kv_image_bytes, part_spans,
    piece_ranges, pieces_cover, pieces_ordered, span_copies, window_cut,
};
pub use cursor::{ImportWindows, copy_window, write_window};
pub use image::{
    CardLayout, ENGINE_DENSE, ENGINE_GDP, ENGINE_MIXED, IMAGE_VERSION, ImageLayout, LaneLayout,
    MAGIC, superseded_header,
};
pub use import::{
    Began, ImportCards, ImportRoad, ImportStage, PrefixImport, RanksMapped, begin_async_import,
    continue_import_chain, enqueue_chain_window, enqueue_import_prefix, import_across,
    map_on_every_rank, open_import_chain,
};
pub use progress::{
    TransferCards, TransferModel, abandon_and_hold, abandon_import_chain, advance, cancel,
    card_progress, collect, end_export_chain, move_state, poll, uncertain,
};
pub use ranks::{RankPlaces, RankShape, begin_on_ranks, rank_pieces, ranks_layout};
pub use regions::{RegionWords, register_region, transfer_async_limits, unregister_region};
pub use seat::{
    SEAT_IMAGE_BLOCK_POSITIONS, SEAT_IMAGE_HEADER_BYTES, SEAT_IMAGE_MAGIC, SEAT_IMAGE_MOST_CARDS,
    SeatImageRange, admit_seat_image_range, seat_image_bytes, seat_image_end, seat_image_header,
    seat_image_parts,
};
pub use seat_words::{
    SeatTaken, SeatWords, ending_export_chain, enqueue_export_seat, enqueue_import_seat,
    enqueue_seat_parts,
};
pub use words::{
    CardPart, PrefixHeld, Sharing, TransferWords, admit_unheld, enqueue_export_prefix,
};

#[cfg(test)]
mod bank_stream_tests;
#[cfg(test)]
mod book_tests;
#[cfg(test)]
mod codec_tests;
#[cfg(test)]
mod cursor_tests;
#[cfg(test)]
mod digest_tests;
#[cfg(test)]
mod import_tests;
#[cfg(test)]
mod progress_tests;
#[cfg(test)]
mod ranks_tests;
#[cfg(test)]
mod regions_tests;
#[cfg(test)]
mod seat_words_tests;
#[cfg(test)]
mod words_tests;
