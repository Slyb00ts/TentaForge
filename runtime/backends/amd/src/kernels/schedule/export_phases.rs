// =============================================================================
// File: export_phases.rs
// Description: The phase line of every asynchronous export a card copies (ABI 54 group 44, and each window of an ABI 55 chain): its enqueue word, the bytes it reads from the card's blocks, from the host store's blocks and from elsewhere (the snapshot page, a seat's state), when its copies were seen done and when it was collected.
// Example: tenta-backend-amd export_phases ticket=7 kind=prefix enqueue_ms=0.4 card_pieces=12 card_bytes=.. store_pieces=3 store_bytes=.. other_bytes=.. copies_done_ms=210.2 landed_ms=214.9 copies_gbs=24.1
// =============================================================================

//! **Why.** A served RAM cell's demote of an idle 155,648-position prefix took 108 s from its enqueue
//! to its landing (`tier_move kind=demote ... wall_ms=108135.9`), when every other export of that size
//! took about 0.6 s. Its blocks were mostly in the host store, so the line splits what an export reads
//! by where it lies: a piece over the card's blocks, a piece over the host store's (registered user
//! pages, copied store page -> region by the same SDMA queue), and the rest. It also splits the time
//! between the copies (`copies_done_ms`, seen at the first word or poll after they completed) and the
//! host's collect (`landed_ms`), so a slow road is named: the copy engine, or the word that collects.

use super::ScheduleEngine;
use crate::kernels::transfer::{ImagePiece, JobState};
use std::time::Instant;
use tenta_pool_runtime::Resolve;

/// **One export in flight on this card**, from its enqueue to its collect.
#[derive(Debug)]
pub(crate) struct ExportPhase {
    ticket: u64,
    kind: &'static str,
    enqueued: Instant,
    enqueue_ms: f64,
    split: ExportSplit,
    copies_done: Option<Instant>,
}

/// **What an export reads, by where it lies**: pieces and bytes over the card's blocks, over the
/// host store's blocks, and over anything else (a snapshot page, a seat's state record).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExportSplit {
    pub(crate) card_pieces: usize,
    pub(crate) card_bytes: u64,
    pub(crate) store_pieces: usize,
    pub(crate) store_bytes: u64,
    pub(crate) other_bytes: u64,
}

/// **Splits `pieces` by where each starts**, each place resolved through `resolve`, over the arenas
/// `(va, block_bytes)` of `arenas`: in an arena's `blocks` card blocks (`[va, va + blocks * bytes)`),
/// in its host store's `slots` past them (`[va + blocks * bytes, va + (blocks + slots) * bytes)`;
/// none without a store), or elsewhere (a piece the resolve does not place too). Every bound is
/// computed checked: an arena whose bounds pass the address space classifies nothing.
pub(crate) fn split_pieces(
    pieces: &[ImagePiece],
    resolve: &dyn Resolve,
    arenas: &[(u64, u64)],
    blocks: u64,
    store_slots: Option<u64>,
) -> ExportSplit {
    let mut split = ExportSplit::default();
    for piece in pieces {
        let bytes = piece.bytes as u64;
        let at = resolve.resolve(piece.place).map(|at| at.0);
        let home = at.and_then(|at| {
            arenas.iter().find_map(|&(va, block)| {
                let card_end = blocks
                    .checked_mul(block)
                    .and_then(|card| va.checked_add(card))?;
                if (va..card_end).contains(&at) {
                    return Some(false);
                }
                let store_end = store_slots
                    .and_then(|slots| slots.checked_mul(block))
                    .and_then(|store| card_end.checked_add(store))?;
                (card_end..store_end).contains(&at).then_some(true)
            })
        });
        match home {
            Some(false) => {
                split.card_pieces += 1;
                split.card_bytes += bytes;
            }
            Some(true) => {
                split.store_pieces += 1;
                split.store_bytes += bytes;
            }
            None => split.other_bytes += bytes,
        }
    }
    split
}

impl ScheduleEngine {
    /// **Notes an export of `pieces` this card just enqueued under `ticket`** (`kind` `prefix` or
    /// `seat`), its places where `resolve` put them at the enqueue, its enqueue word having taken
    /// from `started`.
    pub(crate) fn note_export(
        &mut self,
        ticket: u64,
        kind: &'static str,
        pieces: &[ImagePiece],
        resolve: &dyn Resolve,
        started: Instant,
    ) {
        // every arena's block size from the geometry (a pool cut at its size has no extents to read
        // it from), keys then values of each attention layer
        let (key, value) = self
            .transfer_shape()
            .map_or((0, 0), |(key, value, _, _)| (key as u64, value as u64));
        let arenas: Vec<(u64, u64)> = self
            .attention_cache_vas()
            .into_iter()
            .flat_map(|(keys, values)| [(keys, key), (values, value)])
            .collect();
        let store = self
            .pool
            .table
            .has_store()
            .then(|| self.pool.table.store_slots() as u64);
        let split = split_pieces(
            pieces,
            resolve,
            &arenas,
            self.pool.table.pool_blocks() as u64,
            store,
        );
        self.export_phases.retain(|phase| phase.ticket != ticket);
        self.export_phases.push(ExportPhase {
            ticket,
            kind,
            enqueued: started,
            enqueue_ms: started.elapsed().as_secs_f64() * 1e3,
            split,
            copies_done: None,
        });
    }

    /// **Moves this card's transfers on without waiting** ([`Self::advance_card_jobs`]) and notes
    /// when each export's copies are first seen done.
    pub(crate) fn advance_transfer(&mut self) {
        self.advance_card_jobs();
        self.note_exports_done();
    }

    /// Each export whose copies completed since the last look: its done time noted.
    pub(super) fn note_exports_done(&mut self) {
        for phase in &mut self.export_phases {
            if phase.copies_done.is_none()
                && self
                    .transfer
                    .job(phase.ticket)
                    .is_some_and(|progress| progress.state != JobState::Pending)
            {
                phase.copies_done = Some(Instant::now());
            }
        }
    }

    /// **Names export `ticket`'s phases as it is collected** (its job retired), one line a card.
    pub(crate) fn export_collected(&mut self, ticket: u64, state: JobState) {
        let Some(at) = self
            .export_phases
            .iter()
            .position(|phase| phase.ticket == ticket)
        else {
            return;
        };
        let phase = self.export_phases.remove(at);
        let ms = |at: Instant| at.duration_since(phase.enqueued).as_secs_f64() * 1e3;
        let landed = Instant::now();
        let copies = phase.copies_done.unwrap_or(landed);
        let moved = phase.split.card_bytes + phase.split.store_bytes + phase.split.other_bytes;
        let seconds = copies
            .duration_since(phase.enqueued)
            .as_secs_f64()
            .max(1e-9);
        eprintln!(
            "tenta-backend-amd export_phases ticket={ticket} kind={} state={state:?} enqueue_ms={:.1} \
             card_pieces={} card_bytes={} store_pieces={} store_bytes={} other_bytes={} \
             copies_done_ms={:.1} landed_ms={:.1} copies_gbs={:.2}",
            phase.kind,
            phase.enqueue_ms,
            phase.split.card_pieces,
            phase.split.card_bytes,
            phase.split.store_pieces,
            phase.split.store_bytes,
            phase.split.other_bytes,
            ms(copies),
            ms(landed),
            moved as f64 / seconds / 1e9,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{ExportSplit, split_pieces};
    use crate::kernels::schedule::{AmdResolve, RecordArena};
    use crate::kernels::transfer::ImagePiece;
    use tenta_pool_runtime::{ArenaId, Loc};

    /// A resolve of one flat records arena: a record at offset `device` lies at `device`.
    fn flat() -> AmdResolve {
        AmdResolve::default().with_records(
            ArenaId(0),
            RecordArena::Strided {
                base: 0,
                stride: 1,
                slots: 1,
            },
        )
    }

    fn piece(device: u64, bytes: usize) -> ImagePiece {
        ImagePiece {
            image: 0,
            place: Loc::Record {
                arena: ArenaId(0),
                slot: 0,
                offset: device,
            },
            bytes,
        }
    }

    /// **An export's pieces split by where each starts**: card blocks below the store's first id, the
    /// store's slots past it, anything else apart.
    #[test]
    fn an_exports_pieces_split_by_where_they_lie() {
        // two arenas of 100 blocks of 16 B on the card and 50 store slots each
        let arenas = [(0x1_0000, 16), (0x10_0000, 16)];
        let split = split_pieces(
            &[
                piece(0x1_0000, 32),
                piece(0x1_0000 + 100 * 16, 48),
                piece(0x10_0000 + 99 * 16, 16),
                piece(0x10_0000 + 149 * 16, 16),
                piece(0x9000_0000, 4096),
            ],
            &flat(),
            &arenas,
            100,
            Some(50),
        );
        assert_eq!(
            split,
            ExportSplit {
                card_pieces: 2,
                card_bytes: 48,
                store_pieces: 2,
                store_bytes: 64,
                other_bytes: 4096,
            }
        );
    }

    /// **Without a host store every arena piece is the card's** (a dense model's one-budget card, or a
    /// pool cut at its size), and an arena whose bounds would pass the address space classifies
    /// nothing rather than wrap.
    ///
    /// **Mutation.** Compute the bounds unchecked with a store id as far as `u64::MAX / 4` (the road
    /// before): this panics in a debug build.
    #[test]
    fn without_a_store_every_arena_piece_is_the_cards() {
        let arenas = [(0x1_0000, 16), (0x10_0000, 16)];
        let split = split_pieces(
            &[
                piece(0x1_0000, 32),
                piece(0x10_0000 + 99 * 16, 16),
                piece(0x10_0000 + 100 * 16, 16),
            ],
            &flat(),
            &arenas,
            100,
            None,
        );
        assert_eq!(
            split,
            ExportSplit {
                card_pieces: 2,
                card_bytes: 48,
                store_pieces: 0,
                store_bytes: 0,
                other_bytes: 16,
            }
        );
        let far = split_pieces(
            &[piece(u64::MAX - 8, 8)],
            &flat(),
            &[(u64::MAX - 16, 1 << 20)],
            1 << 40,
            Some(1 << 40),
        );
        assert_eq!(far.other_bytes, 8);
    }
}
