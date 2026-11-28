// =============================================================================
// File: expand.rs
// Description: The one expansion of block moves into copies (ADR-0069 step 2b-1, the shape §3.3): consecutive moves coalesced into runs, every arena in its declaration order, each run cut where either side's device pieces end and then at a copy's most bytes, with the device ranges the copies read and write.
// Example: let MoveExpansion { copies, touches } = expand_moves(&[(4, 100), (5, 101)], &arenas, &device, u64::MAX)?;
// =============================================================================

//! **A device never sees blocks.** The manager describes every move as block moves `(from, to)`
//! within one pool (`BlockTable::plan_spill`, `spill_in_order`, `relocate`), and this is where they
//! become ordered copy lists a device resolves: [`crate::CopyQueue::try_submit`] for jobs,
//! [`crate::ComputeOrder::copy_now`] for the synchronous road (the cut, one pass of
//! [`expand_each_move`]: move by move, never coalesced).
//!
//! On AMD a run is one piece on either side (card and store ids share an arena's addresses), so the
//! copies are exactly those of AMD's `spill_copies` (cut at the SDMA packet's most bytes; deleted in
//! slice 2b-3b's 3b-1, a spill job's copies being this expansion since, its packets frozen in AMD's
//! tests) and `block_move_copies` (uncut), in the same order: every key arena, then every value
//! arena, each run of each arena in move order. `backends/amd/src/kernels/schedule/pool_device.rs`
//! holds both to this expansion packet for packet.

use crate::device::Resolve;
use crate::place::{ArenaId, CopyOp, DeviceAddr, Loc};

/// **What a list of block moves becomes**: the copies in order, and the device ranges
/// `(start, end)` they read or write (every source piece of a run, then every destination piece),
/// which a block move is ordered behind ([`crate::Jobs::order_before`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MoveExpansion {
    pub copies: Vec<CopyOp>,
    pub touches: Vec<(DeviceAddr, DeviceAddr)>,
}

/// **Consecutive moves as runs** `(from, to, count)`: a move extends the run before it when both
/// its source and its target follow the run's.
#[must_use]
pub fn move_runs(moves: &[(u32, u32)]) -> Vec<(u32, u32, u32)> {
    let mut runs: Vec<(u32, u32, u32)> = Vec::new();
    for &(from, to) in moves {
        match runs.last_mut() {
            Some((first, target, count))
                if first.checked_add(*count) == Some(from)
                    && target.checked_add(*count) == Some(to) =>
            {
                *count += 1;
            }
            _ => runs.push((from, to, 1)),
        }
    }
    runs
}

/// **A run the device could not resolve on one side** (the 3090's ask, the trait shape §6.3): one
/// side's pieces empty while the other's hold bytes (NVIDIA: a store slot in a chunk not registered
/// yet), or the two sides holding different bytes. A move over it would free a block whose bytes
/// were never copied, so the expansion refuses it whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnresolvedRun {
    pub arena: ArenaId,
    pub from: u32,
    pub to: u32,
    pub count: u32,
}

impl std::fmt::Display for UnresolvedRun {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "a move of {} blocks of arena {} from block {} to block {} names a place the device \
             does not resolve",
            self.count, self.arena.0, self.from, self.to
        )
    }
}

impl std::error::Error for UnresolvedRun {}

/// **The copies of `moves` in every arena of `arenas`**, each run cut where either side's pieces
/// end ([`Resolve::pieces`]) and then at `most` bytes; an arena whose blocks hold no bytes (both
/// sides empty) contributes nothing. A copy names its places from the first block of its run,
/// `offset` bytes in.
///
/// # Errors
/// The first run one side of which the device does not resolve ([`UnresolvedRun`]): nothing is
/// expanded.
pub fn expand_moves<R: Resolve + ?Sized>(
    moves: &[(u32, u32)],
    arenas: &[ArenaId],
    resolve: &R,
    most: u64,
) -> Result<MoveExpansion, UnresolvedRun> {
    let runs = move_runs(moves);
    let mut expansion = MoveExpansion::default();
    for &arena in arenas {
        for &run in &runs {
            expand_run(&mut expansion, resolve, arena, run, most)?;
        }
    }
    Ok(expansion)
}

/// **The copies of `moves` one move after another** (the cut's synchronous road,
/// [`crate::cut_in_place`]): each move's copies in every arena of `arenas` in declaration order,
/// then the next move's, a move never coalesced with the next, each cut where either side's pieces
/// end and then at `most` bytes. **The copies are exactly those of [`expand_moves`] over each move
/// alone, concatenated in move order**, in one pass over the list: what AMD's relocation submitted a
/// block at a time (`copy_exact` in every arena, keys before values), packet for packet.
///
/// # Errors
/// The first move one side of which the device does not resolve ([`UnresolvedRun`]): nothing is
/// expanded.
pub fn expand_each_move<R: Resolve + ?Sized>(
    moves: &[(u32, u32)],
    arenas: &[ArenaId],
    resolve: &R,
    most: u64,
) -> Result<MoveExpansion, UnresolvedRun> {
    let mut expansion = MoveExpansion::default();
    for &(from, to) in moves {
        for &arena in arenas {
            expand_run(&mut expansion, resolve, arena, (from, to, 1), most)?;
        }
    }
    Ok(expansion)
}

/// **One run `(from, to, count)` of one arena appended to `expansion`**: its touches (every source
/// piece, then every destination piece) and its copies, cut where either side's pieces end and then
/// at `most` bytes; nothing for an arena whose blocks hold no bytes (both sides empty).
fn expand_run<R: Resolve + ?Sized>(
    expansion: &mut MoveExpansion,
    resolve: &R,
    arena: ArenaId,
    (from, to, count): (u32, u32, u32),
    most: u64,
) -> Result<(), UnresolvedRun> {
    let most = most.max(1);
    let source = resolve.pieces(arena, from, count);
    let target = resolve.pieces(arena, to, count);
    if source.is_empty() && target.is_empty() {
        // an arena whose blocks hold no bytes
        return Ok(());
    }
    let held = |pieces: &[(DeviceAddr, u64)]| {
        pieces
            .iter()
            .fold(0_u64, |sum, (_, bytes)| sum.saturating_add(*bytes))
    };
    if source.is_empty() || target.is_empty() || held(&source) != held(&target) {
        return Err(UnresolvedRun {
            arena,
            from,
            to,
            count,
        });
    }
    // a piece past the address space is no place: it was resolved by no device
    let range = |&(at, bytes): &(DeviceAddr, u64)| (at, DeviceAddr(at.0.saturating_add(bytes)));
    expansion.touches.extend(source.iter().map(range));
    expansion.touches.extend(target.iter().map(range));
    let mut source = source.into_iter().filter(|(_, bytes)| *bytes > 0);
    let mut target = target.into_iter().filter(|(_, bytes)| *bytes > 0);
    let (mut source_left, mut target_left) = (0_u64, 0_u64);
    let mut done = 0_u64;
    loop {
        if source_left == 0 {
            match source.next() {
                Some((_, bytes)) => source_left = bytes,
                None => break,
            }
        }
        if target_left == 0 {
            match target.next() {
                Some((_, bytes)) => target_left = bytes,
                None => break,
            }
        }
        let bytes = source_left.min(target_left).min(most);
        expansion.copies.push(CopyOp {
            dst: Loc::Block {
                arena,
                block: to,
                offset: done,
            },
            src: Loc::Block {
                arena,
                block: from,
                offset: done,
            },
            bytes,
        });
        done += bytes;
        source_left -= bytes;
        target_left -= bytes;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device of arenas at `bases` with blocks of `bytes`, every run one piece, and (where
    /// `chunk` is set) store blocks from `store` on cut into chunks of `chunk` blocks, as NVIDIA's
    /// store is.
    struct Pieces {
        bases: Vec<u64>,
        bytes: Vec<u64>,
        store: u32,
        chunk: Option<u32>,
    }

    impl Resolve for Pieces {
        fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
            let index = arena.0 as usize;
            let (base, bytes) = (self.bases[index], self.bytes[index]);
            if bytes == 0 {
                return Vec::new();
            }
            let at = |block: u32| DeviceAddr(base + u64::from(block) * bytes);
            match self.chunk {
                Some(chunk) if first >= self.store => {
                    let mut pieces = Vec::new();
                    let mut block = first;
                    while block < first + count {
                        let edge = (self.store + ((block - self.store) / chunk + 1) * chunk)
                            .min(first + count);
                        // a chunk lies apart from the next: a gap of one block between them
                        let gap = u64::from((block - self.store) / chunk) * bytes;
                        pieces.push((
                            DeviceAddr(at(block).0 + gap),
                            u64::from(edge - block) * bytes,
                        ));
                        block = edge;
                    }
                    pieces
                }
                _ => vec![(at(first), u64::from(count) * bytes)],
            }
        }

        fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
            None
        }
    }

    /// **Consecutive moves are one run, a break in either side starts another.**
    #[test]
    fn consecutive_moves_are_one_run() {
        assert_eq!(
            move_runs(&[(4, 100), (5, 101), (6, 102), (9, 103), (10, 105), (11, 106)]),
            vec![(4, 100, 3), (9, 103, 1), (10, 105, 2)]
        );
        assert!(move_runs(&[]).is_empty());
        assert_eq!(
            move_runs(&[(u32::MAX, 0), (0, 1)]),
            vec![(u32::MAX, 0, 1), (0, 1, 1)]
        );
    }

    /// **A run is one copy an arena, keys before values, cut at the most bytes**: the order AMD's
    /// spill copies have; an arena of no bytes adds nothing.
    ///
    /// **Mutation caught:** runs expanded run-major instead of arena-major, a cut that loses the
    /// tail, a touch missing its destination, or a zero arena expanded.
    #[test]
    fn a_run_is_one_copy_an_arena_cut_at_the_most_bytes() {
        let device = Pieces {
            bases: vec![0x1000_0000, 0x8000_0000, 0x9000_0000],
            bytes: vec![256, 512, 0],
            store: 0,
            chunk: None,
        };
        let arenas = [ArenaId(0), ArenaId(1), ArenaId(2)];
        let moves = [(4, 100), (5, 101), (6, 102), (9, 103)];
        let expansion = expand_moves(&moves, &arenas, &device, 512).expect("resolved");
        let summary: Vec<(u32, u32, u32, u64, u64)> = expansion
            .copies
            .iter()
            .map(|copy| match (copy.src, copy.dst) {
                (
                    Loc::Block {
                        arena,
                        block: from,
                        offset,
                    },
                    Loc::Block { block: to, .. },
                ) => (arena.0, from, to, offset, copy.bytes),
                _ => unreachable!("a block move names blocks"),
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                (0, 4, 100, 0, 512),
                (0, 4, 100, 512, 256),
                (0, 9, 103, 0, 256),
                (1, 4, 100, 0, 512),
                (1, 4, 100, 512, 512),
                (1, 4, 100, 1024, 512),
                (1, 9, 103, 0, 512),
            ]
        );
        assert_eq!(expansion.touches.len(), 2 * 2 * 2);
        assert_eq!(
            expansion.touches[..2],
            [
                (
                    DeviceAddr(0x1000_0000 + 4 * 256),
                    DeviceAddr(0x1000_0000 + 7 * 256)
                ),
                (
                    DeviceAddr(0x1000_0000 + 100 * 256),
                    DeviceAddr(0x1000_0000 + 103 * 256)
                ),
            ]
        );
        assert!(
            expand_moves(&[], &arenas, &device, 512)
                .expect("nothing to resolve")
                .copies
                .is_empty()
        );
    }

    /// **A run is cut where either side's pieces end**: a card run moving into a store whose chunks
    /// lie apart is one copy a chunk, every byte of the run once.
    ///
    /// **Mutation caught:** a run cut only at its source's pieces, or bytes counted twice across a
    /// cut.
    #[test]
    fn a_run_is_cut_where_either_side_ends() {
        let device = Pieces {
            bases: vec![0],
            bytes: vec![100],
            store: 1000,
            chunk: Some(4),
        };
        let expansion = expand_moves(
            &[(10, 1002), (11, 1003), (12, 1004), (13, 1005), (14, 1006)],
            &[ArenaId(0)],
            &device,
            u64::MAX,
        )
        .expect("resolved");
        let cuts: Vec<(u64, u64)> = expansion
            .copies
            .iter()
            .map(|copy| match copy.src {
                Loc::Block { offset, .. } => (offset, copy.bytes),
                _ => unreachable!("a block move names blocks"),
            })
            .collect();
        // two blocks to the first chunk's end, then three in the next chunk
        assert_eq!(cuts, vec![(0, 200), (200, 300)]);
        assert_eq!(
            expansion.copies.iter().map(|copy| copy.bytes).sum::<u64>(),
            500
        );
        // the source's one piece, then the target's two
        assert_eq!(expansion.touches.len(), 3);
    }

    /// **A run one side of which the device does not resolve is refused, not dropped** (the
    /// 3090's ask, the trait shape §6.3): a card run into a store chunk not registered yet (the
    /// target's pieces empty) refuses the whole expansion, where it used to leave the run out and
    /// let a spill free a card block whose bytes were never copied; an arena of no bytes (both sides
    /// empty) still contributes nothing.
    ///
    /// **Mutation caught:** the one-sided run skipped as before, or an arena of no bytes refused.
    #[test]
    fn a_run_the_device_does_not_resolve_is_refused() {
        // store blocks from 1000 on resolve only below 1004: a chunk past them is not registered
        struct Unregistered;
        impl Resolve for Unregistered {
            fn pieces(&self, _arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
                if first >= 1004 {
                    return Vec::new();
                }
                vec![(DeviceAddr(u64::from(first) * 100), u64::from(count) * 100)]
            }

            fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
                None
            }
        }
        assert_eq!(
            expand_moves(
                &[(10, 1002), (20, 1006)],
                &[ArenaId(3)],
                &Unregistered,
                u64::MAX
            ),
            Err(UnresolvedRun {
                arena: ArenaId(3),
                from: 20,
                to: 1006,
                count: 1
            })
        );
        assert_eq!(
            expand_moves(&[(10, 1002)], &[ArenaId(3)], &Unregistered, u64::MAX)
                .expect("resolved")
                .copies
                .len(),
            1
        );
        let none = Pieces {
            bases: vec![0],
            bytes: vec![0],
            store: 0,
            chunk: None,
        };
        assert_eq!(
            expand_moves(&[(1, 2)], &[ArenaId(0)], &none, u64::MAX),
            Ok(MoveExpansion::default())
        );
    }

    /// **The cut's expansion is every move's own, concatenated in move order** (the one-call cut of
    /// 2026-11-22): moves that would coalesce into a run (`4 -> 100`, `5 -> 101`) stay one copy an
    /// arena each, each move's arenas in declaration order before the next move, every copy cut at the
    /// most bytes; where the whole list's [`expand_moves`] coalesces and goes arena by arena, this is
    /// exactly the per-move expansions laid end to end. A move one side of which the device does not
    /// resolve refuses the whole list.
    ///
    /// **Mutation caught:** the moves coalesced into runs, the copies ordered arena by arena, or a
    /// move's arena left out.
    #[test]
    fn the_cuts_expansion_is_every_moves_own_in_move_order() {
        let device = Pieces {
            bases: vec![0x1000_0000, 0x8000_0000, 0x9000_0000],
            bytes: vec![256, 512, 0],
            store: 0,
            chunk: None,
        };
        let arenas = [ArenaId(0), ArenaId(1), ArenaId(2)];
        let moves = [(4, 100), (5, 101), (9, 103), (2, 7)];
        let each = expand_each_move(&moves, &arenas, &device, 256).expect("resolved");
        let mut concatenated = MoveExpansion::default();
        for one in moves {
            let alone = expand_moves(&[one], &arenas, &device, 256).expect("resolved");
            concatenated.copies.extend(alone.copies);
            concatenated.touches.extend(alone.touches);
        }
        assert_eq!(each, concatenated);
        let summary: Vec<(u32, u32, u64)> = each
            .copies
            .iter()
            .map(|copy| match copy.src {
                Loc::Block {
                    arena,
                    block,
                    offset,
                } => (arena.0, block, offset),
                _ => unreachable!("a block move names blocks"),
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                (0, 4, 0),
                (1, 4, 0),
                (1, 4, 256),
                (0, 5, 0),
                (1, 5, 0),
                (1, 5, 256),
                (0, 9, 0),
                (1, 9, 0),
                (1, 9, 256),
                (0, 2, 0),
                (1, 2, 0),
                (1, 2, 256),
            ]
        );
        assert_ne!(
            expand_moves(&moves, &arenas, &device, 256).expect("resolved"),
            each,
            "the whole list's expansion coalesces 4 and 5 and goes arena by arena"
        );
        struct Unregistered;
        impl Resolve for Unregistered {
            fn pieces(&self, _arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
                if first >= 1004 {
                    return Vec::new();
                }
                vec![(DeviceAddr(u64::from(first) * 100), u64::from(count) * 100)]
            }

            fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
                None
            }
        }
        assert_eq!(
            expand_each_move(
                &[(10, 1002), (20, 1006)],
                &[ArenaId(3)],
                &Unregistered,
                u64::MAX
            ),
            Err(UnresolvedRun {
                arena: ArenaId(3),
                from: 20,
                to: 1006,
                count: 1
            })
        );
    }
}
