// =============================================================================
// File: mailbox.rs
// Description: The miss mailbox of one rank (ADR-0068 §6.1, gap G8): its byte layout in registered user pages (the posted and done signals of every turn, the card's turn header and requests, the activation rows, the host's status and result rows), the record codecs and their admission, and the owning buffer.
// Example: let mailbox = MissMailbox::allocate(&context, MailboxGeometry::flash_next(48, 8, 64))?;
// =============================================================================

//! **One turn** (ADR-0068 §6.1-§6.2). A step's submission arms a pair of signals for every layer the
//! card may hand to the host (a *turn*), both raised to one. At a turn the card:
//!
//! 1. writes the turn's header (the turn's number and how many requests follow), its requests and
//!    the rows' `Q8B32` codes and scales into this mailbox;
//! 2. retires a barrier packet with its barrier bit, released at system scope, that lowers the turn's
//!    **posted** signal: every write of the dispatches before it is visible to the host first;
//! 3. waits in a barrier-AND packet, acquired at system scope, on the turn's **done** signal.
//!
//! The host (a miss worker group, [`super::workers`]) spins on the posted signal, acquires it,
//! admits the header and every request before it computes anything, computes each request's rows
//! with `tenta-w4a8`, writes the result rows, then the status word with release ordering, then lowers
//! the done signal with release ordering. The card's next dispatch reads the result rows and the
//! status. **Nothing spins on the card**: the command processor waits in the barrier packet.
//!
//! **What a request may name.** Only this mailbox's own rows: an activation range and a result range
//! inside the capacity, the result ranges of one turn disjoint, so no request writes over another's
//! rows and no row of another mailbox (another rank, another composition) is reachable. A seat's
//! rows are the rows its step wrote; the worker's scratch is overwritten by every request before it
//! is read, so nothing of one request survives into another's answer.
//!
//! **Failure.** A turn whose header or request is refused, or whose computation fails, still lowers
//! its done signal — the card must not wait forever — with a nonzero status code; the step that
//! reads it fails as a refused word and the model is fenced (ADR-0068 §6.2).

use crate::memory::{MemoryBuffer, MemoryKind, SharedPages};
use crate::submit::NativeContext;
use std::io;
use std::sync::atomic::Ordering;

/// Bytes of one AQL signal (`amd_signal_t`).
pub const SIGNAL_BYTES: usize = 64;
/// `AMD_SIGNAL_KIND_USER`, word 0 of a signal.
const SIGNAL_KIND_USER: u64 = 1;
/// Bytes of the card's turn header and of the host's status: one cache line each.
pub const LINE_BYTES: usize = 64;
/// Bytes of one request record.
pub const REQUEST_BYTES: usize = 32;

/// The status of a turn the host answered in full.
pub const STATUS_OK: u32 = 0;
/// The turn's header named another turn or more requests than the mailbox holds.
pub const STATUS_BAD_HEADER: u32 = 1;
/// A request named rows, a layer or an expert outside what this mailbox and its homes hold.
pub const STATUS_BAD_REQUEST: u32 = 2;
/// A request named an expert this rank holds no host home for.
pub const STATUS_NOT_HOMED: u32 = 3;
/// The expert product refused its operands (a refused float mode, a malformed unit).
pub const STATUS_COMPUTE: u32 = 4;
/// The card's posted signal did not fall before the turn's deadline, or the workers were stopped.
pub const STATUS_ABANDONED: u32 = 5;

/// **What one mailbox holds**: its turns, requests, rows and the expert's widths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MailboxGeometry {
    /// Signal pairs, one a turn of a step (a routed layer, the drafter's included).
    pub turns: usize,
    /// Requests one turn may carry at most.
    pub requests: usize,
    /// Activation rows (and result rows) one turn may carry at most, every request's together.
    pub rows: usize,
    /// The expert's residual width `H` (an activation row's codes, a result row's values).
    pub hidden: usize,
}

impl MailboxGeometry {
    /// Qwen3.8-Flash-Next's: `turns` turns, `requests` requests and `rows` rows a turn, `H` 2,560.
    #[must_use]
    pub const fn flash_next(turns: usize, requests: usize, rows: usize) -> Self {
        Self {
            turns,
            requests,
            rows,
            hidden: 2560,
        }
    }

    /// Bytes of one activation row: `H` int8 codes, then `H / 32` binary32 scales (2,880 for `H`
    /// 2,560, ADR-0068 §6.1).
    #[must_use]
    pub const fn activation_row_bytes(&self) -> usize {
        self.hidden + self.hidden / 32 * 4
    }

    /// Bytes of one result row: `H` binary32 values.
    #[must_use]
    pub const fn result_row_bytes(&self) -> usize {
        self.hidden * 4
    }

    /// The posted signal of turn `turn`.
    #[must_use]
    pub const fn posted(&self, turn: usize) -> usize {
        turn * 2 * SIGNAL_BYTES
    }

    /// The done signal of turn `turn`.
    #[must_use]
    pub const fn done(&self, turn: usize) -> usize {
        turn * 2 * SIGNAL_BYTES + SIGNAL_BYTES
    }

    /// The card's turn header: word 0 the turn, word 1 the request count.
    #[must_use]
    pub const fn header(&self) -> usize {
        self.turns * 2 * SIGNAL_BYTES
    }

    /// The host's status: word 0 the turn answered, word 1 its code ([`STATUS_OK`] and the others).
    #[must_use]
    pub const fn status(&self) -> usize {
        self.header() + LINE_BYTES
    }

    /// The first request record.
    #[must_use]
    pub const fn requests_at(&self) -> usize {
        self.status() + LINE_BYTES
    }

    /// The first activation row, aligned to 64 bytes.
    #[must_use]
    pub const fn activations_at(&self) -> usize {
        (self.requests_at() + self.requests * REQUEST_BYTES).next_multiple_of(64)
    }

    /// The first result row, aligned to 64 bytes.
    #[must_use]
    pub const fn results_at(&self) -> usize {
        (self.activations_at() + self.rows * self.activation_row_bytes()).next_multiple_of(64)
    }

    /// The mailbox's bytes, a whole number of pages.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        (self.results_at() + self.rows * self.result_row_bytes()).next_multiple_of(4096)
    }

    /// Activation row `row`.
    #[must_use]
    pub const fn activation_row(&self, row: usize) -> usize {
        self.activations_at() + row * self.activation_row_bytes()
    }

    /// Result row `row`.
    #[must_use]
    pub const fn result_row(&self, row: usize) -> usize {
        self.results_at() + row * self.result_row_bytes()
    }

    /// Refuses a geometry with nothing in it or a width that is not whole blocks of 32.
    ///
    /// # Errors
    ///
    /// No turn, request or row, or `H` not a positive multiple of 32.
    pub fn admit(&self) -> io::Result<()> {
        if self.turns == 0
            || self.requests == 0
            || self.rows == 0
            || self.hidden == 0
            || !self.hidden.is_multiple_of(32)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a miss mailbox needs a turn, a request, a row and a width of whole 32-blocks",
            ));
        }
        Ok(())
    }
}

/// **One request**, as the card writes it (32 bytes, little-endian words): compute expert `expert` of
/// layer `layer` for the `rows` activation rows from `activation_row`, into the result rows from
/// `result_row`. The three reserved words are zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MissRequest {
    pub layer: u32,
    pub expert: u32,
    pub rows: u32,
    pub activation_row: u32,
    pub result_row: u32,
}

impl MissRequest {
    /// The record's bytes.
    #[must_use]
    pub fn encode(&self) -> [u8; REQUEST_BYTES] {
        let mut bytes = [0u8; REQUEST_BYTES];
        for (at, word) in [
            self.layer,
            self.expert,
            self.rows,
            self.activation_row,
            self.result_row,
        ]
        .into_iter()
        .enumerate()
        {
            bytes[at * 4..at * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// The request a record names, or `None` when a reserved word is not zero.
    #[must_use]
    pub fn decode(bytes: &[u8; REQUEST_BYTES]) -> Option<Self> {
        let word = |at: usize| {
            u32::from_le_bytes([
                bytes[at * 4],
                bytes[at * 4 + 1],
                bytes[at * 4 + 2],
                bytes[at * 4 + 3],
            ])
        };
        if (5..8).any(|at| word(at) != 0) {
            return None;
        }
        Some(Self {
            layer: word(0),
            expert: word(1),
            rows: word(2),
            activation_row: word(3),
            result_row: word(4),
        })
    }
}

/// **Admits one turn's requests** against the mailbox's capacity: every request names at least one
/// row, its activation and result ranges lie inside the rows, and the result ranges are disjoint and
/// ascending (so no request writes over another's rows, and the answer is a function of each request
/// alone). The layer and expert are the homes' to admit.
///
/// # Errors
///
/// [`STATUS_BAD_REQUEST`] with the request's index.
pub fn admit_requests(requests: &[MissRequest], rows: usize) -> Result<(), (u32, usize)> {
    let mut next_free = 0usize;
    for (index, request) in requests.iter().enumerate() {
        let count = request.rows as usize;
        let inside = |first: u32| {
            (first as usize)
                .checked_add(count)
                .is_some_and(|end| end <= rows)
        };
        if count == 0
            || !inside(request.activation_row)
            || !inside(request.result_row)
            || (request.result_row as usize) < next_free
        {
            return Err((STATUS_BAD_REQUEST, index));
        }
        next_free = request.result_row as usize + count;
    }
    Ok(())
}

/// **A rank's miss mailbox**, in registered user pages mapped uncached into its card
/// ([`MemoryKind::UserPagesCoherent`]).
#[derive(Debug)]
pub struct MissMailbox {
    pages: MemoryBuffer,
    geometry: MailboxGeometry,
}

impl MissMailbox {
    /// Allocates and registers the mailbox on `context`'s card, every signal a lowered user signal.
    ///
    /// # Errors
    ///
    /// A refused geometry, or the pages' allocation or registration.
    pub fn allocate(context: &NativeContext, geometry: MailboxGeometry) -> io::Result<Self> {
        geometry.admit()?;
        let (pages, _) = MemoryBuffer::allocate_user_pages(
            context,
            geometry.bytes() as u64,
            MemoryKind::UserPagesCoherent,
        )?;
        let mailbox = Self { pages, geometry };
        let shared = mailbox.shared()?;
        for turn in 0..geometry.turns {
            for signal in [geometry.posted(turn), geometry.done(turn)] {
                shared.store_u64(signal, SIGNAL_KIND_USER, Ordering::Relaxed)?;
                shared.store_u64(signal + 8, 0, Ordering::Release)?;
            }
        }
        Ok(mailbox)
    }

    /// The geometry.
    #[must_use]
    pub const fn geometry(&self) -> MailboxGeometry {
        self.geometry
    }

    /// The shared view host threads use.
    ///
    /// # Errors
    ///
    /// Never for a mailbox (its pages are registered user pages).
    pub fn shared(&self) -> io::Result<SharedPages<'_>> {
        self.pages.shared_pages()
    }

    /// The card's address of the mailbox.
    #[must_use]
    pub fn va(&self) -> u64 {
        self.pages.va()
    }

    /// The pages, for a peer mapping or a test.
    #[must_use]
    pub const fn pages(&self) -> &MemoryBuffer {
        &self.pages
    }
}

/// **Arms turns `0..turns` of a mailbox for one step**: every posted and done signal raised to one,
/// the status cleared. Called by the host before the step's submission is committed, while no turn
/// of the mailbox is in flight.
///
/// # Errors
///
/// More turns than the mailbox holds.
pub fn arm_turns(
    shared: &SharedPages<'_>,
    geometry: MailboxGeometry,
    turns: usize,
) -> io::Result<()> {
    if turns > geometry.turns {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "more turns armed than the mailbox holds",
        ));
    }
    shared.store_u32(geometry.status(), u32::MAX, Ordering::Relaxed)?;
    shared.store_u32(geometry.status() + 4, STATUS_ABANDONED, Ordering::Relaxed)?;
    for turn in 0..turns {
        shared.store_u64(geometry.posted(turn) + 8, 1, Ordering::Relaxed)?;
        shared.store_u64(geometry.done(turn) + 8, 1, Ordering::Release)?;
    }
    Ok(())
}

/// **Lowers every done signal of a mailbox** with [`STATUS_ABANDONED`]: what stopping workers or a
/// failed step does, so no queue waits on a turn nobody will answer.
///
/// # Errors
///
/// Never for a mailbox's own geometry.
pub fn abandon_turns(shared: &SharedPages<'_>, geometry: MailboxGeometry) -> io::Result<()> {
    shared.store_u32(geometry.status() + 4, STATUS_ABANDONED, Ordering::Relaxed)?;
    for turn in 0..geometry.turns {
        shared.store_u64(geometry.done(turn) + 8, 0, Ordering::Release)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The layout of the Flash-Next mailbox, word by word** (48 turns, 64 requests, 64 rows): the
    /// signals first, the header and status on their own lines, 32-byte requests, 2,880-byte
    /// activation rows and 10,240-byte result rows on 64-byte boundaries, a whole number of pages.
    ///
    /// **Mutation.** Drop the alignment of a region, or let two regions overlap: a row fails.
    #[test]
    fn the_flash_next_mailbox_is_laid_out_as_written() {
        let g = MailboxGeometry::flash_next(48, 64, 64);
        g.admit().expect("a geometry");
        assert_eq!(g.activation_row_bytes(), 2880);
        assert_eq!(g.result_row_bytes(), 10240);
        assert_eq!(g.posted(0), 0);
        assert_eq!(g.done(0), 64);
        assert_eq!(g.posted(47), 47 * 128);
        assert_eq!(g.header(), 48 * 128);
        assert_eq!(g.status(), 48 * 128 + 64);
        assert_eq!(g.requests_at(), 48 * 128 + 128);
        assert_eq!(g.activations_at(), 8320);
        assert_eq!(g.activation_row(1) - g.activation_row(0), 2880);
        assert_eq!(
            g.results_at(),
            (8320 + 64 * 2880_usize).next_multiple_of(64)
        );
        assert!(g.results_at() >= g.activation_row(63) + 2880);
        assert_eq!(g.results_at() % 64, 0);
        assert_eq!(g.bytes() % 4096, 0);
        assert!(g.bytes() >= g.result_row(63) + 10240);
        assert_eq!(g.bytes(), 851_968);
        for bad in [
            MailboxGeometry { turns: 0, ..g },
            MailboxGeometry { requests: 0, ..g },
            MailboxGeometry { rows: 0, ..g },
            MailboxGeometry { hidden: 2559, ..g },
        ] {
            assert!(bad.admit().is_err(), "{bad:?}");
        }
    }

    /// **A request record round-trips, and a nonzero reserved word is refused.**
    #[test]
    fn a_request_record_round_trips_and_keeps_its_reserved_words_zero() {
        let request = MissRequest {
            layer: 47,
            expert: 511,
            rows: 8,
            activation_row: 3,
            result_row: 9,
        };
        let bytes = request.encode();
        assert_eq!(&bytes[..4], &47u32.to_le_bytes());
        assert_eq!(&bytes[16..20], &9u32.to_le_bytes());
        assert!(bytes[20..].iter().all(|b| *b == 0));
        assert_eq!(MissRequest::decode(&bytes), Some(request));
        for at in 20..32 {
            let mut bad = bytes;
            bad[at] = 1;
            assert_eq!(MissRequest::decode(&bad), None, "reserved byte {at}");
        }
    }

    /// **Requests are admitted only inside the rows, with disjoint ascending results.**
    ///
    /// **Mutation.** Allow an empty request, an overlapping result range or a range past the rows: a
    /// row fails.
    #[test]
    fn requests_are_admitted_inside_their_rows_and_never_over_each_other() {
        let r = |rows, activation_row, result_row| MissRequest {
            layer: 0,
            expert: 0,
            rows,
            activation_row,
            result_row,
        };
        assert_eq!(
            admit_requests(&[r(2, 0, 0), r(3, 2, 2), r(1, 0, 5)], 6),
            Ok(())
        );
        // a row may be read by two requests (one token routed twice is not, but nothing breaks)
        assert_eq!(admit_requests(&[r(2, 0, 0), r(2, 0, 2)], 4), Ok(()));
        assert_eq!(
            admit_requests(&[r(0, 0, 0)], 6),
            Err((STATUS_BAD_REQUEST, 0))
        );
        assert_eq!(
            admit_requests(&[r(2, 0, 0), r(2, 0, 1)], 6),
            Err((STATUS_BAD_REQUEST, 1))
        );
        assert_eq!(
            admit_requests(&[r(2, 5, 0)], 6),
            Err((STATUS_BAD_REQUEST, 0))
        );
        assert_eq!(
            admit_requests(&[r(2, 0, 5)], 6),
            Err((STATUS_BAD_REQUEST, 0))
        );
        assert_eq!(
            admit_requests(&[r(1, u32::MAX, 0)], 6),
            Err((STATUS_BAD_REQUEST, 0))
        );
        assert_eq!(
            admit_requests(&[r(2, 0, 2), r(1, 0, 0)], 6),
            Err((STATUS_BAD_REQUEST, 1))
        );
    }
}
