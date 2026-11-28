// =============================================================================
// File: seat.rs
// Description: Which cache region a request occupies, and the record of one stream in a batched
//              step. Neutral, because the engine contract names them and every backend must.
// Example: let stream = BatchStream::in_seat(Seat::admitted(2), 41)?;
// =============================================================================

//! **A seat and a stream, in the crate every backend and the core already depend on.**
//!
//! These lived in `tenta-backend-amd`'s `kernels::chunk` and were the only two backend types in
//! `trait ModelEngine`'s twenty-four signatures. Phase B of `PLAN.md` moves that contract out of the
//! binary, and a contract naming one backend's types is not a contract.
//!
//! **They are moved rather than mirrored, and that is the point.** A neutral copy beside the AMD
//! one would mean a conversion at every call, and the owner's rule for this phase is that faster
//! wins even by a nanosecond — a `&[BatchStream]` handed to a batched step must be the same memory
//! the kernel's argument block reads, not a translated one. So there is one definition, here, and
//! `tenta-backend-amd` re-exports it.

use std::io;

/// **Which of the engine's cache regions a request's history lives in.**
///
/// **Private field behind a module**, so `Seat(0)` cannot be written from outside; two
/// constructors, each named after where a seat actually comes from, both checked by value in
/// `a_seat_is_the_seat_it_was_made_from`.
pub use guarded::Seat;

mod guarded {
    use super::BatchStream;

    /// A seat, with no way in but the two constructors.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub struct Seat(usize);

    impl Seat {
        /// **The seat a request's slot resolved to**, after the bounds check `serve::seat_of`
        /// makes against what the composition admitted.
        ///
        /// It takes a `usize`, which is a door — and the doc that replaced this one claimed
        /// `seat_of` was its only caller. It was not: the batch CLI reaches it too, and
        /// `Seat::admitted(seat * 0)` there was green. The door is real; what is closed is that a
        /// caller holding a `Seat` cannot turn it back into a number on the way to the engine.
        #[must_use]
        pub const fn admitted(index: usize) -> Self {
            Self(index)
        }

        /// The seat one stream of a batch is on, from its own record.
        #[must_use]
        pub const fn of_stream(stream: &BatchStream) -> Self {
            Self(stream.region as usize)
        }

        /// The region index, for the host-side work that addresses a region by number.
        #[must_use]
        pub const fn index(self) -> usize {
            self.0
        }
    }
}

/// **One stream of a batched step: where its next token sits, and whose history it folds.**
///
/// `position` decides the rotation the new token takes and how much history the attention folds.
/// `region` is which of the engine's cache regions holds that history.
///
/// **The second field exists because a server's busy seats are not a range.** Slots one and three
/// may be running while two is idle, and a dispatch that took the workgroup's own index for the
/// region would read the idle seat's cache and answer a request from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchStream {
    pub position: u32,
    pub region: u32,
}

impl BatchStream {
    /// **The record of one stream in `seat`, at `position`.**
    ///
    /// The single-stream decode names its region through this. It wrote `u32::try_from(...)` inline
    /// in the record, and a critic appended `* 0` after the conversion — every decode then in seat
    /// zero — while the text pin, which checked only the opening of that expression, still matched.
    /// One constructor with its own value test, and one pinned call.
    pub fn in_seat(seat: Seat, position: u32) -> io::Result<Self> {
        let region = u32::try_from(seat.index()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "the selected stream does not fit the field the kernel reads it from",
            )
        })?;
        Ok(Self { position, region })
    }
}
