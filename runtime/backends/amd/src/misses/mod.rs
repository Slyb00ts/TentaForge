// =============================================================================
// File: mod.rs
// Description: The host side of the tiered experts on AMD (TF-P02-138 slice F3d, ADR-0068 §4.3 and §6, gaps G8 and G9): the host homes of a rank's expert units in registered user pages, the rank's miss mailbox, the CPU cores that compute its misses, and the workers that answer the card's turns synchronously.
// Example: let workers = MissWorkers::start(mailbox, homes, MissCores::for_this_machine(2)?.group(rank))?;
// =============================================================================

//! **What lives here and what does not.** The pages ([`crate::memory::MemoryKind::UserPages`] and
//! [`crate::memory::MemoryKind::UserPagesCoherent`]) are the memory module's; this module cuts the
//! host homes and the mailbox out of them, chooses the cores, and runs the workers. The card's side
//! of a turn (the kernels that write requests and read results) is the class-5 engine's, a later
//! slice; the queue's side (a barrier that lowers the posted signal, a barrier-AND on the done
//! signal) is [`crate::kernels::qwen::DispatchRunner::turn_to_host_after`].
//!
//! **Bits.** A miss is computed by `tenta-w4a8`, the one CPU definition of the W4A8 product
//! (ADR-0050 amendment of 2026-11-12), which the card's product is held to; where an expert is
//! computed never changes a bit of its output.

pub mod cores;
pub mod homes;
pub mod mailbox;
pub mod workers;

#[cfg(test)]
mod card_tests;
#[cfg(test)]
mod workers_tests;

pub use cores::{MISS_CORE_TABLE, MissCoreRow, MissCores};
pub use homes::{HomesLayout, HostHomes};
pub use mailbox::{MailboxGeometry, MissMailbox, MissRequest};
pub use workers::{MailboxPages, MissWorkers, StepReport, UnitHomes};
