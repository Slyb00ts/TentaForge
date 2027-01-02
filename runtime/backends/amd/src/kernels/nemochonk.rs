// =============================================================================
// File: nemochonk.rs
// Description: NemoChonk Nano over the RDNA4 cards that hold its experts: prompt blocks of several seats, and steps that take a row of up to 32 seats at once.
// Example: let answers = target.prompt(&runs, None)?; target.start(&rows)?; let picks = target.finish()?;
// =============================================================================

//! The engine of the Nano target's prompt and decode. A block runs one layer for all of its rows before the next layer
//! starts (`tenta_schedule::nemochonk::advance_rows`), so a tile reads and decodes a matrix once for up to eight token
//! rows, or sixteen in the types that have a program of wide tiles, and an expert takes every row of the block that
//! chose it. A row's bits do not depend on the cut.
//!
//! The first card holds everything but the experts, which `tenta_tensor_parallel::nemochonk::NanoRankLayout`
//! spreads over all cards. Every other card also holds a copy of the shared pairs, so the cards share those rows
//! until they finish together. A launch stores its results in card memory, and one copy takes them to the host,
//! where the shared crates fold, route and reduce them.
//!
//! No head of a recurrent layer reads another one before the output product. So the cards share the heads, each with
//! copies of its heads' matrix rows and with their state, and the first card multiplies the joined rows by the
//! output matrix. Where the other cards have no room for that, the first card keeps all heads.
//!
//! A step takes a row of up to 32 seats, and a row has the same bits alone and beside any others. Its packets are built
//! once for each kind of step, and each card gets them as one submission: the cards pick the experts, compute the decays
//! and store the position themselves, and wait for each other by signals. The next step may be queued while one runs. Two
//! cards share its readout where the second one has room for half of the matrix.
//!
//! A step's products read 16-bit codes where the plan asks for them and the file's types have the programs (ADR-0050
//! amendment of 2026-12-23 on Nano's 16-bit decode). Without them a step takes one row, and seats take turns.
//!
//! - `price` sizes every buffer before the first one is allocated, and refuses a start by the part that is short.
//! - `plan` builds the packets. It opens no card, and its tests run them over a checked memory.
//! - `host` is the host's arithmetic between two launches, on a lease of the process's worker pool.
//! - `seats` is the memory of the seats: a record of the recurrent state for each one, and the blocks of the cache.
//! - `decode` builds the packets of a step, `step` what a card decides in it in the host's place, and `round` runs the
//!   steps, two at once at the most.
//! - `single` has the packets of a prompt of the original release on activations of one BF16 term, which the host leads
//!   too (ADR-0050 amendment of 2027-01-01 on the release's BF16 prompt). A plan has to name it, and exact is the default.
//! - `prompt` writes a call of several seats' tokens, which may stop behind a layer and go on later.
//! - `script` is one card's submission with the turns between its packets, and `tables` what the packets read beside the
//!   matrices. Steps and prompt blocks share both.
//! - `matrix`, `rows`, `block` and `lead` are the prompt on the integer matrix unit, where the plan asks for it and the
//!   file's types allow it: blocks of up to 1,024 rows of up to eight seats that stay on the two cards (ADR-0050 amendment
//!   of 2026-12-23 on Nano's prompt units).
//! - `target` loads the weights, binds every matrix and runs the blocks and the steps.
//!
//! A row of a sparse layer attends to every position it sees up to 2,048 of them, and past that to as many that the
//! layer's index chooses. The second card holds the index of all positions and chooses for both ([`sparse`]). Prompt
//! blocks of either kind and steps run the same programs there.
//!
//! The Plugin ABI's road to it is `crate::plugin::nano`.

mod block;
mod coarse;
mod decode;
pub(crate) mod drafts;
mod head;
mod host;
mod landings;
mod lead;
mod loan;
mod matrix;
mod pick;
mod plan;
mod price;
mod prompt;
mod round;
mod rows;
mod sample;
mod script;
mod seats;
mod single;
mod sparse;
mod step;
mod tables;
mod target;
pub(crate) mod tower;
mod unsure;

#[cfg(test)]
mod block_device_tests;
#[cfg(test)]
mod coarse_device_tests;
#[cfg(test)]
mod decode_device_tests;
#[cfg(test)]
mod decode_tests;
#[cfg(test)]
pub(crate) mod device_tests;
#[cfg(test)]
mod drafts_device_tests;
#[cfg(test)]
mod head_device_tests;
#[cfg(test)]
pub(crate) mod host_tests;
#[cfg(test)]
mod matrix_device_tests;
#[cfg(test)]
mod pick_device_tests;
#[cfg(test)]
mod plan_tests;
#[cfg(test)]
mod prefix_device_tests;
#[cfg(test)]
mod prompt_device_tests;
#[cfg(test)]
mod queue_device_tests;
#[cfg(test)]
pub(crate) mod release_device_tests;
#[cfg(test)]
mod rows_device_tests;
#[cfg(test)]
mod single_device_tests;
#[cfg(test)]
mod sparse_device_tests;
#[cfg(test)]
mod sparse_tests;
#[cfg(test)]
mod stage_device_tests;
#[cfg(test)]
mod step_device_tests;
#[cfg(test)]
mod sum_device_tests;
#[cfg(test)]
mod unsure_device_tests;
#[cfg(test)]
mod verify_device_tests;

use std::io;
use tenta_core_types::ModelShape;
use tenta_execution_artifact::NEMOCHONK_EXPERTS;
use tenta_tensor_parallel::nemochonk::ExpertShares;

pub(crate) use block::{LONE_ROWS, UNIT_ROWS};
pub(crate) use drafts::{
    DRAFTS, HEAD_ROWS, HEAD_SEATS, HeadRun, LeftRows, ROWS_AHEAD, Readout, Readouts, head_room,
};
pub(crate) use price::{
    NemochonkAllowance, NemochonkHolding, NemochonkQuote, NemochonkSeats, drafting_budget,
    mapped_bytes,
};
pub(crate) use prompt::{SeatPrompt, VocabularyRows};
pub(crate) use round::{StepAnswer, StepAsk, StepToken};
pub(crate) use seats::{BLOCK_POSITIONS, BlockHomes, SHADOWS as CUT_RUNS, Shortage};
pub(crate) use step::MOST_STEP_SEATS;
pub(crate) use target::{NemochonkTarget, NemochonkUpload, StepAsked};
pub(crate) use unsure::UNSURE_ROWS;

pub(crate) const NANO: ModelShape = ModelShape::nemochonk_nano();

/// Words of one residual stream row.
const STREAM_WORDS: usize = NANO.hidden;
/// Words of an expert's input and output.
const LATENT_WORDS: usize = 768;
/// Activations of one expert pair, and of the shared pair.
const PAIR_WORDS: usize = 4096;
/// Experts a row picks.
const GATES: usize = 10;
/// Words of one attention query: sixteen heads of 256.
const QUERY_WORDS: usize = NANO.query_heads * NANO.head_dim;

/// The cards of the one placement this backend has run the target on.
pub(crate) const PAIR_CARDS: usize = 2;
/// The experts of each card of a pair of R9700s, which are the only cards the engine runs on: the second card has the
/// prediction head beside its share, and the head's rows beside its blocks, so ten experts of its half lie on the first. A card sums what it holds before the cards
/// meet, so the bits of a text follow the shares. That is why they are this constant for every load over a pair, with the
/// head or without, and never follow what a start finds free.
const PAIR_EXPERTS: [usize; PAIR_CARDS] = [266, 246];
/// Experts of the card `rank` of so many.
const fn own_experts(rank: usize, cards: usize) -> usize {
    if cards == PAIR_CARDS {
        PAIR_EXPERTS[rank]
    } else {
        NEMOCHONK_EXPERTS / cards
    }
}
/// The most experts of one card of a pair.
const MOST_EXPERTS: usize = if PAIR_EXPERTS[0] > PAIR_EXPERTS[1] {
    PAIR_EXPERTS[0]
} else {
    PAIR_EXPERTS[1]
};
const _: () = assert!(PAIR_EXPERTS[0] + PAIR_EXPERTS[1] == NEMOCHONK_EXPERTS);

/// The shares of the experts over `cards` cards, as the rank layout takes them.
fn expert_shares(cards: usize) -> io::Result<ExpertShares> {
    let counts = (0..cards).map(|rank| own_experts(rank, cards));
    ExpertShares::of(&counts.collect::<Vec<_>>()).map_err(malformed)
}
/// The most rows of one block. The buffers follow it, a row's bits do not.
const BLOCK_ROWS: usize = 256;
/// Bytes of a position's row in the index of one sparse layer.
pub(crate) const INDEX_BYTES: usize = sparse::NANO_INDEX_COLUMNS;
/// The most positions of a seat, which are the model's.
pub(crate) const WINDOW: usize = NANO.context;

/// Whether this engine has a product or a host decoder of a GGUF type. Which tensors it reads in the type is for
/// [`NemochonkQuote`] to say, by name.
#[cfg(test)]
pub(crate) fn reads_type(code: u32) -> bool {
    plan::TileStorage::of(code).is_some()
        || host::StoredRowDecoder::of(code).is_ok_and(|decoder| decoder.is_some())
}

/// A refusal that says what is wrong.
fn refused(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, format!("NemoChonk: {reason}"))
}

/// Bytes or tables that are not the file's.
fn malformed(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("NemoChonk: {error}"))
}

/// Another layer's refusal, in this engine's error type.
fn other(error: impl std::fmt::Display) -> io::Error {
    io::Error::other(format!("NemoChonk: {error}"))
}
