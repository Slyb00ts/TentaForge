// =============================================================================
// File: member_words.rs
// Description: A server across the members of a tensor group composed across plugin instances
//              (ADR-0049 slice S24-13b): the leading member's executor states every word it is
//              about to run to the other members' hosts, and each of them runs the same word on its
//              own executor, in the same order, so every member issues the same plugin words.
// Example: let executor = MirroredExecutor::new(executor, relay.word_sink()?);
//          follow(&mut executor, relay.take_words()?);
// =============================================================================

//! **Why words, and why these.** A tensor group across processes runs SPMD: every member must
//! issue the same plugin words in the same order, each pass meeting the others with its width as a
//! word (ABI 25). `tenta run` gets that for free — every member runs the same command over the
//! same prompt — but a server's words follow its clients, their arrival and the scheduler's turns,
//! which no other member sees. So one member leads: the member of rank zero serves HTTP, and its
//! executor ([`MirroredExecutor`]) states each word that changes a seat or runs a pass to every
//! other member before it runs it; every other member's host only follows ([`follow`]), running
//! the stated word on its own executor and discarding the answer. Words that only read (a seat's
//! held blocks, the pool, the costs) are not stated: they change nothing on any card.
//!
//! **The words are the executor's, not the plugin's.** A word is a [`ModelStepExecutor`] call with
//! its arguments — the tokens a client's request sampled, the proposals a draft answered — so a
//! follower's executor reaches the same plugin words by the same road the leader's does (its own
//! seat bookkeeping, its own batched rows, its own drafter), and the leader's choices (which seats
//! step together, what a verify carries) are the followers' by construction. A follower's own
//! draft answers the leader's proposals bit for bit (every member drafts on its own card from the
//! same hidden states, S24-13b), and its verify is told the leader's.
//!
//! **Order and failure.** A word is stated before the leader runs it, so the followers' passes meet
//! the leader's rather than wait for it. The words cross the mesh's sealed connections (authenticated
//! and in sequence, not encrypted). A word the leader cannot state is refused before it runs, and a
//! follower whose word fails goes on to the next: a failure that moved a card breaks the group's
//! link, and every member's model is fenced by it. A follower ends when the leader's connection
//! does.

use crate::error::{ServingRefusal, ServingResult};
use crate::execute::{BackendDeclarations, BatchedStep, DraftRun, ModelStepExecutor};
use std::io;
use std::time::Duration;
use tenta_core_types::DeviceAttestation;
use tenta_device::plugin::repr::SeatContextRepr;
use tenta_executor::slot::RequestSlotId;
use tenta_request_runtime::intake::PinnedVersions;

/// The tokens one stated word carries at most: a prompt chunk, a verify's runs, a batch.
const MAX_WORD_TOKENS: usize = 1 << 22;
/// The runs or steps one stated word carries at most.
const MAX_WORD_RUNS: usize = 1 << 16;
/// The prefix bytes one stated word carries at most: the transport's bound on one transfer
/// (ADR-0012), less the word's own fields.
const MAX_WORD_BYTES: usize = 60 << 20;

fn malformed(why: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}

/// **One word the leading member states to the others**: an executor call that changes a seat or
/// runs a pass, with every argument it was called with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MirroredWord {
    ReserveSeat {
        slot: u32,
        positions: u64,
        waiting: u32,
    },
    ReleaseSeat {
        slot: u32,
    },
    TruncateSeat {
        slot: u32,
        positions: u64,
    },
    Prefill {
        slot: u32,
        tokens: Vec<u32>,
        first_position: u64,
        decide_next_token: bool,
    },
    Decode {
        slot: u32,
        token: u32,
        position: u64,
    },
    DecodeBatched {
        steps: Vec<(u32, u32, u64)>,
    },
    Verify {
        run: (u32, u64, Vec<u32>),
    },
    CommitVerified {
        slot: u32,
        kept: u64,
    },
    Draft {
        slot: u32,
        last_token: u32,
        limit: u64,
    },
    PrepareVerifyBatch {
        runs: Vec<(u32, u64, Vec<u32>)>,
    },
    ParkPrefix {
        slot: u32,
        positions: u64,
        handle: u64,
    },
    UnparkPrefix {
        slot: u32,
        handle: u64,
    },
    DropParkedPrefix {
        handle: u64,
    },
    AdmitParkedPrefix {
        handle: u64,
        positions: u64,
        bytes: Vec<u8>,
    },
    RestorePrefixBytes {
        slot: u32,
        positions: u64,
        bytes: Vec<u8>,
    },
    GraftPrefixBytes {
        slot: u32,
        at: u64,
        was_at: u64,
        positions: u64,
        bytes: Vec<u8>,
    },
}

/// The bytes of a word as they cross: little-endian fields after a one-byte tag.
struct Writer(Vec<u8>);

impl Writer {
    fn tag(tag: u8) -> Self {
        Self(vec![tag])
    }
    fn u8(mut self, value: u8) -> Self {
        self.0.push(value);
        self
    }
    fn u32(mut self, value: u32) -> Self {
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }
    fn u64(mut self, value: u64) -> Self {
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }
    fn tokens(self, tokens: &[u32]) -> Self {
        tokens
            .iter()
            .fold(self.u64(tokens.len() as u64), |writer, token| {
                writer.u32(*token)
            })
    }
    fn run(self, (slot, position, tokens): &(u32, u64, Vec<u32>)) -> Self {
        self.u32(*slot).u64(*position).tokens(tokens)
    }
    fn bytes(mut self, bytes: &[u8]) -> Self {
        self = self.u64(bytes.len() as u64);
        self.0.extend_from_slice(bytes);
        self
    }
}

/// A word's bytes, read back field by field, every length bounded before anything is allocated.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, count: usize) -> io::Result<&[u8]> {
        let end = self
            .at
            .checked_add(count)
            .ok_or_else(|| malformed("a word past a word"))?;
        let taken = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| malformed("a short word"))?;
        self.at = end;
        Ok(taken)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?.first().copied().unwrap_or(0))
    }
    fn u32(&mut self) -> io::Result<u32> {
        let bytes: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| malformed("a short word"))?;
        Ok(u32::from_le_bytes(bytes))
    }
    fn u64(&mut self) -> io::Result<u64> {
        let bytes: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| malformed("a short word"))?;
        Ok(u64::from_le_bytes(bytes))
    }
    fn count(&mut self, most: usize) -> io::Result<usize> {
        usize::try_from(self.u64()?)
            .ok()
            .filter(|count| *count <= most)
            .ok_or_else(|| malformed("a word's list past its bound"))
    }
    fn tokens(&mut self) -> io::Result<Vec<u32>> {
        let count = self.count(MAX_WORD_TOKENS)?;
        // the bytes are there before the list is cut for them
        if self.bytes.len().saturating_sub(self.at) < count.saturating_mul(4) {
            return Err(malformed("a word's tokens past its bytes"));
        }
        (0..count).map(|_| self.u32()).collect()
    }
    fn run(&mut self) -> io::Result<(u32, u64, Vec<u32>)> {
        Ok((self.u32()?, self.u64()?, self.tokens()?))
    }
    fn bytes(&mut self) -> io::Result<Vec<u8>> {
        let count = self.count(MAX_WORD_BYTES)?;
        Ok(self.take(count)?.to_vec())
    }
    fn bool(&mut self) -> io::Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(malformed("a word's flag that is neither")),
        }
    }
}

impl MirroredWord {
    /// **The word as it crosses**.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let writer = match self {
            Self::ReserveSeat {
                slot,
                positions,
                waiting,
            } => Writer::tag(1).u32(*slot).u64(*positions).u32(*waiting),
            Self::ReleaseSeat { slot } => Writer::tag(2).u32(*slot),
            Self::TruncateSeat { slot, positions } => Writer::tag(3).u32(*slot).u64(*positions),
            Self::Prefill {
                slot,
                tokens,
                first_position,
                decide_next_token,
            } => Writer::tag(4)
                .u32(*slot)
                .u64(*first_position)
                .u8(u8::from(*decide_next_token))
                .tokens(tokens),
            Self::Decode {
                slot,
                token,
                position,
            } => Writer::tag(5).u32(*slot).u32(*token).u64(*position),
            Self::DecodeBatched { steps } => steps.iter().fold(
                Writer::tag(6).u64(steps.len() as u64),
                |writer, (slot, token, position)| writer.u32(*slot).u32(*token).u64(*position),
            ),
            Self::Verify { run } => Writer::tag(7).run(run),
            Self::CommitVerified { slot, kept } => Writer::tag(8).u32(*slot).u64(*kept),
            Self::Draft {
                slot,
                last_token,
                limit,
            } => Writer::tag(9).u32(*slot).u32(*last_token).u64(*limit),
            Self::PrepareVerifyBatch { runs } => runs
                .iter()
                .fold(Writer::tag(10).u64(runs.len() as u64), Writer::run),
            Self::ParkPrefix {
                slot,
                positions,
                handle,
            } => Writer::tag(11).u32(*slot).u64(*positions).u64(*handle),
            Self::UnparkPrefix { slot, handle } => Writer::tag(12).u32(*slot).u64(*handle),
            Self::DropParkedPrefix { handle } => Writer::tag(13).u64(*handle),
            Self::AdmitParkedPrefix {
                handle,
                positions,
                bytes,
            } => Writer::tag(14).u64(*handle).u64(*positions).bytes(bytes),
            Self::RestorePrefixBytes {
                slot,
                positions,
                bytes,
            } => Writer::tag(15).u32(*slot).u64(*positions).bytes(bytes),
            Self::GraftPrefixBytes {
                slot,
                at,
                was_at,
                positions,
                bytes,
            } => Writer::tag(16)
                .u32(*slot)
                .u64(*at)
                .u64(*was_at)
                .u64(*positions)
                .bytes(bytes),
        };
        writer.0
    }

    /// **A word read back**: every field present, every list within its bound, nothing after it.
    ///
    /// # Errors
    ///
    /// A word this build does not read, by name.
    pub fn decode(bytes: &[u8]) -> io::Result<Self> {
        let mut reader = Reader { bytes, at: 0 };
        let word = match reader.u8()? {
            1 => Self::ReserveSeat {
                slot: reader.u32()?,
                positions: reader.u64()?,
                waiting: match reader.u32()? {
                    waiting if waiting <= SeatContextRepr::MOST_WAITING => waiting,
                    _ => {
                        return Err(malformed(
                            "a seat beside more waiting requests than a word tells",
                        ));
                    }
                },
            },
            2 => Self::ReleaseSeat {
                slot: reader.u32()?,
            },
            3 => Self::TruncateSeat {
                slot: reader.u32()?,
                positions: reader.u64()?,
            },
            4 => {
                let slot = reader.u32()?;
                let first_position = reader.u64()?;
                let decide_next_token = reader.bool()?;
                Self::Prefill {
                    slot,
                    tokens: reader.tokens()?,
                    first_position,
                    decide_next_token,
                }
            }
            5 => Self::Decode {
                slot: reader.u32()?,
                token: reader.u32()?,
                position: reader.u64()?,
            },
            6 => {
                let count = reader.count(MAX_WORD_RUNS)?;
                let steps = (0..count)
                    .map(|_| Ok((reader.u32()?, reader.u32()?, reader.u64()?)))
                    .collect::<io::Result<Vec<_>>>()?;
                Self::DecodeBatched { steps }
            }
            7 => Self::Verify { run: reader.run()? },
            8 => Self::CommitVerified {
                slot: reader.u32()?,
                kept: reader.u64()?,
            },
            9 => Self::Draft {
                slot: reader.u32()?,
                last_token: reader.u32()?,
                limit: reader.u64()?,
            },
            10 => {
                let count = reader.count(MAX_WORD_RUNS)?;
                let runs = (0..count)
                    .map(|_| reader.run())
                    .collect::<io::Result<Vec<_>>>()?;
                Self::PrepareVerifyBatch { runs }
            }
            11 => Self::ParkPrefix {
                slot: reader.u32()?,
                positions: reader.u64()?,
                handle: reader.u64()?,
            },
            12 => Self::UnparkPrefix {
                slot: reader.u32()?,
                handle: reader.u64()?,
            },
            13 => Self::DropParkedPrefix {
                handle: reader.u64()?,
            },
            14 => Self::AdmitParkedPrefix {
                handle: reader.u64()?,
                positions: reader.u64()?,
                bytes: reader.bytes()?,
            },
            15 => Self::RestorePrefixBytes {
                slot: reader.u32()?,
                positions: reader.u64()?,
                bytes: reader.bytes()?,
            },
            16 => Self::GraftPrefixBytes {
                slot: reader.u32()?,
                at: reader.u64()?,
                was_at: reader.u64()?,
                positions: reader.u64()?,
                bytes: reader.bytes()?,
            },
            _ => return Err(malformed("a word of a kind this build does not read")),
        };
        if reader.at != bytes.len() {
            return Err(malformed("a word with bytes after it"));
        }
        Ok(word)
    }

    /// **Holds the word to the codec's bounds** (review L4), before it is stated: a word a follower
    /// would refuse to read is refused here instead.
    ///
    /// # Errors
    ///
    /// A list or bytes past their bound, by name.
    pub fn admit(&self) -> io::Result<()> {
        let tokens = |tokens: &[u32]| tokens.len() <= MAX_WORD_TOKENS;
        let fits = match self {
            Self::ReserveSeat { waiting, .. } => *waiting <= SeatContextRepr::MOST_WAITING,
            Self::Prefill { tokens: held, .. } => tokens(held),
            Self::DecodeBatched { steps } => steps.len() <= MAX_WORD_RUNS,
            Self::Verify { run } => tokens(&run.2),
            Self::PrepareVerifyBatch { runs } => {
                runs.len() <= MAX_WORD_RUNS && runs.iter().all(|run| tokens(&run.2))
            }
            Self::AdmitParkedPrefix { bytes, .. }
            | Self::RestorePrefixBytes { bytes, .. }
            | Self::GraftPrefixBytes { bytes, .. } => bytes.len() <= MAX_WORD_BYTES,
            _ => true,
        };
        if fits {
            Ok(())
        } else {
            Err(malformed(
                "a word past the bounds a member reads a stated word to",
            ))
        }
    }

    /// **Runs the word on `executor`**, as the leader's executor ran it; the answer is dropped.
    ///
    /// # Errors
    ///
    /// The executor's own refusal of the word.
    pub fn apply(&self, executor: &mut dyn ModelStepExecutor) -> ServingResult<()> {
        let slot = RequestSlotId::new;
        let width = |value: u64| usize::try_from(value).unwrap_or(usize::MAX);
        let run = |(seat, position, tokens): &(u32, u64, Vec<u32>)| DraftRun {
            slot: slot(*seat),
            position: *position,
            tokens: tokens.clone(),
        };
        match self {
            Self::ReserveSeat {
                slot: seat,
                positions,
                waiting,
            } => executor
                .reserve_seat_beside(slot(*seat), width(*positions), *waiting as usize)
                .map(drop),
            Self::ReleaseSeat { slot: seat } => executor.release_seat(slot(*seat)),
            Self::TruncateSeat {
                slot: seat,
                positions,
            } => executor.truncate_seat(slot(*seat), width(*positions)),
            Self::Prefill {
                slot: seat,
                tokens,
                first_position,
                decide_next_token,
            } => executor
                .prefill(slot(*seat), tokens, *first_position, *decide_next_token)
                .map(drop),
            Self::Decode {
                slot: seat,
                token,
                position,
            } => executor.decode(slot(*seat), *token, *position).map(drop),
            Self::DecodeBatched { steps } => {
                let steps: Vec<BatchedStep> = steps
                    .iter()
                    .map(|(seat, token, position)| BatchedStep {
                        slot: slot(*seat),
                        token: *token,
                        position: *position,
                    })
                    .collect();
                executor.decode_batched(&steps).map(drop)
            }
            Self::Verify { run: stated } => executor.verify_run(&run(stated)).map(drop),
            Self::CommitVerified { slot: seat, kept } => {
                executor.commit_verified(slot(*seat), *kept)
            }
            Self::Draft {
                slot: seat,
                last_token,
                limit,
            } => executor
                .draft(slot(*seat), *last_token, width(*limit))
                .map(drop),
            Self::PrepareVerifyBatch { runs } => {
                let runs: Vec<DraftRun> = runs.iter().map(run).collect();
                executor.prepare_verify_batch(&runs).map(drop)
            }
            Self::ParkPrefix {
                slot: seat,
                positions,
                handle,
            } => executor
                .park_prefix(slot(*seat), width(*positions), *handle)
                .map(drop),
            Self::UnparkPrefix { slot: seat, handle } => {
                executor.unpark_prefix(slot(*seat), *handle).map(drop)
            }
            Self::DropParkedPrefix { handle } => {
                // (a member's answer is its own: the leader's record follows the leader's word; only a lost device is
                // the member's refusal, which breaks the group)
                crate::execute::lost_only(executor.drop_parked_prefix(*handle)).map(drop)
            }
            Self::AdmitParkedPrefix {
                handle,
                positions,
                bytes,
            } => executor
                .admit_parked_prefix(*handle, width(*positions), bytes)
                .map(drop),
            Self::RestorePrefixBytes {
                slot: seat,
                positions,
                bytes,
            } => executor
                .restore_prefix_bytes(slot(*seat), width(*positions), bytes)
                .map(drop),
            Self::GraftPrefixBytes {
                slot: seat,
                at,
                was_at,
                positions,
                bytes,
            } => executor
                .graft_prefix_bytes(
                    slot(*seat),
                    width(*at),
                    width(*was_at),
                    width(*positions),
                    bytes,
                )
                .map(drop),
        }
    }
}

/// **Where the leading member states its words**: every other member's host.
pub trait WordSink {
    /// States one word to every other member, in order.
    ///
    /// # Errors
    ///
    /// A connection that cannot carry it: the group is broken.
    fn state(&self, word: &[u8]) -> io::Result<()>;

    /// **Breaks the group** (review H1, M1): every connection to the other members shut, so every
    /// member's link ends and its model is fenced, and every later word refused. Asked when a word
    /// that was stated could not be run alike here, or could not be stated whole.
    fn break_group(&self, cause: &str);
}

/// **A leader-only fault a test injects** (`<word>[,nobreak]`, review H1; no serving mode sets one): the
/// leader's word numbered `word` (counted from one) is stated to the others and then not run here,
/// as a word that fails before its meeting would; with `nobreak` the group is not broken for it, so
/// what the meeting's word stamps do on their own is seen. Never a serving mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemberFault {
    pub word: u64,
    pub breaks: bool,
}

impl MemberFault {
    /// `<word>[,nobreak]`.
    ///
    /// # Errors
    ///
    /// Anything else, by name.
    pub fn parse(value: &str) -> io::Result<Self> {
        let refused = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a member fault `{value}`: `<word>[,nobreak]`, the word counted from one"),
            )
        };
        let (word, rest) = value.trim().split_once(',').unwrap_or((value.trim(), ""));
        let word: u64 = word.trim().parse().map_err(|_| refused())?;
        let breaks = match rest.trim() {
            "" => true,
            "nobreak" => false,
            _ => return Err(refused()),
        };
        if word == 0 {
            return Err(refused());
        }
        Ok(Self { word, breaks })
    }
}

/// **The leading member's executor** (ADR-0049 slice S24-13b): `inner`, whose every word that
/// changes a seat or runs a pass is stated to the other members' hosts before it runs; every read
/// answered by `inner` alone.
pub struct MirroredExecutor<E> {
    inner: E,
    sink: Box<dyn WordSink>,
    stated: u64,
    /// Set once the group is broken: every later word refused.
    broken: Option<String>,
    fault: Option<MemberFault>,
}

impl<E: std::fmt::Debug> std::fmt::Debug for MirroredExecutor<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MirroredExecutor")
            .field("inner", &self.inner)
            .field("stated", &self.stated)
            .finish_non_exhaustive()
    }
}

impl<E> MirroredExecutor<E> {
    /// `inner`, its words stated to `sink` first.
    pub fn new(inner: E, sink: Box<dyn WordSink>) -> Self {
        Self {
            inner,
            sink,
            stated: 0,
            broken: None,
            fault: None,
        }
    }

    /// `self`, with the diagnostic leader-only `fault` ([`MemberFault`]).
    #[must_use]
    pub fn with_fault(mut self, fault: Option<MemberFault>) -> Self {
        self.fault = fault;
        self
    }

    /// The words stated so far.
    #[must_use]
    pub const fn stated(&self) -> u64 {
        self.stated
    }

    /// **Breaks the group for `cause`**, once: the sink shuts every connection and every later word
    /// is refused.
    fn break_group(&mut self, cause: String) {
        if self.broken.is_none() {
            self.sink.break_group(&cause);
            self.broken = Some(cause);
        }
    }

    fn refusal(reason: String) -> ServingRefusal {
        ServingRefusal::ExecutorRefused {
            subject: "a word of a tensor group across processes",
            reason,
        }
    }

    /// **States `word`, then runs it on the inner executor** (review H1, M1): a word past the
    /// codec's bounds is refused before it is stated; a word that cannot be stated whole breaks
    /// the group and is not run; a stated word the inner executor then refuses breaks the group —
    /// the others may be running it at a meeting this member will never reach, and this member's
    /// next word of the same width must not meet their orphaned pass.
    fn run<T>(
        &mut self,
        word: &MirroredWord,
        act: impl FnOnce(&mut E) -> ServingResult<T>,
    ) -> ServingResult<T> {
        if let Some(cause) = self.broken.as_ref() {
            // A fenced group is a failure of the deployment, not of the request (TF-P02-113).
            return Err(ServingRefusal::DeviceLost {
                subject: "a word of a tensor group across processes",
                reason: format!("the group across processes is broken: {cause}"),
            });
        }
        word.admit()
            .map_err(|error| Self::refusal(error.to_string()))?;
        if let Err(error) = self.sink.state(&word.encode()) {
            let cause = format!("the other members could not be told a word: {error}");
            self.break_group(cause.clone());
            return Err(Self::refusal(cause));
        }
        self.stated = self.stated.saturating_add(1);
        let answer = match self.fault {
            Some(fault) if fault.word == self.stated => {
                let cause = format!(
                    "an injected leader-only fault at word {} (a test fault)",
                    fault.word
                );
                if !fault.breaks {
                    return Err(Self::refusal(cause));
                }
                Err(Self::refusal(cause))
            }
            _ => act(&mut self.inner),
        };
        if let Err(refusal) = &answer {
            self.break_group(format!(
                "a word stated to the other members failed here: {refusal}"
            ));
        }
        answer
    }
}

/// A run as it crosses.
fn stated_run(run: &DraftRun) -> (u32, u64, Vec<u32>) {
    (run.slot.get(), run.position, run.tokens.clone())
}

// **`busy_has_no_effect` and `verify_abandoned` are forwarded together or not at all**, and here not at all (the review of
// 18293af49): a member's `BUSY` stays uncertain (`backend::busy_has_no_effect` answers false across processes), so no step
// of a member is ever closed as one that committed nothing and no verify is ever given up before its first step. Forwarding
// the first alone would let the flow close such a step while the inner executor kept its note of a seat committed ahead.
//
// **`verify_short`, `draft_was_busy` and `drafter_seat_room` are not forwarded either** (a member's draft word answering
// `BUSY` gives the drafter up for the request, as its `BUSY` is uncertain there) (the review of d62617c82): a member's verify round
// refused for want of records is then cut as lanes are (a run a refusal, the seats' own verifies after it), and a member's
// request asks no room for a ring. Slower in that case, never another token; forwarded with the members' records road.
// Nor are `take_verify_refused_seat` and `take_verify_blocks_short`: a member's round refused for a seat promised undrafted, or
// for the blocks of long copies, steps plain and is offered again.
impl<E: ModelStepExecutor> ModelStepExecutor for MirroredExecutor<E> {
    fn declarations(&self) -> &BackendDeclarations {
        self.inner.declarations()
    }

    fn park_prefix(
        &mut self,
        slot: RequestSlotId,
        positions: usize,
        handle: u64,
    ) -> ServingResult<bool> {
        self.run(
            &MirroredWord::ParkPrefix {
                slot: slot.get(),
                positions: positions as u64,
                handle,
            },
            |inner| inner.park_prefix(slot, positions, handle),
        )
    }

    fn last_park_short_of_room(&self) -> bool {
        self.inner.last_park_short_of_room()
    }

    fn last_unpark_waits(&self) -> Option<crate::execute::UnparkWait> {
        self.inner.last_unpark_waits()
    }

    fn runs_ahead(&self) -> bool {
        self.inner.runs_ahead()
    }

    fn unpark_prefix(&mut self, slot: RequestSlotId, handle: u64) -> ServingResult<Option<usize>> {
        self.run(
            &MirroredWord::UnparkPrefix {
                slot: slot.get(),
                handle,
            },
            |inner| inner.unpark_prefix(slot, handle),
        )
    }

    fn drop_parked_prefix(&mut self, handle: u64) -> ServingResult<bool> {
        // a drop that cannot be told is not made either (review M1): the members' tiers stay alike, and the refusal is
        // the caller's (its record stays)
        self.run(&MirroredWord::DropParkedPrefix { handle }, |inner| {
            inner.drop_parked_prefix(handle)
        })
    }

    fn seats_rewind(&self) -> bool {
        self.inner.seats_rewind()
    }

    fn seats_stand_only_at_their_end(&self) -> bool {
        self.inner.seats_stand_only_at_their_end()
    }

    fn set_pass_rules(&mut self, rules: &crate::concurrent::BackendRules) {
        self.inner.set_pass_rules(rules);
    }

    fn set_prompt_word_rows(&mut self, rows: usize) {
        self.inner.set_prompt_word_rows(rows);
    }

    fn seat_prompt_word(&self, slot: RequestSlotId) -> Option<usize> {
        self.inner.seat_prompt_word(slot)
    }

    fn truncate_seat(&mut self, slot: RequestSlotId, positions: usize) -> ServingResult<()> {
        self.run(
            &MirroredWord::TruncateSeat {
                slot: slot.get(),
                positions: positions as u64,
            },
            |inner| inner.truncate_seat(slot, positions),
        )
    }

    fn reserve_seat(
        &mut self,
        slot: RequestSlotId,
        positions: usize,
    ) -> ServingResult<Option<(usize, usize)>> {
        self.reserve_seat_beside(slot, positions, 0)
    }

    fn reserve_seat_beside(
        &mut self,
        slot: RequestSlotId,
        positions: usize,
        waiting: usize,
    ) -> ServingResult<Option<(usize, usize)>> {
        // (every member is asked beside the same requests, so one that is short is short on all before any gives)
        self.run(
            &MirroredWord::ReserveSeat {
                slot: slot.get(),
                positions: positions as u64,
                waiting: u32::try_from(waiting).unwrap_or(u32::MAX),
            },
            |inner| inner.reserve_seat_beside(slot, positions, waiting),
        )
    }

    fn release_seat(&mut self, slot: RequestSlotId) -> ServingResult<()> {
        self.run(&MirroredWord::ReleaseSeat { slot: slot.get() }, |inner| {
            inner.release_seat(slot)
        })
    }

    fn held_blocks(&self, slot: RequestSlotId) -> usize {
        self.inner.held_blocks(slot)
    }

    fn pool_blocks(&self) -> Option<usize> {
        self.inner.pool_blocks()
    }

    fn read_parked_prefix(
        &self,
        handle: u64,
        positions: usize,
    ) -> ServingResult<Option<(usize, Vec<u8>)>> {
        self.inner.read_parked_prefix(handle, positions)
    }

    fn admit_parked_prefix(
        &mut self,
        handle: u64,
        positions: usize,
        bytes: &[u8],
    ) -> ServingResult<bool> {
        self.run(
            &MirroredWord::AdmitParkedPrefix {
                handle,
                positions: positions as u64,
                bytes: bytes.to_vec(),
            },
            |inner| inner.admit_parked_prefix(handle, positions, bytes),
        )
    }

    fn restore_prefix_bytes(
        &mut self,
        slot: RequestSlotId,
        positions: usize,
        bytes: &[u8],
    ) -> ServingResult<bool> {
        self.run(
            &MirroredWord::RestorePrefixBytes {
                slot: slot.get(),
                positions: positions as u64,
                bytes: bytes.to_vec(),
            },
            |inner| inner.restore_prefix_bytes(slot, positions, bytes),
        )
    }

    // **What the inner executor holds for a seat is read through; nothing unstated changes it.** The three reads
    // decide what this host does next (a seat holding a prepared step drafts nothing; a request that ends with
    // anything un-taken for its seat releases the seat), and what follows is a stated word (the release, which every
    // follower runs). `take_ahead` hands nothing back and `open_request` does nothing: either would change the
    // leader's executor alone (a commit, a dropped entry), and the followers, which run only stated words, would
    // stand elsewhere (the review of 7413bc621: a whole-group fence). A member's entries end at the stated release.
    fn holds_prepared_pick(&self, slot: RequestSlotId) -> bool {
        self.inner.holds_prepared_pick(slot)
    }

    fn holds_prepared_step(&self, slot: RequestSlotId) -> bool {
        self.inner.holds_prepared_step(slot)
    }

    fn open_request(&mut self, _slot: RequestSlotId, _drafts: bool) {}

    fn stands_ahead(&self, slot: RequestSlotId) -> bool {
        self.inner.stands_ahead(slot)
    }

    fn stands_ahead_why(&self, slot: RequestSlotId) -> &'static str {
        self.inner.stands_ahead_why(slot)
    }

    fn take_ahead(&mut self, _slot: RequestSlotId) -> Option<BatchedStep> {
        None
    }

    fn decode_batched(&mut self, steps: &[BatchedStep]) -> ServingResult<usize> {
        self.run(
            &MirroredWord::DecodeBatched {
                steps: steps
                    .iter()
                    .map(|step| (step.slot.get(), step.token, step.position))
                    .collect(),
            },
            |inner| inner.decode_batched(steps),
        )
    }

    fn verifies_rows(&self) -> bool {
        self.inner.verifies_rows()
    }

    fn verify_row_cost(&self, seats: usize) -> Option<f64> {
        self.inner.verify_row_cost(seats)
    }

    fn verify_fixed_cost(&self, seats: usize) -> f64 {
        self.inner.verify_fixed_cost(seats)
    }

    fn round_probe_due(&self) -> bool {
        self.inner.round_probe_due()
    }

    fn note_probe_held(&self) {
        self.inner.note_probe_held();
    }

    fn price_round_due(&self) -> bool {
        self.inner.price_round_due()
    }

    fn lone_round_costs(&self) -> Option<[f64; tenta_schedule::planner::PRICED_DRAFTS]> {
        self.inner.lone_round_costs()
    }

    fn verify_lanes(&self) -> Option<usize> {
        self.inner.verify_lanes()
    }

    // **the drafter's break-even is read through** (the review of cda89ea68, Medium 3): the gate holds a seat undrafted
    // past it on a group across processes as on every other road; holding a seat is the leader's alone (its drafts and
    // verifies are stated words), and `stop_drafting`, `resume_drafting`, `let_go_drafting` and `hold_drafting` are not forwarded, as
    // `open_request` is not (the members' drafters let a seat go by their idle rule)
    fn draft_break_even(&self) -> Option<tenta_schedule::planner::DraftBreakEven> {
        self.inner.draft_break_even()
    }

    fn verify_run_rows(&self) -> Option<usize> {
        self.inner.verify_run_rows()
    }

    fn draft_pass_a_token(&self) -> bool {
        self.inner.draft_pass_a_token()
    }

    fn drafter_ends_drafts(&self) -> bool {
        self.inner.drafter_ends_drafts()
    }

    fn verify_run(&mut self, run: &DraftRun) -> ServingResult<Vec<Vec<f32>>> {
        self.run(
            &MirroredWord::Verify {
                run: stated_run(run),
            },
            |inner| inner.verify_run(run),
        )
    }

    fn commit_verified(&mut self, slot: RequestSlotId, kept: u64) -> ServingResult<()> {
        self.run(
            &MirroredWord::CommitVerified {
                slot: slot.get(),
                kept,
            },
            |inner| inner.commit_verified(slot, kept),
        )
    }

    fn drafts(&self) -> bool {
        self.inner.drafts()
    }

    fn draft(
        &mut self,
        slot: RequestSlotId,
        last_token: u32,
        limit: usize,
    ) -> ServingResult<Vec<u32>> {
        self.run(
            &MirroredWord::Draft {
                slot: slot.get(),
                last_token,
                limit: limit as u64,
            },
            |inner| inner.draft(slot, last_token, limit),
        )
    }

    fn prepare_verify_batch(&mut self, runs: &[DraftRun]) -> ServingResult<usize> {
        self.run(
            &MirroredWord::PrepareVerifyBatch {
                runs: runs.iter().map(stated_run).collect(),
            },
            |inner| inner.prepare_verify_batch(runs),
        )
    }

    fn encode(
        &mut self,
        _slot: RequestSlotId,
        _inputs: &[tenta_device::plugin::repr::EncodeInput<'_>],
        _outputs: &mut [&mut [f32]],
    ) -> ServingResult<u64> {
        // **No encode crosses members**: a spanned model refuses the encode word, and a word the
        // leader alone ran would leave the members' words apart
        Err(ServingRefusal::ExecutorRefused {
            subject: "a non-generating forward pass",
            reason: "a tensor group across processes runs no encode word".to_owned(),
        })
    }

    fn graft_prefix_bytes(
        &mut self,
        slot: RequestSlotId,
        at: usize,
        was_at: usize,
        positions: usize,
        bytes: &[u8],
    ) -> ServingResult<bool> {
        self.run(
            &MirroredWord::GraftPrefixBytes {
                slot: slot.get(),
                at: at as u64,
                was_at: was_at as u64,
                positions: positions as u64,
                bytes: bytes.to_vec(),
            },
            |inner| inner.graft_prefix_bytes(slot, at, was_at, positions, bytes),
        )
    }

    fn parked_prefix_capacity(&self) -> usize {
        self.inner.parked_prefix_capacity()
    }

    fn kv_pool_figures(&self) -> Option<(u64, u64)> {
        self.inner.kv_pool_figures()
    }

    fn parked_prefix_bytes(&self) -> usize {
        self.inner.parked_prefix_bytes()
    }

    fn minimum_prefill_chunk(&self) -> usize {
        self.inner.minimum_prefill_chunk()
    }

    fn prefix_bytes(&self, positions: usize) -> usize {
        self.inner.prefix_bytes(positions)
    }

    fn vocabulary(&self) -> u32 {
        self.inner.vocabulary()
    }

    fn versions(&self) -> PinnedVersions {
        self.inner.versions()
    }

    fn prefill(
        &mut self,
        slot: RequestSlotId,
        tokens: &[u32],
        first_position: u64,
        decide_next_token: bool,
    ) -> ServingResult<Option<Vec<f32>>> {
        self.run(
            &MirroredWord::Prefill {
                slot: slot.get(),
                tokens: tokens.to_vec(),
                first_position,
                decide_next_token,
            },
            |inner| inner.prefill(slot, tokens, first_position, decide_next_token),
        )
    }

    fn decode(
        &mut self,
        slot: RequestSlotId,
        token: u32,
        position: u64,
    ) -> ServingResult<Vec<f32>> {
        self.run(
            &MirroredWord::Decode {
                slot: slot.get(),
                token,
                position,
            },
            |inner| inner.decode(slot, token, position),
        )
    }

    fn recycle_row(&mut self, row: Vec<f32>) {
        self.inner.recycle_row(row);
    }

    fn token_bytes(&self, token: u32) -> ServingResult<Vec<u8>> {
        self.inner.token_bytes(token)
    }

    fn is_end_of_sequence(&self, token: u32) -> bool {
        self.inner.is_end_of_sequence(token)
    }

    fn last_device_occupancy(&self) -> Option<Duration> {
        self.inner.last_device_occupancy()
    }

    fn attested_device(&self) -> Option<DeviceAttestation> {
        self.inner.attested_device()
    }
}

/// **What a following member ran**: the words it was stated, those its executor refused, and the
/// first refusal.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FollowReport {
    pub words: u64,
    pub refused: u64,
    pub first_refusal: Option<String>,
}

/// **Follows the leading member** (ADR-0049 slice S24-13b): every stated word, read back and run on
/// `executor` in the order it was stated, until the leader's connection ends — or until the first
/// word the executor refuses (review M2): a follower that could not run a word the leader ran holds
/// another seat or pass than the leader, so it stops there and its host breaks the group, which
/// fences every member at once.
///
/// # Errors
///
/// A stated word this build does not read: the members do not run one build.
pub fn follow(
    executor: &mut dyn ModelStepExecutor,
    words: impl IntoIterator<Item = Vec<u8>>,
) -> io::Result<FollowReport> {
    let mut report = FollowReport::default();
    for bytes in words {
        let word = MirroredWord::decode(&bytes)?;
        report.words = report.words.saturating_add(1);
        if let Err(refusal) = word.apply(executor) {
            report.refused = 1;
            report.first_refusal = Some(refusal.to_string());
            break;
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Every word kind, once.
    fn every_word() -> Vec<MirroredWord> {
        vec![
            MirroredWord::ReserveSeat {
                slot: 1,
                positions: 4096,
                waiting: 3,
            },
            MirroredWord::ReleaseSeat { slot: 2 },
            MirroredWord::TruncateSeat {
                slot: 3,
                positions: 17,
            },
            MirroredWord::Prefill {
                slot: 0,
                tokens: vec![1, 2, 3, 151_643],
                first_position: 256,
                decide_next_token: true,
            },
            MirroredWord::Decode {
                slot: 0,
                token: 9,
                position: 300,
            },
            MirroredWord::DecodeBatched {
                steps: vec![(0, 5, 10), (1, 6, 11)],
            },
            MirroredWord::Verify {
                run: (0, 301, vec![7, 8, 9]),
            },
            MirroredWord::CommitVerified { slot: 0, kept: 2 },
            MirroredWord::Draft {
                slot: 0,
                last_token: 9,
                limit: 16,
            },
            MirroredWord::PrepareVerifyBatch {
                runs: vec![(0, 1, vec![1]), (3, 4, vec![5, 6])],
            },
            MirroredWord::ParkPrefix {
                slot: 1,
                positions: 2,
                handle: 3,
            },
            MirroredWord::UnparkPrefix { slot: 1, handle: 3 },
            MirroredWord::DropParkedPrefix { handle: 3 },
            MirroredWord::AdmitParkedPrefix {
                handle: 4,
                positions: 5,
                bytes: vec![1, 2, 3],
            },
            MirroredWord::RestorePrefixBytes {
                slot: 1,
                positions: 6,
                bytes: vec![],
            },
            MirroredWord::GraftPrefixBytes {
                slot: 1,
                at: 7,
                was_at: 8,
                positions: 9,
                bytes: vec![0xff; 5],
            },
        ]
    }

    /// **Every word crosses whole, and a word this build does not read is refused** — a short one,
    /// one with bytes after it, an unknown kind, a flag that is neither, a list past its bound or
    /// past its bytes — before anything is cut for it.
    #[test]
    fn every_word_crosses_whole_and_a_malformed_one_is_refused() {
        for word in every_word() {
            let bytes = word.encode();
            assert_eq!(MirroredWord::decode(&bytes).expect("read back"), word);
            assert!(
                MirroredWord::decode(&bytes[..bytes.len() - 1]).is_err(),
                "{word:?}"
            );
            let mut long = bytes.clone();
            long.push(0);
            assert!(MirroredWord::decode(&long).is_err(), "{word:?}");
        }
        assert!(MirroredWord::decode(&[0]).is_err());
        assert!(MirroredWord::decode(&[17]).is_err());
        assert!(MirroredWord::decode(&[]).is_err());
        let mut flag = MirroredWord::Prefill {
            slot: 0,
            tokens: vec![],
            first_position: 0,
            decide_next_token: false,
        }
        .encode();
        flag[13] = 2;
        assert!(MirroredWord::decode(&flag).is_err());
        // a list that claims more tokens than its bytes, or than its bound
        let mut claims = Writer::tag(7).u32(0).u64(0).u64(1 << 20).0;
        claims.extend_from_slice(&[0; 8]);
        assert!(MirroredWord::decode(&claims).is_err());
        let past = Writer::tag(6).u64((MAX_WORD_RUNS + 1) as u64).0;
        assert!(MirroredWord::decode(&past).is_err());
        // a count of waiting requests past the seat's own bound is refused on both sides, never cut to it
        for (waiting, crosses) in [
            (SeatContextRepr::MOST_WAITING, true),
            (SeatContextRepr::MOST_WAITING + 1, false),
        ] {
            let word = MirroredWord::ReserveSeat {
                slot: 1,
                positions: 64,
                waiting,
            };
            assert_eq!(word.admit().is_ok(), crosses);
            assert_eq!(MirroredWord::decode(&word.encode()).is_ok(), crosses);
        }
    }

    /// The declarations of a one-seat test executor (`tests::ScriptedSteps`').
    fn declarations() -> BackendDeclarations {
        let recovery = tenta_executor::recovery::AttemptRecoveryCapabilities::declare(
            vec![
                tenta_executor::recovery::AttemptRecoveryOperationCapability::new(
                    tenta_executor::recovery::BackendOperationKind::Submit,
                    tenta_executor::recovery::AttemptRecoveryLevel::None,
                    None,
                    None,
                ),
            ],
            tenta_executor::identity::BackendIncarnationId::new(1).expect("an incarnation"),
            tenta_executor::identity::AttemptRecoveryDomainId::new(1).expect("a domain"),
            Vec::new(),
            Duration::from_secs(1),
        )
        .expect("a recovery declaration");
        BackendDeclarations {
            recovery,
            concurrency: tenta_device::concurrency::ExecutionConcurrencyCapabilities::serial(),
            isolation: tenta_device::isolation::ExecutionIsolationCapabilities::single_context(),
            batch_mutation: tenta_device::concurrency::BatchMutationCapabilities {
                safe_points: vec![
                    tenta_device::concurrency::BatchMutationSafePoint::CommittedSafePoint,
                ],
                active_mask: false,
                slot_remap: false,
                slot_permutation: false,
                compaction: tenta_device::concurrency::CompactionMode::None,
                max_changes_per_step: 0,
                state_move: tenta_device::concurrency::StateMoveSemantics::RemapOnly,
                deterministic_mutation: true,
            },
        }
    }

    /// An executor that records the words it ran.
    #[derive(Debug)]
    struct Recording {
        declarations: BackendDeclarations,
        ran: Rc<RefCell<Vec<String>>>,
        /// The step a batch prepared for a seat and its request has not taken, where the test set one.
        prepared: Option<BatchedStep>,
        /// The slots a request was opened on.
        opened: Vec<(u32, bool)>,
        /// Where the drafter's drafts stop paying, where the test set one.
        break_even: Option<tenta_schedule::planner::DraftBreakEven>,
    }

    impl Recording {
        fn new() -> (Self, Rc<RefCell<Vec<String>>>) {
            let ran = Rc::new(RefCell::new(Vec::new()));
            (
                Self {
                    declarations: declarations(),
                    ran: Rc::clone(&ran),
                    prepared: None,
                    opened: Vec::new(),
                    break_even: None,
                },
                ran,
            )
        }
        fn note(&self, word: String) {
            self.ran.borrow_mut().push(word);
        }
    }

    impl ModelStepExecutor for Recording {
        fn declarations(&self) -> &BackendDeclarations {
            &self.declarations
        }
        fn holds_prepared_pick(&self, slot: RequestSlotId) -> bool {
            self.prepared.is_some_and(|step| step.slot == slot)
        }
        fn holds_prepared_step(&self, slot: RequestSlotId) -> bool {
            self.holds_prepared_pick(slot)
        }
        fn open_request(&mut self, slot: RequestSlotId, drafts: bool) {
            self.opened.push((slot.get(), drafts));
        }
        fn stands_ahead(&self, slot: RequestSlotId) -> bool {
            self.holds_prepared_pick(slot)
        }
        fn take_ahead(&mut self, slot: RequestSlotId) -> Option<BatchedStep> {
            self.prepared.take_if(|step| step.slot == slot)
        }
        fn draft_break_even(&self) -> Option<tenta_schedule::planner::DraftBreakEven> {
            self.break_even
        }
        fn reserve_seat(
            &mut self,
            slot: RequestSlotId,
            positions: usize,
        ) -> ServingResult<Option<(usize, usize)>> {
            self.note(format!("reserve {slot} {positions}"));
            Ok(Some((1, 2)))
        }
        fn truncate_seat(&mut self, slot: RequestSlotId, positions: usize) -> ServingResult<()> {
            self.note(format!("truncate {slot} {positions}"));
            Ok(())
        }
        fn release_seat(&mut self, slot: RequestSlotId) -> ServingResult<()> {
            self.note(format!("release {slot}"));
            Ok(())
        }
        fn decode_batched(&mut self, steps: &[BatchedStep]) -> ServingResult<usize> {
            self.note(format!("batched {}", steps.len()));
            Ok(steps.len())
        }
        fn verify_run(&mut self, run: &DraftRun) -> ServingResult<Vec<Vec<f32>>> {
            self.note(format!("verify {} {:?}", run.slot, run.tokens));
            Ok(vec![vec![0.0; 4]; run.tokens.len()])
        }
        fn commit_verified(&mut self, slot: RequestSlotId, kept: u64) -> ServingResult<()> {
            self.note(format!("commit {slot} {kept}"));
            Ok(())
        }
        fn draft(
            &mut self,
            slot: RequestSlotId,
            last_token: u32,
            limit: usize,
        ) -> ServingResult<Vec<u32>> {
            self.note(format!("draft {slot} {last_token} {limit}"));
            Ok(vec![1, 2])
        }
        fn prepare_verify_batch(&mut self, runs: &[DraftRun]) -> ServingResult<usize> {
            self.note(format!("prepare {}", runs.len()));
            Ok(runs.len())
        }
        fn vocabulary(&self) -> u32 {
            4
        }
        fn versions(&self) -> PinnedVersions {
            crate::fixture::versions()
        }
        fn prefill(
            &mut self,
            slot: RequestSlotId,
            tokens: &[u32],
            first_position: u64,
            decide_next_token: bool,
        ) -> ServingResult<Option<Vec<f32>>> {
            self.note(format!(
                "prefill {slot} {tokens:?} {first_position} {decide_next_token}"
            ));
            Ok(decide_next_token.then(|| vec![0.0; 4]))
        }
        fn decode(
            &mut self,
            slot: RequestSlotId,
            token: u32,
            position: u64,
        ) -> ServingResult<Vec<f32>> {
            self.note(format!("decode {slot} {token} {position}"));
            if token == 666 {
                return Err(ServingRefusal::ExecutorRefused {
                    subject: "a test",
                    reason: "refused".to_owned(),
                });
            }
            Ok(vec![0.0; 4])
        }
        fn token_bytes(&self, _token: u32) -> ServingResult<Vec<u8>> {
            Ok(Vec::new())
        }
        fn is_end_of_sequence(&self, _token: u32) -> bool {
            false
        }
        fn last_device_occupancy(&self) -> Option<Duration> {
            None
        }
        fn drop_parked_prefix(&mut self, handle: u64) -> ServingResult<bool> {
            self.note(format!("drop {handle}"));
            match handle {
                LOST_DROP => Err(ServingRefusal::DeviceLost {
                    subject: "a test",
                    reason: "lost".to_owned(),
                }),
                REFUSED_DROP => Err(ServingRefusal::ExecutorRefused {
                    subject: "a test",
                    reason: "refused".to_owned(),
                }),
                _ => Ok(false),
            }
        }
    }

    /// The handle whose drop [`Recording`] answers with a lost device.
    const LOST_DROP: u64 = 13;
    /// The handle whose drop [`Recording`] refuses for an ordinary reason.
    const REFUSED_DROP: u64 = 14;

    /// A list both ends of a test hold.
    type Shared<T> = Rc<RefCell<Vec<T>>>;

    /// A sink into a list, or one that cannot state anything; it records every break.
    struct Listed {
        stated: Rc<RefCell<Vec<Vec<u8>>>>,
        down: bool,
        broken: Rc<RefCell<Vec<String>>>,
    }

    impl Listed {
        fn new(down: bool) -> (Self, Shared<Vec<u8>>, Shared<String>) {
            let stated = Rc::new(RefCell::new(Vec::new()));
            let broken = Rc::new(RefCell::new(Vec::new()));
            (
                Self {
                    stated: Rc::clone(&stated),
                    down,
                    broken: Rc::clone(&broken),
                },
                stated,
                broken,
            )
        }
    }

    impl WordSink for Listed {
        fn state(&self, word: &[u8]) -> io::Result<()> {
            if self.down {
                return Err(io::Error::other("the link is down"));
            }
            self.stated.borrow_mut().push(word.to_vec());
            Ok(())
        }

        fn break_group(&self, cause: &str) {
            self.broken.borrow_mut().push(cause.to_owned());
        }
    }

    /// **A follower runs the leader's words, in the leader's order, and reaches the leader's
    /// calls** (ADR-0049 slice S24-13b): every word that changes a seat or runs a pass is stated
    /// before the leader runs it, a read is not, and the follower's executor answers the same calls
    /// in the same order.
    ///
    /// **Mutation caught:** a word stated after it ran (or not at all), or a read stated.
    #[test]
    fn a_follower_runs_the_leaders_words_in_order() {
        let (leading, leader_ran) = Recording::new();
        let (sink, stated, broken) = Listed::new(false);
        let mut leader = MirroredExecutor::new(leading, Box::new(sink));
        let seat = RequestSlotId::new(0);
        leader.reserve_seat(seat, 512).expect("reserved");
        leader
            .prefill(seat, &[1, 2, 3], 0, true)
            .expect("prefilled");
        assert_eq!(leader.held_blocks(seat), 0, "a read");
        leader.draft(seat, 3, 8).expect("drafted");
        leader
            .verify_run(&DraftRun {
                slot: seat,
                position: 3,
                tokens: vec![3, 1, 2],
            })
            .expect("verified");
        leader.commit_verified(seat, 2).expect("committed");
        leader.truncate_seat(seat, 4).expect("truncated");
        leader
            .decode_batched(&[BatchedStep {
                slot: seat,
                token: 4,
                position: 6,
            }])
            .expect("batched");
        leader.decode(seat, 5, 7).expect("decoded");
        leader.release_seat(seat).expect("released");
        assert_eq!(leader.stated(), 9);
        assert!(broken.borrow().is_empty());
        let (mut follower, follower_ran) = Recording::new();
        let report = follow(&mut follower, stated.borrow().clone()).expect("every word read back");
        assert_eq!(report.words, 9);
        assert_eq!(report.refused, 0);
        assert_eq!(*follower_ran.borrow(), *leader_ran.borrow());
        // a follower of another build's word stops by name
        assert!(follow(&mut follower, [vec![99]]).is_err());
    }

    /// **A stated word that fails on the leader breaks the group, and every later word is refused
    /// unstated** (review H1): the others may be running the failed word at a meeting the leader
    /// never reaches, so the leader's next word — here a decode of another seat at the same width —
    /// must never meet their orphaned pass. An injected leader-only fault after a stated word does
    /// the same; with `nobreak` the group is left to the meeting's word stamps.
    ///
    /// **Mutation caught:** a leader that goes on stating and running after a failed stated word.
    #[test]
    fn a_failed_stated_word_breaks_the_group_and_nothing_follows_it() {
        let (leading, ran) = Recording::new();
        let (sink, stated, broken) = Listed::new(false);
        let mut leader = MirroredExecutor::new(leading, Box::new(sink));
        let (seat0, seat1) = (RequestSlotId::new(0), RequestSlotId::new(1));
        assert!(
            leader.decode(seat0, 666, 7).is_err(),
            "the leader's own failure"
        );
        assert_eq!(broken.borrow().len(), 1, "the group broken once");
        let refused = leader.decode(seat1, 5, 7).expect_err("nothing after it");
        assert!(refused.to_string().contains("broken"), "{refused}");
        assert_eq!(stated.borrow().len(), 1, "the later word not stated");
        assert_eq!(ran.borrow().len(), 1, "nor run");
        assert!(
            leader.drop_parked_prefix(3).is_err(),
            "a drop refused alike"
        );
        // an injected fault after the second stated word: stated, not run, the group broken
        let (leading, ran) = Recording::new();
        let (sink, stated, broken) = Listed::new(false);
        let mut faulted = MirroredExecutor::new(leading, Box::new(sink))
            .with_fault(Some(MemberFault::parse("2").expect("a fault")));
        faulted.reserve_seat(seat0, 16).expect("reserved");
        assert!(faulted.decode(seat0, 1, 1).is_err(), "the injected fault");
        assert_eq!(stated.borrow().len(), 2);
        assert_eq!(ran.borrow().len(), 1, "the faulted word did not run here");
        assert_eq!(broken.borrow().len(), 1);
        assert!(faulted.decode(seat1, 1, 1).is_err());
        // `nobreak`: the faulted word refused, the group left whole, the next word stated and run
        let (leading, ran) = Recording::new();
        let (sink, stated, broken) = Listed::new(false);
        let mut unbroken = MirroredExecutor::new(leading, Box::new(sink))
            .with_fault(Some(MemberFault::parse("1,nobreak").expect("a fault")));
        assert!(unbroken.decode(seat0, 1, 1).is_err());
        unbroken
            .decode(seat1, 1, 1)
            .expect("the group left to its stamps");
        assert_eq!((stated.borrow().len(), ran.borrow().len()), (2, 1));
        assert!(broken.borrow().is_empty());
        for wrong in ["0", "x", "2,break", ""] {
            assert!(MemberFault::parse(wrong).is_err(), "{wrong}");
        }
    }

    /// **What the inner executor holds for a seat is read through the member's wrapper, and nothing unstated changes
    /// it** (the reviews of d0f5aad97 and 7413bc621): the prepared step's two predicates and the seat standing ahead
    /// are the inner executor's answers; `take_ahead` hands nothing back and `open_request` does nothing, so the
    /// leader's executor is changed by stated words alone and the followers stand where it stands.
    ///
    /// **Mutation.** Answer a read with a constant: its assertion fails. Forward `take_ahead` or `open_request`: the
    /// inner executor is changed with no word stated, and the last assertions fail.
    #[test]
    fn what_a_seat_holds_is_read_through_the_members_wrapper_and_nothing_unstated_changes_it() {
        let (mut leading, _ran) = Recording::new();
        let (held, other) = (RequestSlotId::new(1), RequestSlotId::new(0));
        let step = BatchedStep {
            slot: held,
            token: 7,
            position: 5,
        };
        leading.prepared = Some(step);
        let (sink, stated, _broken) = Listed::new(false);
        let mut member = MirroredExecutor::new(leading, Box::new(sink));
        assert!(member.holds_prepared_pick(held) && !member.holds_prepared_pick(other));
        assert!(member.holds_prepared_step(held) && !member.holds_prepared_step(other));
        assert!(member.stands_ahead(held) && !member.stands_ahead(other));
        member.open_request(other, true);
        assert!(
            member.inner.opened.is_empty(),
            "an open reached the inner executor unstated"
        );
        assert_eq!(member.take_ahead(held), None);
        assert_eq!(
            member.inner.prepared,
            Some(step),
            "the inner executor's entry was taken with no word stated"
        );
        assert!(
            member.stands_ahead(held),
            "so the seat is still one to release"
        );
        assert!(
            stated.borrow().is_empty(),
            "none of them is a word of the group"
        );
    }

    /// **A member's wrapper answers the inner executor's break-even** (the review of cda89ea68, Medium 3): the gate reads
    /// it to hold a seat undrafted past it, so a group across processes holds seats as one process does; reading it
    /// states no word.
    ///
    /// **Mutation.** The trait's default (`None`) in the wrapper: no seat of a member is ever held, and this fails.
    #[test]
    fn a_members_wrapper_answers_the_drafters_break_even() {
        let (mut leading, _ran) = Recording::new();
        let row = tenta_schedule::planner::DraftBreakEven {
            points: &[(8, 0.70), (12, 0.95)],
            most_drafts: &[],
        };
        leading.break_even = Some(row);
        let (sink, stated, _broken) = Listed::new(false);
        let member = MirroredExecutor::new(leading, Box::new(sink));
        assert_eq!(member.draft_break_even(), Some(row));
        assert!(stated.borrow().is_empty(), "a read stated a word");
    }

    /// **A word that cannot be stated whole breaks the group and is not run; a word past the bounds
    /// is refused before it is stated** (review M1, L4).
    ///
    /// **Mutation caught:** a word run after its statement failed, a later word stated after it, or
    /// an oversized word stated.
    #[test]
    fn an_unstated_word_breaks_the_group_and_an_oversized_one_is_not_stated() {
        let seat = RequestSlotId::new(0);
        let (leading, ran) = Recording::new();
        let (sink, _, broken) = Listed::new(true);
        let mut cut_off = MirroredExecutor::new(leading, Box::new(sink));
        let refused = cut_off.decode(seat, 1, 1).expect_err("not stated");
        assert!(
            refused.to_string().contains("could not be told"),
            "{refused}"
        );
        assert!(ran.borrow().is_empty(), "nothing ran");
        assert_eq!(broken.borrow().len(), 1);
        assert!(cut_off.drop_parked_prefix(1).is_err());
        assert!(cut_off.reserve_seat(seat, 1).is_err());
        assert_eq!(broken.borrow().len(), 1, "broken once");
        let (leading, ran) = Recording::new();
        let (sink, stated, broken) = Listed::new(false);
        let mut leader = MirroredExecutor::new(leading, Box::new(sink));
        let wide = vec![0_u32; MAX_WORD_TOKENS + 1];
        assert!(leader.prefill(seat, &wide, 0, false).is_err());
        assert!(stated.borrow().is_empty() && ran.borrow().is_empty());
        assert!(
            broken.borrow().is_empty(),
            "refused before stating: nothing to break"
        );
    }

    /// **A member's drop of a parked copy is its own answer, but a lost device is its refusal** (the review of
    /// 3d4788815): a drop the member's executor refuses for an ordinary reason, or answers with a copy gone, is applied;
    /// one it answers with a lost device is the word's refusal, so the member's host breaks the group.
    ///
    /// **Mutation caught:** the drop's answer thrown away whatever it was (the lost device's word is applied).
    #[test]
    fn a_members_drop_answers_only_a_lost_device() {
        let (mut member, _ran) = Recording::new();
        for handle in [REFUSED_DROP, 1] {
            MirroredWord::DropParkedPrefix { handle }
                .apply(&mut member)
                .expect("an ordinary drop's answer is the member's own");
        }
        assert!(matches!(
            MirroredWord::DropParkedPrefix { handle: LOST_DROP }.apply(&mut member),
            Err(ServingRefusal::DeviceLost { .. })
        ));
    }

    /// **A follower stops at the first word its executor refuses** (review M2), a seat-changing
    /// word among them: its host breaks the group there rather than run the words after it with
    /// another seat than the leader's.
    ///
    /// **Mutation caught:** a follower that counts a refusal and runs on.
    #[test]
    fn a_follower_stops_at_its_first_refusal() {
        let words: Vec<Vec<u8>> = [
            MirroredWord::ReserveSeat {
                slot: 0,
                positions: 8,
                waiting: 0,
            },
            MirroredWord::Decode {
                slot: 0,
                token: 666,
                position: 1,
            },
            MirroredWord::TruncateSeat {
                slot: 0,
                positions: 0,
            },
            MirroredWord::CommitVerified { slot: 0, kept: 1 },
        ]
        .iter()
        .map(MirroredWord::encode)
        .collect();
        let (mut follower, ran) = Recording::new();
        let report = follow(&mut follower, words).expect("read back");
        assert_eq!((report.words, report.refused), (2, 1));
        assert!(report.first_refusal.is_some());
        assert_eq!(ran.borrow().len(), 2, "nothing after the refusal ran");
    }
}
