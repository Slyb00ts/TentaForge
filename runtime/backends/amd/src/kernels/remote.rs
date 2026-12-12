// =============================================================================
// File: remote.rs
// Description: The remote road of a tensor-parallel group composed across plugin instances (ABI 25
//              group 27, ADR-0049 slice S24-13a): the member's link to its host's relay, the
//              host-memory regions and proxy signals a remote peer's partials land in, the queue of
//              cuts a sender thread forwards as its handoff signals fall, and the meeting's remote
//              half.
// Example: let link = MemberLink::connect(&member, &cards)?; link.start_senders(&banks)?;
// =============================================================================

//! **What a remote peer is to a card of the group.** In process a sender writes its partial into
//! its receiver's slot (peer-mapped card memory, or host memory on the host seam) and lowers its
//! handoff signal, mapped into the receiver, on which the receiver's queue waits. Across plugin
//! instances neither address exists in the other process, so every remote peer is stood in for by
//! host memory of this process, mapped into this member's cards:
//!
//! - **an outbox a remote receiver** (two slots and, for a split head, a buffer of logits rows):
//!   the address this card's kernels write the receiver's share into, exactly as they would write
//!   the receiver's own slot — nothing in a kernel changes;
//! - **a receive region a remote sender** (its two slots, and this card's own buffer of logits
//!   rows, which every sender writes its share of): written by this member's link reader, never by
//!   the remote peer, from the bytes of a [`LinkFrameKind::Data`] frame, bounds-checked against the
//!   region it names;
//! - **a proxy bank a remote sender**: its handoff signals' stand-ins, in host-coherent memory
//!   mapped into every card of this member, lowered by the link reader once a frame's bytes are
//!   written, so the queue's barrier waits on the proxy as it waits on an in-process peer's signal.
//!
//! **Who owns what.** The regions belong to the receiving member and are allocated by this link on
//! its own cards; a remote peer reaches them only through the host's authenticated connection and
//! this member's own writes, bounded by the regions it registered. The bytes a cut sends are the
//! ones the engines name at the dispatch that writes them ([`RemoteWrite`]), so the receiver writes
//! exactly the bytes an in-process sender would have written — a gathered half writes its own
//! columns only, never its receiver's.
//!
//! **The order that keeps the bits.** A sender thread forwards a cut only after the cut's handoff
//! signal fell on its card, in the order the cuts were published; a meeting's frame follows every
//! cut of the pass in the same queue, and the link is one ordered stream each way. So a receiver
//! sees a pass's partials, then its peer's meeting, then the next pass's partials, and the slot
//! parity and the signal arming of the in-process road hold unchanged (`group::slot_parity`). The
//! sums, their order and the canonical depth are the engines' own: the transport moves bytes and
//! never adds one (ADR-0049 rule 2, S24-3).
//!
//! **Failure.** A link that breaks — the relay's end closed, a frame refused, a peer's release —
//! lowers every proxy signal, so no queue of this member waits on a remote peer, and breaks the
//! group's meeting, so no host thread does; the word that was running fails and the model is
//! fenced. A failing card of this member releases its own bank, which every remote peer is told of.

use crate::kernels::group::{SIGNAL_KIND_USER, SIGNAL_STRIDE, keep_mapped};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::os_compat::UnixStream;
use crate::submit::NativeContext;
use std::collections::VecDeque;
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};
use tenta_device::plugin::exchange_link::{
    LinkFrameHeader, LinkFrameKind, LinkIdentity, NO_SIGNAL, REGION_LOGITS, REGION_SLOT_EVEN,
    REGION_SLOT_ODD, client_handshake, random_bytes, read_frame, write_frame,
};
use tenta_device::plugin::repr::TensorMemberRepr;

/// **Agreement round 0**: the seal's geometry digest (`MemberLink::agree`).
pub(crate) const AGREE_GEOMETRY: u64 = 0;
/// **Agreement round 1** (ADR-0049 slice S24-13b): the startup measurement's per-class timings of
/// both exchange algorithms, which every member folds the same way into one choice.
pub(crate) const AGREE_EXCHANGE_TIMINGS: u64 = 1;
/// **Agreement round 2** (S24-13b): the exchange every member chose, compared before the first pass.
pub(crate) const AGREE_EXCHANGE_CHOICE: u64 = 2;
/// **Agreement round 3**: each rank's pool, its card blocks and its host store's blocks
/// ([`MemberLink::agree_pool`]); every member answers the least of each. Belt and braces: round 0's
/// digest already hashes the pool's blocks and the store's slots, so a group whose figures differ is
/// refused there; this round keeps the seat capacity the least of the group should round 0 ever
/// admit unequal pools.
pub(crate) const AGREE_POOL: u64 = 3;
/// The statements of agreement rounds a member holds before their rounds take them: every remote
/// rank's of the few rounds a load runs, and no more.
const AGREE_HELD_MAX: usize = 4
    * tenta_device::plugin::repr::TENSOR_SPAN_MAX_RANKS
    * tenta_device::plugin::repr::TENSOR_SPAN_MAX_RANKS;

/// The bytes one frame carries at most when a sender cuts a transfer: well inside the protocol's
/// own bound, so a frame's buffer stays a few mebibytes.
const SEND_FRAME_BYTES: usize = 8 << 20;

/// **How long one write to the relay may block** (review H1): a relay that stops reading — its host
/// frozen, its connection to a frozen peer full — fails the write here and breaks the link, rather
/// than holding the writer forever. Far beyond any frame's time on a working link (an 8 MiB frame at
/// the 100 MB/s of the slowest emulated link is a tenth of a second).
use tenta_device::plugin::exchange_link::LINK_WRITE_TIMEOUT as WRITE_TIMEOUT;

fn broken(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::BrokenPipe, message.into())
}

/// **What a card answers once its member's link is broken**, the link's cause after it: a card of
/// this member that failed a word releases the link ([`MemberLink::release`]), and every other
/// card of the member answers this at its next exchange.
const LINK_BROKEN: &str = "the member's exchange link is broken: ";

/// Whether `error` is a card's answer to a link that was already broken ([`LINK_BROKEN`]): a
/// consequence of what broke it, which `plugin::tensor` names first where a card of this member
/// did.
pub(crate) fn broken_link(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::BrokenPipe && error.to_string().starts_with(LINK_BROKEN)
}

fn refused(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// **One run of bytes a cut wrote for a remote peer**: `runs` runs of `run` bytes, `stride` apart,
/// from `offset` into the peer's `region` (an exchange slot of a parity, or its logits rows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RemoteWrite {
    pub peer: usize,
    pub region: u32,
    pub offset: u64,
    pub run: usize,
    pub stride: usize,
    pub runs: usize,
}

/// **What a sender thread forwards**, in the order its card published it.
enum Outgoing {
    /// Once the card's handoff signal `signal` fell: the writes of its segment, then the signal on
    /// every remote peer.
    Cut {
        signal: usize,
        writes: Vec<RemoteWrite>,
    },
    /// The rank reached its meeting of `generation`, with the pass's `word`.
    Meet { generation: u64, word: u64 },
}

/// **The regions of one remote road**: every buffer this member allocated for its remote peers,
/// and what reads and writes each, by index into `buffers`.
#[derive(Default)]
struct Regions {
    buffers: Vec<MemoryBuffer>,
    /// `(local rank, remote source, region)` → a receive region, written by the link reader. One
    /// buffer may stand under several sources: a buffer of logits rows every peer writes its share
    /// of.
    receive: Vec<((usize, usize, u32), usize)>,
    /// `(local rank, remote receiver, region)` → an outbox: written by the card, read by the
    /// sender.
    outbox: Vec<((usize, usize, u32), usize)>,
    /// `(local rank, remote source, buffer, signals)`: the source's proxy bank on the local rank's
    /// card (ADR-0049 slice S24-13b). **One a local rank, not one a source**: a remote source sends
    /// each local rank its own frames, each lowering its own receiver's proxy, so a member that runs
    /// several ranks never opens one rank's gate on another rank's bytes.
    proxies: Vec<(usize, usize, usize, usize)>,
}

impl Regions {
    fn receive_mut(&mut self, key: (usize, usize, u32)) -> Option<&mut MemoryBuffer> {
        let at = self
            .receive
            .iter()
            .find(|(held, _)| *held == key)
            .map(|(_, at)| *at)?;
        self.buffers.get_mut(at)
    }

    fn outbox(&self, key: (usize, usize, u32)) -> Option<&MemoryBuffer> {
        let at = self
            .outbox
            .iter()
            .find(|(held, _)| *held == key)
            .map(|(_, at)| *at)?;
        self.buffers.get(at)
    }

    fn proxy_mut(&mut self, rank: usize, source: usize) -> Option<(&mut MemoryBuffer, usize)> {
        let (at, count) = self
            .proxies
            .iter()
            .find(|(local, held, _, _)| *local == rank && *held == source)
            .map(|(_, _, at, count)| (*at, *count))?;
        self.buffers.get_mut(at).map(|buffer| (buffer, count))
    }

    fn hold(&mut self, buffer: MemoryBuffer) -> usize {
        self.buffers.push(buffer);
        self.buffers.len() - 1
    }

    /// Sets slot `slots` of every proxy bank to `value`: one to arm them for a pass, zero to
    /// release every queue of this member that waits on a remote peer.
    fn set_proxies(&mut self, slots: Option<&[usize]>, value: u64) -> io::Result<()> {
        for (_, _, at, count) in self.proxies.clone() {
            let Some(bank) = self.buffers.get_mut(at) else {
                continue;
            };
            match slots {
                Some(slots) => {
                    for slot in slots {
                        bank.write_u64_volatile(slot * SIGNAL_STRIDE + 8, value)?;
                    }
                }
                None => {
                    for slot in 0..count {
                        bank.write_u64_volatile(slot * SIGNAL_STRIDE + 8, value)?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drop for Regions {
    fn drop(&mut self) {
        // a region a card may still have been reading, or one mapped into another card of this
        // member, is kept for the life of the process, as every buffer of the group runtime is
        for buffer in self.buffers.drain(..) {
            keep_mapped(buffer);
        }
    }
}

// SAFETY: the argument `unsafe impl Send for ResidentEngine` makes for a mapped KFD allocation —
// the mapping, the KFD handle and the file descriptors behind it belong to the process, not to the
// thread that made them. The regions are reached only through the link's one mutex.
unsafe impl Send for Regions {}

/// **The meeting's remote half** (see `group::TensorMeeting`): how many of the group's ranks run
/// elsewhere, and how a meeting every local rank reached is announced to them.
pub(crate) trait RemoteMeeting: Send + Sync {
    /// The ranks of the group this member does not run.
    fn remote_parties(&self) -> usize;
    /// Every local rank of this member reached the meeting of `generation` with `word`: each local
    /// rank's meeting frame is queued behind its cuts, so it reaches every remote peer after them.
    fn announce(&self, generation: u64, word: u64);
}

/// **One agreement statement a remote rank made**: its rank, the rank of this member it reached,
/// the round and the payload.
type Statement = (usize, usize, u64, Vec<u8>);

/// **The state a member link's threads share**: the stream's writing half, the regions, every
/// local rank's queue, the meeting a remote arrival is counted at, and what a ping or the seal's
/// agreement waits for.
struct LinkShared {
    ranks: usize,
    local: Range<usize>,
    join_timeout: Duration,
    writer: Mutex<UnixStream>,
    /// A handle on the same stream that shuts it without the writer's mutex, which a write blocked
    /// on a stalled relay may hold (review H1).
    closer: UnixStream,
    /// The first cause the link broke for, once it has.
    cause: Mutex<Option<String>>,
    broken: AtomicBool,
    /// Set when the link's model is released: the senders leave once their queues are empty.
    stopping: AtomicBool,
    regions: Mutex<Regions>,
    /// Every local rank's queue of outgoing items, by local index, and the condition its sender
    /// waits on.
    queues: Vec<(Mutex<VecDeque<Outgoing>>, Condvar)>,
    /// The meeting a remote arrival is counted at, once the group is connected. Weak: the meeting
    /// holds this state as its remote half.
    meeting: Mutex<Option<Weak<crate::kernels::group::TensorMeeting>>>,
    /// The ping sequences answered.
    pongs: (Mutex<VecDeque<u64>>, Condvar),
    /// What the remote ranks stated at an agreement round, as `(rank, destination, round,
    /// payload)` — a remote rank states each round to every rank of this member — until the
    /// round that waits for it takes it (round 0 the seal's geometry, ADR-0049 slice S24-13b's
    /// rounds after it: the startup measurement's timings and the exchange it chose).
    agreed: (Mutex<Vec<Statement>>, Condvar),
}

impl LinkShared {
    fn remote_ranks(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.ranks).filter(|rank| !self.local.contains(rank))
    }

    fn write(&self, header: &LinkFrameHeader, payload: &[u8]) -> io::Result<()> {
        let mut writer = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
        write_frame(&mut *writer, header, payload)
    }

    /// **A best-effort frame that never waits for the writer** (review H1): a release or a close
    /// told when the stream is free, skipped when a write holds it (that write fails within
    /// [`WRITE_TIMEOUT`] and the far side learns of the break from the stream's end instead).
    fn try_write(&self, header: &LinkFrameHeader) {
        if let Ok(mut writer) = self.writer.try_lock() {
            let _ = write_frame(&mut *writer, header, &[]);
        }
    }

    fn cause(&self) -> Option<String> {
        self.cause
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn admit_unbroken(&self) -> io::Result<()> {
        if self.broken.load(Ordering::Acquire) {
            return Err(broken(format!(
                "{LINK_BROKEN}{}",
                self.cause().unwrap_or_default()
            )));
        }
        Ok(())
    }

    fn push(&self, rank: usize, item: Outgoing) -> io::Result<()> {
        let (queue, ready) = rank
            .checked_sub(self.local.start)
            .and_then(|at| self.queues.get(at))
            .ok_or_else(|| refused(format!("rank {rank} is not this member's")))?;
        queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(item);
        ready.notify_one();
        Ok(())
    }

    fn meeting(&self) -> Option<Arc<crate::kernels::group::TensorMeeting>> {
        self.meeting
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .and_then(Weak::upgrade)
    }

    /// **Breaks the link for `cause`**, once: every proxy lowered so no queue of this member waits
    /// on a remote peer, and the meeting broken so no host thread does.
    fn break_link(&self, cause: &str) {
        if !self.broken.swap(true, Ordering::AcqRel) {
            *self.cause.lock().unwrap_or_else(PoisonError::into_inner) = Some(cause.to_owned());
            if !self.stopping.load(Ordering::Acquire) {
                eprintln!("tenta-backend-amd span road=tensor member link ended: {cause}");
            }
        }
        let _ = self
            .regions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .set_proxies(None, 0);
        if let Some(meeting) = self.meeting() {
            meeting.break_up();
        }
        self.pongs.1.notify_all();
        self.agreed.1.notify_all();
        for (_, ready) in &self.queues {
            ready.notify_all();
        }
    }
}

impl RemoteMeeting for LinkShared {
    fn remote_parties(&self) -> usize {
        self.ranks - self.local.len()
    }

    fn announce(&self, generation: u64, word: u64) {
        for rank in self.local.clone() {
            if let Err(error) = self.push(rank, Outgoing::Meet { generation, word }) {
                self.break_link(&format!("a meeting could not be announced: {error}"));
            }
        }
    }
}

/// **A member's link to its host's relay** (ABI 25 group 27): one Unix stream, one reader thread,
/// one sender thread a local rank, and the regions the remote road reads and writes.
pub(crate) struct MemberLink {
    shared: Arc<LinkShared>,
    /// Every local rank's card, by local index.
    cards: Vec<NativeContext>,
    threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl std::fmt::Debug for MemberLink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemberLink")
            .field("ranks", &self.shared.ranks)
            .field("local", &self.shared.local)
            .finish_non_exhaustive()
    }
}

impl MemberLink {
    /// **Connects a member to its relay** and proves the link's key: `member` as the load joined
    /// with it, `cards` its local ranks' cards in rank order. Starts the link's reader.
    ///
    /// # Errors
    ///
    /// A relay that does not answer or refuses the key, by name.
    pub(crate) fn connect(
        member: &TensorMemberRepr,
        cards: Vec<NativeContext>,
    ) -> io::Result<Arc<Self>> {
        member
            .admit(cards.len())
            .map_err(|refusal| refused(format!("a member the ABI refuses: {refusal:?}")))?;
        let path = member
            .relay_path()
            .ok_or_else(|| refused("a member with no relay path"))?;
        let mut stream = UnixStream::connect(path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("the member's relay at {path} did not answer: {error}"),
            )
        })?;
        let join_timeout = Duration::from_millis(member.join_timeout_ms);
        stream.set_read_timeout(Some(join_timeout))?;
        stream.set_write_timeout(Some(join_timeout))?;
        let identity = LinkIdentity {
            ranks: member.ranks,
            first_rank: member.first_rank,
            local: u32::try_from(cards.len()).map_err(|_| refused("a member past a word"))?,
        };
        client_handshake(&mut stream, &member.link_key, identity, random_bytes()?)?;
        // the link stays up for the model's life: a frame may wait as long as a remote pass
        stream.set_read_timeout(None)?;
        // a write is bounded, never a read: a frame may wait as long as a remote pass, but a relay
        // that stops reading must not hold the writer for good (review H1)
        stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
        let ranks = member.ranks as usize;
        let reader = stream.try_clone()?;
        let closer = stream.try_clone()?;
        let shared = Arc::new(LinkShared {
            ranks,
            local: member.local_ranks(cards.len()),
            join_timeout,
            writer: Mutex::new(stream),
            closer,
            cause: Mutex::new(None),
            broken: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            regions: Mutex::new(Regions::default()),
            queues: (0..cards.len())
                .map(|_| (Mutex::new(VecDeque::new()), Condvar::new()))
                .collect(),
            meeting: Mutex::new(None),
            pongs: (Mutex::new(VecDeque::new()), Condvar::new()),
            agreed: (Mutex::new(Vec::new()), Condvar::new()),
        });
        let threads = {
            let shared = Arc::clone(&shared);
            vec![
                std::thread::Builder::new()
                    .name("tenta-exchange-reader".to_owned())
                    .spawn(move || read_link(reader, &shared))?,
            ]
        };
        Ok(Arc::new(Self {
            shared,
            cards,
            threads: Mutex::new(threads),
        }))
    }

    /// The group's size.
    pub(crate) fn ranks(&self) -> usize {
        self.shared.ranks
    }

    /// The ranks this member runs.
    pub(crate) fn local(&self) -> Range<usize> {
        self.shared.local.clone()
    }

    /// Whether `rank` runs in another plugin instance.
    pub(crate) fn is_remote(&self, rank: usize) -> bool {
        rank < self.shared.ranks && !self.shared.local.contains(&rank)
    }

    /// The ranks this member does not run, in rank order.
    pub(crate) fn remote_ranks(&self) -> Vec<usize> {
        self.shared.remote_ranks().collect()
    }

    /// **The meeting's remote half**, which the group's meeting is built with.
    pub(crate) fn remote_meeting(&self) -> Arc<dyn RemoteMeeting> {
        Arc::clone(&self.shared) as Arc<dyn RemoteMeeting>
    }

    /// The card of local rank `rank`.
    fn card(&self, rank: usize) -> io::Result<&NativeContext> {
        rank.checked_sub(self.shared.local.start)
            .and_then(|at| self.cards.get(at))
            .ok_or_else(|| refused(format!("rank {rank} is not this member's")))
    }

    /// **A receive region of `bytes`** on local rank `rank`'s card for the writes of `region` by
    /// every one of `sources` (remote ranks), mapped as well into the cards in `also` (the other
    /// local cards that write it in process: a buffer of logits rows every peer writes its share
    /// of). Answers its address.
    ///
    /// # Errors
    ///
    /// An allocation or mapping that fails, or a source that is not remote.
    pub(crate) fn receive_region(
        &self,
        rank: usize,
        sources: &[usize],
        region: u32,
        bytes: u64,
        also: &[&NativeContext],
    ) -> io::Result<u64> {
        if sources.iter().any(|source| !self.is_remote(*source)) || sources.is_empty() {
            return Err(refused("a receive region of a source that is not remote"));
        }
        let card = self.card(rank)?;
        let mut buffer = MemoryBuffer::allocate(card, bytes, MemoryKind::HostData)?;
        buffer.zero()?;
        for other in also {
            if let Err(error) = crate::kernels::group::map_into_card(&buffer, card, other) {
                keep_mapped(buffer);
                return Err(error);
            }
        }
        let va = buffer.va();
        let mut regions = self
            .shared
            .regions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let at = regions.hold(buffer);
        for source in sources {
            regions.receive.push(((rank, *source, region), at));
        }
        Ok(va)
    }

    /// **An outbox of `bytes`** on local rank `rank`'s card standing in for remote `receiver`'s
    /// `region`: the address this card's kernels write the receiver's share into. Answers it.
    ///
    /// # Errors
    ///
    /// An allocation that fails, or a receiver that is not remote.
    pub(crate) fn outbox(
        &self,
        rank: usize,
        receiver: usize,
        region: u32,
        bytes: u64,
    ) -> io::Result<u64> {
        if !self.is_remote(receiver) {
            return Err(refused(format!(
                "an outbox for rank {receiver}, which is not remote"
            )));
        }
        let card = self.card(rank)?;
        let mut buffer = MemoryBuffer::allocate(card, bytes, MemoryKind::HostData)?;
        buffer.zero()?;
        let va = buffer.va();
        let mut regions = self
            .shared
            .regions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let at = regions.hold(buffer);
        regions.outbox.push(((rank, receiver, region), at));
        Ok(va)
    }

    /// **The proxy bank of remote `source` on local rank `rank`'s card**: `count` user signals in
    /// host-coherent memory, all lowered, which only that rank's queue waits on — one a local rank
    /// (ADR-0049 slice S24-13b): the source lowers each local rank's proxy with that rank's own last
    /// frame, so no rank's gate opens on bytes that landed for another. Asked once a rank and
    /// source. Answers its first signal's address.
    ///
    /// # Errors
    ///
    /// An allocation that fails, a source that is not remote, a rank that is not this member's, or
    /// a bank asked again.
    pub(crate) fn proxy_bank(&self, rank: usize, source: usize, count: usize) -> io::Result<u64> {
        if !self.is_remote(source) {
            return Err(refused(format!(
                "a proxy bank for rank {source}, which is not remote"
            )));
        }
        let card = self.card(rank)?;
        let mut regions = self
            .shared
            .regions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if regions
            .proxies
            .iter()
            .any(|(local, held, _, _)| *local == rank && *held == source)
        {
            return Err(refused(format!(
                "the proxy bank of rank {source} on rank {rank} was cut already"
            )));
        }
        let mut buffer =
            MemoryBuffer::allocate(card, (count * SIGNAL_STRIDE) as u64, MemoryKind::HostData)?;
        buffer.zero()?;
        for slot in 0..count {
            buffer.write_u64_volatile(slot * SIGNAL_STRIDE, SIGNAL_KIND_USER)?;
        }
        let va = buffer.va();
        let at = regions.hold(buffer);
        regions.proxies.push((rank, source, at, count));
        Ok(va)
    }

    /// **Arms the proxy signals `slots` (their indexes) of every remote source**, as a pass arms its
    /// own bank's:
    /// asked by every local rank before it meets, so no remote peer's frame of this pass can find a
    /// signal it has not yet raised.
    ///
    /// # Errors
    ///
    /// A broken link, or a slot past a bank.
    pub(crate) fn arm(&self, slots: &[usize]) -> io::Result<()> {
        self.shared.admit_unbroken()?;
        self.shared
            .regions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .set_proxies(Some(slots), 1)
    }

    /// **Starts local rank `rank`'s sender**, which reads its handoff signals at `bank` (its own
    /// bank's first signal, in host-coherent memory kept for the life of the process).
    ///
    /// # Errors
    ///
    /// A rank that is not this member's, or a thread that does not start.
    pub(crate) fn start_sender(&self, rank: usize, bank: u64) -> io::Result<()> {
        let at = rank
            .checked_sub(self.shared.local.start)
            .filter(|at| *at < self.cards.len())
            .ok_or_else(|| refused(format!("rank {rank} is not this member's")))?;
        let shared = Arc::clone(&self.shared);
        let handle = std::thread::Builder::new()
            .name(format!("tenta-exchange-send-{rank}"))
            .spawn(move || send_loop(&shared, rank, at, bank))?;
        self.threads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(handle);
        Ok(())
    }

    /// **Queues a cut of local rank `rank`**: once its handoff signal `signal` falls, `writes` and
    /// the signal go to every remote peer. Asked before the cut's segment is published, so the
    /// signal cannot fall before the sender knows of it.
    ///
    /// # Errors
    ///
    /// A broken link.
    pub(crate) fn queue_cut(
        &self,
        rank: usize,
        signal: usize,
        writes: Vec<RemoteWrite>,
    ) -> io::Result<()> {
        self.shared.admit_unbroken()?;
        self.shared.push(rank, Outgoing::Cut { signal, writes })
    }

    /// Tells the link which meeting a remote arrival is counted at.
    pub(crate) fn attach_meeting(&self, meeting: &Arc<crate::kernels::group::TensorMeeting>) {
        *self
            .shared
            .meeting
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(Arc::downgrade(meeting));
    }

    /// **Breaks the link from this side**: every remote peer told its ranks released the group,
    /// every proxy lowered, the meeting broken — what a card of this member that failed a word
    /// does, so no remote queue or thread waits on it either.
    pub(crate) fn release(&self, cause: &str) {
        // **The break first** (review H1): every proxy lowered and the meeting broken before any
        // frame is tried, so no queue of this member waits on a remote rank whatever the writes do
        self.shared.break_link(cause);
        for rank in self.local() {
            for peer in self.remote_ranks() {
                self.shared.try_write(&LinkFrameHeader::of(
                    LinkFrameKind::Release,
                    u32::try_from(rank).unwrap_or(u32::MAX),
                    u32::try_from(peer).unwrap_or(u32::MAX),
                ));
            }
        }
    }

    /// **The geometry every member must agree on**, stated for every local rank and compared with
    /// every remote rank's: the seal's last check (agreement round 0), so a group of two different
    /// models, sizes, slots, signal banks, pools or compositions is refused by name before its
    /// first pass.
    ///
    /// # Errors
    ///
    /// A remote rank that states another digest, or does not state one within the join timeout,
    /// or a broken link.
    pub(crate) fn agree(&self, digest: &[u8; 32]) -> io::Result<()> {
        for (peer, theirs) in self.agree_round(AGREE_GEOMETRY, digest)? {
            if theirs.as_slice() != digest.as_slice() {
                return Err(refused(format!(
                    "rank {peer} of the group states another geometry than this member's \
                     (model, group, exchange slots, signals, pool or composition differ): \
                     the members are not one group"
                )));
            }
        }
        Ok(())
    }

    /// **The least pool of the group** (agreement round 3): this member's `(card blocks, store
    /// blocks)`, the least over its own ranks, stated to every remote rank, and the least of each over
    /// every rank's statement answered.
    ///
    /// # Errors
    ///
    /// A remote statement that is not two words, or what [`Self::agree_round`] refuses.
    pub(crate) fn agree_pool(&self, (card, store): (u64, u64)) -> io::Result<(u64, u64)> {
        let mut payload = card.to_le_bytes().to_vec();
        payload.extend_from_slice(&store.to_le_bytes());
        let mut least = (card, store);
        for (peer, theirs) in self.agree_round(AGREE_POOL, &payload)? {
            let word = |at: usize| {
                theirs
                    .get(at..at + 8)
                    .and_then(|word| word.try_into().ok())
                    .map(u64::from_le_bytes)
            };
            let (Some(their_card), Some(their_store), 16) = (word(0), word(8), theirs.len()) else {
                return Err(refused(format!(
                    "rank {peer} stated its pool as {} bytes, not two words",
                    theirs.len()
                )));
            };
            least = (least.0.min(their_card), least.1.min(their_store));
        }
        Ok(least)
    }

    /// **One agreement round** (ADR-0049 slice S24-13b): `payload` stated by every local rank to
    /// every remote rank as an `Agree` frame whose offset names the `round`, and every remote
    /// rank's statement of the same round answered, in rank order. A statement of a later round
    /// that arrives first is kept for it. Every member runs the same rounds in the same order (the
    /// SPMD rule), so a member that states nothing for a round is a member that is not there.
    ///
    /// # Errors
    ///
    /// A remote rank that does not state the round within the join timeout, a payload past a
    /// frame, or a broken link.
    pub(crate) fn agree_round(
        &self,
        round: u64,
        payload: &[u8],
    ) -> io::Result<Vec<(usize, Vec<u8>)>> {
        // **One deadline for the whole round** (review L5): its statements and its wait
        let deadline = Instant::now() + self.shared.join_timeout;
        let word = u64::from_le_bytes(
            payload
                .get(..8)
                .and_then(|word| word.try_into().ok())
                .unwrap_or([0; 8]),
        );
        for rank in self.local() {
            for peer in self.remote_ranks() {
                let frame = LinkFrameHeader {
                    offset: round,
                    payload: u32::try_from(payload.len())
                        .map_err(|_| refused("an agreement past a frame"))?,
                    word,
                    ..LinkFrameHeader::of(
                        LinkFrameKind::Agree,
                        u32::try_from(rank).unwrap_or(u32::MAX),
                        u32::try_from(peer).unwrap_or(u32::MAX),
                    )
                };
                self.shared.write(&frame, payload)?;
            }
        }
        let (stated, arrived) = &self.shared.agreed;
        let mut stated = stated.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            self.shared.admit_unbroken()?;
            let missing = self.shared.remote_ranks().find(|peer| {
                !stated
                    .iter()
                    .any(|(rank, _, held, _)| rank == peer && *held == round)
            });
            let Some(peer) = missing else {
                // every remote rank's statement of the round, its copies to this member's other
                // ranks with it (one source states one payload a round)
                let mut answers: Vec<(usize, Vec<u8>)> = Vec::new();
                for (rank, to, held, payload) in std::mem::take(&mut *stated) {
                    if held != round {
                        stated.push((rank, to, held, payload));
                    } else if let Some((_, first)) = answers.iter().find(|(at, _)| *at == rank) {
                        if *first != payload {
                            return Err(refused(format!(
                                "rank {rank} stated agreement round {round} two ways"
                            )));
                        }
                    } else {
                        answers.push((rank, payload));
                    }
                }
                answers.sort_by_key(|(rank, _)| *rank);
                return Ok(answers);
            };
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(broken(format!(
                    "rank {peer} of the group did not state agreement round {round} within {} ms",
                    self.shared.join_timeout.as_millis()
                )));
            }
            stated = arrived
                .wait_timeout(stated, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// **A timed ping-pong of `bytes` bytes, `trips` times, from local `rank` to remote `peer`**
    /// (the startup link measurement of a remote pair): the time from the first ping out to the
    /// last pong in. The peer's link reader answers each ping as it reads it.
    ///
    /// # Errors
    ///
    /// A broken link, or a pong that does not come within the join timeout.
    pub(crate) fn ping(
        &self,
        (rank, peer): (usize, usize),
        bytes: usize,
        trips: usize,
    ) -> io::Result<Duration> {
        let payload = vec![0x5a_u8; bytes];
        let started = Instant::now();
        for trip in 0..trips {
            self.shared.admit_unbroken()?;
            let frame = LinkFrameHeader {
                offset: trip as u64,
                payload: u32::try_from(bytes).map_err(|_| refused("a ping past a word"))?,
                ..LinkFrameHeader::of(
                    LinkFrameKind::Ping,
                    u32::try_from(rank).unwrap_or(u32::MAX),
                    u32::try_from(peer).unwrap_or(u32::MAX),
                )
            };
            self.shared.write(&frame, &payload)?;
            let deadline = Instant::now() + self.shared.join_timeout;
            let (pongs, arrived) = &self.shared.pongs;
            let mut pongs = pongs.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if let Some(at) = pongs.iter().position(|sequence| *sequence == trip as u64) {
                    pongs.remove(at);
                    break;
                }
                self.shared.admit_unbroken()?;
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err(broken(format!("rank {peer} answered no pong")));
                }
                pongs = arrived
                    .wait_timeout(pongs, left)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
        }
        Ok(started.elapsed())
    }
}

impl Drop for MemberLink {
    fn drop(&mut self) {
        // the break first (review H1), then every remote peer told when the stream is free, the
        // stream shut through its own handle, the threads joined
        self.shared.stopping.store(true, Ordering::Release);
        self.shared.break_link("the member's model was released");
        for rank in self.local() {
            for peer in self.remote_ranks() {
                self.shared.try_write(&LinkFrameHeader::of(
                    LinkFrameKind::Bye,
                    u32::try_from(rank).unwrap_or(u32::MAX),
                    u32::try_from(peer).unwrap_or(u32::MAX),
                ));
            }
        }
        let _ = self.shared.closer.shutdown(std::net::Shutdown::Both);
        let threads =
            std::mem::take(&mut *self.threads.lock().unwrap_or_else(PoisonError::into_inner));
        for thread in threads {
            let _ = thread.join();
        }
    }
}

/// **Reads a handoff signal's value** at `address`, a word of a signal bank in host-coherent memory.
fn read_signal(address: u64) -> u64 {
    // SAFETY: `address` is the value word of a user signal of this card's own bank — host-coherent
    // GTT memory, eight-byte aligned (`SIGNAL_STRIDE` is 64), whose CPU mapping is at its GPU
    // address (`MemoryBuffer::va`). A bank is never unmapped while the process lives: a dropped
    // bank is handed to `group::keep_mapped`. A volatile read observes the card's write.
    unsafe { std::ptr::read_volatile(address as *const u64) }
}

/// **The sender of local rank `rank`** (local index `at`): forwards its queue in order. A cut waits
/// for its handoff signal to fall on the card, then sends the writes the cut named and the signal to
/// every remote peer; a meeting is sent as it comes. A broken link drains the queue without sending;
/// a released one ends the thread.
fn send_loop(shared: &LinkShared, rank: usize, at: usize, bank: u64) {
    let Some((queue, ready)) = shared.queues.get(at) else {
        return;
    };
    let remote: Vec<usize> = shared.remote_ranks().collect();
    let mut staging = Vec::new();
    loop {
        let item = {
            let mut queue = queue.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if let Some(item) = queue.pop_front() {
                    break Some(item);
                }
                if shared.stopping.load(Ordering::Acquire) {
                    break None;
                }
                queue = ready
                    .wait_timeout(queue, Duration::from_millis(200))
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
        };
        let Some(item) = item else {
            return;
        };
        if shared.broken.load(Ordering::Acquire) {
            continue;
        }
        let sent = match item {
            Outgoing::Cut { signal, writes } => {
                if !wait_for_signal(shared, bank, signal) {
                    continue;
                }
                send_cut(shared, rank, signal, &writes, &remote, &mut staging)
            }
            Outgoing::Meet { generation, word } => remote.iter().try_for_each(|peer| {
                let frame = LinkFrameHeader {
                    offset: generation,
                    word,
                    ..LinkFrameHeader::of(
                        LinkFrameKind::Meet,
                        u32::try_from(rank).unwrap_or(u32::MAX),
                        u32::try_from(*peer).unwrap_or(u32::MAX),
                    )
                };
                shared.write(&frame, &[])
            }),
        };
        if let Err(error) = sent {
            shared.break_link(&format!(
                "rank {rank}'s sender could not write its link: {error}"
            ));
        }
    }
}

/// **Waits for this card's handoff signal `signal` to fall** (its value read at `bank`): spinning
/// for 50 µs, yielding to 1 ms, then sleeping 50 µs at a time (review L4: a segment may take
/// milliseconds, and the thread must not hold a core for it). Answers whether it fell before the
/// link broke.
fn wait_for_signal(shared: &LinkShared, bank: u64, signal: usize) -> bool {
    let address = bank + (signal * SIGNAL_STRIDE + 8) as u64;
    let started = Instant::now();
    loop {
        if read_signal(address) == 0 {
            // what the card wrote before it lowered the signal is visible from here on
            fence(Ordering::Acquire);
            return true;
        }
        if shared.broken.load(Ordering::Acquire) {
            return false;
        }
        let waited = started.elapsed();
        if waited < Duration::from_micros(50) {
            std::hint::spin_loop();
        } else if waited < Duration::from_millis(1) {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_micros(50));
        }
    }
}

/// **Sends one cut**: every write the cut named for each remote peer, read from this card's outbox
/// for it, then the signal — on the last frame for that peer, or alone when the cut wrote the peer
/// nothing (every remote peer's gate waits on every cut's signal).
fn send_cut(
    shared: &LinkShared,
    rank: usize,
    signal: usize,
    writes: &[RemoteWrite],
    remote: &[usize],
    staging: &mut Vec<u8>,
) -> io::Result<()> {
    let signal = u32::try_from(signal).map_err(|_| refused("a signal past a word"))?;
    let source = u32::try_from(rank).map_err(|_| refused("a rank past a word"))?;
    for peer in remote {
        let destination = u32::try_from(*peer).map_err(|_| refused("a rank past a word"))?;
        // every frame of this peer's writes, each cut to whole runs within the frame bound
        let mut frames: Vec<LinkFrameHeader> = Vec::new();
        for write in writes.iter().filter(|write| write.peer == *peer) {
            let per_frame = (SEND_FRAME_BYTES / write.run.max(1)).max(1);
            let mut first = 0;
            while first < write.runs {
                let runs = per_frame.min(write.runs - first);
                frames.push(LinkFrameHeader::data(
                    source,
                    destination,
                    NO_SIGNAL,
                    write.region,
                    write.offset + (first * write.stride) as u64,
                    (
                        u32::try_from(write.run).map_err(|_| refused("a run past a word"))?,
                        u32::try_from(write.stride).map_err(|_| refused("a stride past a word"))?,
                        u32::try_from(runs).map_err(|_| refused("runs past a word"))?,
                    ),
                )?);
                first += runs;
            }
        }
        match frames.last_mut() {
            Some(last) => last.signal = signal,
            None => {
                let alone = LinkFrameHeader::data(source, destination, signal, 0, 0, (0, 0, 0))?;
                shared.write(&alone, &[])?;
                continue;
            }
        }
        for header in &frames {
            staging.clear();
            staging.resize(header.payload_bytes(), 0);
            {
                let regions = shared
                    .regions
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let outbox = regions
                    .outbox((rank, *peer, header.region))
                    .ok_or_else(|| {
                        refused(format!(
                            "rank {rank} wrote region {} of rank {peer} and holds no outbox for it",
                            header.region
                        ))
                    })?;
                let run = header.run as usize;
                let first = usize::try_from(header.offset)
                    .map_err(|_| refused("an offset past the host"))?;
                for (index, into) in staging.chunks_mut(run.max(1)).enumerate() {
                    outbox.read(first + index * header.stride as usize, into)?;
                }
            }
            shared.write(header, staging)?;
        }
    }
    Ok(())
}

/// **The link's reader**: every frame the relay writes, checked against this member's group and
/// regions, then acted on — data written and its proxy lowered, a meeting counted, a release or a
/// close breaking the link, a ping answered, a pong or a digest delivered. Any frame it refuses, or
/// the stream's end, breaks the link.
fn read_link(mut stream: UnixStream, shared: &LinkShared) {
    let mut payload = Vec::new();
    loop {
        let header = match read_frame(&mut stream, &mut payload) {
            Ok(header) => header,
            // the relay closed the link: its host is ending, or a remote member left; the group is
            // broken either way, and the words of a run that already ended never notice
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                shared.break_link("the relay closed the link");
                return;
            }
            Err(error) => {
                shared.break_link(&format!("the relay's end of the link: {error}"));
                return;
            }
        };
        let source = header.source as usize;
        let destination = header.destination as usize;
        if source >= shared.ranks
            || shared.local.contains(&source)
            || !shared.local.contains(&destination)
        {
            shared.break_link(&format!(
                "a frame from rank {source} to rank {destination}, and this member runs ranks \
                 {:?} of {}",
                shared.local, shared.ranks
            ));
            return;
        }
        // **A remote rank's meeting and statements reach this member once** (ADR-0049 slice
        // S24-13b): a rank announces each to every rank of this member, and the copy to this
        // member's first rank is the one read — the others are the same frame again, which a member
        // of several ranks would otherwise count once a rank of its own (a stale copy of a meeting
        // already met reading as a member a generation behind)
        let copy = destination != shared.local.start;
        let acted = match header.kind {
            LinkFrameKind::Data => land(shared, &header, &payload),
            LinkFrameKind::Meet | LinkFrameKind::Agree if copy => Ok(()),
            LinkFrameKind::Meet => {
                if let Some(meeting) = shared.meeting() {
                    meeting.remote_arrived(source, header.offset, header.word);
                }
                Ok(())
            }
            LinkFrameKind::Release => {
                shared.break_link(&format!("rank {source} released the group"));
                Ok(())
            }
            LinkFrameKind::Bye => {
                shared.break_link(&format!("rank {source} closed its link"));
                return;
            }
            LinkFrameKind::Ping => {
                let answer = LinkFrameHeader {
                    kind: LinkFrameKind::Pong,
                    source: header.destination,
                    destination: header.source,
                    ..header
                };
                shared.write(&answer, &payload)
            }
            LinkFrameKind::Pong => {
                let (pongs, arrived) = &shared.pongs;
                pongs
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push_back(header.offset);
                arrived.notify_all();
                Ok(())
            }
            LinkFrameKind::Agree => {
                let (stated, arrived) = &shared.agreed;
                let mut stated = stated.lock().unwrap_or_else(PoisonError::into_inner);
                // **One statement a rank and round** (and a bounded list): every local rank of a
                // remote member states each round once to each rank of this member, so a second is
                // a frame this member refuses, as is a list that no round would ever take
                if stated.iter().any(|(rank, to, round, _)| {
                    *rank == source && *to == destination && *round == header.offset
                }) || stated.len() >= AGREE_HELD_MAX
                {
                    Err(refused(format!(
                        "rank {source} stated agreement round {} again, or past the rounds held",
                        header.offset
                    )))
                } else {
                    stated.push((source, destination, header.offset, payload.clone()));
                    arrived.notify_all();
                    Ok(())
                }
            }
        };
        if let Err(error) = acted {
            shared.break_link(&format!("a frame from rank {source} was refused: {error}"));
            return;
        }
    }
}

/// **Lands a data frame**: its runs written into the destination's region for its source, every
/// byte inside the region, then (unless it carries none) the source's proxy signal lowered.
fn land(shared: &LinkShared, header: &LinkFrameHeader, payload: &[u8]) -> io::Result<()> {
    let source = header.source as usize;
    let destination = header.destination as usize;
    let mut regions = shared
        .regions
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if header.payload > 0 {
        if !matches!(
            header.region,
            REGION_SLOT_EVEN | REGION_SLOT_ODD | REGION_LOGITS
        ) {
            return Err(refused("a region this member does not hold"));
        }
        let buffer = regions
            .receive_mut((destination, source, header.region))
            .ok_or_else(|| {
                refused(format!(
                    "rank {destination} holds no region {} for rank {source}",
                    header.region
                ))
            })?;
        let size = buffer.size() as u64;
        let end = header
            .offset
            .checked_add(
                u64::from(header.stride) * u64::from(header.runs.saturating_sub(1))
                    + u64::from(header.run),
            )
            .ok_or_else(|| refused("a frame past a word"))?;
        if end > size {
            return Err(refused(format!(
                "a frame ending at byte {end} of a region of {size}"
            )));
        }
        let run = header.run as usize;
        let first =
            usize::try_from(header.offset).map_err(|_| refused("an offset past the host"))?;
        for (index, bytes) in payload.chunks(run.max(1)).enumerate() {
            buffer.write(first + index * header.stride as usize, bytes)?;
        }
    }
    if header.signal != NO_SIGNAL {
        let (bank, count) = regions.proxy_mut(destination, source).ok_or_else(|| {
            refused(format!(
                "rank {destination} holds no proxy bank for rank {source}"
            ))
        })?;
        let signal = header.signal as usize;
        if signal >= count {
            return Err(refused(format!(
                "signal {signal} of a proxy bank of {count}"
            )));
        }
        // the bytes before the signal: what the card reads behind its gate is what was written
        fence(Ordering::SeqCst);
        bank.write_u64_volatile(signal * SIGNAL_STRIDE + 8, 0)?;
    }
    Ok(())
}

/// **The region a cut's write into a remote peer's buffer lands in**, from the address the kernel
/// wrote: one of the peer's outboxes this card holds (its slot of either parity, or its logits
/// rows), and the offset into it. `None` for an address of no remote peer (an in-process peer's).
#[derive(Clone, Debug, Default)]
pub(crate) struct OutboxMap {
    /// `(first byte, length, peer, region)` of every outbox of this card.
    outboxes: Vec<(u64, u64, usize, u32)>,
}

impl OutboxMap {
    /// Names an outbox: `bytes` at `va`, standing in for `peer`'s `region`.
    pub(crate) fn add(&mut self, va: u64, bytes: u64, peer: usize, region: u32) {
        if va != 0 && bytes != 0 {
            self.outboxes.push((va, bytes, peer, region));
        }
    }

    /// The outbox `address` lies in, as `(peer, region, offset)`.
    pub(crate) fn locate(&self, address: u64) -> Option<(usize, u32, u64)> {
        self.outboxes
            .iter()
            .find(|(va, bytes, _, _)| address >= *va && address < va + bytes)
            .map(|&(va, _, peer, region)| (peer, region, address - va))
    }

    /// **The write of `runs` runs of `run` bytes, `stride` apart, from `address`**, as a remote
    /// write — or `None` when `address` is no outbox's. A write that would run past its outbox is
    /// refused: a kernel never writes past a slot.
    ///
    /// # Errors
    ///
    /// A write past its outbox.
    pub(crate) fn write(
        &self,
        address: u64,
        (run, stride, runs): (usize, usize, usize),
    ) -> io::Result<Option<RemoteWrite>> {
        if run == 0 || runs == 0 {
            return Ok(None);
        }
        let Some(&(va, bytes, peer, region)) = self
            .outboxes
            .iter()
            .find(|(va, bytes, _, _)| address >= *va && address < va + bytes)
        else {
            return Ok(None);
        };
        let offset = address - va;
        let end = offset + (stride * (runs - 1) + run) as u64;
        if end > bytes {
            return Err(refused(format!(
                "a write of {runs} runs of {run} bytes at byte {offset} of a remote peer's outbox \
                 of {bytes}"
            )));
        }
        Ok(Some(RemoteWrite {
            peer,
            region,
            offset,
            run,
            stride: if runs == 1 { 0 } else { stride },
            runs,
        }))
    }
}

/// **What one card of a member holds of the remote road** (kept in its engine's tensor state): the
/// link, the outboxes its kernels write remote peers' shares into, and its view of every remote
/// rank as the exchange map reads a peer — the proxy bank for its signals, the outboxes for the
/// slots and logits rows it would write in that rank's memory.
pub(crate) struct RemoteSide {
    pub(crate) link: Arc<MemberLink>,
    pub(crate) outboxes: OutboxMap,
    peers: Vec<crate::kernels::group::TensorPeer>,
}

impl RemoteSide {
    /// **Cuts local rank `rank`'s remote road**: for every remote rank its two exchange slots of
    /// `slot_bytes` and, when the head is split, a buffer of logits rows of `logits_bytes` as
    /// outboxes, and its proxy bank of `bank_signals`.
    ///
    /// # Errors
    ///
    /// An allocation or mapping that fails.
    pub(crate) fn cut(
        link: &Arc<MemberLink>,
        rank: usize,
        slot_bytes: u64,
        logits_bytes: Option<u64>,
        bank_signals: usize,
    ) -> io::Result<Self> {
        use crate::kernels::group::{SlotRoad, TensorPeer};
        let ranks = link.ranks();
        let mut outboxes = OutboxMap::default();
        let mut peers = Vec::new();
        for peer in link.remote_ranks() {
            let mut slots = [0; 2];
            for (parity, at) in slots.iter_mut().enumerate() {
                *at = link.outbox(rank, peer, slot_region(parity), slot_bytes)?;
                outboxes.add(*at, slot_bytes, peer, slot_region(parity));
            }
            let logits = match logits_bytes {
                Some(bytes) => {
                    let at = link.outbox(rank, peer, LOGITS_REGION, bytes)?;
                    outboxes.add(at, bytes, peer, LOGITS_REGION);
                    at
                }
                None => 0,
            };
            let mut received = vec![[0, 0]; ranks];
            if let Some(entry) = received.get_mut(rank) {
                *entry = slots;
            }
            peers.push(TensorPeer {
                rank: peer,
                signals: link.proxy_bank(rank, peer, bank_signals)?,
                received,
                roads: vec![SlotRoad::Remote; ranks],
                logits,
                flags: 0,
            });
        }
        Ok(Self {
            link: Arc::clone(link),
            outboxes,
            peers,
        })
    }

    /// **Every rank's answer as this card reads it**: the in-process ranks' own answers, and for
    /// every remote rank this card's view of it.
    pub(crate) fn overlay(
        &self,
        answers: &[crate::kernels::group::TensorPeer],
    ) -> Vec<crate::kernels::group::TensorPeer> {
        answers
            .iter()
            .map(|answer| {
                self.peers
                    .iter()
                    .find(|peer| peer.rank == answer.rank)
                    .unwrap_or(answer)
                    .clone()
            })
            .collect()
    }

    /// A pass's record of what it writes for remote peers, for local rank `rank`.
    pub(crate) fn cuts(&self, rank: usize) -> RemoteCuts {
        RemoteCuts {
            link: Arc::clone(&self.link),
            outboxes: self.outboxes.clone(),
            rank,
            pending: Vec::new(),
        }
    }
}

/// **A pass's record of what its segments write for remote peers** (ABI 25): the engines name every
/// write into a remote peer's outbox at the dispatch that makes it, and each cut queues what its
/// segment wrote before the segment is published.
pub(crate) struct RemoteCuts {
    link: Arc<MemberLink>,
    outboxes: OutboxMap,
    rank: usize,
    pending: Vec<RemoteWrite>,
}

impl RemoteCuts {
    /// **A write of `runs` runs of `run` bytes, `stride` apart, from `address`**: recorded when the
    /// address is a remote peer's outbox, ignored otherwise (an in-process peer's memory).
    ///
    /// # Errors
    ///
    /// A write past its outbox.
    pub(crate) fn wrote(
        &mut self,
        address: u64,
        (run, stride, runs): (usize, usize, usize),
    ) -> io::Result<()> {
        if let Some(write) = self.outboxes.write(address, (run, stride, runs))? {
            self.pending.push(write);
        }
        Ok(())
    }

    /// **The writes of a list of copies** `(destination, source, bytes)`, each a whole number of
    /// sixteen-byte quads as the copy moves it.
    ///
    /// # Errors
    ///
    /// A write past its outbox.
    pub(crate) fn wrote_ranges(&mut self, ranges: &[(u64, u64, usize)]) -> io::Result<()> {
        for (destination, _, bytes) in ranges {
            self.wrote(*destination, (bytes.div_ceil(16) * 16, 0, 1))?;
        }
        Ok(())
    }

    /// **Holds a segment to the writes recorded for it**: every argument of every dispatch that
    /// addresses a remote peer's outbox must lie inside a write the segment recorded, or a peer
    /// would read bytes that never crossed. A refusal names the program.
    ///
    /// # Errors
    ///
    /// An unrecorded write into a remote peer's outbox.
    pub(crate) fn check(&self, plan: &[crate::kernels::program::Dispatch]) -> io::Result<()> {
        match first_unrecorded(&self.outboxes, &self.pending, plan) {
            None => Ok(()),
            Some((program, peer, region, offset)) => Err(io::Error::other(format!(
                "{program} writes byte {offset} of rank {peer}'s region {region} and the segment \
                 recorded no write there: a remote peer would read bytes that never crossed"
            ))),
        }
    }

    /// Whether `rank` runs in another plugin instance.
    pub(crate) fn is_remote(&self, rank: usize) -> bool {
        self.link.is_remote(rank)
    }

    /// **Arms the proxy signals `slots` of every remote source** before this rank meets, as a pass
    /// arms its own bank's (the startup measurement's all-reduces, ADR-0049 slice S24-13b).
    ///
    /// # Errors
    ///
    /// A broken link, or a slot past a bank.
    pub(crate) fn arm(&self, slots: &[usize]) -> io::Result<()> {
        self.link.arm(slots)
    }

    /// **Queues the cut of handoff signal `signal`** with what its segment wrote, before the
    /// segment is published.
    ///
    /// # Errors
    ///
    /// A broken link.
    pub(crate) fn cut(&mut self, signal: usize) -> io::Result<()> {
        self.link
            .queue_cut(self.rank, signal, std::mem::take(&mut self.pending))
    }
}

/// **The first argument of `plan` that addresses an outbox no write of `pending` covers**: the
/// program's name, the peer, the region and the byte. `None` when every outbox address lies inside
/// a recorded write.
fn first_unrecorded(
    outboxes: &OutboxMap,
    pending: &[RemoteWrite],
    plan: &[crate::kernels::program::Dispatch],
) -> Option<(String, usize, u32, u64)> {
    plan.iter().find_map(|dispatch| {
        dispatch.arguments.iter().find_map(|(_, value)| {
            let (peer, region, offset) = outboxes.locate(*value)?;
            let covered = pending.iter().any(|write| {
                write.peer == peer
                    && write.region == region
                    && offset >= write.offset
                    && offset < write.offset + write.span()
            });
            (!covered).then(|| (dispatch.program.name(), peer, region, offset))
        })
    })
}

impl RemoteWrite {
    /// The bytes from the first run's start to the last run's end.
    const fn span(&self) -> u64 {
        (self.stride * self.runs.saturating_sub(1) + self.run) as u64
    }
}

/// The region a slot of `parity` is.
pub(crate) const fn slot_region(parity: usize) -> u32 {
    if parity & 1 == 0 {
        REGION_SLOT_EVEN
    } else {
        REGION_SLOT_ODD
    }
}

/// The region a buffer of logits rows is.
pub(crate) const LOGITS_REGION: u32 = REGION_LOGITS;

#[cfg(test)]
mod tests {
    use super::*;

    /// **A release never waits for a stalled relay** (review H1): with the writer held by a frame
    /// blocked on a relay that stops reading — a frozen peer behind it — `release` breaks the link
    /// (every proxy lowered, the meeting broken) at once and only then tries its own frames, and the
    /// link's drop shuts the stream through its own handle, which ends the blocked write.
    #[test]
    #[cfg(unix)]
    fn a_release_and_a_drop_do_not_wait_for_a_stalled_relay() {
        let (ours, theirs) = UnixStream::pair().expect("a pair");
        ours.set_write_timeout(Some(WRITE_TIMEOUT))
            .expect("a timeout");
        let shared = Arc::new(LinkShared {
            ranks: 2,
            local: 0..1,
            join_timeout: Duration::from_secs(5),
            writer: Mutex::new(ours.try_clone().expect("a writer")),
            closer: ours.try_clone().expect("a closer"),
            cause: Mutex::new(None),
            broken: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            regions: Mutex::new(Regions::default()),
            queues: vec![(Mutex::new(VecDeque::new()), Condvar::new())],
            meeting: Mutex::new(None),
            pongs: (Mutex::new(VecDeque::new()), Condvar::new()),
            agreed: (Mutex::new(Vec::new()), Condvar::new()),
        });
        // a frame far past the socket's buffer, which nobody reads: it holds the writer
        let blocked = {
            let shared = Arc::clone(&shared);
            std::thread::spawn(move || {
                let big = LinkFrameHeader::data(0, 1, 0, REGION_SLOT_EVEN, 0, (8 << 20, 0, 1))
                    .expect("a frame");
                let payload = vec![0; 8 << 20];
                loop {
                    shared.write(&big, &payload)?;
                }
                #[allow(unreachable_code)]
                Ok::<(), io::Error>(())
            })
        };
        std::thread::sleep(Duration::from_millis(500));
        assert!(
            shared.writer.try_lock().is_err(),
            "the writer is held by a blocked write"
        );
        let link = MemberLink {
            shared: Arc::clone(&shared),
            cards: Vec::new(),
            threads: Mutex::new(Vec::new()),
        };
        let started = Instant::now();
        link.release("a test of a stalled relay");
        assert!(shared.broken.load(Ordering::Acquire), "the link is broken");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "{:?}",
            started.elapsed()
        );
        drop(link);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
        // the blocked write ends with the stream's shutdown, not at its timeout
        assert!(blocked.join().expect("the writer's thread").is_err());
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
        drop(theirs);
    }

    /// A link of `local` of a group of `ranks`, its writer one end of a socket pair, read by a real
    /// `read_link` thread from the other pair's end, which the test writes the relay's frames into.
    #[cfg(unix)]
    fn test_link(
        ranks: usize,
        local: Range<usize>,
    ) -> (
        MemberLink,
        UnixStream,
        UnixStream,
        std::thread::JoinHandle<()>,
    ) {
        let (ours, relay_reads) = UnixStream::pair().expect("a pair");
        let (relay_writes, reader) = UnixStream::pair().expect("a pair");
        let shared = Arc::new(LinkShared {
            ranks,
            local: local.clone(),
            join_timeout: Duration::from_secs(5),
            writer: Mutex::new(ours.try_clone().expect("a writer")),
            closer: ours,
            cause: Mutex::new(None),
            broken: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            regions: Mutex::new(Regions::default()),
            queues: local
                .clone()
                .map(|_| (Mutex::new(VecDeque::new()), Condvar::new()))
                .collect(),
            meeting: Mutex::new(None),
            pongs: (Mutex::new(VecDeque::new()), Condvar::new()),
            agreed: (Mutex::new(Vec::new()), Condvar::new()),
        });
        let thread = {
            let shared = Arc::clone(&shared);
            std::thread::spawn(move || read_link(reader, &shared))
        };
        let link = MemberLink {
            shared,
            cards: Vec::new(),
            threads: Mutex::new(Vec::new()),
        };
        (link, relay_writes, relay_reads, thread)
    }

    #[cfg(unix)]
    fn agree_frame(source: u32, destination: u32, round: u64, payload: &[u8]) -> LinkFrameHeader {
        LinkFrameHeader {
            offset: round,
            payload: payload.len() as u32,
            ..LinkFrameHeader::of(LinkFrameKind::Agree, source, destination)
        }
    }

    /// **Every member answers the least pool of the group** (agreement round 3): a member of rank 0
    /// in a pair states `(5,069, 84,671)`, rank 1 states `(5,000, 84,700)`, and the answer is the least
    /// of each word; a statement that is not two words is refused by name. **Mutation.** Take the
    /// greatest, or this member's own: this fails.
    #[test]
    fn every_member_answers_the_least_pool_of_the_group() {
        let (link, mut relay, relay_reads, reader) = test_link(2, 0..1);
        let mut theirs = 5_000_u64.to_le_bytes().to_vec();
        theirs.extend_from_slice(&84_700_u64.to_le_bytes());
        write_frame(&mut relay, &agree_frame(1, 0, AGREE_POOL, &theirs), &theirs).expect("written");
        assert_eq!(
            link.agree_pool((5_069, 84_671)).expect("the least"),
            (5_000, 84_671)
        );
        drop((link, relay, relay_reads));
        let _ = reader.join();
        let (link, mut relay, relay_reads, reader) = test_link(2, 0..1);
        write_frame(
            &mut relay,
            &agree_frame(1, 0, AGREE_POOL, b"short"),
            b"short",
        )
        .expect("written");
        let refused = link.agree_pool((1, 1)).expect_err("not two words");
        assert!(refused.to_string().contains("not two words"), "{refused}");
        drop((link, relay, relay_reads));
        let _ = reader.join();
    }

    /// **An agreement round reads each remote rank once, whichever of this member's ranks it
    /// reached, and keeps a later round's statement for it** (ADR-0049 slice S24-13b): a member of
    /// ranks 0 and 1 in a group of four reads ranks 2 and 3's statements of round 1 — each sent to
    /// both its ranks — once each, in rank order, while rank 2's round 2, arrived first, waits for
    /// round 2; this member states its own to every remote rank from every rank of its own.
    ///
    /// **Mutation caught:** a statement counted once a copy, a later round answered early, or a
    /// statement of another payload by one rank accepted.
    #[test]
    #[cfg(unix)]
    fn an_agreement_round_reads_each_remote_rank_once() {
        let (link, mut relay, relay_reads, reader) = test_link(4, 0..2);
        for (source, destination, round, payload) in [
            (2_u32, 0_u32, 2_u64, &b"two-late"[..]),
            (2, 0, 1, b"two"),
            (2, 1, 1, b"two"),
            (3, 1, 1, b"three"),
            (3, 0, 1, b"three"),
        ] {
            write_frame(
                &mut relay,
                &agree_frame(source, destination, round, payload),
                payload,
            )
            .expect("written");
        }
        let answers = link.agree_round(1, b"ours").expect("round 1");
        assert_eq!(answers, vec![(2, b"two".to_vec()), (3, b"three".to_vec())]);
        // this member stated round 1 to ranks 2 and 3 from ranks 0 and 1: four frames
        let mut payload = Vec::new();
        let mut reading = relay_reads.try_clone().expect("a reader");
        for _ in 0..4 {
            let header = read_frame(&mut reading, &mut payload).expect("a statement");
            assert_eq!((header.kind, header.offset), (LinkFrameKind::Agree, 1));
            assert_eq!(payload, b"ours");
        }
        // round 2: rank 2's early statement is still there, rank 3's comes now
        write_frame(
            &mut relay,
            &agree_frame(3, 0, 2, b"three-late"),
            b"three-late",
        )
        .expect("written");
        let answers = link.agree_round(2, b"ours").expect("round 2");
        assert_eq!(
            answers,
            vec![(2, b"two-late".to_vec()), (3, b"three-late".to_vec())]
        );
        // a rank that states one round twice to one rank of this member breaks the link
        write_frame(&mut relay, &agree_frame(2, 0, 3, b"x"), b"x").expect("written");
        write_frame(&mut relay, &agree_frame(2, 0, 3, b"y"), b"y").expect("written");
        let refused = link.agree_round(3, b"ours").expect_err("broken");
        assert!(refused.to_string().contains("broken"), "{refused}");
        drop((link, relay, relay_reads));
        let _ = reader.join();
    }

    /// **A segment that writes a remote peer's outbox where it recorded nothing is caught**, and one
    /// whose every outbox address lies inside a recorded write passes — the net under the engines'
    /// write records (a write they forgot would otherwise reach the peer as stale bytes).
    #[test]
    fn a_segment_is_held_to_its_recorded_writes() {
        use crate::kernels::program::{Dispatch, Program};
        let mut map = OutboxMap::default();
        map.add(0x1000, 0x1000, 1, slot_region(1));
        let copy = |destination: u64| Dispatch {
            program: Program::CopyFlat,
            barrier: true,
            workgroups: 1,
            arguments: vec![(0, destination), (8, 0x9_0000), (16, 4)],
        };
        let recorded = map
            .write(0x1100, (64, 0, 1))
            .expect("a write")
            .expect("named");
        // every outbox address inside the record: held; a source outside every outbox is ignored
        assert_eq!(
            first_unrecorded(&map, &[recorded], &[copy(0x1100), copy(0x113f)]),
            None
        );
        // an address of the outbox past the record, and one with no record at all
        let past = first_unrecorded(&map, &[recorded], &[copy(0x1140)]).expect("caught");
        assert_eq!((past.1, past.2, past.3), (1, REGION_SLOT_ODD, 0x140));
        assert!(first_unrecorded(&map, &[], &[copy(0x1000)]).is_some());
        // a strided record covers its span, runs and gaps alike
        let strided = map
            .write(0x1200, (16, 256, 3))
            .expect("a write")
            .expect("named");
        assert_eq!(
            first_unrecorded(&map, &[strided], &[copy(0x1200 + 2 * 256)]),
            None
        );
        assert!(first_unrecorded(&map, &[strided], &[copy(0x1200 + 2 * 256 + 16)]).is_some());
    }

    #[test]
    fn a_write_is_named_by_its_outbox_and_refused_past_it() {
        let mut map = OutboxMap::default();
        map.add(0x1000, 0x100, 1, slot_region(0));
        map.add(0x2000, 0x400, 1, LOGITS_REGION);
        // an address of no outbox is an in-process peer's
        assert_eq!(map.write(0x9000, (16, 0, 1)).expect("none"), None);
        let write = map
            .write(0x1010, (32, 0, 1))
            .expect("a write")
            .expect("named");
        assert_eq!(
            write,
            RemoteWrite {
                peer: 1,
                region: REGION_SLOT_EVEN,
                offset: 0x10,
                run: 32,
                stride: 0,
                runs: 1
            }
        );
        let strided = map
            .write(0x2008, (8, 0x100, 4))
            .expect("a write")
            .expect("named");
        assert_eq!(
            (strided.region, strided.offset, strided.stride),
            (REGION_LOGITS, 8, 0x100)
        );
        // past the outbox: refused rather than sent short
        assert!(map.write(0x10f0, (32, 0, 1)).is_err());
        assert!(map.write(0x2008, (8, 0x100, 5)).is_err());
        // nothing written is nothing sent
        assert_eq!(map.write(0x1000, (0, 0, 1)).expect("none"), None);
    }
}
