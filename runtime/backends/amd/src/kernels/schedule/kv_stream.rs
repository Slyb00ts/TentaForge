// =============================================================================
// File: kv_stream.rs
// Description: The streamed KV ring of the one-budget pool's host store on one card (the memory
//              plan's section 3.6b, slice 2 of KV streaming): a decode or verify pass whose seats
//              hold store blocks copies each attention layer's slice-aligned store prefix into a
//              card bank on the SDMA queue while the layers before it compute, and the attention
//              reads that prefix from the bank (`fp8_dispatches_ring`) instead of over the link.
// Example: cargo test -p tenta-backend-amd --lib kv_stream
// =============================================================================

//! **Where the ring's memory comes from.** The banks are drawn from the one byte budget `P` at the
//! cut, once, beside the pool's arenas and records (the budget lists rings among what it holds,
//! ABI 50): a grant of [`KV_RING_BANKS`] banks of about [`KV_RING_BANK_BYTES`], mapped at once and
//! held for the engine's life, so the blocks the card backs are `P` less the banks. Only a pool that
//! cuts a host store holds them; every other pool, and a pass whose seats hold no store block, plans
//! and submits exactly what it did before. The ring's row table (one `u32` a slot, the identity) and
//! its ready signals are host memory, beside the block table, and the SDMA queue's own buffers are a
//! few pages; none of them is card memory.
//!
//! **The order.** Every bank holds the same slots for the same blocks in every layer: seat by seat,
//! each seat's leading store blocks from its first block, as many whole slices of its own split rule
//! as the bank holds, so a seat's ring row is the identity table from its first slot and its ring
//! span is the slices wholly inside its store prefix. Layer `a` is copied into bank `a % banks`. The
//! pass is cut before each attention layer's first ring span, on the plain `submit_segment` road:
//! the host arms every layer's ready signal, queues the first `banks` layers' copies on the SDMA
//! queue (each ends in a fence that lowers its ready signal), and submits the segments in order, the
//! segment of layer `a` gated on the device by its ready signal. A segment the host has seen
//! complete has consumed its bank, so the copy of layer `a + banks` is queued then: it runs while the
//! layers before it compute. Nothing that does not fit the bank, or does not end on a slice, moves:
//! the attention reads it in place over the link, as before. Prompt passes are not streamed.
//!
//! **Bits.** A ring span reads the same bytes at the same positions in the same order, and the fold
//! is the one fold over every slice (T8), so every row is the in-place road's bit for bit; the
//! folded step is not taken on a streamed pass (one pair of dispatches a run), whose rows are its
//! seats' own dispatches.

use super::{
    FP8_TARGET, Fp8Ring, Fp8Run, Fp8Slicing, ScheduleEngine, fp8_run_parts, fp8_split_rule,
    shape_single_plan,
};
use crate::kernels::chunk::{KV_BLOCK_POSITIONS, RowVa};
use crate::kernels::kv_ring::{CopyRun, RingTable, Staged, copy_runs};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::ring_queue::RingSignals;
use crate::memory::{MemoryBuffer, MemoryKind, PoolLedger};
use crate::queue::sdma::{COPY_BYTES_MOST, SdmaQueue, copy_linear, fence_write, poll_not_equal};
use crate::submit::NativeContext;
use std::io;
use std::mem::ManuallyDrop;
use std::time::Duration;

/// **Banks of the ring**: two, so the copy of the next attention layer runs while one is read.
pub(crate) const KV_RING_BANKS: usize = 2;

/// **The bytes of one bank** (keys and values of every slot): about what one layer's copy moves at
/// the link's rate (28.9 GB/s) behind the three recurrent layers before it (about 1.7 ms on the 27B),
/// so a bank holds what the overlap can hide; a longer prefix is read in place past it.
pub(crate) const KV_RING_BANK_BYTES: u64 = 48 << 20;

/// **Copy runs a layer's fetch carries at most**: a store whose blocks are scattered past this
/// streams fewer seats, the rest read in place; fewer where a pass's packets would not fit the SDMA
/// ring ([`ring_runs_most`]).
const RING_COPY_RUNS_MOST: usize = 64;

/// **What the host writes into a consumed signal the copy queue polls when a pass fails**: not the
/// armed one, so the copy queue's not-equal poll goes on, and not zero, so no compute gate on it (a
/// tensor group's handoff) opens; a decrement that still comes leaves it neither.
pub(crate) const RING_RELEASED: u64 = 0x1000;

/// **The copy runs a layer may carry so a whole pass of `layers` attention layers is one SDMA
/// submission**: every layer a poll, two linear copies a run and a fence, and the submission's own
/// fence, inside the ring ([`crate::queue::sdma::RING_BYTES`]); at most [`RING_COPY_RUNS_MOST`].
///
/// # Errors
///
/// **The slots a bank holds**: [`KV_RING_BANK_BYTES`] of blocks of `block_bytes` (keys, values),
/// cut to whole slices of the FP8 split rule; zero for a block of no bytes.
fn ring_bank_blocks(block_bytes: [u64; 2]) -> usize {
    let per_block = block_bytes[0] + block_bytes[1];
    let slice_blocks = (1usize << fp8_split_rule(FP8_TARGET).least_shift) / KV_BLOCK_POSITIONS;
    usize::try_from(KV_RING_BANK_BYTES / per_block.max(1)).unwrap_or(0) / slice_blocks
        * slice_blocks
}

/// The rows a bank is cut at: its slots and the rows a kernel reads past a run.
fn ring_bank_rows(block_bytes: [u64; 2], slack_blocks: usize) -> usize {
    ring_bank_blocks(block_bytes) + slack_blocks.max(1)
}

/// **The card blocks `charged` bytes of banks would back** over `layers` attention layers' two
/// arenas: what the pool's reach gives up for the ring.
fn ring_card_blocks_of(charged: u64, block_bytes: [u64; 2], layers: usize) -> usize {
    let per_block = (block_bytes[0] + block_bytes[1]).max(1);
    usize::try_from(charged.div_ceil((layers as u64).max(1) * per_block)).unwrap_or(usize::MAX)
}

/// **The card blocks a ring of these blocks takes off the pool's reach** ([`KvStream::open`]'s
/// figure, its banks' bytes rounded up to the budget's `granule`), a function of the rank's shape
/// and the budget's granule alone: what a rank of a tensor group whose card refused its ring still
/// takes off its reach, so every rank of the group holds one reach whatever happens to its ring.
/// Zero where no ring can be cut (no layer, no block).
pub(crate) fn ring_card_blocks(
    block_bytes: [u64; 2],
    slack_blocks: usize,
    layers: usize,
    granule: u64,
) -> usize {
    match ring_charge(block_bytes, slack_blocks, layers, granule) {
        0 => 0,
        charged => ring_card_blocks_of(charged, block_bytes, layers),
    }
}

/// **The bytes of `P` a ring of these blocks is charged** (its banks rounded up to the budget's
/// `granule`), zero where no ring can be cut: a function of the rank's shape and the granule, so
/// whether `P` can hold the ring is decided alike on every rank of a group.
pub(crate) fn ring_charge(
    block_bytes: [u64; 2],
    slack_blocks: usize,
    layers: usize,
    granule: u64,
) -> u64 {
    let per_block = block_bytes[0] + block_bytes[1];
    if layers == 0 || per_block == 0 || ring_bank_blocks(block_bytes) == 0 {
        return 0;
    }
    let bytes = KV_RING_BANKS as u64 * ring_bank_rows(block_bytes, slack_blocks) as u64 * per_block;
    let granule = granule.max(1);
    bytes.div_ceil(granule) * granule
}

/// A layer count whose passes cannot carry one run a layer, refused by name.
pub(crate) fn ring_runs_most(layers: usize) -> io::Result<usize> {
    use crate::queue::sdma::{COPY_DWORDS, FENCE_DWORDS, POLL_DWORDS, RING_BYTES};
    let room = (RING_BYTES / 4).saturating_sub(FENCE_DWORDS);
    let per_layer = room / layers.max(1);
    let runs = per_layer.saturating_sub(POLL_DWORDS + FENCE_DWORDS) / (2 * COPY_DWORDS);
    if layers == 0 || runs == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "a KV ring over {layers} attention layers: one pass's copies do not fit the {} \
                 bytes of the SDMA ring",
                RING_BYTES
            ),
        ));
    }
    Ok(runs.min(RING_COPY_RUNS_MOST))
}

/// How long the host waits for the copy queue before it calls the queue lost.
const RING_WAIT: Duration = Duration::from_secs(60);

/// How long the next pass waits for the copy queue a failed pass left before the ring is given up.
const RING_RECOVERY_WAIT: Duration = Duration::from_secs(2);

/// How long a streamed pass on one card waits for its last segment.
const PASS_WAIT: Duration = Duration::from_secs(120);

/// **The ring of one card**: the SDMA queue, a ready signal an attention layer, the banks (drawn
/// from `P`), the identity row table, and the counters a card test reads.
pub(crate) struct KvStream {
    sdma: SdmaQueue,
    signals: RingSignals,
    /// Freed at drop with the grant given back, or kept mapped and charged where a queue may still
    /// read it ([`Self::lost`]).
    banks: ManuallyDrop<MemoryBuffer>,
    table: ManuallyDrop<MemoryBuffer>,
    /// The budget the banks were granted from.
    ledger: PoolLedger,
    /// Whether a queue may still touch the banks (a copy or a gated segment that did not finish):
    /// the banks are then never freed and their bytes stay charged.
    lost: bool,
    /// Slots a bank holds ring spans in (a whole number of the shortest slice's blocks).
    bank_blocks: usize,
    /// Bytes of a block's keys and of its values in one layer.
    block_bytes: [u64; 2],
    /// Bytes from one bank to the next (its keys' rows, then its values').
    bank_stride: u64,
    /// The rows of keys (and of values) a bank holds: its slots and the slack a kernel reads past.
    bank_rows: usize,
    /// Attention layers, a ready and a consumed signal each (`a` and `layers + a`).
    layers: usize,
    /// The last SDMA submission not yet waited for.
    last: Option<u64>,
    /// Whether a pass's copies were queued and the pass has not finished: one that is still set when
    /// the next pass comes failed.
    in_pass: bool,
    /// The consumed signals the pass in flight's copies poll (this card's own on one card, the
    /// group's handoffs on a tensor group), released by the host when the pass fails.
    polled: Vec<u64>,
    /// Copy runs a layer carries at most ([`ring_runs_most`]).
    runs_most: usize,
    /// The bytes of `P` the banks hold.
    charged: u64,
    /// The card blocks those bytes would back over every attention layer, taken off the pool's
    /// reach at the cut ([`Self::card_blocks`]).
    card_blocks: usize,
    /// Streamed passes and the layer blocks they copied, since the cut.
    passes: u64,
    copied: u64,
}

impl KvStream {
    /// **Cuts the ring** for `layers` attention layers whose blocks are `block_bytes` (keys,
    /// values), `slack_blocks` the rows a kernel reads past a block run: the SDMA queue, the
    /// signals and the table first, then the banks against a grant of `ledger`, mapped at once.
    ///
    /// # Errors
    ///
    /// A queue or an allocation the card refuses, or a budget with no room for the banks (nothing
    /// is taken from it then).
    pub(crate) fn open(
        context: &NativeContext,
        ledger: &PoolLedger,
        block_bytes: [u64; 2],
        slack_blocks: usize,
        layers: usize,
    ) -> io::Result<Self> {
        let per_block = block_bytes[0] + block_bytes[1];
        let bank_blocks = ring_bank_blocks(block_bytes);
        if layers == 0 || per_block == 0 || bank_blocks == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a ring of no layer, no block or no slice",
            ));
        }
        let runs_most = ring_runs_most(layers)?;
        let bank_rows = ring_bank_rows(block_bytes, slack_blocks);
        let bank_stride = bank_rows as u64 * per_block;
        let sdma = SdmaQueue::create(context)?;
        let signals = RingSignals::open(context, 2 * layers)?;
        let identity: Vec<u8> = (0..bank_rows as u32).flat_map(u32::to_le_bytes).collect();
        let mut table =
            MemoryBuffer::allocate(context, identity.len() as u64, MemoryKind::HostData)?;
        table.write(0, &identity)?;
        let bytes = KV_RING_BANKS as u64 * bank_stride;
        let grant = ledger.request(bytes).map_err(|shortfall| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!(
                    "the one budget holds {} bytes free of the {} the KV ring's banks take",
                    shortfall.free, shortfall.asked
                ),
            )
        })?;
        let charged = grant.bytes();
        let mut banks = match MemoryBuffer::allocate(context, charged, MemoryKind::DeviceData) {
            Ok(banks) => banks,
            Err(error) => {
                ledger.cancelled(grant);
                return Err(error);
            }
        };
        ledger.mapped(grant);
        // the banks' bytes are the grant's (ADR-0069 step 2a)
        banks.hold_as(ledger.holding());
        let card_blocks = ring_card_blocks_of(charged, block_bytes, layers);
        Ok(Self {
            sdma,
            signals,
            banks: ManuallyDrop::new(banks),
            table: ManuallyDrop::new(table),
            ledger: ledger.clone(),
            lost: false,
            card_blocks,
            bank_blocks,
            block_bytes,
            bank_stride,
            bank_rows,
            layers,
            last: None,
            in_pass: false,
            polled: Vec::new(),
            runs_most,
            charged,
            passes: 0,
            copied: 0,
        })
    }

    /// The bytes of `P` the banks hold.
    pub(crate) const fn charged(&self) -> u64 {
        self.charged
    }

    /// **The card blocks the banks' bytes would back** over every attention layer's two arenas:
    /// what the pool's reach gives up at the cut, so a promise and the free blocks never count a
    /// block `P` cannot back beside the ring.
    pub(crate) const fn card_blocks(&self) -> usize {
        self.card_blocks
    }

    /// Whether the banks are kept charged because a queue may still touch them.
    pub(crate) const fn lost(&self) -> bool {
        self.lost
    }

    /// Slots a bank holds.
    pub(crate) const fn bank_blocks(&self) -> usize {
        self.bank_blocks
    }

    /// `(passes streamed, layer blocks copied)` since the cut.
    pub(crate) const fn counters(&self) -> (u64, u64) {
        (self.passes, self.copied)
    }

    /// Bank `bank`'s keys and values.
    fn bank(&self, bank: usize) -> (u64, u64) {
        let keys = self.banks.va() + bank as u64 * self.bank_stride;
        (keys, keys + self.bank_rows as u64 * self.block_bytes[0])
    }

    /// **Waits for the copy queue's last submission**, if one is outstanding.
    fn settle(&mut self) -> io::Result<()> {
        self.settle_within(RING_WAIT)
    }

    fn settle_within(&mut self, wait: Duration) -> io::Result<()> {
        match self.last.take() {
            Some(at) => self.sdma.wait(at, wait),
            None => Ok(()),
        }
    }

    /// Layer `layer`'s ready signal: the copy into its bank lowers it, its attention's segment waits
    /// on it.
    pub(crate) fn ready(&self, layer: usize) -> u64 {
        self.signals.va(layer)
    }

    /// Layer `layer`'s consumed signal on one card: its attention's segment lowers it once it has
    /// retired, the copy that reuses its bank waits for it.
    fn consumed(&self, layer: usize) -> u64 {
        self.signals.va(self.layers + layer)
    }

    /// **Queues every layer's fetch of a pass** (`arenas` the layers' key and value arenas) as one
    /// SDMA submission, all or nothing: every ready signal and this card's consumed signals armed,
    /// then each layer's copies, the copy into a reused bank behind a poll of `consumed[layer - banks]`
    /// leaving its armed value (the signal the segment that read the bank lowers once it has
    /// retired), each ending in the fence that lowers its ready signal. The copy queue runs ahead of
    /// the compute queue as far as the banks let it, and nothing waits on the host. A refusal queues
    /// nothing.
    fn queue_pass(
        &mut self,
        runs: &[CopyRun],
        arenas: &[(u64, u64)],
        consumed: &[u64],
    ) -> io::Result<()> {
        if self.in_pass {
            return Err(io::Error::other("a ring pass is still in flight"));
        }
        if arenas.len() > self.layers || consumed.len() != arenas.len() {
            return Err(io::Error::other(
                "a ring pass of more layers than its signals",
            ));
        }
        if runs.len() > self.runs_most {
            return Err(io::Error::other(format!(
                "a ring pass of {} copy runs a layer, past the {} its SDMA ring holds",
                runs.len(),
                self.runs_most
            )));
        }
        self.settle()?;
        let mut packets = Vec::new();
        let mut blocks = 0u64;
        let mut polled = Vec::new();
        for (layer, arena) in arenas.iter().enumerate() {
            let after = layer.checked_sub(KV_RING_BANKS).map(|read| consumed[read]);
            polled.extend(after);
            blocks += self.fetch_packets(&mut packets, layer, runs, *arena, after)?;
        }
        let room = crate::queue::sdma::RING_BYTES / 4 - crate::queue::sdma::FENCE_DWORDS;
        if packets.len() > room {
            return Err(io::Error::other(format!(
                "a ring pass of {} SDMA dwords, past the {room} its ring holds",
                packets.len()
            )));
        }
        for layer in 0..arenas.len() {
            self.signals.arm(layer)?;
            self.signals.arm(self.layers + layer)?;
        }
        self.last = Some(self.sdma.submit(&packets)?);
        self.in_pass = true;
        self.polled = polled;
        self.copied += blocks;
        Ok(())
    }

    /// **Layer `layer`'s fetch, appended to `packets`** (`arena` its keys and values): behind a poll
    /// of `after`'s value word leaving one where the bank was read before, every run's keys and
    /// values into the layer's bank, then the fence that lowers its ready signal. Answers the blocks.
    fn fetch_packets(
        &self,
        packets: &mut Vec<u32>,
        layer: usize,
        runs: &[CopyRun],
        (keys, values): (u64, u64),
        after: Option<u64>,
    ) -> io::Result<u64> {
        let (bank_keys, bank_values) = self.bank(layer % KV_RING_BANKS);
        if let Some(signal) = after {
            packets.extend(poll_not_equal(signal + 8, 1));
        }
        let mut blocks = 0u64;
        for run in runs {
            for (source, destination, bytes) in [
                (keys, bank_keys, self.block_bytes[0]),
                (values, bank_values, self.block_bytes[1]),
            ] {
                let total = u64::from(run.blocks) * bytes;
                let from = source + u64::from(run.first_block) * bytes;
                let to = destination + u64::from(run.first_slot) * bytes;
                let mut at = 0u64;
                while at < total {
                    let count = (total - at).min(COPY_BYTES_MOST as u64);
                    packets.extend(copy_linear(to + at, from + at, count as usize)?);
                    at += count;
                }
            }
            blocks += u64::from(run.blocks);
        }
        packets.extend(fence_write(self.signals.va(layer) + 8, 0));
        Ok(blocks)
    }

    /// **Ends a pass that ran**: its copies waited for.
    fn finish_pass(&mut self) -> io::Result<()> {
        self.settle()?;
        self.in_pass = false;
        self.polled.clear();
        self.passes += 1;
        // `--diagnostics round-trace`: the round that streamed names the ring beside the host's line
        if tenta_device::hot_trace::round_trace() {
            eprintln!(
                "tenta-backend-amd round_trace kv_ring ring_passes={} ring_layer_blocks={}",
                self.passes, self.copied
            );
        }
        Ok(())
    }

    /// Whether `signal` is one of this card's own ring signals.
    fn owns(&self, signal: u64) -> bool {
        (0..2 * self.layers).any(|slot| self.signals.va(slot) == signal)
    }

    /// **Opens every gate of this card's signals** (a failed pass): its ready signals lowered to zero
    /// (a segment gated on one runs) and its consumed signals set to [`RING_RELEASED`] (a copy polling
    /// one goes on; a decrement still to come leaves it released), so no segment and no copy waits on
    /// a pass that will not come. Answers the polled signals that are not this card's (a tensor
    /// group's handoffs, which the engine releases).
    fn open_gates(&mut self) -> Vec<u64> {
        for layer in 0..self.layers {
            let _ = self.signals.lower(layer);
            let _ = self.signals.set(self.layers + layer, RING_RELEASED);
        }
        self.polled
            .iter()
            .copied()
            .filter(|signal| !self.owns(*signal))
            .collect()
    }

    /// **Waits a bounded time for a failed pass's copies** once every gate is open: the ring at rest
    /// again, or lost (kept charged) where the copy queue does not answer.
    fn settle_released(&mut self) -> bool {
        let settled = self.settle_within(RING_RECOVERY_WAIT).is_ok();
        if settled {
            self.in_pass = false;
            self.polled.clear();
        } else {
            self.lost = true;
        }
        settled
    }
}

impl Drop for KvStream {
    /// The copy queue waited for; then the banks freed and their grant given back, or, where a
    /// queue may still touch them, kept mapped and charged (ADR-0032).
    fn drop(&mut self) {
        // a pass that never finished: its own gates opened and a bounded wait (the engine released
        // a tensor group's handoffs before it dropped the ring)
        let settled = if self.in_pass {
            let _ = self.open_gates();
            self.settle_released()
        } else {
            self.settle().is_ok()
        };
        if !settled {
            self.lost = true;
        }
        // Safety: taken once, here.
        let (banks, table) = unsafe {
            (
                ManuallyDrop::take(&mut self.banks),
                ManuallyDrop::take(&mut self.table),
            )
        };
        if self.lost {
            crate::kernels::group::keep_mapped(banks);
            crate::kernels::group::keep_mapped(table);
            return;
        }
        // the banks' bytes leave the budget once the card retires them where another workspace
        // shares it (`PoolLedger::give_back_parked`), at once alone
        let (handle, retention) = (banks.handle(), std::sync::Arc::clone(banks.retention()));
        drop(banks);
        drop(table);
        let _ = self
            .ledger
            .give_back_parked(handle, self.charged, &retention);
    }
}

/// **What one pass streams**: a ring (row, store positions) for each FP8 run of the pass, the copy
/// runs every layer makes (the same blocks into the same slots in every layer), and each bank's keys
/// and values.
pub(crate) struct StreamPass {
    rings: Vec<Option<(RowVa, usize)>>,
    runs: Vec<CopyRun>,
    banks: [(u64, u64); KV_RING_BANKS],
    /// Each attention layer's ready signal.
    ready: Vec<u64>,
}

impl StreamPass {
    /// Attention layer `layer`'s ready signal (the gate of the segment holding its attention).
    pub(crate) fn ready(&self, layer: usize) -> Option<u64> {
        self.ready.get(layer).copied()
    }

    /// The rings of attention layer `layer`'s runs: its bank's keys and values.
    pub(crate) fn rings(&self, layer: usize) -> Vec<Option<Fp8Ring>> {
        let (keys, values) = self.banks[layer % KV_RING_BANKS];
        self.rings
            .iter()
            .map(|ring| {
                ring.map(|(row, host_positions)| Fp8Ring {
                    keys,
                    values,
                    row,
                    host_positions,
                })
            })
            .collect()
    }
}

/// **Where a streamed plan is cut**: before the first ring span of each attention layer, a ring span
/// being an FP8 or half-cache attention dispatch whose keys are a bank's; consecutive layers read
/// different banks, so a layer begins where the bank read changes.
fn ring_cuts(plan: &[Dispatch], banks: &[(u64, u64)]) -> Vec<usize> {
    let mut cuts = Vec::new();
    let mut last = None;
    for (index, dispatch) in plan.iter().enumerate() {
        if !matches!(
            dispatch.program,
            Program::AttentionFp8
                | Program::AttentionFp8Shared3
                | Program::AttentionFp8Shared4
                | Program::AttentionFp8Shared5
                | Program::AttentionFp8Shared6
                | Program::AttentionWide
        ) {
            continue;
        }
        let keys = dispatch
            .arguments
            .iter()
            .find(|(at, _)| *at == 16)
            .map(|(_, value)| *value);
        let bank = banks.iter().position(|(bank, _)| Some(*bank) == keys);
        if bank.is_some() && bank != last {
            cuts.push(index);
            last = bank;
        }
    }
    cuts
}

/// **What every row's half-cache decode attention of a layer reads** (`wide_stream_dispatches`): the
/// attended rows and the queries (a row's `heads` heads of `head_dim` after the row before), the
/// layer's arenas, the grouping, the cache row and the scale, and the slice buffers (a row's region of
/// [`super::MAX_ATTENTION_SLICES`] slices after the row before), as the batched step's fold cuts them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WideLayer {
    pub(crate) attended: u64,
    pub(crate) query: u64,
    pub(crate) keys: u64,
    pub(crate) values: u64,
    pub(crate) heads: usize,
    pub(crate) group: usize,
    pub(crate) head_dim: usize,
    pub(crate) cache_row: usize,
    pub(crate) scale: f32,
    pub(crate) slice_rows: u64,
    pub(crate) slice_pairs: u64,
    pub(crate) slice_counters: u64,
}

/// **The half cache's decode attention of a streamed layer, a dispatch a row** (the KV ring over
/// the `AttentionWide` program): row `r` at `rows[r] = (its seat's block-table row, its position)`
/// reaches `reach(position + 1)` positions in `slices(reach)` slices of `per` positions, with every
/// argument the batched step's fold gives it, so its workgroups run the folded dispatch's row with
/// the same scalars. A row whose ring holds whole slices `[0, k)` (`k = ring positions / per`, at
/// most one short of its slices) is two dispatches: those slices read through the ring's keys,
/// values and row, and the rest from the layer's arenas through the pool's row, the word at `0x34`
/// (the program's workgroup base, added to the identifier before it is divided into slice and head)
/// set to `k * heads`, so every slice's record stands at its absolute slice and the head's last
/// slice folds every record in slice order, as one dispatch does. Only the first dispatch keeps the
/// barrier: the rows' records and outputs are their own.
pub(crate) fn wide_stream_dispatches(
    layer: WideLayer,
    rows: &[(RowVa, usize)],
    rings: &[Option<Fp8Ring>],
    reach: impl Fn(usize) -> usize,
    slices: impl Fn(usize) -> usize,
) -> Vec<Dispatch> {
    let head_row = (layer.heads * layer.head_dim * 4) as u64;
    let slice_row = (super::MAX_ATTENTION_SLICES * layer.heads * layer.head_dim * 4) as u64;
    let slice_pair = (super::MAX_ATTENTION_SLICES * layer.heads * 2 * 4) as u64;
    let counter_row = (layer.heads * 4) as u64;
    let mut plan = Vec::with_capacity(2 * rows.len());
    for (index, (row, position)) in rows.iter().enumerate() {
        let at = index as u64;
        let reach = reach(position + 1);
        let slices = slices(reach).max(1);
        let per = reach.div_ceil(slices).next_multiple_of(8);
        let arguments = crate::kernels::qwen::attention_sliced_arguments(
            layer.attended + at * head_row,
            layer.query + at * head_row,
            layer.keys,
            layer.values,
            reach,
            layer.heads,
            layer.group,
            layer.cache_row,
            layer.scale,
            0,
            false,
            layer.slice_rows + at * slice_row,
            layer.slice_pairs + at * slice_pair,
            layer.slice_counters + at * counter_row,
            slices,
            per,
            *row,
        );
        let whole = Dispatch {
            program: Program::AttentionWide,
            barrier: index == 0,
            workgroups: (layer.heads * slices) as u32,
            arguments,
        };
        let ring = rings
            .get(index)
            .copied()
            .flatten()
            .map(|ring| (ring, (ring.host_positions / per).min(slices - 1)))
            .filter(|(_, held)| *held > 0);
        let Some((ring, held)) = ring else {
            plan.push(whole);
            continue;
        };
        let mut span = whole.clone();
        span.workgroups = (layer.heads * held) as u32;
        for argument in &mut span.arguments {
            match argument.0 {
                16 => argument.1 = ring.keys,
                24 => argument.1 = ring.values,
                112 => argument.1 = ring.row.argument(112).1,
                _ => {}
            }
        }
        let mut rest = whole;
        rest.barrier = false;
        rest.workgroups = (layer.heads * (slices - held)) as u32;
        for argument in &mut rest.arguments {
            if argument.0 == 52 {
                argument.1 = (held * layer.heads) as u64;
            }
        }
        plan.push(span);
        plan.push(rest);
    }
    plan
}

/// **How a pass's rows are cut into slices**, which decides what of a seat's store prefix a ring
/// span can read: the FP8 cache's split rule over `kv_heads` key heads, or the half cache's cut of a
/// row standing at a position (its slices and positions to a slice).
#[derive(Clone, Copy)]
pub(crate) enum RingSlicing<'a> {
    Fp8 { kv_heads: usize },
    Wide(&'a dyn Fn(usize) -> (usize, usize)),
}

/// **The attention dispatches a streamed half-cache pass may add at most** (`wide_stream_dispatches`,
/// two a row a layer where the folded road dispatches one a layer): a quarter of the argument arena
/// ([`crate::kernels::program::MAX_DISPATCHES`]), so a pass whose own plan holds the other three
/// quarters still fits. A pass of more rows is planned in place.
pub(crate) const WIDE_STREAM_DISPATCHES_MOST: usize = crate::kernels::program::MAX_DISPATCHES / 4;

/// Whether a half-cache pass of `rows` rows over `layers` attention layers may stream.
#[must_use]
pub(crate) const fn wide_pass_streams(rows: usize, layers: usize) -> bool {
    2 * rows * layers <= WIDE_STREAM_DISPATCHES_MOST
}

/// A run's slots in a bank: `(first slot, blocks)`, `None` for a run that streams nothing.
type SeatSlots = Option<(usize, usize)>;

/// **The streamed slots of the seats of a pass**: for each run (its seat in `seats`), the seat's
/// leading store blocks (`leading`) cut to whole slices of its longest part's split and to what the
/// bank has left, seat after seat, each seat once; `None` a run with none.
fn place_seats(
    runs: &[Fp8Run],
    seats: &[usize],
    leading: &dyn Fn(usize) -> io::Result<Vec<u32>>,
    slicing: RingSlicing<'_>,
    (bank_blocks, runs_most): (usize, usize),
) -> io::Result<(Vec<SeatSlots>, Vec<Staged>)> {
    let mut placed: Vec<(usize, SeatSlots)> = Vec::new();
    let mut staged: Vec<Staged> = Vec::new();
    let mut next = 0usize;
    let mut answer = Vec::with_capacity(runs.len());
    for &seat in seats.iter().take(runs.len()) {
        if let Some((_, slots)) = placed.iter().find(|(held, _)| *held == seat) {
            answer.push(*slots);
            continue;
        }
        let blocks = leading(seat)?;
        // **No block the pass writes is staged**: a verify run is mapped through its last row, so a
        // spill may have moved the block of its first rows into the store, and the ring would hold
        // that block as it stood before the pass appended to it. Every run of the seat bounds the
        // take at the block its first row writes in.
        let seat_runs = || runs.iter().zip(seats).filter(|(_, held)| **held == seat);
        let written = seat_runs()
            .map(|(run, _)| run.first_position / KV_BLOCK_POSITIONS)
            .min()
            .unwrap_or(0);
        // the FP8 cache's ring span is whole slices of its split rule; the half cache's slices are
        // a row's reach over its slice count, cut where the ring ends (`wide_stream_dispatches`)
        let room = blocks.len().min(written).min(bank_blocks - next);
        let take = match slicing {
            RingSlicing::Fp8 { kv_heads } => {
                let shift = seat_runs()
                    .flat_map(|(run, _)| fp8_run_parts(run, Fp8Slicing::Rows, kv_heads))
                    .map(|(_, shift)| shift)
                    .max()
                    .unwrap_or(0);
                let slice_blocks = ((1usize << shift) / KV_BLOCK_POSITIONS).max(1);
                room / slice_blocks * slice_blocks
            }
            // a row's ring span is its whole slices inside the prefix, at most one short of its
            // own; the take is the blocks the widest span of the seat's rows reads, none where no row
            // of it reads one (nothing is copied that no dispatch reads)
            RingSlicing::Wide(cut) => seat_runs()
                .map(|(run, _)| {
                    let (slices, per) = cut(run.first_position);
                    let held =
                        (room * KV_BLOCK_POSITIONS / per.max(1)).min(slices.saturating_sub(1));
                    (held * per).div_ceil(KV_BLOCK_POSITIONS)
                })
                .max()
                .unwrap_or(0),
        };
        let mut slots = None;
        if take > 0 {
            let mut more: Vec<Staged> = blocks[..take]
                .iter()
                .enumerate()
                .map(|(at, &block)| Staged {
                    block,
                    slot: (next + at) as u32,
                    copy: true,
                })
                .collect();
            let mut candidate = staged.clone();
            candidate.append(&mut more);
            if copy_runs(&candidate).len() <= runs_most {
                staged = candidate;
                slots = Some((next, take));
                next += take;
            }
        }
        placed.push((seat, slots));
        answer.push(slots);
    }
    Ok((answer, staged))
}

impl ScheduleEngine {
    /// **The KV ring now** (a card test's reading): `(passes streamed, layer blocks copied, bytes of
    /// `P` its banks hold)`; `None` where no ring was cut.
    #[cfg(test)]
    pub(crate) fn kv_ring(&self) -> Option<(u64, u64, u64)> {
        self.kv_stream.as_ref().map(|ring| {
            let (passes, copied) = ring.counters();
            (passes, copied, ring.charged())
        })
    }

    /// **Maps every free card block to `seat`** (a card test's stand-in for other requests holding the
    /// card): its promise and row grow over them, nothing is written. Answers the free blocks before
    /// and after.
    #[cfg(test)]
    pub(crate) fn drain_free_kv_blocks_for_a_test(
        &mut self,
        seat: usize,
    ) -> io::Result<(usize, usize)> {
        let free = self.pool.table.free_blocks();
        if free > 0 {
            let held = self.pool.table.held(seat).map_err(io::Error::other)?;
            let reach = (held + free) * KV_BLOCK_POSITIONS;
            self.pool
                .table
                .reserve(seat, reach)
                .map_err(io::Error::other)?;
            let mapped = self
                .pool
                .table
                .map_and_row(seat, reach)
                .map_err(io::Error::other)?;
            if let Some(row) = mapped.to_send() {
                self.block_table.write(mapped.at(), row)?;
            }
        }
        Ok((free, self.pool.table.free_blocks()))
    }

    /// **Whether a pass may stream through the ring at all**: a ring cut, one whole card or a
    /// tensor group, in this process or a member of one across instances (no stage, no grid), no
    /// priced timing and no streamed weight layer.
    pub(super) fn streams_kv(&self) -> bool {
        self.kv_stream.is_some()
            // while a seat is staged its passes are cut for the window alone (`kv_stage`)
            && self.pool.table.staged_regions().is_empty()
            && self.pool.table.has_store()
            && self.pool.table.store_held() > 0
            && self.tensor_streams_kv()
            && !self.pipeline_stage()
            && self.grid.is_none()
            && self.timing.is_none()
            && self.weights.streamed_bytes() == 0
    }

    /// **The ring plan of a stepping pass** (decode steps and verify runs over the FP8 cache):
    /// `None` where nothing streams, so the pass is the in-place road's.
    pub(super) fn stream_pass(
        &self,
        runs: &[Fp8Run],
        seats: &[usize],
        slicing: RingSlicing<'_>,
    ) -> io::Result<Option<StreamPass>> {
        let Some(stream) = self.kv_stream.as_ref().filter(|_| self.streams_kv()) else {
            return Ok(None);
        };
        let base = self.pool.table.store_base();
        let leading = |seat: usize| -> io::Result<Vec<u32>> {
            let held = self.pool.table.held(seat).map_err(io::Error::other)?;
            let row = self
                .pool
                .table
                .region_blocks(seat, held)
                .map_err(io::Error::other)?;
            Ok(row
                .into_iter()
                .take_while(|block| *block as usize >= base)
                .collect())
        };
        let (slots, staged) = place_seats(
            runs,
            seats,
            &leading,
            slicing,
            (stream.bank_blocks, stream.runs_most),
        )?;
        if staged.is_empty() {
            return Ok(None);
        }
        let table = RingTable {
            va: stream.table.va(),
            row_bytes: 4,
        };
        Ok(Some(StreamPass {
            rings: slots
                .iter()
                .map(|slots| {
                    slots.map(|(first, blocks)| {
                        (RowVa::staged(table.row(first)), blocks * KV_BLOCK_POSITIONS)
                    })
                })
                .collect(),
            runs: copy_runs(&staged),
            banks: [stream.bank(0), stream.bank(1)],
            ready: (0..self.working.keys.len().min(stream.layers))
                .map(|layer| stream.ready(layer))
                .collect(),
        }))
    }

    /// **Takes back a ring a failed pass left in flight** (its copies queued, its pass never
    /// finished): every gate it waits on opened ([`Self::release_kv_pass`]), and the ring given up
    /// where the copy queue does not answer within a bounded wait, so the pass reads in place. Nothing
    /// for a ring at rest.
    pub(super) fn recover_kv_ring(&mut self) {
        if self.kv_stream.as_ref().is_some_and(|ring| ring.in_pass) && !self.release_kv_pass() {
            self.drop_kv_ring();
        }
    }

    /// **Releases a pass in flight that will not finish**: this card's ring gates opened, the group's
    /// handoffs its copies poll set to [`RING_RELEASED`] (no compute gate on them opens), and a bounded
    /// wait for the copy queue. Answers whether the copy queue is at rest; `true` for a ring at rest.
    fn release_kv_pass(&mut self) -> bool {
        let Some(ring) = self.kv_stream.as_mut().filter(|ring| ring.in_pass) else {
            return true;
        };
        let foreign = ring.open_gates();
        if !foreign.is_empty() {
            self.release_kv_handoffs(&foreign);
        }
        self.kv_stream
            .as_mut()
            .is_none_or(KvStream::settle_released)
    }

    /// **Releases a dropped engine's ring** (`ScheduleEngine`'s drop): a pass in flight released
    /// while the group's signals are still this engine's, so the ring's own drop waits a bounded time.
    pub(super) fn release_kv_ring_on_drop(&mut self) {
        let _ = self.release_kv_pass();
    }

    /// **Queues a tensor group's streamed pass** on this card's copy queue, after the pass's handoffs
    /// are armed (`TensorStep` of a met pass): the copy into a reused bank waits for the handoff of
    /// the attention segment that read it. Answers whether the pass streams: a ring that cannot
    /// queue is given up and the pass reads in place, which gives every row the same bits.
    pub(super) fn stream_tensor_pass(
        &mut self,
        step: &mut super::tensor::TensorStep,
        stream: &StreamPass,
    ) -> bool {
        let attention: Vec<usize> = self
            .range
            .clone()
            .filter(|index| matches!(self.shape.kind_of(*index), super::LayerKind::FullAttention))
            .collect();
        // every attention layer's segment ends at its own exchange, whose handoff a copy may poll: a
        // layer whose attention is not split cuts none there, and its copy's poll would never open
        let consumed: io::Result<Vec<u64>> = if attention
            .iter()
            .all(|index| step.attention_of(*index).is_some())
        {
            attention
                .iter()
                .map(|index| step.attention_handoff(*index))
                .collect()
        } else {
            Err(io::Error::other(
                "an attention layer of this group cuts no exchange of its own",
            ))
        };
        let arenas = self.arena_vas(attention.len());
        let queued = match (consumed, self.kv_stream.as_mut()) {
            (Ok(consumed), Some(ring)) if attention.len() == stream.ready.len() => {
                ring.queue_pass(&stream.runs, &arenas, &consumed)
            }
            (Err(error), _) => Err(error),
            _ => Err(io::Error::other(
                "a tensor pass's attention layers are not the ring's",
            )),
        };
        match queued {
            Ok(()) => {
                step.stream_through_ring();
                true
            }
            Err(error) => {
                eprintln!("tenta-backend-amd kv_ring refused={error}: the pass reads in place");
                self.drop_kv_ring();
                false
            }
        }
    }

    /// **Ends a streamed tensor pass that ran** (`finish` waited for its last segment): its copies
    /// waited for; a copy queue that does not answer gives the ring up.
    pub(super) fn finish_kv_pass(&mut self) -> io::Result<()> {
        let Some(ring) = self.kv_stream.as_mut() else {
            return Ok(());
        };
        if let Err(error) = ring.finish_pass() {
            self.drop_kv_ring();
            return Err(error);
        }
        Ok(())
    }

    /// The key and value arenas of the first `layers` attention layers.
    fn arena_vas(&self, layers: usize) -> Vec<(u64, u64)> {
        (0..layers.min(self.working.keys.len()))
            .map(|layer| {
                (
                    self.working.keys[layer].va(),
                    self.working.values[layer].va(),
                )
            })
            .collect()
    }

    /// **Submits a streamed pass on one card** (`layers` attention layers read through the ring): cut
    /// before every layer's first ring span, the pass's copies queued ([`KvStream::queue_pass`], the
    /// copy into a reused bank behind the consumed signal of the segment that read it), then every
    /// segment published on the linked road at once, layer `a`'s behind its ready signal and lowering
    /// its consumed signal once it has retired where a later copy reuses its bank, and the last one
    /// waited for. Nothing waits on the host between segments. A refusal before anything reached the
    /// card is named; a failure after opens every gate and gives the ring up.
    pub(super) fn submit_streamed(
        &mut self,
        plan: &mut Vec<Dispatch>,
        stream: &StreamPass,
        layers: usize,
        flat_rows: usize,
    ) -> io::Result<()> {
        let cuts = ring_cuts(plan, &stream.banks);
        let arenas = self.working.keys.len();
        let held_layers = self.kv_stream.as_ref().map_or(0, |ring| ring.layers);
        if cuts.len() != layers || layers == 0 || layers > arenas || layers > held_layers {
            return Err(io::Error::other(format!(
                "a streamed pass of {layers} attention layers was cut at {} ring spans",
                cuts.len()
            )));
        }
        let arena_vas = self.arena_vas(layers);
        let mut segments: Vec<Vec<Dispatch>> = Vec::with_capacity(layers + 1);
        let mut rest = std::mem::take(plan);
        for &cut in cuts.iter().rev() {
            segments.push(rest.split_off(cut));
        }
        segments.push(rest);
        segments.reverse();
        // every segment shaped, and the pass held to the argument arena, before anything is queued
        for segment in &mut segments {
            shape_single_plan(segment, flat_rows);
        }
        let dispatches: usize = segments.iter().map(Vec::len).sum();
        if dispatches > crate::kernels::program::MAX_DISPATCHES {
            *plan = segments.concat();
            return Err(io::Error::other(format!(
                "a streamed pass of {dispatches} dispatches, past the {} the argument arena holds",
                crate::kernels::program::MAX_DISPATCHES
            )));
        }
        let ScheduleEngine {
            runner,
            weights,
            kv_stream,
            ..
        } = self;
        let ring = kv_stream
            .as_mut()
            .ok_or_else(|| io::Error::other("a streamed pass with no ring"))?;
        let consumed: Vec<u64> = (0..layers).map(|layer| ring.consumed(layer)).collect();
        // all or nothing: a refusal here queued no copy
        if let Err(error) = ring.queue_pass(&stream.runs, &arena_vas, &consumed) {
            *plan = segments.concat();
            return Err(error);
        }
        #[cfg(test)]
        let failing = kv_ring_for_tests::failing_segment();
        weights.submitting();
        let mut ran = (|| {
            let mut block = 0;
            let mut last = None;
            let count = segments.len();
            for (index, segment) in segments.iter_mut().enumerate() {
                #[cfg(test)]
                if failing == Some(index) {
                    return Err(io::Error::other("a segment refused for a test"));
                }
                // segment `index` reads layer `index - 1`'s bank
                let read = index.checked_sub(1);
                let gate: Vec<u64> = read.map(|layer| ring.ready(layer)).into_iter().collect();
                let handoff = read
                    .filter(|layer| layer + KV_RING_BANKS < layers)
                    .map(|layer| consumed[layer]);
                last = Some(runner.enqueue_linked(
                    segment,
                    block,
                    &gate,
                    handoff.as_slice(),
                    index + 1 == count,
                )?);
                block += segment.len();
            }
            match last {
                Some(last) => runner.wait_enqueued(last, PASS_WAIT),
                None => Ok(()),
            }
        })();
        if ran.is_ok() {
            weights.completed();
            ran = ring.finish_pass();
        }
        *plan = segments.concat();
        if let Err(error) = ran {
            // **A ring that failed is given up**: every gate opened (a segment still on the queue runs,
            // and its rows are as unknown as the failed pass's folds), a bounded wait for the copy
            // queue, the banks kept charged where it does not answer, and every later pass reads the
            // store in place
            let _ = ring.open_gates();
            let settled = ring.settle_released();
            self.drop_kv_ring();
            return Err(io::Error::new(
                error.kind(),
                format!(
                    "a pass streamed through the KV ring failed, the queue uncertain{}; the ring is \
                     given up: {error}",
                    if settled { "" } else { ", its copies lost" }
                ),
            ));
        }
        Ok(())
    }

    /// **Gives the KV ring up** (a ring that failed, or a card that joins a tensor group): its banks'
    /// card blocks come back to the pool's reach where their bytes go back to `P`; every later pass
    /// reads the store in place.
    pub(super) fn drop_kv_ring(&mut self) {
        // a pass in flight released first, while the group's handoffs are reachable
        if !self.release_kv_pass()
            && let Some(ring) = self.kv_stream.as_mut()
        {
            ring.lost = true;
        }
        let Some(ring) = self.kv_stream.take() else {
            return;
        };
        let (blocks, lost) = (ring.card_blocks(), ring.lost());
        drop(ring);
        // **inside a tensor group the ring's blocks stay off the reach** whatever happens to the
        // ring: every rank's table must hold one reach, or a top-up would spill on one rank alone
        if !lost
            && self.tensor.is_none()
            && let Some(extents) = self.pool.extents.as_mut()
        {
            extents.pool_blocks += blocks;
        }
        eprintln!("tenta-backend-amd kv_ring given_up lost={lost}");
    }
}

/// **The card tests' switch for the ring** (on by default): a load begun while it is off cuts no
/// ring beside its store, so its passes read the store in place, the road the ring is measured
/// against. Process-wide, so a test that turns it off holds the plugin lock and turns it on again.
#[cfg(test)]
pub(crate) mod kv_ring_for_tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    static OFF: AtomicBool = AtomicBool::new(false);

    pub(crate) fn on() -> bool {
        !OFF.load(Ordering::SeqCst)
    }

    pub(crate) fn set(on: bool) {
        OFF.store(!on, Ordering::SeqCst);
    }

    /// No segment fails.
    const NONE: usize = usize::MAX;
    static FAIL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(NONE);

    /// The segment of the next streamed pass on one card that is refused before it is published
    /// (a scripted failure), `None` for none.
    pub(crate) fn failing_segment() -> Option<usize> {
        let at = FAIL.load(Ordering::SeqCst);
        (at != NONE).then_some(at)
    }

    /// Refuses segment `at` of every streamed pass on one card until cleared with `None`.
    pub(crate) fn fail_segment(at: Option<usize>) {
        FAIL.store(at.unwrap_or(NONE), Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::chunk::RowVa;

    fn run(first_row: usize, rows: usize, first_position: usize) -> Fp8Run {
        Fp8Run {
            first_row,
            rows,
            first_position,
            block_row: RowVa::flat(0xd000),
        }
    }

    /// **A rank's ring takes one figure off its reach, cut or refused**: the 27B's FP8 pair rank (16
    /// attention layers, 8,320 bytes a block a half, one slack row, 2 MiB granules) gives two banks
    /// of 3,008 slots, 100,663,296 bytes charged, 379 card blocks — the figure the pair's cards print
    /// at their cut — and a shape with no layer or no block takes none. **Mutation.** Round the banks'
    /// bytes down, or count one bank: the figure moves.
    #[test]
    fn a_rings_card_blocks_are_a_function_of_the_ranks_shape() {
        assert_eq!(ring_bank_blocks([8_320, 8_320]), 3_008);
        assert_eq!(ring_card_blocks([8_320, 8_320], 1, 16, 2 << 20), 379);
        assert_eq!(
            ring_card_blocks([8_320, 8_320], 1, 16, 2 << 20),
            ring_card_blocks_of(100_663_296, [8_320, 8_320], 16)
        );
        assert_eq!(ring_card_blocks([8_320, 8_320], 1, 0, 2 << 20), 0);
        assert_eq!(ring_card_blocks([0, 0], 1, 16, 2 << 20), 0);
    }

    /// **Each seat takes its leading store blocks to whole slices, once, in run order**, within the
    /// bank: a seat of 704 store blocks at 24,000 positions (slices of 512, 32 blocks) takes 704; a
    /// second seat takes what the bank has left, to whole slices; a seat seen twice is placed once;
    /// a seat with no store block or less than a slice takes none.
    #[test]
    fn seats_take_whole_slices_of_their_store_prefix_once() {
        let store = |seat: usize| -> io::Result<Vec<u32>> {
            Ok(match seat {
                1 => (5_000..5_704).collect(),
                2 => (9_000..9_100).collect(),
                3 => (20..30).collect(),
                _ => Vec::new(),
            })
        };
        let runs = [
            run(0, 1, 24_000),
            run(1, 1, 3_000),
            run(2, 1, 24_001),
            run(3, 1, 9_000),
        ];
        let seats = [1, 4, 1, 3];
        let (slots, staged) = place_seats(
            &runs,
            &seats,
            &store,
            RingSlicing::Fp8 { kv_heads: 4 },
            (1_504, 64),
        )
        .unwrap();
        assert_eq!(slots, vec![Some((0, 704)), None, Some((0, 704)), None]);
        assert_eq!(staged.len(), 704);
        assert_eq!(
            copy_runs(&staged),
            vec![CopyRun {
                first_block: 5_000,
                first_slot: 0,
                blocks: 704
            }]
        );
        // a bank of 720 slots leaves 16 after seat 1: less than seat 2's slice of 32 blocks
        let runs = [run(0, 1, 24_000), run(1, 1, 3_000)];
        let (slots, _) = place_seats(
            &runs,
            &[1, 2],
            &store,
            RingSlicing::Fp8 { kv_heads: 4 },
            (720, 64),
        )
        .unwrap();
        assert_eq!(slots, vec![Some((0, 704)), None]);
        // a bank of 1,504 slots gives seat 2 three slices of its 100 blocks
        let (slots, staged) = place_seats(
            &runs,
            &[1, 2],
            &store,
            RingSlicing::Fp8 { kv_heads: 4 },
            (1_504, 64),
        )
        .unwrap();
        assert_eq!(slots, vec![Some((0, 704)), Some((704, 96))]);
        assert_eq!(copy_runs(&staged).len(), 2);
    }

    /// **The half cache stages what its rows' ring spans read and nothing else** (the F16 review's
    /// H1): a row's span is its whole slices inside the prefix, at most one short of its own, so a row
    /// of fewer than 8,192 positions (one slice of the cut handed here) or a prefix shorter than a slice stages nothing and the
    /// pass reads in place; a prefix past a slice stages the blocks of the slices it holds, the take is
    /// the widest of the seat's rows, and the cut at the block a run writes still bounds it.
    #[test]
    fn the_half_cache_stages_only_what_a_ring_span_reads() {
        // a cut of a slice a 4,096 positions of the reach (the mechanism takes any cut it is handed;
        // the engine's is `wide_row_slices`), the positions to a slice to eight
        let cut = |position: usize| {
            let reach = position + 1;
            let slices = (reach / 4_096).clamp(1, 32);
            (slices, reach.div_ceil(slices).next_multiple_of(8))
        };
        let wide = RingSlicing::Wide(&cut);
        let store = |blocks: u32| {
            move |_: usize| -> io::Result<Vec<u32>> { Ok((9_000..9_000 + blocks).collect()) }
        };
        // a short row (one slice) whose first 32 blocks spilled: nothing staged
        let (slots, staged) =
            place_seats(&[run(0, 1, 530)], &[2], &store(32), wide, (768, 64)).unwrap();
        assert_eq!(slots, vec![None]);
        assert!(staged.is_empty());
        // a row of 24,001 positions (5 slices of 4,808) and a prefix of 200 blocks: less than a slice
        let (slots, staged) =
            place_seats(&[run(0, 1, 24_000)], &[2], &store(200), wide, (768, 64)).unwrap();
        assert_eq!(slots, vec![None]);
        assert!(staged.is_empty());
        // a prefix of 704 blocks (11,264 positions) holds two slices: 9,616 positions, 601 blocks
        let (slots, staged) =
            place_seats(&[run(0, 1, 24_000)], &[2], &store(704), wide, (768, 64)).unwrap();
        assert_eq!(slots, vec![Some((0, 601))]);
        assert_eq!(staged.len(), 601);
        // a 4-row verify run: the widest of its rows' spans
        let (slots, _) =
            place_seats(&[run(0, 4, 24_000)], &[2], &store(704), wide, (768, 64)).unwrap();
        assert_eq!(slots, vec![Some((0, 601))]);
        // 9,001 positions: 2 slices of 4,504; the run writes from block 562, so the prefix is 562
        // blocks (8,992 positions) and holds one slice: 282 blocks
        let (slots, _) =
            place_seats(&[run(0, 4, 9_000)], &[2], &store(704), wide, (768, 64)).unwrap();
        assert_eq!(slots, vec![Some((0, 282))]);
        // the bound on the dispatches a streamed half pass adds
        assert!(wide_pass_streams(32, 16));
        assert!(!wide_pass_streams(33, 16));
        assert!(!wide_pass_streams(64, 16));
        assert!(wide_pass_streams(64, 8));
    }

    /// **A streamed half-cache row is two dispatches of the one program**: the ring's whole slices
    /// (`ring positions / per`, at most one short of the row's) read from the bank through the ring's
    /// row, the rest from the arena with the word `0x34` at `k * heads`; their grids add up to the
    /// whole dispatch's, every other argument is the whole dispatch's, only the first keeps the barrier;
    /// a row whose ring holds less than a slice is the whole dispatch.
    #[test]
    fn a_streamed_half_cache_row_is_a_ring_span_and_the_rest() {
        let layer = WideLayer {
            attended: 0x1_0000,
            query: 0x2_0000,
            keys: 0x3_0000,
            values: 0x4_0000,
            heads: 24,
            group: 6,
            head_dim: 256,
            cache_row: 1_024,
            scale: 0.0625,
            slice_rows: 0x5_0000,
            slice_pairs: 0x6_0000,
            slice_counters: 0x7_0000,
        };
        let row = RowVa::flat(0xd000);
        let ring = Fp8Ring {
            keys: 0x8_0000,
            values: 0x9_0000,
            row: RowVa::flat(0xe000),
            host_positions: 11_264,
        };
        let slices = |reach: usize| (reach / 4_096).clamp(1, 32);
        let argument = |dispatch: &Dispatch, offset: usize| {
            dispatch
                .arguments
                .iter()
                .find(|(at, _)| *at == offset)
                .map(|(_, value)| *value)
        };
        // 24,001 positions: 5 slices of 4,808; 11,264 ring positions hold 2 of them
        let whole = wide_stream_dispatches(layer, &[(row, 24_000)], &[None], |r| r, slices);
        let cut = wide_stream_dispatches(layer, &[(row, 24_000)], &[Some(ring)], |r| r, slices);
        assert_eq!(whole.len(), 1);
        assert_eq!(cut.len(), 2);
        assert_eq!(cut[0].workgroups, 2 * 24);
        assert_eq!(cut[1].workgroups, 3 * 24);
        assert_eq!(cut[0].workgroups + cut[1].workgroups, whole[0].workgroups);
        assert_eq!(argument(&cut[0], 16), Some(ring.keys));
        assert_eq!(argument(&cut[0], 112), Some(0xe000));
        assert_eq!(argument(&cut[0], 52), Some(0));
        assert_eq!(argument(&cut[1], 52), Some(2 * 24));
        assert_eq!(argument(&cut[1], 16), Some(layer.keys));
        assert!(cut[0].barrier && !cut[1].barrier);
        for offset in [0, 8, 32, 36, 40, 44, 48, 64, 72, 80, 88, 92] {
            assert_eq!(argument(&cut[0], offset), argument(&whole[0], offset));
            assert_eq!(argument(&cut[1], offset), argument(&whole[0], offset));
        }
        // a second row's buffers stand a row after the first's, and keeps no barrier
        let two = wide_stream_dispatches(
            layer,
            &[(row, 24_000), (row, 24_001)],
            &[Some(ring), Some(ring)],
            |r| r,
            slices,
        );
        assert_eq!(two.len(), 4);
        assert!(!two[2].barrier);
        assert_eq!(argument(&two[2], 0), Some(0x1_0000 + 24 * 256 * 4));
        assert_eq!(argument(&two[2], 80), Some(0x7_0000 + 24 * 4));
        // a ring short of a slice reads in place
        let short = Fp8Ring {
            host_positions: 4_000,
            ..ring
        };
        assert_eq!(
            wide_stream_dispatches(layer, &[(row, 24_000)], &[Some(short)], |r| r, slices).len(),
            1
        );
    }

    /// **A seat's take stops at the block its run first writes** (review M1): a verify run mapped
    /// through its last row may find the block of its first rows spilled. A seat whose 32 store blocks
    /// reach the run's first block (a run of 16 rows from position 510, the block of 496..512) stages
    /// none of them, since a slice of 32 blocks would include it; from position 512 it stages them all;
    /// and a seat's earliest run bounds every run of it.
    #[test]
    fn a_seat_stages_no_block_its_run_writes() {
        let store = |_: usize| -> io::Result<Vec<u32>> { Ok((7_000..7_032).collect()) };
        let (slots, staged) = place_seats(
            &[run(0, 16, 510)],
            &[5],
            &store,
            RingSlicing::Fp8 { kv_heads: 4 },
            (1_504, 64),
        )
        .unwrap();
        assert_eq!(slots, vec![None]);
        assert!(staged.is_empty());
        let (slots, staged) = place_seats(
            &[run(0, 16, 512)],
            &[5],
            &store,
            RingSlicing::Fp8 { kv_heads: 4 },
            (1_504, 64),
        )
        .unwrap();
        assert_eq!(slots, vec![Some((0, 32))]);
        assert_eq!(staged.len(), 32);
        let runs = [run(0, 1, 600), run(1, 4, 505)];
        let (slots, _) = place_seats(
            &runs,
            &[5, 5],
            &store,
            RingSlicing::Fp8 { kv_heads: 4 },
            (1_504, 64),
        )
        .unwrap();
        assert_eq!(slots, vec![None, None]);
    }

    /// **A pass of any layer count is one SDMA submission or no ring** (review M3): the runs a layer
    /// carries shrink as the layers grow, a whole pass's packets always fit the ring, and a layer count
    /// whose passes cannot carry one run a layer is refused by name.
    #[test]
    fn a_pass_of_any_layer_count_fits_the_sdma_ring_or_the_ring_is_refused() {
        use crate::queue::sdma::{COPY_DWORDS, FENCE_DWORDS, POLL_DWORDS, RING_BYTES};
        assert_eq!(ring_runs_most(16).unwrap(), RING_COPY_RUNS_MOST);
        assert_eq!(ring_runs_most(61).unwrap(), RING_COPY_RUNS_MOST);
        assert_eq!(ring_runs_most(64).unwrap(), 63);
        assert_eq!(ring_runs_most(128).unwrap(), 31);
        assert_eq!(ring_runs_most(2_048).unwrap(), 1);
        let refused = ring_runs_most(4_096).unwrap_err();
        assert!(
            refused.to_string().contains("4096 attention layers"),
            "{refused}"
        );
        assert!(ring_runs_most(0).is_err());
        for layers in 1..=2_048 {
            let runs = ring_runs_most(layers).unwrap();
            let dwords =
                layers * (POLL_DWORDS + runs * 2 * COPY_DWORDS + FENCE_DWORDS) + FENCE_DWORDS;
            assert!(dwords * 4 <= RING_BYTES, "{layers} layers of {runs} runs");
        }
    }

    /// **A plan is cut before each layer's first ring span**: three layers over two banks, a run
    /// with no ring before the ring span in each, the resident span and the fold after it.
    #[test]
    fn a_streamed_plan_is_cut_where_the_bank_read_changes() {
        let banks = [(0x1_0000, 0x2_0000), (0x3_0000, 0x4_0000)];
        let attention = |keys: u64| Dispatch {
            program: Program::AttentionFp8,
            barrier: true,
            workgroups: 1,
            arguments: vec![(16, keys)],
        };
        let other = |program: Program| Dispatch {
            program,
            barrier: true,
            workgroups: 1,
            arguments: vec![(16, 0x1_0000)],
        };
        let mut plan = vec![other(Program::CopyFlat)];
        for layer in 0..3 {
            let (bank, _) = banks[layer % 2];
            plan.push(attention(0x9_0000 + layer as u64));
            plan.push(attention(bank));
            plan.push(attention(0x9_0000 + layer as u64));
            plan.push(other(Program::AttentionFp8Fold));
        }
        assert_eq!(ring_cuts(&plan, &banks), vec![2, 6, 10]);
    }
}

/// **The ring's failure paths on the card** (review M1 and M2 of the pair slice): a pass whose copies
/// wait on consumed signals no segment will lower leaves no poll spinning once it is released, and a
/// ring dropped over such a pass is given up within a bounded time. No model; the copy queue, the
/// signals and a card buffer standing in for the layers' arenas.
#[cfg(test)]
mod card_tests {
    use super::*;
    use crate::kernels::qwen::DispatchRunner;
    use std::time::Instant;

    const LAYERS: usize = 6;
    const BLOCK: u64 = 16_640;

    fn ring(runner: &DispatchRunner) -> (KvStream, PoolLedger) {
        let ledger = PoolLedger::alone(
            1 << 30,
            crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES,
        );
        let ring =
            KvStream::open(runner.context(), &ledger, [BLOCK, BLOCK], 1, LAYERS).expect("a ring");
        (ring, ledger)
    }

    /// One run of 32 blocks a layer out of `arena`, every layer the same arena.
    fn pass_of(arena: &MemoryBuffer) -> (Vec<CopyRun>, Vec<(u64, u64)>) {
        (
            vec![CopyRun {
                first_block: 0,
                first_slot: 0,
                blocks: 32,
            }],
            vec![(arena.va(), arena.va() + 32 * BLOCK); LAYERS],
        )
    }

    /// **(a) and the poll rule, one card's signals and a group's**: a pass queued over consumed
    /// signals nobody lowers holds the copy queue at layer two's poll; releasing it (this card's gates
    /// opened, a group's handoffs set to the released value) lets every copy finish within the bounded
    /// wait, and the ring is at rest again; dropped at rest it gives its banks back.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn a_failed_pass_leaves_no_poll_spinning_and_the_ring_settles_in_bounded_time() {
        let runner = DispatchRunner::open_unprobed().expect("the card opens");
        let arena = runner
            .allocate_device(64 * BLOCK)
            .expect("an arena stand-in");
        let (runs, arenas) = pass_of(&arena);
        let bound = RING_RECOVERY_WAIT + Duration::from_millis(500);
        // one card: the polls are the ring's own consumed signals
        let (mut ring, ledger) = ring(&runner);
        let own: Vec<u64> = (0..LAYERS).map(|layer| ring.consumed(layer)).collect();
        ring.queue_pass(&runs, &arenas, &own).expect("queued");
        let at = ring.last.expect("a submission");
        assert!(
            ring.sdma.wait(at, Duration::from_millis(300)).is_err(),
            "the copy queue went past a consumed signal nobody lowered"
        );
        ring.last = Some(at);
        let started = Instant::now();
        assert!(ring.open_gates().is_empty(), "every poll is this card's");
        assert!(ring.settle_released(), "the released pass's copies finish");
        assert!(started.elapsed() < bound, "{:?}", started.elapsed());
        assert!(!ring.in_pass && !ring.lost);
        // a group: the polls are handoffs of another bank, released by the engine
        let mut handoffs = RingSignals::open(runner.context(), LAYERS).expect("handoffs");
        for layer in 0..LAYERS {
            handoffs.arm(layer).expect("armed");
        }
        let foreign: Vec<u64> = (0..LAYERS).map(|layer| handoffs.va(layer)).collect();
        ring.queue_pass(&runs, &arenas, &foreign).expect("queued");
        let started = Instant::now();
        let polled = ring.open_gates();
        assert_eq!(polled, foreign[..LAYERS - KV_RING_BANKS].to_vec());
        for layer in 0..LAYERS {
            handoffs.set(layer, RING_RELEASED).expect("released");
        }
        assert!(ring.settle_released(), "the group's released pass finishes");
        assert!(started.elapsed() < bound, "{:?}", started.elapsed());
        // the ring dropped at rest frees its banks and gives their grant back
        drop(ring);
        let held = ledger.own_mapped();
        assert_eq!(held, 0, "a ring at rest gives its banks back");
    }

    /// **The half cache's decode attention cut at a ring** (the F16 twin of T8,
    /// `fp8_attention_spans_leave_the_whole_dispatchs_records`): `AttentionWide` over random half
    /// keys and values through a permuted block table, one row and a verify run of four, at reaches of
    /// 8,200 to 40,000 positions (2 to 9 slices) on one card's geometry (24 query heads over 4 key heads)
    /// and a pair rank's (12 over 2). Each answer is held bit for bit to the whole dispatch's: the row
    /// cut into two spans over the arena at the word `0x34` (`k * heads`), and the row's leading
    /// slices read from a bank through the identity row (the ring), with ring prefixes that end inside a
    /// slice, on a slice and past it (the take cut to whole slices, at most one short of the row's).
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn wide_spans_and_a_ring_answer_the_whole_dispatchs_rows() {
        use crate::kernels::chunk::RowVa;
        use crate::kernels::gemm::half_bits;
        let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
        let mut seed = 0x2545_f491_u32;
        let mut unit = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0
        };
        let positions = 40_064;
        let blocks = positions / KV_BLOCK_POSITIONS;
        for (heads, kv_heads) in [(24_usize, 4_usize), (12, 2)] {
            let head_dim = 256;
            let cache_row = kv_heads * head_dim;
            let block_bytes = KV_BLOCK_POSITIONS * cache_row * 2;
            let half = |count: usize, unit: &mut dyn FnMut() -> f32| -> Vec<u8> {
                (0..count)
                    .flat_map(|_| half_bits(unit()).to_le_bytes())
                    .collect()
            };
            let keys_host = half(blocks * KV_BLOCK_POSITIONS * cache_row, &mut unit);
            let values_host = half(blocks * KV_BLOCK_POSITIONS * cache_row, &mut unit);
            let mut keys = runner
                .allocate_device(keys_host.len() as u64)
                .expect("keys");
            let mut values = runner
                .allocate_device(values_host.len() as u64)
                .expect("values");
            keys.write(0, &keys_host).expect("keys written");
            values.write(0, &values_host).expect("values written");
            // the seat's logical block i is physical block blocks - 1 - i
            let physical = |logical: usize| blocks - 1 - logical;
            let row_bytes: Vec<u8> = (0..blocks)
                .flat_map(|logical| (physical(logical) as u32).to_le_bytes())
                .collect();
            let mut table = MemoryBuffer::allocate(
                runner.context(),
                row_bytes.len() as u64,
                MemoryKind::HostData,
            )
            .expect("a table");
            table.write(0, &row_bytes).expect("the row");
            let bank_blocks = 1_504;
            let identity: Vec<u8> = (0..bank_blocks as u32).flat_map(u32::to_le_bytes).collect();
            let mut ring_table = MemoryBuffer::allocate(
                runner.context(),
                identity.len() as u64,
                MemoryKind::HostData,
            )
            .expect("a ring table");
            ring_table.write(0, &identity).expect("the identity");
            let mut bank_keys = runner
                .allocate_device((bank_blocks * block_bytes) as u64)
                .expect("bank keys");
            let mut bank_values = runner
                .allocate_device((bank_blocks * block_bytes) as u64)
                .expect("bank values");
            let rows_most = 4;
            let query_host: Vec<u8> = (0..rows_most * heads * head_dim)
                .flat_map(|_| unit().to_le_bytes())
                .collect();
            let mut query = runner
                .allocate_device(query_host.len() as u64)
                .expect("query");
            query.write(0, &query_host).expect("query written");
            let out_bytes = (rows_most * heads * head_dim * 4) as u64;
            let attended = runner.allocate_device(out_bytes).expect("attended");
            let slices_most = super::super::MAX_ATTENTION_SLICES;
            let slice_rows = runner
                .allocate_device((rows_most * slices_most * heads * head_dim * 4) as u64)
                .expect("slice rows");
            let slice_pairs = runner
                .allocate_device((rows_most * slices_most * heads * 2 * 4) as u64)
                .expect("slice pairs");
            let slice_counters = runner
                .allocate_device((rows_most * heads * 4) as u64)
                .expect("counters");
            let layer = WideLayer {
                attended: attended.va(),
                query: query.va(),
                keys: keys.va(),
                values: values.va(),
                heads,
                group: heads / kv_heads,
                head_dim,
                cache_row,
                scale: 1.0 / (head_dim as f32).sqrt(),
                slice_rows: slice_rows.va(),
                slice_pairs: slice_pairs.va(),
                slice_counters: slice_counters.va(),
            };
            let pool_row = RowVa::flat(table.va());
            let ring_row = RowVa::staged(
                RingTable {
                    va: ring_table.va(),
                    row_bytes: 4,
                }
                .row(0),
            );
            let slices = |reach: usize| (reach / 4_096).clamp(1, slices_most);
            let mut run = |plan: &[Dispatch]| -> Vec<u8> {
                runner.submit(plan).expect("the attention");
                let mut out = vec![0u8; out_bytes as usize];
                attended.read(0, &mut out).expect("attended read");
                out
            };
            for (reach, ring_blocks) in [
                (8_200_usize, 300_usize),
                (24_001, 704),
                (40_000, 704),
                (40_000, 1_504),
                (16_384, 255),
                (33_000, 1_031),
            ] {
                // the bank holds the seat's first `ring_blocks` logical blocks, slot i block i
                for logical in 0..ring_blocks {
                    let from = physical(logical) * block_bytes;
                    bank_keys
                        .write(logical * block_bytes, &keys_host[from..from + block_bytes])
                        .expect("bank keys");
                    bank_values
                        .write(
                            logical * block_bytes,
                            &values_host[from..from + block_bytes],
                        )
                        .expect("bank values");
                }
                let ring = Fp8Ring {
                    keys: bank_keys.va(),
                    values: bank_values.va(),
                    row: ring_row,
                    host_positions: ring_blocks * KV_BLOCK_POSITIONS,
                };
                for rows in [1_usize, 4] {
                    let at: Vec<(RowVa, usize)> = (0..rows)
                        .map(|row| (pool_row, reach - rows + row))
                        .collect();
                    let plan = |rings: &[Option<Fp8Ring>]| {
                        wide_stream_dispatches(layer, &at, rings, |reach| reach, slices)
                    };
                    let whole = run(&plan(&vec![None; rows]));
                    let mut tested = 0;
                    // two spans over the arena: the pool's own blocks as the "ring"
                    let spans = Fp8Ring {
                        keys: keys.va(),
                        values: values.va(),
                        row: pool_row,
                        ..ring
                    };
                    for rings in [vec![Some(spans); rows], vec![Some(ring); rows]] {
                        let cut = plan(&rings);
                        tested += cut.len() - rows;
                        assert!(
                            run(&cut) == whole,
                            "heads {heads}, reach {reach}, {rows} rows, a ring of {ring_blocks} \
                             blocks: the spans' rows differ from the whole dispatch's"
                        );
                    }
                    println!(
                        "wide-ring heads={heads} reach={reach} rows={rows} ring_blocks={ring_blocks} \
                         slices={} cut_rows={tested} equal",
                        slices(reach)
                    );
                }
            }
        }
    }
}
