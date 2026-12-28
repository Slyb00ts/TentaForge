// =============================================================================
// File: swap.rs
// Description: A seat of the hybrid engine parked whole in host memory, so the serving host can
//              swap a request out when the pool runs dry and bring it back bit for bit (ADR-0055):
//              its sixteen attention layers' key/value blocks and its recurrent state and window at
//              exactly the position it stands at.
// Example: engine.capture_seat(seat, 1_337, handle, buffer)?; engine.restore_seat(seat, handle)?;
// =============================================================================

//! **Why the whole seat.** A seat of this engine folds every position into a recurrent state and
//! a convolution window no truncation gives back, so its key/value blocks alone are not the seat:
//! put back into a seat whose state stands elsewhere they would answer from another history. A
//! parked seat is therefore the blocks **and** the state page ADR-0053's snapshots hold, taken at
//! exactly the position the seat's state stands at, and it is restored only into an empty seat,
//! which then stands there. Unlike a snapshot it is not on a chunk grid and it is not shared: it
//! is one request's own region, held while the request waits for blocks.
//!
//! **Layout of a parked seat in its host buffer**: the state page ([`super::snapshot`]'s layout:
//! the state's runs, then the window), then for each attention layer the keys of the seat's blocks
//! in seat order, then their values. Each block of a layer's arena lives at the arena's base plus
//! its physical index times the block's bytes in that arena's row, which is the rule the append
//! and attention programs address by.
//!
//! **What moves it**: the card's flat copy, in both directions — a host read of card memory is
//! the slow direction on this board — at whatever multiple of sixteen bytes a run is (the copy
//! program leaves a lane past `quads` idle), in submissions of at most [`COPY_SUBMISSION`]
//! dispatches.

use std::io;

use crate::kernels::program::{Dispatch, Program};
use crate::memory::{MemoryBuffer, MemoryKind};

use super::{ScheduleEngine, refused};

/// The most dispatches one submission of a seat's copy carries: well under the runner's arena.
const COPY_SUBMISSION: usize = 1_024;

/// One parked seat: the handle the host numbered it with, the position its state stood at, how
/// many blocks of the seat it holds, the host memory they are in, and its image runs (ADR-0065
/// slice S4a-1), which the seat stands on again once restored.
#[derive(Debug)]
pub(crate) struct ParkedSeat {
    handle: u64,
    positions: usize,
    blocks: usize,
    buffer: MemoryBuffer,
    rope: tenta_schedule::imrope::SeatRope,
    /// The bytes of the shared drafter's part parked past the blocks (zero: none, the seat drafting
    /// once restored only after it has written a window).
    drafter: usize,
}

/// **The parked seats of this card and the bytes it may hold**: zero holds nothing, and every park
/// is then a miss.
#[derive(Debug, Default)]
pub(crate) struct ParkedSeats {
    held: Vec<ParkedSeat>,
    limit: u64,
    /// Host memory staged for the next park, before any card of a group copies.
    staged: Option<MemoryBuffer>,
}

impl ParkedSeats {
    /// The host bytes the parked seats hold now.
    pub(crate) fn used(&self) -> u64 {
        self.held.iter().map(|seat| seat.buffer.size() as u64).sum()
    }
}

/// **A flat copy of any whole number of sixteen-byte quads.** The program checks every lane
/// against `quads`, so the last workgroup of a run that is not a whole workgroup copies only
/// what the run holds.
fn copy_exact(destination: u64, source: u64, bytes: usize, barrier: bool) -> io::Result<Dispatch> {
    let quad = crate::kernels::chunk::COPY_QUAD_BYTES;
    if bytes == 0 || !bytes.is_multiple_of(quad) {
        return Err(refused(
            io::ErrorKind::InvalidInput,
            format!("a parked seat moves whole quads of {quad} bytes, and a run of {bytes} is not"),
        ));
    }
    let quads = bytes / quad;
    let workgroups = quads.div_ceil(crate::kernels::chunk::COPY_QUADS_PER_WORKGROUP);
    Ok(Dispatch {
        program: Program::CopyFlat,
        workgroups: u32::try_from(workgroups)
            .map_err(|_| refused(io::ErrorKind::InvalidInput, "a run too long to copy"))?,
        barrier,
        arguments: vec![(0, destination), (8, source), (16, quads as u64)],
    })
}

/// **Runs of consecutive physical blocks**, as `(first block of the seat, first physical block,
/// blocks)`, in seat order.
pub(crate) fn block_runs(physical: &[u32]) -> Vec<(usize, u32, usize)> {
    let mut runs: Vec<(usize, u32, usize)> = Vec::new();
    for (index, &block) in physical.iter().enumerate() {
        match runs.last_mut() {
            Some((_, first, length)) if u64::from(*first) + *length as u64 == u64::from(block) => {
                *length += 1;
            }
            _ => runs.push((index, block, 1)),
        }
    }
    runs
}

/// **The copies of one seat's key/value blocks between its arenas and a host buffer**, after
/// `page` bytes of state page: per layer the keys of every block, then their values.
pub(crate) fn block_copies(
    layers: &[(u64, u64)],
    physical: &[u32],
    (key_bytes, value_bytes): (usize, usize),
    host: u64,
    page: usize,
    out: bool,
) -> io::Result<Vec<Dispatch>> {
    let blocks = physical.len();
    let layer_span = blocks
        .checked_mul(key_bytes + value_bytes)
        .ok_or_else(|| refused(io::ErrorKind::InvalidInput, "a seat too wide to park"))?;
    let runs = block_runs(physical);
    let mut plan = Vec::with_capacity(layers.len() * runs.len() * 2);
    for (layer, &(keys, values)) in layers.iter().enumerate() {
        let base = host + (page + layer * layer_span) as u64;
        for &(first, block, length) in &runs {
            for (arena, row, host_at) in [
                (keys, key_bytes, base + (first * key_bytes) as u64),
                (
                    values,
                    value_bytes,
                    base + (blocks * key_bytes + first * value_bytes) as u64,
                ),
            ] {
                let card = arena + u64::from(block) * row as u64;
                let (destination, source) = if out {
                    (host_at, card)
                } else {
                    (card, host_at)
                };
                plan.push(copy_exact(
                    destination,
                    source,
                    length * row,
                    plan.is_empty(),
                )?);
            }
        }
    }
    Ok(plan)
}

impl ScheduleEngine {
    /// **The bytes one block takes in a layer's key arena and in its value arena**: the row of
    /// each over one block's elements of this card's geometry, the rule the arenas were cut by.
    fn kv_block_bytes(&self) -> io::Result<(usize, usize)> {
        let block = self
            .geometry
            .block_run_elements(1)
            .map_err(io::Error::other)?;
        Ok((
            self.key_row().bytes(block),
            self.cache.value_row().bytes(block),
        ))
    }

    /// Every attention layer's key and value arena, in layer order.
    fn kv_arenas(&self) -> Vec<(u64, u64)> {
        self.working
            .keys
            .iter()
            .zip(&self.working.values)
            .map(|(keys, values)| (keys.va(), values.va()))
            .collect()
    }

    /// **The host bytes a parked seat of `positions` positions takes on this card**: its state
    /// page, its blocks of every attention layer and the shared drafter's part of its context.
    pub fn parked_seat_bytes(&self, positions: usize) -> io::Result<u64> {
        let (page, kv) = self.parked_target_bytes(positions)?;
        Ok((page + kv + self.shared_drafter_image_bytes(positions)) as u64)
    }

    /// The state page's and the blocks' bytes of a parked seat of `positions` positions.
    fn parked_target_bytes(&self, positions: usize) -> io::Result<(usize, usize)> {
        let blocks = positions.div_ceil(self.geometry.block_positions().max(1));
        let (key_bytes, value_bytes) = self.kv_block_bytes()?;
        let page = self.snapshot_layout(0)?.bytes;
        let kv = blocks
            .checked_mul(key_bytes + value_bytes)
            .and_then(|block| block.checked_mul(self.working.keys.len()))
            .ok_or_else(|| refused(io::ErrorKind::InvalidInput, "a seat too wide to park"))?;
        Ok((page, kv))
    }

    /// **The copies of the shared drafter's part of `image` and `host + at`**, toward the host
    /// (`out`) or back onto the card: every piece of the part ([`Self::shared_drafter_pieces`]) at
    /// the drafter's own addresses, in the part's order.
    fn shared_drafter_copies(
        &self,
        image: &tenta_pool_runtime::draft_contexts::DraftContextImage,
        host: u64,
        out: bool,
    ) -> io::Result<(Vec<Dispatch>, usize)> {
        let (pieces, bytes) = self.shared_drafter_pieces(image, 0)?;
        let arenas = self
            .shared_drafter
            .as_deref()
            .map(crate::kernels::gemma4::dflash::Gemma4Drafter::image_arenas)
            .unwrap_or_default();
        let mut plan = Vec::with_capacity(pieces.len());
        for piece in pieces {
            let tenta_pool_runtime::Loc::Record {
                arena,
                slot,
                offset,
            } = piece.place
            else {
                return Err(io::Error::other("a drafter piece that is no record"));
            };
            let (base, stride) = arena
                .0
                .checked_sub(super::DRAFTER_RINGS.0)
                .and_then(|index| arenas.get(index as usize).copied())
                .ok_or_else(|| io::Error::other("a drafter piece past its arenas"))?;
            let card = base + u64::from(slot) * stride + offset;
            let near = host + piece.image as u64;
            let (destination, source) = if out { (near, card) } else { (card, near) };
            plan.push(copy_exact(destination, source, piece.bytes, false)?);
        }
        Ok((plan, bytes))
    }

    /// **The host bytes this card's parked seats may hold**; zero holds none. Refused while any
    /// seat is parked: the host owns the records of those handles.
    pub fn set_parked_seat_budget(&mut self, bytes: u64) -> io::Result<()> {
        if !self.parked_seats.held.is_empty() {
            return Err(refused(
                io::ErrorKind::InvalidInput,
                "the parked-seat budget changes only while no seat is parked",
            ));
        }
        self.parked_seats.limit = bytes;
        Ok(())
    }

    /// The parked seats' bytes now and the budget, as the dense store answers its own.
    #[must_use]
    pub fn parked_seats(&self) -> (u64, u64) {
        (self.parked_seats.used(), self.parked_seats.limit)
    }

    /// **Whether `seat` may be parked at `positions` under `handle` now**, asked without moving
    /// anything — every rank of a tensor group is asked before the first copies. `Ok(false)` is a
    /// miss: a grid card (its rows are a slice's), a seat whose state does not stand exactly at
    /// `positions` or that holds fewer blocks, a verify waiting for its commit, a handle already
    /// parked, a budget that cannot hold it.
    pub fn admit_parked_seat(
        &self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        handle: u64,
    ) -> io::Result<bool> {
        let index = seat.index();
        let block = self.geometry.block_positions().max(1);
        let stands = self.state_positions.get(index).copied() == Some(positions);
        let held = self.pool.table.held(index).unwrap_or(0);
        if index >= self.seats()
            || positions == 0
            || !stands
            || held < positions.div_ceil(block)
            || self.pending.get(index).is_some_and(Option::is_some)
            || !self.pool.table.shares()
            // a streamed block (in the pool's host store) is never parked (the streaming contract)
            || self.pool.table.holds_store_blocks(index).unwrap_or(true)
            || self
                .parked_seats
                .held
                .iter()
                .any(|parked| parked.handle == handle)
        {
            return Ok(false);
        }
        let bytes = self.parked_seat_bytes(positions)?;
        Ok(self.parked_seats.used().saturating_add(bytes) <= self.parked_seats.limit)
    }

    /// **Host memory for a parked seat of `positions` positions**, allocated before any card of a
    /// group copies, so an allocation the host refuses is a miss that moved nothing.
    pub fn stage_parked_seat(&mut self, positions: usize) -> io::Result<()> {
        let bytes = self.parked_seat_bytes(positions)?;
        let buffer = MemoryBuffer::allocate(self.runner.context(), bytes, MemoryKind::HostData)?;
        self.parked_seats.staged = Some(buffer);
        Ok(())
    }

    /// Gives back host memory staged for a park that did not happen.
    pub fn unstage_parked_seat(&mut self) {
        self.parked_seats.staged = None;
    }

    /// **Copies `seat`'s state page and its blocks into the staged buffer**, held under `handle`
    /// (the copy lands before the record is kept: a record over a buffer the copy did not fill would
    /// answer from nothing). It reads the seat and changes nothing on the card; a copy that failed
    /// keeps nothing.
    pub fn capture_seat(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        handle: u64,
    ) -> io::Result<()> {
        let staged = self.parked_seats.staged.take();
        if !self.admit_parked_seat(seat, positions, handle)? {
            return Err(refused(
                io::ErrorKind::InvalidInput,
                format!("seat {} cannot be parked at {positions}", seat.index()),
            ));
        }
        let buffer = staged
            .filter(|buffer| {
                self.parked_seat_bytes(positions)
                    .is_ok_and(|bytes| buffer.size() as u64 >= bytes)
            })
            .ok_or_else(|| {
                refused(
                    io::ErrorKind::InvalidInput,
                    "a seat was parked with no host memory staged for it",
                )
            })?;
        let index = seat.index();
        // **A seat holding a streamed block is not parked** (the streaming contract of 2026-11-15):
        // refused by name before anything moves
        if self.pool.table.holds_store_blocks(index).unwrap_or(true) {
            return Err(refused(
                io::ErrorKind::Unsupported,
                "a streamed block: a seat holding blocks in the pool's host store is not parked",
            ));
        }
        let blocks = positions.div_ceil(self.geometry.block_positions().max(1));
        let physical = self
            .pool
            .table
            .physical(index, blocks)
            .map_err(io::Error::other)?
            .ok_or_else(|| refused(io::ErrorKind::Unsupported, "a grid card parks no seat"))?;
        let layout = self.snapshot_layout(index)?;
        let host = buffer.va();
        let (states, windows) = (
            self.working.state_records.va(),
            self.working.state_records.va(),
        );
        let mut plan = Vec::new();
        let mut at = 0_u64;
        for run in &layout.states {
            plan.push(copy_exact(
                host + at,
                states + run.offset as u64,
                run.bytes,
                plan.is_empty(),
            )?);
            at += run.bytes as u64;
        }
        plan.push(copy_exact(
            host + at,
            windows + layout.window.offset as u64,
            layout.window.bytes,
            false,
        )?);
        plan.extend(block_copies(
            &self.kv_arenas(),
            &physical,
            self.kv_block_bytes()?,
            host,
            layout.bytes,
            true,
        )?);
        // **the shared drafter's context of the seat past its blocks** (ADR-0054 amendment of
        // 2026-12-11, as a seat image carries it): restored with the seat, which drafts at once
        let mut drafter = 0;
        if let Some(image) = self.shared_drafter_seat_image(index, positions) {
            let (_, kv) = self.parked_target_bytes(positions)?;
            let (copies, bytes) =
                self.shared_drafter_copies(&image, host + (layout.bytes + kv) as u64, true)?;
            if buffer.size() >= layout.bytes + kv + bytes {
                plan.extend(copies);
                drafter = bytes;
            }
        }
        self.submit_copies(&plan)?;
        eprintln!(
            "tenta-backend-amd park_seat seat={index} positions={positions} handle={handle} drafter_part={drafter}"
        );
        let rope = self.seat_rope.get(index).cloned().unwrap_or_default();
        self.parked_seats.held.push(ParkedSeat {
            handle,
            positions,
            blocks,
            buffer,
            rope,
            drafter,
        });
        Ok(())
    }

    /// **Whether `handle` may be restored into `seat` now**: the positions it was parked at, or
    /// `None` for a handle this card holds no seat under. A seat that holds anything, or has a
    /// verify waiting, is refused: a restore writes the whole seat.
    pub fn admit_restore_seat(
        &self,
        seat: crate::kernels::chunk::Seat,
        handle: u64,
    ) -> io::Result<Option<usize>> {
        let Some(parked) = self
            .parked_seats
            .held
            .iter()
            .find(|parked| parked.handle == handle)
        else {
            return Ok(None);
        };
        let index = seat.index();
        if index >= self.seats()
            || self.pool.table.held(index).unwrap_or(0) != 0
            || self.pending.get(index).is_some_and(Option::is_some)
        {
            return Err(refused(
                io::ErrorKind::InvalidInput,
                format!(
                    "parked seat {handle} cannot be restored into seat {index}: the seat must hold \
                     nothing and have no verify waiting"
                ),
            ));
        }
        Ok(Some(parked.positions))
    }

    /// **Restores `handle`'s parked seat into the empty `seat`**: its blocks are mapped through the
    /// parked positions (the caller promised them first), its bytes and state page copied in, and
    /// the seat then stands exactly where it stood. Answers the positions and the physical blocks
    /// it was given, which every rank of a group must answer alike. The parked copy is kept until
    /// the host drops it. The hybrid drafter's context starts empty there, as after an attach
    /// (ADR-0053 decision 6): a draft only proposes; the shared DFlash 2 drafter's is restored with
    /// the seat where it was parked with it.
    pub fn restore_seat(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        handle: u64,
    ) -> io::Result<(usize, Vec<u32>)> {
        // (a seat whose blocks or record move gives up the prompt pass a cut left on it, ABI 80)
        self.drop_cut_of(seat.index());
        let Some(positions) = self.admit_restore_seat(seat, handle)? else {
            return Err(refused(
                io::ErrorKind::NotFound,
                "a parked seat nobody holds",
            ));
        };
        let index = seat.index();
        let blocks = positions.div_ceil(self.geometry.block_positions().max(1));
        // the seat's own record takes the copy: one it holds, or one taken (and mapped) now
        self.ensure_state_pages(&[index])?;
        let layout = self.snapshot_layout(index)?;
        // **The seat has folded nothing until the copy below lands**, said before anything moves;
        // on a card of a tensor group that holds every head's state the state is cleared first,
        // as a cold seat's is, since the page holds this card's own heads alone (a rank that holds
        // its own heads' state alone, TF-P02-099, restores it whole in one run).
        if layout.states.len() > 1 {
            self.clear_carried_state_of(index)?;
        } else {
            self.runner.wait_behind()?;
            if let Some(held) = self.state_positions.get_mut(index) {
                *held = 0;
            }
        }
        // a pool with a host tier makes the card's room first (the memory plan's section 3.6b)
        self.card_room_for(index, 0, positions, &[])?;
        // a pool short of blocks now is the ordinary shortage, as a pass's own mapping answers it
        let mapped = self.pool.table.map_and_row(index, positions);
        let mapped = mapped.map_err(|refusal| self.mapping_refusal(index, positions, refusal))?;
        if mapped.region() != index {
            return Err(io::Error::other(format!(
                "a restore into seat {index} was handed a row mapped for region {}",
                mapped.region()
            )));
        }
        if let Some(row) = mapped.to_send() {
            self.block_table.write(mapped.at(), row)?;
        }
        self.send_append_row()?;
        let physical = self
            .pool
            .table
            .physical(index, blocks)
            .map_err(io::Error::other)?
            .ok_or_else(|| refused(io::ErrorKind::Unsupported, "a grid card parks no seat"))?;
        let (host, rope, drafter) = self
            .parked_seats
            .held
            .iter()
            .find(|parked| parked.handle == handle)
            .filter(|parked| parked.blocks == blocks)
            .map(|parked| (parked.buffer.va(), parked.rope.clone(), parked.drafter))
            .ok_or_else(|| refused(io::ErrorKind::NotFound, "a parked seat nobody holds"))?;
        let (states, windows) = (
            self.working.state_records.va(),
            self.working.state_records.va(),
        );
        let mut plan = Vec::new();
        let mut at = 0_u64;
        for run in &layout.states {
            plan.push(copy_exact(
                states + run.offset as u64,
                host + at,
                run.bytes,
                plan.is_empty(),
            )?);
            at += run.bytes as u64;
        }
        plan.push(copy_exact(
            windows + layout.window.offset as u64,
            host + at,
            layout.window.bytes,
            false,
        )?);
        plan.extend(block_copies(
            &self.kv_arenas(),
            &physical,
            self.kv_block_bytes()?,
            host,
            layout.bytes,
            false,
        )?);
        // the shared drafter's part adopted where it was parked with the seat (a part this drafter
        // cannot take now leaves the seat drafting once it has written a window)
        let mut adopted = false;
        if let Some(image) = self.shared_drafter_adopt(index, positions, drafter) {
            let (_, kv) = self.parked_target_bytes(positions)?;
            match self.shared_drafter_copies(&image, host + (layout.bytes + kv) as u64, false) {
                Ok((copies, _)) => {
                    plan.extend(copies);
                    adopted = true;
                }
                Err(error) => {
                    self.shared_drafter_release(index);
                    eprintln!("tenta-backend-amd shared_drafter_image_refused {error}");
                }
            }
        }
        self.submit_copies(&plan)?;
        eprintln!(
            "tenta-backend-amd unpark_seat seat={index} positions={positions} handle={handle} drafter_part={drafter} \
             drafter_adopted={adopted}"
        );
        if let Some(held) = self.state_positions.get_mut(index) {
            *held = positions;
        }
        // the seat's rows turn as they did before it was parked
        if let Some(held) = self.seat_rope.get_mut(index) {
            *held = rope;
        }
        if let Some(drafter) = self.drafter.as_deref_mut() {
            drafter.start_at(index, positions);
        }
        if let Some(slot) = self.prefetched.get_mut(index) {
            *slot = None;
        }
        if let Some(asked) = self.asked.get_mut(index) {
            *asked = (false, false, 0);
        }
        if let Some(once) = self.asked_once.get_mut(index) {
            *once = false;
        }
        if let Some(selected) = self.selected.get_mut(index) {
            selected.clear();
        }
        Ok((positions, physical))
    }

    /// **Forgets `handle`'s parked seat** and gives its host memory back; `true` when this card
    /// held it.
    pub fn drop_parked_seat(&mut self, handle: u64) -> bool {
        let Some(index) = self
            .parked_seats
            .held
            .iter()
            .position(|parked| parked.handle == handle)
        else {
            return false;
        };
        self.parked_seats.held.swap_remove(index);
        true
    }

    /// Whether this card holds any parked seat.
    #[must_use]
    pub fn has_parked_seats(&self) -> bool {
        !self.parked_seats.held.is_empty()
    }

    /// One seat's copies, in submissions the runner's arena holds, each complete on return.
    fn submit_copies(&mut self, plan: &[Dispatch]) -> io::Result<()> {
        for (part, chunk) in plan.chunks(COPY_SUBMISSION).enumerate() {
            let mut chunk = chunk.to_vec();
            if part > 0
                && let Some(first) = chunk.first_mut()
            {
                first.barrier = true;
            }
            self.runner.submit(&chunk)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    /// **Consecutive physical blocks are one run, and a gap starts another**, in seat order.
    ///
    /// **Mutation.** Compare with `first + length - 1` (a run one block short): `[3, 4]` splits.
    #[test]
    fn consecutive_blocks_are_one_run() {
        assert_eq!(block_runs(&[]), vec![]);
        assert_eq!(block_runs(&[7]), vec![(0, 7, 1)]);
        assert_eq!(
            block_runs(&[3, 4, 5, 9, 10, 2]),
            vec![(0, 3, 3), (3, 9, 2), (5, 2, 1)]
        );
    }

    /// **Each block lands at its arena's base plus its physical index times its row, and at its
    /// place in the host buffer**: keys of every block of a layer, then their values, after the
    /// page; the direction swaps source and destination and nothing else.
    ///
    /// **Mutations.** Address the card block by its seat index instead of its physical one, swap
    /// the value and key widths, or leave out the page: an address moves.
    #[test]
    fn a_seats_blocks_land_where_the_arenas_and_the_buffer_hold_them() {
        let layers = [(0x10_0000_u64, 0x20_0000_u64), (0x30_0000, 0x40_0000)];
        let physical = [5_u32, 6, 2];
        let (key, value) = (9_216_usize, 16_640_usize);
        let host = 0x9000_0000_u64;
        let page = 4_096;
        let out = block_copies(&layers, &physical, (key, value), host, page, true).unwrap();
        // Two runs ([5, 6] and [2]) of two arenas over two layers.
        assert_eq!(out.len(), 8);
        let address = |dispatch: &Dispatch, offset: usize| {
            dispatch
                .arguments
                .iter()
                .find(|(at, _)| *at == offset)
                .unwrap()
                .1
        };
        let span = (key + value) * 3;
        // layer 0, run [5, 6]: keys, then values
        assert_eq!(address(&out[0], 0), host + page as u64);
        assert_eq!(address(&out[0], 8), 0x10_0000 + 5 * key as u64);
        assert_eq!(address(&out[0], 16), (2 * key / 16) as u64);
        assert_eq!(address(&out[1], 0), host + (page + 3 * key) as u64);
        assert_eq!(address(&out[1], 8), 0x20_0000 + 5 * value as u64);
        // layer 0, run [2]: the third block of the seat
        assert_eq!(address(&out[2], 0), host + (page + 2 * key) as u64);
        assert_eq!(address(&out[2], 8), 0x10_0000 + 2 * key as u64);
        assert_eq!(
            address(&out[3], 0),
            host + (page + 3 * key + 2 * value) as u64
        );
        // layer 1 starts one layer's span later
        assert_eq!(address(&out[4], 0), host + (page + span) as u64);
        assert_eq!(address(&out[4], 8), 0x30_0000 + 5 * key as u64);
        // only the first dispatch waits for what came before
        assert!(out[0].barrier && out.iter().skip(1).all(|dispatch| !dispatch.barrier));
        let back = block_copies(&layers, &physical, (key, value), host, page, false).unwrap();
        for (out, back) in out.iter().zip(&back) {
            assert_eq!(address(out, 0), address(back, 8));
            assert_eq!(address(out, 8), address(back, 0));
            assert_eq!(address(out, 16), address(back, 16));
        }
    }

    /// **A run copies exactly its bytes**: a workgroup count rounded up, the quads exact, and a
    /// width that is not whole quads refused.
    #[test]
    fn a_run_copies_exactly_its_bytes() {
        let dispatch = copy_exact(0x1000, 0x2000, 16_640, true).unwrap();
        assert_eq!(dispatch.arguments[2], (16, 1_040));
        assert_eq!(dispatch.workgroups, 3);
        assert!(copy_exact(0, 0, 24, false).is_err());
        assert!(copy_exact(0, 0, 0, false).is_err());
    }
}
