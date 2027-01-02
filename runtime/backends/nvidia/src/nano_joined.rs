// =============================================================================
// File: nano_joined.rs
// Description: The experts of a layer over the rows of several slices of one prompt pass, which read each bank together.
// Example: experts.place_latents([first, rows], &codes)?; experts.join(layer, &routes, &weights, &[])?;
// =============================================================================

//! The banks are most of what a prompt pass reads, and a pass of 2,048 rows reads nearly all of them. Rows that wait for
//! each other here share that read. The jobs, their tiles and their order inside an expert are those of any block, so a
//! row has the bits of a pass of its slice alone. What the slices bring and what they take away lies in places of their own,
//! so the room here is anybody's between two layers.

use super::{
    Bank, CODED_ROW, INNER, NANO_PACKET_BYTES, NANO_PACKET_HEAD, NanoExperts, ROUNDED_LATENT,
    ROUTES, ROW_RESULT, gates, rounded_jobs,
};
use crate::driver::{Arg, DeviceBuffer, DeviceView, LoadedKernel};
use crate::emitter::kernels::nano_prefill::experts::side_by_side;
use crate::emitter::kernels::nemochonk::bf16::experts::{ExpertMatrix, TILE_BYTES, TOKENS};
use crate::emitter::kernels::nemochonk::int8::{
    INT8_RING_BYTES, INT8_RING_TILES, int8_ring_descriptors, int8_ring_header, int8_ring_room,
    int8_row_bytes, int8_tile,
};
use crate::emitter::kernels::nemochonk::residual::EXPERT_WIDTH;
use crate::engine::EngineError;
use crate::kernel::LaunchConfig;
use crate::nano_arena::products::PromptShape;
use std::ops::Range;
use tenta_tensor_parallel::nemochonk::{ExpertJob, expert_dispatch};

fn invalid() -> EngineError {
    EngineError::from("invalid Nano expert join")
}

/// Where a joined pass has its parts in the work of its rank, from the front to the back: the heads of its reduction, the
/// packets of its goes with the activations of one behind them, its latent rows as the experts read them, and the experts' lines.
#[derive(Debug, PartialEq, Eq)]
struct Places {
    heads: Range<usize>,
    room: Range<usize>,
    latents: Range<usize>,
    lines: Range<usize>,
}

impl Places {
    /// The parts for `rows` rows whose latent rows have `latent` bytes each.
    fn of(work: usize, rows: usize, latent: usize) -> Option<Self> {
        let lines = work.checked_sub(rows * ROW_RESULT)?;
        let latents = lines.checked_sub(rows * latent)?;
        let heads = rows * NANO_PACKET_HEAD;
        (rows > 0 && heads < latents).then_some(Self {
            heads: 0..heads,
            room: heads..latents,
            latents: latents..lines,
            lines: lines..work,
        })
    }
}

/// Rows whose activations stand together in the widest pass: a third of those of four blocks. More would cost room and save
/// only the wait between two launches, because a launch ends where an expert's rows do.
const ACTIVATED: usize = 4 * PromptShape::CODED.rows / 3;

/// Rows from which a pass goes through a ring of activations. Fewer leave its tiles half empty while every one of them still
/// streams a whole matrix: over the picks of a real prompt the ring's launch takes 9 to 16 % longer than the two at 2,048 rows,
/// as long at 4,096, and 5 to 8 % less at 6,144 and 9 to 13 % less at 16,384. A line's bits are the same either way.
pub(super) const RING_FROM: usize = 2 * PromptShape::CODED.rows + 1;

/// Most descriptor bytes of both launches over the jobs of `rows` rows.
const fn tiles(rows: usize, tokens: usize) -> usize {
    2 * (rows * ROUTES / tokens + 512) * int8_tile(tokens)
}

/// Bytes of the widest pass of `shape` with several slices: its lines, its latent rows and its packets, and the activations of
/// [`ACTIVATED`] rows, in tiles of either width, or those of a `ring`.
pub(super) const fn work(shape: PromptShape, ring: bool) -> usize {
    let rows = shape.most();
    if ring && rows >= RING_FROM {
        let packet = int8_ring_room(rows * ROUTES);
        return rows * (ROW_RESULT + CODED_ROW + NANO_PACKET_HEAD) + packet + INT8_RING_BYTES;
    }
    let [a, b] = [tiles(rows, 64), tiles(rows, 128)];
    let tiles = if a > b { a } else { b };
    let joined = rows * (ROW_RESULT + CODED_ROW + NANO_PACKET_HEAD) + tiles;
    if shape.slices > 1 {
        joined + ACTIVATED * ROUTES * int8_row_bytes(INNER)
    } else {
        0
    }
}

/// [`work`] under the plan that rounds its rows, whose activations are in BF16 and whose tiles are all of one width.
pub(super) const fn rounded_work(shape: PromptShape) -> usize {
    if shape.slices < 2 {
        return 0;
    }
    let rows = shape.most();
    let tiles = 2 * (rows * ROUTES / TOKENS + 512) * TILE_BYTES;
    rows * (ROW_RESULT + ROUNDED_LATENT + NANO_PACKET_HEAD)
        + tiles
        + ACTIVATED * ROUTES * ExpertMatrix::Up.line()
}

/// Jobs whose activations stand together: an up launch and the down launch behind it, each with the place of its
/// descriptors.
struct Go {
    jobs: Range<usize>,
    up: (usize, LaunchConfig),
    down: (usize, LaunchConfig),
}

/// Cut jobs that stand side by side by expert into goes of at most `most`. A go ends where a tile does, so all of them
/// have the tiles of one, `tokens` each.
pub(super) fn goes(list: &[ExpertJob], tokens: usize, most: usize) -> Option<Vec<Range<usize>>> {
    let mut goes = Vec::new();
    let mut own = 0..0;
    for run in list.chunk_by(|a, b| a.local_expert == b.local_expert) {
        for tile in run.chunks(tokens) {
            if tile.len() > most {
                return None;
            }
            if own.len() + tile.len() > most {
                goes.push(own.clone());
                own.start = own.end;
            }
            own.end += tile.len();
        }
    }
    goes.extend((!own.is_empty()).then_some(own));
    Some(goes)
}

impl NanoExperts {
    /// Whether the slices of a pass may read the banks of the layer together: one card holds them whole and they read
    /// coded or rounded rows.
    pub(in super::super) fn joins(&self, layer: usize) -> bool {
        self.cache.is_none() && self.ranks.len() == 1 && (self.coded(layer) || self.rounds(layer))
    }

    fn places(&self, rows: usize) -> Result<Places, EngineError> {
        let [rank] = self.ranks.as_slice() else {
            return Err(invalid());
        };
        Places::of(rank.work.len(), rows, self.latent).ok_or_else(invalid)
    }

    /// Bring a slice's latent rows as the experts read them, which are those of a pass of `rows` from its row `first` on.
    pub(in super::super) fn place_latents(
        &self,
        [first, rows]: [usize; 2],
        latents: &DeviceBuffer,
    ) -> Result<(), EngineError> {
        let at = self.places(rows)?.latents;
        let place = at.start + first * self.latent;
        if self.failed || place + latents.len() > at.end {
            return Err(invalid());
        }
        let place = self.ranks[0].work.view(place, latents.len())?;
        Ok(place.write_peer(0, latents)?)
    }

    /// Queue every expert pair of a pass, whose latent rows [`Self::place_latents`] placed. [`Self::joined`] has their lines
    /// until somebody else's pass needs the room. Where the plan rounds the rows, no expert reads one that is `raised`.
    pub(in super::super) fn join(
        &mut self,
        layer: usize,
        routes: &[[usize; ROUTES]],
        weights: &[[f32; ROUTES]],
        raised: &[bool],
    ) -> Result<(), EngineError> {
        if self.failed || !self.joins(layer) || weights.len() != routes.len() || !gates(weights) {
            return Err(invalid());
        }
        let at = self.places(routes.len())?;
        if self.rounds(layer) {
            let (jobs, heads) = rounded_jobs(routes, weights, raised)?;
            self.failed = true;
            let queued = self.join_rounded(layer, &jobs[0], &at, &heads);
            return self.settle(queued);
        }
        let mut jobs = expert_dispatch(routes, 1).map_err(super::super::error)?;
        let [list] = jobs.as_mut_slice() else {
            return Err(invalid());
        };
        side_by_side(list, |job| job.local_expert);
        let mut sent = vec![0; at.heads.len()];
        Self::scatter(&jobs, weights, &mut sent, |_, _| Err(invalid()))?;
        let list = &jobs[0];
        let work = &self.ranks[0].work;
        let banks = self.ranks[0].layers.get(&layer).ok_or_else(invalid)?;
        let [up, down] = banks;
        let named: Vec<_> = list
            .iter()
            .map(|job| (job.local_expert, job.destination / ROUTES))
            .collect();
        if let Some(ring) = self.ring.as_ref().filter(|_| routes.len() >= RING_FROM) {
            let queued = self.join_ring((ring, banks), &at, &named, sent);
            return self.settle(queued);
        }
        let [_, activated] = up.lines();
        // both banks cut their tiles where a go may end
        let tokens = up.tile_tokens().max(down.tile_tokens());
        let line = 4 * EXPERT_WIDTH;
        // every go has its descriptors ahead of the activations, which they share
        let filled = at.room.start + up.header(&named) + down.header(&named);
        let most = at.latents.start.saturating_sub(filled) / activated;
        let mut turns = Vec::new();
        for jobs in goes(list, tokens, most).ok_or_else(invalid)? {
            let own = &named[jobs.clone()];
            let bytes = activated * own.len();
            let mut address = |bank: &super::Bank, jobs: &[_], from: usize, sizes: [usize; 2]| {
                let start = sent.len();
                sent.resize(start + bank.header(jobs), 0);
                let grid = bank.address(jobs, from - start, sizes, &mut sent[start..]);
                grid.map(|grid| (start, grid)).ok_or_else(invalid)
            };
            let up = address(up, own, at.latents.start, [at.latents.len(), bytes])?;
            let lines = own.iter().enumerate();
            let lines: Vec<_> = lines.map(|(line, job)| (job.0, line)).collect();
            let down = address(down, &lines, filled, [bytes, line * own.len()])?;
            turns.push(Go { jobs, up, down });
        }
        self.failed = true;
        let indexed = &self.arenas.buffers[0];
        let result = (|| -> Result<(), EngineError> {
            work.view(0, sent.len())?.write(&sent)?;
            for go in &turns {
                let activations = || work.view(filled, activated * go.jobs.len());
                let read = work.view(go.up.0, at.latents.end - go.up.0)?;
                up.launch(&go.up.1, indexed, [read, activations()?], None)?;
                let read = work.view(go.down.0, filled + activations()?.len() - go.down.0)?;
                let lines = at.lines.start + line * go.jobs.start;
                let lines = work.view(lines, line * go.jobs.len())?;
                down.launch(&go.down.1, indexed, [read, lines], None)?;
            }
            Ok(())
        })();
        self.settle(result)
    }

    /// Queue the heads of the reduction and both products of the jobs over rounded latent rows.
    fn join_rounded(
        &self,
        layer: usize,
        list: &[ExpertJob],
        at: &Places,
        heads: &[u8],
    ) -> Result<(), EngineError> {
        let work = &self.ranks[0].work;
        work.view(0, heads.len())?.write(heads)?;
        let latents = work.view(at.latents.start, at.latents.len())?;
        let rows = at.lines.len() / ROW_RESULT;
        let places = [at.room.start, at.room.end, at.lines.start];
        self.queue_rounded(layer, (list, rows), &latents, places)
    }

    /// Queue both products of the jobs `named` as one launch, whose packet follows the heads in `sent`.
    fn join_ring(
        &self,
        (ring, [up, down]): (&LoadedKernel, &[Bank; 2]),
        at: &Places,
        named: &[(usize, usize)],
        mut sent: Vec<u8>,
    ) -> Result<(), EngineError> {
        let fault = self.fault.as_ref().ok_or_else(invalid)?;
        let work = &self.ranks[0].work;
        let start = sent.len();
        sent.resize(start + int8_ring_header(named), 0);
        let filled = sent.len();
        if filled + INT8_RING_BYTES > at.latents.start {
            return Err(invalid());
        }
        let lines = 4 * EXPERT_WIDTH * named.len();
        let (tiles, grid) = int8_ring_descriptors(
            [up.bytes, down.bytes].map(|bytes| bytes as u64),
            named,
            at.latents.start - start,
            [at.latents.len(), lines],
            [INT8_RING_TILES as u32, work.card().info().multiprocessors],
            &mut sent[start..],
        )
        .ok_or_else(invalid)?;
        // the write also clears the counts of the launch before, which it follows on the stream
        work.view(0, sent.len())?.write(&sent)?;
        let indexed = &self.arenas.buffers[0];
        let args = [
            Arg::View(&indexed.view(up.offset, up.bytes)?),
            Arg::View(&indexed.view(down.offset, down.bytes)?),
            Arg::View(&work.view(start, at.latents.end - start)?),
            Arg::View(&work.view(filled, INT8_RING_BYTES)?),
            Arg::View(&work.view(at.lines.start, lines)?),
            Arg::Ptr(fault),
            Arg::U32(tiles),
            Arg::U32(INT8_RING_TILES as u32),
        ];
        ring.launch(&grid, &args, None).map_err(super::super::error)
    }

    /// The packet that the reduction of a slice reads, of `own` rows from the row `first` of a joined pass of `rows` on, and
    /// the lines of the whole pass. The packet has no peers' rows: what lies behind its heads is never read.
    pub(in super::super) fn joined(
        &self,
        [first, rows]: [usize; 2],
        own: usize,
    ) -> Result<[DeviceView<'_>; 2], EngineError> {
        let at = self.places(rows)?;
        if first + own > rows {
            return Err(invalid());
        }
        let work = &self.ranks[0].work;
        Ok([
            work.view(first * NANO_PACKET_HEAD, own * NANO_PACKET_BYTES)?,
            work.view(at.lines.start, at.lines.len())?,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nano_arena::products::MOST_SLICES;

    /// The goes have every job once and in order, none has more than fits, and together they have the tiles of one launch.
    #[test]
    fn goes_end_where_tiles_do() {
        const TILE: usize = 128;
        let picks = |rows: usize| -> Vec<[usize; ROUTES]> {
            let route = |row: usize| std::array::from_fn(|i| (row * row / 7 + 37 * i) % 512);
            (0..rows).map(route).collect()
        };
        for rows in [1, 300, 2049] {
            let mut jobs = expert_dispatch(&picks(rows), 1).unwrap();
            side_by_side(&mut jobs[0], |job| job.local_expert);
            let tiles = |jobs: &[ExpertJob]| {
                let runs = jobs.chunk_by(|a, b| a.local_expert == b.local_expert);
                runs.map(|run| run.len().div_ceil(TILE)).sum::<usize>()
            };
            for most in [TILE, 1000, rows * ROUTES] {
                let goes = goes(&jobs[0], TILE, most).unwrap();
                assert!(goes.iter().all(|go| (1..=most).contains(&go.len())));
                assert!(goes.iter().cloned().flatten().eq(0..rows * ROUTES));
                let cut: usize = goes.iter().map(|go| tiles(&jobs[0][go.clone()])).sum();
                assert_eq!(cut, tiles(&jobs[0]), "{rows} rows, {most} a go");
            }
        }
        let alone = [0; 1].map(|_| ExpertJob {
            local_expert: 3,
            destination: 0,
        });
        assert!(goes(&alone, TILE, 0).is_none());
    }

    /// The parts of a joined pass of any slices follow each other to the last byte of the work, each at a multiple of 16.
    #[test]
    fn the_parts_of_a_joined_pass_fill_the_work() {
        for (slices, ring) in (1..=MOST_SLICES).flat_map(|n| [(n, false), (n, true)]) {
            let bytes = super::super::work(PromptShape::CODED.sliced(slices), ring);
            for rows in [1, 1000, 2048].map(|last| (slices - 1) * 2048 + last) {
                let at = Places::of(bytes, rows, CODED_ROW).unwrap();
                let parts = [&at.heads, &at.room, &at.latents, &at.lines];
                assert!(parts.iter().all(|part| part.start.is_multiple_of(16)));
                assert!(parts.windows(2).all(|two| two[0].end == two[1].start));
                assert_eq!([at.heads.start, at.lines.end], [0, bytes]);
                let taken = int8_ring_room(rows * ROUTES) + INT8_RING_BYTES;
                assert!(!ring || rows < RING_FROM || at.room.len() >= taken);
                // and a narrower pass finds the room of its packet and of enough activations for a third of its lines
                let narrow = rows.min(RING_FROM - 1);
                let packet = tiles(narrow, 64).max(tiles(narrow, 128));
                let some = narrow * ROUTES / 3 * int8_row_bytes(INNER);
                let room = Places::of(bytes, narrow, CODED_ROW).unwrap().room.len();
                assert!(!ring || slices < 3 || room >= packet + some);
            }
        }
        let bytes = super::super::work(PromptShape::CODED.sliced(4), false);
        let of = |rows| Places::of(bytes, rows, CODED_ROW);
        assert!(of(0).is_none() && of(1 << 14).is_none());
    }

    /// The same for rounded rows: the widest pass has the room of its descriptors, whatever its rows pick, and of the activations
    /// of a third of four blocks, and every narrower one more.
    #[test]
    fn the_parts_of_a_rounded_pass_fill_the_work() {
        for slices in 2..=MOST_SLICES {
            let shape = PromptShape::BF16.sliced(slices);
            let bytes = super::super::work(shape, false);
            for rows in [shape.rows + 1, shape.most() - shape.rows + 1, shape.most()] {
                let at = Places::of(bytes, rows, ROUNDED_LATENT).unwrap();
                let parts = [&at.heads, &at.room, &at.latents, &at.lines];
                assert!(parts.iter().all(|part| part.start.is_multiple_of(16)));
                assert!(parts.windows(2).all(|two| two[0].end == two[1].start));
                assert_eq!([at.heads.start, at.lines.end], [0, bytes]);
                // one job in the last tile of every expert
                let tiles = (rows * ROUTES - 512).div_ceil(TOKENS) + 512;
                let activated = ACTIVATED * ROUTES * ExpertMatrix::Up.line();
                assert!(at.room.len() >= 2 * tiles * TILE_BYTES + activated - 2 * TILE_BYTES);
            }
        }
    }
}
