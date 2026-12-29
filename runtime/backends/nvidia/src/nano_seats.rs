// =============================================================================
// File: nano_seats.rs
// Description: What the seats of a Nano target hold on a card: a record of recurrent state each, and blocks of one cache. The
//              driver's side hands both out and gives them memory, and each stage is told which are a seat's.
// Example: let taken = memory.take(seat)?; seats.hold(seat, page, true)?; let record = seats.record(seat)?;
// =============================================================================

use crate::driver::{CLASS_GRANULE, Card, DeviceBuffer, DeviceView, DriverError, GrowableBuffer};
use crate::engine::EngineError;
use crate::engine::pages::{PageMemory, PageTake, RecurrentPagePool};
use crate::nano_attention::{CachePlanes, LAYER_BLOCK, POSITIONS};
use crate::stream::{PageMaps, page_arena, pool_arena, stream_extent_blocks};
use std::ops::Range;
use std::sync::Arc;
use tenta_cache::device_ledger::Account;
use tenta_execution_artifact::nemochonk_branches;
use tenta_tensor_parallel::nemochonk::NanoGdpLayout;

fn invalid() -> EngineError {
    EngineError::from("invalid Nano seat")
}

fn error(e: impl std::fmt::Display) -> EngineError {
    EngineError(e.to_string())
}

/// The copies of a record that a wide pass which stands has beside those of any call: the one it walks, and the one that
/// keeps a state.
pub(crate) const HELD_COPIES: usize = 2;

/// How many seats a target answers and what they may hold together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NanoSeatPlaces {
    /// Seat numbers. Each may hold a record.
    pub seats: usize,
    /// Most blocks of a seat.
    pub window: usize,
    /// Blocks of the cache over every seat.
    pub blocks: usize,
    /// Records beside those of the seats: a pass of a prompt that may stop walks one, so that the seat's own stays where it
    /// stands, and the others hold states that prompts keep on their way.
    pub copies: usize,
    /// Whether the cache and the records take memory as seats grow, which one card alone does. Otherwise they are whole from
    /// the start.
    pub grows: bool,
}

impl NanoSeatPlaces {
    /// One seat of `positions`, whose memory is whole from the start.
    #[must_use]
    pub const fn alone(positions: usize) -> Self {
        let blocks = positions.div_ceil(POSITIONS);
        Self {
            seats: 1,
            window: blocks,
            blocks,
            copies: 1,
            grows: false,
        }
    }

    pub(crate) const fn admits(&self) -> bool {
        self.seats > 0 && self.window > 0 && self.blocks > 0 && self.copies > 0
    }
}

/// The sparse layers among `layers`.
pub(crate) fn sparse_layers(layers: &Range<usize>) -> usize {
    let sparse = |id: &usize| nemochonk_branches(*id).is_some_and(|(sparse, _)| sparse);
    layers.clone().filter(sparse).count()
}

/// The layers whose planes a block of the cache holds on the card of `layers`: the sparse ones, and behind them on the last
/// stage that of the prediction head, which reads every row of a seat.
fn cache_layers(layers: &Range<usize>) -> usize {
    let last = layers.end == tenta_core_types::ModelShape::nemochonk_nano().layers;
    sparse_layers(layers) + usize::from(last)
}

/// The bytes that a stage of `layers` holds of one block of the cache.
#[must_use]
pub(crate) fn block_bytes(layers: &Range<usize>) -> usize {
    cache_layers(layers) * LAYER_BLOCK
}

/// The bytes of a seat's record on the card of `layers`: the matrices, and the histories behind them.
///
/// # Errors
/// Layers without a recurrent one.
pub(crate) fn record_bytes(layers: &Range<usize>) -> Result<usize, EngineError> {
    Ok(record_layout(layers)?.lengths().iter().sum())
}

/// How the record of a seat is laid out on the card of `layers`: the matrices, and the histories behind them.
pub(crate) fn record_layout(layers: &Range<usize>) -> Result<NanoGdpLayout, EngineError> {
    let whole = NanoGdpLayout::for_ranks(1).map_err(error)?.pop();
    whole.ok_or_else(invalid)?.stage(layers).map_err(error)
}

/// Where a layer's matrix and history lie in a record.
pub(crate) fn record_places(layout: &NanoGdpLayout, layer: usize) -> Result<[u64; 2], EngineError> {
    let [matrix, history] = layout.ranges(layer).map_err(error)?;
    let histories = layout.lengths()[0];
    Ok([matrix.start, histories + history.start].map(|at| at as u64))
}

/// The fixed memory of the seats of a stage: the copies of the prompts that may stop, and the cache and the records of the
/// seats where they are whole from the start.
///
/// # Errors
/// As [`record_bytes`].
pub(crate) fn fixed_bytes(
    layers: &Range<usize>,
    places: &NanoSeatPlaces,
) -> Result<u64, EngineError> {
    let record = record_bytes(layers)?;
    let whole = granules(places.blocks * block_bytes(layers)) + granules(places.seats * record);
    Ok(granules(places.copies * record) + if places.grows { 0 } else { whole })
}

/// What an allocation of `bytes` takes of a card.
pub(crate) const fn granules(bytes: usize) -> u64 {
    (bytes as u64).next_multiple_of(CLASS_GRANULE)
}

/// The maps behind the records and the cache of a target whose seats grow, empty for any other.
#[derive(Default)]
pub(crate) struct SeatMaps {
    card: Option<Arc<Card>>,
    records: Option<PageMaps>,
    cache: Vec<GrowableBuffer>,
}

/// Which record each seat holds, and the memory behind the records and the cache. The driver's side has it, and its answers
/// are the same on every stage.
pub(crate) struct SeatMemory {
    records: RecurrentPagePool,
    maps: SeatMaps,
}

/// The records' memory during a take, and the record that has to be zeroed for it.
struct Backing<'a> {
    maps: &'a mut SeatMaps,
    used: Option<usize>,
}

impl PageMemory for Backing<'_> {
    fn map_up_to(&mut self, page: usize) -> Result<bool, EngineError> {
        let (Some(card), Some(records)) = (&self.maps.card, &mut self.maps.records) else {
            return Ok(true);
        };
        if page < records.mapped_pages {
            return Ok(true);
        }
        records.map_up_to(page, card.free_memory()?)
    }

    fn zero(&mut self, page: usize) -> Result<(), EngineError> {
        self.used = Some(page);
        Ok(())
    }

    fn frontier(&self) -> Option<usize> {
        self.maps.records.as_ref().and_then(PageMaps::frontier)
    }
}

impl SeatMemory {
    /// The table of the records of `places`, each of `record` bytes over every stage.
    pub(crate) fn new(places: &NanoSeatPlaces, record: u64, maps: SeatMaps) -> Self {
        Self {
            records: RecurrentPagePool::new(places.seats, places.seats, record),
            maps,
        }
    }

    pub(crate) const fn records(&self) -> &RecurrentPagePool {
        &self.records
    }

    /// The seat's record, taken where it holds none, and whether another seat has used it.
    pub(crate) fn take(&mut self, seat: usize) -> Result<(PageTake, bool), EngineError> {
        let mut backing = Backing {
            maps: &mut self.maps,
            used: None,
        };
        let taken = self.records.take(seat, &mut backing)?;
        Ok((taken, backing.used.is_some()))
    }

    pub(crate) fn give_back(&mut self, seat: usize) {
        self.records.give_back(seat);
    }

    /// Whether records above the highest one that a seat holds have memory.
    pub(crate) fn holds_more(&self) -> bool {
        let mapped = self.maps.records.as_ref().map(|maps| maps.mapped_pages);
        mapped.is_some_and(|mapped| mapped > self.records.top())
    }

    /// Give the card the memory of those records. No pass that used one of them may be queued.
    pub(crate) fn trim(&mut self) -> Result<usize, EngineError> {
        let Some(maps) = &mut self.maps.records else {
            return Ok(0);
        };
        let freed = maps.trim(self.records.top());
        self.records.note_frontier(maps.frontier());
        freed
    }

    /// The bytes that the records have mapped, none where they are whole.
    pub(crate) fn mapped_bytes(&self) -> u64 {
        self.maps
            .records
            .as_ref()
            .map_or(0, |maps| maps.mapped_bytes() as u64)
    }

    /// The bytes that `takes` more records map.
    pub(crate) fn takes_map_bytes(&self, takes: usize) -> u64 {
        let maps = takes.checked_sub(1).zip(self.maps.records.as_ref());
        maps.map_or(0, |(last, maps)| {
            maps.map_bytes_up_to(self.records.nth_free(last))
        })
    }

    /// The bytes that the next record maps, none where it has memory.
    pub(crate) fn next_map_bytes(&self) -> u64 {
        let maps = self.maps.records.as_ref();
        maps.map_or(0, |maps| maps.next_map_bytes(self.records.lowest_free()))
    }

    /// The maps of the cache, for the pool that gives it memory. None where it is whole.
    pub(crate) fn take_cache(&mut self) -> Vec<GrowableBuffer> {
        std::mem::take(&mut self.maps.cache)
    }

    /// Charge the maps of the records to `account`, those that stand among them.
    pub(crate) fn attach(&mut self, account: &Arc<Account>) -> Result<(), DriverError> {
        let mut records = self
            .maps
            .records
            .iter_mut()
            .flat_map(|maps| &mut maps.arenas);
        records.try_for_each(|(map, _)| map.attach_account(Arc::clone(account)))
    }
}

/// The records and the cache of the seats of one stage, as its passes read them.
pub(crate) struct NanoSeats {
    layers: Range<usize>,
    layout: NanoGdpLayout,
    record: usize,
    places: NanoSeatPlaces,
    memory: DeviceBuffer,
    /// The record of each seat that holds one.
    held: Vec<Option<usize>>,
    /// The copies of [`NanoSeatPlaces::copies`], and the seat whose passes walk each one.
    copies: DeviceBuffer,
    walks: Vec<Option<usize>>,
    /// Absent where no layer of the stage attends.
    cache: Option<DeviceBuffer>,
}

impl NanoSeats {
    /// The memory of the seats on the card of `layers`, and the maps behind it.
    pub(crate) fn open(
        card: &Arc<Card>,
        layers: &Range<usize>,
        places: NanoSeatPlaces,
    ) -> Result<(Self, SeatMaps), EngineError> {
        if !places.admits() {
            return Err(invalid());
        }
        let record = record_bytes(layers)?;
        let mut arenas = Vec::new();
        let memory = page_arena(card, (places.seats, record), places.grows, &mut arenas)?;
        let mut maps = SeatMaps {
            card: places.grows.then(|| Arc::clone(card)),
            records: places.grows.then_some(PageMaps {
                arenas,
                mapped_pages: 0,
            }),
            cache: Vec::new(),
        };
        let block = block_bytes(layers);
        let cache = if block == 0 {
            None
        } else {
            let extent = if places.grows {
                Some(stream_extent_blocks(&[block], card.growable_granule()?))
            } else {
                None
            };
            Some(pool_arena(
                card,
                (places.blocks, block),
                extent,
                &mut maps.cache,
            )?)
        };
        let seats = Self {
            layers: layers.clone(),
            layout: record_layout(layers)?,
            record,
            memory,
            held: vec![None; places.seats],
            copies: card.alloc(places.copies * record)?,
            walks: vec![None; places.copies],
            places,
            cache,
        };
        Ok((seats, maps))
    }

    pub(crate) const fn places(&self) -> &NanoSeatPlaces {
        &self.places
    }

    /// The memory of every block of the cache.
    pub(crate) const fn cache(&self) -> Option<&DeviceBuffer> {
        self.cache.as_ref()
    }

    /// The planes of a sparse layer over every block.
    pub(crate) fn planes(&self, layer: usize) -> Result<CachePlanes<'_>, EngineError> {
        let sparse = nemochonk_branches(layer).is_some_and(|(sparse, _)| sparse);
        if !sparse || !self.layers.contains(&layer) {
            return Err(invalid());
        }
        self.planes_at(sparse_layers(&(self.layers.start..layer)))
    }

    /// The planes of the prediction head over every block, which the last stage alone has.
    pub(crate) fn head_planes(&self) -> Result<CachePlanes<'_>, EngineError> {
        self.planes_at(sparse_layers(&self.layers))
    }

    fn planes_at(&self, index: usize) -> Result<CachePlanes<'_>, EngineError> {
        let cache = self.cache.as_ref().ok_or_else(invalid)?;
        CachePlanes::of(cache, [index, cache_layers(&self.layers)])
    }

    /// The copy that the passes of the seat walk.
    fn walk(&self, seat: usize) -> Option<usize> {
        self.walks.iter().position(|walk| *walk == Some(seat))
    }

    fn page(&self, seat: usize) -> Result<usize, EngineError> {
        let page = self.held.get(seat).copied().flatten();
        Ok(page.ok_or("a Nano seat without a record")?)
    }

    /// The seat's own record.
    fn own(&self, seat: usize) -> Result<DeviceBuffer, EngineError> {
        Ok(self
            .memory
            .alias(self.page(seat)? * self.record, self.record)?)
    }

    fn copy(&self, walk: usize) -> Result<DeviceBuffer, EngineError> {
        Ok(self.copies.alias(walk * self.record, self.record)?)
    }

    /// Where the record starts that a pass of the seat runs on: the copy it walks, or its own.
    pub(crate) fn record(&self, seat: usize) -> Result<u64, EngineError> {
        let record = match self.walk(seat) {
            Some(walk) => self.copy(walk)?,
            None => self.own(seat)?,
        };
        Ok(record.address())
    }

    /// Give the seat the record `page`, zeroed where another seat has `used` it. The zeros are queued behind every pass that
    /// the card has.
    pub(crate) fn hold(&mut self, seat: usize, page: usize, used: bool) -> Result<(), EngineError> {
        if page >= self.places.seats || self.held.contains(&Some(page)) {
            return Err(invalid());
        }
        *self.held.get_mut(seat).ok_or_else(invalid)? = Some(page);
        if used { self.clear(seat) } else { Ok(()) }
    }

    pub(crate) fn holds(&self, seat: usize) -> bool {
        self.held.get(seat).is_some_and(Option::is_some)
    }

    /// Zero the record of a seat that starts again.
    pub(crate) fn clear(&mut self, seat: usize) -> Result<(), EngineError> {
        self.give_shadow(seat);
        Ok(self.state(seat)?.fill(0)?)
    }

    /// The bytes of the seat's own record.
    pub(crate) fn state(&self, seat: usize) -> Result<DeviceView<'_>, EngineError> {
        Ok(self
            .memory
            .view(self.page(seat)? * self.record, self.record)?)
    }

    /// Fill the seat's record with values that are no number.
    #[cfg(test)]
    pub(crate) fn spoil(&self, seat: usize) -> Result<(), EngineError> {
        Ok(self.state(seat)?.fill(0xff)?)
    }

    /// The seat holds no record any more.
    pub(crate) fn give_back(&mut self, seat: usize) {
        self.give_shadow(seat);
        if let Some(held) = self.held.get_mut(seat) {
            *held = None;
        }
    }

    /// Let the next passes of a seat walk its record in `copy`, so that its own stays where the seat stands.
    ///
    /// # Errors
    /// A seat that walks another one, or a copy that another seat walks, before any effect.
    pub(crate) fn shadow(&mut self, seat: usize, copy: usize) -> Result<(), EngineError> {
        if self.walk(seat).is_some() || self.walks.get(copy) != Some(&None) {
            return Err(invalid());
        }
        self.copy(copy)?.copy_from(&self.own(seat)?, self.record)?;
        self.walks[copy] = Some(seat);
        Ok(())
    }

    /// Queue the copy of the record that the seat's passes run on into `copy`: of one layer, or of all of them.
    ///
    /// # Errors
    /// A copy that a seat walks, or a layer without a state.
    pub(crate) fn keep(
        &self,
        seat: usize,
        copy: usize,
        layer: Option<usize>,
    ) -> Result<(), EngineError> {
        if self.walks.get(copy) != Some(&None) {
            return Err(invalid());
        }
        let from = match self.walk(seat) {
            Some(walk) => self.copy(walk)?,
            None => self.own(seat)?,
        };
        let to = self.copy(copy)?;
        let part = |start: usize, bytes: usize| -> Result<(), EngineError> {
            Ok(to
                .alias(start, bytes)?
                .copy_from(&from.alias(start, bytes)?, bytes)?)
        };
        let Some(layer) = layer else {
            return part(0, self.record);
        };
        let [matrix, history] = self.layout.ranges(layer).map_err(error)?;
        let [matrices, _] = self.layout.lengths();
        part(matrix.start, matrix.len())?;
        part(matrices + history.start, history.len())
    }

    /// The bytes of a copy.
    pub(crate) fn kept(&self, copy: usize) -> Result<DeviceView<'_>, EngineError> {
        Ok(self.copies.view(copy * self.record, self.record)?)
    }

    /// The copy that the seat's passes walked becomes its record.
    pub(crate) fn adopt(&mut self, seat: usize) -> Result<(), EngineError> {
        let Some(walk) = self.walk(seat) else {
            return Ok(());
        };
        self.own(seat)?.copy_from(&self.copy(walk)?, self.record)?;
        self.walks[walk] = None;
        Ok(())
    }

    /// Give the copy up. The seat stands where its own record does.
    pub(crate) fn give_shadow(&mut self, seat: usize) {
        if let Some(walk) = self.walk(seat) {
            self.walks[walk] = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::Driver;

    #[test]
    fn a_stage_prices_its_own_layers() {
        // eight sparse layers and the prediction head's
        assert_eq!(block_bytes(&(0..40)), 92_160);
        assert_eq!(record_bytes(&(0..40)).unwrap(), 31_653_888);
        let stages = [0..14, 14..27, 27..40];
        let blocks: usize = stages.iter().map(block_bytes).sum();
        let records: usize = stages.iter().map(|s| record_bytes(s).unwrap()).sum();
        assert_eq!([blocks, records], [92_160, 31_653_888]);
        assert_eq!(block_bytes(&(0..3)), 0);
        assert!(record_bytes(&(3..4)).is_err());
        let places = NanoSeatPlaces::alone(4096);
        assert_eq!(places.blocks, 256);
        let grown = NanoSeatPlaces {
            grows: true,
            ..places
        };
        let [whole, grown] = [places, grown].map(|p| fixed_bytes(&(0..40), &p).unwrap());
        // 22.5 MiB of blocks in whole granules
        assert_eq!(whole, grown + (24 << 20) + (32 << 20));
    }

    /// Two seats walk copies at once. What is adopted is the seat's, what is given up is not, and a record that is taken again
    /// is zero.
    #[test]
    #[ignore = "opens card 0"]
    fn a_seat_stands_until_its_copy_is_adopted() {
        let card = Driver::load().unwrap().open(0).unwrap();
        for grows in [false, true] {
            let places = NanoSeatPlaces {
                seats: 3,
                window: 8,
                blocks: 16,
                copies: 2,
                grows,
            };
            let (mut seats, maps) = NanoSeats::open(&card, &(0..14), places).unwrap();
            let bytes = seats.record;
            let mut memory = SeatMemory::new(&places, bytes as u64, maps);
            let hold = |memory: &mut SeatMemory, seats: &mut NanoSeats, seat| {
                let (taken, used) = memory.take(seat).unwrap();
                let PageTake::Taken(page) = taken else {
                    panic!("no record for seat {seat}");
                };
                seats.hold(seat, page, used).unwrap();
            };
            let stamp = |seats: &NanoSeats, seat: usize, byte: Option<u8>| {
                let at = seats.record(seat).unwrap();
                let copies = seats.copies.address()..seats.copies.address() + 2 * bytes as u64;
                let from = if copies.contains(&at) {
                    &seats.copies
                } else {
                    &seats.memory
                };
                let record = from.view((at - from.address()) as usize, bytes).unwrap();
                if let Some(byte) = byte {
                    record.fill(byte).unwrap();
                }
                let mut read = vec![0; bytes];
                record.read(&mut read).unwrap();
                assert!(read.iter().all(|b| *b == read[0]));
                read[0]
            };
            assert!(seats.record(0).is_err());
            for seat in [0, 1, 2] {
                assert_eq!(memory.next_map_bytes() > 0, grows);
                hold(&mut memory, &mut seats, seat);
                assert_eq!(stamp(&seats, seat, None), 0);
                stamp(&seats, seat, Some(10 + seat as u8));
            }
            assert_eq!(memory.take(0).unwrap(), (PageTake::Taken(0), false));
            assert!(seats.hold(1, 0, false).is_err(), "another seat's record");
            for seat in [0, 1] {
                seats.shadow(seat, 1 - seat).unwrap();
                assert_eq!(stamp(&seats, seat, None), 10 + seat as u8, "a copy");
                stamp(&seats, seat, Some(20 + seat as u8));
            }
            assert!(seats.shadow(2, 1).is_err(), "a copy that is walked");
            assert!(seats.keep(2, 1, None).is_err(), "a copy that is walked");
            seats.adopt(0).unwrap();
            // what a pass keeps is the record that it runs on
            seats.keep(1, 1, None).unwrap();
            seats.give_shadow(1);
            let kept = |seats: &NanoSeats| {
                let mut read = vec![0; bytes];
                seats.kept(1).unwrap().read(&mut read).unwrap();
                read
            };
            assert!(kept(&seats).iter().all(|byte| *byte == 21));
            seats.keep(1, 1, Some(0)).unwrap();
            let layer = seats.layout.ranges(0).unwrap().map(|part| part.len());
            let own = kept(&seats).iter().filter(|byte| **byte == 11).count();
            assert_eq!(own, layer.iter().sum::<usize>());
            assert_eq!([0, 1].map(|seat| stamp(&seats, seat, None)), [20, 11]);
            seats.clear(1).unwrap();
            assert_eq!(stamp(&seats, 1, None), 0);
            // the highest record goes back to the card, a lower one stays and is zeroed for the next seat
            let give = |memory: &mut SeatMemory, seats: &mut NanoSeats, seat| {
                memory.give_back(seat);
                seats.give_back(seat);
            };
            let mapped = memory.mapped_bytes();
            give(&mut memory, &mut seats, 2);
            assert_eq!(
                (memory.holds_more(), memory.trim().unwrap() > 0),
                (grows, grows)
            );
            assert_eq!(memory.mapped_bytes() < mapped, grows);
            give(&mut memory, &mut seats, 0);
            assert!(!memory.holds_more() && seats.record(0).is_err());
            hold(&mut memory, &mut seats, 2);
            assert_eq!(stamp(&seats, 2, None), 0);
            assert_eq!(memory.take_cache().len(), usize::from(grows));
        }
    }
}
