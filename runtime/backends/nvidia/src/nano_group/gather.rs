// =============================================================================
// File: gather.rs
// Description: The room where a card has one sparse layer's cache whole while a prompt's pass reads it: every card hands the others its own pieces.
// Example: let prefix = Prefix::of(&seats, ranks, rooms.blocks())?; gather.bring(own, &prefix, (&cache, number), &rooms)?;
// =============================================================================

//! **A card keeps the positions of its slices alone** ([`super::seats`]), and a row of a prompt attends to all of its seat's. So the
//! cards lay the pieces of the pass's seats together before a layer reads them. The rooms are filled for the next sparse layer as
//! soon as the last one is done with them, while the layers between the two run, on streams of their own.
//!
//! **The room has a region a card**, in which that card's pieces of the pass's seats lie one behind another, so what a card hands
//! out is one stretch. The regions are as long as the pass needs them, so a pass uses the room from its start on. The attention
//! reads the room as a cache of blocks of sixteen positions, by the names of [`Prefix::names`].
//!
//! **The room has memory for the prompts that the seats were promised** ([`wanted`]), out of the same budget as the cache, and
//! for more seats a pass only where nobody else asks for it ([`Rooms`]). A pass takes the rows whose seats the room holds.
//!
//! The rows of a pass come into every room with the exchange in front of the attention, and behind it each card takes the pieces
//! that hold them back into its own cache.

use super::error;
use super::places::BLOCK;
use super::records::map_on_all;
use crate::driver::{
    Arg, CLASS_GRANULE, Card, DeviceBuffer, DriverError, Event, GrowableBuffer, LoadedKernel,
    ModuleMap, Stream,
};
use crate::emitter::kernels::nano_chain::LAYER_BLOCK;
use crate::emitter::kernels::nemochonk::pieces::{PAIR, nano_pieces, nano_pieces_grid};
use crate::engine::{EngineError, target_of};
use crate::nano_attention::CachePlanes;
use std::ops::Range;
use std::sync::Arc;
use tenta_cache::device_ledger::Account;
use tenta_tensor_parallel::nemochonk::group::block_positions;

/// The positions of several seats that a pass finds room for however full the cards are: 164 MB of each of four cards. Chats go
/// on with short prompts behind long texts, and a pass is full only with many of them.
const TOGETHER: usize = 1 << 18;

/// The blocks of `block` positions that the room holds for seats which were promised so many `positions`: all of them, but no more
/// than [`TOGETHER`] or, past that, the longest one's and those that the other rows of a pass of `rows` may add.
pub(super) fn wanted(positions: &[usize], rows: usize, block: usize) -> usize {
    let blocks = positions.iter().map(|own| own.div_ceil(block));
    let longest = blocks.clone().max().unwrap_or(0);
    let least = longest + rows.div_ceil(block);
    blocks.sum::<usize>().min(least.max(TOGETHER / block))
}

/// The memory of the rooms, as much on every card, from the start of each on.
pub(super) struct Rooms {
    maps: Vec<GrowableBuffer>,
    window: usize,
    mapped: usize,
    /// The most bytes that were said to have memory.
    told: usize,
}

impl Rooms {
    /// Addresses on every card for passes whose seats have together at most `window` blocks. `whole`: with all of the memory.
    pub fn open(cards: &[Arc<Card>], window: usize, whole: bool) -> Result<Self, EngineError> {
        let open = |card: &Arc<Card>| {
            if !Self::GRANULE.is_multiple_of(card.growable_granule()?) {
                return Err("a card whose granule is no part of a Nano room's".into());
            }
            let bytes = Self::bytes_of(cards.len(), window);
            let mut map = card.reserve_growable(bytes, Self::GRANULE)?;
            map.open_to(cards);
            Ok(map)
        };
        let maps = cards.iter().map(open).collect::<Result<_, EngineError>>()?;
        let mut rooms = Self {
            maps,
            window,
            mapped: 0,
            told: 0,
        };
        if whole && !rooms.grow(rooms.bytes(window))? {
            return Err("no memory for the room of a Nano group".into());
        }
        Ok(rooms)
    }

    const GRANULE: usize = CLASS_GRANULE as usize;

    /// What the room for so many blocks takes of each of `ranks` cards.
    pub const fn bytes_of(ranks: usize, blocks: usize) -> usize {
        (ranks * blocks * LAYER_BLOCK).next_multiple_of(Self::GRANULE)
    }

    /// What the room for so many blocks takes of a card, no more than for a whole window.
    pub fn bytes(&self, blocks: usize) -> usize {
        Self::bytes_of(self.maps.len(), blocks.min(self.window))
    }

    /// The bytes of a card that have memory.
    pub const fn mapped(&self) -> usize {
        self.mapped
    }

    /// The blocks that the seats of a pass may have together.
    pub fn blocks(&self) -> usize {
        let block = self.maps.len() * LAYER_BLOCK;
        (self.mapped / block.max(1)).min(self.window)
    }

    fn layer(&self, rank: usize) -> Result<DeviceBuffer, EngineError> {
        let map = self.maps.get(rank).ok_or("no such card of a Nano group")?;
        Ok(map.buffer())
    }

    /// Charge each card's memory to its account, what it has now among it.
    pub fn attach(&mut self, accounts: &[Arc<Account>]) -> Result<(), DriverError> {
        let mut maps = self.maps.iter_mut().zip(accounts);
        maps.try_for_each(|(map, account)| map.attach_account(Arc::clone(account)))
    }

    /// Give the room `bytes` of memory on every card, whole granules. `false`: one has no place for them, and all is as before.
    /// A pass that stopped goes on in the room.
    pub fn grow(&mut self, bytes: usize) -> Result<bool, EngineError> {
        let more = bytes.saturating_sub(self.mapped);
        if more > 0 && !map_on_all(&mut self.maps, self.mapped, more)? {
            return Ok(false);
        }
        self.mapped += more;
        if self.mapped > self.told {
            self.told = self.mapped;
            eprintln!(
                "tenta-backend-nvidia nano_prompt_room most_bytes={} blocks={}: a card's room for the prompts promised so far",
                self.mapped,
                self.blocks()
            );
        }
        Ok(true)
    }

    /// Take the memory past the first `bytes` back, whole granules. No pass is on its way, and none stands.
    pub fn shrink(&mut self, bytes: usize) -> Result<(), EngineError> {
        let less = self.mapped.saturating_sub(bytes);
        for map in &mut self.maps {
            map.unmap(bytes, less)?;
        }
        self.mapped -= less;
        Ok(())
    }
}

/// The blocks of a seat in a pass, and the positions of the pass's rows among those that they hold.
pub(super) struct PassSeat<'a> {
    pub blocks: &'a [u32],
    pub rows: Range<usize>,
}

/// The pieces of a pass's seats in the room.
#[derive(Debug)]
pub(super) struct Prefix {
    /// By seat of the pass: the names of its pieces in the room, in the order of its positions.
    pub names: Vec<Vec<u32>>,
    /// The pieces that hold a position in front of the pass's rows, as pairs of a block of the cache and a place in the region of a
    /// card, the same for every card, and behind them those that hold one of the rows.
    pairs: Vec<[u32; 2]>,
    before: usize,
    /// The places of a region up to the last of the first ones.
    reach: usize,
    /// The places of a region: the blocks of all seats.
    region: usize,
}

impl Prefix {
    /// # Errors
    /// Rows past the blocks of their seat, or seats that a room of `window` blocks a card does not hold together.
    pub fn of(seats: &[PassSeat<'_>], ranks: usize, window: usize) -> Result<Self, EngineError> {
        let positions = block_positions(ranks);
        let region = seats.iter().map(|seat| seat.rows.end.div_ceil(positions));
        let region: usize = region.sum();
        if region > window {
            return Err("a pass of more positions than a Nano group gathers".into());
        }
        let (mut names, mut before, mut own) = (Vec::new(), Vec::new(), Vec::new());
        let (mut first, mut reach) = (0, 0);
        for seat in seats {
            let blocks = seat.rows.end.div_ceil(positions);
            if blocks > seat.blocks.len() {
                return Err("a pass past the blocks of a Nano seat".into());
            }
            let pieces = blocks * ranks;
            let name = |piece: usize| (piece % ranks * region + first + piece / ranks) as u32;
            names.push((0..pieces).map(name).collect());
            let pair = |block: usize| [seat.blocks[block], (first + block) as u32];
            let known = seat.rows.start.div_ceil(positions);
            before.extend((0..known).map(pair));
            own.extend((seat.rows.start / positions..blocks).map(pair));
            if known > 0 {
                reach = first + known;
            }
            first += blocks;
        }
        let known = before.len();
        before.extend(own);
        Ok(Self {
            names,
            pairs: before,
            before: known,
            reach,
            region,
        })
    }

    /// The names that the attention may meet: the places of all regions.
    pub const fn blocks(&self, ranks: usize) -> usize {
        self.region * ranks
    }

    /// The bytes of a card's region.
    const fn region_bytes(&self) -> usize {
        self.region * LAYER_BLOCK
    }
}

/// What the threads of the other cards read of a card's room.
pub(super) struct LayerRoom {
    layer: DeviceBuffer,
    /// Behind the last reader of the layer that stands in the room, and behind what the card has handed out for the next.
    free: Event,
    brought: Event,
}

/// A card's part of the gathering, which its thread has while a pass runs.
pub(super) struct Gather {
    room: Arc<LayerRoom>,
    pairs: DeviceBuffer,
    program: Arc<LoadedKernel>,
    stream: Stream,
}

/// The bytes of the pairs of a pass whose seats have together at most `window` blocks.
pub(super) const fn pairs_bytes(window: usize) -> usize {
    2 * window * PAIR
}

impl Gather {
    pub fn new(
        card: &Arc<Card>,
        (rooms, rank): (&Rooms, usize),
        stream: Stream,
        modules: &ModuleMap,
    ) -> Result<Self, EngineError> {
        let kernel = nano_pieces(target_of(card)?).map_err(|e| EngineError(format!("{e:?}")))?;
        let program = modules.load(card, &kernel.descriptor, &kernel.image);
        let room = LayerRoom {
            layer: rooms.layer(rank)?,
            free: card.create_event()?,
            brought: card.create_event()?,
        };
        Ok(Self {
            room: Arc::new(room),
            pairs: card.alloc(pairs_bytes(rooms.window))?,
            program: program.map_err(error)?,
            stream,
        })
    }

    pub const fn room(&self) -> &Arc<LayerRoom> {
        &self.room
    }

    /// Name the pieces of a new pass. The cards are at rest.
    pub fn open(&self, prefix: &Prefix) -> Result<(), EngineError> {
        let pairs = prefix.pairs.iter().flatten();
        let pairs: Vec<u8> = pairs.flat_map(|place| place.to_le_bytes()).collect();
        Ok(self.pairs.view(0, pairs.len())?.write(&pairs)?)
    }

    /// Queue what every card's room gets of this one's cache, the sparse layer `number`, behind the last readers of the rooms: `rooms`
    /// is every card's, in the order in which this one, the first of them, hands to them.
    pub fn bring<'a>(
        &self,
        own: usize,
        prefix: &Prefix,
        (cache, number): (&DeviceBuffer, usize),
        rooms: impl IntoIterator<Item = &'a LayerRoom>,
    ) -> Result<(), EngineError> {
        if prefix.before == 0 {
            return Ok(());
        }
        let (room, stream) = (&self.room, &self.stream);
        stream.wait_event(&room.free)?;
        let at = own * prefix.region_bytes();
        let region = (at, prefix.region_bytes());
        self.carry(
            0..prefix.before,
            (cache, number),
            region,
            false,
            Some(stream),
        )?;
        let source = room.layer.alias(at, prefix.reach * LAYER_BLOCK)?;
        for to in rooms.into_iter().skip(1) {
            stream.wait_peer_event(&to.free)?;
            let to = to.layer.alias(at, source.len())?;
            to.copy_from_async(&source, source.len(), stream)?;
        }
        Ok(room.brought.record(Some(stream))?)
    }

    /// Make the card's default stream wait for what every card has handed it.
    pub fn hold<'a>(
        &self,
        card: &Arc<Card>,
        rooms: impl IntoIterator<Item = &'a LayerRoom>,
    ) -> Result<(), EngineError> {
        for from in rooms {
            from.brought.hold_default_of(card)?;
        }
        Ok(())
    }

    /// The layer that stands in the room.
    pub fn planes(&self) -> Result<CachePlanes<'_>, EngineError> {
        CachePlanes::of(&self.room.layer, [0, 1])
    }

    /// Queue on the default stream the card's own pieces of the pass's rows into its cache, and free the room for the next layer.
    pub fn keep(
        &self,
        own: usize,
        prefix: &Prefix,
        cache: (&DeviceBuffer, usize),
    ) -> Result<(), EngineError> {
        let rows = prefix.before..prefix.pairs.len();
        let bytes = prefix.region_bytes();
        self.carry(rows, cache, (own * bytes, bytes), true, None)?;
        Ok(self.room.free.record(None)?)
    }

    /// Copy the pieces of these pairs between a layer of the cache and the card's region of the room.
    fn carry(
        &self,
        pairs: Range<usize>,
        (cache, number): (&DeviceBuffer, usize),
        (region, bytes): (usize, usize),
        back: bool,
        stream: Option<&Stream>,
    ) -> Result<(), EngineError> {
        let list = self.pairs.view(pairs.start * PAIR, pairs.len() * PAIR)?;
        let at = number * LAYER_BLOCK;
        let cache = cache.view(at, cache.len() - at)?;
        let room = self.room.layer.view(region, bytes)?;
        let grid = nano_pieces_grid(pairs.len(), list.len()).ok_or("a gathering of no piece")?;
        let sides = [(&cache, BLOCK), (&room, LAYER_BLOCK)];
        let [from, to] = if back { [sides[1], sides[0]] } else { sides };
        let args = [
            Arg::View(&list),
            Arg::View(from.0),
            Arg::U32(from.1 as u32),
            Arg::View(to.0),
            Arg::U32(to.1 as u32),
            Arg::U32(u32::from(back)),
        ];
        self.program.launch(&grid, &args, stream).map_err(error)?;
        Ok(())
    }

    pub fn synchronize(&self) -> Result<(), DriverError> {
        self.stream.synchronize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_tensor_parallel::nemochonk::group::{SUM_PARTS, attention_slice};

    /// Every prompt that was promised has room alone, a few of them together, and a crowd what a full pass takes.
    #[test]
    fn the_room_goes_by_the_prompts_that_were_promised() {
        const ROWS: usize = 8192;
        for block in [16, 32, 64] {
            let wanted = |positions: &[usize]| super::wanted(positions, ROWS, block);
            assert_eq!(wanted(&[]), 0);
            assert_eq!(wanted(&[0, 0]), 0);
            assert_eq!(wanted(&[1]), 1);
            assert_eq!(wanted(&[32_768, 0]), 32_768 / block);
            assert_eq!(wanted(&[5120; 32]), 32 * 5120 / block);
            assert_eq!(wanted(&[40_960; 32]), TOGETHER / block);
            assert_eq!(wanted(&[200_000, 1000, 1000]), {
                let short = 1000_usize.div_ceil(block);
                200_000_usize.div_ceil(block) + 2 * short
            });
            let long = [1 << 20, 1 << 20];
            assert_eq!(wanted(&long), ((1 << 20) + ROWS) / block);
        }
    }

    /// The cards' regions have every position of the seats once, at the place that its name says, from the card that keeps it.
    #[test]
    fn every_position_has_one_place_in_the_room() {
        const REGION: usize = 64;
        for ranks in [1, 2, 4] {
            let positions = block_positions(ranks);
            let blocks: Vec<u32> = (0..REGION as u32).map(|n| 97 * n % 1009).collect();
            let rows = [0..70, 3 * positions + 5..5 * positions, 640..641];
            let seats = rows.clone().map(|rows| PassSeat {
                blocks: &blocks,
                rows,
            });
            let prefix = Prefix::of(&seats, ranks, REGION).unwrap();
            let region = prefix.region;
            assert!(region <= REGION);
            let mut taken = vec![false; prefix.blocks(ranks)];
            for (names, rows) in prefix.names.iter().zip(rows) {
                assert!(16 * names.len() >= rows.end);
                for position in (0..rows.end).step_by(16) {
                    let name = names[position / 16] as usize;
                    assert!(!std::mem::replace(&mut taken[name], true));
                    // the card whose region has it keeps its slice
                    let (card, place) = (name / region, name % region);
                    assert_eq!(attention_slice(position) % ranks, card);
                    let pair = [blocks[position / positions], place as u32];
                    let (before, own) = prefix.pairs.split_at(prefix.before);
                    let block = position / positions * positions;
                    let block = block..block + positions;
                    assert_eq!(before.contains(&pair), block.start < rows.start);
                    let holds = rows.start < block.end && block.start < rows.end;
                    assert_eq!(own.contains(&pair), holds);
                    assert!(block.start >= rows.start || place < prefix.reach);
                }
            }
            assert!(SUM_PARTS.is_multiple_of(ranks));
            // seats that do not fit together, and rows past their blocks
            let wide = [0..REGION * positions, 0..1];
            let wide = wide.map(|rows| PassSeat {
                blocks: &blocks,
                rows,
            });
            assert!(Prefix::of(&wide, ranks, REGION).is_err());
            let short = [PassSeat {
                blocks: &blocks[..1],
                rows: 0..positions + 1,
            }];
            assert!(Prefix::of(&short, ranks, REGION).is_err());
        }
    }
}
