// =============================================================================
// File: head.rs
// Description: The model's prediction head over a Nano tensor group: the rings of the seats that draft, the readouts that rows leave and its passes.
// Example: group.attach_head(&head, image)?; let picks = group.run_head(&[(seat, 0, rows)], true)?;
// =============================================================================

//! **Every card has its share of the head**, as of the model's layers, and runs its passes as chains of the same jobs. A row's
//! readout lies at one place of every card, because every card has the streams whole. A ring is a seat's cache for the head's
//! only layer: it stands twice in the seat's blocks, so the rows that a row sees never break at its end.

use super::load::{HeldHead, head_form, head_of, share_of_head};
use super::places::{Join, Matrix, Share, VOCABULARY, WIDTH, Work};
use super::table::{JobBook, Table};
use super::{GroupRow, Kind, NanoGroup, PASSES, Pass, error};
use crate::driver::DeviceBuffer;
use crate::emitter::kernels::nano_chain::{
    BLOCK_POSITIONS, LAYER_BLOCK, MOST_ROWS, ROW, RUN, RowForm, TILE, TileKind, row,
};
use crate::engine::EngineError;
use crate::nano_arena::{Drafts, HeadInput, HeadPick, READOUT, Readout};
use crate::nano_seats::granules;
use std::collections::BTreeMap;
use tenta_execution_artifact::NanoMtpHead;
use tenta_pool_runtime::head_drafts::{AHEAD_ROWS, READ_ROWS, SEAT_READOUTS, first_seen};
use tenta_tensor_parallel::nemochonk::NanoRankLayout;

/// The seats that draft at once, and the readouts that wait for them all.
pub const RINGS: usize = 32;
const READOUTS: usize = RINGS * SEAT_READOUTS;
/// The blocks of a ring.
const RING: usize = READ_ROWS / BLOCK_POSITIONS;
/// A row and those of a draft ahead of it fit in a ring, whose rows all fit in what a row attends to.
const _: () = assert!(READ_ROWS <= super::places::ATTENDED && AHEAD_ROWS < READ_ROWS);

/// What a card has for the head.
struct HeadRank {
    /// The matrices that the jobs name by their addresses.
    _held: HeldHead,
    readouts: DeviceBuffer,
    rings: DeviceBuffer,
    /// The blocks of every ring, twice.
    blocks: DeviceBuffer,
    /// The passes that answer, and those whose rows only go into their rings.
    asks: BTreeMap<usize, Pass>,
    reads: BTreeMap<usize, Pass>,
}

pub(super) struct GroupHead {
    ranks: Vec<HeadRank>,
    drafts: Drafts,
}

/// A row of a pass of the head.
#[derive(Clone, Copy)]
struct HeadLine {
    token: u32,
    ring: usize,
    /// The row's number among those of its ring.
    place: usize,
    /// The readouts of the row before it and its own, zero for none.
    before: u64,
    leaves: u64,
}

impl GroupHead {
    pub fn passes(&self, rank: usize, answers: bool) -> Option<&BTreeMap<usize, Pass>> {
        let rank = self.ranks.get(rank)?;
        Some(if answers { &rank.asks } else { &rank.reads })
    }

    /// So many places for readouts on a card, one behind another from `at` on.
    pub fn places(&self, rank: usize, at: u64, count: usize) -> Result<DeviceBuffer, EngineError> {
        let own = usize::try_from(at).ok();
        let own = own.and_then(|at| at.checked_sub(READOUT as usize));
        let own = own.ok_or("a readout without a place")?;
        let rank = self.ranks.get(rank).ok_or("a readout on no card")?;
        Ok(rank.readouts.alias(own, count * READOUT as usize)?)
    }

    /// The address of a readout on a card. The first place is one row behind zero, which names none.
    pub fn readout(&self, rank: usize, at: u64) -> u64 {
        match self.ranks.get(rank) {
            Some(own) if at != 0 => own.readouts.address() + at - READOUT,
            _ => 0,
        }
    }
}

impl NanoGroup {
    /// Bring the prediction head to the cards.
    ///
    /// # Errors
    /// A second head, matrices that the chain does not multiply, or no room.
    pub(crate) fn attach_head(
        &mut self,
        head: &NanoMtpHead,
        image: &[u8],
    ) -> Result<(), EngineError> {
        if self.head.is_some() {
            return Err("a second prediction head".into());
        }
        self.idle()?;
        let cards: Vec<_> = self
            .ranks
            .iter()
            .map(|rank| (rank.work.card(), rank.held.share.output))
            .collect();
        let mut ranks = Vec::with_capacity(cards.len());
        for (held, rank) in head_of(head, image, &cards)?.into_iter().zip(&self.ranks) {
            let card = rank.work.card();
            let own = (&held.held.share, &held.join);
            let table = |rows: usize, answers: bool| {
                head_table(own, &self.places, rank.work.address(), rows, answers)
            };
            let table = &table;
            let tables = [true, false].into_iter();
            let tables =
                tables.flat_map(|answers| PASSES.into_iter().map(move |rows| table(rows, answers)));
            let passes = Pass::lay(card, tables)?;
            let mut passes = PASSES.into_iter().cycle().zip(passes);
            let asks = passes.by_ref().take(PASSES.len()).collect();
            let reads = passes.collect();
            let rings = card.alloc(RINGS * RING * LAYER_BLOCK)?;
            rings.fill(0)?;
            let blocks = card.alloc(RINGS * 2 * RING * 4)?;
            let own = |ring: usize| (0..2 * RING).map(move |block| ring * RING + block % RING);
            let words: Vec<u8> = (0..RINGS)
                .flat_map(own)
                .flat_map(|block| (block as u32).to_le_bytes())
                .collect();
            blocks.write(&words)?;
            ranks.push(HeadRank {
                _held: held,
                readouts: card.alloc(READOUTS * READOUT as usize)?,
                rings,
                blocks,
                asks,
                reads,
            });
        }
        for rank in &self.ranks {
            rank.work.card().synchronize()?;
        }
        self.head = Some(GroupHead {
            ranks,
            drafts: Drafts::new(READOUT, READOUTS, RINGS),
        });
        Ok(())
    }

    pub(crate) fn detach_head(&mut self) -> Result<(), EngineError> {
        self.idle()?;
        self.head = None;
        Ok(())
    }

    pub(crate) const fn has_head(&self) -> bool {
        self.head.is_some()
    }

    pub(crate) fn drafts(&self) -> Option<&Drafts> {
        self.head.as_ref().map(|head| &head.drafts)
    }

    pub(crate) fn drafts_mut(&mut self) -> Option<&mut Drafts> {
        self.head.as_mut().map(|head| &mut head.drafts)
    }

    /// Where the last rows of the seat's next run leave their readouts, a place a row, zero for none.
    pub(super) fn left(&mut self, seat: usize, rows: usize) -> Vec<(usize, Readout)> {
        self.drafts_mut()
            .map_or(Vec::new(), |drafts| drafts.left(seat, rows))
    }

    /// Run the head over rows of some seats, each of which has a ring that took `taken` rows before. With `answers` it says what
    /// it picks behind the last row of each, and where its own readout of that row is.
    ///
    /// # Errors
    /// Seats without a ring or no place for a readout, before any work, or a lost card.
    pub(crate) fn run_head(
        &mut self,
        parts: &[(usize, usize, Vec<HeadInput<'_>>)],
        answers: bool,
    ) -> Result<Vec<(HeadPick, Readout)>, EngineError> {
        let drafts = self.drafts().ok_or("no Nano head")?;
        let places = drafts.readouts(if answers { parts.len() } else { 0 }, 0);
        if answers && places.len() != parts.len() {
            return Err("no place for a readout".into());
        }
        // The rows before a seat's last answer nothing, so their keys and values are all that a later row needs of them.
        let (mut reads, mut asks) = (Vec::new(), Vec::new());
        for (index, (seat, taken, rows)) in parts.iter().enumerate() {
            let ring = drafts.ring(*seat).ok_or("a draft without a ring")?;
            let lines = rows.iter().zip(*taken..);
            let mut lines: Vec<_> = lines
                .map(|(&(token, before), place)| HeadLine {
                    token,
                    ring,
                    place,
                    before: before.map_or(0, Readout::at),
                    leaves: 0,
                })
                .collect();
            if answers {
                let last = lines.pop().ok_or("a draft behind no row")?;
                let leaves = places[index].at();
                asks.push(HeadLine { leaves, ..last });
            }
            reads.extend(lines);
        }
        for lines in reads.chunks(MOST_ROWS) {
            self.head_pass(lines, false)?;
        }
        let mut picks = Vec::with_capacity(asks.len());
        for lines in asks.chunks(MOST_ROWS) {
            for best in self.head_pass(lines, true)? {
                picks.push(HeadPick {
                    record: super::serve::record(&best),
                    share: Some(best.share),
                });
            }
        }
        Ok(picks.into_iter().zip(places).collect())
    }

    /// One pass of the head.
    fn head_pass(
        &mut self,
        lines: &[HeadLine],
        answers: bool,
    ) -> Result<Vec<super::Best>, EngineError> {
        let head = self.head.as_ref().ok_or("no Nano head")?;
        let mut headers = Vec::with_capacity(head.ranks.len());
        for (n, rank) in head.ranks.iter().enumerate() {
            let mut header = vec![0_u8; MOST_ROWS * (RUN + ROW)];
            let (_, rows) = header.split_at_mut(MOST_ROWS * RUN);
            for (line, to) in lines.iter().zip(rows.as_chunks_mut::<ROW>().0) {
                let first = first_seen(line.place);
                let own = GroupRow::cached(
                    rank.blocks.address() + (line.ring * 2 * RING * 4) as u64,
                    rank.rings.address(),
                    [
                        line.place % READ_ROWS,
                        line.place - first,
                        first % READ_ROWS,
                    ],
                );
                *to = own;
                for (at, place) in [(row::LEAVES, line.leaves), (row::BEFORE, line.before)] {
                    to[at..at + 8].copy_from_slice(&head.readout(n, place).to_le_bytes());
                }
            }
            headers.push(header);
        }
        let tokens: Vec<_> = lines.iter().map(|line| line.token).collect();
        self.run(Kind::Head { answers }, &tokens, &headers, false)
    }
}

/// The jobs of a pass of the head on the card of `held`.
fn head_table(
    (share, join): (&Share, &Join),
    places: &Work,
    base: u64,
    rows: usize,
    answers: bool,
) -> Result<Table, EngineError> {
    Table::head(share, join, places, base, rows, answers).map_err(error)
}

/// What a card of a group beside its share of the head's matrices and its constants takes for it, by its buffers.
const BESIDE: [usize; 3] = [
    RINGS * RING * LAYER_BLOCK,
    RINGS * 2 * RING * 4,
    READOUTS * READOUT as usize,
];

/// **The bytes that the model's prediction head takes of each card of a tensor group** of so many equal `ranks`.
///
/// # Errors
/// A number of cards that the group does not have, or a head of matrices that it does not multiply.
pub fn nano_group_head_bytes(head: &NanoMtpHead, ranks: usize) -> Result<u64, EngineError> {
    let layout = NanoRankLayout::of_head_group(head, ranks).map_err(error)?;
    let own = layout.arena_bytes().iter().copied().max();
    // the output matrix is the model's, of the head's own kind, and no job's size asks where it lies
    let kind = match head_form(head) {
        RowForm::Codes => TileKind::Q8,
        RowForm::Numbers => TileKind::Bf16,
    };
    let output = Matrix::new(0, [VOCABULARY / ranks, WIDTH / TILE], kind);
    let ((share, join), constants) = share_of_head(head, &layout, output)?;
    let work = Work::new(share.form(), ranks, READ_ROWS, [0; 2])?;
    let mut bytes = vec![own.ok_or("a Nano head over no card")? as usize, constants];
    bytes.extend(BESIDE);
    let mut book = JobBook::default();
    for answers in [true, false] {
        for rows in PASSES {
            let table = head_table((&share, &join), &work, 0, rows, answers)?;
            book.take(&table);
            bytes.push(JobBook::list_bytes(&table));
        }
    }
    bytes.push(book.bytes());
    Ok(bytes.into_iter().map(granules).sum())
}
