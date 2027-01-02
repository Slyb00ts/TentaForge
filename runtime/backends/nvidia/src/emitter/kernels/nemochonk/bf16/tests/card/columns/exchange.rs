// =============================================================================
// File: exchange.rs
// Description: Lifted quarters of Nano's BF16 sums between real cards: every row owner gets the quarters it lacks and adds the four in order.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia columns::exchange -- --ignored --test-threads 1
// =============================================================================

//! A card makes its quarters for every row of a pass. The owner of some rows copies those of the other cards into places that are numbered by
//! the quarter, and adds all four as `((q0 + q1) + q2) + q3`. Two cards hand over two quarters each, unadded. The word of a row goes the same way.
//!
//! **The exchange of the decode rows is not used.** It adds by a tree and may round what crosses to BF16.
//!
//! **Nothing here waits without an end.** The host looks at events for a limited time. The one test that holds a stream back lets it go
//! behind a failure and after a time, and ends the process should the driver keep it nevertheless.

use super::*;
use crate::driver::{Event, PinnedBuffer, Stream, StreamKind};
use std::sync::{Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

/// Outputs of a divided matrix, and the bytes of a row of a quarter.
const OUTPUTS: usize = 3072;
const LINE: usize = 4 * OUTPUTS;
/// Room before and behind everything that a card writes: a row, so a copy that is a row too long stays in the buffer and is seen.
const GUARD: usize = LINE;
const FILL: u8 = 0x5a;
/// How long the host waits for a card.
const LIMIT: Duration = Duration::from_secs(20);
/// Rows of a pass: fewer than cards, around a block, and a number that no count of cards divides.
const TOKENS: [usize; 8] = [1, 3, 127, 128, 129, 257, 2048, 2049];

pub(super) type Said<T> = Result<T, String>;

fn say(error: impl std::fmt::Debug) -> String {
    format!("{error:?}")
}

/// The rows that each card owns.
fn owned(tokens: usize, cards: usize) -> Vec<Range<usize>> {
    (0..cards)
        .map(|card| tokens * card / cards..tokens * (card + 1) / cards)
        .collect()
}

/// What one card hands to another.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Edge {
    from: usize,
    to: usize,
    quarters: Range<usize>,
    rows: Range<usize>,
}

impl Edge {
    fn bytes(&self) -> usize {
        self.quarters.len() * self.rows.len() * LINE
    }

    /// Where a quarter lies in the room of the owner.
    fn place(&self, index: usize) -> usize {
        GUARD + index * (self.rows.len() * LINE + GUARD)
    }
}

/// Every edge of a pass. An owner of no rows gets nothing.
fn edges(tokens: usize, cards: usize) -> Vec<Edge> {
    let each = QUARTERS / cards;
    let mut all = Vec::new();
    for (to, rows) in owned(tokens, cards).into_iter().enumerate() {
        for from in (0..cards).filter(|&from| from != to && !rows.is_empty()) {
            all.push(Edge {
                from,
                to,
                quarters: from * each..(from + 1) * each,
                rows: rows.clone(),
            });
        }
    }
    all
}

/// Whether some cards can hand quarters to each other. The driver would copy between cards without a direct path through the host, so each
/// direction is asked for.
fn admit(ordinals: &[u32], mut direct: impl FnMut(u32, u32) -> Said<bool>) -> Said<()> {
    let different: BTreeSet<_> = ordinals.iter().collect();
    if ![2, 4].contains(&ordinals.len()) || different.len() != ordinals.len() {
        return Err(format!("{ordinals:?} are not two or four cards"));
    }
    let mut closed = Vec::new();
    for &to in ordinals {
        for &from in ordinals.iter().filter(|&&from| from != to) {
            if !direct(to, from)? {
                closed.push(format!("card {to} cannot read card {from}"));
            }
        }
    }
    if closed.is_empty() {
        Ok(())
    } else {
        Err(format!("no direct path: {}", closed.join(", ")))
    }
}

#[test]
fn a_direction_without_a_direct_path_is_refused_by_name() {
    assert_eq!(admit(&[0, 1, 2, 3], |_, _| Ok(true)), Ok(()));
    let one_way = |to, from| Ok((to, from) != (2, 1));
    let why = admit(&[0, 1, 2, 3], one_way).unwrap_err();
    assert_eq!(why, "no direct path: card 2 cannot read card 1");
    assert_eq!(admit(&[3, 1], one_way), Ok(()));
    assert!(admit(&[0, 1], |_, _| Err("no driver".to_owned())).is_err());
    for wrong in [&[0][..], &[0, 1, 2], &[0, 0], &[]] {
        assert!(admit(wrong, |_, _| Ok(true)).is_err(), "{wrong:?}");
    }
}

/// Every row has one owner, who gets each quarter that it lacks once, and no quarter goes to the card that made it.
#[test]
fn every_owner_gets_each_quarter_it_lacks_once() {
    for cards in [2, 4] {
        for tokens in TOKENS {
            let all = edges(tokens, cards);
            let mut got = vec![[0; QUARTERS]; tokens];
            for edge in &all {
                assert_ne!(edge.from, edge.to);
                for row in edge.rows.clone() {
                    assert!(owned(tokens, cards)[edge.to].contains(&row));
                    edge.quarters
                        .clone()
                        .for_each(|quarter| got[row][quarter] += 1);
                }
            }
            for (to, rows) in owned(tokens, cards).into_iter().enumerate() {
                for row in rows {
                    let want: [_; QUARTERS] = std::array::from_fn(|quarter| {
                        usize::from(quarter * cards / QUARTERS != to)
                    });
                    assert_eq!(got[row], want);
                }
            }
            let bytes: usize = all.iter().map(Edge::bytes).sum();
            assert_eq!(bytes, tokens * (QUARTERS - QUARTERS / cards) * LINE);
        }
        assert_eq!(edges(2048, cards).len(), cards * (cards - 1));
    }
    let most = |tokens, cards| edges(tokens, cards).iter().map(Edge::bytes).max();
    assert_eq!(most(2048, 2), Some(25_165_824));
    assert_eq!(most(2048, 4), Some(6_291_456));
    assert_eq!(most(2049, 2), Some(25_190_400));
    assert_eq!(most(2049, 4), Some(6_303_744));
}

/// A card of a group with its programs and the stream of its products and sums.
struct Rank {
    bench: Bench,
    group: Group,
    work: Stream,
}

/// Open some cards that read each other's memory.
fn opened(ordinals: &[u32]) -> Said<Vec<Rank>> {
    let driver = Driver::load().map_err(say)?;
    let count = driver.device_count().map_err(say)?;
    if let Some(none) = ordinals.iter().find(|&&ordinal| ordinal >= count) {
        return Err(format!("card {none} of {count}"));
    }
    admit(ordinals, |to, from| {
        driver.can_access_peer(to, from).map_err(say)
    })?;
    let mut ranks = Vec::new();
    for &ordinal in ordinals {
        println!(
            "card {ordinal}: {}",
            driver.pci_address(ordinal).map_err(say)?
        );
        let bench = Bench::on(ordinal);
        let work = bench.card.create_stream(StreamKind::blocking());
        ranks.push(Rank {
            group: Group::new(&bench),
            work: work.map_err(say)?,
            bench,
        });
    }
    for to in &ranks {
        for from in ranks
            .iter()
            .filter(|from| !Arc::ptr_eq(&from.bench.card, &to.bench.card))
        {
            to.bench
                .card
                .enable_peer_access(&from.bench.card)
                .map_err(say)?;
        }
    }
    Ok(ranks)
}

/// The room of an edge at the owner, and the stream and the events of its copies.
struct Lane {
    edge: Edge,
    room: DeviceBuffer,
    words: DeviceBuffer,
    stream: Stream,
    begun: Event,
    ended: Event,
}

impl Lane {
    fn new(edge: Edge, owner: &Rank) -> Said<Self> {
        let card = &owner.bench.card;
        Ok(Self {
            room: card.alloc(edge.place(edge.quarters.len())).map_err(say)?,
            words: card.alloc(4 * edge.rows.len() + 2 * GUARD).map_err(say)?,
            stream: card.create_stream(StreamKind::blocking()).map_err(say)?,
            begun: card.create_event().map_err(say)?,
            ended: card.create_event().map_err(say)?,
            edge,
        })
    }

    fn fill(&self, byte: u8) -> Said<()> {
        self.room.fill(byte).map_err(say)?;
        self.words.fill(byte).map_err(say)
    }

    /// What came: the quarters and the words. A byte beside them that is not `fill` is an error.
    fn came(&self, fill: u8) -> Said<(Vec<Vec<f32>>, Vec<u32>)> {
        let (rows, count) = (self.edge.rows.len(), self.edge.quarters.len());
        let places: Vec<_> = (0..count)
            .map(|index| self.edge.place(index)..self.edge.place(index) + rows * LINE)
            .collect();
        let found =
            within(&self.room, &places, fill).map_err(|why| format!("{:?}: {why}", self.edge))?;
        let words_at = GUARD..GUARD + 4 * rows;
        let given = within(&self.words, std::slice::from_ref(&words_at), fill)
            .map_err(|why| format!("words of {:?}: {why}", self.edge))?;
        Ok((
            found.iter().map(|own| floats(own)).collect(),
            words(&given[0]),
        ))
    }
}

/// The bytes at some places of a buffer. All others have to be `fill`.
fn within(buffer: &DeviceBuffer, places: &[Range<usize>], fill: u8) -> Said<Vec<Vec<u8>>> {
    let mut raw = vec![0; buffer.len()];
    buffer.read(&mut raw).map_err(say)?;
    let mut behind = 0;
    for place in places
        .iter()
        .cloned()
        .chain(std::iter::once(raw.len()..raw.len()))
    {
        if let Some(at) = raw[behind..place.start]
            .iter()
            .position(|&byte| byte != fill)
        {
            return Err(format!(
                "a byte was written at {}, beside its place",
                behind + at
            ));
        }
        behind = place.end;
    }
    Ok(places
        .iter()
        .map(|place| raw[place.clone()].to_vec())
        .collect())
}

/// The divided operands on a card and the launches of its quarters.
struct Operands {
    bank: DeviceBuffer,
    rows: DeviceBuffer,
    launches: Vec<QuarterLaunch>,
}

impl Operands {
    /// Strides and bad values beside the columns as in [`Group::quarters`].
    fn new(
        rank: &Rank,
        [position, cards]: [usize; 2],
        [weights, input]: [&[u16]; 2],
        columns: usize,
    ) -> Said<Self> {
        let (held, width) = (columns / cards, columns / QUARTERS);
        let own = position * held..(position + 1) * held;
        let strides = [held.next_multiple_of(256), held + 128];
        let [bank, rows] = [(weights, 0), (input, 1)].map(|(values, which)| {
            let some = placed(
                values,
                columns,
                own.clone(),
                strides[which],
                position + which,
            );
            rank.bench.given(&halves(&some))
        });
        let lines = strides.map(|stride| Lines {
            at: 2 * BEFORE,
            stride,
        });
        let tokens = input.len() / columns;
        let launches = own.step_by(width).map(|from| {
            let quarter = Quarter {
                whole: matrix([OUTPUTS as u32, columns as u32]),
                cards: cards as u32,
                from: from as u32,
            };
            let launch = quarter.launch(tokens, lines, [bank.len(), rows.len(), tokens * LINE]);
            launch.ok_or_else(|| format!("{quarter:?} is refused"))
        });
        let launches = launches.collect::<Said<Vec<_>>>()?;
        Ok(Self {
            launches,
            bank,
            rows,
        })
    }
}

/// A pass over some cards in the order of their quarters.
struct Exchange<'a> {
    ranks: Vec<&'a Rank>,
    owned: Vec<Range<usize>>,
    tokens: usize,
    /// The four quarters of all rows, each on the card that makes it, and the words of every card.
    made: Vec<DeviceBuffer>,
    words: Vec<DeviceBuffer>,
    lanes: Vec<Lane>,
    sums: Vec<DeviceBuffer>,
    /// On the stream of each card: before its products, behind them, when all came that it waits for, and behind its sums.
    marks: Vec<[Event; 4]>,
}

const STARTED: usize = 0;
const DONE: usize = 1;
const READY: usize = 2;
const SUMMED: usize = 3;

impl<'a> Exchange<'a> {
    fn new(ranks: Vec<&'a Rank>, tokens: usize) -> Said<Self> {
        let (cards, owned) = (ranks.len(), owned(tokens, ranks.len()));
        let alloc = |rank: &Rank, bytes| rank.bench.card.alloc(bytes).map_err(say);
        let made = (0..QUARTERS)
            .map(|quarter| alloc(ranks[quarter * cards / QUARTERS], tokens * LINE + 2 * GUARD));
        let words = ranks.iter().map(|rank| alloc(rank, 4 * tokens + 2 * GUARD));
        let sums = ranks
            .iter()
            .zip(&owned)
            .map(|(rank, rows)| alloc(rank, rows.len() * LINE + 2 * GUARD));
        let lanes = edges(tokens, cards).into_iter();
        let marks = ranks.iter().map(|rank| {
            let one = || rank.bench.card.create_event().map_err(say);
            Ok([one()?, one()?, one()?, one()?])
        });
        Ok(Self {
            made: made.collect::<Said<_>>()?,
            words: words.collect::<Said<_>>()?,
            sums: sums.collect::<Said<_>>()?,
            lanes: lanes
                .map(|edge| Lane::new(edge.clone(), ranks[edge.to]))
                .collect::<Said<_>>()?,
            marks: marks.collect::<Said<_>>()?,
            ranks,
            owned,
            tokens,
        })
    }

    /// Nothing of an earlier pass stays anywhere.
    fn fill(&self, byte: u8) -> Said<()> {
        for buffer in self.made.iter().chain(&self.words).chain(&self.sums) {
            buffer.fill(byte).map_err(say)?;
        }
        self.lanes.iter().try_for_each(|lane| lane.fill(byte))?;
        self.settle()
    }

    fn settle(&self) -> Said<()> {
        self.ranks
            .iter()
            .try_for_each(|rank| rank.bench.card.synchronize().map_err(say))
    }

    /// Words that name their card and row.
    fn name_words(&self) -> Said<Vec<Vec<u32>>> {
        let all: Vec<Vec<u32>> = (0..self.ranks.len())
            .map(|card| {
                (0..self.tokens)
                    .map(|row| ((card + 1) << 16 | row) as u32)
                    .collect()
            })
            .collect();
        self.give_words(&all)?;
        Ok(all)
    }

    fn give_words(&self, all: &[Vec<u32>]) -> Said<()> {
        for (buffer, own) in self.words.iter().zip(all) {
            let bytes: Vec<u8> = own.iter().flat_map(|word| word.to_le_bytes()).collect();
            let place = buffer.view(GUARD, bytes.len()).map_err(say)?;
            place.write(&bytes).map_err(say)?;
        }
        Ok(())
    }

    /// Put four quarters where the products would leave them.
    fn give(&self, quarters: &[Vec<f32>]) -> Said<()> {
        for (buffer, own) in self.made.iter().zip(quarters) {
            let bytes = bytes_of(own);
            let place = buffer.view(GUARD, bytes.len()).map_err(say)?;
            place.write(&bytes).map_err(say)?;
        }
        Ok(())
    }

    fn mark(&self, card: usize, which: usize) -> Said<()> {
        let stream = Some(&self.ranks[card].work);
        self.marks[card][which].record(stream).map_err(say)
    }

    /// Queue the products of a card, or nothing where its quarters are there, and the mark that others wait for.
    fn make(&self, card: usize, operands: Option<&Operands>) -> Said<()> {
        self.mark(card, STARTED)?;
        if let Some(operands) = operands {
            let first = card * QUARTERS / self.ranks.len();
            for (launch, out) in operands.launches.iter().zip(&self.made[first..]) {
                let [bank, rows] = launch.views;
                let bank = operands.bank.view(bank[0], bank[1]).map_err(say)?;
                let rows = operands.rows.view(rows[0], rows[1]).map_err(say)?;
                let out = out.view(GUARD, self.tokens * LINE).map_err(say)?;
                let args: Vec<Arg<'_>> = [Arg::View(&bank), Arg::View(&rows), Arg::View(&out)]
                    .into_iter()
                    .chain(launch.words.map(Arg::U32))
                    .collect();
                let rank = self.ranks[card];
                rank.group
                    .quarter
                    .launch(&launch.grid, &args, Some(&rank.work))
                    .map_err(say)?;
            }
        }
        self.mark(card, DONE)
    }

    /// Queue the copies of an edge, `more` rows longer than it says. They wait for the products of the other card unless a test leaves it out.
    fn hand(&self, lane: &Lane, waits: bool, more: usize) -> Said<()> {
        let Lane { edge, stream, .. } = lane;
        if waits {
            stream
                .wait_peer_event(&self.marks[edge.from][DONE])
                .map_err(say)?;
        }
        lane.begun.record(Some(stream)).map_err(say)?;
        let bytes = (edge.rows.len() + more) * LINE;
        for (index, quarter) in edge.quarters.clone().enumerate() {
            let from = self.made[quarter].alias(GUARD + edge.rows.start * LINE, bytes);
            let to = lane.room.alias(edge.place(index), bytes).map_err(say)?;
            to.copy_from_async(&from.map_err(say)?, bytes, stream)
                .map_err(say)?;
        }
        let bytes = 4 * edge.rows.len();
        let from = self.words[edge.from].alias(GUARD + 4 * edge.rows.start, bytes);
        let to = lane.words.alias(GUARD, bytes).map_err(say)?;
        to.copy_from_async(&from.map_err(say)?, bytes, stream)
            .map_err(say)?;
        lane.ended.record(Some(stream)).map_err(say)
    }

    /// Queue the sums of an owner with the quarters in an order. They wait for everything that it gets unless a test leaves it out.
    fn add(&self, card: usize, waits: bool, order: [usize; QUARTERS]) -> Said<()> {
        let rank = self.ranks[card];
        let lanes = self.lanes.iter();
        for lane in lanes.filter(|lane| waits && lane.edge.to == card) {
            rank.work.wait_event(&lane.ended).map_err(say)?;
        }
        self.mark(card, READY)?;
        let rows = &self.owned[card];
        if !rows.is_empty() {
            let bytes = rows.len() * LINE;
            let places = order.map(|quarter| {
                let lane = self
                    .lanes
                    .iter()
                    .find(|lane| lane.edge.to == card && lane.edge.quarters.contains(&quarter));
                match lane {
                    Some(lane) => {
                        let index = quarter - lane.edge.quarters.start;
                        (&lane.room, lane.edge.place(index))
                    }
                    None => (&self.made[quarter], GUARD + rows.start * LINE),
                }
            });
            let held = places.map(|(buffer, at)| [at, buffer.len()]);
            let count = rows.len() * OUTPUTS;
            let grid = nano_bf16_quarters_grid(count, held, bytes).ok_or("sums are refused")?;
            let mut views = Vec::new();
            for (buffer, at) in places {
                views.push(buffer.view(at, bytes).map_err(say)?);
            }
            views.push(self.sums[card].view(GUARD, bytes).map_err(say)?);
            let args: Vec<Arg<'_>> = views
                .iter()
                .map(Arg::View)
                .chain([Arg::U32(count as u32)])
                .collect();
            rank.group
                .sum
                .launch(&grid, &args, Some(&rank.work))
                .map_err(say)?;
        }
        self.mark(card, SUMMED)
    }

    /// Queue the copies of all edges. In turns, a card hands to one card and gets from one at a time: a copy waits for the one before it from
    /// the same card and for the one before it into the same card. Any number of cards has such turns.
    fn cross(&self, turns: bool) -> Said<()> {
        let cards = self.ranks.len();
        let turn = |edge: &Edge| (edge.to + cards - edge.from) % cards;
        for now in 1..cards {
            for lane in self.lanes.iter().filter(|lane| turn(&lane.edge) == now) {
                let Edge { from, to, .. } = lane.edge;
                for before in self.lanes.iter().filter(|_| turns) {
                    let edge = &before.edge;
                    if turn(edge) + 1 == now && (edge.from == from || edge.to == to) {
                        lane.stream.wait_peer_event(&before.ended).map_err(say)?;
                    }
                }
                self.hand(lane, true, 0)?;
            }
        }
        Ok(())
    }

    /// Queue a whole pass and wait for it.
    fn pass(&self, operands: Option<&[Operands]>, turns: bool) -> Said<()> {
        for card in 0..self.ranks.len() {
            self.make(card, operands.map(|all| &all[card]))?;
        }
        self.cross(turns)?;
        for card in 0..self.ranks.len() {
            self.add(card, true, [0, 1, 2, 3])?;
        }
        self.rest()
    }

    fn rest(&self) -> Said<()> {
        let sums = self.marks.iter().map(|marks| &marks[SUMMED]);
        for event in self.lanes.iter().map(|lane| &lane.ended).chain(sums) {
            if !event.wait_within(LIMIT).map_err(say)? {
                return Err(format!("no end within {LIMIT:?}"));
            }
        }
        Ok(())
    }

    fn sums_of(&self, card: usize, fill: u8) -> Said<Vec<f32>> {
        let place = GUARD..GUARD + self.owned[card].len() * LINE;
        let found = within(&self.sums[card], std::slice::from_ref(&place), fill)?;
        Ok(floats(&found[0]))
    }

    /// Everything that differs from the four quarters of all rows and from their sum, and every byte beside its place.
    fn faults(&self, quarters: &[Vec<f32>], words: &[Vec<u32>]) -> Said<Vec<String>> {
        let mut all = Vec::new();
        let some = |values: &[f32], rows: &Range<usize>| {
            values[rows.start * OUTPUTS..rows.end * OUTPUTS].to_vec()
        };
        for lane in &self.lanes {
            let edge = &lane.edge;
            match lane.came(FILL) {
                Err(why) => all.push(why),
                Ok((found, given)) => {
                    for (quarter, found) in edge.quarters.clone().zip(&found) {
                        if !same(found, &some(&quarters[quarter], &edge.rows)) {
                            all.push(format!("{edge:?}: quarter {quarter}"));
                        }
                    }
                    if given != words[edge.from][edge.rows.clone()] {
                        all.push(format!("{edge:?}: words"));
                    }
                }
            }
        }
        for (quarter, made) in self.made.iter().enumerate() {
            let place = GUARD..GUARD + self.tokens * LINE;
            match within(made, std::slice::from_ref(&place), FILL) {
                Err(why) => all.push(why),
                Ok(found) => {
                    if !same(
                        &floats(&found[0]),
                        &some(&quarters[quarter], &(0..self.tokens)),
                    ) {
                        all.push(format!("quarter {quarter} on its own card"));
                    }
                }
            }
        }
        for (card, rows) in self.owned.iter().enumerate() {
            let own: Vec<_> = quarters.iter().map(|values| some(values, rows)).collect();
            match self.sums_of(card, FILL) {
                Err(why) => all.push(why),
                Ok(found) if same(&found, &unscaled(&in_order(&own))) => {}
                Ok(_) => all.push(format!("sums of card {card}")),
            }
        }
        Ok(all)
    }
}

/// Real products of the three divided matrices over two and four cards. Every quarter that crossed has the bits of one card, and the
/// owner's sums are those of the decision. So two cards and four agree. Each card has every place in the group, and each pair both orders.
/// The copies go all at once, and in turns.
///
/// **Mutations caught:** see the three tests below, which make each fault on purpose.
#[test]
#[ignore = "opens cards 0 to 3"]
fn quarters_cross_between_cards_with_their_bits() {
    let ranks = opened(&[0, 1, 2, 3]).unwrap();
    let turns: Vec<Vec<usize>> = (0..4)
        .map(|first| (0..4).map(|i| (first + i) % 4).collect())
        .collect();
    let pairs = (0..4).flat_map(|a| (0..4).filter(move |&b| b != a).map(move |b| vec![a, b]));
    let orders: Vec<Vec<usize>> = turns.into_iter().chain(pairs).collect();
    let mut passes = 0;
    for shape in DIVIDED {
        let columns = shape[1] as usize;
        let most = TOKENS[TOKENS.len() - 1];
        let [weights, input] = made([OUTPUTS, columns], most);
        let want = Lifted::of(&weights, &input, columns).quarters(&ranks[0].bench);
        for order in &orders {
            let all = [[0, 1, 2, 3].as_slice(), &[0, 1]].contains(&order.as_slice());
            for tokens in TOKENS.into_iter().filter(|&n| all || n == 129) {
                let own: Vec<&Rank> = order.iter().map(|&card| &ranks[card]).collect();
                let operands: Vec<_> = own
                    .iter()
                    .enumerate()
                    .map(|(position, rank)| {
                        let values = [&weights[..], &input[..tokens * columns]];
                        Operands::new(rank, [position, own.len()], values, columns).unwrap()
                    })
                    .collect();
                let pass = Exchange::new(own, tokens).unwrap();
                for turns in [false, true] {
                    pass.fill(FILL).unwrap();
                    let words = pass.name_words().unwrap();
                    pass.pass(Some(&operands), turns).unwrap();
                    let faults = pass.faults(&want, &words).unwrap();
                    assert!(
                        faults.is_empty(),
                        "{shape:?} {order:?} {tokens} {turns}: {faults:?}"
                    );
                    passes += 1;
                }
            }
        }
        println!("{shape:?}: {passes} passes so far");
    }
}

/// Every byte that an owner gets, found by two passes over rooms with different bytes: a byte that nothing wrote keeps both. They are
/// as many as the edge says, at its places, and their values name the card, the quarter and the row that they came from.
#[test]
#[ignore = "opens cards 0 to 3"]
fn every_edge_carries_its_own_bytes_one_way() {
    let ranks = opened(&[0, 1, 2, 3]).unwrap();
    for order in [vec![0, 1, 2, 3], vec![0, 1], vec![2, 3]] {
        for tokens in [3, 2048, 2049] {
            let pass =
                Exchange::new(order.iter().map(|&card| &ranks[card]).collect(), tokens).unwrap();
            let named = |quarter: usize| {
                let bits = (0..tokens * OUTPUTS).map(|at| ((quarter + 1) << 28 | at) as u32);
                bits.map(f32::from_bits).collect()
            };
            let quarters: Vec<Vec<f32>> = (0..QUARTERS).map(named).collect();
            let fills = [0x5a, 0xa5];
            let rooms = fills.map(|fill| {
                pass.fill(fill).unwrap();
                pass.give(&quarters).unwrap();
                pass.name_words().unwrap();
                pass.pass(None, false).unwrap();
                let rooms = pass.lanes.iter().map(|lane| {
                    [&lane.room, &lane.words].map(|buffer| {
                        let mut raw = vec![0; buffer.len()];
                        buffer.read(&mut raw).unwrap();
                        raw
                    })
                });
                rooms.collect::<Vec<_>>()
            });
            let mut all = 0;
            for (index, lane) in pass.lanes.iter().enumerate() {
                let edge = &lane.edge;
                let written = |which: usize| {
                    let [a, b] = [&rooms[0][index][which], &rooms[1][index][which]];
                    (0..a.len())
                        .filter(|&i| (a[i], b[i]) != (fills[0], fills[1]))
                        .collect::<Vec<_>>()
                };
                let places = (0..edge.quarters.len())
                    .flat_map(|i| edge.place(i)..edge.place(i) + edge.rows.len() * LINE);
                assert_eq!(written(0), places.collect::<Vec<_>>(), "{edge:?}");
                assert_eq!(written(0).len(), edge.bytes());
                assert_eq!(
                    written(1),
                    (GUARD..GUARD + 4 * edge.rows.len()).collect::<Vec<_>>()
                );
                for (i, quarter) in edge.quarters.clone().enumerate() {
                    let own = &rooms[0][index][0][edge.place(i)..][..edge.rows.len() * LINE];
                    let first = (((quarter + 1) << 28) | (edge.rows.start * OUTPUTS)) as u32;
                    assert!(
                        words(own).into_iter().eq((first..).take(own.len() / 4)),
                        "{edge:?}"
                    );
                }
                let [to, from] = [edge.to, edge.from].map(|card| order[card]);
                if tokens > 3 {
                    println!(
                        "{} cards, {tokens} rows: card {from} to card {to}, {} bytes",
                        order.len(),
                        edge.bytes()
                    );
                }
                all += edge.bytes();
            }
            assert_eq!(all, tokens * (QUARTERS - QUARTERS / order.len()) * LINE);
        }
    }
}

/// Quarters in units of the lift whose sum depends on the order: `u = 2^-24`.
fn told_apart() -> [[f32; QUARTERS]; 3] {
    let u = 2f32.powi(-24);
    [
        [1., u, u, u],
        [0., 1., u, 2. * u],
        [1. + 2. * u, -1., u, 0.],
    ]
}

fn orders_of_four() -> Vec<[usize; QUARTERS]> {
    (0..QUARTERS.pow(4))
        .map(|n| [n / 64, n / 16 % 4, n / 4 % 4, n % 4])
        .filter(|order| order.iter().collect::<BTreeSet<_>>().len() == QUARTERS)
        .collect()
}

/// Fixed values whose sum names its order. The owners add real copies of them. Of the 24 orders only the change of the first two quarters
/// leaves every sum as it is, since that addition has no order, and there the quarters themselves differ. The tree of the decode rows and
/// a BF16 wire give other sums.
#[test]
#[ignore = "opens cards 0 to 3"]
fn another_order_of_the_quarters_is_told_apart() {
    let ranks = opened(&[0, 1, 2, 3]).unwrap();
    let (u, up) = (2f32.powi(-24), 2f32.powi(31));
    let right = [1., 1. + 2. * u, 3. * u];
    let example = |at: usize| told_apart()[at % 3];
    let tokens = 129;
    let count = tokens * OUTPUTS;
    let quarters: Vec<Vec<f32>> = (0..QUARTERS)
        .map(|quarter| (0..count).map(|at| example(at)[quarter] * up).collect())
        .collect();
    let want: Vec<f32> = (0..count).map(|at| right[at % 3]).collect();
    assert!(same(&unscaled(&in_order(&quarters)), &want));
    let tree: Vec<Vec<f32>> = [0, 2].map(|at| in_order(&quarters[at..at + 2])).into();
    assert!(!same(&unscaled(&in_order(&tree)), &want));
    let wire = |values: &Vec<f32>| values.iter().map(|&v| value(f32_to_bf16_bits(v))).collect();
    let narrow: Vec<Vec<f32>> = quarters.iter().map(wire).collect();
    assert!(!same(&unscaled(&in_order(&narrow)), &want));
    for cards in [2, 4] {
        let pass = Exchange::new(ranks[..cards].iter().collect(), tokens).unwrap();
        pass.fill(FILL).unwrap();
        pass.give(&quarters).unwrap();
        let words = pass.name_words().unwrap();
        pass.pass(None, false).unwrap();
        assert_eq!(
            pass.faults(&quarters, &words).unwrap(),
            Vec::<String>::new()
        );
        for order in orders_of_four() {
            for (card, rows) in pass.owned.iter().enumerate() {
                pass.add(card, true, order).unwrap();
                pass.rest().unwrap();
                let found = pass.sums_of(card, FILL).unwrap();
                let want = &want[rows.start * OUTPUTS..rows.end * OUTPUTS];
                let unseen = [[0, 1, 2, 3], [1, 0, 2, 3]].contains(&order);
                assert_eq!(same(&found, want), unseen, "{cards} {card} {order:?}");
            }
        }
        // two quarters in each other's place: no sum sees the first two, so the quarters are compared themselves
        let mut changed = quarters.clone();
        changed.swap(0, 1);
        pass.fill(FILL).unwrap();
        pass.give(&changed).unwrap();
        pass.name_words().unwrap();
        pass.pass(None, false).unwrap();
        let faults = pass.faults(&quarters, &words).unwrap();
        assert!(
            faults.iter().any(|why| why.contains("quarter 0")),
            "{faults:?}"
        );
        assert!(faults.iter().all(|why| !why.contains("sums")), "{faults:?}");
    }
}

/// A copy that is a row too long writes behind its place. The room has a row there, so nothing else is hit, and the check names it. A range
/// past a buffer is refused before anything is queued.
#[test]
#[ignore = "opens cards 0 to 3"]
fn a_copy_past_its_place_is_seen() {
    let ranks = opened(&[0, 1, 2, 3]).unwrap();
    for cards in [2, 4] {
        let pass = Exchange::new(ranks[..cards].iter().collect(), 129).unwrap();
        let quarters: Vec<Vec<f32>> = (0..QUARTERS)
            .map(|quarter| vec![1.5 + quarter as f32; 129 * OUTPUTS])
            .collect();
        for wrong in 0..pass.lanes.len() {
            pass.fill(FILL).unwrap();
            pass.give(&quarters).unwrap();
            let words = pass.name_words().unwrap();
            pass.pass(None, false).unwrap();
            assert_eq!(
                pass.faults(&quarters, &words).unwrap(),
                Vec::<String>::new()
            );
            // the last owner's row behind its own is the guard of the quarter: fill it, so that the byte differs
            for made in &pass.made {
                let behind = made.view(GUARD + 129 * LINE, GUARD).unwrap();
                behind.fill(0x11).unwrap();
            }
            let lane = &pass.lanes[wrong];
            pass.hand(lane, true, 1).unwrap();
            pass.rest().unwrap();
            let why = lane.came(FILL).unwrap_err();
            assert!(why.contains("beside its place"), "{why}");
            let others = pass.lanes.iter().enumerate().filter(|(i, _)| *i != wrong);
            others.for_each(|(_, lane)| drop(lane.came(FILL).unwrap()));
            assert!(
                pass.hand(lane, true, 129).is_err(),
                "a range past its buffer"
            );
            pass.rest().unwrap();
        }
    }
}

/// A word of the host that a stream waits for. It is written when this is opened or dropped, so also behind a failure, and by a thread of its
/// own after `limit`, should the host hang in a call.
///
/// **The word stays until the stream is known to be behind its wait**, for the driver reads it until then. Only an event that was recorded there
/// says so. Where the first mark failed another one is tried, and where no mark tells it in time the process ends.
pub(super) struct Gate<'a> {
    stream: &'a Stream,
    word: Arc<Mutex<PinnedBuffer>>,
    pub(super) passed: Event,
    /// Whether `passed` was recorded behind the wait. An event that never was answers at once that it is done.
    marked: bool,
    watch: Option<(mpsc::Sender<()>, JoinHandle<bool>)>,
}

impl<'a> Gate<'a> {
    pub(super) fn close(card: &Arc<Card>, stream: &'a Stream, limit: Duration) -> Said<Self> {
        Self::close_by(card, stream, limit, |passed| {
            passed.record(Some(stream)).map_err(say)
        })
    }

    /// [`Self::close`] with the mark behind the wait, which a test lets fail.
    fn close_by(
        card: &Arc<Card>,
        stream: &'a Stream,
        limit: Duration,
        mark: impl FnOnce(&Event) -> Said<()>,
    ) -> Said<Self> {
        card.stream_wait_gate()?;
        let (word, at) = card.alloc_pinned_mapped(4).map_err(say)?;
        let passed = card.create_event().map_err(say)?;
        let word = Arc::new(Mutex::new(word));
        let (opened, asked) = mpsc::channel();
        let held = Arc::clone(&word);
        let watch = std::thread::spawn(move || {
            let late = asked.recv_timeout(limit) == Err(mpsc::RecvTimeoutError::Timeout);
            if late {
                Self::write(&held);
            }
            late
        });
        let mut gate = Self {
            stream,
            word,
            passed,
            marked: false,
            watch: Some((opened, watch)),
        };
        // from here on the drop opens it
        stream.wait_word_at_least(at, 1).map_err(say)?;
        mark(&gate.passed)?;
        gate.marked = true;
        Ok(gate)
    }

    fn write(word: &Mutex<PinnedBuffer>) {
        let mut word = word
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = word.store_word_release(0, 1);
    }

    /// Let the stream go. Whether the watch had done it before.
    pub(super) fn open(&mut self) -> bool {
        Self::write(&self.word);
        self.watch.take().is_some_and(|(opened, watch)| {
            let _ = opened.send(());
            watch.join().unwrap_or(true)
        })
    }

    /// Whether the stream is known to be behind the wait within a time. `again` marks it where the first mark is missing.
    fn is_behind(&self, limit: Duration, again: impl FnOnce(&Event) -> Said<()>) -> bool {
        (self.marked || again(&self.passed).is_ok())
            && self.passed.wait_within(limit).unwrap_or(false)
    }
}

impl Drop for Gate<'_> {
    fn drop(&mut self) {
        self.open();
        let again = |passed: &Event| passed.record(Some(self.stream)).map_err(say);
        if !self.is_behind(LIMIT, again) {
            eprintln!(
                "nothing says that a stream is behind a word that was written: the process ends"
            );
            std::process::abort();
        }
    }
}

/// A stream that is held back goes on behind a panic, and after the limit where nobody lets it go. The panic is the one meant here: a
/// failure before it has another message.
#[test]
#[ignore = "opens card 0"]
fn a_held_stream_goes_on_behind_a_failure() {
    const FAILURE: &str = "a failure while the stream is held";
    let bench = Bench::new();
    let stream = bench.card.create_stream(StreamKind::blocking()).unwrap();
    let ended = bench.card.create_event().unwrap();
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _gate = Gate::close(&bench.card, &stream, LIMIT).unwrap();
        ended.record(Some(&stream)).unwrap();
        assert!(!ended.wait_within(Duration::from_millis(50)).unwrap());
        std::panic::panic_any(FAILURE);
    }));
    let why = failed.unwrap_err();
    assert_eq!(why.downcast_ref::<&str>(), Some(&FAILURE));
    assert!(ended.wait_within(LIMIT).unwrap());
    let mut gate = Gate::close(&bench.card, &stream, Duration::from_millis(200)).unwrap();
    ended.record(Some(&stream)).unwrap();
    assert!(!ended.wait_within(Duration::from_millis(50)).unwrap());
    assert!(ended.wait_within(LIMIT).unwrap(), "the watch lets it go");
    assert!(gate.open(), "and says so");
}

/// The mark behind a queued wait fails, while another gate holds the same stream in front of it. The event without a record answers at once
/// that it is done. The word is given back behind the wait nevertheless, and where no mark can be made nothing claims that the stream is there.
#[test]
#[ignore = "opens card 0"]
fn a_gate_without_its_mark_waits_for_the_stream() {
    let bench = Bench::new();
    let stream = bench.card.create_stream(StreamKind::blocking()).unwrap();
    let failure = || Err("no mark".to_owned());
    let mut first = Gate::close(&bench.card, &stream, Duration::from_millis(300)).unwrap();
    let mut seen = None;
    let second = Gate::close_by(&bench.card, &stream, LIMIT, |event| {
        let done = [event, &first.passed].map(|event| event.wait_within(Duration::ZERO));
        seen = Some(done.map(Result::unwrap));
        failure()
    });
    assert_eq!(second.err(), failure().err());
    assert_eq!(seen, Some([true, false]), "the stream was held");
    // the drop came back behind both waits, and the first one's watch had to let the stream go
    assert!(first.passed.wait_within(Duration::ZERO).unwrap());
    assert!(first.open());

    let mut gate = Gate::close(&bench.card, &stream, LIMIT).unwrap();
    gate.marked = false;
    let again = |event: &Event| event.record(Some(&stream)).map_err(say);
    assert!(!gate.is_behind(LIMIT, |_| failure()), "no mark at all");
    assert!(!gate.is_behind(Duration::from_millis(50), again), "held");
    assert!(!gate.open());
    assert!(gate.is_behind(LIMIT, again));
}

/// The products of one card are held back. A copy that does not wait ends at once and brings what lay there before, the same each time, and
/// the check sees it. One that waits has not begun, and brings the right bits once the products are made. So with the owner's sums: those
/// that do not wait for the copies are wrong, and those that do are right.
#[test]
#[ignore = "opens cards 0 to 3"]
fn a_copy_that_does_not_wait_is_seen() {
    let ranks = opened(&[0, 1, 2, 3]).unwrap();
    let (columns, tokens) = (1536, 129);
    let [weights, input] = made([OUTPUTS, columns], tokens);
    let want = Lifted::of(&weights, &input, columns).quarters(&ranks[0].bench);
    for from in 0..4 {
        for to in (0..4).filter(|&to| to != from) {
            let own = vec![&ranks[from], &ranks[to]];
            let operands: Vec<_> = (0..2)
                .map(|at| Operands::new(own[at], [at, 2], [&weights, &input], columns).unwrap())
                .collect();
            let pass = Exchange::new(own, tokens).unwrap();
            // once without a gate: a first launch may wait for the whole card
            pass.fill(FILL).unwrap();
            let words = pass.name_words().unwrap();
            pass.pass(Some(&operands), false).unwrap();
            assert_eq!(pass.faults(&want, &words).unwrap(), Vec::<String>::new());

            let lane = pass.lanes.iter().find(|lane| lane.edge.to == 1).unwrap();
            let early = Lane::new(lane.edge.clone(), pass.ranks[1]).unwrap();
            pass.fill(FILL).unwrap();
            pass.name_words().unwrap();
            early.fill(0xa5).unwrap();
            pass.settle().unwrap();
            // the last value made, so the first one dropped
            let mut gate =
                Gate::close(&pass.ranks[0].bench.card, &pass.ranks[0].work, LIMIT).unwrap();
            pass.make(0, Some(&operands[0])).unwrap();
            pass.hand(&early, false, 0).unwrap();
            assert!(
                early.ended.wait_within(LIMIT / 4).unwrap(),
                "it waits for nobody"
            );
            pass.hand(lane, true, 0).unwrap();
            pass.make(1, Some(&operands[1])).unwrap();
            pass.add(1, false, [0, 1, 2, 3]).unwrap();
            let summed = &pass.marks[1][SUMMED];
            assert!(summed.wait_within(LIMIT / 4).unwrap(), "nor do the sums");
            assert!(!lane.ended.wait_within(Duration::from_millis(50)).unwrap());
            assert!(!gate.passed.wait_within(Duration::ZERO).unwrap());
            assert!(!gate.open(), "the watch had to let it go");
            assert!(lane.ended.wait_within(LIMIT).unwrap());
            // they ended before the gate opened. A look at them before would wait for the card's other streams
            let hasty = pass.sums_of(1, FILL).unwrap();
            pass.add(1, true, [0, 1, 2, 3]).unwrap();
            assert!(summed.wait_within(LIMIT).unwrap());
            let owned = pass.owned[1].start * OUTPUTS..pass.owned[1].end * OUTPUTS;
            let right = &unscaled(&in_order(&want))[owned];
            assert!(!same(&hasty, right), "{from} {to}: unseen sums");
            assert!(same(&pass.sums_of(1, FILL).unwrap(), right), "{from} {to}");

            let (stale, _) = early.came(0xa5).unwrap();
            let old = f32::from_bits(u32::from_le_bytes([FILL; 4]));
            let (found, _) = lane.came(FILL).unwrap();
            for (index, quarter) in lane.edge.quarters.clone().enumerate() {
                let rows = lane.edge.rows.start * OUTPUTS..lane.edge.rows.end * OUTPUTS;
                let right = &want[quarter][rows];
                assert!(stale[index].iter().all(|v| v.to_bits() == old.to_bits()));
                assert!(!same(&stale[index], right), "{from} {to}: unseen");
                assert!(same(&found[index], right), "{from} {to}");
            }
        }
    }
}

/// Every card rounds its own columns. A value outside the domain on one of them raises the word of its row at the row's owner, whichever card
/// that is, and no other row's. The rows beside it keep the bits of their sums.
#[test]
#[ignore = "opens cards 0 to 3"]
fn a_bad_value_on_one_card_reaches_the_owner_of_its_row() {
    let ranks = opened(&[0, 1, 2, 3]).unwrap();
    for shape in DIVIDED {
        let (columns, tokens) = (shape[1] as usize, 41);
        let [weights, _] = made([OUTPUTS, columns], 1);
        let mut seed = shape[1];
        let good: Vec<f32> = (0..tokens)
            .flat_map(|token| row_of(token, columns, &mut seed))
            .collect();
        // every second row has one, in each quarter in turn
        let quarter_of = |token: usize| token / 2 % QUARTERS;
        let mut given = good.clone();
        for token in (1..tokens).step_by(2) {
            given[token * columns + quarter_of(token) * columns / QUARTERS] = f32::NAN;
        }
        let none = vec![0; tokens];
        let clean = ranks[0].bench.rounded(&good, columns, &none).0;
        let want = Lifted::of(&weights, &clean, columns).quarters(&ranks[0].bench);
        let want = unscaled(&in_order(&want));
        for cards in [2, 4] {
            let (held, own) = (columns / cards, ranks[..cards].iter().collect::<Vec<_>>());
            let mut joined = vec![0_u16; tokens * columns];
            let mut raised = Vec::new();
            for (card, rank) in own.iter().enumerate() {
                let some = taken(&given, columns, card * held..(card + 1) * held);
                let (rounded, word) = rank.bench.rounded(&some, held, &none);
                for token in 0..tokens {
                    joined[token * columns + card * held..][..held]
                        .copy_from_slice(&rounded[token * held..][..held]);
                }
                raised.push(word);
            }
            let operands: Vec<_> = own
                .iter()
                .enumerate()
                .map(|(at, rank)| {
                    Operands::new(rank, [at, cards], [&weights, &joined], columns).unwrap()
                })
                .collect();
            let pass = Exchange::new(own, tokens).unwrap();
            pass.fill(FILL).unwrap();
            pass.give_words(&raised).unwrap();
            pass.pass(Some(&operands), false).unwrap();
            for (card, rows) in pass.owned.iter().enumerate() {
                let mut words = raised[card][rows.clone()].to_vec();
                for lane in pass.lanes.iter().filter(|lane| lane.edge.to == card) {
                    let (_, given) = lane.came(FILL).unwrap();
                    words
                        .iter_mut()
                        .zip(given)
                        .for_each(|(word, other)| *word |= other);
                }
                let sums = pass.sums_of(card, FILL).unwrap();
                for (at, token) in rows.clone().enumerate() {
                    assert_eq!(words[at], (token % 2) as u32, "{shape:?} {cards} {token}");
                    if token % 2 == 0 {
                        let [found, want] = [&sums[at * OUTPUTS..], &want[token * OUTPUTS..]];
                        assert!(
                            same(&found[..OUTPUTS], &want[..OUTPUTS]),
                            "{shape:?} {cards} {token}"
                        );
                    }
                }
            }
        }
    }
}

/// What a pass took on its slowest card, in milliseconds by the clock of that card.
#[derive(Clone, Copy)]
struct Took {
    products: f64,
    /// From the card's own products to the last of the copies it gets: its stream has nothing else to do.
    waits: f64,
    /// From the first of these copies to the last.
    copies: f64,
    sums: f64,
    all: f64,
}

impl Exchange<'_> {
    fn took(&self) -> Said<Took> {
        let most = |of: &dyn Fn(usize) -> Said<f64>| {
            let all = (0..self.ranks.len()).map(of).collect::<Said<Vec<_>>>()?;
            Ok::<_, String>(all.into_iter().fold(0., f64::max))
        };
        let between = |from: usize, to: usize| {
            most(&|card| {
                let time = self.marks[card][to].elapsed_ms_since(&self.marks[card][from]);
                time.map(f64::from).map_err(say)
            })
        };
        Ok(Took {
            products: between(STARTED, DONE)?,
            waits: between(DONE, READY)?,
            copies: most(&|card| self.copies(card))?,
            sums: between(READY, SUMMED)?,
            all: between(STARTED, SUMMED)?,
        })
    }

    /// From the first copy that a card gets to the last one.
    fn copies(&self, card: usize) -> Said<f64> {
        let own: Vec<_> = self
            .lanes
            .iter()
            .filter(|lane| lane.edge.to == card)
            .collect();
        let mut most = 0f64;
        for (begun, ended) in own.iter().flat_map(|a| own.iter().map(move |b| (a, b))) {
            let time = ended.ended.elapsed_ms_since(&begun.begun).map_err(say)?;
            most = most.max(f64::from(time));
        }
        Ok(most)
    }
}

/// The middle of some times, the least and the most.
fn middle(values: &[f64]) -> String {
    let least = values.iter().copied().fold(f64::INFINITY, f64::min);
    let most = values.iter().copied().fold(0., f64::max);
    let middle = super::super::times::median(values.to_vec());
    format!("{middle:.3} ({least:.3} to {most:.3})")
}

/// **Diagnostic**: the copies of one edge alone, those of all edges, and a whole pass: products, copies, sums.
/// All edges go at once and in turns, and the two change their order from round to round. The cards change
/// their places from round to round. Limits and clocks stay. Nothing runs beside a pass here as it would in a prompt.
#[test]
#[ignore = "measures cards 0 to 3"]
fn the_time_of_an_exchange() {
    const ROUNDS: usize = 12;
    let ranks = opened(&[0, 1, 2, 3]).unwrap();
    let groups: [[&[usize]; 4]; 2] = [
        [&[0, 1], &[2, 3], &[1, 2], &[3, 0]],
        [&[0, 1, 2, 3], &[1, 2, 3, 0], &[2, 3, 0, 1], &[3, 0, 1, 2]],
    ];
    for shape in DIVIDED {
        let columns = shape[1] as usize;
        let [weights, input] = made([OUTPUTS, columns], 2048);
        for tokens in [512, 2048] {
            for orders in groups {
                let cards = orders[0].len();
                let passes = orders.map(|order| {
                    let own: Vec<&Rank> = order.iter().map(|&card| &ranks[card]).collect();
                    let operands: Vec<_> = own
                        .iter()
                        .enumerate()
                        .map(|(at, rank)| {
                            let values = [&weights[..], &input[..tokens * columns]];
                            Operands::new(rank, [at, cards], values, columns).unwrap()
                        })
                        .collect();
                    let pass = Exchange::new(own, tokens).unwrap();
                    pass.fill(FILL).unwrap();
                    pass.name_words().unwrap();
                    (pass, operands)
                });
                let mut one = Vec::new();
                // the copies at once, and in turns
                let mut every = [Vec::new(), Vec::new()];
                let mut whole = [Vec::new(), Vec::new()];
                // two rounds to warm up
                for round in 0..ROUNDS + 2 {
                    for turn in 0..orders.len() {
                        let (pass, operands) = &passes[(round + turn) % orders.len()];
                        let lane = &pass.lanes[round % pass.lanes.len()];
                        pass.hand(lane, true, 0).unwrap();
                        assert!(lane.ended.wait_within(LIMIT).unwrap());
                        if round >= 2 {
                            let time = lane.ended.elapsed_ms_since(&lane.begun).unwrap();
                            one.push(f64::from(time));
                        }
                        for form in [round % 2, 1 - round % 2] {
                            pass.cross(form == 1).unwrap();
                            pass.rest().unwrap();
                            let all = (0..cards).map(|card| pass.copies(card).unwrap());
                            let all = all.fold(0., f64::max);
                            pass.pass(Some(operands), form == 1).unwrap();
                            if round >= 2 {
                                every[form].push(all);
                                whole[form].push(pass.took().unwrap());
                            }
                        }
                    }
                }
                let edge = passes[0].0.lanes[0].edge.bytes() as f64;
                let into = edge * (cards - 1) as f64;
                let rate = |bytes: f64, times: &[f64]| {
                    bytes / 1e6 / super::super::times::median(times.to_vec())
                };
                println!(
                    "{columns} columns, {tokens} rows, {cards} cards, {} passes, {:.1} MB an edge, {:.1} MB into a card",
                    one.len(),
                    edge / 1e6,
                    into / 1e6
                );
                println!(
                    "  one edge alone {} ms, {:.1} GB/s",
                    middle(&one),
                    rate(edge, &one)
                );
                // two cards have one turn, so their two forms are one
                for (form, name) in ["at once", "in turns"].into_iter().enumerate() {
                    println!(
                        "  {name}, all edges {} ms, {:.1} GB/s into a card",
                        middle(&every[form]),
                        rate(into, &every[form])
                    );
                    let part = |of: fn(&Took) -> f64| {
                        middle(&whole[form].iter().map(of).collect::<Vec<_>>())
                    };
                    println!("  {name}, pass: products {} ms", part(|took| took.products));
                    println!("  {name}, pass: waits {} ms", part(|took| took.waits));
                    println!("  {name}, pass: copies {} ms", part(|took| took.copies));
                    println!("  {name}, pass: sums {} ms", part(|took| took.sums));
                    println!("  {name}, pass: all {} ms", part(|took| took.all));
                }
            }
        }
    }
}
