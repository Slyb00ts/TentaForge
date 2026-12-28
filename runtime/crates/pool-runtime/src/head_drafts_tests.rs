// =============================================================================
// File: head_drafts_tests.rs
// Description: Drafting with a prediction head over a scripted one: what the head has read of each seat is its own rows, in order
//              and once, whatever was kept, refused, cut or drafted beside others.
// Example: cargo test -p tenta-pool-runtime --lib head_drafts
// =============================================================================

use super::*;

/// The scripted target's token at a position of a seat, and its readout there: the position itself.
fn told(seat: usize, position: usize) -> u32 {
    ((seat * 7 + position * 13) % 97) as u32
}

/// Seats over a scripted head, and what the head holds of each: a row's token and the position its readout is of.
struct Script {
    seats: Vec<HeadSeat<usize>>,
    held: Vec<usize>,
    ring: Vec<Vec<HeadRow<usize>>>,
    passes: usize,
    /// Whether a pass answers a whole draft.
    whole: bool,
    /// The positions whose token the head is unsure of: every so many, none where it does not say.
    unsure: Option<usize>,
}

const DEPTH: usize = 3;
const PASS_ROWS: usize = 32;

impl Script {
    fn new(seats: usize) -> Self {
        Self {
            seats: (0..seats).map(|_| HeadSeat::default()).collect(),
            held: vec![0; seats],
            ring: vec![Vec::new(); seats],
            passes: 0,
            whole: false,
            unsure: None,
        }
    }

    /// A pass of the target over `rows` rows of `seat`'s own.
    fn step(&mut self, seat: usize, rows: usize) {
        for _ in 0..rows {
            let at = self.held[seat];
            self.seats[seat].saw(at, told(seat, at), at, Some(told(seat, at + 1)));
            self.held[seat] += 1;
        }
    }

    /// For every part that wants tokens the first of them, or all in a script whose pass answers a whole draft, and the position
    /// of the last one's readout.
    fn pass(&mut self, parts: &[HeadPart<usize>]) -> Vec<(Vec<u32>, usize)> {
        self.passes += 1;
        assert!(parts.iter().map(|own| own.rows.len()).sum::<usize>() <= PASS_ROWS);
        let mut answers = Vec::new();
        for part in parts {
            let ring = &mut self.ring[part.seat];
            ring.truncate(self.seats[part.seat].written());
            assert_eq!(
                ring.len(),
                self.seats[part.seat].written(),
                "no row is skipped"
            );
            ring.extend(part.rows.iter().cloned());
            // right behind the seat's own rows, and wrong at every fifth position
            let last = part
                .rows
                .last()
                .and_then(|own| own.before)
                .map_or(0, |at| at + 1);
            let next = |at: usize| told(part.seat, at + 1) + u32::from((at + 1).is_multiple_of(5));
            let count = if self.whole {
                part.wants
            } else {
                part.wants.min(1)
            };
            let tokens = (last..last + count).map(next).collect::<Vec<_>>();
            for (at, &token) in tokens.iter().enumerate().skip(1) {
                ring.push(HeadRow {
                    position: last + at,
                    token: tokens[at - 1],
                    before: Some(last + at - 1),
                });
                assert!(token < 98);
            }
            if count > 0 {
                answers.push((tokens, last));
            }
        }
        answers
    }

    /// How sure the script is of the token behind a part's last row.
    fn share(&self, part: &HeadPart<usize>) -> Option<f32> {
        let every = self.unsure?;
        let before = part.rows.last().and_then(|own| own.before);
        let at = before.map_or(0, |at| at + 1);
        Some(if (at + 1).is_multiple_of(every) {
            0.2
        } else {
            0.999
        })
    }

    /// The seats that a draft of seat 0 is made beside, with the token that each goes on from.
    fn beside(&mut self) -> Vec<(usize, u32)> {
        let held = self.held.iter().copied().map(Some).collect::<Vec<_>>();
        let asks = drafted_beside(&mut self.seats, 0, &held, PASS_ROWS);
        asks.iter().map(|ask| (ask.seat, ask.token)).collect()
    }

    fn draft(&mut self, seat: usize, depth: usize) -> Vec<u32> {
        let position = self.held[seat];
        let token = told(seat, position);
        assert!(self.seats[seat].can_draft(position));
        if let Some(kept) = self.seats[seat].asks(position, token, depth) {
            return kept;
        }
        while let Some(rows) = self.seats[seat].owes(DEPTH, PASS_ROWS) {
            let count = rows.len();
            self.pass(&[HeadPart {
                seat,
                rows,
                wants: 0,
            }]);
            self.seats[seat].has_read(count);
        }
        let held = self.held.iter().copied().map(Some).collect::<Vec<_>>();
        let mut asks = vec![HeadAsk {
            seat,
            position,
            token,
            depth,
        }];
        asks.extend(drafted_beside(&mut self.seats, seat, &held, PASS_ROWS));
        let (mut draft, parts) = HeadDraft::begin(&mut self.seats, asks).unwrap();
        let mut parts = draft.answered_behind(&mut self.seats, parts);
        while !parts.is_empty() {
            let answers = self.pass(&parts).into_iter();
            if self.whole {
                let answers = answers.zip(&parts);
                let answers =
                    answers.map(|(own, part)| HeadTokens::to_the_length(own.0, part.wants));
                draft.told(&mut self.seats, answers.collect());
                break;
            }
            let shares = parts
                .iter()
                .map(|part| self.share(part))
                .collect::<Vec<_>>();
            let answers = answers.zip(shares).map(|((tokens, last), share)| {
                Some(HeadToken {
                    token: tokens[0],
                    readout: last,
                    share,
                })
            });
            let answers = answers.collect();
            parts = draft.next(&mut self.seats, answers);
        }
        draft.end(&mut self.seats)
    }

    /// A verify of the seat's next token and `drafts`, of which the target keeps those that are its own.
    fn verify(&mut self, seat: usize, drafts: &[u32]) -> usize {
        let first = self.held[seat];
        let rows = std::iter::once(told(seat, first)).chain(drafts.iter().copied());
        for (row, token) in rows.enumerate() {
            let at = first + row;
            self.seats[seat].verified(token, at, Some(told(seat, at + 1)));
        }
        let own = |own: &(usize, &u32)| *own.1 == told(seat, first + 1 + own.0);
        let kept = 1 + drafts.iter().enumerate().take_while(own).count();
        self.seats[seat].commit(first, kept);
        self.held[seat] += kept;
        kept
    }

    /// A check of every seat's next token and drafts, behind which the device makes the next drafts. Of seat `stops` the host
    /// keeps one row alone, as behind a stop token the device knows nothing of. Answers how many drafts rode.
    fn check(&mut self, drafts: &[Vec<u32>], stops: Option<usize>) -> usize {
        let runs = drafts.iter().enumerate().map(|(seat, drafts)| {
            let own = std::iter::once(told(seat, self.held[seat]));
            own.chain(drafts.iter().copied()).collect::<Vec<_>>()
        });
        let runs = runs.collect::<Vec<_>>();
        let named = runs.iter().enumerate();
        let named = named.map(|(seat, run)| (seat, self.held[seat], &run[..]));
        let named = named.collect::<Vec<_>>();
        let rides = rides_behind(&mut self.seats, &named, PASS_ROWS, DEPTH);
        let mut drafted = Vec::new();
        for ride in &rides {
            let (seat, first) = (ride.seat, self.held[ride.seat]);
            let own = |own: &(usize, &u32)| *own.1 == told(seat, first + 1 + own.0);
            let kept = 1 + runs[seat][1..].iter().enumerate().take_while(own).count();
            let row = |at: usize| HeadRow {
                position: at,
                token: told(seat, at),
                before: Some(at - 1),
            };
            let ring = &mut self.ring[seat];
            // the run's first row was the last draft's first one, and is the seat's now
            assert!(ring.len() >= ride.taken, "no row is skipped");
            ring.truncate(ride.taken);
            assert_eq!(ring.last(), Some(&row(first)));
            ring.extend((first + 1..=first + kept).map(row));
            let next = |at: usize| told(seat, at + 1) + u32::from((at + 1).is_multiple_of(5));
            let last = first + kept;
            let tokens = (last..last + ride.wants).map(next).collect::<Vec<_>>();
            let rows = (first + 1..=last).map(|at| told(seat, at)).collect();
            drafted.push(DraftedBehind {
                taken: ride.taken,
                rows,
                wants: ride.wants,
                tokens: HeadTokens::to_the_length(tokens, ride.wants),
            });
        }
        for (seat, drafts) in drafts.iter().enumerate() {
            let cut = if stops == Some(seat) { &[][..] } else { drafts };
            self.verify(seat, cut);
        }
        for (ride, own) in rides.iter().zip(drafted) {
            self.seats[ride.seat].drafted_behind(own);
        }
        rides.len()
    }

    /// What the head has read of `seat` for good, against the seat's own rows from `first` on.
    fn is_read(&self, seat: usize, first: usize) {
        let own = &self.seats[seat];
        for (at, row) in self.ring[seat][..own.read].iter().enumerate() {
            let position = first + at;
            let before = position.checked_sub(1);
            let token = told(seat, position);
            assert_eq!(
                row,
                &HeadRow {
                    position,
                    token,
                    before
                },
                "seat {seat} row {position}"
            );
        }
        assert_eq!(
            first + own.read + own.owed.len(),
            self.held[seat],
            "none is lost"
        );
    }
}

/// The head reads every row of a seat once and in order, whatever the target keeps of its drafts.
#[test]
fn the_head_reads_a_seats_own_rows_once_and_in_order() {
    let mut own = Script::new(1);
    own.step(0, 40);
    let mut kept = 0;
    for round in 0..200 {
        if round % 7 == 3 {
            own.step(0, 1 + round % 3);
        }
        let drafts = own.draft(0, 1 + round % DEPTH);
        assert_eq!(drafts.len(), 1 + round % DEPTH);
        kept += own.verify(0, &drafts);
        own.is_read(0, 0);
    }
    assert!(kept > 300, "drafts were kept: {kept}");
}

/// **A draft behind a verify that has not run goes on where one asked for behind its commit does**, however many rows are kept;
/// behind a row the head has not read there is none, nor for a seat nobody asks for drafts.
///
/// **Mutation:** count the verify's first row out: the draft is written over it.
#[test]
fn a_draft_goes_on_behind_a_verify_before_its_commit() {
    for kept in 1..=DEPTH + 1 {
        let mut seat = HeadSeat::<usize>::default();
        for at in 0..5 {
            seat.saw(at, told(0, at), at, Some(told(0, at + 1)));
        }
        let ask = |position: usize| HeadAsk {
            seat: 0,
            position,
            token: told(0, position),
            depth: DEPTH,
        };
        assert_eq!(seat.goes_on_behind(5, told(0, 5)), None, "nobody asked");
        assert_eq!(seat.asks(5, told(0, 5), DEPTH), None);
        assert_eq!(seat.goes_on_behind(5, told(0, 5)), None, "rows are owed");
        let mut seats = [seat];
        let (mut draft, _) = HeadDraft::begin(&mut seats, vec![ask(5)]).expect("a draft");
        let tokens = (6..9).map(|at| told(0, at)).collect();
        draft.told(&mut seats, vec![HeadTokens::to_the_length(tokens, DEPTH)]);
        draft.end(&mut seats);
        let (taken, wants) = seats[0].goes_on_behind(5, told(0, 5)).expect("it goes on");
        assert_eq!(wants, DEPTH);
        assert_eq!(seats[0].goes_on_behind(5, told(0, 5) + 1), None);
        for at in 5..=5 + DEPTH {
            seats[0].verified(told(0, at), at, Some(told(0, at + 1)));
        }
        seats[0].commit(5, kept);
        let (_, parts) = HeadDraft::begin(&mut seats, vec![ask(5 + kept)]).expect("a draft");
        assert_eq!(seats[0].written(), taken, "{kept} rows kept");
        let rows = parts[0].rows.iter().map(|row| row.token);
        assert!(rows.eq((6..=5 + kept).map(|at| told(0, at))));
        seats[0].let_go();
        assert_eq!(seats[0].goes_on_behind(5, told(0, 5)), None, "let go");
    }
}

/// **A seat drafted for beside others is answered what it asks for itself**: a draft kept for it is never longer, and seats of
/// uneven depths in the same passes answer what each answers alone.
#[test]
fn a_kept_draft_is_never_longer_than_its_seat_asks_for() {
    let mut own = Script::new(8);
    let mut alone = (0..8).map(|_| Script::new(8)).collect::<Vec<_>>();
    for (seat, alone) in alone.iter_mut().enumerate() {
        own.step(seat, 3 + seat);
        alone.step(seat, 3 + seat);
    }
    for round in 0..60 {
        for (seat, alone) in alone.iter_mut().enumerate() {
            let depth = 1 + (round + seat) % DEPTH;
            let drafts = own.draft(seat, depth);
            assert!(
                drafts.len() <= depth,
                "round {round} seat {seat}: {drafts:?}"
            );
            let same = alone.draft(seat, depth);
            assert_eq!(drafts, same[..drafts.len()], "round {round} seat {seat}");
            assert_eq!(own.verify(seat, &drafts), alone.verify(seat, &drafts));
        }
        (0..8).for_each(|seat| own.is_read(seat, 0));
    }
    let most = alone.iter().map(|own| own.passes).sum::<usize>();
    assert!(
        own.passes * 3 < most,
        "{} passes against {most}",
        own.passes
    );
}

/// **A draft ends in front of a token the head is unsure of**, alone and beside others, and the head still reads a seat's own rows
/// once and in order. The script is unsure exactly where it is wrong, so every token it proposes holds. An empty draft is an
/// answer: the seat it was kept for does not make the head run again.
///
/// **Mutation:** take an empty kept draft for none: the seats behind the first each run passes of their own.
#[test]
fn a_draft_ends_where_the_head_is_unsure() {
    const SEATS: usize = 6;
    let mut own = Script::new(SEATS);
    own.unsure = Some(5);
    let mut alone = (0..SEATS).map(|_| Script::new(SEATS)).collect::<Vec<_>>();
    for (seat, alone) in alone.iter_mut().enumerate() {
        alone.unsure = Some(5);
        own.step(seat, 3 + seat);
        alone.step(seat, 3 + seat);
    }
    let (mut empty, mut passes) = (0, 0);
    for round in 0..60 {
        let before = own.passes;
        for (seat, alone) in alone.iter_mut().enumerate() {
            let position = own.held[seat];
            let drafts = own.draft(seat, DEPTH);
            assert_eq!(
                drafts,
                alone.draft(seat, DEPTH),
                "round {round} seat {seat}"
            );
            // the tokens in front of the next position that is a multiple of five
            let sure = (position + 1).next_multiple_of(5) - (position + 1);
            assert_eq!(drafts.len(), sure.min(DEPTH), "round {round} seat {seat}");
            empty += usize::from(drafts.is_empty());
            assert_eq!(own.verify(seat, &drafts), 1 + drafts.len());
            alone.verify(seat, &drafts);
        }
        if round > 0 {
            passes = passes.max(own.passes - before);
        }
        (0..SEATS).for_each(|seat| own.is_read(seat, 0));
    }
    assert!(empty > 40, "{empty} drafts were empty");
    assert!(passes <= DEPTH, "{passes} passes in a round");
}

/// **A head that answers a whole draft in one call** proposes what one that answers a token a pass does, and reads the same rows.
#[test]
fn a_whole_draft_is_the_draft_of_its_passes() {
    let mut whole = Script::new(3);
    whole.whole = true;
    let mut each = Script::new(3);
    for own in [&mut whole, &mut each] {
        (0..3).for_each(|seat| own.step(seat, 4 + 9 * seat));
    }
    for round in 0..60 {
        for seat in 0..3 {
            let depth = 1 + (round + seat) % DEPTH;
            let drafts = whole.draft(seat, depth);
            assert_eq!(drafts, each.draft(seat, depth), "round {round} seat {seat}");
            assert_eq!(whole.verify(seat, &drafts), each.verify(seat, &drafts));
        }
        (0..3).for_each(|seat| whole.is_read(seat, 0));
    }
    assert!(whole.passes * 2 < each.passes);
    // a row with no number: the drafts before it stand, and the head begins the seat again
    let ask = HeadAsk {
        seat: 0,
        position: whole.held[0],
        token: told(0, whole.held[0]),
        depth: 3,
    };
    let (mut draft, _) = HeadDraft::begin(&mut whole.seats, vec![ask]).unwrap();
    draft.told(
        &mut whole.seats,
        vec![HeadTokens::to_the_length(vec![7], 3)],
    );
    assert_eq!(draft.end(&mut whole.seats), [7]);
    assert_eq!(whole.seats[0].written(), 0);
    // a head that was unsure behind its first token: the draft is as short, and the seat keeps its head
    let ask = HeadAsk {
        seat: 1,
        position: whole.held[1],
        token: told(1, whole.held[1]),
        depth: 3,
    };
    let (mut draft, _) = HeadDraft::begin(&mut whole.seats, vec![ask]).unwrap();
    let unsure = HeadTokens {
        tokens: vec![7],
        no_number: false,
    };
    draft.told(&mut whole.seats, vec![unsure]);
    assert_eq!(draft.end(&mut whole.seats), [7]);
    assert!(whole.seats[1].written() > 0);
}

/// **Seats that all ask share one draft from their second round on**, however many they are: a seat already answered where it
/// stands is not drafted for again beside the next one that asks, and does not count as one that left its draft.
///
/// **Mutation:** leave `answered` out: past four seats each comes to run a draft of its own.
#[test]
fn many_seats_share_a_draft_every_round() {
    let mut own = Script::new(12);
    own.whole = true;
    for seat in 0..12 {
        own.step(seat, 3);
    }
    for round in 0..8 {
        let before = own.passes;
        for seat in 0..12 {
            let drafts = own.draft(seat, DEPTH);
            assert_eq!(drafts.len(), DEPTH);
        }
        if round > 0 {
            assert_eq!(own.passes - before, 1, "round {round}");
        }
        for seat in 0..12 {
            own.step(seat, 1);
        }
    }
}

/// **A draft made behind its check is the draft its seat would have asked for**, beside any number of others, whatever the target
/// keeps, and where the host keeps less than the device (a stop) it is dropped and the seat's next draft is made as ever.
///
/// **Mutation:** answer without comparing the rows: the seat that stopped is told the drafts behind the text it does not have.
#[test]
fn a_draft_behind_a_check_is_the_one_that_is_asked_for() {
    for seats in [1, 8, 32] {
        let (mut rides, mut waits) = (Script::new(seats), Script::new(seats));
        for own in [&mut rides, &mut waits] {
            own.whole = true;
            (0..seats).for_each(|seat| own.step(seat, 3 + seat % 5));
        }
        let mut rode = 0;
        let (rounds, stopped) = (24, 11);
        for round in 0..rounds {
            let asks = |own: &mut Script| {
                let drafts = (0..seats).map(|seat| own.draft(seat, DEPTH));
                drafts.collect::<Vec<_>>()
            };
            let before = rides.passes;
            let drafts = asks(&mut rides);
            assert_eq!(drafts, asks(&mut waits), "round {round} of {seats} seats");
            // one seat alone, or as many as a pass holds the rows of: behind the first round nobody waits for the head
            if seats <= PASS_ROWS / (DEPTH + 1) && round > 0 && round != stopped + 1 {
                assert_eq!(rides.passes, before, "round {round} of {seats} seats");
            }
            let stops = (round == stopped).then_some(0);
            rode += rides.check(&drafts, stops);
            for (seat, drafts) in drafts.iter().enumerate() {
                let cut = if stops == Some(seat) { &[][..] } else { drafts };
                waits.verify(seat, cut);
            }
            for seat in 0..seats {
                rides.is_read(seat, 0);
            }
        }
        assert!(
            rode >= (rounds - 2) * seats.min(PASS_ROWS / (DEPTH + 1)),
            "{rode} rode"
        );
        assert!(rides.passes < waits.passes);
        // the next turn of a chat goes on where its last answer ended, and a request that begins the seat anew finds nothing
        for own in [&mut rides, &mut waits] {
            own.step(0, 6);
        }
        assert_eq!(rides.draft(0, DEPTH), waits.draft(0, DEPTH));
        rides.seats[0].begin();
        assert!(rides.seats[0].behind.is_none());
    }
}

/// A seat nobody asks any more has no draft made behind its checks after a few, a run too long for the ring has none, and so has a
/// seat that wants more than the pass makes.
#[test]
fn a_seat_that_stops_asking_rides_no_more() {
    let mut own = Script::new(1);
    own.whole = true;
    own.step(0, 4);
    let drafts = own.draft(0, DEPTH);
    let first = own.held[0];
    let run = [told(0, first); AHEAD_ROWS + 1];
    let ride = |own: &mut Script, rows: usize, most: usize| {
        rides_behind(&mut own.seats, &[(0, first, &run[..rows])], PASS_ROWS, most).len()
    };
    assert_eq!(ride(&mut own, AHEAD_ROWS + 1, DEPTH), 0);
    // a pass that makes fewer tokens than the seat asks for makes none, and that is no draft left unused
    for _ in 0..=QUIET_DRAFTS {
        assert_eq!(ride(&mut own, drafts.len() + 1, DEPTH - 1), 0);
    }
    for _ in 0..QUIET_DRAFTS {
        assert_eq!(ride(&mut own, drafts.len() + 1, DEPTH), 1);
    }
    assert_eq!(ride(&mut own, drafts.len() + 1, DEPTH), 0);
}

/// A seat that no longer asks is drafted for no more, and one the gate let go leaves no readouts until its next request.
#[test]
fn a_seat_that_stops_asking_is_left_out() {
    let mut own = Script::new(2);
    own.step(0, 5);
    own.step(1, 5);
    own.draft(1, 2);
    own.step(1, 1);
    for _ in 0..=QUIET_DRAFTS {
        let drafts = own.draft(0, 2);
        own.verify(0, &drafts);
        own.step(1, 1);
    }
    let held = [Some(own.held[0]), Some(own.held[1])];
    assert!(drafted_beside(&mut own.seats, 0, &held, PASS_ROWS).is_empty());
    own.seats[1].let_go();
    assert_eq!(own.seats[1].reads(false, &(9..10), 32), 0);
    assert!(!own.seats[1].can_draft(own.held[1]));
    own.seats[1].begin();
    assert_eq!(own.seats[1].reads(false, &(0..4), 32), 4);
}

/// A prompt leaves the readouts of its last rows alone, whatever chunks it comes in.
#[test]
fn a_prompt_leaves_its_last_rows() {
    let mut own = HeadSeat::<usize>::default();
    own.note_prompt_end(Some(5_000));
    assert_eq!(own.reads(true, &(0..2_048), 2_048), 0);
    assert_eq!(
        own.reads(true, &(2_048..4_096), 2_048),
        4_096 - (5_000 - READ_ROWS)
    );
    assert_eq!(own.reads(true, &(4_800..5_000), 2_048), 200);
    assert_eq!(own.reads(true, &(4_800..5_000), 64), 64);
}

/// Behind a row whose readout is not known the head reads on from the next, and an image's rows are not the head's.
#[test]
fn a_gap_and_an_image_are_not_read() {
    let mut own = HeadSeat::<usize>::default();
    own.saw(10, 1, 10, None);
    assert!(own.owed.is_empty() && own.can_draft(11));
    own.saw(11, 2, 11, None);
    own.saw_image(12, 12);
    own.saw_image(13, 13);
    own.saw(14, 5, 14, None);
    let owed = own.owes(0, 8).unwrap();
    let row = |token, before| HeadRow {
        position: before + 1,
        token,
        before: Some(before),
    };
    assert_eq!(owed, [row(2, 10), row(5, 13)]);
}

/// A draft whose pass failed leaves nothing of any of its seats, those that had their draft already among them.
#[test]
fn a_failed_draft_leaves_nothing_read() {
    let mut own = Script::new(2);
    own.step(0, 5);
    own.step(1, 5);
    let ask = |seat, depth| HeadAsk {
        seat,
        position: 5,
        token: told(seat, 5),
        depth,
    };
    let asks = vec![ask(0, 3), ask(1, 1)];
    let (mut draft, parts) = HeadDraft::begin(&mut own.seats, asks).unwrap();
    let answers = own.pass(&parts).into_iter();
    let answers = answers.map(|(tokens, last)| {
        Some(HeadToken {
            token: tokens[0],
            readout: last,
            share: None,
        })
    });
    let parts = draft.next(&mut own.seats, answers.collect());
    assert_eq!(parts.iter().map(|own| own.seat).collect::<Vec<_>>(), [0]);
    draft.failed(&mut own.seats);
    for seat in &own.seats {
        assert_eq!((seat.written(), seat.can_draft(5)), (0, false));
    }
}

/// A sampled seat goes on from the token drawn, which is not always the target's best: behind a step, behind the row that a
/// verify kept last, and never from a row that had no number.
#[test]
fn a_draft_beside_goes_on_from_the_token_that_was_drawn() {
    let mut script = Script::new(2);
    script.step(0, 4);
    script.step(1, 4);
    script.draft(1, DEPTH);
    script.step(1, 1);
    script.seats[1].drew(0, Some(96));
    assert_eq!(script.beside(), [(1, 96)]);

    script.draft(1, DEPTH);
    for row in 0..3 {
        script.seats[1].verified(told(1, 5 + row), 5 + row, Some(told(1, 6 + row)));
    }
    script.seats[1].drew(0, Some(90));
    script.seats[1].drew(1, Some(91));
    script.seats[1].drew(2, None);
    script.seats[1].commit(5, 2);
    script.held[1] = 7;
    assert_eq!(script.beside(), [(1, 91)]);

    script.step(1, 1);
    script.seats[1].drew(0, None);
    assert_eq!(script.beside(), []);
}

/// **A crowd larger than the rings**: the seat past them steps on without drafts, takes the ring that comes back first and
/// drafts from its own rows alone. A ring goes back once, and a request that was let go takes none.
///
/// **Mutation caught:** a ring handed to two seats, one that keeps what the head has read of its last holder, or one taken for a
/// request that was let go.
#[test]
fn a_seat_past_the_rings_drafts_once_one_comes_back() {
    let mut rings = HeadRings::new(32);
    let mut seats = (0..33)
        .map(|_| HeadSeat::<usize>::default())
        .collect::<Vec<_>>();
    let step = |rings: &mut HeadRings, seats: &mut [HeadSeat<usize>], seat: usize, at: usize| {
        let own = &mut seats[seat];
        let joins = rings.joins(seat, own);
        if joins {
            own.saw(at, told(seat, at), at, Some(told(seat, at + 1)));
        }
        joins
    };
    for seat in 0..33 {
        assert_eq!(
            step(&mut rings, &mut seats, seat, 0),
            seat < 32,
            "seat {seat}"
        );
    }
    let mut held = (0..32)
        .map(|seat| rings.of(seat).unwrap())
        .collect::<Vec<_>>();
    held.sort_unstable();
    assert_eq!(held, (0..32).collect::<Vec<_>>());
    assert!(!seats[32].can_draft(1) && !step(&mut rings, &mut seats, 32, 1));

    // Seat 5 was read by the head, and its request ends.
    seats[5].has_read(1);
    let ring = rings.of(5);
    seats[5].begin();
    rings.give(5);
    rings.give(5);
    assert!(step(&mut rings, &mut seats, 32, 2));
    assert_eq!((rings.of(32), seats[32].written()), (ring, 0));
    // The rows before the ring are not known, so the head begins with the next one.
    assert!(seats[32].owed.is_empty() && seats[32].can_draft(3));
    assert!(step(&mut rings, &mut seats, 32, 3));
    let owed = seats[32].owed.iter().map(|row| (row.token, row.before));
    assert_eq!(owed.collect::<Vec<_>>(), [(told(32, 3), Some(2))]);
    assert!(
        !step(&mut rings, &mut seats, 5, 0),
        "every ring is taken again"
    );

    seats[7].let_go();
    rings.give(7);
    assert!(!step(&mut rings, &mut seats, 7, 1));
    assert!(step(&mut rings, &mut seats, 5, 0));
}

/// **A round reads one ring's worth of new prompts, whoever asks**: three seats whose prompts are new to the head are read in the
/// order they ask, a round at a time, no row of one is lost where the round ends inside it, and a prompt that fills the ring has a
/// round of its own.
#[test]
fn new_prompts_are_read_one_rings_worth_a_round() {
    const PASS: usize = 256;
    let prompts = [READ_ROWS, READ_ROWS / 2 + PASS, READ_ROWS];
    let mut script = Script::new(prompts.len());
    for (seat, rows) in prompts.into_iter().enumerate() {
        script.step(seat, rows);
    }
    let mut read = vec![Vec::new(); prompts.len()];
    let mut ready = Vec::new();
    for _ in 0..3 {
        let mut round = CatchingUp::default();
        let mut rows = 0;
        for (seat, read) in read.iter_mut().enumerate() {
            while round.takes(PASS)
                && let Some(own) = script.seats[seat].owes(DEPTH, PASS)
            {
                round.took(own.len());
                rows += own.len();
                read.extend(own.iter().map(|row| row.token));
            }
        }
        assert!(rows <= READ_ROWS);
        let behind = |seat: &usize| !script.seats[*seat].is_behind(DEPTH);
        ready.push((0..prompts.len()).filter(behind).count());
    }
    assert_eq!(ready, [1, 2, 3]);
    for (seat, rows) in prompts.into_iter().enumerate() {
        let own: Vec<u32> = (0..rows).map(|at| told(seat, at)).collect();
        assert_eq!(read[seat], own, "seat {seat}");
    }
}

/// A ring over 1,400 rounds that go past its end: every round reads the rows that stay and then a draft, whose rows are refused
/// from anywhere on. No row that a place says it sees was written over by a guess or by a later row.
#[test]
fn a_row_sees_no_refused_guess() {
    let mut ring = vec![None; READ_ROWS];
    let mut taken = 0;
    for round in 0..1400 {
        let (stay, guessed) = (1 + round * 5 % 7, round * 3 % (AHEAD_ROWS + 1));
        let sees = |ring: &[Option<(usize, bool)>], own: usize, committed: usize| {
            for place in first_seen(own)..=own {
                let held = ring[place % READ_ROWS];
                assert_eq!(held, Some((place, place >= committed)), "round {round}");
            }
        };
        for _ in 0..stay {
            ring[taken % READ_ROWS] = Some((taken, false));
            taken += 1;
        }
        sees(&ring, taken - 1, taken);
        for ahead in 0..guessed {
            ring[(taken + ahead) % READ_ROWS] = Some((taken + ahead, true));
            sees(&ring, taken + ahead, taken);
        }
    }
    assert!(taken > 2 * READ_ROWS);
    assert_eq!(first_seen(READ_ROWS - AHEAD_ROWS - 1), 0);
    assert_eq!(first_seen(READ_ROWS), 1 + AHEAD_ROWS);
}

/// Where a row finds no place, a seat that nobody drafts for gives its oldest rows and keeps its last; a seat that is asked and
/// one whose prompt runs give none. The head then goes on from the first row that stayed.
///
/// **Mutation caught:** a rule that takes the most rows of any seat (seat 0 loses what the head is about to read), one that
/// forgets a request that is over (its rows stay until the seat's next request), and one that keeps the oldest rows.
#[test]
fn a_seat_nobody_drafts_for_gives_its_oldest_rows() {
    let mut script = Script::new(4);
    let rows = [READ_ROWS, KEPT_ROWS + 9, KEPT_ROWS + 700, READ_ROWS];
    for (seat, rows) in rows.into_iter().enumerate() {
        script.step(seat, rows);
    }
    let owed = |script: &Script| -> Vec<usize> {
        let seats = script.seats.iter();
        seats.map(|own| own.owed.len()).collect()
    };
    for round in 0..UNASKED_ROUNDS {
        assert!(!make_room(&mut script.seats), "round {round}");
        script.seats[0].asks(0, 0, DEPTH);
        script.seats[3].runs_prompt();
        script.seats.iter_mut().for_each(HeadSeat::round_ended);
    }
    assert!(make_room(&mut script.seats));
    assert_eq!(owed(&script), [rows[0], rows[1], KEPT_ROWS, rows[3]]);
    assert!(make_room(&mut script.seats));
    assert_eq!(owed(&script), [rows[0], KEPT_ROWS, KEPT_ROWS, rows[3]]);
    assert!(!make_room(&mut script.seats));

    let own = &mut script.seats[2];
    assert!(own.can_draft(rows[2]));
    let next = own.owes(DEPTH, 1).expect("rows the head has not read");
    let first = rows[2] - KEPT_ROWS;
    let row = HeadRow {
        position: first,
        token: told(2, first),
        before: Some(first - 1),
    };
    assert_eq!(next, [row]);
}
