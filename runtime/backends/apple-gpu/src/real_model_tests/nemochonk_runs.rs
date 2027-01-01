// =============================================================================
// File: nemochonk_runs.rs
// Description: A long prompt of NemoChonk Nano whose blocks are walked side by side (ABI 72 and 93), on Metal through the plugin
//              tables: whole, stopped at every layer's end with other seats' words in between, and given up on the way for a
//              seat that needs the room, each against the prompt written a block at a time.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib real_model_tests::nemochonk_nano_mxfp4_runs -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::nemochonk_group31::{
    CHUNK, DecodeRows, Release, Report, WINDOW, extended, model, open_on_units_in, pick, prompt,
    ran, records, stopped, with_nano,
};
use super::*;
use tenta_device::plugin::repr::PrefillChunkInput;

/// The rows of a block, and the most of them side by side.
const BLOCK: usize = 2_048;
const MOST: usize = 4;
/// Where a prompt's run begins and where the prompt ends: whole blocks, a short last one, one row behind a block, two short
/// ones, a run that begins behind a block and one that begins inside.
const RUNS: [(usize, usize); 6] = [
    (0, 4 * BLOCK),
    (0, 3 * BLOCK + 77),
    (0, BLOCK + 1),
    (BLOCK, 3 * BLOCK + 1_000),
    (BLOCK, 5 * BLOCK - 9),
    (512, BLOCK + 555),
];
/// The seat that writes its prompt a block at a time, the one that runs, one that decodes and one that writes prompts.
const ALONE: u32 = 0;
const RUN: u32 = 1;
const DECODES: u32 = 2;
const WRITES: u32 = 3;
const STEPS: usize = 3;
/// A pool that lends the room of a run beside its seats, and one that never can.
const LENDS: u64 = 5 << 30;
const FULL: u64 = 2 << 30;
/// More stops than a run of these lengths makes, whatever comes between them.
const NO_END: usize = 1_000;

/// The run's consecutive chunks from `first` on in one word that may stop after `cut_ms`: what was written, and the last row.
fn run(
    stepping: &mut Stepping,
    tokens: &[u32],
    first: usize,
    cut_ms: u16,
) -> (u64, PluginResult<Vec<u8>>) {
    let mut chunks = Vec::new();
    let mut at = first;
    while at < tokens.len() && chunks.len() < MOST {
        let end = ((at / BLOCK + 1) * BLOCK).min(tokens.len());
        chunks.push(PrefillChunkInput {
            slot: RUN,
            decides: end == tokens.len(),
            decode_row: false,
            first_position: at as u64,
            tokens: &tokens[at..end],
            prompt_end: tokens.len() as u64,
        });
        at = end;
    }
    let mut row = vec![0_f32; stepping.row_bytes / 4];
    let seat = stepping.seat(RUN);
    let mut written = 0;
    let decides = at == tokens.len();
    let mut rows = [row.as_mut_slice()];
    let answer = stepping.adapter.prefill_chunk_run_cut(
        stepping.executable,
        &seat,
        &chunks,
        &mut rows[..usize::from(decides)],
        &mut written,
        cut_ms,
    );
    let row = answer.map(|_| row.iter().flat_map(|value| value.to_le_bytes()).collect());
    (written, row)
}

/// The prompt behind `first` in runs that stop after `cut_ms`, as the host's driver writes it: a run refused without any effect
/// goes a block at a time by its own word, which goes on from the layer it stopped at. `between` is called at each stop with its
/// number and whether it is a run's, whose seat others' prompts may go ahead of. The prompt's row, and the stops of runs and of
/// blocks.
pub(super) fn by_runs(
    stepping: &mut Stepping,
    tokens: &[u32],
    first: usize,
    cut_ms: u16,
    mut between: impl FnMut(&mut Stepping, usize, bool),
) -> (Vec<u8>, [usize; 2]) {
    let (mut at, mut stops) = (first, [0, 0]);
    let end_of = |at: usize| ((at / BLOCK + 1) * BLOCK).min(tokens.len());
    loop {
        if end_of(at) < tokens.len() {
            let (written, answer) = run(stepping, tokens, at, cut_ms);
            for _ in 0..written {
                at = end_of(at);
            }
            if stopped(&answer) {
                between(stepping, stops[0], true);
                stops[0] += 1;
                assert!(stops[0] < NO_END, "a run at {at} that does not end");
                continue;
            }
            match answer {
                Ok(row) if at == tokens.len() => return (row, stops),
                Ok(_) => continue,
                Err(_) => assert_eq!(written, 0, "a refused run wrote a block"),
            }
        }
        let end = end_of(at);
        let row = loop {
            let answer = one_block(stepping, tokens, at..end, cut_ms);
            if !stopped(&answer) {
                break ran("a block", answer);
            }
            between(stepping, stops[1], false);
            stops[1] += 1;
            assert!(stops[1] < NO_END, "a block at {at} that does not end");
        };
        at = end;
        if at == tokens.len() {
            return (row, stops);
        }
    }
}

/// One block of the prompt by the word of a block, which may stop after `cut_ms`.
fn one_block(
    stepping: &mut Stepping,
    tokens: &[u32],
    positions: std::ops::Range<usize>,
    cut_ms: u16,
) -> PluginResult<Vec<u8>> {
    let input = PrefillChunkInput {
        slot: RUN,
        decides: positions.end == tokens.len(),
        decode_row: false,
        first_position: positions.start as u64,
        tokens: &tokens[positions.clone()],
        prompt_end: tokens.len() as u64,
    };
    let mut row = vec![0_f32; stepping.row_bytes / 4];
    let seat = stepping.seat(RUN);
    let mut rows = [row.as_mut_slice()];
    let decides = usize::from(input.decides);
    stepping.adapter.prefill_rows_cut(
        stepping.executable,
        &seat,
        &[input],
        &mut rows[..decides],
        cut_ms,
    )?;
    Ok(row.iter().flat_map(|value| value.to_le_bytes()).collect())
}

/// [`the_runs`] in a pool that lends their room, and in one that does not: there the blocks go one at a time by the
/// word of a block, each from the layer it stopped at.
///
/// **Mutation:** write a refused run's blocks in the run's own word: other prompts go ahead of a block that stopped, give it up, and
/// it never ends.
pub(super) fn a_run_side_by_side(release: &Release) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut report = Report::default();
    the_runs(release, LENDS, &RUNS, &mut report);
    the_runs(release, FULL, &RUNS[1..3], &mut report);
    report.end("a_run_side_by_side");
}

/// **A run's row, its seat's records and the decode rows behind it are those of the prompt written a block at a time**: run
/// whole, stopped at every layer's end while another seat decodes and a third writes a prompt of its own, and given up at a stop
/// for a promise that lacks the room. The other seats' rows are theirs alone, the loan is back behind every run, and a prompt
/// that gave it back borrows no more.
///
/// **Mutation:** let two blocks share the slot of the experts' weights: every row of a run of two blocks differs. Keep the
/// run's streams in the ordinary pass's: the prompts between two stops write over them. Leave the state of a run given up in the
/// seat: its rows run twice.
fn the_runs(release: &Release, pool: u64, runs: &[(usize, usize)], report: &mut Report) {
    let lends = pool == LENDS;
    executor::reset();
    let mut stepping = open_on_units_in(&model(release), DecodeRows::Codes, (WINDOW, pool));
    let stepping = &mut stepping;
    let short = extended(700);
    let written = prompt(stepping, WRITES, &short, CHUNK);
    let kept = records(stepping, WRITES);
    let greeting = extended(39);
    let mut decoded = vec![prompt(stepping, DECODES, &greeting, CHUNK)];
    for at in 0..STEPS {
        let row = one_step(stepping, DECODES, pick(&decoded[at]), greeting.len() + at);
        decoded.push(row);
    }
    for &(first, end) in runs {
        let tokens = extended(WINDOW as usize)[..end].to_vec();
        let what =
            |how: &str| format!("a prompt of {end} rows run from {first}, lent {lends}, {how}");
        let row = prompt(stepping, ALONE, &tokens, CHUNK);
        let own = records(stepping, ALONE);
        let next = one_step(stepping, ALONE, pick(&row), end);
        let begun = |stepping: &mut Stepping| {
            let seat = stepping.seat(RUN);
            ran("a cut to nothing", stepping.adapter.truncate_seat(&seat, 0));
            if first > 0 {
                let beginning = PrefillChunkInput {
                    slot: RUN,
                    decides: false,
                    decode_row: false,
                    first_position: 0,
                    tokens: &tokens[..first],
                    prompt_end: end as u64,
                };
                let call = stepping.adapter.prefill_rows(
                    stepping.executable,
                    &seat,
                    &[beginning],
                    &mut [],
                );
                ran("the rows before a run", call);
            }
        };
        let holds = |stepping: &mut Stepping, report: &mut Report, got: &[u8], how: &str| {
            report.same_row(got, &row, || what(how));
            let same = records(stepping, RUN) == own;
            report.holds(same, || what(&format!("{how}: other records")));
            let behind = one_step(stepping, RUN, pick(&row), end);
            report.same_row(&behind, &next, || {
                what(&format!("{how}: the step behind it"))
            });
            let out = with_nano(stepping, |engine| engine.loans().1);
            report.holds(!out, || what(&format!("{how}: the loan is still out")));
        };
        begun(stepping);
        let (got, stops) = by_runs(stepping, &tokens, first, u16::MAX, |_, _, _| {});
        report.holds(stops == [0, 0], || {
            what(&format!("{stops:?} stops without a budget"))
        });
        holds(stepping, report, &got, "whole");

        // the seat that decodes beside the run stands at the end of its prompt again: a state is not rewound
        prompt(stepping, DECODES, &greeting, CHUNK);
        begun(stepping);
        let (got, stops) = by_runs(stepping, &tokens, first, 1, |stepping, stop, in_run| {
            let out = with_nano(stepping, |engine| engine.loans().1);
            report.holds(out == lends, || {
                what(&format!("a loan at stop {stop}: {out}"))
            });
            report.holds(in_run == lends, || {
                what(&format!("a run at stop {stop}: {in_run}"))
            });
            if stop < STEPS {
                let token = pick(&decoded[stop]);
                let row = one_step(stepping, DECODES, token, greeting.len() + stop);
                report.same_row(&row, &decoded[stop + 1], || {
                    what(&format!("a decode row at stop {stop}"))
                });
            } else if in_run && stop % 13 == 0 {
                let row = prompt(stepping, WRITES, &short, CHUNK);
                report.same_row(&row, &written, || what(&format!("a prompt at stop {stop}")));
                let same = records(stepping, WRITES) == kept;
                report.holds(same, || {
                    what(&format!("the records of a prompt at stop {stop}"))
                });
            }
        });
        eprintln!("nano run first={first} end={end} lent={lends} stops={stops:?}");
        report.holds(stops[usize::from(!lends)] > 30, || {
            what(&format!("{stops:?} stops"))
        });
        holds(stepping, report, &got, "by its layers");

        if !lends {
            continue;
        }
        begun(stepping);
        let before = with_nano(stepping, |engine| engine.loans().0);
        let (got, stops) = by_runs(stepping, &tokens, first, 1, |stepping, stop, in_run| {
            if in_run && stop == 17 {
                let given = with_nano(stepping, |engine| engine.call_in_for_a_test());
                report.holds(given, || what("no loan to call in"));
            } else if !in_run {
                let out = with_nano(stepping, |engine| engine.loans().1);
                report.holds(!out, || what("it borrowed again"));
            }
        });
        report.holds(stops[0] == 18 && stops[1] > 30, || {
            what(&format!("{stops:?} stops around the give-back"))
        });
        holds(stepping, report, &got, "given up at a layer's end");
        let after = with_nano(stepping, |engine| engine.loans().0);
        report.holds(after == before + 1, || what("loans called in"));
    }
    if lends {
        around_a_run(stepping, report);
    }
    executor::reset();
}

/// **What happens around a run that stopped leaves neither its rows nor the pool's account wrong**: its seat's promise dropped and
/// given again, a token of the call outside the vocabulary, a record that finds no room but the loan's, and a pool that lost its
/// account.
///
/// **Mutations:** keep the run where the promise goes: it goes on over extents whose first layers nobody wrote. Take the loan
/// before the call is checked: the refused one leaves it out. Keep the mark of a loan given back past its request: the next
/// prompt of that length gets none. Refuse a page, a kept state or a drafting record while the loan is
/// out. Lend without an account.
fn around_a_run(stepping: &mut Stepping, report: &mut Report) {
    let end = 3 * BLOCK;
    let tokens = extended(end);
    let row = prompt(stepping, ALONE, &tokens, CHUNK);
    let own = records(stepping, ALONE);
    let promised = |stepping: &mut Stepping, positions: usize| {
        let seat = stepping.seat(RUN);
        let answer = stepping.adapter.reserve_seat(&seat, positions as u64);
        ran("a promise", answer);
    };
    // a run that stopped `stops` times, in a seat promised its prompt
    let stopped_after = |stepping: &mut Stepping, report: &mut Report, stops: usize| {
        let seat = stepping.seat(RUN);
        ran("a cut to nothing", stepping.adapter.truncate_seat(&seat, 0));
        // (as one request ends there and another opens: that one's prompt may borrow, as long as the last one's or not)
        promised(stepping, 0);
        promised(stepping, end + 256);
        for _ in 0..stops {
            let (_, answer) = run(stepping, &tokens, 0, 1);
            report.holds(stopped(&answer), || "a run that does not stop".to_owned());
        }
        let out = with_nano(stepping, |engine| engine.loans().1);
        report.holds(out, || "no loan is out behind a stop".to_owned());
    };
    let ends_right = |stepping: &mut Stepping, report: &mut Report, how: &str| {
        let (got, _) = by_runs(stepping, &tokens, 0, u16::MAX, |_, _, _| {});
        report.same_row(&got, &row, || format!("a run {how}"));
        let same = records(stepping, RUN) == own;
        report.holds(same, || format!("a run {how}: other records"));
    };

    stopped_after(stepping, report, 25);
    promised(stepping, 0);
    promised(stepping, end + 256);
    ends_right(stepping, report, "whose promise went and came back");

    let mut wrong = tokens.clone();
    wrong[BLOCK + 5] = u32::MAX;
    let seat = stepping.seat(RUN);
    ran("a cut to nothing", stepping.adapter.truncate_seat(&seat, 0));
    let (written, answer) = run(stepping, &wrong, 0, 1);
    let refused = written == 0 && answer.is_err() && !stopped(&answer);
    report.holds(refused, || "a token outside the vocabulary runs".to_owned());
    let out = with_nano(stepping, |engine| engine.loans().1);
    report.holds(!out, || "a refused call left its loan out".to_owned());

    // (seat 5 never drafted, and the seat that writes has its extents already, so its prompt lacks a page alone)
    let short = extended(700);
    prompt(stepping, WRITES, &short, CHUNK);
    let kept = tenta_schedule::nemochonk::kept_snapshot(700).expect("a state to keep");
    let asks = ["a kept state", "a drafting record", "a page"];
    for ask in asks {
        stopped_after(stepping, report, 3);
        let before = with_nano(stepping, |engine| engine.loans().0);
        let room = with_nano(stepping, |engine| engine.hold_all_room());
        report.holds(room > 0, || format!("{ask}: no room to take"));
        let given = match ask {
            "a page" => {
                let keeps = with_nano(stepping, |engine| engine.keep_snapshots(true));
                keeps.expect("prompts keep their states");
                prompt(stepping, WRITES, &short, CHUNK);
                with_nano(stepping, |engine| {
                    engine.gives_snapshot(WRITES as usize, kept as usize)
                })
            }
            _ => with_nano_on(stepping, |engine, device| match ask {
                "a kept state" => {
                    let bytes = engine.snapshot_record_bytes().expect("a budget");
                    let held = engine.hold_snapshot_record(device, bytes);
                    held.is_ok_and(|()| engine.release_snapshot_record(bytes).is_ok())
                }
                _ => engine.drafts_now(device, 5).is_ok(),
            }),
        };
        report.holds(given, || format!("{ask} is refused beside a loan"));
        let after = with_nano(stepping, |engine| {
            engine.give_room_back(room).expect("the room goes back");
            engine.keep_snapshots(false).expect("the pages go back");
            engine.loans()
        });
        report.holds(after == (before + 1, false), || {
            format!("{ask}: {after:?} loans behind {before}")
        });
        ends_right(stepping, report, &format!("given up for {ask}"));
    }

    with_nano(stepping, |engine| engine.leave_the_account());
    let seat = stepping.seat(RUN);
    ran("a cut to nothing", stepping.adapter.truncate_seat(&seat, 0));
    let (written, answer) = run(stepping, &tokens, 0, 1);
    let out = with_nano(stepping, |engine| engine.loans().1);
    let refused = written == 0 && answer.is_err() && !stopped(&answer) && !out;
    report.holds(refused, || "a pool without an account lends".to_owned());
}

fn with_nano_on<R>(
    stepping: &mut Stepping,
    body: impl FnOnce(&mut crate::nano::NanoEngine, &crate::device::MetalDevice) -> R,
) -> R {
    let model = stepping.seat(0).model.0.raw;
    let lent = executor::backend().with_engine(model, |engine, device, _| match engine {
        crate::platform::PlatformEngine::Nano(engine) => body(engine, device.metal()),
        _ => panic!("another engine serves the file"),
    });
    lent.expect("an engine")
}

fn one_step(stepping: &mut Stepping, slot: u32, token: u32, position: usize) -> Vec<u8> {
    let rows = stepping.rows_of(&[(slot, token, position as u64)]);
    ran(&format!("a step of seat {slot} at {position}"), rows).remove(0)
}
