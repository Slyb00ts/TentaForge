// =============================================================================
// File: qwen4_prefix_card_tests.rs
// Description: Qwen4-35B-A3B's prefix cache and images on the card: a handle published with its recurrent snapshot
// (states, windows, n-gram history and sparse rings) attaches as a cold run, alone and three seats in one word, at
// prompt ends on several places of a four-position index block; the handle moved out and back through group 30, and a
// seat through group 43 mid-block, answer the cold rows; with the shared DFlash 2 drafter attached, an attached seat
// drafts the cold seat's drafts.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::qwen4_card_tests::prefix -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::super::host_tier_card_tests::{share, transfer};
use super::{DRAFT_QUESTIONS, DRAFT_WANT, Loaded, SEATS, argmax, bits, executor, load_asking};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{
    PREFIX_TRANSFER_WINDOW_BYTES, SeatImageAnswerRepr, SeatImageRepr,
};

/// The window the seats are loaded for: the long prompt and its decode steps.
const CONTEXT: u64 = 8_192;

/// The short handle's positions: on the 256-position snapshot grid, below the sparse attention's dense rows.
const PREFIX_SHORT: usize = 2_048;

/// The long handle's positions.
const PREFIX_LONG: usize = 4_096;

/// The short prompts' tails past the handle: their ends (2,100, 2,101 and 2,103) at places 0, 1 and 3 of a
/// four-position index block, every row past the dense line (2,050), so the rows after the attach select their blocks
/// by the keys the restored rings and pool rows hold.
const SHORT_TAILS: [usize; 3] = [52, 53, 55];

/// The long prompt's tail: its end (4,149) at place 1 of an index block.
const LONG_TAIL: usize = 53;

/// Greedy decode rows compared after every prompt.
const DECODES: usize = 32;

/// A run of the test's text: the drafter questions' tokens, cycled, from `skip`.
fn text(loaded: &Loaded, skip: usize, len: usize) -> Vec<u32> {
    loaded
        .prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .skip(skip)
        .take(len)
        .collect()
}

/// A seat's answer: its prompt's last row, then every decode row, and the drafts asked before each decode.
#[derive(Clone)]
struct PrefixRun {
    rows: Vec<Vec<f32>>,
    drafts: Vec<Vec<u32>>,
}

fn same_rows(one: &PrefixRun, two: &PrefixRun) -> bool {
    one.rows.len() == two.rows.len()
        && one
            .rows
            .iter()
            .zip(&two.rows)
            .all(|(a, b)| bits(a) == bits(b))
}

impl Loaded {
    /// `prompt[first..]` written into seat `slot` on the absolute chunk grid, one chunk a call, answering its last row;
    /// a write from zero starts the seat fresh.
    fn write_from(&mut self, slot: usize, first: usize, prompt: &[u32]) -> Vec<f32> {
        if first == 0 {
            self.side.release(slot as u32);
            self.host.fresh_seat(&self.text, slot as u32, CONTEXT);
        }
        let chunk = crate::kernels::working::CHUNK_TOKENS;
        let mut at = first;
        let mut last = Vec::new();
        while at < prompt.len() {
            let end = (at / chunk + 1).saturating_mul(chunk).min(prompt.len());
            last = self.chunk_call(&[(
                slot,
                at as u64,
                prompt[at..end].to_vec(),
                prompt.len() as u64,
            )]);
            at = end;
        }
        last.pop().expect("the prompt's row")
    }

    /// **`seats` (slot, prompt, its last row) stepped [`DECODES`] greedy tokens together**, one word a step, each seat's
    /// draft asked before each word where `drafting`.
    fn decode(&mut self, seats: &[(usize, &[u32], Vec<f32>)], drafting: bool) -> Vec<PrefixRun> {
        let mut answers: Vec<PrefixRun> = seats
            .iter()
            .map(|(_, _, row)| PrefixRun {
                rows: vec![row.clone()],
                drafts: Vec::new(),
            })
            .collect();
        for step in 0..DECODES {
            let words: Vec<(usize, u32, u64)> = seats
                .iter()
                .zip(&answers)
                .map(|((slot, prompt, _), answer)| {
                    (
                        *slot,
                        argmax(answer.rows.last().expect("a row")),
                        (prompt.len() + step) as u64,
                    )
                })
                .collect();
            if drafting {
                for (index, (slot, anchor, _)) in words.iter().enumerate() {
                    let draft = self.draft(*slot, *anchor);
                    answers[index].drafts.push(draft);
                }
            }
            for (answer, row) in answers.iter_mut().zip(self.steps(&words)) {
                answer.rows.push(row);
            }
        }
        answers
    }

    /// Seat `slot`'s prompt `prompt` cold from zero, then its decode.
    fn cold(&mut self, slot: usize, prompt: &[u32], drafting: bool) -> PrefixRun {
        let row = self.write_from(slot, 0, prompt);
        self.decode(&[(slot, prompt, row)], drafting).remove(0)
    }

    /// Seat `slot` prefilled with `prefix` and published under `handle` at its end; the seat then let go.
    fn publish(&mut self, slot: usize, prefix: &[u32], handle: u64) -> Vec<f32> {
        let _row = self.write_from(slot, 0, prefix);
        let record = self.record(slot, prefix.len());
        let published = self
            .host
            .adapter
            .publish_prefix(&share(
                &self.host,
                &self.text,
                slot as u32,
                handle,
                prefix.len() as u64,
            ))
            .expect("publish_prefix");
        assert_eq!(published, 1, "the prefix publishes at {}", prefix.len());
        assert!(
            self.side.publish(slot as u32, prefix.len() as u64, handle),
            "the n-gram record is kept with the handle"
        );
        self.host
            .adapter
            .release_seat(&self.host.seat(&self.text, slot as u32))
            .expect("the request ends");
        self.side.release(slot as u32);
        record
    }

    /// Handle `handle` attached into the empty seat `slot` at `positions`, its n-gram record with it.
    fn attach(&mut self, slot: usize, handle: u64, positions: usize) {
        self.side.release(slot as u32);
        self.host.fresh_seat(&self.text, slot as u32, CONTEXT);
        let attached = self
            .host
            .adapter
            .attach_prefix(&share(
                &self.host,
                &self.text,
                slot as u32,
                handle,
                positions as u64,
            ))
            .expect("attach_prefix");
        assert_eq!(
            attached, positions as u64,
            "seat {slot} attaches handle {handle}"
        );
        assert!(
            self.side.attach(slot as u32, handle, positions as u64),
            "the n-gram record comes with the handle"
        );
    }

    fn drop_handle(&mut self, handle: u64) {
        self.host
            .adapter
            .drop_prefix(&share(&self.host, &self.text, 0, handle, 0))
            .expect("drop_prefix");
        self.side.drop_handle(handle);
    }
}

/// **A seat's routed-stream record is `want`'s** (its n-gram history and open ring slots), the count of differing words
/// said where it is not.
fn assert_same_record(got: &[f32], want: &[f32], what: &str) {
    let differing = bits(got)
        .iter()
        .zip(bits(want))
        .filter(|(a, b)| **a != *b)
        .count();
    assert!(
        got.len() == want.len() && differing == 0,
        "{what}: {differing} of {} words differ",
        want.len()
    );
}

/// **Every row of `got` is the cold run's, bit for bit**, and so is every draft where the cold run drafted.
fn assert_cold(what: &str, got: &PrefixRun, cold: &PrefixRun) {
    let first = got
        .rows
        .iter()
        .zip(&cold.rows)
        .position(|(a, b)| bits(a) != bits(b));
    assert!(
        first.is_none() && same_rows(got, cold),
        "{what}: row {first:?} differs from the cold run's (0 is the prompt's row)"
    );
    let drafts = got
        .drafts
        .iter()
        .zip(&cold.drafts)
        .position(|(a, b)| a != b);
    assert!(
        drafts.is_none() && got.drafts.len() == cold.drafts.len(),
        "{what}: draft {drafts:?} differs from the cold run's"
    );
}

/// **Handle `handle`'s image read out through group 30, the handle dropped, and the image imported into the empty seat
/// `slot` under `into`**, answering the positions it lands at.
fn moved_through_group_30(
    loaded: &mut Loaded,
    (handle, positions): (u64, usize),
    (slot, into): (usize, u64),
) -> u64 {
    let exported = share(&loaded.host, &loaded.text, 0, handle, positions as u64);
    let bytes = loaded
        .host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the size query");
    assert!(bytes > 0, "the handle gives an image");
    let mut image = vec![0_u8; bytes as usize];
    let window = PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut offset = 0;
    while offset < bytes {
        let length = window.min(bytes - offset);
        let read = loaded
            .host
            .adapter
            .export_prefix(
                &transfer(exported, offset, bytes),
                &mut image[offset as usize..(offset + length) as usize],
            )
            .expect("a window");
        assert_eq!(read, bytes);
        offset += length;
    }
    loaded.drop_handle(handle);
    loaded.side.release(slot as u32);
    loaded.host.fresh_seat(&loaded.text, slot as u32, CONTEXT);
    let imported = share(
        &loaded.host,
        &loaded.text,
        slot as u32,
        into,
        positions as u64,
    );
    let mut offset = 0;
    let mut answered = 0;
    while offset < bytes {
        let length = window.min(bytes - offset);
        answered = loaded
            .host
            .adapter
            .import_prefix(
                &transfer(imported, offset, bytes),
                &image[offset as usize..(offset + length) as usize],
            )
            .expect("an import window");
        offset += length;
    }
    eprintln!("group 30: a handle of {positions} positions moved as {bytes} bytes");
    answered
}

fn seat_image(
    loaded: &Loaded,
    slot: usize,
    (len, flags): (u64, u32),
    offset: u64,
    bytes: u64,
) -> SeatImageRepr {
    SeatImageRepr {
        struct_size: std::mem::size_of::<SeatImageRepr>(),
        seat: loaded.host.seat(&loaded.text, slot as u32),
        start: 0,
        len,
        offset,
        image_bytes: bytes,
        flags,
        reserved: 0,
    }
}

/// **Seat `from`'s image at `len` read out through group 43 under `flags` and imported into the empty seat `to`**, `from`
/// let go; answers the image's bytes.
fn moved_through_group_43(
    loaded: &mut Loaded,
    from: usize,
    to: usize,
    (len, flags): (u64, u32),
) -> u64 {
    let record = loaded.record(from, len as usize);
    let bytes = loaded
        .host
        .adapter
        .export_seat(&seat_image(loaded, from, (len, flags), 0, 0), &mut [])
        .expect("the query");
    assert!(bytes > 0, "a seat standing at {len} gives an image");
    let mut image = vec![0_u8; bytes as usize];
    let window = PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut offset = 0;
    while offset < bytes {
        let length = window.min(bytes - offset);
        let read = loaded
            .host
            .adapter
            .export_seat(
                &seat_image(loaded, from, (len, flags), offset, bytes),
                &mut image[offset as usize..(offset + length) as usize],
            )
            .expect("a window");
        assert_eq!(read, bytes);
        offset += length;
    }
    // the seat's n-gram record leaves with it, as a park keeps it under a handle
    assert!(loaded.side.publish(from as u32, len, u64::MAX));
    loaded
        .host
        .adapter
        .release_seat(&loaded.host.seat(&loaded.text, from as u32))
        .expect("the request ends");
    loaded.side.release(from as u32);
    loaded.side.release(to as u32);
    loaded.host.fresh_seat(&loaded.text, to as u32, CONTEXT);
    let mut answer = SeatImageAnswerRepr::nothing();
    let mut offset = 0;
    while offset < bytes {
        let length = window.min(bytes - offset);
        answer = loaded
            .host
            .adapter
            .import_seat(
                &seat_image(loaded, to, (len, 0), offset, bytes),
                &image[offset as usize..(offset + length) as usize],
            )
            .expect("a window");
        offset += length;
    }
    assert_eq!(
        answer.positions, len,
        "the seat stands where it left: {answer:?}"
    );
    assert!(loaded.side.attach(to as u32, u64::MAX, len));
    assert_same_record(
        &loaded.record(to, len as usize),
        &record,
        "the imported seat's n-gram history and open ring slots are the seat's that left",
    );
    loaded.side.drop_handle(u64::MAX);
    eprintln!("group 43: a seat at {len} positions moved as {bytes} bytes (flags {flags})");
    bytes
}

/// **A Qwen4 prefix handle answers as a cold run, bit for bit** (ADR-0053 on the routed stream: the snapshot page
/// carries the states, the convolution windows, the n-gram history and the ten sparse layers' rings, rounded up to whole
/// copy granules inside the record).
///
/// Three prompts share a 2,048-token beginning and end at places 0, 1 and 3 of a four-position index block past the
/// dense line; a fourth shares a 4,096-token beginning. Each is run cold on one seat, its prompt row and [`DECODES`]
/// greedy decode rows kept. Then the beginnings are published from another seat at the 256-position grid and attached:
/// the short handle into one seat alone and into three seats whose tails are written in one call and stepped in words of
/// three, the long one into one seat; every prompt row and decode row is the cold run's. The long handle is then read out
/// through group 30, dropped and imported under a new handle, and the seat that takes it answers the cold rows; a cold
/// seat standing mid-block is moved through group 43 into another seat and steps the cold rows. Last, the shared DFlash 2
/// drafter is attached and a seat attached to a handle published with it drafts, before every decode step, the cold
/// seat's draft; the handle then moves out and back through group 30, and a seat mid-block through group 43 with the
/// drafter's part, and each drafts the cold seat's drafts from its first decode step.
///
/// **Mutation caught:** a page whose window run leaves the rings out or stops at the windows (the rows after the attach
/// select other blocks), a restore that does not clear or does not copy the history (the n-gram rows differ), an image
/// that carries the windows short, a handle whose drafter window is not copied into the attached seat's ring, an image
/// whose drafter part is left out, adopted at other blocks or short of a seat's last partial block (the drafts differ).
#[test]
#[ignore = "opens /dev/kfd, needs the 21 GB Qwen4-35B-A3B Q4_K_M file and the RadixArk DFlash 2 drafter; card 0 under its lock"]
#[allow(clippy::too_many_lines)]
fn qwen4_prefix_handles_and_images_answer_the_cold_rows() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load_asking(None, CONTEXT, &DRAFT_QUESTIONS) else {
        return;
    };
    let workspace = loaded.host.seat(&loaded.text, 0);
    loaded
        .host
        .adapter
        .set_snapshot_budget(&workspace, 4 << 30)
        .expect("the snapshot budget");
    let short = text(&loaded, 0, PREFIX_SHORT);
    let long = text(&loaded, 0, PREFIX_LONG);
    let prompts: Vec<Vec<u32>> = SHORT_TAILS
        .iter()
        .enumerate()
        .map(|(index, tail)| [short.clone(), text(&loaded, 401 + 173 * index, *tail)].concat())
        .chain(std::iter::once(
            [long.clone(), text(&loaded, 977, LONG_TAIL)].concat(),
        ))
        .collect();
    let cold: Vec<PrefixRun> = prompts
        .iter()
        .map(|prompt| loaded.cold(0, prompt, false))
        .collect();
    // ---- the short handle, alone and three seats in one word ---------------------------------------------------------
    let published = loaded.publish(1, &short, 1);
    loaded.attach(2, 1, PREFIX_SHORT);
    assert_same_record(
        &loaded.record(2, PREFIX_SHORT),
        &published,
        "an attached seat holds the publisher's n-gram history",
    );
    let row = loaded.write_from(2, PREFIX_SHORT, &prompts[0]);
    let alone = loaded.decode(&[(2, &prompts[0], row)], false).remove(0);
    assert_cold("the short handle alone", &alone, &cold[0]);
    for slot in 2..5 {
        loaded.attach(slot, 1, PREFIX_SHORT);
    }
    let tails: Vec<(usize, u64, Vec<u32>, u64)> = (0..3)
        .map(|index| {
            (
                2 + index,
                PREFIX_SHORT as u64,
                prompts[index][PREFIX_SHORT..].to_vec(),
                prompts[index].len() as u64,
            )
        })
        .collect();
    let rows = loaded.chunk_call(&tails);
    let seats: Vec<(usize, &[u32], Vec<f32>)> = rows
        .into_iter()
        .enumerate()
        .map(|(index, row)| (2 + index, prompts[index].as_slice(), row))
        .collect();
    for (index, answer) in loaded.decode(&seats, false).iter().enumerate() {
        assert_cold(
            &format!("the short handle in a word of three, prompt {index}"),
            answer,
            &cold[index],
        );
    }
    // ---- the long handle, attached, then moved out and back through group 30 -----------------------------------------
    let published = loaded.publish(1, &long, 2);
    loaded.attach(5, 2, PREFIX_LONG);
    let row = loaded.write_from(5, PREFIX_LONG, &prompts[3]);
    let attached = loaded.decode(&[(5, &prompts[3], row)], false).remove(0);
    assert_cold("the long handle", &attached, &cold[3]);
    let landed = moved_through_group_30(&mut loaded, (2, PREFIX_LONG), (6, 3));
    assert_eq!(
        landed, PREFIX_LONG as u64,
        "the image lands at the handle's end"
    );
    loaded.side.attach_tokens(6, &long);
    assert_same_record(
        &loaded.record(6, PREFIX_LONG),
        &published,
        "an imported handle holds the publisher's n-gram history",
    );
    let row = loaded.write_from(6, PREFIX_LONG, &prompts[3]);
    let imported = loaded.decode(&[(6, &prompts[3], row)], false).remove(0);
    assert_cold("the long handle through group 30", &imported, &cold[3]);
    // ---- a seat mid-block through group 43 ---------------------------------------------------------------------------
    let row = loaded.write_from(7, 0, &prompts[1]);
    let plain = moved_through_group_43(&mut loaded, 7, 4, (prompts[1].len() as u64, 0));
    let moved = loaded.decode(&[(4, &prompts[1], row)], false).remove(0);
    assert_cold(
        "a seat at place 1 of its block through group 43",
        &moved,
        &cold[1],
    );
    eprintln!(
        "prefix: handles at {PREFIX_SHORT} and {PREFIX_LONG} attached alone and three in a word, a group 30 image and a \
         group 43 image, every prompt row and {DECODES} decode rows the cold run's"
    );
    // ---- the shared drafter: an attached seat drafts the cold seat's drafts -------------------------------------------
    for handle in [1, 3] {
        loaded.drop_handle(handle);
    }
    for slot in 0..SEATS {
        loaded.side.release(slot as u32);
        loaded
            .host
            .adapter
            .truncate_seat(&loaded.host.seat(&loaded.text, slot as u32), 0)
            .expect("cut to nothing");
    }
    let dir = std::path::PathBuf::from(tenta_test_models::path(
        "drafter-cache/radixark-qwen4-35b-a3b-dflash2",
    ));
    if !dir.join("model.safetensors").exists() {
        eprintln!("SKIPPED the drafter's part: {} is absent", dir.display());
        drop(loaded);
        executor::reset();
        return;
    }
    let (drafter, _shape) =
        executor::load_shared_dflash_for_a_test(&workspace, &dir, SEATS, CONTEXT as usize)
            .expect("the drafter");
    executor::backend()
        .attach_drafter(&workspace, &drafter)
        .expect("the drafter attached");
    let cold_drafted: Vec<PrefixRun> = [0, 2]
        .iter()
        .map(|index| loaded.cold(0, &prompts[*index], true))
        .collect();
    assert!(
        cold_drafted
            .iter()
            .all(|answer| answer.drafts.iter().all(|draft| !draft.is_empty())),
        "a cold seat drafts at every step"
    );
    for (index, answer) in [0, 2].iter().zip(&cold_drafted) {
        assert!(
            same_rows(answer, &cold[*index]),
            "the drafter moved no target row"
        );
    }
    let _published = loaded.publish(1, &short, 4);
    loaded.attach(2, 4, PREFIX_SHORT);
    let row = loaded.write_from(2, PREFIX_SHORT, &prompts[0]);
    let alone = loaded.decode(&[(2, &prompts[0], row)], true).remove(0);
    assert_cold(
        "a drafted seat on the short handle alone",
        &alone,
        &cold_drafted[0],
    );
    loaded.attach(3, 4, PREFIX_SHORT);
    loaded.attach(5, 4, PREFIX_SHORT);
    let tails: Vec<(usize, u64, Vec<u32>, u64)> = [(3, 0), (5, 2)]
        .iter()
        .map(|(slot, index)| {
            (
                *slot,
                PREFIX_SHORT as u64,
                prompts[*index][PREFIX_SHORT..].to_vec(),
                prompts[*index].len() as u64,
            )
        })
        .collect();
    let rows = loaded.chunk_call(&tails);
    let seats: Vec<(usize, &[u32], Vec<f32>)> = [(3, 0), (5, 2)]
        .iter()
        .zip(rows)
        .map(|((slot, index), row)| (*slot, prompts[*index].as_slice(), row))
        .collect();
    let together = loaded.decode(&seats, true);
    assert_cold(
        "a drafted seat in a word of two, prompt 0",
        &together[0],
        &cold_drafted[0],
    );
    assert_cold(
        "a drafted seat in a word of two, prompt 2",
        &together[1],
        &cold_drafted[1],
    );
    let taken: usize = cold_drafted[0]
        .drafts
        .iter()
        .enumerate()
        .filter(|(step, _)| step + DRAFT_WANT < DECODES)
        .map(|(step, draft)| {
            draft
                .iter()
                .zip(&cold_drafted[0].rows[step + 1..])
                .take_while(|(proposed, row)| **proposed == argmax(row))
                .count()
        })
        .sum();
    eprintln!(
        "prefix: an attached seat drafts the cold seat's {} drafts, alone and in a word of two ({taken} proposals taken \
         by the greedy continuation of prompt 0)",
        DECODES
    );
    // ---- the drafter's part travels with an image: group 30 and group 43 (ADR-0054 amendment of 2026-12-11) ----------
    for slot in 0..SEATS {
        loaded.side.release(slot as u32);
        loaded
            .host
            .adapter
            .truncate_seat(&loaded.host.seat(&loaded.text, slot as u32), 0)
            .expect("cut to nothing");
    }
    let landed = moved_through_group_30(&mut loaded, (4, PREFIX_SHORT), (6, 5));
    assert_eq!(
        landed, PREFIX_SHORT as u64,
        "the drafted image lands at the handle's end"
    );
    loaded.side.attach_tokens(6, &short);
    let row = loaded.write_from(6, PREFIX_SHORT, &prompts[0]);
    let imported = loaded.decode(&[(6, &prompts[0], row)], true).remove(0);
    assert_cold(
        "a drafted seat on the short handle through group 30",
        &imported,
        &cold_drafted[0],
    );
    loaded.drop_handle(5);
    let cold_mid = loaded.cold(0, &prompts[1], true);
    assert!(
        same_rows(&cold_mid, &cold[1]),
        "the drafter moved no target row"
    );
    let row = loaded.write_from(7, 0, &prompts[1]);
    let carried = moved_through_group_43(
        &mut loaded,
        7,
        4,
        (prompts[1].len() as u64, SeatImageRepr::FLAG_WITH_DRAFTER),
    );
    assert!(
        carried > plain,
        "a drafted seat's image carries the drafter's part ({carried} against {plain} bytes)"
    );
    let moved = loaded.decode(&[(4, &prompts[1], row)], true).remove(0);
    assert_cold(
        "a drafted seat at place 1 of its block through group 43",
        &moved,
        &cold_mid,
    );
    eprintln!(
        "prefix: a drafted handle through group 30 and a drafted seat at {} through group 43 ({} bytes of drafter part) \
         draft the cold seat's drafts at once",
        prompts[1].len(),
        carried - plain
    );
    drop(loaded);
    executor::reset();
}
