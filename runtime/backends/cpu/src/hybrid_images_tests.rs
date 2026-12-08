// =============================================================================
// File: hybrid_images_tests.rs
// Description: The CPU hybrid's image side (TF-P02-104 slice 4) through the plugin's words: a synthetic hybrid paired with a tiny vision tower by `attach_tower`, three seats with images answering as each does alone (prompts whole, cut inside image runs, interleaved across seats, decoded together, one seat parked and brought back), every refusal by name; the IMROPE angles against their f64 definition; and, by hand, Qwen 3.8 27B with its BF16 mmproj answering about an image, with prefill speed.
// Example: cargo test --release -p tenta-backend-cpu --lib hybrid_images_tests
// =============================================================================

//! **What is compared.** Every logits row of a seat that holds an image is compared bit for bit
//! with the same prompt run alone on one seat in one call. The solo run is itself through the
//! words, since the image rows come from the tower's seat; a second solo run, the prompt cut into
//! five-token calls (cutting every image run), must answer the same bits, and so must the three
//! seats prefilled side by side in seven-token chunks and decoded in one `step_rows` call a step.
//! The synthetic hybrid ([`tiny_program`]) has no artifact the host would admit, so its words are
//! called through the plugin's own tables; the tower is loaded through the in-process adapter.

use crate::hybrid_images::position_ids;
use crate::hybrid_step::{imrope_angles, rotate_halves, row_angles};
use crate::hybrid_step_tests::{Rng, TINY, tiny_program};
use crate::vision_resident::tests::{Host, Resident};
use crate::vision_tiny_mmproj::{synthetic_patches, write_tiny_mmproj_rows};
use crate::{encoder_runtime, executor, host};
use tenta_device::plugin::api::{BindInfoRepr, PluginTables};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{
    BatchedStepRepr, ContentHashRepr, ExecutableHandle, ExecutionBufferRepr, FeatureWindowInput,
    ModelHandle, MutSliceRepr, PrefillChunkInput, PrefixContextRepr, ProfileRefRepr,
    SeatContextRepr, SeatReservationRepr, SliceRepr, WorkspaceHandle,
};
use tenta_device::plugin::status::Status;
use tenta_schedule::imrope::{IMROPE_SECTIONS, ImageRun, SeatRope, imrope_stream};
use tenta_schedule::rotary::{half_frequencies, rotary_angles};

/// The seats of each model and the text model's window.
const SEATS: u32 = 3;
const WINDOW: usize = 256;
/// The tiny tower's patch side and patch vector.
const PATCH: usize = 4;
const VALUES: u32 = (3 * PATCH * PATCH) as u32;
/// Greedy steps after each prompt.
const STEPS: usize = 6;

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn argmax(row: &[f32]) -> u32 {
    crate::hybrid_step_tests::real::argmax(row) as u32
}

fn status(status: Status) -> Result<(), Status> {
    if status.is_ok() { Ok(()) } else { Err(status) }
}

fn answered<T>(mut slot: T, word: impl FnOnce(*mut T) -> Status) -> Result<T, Status> {
    let status = word(&raw mut slot);
    if status.is_ok() {
        Ok(slot)
    } else {
        Err(status)
    }
}

/// The synthetic hybrid installed beside the tower, bound, called through the plugin's tables.
struct Text {
    tables: PluginTables,
    executable: ExecutableHandle,
    model: ModelHandle,
    workspace: WorkspaceHandle,
    seat0: SeatContextRepr,
}

impl Text {
    fn install(host: &Host, tower: &Resident) -> Self {
        let (program, weights) = tiny_program();
        let mut held = executor::backend();
        let (model, workspace) = crate::encoder_load::install_hybrid_for_test(
            &mut held,
            host.device,
            program,
            weights,
            SEATS,
            WINDOW,
        )
        .expect("installed");
        let executable = encoder_runtime::compile(&mut held, host.device).expect("compiled");
        let row_bytes = (TINY.vocabulary * 4) as u64;
        let input = held.alloc(host.device, 4096).expect("an input");
        let output = held.alloc(host.device, row_bytes).expect("an output");
        let buffers = [
            ExecutionBufferRepr::new(input, 0, 4096, 0, ExecutionBufferRepr::ACCESS_READ),
            ExecutionBufferRepr::new(output, 0, row_bytes, 1, ExecutionBufferRepr::ACCESS_WRITE),
        ];
        let tower_seat = host.seat(tower, 0);
        let info = BindInfoRepr {
            struct_size: std::mem::size_of::<BindInfoRepr>(),
            constraint_profile: ProfileRefRepr::new(
                "decoder",
                1,
                ContentHashRepr::ZERO,
                ContentHashRepr::ZERO,
            )
            .expect("the decoder profile"),
            carries_exact_requirement: 0,
            security: tower_seat.security,
            allocations: SliceRepr::empty(),
        };
        encoder_runtime::bind(&mut held, executable, &info, &buffers).expect("bound");
        drop(held);
        let text = Self {
            tables: crate::plugin::tables(),
            executable,
            model,
            workspace,
            seat0: SeatContextRepr {
                model,
                workspace,
                ..tower_seat
            },
        };
        let bind = text.tables.model_execution_state.table.bind_model;
        status(bind.expect("bind_model")(executable, &text.seat(0))).expect("bound to the hybrid");
        for slot in 0..SEATS {
            let reserve = text.tables.model_execution_state.table.reserve_seat;
            let reservation = SeatReservationRepr {
                struct_size: 0,
                granted: 0,
                prompt_word: 0,
                blocks_wanted: 0,
                blocks_available: 0,
            };
            answered(reservation, |out| {
                reserve.expect("reserve_seat")(&text.seat(slot), WINDOW as u64, out)
            })
            .expect("reserved");
        }
        text
    }

    fn seat(&self, slot: u32) -> SeatContextRepr {
        SeatContextRepr { slot, ..self.seat0 }
    }

    fn attach(&self, tower: &SeatContextRepr) -> Result<(), Status> {
        let word = self.tables.tower_attachment.table.attach_tower;
        status(word.expect("attach_tower")(&self.seat(0), tower))
    }

    fn detach(&self) -> Result<(), Status> {
        let none = SeatContextRepr {
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            ..self.seat(0)
        };
        self.attach(&none)
    }

    fn truncate(&self, slot: u32, positions: u64) -> Result<u64, Status> {
        let word = self.tables.model_execution_state.table.truncate_seat;
        answered(0, |out| {
            word.expect("truncate_seat")(&self.seat(slot), positions, out)
        })
    }

    fn release(&self, slot: u32) -> Result<(), Status> {
        let word = self.tables.model_execution_state.table.release_seat;
        status(word.expect("release_seat")(&self.seat(slot)))
    }

    fn prefix(&self, slot: u32, handle: u64, positions: u64) -> PrefixContextRepr {
        let seat = self.seat(slot);
        PrefixContextRepr {
            struct_size: std::mem::size_of::<PrefixContextRepr>(),
            security: seat.security,
            device_incarnation: seat.device_incarnation,
            model: self.model,
            workspace: self.workspace,
            slot,
            reserved: 0,
            handle,
            positions,
            was_at: 0,
            at: 0,
        }
    }

    /// `prefill_rows` of `(slot, decides, first, tokens)` chunks; the deciding chunks' rows.
    fn prefill(&self, chunks: &[(u32, bool, usize, &[u32])]) -> Result<Vec<Vec<f32>>, Status> {
        let reprs: Vec<_> = chunks
            .iter()
            .map(|(slot, decides, first, tokens)| {
                PrefillChunkInput {
                    slot: *slot,
                    decides: *decides,
                    decode_row: false,
                    first_position: *first as u64,
                    tokens,
                    prompt_end: *first as u64 + tokens.len() as u64,
                }
                .repr()
            })
            .collect();
        let deciding = chunks.iter().filter(|chunk| chunk.1).count();
        let mut rows = vec![vec![0.0_f32; TINY.vocabulary]; deciding];
        let word = self.tables.batched_prefill.table.prefill_rows;
        {
            let destinations: Vec<MutSliceRepr<f32>> =
                rows.iter_mut().map(|row| MutSliceRepr::of(row)).collect();
            answered(0, |out| {
                word.expect("prefill_rows")(
                    self.executable,
                    &self.seat(0),
                    SliceRepr::of(&reprs),
                    if destinations.is_empty() {
                        SliceRepr::empty()
                    } else {
                        SliceRepr::of(&destinations)
                    },
                    out,
                )
            })?;
        }
        Ok(rows)
    }

    /// `step_rows` of one token on each `(slot, token, position)`.
    fn step(&self, steps: &[(u32, u32, usize)]) -> Result<Vec<Vec<f32>>, Status> {
        let steps: Vec<BatchedStepRepr> = steps
            .iter()
            .map(|(slot, token, position)| BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot: *slot,
                token: *token,
                position: *position as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; TINY.vocabulary]; steps.len()];
        let mut presence = vec![0_u8; steps.len()];
        let word = self.tables.model_step_rows.table.step_rows;
        {
            let destinations: Vec<MutSliceRepr<f32>> =
                rows.iter_mut().map(|row| MutSliceRepr::of(row)).collect();
            answered(0, |out| {
                word.expect("step_rows")(
                    self.executable,
                    &self.seat(0),
                    SliceRepr::of(&steps),
                    SliceRepr::of(&destinations),
                    MutSliceRepr::of(&mut presence),
                    out,
                )
            })?;
        }
        Ok(rows)
    }

    /// A whole prompt on `slot` from position zero in calls of at most `cut` tokens: the last row.
    fn prompt(&self, slot: u32, tokens: &[u32], cut: usize) -> Result<Vec<f32>, Status> {
        let mut first = 0;
        let mut last = None;
        for piece in tokens.chunks(cut) {
            let decides = first + piece.len() == tokens.len();
            let rows = self.prefill(&[(slot, decides, first, piece)])?;
            last = rows.into_iter().next();
            first += piece.len();
        }
        last.ok_or(Status::INVALID)
    }

    /// `STEPS` greedy single steps after `first` on `slot`: every row and every token fed.
    fn decode(&self, slot: u32, first: &[f32], at: usize) -> (Vec<Vec<f32>>, Vec<u32>) {
        let mut token = argmax(first);
        let (mut rows, mut tokens) = (Vec::new(), Vec::new());
        for step in 0..STEPS {
            tokens.push(token);
            let row = self
                .step(&[(slot, token, at + step)])
                .expect("a solo step")
                .remove(0);
            token = argmax(&row);
            rows.push(row);
        }
        (rows, tokens)
    }
}

/// A prompt run alone: its deciding row, the rows of its greedy steps and the tokens they fed.
type Solo = (Vec<f32>, Vec<Vec<f32>>, Vec<u32>);

/// The tiny tower, its rows as wide as the synthetic hybrid's hidden state, over `SEATS` seats.
fn tiny_tower(host: &mut Host) -> Resident {
    let path = std::env::temp_dir().join(format!(
        "tenta-cpu-hybrid-images-{}-tower.gguf",
        std::process::id()
    ));
    write_tiny_mmproj_rows(&path, TINY.hidden as u64);
    let made = tenta_serving::vision_artifact::vision_artifact_from_path(&path);
    let _ = std::fs::remove_file(&path);
    let (artifact, file) = made.expect("the tiny artifact");
    host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        64,
        SEATS,
        |write| artifact.for_each_chunk(&file, write),
    )
}

/// The three images: `(grid width, grid height, patches)` in patches before the 2 × 2 merge.
fn images() -> [(u16, u16, Vec<f32>); 3] {
    [
        // 4 x 3 rows: wider than tall
        (8, 6, synthetic_patches(8, 6, PATCH)),
        // 4 x 4 rows: square
        (8, 8, synthetic_patches(8, 8, PATCH)),
        // 2 x 4 rows: taller than wide
        (4, 8, synthetic_patches(4, 8, PATCH)),
    ]
}

/// **Three seats with images answer as they do alone** (ABI 38, ADR-0065, TF-P02-104 slice 4; the
/// port of the AMD backend's `three_seats_with_images_answer_as_they_do_alone`): the synthetic
/// hybrid and the tiny tower over three seats each, paired once (slot 0 of both), seat `s` reading
/// tower seat `s`. Seat 0 holds one wide image, seat 1 one square image, seat 2 a wide and a tall
/// image in two runs. Each prompt is run alone on seat 0 in one call and in five-token calls (every
/// image run cut), then all three are prefilled side by side in seven-token chunks of one call and
/// decoded together, seat 2 parked mid-decode and brought back: every row is its solo run's bits.
///
/// **Mutations caught:** a pad embedded as its token (the row equals the run without a tower), a
/// substituted row taken from another seat's tower seat or at another offset of a cut run, image
/// rows turned at their sequence index instead of their IMROPE ids or text after them without the
/// shift, a rope or image cursor lost in a park, a run opened twice when a call cuts it, a step
/// before every row is consumed, a window appended after a prompt began to read the region, a
/// detach over consumed rows, an empty tower seat answering pads.
#[test]
#[allow(clippy::too_many_lines)]
fn three_seats_with_images_answer_as_they_do_alone() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut host = Host::open();
    let tower = tiny_tower(&mut host);
    let text = Text::install(&host, &tower);
    let pad = TINY.vocabulary as u32 - 1;
    let mut rng = Rng(41);
    let mut words = |count: usize| -> Vec<u32> {
        (0..count)
            .map(|_| (rng.next() % u64::from(pad)) as u32)
            .collect()
    };
    let (prefix, middle, suffix) = (words(5), words(3), words(9));
    let images = images();
    let windows: [Vec<usize>; 3] = [vec![0], vec![1], vec![0, 2]];
    let prompts: Vec<Vec<u32>> = windows
        .iter()
        .map(|held| {
            let mut tokens = prefix.clone();
            for (index, image) in held.iter().enumerate() {
                if index > 0 {
                    tokens.extend_from_slice(&middle);
                }
                let (w, h, _) = &images[*image];
                tokens.extend(std::iter::repeat_n(
                    pad,
                    usize::from(*w) * usize::from(*h) / 4,
                ));
            }
            tokens.extend_from_slice(&suffix);
            tokens
        })
        .collect();
    let fill = |host: &mut Host, slot: u32, held: &[usize]| {
        host.adapter
            .drop_cross(&host.seat(&tower, slot))
            .expect("dropped");
        for image in held {
            let (w, h, patches) = &images[*image];
            host.encode(
                &tower,
                slot,
                &FeatureWindowInput::image(*w, *h, VALUES, patches),
            )
            .expect("the window");
        }
    };

    // ---- the pairing's refusals and a text prompt untouched -----------------------------------
    let tower_seat = host.seat(&tower, 0);
    let reversed = SeatContextRepr {
        model: text.model,
        workspace: text.workspace,
        ..tower_seat
    };
    assert_eq!(
        status(text
            .tables
            .tower_attachment
            .table
            .attach_tower
            .expect("a word")(&tower_seat, &reversed)),
        Err(Status::INVALID),
        "the roles reversed: the tower takes no image rows"
    );
    assert_eq!(
        text.attach(&SeatContextRepr {
            slot: 1,
            ..tower_seat
        }),
        Err(Status::INVALID),
        "slot zero of both"
    );
    // the pads of an unpaired model embed as their token: the row an image prompt must not answer
    fill(&mut host, 0, &windows[0]);
    let unpaired = text.prompt(0, &prompts[0], 64).expect("unpaired");
    // a text seat holding positions or a tower seat holding rows refuses the pairing; both empty,
    // it is answered, twice
    assert_eq!(text.attach(&tower_seat), Err(Status::INVALID));
    text.truncate(0, 0).expect("cut");
    assert_eq!(text.attach(&tower_seat), Err(Status::INVALID));
    host.adapter.drop_cross(&tower_seat).expect("dropped");
    text.attach(&tower_seat).expect("paired");
    text.attach(&tower_seat).expect("paired again");
    // a text prompt with no pad answers the engine's own bits on a paired model
    let plain: Vec<u32> = [&prefix[..], &suffix, &middle].concat();
    let (program, weights) = tiny_program();
    let mut alone = program.seat(WINDOW).expect("a seat");
    let mut row = vec![0.0_f32; TINY.vocabulary];
    program
        .step(&weights, &mut alone, &plain, 0, Some(&mut row))
        .expect("the engine");
    assert!(same_bits(&text.prompt(0, &plain, 4).expect("text"), &row));
    text.truncate(0, 0).expect("cut");

    // ---- each prompt alone on seat 0, whole and cut ------------------------------------------
    let mut solo: Vec<Solo> = Vec::new();
    for (index, prompt) in prompts.iter().enumerate() {
        // a seat cut to nothing took no row: its tower seat takes windows again
        text.truncate(0, 0).expect("cut");
        fill(&mut host, 0, &windows[index]);
        let whole = text
            .prompt(0, prompt, prompt.len())
            .expect("the solo prompt");
        let (rows, tokens) = text.decode(0, &whole, prompt.len());
        text.truncate(0, 0).expect("cut");
        let cut = text
            .prompt(0, prompt, 5)
            .expect("the prompt in five-token calls");
        assert!(
            same_bits(&cut, &whole),
            "prompt {index}: five-token calls cutting the image runs answer other bits"
        );
        let (cut_rows, cut_tokens) = text.decode(0, &cut, prompt.len());
        assert_eq!(cut_tokens, tokens);
        assert!(cut_rows.iter().zip(&rows).all(|(a, b)| same_bits(a, b)));
        println!("hybrid-images solo prompt={index} tokens={tokens:?}");
        solo.push((whole, rows, tokens));
    }
    assert!(
        !same_bits(&solo[0].0, &unpaired),
        "the image rows replaced the pads' embeddings"
    );

    // ---- the empty tower seat is refused ------------------------------------------------------
    for slot in 0..SEATS {
        text.truncate(slot, 0).expect("cut");
    }
    host.adapter
        .drop_cross(&host.seat(&tower, 1))
        .expect("dropped");
    assert_eq!(
        text.prompt(1, &prompts[1], 64).err(),
        Some(Status::INVALID),
        "pads and an empty tower seat"
    );

    // ---- all three at once -------------------------------------------------------------------
    for slot in 0..SEATS {
        text.truncate(slot, 0).expect("cut");
        fill(&mut host, slot, &windows[slot as usize]);
    }
    let mut firsts: Vec<Option<Vec<f32>>> = vec![None; 3];
    let mut done = [0_usize; 3];
    while (0..3).any(|s| done[s] < prompts[s].len()) {
        let chunks: Vec<(u32, bool, usize, &[u32])> = (0..3)
            .filter(|s| done[*s] < prompts[*s].len())
            .map(|s| {
                let end = (done[s] + 7).min(prompts[s].len());
                (
                    s as u32,
                    end == prompts[s].len(),
                    done[s],
                    &prompts[s][done[s]..end],
                )
            })
            .collect();
        let rows = text
            .prefill(&chunks)
            .expect("three seats' chunks in one call");
        let mut rows = rows.into_iter();
        for (slot, decides, first, tokens) in &chunks {
            if *decides {
                firsts[*slot as usize] = rows.next();
            }
            done[*slot as usize] = first + tokens.len();
        }
    }
    for s in 0..3 {
        assert!(
            same_bits(firsts[s].as_deref().expect("a row"), &solo[s].0),
            "seat {s}: the deciding row is not its solo run's"
        );
    }
    // a window appended to a region a prompt read is busy
    assert_eq!(
        host.encode(
            &tower,
            0,
            &FeatureWindowInput::image(8, 6, VALUES, &images[0].2)
        ),
        Err(Status::BUSY)
    );
    // decoded together; seat 2 parked after three steps and brought back
    let park = text
        .tables
        .model_execution_state
        .table
        .park_prefix
        .expect("park_prefix");
    let unpark = text
        .tables
        .model_execution_state
        .table
        .unpark_prefix
        .expect("unpark_prefix");
    let budget = text
        .tables
        .serving_support
        .table
        .set_prefix_store_budget
        .expect("set_prefix_store_budget");
    status(budget(&text.seat(0), 1 << 30)).expect("a budget");
    for step in 0..STEPS {
        if step == 3 {
            let at = (prompts[2].len() + step) as u64;
            let handle = text.prefix(2, 9, at);
            assert_eq!(answered(0, |out| park(&handle, out)), Ok(1), "parked");
            text.release(2).expect("released");
            assert_eq!(
                answered(0, |out| unpark(&handle, out)),
                Ok(at),
                "brought back"
            );
        }
        let steps: Vec<(u32, u32, usize)> = (0..3)
            .map(|s| (s as u32, solo[s].2[step], prompts[s].len() + step))
            .collect();
        let rows = text.step(&steps).expect("a batched decode");
        for s in 0..3 {
            assert!(
                same_bits(&rows[s], &solo[s].1[step]),
                "seat {s}, step {step}: the batched row is not its solo run's"
            );
        }
    }

    // the standing pairing is refused again while its seats hold positions (attach-busy)
    assert_eq!(text.attach(&tower_seat), Err(Status::INVALID));

    // ---- a step before every row is consumed, and a detach over consumed rows ---------------
    text.truncate(0, 0).expect("cut");
    let inside = prefix.len() + 4;
    text.prefill(&[(0, false, 0, &prompts[0][..inside])])
        .expect("a call ending inside the image run");
    assert_eq!(
        text.step(&[(0, 1, inside)]).err(),
        Some(Status::INVALID),
        "speech-rows-unconsumed"
    );
    assert_eq!(
        text.prefill(&[(0, false, inside, &[1, pad])]).err(),
        Some(Status::INVALID),
        "a run broken by another token"
    );
    assert_eq!(text.detach(), Err(Status::INVALID), "attach-busy");
    for slot in 0..SEATS {
        text.truncate(slot, 0).expect("cut");
    }
    text.detach().expect("detached");
    text.detach().expect("detached again");
    drop(host);
    host::reset();
}

/// **The IMROPE angles against their f64 definition** on a synthetic sequence of image runs (a
/// wide, a square, a tall, a single-row and a single-column grid): for every row and every pair of
/// a 64-wide rotary, the cosine and sine are `cos`/`sin` of the pair's stream id times
/// `1e7^(−2j/64)` within one `f32` rounding; a text row's angles are the plain rotary's bits at its
/// rotary position; and a head turned by them is the f64 rotation within the rounding of two
/// products and a sum.
///
/// **Mutation caught:** a pair turned at the wrong stream (`row` for `col`, a `t` pair past the
/// sections turned at a section's id), an image row's `p0` without the shift of the runs before it.
#[test]
fn imrope_angles_are_their_f64_definition() {
    let runs = [
        ImageRun {
            first: 4,
            nx: 6,
            ny: 4,
        },
        ImageRun {
            first: 31,
            nx: 5,
            ny: 5,
        },
        ImageRun {
            first: 60,
            nx: 3,
            ny: 7,
        },
        ImageRun {
            first: 90,
            nx: 9,
            ny: 1,
        },
        ImageRun {
            first: 101,
            nx: 1,
            ny: 8,
        },
    ];
    let rope = SeatRope::default().extended(&runs, 0).expect("admitted");
    let (rotary, base) = (64_usize, 10_000_000.0_f32);
    assert_eq!(IMROPE_SECTIONS.iter().sum::<u32>() as usize, rotary / 2);
    let frequencies = half_frequencies(rotary, base);
    let mut angles = vec![0.0_f32; rotary];
    let mut plain = vec![0.0_f32; rotary];
    let mut image_rows = 0;
    let mut stir = Rng(7);
    for index in 0..140 {
        let ids = position_ids(rope.runs(), index);
        imrope_angles(&frequencies, ids, &mut angles);
        // the angles the engine's pass takes for the row are these, bit for bit
        let mut engine = vec![0.0_f32; rotary];
        row_angles(&frequencies, rope.runs(), index, &mut engine);
        assert!(
            same_bits(&engine, &angles),
            "row {index}: the pass's angles"
        );
        let image = ids[0] != ids[1] || ids[1] != ids[2];
        if image {
            image_rows += 1;
        } else {
            // a text row: the plain rotary's bits at its rotary position
            let mut seat = vec![0.0_f32; rotary];
            let half = rotary / 2;
            for (pair, frequency) in frequencies.iter().enumerate() {
                let angle = ids[0] as f64 * frequency;
                seat[pair] = tenta_numerics::tenta_cos(angle) as f32;
                seat[half + pair] = tenta_numerics::tenta_sin(angle) as f32;
            }
            plain.copy_from_slice(&seat);
            assert!(same_bits(&angles, &plain), "text row {index}");
            if index >= 109 {
                // text after every run turns at its index plus the rope's delta
                rotary_angles(
                    &frequencies,
                    (index as i64 + i64::from(rope.delta())) as usize,
                    &mut plain,
                );
                assert!(
                    same_bits(&angles, &plain),
                    "text row {index} after the runs"
                );
            }
        }
        for pair in 0..rotary / 2 {
            let position = ids[imrope_stream(pair)] as f64;
            let frequency = f64::from(base).powf(-2.0 * pair as f64 / rotary as f64);
            let angle = position * frequency;
            let (cosine, sine) = (
                f64::from(angles[pair]),
                f64::from(angles[rotary / 2 + pair]),
            );
            assert!(
                (cosine - angle.cos()).abs() <= 1.2e-7 && (sine - angle.sin()).abs() <= 1.2e-7,
                "row {index} pair {pair}: ({cosine}, {sine}) against ({}, {})",
                angle.cos(),
                angle.sin()
            );
        }
        // a head of 128 turned by the angles against the f64 rotation; past the rotary untouched
        let head: Vec<f32> = (0..128)
            .map(|_| (stir.next() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let mut turned = head.clone();
        rotate_halves(&mut turned, &angles);
        for pair in 0..rotary / 2 {
            let angle = ids[imrope_stream(pair)] as f64
                * f64::from(base).powf(-2.0 * pair as f64 / rotary as f64);
            let (x0, x1) = (f64::from(head[pair]), f64::from(head[pair + rotary / 2]));
            let want = [
                x0 * angle.cos() - x1 * angle.sin(),
                x0 * angle.sin() + x1 * angle.cos(),
            ];
            let bound = (x0.abs() + x1.abs()) * 4e-7 + 1e-7;
            for (k, want) in want.into_iter().enumerate() {
                let got = f64::from(turned[pair + k * rotary / 2]);
                assert!(
                    (got - want).abs() <= bound,
                    "row {index} pair {pair}: {got} against {want}"
                );
            }
        }
        assert!(same_bits(&turned[rotary..], &head[rotary..]));
    }
    // every image row but each run's first, whose three ids are equal
    assert_eq!(image_rows, 24 + 25 + 21 + 9 + 8 - 5);
}

/// **The real Qwen3.5 files reading image rows** (run by hand, release build). Two cells:
///
/// - **Qwen3.5-0.8B and 4B** (`qwen35-hybrid`) with the tiny tower written at the text model's
///   hidden width: no mmproj of their own is on this machine, and the only one (Qwen 3.8 27B's,
///   5,120 wide) is refused by name (`tower-mismatch`). The pairing's conformance check, a 32 × 32
///   patch window (256 rows) substituted into a chat prompt whose row is the same bits whole and cut
///   into seven-token calls, a greedy continuation, and the prefill speed with the image beside a
///   text-only prompt of the same length. The tower's rows are synthetic, so the words are not an
///   answer about anything.
/// - **Qwen 3.8 27B** with its BF16 mmproj answering about the reference image (128 × 96, 12 rows):
///   it needs the stock `Q4_K_M` file (16,810,714,336 bytes, frozen profile
///   `Qwen3827BStockQ4Km`, admitted as `qwen35-hybrid`); the mixed-recipe file on this machine
///   (`qwen38-27b-Q4_K_M.gguf`, profile `amd-qwen38-mixed`) is not a profile the CPU loads.
mod real {
    use super::{argmax, same_bits};
    use crate::host;
    use crate::hybrid_load_tests::{model_path, snapshot_repr};
    use crate::hybrid_step_tests::real::{LARGE, SMALL};
    use crate::vision_resident::tests::{Host, Resident, evidence, floats, path};
    use crate::vision_tiny_mmproj::{synthetic_patches, write_tiny_mmproj_rows};
    use std::time::Instant;
    use tenta_device::plugin::conformance::{self, CheckOutcome};
    use tenta_device::plugin::hosting::TrustedModelTransport;
    use tenta_device::plugin::repr::{
        BatchedStepRepr, FeatureWindowInput, ModelHandle, PrefillChunkInput, SeatContextRepr,
        WorkspaceHandle,
    };
    use tenta_device::plugin::status::Status;
    use tenta_schedule::image_rows::QWEN35_IMAGE_PAD_TOKEN as PAD;
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::ports::{PromptEncoder, PromptText};
    use tenta_serving::producer::ManifestProducer;

    /// A text model loaded through the words over one seat of `positions`, with its admission.
    fn load_text(
        host: &mut Host,
        (variable, file): (&str, &str),
        positions: u64,
    ) -> (Resident, std::rc::Rc<AdmittedModel>, usize) {
        let path = model_path(variable, file);
        let mut original = ModelAdmissionBody::prepare();
        assert!(AdmittedModel::admit(&mut original, &path), "admitted");
        let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
        let snapshot = snapshot_repr(&model.snapshot().expect("a snapshot"));
        let vocabulary = snapshot.shape.vocabulary as usize;
        let schema = tenta_plan::BindingSchema::seal(
            tenta_plan::BindingSchemaId::new("decode-v1").expect("an id"),
            tenta_plan::BindingSchemaVersion::new(1),
            Vec::new(),
            Vec::new(),
        )
        .expect("a schema");
        let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
        let text = host.load(produced.manifest(), &snapshot, positions, 1, |write| {
            produced
                .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                    write(chunk.component, chunk.offset, chunk.bytes, chunk.hash)
                        .map_err(|error| format!("{error:?}"))?;
                    Ok(())
                })
                .expect("every chunk written");
            Ok(())
        });
        (text, model, vocabulary)
    }

    /// A tower loaded from the mmproj at `path` over one seat of windows of up to `patches`.
    fn load_tower(host: &mut Host, path: &std::path::Path, patches: u64) -> Resident {
        let (artifact, file) = tenta_serving::vision_artifact::vision_artifact_from_path(path)
            .expect("the mmproj artifact");
        host.load(
            &artifact.manifest,
            &artifact.load_snapshot().expect("the snapshot"),
            patches,
            1,
            |write| artifact.for_each_chunk(&file, write),
        )
    }

    fn prefill(
        host: &mut Host,
        text: &Resident,
        first: usize,
        tokens: &[u32],
        decides: bool,
        vocabulary: usize,
    ) -> Option<Vec<f32>> {
        let seat = host.seat(text, 0);
        let chunk = PrefillChunkInput {
            slot: 0,
            decides,
            decode_row: false,
            first_position: first as u64,
            tokens,
            prompt_end: first as u64 + tokens.len() as u64,
        };
        let mut row = vec![0.0_f32; vocabulary];
        let mut rows: Vec<&mut [f32]> = if decides {
            vec![row.as_mut_slice()]
        } else {
            Vec::new()
        };
        host.adapter
            .prefill_rows(text.executable, &seat, &[chunk], &mut rows)
            .expect("a prefill call");
        decides.then_some(row)
    }

    /// A whole prompt from position zero on a seat cut to nothing, in calls of at most `cut`
    /// tokens: the last row and the seconds it took.
    fn prompt(
        host: &mut Host,
        text: &Resident,
        tokens: &[u32],
        cut: usize,
        vocabulary: usize,
    ) -> (Vec<f32>, f64) {
        let seat = host.seat(text, 0);
        host.adapter.truncate_seat(&seat, 0).expect("cut");
        let began = Instant::now();
        let mut first = 0;
        let mut last = None;
        for piece in tokens.chunks(cut) {
            let decides = first + piece.len() == tokens.len();
            last = prefill(host, text, first, piece, decides, vocabulary);
            first += piece.len();
        }
        (
            last.expect("the deciding row"),
            began.elapsed().as_secs_f64(),
        )
    }

    /// Greedy steps after `row` until `stop` or `most` tokens: the tokens and the seconds.
    fn answer(
        host: &mut Host,
        text: &Resident,
        row: &[f32],
        at: usize,
        stop: u32,
        most: usize,
    ) -> (Vec<u32>, f64) {
        let seat = host.seat(text, 0);
        let mut tokens = vec![argmax(row)];
        let began = Instant::now();
        while tokens.len() < most && *tokens.last().expect("a token") != stop {
            let step = BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot: 0,
                token: *tokens.last().expect("a token"),
                position: (at + tokens.len() - 1) as u64,
            };
            let mut next = vec![0.0_f32; row.len()];
            let mut presence = [0_u8; 1];
            host.adapter
                .step_rows(
                    text.executable,
                    &seat,
                    &[step],
                    &mut [next.as_mut_slice()],
                    &mut presence,
                )
                .expect("a step");
            tokens.push(argmax(&next));
        }
        (tokens, began.elapsed().as_secs_f64())
    }

    fn spelled(model: &AdmittedModel, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens
            .iter()
            .flat_map(|token| model.token_bytes(*token).expect("bytes"))
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The pairing's conformance check on `text` and `tower`, then the pairing itself.
    fn pair(host: &mut Host, text: &Resident, tower: &Resident, vocabulary: usize) {
        let (text_seat, tower_seat) = (host.seat(text, 0), host.seat(tower, 0));
        let expected = crate::matrix::CpuWorld::fixed().expected_predicates();
        assert_eq!(
            conformance::tower_attachment_check(
                &mut host.adapter,
                text.executable,
                &text_seat,
                &tower_seat,
                vocabulary,
                expected,
            ),
            CheckOutcome::Held,
            "the ABI's own check of the pairing's rules"
        );
        host.adapter
            .attach_tower(&text_seat, &tower_seat)
            .expect("paired");
    }

    /// **A small Qwen3.5 reading 256 image rows** from the tiny tower written at its hidden width.
    fn small_model_reads_image_rows(file: (&str, &str)) {
        let _lock = host::plugin_lock();
        host::reset();
        let mut host = Host::open();
        let (text, model, vocabulary) = load_text(&mut host, file, 2048);
        let hidden = {
            let backend = crate::executor::backend();
            let load = backend.residents().models[&text.model.0.raw];
            backend.residents().loads[&load]
                .hybrid
                .as_ref()
                .expect("a hybrid")
                .widths
                .hidden
        };
        // the only real mmproj here is the 27B's: 5,120 wide, refused by name
        let mmproj = path(
            "TENTA_MMPROJ_BF16",
            tenta_test_models::path("mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf"),
        );
        if mmproj.is_file() {
            let wide = load_tower(&mut host, &mmproj, 64);
            assert_eq!(
                host.adapter
                    .attach_tower(&host.seat(&text, 0), &host.seat(&wide, 0))
                    .map_err(|refusal| refusal.status()),
                Err(Status::INVALID),
                "tower-mismatch: 5,120-wide rows on a {hidden}-wide text model"
            );
            println!(
                "qwen35-cpu-image the 27B mmproj on {}: refused (tower-mismatch)",
                file.1
            );
        }
        let written = std::env::temp_dir().join(format!(
            "tenta-cpu-hybrid-images-real-{}.gguf",
            std::process::id()
        ));
        write_tiny_mmproj_rows(&written, hidden as u64);
        let tower = load_tower(&mut host, &written, 1024);
        let _ = std::fs::remove_file(&written);
        pair(&mut host, &text, &tower, vocabulary);
        let encoder = model.encoder_without_framing().expect("an encoder");
        let encode = |text: &str| encoder.encode(&PromptText::markup(text)).expect("encoded");
        assert_eq!(
            encode("<|image_pad|>"),
            vec![PAD],
            "the tokenizer's placeholder"
        );
        let mut tokens = encode("<|im_start|>user\n<|vision_start|>");
        tokens.extend(std::iter::repeat_n(PAD, 256));
        tokens.extend(encode(
            "<|vision_end|>Describe this picture in a few sentences: the shapes, their colours, \
             and what stands behind them.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        ));
        let patches = synthetic_patches(32, 32, 4);
        let began = Instant::now();
        assert_eq!(
            host.encode(&tower, 0, &FeatureWindowInput::image(32, 32, 48, &patches)),
            Ok(256)
        );
        let tower_ms = began.elapsed().as_secs_f64() * 1e3;
        let (whole, image_s) = prompt(&mut host, &text, &tokens, tokens.len(), vocabulary);
        let (cut, _) = prompt(&mut host, &text, &tokens, 7, vocabulary);
        assert!(
            same_bits(&whole, &cut),
            "seven-token calls cutting the image run"
        );
        let stop = encode("<|im_end|>")[0];
        let (said, decode_s) = answer(&mut host, &text, &cut, tokens.len(), stop, 32);
        // a text-only prompt of the same length on the same seat, the tower detached
        host.adapter
            .truncate_seat(&host.seat(&text, 0), 0)
            .expect("cut");
        host.adapter
            .attach_tower(
                &host.seat(&text, 0),
                &SeatContextRepr {
                    model: ModelHandle::NULL,
                    workspace: WorkspaceHandle::NULL,
                    ..host.seat(&tower, 0)
                },
            )
            .expect("detached");
        let filler = encode(
            "<|im_start|>user\nDescribe a red circle and a green square on a colourful \
             checkerboard, in a few sentences.<|im_end|>\n<|im_start|>assistant\n",
        );
        let plain: Vec<u32> = filler.iter().copied().cycle().take(tokens.len()).collect();
        let (_, text_s) = prompt(&mut host, &text, &plain, plain.len(), vocabulary);
        println!(
            "qwen35-cpu-image {} tower={tower_ms:.1} ms (32x32 patches, 256 rows, tiny tower) \
             prefill-with-image={:.1} tok/s ({} tokens, 256 image rows) text-only-prefill={:.1} \
             tok/s decode={:.1} tok/s ({} tokens)",
            file.1,
            tokens.len() as f64 / image_s,
            tokens.len(),
            plain.len() as f64 / text_s,
            (said.len() - 1) as f64 / decode_s,
            said.len() - 1,
        );
        println!(
            "--- continuation over synthetic rows ---\n{}\n",
            spelled(&model, &said)
        );
        drop(host);
        host::reset();
    }

    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B) and the 27B mmproj if present; release build"]
    fn qwen35_0_8b_reads_image_rows() {
        small_model_reads_image_rows(SMALL);
    }

    #[test]
    #[ignore = "reads Qwen3.5-4B (TENTA_QWEN35_4B) and the 27B mmproj if present; release build"]
    fn qwen35_4b_reads_image_rows() {
        small_model_reads_image_rows(LARGE);
    }

    /// **Qwen 3.8 27B answering about the reference image** with its BF16 mmproj.
    #[test]
    #[ignore = "needs the stock Qwen 3.8 27B Q4_K_M (TENTA_QWEN38_STOCK, profile qwen35-hybrid) and \
                its 931 MB BF16 mmproj; release build"]
    fn qwen38_27b_answers_about_an_image_on_the_cpu() {
        let _lock = host::plugin_lock();
        host::reset();
        let mmproj = path(
            "TENTA_MMPROJ_BF16",
            tenta_test_models::path("mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf"),
        );
        let mut host = Host::open();
        let began = Instant::now();
        let tower = load_tower(&mut host, &mmproj, 1024);
        let (text, model, vocabulary) = load_text(
            &mut host,
            ("TENTA_QWEN38_STOCK", "qwen38-27b-stock-Q4_K_M.gguf"),
            1024,
        );
        println!(
            "qwen38-cpu-image load={:.1} s (text model and tower)",
            began.elapsed().as_secs_f64()
        );
        pair(&mut host, &text, &tower, vocabulary);
        let encoder = model.encoder_without_framing().expect("an encoder");
        let encode = |text: &str| encoder.encode(&PromptText::markup(text)).expect("encoded");
        assert_eq!(
            encode("<|image_pad|>"),
            vec![PAD],
            "the tokenizer's placeholder"
        );
        let mut tokens = encode("<|im_start|>user\n<|vision_start|>");
        tokens.extend(std::iter::repeat_n(PAD, 12));
        tokens.extend(encode(
            "<|vision_end|>Describe this image in two sentences: what shapes do you see, in which \
             colours, and what is behind them?<|im_end|>\n<|im_start|>assistant\n<think>\n\n\
             </think>\n\n",
        ));
        let patches = floats(&evidence("patches-128x96.f32"));
        let began = Instant::now();
        assert_eq!(
            host.encode(&tower, 0, &FeatureWindowInput::image(8, 6, 768, &patches)),
            Ok(12)
        );
        let tower_ms = began.elapsed().as_secs_f64() * 1e3;
        let (whole, image_s) = prompt(&mut host, &text, &tokens, tokens.len(), vocabulary);
        let (cut, _) = prompt(&mut host, &text, &tokens, 7, vocabulary);
        assert!(same_bits(&whole, &cut), "cut inside the image run");
        let stop = encode("<|im_end|>")[0];
        let (said, decode_s) = answer(&mut host, &text, &cut, tokens.len(), stop, 48);
        println!(
            "qwen38-cpu-image tower={tower_ms:.1} ms (8x6 patches, 12 rows) prefill-with-image={:.1} \
             tok/s ({} tokens) decode={:.2} tok/s ({} tokens)",
            tokens.len() as f64 / image_s,
            tokens.len(),
            (said.len() - 1) as f64 / decode_s,
            said.len() - 1,
        );
        println!("--- answer ---\n{}\n", spelled(&model, &said));
        drop(host);
        host::reset();
    }
}

/// **An image prompt's rows are a function of the prompt and the rows alone** (TF-P02-104 slice 4):
/// in the engine itself, a prompt holding a wide and a tall image run answers the same deciding row
/// and the same next rows whole, cut into chunks of 3, 7 and 64 tokens (every run cut), on one
/// participant and on every participant, and at the scalar and AVX2 levels where the machine runs
/// them beside its own. The tower rows are random values standing where a tower seat's lie.
///
/// **Mutation caught:** a pass whose substitution or IMROPE ids depend on where the chunk starts
/// (a run's rows offset by the call, `p0` taken from the chunk), a rotary angle computed from the
/// pass row instead of the sequence index, a lane order that follows the thread count.
#[test]
fn image_rows_answer_alike_at_every_cut_thread_count_and_level() {
    use crate::hybrid_step::{RunImages, SeatRun, StepOptions};
    use tenta_cpu_simd::{Isa, SimdLevel};
    use tenta_schedule::image_rows::{ImageCursor, WindowGrid, plan_call};
    let (program, weights) = tiny_program();
    let pad = TINY.vocabulary as u32 - 1;
    let windows = [WindowGrid { nx: 4, ny: 3 }, WindowGrid { nx: 2, ny: 4 }];
    let mut rng = Rng(77);
    let region: Vec<f32> = (0..20 * TINY.hidden)
        .map(|_| (rng.next() % 2001) as f32 / 1000.0 - 1.0)
        .collect();
    let mut words = |count: usize| -> Vec<u32> {
        (0..count)
            .map(|_| (rng.next() % u64::from(pad)) as u32)
            .collect()
    };
    let prompt: Vec<u32> = [words(6), vec![pad; 12], words(4), vec![pad; 8], words(11)].concat();
    let continuation = words(3);
    let detected = StepOptions::configured();
    let mut runs = vec![
        (prompt.len(), detected),
        (3, detected),
        (
            7,
            StepOptions {
                participants: 1,
                ..detected
            },
        ),
        (64, detected),
    ];
    for level in [SimdLevel::Scalar, SimdLevel::Avx2] {
        if let Some(isa) = Isa::detect().restricted_to(level)
            && isa.level() != detected.isa.level()
        {
            runs.push((prompt.len(), StepOptions { isa, ..detected }));
            runs.push((
                3,
                StepOptions {
                    isa,
                    participants: 1,
                    ..StepOptions::configured()
                },
            ));
        }
    }
    let mut answers: Vec<Vec<Vec<f32>>> = Vec::new();
    for (cut, options) in &runs {
        let mut seat = program.seat(WINDOW).expect("a seat");
        let mut row = vec![0.0_f32; TINY.vocabulary];
        let mut first = 0;
        while first < prompt.len() {
            let tokens = &prompt[first..(first + cut).min(prompt.len())];
            let held = if first == 0 {
                ImageCursor::default()
            } else {
                seat.images
            };
            let plan = plan_call(tokens, pad, first, held, &windows).expect("admitted");
            let decides = first + tokens.len() == prompt.len();
            let mut one = [SeatRun {
                seat: &mut seat,
                tokens,
                first,
                logits: decides.then_some(&mut row[..]),
                images: Some(RunImages {
                    opened: &plan.runs,
                    segments: &plan.segments,
                    region: &region,
                    after: plan.after,
                }),
            }];
            program
                .step_runs(*options, &weights, &mut one)
                .expect("a chunk");
            first += tokens.len();
        }
        assert_eq!(seat.images.consumed, 20);
        assert_eq!(seat.rope.delta(), (4 - 12) + (4 - 8));
        let mut rows = vec![row.clone()];
        for (index, token) in continuation.iter().enumerate() {
            let mut one = [SeatRun {
                seat: &mut seat,
                tokens: std::slice::from_ref(token),
                first: prompt.len() + index,
                logits: Some(&mut row[..]),
                images: None,
            }];
            program
                .step_runs(*options, &weights, &mut one)
                .expect("a step");
            rows.push(row.clone());
        }
        answers.push(rows);
    }
    for ((cut, options), rows) in runs.iter().zip(&answers) {
        for (step, (got, want)) in rows.iter().zip(&answers[0]).enumerate() {
            assert!(
                same_bits(got, want),
                "cut {cut}, {options:?}, row {step}: not the whole prompt's bits"
            );
        }
    }
    println!("hybrid-images invariance runs={}", runs.len());
}
