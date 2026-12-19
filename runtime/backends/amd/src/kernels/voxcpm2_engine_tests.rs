// =============================================================================
// File: voxcpm2_engine_tests.rs
// Description: AMD's VoxCPM2 program on the dense engine, over the Q8_0 and the Q4_K releases, against the CPU oracle on the Polish station sentence (first patch's latents and samples; the patches to the stop printed, a trajectory's), a row's patch the same bits alone and in rounds of 2, 5 and 8, a packed prompt each seat's own, a seat released and prefilled again speaking a cold seat's bits, a reference encoded as the oracle encodes it, and the round's time. Opens /dev/kfd and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib voxcpm2_engine -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **Ignored, and loud when an input is missing.** `voxcpm2/voxcpm2-q8_0.gguf` and `voxcpm2/voxcpm2-q4_k.gguf` are the
//! catalogue's pinned releases (the engine downloads them; a `voxcpm2_q4k_engine` test reads the second), `voxcpm2/reference/cpu-float32/text.pl03-station.s1234.json` upstream's dump on the CPU.

use std::cell::Cell;
use std::path::Path;
use std::time::Instant;

use crate::kernels::chunk::{CacheExtent, KvPoolSize, NativePrefillEngine, Seat, WeightsOnCard};
use crate::kernels::voxcpm2::{VoxPatch, VoxRow};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::vox_resident_metadata;
use tenta_model_formats::GgufMetadata;
use tenta_tts::voxcpm2::flow;
use tenta_tts::voxcpm2::layout::{SpeechPrompt, Voice};
use tenta_voxcpm2::oracle::{FlowRequest, Oracle};
use tenta_voxcpm2::reference::{ReferenceCase, error};
use tenta_voxcpm2::resident::ResidentArena;
use tenta_voxcpm2::served::{VoxRequest, frame_major};
use tenta_voxcpm2::shape::VoxShape;
use tenta_voxcpm2::weights::GgufTensors;

thread_local! {
    /// **The release a test's thread reads**: the `Q8_0` file, unless a `Q4_K` test ([`on_q4k`]) names the other.
    static RELEASE: Cell<&'static str> = const { Cell::new("voxcpm2/voxcpm2-q8_0.gguf") };
}

fn release() -> &'static Path {
    Path::new(tenta_test_models::cached(RELEASE.get()))
}

/// **`test` over the `Q4_K` release** (`voxcpm2/voxcpm2-q4_k.gguf`, the catalogue's `voxcpm2-q4_k`; ADR-0071 amendment of
/// 2026-12-18): its products the `Q4_K` step's own tiles (`product::q4k_step_product`), its token table gathered by
/// `EmbedGatherQ4`, every bar the `Q8_0` release's.
fn on_q4k(test: fn()) {
    RELEASE.set("voxcpm2/voxcpm2-q4_k.gguf");
    test();
}

fn station() -> ReferenceCase {
    ReferenceCase::read(Path::new(tenta_test_models::path(
        "voxcpm2/reference/cpu-float32/text.pl03-station.s1234.json",
    )))
    .expect("upstream's dump of the station sentence")
}

/// **The engine as a served load cuts it**: the release's resident metadata (its VoxCPM2 block and the arena builder's
/// sources), the arena written through the load's own word in 16 MiB chunks, the program made at the seal; `seats`
/// seats of the model's whole window, a whole pool.
fn engine(seats: usize) -> (VoxShape, NativePrefillEngine) {
    let (shape, _, engine) = engine_over(seats, KvPoolSize::Whole);
    (shape, engine)
}

/// [`engine`] over a pool of `pool`, its resident metadata beside it.
fn engine_over(
    seats: usize,
    pool: KvPoolSize,
) -> (
    VoxShape,
    tenta_execution_artifact::ResidentMetadata,
    NativePrefillEngine,
) {
    let mut file = GgufTensors::open(release()).expect("the release");
    let shape = VoxShape::of_tensors(&mut file).expect("its shape");
    let hash = ContentHash::new(
        SchemaId::new("voxcpm2-resident-plane", 1).expect("a schema"),
        [0; 32],
    );
    let sources = ResidentArena::plan(file.header().tensors(), file.data_offset(), &hash, |_| {
        Ok(hash.clone())
    })
    .expect("its plan")
    .into_iter()
    .map(|planned| planned.record)
    .collect();
    let metadata = vox_resident_metadata(shape.metadata_block().expect("its block"), hash, sources)
        .expect("its metadata");
    let arena = ResidentArena::of_gguf(&mut file).expect("its arena");
    let started = Instant::now();
    let mut engine = NativePrefillEngine::with_voxcpm2(
        metadata.clone(),
        CacheExtent {
            regions: seats,
            positions: shape.max_length,
            pool,
        },
        WeightsOnCard::Fit,
        0,
        None,
        None,
    )
    .expect("the engine's cut");
    for (at, chunk) in arena.bytes.chunks(16 << 20).enumerate() {
        engine
            .load_weights((at * (16 << 20)) as u64, chunk)
            .expect("a chunk written");
    }
    engine.make_vox_resident().expect("the program made");
    eprintln!("engine built in {:.2} s", started.elapsed().as_secs_f64());
    (shape, metadata, engine)
}

/// A patch's noise, frame-major (the oracle draws it channel-major, upstream's `(latent, frames)`).
fn noise(shape: &VoxShape, seed: u64, patch: u32) -> Vec<f32> {
    let (latent, frames) = (shape.latent_width, shape.patch_frames);
    let mut channel_major = vec![0.0; latent * frames];
    flow::patch_noise(seed, patch, &mut channel_major);
    frame_major(&channel_major, latent, frames).expect("a patch's noise")
}

/// The station sentence's request: its prompt, the default flow, at most `max_patches` patches, guided by `cfg`.
fn request(shape: &VoxShape, ids: &[u32], cfg: f32, max_patches: u32) -> VoxRequest {
    VoxRequest {
        prompt: SpeechPrompt::build(ids, &Voice::None, shape.special, shape.patch_values()),
        walk: flow::schedule(flow::DEFAULT_STEPS),
        cfg,
        min_patches: flow::DEFAULT_MIN_PATCHES,
        max_patches,
    }
}

/// **Seats `requests` name, prefilled in one call** (the plugin's order: a record taken, the prompt and a quantum of
/// patches promised, then the call), each seat released first.
fn prefill(engine: &mut NativePrefillEngine, requests: &[(usize, &VoxRequest)]) {
    for &(seat, request) in requests {
        engine.vox_release(seat).expect("released");
        engine
            .truncate_sequence(Seat::admitted(seat), 0)
            .expect("its blocks back");
        engine
            .vox_admit_prompt(seat, request)
            .expect("a prompt the program takes");
        engine.vox_take_record(seat).expect("its record");
        let promise = tenta_pool_runtime::speech_seats::speech_promise(
            request.prompt.positions.len(),
            0,
            request.max_patches as usize,
        );
        assert_eq!(
            engine
                .reserve_sequence(Seat::admitted(seat), promise)
                .expect("a promise"),
            None,
            "a whole pool promises every seat"
        );
    }
    engine.vox_prefill(requests).expect("the prompts' passes");
}

/// One round of `rows` (seat, seed, patch), each seat topped up to its next promise first.
fn round(
    engine: &mut NativePrefillEngine,
    shape: &VoxShape,
    rows: &[(usize, u64, u32)],
) -> Vec<VoxPatch> {
    let noises: Vec<Vec<f32>> = rows
        .iter()
        .map(|&(_, seed, patch)| noise(shape, seed, patch))
        .collect();
    for &(seat, _, patch) in rows {
        let standing = engine.vox_seat(seat).expect("a speaking seat");
        assert_eq!(standing.patch, patch, "seat {seat}");
        let promise = standing.next_promise();
        assert_eq!(
            engine
                .reserve_sequence(Seat::admitted(seat), promise)
                .expect("a promise"),
            None
        );
    }
    let calls: Vec<VoxRow<'_>> = rows
        .iter()
        .zip(&noises)
        .map(|(&(seat, _, _), noise)| VoxRow { seat, noise })
        .collect();
    engine.vox_round(&calls).expect("a round")
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// **The station sentence as the oracle speaks it**: the first patch's latents within `3e-2` and its samples within
/// `5e-2` of the CPU oracle's. The patches to the stop are printed beside the oracle's and never asserted: a chaotic
/// sampler's trajectory, compared across devices as text is (coordinator, 2026-12-19, the ADR-0071 `Q4_K` note's
/// lever section). Every bit-exact tile of the shared bound leaves the oracle's trajectory somewhere; the served
/// read-back and its durations against `Q8_0`'s are the gate on where it goes.
#[test]
#[ignore = "opens /dev/kfd and reads the voxcpm2 release and upstream's dump"]
fn voxcpm2_engine_follows_the_oracle_on_the_station_sentence() {
    let (shape, mut engine) = engine(4);
    let oracle = Oracle::load(release()).expect("the oracle");
    let case = station();
    let ids = case.ids();
    let most = flow::max_patches(ids.len(), shape.max_length as u32);
    let ask = request(&shape, &ids, flow::DEFAULT_CFG, most);
    let flow_request = FlowRequest {
        seed: case.seed,
        cfg: flow::DEFAULT_CFG,
        steps: flow::DEFAULT_STEPS,
        min_patches: flow::DEFAULT_MIN_PATCHES,
        max_patches: most,
    };
    let mut seat = oracle
        .prefill(&ask.prompt, &flow_request)
        .expect("the oracle's seat");
    let started = Instant::now();
    prefill(&mut engine, &[(0, &ask)]);
    eprintln!(
        "prompt of {} positions in {:.1} ms",
        ask.prompt.positions.len(),
        started.elapsed().as_secs_f64() * 1e3
    );
    let (mut card_patches, mut oracle_patches) = (0_u32, 0_u32);
    let mut oracle_done = false;
    let mut times = Vec::new();
    let mut first = None;
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    loop {
        let started = Instant::now();
        let out = round(&mut engine, &shape, &[(0, case.seed, card_patches)]).remove(0);
        times.push(started.elapsed().as_secs_f64());
        for value in &out.samples {
            digest = (digest ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3);
        }
        if !oracle_done {
            match oracle.step(&mut seat) {
                Some(patch) => {
                    oracle_patches += 1;
                    oracle_done = patch.stop;
                    let latents = error(&out.latents, &patch.latents);
                    let samples = error(&out.samples, &patch.samples);
                    let peak = |values: &[f32]| {
                        values
                            .iter()
                            .fold(0.0_f32, |most, value| most.max(value.abs()))
                    };
                    eprintln!(
                        "patch {card_patches}: latents {latents:.2e}, samples {samples:.2e} (peaks {:.3e} against {:.3e}), stop {:?} against {:?}",
                        peak(&out.samples),
                        peak(&patch.samples),
                        out.stop_logits,
                        patch.stop_logits
                    );
                    first.get_or_insert((latents, samples));
                }
                None => oracle_done = true,
            }
        }
        card_patches += 1;
        if out.stop || card_patches >= most {
            break;
        }
    }
    while !oracle_done {
        match oracle.step(&mut seat) {
            Some(patch) => {
                oracle_patches += 1;
                oracle_done = patch.stop;
            }
            None => oracle_done = true,
        }
    }
    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    let audio = shape.patch_samples() as f64 / f64::from(shape.out_rate);
    eprintln!(
        "patches (a trajectory's, printed, never asserted): card {card_patches}, oracle {oracle_patches}; samples digest {digest:016x}; a round of one row {:.2} ms (RTF {:.3})",
        median * 1e3,
        median / audio
    );
    let (latents, samples) = first.expect("a first patch");
    assert!(latents < 3e-2, "the first patch's latents {latents}");
    assert!(samples < 5e-2, "the first patch's samples {samples}");
}

/// **A row's patch is its own**: eight seats of different prompts, guidance and seeds, prefilled in one packed call
/// and stepped three patches in rounds of every row, then each set of seats released, prefilled again (alone, or packed
/// in fives) without an acquire and stepped in rounds of 1, 2 and 5 rows: every patch the same bits. A packed prompt
/// is each seat's own (check 71), a round's row its own whatever the round's width, and a seat lent again speaks a
/// cold seat's bits (its record zeroed at the prompt).
#[test]
#[ignore = "opens /dev/kfd and reads the voxcpm2 release and upstream's dump"]
fn voxcpm2_engine_a_rows_patch_is_its_own() {
    const SEATS: usize = 8;
    const PATCHES: u32 = 3;
    let (shape, mut engine) = engine(SEATS);
    let ids = station().ids();
    let asks: Vec<VoxRequest> = (0..SEATS)
        .map(|seat| {
            let cut = &ids[seat % 3..ids.len() - seat % 2];
            VoxRequest {
                min_patches: 4,
                ..request(&shape, cut, 1.5 + 0.1 * seat as f32, 40)
            }
        })
        .collect();
    let seed = |seat: usize| 1234 + 17 * seat as u64;
    let speak = |engine: &mut NativePrefillEngine, width: usize, packed: usize| {
        let mut out: Vec<Vec<Vec<f32>>> = vec![Vec::new(); SEATS];
        for group in (0..SEATS).collect::<Vec<_>>().chunks(packed) {
            let rows: Vec<(usize, &VoxRequest)> =
                group.iter().map(|&seat| (seat, &asks[seat])).collect();
            prefill(engine, &rows);
        }
        for patch in 0..PATCHES {
            for group in (0..SEATS).collect::<Vec<_>>().chunks(width) {
                let rows: Vec<(usize, u64, u32)> = group
                    .iter()
                    .map(|&seat| (seat, seed(seat), patch))
                    .collect();
                for (&seat, patch) in group.iter().zip(round(engine, &shape, &rows)) {
                    out[seat].push(patch.samples);
                }
            }
        }
        out
    };
    let together = speak(&mut engine, SEATS, SEATS);
    for (width, packed) in [(1, 1), (2, 1), (5, 5)] {
        let again = speak(&mut engine, width, packed);
        for seat in 0..SEATS {
            for patch in 0..PATCHES as usize {
                assert_eq!(
                    bits(&again[seat][patch]),
                    bits(&together[seat][patch]),
                    "seat {seat} patch {patch}: rounds of {width}, prompts packed by {packed}"
                );
            }
        }
        eprintln!("rounds of {width}, prompts packed by {packed}: every patch the same bits");
    }
}

/// **A reference encoded as the oracle encodes it**: a three-second synthetic reference's latents within `1e-3`.
#[test]
#[ignore = "opens /dev/kfd and reads the voxcpm2 release"]
fn voxcpm2_engine_encodes_a_reference_as_the_oracle() {
    let (shape, mut engine) = engine(1);
    let oracle = Oracle::load(release()).expect("the oracle");
    let unit = shape.reference_patch_samples();
    let patches = 3 * shape.reference_rate as usize / unit;
    let samples: Vec<f32> = (0..patches * unit)
        .map(|i| (i as f32 * 0.013).sin() * 0.3 + (i as f32 * 0.0021).cos() * 0.1)
        .collect();
    let started = Instant::now();
    let card = engine
        .vox_encode_reference(&samples)
        .expect("the reference's latents");
    let seconds = started.elapsed().as_secs_f64();
    let want = oracle.encode_reference(&samples, false);
    let distance = error(&card, &want);
    eprintln!(
        "a reference of {patches} patches in {:.1} ms, {distance:.2e} from the oracle",
        seconds * 1e3
    );
    assert_eq!(card.len(), want.len());
    assert!(distance < 1e-3, "{distance}");
}

/// **The round's time** at 1, 8, 16 and 32 rows (a diagnostic): the median of ten rounds after two warm ones.
#[test]
#[ignore = "opens /dev/kfd and reads the voxcpm2 release and upstream's dump"]
fn voxcpm2_engine_round_time() {
    const SEATS: usize = 32;
    let (shape, mut engine) = engine(SEATS);
    let ids = station().ids();
    let ask = VoxRequest {
        min_patches: 200,
        ..request(&shape, &ids, flow::DEFAULT_CFG, 200)
    };
    let audio = shape.patch_samples() as f64 / f64::from(shape.out_rate);
    for width in [1_usize, 8, 16, 32] {
        let rows: Vec<(usize, &VoxRequest)> = (0..width).map(|seat| (seat, &ask)).collect();
        let started = Instant::now();
        prefill(&mut engine, &rows);
        let prompt = started.elapsed().as_secs_f64();
        let mut times = Vec::new();
        for patch in 0..12_u32 {
            let rows: Vec<(usize, u64, u32)> = (0..width)
                .map(|seat| (seat, 7 + seat as u64, patch))
                .collect();
            let started = Instant::now();
            let _ = round(&mut engine, &shape, &rows);
            if patch >= 2 {
                times.push(started.elapsed().as_secs_f64());
            }
        }
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        eprintln!(
            "voxcpm2_round rows={width} prompt_ms={:.1} round_ms={:.2} audio_s_per_s={:.2} (diagnostic)",
            prompt * 1e3,
            median * 1e3,
            width as f64 * audio / median
        );
    }
}

/// **Where a round of one row spends its time** (a diagnostic): the station sentence's seat stepped six patches, the
/// last three a dispatch a submission; each kind's count, its summed wall and that sum less the lightest submission's
/// wall a dispatch (the submission's own cost), beside the round's ordinary wall.
#[test]
#[ignore = "opens /dev/kfd and reads the voxcpm2 release and upstream's dump"]
fn voxcpm2_engine_round_profile() {
    let (shape, mut engine) = engine(1);
    let ids = station().ids();
    let ask = VoxRequest {
        min_patches: 200,
        ..request(&shape, &ids, flow::DEFAULT_CFG, 200)
    };
    prefill(&mut engine, &[(0, &ask)]);
    let mut walls = Vec::new();
    for patch in 0..3_u32 {
        let started = Instant::now();
        let _ = round(&mut engine, &shape, &[(0, 7, patch)]);
        walls.push(started.elapsed().as_secs_f64());
    }
    let mut timed = Vec::new();
    let mut captured = Vec::new();
    for patch in 3..6_u32 {
        let x = noise(&shape, 7, patch);
        let promise = engine.vox_seat(0).expect("a seat").next_promise();
        assert_eq!(
            engine
                .reserve_sequence(Seat::admitted(0), promise)
                .expect("a promise"),
            None
        );
        engine
            .vox_round_split(&[VoxRow { seat: 0, noise: &x }], &mut timed, &mut captured)
            .expect("a round");
    }
    // the last round's plan submitted again: whole, without its barriers, its products alone and without them
    let one = captured.len() / 3;
    let plan: Vec<_> = captured[2 * one..].to_vec();
    let is_product =
        |d: &crate::kernels::program::Dispatch| format!("{:?}", d.program).contains("Gemm");
    let unbarred: Vec<_> = plan
        .iter()
        .cloned()
        .map(|mut d| {
            d.barrier = false;
            d
        })
        .collect();
    let products: Vec<_> = plan.iter().filter(|d| is_product(d)).cloned().collect();
    let rest: Vec<_> = plan.iter().filter(|d| !is_product(d)).cloned().collect();
    let mut best = |name: &str, plan: &[crate::kernels::program::Dispatch]| {
        let mut walls: Vec<(f64, f64)> = (0..7)
            .map(|_| engine.vox_submit_again(plan).expect("submitted"))
            .collect();
        walls.sort_by(|a, b| a.1.total_cmp(&b.1));
        eprintln!(
            "{name:28} {:5} dispatches, median {:.3} ms, published in {:.3} ms",
            plan.len(),
            walls[3].1 * 1e3,
            walls[3].0 * 1e3
        );
    };
    best("the round's plan", &plan);
    best("the plan unbarred", &unbarred);
    best("its products alone", &products);
    best("the plan less its products", &rest);
    let floor = timed
        .iter()
        .map(|(_, _, seconds)| *seconds)
        .fold(f64::INFINITY, f64::min);
    let mut kinds: std::collections::BTreeMap<String, (usize, f64)> =
        std::collections::BTreeMap::new();
    for (name, _, seconds) in &timed {
        let entry = kinds.entry(name.clone()).or_default();
        entry.0 += 1;
        entry.1 += seconds;
    }
    let mut rows: Vec<_> = kinds.into_iter().collect();
    rows.sort_by(|a, b| (b.1.1 - b.1.0 as f64 * floor).total_cmp(&(a.1.1 - a.1.0 as f64 * floor)));
    eprintln!(
        "round walls {:?} ms; {} dispatches a round; the lightest submission {:.1} us",
        walls
            .iter()
            .map(|w| (w * 1e4).round() / 10.0)
            .collect::<Vec<_>>(),
        timed.len() / 3,
        floor * 1e6
    );
    for (name, (count, seconds)) in rows {
        eprintln!(
            "{name:24} {:5} a round, {:8.3} ms wall, {:8.3} ms past the floor",
            count / 3,
            seconds / 3.0 * 1e3,
            (seconds - count as f64 * floor) / 3.0 * 1e3
        );
    }
}

/// **What `plan_working_set_bytes` prices is what the build holds** (the post-load `vram_parts` line's closing, on the
/// engine): the card's ledger and its own counter read before and after an engine of 32 seats over a pool of one
/// block, the pool's extents taken out. The card's bytes are the priced working set and weights within a granule
/// a part; the host's are the priced host parts.
#[test]
#[ignore = "opens /dev/kfd and needs the VoxCPM2 release; card 0 under its lock"]
fn voxcpm2_engine_holds_what_its_working_set_prices() {
    const SEATS: usize = 32;
    let card = crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let granule = crate::kernels::chunk::CHARGE.granule();
    // what an earlier test's engines parked is given back first, so the readings below move by this engine alone
    let _ = card.retention().retire_parked();
    let (card_before, host_before) = (
        card.resident().on_the_card(),
        card.resident().in_host_memory(),
    );
    let free_before = card.device_memory().expect("a reading").card_free;
    let (shape, metadata, engine) = engine_over(SEATS, KvPoolSize::Positions(16));
    let held = card.resident().on_the_card() - card_before;
    let host = card.resident().in_host_memory() - host_before;
    let free_after = card.device_memory().expect("a reading").card_free;
    let pool = engine.kv_extent_bytes();
    let working = crate::kernels::voxcpm2::vox_working_set(
        &metadata,
        SEATS,
        shape.max_length,
        card.profile().cwsr_size,
    )
    .expect("priced");
    let priced = working.bytes + working.device_weight_bytes;
    let fixed = held - pool;
    println!(
        "voxcpm2_price held={held} pool={pool} fixed={fixed} priced={priced} working={} weights={} code={} \
         pass_scratch={} allocations={} gap={} host_held={host} host_priced={} card_free_delta={:?}",
        working.bytes,
        working.device_weight_bytes,
        working.code_bytes,
        working.pass_scratch_bytes,
        working.allocations,
        i128::from(fixed) - i128::from(priced),
        working.host_held_bytes,
        free_before
            .zip(free_after)
            .map(|(before, after)| i128::from(before) - i128::from(after)),
    );
    assert!(
        fixed.abs_diff(priced) < granule,
        "the card holds {fixed} past its pool, priced {priced} (working set and weights)"
    );
    // the host's priced parts (the block table, the read-backs) are held; past them the runner's own host pages, which
    // no AMD engine's price names
    assert!(
        working.host_held_bytes <= host,
        "host memory {host}, priced {}",
        working.host_held_bytes
    );
}

/// **A reference past one pass of the local encoder** (the review of the series, its first High; the Apple GPU's
/// `voxcpm2_a_long_reference_encodes_in_chunks_bit_for_bit`): a prompt of 500 reference patches, past the 409 one encoder
/// pass of 2,048 rows holds, is taken, its patches encoded in chunks. The same latents stored in reverse, each audio
/// position naming its patch's new place (so most patches fall in another chunk), leave the seat the same bits: its first
/// patch's samples and the stop logits that decided it.
///
/// **Mutation caught:** a chunk's latents or embeddings at another patch's offset, or a prompt of more than 409 patches
/// refused.
#[test]
#[ignore = "opens /dev/kfd and reads the voxcpm2 release"]
fn voxcpm2_engine_a_long_reference_encodes_in_chunks_bit_for_bit() {
    use tenta_tts::voxcpm2::layout::Position;
    const PATCHES: usize = 500;
    let (shape, mut engine) = engine(2);
    let ids = station().ids();
    let values = shape.patch_values();
    let mut latents = vec![0.0_f32; PATCHES * values];
    for (patch, values) in latents.chunks_exact_mut(values).enumerate() {
        flow::patch_noise(77, patch as u32, values);
    }
    let in_order = SpeechPrompt::build(&ids, &Voice::Reference(latents), shape.special, values);
    assert!(in_order.positions.len() <= crate::kernels::voxcpm2::MOST_PROMPT);
    let reversed = SpeechPrompt {
        positions: in_order
            .positions
            .iter()
            .map(|position| match position {
                Position::Audio(patch) => Position::Audio((PATCHES - 1) as u32 - patch),
                other => *other,
            })
            .collect(),
        latents: in_order
            .latents
            .chunks_exact(values)
            .rev()
            .flatten()
            .copied()
            .collect(),
    };
    let mut answers = Vec::new();
    for prompt in [in_order, reversed] {
        let ask = VoxRequest {
            prompt,
            min_patches: 1,
            ..request(&shape, &ids, 2.0, 8)
        };
        prefill(&mut engine, &[(0, &ask)]);
        answers.push(round(&mut engine, &shape, &[(0, 5, 0)]).remove(0));
    }
    assert!(answers[0].samples.iter().all(|value| value.is_finite()));
    assert_eq!(
        bits(&answers[0].samples),
        bits(&answers[1].samples),
        "the same embeddings, the same bits"
    );
    assert_eq!(bits(&answers[0].stop_logits), bits(&answers[1].stop_logits));
}

/// **A patch with no number ends its seat** (ABI 89, check 72's road on the card): a round whose noise holds a NaN
/// answers a patch that holds no number (`VoxPatch::holds_no_number`, the shared `flow::holds_no_number`), the seat is
/// left done, and the seat beside it in the same round speaks the patch it speaks alone.
///
/// **Mutation caught:** a seat that goes on stepping after a patch with no number, or a row's NaN reaching another
/// row of the round.
#[test]
#[ignore = "opens /dev/kfd and reads the voxcpm2 release"]
fn voxcpm2_engine_a_patch_with_no_number_ends_its_seat() {
    let (shape, mut engine) = engine(2);
    let ids = station().ids();
    let ask = request(&shape, &ids, 2.0, 8);
    prefill(&mut engine, &[(1, &ask)]);
    let alone = round(&mut engine, &shape, &[(1, 9, 0)]).remove(0);
    prefill(&mut engine, &[(0, &ask), (1, &ask)]);
    let mut poisoned = noise(&shape, 5, 0);
    poisoned[3] = f32::NAN;
    let clean = noise(&shape, 9, 0);
    for seat in [0, 1] {
        let promise = engine
            .vox_seat(seat)
            .expect("a speaking seat")
            .next_promise();
        assert_eq!(
            engine
                .reserve_sequence(Seat::admitted(seat), promise)
                .expect("a promise"),
            None
        );
    }
    let patches = engine
        .vox_round(&[
            VoxRow {
                seat: 0,
                noise: &poisoned,
            },
            VoxRow {
                seat: 1,
                noise: &clean,
            },
        ])
        .expect("a round");
    assert!(patches[0].holds_no_number(), "the poisoned row");
    assert!(
        engine.vox_seat(0).expect("its seat").done,
        "the seat with no number ended"
    );
    assert!(!patches[1].holds_no_number());
    assert_eq!(
        bits(&patches[1].samples),
        bits(&alone.samples),
        "the row beside it, its own bits"
    );
}

/// [`voxcpm2_engine_follows_the_oracle_on_the_station_sentence`] over the `Q4_K` release, against the oracle over it.
#[test]
#[ignore = "opens /dev/kfd and reads the voxcpm2 Q4_K release and upstream's dump"]
fn voxcpm2_q4k_engine_follows_the_oracle_on_the_station_sentence() {
    on_q4k(voxcpm2_engine_follows_the_oracle_on_the_station_sentence);
}

/// [`voxcpm2_engine_a_rows_patch_is_its_own`] over the `Q4_K` release: a seat alone equals any round, a packed prompt
/// each seat's own.
#[test]
#[ignore = "opens /dev/kfd and reads the voxcpm2 Q4_K release and upstream's dump"]
fn voxcpm2_q4k_engine_a_rows_patch_is_its_own() {
    on_q4k(voxcpm2_engine_a_rows_patch_is_its_own);
}

/// [`voxcpm2_engine_encodes_a_reference_as_the_oracle`] over the `Q4_K` release.
#[test]
#[ignore = "opens /dev/kfd and reads the voxcpm2 Q4_K release"]
fn voxcpm2_q4k_engine_encodes_a_reference_as_the_oracle() {
    on_q4k(voxcpm2_engine_encodes_a_reference_as_the_oracle);
}

/// [`voxcpm2_engine_holds_what_its_working_set_prices`] over the `Q4_K` release.
#[test]
#[ignore = "opens /dev/kfd and needs the VoxCPM2 Q4_K release; card 0 under its lock"]
fn voxcpm2_q4k_engine_holds_what_its_working_set_prices() {
    on_q4k(voxcpm2_engine_holds_what_its_working_set_prices);
}

/// [`voxcpm2_engine_round_time`] over the `Q4_K` release (a diagnostic).
#[test]
#[ignore = "opens /dev/kfd and reads the voxcpm2 Q4_K release and upstream's dump"]
fn voxcpm2_q4k_engine_round_time() {
    on_q4k(voxcpm2_engine_round_time);
}
