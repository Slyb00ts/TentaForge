// =============================================================================
// File: nano_picture_card_tests.rs
// Description: NemoChonk Nano on two R9700s reading a vision tower's rows: a picture in a prompt answers the same bits
//              whether its chunks run one a word, joined in one run, packed beside others or cut at layers' ends.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::nano_picture_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::executor;
use super::nano::tests::plan_with;
use super::vision_card_tests::{Host, NANO_TOWER, Resident, argmax, nano_patches};
use crate::kernels::nemochonk::device_tests::{SEAT, story};
use std::path::Path;
use tenta_core_types::encoding_code::{PLAN_INT16, PLAN_Q8_BLOCKS};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{
    FeatureWindowInput, PrecisionRoleRepr as Role, PrefillChunkInput, WorkspacePolicyRepr,
    precision_role,
};
use tenta_schedule::image_rows::NEMOCHONK_IMAGE_PAD_TOKEN;
use tenta_serving::ManifestProducer;
use tenta_serving::producer::{OriginalModelProduction, WeightBridges};

const FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf";
/// The host's prompt word, four of which one block of the engine takes.
const WORD: usize = 256;
const SEATS: u32 = 4;
/// The text ahead of a picture, and the token that ends one.
const AHEAD: usize = 100;
const BEHIND: u32 = 13;

/// The text model over the pair, with room of a GiB for its seats. `coded` is the plan of a served start, whose prompt runs on
/// the matrix units; without it the prompt keeps the exact products.
fn load(host: &mut Host, coded: bool) -> Resident {
    let path = Path::new(tenta_test_models::path(FILE));
    let schema = ManifestProducer::decoder_binding_schema().expect("the schema");
    let mut original = OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Declared,
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::AMD_REALIZATION_ID,
            WeightBridges::NONE,
        ),
    );
    assert!(
        ManifestProducer::admit_and_produce(&mut original, path, &schema),
        "{:?}",
        original.refusal().map(|cause| cause.to_string())
    );
    let model = original.model().expect("the admitted model");
    let produced = original.produced().expect("its manifest");
    let snapshot = super::tests::snapshot_repr(&model.nano_target_snapshot().expect("a snapshot"));
    let required = |id: u32, encoding: u32, first: u64| {
        Role::request(id, Role::REQUIRED, encoding, [first, 0, 0, 0])
    };
    let mut plan = plan_with(&[required(precision_role::POOL_ACCOUNTING, Role::NATIVE, 1)]);
    if coded {
        plan.push(required(
            precision_role::PROMPT_ACTIVATION,
            PLAN_Q8_BLOCKS,
            0,
        ));
        plan.push(required(precision_role::DECODE_ACTIVATION, PLAN_INT16, 0));
    }
    // The adapter takes the roles of a plan in their order.
    plan.sort_by_key(|entry| entry.role);
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, 1 << 30));
    host.plan = Some(plan);
    let loaded = host.try_load_spanning(
        produced.manifest(),
        &snapshot,
        SEAT as u64,
        snapshot.shape.vocabulary * 4,
        SEATS,
        WORD as u64,
        true,
        |write| {
            let sent = produced.upload(model, |part| {
                write(part.component, part.offset, part.bytes, part.hash)
            });
            sent.map(drop)
        },
    );
    (host.pool, host.plan) = (None, None);
    loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"))
}

fn chunks(slot: u32, prompt: &[u32]) -> Vec<PrefillChunkInput<'_>> {
    let end = prompt.len();
    let words = prompt.chunks(WORD).enumerate();
    words
        .map(|(word, tokens)| PrefillChunkInput {
            slot,
            decides: word * WORD + tokens.len() == end,
            decode_row: false,
            first_position: (word * WORD) as u64,
            tokens,
            prompt_end: end as u64,
        })
        .collect()
}

/// **A picture leaves the same bits on every road**: a prompt whose picture lies over several words, in words of 256 one a
/// call, in one chunk run (joined into blocks of the engine), in a call beside another seat's text, and in calls that stop
/// at layers' ends, on the matrix units of a served start. The step behind it is the same too. Another picture under the same tokens leaves another row, and a
/// text without a picture the row it had before a tower was there.
///
/// **Mutation caught:** rows placed at a chunk's first position where the picture's stands, a run whose second chunk takes
/// the picture's rows from the first again, rows left for the call behind, a neighbour's rows in a packed block.
#[test]
#[ignore = "opens /dev/kfd on both R9700s and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf and its Q8_0 mmproj"]
fn a_picture_leaves_the_same_bits_on_every_road() {
    let stops = pictured(true);
    assert!(stops > 0, "no call stopped");
}

/// The same for the exact products, whose passes read no budget: a call that offers one runs whole.
#[test]
#[ignore = "opens /dev/kfd on both R9700s and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf and its Q8_0 mmproj"]
fn a_picture_leaves_the_same_bits_in_the_exact_products() {
    assert_eq!(pictured(false), 0, "an exact pass stopped");
}

/// Holds every road to the same bits, and answers how often the call with a budget stopped.
fn pictured(coded: bool) -> usize {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_pair();
    let text = load(&mut host, coded);
    let vocabulary =
        tenta_device::plugin::repr::ModelShapeRepr::nemochonk_nano().vocabulary as usize;
    let bits = |row: &[f32]| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    let plain = story(700);
    host.fresh_seat(&text, 3, SEAT as u64);
    let before = host
        .prompt(&text, 3, &plain, WORD, vocabulary)
        .expect("a text");

    let mmproj = Path::new(tenta_test_models::path(NANO_TOWER));
    let (artifact, file) =
        tenta_serving::vision_artifact::vision_artifact_from_path(mmproj).expect("the mmproj");
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        artifact.metadata.shape.context as u64,
        u64::from(artifact.vision().expect("the block").projection) * 4,
        SEATS,
        64,
        |write| artifact.for_each_chunk(&file, write),
    );
    let emptied = |host: &mut Host, slot: u32| {
        let own = host.seat(&text, slot);
        host.adapter.truncate_seat(&own, 0).expect("cut to nothing");
    };
    emptied(&mut host, 3);
    let seats = [host.seat(&text, 0), host.seat(&tower, 0)];
    host.adapter
        .attach_tower(&seats[0], &seats[1])
        .expect("the tower attached");

    // 40 by 30 patches: 15 lines of 20 cells and 14 rows between them
    let rows = 15 * 20 + 14;
    let mut prompt = story(AHEAD);
    prompt.extend(std::iter::repeat_n(NEMOCHONK_IMAGE_PAD_TOKEN, rows));
    prompt.push(BEHIND);
    prompt.extend(story(500));
    let picture = nano_patches(40, 30, false);
    let other = nano_patches(40, 30, true);
    let seat = |host: &mut Host, slot: u32, patches: &[f32]| {
        let own = host.seat(&tower, slot);
        emptied(host, slot);
        host.adapter
            .drop_cross(&own)
            .expect("no row of a picture before");
        host.fresh_seat(&text, slot, SEAT as u64);
        let window = FeatureWindowInput::image(40, 30, 588, patches);
        assert_eq!(host.encode(&tower, slot, &window), Ok(rows as u64));
    };

    seat(&mut host, 0, &picture);
    let words = host
        .prompt(&text, 0, &prompt, WORD, vocabulary)
        .expect("a word a call");
    assert!(words.iter().all(|value| value.is_finite()));
    let next = argmax(&words);
    let step = host
        .step(&text, 0, next, prompt.len() as u64, vocabulary)
        .expect("the step behind");

    seat(&mut host, 1, &picture);
    let mut run = vec![0.0_f32; vocabulary];
    let mut completed = 0;
    let own = host.seat(&text, 1);
    let pieces = chunks(1, &prompt);
    host.adapter
        .prefill_chunk_run(
            text.executable,
            &own,
            &pieces,
            &mut [run.as_mut_slice()],
            &mut completed,
        )
        .expect("one run");
    assert_eq!(completed, pieces.len() as u64);
    assert!(bits(&run) == bits(&words), "a run");
    let behind = host.step(&text, 1, next, prompt.len() as u64, vocabulary);
    assert!(
        bits(&behind.expect("its step")) == bits(&step),
        "a run's step"
    );

    // packed beside a text, word by word
    seat(&mut host, 1, &picture);
    host.fresh_seat(&text, 3, SEAT as u64);
    let mut packed = [vec![0.0_f32; vocabulary], vec![0.0_f32; vocabulary]];
    let [mut first, mut second] = [chunks(3, &plain), chunks(1, &prompt)].map(Vec::into_iter);
    loop {
        let call: Vec<_> = first.next().into_iter().chain(second.next()).collect();
        if call.is_empty() {
            break;
        }
        let own = host.seat(&text, 0);
        // (the text ends a word before the picture's prompt)
        let deciding = call.iter().find(|chunk| chunk.decides);
        let row = deciding.map(|chunk| packed[usize::from(chunk.slot != 3)].as_mut_slice());
        let mut into: Vec<&mut [f32]> = row.into_iter().collect();
        host.adapter
            .prefill_rows(text.executable, &own, &call, &mut into)
            .expect("a packed call");
    }
    assert!(bits(&packed[1]) == bits(&words), "beside a text");
    assert!(
        bits(&packed[0]) == bits(&before),
        "the text beside a picture"
    );

    // the whole prompt in one call that stops
    seat(&mut host, 2, &picture);
    let head = prompt.len() / WORD * WORD;
    let mut stops = 0;
    let mut first = 0;
    let mut last = None;
    for piece in prompt[..head].chunks(4 * WORD).chain([&prompt[head..]]) {
        last = loop {
            let answer = host.prefill_cut(&text, 2, first, piece, 1, vocabulary);
            if answer.is_some() {
                break answer;
            }
            stops += 1;
            assert!(stops < 10_000, "a call that does not end");
        };
        first += piece.len() as u64;
    }
    assert!(bits(&last.expect("a row")) == bits(&words), "{stops} stops");

    seat(&mut host, 2, &other);
    let another = host
        .prompt(&text, 2, &prompt, WORD, vocabulary)
        .expect("another picture");
    assert!(bits(&another) != bits(&words), "the rows are not read");
    emptied(&mut host, 2);
    let own = host.seat(&tower, 2);
    host.adapter.drop_cross(&own).expect("no row left");
    host.fresh_seat(&text, 2, SEAT as u64);
    let after = host.prompt(&text, 2, &plain, WORD, vocabulary);
    assert!(
        bits(&after.expect("a text")) == bits(&before),
        "rows left behind"
    );
    println!(
        "nano-picture coded={coded} rows={rows} prompt={} stops={stops}",
        prompt.len()
    );
    drop(host);
    executor::reset();
    stops
}
