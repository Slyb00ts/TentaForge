// =============================================================================
// File: vision_tests.rs
// Description: The vision tower through the model-load words and the served group-32 words (ADR-0065): the real BF16 mmproj
//              admitted as a `qwen3vl-vision-tower` manifest, written chunk by chunk, sealed, built into an engine from the
//              sealed arena, and driven through `ServedModel::encode_image` against libmtmd's rows and the CPU oracle;
//              the admission refusals of the image words; the region the model describes.
// Example: TENTA_MMPROJ_BF16=<test models>/mmproj-dl/mmproj-Qwen3.8-27B-BF16.gguf cargo test -p tenta-backend-nvidia --lib -- --ignored vision
// =============================================================================

use super::model_load::{
    NvidiaModelLoad, admit_manifest, capability_row, computed_profile, shape_repr,
};
use super::placement;
use super::serving::{ServedModel, StepEngine};
use super::span::{NvidiaResidentEngine, seal_engine};
use crate::driver::Driver;
use crate::engine::EngineLimits;
use std::path::PathBuf;
use tenta_device::plugin::repr::{
    CROSS_REGION_FLAG_EMBEDDING_ROWS, CROSS_REGION_FLAG_IMAGE_WINDOWS,
    CROSS_REGION_FLAG_MULTI_WINDOW, ContentHashRepr, ProfileRefRepr, SecurityEnvelope,
};

fn f32s(path: &std::path::Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn half(bits: u16) -> f32 {
    let (sign, exponent, mantissa) = (
        u32::from(bits >> 15),
        u32::from((bits >> 10) & 0x1f),
        u32::from(bits & 0x3ff),
    );
    let value = match exponent {
        0 => mantissa as f32 * 2.0_f32.powi(-24),
        31 => f32::NAN,
        _ => (1.0 + mantissa as f32 / 1024.0) * 2.0_f32.powi(exponent as i32 - 15),
    };
    if sign == 1 { -value } else { value }
}

/// The cosine and the relative L2 error of each row of `mine` against `theirs`.
fn row_errors(mine: &[f32], theirs: &[f32], width: usize) -> Vec<(f64, f64)> {
    mine.chunks(width)
        .zip(theirs.chunks(width))
        .map(|(a, b)| {
            let (mut diff, mut norm, mut dot, mut square) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for (x, y) in a.iter().zip(b) {
                let (x, y) = (f64::from(*x), f64::from(*y));
                diff += (x - y) * (x - y);
                norm += y * y;
                dot += x * y;
                square += x * x;
            }
            (dot / (norm.sqrt() * square.sqrt()), (diff / norm).sqrt())
        })
        .collect()
}

/// **A tower load goes through the whole resident path**: the manifest is admitted against the profile and the tower's
/// shape, every chunk the host's producer yields is written and verified, the seal decodes the metadata, and the engine
/// built from the sealed arena answers the retained images' rows as the libmtmd oracle does (cosine 0.9999 or better), the
/// region the model describes is the ABI's for appended image windows, and the admission refuses a mel window, a grid that
/// does not multiply, a patch vector of another width and a window past the region.
///
/// **Mutation.** Leave the profile out of `PROFILE_NAMES` or code 1 out of the computed destinations: the admission is
/// refused; read the planes at the wrong offset: the rows are not the oracle's.
#[test]
#[ignore = "reads the 931 MB mmproj file (TENTA_MMPROJ_BF16) and opens a card (hardware)"]
fn a_tower_load_is_admitted_written_sealed_and_its_arena_encodes_the_oracle_rows() {
    let Ok(path) = std::env::var("TENTA_MMPROJ_BF16").map(PathBuf::from) else {
        skipped!("names no mmproj file (TENTA_MMPROJ_BF16)");
        return;
    };
    let (artifact, bytes) =
        tenta_serving::vision_artifact::vision_artifact_from_path(&path).expect("the artifact");
    let evidence = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../evidence/TF-P02-104/qwen-vl-reference");
    let repr = |hash: &tenta_core_types::ContentHash| ContentHashRepr::of(hash).expect("a hash");
    let profile = tenta_serving::vision_artifact::vision_profile().expect("the profile");
    let reference = ProfileRefRepr::new(
        profile.name,
        profile.version,
        repr(&profile.body_hash),
        repr(&profile.schema_ref),
    )
    .expect("a reference");
    computed_profile(&reference).expect("a computed profile");
    let row = capability_row(&reference).expect("a capability row");
    assert!(row.advertises(0) && row.advertises(1));
    assert_eq!(row.supported_schedule_classes, 1 << 2);

    let snapshot = artifact.load_snapshot().expect("a snapshot");
    let manifest_bytes = artifact.manifest.encode().expect("encoded");
    let address = repr(&artifact.manifest.content_address().expect("an address"));
    let admitted = admit_manifest(&manifest_bytes, address, &snapshot).expect("admitted");
    let arena = vec![0_u8; admitted.arena_bytes as usize];
    let mut load = NvidiaModelLoad::begin(
        1,
        SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        1,
        2,
        &snapshot,
        admitted,
        arena,
    )
    .expect("a load");
    artifact
        .for_each_chunk(&bytes, |component, offset, chunk, hash| {
            load.write_chunk(component, offset, chunk, repr(&hash))
                .expect("a chunk the manifest declares");
            Ok(())
        })
        .expect("the artifact's chunks");
    let sealed = load.seal().expect("sealed");

    let driver = Driver::load().expect("the driver");
    let card = driver.open(0).expect("a card");
    let repr_shape = shape_repr(&artifact.metadata.shape);
    let engine_shape = placement::engine_shape(&repr_shape).expect("a placement shape");
    let mut limits: EngineLimits =
        placement::engine_limits_rows(2, 16_384, 64, placement::PACKED_PROMPT_ROWS, None)
            .expect("limits");
    limits.max_blocks = 512;
    limits.pool_blocks = 512;
    // what the build takes of the card, by the audit's reading, and what the card's ledger backs before it
    let (taken_before, backed_before) = (card.audit_before(), card.ledger().backed());
    let engine = seal_engine(
        &card,
        None,
        &sealed,
        limits,
        crate::emitter::kernels::recurrence::StateFormat::F32,
        false,
        (false, None, 0, false),
        None,
        None,
        crate::encoder::EncoderAttention::Half,
    )
    .expect("an engine from the sealed arena");
    // **the tower's weights and step buffers are accounts of the card's ledger** (ADR-0069 step 2a): the ledger backs
    // what the build counted, each class rounded to its granule, and on a card that shares the host's memory (where the
    // reading is the process's own card memory) the build took that much of the card, within the memory contract's
    // unattributed bound; on a discrete card the fall also holds the kernels' modules and is printed only
    let NvidiaResidentEngine::Vision(tower) = &engine else {
        panic!("a vision tower");
    };
    let (weights_held, steps_held) = tower.held_on_card_bytes();
    let backed = card.ledger().backed() - backed_before;
    let counted = weights_held + steps_held;
    let seat_caches = tower.seat_caches_bytes();
    eprintln!(
        "vision tower held weights={weights_held} steps={steps_held} seat_caches={seat_caches} counted={counted} \
         ledger_backed={backed}",
    );
    assert!(weights_held > 0 && seat_caches > 0 && seat_caches < steps_held);
    assert!(
        backed >= counted && backed - counted < 2 * crate::driver::CLASS_GRANULE,
        "the ledger backs {backed} bytes for {counted} counted"
    );
    crate::engine::held::check_count_against_the_card(&card, taken_before, counted);
    let mut served = ServedModel::new(engine, &engine_shape, &limits).expect("a served model");

    // the region the model describes
    let region = served.cross_region();
    region.admit().expect("a region the host admits");
    assert_eq!(region.needs_cross, 1);
    assert_eq!(
        region.flags,
        CROSS_REGION_FLAG_EMBEDDING_ROWS
            | CROSS_REGION_FLAG_MULTI_WINDOW
            | CROSS_REGION_FLAG_IMAGE_WINDOWS
    );
    assert_eq!(
        (region.bins, region.frames, region.row_width),
        (768, 16_384, 5120)
    );
    assert_eq!(region.cross_positions, 4096);
    assert_eq!(region.bytes, 4096 * 5120 * 2);

    // the retained images: rows against libmtmd
    for (grid, patches, oracle) in [
        ((8, 6), "patches-128x96.f32", "emb-128x96.f32"),
        ((10, 6), "patches-150x110.f32", "emb-150x110-tip.f32"),
    ] {
        let values = f32s(&evidence.join(patches));
        let written = served
            .encode_image(0, (768, grid.0 * grid.1), (grid.0, grid.1), (&values, None))
            .expect("encoded");
        assert_eq!(written, u64::from(grid.0 * grid.1 / 4));
        let NvidiaResidentEngine::Vision(engine) = served.engine() else {
            unreachable!()
        };
        let mine: Vec<f32> = engine
            .read_rows(0)
            .expect("rows")
            .into_iter()
            .map(half)
            .collect();
        let errors = row_errors(&mine, &f32s(&evidence.join(oracle)), 5120);
        assert_eq!(errors.len() as u64, written);
        for (row, (cosine, relative)) in errors.iter().enumerate() {
            println!("{patches} row {row}: cosine {cosine:.7} rel L2 {relative:.3e}");
            assert!(*cosine >= 0.9999, "row {row}: cosine {cosine}");
        }
        served.drop_cross(0).expect("dropped");
    }

    // two windows append, in call order, to one region
    let first = f32s(&evidence.join("patches-128x96.f32"));
    let second = f32s(&evidence.join("patches-150x110.f32"));
    assert_eq!(
        served
            .encode_image(1, (768, 48), (8, 6), (&first, None))
            .expect("first"),
        12
    );
    assert_eq!(
        served
            .encode_image(1, (768, 60), (10, 6), (&second, None))
            .expect("second"),
        15
    );
    {
        let NvidiaResidentEngine::Vision(engine) = served.engine() else {
            unreachable!()
        };
        assert_eq!(engine.rows(1), 27);
        assert_eq!(engine.window_grids(1), &[(4, 3), (5, 3)]);
    }

    // the refusals, none with an effect
    let mel = vec![0.0_f32; 80 * 3000];
    assert!(
        served.encode_features(0, 80, 3000, &mel).is_err(),
        "a mel window"
    );
    assert!(
        served
            .encode_image(0, (768, 48), (7, 6), (&first, None))
            .is_err(),
        "a grid that does not multiply"
    );
    assert!(
        served
            .encode_image(0, (767, 48), (8, 6), (&first[..767 * 48], None))
            .is_err(),
        "a patch vector of another width"
    );
    assert!(
        served
            .encode_image(0, (768, 48), (6, 8), (&first[..768 * 47], None))
            .is_err(),
        "a buffer of another length"
    );
    assert!(
        served
            .encode_image(0, (768, 49), (7, 7), (&vec![0.0; 768 * 49], None))
            .is_err(),
        "an odd grid"
    );
    assert!(
        served
            .encode_image(9, (768, 48), (8, 6), (&first, None))
            .is_err(),
        "a seat outside"
    );
    {
        let NvidiaResidentEngine::Vision(engine) = served.engine() else {
            unreachable!()
        };
        assert_eq!(engine.rows(0), 0, "a refused window leaves no rows");
        assert_eq!(engine.rows(1), 27);
    }
    served.drop_cross(1).expect("dropped");
    assert!(!served.engine().has_cross(1));

    // one request of two pictures of 146 x 110 patches, more rows than the largest picture leaves: promised together, both are
    // taken, the second with the bits of the first; three are past the whole pool and are promised nothing
    let promise = |served: &mut ServedModel<NvidiaResidentEngine>, rows| {
        let answer = served.reserve_seat(0, rows).expect("an answer");
        (
            answer.granted,
            answer.blocks_wanted,
            answer.blocks_available,
        )
    };
    assert_eq!(promise(&mut served, 12_045), (0, 12_045, 8192));
    assert_eq!(promise(&mut served, 8030).0, 1);
    let large: Vec<f32> = (0..146 * 110 * 768)
        .map(|at| (at as f32 * 0.37).sin())
        .collect();
    let picture = (768, 146 * 110);
    for _ in 0..2 {
        let rows = served.encode_image(0, picture, (146, 110), (&large, None));
        assert_eq!(rows.expect("encoded"), 4015);
    }
    let third = served.encode_image(0, picture, (146, 110), (&large, None));
    assert!(third.is_err(), "the pool is full");
    let NvidiaResidentEngine::Vision(engine) = served.engine() else {
        unreachable!()
    };
    let both = engine.read_rows(0).expect("rows");
    assert_eq!(both.len(), 8030 * 5120);
    let (first, second) = both.split_at(4015 * 5120);
    assert!(first == second, "the second picture's bits are the first's");
}

/// A tower sealed from the mmproj at `path` on `card`, with `seats` seats.
fn load_tower(
    card: &std::sync::Arc<crate::driver::Card>,
    path: &std::path::Path,
    seats: usize,
) -> ServedModel<NvidiaResidentEngine> {
    let (artifact, bytes) =
        tenta_serving::vision_artifact::vision_artifact_from_path(path).expect("the artifact");
    let repr = |hash: &tenta_core_types::ContentHash| ContentHashRepr::of(hash).expect("a hash");
    let snapshot = artifact.load_snapshot().expect("a snapshot");
    let manifest_bytes = artifact.manifest.encode().expect("encoded");
    let address = repr(&artifact.manifest.content_address().expect("an address"));
    let admitted = admit_manifest(&manifest_bytes, address, &snapshot).expect("admitted");
    let arena = vec![0_u8; admitted.arena_bytes as usize];
    let mut load = NvidiaModelLoad::begin(
        1,
        SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        1,
        2,
        &snapshot,
        admitted,
        arena,
    )
    .expect("a load");
    artifact
        .for_each_chunk(&bytes, |component, offset, chunk, hash| {
            load.write_chunk(component, offset, chunk, repr(&hash))
                .expect("a chunk the manifest declares");
            Ok(())
        })
        .expect("the artifact's chunks");
    let sealed = load.seal().expect("sealed");
    let repr_shape = shape_repr(&artifact.metadata.shape);
    let engine_shape = placement::engine_shape(&repr_shape).expect("a placement shape");
    let mut limits: EngineLimits = placement::engine_limits_rows(
        seats as u64,
        16_384,
        64,
        placement::PACKED_PROMPT_ROWS,
        None,
    )
    .expect("limits");
    limits.max_blocks = 256;
    limits.pool_blocks = 512.min(seats * 256);
    let engine = seal_engine(
        card,
        None,
        &sealed,
        limits,
        crate::emitter::kernels::recurrence::StateFormat::F32,
        false,
        (false, None, 0, false),
        None,
        None,
        crate::encoder::EncoderAttention::Half,
    )
    .expect("an engine from the sealed arena");
    ServedModel::new(engine, &engine_shape, &limits).expect("a served model")
}

/// **A text model reads an image through the tower** (ADR-0065 end to end, the owner's S4 harness until the host flow
/// lands): Qwen 3.8 27B (`TENTA_QWEN38`) and the BF16 mmproj on one card, the retained 128x96 image encoded into the tower
/// seat, a prompt of the model's own tokenizer with one `<|image_pad|>` a row, the prefill substituting the rows and turning
/// the full-attention layers' rotary at the IMROPE ids, and a greedy answer of 48 tokens. Prints the answer, the tower ms,
/// the prefill tok/s with the image and the same prompt length of text.
///
/// **Mutation.** Skip the substitution (the pads' own embeddings): the answer does not describe the image; take the plain
/// rotary for the image rows: the description degrades.
#[test]
#[allow(clippy::explicit_counter_loop)]
#[ignore = "reads the 27B Q4_K_M and the mmproj and opens a 24 GB card (hardware)"]
fn a_text_model_describes_the_retained_image() {
    use super::image_runs::ImageLink;
    use super::models::TowerRows;
    use crate::loader::GgufFile;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::time::Instant;
    use tenta_device::plugin::repr::BatchedStepRepr;
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::ports::{PromptEncoder, PromptText};

    let Ok(mmproj) = std::env::var("TENTA_MMPROJ_BF16").map(PathBuf::from) else {
        skipped!("names no mmproj file (TENTA_MMPROJ_BF16)");
        return;
    };
    let qwen =
        PathBuf::from(std::env::var("TENTA_QWEN38").unwrap_or_else(|_| {
            tenta_test_models::path("bench/Qwen3.8-27B-Q4_K_M.gguf").to_owned()
        }));
    let evidence = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../evidence/TF-P02-104/qwen-vl-reference");
    let image_name = std::env::var("TENTA_IMAGE").unwrap_or_else(|_| "128x96".to_owned());
    let images: Vec<((u32, u32), &str)> = match image_name.as_str() {
        "150x110" => vec![((10, 6), "patches-150x110.f32")],
        "both" => vec![
            ((8, 6), "patches-128x96.f32"),
            ((10, 6), "patches-150x110.f32"),
        ],
        _ => vec![((8, 6), "patches-128x96.f32")],
    };
    // a synthetic grid (TENTA_E2E_GRID=WxH) for the speed rows of large images
    let synthetic: Option<(u32, u32)> = std::env::var("TENTA_E2E_GRID").ok().map(|v| {
        let (w, h) = v.split_once('x').expect("WxH");
        (w.parse().expect("width"), h.parse().expect("height"))
    });
    let images: Vec<((u32, u32), &str)> = match synthetic {
        Some(grid) => vec![(grid, "")],
        None => images,
    };
    let rows: usize = images.iter().map(|(g, _)| (g.0 * g.1 / 4) as usize).sum();
    let max_rows: usize = std::env::var("TENTA_E2E_ROWS")
        .ok()
        .map_or(256, |v| v.parse().expect("rows"));

    // the prompt, from the model's own tokenizer
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, &qwen),
        "{:?}",
        original.refusal()
    );
    let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
    let encoder = model.encoder_without_framing().expect("an encoder");
    let encode = |text: &str| encoder.encode(&PromptText::markup(text)).expect("encoded");
    assert_eq!(encode("<|image_pad|>"), vec![248_056]);
    let prefix = encode("<|im_start|>user\n<|vision_start|>");
    let suffix = encode(
        "<|vision_end|>Describe this image in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    let mut prompt = prefix.clone();
    for (at, (g, _)) in images.iter().enumerate() {
        if at > 0 {
            prompt.extend(encode("<|vision_end|><|vision_start|>"));
        }
        prompt.extend(std::iter::repeat_n(248_056_u32, (g.0 * g.1 / 4) as usize));
    }
    prompt.extend_from_slice(&suffix);
    let spell = |tokens: &[u32]| -> String {
        let bytes: Vec<u8> = tokens
            .iter()
            .flat_map(|token| model.token_bytes(*token).expect("a token's bytes"))
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    };

    let driver = Driver::load().expect("the driver");
    let card = driver.open(0).expect("a card");
    let mut tower = load_tower(&card, &mmproj, 1);

    // the text model on the same card
    let cards: Vec<u32> = std::env::var("TENTA_E2E_CARDS")
        .unwrap_or_else(|_| "0".to_owned())
        .split(',')
        .map(|c| c.trim().parse().expect("a card ordinal"))
        .collect();
    let mut file = GgufFile::open(&qwen).expect("the gguf");
    let shape = crate::engine::Engine::shape_of(&file).expect("a shape");
    let window = rows + 512;
    let blocks = window.div_ceil(16) + 1;
    let limits = EngineLimits {
        seats: 1,
        pool_blocks: blocks,
        max_blocks: blocks,
        max_rows,
        verify_lanes: 4,
        state_pages: 0,
        attention_accumulate: None,
    };
    let resident = if cards.len() == 1 {
        let mut engine =
            crate::engine::Engine::from_gguf(&card, &mut file, limits, None).expect("the engine");
        engine
            .set_half_prompt_attention(true)
            .expect("half prompt attention");
        NvidiaResidentEngine::Card(Box::new(engine))
    } else {
        drop(file);
        let opened: Vec<_> = cards
            .iter()
            .map(|c| {
                if *c == 0 {
                    card.clone()
                } else {
                    driver.open(*c).expect("a card")
                }
            })
            .collect();
        let mut group =
            crate::tp::TensorGroup::<crate::engine::Engine>::load(&opened, &qwen, limits, None)
                .expect("the tensor group");
        group
            .set_half_prompt_attention(true)
            .expect("half prompt attention");
        NvidiaResidentEngine::Group(Box::new(super::span::NvidiaTensorGroup::of_engine(
            group, opened, limits,
        )))
    };
    let mut text = ServedModel::new(resident, &shape, &limits).expect("a served text model");

    // the tower's rows for the images
    let started = Instant::now();
    for (grid, patches) in &images {
        let values = if patches.is_empty() {
            (0..(grid.0 * grid.1) as usize * 768)
                .map(|i| ((i * 2_654_435_761) % 2001) as f32 / 1000.0 - 1.0)
                .collect()
        } else {
            f32s(&evidence.join(patches))
        };
        assert_eq!(
            tower
                .encode_image(0, (768, grid.0 * grid.1), *grid, (&values, None))
                .expect("encoded"),
            u64::from(grid.0 * grid.1 / 4)
        );
    }
    println!(
        "tower {rows} rows ({} images): {:.1} ms",
        images.len(),
        started.elapsed().as_secs_f64() * 1e3
    );

    let cell = super::models::ServedCell::new(tower);
    let link = ImageLink {
        source: Arc::new(TowerRows::of(cell.clone()).expect("the tower")),
        placed: false,
        pad: 248_056,
        consumed: Arc::new(vec![AtomicUsize::new(0)]),
    };
    text.attach_images(Some(link), shape.hidden as usize)
        .expect("attached");
    // a decode before the prompt consumed the rows is refused by name
    let row_bytes = text.row_bytes();
    {
        let step = BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot: 0,
            token: 1,
            position: 0,
        };
        let mut presence = [0u8];
        let refused = text
            .decode_batched(&[step], &mut presence, row_bytes)
            .expect_err("rows-unconsumed");
        assert!(refused.to_string().contains("rows-unconsumed"), "{refused}");
        let pad = BatchedStepRepr {
            token: 248_056,
            ..step
        };
        assert!(
            text.decode_batched(&[pad], &mut presence, row_bytes)
                .is_err()
        );
        // a prompt that holds a pad in a chunk of one token, and one that puts text inside a run
        let lone = text
            .prefill(0, 0, &[248_056], row_bytes)
            .expect_err("a lone pad");
        assert!(lone.to_string().contains("rows-mismatch"), "{lone}");
        let torn = [prefix.as_slice(), &[248_056, 1000, 248_056]].concat();
        let torn = text
            .prefill(0, 0, &torn, row_bytes)
            .expect_err("text inside a run");
        assert!(torn.to_string().contains("rows-mismatch"), "{torn}");
    }
    let started = Instant::now();
    let mut logits = text
        .prefill(0, 0, &prompt, row_bytes)
        .expect("the prompt with an image");
    let prefill = started.elapsed().as_secs_f64();
    println!(
        "prefill with an image: {} tokens in {prefill:.3} s = {:.0} tok/s",
        prompt.len(),
        prompt.len() as f64 / prefill
    );
    let argmax = |row: &[f32]| -> u32 {
        row.iter()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |b, (i, v)| if *v > b.1 { (i, *v) } else { b },
            )
            .0 as u32
    };
    let mut answer = Vec::new();
    let mut position = prompt.len() as u64;
    let mut step_logits = vec![logits.clone()];
    let decode_started = Instant::now();
    for _ in 0..48 {
        let token = argmax(&logits);
        answer.push(token);
        if token == 248_046 || token == 248_044 {
            break;
        }
        let step = BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot: 0,
            token,
            position,
        };
        let mut presence = [0u8];
        logits = text
            .decode_batched(&[step], &mut presence, row_bytes)
            .expect("a decode step");
        step_logits.push(logits.clone());
        position += 1;
    }
    let decode_seconds = decode_started.elapsed().as_secs_f64();
    println!(
        "decode after the image: {} steps in {decode_seconds:.3} s = {:.1} tok/s",
        answer.len() - 1,
        (answer.len() - 1) as f64 / decode_seconds
    );
    println!("ANSWER: {}", spell(&answer));

    // speculation: the model's own continuation verified in one pass is the decode steps' rows, bit for bit
    let chain: Vec<u32> = answer.iter().copied().take(8).collect();
    text.release_seat(0).expect("released");
    text.prefill(0, 0, &prompt, row_bytes)
        .expect("the prompt again");
    let verified = text
        .verify_rows(
            &[super::serving::RunIn {
                slot: 0,
                first: prompt.len() as u64,
                tokens: chain.clone(),
            }],
            row_bytes * chain.len(),
        )
        .expect("a verify pass beside an image");
    let vocabulary = row_bytes / 4;
    for (i, row) in verified.chunks(vocabulary).enumerate() {
        assert_eq!(
            row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            step_logits[i + 1]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "verify row {i} is the decode step's row"
        );
    }
    text.commit_verified(&[(0, chain.len() as u64)])
        .expect("committed");
    println!(
        "verify beside the image: {} rows bit-equal to the decode steps",
        chain.len()
    );

    // decode speed after the image: 64 steps after 6 warm ones, the greedy token each step (end markers ignored)
    let time_decode =
        |text: &mut ServedModel<NvidiaResidentEngine>, label: &str, prompt: &[u32]| {
            text.release_seat(0).expect("released");
            let mut logits = text.prefill(0, 0, prompt, row_bytes).expect("the prompt");
            let mut position = prompt.len() as u64;
            let mut started = Instant::now();
            for step in 0..70 {
                if step == 6 {
                    started = Instant::now();
                }
                let step_repr = BatchedStepRepr {
                    struct_size: std::mem::size_of::<BatchedStepRepr>(),
                    slot: 0,
                    token: argmax(&logits),
                    position,
                };
                let mut presence = [0u8];
                logits = text
                    .decode_batched(&[step_repr], &mut presence, row_bytes)
                    .expect("a decode step");
                position += 1;
            }
            let seconds = started.elapsed().as_secs_f64();
            println!(
                "decode {label}: 64 steps in {seconds:.3} s = {:.1} tok/s",
                64.0 / seconds
            );
        };
    time_decode(&mut text, "after the image", &prompt);

    // the same length of plain text, for the speed rows
    text.release_seat(0).expect("released");
    let plain: Vec<u32> = prompt
        .iter()
        .map(|t| if *t == 248_056 { 1000 } else { *t })
        .collect();
    let started = Instant::now();
    text.attach_images(None, 0).expect("detached");
    text.prefill(0, 0, &plain, row_bytes)
        .expect("the plain prompt");
    let plain_seconds = started.elapsed().as_secs_f64();
    println!(
        "prefill text-only, same length: {} tokens in {plain_seconds:.3} s = {:.0} tok/s",
        plain.len(),
        plain.len() as f64 / plain_seconds
    );
    time_decode(&mut text, "text-only", &plain);
}

/// **The Q8_0 mmproj of the same tower encodes the retained images as the BF16 one does, up to its quantization**
/// (`qwen3vl-vision-tower` version 2): both files are admitted, written and sealed through the same words, the engine widens
/// the Q8_0 matrices (and the `F16` ones whose rows are not a multiple of 32) at the seal, and the rows of each retained image
/// are compared with the BF16 tower's and with libmtmd's. The difference is the quantization of the weights and nothing else:
/// the dequantization is `f32(scale) * f32(code)`, exact. Prints the rows' cosine and relative L2, the card memory each tower
/// holds and the milliseconds an image takes (median of 9 after 3 warm-up runs).
///
/// **Mutation.** Read a block's scale from the wrong half of its 34 bytes, or skip the scale: the cosine falls far below
/// 0.99; admit a Q8_0 tensor the profile's version 1 describes: the BF16 file's manifest changes.
#[test]
#[ignore = "reads both mmproj files (TENTA_MMPROJ_BF16, TENTA_MMPROJ_Q8) and opens a card (hardware)"]
fn a_q8_tower_encodes_the_retained_images_as_the_bf16_tower_does() {
    use std::time::Instant;
    let (Ok(bf16), Ok(q8)) = (
        std::env::var("TENTA_MMPROJ_BF16").map(PathBuf::from),
        std::env::var("TENTA_MMPROJ_Q8").map(PathBuf::from),
    ) else {
        skipped!("names no mmproj files (TENTA_MMPROJ_BF16, TENTA_MMPROJ_Q8)");
        return;
    };
    let (artifact, _) =
        tenta_serving::vision_artifact::vision_artifact_from_path(&q8).expect("the Q8_0 artifact");
    assert_eq!(
        artifact.manifest.profile.version, 2,
        "a Q8_0 file is version 2"
    );
    let (artifact_bf16, _) = tenta_serving::vision_artifact::vision_artifact_from_path(&bf16)
        .expect("the BF16 artifact");
    assert_eq!(
        artifact_bf16.manifest.profile.version, 1,
        "a BF16 file stays version 1"
    );
    println!(
        "weights arena: BF16 {} bytes, Q8_0 {} bytes",
        artifact_bf16
            .metadata
            .sources
            .iter()
            .filter(|s| s.destination_span == 0)
            .map(|s| s.destination_length)
            .sum::<u64>(),
        artifact
            .metadata
            .sources
            .iter()
            .filter(|s| s.destination_span == 0)
            .map(|s| s.destination_length)
            .sum::<u64>()
    );
    let evidence = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../evidence/TF-P02-104/qwen-vl-reference");
    let driver = Driver::load().expect("the driver");
    let card = driver.open(0).expect("a card");
    let mut rows_of = Vec::new();
    for (label, path) in [("bf16", &bf16), ("q8_0", &q8)] {
        let before = card.free_memory().expect("free memory");
        let mut served = load_tower(&card, path, 2);
        let held = before.saturating_sub(card.free_memory().expect("free memory"));
        println!("{label}: card memory the tower holds {} MiB", held >> 20);
        let mut images = Vec::new();
        for (grid, patches, oracle) in [
            ((8, 6), "patches-128x96.f32", "emb-128x96.f32"),
            ((10, 6), "patches-150x110.f32", "emb-150x110-tip.f32"),
        ] {
            let values = f32s(&evidence.join(patches));
            let mut milliseconds = Vec::new();
            for run in 0..12 {
                let started = Instant::now();
                served
                    .encode_image(0, (768, grid.0 * grid.1), (grid.0, grid.1), (&values, None))
                    .expect("encoded");
                milliseconds.push(started.elapsed().as_secs_f64() * 1e3);
                if run < 11 {
                    served.drop_cross(0).expect("dropped");
                }
            }
            let NvidiaResidentEngine::Vision(engine) = served.engine() else {
                unreachable!()
            };
            let mine: Vec<f32> = engine
                .read_rows(0)
                .expect("rows")
                .into_iter()
                .map(half)
                .collect();
            served.drop_cross(0).expect("dropped");
            milliseconds.drain(..3);
            milliseconds.sort_by(f64::total_cmp);
            let errors = row_errors(&mine, &f32s(&evidence.join(oracle)), 5120);
            let worst = errors.iter().map(|e| e.0).fold(1.0_f64, f64::min);
            let largest = errors.iter().map(|e| e.1).fold(0.0_f64, f64::max);
            println!(
                "{label} {patches}: {} rows, against libmtmd worst cosine {worst:.7}, worst rel L2 {largest:.3e}; {:.2} ms an image (median of 9)",
                errors.len(),
                milliseconds[4]
            );
            assert!(worst >= 0.99, "{label} {patches}: cosine {worst}");
            images.push(mine);
        }
        rows_of.push(images);
    }
    for (index, (a, b)) in rows_of[0].iter().zip(&rows_of[1]).enumerate() {
        let errors = row_errors(b, a, 5120);
        let worst = errors.iter().map(|e| e.0).fold(1.0_f64, f64::min);
        let largest = errors.iter().map(|e| e.1).fold(0.0_f64, f64::max);
        println!(
            "image {index}: Q8_0 against BF16 tower, worst cosine {worst:.7}, worst rel L2 {largest:.3e}"
        );
        assert!(worst >= 0.99, "image {index}: cosine {worst}");
    }
}

/// **A window stopped at its blocks' ends leaves the bits of a whole one** (ABI 91). Every call but the
/// last is refused by the tower's own sentence; another seat's window between two segments, and a seat given back, make
/// the first begin again; and the rows are bit for bit those of one call.
///
/// **Mutation.** Begin a segment a block late, run one twice, or go on with a window whose seat was given back: the rows
/// are another picture's, or none.
#[test]
#[ignore = "reads Nano's and Qwen 3.8's mmproj and opens a card (hardware)"]
fn a_window_stopped_at_its_blocks_ends_leaves_the_bits_of_a_whole_one() {
    let card = Driver::load()
        .and_then(|driver| driver.open(0))
        .expect("a card");
    let nano = "whole/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf";
    stops_leave_the_bits(&card, nano, 588);
    let qwen = "mmproj-dl/mmproj-Qwen3.8-27B-BF16.gguf";
    stops_leave_the_bits(&card, qwen, 768);
}

/// The tower of the test model `path`, whose patch is `values` numbers, stopped and gone on with as the test above says.
fn stops_leave_the_bits(card: &std::sync::Arc<crate::driver::Card>, path: &str, values: u32) {
    let mut served = load_tower(card, tenta_test_models::path(path).as_ref(), 2);
    let waves = |patches: u32, step: f32| -> Vec<f32> {
        (0..patches * values)
            .map(|value| (value as f32 * step).sin())
            .collect()
    };
    let (own, other) = (waves(64 * 48, 0.037), waves(16 * 8, 0.053));
    let own = ((64, 48), own.as_slice());
    let other = ((16, 8), other.as_slice());
    // a window of `slot` under `budget` until it ends: the calls it took and the seat's rows
    let run = |served: &mut ServedModel<NvidiaResidentEngine>,
               slot: u32,
               (grid, patches): ((u32, u32), &[f32]),
               budget: Option<std::time::Duration>| {
        let mut calls = 1;
        while let Err(refusal) =
            served.encode_image(slot, (values, grid.0 * grid.1), grid, (patches, budget))
        {
            assert_eq!(
                refusal.to_string(),
                tenta_device::plugin::repr::TOWER_PASS_CUT
            );
            calls += 1;
            assert!(calls <= 40, "the pass does not go on");
        }
        let NvidiaResidentEngine::Vision(engine) = served.engine() else {
            panic!("a vision tower");
        };
        (calls, engine.read_rows(slot as usize).expect("rows"))
    };
    let least = Some(std::time::Duration::from_millis(1));
    let (_, whole) = run(&mut served, 0, own, None);
    let (_, beside) = run(&mut served, 1, other, None);
    served.drop_cross(0).expect("given back");
    let (calls, rows) = run(&mut served, 0, own, least);
    assert!(calls > 2 && rows == whole, "{path}: {calls} segments");
    for given_back in [false, true] {
        served.drop_cross(0).expect("given back");
        for _ in 0..3 {
            let ((across, down), patches) = own;
            served
                .encode_image(0, (values, across * down), own.0, (patches, least))
                .expect_err("a segment");
        }
        if given_back {
            served.drop_cross(0).expect("given back");
        } else {
            served.drop_cross(1).expect("given back");
            assert!(run(&mut served, 1, other, None).1 == beside, "{path}");
        }
        let (again, rows) = run(&mut served, 0, own, least);
        assert!(
            again > calls - 3 && rows == whole,
            "{path}: {again} segments"
        );
        println!("{path}: {calls} segments, {again} again (given back: {given_back})");
    }
}

/// **Nano's tower answers the CPU oracle's rows** from its `Q8_0` mmproj, through the whole resident path: a picture of
/// smooth waves and one of printed-like steps, wider than high and the other way round, one behind another in one seat.
/// The oracle's products are `f32`, so a row is held to a cosine, not to its bits.
///
/// **Mutation.** Turn a key by its column where its row stands, leave the merger's second line out, or lay a panel's codes
/// a row further: the rows are not the oracle's.
#[test]
#[ignore = "reads Nano's 1.2 GB mmproj and opens a card (hardware)"]
fn nanos_tower_answers_the_oracles_rows() {
    let path = tenta_test_models::path("whole/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf");
    let picture = |across: usize, down: usize, steps: bool| -> Vec<f32> {
        (0..across * down * 588)
            .map(|value| {
                let (patch, own) = (value / 588, value % 588);
                let x = (patch % across * 14 + own % 14) as f32;
                let y = (patch / across * 14 + own % 196 / 14) as f32;
                let wave = (x * 0.05 + (own / 196) as f32).sin() + (y * 0.031).cos();
                if steps { wave.signum() * 1.7 } else { wave }
            })
            .collect()
    };
    let windows = [(16, 6, false), (6, 12, true)]
        .map(|(across, down, steps)| (across, down, picture(across, down, steps)));
    let named = windows
        .each_ref()
        .map(|(across, down, patches)| (*across, *down, patches.as_slice()));
    let oracle = tenta_vision_tower::nemochonk_rows(path, &named).expect("the oracle");
    let card = Driver::load()
        .and_then(|driver| driver.open(0))
        .expect("a card");
    let mut served = load_tower(&card, path.as_ref(), 2);
    for (across, down, patches) in named {
        let grid = (across as u32, down as u32);
        let written = served
            .encode_image(1, (588, grid.0 * grid.1), grid, (patches, None))
            .expect("encoded");
        assert_eq!(written as usize, across * down / 4 + down / 2 - 1);
    }
    let region = served.cross_region();
    region.admit().expect("the region the host asks for");
    assert_eq!((region.cross_positions, region.frames), (3079, 12_100));
    let NvidiaResidentEngine::Vision(engine) = served.engine() else {
        panic!("a vision tower");
    };
    let rows = engine.read_rows(1).expect("rows");
    let mine: Vec<f32> = rows.into_iter().map(half).collect();
    let cosines: Vec<f64> = row_errors(&mine, &oracle.concat(), 3072)
        .into_iter()
        .map(|own| own.0)
        .collect();
    assert!(cosines.iter().all(|own| *own >= 0.9999), "{cosines:.5?}");
}
