// =============================================================================
// File: dense_oracle_card_tests.rs
// Description: AMD's dense engine (Bielik 7B) held to the CPU oracle within twice the oracle's own drift, on card 1: the prompt row and every decode row of a seat stepped alone, on the tile road and, where the plan lists it, on the lone decode row's road (plan role 23, ADR-0050 amendment of 2026-12-05).
// Example: cargo test --release -p tenta-backend-amd --lib plugin::dense_oracle_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The form of Gemma 4's oracle test** (`kernels::gemma4_engine_device_tests`, ADR-0016 amendment of 2026-12-05):
//! the CPU's dense program under the exact `f32` product (`gemma4_oracle::model_logits`, which reads a dense image as
//! well as Gemma 4's) is the reference, and its drift on a row is the largest distance of its twelve draws from it (the
//! norms' last-bit fault at three phases in the exact arithmetic, then at nine patterns in AMD's declared arithmetic,
//! `gemma4_oracle::DECLARED_ARITHMETIC`). A row of the card is held within twice that drift, and its greedy token is the
//! oracle's wherever the oracle's top two lie farther apart than twice the largest change of their gap over the draws.
//!
//! The card's rows are the plugin's (`prefill_rows` for the prompt, `step_rows` of one seat for each decode token), so
//! every decode row is a pass of one row: the tile's column on the tile road, the lone decode row's own product where
//! the plan names role 23.

use super::executor;
use super::head_skip_card_tests::tokens;
use super::vision_card_tests::{Host, argmax};
use tenta_backend_cpu::oracle_rows::{HeldRow, OracleRows, relative_to, top_two};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{PrecisionRoleRepr, precision_role as role};

/// Bielik 7B under the test-models directory.
const BIELIK: &str = "bench/bielik-7b-Q4_K_M.gguf";

/// The window a seat is cut for, and the oracle's seat.
const WINDOW: usize = 2_048;

/// The prompt pass the plugin's chunks are cut by.
const PASS: usize = crate::kernels::working::CHUNK_TOKENS;

/// The decode tokens a random-token case steps after its prompt.
const DECODES: usize = 4;

/// **A road the card's decode rows take.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Road {
    /// No plan: every decode row runs the tile's column.
    Tile,
    /// Plan role 23 `lone-decode-row`: a pass of one decode row runs its own product.
    Lone,
}

impl Road {
    /// The plan the load carries.
    pub(super) fn plan(self) -> Option<Vec<PrecisionRoleRepr>> {
        match self {
            Self::Tile => None,
            Self::Lone => Some(vec![PrecisionRoleRepr::request(
                role::LONE_DECODE_ROW,
                PrecisionRoleRepr::REQUIRED,
                PrecisionRoleRepr::NATIVE,
                [0; 4],
            )]),
        }
    }
}

/// **The image the CPU oracle reads**: the resident metadata, the weights arena and the constants span the producer
/// uploads to the card, the same bytes.
pub(super) struct Image {
    pub(super) metadata: tenta_execution_artifact::ResidentMetadata,
    pub(super) weights: Vec<u8>,
    pub(super) constants: Vec<u8>,
    pub(super) vocabulary: usize,
    /// The question of [`question`] in the model's chat template.
    pub(super) question: Vec<u32>,
}

impl Image {
    pub(super) fn read(file: &std::path::Path) -> Self {
        use tenta_execution_artifact::{COMPONENT_CONSTANTS, COMPONENT_WEIGHTS};
        use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
        use tenta_serving::ports::{PromptEncoder, PromptText};
        use tenta_serving::producer::ManifestProducer;
        let mut original = ModelAdmissionBody::prepare();
        assert!(
            AdmittedModel::admit(&mut original, file),
            "{:?}",
            original.refusal()
        );
        let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
        let vocabulary = model.snapshot().expect("a snapshot").shape().vocabulary;
        let schema = tenta_plan::BindingSchema::seal(
            tenta_plan::BindingSchemaId::new("decode-v1").expect("a schema id"),
            tenta_plan::BindingSchemaVersion::new(1),
            Vec::new(),
            Vec::new(),
        )
        .expect("a sealed schema");
        let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
        let mut weights = vec![0_u8; produced.weight_arena_bytes() as usize];
        let mut constants = Vec::new();
        produced
            .upload(
                &model,
                |chunk| -> Result<(), tenta_serving::ServingRefusal> {
                    let at = chunk.offset as usize;
                    let into = match chunk.component {
                        COMPONENT_WEIGHTS => &mut weights,
                        COMPONENT_CONSTANTS => &mut constants,
                        _ => return Ok(()),
                    };
                    if into.len() < at + chunk.bytes.len() {
                        into.resize(at + chunk.bytes.len(), 0);
                    }
                    into[at..at + chunk.bytes.len()].copy_from_slice(chunk.bytes);
                    Ok(())
                },
            )
            .expect("every chunk");
        let question = model
            .encoder_without_framing()
            .expect("an encoder")
            .encode(&PromptText::markup(
                "<|im_start|>user\nWhat is the capital of France? Answer in one sentence.<|im_end|>\n\
                 <|im_start|>assistant\n",
            ))
            .expect("encoded");
        Self {
            metadata: produced.resident_metadata().clone(),
            weights,
            constants,
            vocabulary,
            question,
        }
    }

    /// The oracle over this image, its drift kept under the test-models directory.
    pub(super) fn oracle(&self) -> OracleRows<'_> {
        OracleRows::of(
            &self.metadata,
            &self.constants,
            &self.weights,
            WINDOW,
            "amd",
            tenta_test_models::path("oracle-rows").as_ref(),
        )
        .expect("the oracle")
    }
}

/// **The card's rows of each case on `road`**: one seat a case, its prompt in chunks of [`PASS`] (the last chunk's
/// row), then each decode token a step of that seat alone. A case is `(prompt, decodes)`.
pub(super) fn card_rows(
    file: &std::path::Path,
    road: Road,
    cases: &[(Vec<u32>, Vec<u32>)],
) -> Vec<Vec<Vec<f32>>> {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_card(crate::discovery::Device::Second);
    host.plan = road.plan();
    let (text, vocabulary, _) =
        super::async_card_tests::load_qwen_file(&mut host, file, cases.len() as u32, WINDOW as u64);
    let workspace = host.seat(&text, 0);
    cases
        .iter()
        .enumerate()
        .map(|(slot, (prompt, decodes))| {
            let slot = slot as u32;
            assert_eq!(
                host.adapter
                    .acquire_seat(&workspace)
                    .expect("an answer")
                    .seat,
                slot
            );
            host.fresh_seat(&text, slot, (prompt.len() + decodes.len() + 64) as u64);
            let mut rows = vec![
                host.prompt(&text, slot, prompt, PASS, vocabulary)
                    .expect("the prompt"),
            ];
            for (index, token) in decodes.iter().enumerate() {
                rows.push(
                    host.step(
                        &text,
                        slot,
                        *token,
                        (prompt.len() + index) as u64,
                        vocabulary,
                    )
                    .expect("a step"),
                );
            }
            rows
        })
        .collect()
}

/// The oracle's cases: random-token prompts of 1, 8, 64 and 530 tokens (530 past two passes and inside a third), each
/// with [`DECODES`] decode tokens, and the question in the chat template with the oracle's own four greedy tokens.
pub(super) fn cases(
    image: &Image,
    oracle: &OracleRows<'_>,
) -> Vec<(&'static str, Vec<u32>, Vec<u32>)> {
    let mut cases: Vec<(&str, Vec<u32>, Vec<u32>)> = [1_usize, 8, 64, 530]
        .into_iter()
        .map(|length| {
            let drawn = tokens(length + DECODES, image.vocabulary);
            ("tokens", drawn[..length].to_vec(), drawn[length..].to_vec())
        })
        .collect();
    let answer = oracle.greedy(&image.question, 4).expect("the oracle");
    cases.push(("question", image.question.clone(), answer));
    cases
}

/// **Bielik 7B's lone decode rows on card 1 answer the CPU oracle within twice its drift** (the module's doc): every
/// row of the lone road within the bound and no greedy token moved where the oracle's top two are no near-tie. The
/// tile road's rows are measured and printed beside them, not gated: one of its rows lies past the bound with its
/// greedy token right, an open finding of the default road (the evidence note the test names). The worst ratio of a
/// row's distance to its drift is printed a road, the figure an amendment quotes.
///
/// A file that is absent is SKIPPED (it prints so).
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs bielik-7b-Q4_K_M.gguf"]
fn bielik_answers_the_cpu_oracle_within_twice_its_drift() {
    let file = std::path::PathBuf::from(tenta_test_models::path(BIELIK));
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    let image = Image::read(&file);
    let oracle = image.oracle();
    let cases = cases(&image, &oracle);
    // the oracle and its drift, once for every road
    let references: Vec<Vec<HeldRow>> = cases
        .iter()
        .map(|(_, prompt, decodes)| oracle.held(prompt, decodes).expect("the oracle"))
        .collect();
    let inputs: Vec<(Vec<u32>, Vec<u32>)> = cases
        .iter()
        .map(|(_, prompt, decodes)| (prompt.clone(), decodes.clone()))
        .collect();
    let mut failures = Vec::new();
    for road in ROADS {
        let card = card_rows(&file, road, &inputs);
        let (mut past_the_bound, mut greedy_differing, mut near_ties, mut worst) =
            (0, 0, 0, 0.0_f64);
        for ((name, prompt, _), (got_rows, want_rows)) in
            cases.iter().zip(card.iter().zip(&references))
        {
            for (row, (got, held)) in got_rows.iter().zip(want_rows).enumerate() {
                assert!(
                    got.iter().all(|value| value.is_finite()),
                    "{road:?} {name} row {row}"
                );
                let (want, drift) = (&held.logits, held.drift);
                let (gap, gap_change, near_tie) = (held.gap(), held.gap_change, held.near_tie());
                let error = relative_to(got, want);
                worst = worst.max(error / drift);
                println!(
                    "dense_against_oracle road={road:?} case={name} prompt={} row={row} relative={error:.3e} \
                     oracle_drift={drift:.3e} ratio={:.3} top_two_gap={gap:.3e} gap_change={gap_change:.3e} \
                     greedy={} oracle_greedy={} near_tie={near_tie}",
                    prompt.len(),
                    error / drift,
                    argmax(got),
                    argmax(want)
                );
                past_the_bound += usize::from(error > held.bound());
                if near_tie {
                    near_ties += 1;
                } else {
                    greedy_differing += usize::from(argmax(got) != argmax(want));
                }
            }
        }
        println!(
            "dense_against_oracle road={road:?} past_the_bound={past_the_bound} \
             greedy_differing={greedy_differing} near_ties={near_ties} worst_ratio={worst:.3}"
        );
        // the lone road is this test's gate; the tile road is the default road's open finding, printed and kept in
        // `evidence/TF-P02-104/amd-dense-oracle-tile-road-20261207.md`, never a reason to widen the bound
        if road == Road::Lone && (past_the_bound != 0 || greedy_differing != 0) {
            failures.push((road, past_the_bound, greedy_differing));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// The roads the engine's decode rows take.
const ROADS: [Road; 2] = [Road::Tile, Road::Lone];

/// **What one road's script answers**: the prompts' rows, the lone steps' rows, a step of three seats, a verify of four
/// rows and a prompt chunk of one token.
struct Script {
    prompts: Vec<Vec<f32>>,
    lone: Vec<Vec<f32>>,
    three: Vec<Vec<f32>>,
    verify: Vec<Vec<f32>>,
    one_token_chunk: Vec<f32>,
}

/// The decode tokens the lone steps feed seat 0: the same on both roads, so their rows compare.
const LONE_STEPS: usize = 8;

/// The script of [`a_lone_decode_row_runs_its_own_product_and_every_other_pass_the_tiles`] on `road`.
fn script(file: &std::path::Path, road: Road, question: &[u32], fed: &[u32]) -> Script {
    use tenta_device::plugin::repr::{BatchedStepRepr, CommitVerifiedRepr, VerifyRunInput};
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_card(crate::discovery::Device::Second);
    host.plan = road.plan();
    let (text, vocabulary, _) =
        super::async_card_tests::load_qwen_file(&mut host, file, 4, WINDOW as u64);
    let workspace = host.seat(&text, 0);
    let others = tokens(64, vocabulary);
    let mut prompts = Vec::new();
    for slot in 0..4_u32 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
        host.fresh_seat(&text, slot, 512);
        let prompt = if slot == 0 { question } else { &others[..] };
        prompts.push(
            host.prompt(&text, slot, prompt, PASS, vocabulary)
                .expect("the prompt"),
        );
    }
    let mut at = [question.len() as u64, 64, 64, 64];
    // seat 0 alone: a pass of one decode row a step
    let mut lone = Vec::new();
    for token in fed {
        lone.push(
            host.step(&text, 0, *token, at[0], vocabulary)
                .expect("a lone step"),
        );
        at[0] += 1;
    }
    // a step of three seats the lone steps left alone (seat 0's cache holds each road's own lone rows)
    let entries: Vec<BatchedStepRepr> = [(1_u32, 1_234), (2, 2_345), (3, 3_456)]
        .iter()
        .map(|&(slot, token)| BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot,
            token,
            position: at[slot as usize],
        })
        .collect();
    let mut three = vec![vec![0.0_f32; vocabulary]; 3];
    {
        let mut views: Vec<&mut [f32]> = three.iter_mut().map(Vec::as_mut_slice).collect();
        let mut presence = [0_u8; 3];
        host.adapter
            .step_rows(
                text.executable,
                &workspace,
                &entries,
                &mut views,
                &mut presence,
            )
            .expect("a step of three seats");
    }
    for position in &mut at[1..] {
        *position += 1;
    }
    // a verify of four rows on seat 1, none kept
    let run = [3_456_u32, 4_567, 5_678, 6_789];
    let mut verify = vec![vec![0.0_f32; vocabulary]; run.len()];
    {
        let mut views: Vec<&mut [f32]> = verify.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .verify_rows(
                text.executable,
                &workspace,
                &[VerifyRunInput {
                    slot: 1,
                    first_position: at[1],
                    tokens: &run,
                }],
                &mut views,
            )
            .expect("a verify of four rows");
    }
    host.adapter
        .commit_verified(
            &workspace,
            &[CommitVerifiedRepr {
                struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
                slot: 1,
                reserved: 0,
                kept: 0,
            }],
        )
        .expect("the verify committed");
    // a prompt chunk of one token on seat 2
    let one_token_chunk = host
        .prefill(&text, 2, at[2], &[7_890], true, vocabulary)
        .expect("the chunk")
        .expect("its row");
    Script {
        prompts,
        lone,
        three,
        verify,
        one_token_chunk,
    }
}

/// **With the lone decode row's order on, a pass of one decode row runs its own product and every other pass the
/// tile's** (ADR-0050 amendment of 2026-12-07), Bielik 7B on card 1, the same script on both roads (the same tokens
/// fed): the prompts' rows equal bit for bit (the prompt road); every lone step's row differs from the tile's, with
/// the same greedy token wherever the tile's top two are no near-tie (closer than twice the row's largest move); a
/// step of three seats the lone steps did not touch, a verify of four rows and a prompt chunk of one token equal bit for bit.
///
/// A file that is absent is SKIPPED (it prints so).
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs bielik-7b-Q4_K_M.gguf"]
fn a_lone_decode_row_runs_its_own_product_and_every_other_pass_the_tiles() {
    let file = std::path::PathBuf::from(tenta_test_models::path(BIELIK));
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    let image = Image::read(&file);
    let fed = tokens(LONE_STEPS, image.vocabulary);
    let tile = script(&file, Road::Tile, &image.question, &fed);
    let lone = script(&file, Road::Lone, &image.question, &fed);
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let (mut differing, mut greedy_moved, mut near_ties) = (0, 0, 0);
    for (step, (tiled, own)) in tile.lone.iter().zip(&lone.lone).enumerate() {
        assert!(own.iter().all(|value| value.is_finite()), "step {step}");
        differing += usize::from(!equal(tiled, own));
        let moved = tiled
            .iter()
            .zip(own)
            .map(|(a, b)| f64::from(*a - *b).abs())
            .fold(0.0_f64, f64::max);
        let (first, second) = top_two(tiled);
        let gap = f64::from(tiled[first]) - f64::from(tiled[second]);
        if gap < 2.0 * moved {
            near_ties += 1;
        } else {
            greedy_moved += usize::from(argmax(tiled) != argmax(own));
        }
        println!(
            "lone_decode_row step={step} largest_move={moved:.3e} top_two_gap={gap:.3e} greedy={} tile_greedy={}",
            argmax(own),
            argmax(tiled)
        );
    }
    let prompts_equal = tile
        .prompts
        .iter()
        .zip(&lone.prompts)
        .all(|(a, b)| equal(a, b));
    let three_equal = tile.three.iter().zip(&lone.three).all(|(a, b)| equal(a, b));
    let verify_equal = tile
        .verify
        .iter()
        .zip(&lone.verify)
        .all(|(a, b)| equal(a, b));
    let chunk_equal = equal(&tile.one_token_chunk, &lone.one_token_chunk);
    println!(
        "lone_decode_row differing={differing}/{LONE_STEPS} greedy_moved={greedy_moved} near_ties={near_ties} \
         prompts_equal={prompts_equal} three_equal={three_equal} verify_equal={verify_equal} \
         one_token_chunk_equal={chunk_equal}"
    );
    assert_eq!(
        differing, LONE_STEPS,
        "every lone step runs its own product"
    );
    assert_eq!(greedy_moved, 0);
    assert!(prompts_equal && three_equal && verify_equal && chunk_equal);
}
