// =============================================================================
// File: admit-frozen-model.rs
// Description: Admits a frozen model file through the serving core and prints what admission read
//              out of it: profile, rotary base, vocabulary, tokenizer algorithm and one tensor.
// Example: cargo run -p tenta-serving --example admit-frozen-model -- <test models>/bench/bielik-11b-Q4_K_M.gguf
// =============================================================================

//! The proof that `AdmittedModel::admit` is admission and not a rename.
//!
//! It opens the file the way the serving core opens it — profile identified from the file's own
//! length against `FrozenModelProfile::file_len`, then checked exactly by `FrozenGguf::open`, then
//! the model's own tokenizer built from the same file — and prints what came out. Nothing here
//! reaches a device: every number below is host work, so this runs without a GPU lease.
//!
//! It also encodes and decodes one prompt through the model's own tokenizer, and reports the
//! leading-space policy the stream produced, because that is the one place where the bytes a client
//! is shown can differ from the bytes a constraint validated.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;
use tenta_serving::model::{AdmittedModel, LeadingSpacePolicy};
use tenta_serving::ports::{PromptEncoder, PromptText};

const PROMPT: &str = "Ala ma kota";

fn main() -> ExitCode {
    let Some(path) = std::env::args().nth(1).map(PathBuf::from) else {
        eprintln!("usage: admit-frozen-model <path to a frozen .gguf>");
        return ExitCode::FAILURE;
    };
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    match run(&mut original, &path) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("admit_frozen_model refused: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(
    original: &mut tenta_serving::model::ModelAdmissionBody,
    path: &std::path::Path,
) -> Result<(), String> {
    let started = Instant::now();
    if !AdmittedModel::identify(original, path) {
        return Err(original.refusal().map_or_else(
            || "the original identification did not complete".to_owned(),
            |cause| cause.to_string(),
        ));
    }
    let identified = original
        .identified_profile()
        .ok_or("the original profile is absent")?;
    let identify_ms = started.elapsed().as_secs_f64() * 1.0e3;
    println!("admit_frozen_model file={}", path.display());
    println!("admit_frozen_model identified_profile={identified:?} identify_ms={identify_ms:.3}");

    let started = Instant::now();
    if !AdmittedModel::admit(original, path) {
        return Err(original.refusal().map_or_else(
            || "the original admission did not complete".to_owned(),
            |cause| cause.to_string(),
        ));
    }
    let model = original.model().ok_or("the original model is absent")?;
    println!(
        "admit_frozen_model admit_ms={:.1}",
        started.elapsed().as_secs_f64() * 1.0e3
    );
    println!("admit_frozen_model admitted_profile={:?}", model.profile());
    println!(
        "admit_frozen_model rope_frequency_base={:.1}",
        model.rope_frequency_base()
    );
    println!(
        "admit_frozen_model vocabulary={} end_of_sequence={} algorithm={:?}",
        model.vocabulary_size().map_err(|cause| cause.to_string())?,
        model.end_of_sequence(),
        model
            .tokenizer()
            .map_err(|cause| cause.to_string())?
            .algorithm(),
    );

    // The head: `output.weight`, or — for a file that carries none, as the dense `qwen3` encoder
    // identities do — the embedding table the head is tied to.
    let head_name = if model.tensor("output.weight").is_ok() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let head = model
        .tensor(head_name)
        .map_err(|refusal| refusal.to_string())?;
    let rows = head.dimension(1).map_err(|refusal| refusal.to_string())?;
    let columns = head.dimension(0).map_err(|refusal| refusal.to_string())?;
    println!(
        "admit_frozen_model tensor={head_name} rows={rows} columns={columns} quantization={:?}",
        head.quantization()
    );
    // One bounded read, to show the reader really reads: the first sixteen bytes of the head.
    let first = head.read(0, 16).map_err(|refusal| refusal.to_string())?;
    println!("admit_frozen_model tensor={head_name} first_16_bytes={first:02x?}");

    // Step 5, over the model's own tokenizer, through the port the entry drives.
    //
    // Both framings are reported, and a refusal of either is printed rather than swallowed: a file
    // that declares no framing has to say so out loud, because the alternative is an encoder that
    // picks one.
    match model
        .encoder()
        .and_then(|encoder| encoder.encode(&PromptText::markup(PROMPT)))
    {
        Ok(tokens) => println!("admit_frozen_model framing=as-model-declares tokens={tokens:?}"),
        Err(refusal) => println!("admit_frozen_model framing=as-model-declares refused={refusal}"),
    }
    let tokens = model
        .encoder_without_framing()
        .and_then(|encoder| encoder.encode(&PromptText::markup(PROMPT)))
        .map_err(|refusal| refusal.to_string())?;
    println!("admit_frozen_model prompt={PROMPT:?} framing=none tokens={tokens:?}");

    // The verbatim stream, piece by piece, and the leading-space question answered once for the
    // whole stream rather than per piece.
    let mut policy = LeadingSpacePolicy::NoPieceYet;
    let mut verbatim: Vec<u8> = Vec::new();
    for token in &tokens {
        let bytes = model
            .token_bytes(*token)
            .map_err(|refusal| refusal.to_string())?;
        let invisible = model
            .spells_nothing_visible(*token)
            .map_err(|refusal| refusal.to_string())?;
        if !invisible {
            policy = policy.observe(&bytes);
        }
        verbatim.extend(bytes);
    }
    println!(
        "admit_frozen_model verbatim={:?}",
        String::from_utf8_lossy(&verbatim)
    );
    println!(
        "admit_frozen_model leading_space_policy={} reader_text_would_lose_a_byte={}",
        policy.as_str(),
        policy.reader_text_would_lose_a_byte()
    );
    Ok(())
}
