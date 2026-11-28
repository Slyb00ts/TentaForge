// =============================================================================
// File: model-declared-template.rs
// Description: What each frozen file declares under `tokenizer.chat_template`, and what step 4
//              renders — or refuses — for it. Read off the files themselves, with no device.
// Example: cargo run -p tenta-serving --example model-declared-template
// =============================================================================

//! **The measurement `TF-P02-022` needed and nobody had taken.**
//!
//! Chapter 20 puts the conversation template inside the model configuration, and both frozen files
//! carry one. Nothing read it: `tenta-tokenizer` reduced `tokenizer.chat_template` to a digest and
//! dropped the bytes, and step 4 of `ARCH-REQUEST-FLOW` was driven by a renderer that concatenated
//! the turns' content. So the question "can this build render the template each model declares?"
//! had no answer at all, and the honest way to get one is to open the files.
//!
//! This runs on the **CPU only**. Admission opens the file and the tokenizer; nothing here
//! dispatches anything, nothing enters `ServingEntry::serve`, and no number it prints is a
//! measurement.
//!
//! What it prints per file:
//!
//! - the declared template's length and the contract digest admission took over it, so the bytes
//!   are identified and not described;
//! - whether `ModelDeclaredTemplate::of` accepts it — which includes a probe render, so a template
//!   this build cannot evaluate refuses here with the construct named;
//! - for a template it accepts, the **exact prompt text** a two-turn conversation renders to, with
//!   every byte escaped, and the token count that text encodes to.

use std::path::Path;
use tenta_serving::model::AdmittedModel;
use tenta_serving::{ChatTemplateRenderer, ModelDeclaredTemplate, PromptEncoder, PromptTurn};

/// The frozen files this probe opens.
const FROZEN: &[&str] = &[
    "bench/bielik-7b-Q4_K_M.gguf",
    "bench/bielik-11b-Q4_K_M.gguf",
    "bench/qwen38-27b-Q4_K_M.gguf",
];

/// The conversations rendered for a file whose template this build can evaluate.
///
/// The first has two turns and two roles, because a renderer that concatenated content would
/// produce the same text for both and a template cannot: the roles have to appear. The rest exist
/// because Qwen's template branches on shapes the two-turn case never reaches — a conversation with
/// no system turn takes a different arm of the opening `if`, and a prior assistant turn is the only
/// way to reach the reasoning-content arm and `loop.index0 > ns.last_query_index`.
const CONVERSATIONS: &[(&str, &[(&str, &str)])] = &[
    (
        "two-turn-system-user",
        &[("system", "You are terse."), ("user", "1,2,3")],
    ),
    ("user-only", &[("user", "Ile to 2+2?")]),
    (
        "three-turn-with-assistant",
        &[
            ("system", "You are terse."),
            ("user", "hi"),
            ("assistant", "hello"),
            ("user", "again"),
        ],
    ),
];

fn main() {
    let mut originals: [_; FROZEN.len()] =
        std::array::from_fn(|_| tenta_serving::model::ModelAdmissionBody::prepare());
    for (path, original) in FROZEN.iter().zip(&mut originals) {
        let path = tenta_test_models::path(path);
        println!("== {path}");
        let path = Path::new(path);
        if !path.exists() {
            println!("   absent on this host, skipped");
            continue;
        }
        if !AdmittedModel::admit(original, path) {
            println!(
                "   admission refused: {}",
                original.refusal().map_or_else(
                    || "the original admission did not complete".to_owned(),
                    |cause| cause.to_string(),
                )
            );
            continue;
        }
        let model = original.model().expect("the actual admitted model");
        let tokenizer = match model.tokenizer() {
            Ok(tokenizer) => tokenizer,
            Err(cause) => {
                println!("   tokenizer refused: {cause}");
                continue;
            }
        };
        let contract = tokenizer.contract();
        // The digest is the contract's own, taken over these bytes when the file was admitted.
        // That the two agree is asserted where both are built —
        // `tenta-tokenizer`'s `the_kept_template_is_the_one_the_digest_was_taken_over`.
        println!(
            "   declared_template_bytes={} contract_sha256={}",
            contract.chat_template.len(),
            hex(&contract.chat_template_sha256)
        );
        println!("   first_120={:?}", head(&contract.chat_template, 120));

        let step4 = match ModelDeclaredTemplate::of(model) {
            Ok(step4) => step4,
            Err(refusal) => {
                println!("   step4=REFUSED {refusal}");
                println!("   step4_debug={refusal:?}");
                continue;
            }
        };
        for (case, conversation) in CONVERSATIONS {
            let turns: Vec<PromptTurn> = conversation
                .iter()
                .map(|(role, content)| PromptTurn::of(role, content))
                .collect();
            println!("   -- case={case}");
            match step4.render(&turns) {
                Ok(text) => {
                    println!("      step4=RENDERED bytes={}", text.as_str().len());
                    println!("      prompt={:?}", text.as_str());
                    // The framing the template wrote is already in the text, so step 5 adds none.
                    match model
                        .encoder_without_framing()
                        .and_then(|encoder| encoder.encode(&text))
                    {
                        Ok(tokens) => {
                            println!("      prompt_tokens={} ids={:?}", tokens.len(), tokens);
                        }
                        Err(refusal) => println!("      step5 refused: {refusal}"),
                    }
                }
                Err(refusal) => println!("      step4=REFUSED-THE-CONVERSATION {refusal}"),
            }
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The first `limit` bytes of a template, cut on a character boundary.
fn head(text: &str, limit: usize) -> &str {
    if text.len() <= limit {
        return text;
    }
    let mut end = limit;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text.get(..end).unwrap_or("")
}
