// =============================================================================
// File: console.rs
// Description: Compact, post-load status for an interactive text session.
// Example: tenta --model qwen3.5-0.8b-q4km run --text "Hello"
// =============================================================================

use crate::{Arguments, Command, precision, serve};
use std::io::IsTerminal;
pub(super) use tenta_serving::startup_output::compact;

/// Read terminal state once, before the serving log installs its output pipe.
/// Redirected commands and explicit instrumentation keep their structured output.
pub(super) fn configure(arguments: &Arguments) {
    let interactive = std::io::stdout().is_terminal() && std::io::stderr().is_terminal();
    let supported = match arguments.command {
        Command::Run => arguments.text.is_some(),
        Command::Serve => {
            interactive
                && arguments.models.iter().all(|model| {
                    let path = &model.path;
                    !crate::is_graph_model(path)
                        && !crate::whisper_road::is_whisper_model(path)
                        && !crate::piper_road::is_piper_voice(path)
                        && !crate::voxcpm2_road::is_voxcpm2_model(path)
                        && !crate::supertonic_road::is_supertonic_bundle(path)
                })
        }
        _ => false,
    };
    if interactive
        && supported
        && arguments.member.is_none()
        && arguments.diagnostics.rows().next().is_none()
    {
        tenta_serving::startup_output::use_compact_status();
    }
}

pub(super) fn detail(message: std::fmt::Arguments<'_>) {
    if !compact() {
        println!("{message}");
    }
}

/// Escape terminal controls without flattening ordinary multiline replies.
fn printable(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if (c.is_control() && !matches!(c, '\n' | '\t'))
            || matches!(c, '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
        {
            out.extend(c.escape_default());
        } else {
            out.push(c);
        }
    }
    out
}

pub(super) fn label(text: &str) -> String {
    printable(text).replace('\n', "\\n").replace('\t', "\\t")
}

fn device(arguments: &Arguments) -> String {
    let backend = arguments.backend.as_str();
    if backend == "cpu" {
        return "CPU".to_owned();
    }
    if backend == "apple-gpu" {
        return "Apple GPU".to_owned();
    }
    let indices = &arguments.devices;
    if indices.is_empty() {
        return format!("{} GPU {}", backend.to_ascii_uppercase(), arguments.card);
    }
    let mode = crate::span_road(arguments);
    let list = indices
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!("{} GPUs {list} ({mode})", backend.to_ascii_uppercase())
}

fn plan(loaded: precision::Effective, copy: &str) -> String {
    let mut line = format!(
        "Prefill {}   Decode {}",
        loaded.prompt.0, loaded.decode_activation
    );
    if matches!(loaded.decode.0, "fp8" | "fp8-exchange") {
        line.push_str("   Head MXFP4");
    }
    match copy {
        "q8" => line.push_str("   Head copy Q8_0"),
        "q8-layers" => line.push_str("   Layer copies Q8_0"),
        "spans" => line.push_str("   Prefill copies Q8"),
        _ => {}
    }
    line.push_str(&format!("   KV {}", loaded.kv_cache));
    if loaded.exchange != "none" {
        line.push_str(&format!("   Exchange {}", loaded.exchange));
    }
    line
}

fn matrix_label(types: &[tenta_serving::QuantizationType], affine_bits: u32) -> String {
    types
        .iter()
        .map(|kind| {
            if *kind == tenta_serving::QuantizationType::I32 && affine_bits > 0 {
                format!("{affine_bits}-bit affine")
            } else {
                kind.name().to_ascii_uppercase().replace('-', "_")
            }
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

/// GGUF mixed K presets use a file code distinct from any individual
/// tensor code. Never reconstruct a preset from a path or byte counts.
fn mixed_preset(
    code: Option<u32>,
    types: &[tenta_serving::QuantizationType],
) -> Option<&'static str> {
    use tenta_serving::QuantizationType::{Mxfp4, Nvfp4, Q2K, Q3K, Q4K, Q5K, Q6K};
    let (kind, name) = match code? {
        10 => (Q2K, "Q2_K"),
        11 => (Q3K, "Q3_K_S"),
        12 => (Q3K, "Q3_K_M"),
        13 => (Q3K, "Q3_K_L"),
        14 => (Q4K, "Q4_K_S"),
        15 => (Q4K, "Q4_K_M"),
        16 => (Q5K, "Q5_K_S"),
        17 => (Q5K, "Q5_K_M"),
        18 => (Q6K, "Q6_K"),
        21 => (Q2K, "Q2_K_S"),
        _ => return None,
    };
    (types.contains(&kind) && !types.contains(&Mxfp4) && !types.contains(&Nvfp4)).then_some(name)
}

#[derive(Clone, Debug)]
pub(super) struct StartupModel {
    name: String,
    format: String,
}

impl StartupModel {
    fn description(&self, alias: &str) -> String {
        let display = if self.name.is_empty() || alias.eq_ignore_ascii_case(&self.name) {
            label(alias)
        } else {
            format!("{} ({})", label(alias), self.name)
        };
        format!("{display}   {}", self.format)
    }
}

fn weight_format(
    weights: &tenta_serving::startup_output::WeightDisplay<'_>,
    family: tenta_serving::ModelFamily,
    affine_bits: u32,
) -> String {
    let types = &weights.matrices;
    if weights.safetensors
        && family == tenta_serving::ModelFamily::NemoChonkNano
        && types.contains(&tenta_serving::QuantizationType::Mxfp4)
        && types.contains(&tenta_serving::QuantizationType::Bf16)
    {
        "safetensors   MXFP4 experts + BF16 matrices".to_owned()
    } else {
        let container = if weights.safetensors {
            "safetensors"
        } else {
            "GGUF"
        };
        let encodings = mixed_preset(weights.gguf_file_type, types)
            .map_or_else(|| matrix_label(types, affine_bits), str::to_owned);
        if encodings.is_empty() {
            container.to_owned()
        } else {
            format!("{container}   {encodings}")
        }
    }
}

/// Report the source that this session actually admitted, even if the
/// supplied path or alias tells a different story.
pub(super) fn model_summary(model: &tenta_serving::AdmittedModel) -> StartupModel {
    let class = model.class();
    let weights = tenta_serving::startup_output::weights(model);
    let name = weights
        .name
        .filter(|value| value.chars().count() <= 80)
        .map_or_else(|| class.family.architecture().to_owned(), label);
    let format = weight_format(&weights, class.family, class.affine_bits);
    StartupModel { name, format }
}

pub(super) fn print_loaded(arguments: &Arguments, alias: &str) {
    let description =
        precision::loaded_model().map_or_else(|| label(alias), |model| model.description(alias));
    println!("{description}   {}", device(arguments));
    if let Some((loaded, copy)) = precision::loaded() {
        println!("{}", plan(loaded, copy));
    }
}

fn draft(speculates: bool, attached: bool, id: Option<&str>) -> String {
    if !speculates {
        "off".to_owned()
    } else if attached {
        id.map_or_else(
            || "model + lookup".to_owned(),
            |id| format!("{} + lookup", label(id)),
        )
    } else {
        "prompt lookup".to_owned()
    }
}

pub(super) fn server(arguments: &Arguments, model: &serve::ModelHost) {
    print_loaded(arguments, &model.label());
    let id = model.attached_drafter_id();
    let draft = draft(model.speculates(), model.drafter_attached(), id);
    println!(
        "Context {}   Slots {}   Draft {draft}",
        model.context_window(),
        model.seats()
    );
}

pub(super) fn answer(served: &serve::Served, id: Option<&str>) {
    if let Some(counts) = &served.speculation
        && counts.drafted > 0
    {
        let kind = draft(true, counts.drafter, id);
        println!(
            "Draft {kind}   Accepted {} of {}",
            counts.accepted, counts.drafted
        );
    }
    if served.delivered.is_empty() {
        if served.reasoning.is_empty() {
            println!(
                "No text returned. Stop reason {:?}",
                served.answer.stop_reason()
            );
        } else {
            println!("The model produced reasoning only. Try a larger --predict value.");
        }
    } else {
        println!();
        let reply = printable(&served.delivered);
        if reply.ends_with('\n') {
            print!("{reply}");
        } else {
            println!("{reply}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_declared_and_compatible_preset_has_a_short_name() {
        use tenta_serving::QuantizationType::{Mxfp4, Q4K, Q6K};
        let mixed = [Q4K, Q6K];
        assert_eq!(mixed_preset(Some(15), &mixed), Some("Q4_K_M"));
        assert_eq!(mixed_preset(Some(14), &mixed), Some("Q4_K_S"));
        assert_eq!(mixed_preset(Some(15), &[Q6K]), None);
        assert_eq!(mixed_preset(Some(15), &[Q4K, Mxfp4]), None);
        assert_eq!(mixed_preset(None, &mixed), None);
        assert_eq!(mixed_preset(Some(999), &mixed), None);
        let source = StartupModel {
            name: "Example".into(),
            format: "GGUF   Q4_K_M".into(),
        };
        assert_eq!(source.description("example"), "example   GGUF   Q4_K_M");
        assert_eq!(source.description("chat"), "chat (Example)   GGUF   Q4_K_M");
    }

    #[test]
    fn nano_names_only_the_encodings_held_by_the_session() {
        use tenta_serving::ModelFamily::NemoChonkNano;
        use tenta_serving::QuantizationType::{Bf16, Mxfp4};
        let mut source = tenta_serving::startup_output::WeightDisplay {
            name: None,
            safetensors: true,
            gguf_file_type: None,
            matrices: vec![Bf16, Mxfp4],
        };
        assert_eq!(
            weight_format(&source, NemoChonkNano, 0),
            "safetensors   MXFP4 experts + BF16 matrices"
        );
        source.safetensors = false;
        assert_eq!(
            weight_format(&source, NemoChonkNano, 0),
            "GGUF   BF16 + MXFP4"
        );
        source.safetensors = true;
        source.matrices.pop();
        assert_eq!(
            weight_format(&source, NemoChonkNano, 0),
            "safetensors   BF16"
        );
    }

    #[test]
    fn report_matrix_encodings_without_guessing_the_file_preset() {
        use tenta_serving::QuantizationType::{Bf16, I32, Mxfp4, Q4K, Q6K, Q8_0};
        assert_eq!(matrix_label(&[Q4K, Q6K], 0), "Q4_K + Q6_K");
        assert_eq!(matrix_label(&[Bf16, Mxfp4], 0), "BF16 + MXFP4");
        assert_eq!(matrix_label(&[I32], 4), "4-bit affine");
        assert_eq!(matrix_label(&[Q8_0], 0), "Q8_0");
        assert!(matrix_label(&[], 0).is_empty());
    }

    #[test]
    fn replies_preserve_layout_but_cannot_send_terminal_commands() {
        assert_eq!(printable("Północ\n\t🦀中"), "Północ\n\t🦀中");
        assert_eq!(label("a\nReady\tb"), "a\\nReady\\tb");
        let text = printable("\x1b[2J\r\x07\u{009b}\u{202e}hello");
        assert!(!text.chars().any(char::is_control));
        assert!(!text.contains('\u{202e}'));
        assert!(text.contains("hello"));
    }

    #[test]
    fn the_decode_activation_and_the_head_are_different_choices() {
        let mut actual = precision::Effective {
            prompt: ("w8a8", None),
            decode: ("exact", None),
            decode_activation: "int16",
            kv_cache: "fp8",
            exchange: "none",
            chunk: 1024,
        };
        assert_eq!(
            plan(actual, "native"),
            "Prefill w8a8   Decode int16   KV fp8"
        );
        assert_eq!(
            plan(actual, "q8"),
            "Prefill w8a8   Decode int16   Head copy Q8_0   KV fp8"
        );
        assert!(plan(actual, "q8-layers").contains("Layer copies Q8_0"));
        assert!(plan(actual, "spans").contains("Prefill copies Q8"));
        actual.decode = ("fp8-exchange", None);
        assert!(plan(actual, "native").contains("Head MXFP4"));
        actual.decode = ("exact", None);
        actual.decode_activation = "exact";
        actual.exchange = "bf16";
        assert_eq!(
            plan(actual, "native"),
            "Prefill w8a8   Decode exact   KV fp8   Exchange bf16"
        );
    }

    #[test]
    fn a_catalogue_entry_alone_does_not_make_a_drafter_active() {
        assert_eq!(draft(false, false, Some("DFlash")), "off");
        assert_eq!(draft(true, false, Some("DFlash")), "prompt lookup");
        assert_eq!(draft(true, true, Some("DFlash")), "DFlash + lookup");
    }
}
