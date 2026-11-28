// =============================================================================
// File: inspect-p01-model.rs
// Description: Streams and validates one exact frozen P01 GGUF profile without materializing weights.
// Example: cargo run -p tenta-model-runtime --example inspect-p01-model -- --profile bielik --model model.gguf
// =============================================================================

use std::env;
use std::io;
use tenta_architectures::{
    LayerMixer, P01Architecture, P01ArchitectureConstruction, P01HighGraphConstruction,
};
use tenta_compiler::{P01LoweringConstruction, lower_to_core};
use tenta_graph::{
    ConstructionBudget, ConstructionCharge, ConstructionCharges, ConstructionInterrupted,
};
use tenta_model_formats::{
    FrozenModelProfile, GgufDocument, GgufLimits, MetadataValue, validate_frozen_profile,
};
use tenta_tokenizer::TokenizerContract;

/// This caller's explicit construction limits for `from_gguf` → `build_high_graph(1)` →
/// `lower_to_core` (TF-P02-023 decision D4). The `qwen` profile (Qwen 3.6 NVFP4) charges
/// 17,498,664 work units in `from_gguf` alone (second B1 readiness review, n-13), 87 % of the
/// 20,000,000 default before the graph is built, validated and lowered; the `bielik` profile file
/// (Bielik 11B) completes the chain, which is part of the 10,242,296 work units its whole
/// Graph-purpose load in `bundle-extension-flow` measures. One budget is cumulative over the chain.
/// The value is the per-caller limit of the B1 charge table, section 8 (one constant for both
/// profiles).
const CONSTRUCTION_LIMITS: ConstructionCharge = ConstructionCharge {
    work: 64_000_000,
    ..ConstructionBudget::DEFAULT_LIMITS
};

/// The retained cause of a stopped helper, read through its owner: the lender for a budget stop,
/// the construction for a typed refusal or a raw panic payload.
fn helper_cause(
    stop: ConstructionInterrupted,
    budget: &ConstructionBudget,
    refusal: Option<&dyn std::fmt::Debug>,
    panicked: bool,
) -> String {
    match (stop, budget.cause(), refusal) {
        (ConstructionInterrupted::Budget { .. }, Some(cause), _) => format!("{cause:?}"),
        (ConstructionInterrupted::Semantic { .. }, _, Some(refusal)) => format!("{refusal:?}"),
        (ConstructionInterrupted::Panic { phase }, ..) if panicked => {
            format!("a panic was retained in the {phase:?} construction")
        }
        (stop, ..) => format!("{stop:?}"),
    }
}

fn main() -> std::process::ExitCode {
    let mut read_pending: Option<tenta_model_formats::GgufReadConstruction<io::Empty>> = None;
    let mut read_reply: Option<tenta_model_formats::GgufReadOutcome<io::Empty>> = None;
    let mut original: Option<
        tenta_tokenizer::TokenizerConstructionOutcome<
            tenta_model_formats::GgufReadReady<io::Empty>,
        >,
    > = None;
    // The P01 helper chain's one cumulative lender and its retained constructions, held here so
    // that every stop keeps its partial progress and cause for the whole run.
    let mut budget = ConstructionBudget::new(CONSTRUCTION_LIMITS);
    let mut architecture = P01ArchitectureConstruction::new();
    let mut high = P01HighGraphConstruction::new();
    let mut lowering = P01LoweringConstruction::new();
    let outcome = (|| -> io::Result<()> {
        let (profile_name, model_path) = arguments()?;
        let profile = match profile_name.as_str() {
            "bielik" => FrozenModelProfile::BielikQ4Km,
            "qwen" => FrozenModelProfile::Qwen36Nvfp4,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "profile must be bielik or qwen",
                ));
            }
        };
        let path = std::path::Path::new(&model_path).to_path_buf();
        read_pending = Some(tenta_model_formats::GgufReadConstruction::holding(
            tenta_model_formats::GgufReadInput::Path { path },
            GgufLimits::default(),
        ));
        let body = read_pending
            .as_mut()
            .ok_or_else(|| io::Error::other("the original GGUF read construction is absent"))?;
        if GgufDocument::read(body, None).is_err() {
            return Err(io::Error::other("the original GGUF read did not complete"));
        }
        let Some(body) = read_pending.take() else {
            return Err(io::Error::other(
                "the original GGUF read construction is absent",
            ));
        };
        read_reply = Some(body.into_ready());
        match read_reply.take() {
            Some(tenta_model_formats::GgufReadOutcome::Ready(document)) => {
                original = Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(
                    tenta_tokenizer::TokenizerConstruction::prepare(
                        document,
                        profile,
                        tenta_tokenizer::TokenizerConstructionPurpose::ContractOnly,
                    ),
                ))
            }
            reply => {
                read_reply = reply;
                return Err(io::Error::other("the original GGUF read did not complete"));
            }
        }
        let Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(body)) =
            original.as_ref()
        else {
            return Err(io::Error::other("the original contract body is absent"));
        };
        let document = body.source().document();
        validate_frozen_profile(document, profile)
            .map_err(|error| io::Error::other(error.to_string()))?;
        let Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(body)) =
            original.as_mut()
        else {
            return Err(io::Error::other("the original contract body is absent"));
        };
        if !TokenizerContract::from_gguf(body) {
            return Err(io::Error::other(
                "the original tokenizer contract did not complete",
            ));
        }
        match original.take() {
            Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(body)) => {
                original = Some(body.into_ready())
            }
            reply => {
                original = reply;
                return Err(io::Error::other(
                    "the original construction transition is absent",
                ));
            }
        }
        let Some(tenta_tokenizer::TokenizerConstructionOutcome::ContractReady(ready)) =
            original.as_ref()
        else {
            return Err(io::Error::other(
                "the original tokenizer contract did not become ready",
            ));
        };
        let document = ready.source().document();
        let tokenizer = ready
            .contract()
            .ok_or_else(|| io::Error::other("the original ready contract is absent"))?;
        P01Architecture::from_gguf(document, profile, &mut architecture, &mut budget).map_err(
            |stop| {
                io::Error::other(helper_cause(
                    stop,
                    &budget,
                    architecture
                        .refusal()
                        .map(|refusal| refusal as &dyn std::fmt::Debug),
                    architecture.panic_payload().is_some(),
                ))
            },
        )?;
        let architecture = architecture
            .architecture()
            .ok_or_else(|| io::Error::other("the completed architecture is absent"))?;
        architecture
            .build_high_graph(1, &mut high, &mut budget)
            .map_err(|stop| {
                io::Error::other(helper_cause(
                    stop,
                    &budget,
                    high.refusal()
                        .map(|refusal| refusal as &dyn std::fmt::Debug)
                        .or_else(|| {
                            high.graph_refusal()
                                .map(|refusal| refusal as &dyn std::fmt::Debug)
                        }),
                    high.panic_payload().is_some()
                        || high
                            .validation()
                            .is_some_and(|child| child.panic_payload().is_some()),
                ))
            })?;
        let high_graph = high
            .validated()
            .ok_or_else(|| io::Error::other("the validated High graph is absent"))?;
        lower_to_core(high_graph, &mut lowering, &mut budget).map_err(|stop| {
            io::Error::other(helper_cause(
                stop,
                &budget,
                lowering
                    .refusal()
                    .map(|refusal| refusal as &dyn std::fmt::Debug)
                    .or_else(|| {
                        lowering
                            .invalid_lowered_graph()
                            .map(|refusal| refusal as &dyn std::fmt::Debug)
                    }),
                lowering.panic_payload().is_some()
                    || lowering
                        .validation()
                        .is_some_and(|child| child.panic_payload().is_some()),
            ))
        })?;
        let core = lowering
            .lowered()
            .ok_or_else(|| io::Error::other("the lowered program is absent"))?;
        let attention_layers = architecture
            .layers
            .iter()
            .filter(|layer| matches!(layer.mixer, LayerMixer::Attention(_)))
            .count();
        let delta_layers = architecture.layers.len() - attention_layers;
        let architecture_name = match document.metadata("general.architecture") {
            Some(MetadataValue::String(value)) => value,
            _ => return Err(io::Error::other("validated architecture is missing")),
        };
        println!("profile={profile_name}");
        println!("model={model_path}");
        println!("file_bytes={}", document.file_len());
        println!("gguf_version={}", document.version());
        println!("architecture={architecture_name}");
        println!("metadata_entries={}", document.metadata_entries().len());
        println!("tensor_count={}", document.tensors().len());
        println!("tokenizer_kind={:?}", tokenizer.kind);
        println!("vocabulary_size={}", tokenizer.vocabulary_size);
        println!("token_type_count={}", tokenizer.token_type_count);
        println!("score_count={:?}", tokenizer.score_count);
        println!("merge_count={:?}", tokenizer.merge_count);
        println!("bos_token_id={:?}", tokenizer.special_tokens.bos);
        println!("eos_token_id={}", tokenizer.special_tokens.eos);
        println!("add_bos={}", tokenizer.add_bos);
        println!("add_eos={}", tokenizer.add_eos);
        print_metadata(
            document,
            &format!("{architecture_name}.attention.layer_norm_rms_epsilon"),
        );
        print_metadata(
            document,
            &format!("{architecture_name}.rope.dimension_count"),
        );
        print_metadata(document, &format!("{architecture_name}.rope.freq_base"));
        println!("main_layers={}", architecture.layers.len());
        println!(
            "auxiliary_nextn_layers={}",
            architecture.auxiliary_nextn_layers
        );
        println!("attention_layers={attention_layers}");
        println!("deltanet_layers={delta_layers}");
        println!(
            "rms_norm_epsilon={}",
            architecture.numerical_parameters.rms_norm_epsilon()
        );
        println!(
            "rope_frequency_base={}",
            architecture.numerical_parameters.rope_frequency_base()
        );
        println!(
            "rotary_dimension={}",
            architecture.numerical_parameters.rotary_dimension
        );
        println!("high_ir_nodes={}", high_graph.nodes().len());
        println!("core_ir_nodes={}", core.graph.nodes().len());
        println!("required_capabilities={:?}", core.required_capabilities);
        println!("data_offset={}", document.data_offset());
        println!("sha256={}", hex_digest(document.sha256()));
        println!("tensor_payload_materialized=false");
        println!("profile_validation=pass");
        Ok(())
    })();
    match outcome {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(cause) => {
            if let Some(raw) = read_pending
                .as_ref()
                .and_then(|body| body.refusal())
                .or_else(|| read_reply.as_ref().and_then(|reply| reply.refusal()))
            {
                eprintln!("{raw}");
            } else if let Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(body)) =
                &original
            {
                if let Some(raw) = body.refusal() {
                    eprintln!("{raw}");
                } else {
                    eprintln!("{cause}");
                }
            } else {
                eprintln!("{cause}");
            }
            std::process::ExitCode::FAILURE
        }
    }
}

fn print_metadata(document: &GgufDocument, key: &str) {
    if let Some(value) = document.metadata(key) {
        println!("{key}={value:?}");
    }
}

fn arguments() -> io::Result<(String, String)> {
    let mut profile = None;
    let mut model = None;
    let mut input = env::args().skip(1);
    while let Some(name) = input.next() {
        let value = input.next().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("missing value for {name}"),
            )
        })?;
        match name.as_str() {
            "--profile" => profile = Some(value),
            "--model" => model = Some(value),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unknown argument {name}"),
                ));
            }
        }
    }
    Ok((
        profile.ok_or_else(|| missing("--profile"))?,
        model.ok_or_else(|| missing("--model"))?,
    ))
}

fn missing(name: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, format!("missing {name}"))
}

fn hex_digest(digest: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(64);
    for byte in digest {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}
