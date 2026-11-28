// =============================================================================
// File: format-pair-canonical.rs
// Description: Checks chapter 19's compatibility claim against two real containers of one model.
// Example: format-pair-canonical --gguf model.gguf --safetensors model.safetensors
// =============================================================================

//! `BundleCompatibilityContract` says a bundle survives a weight-format swap "if the canonical tensor
//! mapping and fingerprint remain compatible". `TF-P02-035` found a real pair on this host and could
//! not check the claim, because `canonical_shape_digest` encoded the container's own dimension order
//! and its quantization — the two things that always differ between a GGUF and a safetensors export
//! of one model. That made the claim unprovable rather than unproven.
//!
//! This runs the check. It reads both containers through `tenta-model-formats`, walks each through
//! the same chapter-19 path this crate owns, derives each side's canonical mapping from its own
//! naming scheme, and prints what the two digests are. It computes nothing twice: the digests are
//! `ResolvedWeightMapping`'s, the same ones a bundle's `WeightArtifactBinding` carries.
//!
//! It prints its answer as `canonical_mapping_agrees` and `canonical_shape_digest_agrees` and exits
//! non-zero when either is false, so a run cannot be mistaken for a comparison it did not perform.

use std::io;
use tenta_graph::{ConstructionBudget, ConstructionCharge};
use tenta_model_formats::{GgufDocument, GgufLimits, SafetensorsDocument, SafetensorsLimits};
use tenta_model_runtime::{
    CanonicalNameScheme, CanonicalTensorMapping, GgufWeightSource, ModelLoadBody, ModelLoadBudget,
    ModelLoadCauseView, ModelLoadOutcome, ModelLoadPurpose, ModelLoadSource, ModelMappingInput,
    ResolvedWeightMapping, SafetensorsWeightSource, SourceTensorDescriptor, TensorRegistry,
};

/// This caller's explicit construction limits (TF-P02-023 decision D4; charge table section 8).
/// The mapping charge is honest and quadratic in the tensor count — about 8, 29 and 77 million
/// work units for 453, 851 and 1,378 tensors — so the work limit is raised for arbitrary pairs; a
/// pair whose honest charge exceeds it is refused with `LimitExceeded`, the intended outcome for
/// this diagnostic tool. The other categories keep the defaults.
const CONSTRUCTION_LIMITS: ConstructionCharge = ConstructionCharge {
    work: 400_000_000,
    ..ConstructionBudget::DEFAULT_LIMITS
};

fn argument(flag: &str) -> io::Result<String> {
    let mut arguments = std::env::args();
    while let Some(value) = arguments.next() {
        if value == flag {
            return arguments
                .next()
                .ok_or_else(|| io::Error::other(format!("{flag} needs a value")));
        }
    }
    Err(io::Error::other(format!("{flag} is required")))
}

/// The retained first cause of a stopped load, read through its owner.
fn stopped(body: &ModelLoadBody<impl ModelLoadSource>) -> io::Error {
    match body.cause() {
        Some(ModelLoadCauseView::Refusal(refusal)) => io::Error::other(refusal.to_string()),
        Some(ModelLoadCauseView::Budget(cause)) => io::Error::other(format!("{cause:?}")),
        Some(cause) => io::Error::other(format!("{cause:?}")),
        None => io::Error::other(format!("{:?}", body.interruption())),
    }
}

/// Reads one container and walks it to a resolved canonical mapping.
///
/// The two arms differ only in which reader opens the file and which naming scheme canonicalises
/// its spellings. Everything after that is the one path chapter 19 draws, on one retained
/// `MappingOnly` body: the outcome keeps the source, the registry and the mapping it resolved, and
/// `describe`/`main` borrow the resolved child from it.
fn resolve<S: ModelLoadSource>(
    source: S,
    scheme: CanonicalNameScheme,
    label: &str,
) -> io::Result<ModelLoadOutcome<S>> {
    let mut body = ModelLoadBody::prepare(
        source,
        ModelLoadPurpose::MappingOnly(ModelMappingInput::Derive(scheme)),
        ModelLoadBudget::new(CONSTRUCTION_LIMITS),
    );
    TensorRegistry::of(&mut body).map_err(|_| stopped(&body))?;
    let registry = body
        .registry()
        .ok_or_else(|| io::Error::other("the completed registry is absent"))?;
    println!("{label}_tensors={}", registry.len());
    println!("{label}_artifact_hash={}", registry.artifact_hash());
    println!(
        "{label}_registry_digest={}",
        registry.digest().map_err(io::Error::other)?
    );
    CanonicalTensorMapping::derive(&mut body).map_err(|_| stopped(&body))?;
    println!("{label}_naming_scheme={}", scheme.as_str());
    println!(
        "{label}_canonical_names={}",
        body.mapping_progress().derived().len()
    );
    CanonicalTensorMapping::resolve(&mut body).map_err(|_| stopped(&body))?;
    match body.into_outcome() {
        outcome @ ModelLoadOutcome::MappingComplete(_) => Ok(outcome),
        outcome => Err(stopped(outcome.body())),
    }
}

fn resolved<S: ModelLoadSource>(
    outcome: &ModelLoadOutcome<S>,
) -> io::Result<&ResolvedWeightMapping> {
    outcome
        .body()
        .resolved()
        .ok_or_else(|| io::Error::other("the resolved mapping is absent"))
}

fn describe(resolved: &ResolvedWeightMapping, label: &str) -> io::Result<()> {
    println!(
        "{label}_canonical_shape_digest={}",
        resolved
            .canonical_shape_digest()
            .map_err(io::Error::other)?
    );
    println!(
        "{label}_physical_encoding_digest={}",
        resolved
            .physical_encoding_digest()
            .map_err(io::Error::other)?
    );
    Ok(())
}

fn main() -> io::Result<()> {
    let gguf_path = argument("--gguf")?;
    let safetensors_path = argument("--safetensors")?;

    let path = std::path::Path::new(&gguf_path).to_path_buf();
    let mut gguf_read = tenta_model_formats::GgufReadConstruction::<io::Empty>::holding(
        tenta_model_formats::GgufReadInput::Path { path },
        GgufLimits::default(),
    );
    GgufDocument::read(&mut gguf_read, None).map_err(|_| {
        eprintln!("{:?}", gguf_read.refusal());
        io::Error::other("GGUF read interrupted; original refusal reported")
    })?;
    let gguf_owner = match gguf_read.into_ready() {
        tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
        tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
            eprintln!("{:?}", original.refusal());
            return Err(io::Error::other(
                "GGUF read interrupted; original refusal reported",
            ));
        }
    };
    let gguf_document = gguf_owner.document();
    let gguf_source = GgufWeightSource::of(gguf_document).map_err(io::Error::other)?;
    let safetensors_document =
        SafetensorsDocument::read_file(&safetensors_path, SafetensorsLimits::default())
            .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let safetensors_source =
        SafetensorsWeightSource::of(&safetensors_document).map_err(io::Error::other)?;

    println!("gguf_path={gguf_path}");
    println!("safetensors_path={safetensors_path}");
    let gguf_outcome = resolve(gguf_source, CanonicalNameScheme::GgufBlockNames, "gguf")?;
    let safetensors_outcome = resolve(
        safetensors_source,
        CanonicalNameScheme::HuggingFaceModulePaths,
        "safetensors",
    )?;
    let gguf = resolved(&gguf_outcome)?;
    let safetensors = resolved(&safetensors_outcome)?;
    describe(gguf, "gguf")?;
    describe(safetensors, "safetensors")?;

    // The canonical names, compared as the ordered lists they are.
    let gguf_names: Vec<&str> = gguf.entries().map(|(name, _)| name.as_str()).collect();
    let safetensors_names: Vec<&str> = safetensors
        .entries()
        .map(|(name, _)| name.as_str())
        .collect();
    let names_agree = gguf_names == safetensors_names;
    println!("canonical_mapping_agrees={names_agree}");
    for name in &gguf_names {
        if !safetensors_names.contains(name) {
            println!("canonical_name_gguf_only={name}");
        }
    }
    for name in &safetensors_names {
        if !gguf_names.contains(name) {
            println!("canonical_name_safetensors_only={name}");
        }
    }

    // The canonical shapes, per weight, so a disagreement names the weight rather than the digest.
    let mut shape_mismatches = 0_u32;
    for (name, gguf_descriptor) in gguf.entries() {
        let Some(other) = safetensors.tensor(name) else {
            continue;
        };
        if gguf_descriptor.canonical_dimensions() != other.canonical_dimensions() {
            shape_mismatches += 1;
            println!(
                "canonical_shape_mismatch={name} gguf={:?} safetensors={:?}",
                gguf_descriptor.canonical_dimensions(),
                other.canonical_dimensions()
            );
        }
    }
    println!("canonical_shape_mismatches={shape_mismatches}");

    // The element encodings, which are expected to differ and are reported rather than hidden.
    let mut encoding_differences = 0_u32;
    for (name, gguf_descriptor) in gguf.entries() {
        let Some(other) = safetensors.tensor(name) else {
            continue;
        };
        if gguf_descriptor.source_encoding() != other.source_encoding() {
            encoding_differences += 1;
        }
    }
    println!("element_encoding_differences={encoding_differences}");
    println!(
        "declared_dimension_order_gguf={}",
        gguf.entries()
            .next()
            .map_or("none", |(_, descriptor): (_, &SourceTensorDescriptor)| {
                descriptor.dimension_order().as_str()
            })
    );
    println!(
        "declared_dimension_order_safetensors={}",
        safetensors.entries().next().map_or(
            "none",
            |(_, descriptor): (_, &SourceTensorDescriptor)| {
                descriptor.dimension_order().as_str()
            }
        )
    );

    let shape_digests_agree = gguf
        .canonical_shape_digest()
        .map_err(io::Error::other)?
        .try_equals(
            &safetensors
                .canonical_shape_digest()
                .map_err(io::Error::other)?,
        )
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let encoding_digests_agree = gguf
        .physical_encoding_digest()
        .map_err(io::Error::other)?
        .try_equals(
            &safetensors
                .physical_encoding_digest()
                .map_err(io::Error::other)?,
        )
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    println!("canonical_shape_digest_agrees={shape_digests_agree}");
    println!("physical_encoding_digest_agrees={encoding_digests_agree}");

    if names_agree && shape_digests_agree && shape_mismatches == 0 {
        println!("bundle_compatibility_contract=holds-for-this-pair");
        Ok(())
    } else {
        println!("bundle_compatibility_contract=does-not-hold-for-this-pair");
        Err(io::Error::other(
            "the two containers do not carry one canonical mapping",
        ))
    }
}
