// =============================================================================
// File: manifest-startup-cost.rs
// Description: Times the host half of a model load through the ABI on the CPU alone: admission,
//              manifest production, and the pipelined upload into a receiver that checks every
//              write the way the AMD plugin does (ADR-0035), without a card.
// Example: cargo run --release -p tenta-serving --example manifest-startup-cost -- \
//              <test models>/bench/qwen38-27b-Q4_K_M.gguf [--sequential] [--staged]
// =============================================================================

//! **A probe, and it says so.** Nothing it prints is a gate number. It exists so the host phases of
//! ADR-0034 Stage 3's startup can be measured on a machine without the card: the receiver here
//! hashes every weights write's leaves on a scoped pool and compares them with the write's
//! `tentaforge-model-chunk`/2 node and with the manifest's leaves, which is the check
//! `plugin::resident::PendingLoad::write_chunk` makes, and copies the bytes once into a scratch
//! buffer in place of the card upload.
//!
//! `--staged` makes the receiver do what the mixed engine's load did before S2d: a zeroed host
//! buffer the size of the whole weights span, cut at the first weights write, every write copied
//! into it (and, at the card's seal, copied again into the arena, which this cannot do). Both
//! modes print the process's peak resident set, so the staging's host cost is a measured figure.

use std::time::{Duration, Instant};
use tenta_execution_artifact::{
    TREE_CHUNK_BYTES, chunk_hash, chunk_leaves_parallel, write_tree_hash,
};
use tenta_serving::model::AdmittedModel;
use tenta_serving::producer::{COMPONENT_WEIGHTS, ManifestProducer, ModelChunk};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// This process's peak resident set (`VmHWM`), in KiB, or zero where `/proc` does not say.
fn host_peak_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find_map(|line| line.strip_prefix("VmHWM:"))
                .and_then(|value| value.trim().trim_end_matches("kB").trim().parse().ok())
        })
        .unwrap_or(0)
}

fn main() -> std::process::ExitCode {
    let mut original = tenta_serving::producer::OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Declared,
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::AMD_REALIZATION_ID,
            tenta_serving::producer::WeightBridges::NONE,
        ),
    );
    let mut sequential_produced = None;
    let outcome = (|| -> Result<()> {
        let path = std::env::args()
            .nth(1)
            .ok_or("usage: manifest-startup-cost MODEL.gguf")?;
        let threads = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        let total = Instant::now();
        let flags: Vec<String> = std::env::args().skip(2).collect();
        let sequential = flags.iter().any(|flag| flag == "--sequential");
        let staged = flags.iter().any(|flag| flag == "--staged");
        let schema = tenta_plan::BindingSchema::seal(
            tenta_plan::BindingSchemaId::new("decode-v1").map_err(|error| format!("{error:?}"))?,
            tenta_plan::BindingSchemaVersion::new(1),
            Vec::new(),
            Vec::new(),
        )
        .map_err(|error| format!("{error:?}"))?;
        let started = Instant::now();
        let (model, produced, admit, produce) = if sequential {
            if !AdmittedModel::admit(original.admission_mut(), std::path::Path::new(&path)) {
                return Err(original
                    .refusal()
                    .map_or_else(
                        || "the original admission did not complete".to_owned(),
                        |cause| cause.to_string(),
                    )
                    .into());
            }
            let model = std::rc::Rc::clone(original.model().ok_or("the original model is absent")?);
            let admit = started.elapsed();
            let begun = Instant::now();
            sequential_produced = Some(ManifestProducer::produce(&model, &schema));
            let produced = sequential_produced
                .as_ref()
                .ok_or("the original sequential reply is absent")?
                .as_ref()
                .map_err(|cause| cause.to_string())?;
            (model, produced, admit, begun.elapsed())
        } else {
            if !ManifestProducer::admit_and_produce(
                &mut original,
                std::path::Path::new(&path),
                &schema,
            ) {
                return Err(original
                    .refusal()
                    .map_or_else(
                        || "the original production did not complete".to_owned(),
                        |cause| cause.to_string(),
                    )
                    .into());
            }
            let model = std::rc::Rc::clone(original.model().ok_or("the original model is absent")?);
            let produced = original
                .produced()
                .ok_or("the original manifest is absent")?;
            let pass = original
                .pass()
                .ok_or("the original producer pass is absent")?;
            println!("producer_pass={pass:?}");
            (model, produced, started.elapsed(), Duration::ZERO)
        };
        let manifest_bytes = produced.manifest().encode()?.len();
        let mut scratch = vec![0_u8; 16 * 1024 * 1024];
        let weights_end = produced
            .manifest()
            .tensors
            .iter()
            .filter(|tensor| tensor.span == 0)
            .map(|tensor| tensor.offset + tensor.length)
            .max()
            .unwrap_or(0);
        let mut staging: Vec<u8> = Vec::new();
        let mut received = Duration::ZERO;
        let started = Instant::now();
        let report = produced.upload(&model, |chunk: ModelChunk<'_>| -> Result<()> {
            let begun = Instant::now();
            if chunk.component == COMPONENT_WEIGHTS {
                // As the plugin does: the leaves are hashed on a pool while the bytes are placed.
                if staged && staging.is_empty() {
                    staging = vec![0_u8; usize::try_from(weights_end)?];
                }
                let leaves = std::thread::scope(|scope| {
                    let hashing =
                        scope.spawn(|| chunk_leaves_parallel(chunk.bytes, threads.min(16)));
                    if staged {
                        let start = chunk.offset as usize;
                        staging[start..start + chunk.bytes.len()].copy_from_slice(chunk.bytes);
                    } else {
                        scratch[..chunk.bytes.len()].copy_from_slice(chunk.bytes);
                    }
                    hashing.join()
                })
                .map_err(|_| "a hash worker panicked")?;
                if write_tree_hash(chunk.bytes.len() as u64, &leaves)? != chunk.hash {
                    return Err("a weights write does not match its node".into());
                }
                let tensor = produced
                    .manifest()
                    .tensors
                    .iter()
                    .find(|tensor| {
                        tensor.span == 0
                            && tensor.offset <= chunk.offset
                            && chunk.offset < tensor.offset + tensor.length
                    })
                    .ok_or("a weights write names no tensor")?;
                let first = ((chunk.offset - tensor.offset) / TREE_CHUNK_BYTES) as usize;
                if tensor.chunks.get(first..first + leaves.len()) != Some(leaves.as_slice()) {
                    return Err("a weights write does not match the manifest leaves".into());
                }
            } else {
                if chunk_hash(chunk.bytes)? != chunk.hash {
                    return Err("a flat write does not match its hash".into());
                }
                scratch[..chunk.bytes.len()].copy_from_slice(chunk.bytes);
            }
            received += begun.elapsed();
            Ok(())
        });
        let report = report.map_err(|error: Box<dyn std::error::Error>| error)?;
        let upload = started.elapsed();
        println!("model={path}");
        println!(
            "admit_s={:.2} ({})",
            admit.as_secs_f64(),
            if sequential {
                "admission alone"
            } else {
                "admission with the producer pass overlapped"
            }
        );
        println!(
            "produce_s={:.2} tensors={} manifest_bytes={manifest_bytes}",
            produce.as_secs_f64(),
            produced.manifest().tensors.len()
        );
        println!(
            "upload_s={:.2} chunks={} weight_bytes={} waiting_for_conversion_s={:.2} receiver_s={:.2} (hash overlapped with one copy{})",
            upload.as_secs_f64(),
            report.chunks,
            report.weight_bytes,
            report.waited.as_secs_f64(),
            received.as_secs_f64(),
            if staged {
                " into a staged host arena, as before S2d"
            } else {
                " into a bounded buffer, as the arena write"
            }
        );
        drop(staging);
        println!("host_peak_kib={}", host_peak_kib());
        println!(
            "total_host_s={:.2} (diagnostic)",
            total.elapsed().as_secs_f64()
        );
        Ok(())
    })();
    match outcome {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(cause) => {
            eprintln!("Error: {cause:?}");
            std::process::ExitCode::FAILURE
        }
    }
}
