// =============================================================================
// File: onnx-fold-check.rs
// Description: Compiles an ONNX file through the B1-B3 graph builder (symbol bindings from the command line, `name=value`)
//              and prints the head's profile version and the operations the folding kept. Used to check the fold-only
//              entries (ADR-0045 amendment of 2026-11-01) against a real model such as SCRFD `det_500m`.
// Example: cargo run -p tenta-model-runtime --example onnx-fold-check -- det_500m.onnx input.1:0=640
// =============================================================================

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use tenta_execution_artifact::{OnnxGraphParseLimits, decode_onnx_graph_head};
use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: onnx-fold-check <file.onnx> [symbol=value ...]");
        std::process::exit(2);
    };
    let bindings: Vec<(String, u64)> = args
        .filter_map(|a| {
            let (name, value) = a.split_once('=')?;
            Some((name.to_owned(), value.parse().ok()?))
        })
        .collect();
    let bytes = std::fs::read(&path).expect("the model file");
    let mut construction = match prepare_onnx_graph(&bytes, bindings, &OnnxGraphAllowance::DEFAULT)
    {
        Ok(construction) => construction,
        Err(error) => {
            eprintln!("prepare refused: {error:?}");
            std::process::exit(1);
        }
    };
    if let Err(stop) = build_onnx_graph(&mut construction) {
        eprintln!("build stopped: {stop:?} {:?}", construction.cause());
        std::process::exit(1);
    }
    let artifact = construction.result().expect("the artifact");
    let profile = artifact.profile().clone();
    let (head, _) = decode_onnx_graph_head(artifact.head(), &profile, &OnnxGraphParseLimits::FIXED)
        .expect("the head decodes");
    let mut kept: BTreeMap<String, usize> = BTreeMap::new();
    for node in &head.nodes {
        *kept
            .entry(head.operations[node.operation as usize].name.clone())
            .or_default() += 1;
    }
    // the weights as the upload sees them, in tensor order: a hash over each weight's length and bytes (equal for two specialisations
    // of one file exactly when the weights span they would share is the same)
    let mut weights_hash = Sha256::new();
    for weight in artifact.weights() {
        weights_hash.update((weight.len() as u64).to_le_bytes());
        weights_hash.update(weight);
    }
    let weights_hash: String = weights_hash
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!(
        "profile_version={} records={} weights={} weights_hash={}",
        profile.version,
        head.records.len(),
        artifact.weights().len(),
        &weights_hash[..16]
    );
    println!("kept={kept:?}");
}
