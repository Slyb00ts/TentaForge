// =============================================================================
// File: native-differential.rs
// Description: Runs the bounded fill_u32 CPU/native differential matrix on the exact primary GPU.
// Example: cargo run -p tenta-backend-amd --features amd --example native-differential -- --gpu-bdf 0000:03:00.0 --gpu-id <discovered gpu_id> --render-node /dev/dri/renderD<discovered minor> --artifact proof.co
// =============================================================================

use std::fs;
use std::io;
use std::time::Instant;
use tenta_backend_amd::emitter::sha256;
use tenta_backend_amd::proof::NativeProofRunner;
use tenta_conformance::{
    CaseIdentity, DType, DifferentialReport, Observation, ObservationSource, Operation,
};
use tenta_reference::FillU32Case;

mod support;
use support::ProofArguments;

const CASES: &[(usize, u32, u64)] = &[
    (1, 0, 0x1400_0001),
    (64, u32::MAX, 0x1400_0002),
    (256, 0xa5a5_5a5a, 0x1400_0003),
    (1024, 0x0123_4567, 0x1400_0004),
];

fn main() -> io::Result<()> {
    let arguments = ProofArguments::parse_env()?;
    arguments.validate_exact_target()?;
    let artifact = fs::read(&arguments.artifact)?;
    let mut runner = NativeProofRunner::new(&artifact)?;

    println!("target_bdf={}", arguments.gpu_bdf);
    println!("gpu_id={}", arguments.gpu_id);
    println!("render_node={}", arguments.render_node);
    println!("artifact_sha256={}", hex_digest(sha256(&artifact)));
    println!("case_count={}", CASES.len());

    for (index, &(elements, value, seed)) in CASES.iter().enumerate() {
        let case = FillU32Case::new(elements, value, seed).map_err(io::Error::other)?;
        let identity = CaseIdentity {
            operation: Operation::FillU32,
            shape: vec![elements],
            dtype: DType::U32,
            fill_value: value,
            seed,
            input_sha256: sha256(&case.canonical_bytes()),
        };
        let cpu_values = case.evaluate();
        let started = Instant::now();
        let native = runner.run_fill(elements, value)?;
        let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if native.completion_signal != 0 || native.read_index <= native.submitted_index {
            return Err(io::Error::other("native result is not terminal"));
        }
        let report = DifferentialReport::evaluate(
            identity.clone(),
            vec![
                Observation {
                    identity: identity.clone(),
                    source: ObservationSource::CpuReference,
                    values: cpu_values,
                    elapsed_ns: None,
                },
                Observation {
                    identity,
                    source: ObservationSource::AmdNative,
                    values: native.values,
                    elapsed_ns: Some(elapsed_ns),
                },
            ],
        )
        .map_err(io::Error::other)?;
        let comparison = report
            .comparison(ObservationSource::AmdNative)
            .ok_or_else(|| io::Error::other("native comparison is missing"))?;
        if !report.mandatory_sources_are_exact() {
            return Err(io::Error::other(format!(
                "case {index} has {} mismatches; first={:?}",
                comparison.mismatch_count, comparison.first_mismatch
            )));
        }
        println!(
            "case={index} elements={elements} value={value:#010x} seed={seed:#018x} input_sha256={} native_exact={} mismatches={} completion_signal={} submitted_index={} read_index={} native_elapsed_ns={elapsed_ns}",
            hex_digest(report.identity.input_sha256),
            comparison.exact,
            comparison.mismatch_count,
            native.completion_signal,
            native.submitted_index,
            native.read_index,
        );
    }

    println!("oracle_observation=absent_by_design");
    println!("timing_gate=disabled");
    println!("hot_path=vulkan:0,rocm:0,hip:0");
    Ok(())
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
