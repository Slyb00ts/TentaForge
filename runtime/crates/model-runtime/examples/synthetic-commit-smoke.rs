// =============================================================================
// File: synthetic-commit-smoke.rs
// Description: Runs the bounded Genesis-to-prefill-to-decode transaction smoke with synthetic data.
// Example: cargo run -p tenta-model-runtime --example synthetic-commit-smoke
// =============================================================================

use tenta_memory::HostMemory;
use tenta_request_runtime::RequestRuntime;
use tenta_state::{Publication, PublicationKind, SecurityScope, StepKind};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut memory = HostMemory::new(4096)?;
    let lease = memory.allocate(16)?;
    memory.write(lease, 0, &[1, 2, 3, 4])?;

    let scope = SecurityScope::new(1, 1);
    let mut runtime = RequestRuntime::new()?;
    let genesis = runtime.create(scope)?;
    let prefill = runtime.prepare(
        scope,
        genesis,
        StepKind::PrefillChunk,
        vec![Publication {
            kind: PublicationKind::KvCache,
            bytes: memory.read(lease)?[..4].to_vec(),
        }],
        vec![10],
    )?;
    let prefill_anchor = runtime.commit(scope, prefill)?;
    let decode = runtime.prepare(
        scope,
        prefill_anchor,
        StepKind::Decode,
        vec![Publication {
            kind: PublicationKind::KvCache,
            bytes: vec![5, 6, 7, 8],
        }],
        vec![20],
    )?;
    let decode_anchor = runtime.commit(scope, decode)?;
    memory.release(lease)?;

    println!(
        "synthetic_commit=pass genesis={} prefill={} decode={} output={} host_bytes={}",
        genesis.version,
        prefill_anchor.version,
        decode_anchor.version,
        runtime.output(scope, decode_anchor)?[0],
        memory.used()
    );
    Ok(())
}
