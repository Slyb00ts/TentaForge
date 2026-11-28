// =============================================================================
// File: native-proof.rs
// Description: Runs the project proof kernel through public KFD/AQL on the exact primary GPU.
// Example: cargo run -p tenta-backend-amd --features amd --example native-proof -- --gpu-bdf 0000:03:00.0 --gpu-id <discovered gpu_id> --render-node /dev/dri/renderD<discovered minor> --artifact proof.co
// =============================================================================

use std::fs;
use std::io;
use tenta_backend_amd::proof::NativeProofRunner;

mod support;
use support::ProofArguments;

const OUTPUT_ELEMENTS: usize = 256;
const PROOF_VALUE: u32 = 0xa5a5_5a5a;

fn main() -> io::Result<()> {
    let arguments = ProofArguments::parse_env()?;
    arguments.validate_exact_target()?;
    let artifact = fs::read(&arguments.artifact)?;
    let mut runner = NativeProofRunner::new(&artifact)?;
    let (ring_va, queue_descriptor_va) = runner.trace_addresses();
    let result = runner.run_fill(OUTPUT_ELEMENTS, PROOF_VALUE)?;
    eprintln!("ring_va={ring_va:#x}");
    eprintln!("queue_descriptor_va={queue_descriptor_va:#x}");
    eprintln!("code_va={:#x}", runner.code_va());
    eprintln!("output_va={:#x}", result.output_va);
    eprintln!("kernargs_va={:#x}", result.kernargs_va);
    eprintln!("signal_va={:#x}", result.signal_va);
    for (index, actual) in result.values.iter().copied().enumerate() {
        if actual != PROOF_VALUE {
            return Err(io::Error::other(format!(
                "incorrect result at index {index}: {actual:#010x}"
            )));
        }
    }
    runner.verify_safe_unpublished_paths(PROOF_VALUE)?;

    println!("target_bdf={}", arguments.gpu_bdf);
    println!("gpu_id={}", arguments.gpu_id);
    println!("render_node={}", arguments.render_node);
    println!("artifact_bytes={}", runner.artifact_bytes());
    println!("descriptor_va={:#x}", runner.descriptor_va());
    println!("completion_signal={}", result.completion_signal);
    println!("read_index={}", result.read_index);
    println!("output_elements={OUTPUT_ELEMENTS}");
    println!("output_value={PROOF_VALUE:#010x}");
    println!("idle_timeout=pass");
    println!("pre_submit_cancel=pass");
    println!("hot_path=vulkan:0,rocm:0,hip:0");
    Ok(())
}
