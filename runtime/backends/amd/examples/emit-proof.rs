// =============================================================================
// File: emit-proof.rs
// Description: Writes the deterministic proof-kernel code object to the requested file.
// Example: cargo run -p tenta-backend-amd --example emit-proof -- proof.co
// =============================================================================

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use tenta_backend_amd::emitter::Emitter;

fn main() -> ExitCode {
    let Some(path) = env::args_os().nth(1).map(PathBuf::from) else {
        eprintln!("usage: emit-proof FILE");
        return ExitCode::from(2);
    };
    let module = match Emitter::gfx1201().emit_proof() {
        Ok(module) => module,
        Err(error) => {
            eprintln!("emitter error: {error:?}");
            return ExitCode::from(1);
        }
    };
    if let Err(error) = fs::write(&path, &module.image) {
        eprintln!("failed to write {}: {error}", path.display());
        return ExitCode::from(1);
    }
    println!(
        "wrote {} B; descriptor={}, code={}; source_ir_sha256={}; artifact_sha256={}",
        module.image.len(),
        module.descriptor_offset,
        module.code_offset,
        hex(&module.manifest.source_ir_sha256),
        hex(&module.manifest.artifact_sha256),
    );
    ExitCode::SUCCESS
}

fn hex(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write;
        write!(&mut output, "{byte:02x}").expect("writing to String cannot fail");
    }
    output
}
