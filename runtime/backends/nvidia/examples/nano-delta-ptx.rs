// =============================================================================
// File: nano-delta-ptx.rs
// Description: Export the NVIDIA Nano GDP modules for the recorded device replay.
// Example: cargo run -p tenta-backend-nvidia --example nano-delta-ptx
// =============================================================================
use std::io::Write;
use tenta_backend_nvidia::{emitter::kernels::nemochonk::nano_delta_f32, kernel::Target};

fn main() -> std::io::Result<()> {
    for (name, target) in [("86", Target::Sm86), ("121", Target::Sm121a)] {
        for heads in [4, 8, 24] {
            let module = nano_delta_f32(target, heads).expect("valid local GDP head count");
            let mut file = std::fs::File::create_new(format!("gdp-{name}-{heads}.ptx"))?;
            file.write_all(module.image.text().as_bytes())?;
        }
    }
    Ok(())
}
