// =============================================================================
// File: mod.rs
// Description: Shared exact-target argument parsing for native AMD proof examples.
// Example: ProofArguments::parse_env()?.validate_exact_target()
// =============================================================================

use std::env;
use std::io;
use tenta_backend_amd::discovery::{self, Device};

#[derive(Debug)]
pub struct ProofArguments {
    pub gpu_bdf: String,
    pub gpu_id: u32,
    pub render_node: String,
    pub artifact: String,
}

impl ProofArguments {
    pub fn parse_env() -> io::Result<Self> {
        let mut gpu_bdf = None;
        let mut gpu_id = None;
        let mut render_node = None;
        let mut artifact = None;
        let mut input = env::args().skip(1);
        while let Some(name) = input.next() {
            let value = input.next().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("missing value for {name}"),
                )
            })?;
            match name.as_str() {
                "--gpu-bdf" => gpu_bdf = Some(value),
                "--gpu-id" => {
                    gpu_id = Some(value.parse().map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidInput, "invalid gpu-id")
                    })?)
                }
                "--render-node" => render_node = Some(value),
                "--artifact" => artifact = Some(value),
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("unknown argument {name}"),
                    ));
                }
            }
        }
        Ok(Self {
            gpu_bdf: gpu_bdf.ok_or_else(|| missing("--gpu-bdf"))?,
            gpu_id: gpu_id.ok_or_else(|| missing("--gpu-id"))?,
            render_node: render_node.ok_or_else(|| missing("--render-node"))?,
            artifact: artifact.ok_or_else(|| missing("--artifact"))?,
        })
    }

    /// The arguments have to name the selected card — the one the proof runner opens —
    /// by its PCI address, and the `gpu_id` and render node the KFD topology reports for that
    /// address now (ADR-0030 point 6).
    pub fn validate_exact_target(&self) -> io::Result<()> {
        let device = Device::selected();
        let node = discovery::locate(device).map_err(io::Error::other)?;
        let expected_render = format!("/dev/dri/renderD{}", node.drm_render_minor);
        if self.gpu_bdf != device.bdf()
            || self.gpu_id != node.gpu_id
            || self.render_node != expected_render
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "arguments do not identify the selected GPU: expected --gpu-bdf {} --gpu-id {} \
                     --render-node {expected_render}",
                    device.bdf(),
                    node.gpu_id
                ),
            ));
        }
        Ok(())
    }
}

fn missing(name: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, format!("missing {name}"))
}
