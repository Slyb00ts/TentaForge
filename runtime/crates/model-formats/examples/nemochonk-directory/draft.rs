// =============================================================================
// File: draft.rs
// Description: Inspect the block-readout DFlash2 sidecar for Nano 95B Preview.
// Example: nemochonk-directory dflash config.json model.safetensors
// =============================================================================

use std::{fs::File, io::Read};
use tenta_model_formats::{
    SafetensorsDocument, SafetensorsLimits, validate_nemochonk_draft_config,
    validate_nemochonk_draft_tensors,
};

pub(super) fn check(config_path: &str, weights: &str) -> Result<(), String> {
    let mut bytes = Vec::new();
    File::open(config_path)
        .and_then(|f| f.take(65537).read_to_end(&mut bytes))
        .map_err(|e| e.to_string())?;
    validate_nemochonk_draft_config(&bytes)?;
    let doc = SafetensorsDocument::read_file(weights, SafetensorsLimits::default())
        .map_err(|e| e.to_string())?;
    validate_nemochonk_draft_tensors(&doc)?;
    let hash = doc.sha256().map(|b| format!("{b:02x}")).concat();
    println!(
        "dflash tensors={} dtype=bf16 sha256={hash}",
        doc.tensors().len()
    );
    Ok(())
}
