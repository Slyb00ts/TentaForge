// =============================================================================
// File: nemochonk-directory.rs
// Description: Check the Nano 95B Preview tensor geometry without admitting weights.
// Example: cargo run -p tenta-model-formats --example nemochonk-directory -- target shard1 shard2
// =============================================================================

use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs::File, io::BufReader};
use tenta_model_formats::{
    GgufHeader, GgufLimits, GgufMetadata, GgufReadConstruction, GgufReadInput,
    validate_nemochonk_directory,
};

#[path = "nemochonk-directory/draft.rs"]
mod draft;
#[path = "nemochonk-directory/whole.rs"]
mod whole;

fn ordinary_vocabulary(h: &dyn GgufMetadata) -> Result<String, String> {
    let Some(tenta_model_formats::MetadataArray::String(tokens)) = h.array("tokenizer.ggml.tokens")
    else {
        return Err("missing vocabulary".into());
    };
    if tokens.len() != 262144 {
        return Err("unexpected vocabulary length".into());
    }
    let mut sha = Sha256::new();
    for token in &tokens[1000..] {
        sha.update((token.len() as u64).to_le_bytes());
        sha.update(token);
    }
    let hash: [u8; 32] = sha.finalize().into();
    Ok(hash.map(|b| format!("{b:02x}")).concat())
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let role = args.next().unwrap_or_default();
    let files: Vec<_> = args.collect();
    if role == "whole" {
        return whole::check(&files);
    }
    if role == "dflash" {
        let [config, weights] = files.as_slice() else {
            return Err("usage: nemochonk-directory dflash CONFIG WEIGHTS".into());
        };
        return draft::check(config, weights);
    }
    if !matches!(role.as_str(), "target" | "mtp" | "vision") || files.is_empty() || files.len() > 2
    {
        return Err("usage: nemochonk-directory target|mtp|vision FILE [SECOND_SHARD]".into());
    }
    let mut headers = Vec::new();
    for path in &files {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len();
        let mut read = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: BufReader::new(file),
                file_len,
            },
            GgufLimits::default(),
        );
        let h = GgufHeader::read(&mut read).map_err(|_| {
            read.refusal()
                .map_or_else(|| "interrupted".to_owned(), |e| e.to_string())
        })?;
        headers.push(h);
    }
    let members = headers
        .iter()
        .map(|h| h as &dyn GgufMetadata)
        .collect::<Vec<_>>();
    validate_nemochonk_directory(&role, &members)?;
    let mut counts = BTreeMap::new();
    let mut bytes = 0u64;
    let mut total = 0;
    for h in &members {
        for t in h.tensors() {
            total += 1;
            *counts.entry(t.quantization.name()).or_insert(0usize) += 1;
            bytes = bytes.checked_add(t.byte_len).ok_or("size overflow")?;
        }
    }
    let vocabulary = (role == "target")
        .then(|| ordinary_vocabulary(members[0]))
        .transpose()?;
    if let Some(hash) = vocabulary {
        println!("ordinary_vocabulary_sha256={hash}");
    }
    println!("{role} tensors={total} payload_bytes={bytes} types={counts:?}");
    Ok(())
}
