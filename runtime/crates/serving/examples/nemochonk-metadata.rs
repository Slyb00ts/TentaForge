// =============================================================================
// File: nemochonk-metadata.rs
// Description: Verify real Nano target GGUF metadata and tensor leaf receipts.
// Example: cargo run --release -p tenta-serving --example nemochonk-metadata -- first.gguf second.gguf
// =============================================================================

use sha2::{Digest, Sha256};
use std::fs::File;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_model_formats::{
    GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome, NanoGgufSet,
};
use tenta_request_runtime::intake::PinnedVersions;

fn main() -> Result<(), String> {
    let paths = std::env::args().skip(1).collect::<Vec<_>>();
    if !(1..=2).contains(&paths.len()) {
        return Err("expected one target or two ordered members".into());
    }
    let mut owners = Vec::new();
    for path in paths {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len();
        let reader = file;
        let mut read = GgufReadConstruction::holding(
            GgufReadInput::Reader { reader, file_len },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).map_err(|_| {
            read.refusal()
                .map_or_else(|| "interrupted".to_owned(), |e| e.to_string())
        })?;
        let GgufReadOutcome::Ready(owner) = read.into_ready() else {
            return Err("incomplete document".into());
        };
        owners.push(owner);
    }

    let mut set = NanoGgufSet::from_files("target", &mut owners)?;
    let pin = |name: &str| {
        SchemaId::new(name, 1)
            .map(|id| ContentHash::new(id, Sha256::digest(name.as_bytes()).into()))
            .map_err(|e| e.to_string())
    };
    let pins = PinnedVersions::pin(
        ContentHash::new(
            SchemaId::new("tenta-serving-model-version", 1).map_err(|e| e.to_string())?,
            *set.identity().1.digest(),
        ),
        pin("nano-test-processors")?,
        pin("nano-test-configuration")?,
        1048576,
    );
    let target =
        tenta_serving::model::prepare_nano_target(&mut set, &pins).map_err(|e| e.to_string())?;
    let bytes = target.manifest().encode().map_err(|e| e.to_string())?;
    let mut transferred = [0u64; 2];
    let mut leaves = 0;
    target
        .upload(
            &mut set,
            &mut vec![0; tenta_execution_artifact::TREE_CHUNK_BYTES as usize],
            || false,
            |span, _, chunk, _| {
                transferred[span as usize] += chunk.len() as u64;
                leaves += 1;
                Ok(())
            },
        )
        .map_err(|e| e.to_string())?;
    eprintln!(
        "leaves={leaves} spans={transferred:?} metadata={}",
        target.metadata().len()
    );
    println!(
        "members={} bytes={} tensors={} manifest_bytes={} manifest_sha256={}",
        set.members().len(),
        set.identity().0,
        set.tensors().len(),
        bytes.len(),
        <[u8; 32]>::from(Sha256::digest(bytes))
            .map(|b| format!("{b:02x}"))
            .concat()
    );
    Ok(())
}
