// =============================================================================
// File: whole.rs
// Description: Exercise complete GGUF reads and a second pass over retained files.
// Example: nemochonk-directory whole target first.gguf second.gguf
// =============================================================================

use std::{collections::BTreeMap, fs::File};
use tenta_model_formats::{
    GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
    NanoTargetSource,
};

fn hex(bytes: [u8; 32]) -> String {
    bytes.map(|b| format!("{b:02x}")).concat()
}

pub(super) fn check(args: &[String]) -> Result<(), String> {
    let Some((role, paths)) = args.split_first() else {
        return Err("missing role".into());
    };
    if !matches!(
        (role.as_str(), paths.len()),
        ("target", 1 | 2) | ("vision" | "mtp", 1)
    ) {
        return Err("expected whole ROLE FILE [SECOND_SHARD]".into());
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
    let documents = owners.iter().map(|o| o.document()).collect::<Vec<_>>();
    let descriptors = documents
        .iter()
        .map(|d| (d.file_len(), d.digest()))
        .collect::<Vec<_>>();
    let mut set = NanoTargetSource::from_files(role, &mut owners)?;
    set.verify_all(&mut vec![0; 1 << 20])?;
    let (length, digest) = set.identity();
    let mut directory = BTreeMap::new();
    for entry in set.tensors() {
        let t = entry.tensor();
        let global = entry.aggregate_offset();
        let source = set.resolve(
            (length, digest),
            &t.name,
            global,
            t.byte_len,
            &t.dimensions,
            t.quantization,
        )?;
        directory.insert(
            &t.name,
            format!(
                "{}\t{}\t{global}\t{}\t{}\t{}",
                source.member(),
                source.local_offset(),
                t.byte_len,
                t.quantization.ggml_type(),
                hex(source.digest())
            ),
        );
    }
    for (i, (len, hash)) in descriptors.into_iter().enumerate() {
        println!("member\t{i}\t{len}\t{}", hex(hash));
    }
    println!("source\t{role}\t{length}\t{}", hex(*digest.digest()));
    for (name, row) in directory {
        println!("tensor\t{name}\t{row}");
    }
    Ok(())
}
