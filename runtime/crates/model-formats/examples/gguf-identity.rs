// =============================================================================
// File: gguf-identity.rs
// Description: Prints everything an admitted GGUF document knows about a file, as a diffable control.
// Example: cargo run -p tenta-model-formats --example gguf-identity -- <test models>/bench/bielik-7b-Q4_K_M.gguf
// =============================================================================

//! The GGUF reader sits in the `tenta` binary's closure, so a change inside it has to be shown not
//! to have moved what the reader says about a real file. This prints the whole answer — digest,
//! length, payload offset, every metadata entry and every tensor descriptor — in a form that is
//! meant to be diffed against the same run from before the change. Nothing is summarised, because a
//! summary is where a difference hides.

use std::io;
use tenta_model_formats::{
    GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
};

fn main() -> io::Result<()> {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: gguf-identity <model.gguf>");
        std::process::exit(2);
    };
    let mut original = GgufReadConstruction::<io::Empty>::holding(
        GgufReadInput::Path {
            path: path.clone().into(),
        },
        GgufLimits::default(),
    );
    if GgufDocument::read(&mut original, None).is_err() {
        if let Some(cause) = original.refusal() {
            eprintln!("{cause}");
        }
        return Err(io::Error::other("GGUF read interrupted"));
    }
    let outcome = original.into_ready();
    let GgufReadOutcome::Ready(read) = outcome else {
        return Err(io::Error::other("GGUF read incomplete"));
    };
    let document = read.document();
    println!("path {path}");
    println!("version {}", document.version());
    println!("file_len {}", document.file_len());
    println!("data_offset {}", document.data_offset());
    let mut digest = String::new();
    for byte in document.sha256() {
        digest.push_str(&format!("{byte:02x}"));
    }
    println!("sha256 {digest}");
    println!("metadata_entries {}", document.metadata_entries().len());
    for entry in document.metadata_entries() {
        println!(
            "metadata {} {:?} {:?}",
            entry.key, entry.value_type, entry.value
        );
    }
    println!("tensors {}", document.tensors().len());
    for tensor in document.tensors() {
        println!(
            "tensor {} {:?} {:?} offset {} bytes {}",
            tensor.name,
            tensor.dimensions,
            tensor.quantization,
            tensor.relative_offset,
            tensor.byte_len
        );
    }
    Ok(())
}
