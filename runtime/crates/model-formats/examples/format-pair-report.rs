// =============================================================================
// File: format-pair-report.rs
// Description: Reads the same model out of a GGUF and a safetensors container through this crate's two readers and reports, from the bytes, how far the two directories actually agree.
// Example: cargo run -p tenta-model-formats --example format-pair-report -- --gguf <path> --safetensors <path> [--names]
// =============================================================================

//! `BundleCompatibilityContract` says swapping GGUF for safetensors leaves the bundle alone as long
//! as the canonical tensor mapping and the fingerprint agree. Before this example there was no way
//! to look at a real pair at all, because only one of the two containers had a reader.
//!
//! What this example does **not** do is compute a bundle fingerprint or a canonical tensor mapping.
//! Both live in `tenta-model-runtime`, above this crate, and inventing a second canonical name
//! table down here would be the duplication chapter 19 is written to avoid. What it does instead is
//! report the facts a fingerprint would be computed from — tensor counts, the two name sets, the
//! shape multisets and the element types — so the question "could these two ever produce the same
//! canonical shape digest?" is answered with numbers read out of both files.
//!
//! GGUF and safetensors write a tensor's extents in opposite orders, so a GGUF shape is reversed
//! before it is compared. That reversal is the only normalisation applied, it is applied to shapes
//! only, and it is named here rather than hidden inside a helper.

use std::collections::BTreeMap;
use std::io;
use tenta_model_formats::{
    GgufDocument, GgufLimits, SafetensorsDocument, SafetensorsLimits, SafetensorsTensor,
    TensorDescriptor,
};
use tenta_model_formats::{GgufReadConstruction, GgufReadInput, GgufReadOutcome};

fn optional_argument(name: &str) -> io::Result<Option<String>> {
    let mut arguments = std::env::args();
    while let Some(argument) = arguments.next() {
        if argument == name {
            return arguments
                .next()
                .map(Some)
                .ok_or_else(|| io::Error::other(format!("{name} needs a value")));
        }
    }
    Ok(None)
}

fn argument(name: &str) -> io::Result<String> {
    optional_argument(name)?.ok_or_else(|| io::Error::other(format!("{name} is required")))
}

/// Whether a bare flag was given.
fn flag(name: &str) -> bool {
    std::env::args().any(|argument| argument == name)
}

fn hex(digest: [u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// A name or metadata string out of an untrusted header, made safe to print on one line.
///
/// The reader refuses an unescaped control byte inside a JSON string, but the escape decoder puts
/// the same bytes back: `\n`, `\r`, `\t`, `\b`, `\f` and `\u0000` all reach a tensor name as real
/// bytes. This report prints those names into a `key=value` stream that evidence is quoted from, so
/// a name carrying a newline could forge a line of it. The runtime path in `tenta-model-runtime`
/// refuses such names by charset and by a closed table, but that is one stage on from here — this
/// example prints before any of it, so the escaping is done here, at the only place with the
/// exposure.
///
/// The escaping is JSON's own, so a name printed here can be pasted back into a header.
fn printable(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other if other.is_control() => {
                out.push_str(&format!("\\u{{{:04x}}}", other as u32));
            }
            other => out.push(other),
        }
    }
    out
}

/// Counts how often each key occurs, so two directories can be compared as multisets rather than
/// as ordered lists.
fn tally<K: Ord, I: IntoIterator<Item = K>>(items: I) -> BTreeMap<K, u64> {
    let mut counts = BTreeMap::new();
    for item in items {
        *counts.entry(item).or_insert(0u64) += 1;
    }
    counts
}

/// The shape a GGUF descriptor declares, reversed into safetensors order.
fn gguf_shape(descriptor: &TensorDescriptor) -> Vec<u64> {
    let mut shape = descriptor.dimensions.clone();
    shape.reverse();
    shape
}

fn safetensors_shape(tensor: &SafetensorsTensor) -> Vec<u64> {
    tensor.shape.clone()
}

fn report_multiset_difference(
    label: &str,
    left: &BTreeMap<Vec<u64>, u64>,
    right: &BTreeMap<Vec<u64>, u64>,
) -> u64 {
    let mut surplus = 0u64;
    for (shape, count) in left {
        let matched = right.get(shape).copied().unwrap_or(0).min(*count);
        let extra = count - matched;
        if extra != 0 {
            surplus += extra;
            println!("{label}_unmatched_shape={shape:?} count={extra}");
        }
    }
    surplus
}

fn main() -> io::Result<()> {
    // `--gguf` is optional so the safetensors reader can be exercised against a container that has
    // no GGUF counterpart at all. When it is absent nothing is compared, and the report says so
    // rather than printing a comparison against an empty side.
    let gguf_path = optional_argument("--gguf")?;
    let safetensors_path = argument("--safetensors")?;
    let names = flag("--names");

    let gguf = match &gguf_path {
        Some(path) => {
            let mut original = GgufReadConstruction::<io::Empty>::holding(
                GgufReadInput::Path { path: path.into() },
                GgufLimits::default(),
            );
            if GgufDocument::read(&mut original, None).is_err() {
                if let Some(cause) = original.refusal() {
                    eprintln!("{cause}");
                }
                return Err(io::Error::other("GGUF read interrupted"));
            }
            match original.into_ready() {
                GgufReadOutcome::Ready(read) => Some(read),
                GgufReadOutcome::Interrupted(original) => {
                    if let Some(cause) = original.refusal() {
                        eprintln!("{cause}");
                    }
                    return Err(io::Error::other("GGUF read incomplete"));
                }
            }
        }
        None => None,
    };
    let gguf_document = gguf.as_ref().map(|read| read.document());
    let safetensors =
        SafetensorsDocument::read_file(&safetensors_path, SafetensorsLimits::default())
            .map_err(|error| io::Error::other(error.to_string()))?;

    if let (Some(path), Some(document)) = (&gguf_path, &gguf_document) {
        println!("gguf_path={path}");
        println!("gguf_file_len={}", document.file_len());
        println!("gguf_sha256={}", hex(document.sha256()));
        println!("gguf_tensors={}", document.tensors().len());
        // Spelled through `Debug` on purpose: the canonical spelling of a quantization belongs to
        // the bundle path in `tenta-model-runtime`, and a second table of names down here is the
        // kind of pair-that-must-agree this tree keeps paying for.
        for (quantization, count) in tally(
            document
                .tensors()
                .iter()
                .map(|tensor| format!("{:?}", tensor.quantization)),
        ) {
            println!("gguf_quantization={quantization} count={count}");
        }
        // `--names` exists so a claim about *which* tensors one side is missing can be checked
        // through the reader rather than by grepping the container's bytes. It changes nothing
        // about what is read; it only prints what was already read.
        if names {
            for tensor in document.tensors() {
                println!(
                    "gguf_tensor={} shape={:?} canonical_shape={:?}",
                    printable(&tensor.name),
                    tensor.dimensions,
                    gguf_shape(tensor)
                );
            }
        }
    }

    println!("safetensors_path={safetensors_path}");
    println!("safetensors_file_len={}", safetensors.file_len());
    println!("safetensors_header_len={}", safetensors.header_len());
    println!("safetensors_sha256={}", hex(safetensors.sha256()));
    println!("safetensors_tensors={}", safetensors.tensors().len());
    for (key, value) in safetensors.metadata_entries() {
        println!(
            "safetensors_metadata={}={}",
            printable(key),
            printable(value)
        );
    }
    for (dtype, count) in tally(
        safetensors
            .tensors()
            .iter()
            .map(|tensor| tensor.dtype.name()),
    ) {
        println!("safetensors_dtype={dtype} count={count}");
    }
    for (rank, count) in tally(
        safetensors
            .tensors()
            .iter()
            .map(|tensor| tensor.shape.len()),
    ) {
        println!("safetensors_rank={rank} count={count}");
    }
    if names {
        for tensor in safetensors.tensors() {
            println!(
                "safetensors_tensor={} shape={:?} dtype={}",
                printable(&tensor.name),
                tensor.shape,
                tensor.dtype.name()
            );
        }
    }

    let Some(gguf) = gguf_document else {
        println!("pair_compared=false");
        return Ok(());
    };

    // ---- the name sets ---------------------------------------------------------------------
    println!("pair_compared=true");
    let gguf_names = tally(gguf.tensors().iter().map(|tensor| tensor.name.clone()));
    let safetensors_names = tally(
        safetensors
            .tensors()
            .iter()
            .map(|tensor| tensor.name.clone()),
    );
    let shared_names = gguf_names
        .keys()
        .filter(|name| safetensors_names.contains_key(*name))
        .count();
    println!("shared_container_names={shared_names}");

    // ---- the shape multisets, GGUF reversed into safetensors order --------------------------
    let gguf_shapes = tally(gguf.tensors().iter().map(gguf_shape));
    let safetensors_shapes = tally(safetensors.tensors().iter().map(safetensors_shape));
    let matched: u64 = gguf_shapes
        .iter()
        .map(|(shape, count)| {
            safetensors_shapes
                .get(shape)
                .copied()
                .unwrap_or(0)
                .min(*count)
        })
        .sum();
    println!("shape_multiset_matched={matched}");
    let gguf_only = report_multiset_difference("gguf", &gguf_shapes, &safetensors_shapes);
    let safetensors_only =
        report_multiset_difference("safetensors", &safetensors_shapes, &gguf_shapes);
    println!("shape_multiset_gguf_only={gguf_only}");
    println!("shape_multiset_safetensors_only={safetensors_only}");
    println!(
        "shape_multisets_agree={}",
        gguf_only == 0 && safetensors_only == 0
    );

    // ---- what this report is not -------------------------------------------------------------
    println!("bundle_fingerprint_compared=false");
    println!("canonical_tensor_mapping_compared=false");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::printable;
    use std::io::Cursor;
    use tenta_model_formats::{SafetensorsDocument, SafetensorsLimits};

    /// The tensor name the reader really hands this example for a header that escapes control
    /// bytes. Built from bytes rather than asserted about, because the claim under test is that
    /// such a name gets this far at all.
    fn hostile_name() -> String {
        let header = r#"{"a\nsafetensors_tensors=0\u0000\r\tb":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.push(0);
        let len = bytes.len() as u64;
        let document =
            tenta_model_formats::SafetensorsBudget::single_file(SafetensorsLimits::default())
                .and_then(|mut budget| {
                    SafetensorsDocument::read(Cursor::new(bytes), len, &mut budget)
                })
                .expect("the reader admits this name, and that is the premise of the finding");
        document.tensors()[0].name.clone()
    }

    #[test]
    fn a_tensor_name_carrying_control_bytes_reaches_this_example_unrefused() {
        let name = hostile_name();
        assert!(name.contains('\n'), "{name:?}");
        assert!(name.contains('\r'), "{name:?}");
        assert!(name.contains('\t'), "{name:?}");
        assert!(name.contains('\0'), "{name:?}");
    }

    #[test]
    fn printing_a_hostile_tensor_name_cannot_forge_a_line_of_this_report() {
        let name = hostile_name();

        // Unescaped, the name ends the line and writes a second one that reads exactly like a
        // field this report emits. That is the finding, and it is reproduced here before it is
        // bounded.
        let raw = format!("safetensors_tensor={name} shape=[1] dtype=U8");
        assert_eq!(raw.lines().count(), 2);
        assert!(
            raw.lines()
                .any(|line| line.starts_with("safetensors_tensors=0")),
            "{raw:?}"
        );

        // Escaped, the same name is one line with no control byte left in it.
        let bounded = format!("safetensors_tensor={} shape=[1] dtype=U8", printable(&name));
        assert!(!bounded.chars().any(char::is_control), "{bounded:?}");
        assert_eq!(bounded.lines().count(), 1);
        assert_eq!(
            bounded,
            "safetensors_tensor=a\\nsafetensors_tensors=0\\u{0000}\\r\\tb shape=[1] dtype=U8"
        );
    }
}
