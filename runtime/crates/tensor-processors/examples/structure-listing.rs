// =============================================================================
// File: structure-listing.rs
// Description: Prints an ONNX file's export listing (its structure digest and its canonical lines' fingerprints), the text a class
//              rule lists an export by (`assets/graph-classes/`); with `--lines`, the canonical lines themselves.
// Example: cargo run -q -p tenta-tensor-processors --example structure-listing -- model.onnx > assets/graph-classes/<family>.listing
// =============================================================================

use tenta_tensor_processors::structure::GraphStructure;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let lines = arguments.iter().any(|argument| argument == "--lines");
    let Some(file) = arguments.iter().find(|argument| *argument != "--lines") else {
        return Err("names an ONNX file".into());
    };
    let structure = GraphStructure::read(&std::fs::read(file)?)?;
    if lines {
        for line in &structure.lines {
            println!("{line}");
        }
    } else {
        print!("{}", structure.export_listing());
    }
    Ok(())
}
