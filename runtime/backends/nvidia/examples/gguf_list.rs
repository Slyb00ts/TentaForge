// =============================================================================
// File: gguf_list.rs
// Description: Lists a GGUF file's metadata keys (numbers and text) and its tensors (name, ggml type, dimensions):
//              the quickest way to see what a canonical encoder file holds.
// Example: cargo run --release -p tenta-backend-nvidia --example gguf_list -- model.gguf [name-prefix]
// =============================================================================

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::loader::{GgufFile, MetaValue};

    let mut arguments = std::env::args().skip(1);
    let path = arguments.next().ok_or("a GGUF path")?;
    let prefix = arguments.next().unwrap_or_default();
    let mut file = GgufFile::open(path)?;
    for (key, value) in &file.metadata {
        match value {
            MetaValue::Unsigned(n) => println!("{key} = {n}"),
            MetaValue::Float(x) => println!("{key} = {x}"),
            MetaValue::Text(t) => println!("{key} = {:?}", &t[..t.len().min(80)]),
            MetaValue::Other => {}
        }
    }
    for (name, tensor) in &file.tensors {
        if name.starts_with(&prefix) {
            println!("{name} type {} dims {:?}", tensor.ty, tensor.dims);
        }
    }
    if file.tensors.get(&prefix).is_some_and(|t| t.ty == 0)
        && let Ok(values) = file.read_tensor(&prefix)
    {
        println!(
            "{prefix}: {:?}",
            tenta_backend_nvidia::loader::f32_values(&values)
        );
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
