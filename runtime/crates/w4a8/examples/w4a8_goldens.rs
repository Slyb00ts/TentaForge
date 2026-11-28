// =============================================================================
// File: w4a8_goldens.rs
// Description: Prints a W4A8 golden fixture (`tests/fixtures/w4a8-goldens-v1.txt`, or `-v2.txt` with the argument `v2`) from the crate's scalar definition; `tests/goldens.rs` holds the checked-in files to this output and every kernel to the files.
// Example: cargo run -p tenta-w4a8 --example w4a8_goldens -- v2 > runtime/crates/w4a8/tests/fixtures/w4a8-goldens-v2.txt
// =============================================================================

#[path = "../tests/support/goldens.rs"]
mod goldens;

fn main() {
    if std::env::args().any(|a| a == "v2") {
        print!("{}", goldens::fixture_text_v2());
    } else {
        print!("{}", goldens::fixture_text());
    }
}
