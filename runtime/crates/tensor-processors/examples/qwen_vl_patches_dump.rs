// =============================================================================
// File: qwen_vl_patches_dump.rs
// Description: Decodes a PNG or JPEG with `image-decode` v1 and writes the `qwen-vl-patches` v1 rows as little-endian binary32 (diagnostic; the input of the vision-tower differential).
// Example: cargo run --release -p tenta-tensor-processors --example qwen_vl_patches_dump -- image.png patches.f32
// =============================================================================

use std::{env, fs, process::ExitCode};

use tenta_tensor_processors::{
    IMAGE_LIMITS, decode_rgb,
    image::ImageHeader,
    vision_patches::{QWEN3_VL_SPEC, patch_values, qwen_vl_patches},
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let (Some(input), Some(output)) = (args.get(1), args.get(2)) else {
        eprintln!("usage: qwen_vl_patches_dump <image> <out.f32>");
        return ExitCode::FAILURE;
    };
    let Ok(bytes) = fs::read(input) else {
        eprintln!("cannot read {input}");
        return ExitCode::FAILURE;
    };
    let Ok(header) = ImageHeader::read(&bytes, &IMAGE_LIMITS) else {
        eprintln!("not an image this decoder admits");
        return ExitCode::FAILURE;
    };
    let Ok(image) = decode_rgb(&bytes, &header) else {
        eprintln!("decode failed");
        return ExitCode::FAILURE;
    };
    let Ok(patches) = qwen_vl_patches(&image.rgb, image.width, image.height, &QWEN3_VL_SPEC) else {
        eprintln!("patches refused");
        return ExitCode::FAILURE;
    };
    let mut raw = Vec::with_capacity(patches.patches.len() * 4);
    for v in &patches.patches {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    if fs::write(output, &raw).is_err() {
        eprintln!("cannot write {output}");
        return ExitCode::FAILURE;
    }
    println!(
        "image {}x{} -> grid {}x{} patches, {} merged tokens, {} values a patch, {} values",
        image.width,
        image.height,
        patches.grid_w,
        patches.grid_h,
        patches.merged_tokens(&QWEN3_VL_SPEC),
        patch_values(&QWEN3_VL_SPEC),
        patches.patches.len()
    );
    ExitCode::SUCCESS
}
