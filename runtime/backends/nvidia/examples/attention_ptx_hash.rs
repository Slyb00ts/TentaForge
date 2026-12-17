// =============================================================================
// File: attention_ptx_hash.rs
// Description: Prints a hash of the PTX text of every split attention kernel (decode, prompt tile, f16 and E4M3 pools, head widths 64 to 256) for one target and one accumulation width, and the split
//              rule's figures for it, so two trees (or two targets) can be compared byte for byte. A third argument names a
//              directory the split kernels' PTX is written to (the prompt tile, decode and combine kernels of every
//              width, heads of 512, the windowed builds and the E4M3 pool's too, outside the hash), for `ptxas -v` to
//              count their registers and for two trees' builds to be compared file by file.
// Example: attention_ptx_hash sm121a | attention_ptx_hash sm89 | attention_ptx_hash sm86 f32 | attention_ptx_hash sm86 f16
//          attention_ptx_hash sm86 f16 <dir>
// =============================================================================
use tenta_backend_nvidia::{
    emitter::kernels::{
        paged_flash::AttentionAccumulate,
        paged_flash_decode::{
            paged_flash_decode_effective_split, paged_flash_decode_max_splits,
            paged_flash_decode_split_e4m3, paged_flash_decode_split_f16,
            paged_flash_decode_split_windowed_f16,
        },
        paged_flash_split::{
            CodePowers, paged_flash_combine_f32, paged_flash_combine_windowed_f32,
            paged_flash_prompt_split_e4m3, paged_flash_prompt_split_f16,
            paged_flash_prompt_split_windowed_f16, paged_flash_prompt_split_windowed_fp8,
        },
    },
    kernel::Target,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let target = match args[1].as_str() {
        "sm121a" => Target::Sm121a,
        "sm89" => Target::Sm89,
        _ => Target::Sm86,
    };
    let accumulate = match args.get(2).map(String::as_str) {
        Some("f16") => AttentionAccumulate::F16,
        _ => AttentionAccumulate::F32,
    };
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut feed = |bytes: &[u8]| {
        for b in bytes {
            hash = (hash ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for d in [64_u32, 80, 96, 112, 128, 144, 160, 192, 224, 256] {
        for kernel in [
            paged_flash_decode_split_f16(target, d, accumulate),
            paged_flash_decode_split_e4m3(target, d, accumulate),
            paged_flash_prompt_split_f16(target, d, accumulate),
            paged_flash_prompt_split_e4m3(target, d, accumulate, CodePowers::Scales),
        ] {
            feed(kernel.expect("builds").image.text().as_bytes());
        }
    }
    let mut rule = Vec::new();
    for kv in [1_u32, 2, 3, 4, 8, 16] {
        rule.push(paged_flash_decode_max_splits(target, kv));
        for len in (1..300_000).step_by(997) {
            rule.push(paged_flash_decode_effective_split(target, kv, len));
        }
    }
    for v in &rule {
        feed(&v.to_le_bytes());
    }
    println!("ptx_and_rule_hash {hash:016x}");
    if let Some(dir) = args.get(3) {
        let mut kernels = Vec::new();
        for d in [64_u32, 80, 96, 112, 128, 144, 160, 192, 224, 256, 512] {
            kernels.push(paged_flash_prompt_split_f16(target, d, accumulate));
            kernels.push(paged_flash_prompt_split_windowed_f16(target, d, accumulate));
            // the plain E4M3 pool's windowed tile (`f32` accumulators, every target)
            kernels.push(paged_flash_prompt_split_windowed_fp8(target, d, accumulate));
            kernels.push(paged_flash_decode_split_f16(target, d, accumulate));
            kernels.push(paged_flash_decode_split_windowed_f16(target, d, accumulate));
            kernels.push(paged_flash_combine_f32(target, d, accumulate));
            kernels.push(paged_flash_combine_windowed_f32(target, d, accumulate));
            if d != 512 {
                // both roads of the planes' powers (one file where they are one build)
                for powers in [CodePowers::Scales, CodePowers::Halves] {
                    kernels.push(paged_flash_prompt_split_e4m3(target, d, accumulate, powers));
                }
                kernels.push(paged_flash_decode_split_e4m3(target, d, accumulate));
            }
        }
        // a build the emitter refuses (a window at heads of 512 before it was built) is left out
        for kernel in kernels.into_iter().filter_map(Result::ok) {
            let path = std::path::Path::new(dir).join(format!("{}.ptx", kernel.descriptor.name));
            std::fs::write(&path, kernel.image.text()).expect("writes");
        }
    }
}
