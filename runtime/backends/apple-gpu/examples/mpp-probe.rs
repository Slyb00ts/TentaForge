// =============================================================================
// File: mpp-probe.rs
// Description: Diagnostic: does a Metal Performance Primitives `matmul2d` (the M5 tensor units) compile at run time here, and how many TFLOPS does an fp16 product of the prefill's shape reach?
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example mpp-probe -- 512 17408 5120
// =============================================================================
//! **Diagnostic, not a gate result.** Times `C[M][N] = A[M][K] · B[N][K]ᵀ` (A and B half, C float)
//! with one `matmul2d` per threadgroup tile, the shape of a prefill projection (`M` tokens).

use std::process::ExitCode;

use tenta_backend_apple_gpu::device::{MetalBinding, MetalDevice, MetalDispatch};

const SOURCE: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Params { uint m; uint n; uint k; };

kernel void mpp_gemm(device TA *a [[buffer(0)]],
                     device TB *b [[buffer(1)]],
                     device TC *c [[buffer(2)]],
                     constant Params &p [[buffer(3)]],
                     uint2 group [[threadgroup_position_in_grid]]) {
    dextents<int32_t, 2> ea(p.k, p.m), eb(p.k, p.n), ec(p.n, p.m);
    array<int32_t, 2> sa_ = {1, (int32_t)p.k};
    array<int32_t, 2> sb_ = {1, (int32_t)p.k};
    array<int32_t, 2> sc_ = {1, (int32_t)p.n};
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> ta(a, ea, sa_);
    tensor<device TB, dextents<int32_t, 2>, tensor_inline> tb(b, eb, sb_);
    tensor<device TC, dextents<int32_t, 2>, tensor_inline> tc(c, ec, sc_);
    constexpr auto descriptor = matmul2d_descriptor(TILE_M, TILE_N, dynamic_length_v<int>, false, true);
    matmul2d<descriptor, execution_simdgroups<SIMDGROUPS>> op;
    auto sa = ta.slice(0, group.y * TILE_M);
    auto sb = tb.slice(0, group.x * TILE_N);
    auto sc = tc.slice(group.x * TILE_N, group.y * TILE_M);
    op.run(sa, sb, sc);
}
"#;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("mpp-probe: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: &[String]) -> Result<(), String> {
    let parse = |index: usize, default: u32| -> u32 {
        arguments
            .get(index)
            .and_then(|value| value.parse().ok())
            .unwrap_or(default)
    };
    let (m, n, k) = (parse(0, 512), parse(1, 17408), parse(2, 5120));
    let (tile_m, tile_n, simdgroups) = (parse(3, 64), parse(4, 64), parse(5, 4));
    let kind = arguments.get(6).map(String::as_str).unwrap_or("half");
    let (ta, tb, tc, ab, cb) = match kind {
        "int8" => ("int8_t", "int8_t", "int32_t", 1usize, 4usize),
        "h_i8" => ("half", "int8_t", "float", 2, 4),
        "fp8" => (
            "metal_fp8_e4m3_format",
            "metal_fp8_e4m3_format",
            "float",
            1,
            4,
        ),
        "bf16" => ("bfloat", "bfloat", "float", 2, 4),
        "float" => ("float", "float", "float", 4, 4),
        _ => ("half", "half", "float", 2, 4),
    };
    let source = format!(
        "#define TA {ta}\n#define TB {tb}\n#define TC {tc}\n#define TILE_M {tile_m}\n#define TILE_N {tile_n}\n#define SIMDGROUPS {simdgroups}\n{SOURCE}"
    );
    let device = MetalDevice::open_default().map_err(|e| e.to_string())?;
    let library = device.compile(&source).map_err(|e| e.to_string())?;
    let pipeline = device
        .pipeline(&library, "mpp_gemm")
        .map_err(|e| e.to_string())?;
    println!(
        "compiled; max threads {}",
        pipeline.max_threads_per_threadgroup()
    );
    let mut a = device
        .allocate(m as usize * k as usize * ab)
        .map_err(|e| e.to_string())?;
    let mut b = device
        .allocate(n as usize * k as usize * ab)
        .map_err(|e| e.to_string())?;
    let mut c = device
        .allocate(m as usize * n as usize * cb)
        .map_err(|e| e.to_string())?;
    for (i, byte) in a.as_bytes_mut().iter_mut().enumerate() {
        *byte = if ab == 1 {
            1
        } else {
            (i % ab == ab - 1) as u8 * 0x20
        };
    }
    for (i, byte) in b.as_bytes_mut().iter_mut().enumerate() {
        *byte = if ab == 1 {
            (i % 5) as u8
        } else {
            (i % ab == ab - 1) as u8 * 0x20
        };
    }
    let params: Vec<u8> = [m, n, k].iter().flat_map(|v| v.to_le_bytes()).collect();
    let grid = [
        (n as usize).div_ceil(tile_n as usize),
        (m as usize).div_ceil(tile_m as usize),
        1,
    ];
    let threads = [simdgroups as usize * 32, 1, 1];
    let mut best = f64::MAX;
    for round in 0..12 {
        // SAFETY: the buffers are sized for (m, n, k) as the parameters state; the kernel reads
        // `a`, `b` and writes `c` within them; the grid covers the output once.
        #[allow(unsafe_code)]
        let dispatch = unsafe {
            MetalDispatch::unchecked(
                &pipeline,
                vec![
                    MetalBinding::Read(&a),
                    MetalBinding::Read(&b),
                    MetalBinding::Write(&mut c),
                    MetalBinding::Inline(params.clone()),
                ],
                grid,
                threads,
            )
        };
        let report = device.run(&[dispatch]).map_err(|e| e.to_string())?;
        if round >= 2 {
            best = best.min(report.gpu_seconds);
        }
    }
    let flops = 2.0 * m as f64 * n as f64 * k as f64;
    let first = i32::from_le_bytes(c.as_bytes()[..4].try_into().unwrap());
    println!(
        "m={m} n={n} k={k} tile={tile_m}x{tile_n} simdgroups={simdgroups} best_ms={:.3} tflops={:.2} c[0]={first}",
        best * 1e3,
        flops / best / 1e12
    );
    Ok(())
}
