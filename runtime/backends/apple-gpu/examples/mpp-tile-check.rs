// =============================================================================
// File: mpp-tile-check.rs
// Description: Diagnostic: is a Metal Performance Primitives `matmul2d` tile correct on this GPU? Checks tile shapes, precision flags, operand loading by tensor view and by the M5 hand-mapped fragment layout against a CPU reference, and dumps the cooperative tensors' element-to-index maps.
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example mpp-tile-check
// =============================================================================
//! **Diagnostic, not a gate result.** Every case computes `C[M][N] = A[M][K] · B[N][K]ᵀ` on half
//! operands that are exact in half, sums in float, and compares with a float CPU reference. The
//! process exits non-zero when any case that compiled disagrees with the reference.

use std::process::ExitCode;

use tenta_backend_apple_gpu::device::{MetalBinding, MetalDevice, MetalDispatch};

const M: usize = 512;
const N: usize = 512;
const K: usize = 512;

const TILE_SOURCE: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Params { uint m; uint n; uint k; };

#define TENSORS \
    dextents<int32_t, 2> ea(p.k, p.m), eb(p.k, p.n), ec(p.n, p.m); \
    array<int32_t, 2> sa_ = {1, (int32_t)p.k}; \
    array<int32_t, 2> sb_ = {1, (int32_t)p.k}; \
    array<int32_t, 2> sc_ = {1, (int32_t)p.n}; \
    tensor<device half, dextents<int32_t, 2>, tensor_inline> ta(a, ea, sa_); \
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tb(b, eb, sb_); \
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tc(c, ec, sc_);

#if MODE == 0
// One matmul2d over the whole reduction length.
kernel void tile_gemm(device half *a [[buffer(0)]], device half *b [[buffer(1)]],
                      device float *c [[buffer(2)]], constant Params &p [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]]) {
    TENSORS
    constexpr auto descriptor = matmul2d_descriptor(TILE_M, TILE_N, dynamic_length_v<int>, false, true, RELAXED);
    matmul2d<descriptor, execution_simdgroups<SIMDGROUPS>> op;
    auto sa = ta.slice(0, group.y * TILE_M);
    auto sb = tb.slice(0, group.x * TILE_N);
    auto sc = tc.slice(group.x * TILE_N, group.y * TILE_M);
    op.run(sa, sb, sc);
}
#elif MODE == 1
// Sixteen-wide reduction steps accumulated in a cooperative tensor (what the kernels do).
kernel void tile_gemm(device half *a [[buffer(0)]], device half *b [[buffer(1)]],
                      device float *c [[buffer(2)]], constant Params &p [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]]) {
    TENSORS
    constexpr auto descriptor = matmul2d_descriptor(TILE_M, TILE_N, 16, false, true, RELAXED,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<SIMDGROUPS>> op;
    auto sa0 = ta.slice(0, group.y * TILE_M);
    auto sb0 = tb.slice(0, group.x * TILE_N);
    auto acc = op.get_destination_cooperative_tensor<decltype(sa0), decltype(sb0), float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }
    for (uint k0 = 0; k0 < p.k; k0 += 16) {
        auto sa = ta.slice(k0, group.y * TILE_M);
        auto sb = tb.slice(k0, group.x * TILE_N);
        op.run(sa, sb, acc);
    }
    auto sc = tc.slice(group.x * TILE_N, group.y * TILE_M);
    acc.store(sc);
}
#elif MODE == 2
// 16 x 32 x 16, one simdgroup, operands written element by element in the M5 fragment layout.
kernel void tile_gemm(device half *a [[buffer(0)]], device half *b [[buffer(1)]],
                      device float *c [[buffer(2)]], constant Params &p [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto descriptor = matmul2d_descriptor(16, 32, 16, false, true, RELAXED,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    for (uint i = 0; i < 16; ++i) {
        ct_c[i] = 0.0f;
    }
    const uint row0 = group.y * 16;
    const uint col0 = group.x * 32;
    for (uint k0 = 0; k0 < p.k; k0 += 16) {
        for (uint ri = 0; ri < 2; ++ri) {
            for (uint j = 0; j < 4; ++j) {
                ct_a[ri * 4 + j] = a[(row0 + fm + 8 * ri) * p.k + k0 + fn + j];
            }
        }
        for (uint nn = 0; nn < 2; ++nn) {
            for (uint ri = 0; ri < 2; ++ri) {
                for (uint j = 0; j < 4; ++j) {
                    ct_b[nn * 8 + ri * 4 + j] = b[(col0 + nn * 16 + fm + 8 * ri) * p.k + k0 + fn + j];
                }
            }
        }
        op.run(ct_a, ct_b, ct_c);
    }
    for (uint nn = 0; nn < 2; ++nn) {
        for (uint ri = 0; ri < 2; ++ri) {
            for (uint j = 0; j < 4; ++j) {
                c[(row0 + fm + 8 * ri) * p.n + col0 + nn * 16 + fn + j] = ct_c[nn * 8 + ri * 4 + j];
            }
        }
    }
}
#elif MODE == 3
// 16 x 32 x 16, one simdgroup, operands loaded and the result stored through tensor views.
kernel void tile_gemm(device half *a [[buffer(0)]], device half *b [[buffer(1)]],
                      device float *c [[buffer(2)]], constant Params &p [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]]) {
    TENSORS
    constexpr auto descriptor = matmul2d_descriptor(16, 32, 16, false, true, RELAXED,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto sa0 = ta.slice(0, group.y * 16);
    auto sb0 = tb.slice(0, group.x * 32);
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) {
        ct_c[i] = 0.0f;
    }
    for (uint k0 = 0; k0 < p.k; k0 += 16) {
        auto sa = ta.slice(k0, group.y * 16);
        auto sb = tb.slice(k0, group.x * 32);
        ct_a.load(sa);
        ct_b.load(sb);
        op.run(ct_a, ct_b, ct_c);
    }
    auto sc = tc.slice(group.x * 32, group.y * 16);
    ct_c.store(sc);
}
#else
// The cooperative tensors' own element-to-index maps, one simdgroup: out[tensor][lane][element] =
// (valid, index 0, index 1) for the left input, the right input and the destination, at reduction depth DESC_K.
kernel void tile_gemm(device int *out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto descriptor = matmul2d_descriptor(16, 32, DESC_K, false, true, RELAXED,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    for (uint i = 0; i < 64; ++i) {
        out[((0 * 32 + lane) * 64 + i) * 3 + 0] = i < ct_a.get_capacity() ? int(ct_a.is_valid_element(i)) : -1;
        out[((1 * 32 + lane) * 64 + i) * 3 + 0] = i < ct_b.get_capacity() ? int(ct_b.is_valid_element(i)) : -1;
        out[((2 * 32 + lane) * 64 + i) * 3 + 0] = i < ct_c.get_capacity() ? int(ct_c.is_valid_element(i)) : -1;
        if (i < ct_a.get_capacity()) {
            auto index = ct_a.get_multidimensional_index(i);
            out[((0 * 32 + lane) * 64 + i) * 3 + 1] = int(index[0]);
            out[((0 * 32 + lane) * 64 + i) * 3 + 2] = int(index[1]);
        }
        if (i < ct_b.get_capacity()) {
            auto index = ct_b.get_multidimensional_index(i);
            out[((1 * 32 + lane) * 64 + i) * 3 + 1] = int(index[0]);
            out[((1 * 32 + lane) * 64 + i) * 3 + 2] = int(index[1]);
        }
        if (i < ct_c.get_capacity()) {
            auto index = ct_c.get_multidimensional_index(i);
            out[((2 * 32 + lane) * 64 + i) * 3 + 1] = int(index[0]);
            out[((2 * 32 + lane) * 64 + i) * 3 + 2] = int(index[1]);
        }
    }
}
#endif
"#;

/// The half bits of a value that is exact in half (a multiple of 1/16 in [-2, 2]).
fn half_bits(value: f32) -> u16 {
    if value == 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = ((bits & 0x007f_ffff) >> 13) as u16;
    sign | ((exponent as u16) << 10) | mantissa
}

struct Case {
    label: String,
    mode: u32,
    tile_m: usize,
    tile_n: usize,
    simdgroups: usize,
    relaxed: bool,
}

enum Outcome {
    NoCompile(String),
    Ran {
        mismatches: usize,
        max_error: f32,
        tflops: f64,
    },
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("mpp-tile-check: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<bool, String> {
    let device = MetalDevice::open_default().map_err(|e| e.to_string())?;
    let mut a_values = vec![0f32; M * K];
    let mut b_values = vec![0f32; N * K];
    let mut state = 0x9e37_79b9u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 16) % 33) as f32 / 16.0 - 1.0
    };
    a_values.iter_mut().for_each(|v| *v = next());
    b_values.iter_mut().for_each(|v| *v = next());
    let mut reference = vec![0f32; M * N];
    let mut magnitude = vec![0f32; M * N];
    for m in 0..M {
        for n in 0..N {
            let (mut sum, mut abs) = (0f32, 0f32);
            for k in 0..K {
                let product = a_values[m * K + k] * b_values[n * K + k];
                sum += product;
                abs += product.abs();
            }
            reference[m * N + n] = sum;
            magnitude[m * N + n] = abs;
        }
    }

    let mut cases = Vec::new();
    for relaxed in [true, false] {
        for (mode, name) in [(0u32, "whole-k"), (1, "k16-steps")] {
            for (tm, tn, sg) in [
                (16, 32, 1),
                (32, 32, 1),
                (64, 32, 1),
                (16, 16, 1),
                (32, 32, 4),
                (64, 32, 4),
                (64, 64, 4),
            ] {
                cases.push(Case {
                    label: format!("{name} {tm}x{tn} simdgroups={sg}"),
                    mode,
                    tile_m: tm,
                    tile_n: tn,
                    simdgroups: sg,
                    relaxed,
                });
            }
        }
        for (mode, name) in [(2u32, "fragment-layout(M5 map)"), (3, "tensor-load/store")] {
            cases.push(Case {
                label: format!("{name} 16x32 simdgroups=1"),
                mode,
                tile_m: 16,
                tile_n: 32,
                simdgroups: 1,
                relaxed,
            });
        }
    }

    println!("device check: M={M} N={N} K={K}; operands exact in half, float reference");
    println!(
        "{:<8} {:<44} {:>10} {:>12} {:>8}",
        "relaxed", "case", "mismatches", "max_abs_err", "tflops"
    );
    let mut all_correct = true;
    for case in &cases {
        let outcome = run_case(&device, case, &a_values, &b_values, &reference, &magnitude);
        match outcome {
            Outcome::NoCompile(reason) => {
                let first = reason
                    .lines()
                    .find(|l| l.contains("error"))
                    .unwrap_or(&reason);
                println!(
                    "{:<8} {:<44} does not compile: {}",
                    case.relaxed,
                    case.label,
                    first.trim()
                );
            }
            Outcome::Ran {
                mismatches,
                max_error,
                tflops,
            } => {
                if mismatches != 0 {
                    all_correct = false;
                }
                println!(
                    "{:<8} {:<44} {:>10} {:>12.5} {:>8.2}",
                    case.relaxed, case.label, mismatches, max_error, tflops
                );
            }
        }
    }
    dump_maps(&device, 16)?;
    dump_maps(&device, 32)?;
    Ok(all_correct)
}

fn run_case(
    device: &MetalDevice,
    case: &Case,
    a_values: &[f32],
    b_values: &[f32],
    reference: &[f32],
    magnitude: &[f32],
) -> Outcome {
    let source = format!(
        "#define MODE {}\n#define TILE_M {}\n#define TILE_N {}\n#define SIMDGROUPS {}\n#define RELAXED {}\n{TILE_SOURCE}",
        case.mode, case.tile_m, case.tile_n, case.simdgroups, case.relaxed
    );
    let library = match device.compile(&source) {
        Ok(library) => library,
        Err(error) => return Outcome::NoCompile(error.to_string()),
    };
    let pipeline = match device.pipeline(&library, "tile_gemm") {
        Ok(pipeline) => pipeline,
        Err(error) => return Outcome::NoCompile(error.to_string()),
    };
    let mut a = device.allocate(M * K * 2).expect("allocate A");
    let mut b = device.allocate(N * K * 2).expect("allocate B");
    let mut c = device.allocate(M * N * 4).expect("allocate C");
    for (chunk, value) in a
        .as_bytes_mut()
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(a_values)
    {
        *chunk = half_bits(*value).to_le_bytes();
    }
    for (chunk, value) in b
        .as_bytes_mut()
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(b_values)
    {
        *chunk = half_bits(*value).to_le_bytes();
    }
    c.as_bytes_mut().fill(0);
    let params: Vec<u8> = [M as u32, N as u32, K as u32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let grid = [N / case.tile_n, M / case.tile_m, 1];
    let threads = [case.simdgroups * 32, 1, 1];
    let mut best = f64::MAX;
    for round in 0..8 {
        // SAFETY: the buffers are sized for (M, N, K) as the parameters state; every case's grid
        // covers the output once and its kernel reads and writes within them.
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
        match device.run(&[dispatch]) {
            Ok(report) if round >= 2 => best = best.min(report.gpu_seconds),
            Ok(_) => {}
            Err(error) => return Outcome::NoCompile(format!("error: run failed: {error}")),
        }
    }
    let (mut mismatches, mut max_error) = (0usize, 0f32);
    for (index, chunk) in c.as_bytes().as_chunks::<4>().0.iter().enumerate() {
        let value = f32::from_le_bytes(*chunk);
        let error = (value - reference[index]).abs();
        max_error = max_error.max(if error.is_nan() { f32::INFINITY } else { error });
        if error.is_nan() || error > 1e-3 * magnitude[index] + 1e-3 {
            mismatches += 1;
        }
    }
    Outcome::Ran {
        mismatches,
        max_error,
        tflops: 2.0 * (M * N * K) as f64 / best / 1e12,
    }
}

/// Prints the cooperative tensors' own element maps next to the M5 fragment map the kernels assume.
fn dump_maps(device: &MetalDevice, depth: u32) -> Result<(), String> {
    let source = format!(
        "#define MODE 4\n#define TILE_M 16\n#define TILE_N 32\n#define SIMDGROUPS 1\n#define RELAXED true\n#define DESC_K {depth}\n{TILE_SOURCE}"
    );
    let library = match device.compile(&source) {
        Ok(library) => library,
        Err(error) => {
            println!("element map 16x32x{depth}: does not compile: {error}");
            return Ok(());
        }
    };
    let pipeline = device
        .pipeline(&library, "tile_gemm")
        .map_err(|e| e.to_string())?;
    let mut out = device
        .allocate(3 * 32 * 64 * 3 * 4)
        .map_err(|e| e.to_string())?;
    out.as_bytes_mut().fill(0xff);
    // SAFETY: one simdgroup writes 3 x 32 x 64 x 3 ints, which the buffer holds exactly.
    #[allow(unsafe_code)]
    let dispatch = unsafe {
        MetalDispatch::unchecked(
            &pipeline,
            vec![MetalBinding::Write(&mut out)],
            [1, 1, 1],
            [32, 1, 1],
        )
    };
    device.run(&[dispatch]).map_err(|e| e.to_string())?;
    let values: Vec<i32> = out
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect();
    let at = |tensor: usize, lane: usize, element: usize| {
        let base = ((tensor * 32 + lane) * 64 + element) * 3;
        (values[base], values[base + 1], values[base + 2])
    };
    // Mac's assumption: (row, column) of the element, for the destination and the two inputs.
    let assumed = |tensor: usize, lane: usize, element: usize| -> (i32, i32) {
        let qid = lane >> 2;
        let fm = (qid & 4) | ((lane >> 1) & 3);
        let fn_ = ((qid & 2) | (lane & 1)) * 4;
        let (ri, j) = ((element / 4) % 2, element % 4);
        match tensor {
            0 => ((fm + 8 * ri) as i32, (fn_ + j) as i32),
            _ => {
                let nn = element / 8;
                match tensor {
                    1 => ((nn * 16 + fm + 8 * ri) as i32, (fn_ + j) as i32),
                    _ => ((fm + 8 * ri) as i32, (nn * 16 + fn_ + j) as i32),
                }
            }
        }
    };
    for (tensor, name) in [(0, "left input"), (1, "right input"), (2, "destination")] {
        let capacity = (0..64).filter(|&e| at(tensor, 0, e).0 >= 0).count();
        let (mut agree_row_col, mut agree_col_row) = (0, 0);
        for lane in 0..32 {
            for element in 0..capacity {
                let (_, i0, i1) = at(tensor, lane, element);
                let (row, col) = assumed(tensor, lane, element);
                agree_row_col += usize::from((i0, i1) == (row, col));
                agree_col_row += usize::from((i1, i0) == (row, col));
            }
        }
        println!(
            "element map 16x32x{depth} {name}: capacity {capacity}; elements agreeing with the M5 fragment map (written for depth 16): {agree_row_col}/{} as (row,col), {agree_col_row}/{} as (col,row)",
            32 * capacity,
            32 * capacity
        );
        for lane in [0usize, 1, 2, 4, 8, 16, 31] {
            let line: Vec<String> = (0..capacity)
                .map(|e| {
                    let (v, i0, i1) = at(tensor, lane, e);
                    if v == 1 {
                        format!("({i0},{i1})")
                    } else {
                        format!("x{v}")
                    }
                })
                .collect();
            println!("  lane {lane:>2}: {}", line.join(" "));
        }
    }
    Ok(())
}
