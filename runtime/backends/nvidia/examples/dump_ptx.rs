// Prints the PTX of one MXFP4 product kernel: `dump_ptx <groups>` (the wide kernel), or `dump_ptx tiled|deep|wide|k256`, or the pipelined kernel as `tokens:stages:ksteps:row_tiles`.
use tenta_backend_nvidia::{emitter::kernels::mxfp4_gemm, kernel::Target};
fn main() {
    let which = std::env::args().nth(1).unwrap_or_else(|| "1".into());
    let t = Target::Sm121a;
    let kernel = match which.as_str() {
        "tiled" => mxfp4_gemm::mxfp4_w4a4_gemm_tiled(t),
        "deep" => mxfp4_gemm::mxfp4_w4a4_gemm_tiled_deep(t),
        "wide" => mxfp4_gemm::mxfp4_w4a4_gemm_tiled_wide(t),
        "k256" => mxfp4_gemm::mxfp4_w4a4_gemm_tiled_k256(t),
        spec if spec.contains(':') => {
            let p: Vec<u32> = spec.split(':').map(|s| s.parse().unwrap()).collect();
            mxfp4_gemm::mxfp4_w4a4_gemm_pipelined(t, p[0], p[1], p[2], p[3])
        }
        groups => mxfp4_gemm::mxfp4_w4a4_gemm_wide(t, groups.parse().unwrap()),
    };
    print!("{}", kernel.unwrap().image.text());
}
