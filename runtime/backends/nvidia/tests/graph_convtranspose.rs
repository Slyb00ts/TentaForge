// =============================================================================
// File: graph_convtranspose.rs
// Description: The ConvTranspose kernel (`convtranspose_f32`) on a real card at every count of filters a thread it is built for
//              (`CONVTRANSPOSE_PER_THREAD`): every output is the definition's bits (the channels summed in order as `acc + f32(x * w)` from `+0.0`,
//              then the bias), each image of a batch is bit-equal to the same image alone, over windows of one to sixteen taps, filter counts
//              that leave a partial set, channel counts that leave a partial turn of the loop, and weights and outputs off the alignment of the
//              wide loads and stores (the paths of a load or a store a tap). Ignored by default (a GPU process on card 0); run by name with
//              `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia --features nvidia
//          --test graph_convtranspose -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use tenta_backend_nvidia::driver::{Arg, DeviceBuffer, Driver};
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    CONVTRANSPOSE_PER_THREAD, GRAPH_KERNEL_BLOCK, convtranspose_f32, convtranspose_per_thread,
    convtranspose_threads,
};
use tenta_backend_nvidia::kernel::Target;

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1_u64 << 24) as f32 * 2.0 - 1.0
    }
}

/// The definition: `out[n, m, ih * kh + th, iw * kw + tw]` is the sum over the channels ascending of `x[n, c, ih, iw] * w[c, m, th, tw]` as
/// `acc + f32(x * w)` from `+0.0`, then the bias.
#[allow(clippy::too_many_arguments)]
fn definition(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    (n, c, h, wd): (usize, usize, usize, usize),
    m: usize,
    (kh, kw): (usize, usize),
) -> Vec<u32> {
    let (ho, wo) = (h * kh, wd * kw);
    let mut out = vec![0_u32; n * m * ho * wo];
    for b in 0..n {
        for f in 0..m {
            for ih in 0..h {
                for iw in 0..wd {
                    for th in 0..kh {
                        for tw in 0..kw {
                            let mut acc = 0.0_f32;
                            for ch in 0..c {
                                let product = x[((b * c + ch) * h + ih) * wd + iw]
                                    * w[((ch * m + f) * kh + th) * kw + tw];
                                acc += product;
                            }
                            acc += bias[f];
                            out[((b * m + f) * ho + ih * kh + th) * wo + iw * kw + tw] =
                                acc.to_bits();
                        }
                    }
                }
            }
        }
    }
    out
}

/// A buffer holding `values` after `skew` bytes: 0 on the allocation's own alignment, 4 off the 8 and 16 bytes of the wide loads and stores.
fn upload_at(
    card: &std::sync::Arc<tenta_backend_nvidia::driver::Card>,
    values: &[f32],
    skew: usize,
) -> DeviceBuffer {
    let mut bytes = vec![0_u8; skew];
    bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    let buffer = card.alloc(bytes.len().max(16)).unwrap();
    buffer.write(&bytes).unwrap();
    buffer
}

/// **Every count of filters a thread answers the definition's bits, and each image of a batch answers its bits alone**, with the weights and the
/// output on and off the wide accesses' alignment.
///
/// **Mutation.** Sum a channel out of order or fuse its product (`fma`), give a set's filter the stride of a tap, let the filter sets of one block of
/// positions read another block's inputs, drop the alignment check of the wide load or the paired store, or skip the channels past the last whole
/// turn: a comparison fails.
#[test]
#[ignore = "opens card 0"]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn every_count_of_filters_a_thread_answers_the_definition_alone_and_in_a_batch() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = Target::of_capability(card.info().compute_capability)
        .expect("a card of a profile the backend has kernels for");
    let mut keep = Vec::new();
    let functions: Vec<_> = CONVTRANSPOSE_PER_THREAD
        .iter()
        .map(|per_thread| {
            let kernel = convtranspose_f32(target, *per_thread, None, &[]).unwrap();
            let module = card.load_ptx(kernel.image.text()).unwrap();
            let function = module.function(&kernel.descriptor.name).unwrap();
            keep.push(module);
            (*per_thread, function)
        })
        .collect();
    assert!(
        CONVTRANSPOSE_PER_THREAD.contains(&convtranspose_per_thread(1))
            && CONVTRANSPOSE_PER_THREAD.contains(&convtranspose_per_thread(24)),
        "the rule names a built count"
    );
    // (images, channels, h, w, filters, kh, kw): PP-OCR v5 detection's two windows at a small side, filters past a whole set, channels past a
    // whole turn, windows of one, eight, nine and sixteen taps, and a two-wide window whose taps fill more than one group
    let shapes = [
        (
            3_usize, 24_usize, 9_usize, 13_usize, 24_usize, 2_usize, 2_usize,
        ),
        (3, 24, 17, 11, 1, 2, 2),
        (2, 7, 5, 6, 7, 2, 2),
        (2, 5, 4, 9, 4, 2, 2),
        (2, 3, 3, 3, 5, 1, 1),
        (2, 6, 4, 3, 2, 1, 8),
        (2, 4, 5, 5, 3, 3, 3),
        (2, 9, 3, 6, 70, 4, 4),
        (2, 6, 3, 5, 6, 4, 2),
    ];
    for (n, c, h, wd, m, kh, kw) in shapes {
        let (ho, wo) = (h * kh, wd * kw);
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (c * 131 + h * 7 + m) as u64);
        let x: Vec<f32> = (0..n * c * h * wd).map(|_| rng.unit() * 3.0).collect();
        let w: Vec<f32> = (0..c * m * kh * kw).map(|_| rng.unit() * 0.5).collect();
        let bias: Vec<f32> = (0..m).map(|_| rng.unit()).collect();
        let want = definition(&x, &w, &bias, (n, c, h, wd), m, (kh, kw));
        let image = m * ho * wo;
        for (w_skew, out_skew) in [(0, 0), (4, 0), (0, 4), (4, 4)] {
            let (xb, wb, bb) = (
                upload_at(&card, &x, 0),
                upload_at(&card, &w, w_skew),
                upload_at(&card, &bias, 0),
            );
            let out = card.alloc(n * image * 4 + out_skew).unwrap();
            for (per_thread, function) in &functions {
                // the batch, then each image alone at the batch's skew
                for alone in [None, Some(0), Some(n - 1)] {
                    let (images, first) = alone.map_or((n, 0), |b| (1, b));
                    let outputs = (images * image) as u64;
                    let words: Vec<u32> = [c, h, wd, m, kh, kw, ho, wo, 1, images * image]
                        .iter()
                        .map(|v| *v as u32)
                        .collect();
                    let x_at = xb
                        .view(first * c * h * wd * 4, images * c * h * wd * 4)
                        .unwrap();
                    let w_at = wb.view(w_skew, w.len() * 4).unwrap();
                    let out_at = out.view(out_skew, images * image * 4).unwrap();
                    let mut args = vec![
                        Arg::View(&x_at),
                        Arg::View(&w_at),
                        Arg::Ptr(&bb),
                        Arg::View(&out_at),
                    ];
                    args.extend(words.iter().map(|v| Arg::U32(*v)));
                    out.write(&vec![0xff_u8; n * image * 4 + out_skew]).unwrap();
                    let threads =
                        convtranspose_threads(outputs, m as u64, (kh * kw) as u64, *per_thread);
                    let blocks = threads.div_ceil(u64::from(GRAPH_KERNEL_BLOCK)) as u32;
                    function
                        .launch([blocks, 1, 1], [GRAPH_KERNEL_BLOCK, 1, 1], 0, &args, None)
                        .unwrap();
                    card.synchronize().unwrap();
                    let mut bytes = vec![0_u8; n * image * 4 + out_skew];
                    out.read(&mut bytes).unwrap();
                    let got: Vec<u32> = bytes[out_skew..out_skew + images * image * 4]
                        .chunks(4)
                        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                        .collect();
                    let expected = &want[first * image..(first + images) * image];
                    let wrong = got.iter().zip(expected).filter(|(a, b)| a != b).count();
                    assert_eq!(
                        wrong,
                        0,
                        "{n}x{c}x{h}x{wd} -> {m} {kh}x{kw}, {per_thread} filters a thread, weights +{w_skew} bytes, output +{out_skew}, \
                         image {alone:?}: {wrong} of {} outputs off the definition",
                        got.len()
                    );
                }
            }
        }
    }
}
