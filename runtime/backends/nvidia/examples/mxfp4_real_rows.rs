// =============================================================================
// File: mxfp4_real_rows.rs
// Description: The W4A4 MXFP4 product on REAL weight rows: reads rows of one MXFP4 tensor of a GGUF file
//              (ggml type 39) and builds activation vectors from real BF16 token embeddings scaled by the
//              layer's own norm gains (a stand-in for hidden states: the model is not run), quantised by
//              Quark's even rounding. Writes the files of `mxfp4_gemm_vectors` plus the same quantised
//              blocks in ggml's 17-byte layout (`w_ggml.bin`, `x_ggml.bin`) so another engine can be fed the
//              identical bytes and its output compared.
// Example: cargo run -p tenta-backend-nvidia --example mxfp4_real_rows -- <gguf> <out-dir> [rows [tokens [row0 [tensor]]]]
// =============================================================================

use std::{
    env,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};

use tenta_backend_nvidia::{
    emitter::kernels::{mxfp4_gemm::mxfp4_w4a4_gemm, mxfp4_quantize::mxfp4_quantize_f32},
    kernel::Target,
};
use tenta_reference::mxfp4::{
    E2M1_MAGNITUDES, decode_gguf_mxfp4_block, e2m1_value, quark_e2m1_round, quark_even_scale,
    quark_mxfp4_qdq,
};

const DEFAULT_WEIGHT: &str = "blk.3.ffn_gate.weight";
const NORM: &str = "blk.3.post_attention_norm.weight";
const EMBEDDING: &str = "token_embd.weight";
const TYPE_F32: u32 = 0;
const TYPE_BF16: u32 = 30;
const TYPE_MXFP4: u32 = 39;

struct Tensor {
    dims: Vec<u64>,
    ty: u32,
    offset: u64,
}

struct Reader(File);
impl Reader {
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut b = vec![0u8; n];
        self.0.read_exact(&mut b).unwrap();
        b
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.bytes(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.bytes(8).try_into().unwrap())
    }
    fn string(&mut self) -> String {
        let n = usize::try_from(self.u64()).unwrap();
        String::from_utf8_lossy(&self.bytes(n)).into_owned()
    }
    fn skip(&mut self, ty: u32) {
        match ty {
            0 | 1 | 7 => drop(self.bytes(1)),
            2 | 3 => drop(self.bytes(2)),
            4..=6 => drop(self.bytes(4)),
            10..=12 => drop(self.bytes(8)),
            8 => drop(self.string()),
            9 => {
                let (element, count) = (self.u32(), self.u64());
                for _ in 0..count {
                    self.skip(element);
                }
            }
            _ => panic!("GGUF value type {ty}"),
        }
    }
}

/// The tensors of a GGUF v3 file by name, with absolute data offsets.
fn read_header(path: &str) -> (Reader, Vec<(String, Tensor)>) {
    let mut r = Reader(File::open(path).unwrap());
    assert_eq!(r.bytes(4), b"GGUF");
    let _version = r.u32();
    let (tensors, kvs) = (r.u64(), r.u64());
    let mut alignment = 32u64;
    for _ in 0..kvs {
        let key = r.string();
        let ty = r.u32();
        if key == "general.alignment" {
            alignment = u64::from(r.u32());
        } else {
            r.skip(ty);
        }
    }
    let mut out = Vec::new();
    for _ in 0..tensors {
        let name = r.string();
        let n_dims = r.u32();
        let dims = (0..n_dims).map(|_| r.u64()).collect();
        let ty = r.u32();
        let offset = r.u64();
        out.push((name, Tensor { dims, ty, offset }));
    }
    let data_start = r.0.stream_position().unwrap().div_ceil(alignment) * alignment;
    for (_, t) in &mut out {
        t.offset += data_start;
    }
    (r, out)
}

fn read_at(r: &mut Reader, offset: u64, n: usize) -> Vec<u8> {
    r.0.seek(SeekFrom::Start(offset)).unwrap();
    r.bytes(n)
}

fn code_of(value: f32) -> u8 {
    let magnitude = E2M1_MAGNITUDES
        .iter()
        .position(|&m| m == value.abs())
        .unwrap();
    u8::try_from(magnitude).unwrap() | if value < 0.0 { 8 } else { 0 }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let (path, out) = (&args[1], PathBuf::from(&args[2]));
    let num = |i: usize, d: usize| args.get(i).map_or(d, |s| s.parse().unwrap());
    let (n, m, row0) = (num(3, 2048), num(4, 8), num(5, 0));
    let weight = args.get(6).map_or(DEFAULT_WEIGHT, String::as_str);
    assert!(n.is_multiple_of(16));
    fs::create_dir_all(&out).unwrap();
    let (mut file, tensors) = read_header(path);
    let find = |name: &str| &tensors.iter().find(|(t, _)| t == name).unwrap().1;
    let (w, norm, emb) = (find(weight), find(NORM), find(EMBEDDING));
    assert_eq!((w.ty, norm.ty, emb.ty), (TYPE_MXFP4, TYPE_F32, TYPE_BF16));
    let k = usize::try_from(w.dims[0]).unwrap();
    assert!(k.is_multiple_of(64) && usize::try_from(norm.dims[0]).unwrap() == k);
    assert!(row0 + n <= usize::try_from(w.dims[1]).unwrap());
    let blocks = k / 32;
    let row_bytes = blocks * 17;

    // Weights: rows row0..row0+n of the tensor, ggml blocks split into code bytes and scale bytes.
    let w_ggml = read_at(
        &mut file,
        w.offset + (row0 * row_bytes) as u64,
        n * row_bytes,
    );
    let (mut w_data, mut w_scale) = (Vec::new(), Vec::new());
    let mut w_vals = vec![0f64; n * k];
    for (i, block) in w_ggml.as_chunks::<17>().0.iter().enumerate() {
        w_scale.push(block[0]);
        w_data.extend_from_slice(&block[1..]);
        let decoded = decode_gguf_mxfp4_block(block);
        for (e, v) in decoded.iter().enumerate() {
            w_vals[i * 32 + e] = f64::from(*v);
        }
    }

    // Activations: real token embeddings x RMS-normalised, times the layer's norm gain.
    let gain: Vec<f32> = read_at(&mut file, norm.offset, k * 4)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let (mut x_data, mut x_scale, mut x_ggml) = (Vec::new(), Vec::new(), Vec::new());
    let mut x_vals = vec![0f64; m * k];
    let mut tokens = Vec::new();
    let mut x_f32: Vec<u8> = Vec::new();
    for tok in 0..m {
        let id = 1000 + 997 * tok;
        tokens.push(id);
        let raw = read_at(&mut file, emb.offset + (id * k * 2) as u64, k * 2);
        let row: Vec<f32> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect();
        let rms = (row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / k as f64).sqrt() as f32;
        for b in 0..blocks {
            let mut block = [0f32; 32];
            for (e, v) in block.iter_mut().enumerate() {
                *v = row[b * 32 + e] / rms * gain[b * 32 + e];
                x_f32.extend_from_slice(&v.to_le_bytes());
            }
            let scale = quark_even_scale(block.iter().fold(0f32, |a, v| a.max(v.abs())));
            let mut qdq = block;
            quark_mxfp4_qdq(&mut qdq);
            let mut codes = [0u8; 32];
            for (e, c) in codes.iter_mut().enumerate() {
                let q = quark_e2m1_round(block[e] / scale);
                *c = code_of(if q == 0.0 { 0.0 } else { q });
                let dec = e2m1_value(*c) * scale;
                assert_eq!(dec.to_bits(), qdq[e].to_bits());
                x_vals[tok * k + b * 32 + e] = f64::from(dec);
            }
            let exponent = u8::try_from(scale.to_bits() >> 23).unwrap();
            x_scale.push(exponent);
            x_ggml.push(exponent);
            for j in 0..16 {
                let byte = codes[j] | (codes[j + 16] << 4);
                x_data.push(byte);
                x_ggml.push(byte);
            }
        }
    }
    let (mut expected, mut magnitude) = (Vec::new(), Vec::new());
    for tok in 0..m {
        for row in 0..n {
            let terms = (0..k).map(|i| w_vals[row * k + i] * x_vals[tok * k + i]);
            expected.extend_from_slice(&terms.clone().sum::<f64>().to_le_bytes());
            magnitude.extend_from_slice(&terms.map(f64::abs).sum::<f64>().to_le_bytes());
        }
    }
    let kernel = mxfp4_w4a4_gemm(Target::Sm121a).unwrap();
    for (name, bytes) in [
        ("kernel.ptx", kernel.image.text().as_bytes()),
        (
            "quantize.ptx",
            mxfp4_quantize_f32(Target::Sm121a)
                .unwrap()
                .image
                .text()
                .as_bytes(),
        ),
        ("x_f32.bin", &x_f32),
        ("w_data.bin", &w_data),
        ("w_scale.bin", &w_scale),
        ("x_data.bin", &x_data),
        ("x_scale.bin", &x_scale),
        ("expected_f64.bin", &expected),
        ("expected_abs_f64.bin", &magnitude),
        ("w_ggml.bin", &w_ggml),
        ("x_ggml.bin", &x_ggml),
    ] {
        fs::write(out.join(name), bytes).unwrap();
    }
    fs::write(out.join("meta.txt"), format!("{k} {n} {m}\n")).unwrap();
    println!(
        "{weight} rows {row0}..{} (K={k}), {m} activation vectors from token embeddings {tokens:?} x {NORM}; ggml blocks in w_ggml.bin ({} B) and x_ggml.bin ({} B)",
        row0 + n,
        w_ggml.len(),
        x_ggml.len()
    );
}
