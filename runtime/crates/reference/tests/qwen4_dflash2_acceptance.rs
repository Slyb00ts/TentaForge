// =============================================================================
// File: qwen4_dflash2_acceptance.rs
// Description: The acceptance of RadixArk's DFlash 2 drafter for Qwen4-35B-A3B on its target's greedy
//              text: an f32 host forward of the drafter over captured target reads, drafting from
//              every step a greedy speculative run would stand at.
// Example: cargo test --release -p tenta-reference --test qwen4_dflash2_acceptance -- --ignored --nocapture
// =============================================================================

//! **What it checks.** Which target read the drafter was trained on. Tap `k` of the export's
//! `target_layer_ids` (19, 23, 27, 31, 35) is layer `k + 1`'s attention read: the gated residual's
//! mixed stream that layer's mixer takes (SGLang's `_prepare_attn_stage`, one past the id). A right
//! tap drafts several tokens a step, a wrong one about none.
//!
//! **Its inputs.** The pinned drafter (`drafter-cache/radixark-qwen4-35b-a3b-dflash2`), the target's
//! `Q4_K_M` file for its embedding and head, and the dumps of greedy runs of that file
//! (`qwen4-35b-a3b/dflash2-taps-*.bin`), each kept beside the model: `u32` magic `DTAP`, tokens
//! `n` (the last one never fed), prompt length, read count; the `n` tokens; then each read as
//! `u32` layer, `u32` kind (0 the attention read, 1 the MLP read) and `n - 1` rows of 2,048 `f32`.
//! The dumps were written by a greedy CPU run of llama.cpp (a forensic reference) keeping its
//! `hc_mixed-<layer>` nodes: the oracle of this crate reads no `Q4_K_M` Qwen4 file.
//!
//! **The drafter** (`DFlash2DraftModel`, read from the converter's mapping in `tenta-serving`):
//! context `c = rms(fc · [taps]) · hidden_norm`, each layer's key `rope(k_norm(k_proj c))` and value
//! `v_proj c`; the block is the anchor then seven mask tokens embedded by the target; each layer
//! norms, convolves with two taps whose per-token coefficients `kernel_projection` computes from the
//! normed rows, attends causally over the context and the block within the window, projects,
//! convolves with the same coefficients and adds; the MLP likewise. The final norm and the target's
//! head give each proposal row's logits; the candidate selector walks its sixteen largest from the
//! anchor. Accepted length is the proposals matching the target's greedy tokens, plus its own token.

use std::path::Path;

use tenta_reference::safetensors::ReferenceSafetensors;

const D: usize = 2048;
const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD: usize = 128;
const HIDDEN: usize = 6144;
const LAYERS: usize = 5;
const BLOCK: usize = 8;
const GROUPS: usize = D / 16;
const SELECTOR_RANK: usize = 256;
const TOP: usize = 16;
const RADIUS: usize = 2047;
const THETA: f64 = 1.0e7;
const RMS_EPSILON: f64 = 1e-6;
const MASK: u32 = 248_077;
const TAPS: [u32; 5] = [19, 23, 27, 31, 35];

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; 8];
    let (a8, ar) = a.as_chunks::<8>();
    let (b8, br) = b.as_chunks::<8>();
    for (x, y) in a8.iter().zip(b8) {
        for l in 0..8 {
            lanes[l] += x[l] * y[l];
        }
    }
    lanes.iter().sum::<f32>() + ar.iter().zip(br).map(|(x, y)| x * y).sum::<f32>()
}

/// `rows x columns` matrix times each of `inputs`' rows, the output rows cut over the threads.
fn product(matrix: &[f32], columns: usize, inputs: &[f32]) -> Vec<f32> {
    let rows = matrix.len() / columns;
    let count = inputs.len() / columns;
    let mut out = vec![0.0_f32; count * rows];
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let band = rows.div_ceil(threads);
    let parts: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let (first, end) = ((t * band).min(rows), ((t + 1) * band).min(rows));
                    let mut part = vec![0.0_f32; count * (end - first)];
                    for r in first..end {
                        let row = &matrix[r * columns..(r + 1) * columns];
                        for (i, input) in inputs.chunks_exact(columns).enumerate() {
                            part[i * (end - first) + r - first] = dot(row, input);
                        }
                    }
                    part
                })
            })
            .collect();
        jobs.into_iter().map(|job| job.join().unwrap()).collect()
    });
    for (t, part) in parts.iter().enumerate() {
        let (first, end) = ((t * band).min(rows), ((t + 1) * band).min(rows));
        for i in 0..count {
            out[i * rows + first..i * rows + end]
                .copy_from_slice(&part[i * (end - first)..(i + 1) * (end - first)]);
        }
    }
    out
}

fn rms(rows: &[f32], width: usize, weight: &[f32]) -> Vec<f32> {
    let mut out = rows.to_vec();
    for row in out.chunks_exact_mut(width) {
        let mean = row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / width as f64;
        let inverse = 1.0 / (mean + RMS_EPSILON).sqrt();
        for (x, w) in row.iter_mut().zip(weight) {
            *x = (f64::from(*x) * inverse * f64::from(*w)) as f32;
        }
    }
    out
}

/// Neox rotary of each head of a row at `position`.
fn rotate(row: &mut [f32], position: usize) {
    for head in row.as_chunks_mut::<HEAD>().0 {
        for pair in 0..HEAD / 2 {
            let angle = position as f64 * THETA.powf(-2.0 * pair as f64 / HEAD as f64);
            let (sin, cos) = angle.sin_cos();
            let (a, b) = (f64::from(head[pair]), f64::from(head[pair + HEAD / 2]));
            head[pair] = (a * cos - b * sin) as f32;
            head[pair + HEAD / 2] = (b * cos + a * sin) as f32;
        }
    }
}

/// The two-tap convolution of one side (0 before, 1 after) over a block's rows.
fn convolve(x: &[f32], base: &[f32], coef: &[f32], side: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; x.len()];
    for r in 0..BLOCK {
        let c = &coef[r * 4 * GROUPS + side * 2 * GROUPS..];
        for ch in 0..D {
            let g = ch / 16;
            let current = (base[(side * 2) * D + ch] + c[g]) * x[r * D + ch];
            let previous = if r == 0 {
                0.0
            } else {
                (base[(side * 2 + 1) * D + ch] + c[GROUPS + g]) * x[(r - 1) * D + ch]
            };
            out[r * D + ch] = previous + current;
        }
    }
    out
}

struct Layer {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    attention_base: Vec<f32>,
    attention_coef: Vec<f32>,
    mlp_base: Vec<f32>,
    mlp_coef: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

struct Drafter {
    fc: Vec<f32>,
    hidden_norm: Vec<f32>,
    norm: Vec<f32>,
    layers: Vec<Layer>,
    selector: Vec<f32>,
    predecessor: Vec<f32>,
    successor: Vec<f32>,
}

impl Drafter {
    fn load(directory: &Path) -> Self {
        let file = ReferenceSafetensors::open(directory).expect("the drafter");
        let read = |name: &str, shape: &[usize]| file.read(name, shape).expect(name);
        let layers = (0..LAYERS)
            .map(|l| {
                let n = |s: &str| format!("layers.{l}.{s}");
                Layer {
                    input_norm: read(&n("input_layernorm.weight"), &[D]),
                    post_norm: read(&n("post_attention_layernorm.weight"), &[D]),
                    q: read(&n("self_attn.q_proj.weight"), &[HEADS * HEAD, D]),
                    k: read(&n("self_attn.k_proj.weight"), &[KV_HEADS * HEAD, D]),
                    v: read(&n("self_attn.v_proj.weight"), &[KV_HEADS * HEAD, D]),
                    o: read(&n("self_attn.o_proj.weight"), &[D, HEADS * HEAD]),
                    q_norm: read(&n("self_attn.q_norm.weight"), &[HEAD]),
                    k_norm: read(&n("self_attn.k_norm.weight"), &[HEAD]),
                    attention_base: read(&n("attention_conv.base_kernel"), &[2, 2, D]),
                    attention_coef: read(&n("attention_conv.kernel_projection.weight"), &[512, D]),
                    mlp_base: read(&n("mlp_conv.base_kernel"), &[2, 2, D]),
                    mlp_coef: read(&n("mlp_conv.kernel_projection.weight"), &[512, D]),
                    gate: read(&n("mlp.gate_proj.weight"), &[HIDDEN, D]),
                    up: read(&n("mlp.up_proj.weight"), &[HIDDEN, D]),
                    down: read(&n("mlp.down_proj.weight"), &[D, HIDDEN]),
                }
            })
            .collect();
        let vocabulary = 248_320;
        Self {
            fc: read("fc.weight", &[D, 5 * D]),
            hidden_norm: read("hidden_norm.weight", &[D]),
            norm: read("norm.weight", &[D]),
            layers,
            selector: read(
                "candidate_selector.hidden_projection.weight",
                &[SELECTOR_RANK, D],
            ),
            predecessor: read(
                "candidate_selector.predecessor_codebook",
                &[vocabulary, SELECTOR_RANK],
            ),
            successor: read(
                "candidate_selector.successor_codebook",
                &[vocabulary, SELECTOR_RANK],
            ),
        }
    }
}

/// The target's embedding and head, both `Q8_0` in its file, widened.
struct Target {
    embedding: Vec<f32>,
    head: Vec<f32>,
}

/// **The two `Q8_0` tables of the target's file**, found by a reader of the container's index alone:
/// this crate's reader refuses the file's `IQ4_NL` n-gram table, which the drafter never reads.
fn q8_tables(path: &Path, names: [&str; 2]) -> [Vec<f32>; 2] {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::io::BufReader::new(std::fs::File::open(path).expect("the target"));
    let mut take = |n: usize| {
        let mut bytes = vec![0u8; n];
        file.read_exact(&mut bytes).expect("index");
        bytes
    };
    let u32_of =
        |take: &mut dyn FnMut(usize) -> Vec<u8>| u32::from_le_bytes(take(4).try_into().unwrap());
    let u64_of =
        |take: &mut dyn FnMut(usize) -> Vec<u8>| u64::from_le_bytes(take(8).try_into().unwrap());
    assert_eq!(&take(4), b"GGUF");
    let _version = u32_of(&mut take);
    let (tensors, keys) = (u64_of(&mut take), u64_of(&mut take));
    fn skip(kind: u32, take: &mut dyn FnMut(usize) -> Vec<u8>) -> Option<u64> {
        let word = |take: &mut dyn FnMut(usize) -> Vec<u8>| {
            u64::from_le_bytes(take(8).try_into().unwrap())
        };
        match kind {
            0 | 1 | 7 => drop(take(1)),
            2 | 3 => drop(take(2)),
            4..=6 => return Some(u64::from(u32::from_le_bytes(take(4).try_into().unwrap()))),
            10..=12 => return Some(word(take)),
            8 => {
                let n = word(take) as usize;
                drop(take(n));
            }
            9 => {
                let element = u32::from_le_bytes(take(4).try_into().unwrap());
                for _ in 0..word(take) {
                    skip(element, take);
                }
            }
            _ => panic!("value kind {kind}"),
        }
        None
    }
    let mut alignment = 32;
    for _ in 0..keys {
        let n = u64_of(&mut take) as usize;
        let key = String::from_utf8(take(n)).unwrap();
        let kind = u32_of(&mut take);
        if let Some(value) = skip(kind, &mut take)
            && key == "general.alignment"
        {
            alignment = value;
        }
    }
    let mut found = Vec::new();
    for _ in 0..tensors {
        let n = u64_of(&mut take) as usize;
        let name = String::from_utf8(take(n)).unwrap();
        let dims: Vec<u64> = (0..u32_of(&mut take)).map(|_| u64_of(&mut take)).collect();
        let (kind, offset) = (u32_of(&mut take), u64_of(&mut take));
        found.push((name, dims, kind, offset));
    }
    let start = file.stream_position().unwrap().next_multiple_of(alignment);
    names.map(|name| {
        let (_, dims, kind, offset) = found.iter().find(|t| t.0 == name).expect(name);
        assert_eq!(
            (*kind, dims[0]),
            (8, D as u64),
            "{name} is Q8_0 rows of {D}"
        );
        let blocks = (dims[0] * dims[1] / 32) as usize;
        file.seek(SeekFrom::Start(start + offset)).unwrap();
        let mut bytes = vec![0u8; blocks * 34];
        file.read_exact(&mut bytes).expect(name);
        bytes
            .as_chunks::<34>()
            .0
            .iter()
            .flat_map(|block| {
                let scale =
                    tenta_reference::q8::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                block[2..].iter().map(move |q| scale * f32::from(*q as i8))
            })
            .collect()
    })
}

impl Target {
    fn embed(&self, token: u32) -> Vec<f32> {
        self.embedding[token as usize * D..(token as usize + 1) * D].to_vec()
    }
}

/// One greedy run's dump: its tokens, prompt length and reads keyed `(layer, kind)`.
struct Dump {
    tokens: Vec<u32>,
    prompt: usize,
    reads: Vec<((u32, u32), Vec<f32>)>,
}

fn read_dump(path: &Path) -> Dump {
    let bytes = std::fs::read(path).expect("dump");
    let word = |at: usize| u32::from_le_bytes(bytes[at * 4..at * 4 + 4].try_into().unwrap());
    assert_eq!(word(0), 0x5041_5444, "a taps dump");
    let (n, prompt, count) = (word(1) as usize, word(2) as usize, word(3) as usize);
    let tokens: Vec<u32> = (0..n).map(|i| word(4 + i)).collect();
    let mut at = 4 + n;
    let mut reads = Vec::new();
    for _ in 0..count {
        let key = (word(at), word(at + 1));
        let rows: Vec<f32> = (0..(n - 1) * D)
            .map(|i| f32::from_bits(word(at + 2 + i)))
            .collect();
        at += 2 + (n - 1) * D;
        reads.push((key, rows));
    }
    Dump {
        tokens,
        prompt,
        reads,
    }
}

/// Each layer's context keys (normed, turned) and values of every fed position.
fn context(drafter: &Drafter, dump: &Dump, offset: u32, kind: u32) -> Vec<(Vec<f32>, Vec<f32>)> {
    let fed = dump.tokens.len() - 1;
    let tap = |layer: u32| {
        &dump
            .reads
            .iter()
            .find(|(key, _)| *key == (layer + offset, kind))
            .expect("a read")
            .1
    };
    let mut features = vec![0.0_f32; fed * 5 * D];
    for (t, layer) in TAPS.iter().enumerate() {
        let rows = tap(*layer);
        for p in 0..fed {
            features[p * 5 * D + t * D..p * 5 * D + (t + 1) * D]
                .copy_from_slice(&rows[p * D..(p + 1) * D]);
        }
    }
    let c = rms(
        &product(&drafter.fc, 5 * D, &features),
        D,
        &drafter.hidden_norm,
    );
    drafter
        .layers
        .iter()
        .map(|layer| {
            let mut keys = rms(&product(&layer.k, D, &c), HEAD, &layer.k_norm);
            for (p, row) in keys
                .as_chunks_mut::<{ KV_HEADS * HEAD }>()
                .0
                .iter_mut()
                .enumerate()
            {
                rotate(row, p);
            }
            (keys, product(&layer.v, D, &c))
        })
        .collect()
}

/// The selector's seven proposals from `anchor` at position `at`, over the context before it.
fn draft(
    drafter: &Drafter,
    target: &Target,
    kv: &[(Vec<f32>, Vec<f32>)],
    anchor: u32,
    at: usize,
) -> (Vec<u32>, Vec<u32>) {
    let mut hidden: Vec<f32> = [anchor]
        .into_iter()
        .chain([MASK; BLOCK - 1])
        .flat_map(|t| target.embed(t))
        .collect();
    let kw = KV_HEADS * HEAD;
    for (layer, (ctx_k, ctx_v)) in drafter.layers.iter().zip(kv) {
        let normed = rms(&hidden, D, &layer.input_norm);
        let coef = product(&layer.attention_coef, D, &normed);
        let x = convolve(&normed, &layer.attention_base, &coef, 0);
        let mut q = rms(&product(&layer.q, D, &x), HEAD, &layer.q_norm);
        let mut k = rms(&product(&layer.k, D, &x), HEAD, &layer.k_norm);
        let v = product(&layer.v, D, &x);
        for r in 0..BLOCK {
            rotate(&mut q[r * HEADS * HEAD..(r + 1) * HEADS * HEAD], at + r);
            rotate(&mut k[r * kw..(r + 1) * kw], at + r);
        }
        let mut attended = vec![0.0_f32; BLOCK * HEADS * HEAD];
        for r in 0..BLOCK {
            let position = at + r;
            let first = position.saturating_sub(RADIUS);
            for h in 0..HEADS {
                let g = h / (HEADS / KV_HEADS);
                let query = &q[(r * HEADS + h) * HEAD..(r * HEADS + h + 1) * HEAD];
                let keys = (first..at)
                    .map(|p| {
                        (
                            &ctx_k[p * kw + g * HEAD..][..HEAD],
                            &ctx_v[p * kw + g * HEAD..][..HEAD],
                        )
                    })
                    .chain((0..=r).map(|j| {
                        (
                            &k[j * kw + g * HEAD..][..HEAD],
                            &v[j * kw + g * HEAD..][..HEAD],
                        )
                    }));
                let scored: Vec<(f32, &[f32])> = keys
                    .map(|(key, value)| (dot(query, key) / (HEAD as f32).sqrt(), value))
                    .collect();
                let top = scored.iter().map(|s| s.0).fold(f32::NEG_INFINITY, f32::max);
                let total: f64 = scored.iter().map(|s| f64::from((s.0 - top).exp())).sum();
                let out = &mut attended[(r * HEADS + h) * HEAD..(r * HEADS + h + 1) * HEAD];
                for (score, value) in &scored {
                    let weight = ((score - top).exp() as f64 / total) as f32;
                    for (o, x) in out.iter_mut().zip(*value) {
                        *o += weight * x;
                    }
                }
            }
        }
        let projected = product(&layer.o, HEADS * HEAD, &attended);
        for (h, add) in hidden
            .iter_mut()
            .zip(convolve(&projected, &layer.attention_base, &coef, 1))
        {
            *h += add;
        }
        let normed = rms(&hidden, D, &layer.post_norm);
        let coef = product(&layer.mlp_coef, D, &normed);
        let x = convolve(&normed, &layer.mlp_base, &coef, 0);
        let gate = product(&layer.gate, D, &x);
        let up = product(&layer.up, D, &x);
        let activated: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        let down = product(&layer.down, HIDDEN, &activated);
        for (h, add) in hidden
            .iter_mut()
            .zip(convolve(&down, &layer.mlp_base, &coef, 1))
        {
            *h += add;
        }
    }
    let rows = rms(&hidden[D..], D, &drafter.norm);
    let logits = product(&target.head, D, &rows);
    let selected = product(&drafter.selector, D, &rows);
    let vocabulary = logits.len() / (BLOCK - 1);
    let mut previous = anchor as usize;
    let (mut path, mut greedy) = (Vec::new(), Vec::new());
    for r in 0..BLOCK - 1 {
        let row = &logits[r * vocabulary..(r + 1) * vocabulary];
        let mut order: Vec<usize> = (0..vocabulary).collect();
        order.select_nth_unstable_by(TOP, |a, b| row[*b].total_cmp(&row[*a]));
        order.truncate(TOP);
        order.sort_by(|a, b| row[*b].total_cmp(&row[*a]));
        greedy.push(order[0] as u32);
        let h = &selected[r * SELECTOR_RANK..(r + 1) * SELECTOR_RANK];
        let weighted: Vec<f32> = (0..SELECTOR_RANK)
            .map(|i| drafter.predecessor[previous * SELECTOR_RANK + i] * h[i])
            .collect();
        let best = order
            .iter()
            .map(|c| {
                (
                    row[*c]
                        + dot(
                            &weighted,
                            &drafter.successor[c * SELECTOR_RANK..(c + 1) * SELECTOR_RANK],
                        ),
                    *c,
                )
            })
            .fold((f32::NEG_INFINITY, 0), |best, next| {
                if next.0 > best.0 { next } else { best }
            });
        path.push(best.1 as u32);
        previous = best.1;
    }
    (path, greedy)
}

/// The dumps (`qwen4-35b-a3b/dflash2-taps-<name>.bin`) and what their prompts ask, each answered with
/// thinking on through the ChatML template, 320 greedy tokens.
const DUMPS: [(&str, &str); 4] = [
    ("a", "an explanation (hash table collisions)"),
    ("b", "a story (a lighthouse keeper)"),
    ("c", "a GSM8K problem (Natalia's clips)"),
    ("d", "a HumanEval-like function (is_palindrome)"),
];

#[test]
#[ignore = "reads the 790 MB drafter, the 33 GB target file and its greedy dumps; minutes of CPU"]
fn the_qwen4_drafter_accepts_its_targets_greedy_text() {
    let drafter = Drafter::load(Path::new(tenta_test_models::path(
        "drafter-cache/radixark-qwen4-35b-a3b-dflash2",
    )));
    let [embedding, head] = q8_tables(
        Path::new(tenta_test_models::path(
            "qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf",
        )),
        ["token_embd.weight", "output.weight"],
    );
    let target = Target { embedding, head };
    let dumps: Vec<(&str, Dump)> = DUMPS
        .iter()
        .map(|(name, what)| {
            let path = tenta_test_models::path(&format!("qwen4-35b-a3b/dflash2-taps-{name}.bin"));
            (*what, read_dump(Path::new(path)))
        })
        .collect();
    // (layer offset past the id, read kind): the tap, then the read at the id itself and the MLP read
    let mut means = Vec::new();
    for (offset, kind) in [(1, 0), (0, 0), (1, 1)] {
        let (mut steps, mut accepted, mut by_argmax) = (0_usize, 0_usize, 0_usize);
        for (what, dump) in &dumps {
            let kv = context(&drafter, dump, offset, kind);
            let (mut own_steps, mut own) = (0_usize, 0_usize);
            let mut at = dump.prompt;
            while at + BLOCK < dump.tokens.len() {
                let (path, greedy) = draft(&drafter, &target, &kv, dump.tokens[at], at);
                let run = |path: &[u32]| {
                    path.iter()
                        .zip(&dump.tokens[at + 1..])
                        .take_while(|(a, b)| a == b)
                        .count()
                };
                let hit = run(&path);
                by_argmax += run(&greedy) + 1;
                own_steps += 1;
                own += hit + 1;
                at += hit + 1;
            }
            println!(
                "  layer id + {offset}, read {kind}, {what}: {own_steps} steps, {:.3}",
                own as f64 / own_steps as f64
            );
            steps += own_steps;
            accepted += own;
        }
        let mean = accepted as f64 / steps as f64;
        let argmax = by_argmax as f64 / steps as f64;
        println!(
            "tap = layer id + {offset}, read {kind}: {steps} steps, mean accepted length {mean:.3} (of {BLOCK}), \
             {argmax:.3} by each row's argmax on the same steps"
        );
        means.push(mean);
    }
    assert!(
        means[0] > 3.0,
        "the attention read one past the id drafts several tokens a step"
    );
    assert!(
        means[0] > means[1] && means[0] > means[2],
        "and no other read drafts as far"
    );
}

/// **The same drafter over the Apple GPU's own taps** (diagnostic, TF-P02-140): the dumps the Metal Stream program's
/// capture wrote of its greedy answers to the served prompts (`qwen4-35b-a3b/dflash2-taps-apple-<name>.bin`, written by
/// `tenta-backend-apple-gpu`'s `diagnostic_qwen4_35b_a3b_dflash_tap_dump`, its reads keyed `(id + 1, 0)`), the target's
/// embedding and head read from the MLX release the program serves (`mlx/Qwen4-35B-A3B-oQ4e-mtp`, dequantized). Where
/// this drafts several tokens a step the taps are right and the device's drafter is not; where it drafts about none the
/// taps are wrong.
#[test]
#[ignore = "reads the 790 MB drafter, the MLX release's embedding and head and the Apple GPU's tap dumps"]
fn the_qwen4_drafter_accepts_apples_taps() {
    let drafter = Drafter::load(Path::new(tenta_test_models::path(
        "drafter-cache/radixark-qwen4-35b-a3b-dflash2",
    )));
    let release = ReferenceSafetensors::open(Path::new(tenta_test_models::path(
        "mlx/Qwen4-35B-A3B-oQ4e-mtp",
    )))
    .expect("the release");
    let vocabulary = 248_320;
    let target = Target {
        embedding: release
            .read("language_model.model.embed_tokens.weight", &[vocabulary, D])
            .expect("the embedding"),
        head: release
            .read("language_model.lm_head.weight", &[vocabulary, D])
            .expect("the head"),
    };
    for name in ["prose1024", "1024", "prose1024think", "1024think"] {
        let path = tenta_test_models::path(&format!("qwen4-35b-a3b/dflash2-taps-apple-{name}.bin"));
        if !Path::new(path).is_file() {
            println!("no dump {path}");
            continue;
        }
        let dump = read_dump(Path::new(path));
        let kv = context(&drafter, &dump, 1, 0);
        let (mut steps, mut accepted, mut by_argmax) = (0_usize, 0_usize, 0_usize);
        let (mut early_steps, mut early) = (0_usize, 0_usize);
        let mut at = dump.prompt;
        while at + BLOCK < dump.tokens.len() {
            let (path, greedy) = draft(&drafter, &target, &kv, dump.tokens[at], at);
            let run = |path: &[u32]| {
                path.iter()
                    .zip(&dump.tokens[at + 1..])
                    .take_while(|(a, b)| a == b)
                    .count()
            };
            let hit = run(&path);
            by_argmax += run(&greedy) + 1;
            steps += 1;
            accepted += hit + 1;
            if at < dump.prompt + 64 {
                early_steps += 1;
                early += hit + 1;
            }
            at += hit + 1;
        }
        println!(
            "apple taps, {name}: the first 64 tokens {early_steps} steps, mean accepted length {:.3}",
            early as f64 / early_steps as f64
        );
        println!(
            "apple taps, {name}: {steps} steps, mean accepted length {:.3} (of {BLOCK}), {:.3} by each row's argmax",
            accepted as f64 / steps as f64,
            by_argmax as f64 / steps as f64
        );
    }
}
