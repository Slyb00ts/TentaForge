// =============================================================================
// File: plugin-encoder-kquant-check.rs
// Description: The K-quant encoder files (Q4_K / Q5_K / Q6_K GGUF) through group 20 `encode` on the card, in this
//              process and through a worker process (TF-P02-137): Jina v5 small Q5_K_M's last hidden state against the
//              frozen f64 reference, the Qwen3 reranker Q5_K_M's yes/no logits against the frozen reference, the
//              EmbeddingGemma 2 UD files' mean hidden state; the two hosting modes must answer bit for bit and report
//              one placement ledger; Gemma's selected-logits input is refused `INVALID` with the seat still encoding;
//              the encode word's own time for one 17-32 token input and for 32 such inputs in one call.
// Example: cargo run --release -p tenta-backend-amd \
//              --features amd,conformance --example plugin-encoder-kquant-check -- \
//              jina=<test models>/bench/jina-v5-small-retrieval-Q5_K_M.gguf \
//              gemma=<test models>/tf-model-cache/embeddinggemma2-ud-q4kxl/embeddinggemma-2-UD-Q4_K_XL.gguf
// =============================================================================

//! **Both hosting modes are real** (as `plugin-greedy-rows-check`): in-process is `hosting::in_process_adapter`; the
//! worker is this binary re-executed, connecting back over TCP and serving the bridge through the same adapter. The
//! worker run is the only GPU process while it runs: the in-process run's adapter is dropped and the executor reset
//! first. Arguments are `kind=path` with kind `jina`, `reranker` or `gemma`; none runs the five local files. The
//! process exits non-zero unless every line holds.

use std::env;
use std::error::Error;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use tenta_backend_amd::plugin::{hosting, tables};
use tenta_device::plugin::api::{BackendCreateInfo, BindInfoRepr};
use tenta_device::plugin::bridge::BridgeClient;
use tenta_device::plugin::fixture::{WORKER_PROCESS_DEADLINE, WorkerProcessStatus};
use tenta_device::plugin::hosting::WorkerTransport;
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{
    ArtifactRepr, ContentHashRepr, EncodeInput, EncodeOutput, ExecutableHandle,
    ExecutionBufferRepr, ModelLoadContextRepr, ModelShapeRepr, ModelSnapshotRepr,
    PlacementLedgerRepr, ProfileRefRepr, SeatContextRepr, SecurityEnvelope, SliceRepr,
    SourceOperationContext, SourceParentEndpoint, SourceParentReply, SourceParentRequest,
    WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_serving::AdmittedModelSnapshot;
use tenta_serving::producer::{ManifestProducer, OriginalModelProduction, ProducedManifest};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WORKER_PORT: &str = "TF_ENCODER_KQ_WORKER_PORT";
const WORKER_GENERATION: &str = "TF_ENCODER_KQ_WORKER_GENERATION";
/// Keeps Nagle's algorithm on the bridge's socket (a diagnostic: see [`start_worker`]).
const NAGLE: &str = "TF_ENCODER_KQ_NAGLE";
const ENDPOINT: u64 = 93;
const ENVELOPE: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};
/// A hidden state's cosine against the f64 reference: the CPU K-quant cells' floor (TF-P02-137).
const COSINE_FLOOR: f64 = 0.9999;
/// A reranker logit's absolute difference from the f64 reference. **Not the CPU's 0.01**: this backend's encode
/// products read half-precision activations (the weights of every format are decoded into the same half-activation
/// matrix product), so on this very file the logits have sat within 2.2e-2 of the reference since TF-P02-079 slice 3
/// (worst yes-no margin offset 0.022 nat); the CPU's `f32` products reach 8.3e-3. The limit holds that figure, so a
/// K-quant decode error (which moves a logit by whole units) still fails it.
const LOGIT_LIMIT: f64 = 0.03;
const DEFAULT_FILES: [(&str, &str); 5] = [
    ("jina", "bench/jina-v5-small-retrieval-Q5_K_M.gguf"),
    ("reranker", "bench/Qwen3-Reranker-0.6B-q5_k_m.gguf"),
    (
        "gemma",
        "tf-model-cache/embeddinggemma2-ud-q4kxl/embeddinggemma-2-UD-Q4_K_XL.gguf",
    ),
    (
        "gemma",
        "tf-model-cache/embeddinggemma2-ud-q5kxl/embeddinggemma-2-UD-Q5_K_XL.gguf",
    ),
    ("gemma", "bench/embeddinggemma-2-UD-Q6_K_XL-q8-ple.gguf"),
];

/// The source parent the plugin is installed with. The model group never calls it for these loads.
extern "C" fn not_a_source_authority(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

fn installation(generation: u64) -> SourceOperationContext {
    SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: ENDPOINT,
        parent_incarnation: 1,
        row_id: 0,
        row_incarnation: 0,
        transport_incarnation: generation,
        operation_nonce: 0,
    }
}

fn snapshot_repr(snapshot: &AdmittedModelSnapshot) -> Result<ModelSnapshotRepr> {
    let shape = snapshot.shape();
    let recurrence = shape.recurrence;
    Ok(ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: ContentHashRepr::of(snapshot.source())?,
        source_artifact_length: snapshot.source_length(),
        profile: ProfileRefRepr::new(
            &snapshot.profile().name,
            snapshot.profile().version,
            ContentHashRepr::of(&snapshot.profile().body_hash)?,
            ContentHashRepr::of(&snapshot.profile().schema_ref)?,
        )?,
        shape_hash: ContentHashRepr::of(snapshot.shape_hash())?,
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: shape.layers as u64,
            hidden: shape.hidden as u64,
            feed_forward: shape.feed_forward as u64,
            query_heads: shape.query_heads as u64,
            kv_heads: shape.kv_heads as u64,
            head_dim: shape.head_dim as u64,
            kv_elements: shape.kv_elements as u64,
            rotary_dim: shape.rotary_dim as u64,
            rope_base_bits: shape.rope_base.to_bits(),
            epsilon_bits: shape.epsilon.to_bits(),
            context: shape.context as u64,
            vocabulary: shape.vocabulary as u64,
            recurrence_present: u32::from(recurrence.is_some()),
            recurrence_reserved: 0,
            gdp: recurrence.and_then(|r| r.gdp).map_or([0; 4], |g| g.words()),
            recurrence_state: recurrence.map_or(0, |it| it.state as u64),
            recurrence_key_heads: recurrence.map_or(0, |it| it.key_heads as u64),
            recurrence_value_heads: recurrence.map_or(0, |it| it.value_heads as u64),
            recurrence_conv_kernel: recurrence.map_or(0, |it| it.conv_kernel as u64),
            recurrence_full_attention_interval: recurrence
                .map_or(0, |it| it.full_attention_interval as u64),
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::of(shape.moe.as_ref()),
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::of(shape.stream.as_ref()),
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::of(shape.kv_layout.as_ref()),
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        },
        pinned_model_hash: ContentHashRepr::of(snapshot.model_pin())?,
        pinned_processors_hash: ContentHashRepr::of(snapshot.processors_pin())?,
        pinned_configuration_hash: ContentHashRepr::of(snapshot.configuration_pin())?,
        snapshot_hash: ContentHashRepr::of(snapshot.hash())?,
    })
}

// ---- the frozen inputs and references ------------------------------------------------------------

fn evidence(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../evidence")
        .join(path)
}

fn ids(text: &str) -> Result<Vec<u32>> {
    text.split(',')
        .map(|id| id.parse::<u32>().map_err(Into::into))
        .collect()
}

fn cosine(left: &[f32], right: &[f32]) -> f64 {
    let dot: f64 = left
        .iter()
        .zip(right)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(left) * norm(right))
}

/// What one model kind is asked, and what its answers are held to.
enum Probes {
    /// Jina: the last hidden state of each eval input, with the frozen reference row.
    Hidden(Vec<(Vec<u32>, Vec<f32>)>),
    /// The reranker: the yes and no logits of each pair, with the frozen reference's two.
    Selected([u32; 2], Vec<(Vec<u32>, [f64; 2])>),
    /// Gemma: the mean hidden state of each eval input (its reference is the HTTP cell's).
    Mean(Vec<Vec<u32>>),
}

impl Probes {
    fn of(kind: &str) -> Result<Self> {
        match kind {
            "jina" | "reranker" => {
                let tokens =
                    std::fs::read_to_string(evidence("TF-P02-079/eval-set-v1-tokens.txt"))?;
                if kind == "jina" {
                    let reference = std::fs::read_to_string(evidence(
                        "TF-P02-079/reference-v1/jina-v5-small-embed.txt",
                    ))?;
                    let mut probes = Vec::new();
                    for rest in tokens
                        .lines()
                        .filter_map(|line| line.strip_prefix("embed "))
                    {
                        let (index, list) = rest.split_once(' ').ok_or("an embed line")?;
                        let line = reference
                            .lines()
                            .find(|line| line.starts_with(&format!("embed {index} ")))
                            .ok_or("a reference row")?;
                        let hidden = line
                            .split_once("hidden=")
                            .ok_or("hidden values")?
                            .1
                            .split(',')
                            .map(|hex| u32::from_str_radix(hex, 16).map(f32::from_bits))
                            .collect::<std::result::Result<Vec<f32>, _>>()?;
                        probes.push((ids(list)?, hidden));
                    }
                    return Ok(Self::Hidden(probes));
                }
                let select = |word: &str| -> Result<u32> {
                    Ok(tokens
                        .lines()
                        .find_map(|line| line.strip_prefix(&format!("select {word} ")))
                        .ok_or("a select line")?
                        .trim()
                        .parse()?)
                };
                let reference = std::fs::read_to_string(evidence(
                    "TF-P02-079/reference-v1/qwen3-reranker-rerank.txt",
                ))?;
                let mut probes = Vec::new();
                for rest in tokens
                    .lines()
                    .filter_map(|line| line.strip_prefix("rerank "))
                {
                    let mut parts = rest.splitn(3, ' ');
                    let case = parts.next().ok_or("case")?;
                    let document = parts.next().ok_or("document")?;
                    let list = parts.next().ok_or("ids")?;
                    let line = reference
                        .lines()
                        .find(|line| line.starts_with(&format!("rerank {case} {document} ")))
                        .ok_or("a reference rerank row")?;
                    let field = |name: &str| -> Result<f64> {
                        Ok(line
                            .split(' ')
                            .find_map(|part| part.strip_prefix(&format!("{name}=")))
                            .ok_or("a reference field")?
                            .parse()?)
                    };
                    probes.push((ids(list)?, [field("yes")?, field("no")?]));
                }
                Ok(Self::Selected([select("yes")?, select("no")?], probes))
            }
            "gemma" => {
                let tokens = std::fs::read_to_string(evidence("TF-P02-089/tokens-v1.txt"))?;
                let mut probes = Vec::new();
                for rest in tokens
                    .lines()
                    .filter_map(|line| line.strip_prefix("embed "))
                {
                    let list = rest.split_once(' ').ok_or("an embed line")?.1;
                    let input = ids(list)?;
                    // one pass is what a mean covers (the long inputs are the HTTP cell's)
                    if input.len() <= 256 {
                        probes.push(input);
                    }
                }
                Ok(Self::Mean(probes))
            }
            other => Err(format!("unknown kind {other}: jina, reranker or gemma").into()),
        }
    }

    fn inputs(&self) -> Vec<EncodeInput<'_>> {
        match self {
            Self::Hidden(probes) => probes
                .iter()
                .map(|(tokens, _)| EncodeInput {
                    tokens,
                    output: EncodeOutput::Hidden,
                })
                .collect(),
            Self::Selected(select, probes) => probes
                .iter()
                .map(|(tokens, _)| EncodeInput {
                    tokens,
                    output: EncodeOutput::SelectedLogits(select),
                })
                .collect(),
            Self::Mean(probes) => probes
                .iter()
                .map(|tokens| EncodeInput {
                    tokens,
                    output: EncodeOutput::MeanHidden,
                })
                .collect(),
        }
    }

    /// The short inputs (17 to 32 tokens) the timing runs over, as one output kind.
    fn timed(&self) -> Vec<EncodeInput<'_>> {
        let mut short: Vec<EncodeInput<'_>> = self
            .inputs()
            .into_iter()
            .filter(|input| (17..=32).contains(&input.tokens.len()))
            .collect();
        if short.is_empty() {
            short = self.inputs().into_iter().take(1).collect();
        }
        short
    }
}

/// One hosting mode's answers: every probe's output bits, the placement ledger, the encode timings.
struct Answers {
    rows: Vec<Vec<u32>>,
    ledger: PlacementLedgerRepr,
    one_ms: f64,
    batch_ms: f64,
    batch_tokens: usize,
    refusal_held: bool,
}

fn encode(
    adapter: &mut dyn WorkerTransport,
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    inputs: &[EncodeInput<'_>],
    hidden: usize,
) -> Result<Vec<Vec<f32>>> {
    let mut rows: Vec<Vec<f32>> = inputs
        .iter()
        .map(|input| match input.output {
            EncodeOutput::SelectedLogits(select) => vec![0.0_f32; select.len()],
            EncodeOutput::Hidden | EncodeOutput::MeanHidden | EncodeOutput::FirstHidden => {
                vec![0.0_f32; hidden]
            }
        })
        .collect();
    let mut outputs: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
    let written = adapter
        .encode(executable, seat, inputs, &mut outputs)
        .map_err(|refusal| format!("encode: {refusal:?}"))?;
    if written != inputs.len() as u64 {
        return Err(format!("encode wrote {written} of {}", inputs.len()).into());
    }
    Ok(rows)
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Seals the file through `adapter`, answers the probes, reads the ledger, times the word, and gives every handle
/// back.
fn check(
    adapter: &mut dyn WorkerTransport,
    production: &OriginalModelProduction,
    probes: &Probes,
    physical: u64,
) -> Result<Answers> {
    let model = production.model().ok_or("the admitted model is absent")?;
    let produced: &ProducedManifest = production
        .produced()
        .ok_or("the produced manifest is absent")?;
    let admitted = model.snapshot()?;
    let snapshot = snapshot_repr(&admitted)?;
    let hidden = usize::try_from(snapshot.shape.hidden)?;
    let generation = adapter.generation();
    let backend = adapter
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: u32::try_from(generation)?,
            security: ENVELOPE,
        })
        .map_err(|refusal| format!("create: {refusal:?}"))?;
    let device = adapter
        .open_device(backend, physical, ENVELOPE)
        .map_err(|refusal| format!("open_device: {refusal:?}"))?;
    static PARENT: u8 = 1;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: Some(not_a_source_authority),
    };
    let mut installed = None;
    adapter
        .install_source_parent(device, &endpoint, &installation(generation), &mut installed)
        .map_err(|refusal| format!("install_source_parent: {refusal:?}"))?;
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: ENVELOPE,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            row_id: 1,
            row_incarnation: 1,
            operation_nonce: 1,
            ..installation(generation)
        },
    };
    // A declared pool of one seat of 1,024 positions, so the ledger is a function of the model and not of what
    // the card has free when the mode runs.
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: 1_024,
        prefill_chunk_tokens: tenta_backend_amd::kernels::working::CHUNK_TOKENS as u64,
    };
    let mut begun = None;
    let pair = adapter
        .begin_model_load(
            device,
            &context,
            &produced.manifest().encode()?,
            ContentHashRepr::of(produced.content_address())?,
            &snapshot,
            &policy,
            &mut begun,
        )
        .map_err(|refusal| format!("begin_model_load: {refusal:?}"))?;
    produced.upload::<Box<dyn Error>>(model, |chunk| {
        adapter
            .write_model_chunk(
                pair.load,
                &context,
                chunk.component,
                chunk.offset,
                chunk.bytes,
                ContentHashRepr::of(&chunk.hash)?,
            )
            .map_err(|refusal| format!("write_model_chunk: {refusal:?}").into())
    })?;
    let resident = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .map_err(|refusal| format!("seal_model: {refusal:?}"))?;
    let executable = adapter
        .compile_region(device, &ArtifactRepr::NULL)
        .map_err(|refusal| format!("compile_region: {refusal:?}"))?;
    let bytes = 4096_u64;
    let input = adapter
        .alloc(device, bytes)
        .map_err(|refusal| format!("alloc: {refusal:?}"))?;
    let output = adapter
        .alloc(device, bytes)
        .map_err(|refusal| format!("alloc: {refusal:?}"))?;
    let buffers = [
        ExecutionBufferRepr {
            allocation: input,
            offset: 0,
            length: bytes,
            slot: 0,
            access: ExecutionBufferRepr::ACCESS_READ,
        },
        ExecutionBufferRepr {
            allocation: output,
            offset: 0,
            length: bytes,
            slot: 1,
            access: ExecutionBufferRepr::ACCESS_WRITE,
        },
    ];
    adapter
        .bind(
            executable,
            &BindInfoRepr {
                struct_size: std::mem::size_of::<BindInfoRepr>(),
                constraint_profile: ProfileRefRepr::new(
                    "decoder",
                    1,
                    ContentHashRepr::ZERO,
                    ContentHashRepr::ZERO,
                )?,
                carries_exact_requirement: 0,
                security: ENVELOPE,
                allocations: SliceRepr::empty(),
            },
            &buffers,
        )
        .map_err(|refusal| format!("bind: {refusal:?}"))?;
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: ENVELOPE,
        device_incarnation: device.generation(),
        model: resident,
        workspace: pair.workspace,
        slot: 0,
        reserved: 0,
    };
    adapter
        .bind_model(executable, &seat)
        .map_err(|refusal| format!("bind_model: {refusal:?}"))?;

    let ledger = adapter
        .get_placement_ledger(&seat)
        .map_err(|refusal| format!("get_placement_ledger: {refusal:?}"))?;
    // every probe one input a call, so a row is its own pass whatever the others are
    let mut rows: Vec<Vec<u32>> = Vec::new();
    for input in probes.inputs() {
        let answer = encode(adapter, executable, &seat, &[input], hidden)?;
        rows.push(answer[0].iter().map(|value| value.to_bits()).collect());
    }
    // Gemma has no vocabulary head: a selected-logits input is refused before any work, and the seat encodes on
    let refusal_held = if let Probes::Mean(inputs) = probes {
        let select = [1_u32, 2];
        let refused = encode(
            adapter,
            executable,
            &seat,
            &[EncodeInput {
                tokens: &inputs[0],
                output: EncodeOutput::SelectedLogits(&select),
            }],
            hidden,
        );
        let again = encode(adapter, executable, &seat, &probes.inputs()[..1], hidden)?;
        let same = again[0]
            .iter()
            .map(|value| value.to_bits())
            .eq(rows[0].iter().copied());
        println!(
            "gemma selected-logits refused={} then_same_row={same}",
            refused
                .as_ref()
                .err()
                .map_or("no".to_owned(), ToString::to_string)
        );
        refused.is_err() && same && !adapter.terminally_fenced()
    } else {
        true
    };
    // the encode word's own time, warm: one short input, then 32 short inputs in one call
    let timed = probes.timed();
    let mut one = Vec::new();
    for round in 0..12 {
        let input = timed[round % timed.len()];
        let started = Instant::now();
        encode(adapter, executable, &seat, &[input], hidden)?;
        if round >= 2 {
            one.push(started.elapsed().as_secs_f64() * 1e3);
        }
    }
    let batch: Vec<EncodeInput<'_>> = (0..32).map(|index| timed[index % timed.len()]).collect();
    let batch_tokens = batch.iter().map(|input| input.tokens.len()).sum();
    let mut many = Vec::new();
    for round in 0..7 {
        let started = Instant::now();
        encode(adapter, executable, &seat, &batch, hidden)?;
        if round >= 2 {
            many.push(started.elapsed().as_secs_f64() * 1e3);
        }
    }

    adapter
        .release_workspace(pair.workspace, &context)
        .map_err(|refusal| format!("release_workspace: {refusal:?}"))?;
    adapter
        .release_model(resident, &context)
        .map_err(|refusal| format!("release_model: {refusal:?}"))?;
    adapter
        .unload_region(executable)
        .map_err(|refusal| format!("unload_region: {refusal:?}"))?;
    adapter
        .free(device, input)
        .map_err(|refusal| format!("free: {refusal:?}"))?;
    adapter
        .free(device, output)
        .map_err(|refusal| format!("free: {refusal:?}"))?;
    adapter
        .close_device(device)
        .map_err(|refusal| format!("close_device: {refusal:?}"))?;
    adapter
        .destroy(backend)
        .map_err(|refusal| format!("destroy: {refusal:?}"))?;
    Ok(Answers {
        rows,
        ledger,
        one_ms: median(one),
        batch_ms: median(many),
        batch_tokens,
        refusal_held,
    })
}

/// Holds one mode's rows to the frozen references. Answers whether they hold.
fn against_reference(name: &str, probes: &Probes, rows: &[Vec<u32>]) -> bool {
    let floats =
        |row: &Vec<u32>| -> Vec<f32> { row.iter().map(|bits| f32::from_bits(*bits)).collect() };
    match probes {
        Probes::Hidden(pairs) => {
            let mut worst = 1.0_f64;
            for ((tokens, want), row) in pairs.iter().zip(rows) {
                let value = cosine(&floats(row), want);
                println!("{name} hidden tokens={} cosine={value:.9}", tokens.len());
                worst = worst.min(value);
            }
            println!("{name} worst_cosine={worst:.9} floor={COSINE_FLOOR}");
            worst >= COSINE_FLOOR
        }
        Probes::Selected(_, pairs) => {
            let mut largest = 0.0_f64;
            let mut worst_margin = 0.0_f64;
            for ((tokens, want), row) in pairs.iter().zip(rows) {
                let got = floats(row);
                let margin = ((f64::from(got[0]) - f64::from(got[1])) - (want[0] - want[1])).abs();
                worst_margin = worst_margin.max(margin);
                let difference = (f64::from(got[0]) - want[0])
                    .abs()
                    .max((f64::from(got[1]) - want[1]).abs());
                println!(
                    "{name} rerank tokens={} yes={:.6}/{:.6} no={:.6}/{:.6} diff={difference:.3e}",
                    tokens.len(),
                    got[0],
                    want[0],
                    got[1],
                    want[1]
                );
                largest = largest.max(difference);
            }
            println!(
                "{name} largest_logit_diff={largest:.3e} worst_margin_offset={worst_margin:.3e} limit={LOGIT_LIMIT}"
            );
            largest <= LOGIT_LIMIT
        }
        Probes::Mean(_) => rows.iter().all(|row| {
            floats(row).iter().all(|value| value.is_finite())
                && floats(row).iter().any(|value| *value != 0.0)
        }),
    }
}

/// Re-executes this binary as a worker and answers it with its connected stream.
fn start_worker(generation: u64) -> Result<(Child, TcpStream)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let mut child = Command::new(env::current_exe()?)
        .env(WORKER_PORT, port.to_string())
        .env(WORKER_GENERATION, generation.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()?;
    listener.set_nonblocking(true)?;
    let deadline = Instant::now() + WORKER_PROCESS_DEADLINE;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                // A bridge call is one small request and one small answer: with Nagle's algorithm on, every call
                // waits out the peer's delayed acknowledgement (measured 86 ms a one-input encode against 2.8 in
                // process). `TF_ENCODER_KQ_NAGLE=1` keeps it on to show that.
                stream.set_nodelay(env::var_os(NAGLE).is_none())?;
                return Ok((child, stream));
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
            Err(error) => return Err(error.into()),
        }
        if child.try_wait()?.is_some() || Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err("the worker did not connect".into());
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// The worker side: serves this backend over the bridge until the parent shuts it down.
fn run_as_worker(port: &str) -> ! {
    let exit = |status: WorkerProcessStatus| -> ! { std::process::exit(status.code()) };
    let Some(generation) = env::var(WORKER_GENERATION)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|generation| *generation != 0)
    else {
        exit(WorkerProcessStatus::ConstructionFailed);
    };
    let Ok(stream) = TcpStream::connect(format!("127.0.0.1:{port}")) else {
        exit(WorkerProcessStatus::ConstructionFailed);
    };
    if stream.set_nodelay(env::var_os(NAGLE).is_none()).is_err() {
        exit(WorkerProcessStatus::ConstructionFailed);
    }
    let mut original = tenta_device::plugin::bridge::WorkerServeBody::holding(
        tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
        stream,
        generation,
    );
    if original
        .associate_fixture_source_registration(&installation(generation))
        .is_err()
    {
        exit(WorkerProcessStatus::ConstructionFailed);
    }
    let mut original = std::pin::pin!(original);
    let served = hosting::serve_worker(original.as_mut());
    exit(WorkerProcessStatus::of_exit(&served))
}

/// One file in both hosting modes; answers whether every rule held.
fn one_file(
    registry: &mut AdapterRegistry,
    kind: &str,
    path: &std::path::Path,
    schema: &tenta_plan::BindingSchema,
    physical: u64,
) -> Result<bool> {
    let mut production = OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Declared,
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::AMD_REALIZATION_ID,
            tenta_serving::producer::WeightBridges::NONE,
        ),
    );
    if !ManifestProducer::admit_and_produce(&mut production, path, schema) {
        return Err(format!(
            "{}: production refused: {:?}",
            path.display(),
            production.refusal()
        )
        .into());
    }
    let mut encodings = std::collections::BTreeMap::new();
    for tensor in &production
        .produced()
        .ok_or("no manifest")?
        .manifest()
        .tensors
    {
        *encodings.entry(tensor.encoding).or_insert(0_usize) += 1;
    }
    let name = path.file_stem().map_or_else(
        || kind.to_owned(),
        |stem| stem.to_string_lossy().into_owned(),
    );
    println!("{name} kind={kind} manifest_encodings={encodings:?}");
    let probes = Probes::of(kind)?;

    let generation = hosting::register(registry, &tables::tables())
        .map_err(|refusal| format!("register: {refusal:?}"))?
        .generation();
    let mut adapter = hosting::in_process_adapter(generation)
        .map_err(|refusal| format!("in_process_adapter: {refusal:?}"))?;
    let here = check(&mut adapter, &production, &probes, physical)?;
    drop(adapter);
    tenta_backend_amd::plugin::executor::reset();

    let generation = hosting::register(registry, &tables::tables())
        .map_err(|refusal| format!("register: {refusal:?}"))?
        .generation();
    let (mut child, stream) = start_worker(generation)?;
    let mut client = BridgeClient::new(stream, generation);
    let there = check(&mut client, &production, &probes, physical);
    let stopped = client.shutdown();
    drop(client);
    let status = WorkerProcessStatus::of(child.wait()?);
    let there = there?;
    stopped.map_err(|refusal| format!("worker shutdown: {refusal:?}"))?;
    if status != WorkerProcessStatus::CleanShutdown {
        return Err(format!("the worker ended {status:?}").into());
    }

    let reference = against_reference(&name, &probes, &here.rows);
    let rows_equal = here.rows == there.rows;
    // the card's own free figures move between the modes; what the model holds must not
    let held = |ledger: &PlacementLedgerRepr| {
        (
            ledger.weights,
            ledger.weights_on_card,
            ledger.weights_in_host,
            ledger.cache,
            ledger.cache_on_card,
            ledger.cache_in_host,
            ledger.consistent,
        )
    };
    let ledgers_equal = held(&here.ledger) == held(&there.ledger);
    let l = &here.ledger;
    println!(
        "{name} ledger weights={} weights_on_card={} weights_in_host={} cache={} working={} host={} on_card_total={} \
         card_says={} unaccounted={} consistent={} worker_working={} worker_on_card_total={}",
        l.weights,
        l.weights_on_card,
        l.weights_in_host,
        l.cache,
        l.working,
        l.host,
        l.on_card_total,
        l.card_says,
        l.unaccounted,
        l.consistent,
        there.ledger.working,
        there.ledger.on_card_total
    );
    for (mode, answers) in [("in-process", &here), ("worker", &there)] {
        println!(
            "{name} hosting={mode} encode_one_ms={:.2} encode_32_ms={:.2} tokens_32={} tokens_per_s={:.0}",
            answers.one_ms,
            answers.batch_ms,
            answers.batch_tokens,
            answers.batch_tokens as f64 / answers.batch_ms * 1e3
        );
    }
    let all = reference
        && rows_equal
        && ledgers_equal
        && here.ledger.consistent == 1
        && here.refusal_held
        && there.refusal_held;
    println!(
        "{name} reference_held={reference} rows_bit_equal_across_hosting={rows_equal} ledgers_equal={ledgers_equal} \
         refusal_held={} held={all}",
        here.refusal_held && there.refusal_held
    );
    Ok(all)
}

fn main() -> std::process::ExitCode {
    if let Ok(port) = env::var(WORKER_PORT) {
        run_as_worker(&port);
    }
    let outcome = (|| -> Result<bool> {
        let mut files: Vec<(String, PathBuf)> = Vec::new();
        for argument in env::args().skip(1) {
            let (kind, path) = argument
                .split_once('=')
                .ok_or("arguments are kind=path (jina, reranker, gemma)")?;
            files.push((kind.to_owned(), PathBuf::from(path)));
        }
        if files.is_empty() {
            files = DEFAULT_FILES
                .iter()
                .map(|(kind, path)| {
                    (
                        (*kind).to_owned(),
                        PathBuf::from(tenta_test_models::path(path)),
                    )
                })
                .collect();
        }
        let card =
            tenta_backend_amd::discovery::probe(tenta_backend_amd::discovery::Device::selected())
                .map_err(|error| format!("{error:?}"))?;
        println!(
            "plugin-encoder-kquant-check device bdf={} gpu_id={}",
            card.bdf, card.gpu_id
        );
        let schema = ManifestProducer::decoder_binding_schema()?;
        let mut registry = AdapterRegistry::new();
        let mut all_held = true;
        for (kind, path) in &files {
            all_held &= one_file(&mut registry, kind, path, &schema, u64::from(card.gpu_id))?;
        }
        Ok(all_held)
    })();
    match outcome {
        Ok(true) => {
            println!("verdict=held");
            std::process::ExitCode::SUCCESS
        }
        Ok(false) => {
            println!("verdict=not-held");
            std::process::ExitCode::FAILURE
        }
        Err(cause) => {
            eprintln!("Error: {cause}");
            std::process::ExitCode::FAILURE
        }
    }
}
