// =============================================================================
// File: dense-first-token.rs
// Description: The dense Metal engine on a real model (TF-P02-077, B2): the model loaded and sealed
//              through ABI group 13, then the engine over the sealed arena — the frozen prompt's
//              tokens, the prompt and continuation rates, and the logits against the CPU reference.
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example dense-first-token -- --model ~/models/bielik-7b-Q4_K_M.gguf --prompt 512 --predict 4 --reference 16
// =============================================================================

//! **Diagnostic, and it says so.** The load crosses this backend's `extern "C"` tables through
//! `InProcessAdapter`, as `model-load` does, and every step is ABI group 4's `execute` of a region
//! compiled from no artifact: a `TFS1` payload in, one logits row out (PM answer Q4). The prompt is
//! `tenta run --prompt N`'s synthetic one, token `1 + i mod 4096`, so its answer is comparable with
//! the frozen tokens of the AMD engine (bielik-7b: `28708 / [294, 424, 28717, 296]`). The rates are
//! host wall clock over the whole call and are not gate results (ADR-0003).
//!
//! `--follow t1,t2,…` feeds the record's continuation (teacher forcing) and prints, at each position,
//! the record's token and logit beside the engine's top choice.
//!
//! `--reference M` runs a second, `M`-token prompt and compares its logits with
//! `tenta_reference::bielik::whole_model_logits` on the CPU: the top token, the largest absolute
//! difference, and the reference's own gap between its first two tokens.

use std::error::Error;
use std::path::PathBuf;
use std::process::ExitCode;
use std::rc::Rc;

use tenta_backend_apple_gpu::hosting;
use tenta_backend_apple_gpu::plugin;
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::api::ExecuteInfoRepr;
use tenta_device::plugin::conformance::{self, ConformanceWorld};
use tenta_device::plugin::hosting::ExecutionBuffers;
use tenta_device::plugin::hosting::{
    BackendAdapter, InProcessAdapter, SourceModelBeginReply, SourceParentInstallReply,
    TrustedModelTransport,
};
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{
    ArtifactRepr, ExecutionBufferRepr, STEP_PAYLOAD_HEADER_BYTES, STEP_PAYLOAD_MAGIC, SliceRepr,
};
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelLoadContextRepr, ModelShapeRepr, ModelSnapshotRepr, ProfileRefRepr,
    SecurityEnvelope, SourceOperationContext, SourceParentEndpoint, SourceParentReply,
    SourceParentRequest, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_serving::model::AdmittedModel;
use tenta_serving::producer::ManifestProducer;

const LOAD_ENVELOPE: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};

struct Arguments {
    model: PathBuf,
    prompt: usize,
    predict: usize,
    reference: usize,
    /// A real prompt: a text file wrapped in the model's chat framing, answered until the end of
    /// sequence or `predict` tokens, and decoded.
    text: Option<PathBuf>,
    /// Teacher forcing: each continuation is fed this list's token instead of the engine's own
    /// choice, and each step prints the engine's top two and the forced token's own logit — the
    /// second-engine rule's comparison along a frozen record (PLAYBOOK-MODEL §7).
    follow: Vec<u32>,
    /// `--weights-on-card BYTES`: hold the resident weights to this many bytes and stream the top
    /// layers from a spill file in `--spill-dir` (ADR-0040 amendment of 2026-10-06, Q9).
    weights_on_card: Option<u64>,
    spill_dir: PathBuf,
}

fn arguments() -> Result<Arguments, Box<dyn Error>> {
    let mut parsed = Arguments {
        model: PathBuf::new(),
        prompt: 512,
        predict: 4,
        reference: 0,
        text: None,
        follow: Vec::new(),
        weights_on_card: None,
        spill_dir: std::env::temp_dir(),
    };
    let mut rest = std::env::args().skip(1);
    while let Some(flag) = rest.next() {
        let value = rest.next().ok_or("every flag takes a value")?;
        match flag.as_str() {
            "--model" => parsed.model = PathBuf::from(value),
            "--prompt" => parsed.prompt = value.parse()?,
            "--predict" => parsed.predict = value.parse()?,
            "--reference" => parsed.reference = value.parse()?,
            "--text" => parsed.text = Some(PathBuf::from(value)),
            "--weights-on-card" => parsed.weights_on_card = Some(value.parse()?),
            "--spill-dir" => parsed.spill_dir = PathBuf::from(value),
            "--follow" => {
                parsed.follow = value.split(',').map(str::parse).collect::<Result<_, _>>()?;
            }
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    if parsed.model.as_os_str().is_empty() || parsed.prompt == 0 {
        return Err(
            "usage: dense-first-token --model <path> [--prompt N] [--predict N] \
                    [--reference M]"
                .into(),
        );
    }
    Ok(parsed)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("dense-first-token: {error}");
            ExitCode::FAILURE
        }
    }
}

/// The wire form of one admitted snapshot, as `tenta`'s plugin session builds it.
fn snapshot_repr(
    snapshot: &tenta_serving::model::AdmittedModelSnapshot,
) -> Result<ModelSnapshotRepr, Box<dyn Error>> {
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

/// The source parent's endpoint. This backend never calls it; the ABI requires a callable one.
extern "C" fn source_parent(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

fn source_context(row: u64) -> SourceOperationContext {
    SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 1,
        parent_incarnation: 1,
        row_id: row,
        row_incarnation: row,
        transport_incarnation: 1,
        operation_nonce: row,
    }
}

/// The two largest logits, `(index, value)` each.
fn top_two(logits: &[f32]) -> Option<((usize, f32), (usize, f32))> {
    let mut first: Option<(usize, f32)> = None;
    let mut second: Option<(usize, f32)> = None;
    for (index, value) in logits.iter().copied().enumerate() {
        if first.is_none_or(|(_, top)| value > top) {
            second = first;
            first = Some((index, value));
        } else if second.is_none_or(|(_, top)| value > top) {
            second = Some((index, value));
        }
    }
    Some((first?, second?))
}

/// `tenta run --prompt N`'s synthetic prompt.
fn synthetic(count: usize) -> Vec<u32> {
    (0..count).map(|index| 1 + (index % 4_096) as u32).collect()
}

#[allow(clippy::too_many_lines)]
fn run() -> Result<(), Box<dyn Error>> {
    let arguments = arguments()?;
    println!(
        "dense-first-token model={} prompt={} predict={} (diagnostic)",
        arguments.model.display(),
        arguments.prompt,
        arguments.predict
    );
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    if !AdmittedModel::admit(&mut original, &arguments.model) {
        return Err(original
            .refusal()
            .map_or_else(
                || "the admission did not complete".to_owned(),
                |cause| cause.to_string(),
            )
            .into());
    }
    let model = Rc::clone(original.model().ok_or("the admitted model is absent")?);
    let snapshot = model.snapshot()?;
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1")?,
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )?;
    let produced = ManifestProducer::produce(&model, &schema)?;
    let manifest_bytes = produced.manifest().encode()?;
    let artifact_hash = ContentHashRepr::of(produced.content_address())?;
    let snapshot_repr = snapshot_repr(&snapshot)?;

    let admitted = hosting::register(&mut AdapterRegistry::new(), &plugin::tables())?;
    let mut adapter: InProcessAdapter = hosting::in_process_adapter(admitted.generation())?;
    let backend = adapter.create(BackendCreateInfo {
        struct_size: std::mem::size_of::<BackendCreateInfo>(),
        abi_version: PLUGIN_ABI_VERSION,
        generation: u32::try_from(adapter.generation())?,
        security: LOAD_ENVELOPE,
    })?;
    let physical = hosting::default_physical_device()?;
    let device = adapter.open_device(backend, physical, LOAD_ENVELOPE)?;
    let mut parent_context = 1_u8;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_mut(&mut parent_context).cast(),
        callback: Some(source_parent),
    };
    let installation = SourceOperationContext {
        row_id: 0,
        row_incarnation: 0,
        operation_nonce: 0,
        ..source_context(1)
    };
    let mut install_reply: Option<SourceParentInstallReply> = None;
    adapter.install_source_parent(device, &endpoint, &installation, &mut install_reply)?;
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: if arguments.weights_on_card.is_some() {
            WorkspacePolicyRepr::WEIGHTS_AT_MOST
        } else {
            WorkspacePolicyRepr::WEIGHTS_FIT
        },
        weights_on_card_value: arguments.weights_on_card.unwrap_or(0),
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: 4096,
        prefill_chunk_tokens: 512,
    };
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: LOAD_ENVELOPE,
        device_incarnation: device.generation(),
        source_operation: source_context(4),
    };
    let mut reply: Option<SourceModelBeginReply> = None;
    let begun = std::time::Instant::now();
    let pair = adapter.begin_model_load(
        device,
        &context,
        &manifest_bytes,
        artifact_hash,
        &snapshot_repr,
        &policy,
        &mut reply,
    )?;
    // **The disk tier, as the host's one-memory rule hands it** (Q9): the window and the tail are
    // the host ceiling, the spill directory's free bytes the disk ceiling.
    if arguments.weights_on_card.is_some() {
        let window = adapter.streaming_window(
            device,
            &snapshot_repr.shape,
            &manifest_bytes,
            artifact_hash,
            2,
        )?;
        let tiers = tenta_device::plugin::repr::WeightTiersRepr::with_disk(
            window.window_bytes + window.resident_bytes,
            1 << 40,
            arguments
                .spill_dir
                .to_str()
                .ok_or("a UTF-8 spill directory")?,
        )?;
        adapter.set_weight_tiers(pair.load, &context, &tiers)?;
        println!(
            "dense-first-token disk_tier window={} tail={} unit={} spill_dir={}",
            window.window_bytes,
            window.resident_bytes,
            window.unit_bytes,
            arguments.spill_dir.display()
        );
    }
    produced.upload(&model, |chunk| -> Result<(), Box<dyn Error>> {
        adapter.write_model_chunk(
            pair.load,
            &context,
            chunk.component,
            chunk.offset,
            chunk.bytes,
            ContentHashRepr::of(&chunk.hash)?,
        )?;
        Ok(())
    })?;
    let sealed = adapter.seal_model(pair.load, pair.workspace, &context)?;
    let on_disk = adapter.get_weights_on_disk(&tenta_device::plugin::repr::SeatContextRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatContextRepr>(),
        security: LOAD_ENVELOPE,
        device_incarnation: device.generation(),
        model: sealed,
        workspace: pair.workspace,
        slot: 0,
        reserved: 0,
    })?;
    println!(
        "dense-first-token sealed seconds={:.1} weights_on_disk={}",
        begun.elapsed().as_secs_f64(),
        on_disk.weights_on_disk
    );

    // ---- the step through ABI group 4 -------------------------------------------------------
    let executable = adapter.compile_region(device, &ArtifactRepr::NULL)?;
    let world = ConformanceWorld {
        security: LOAD_ENVELOPE,
        ..ConformanceWorld::fixed()
    };
    adapter.bind(executable, &conformance::bind_info(&world), &[])?;
    let vocabulary = snapshot.shape().vocabulary;
    let row_bytes = vocabulary * 4;
    let longest = arguments.prompt.max(arguments.reference).max(4096);
    let input = adapter.alloc(device, (STEP_PAYLOAD_HEADER_BYTES + 4 * longest) as u64)?;
    let output = adapter.alloc(device, row_bytes as u64)?;
    let mut intent = 1000_u64;
    let mut step = |adapter: &mut InProcessAdapter,
                    first: u64,
                    tokens: &[u32]|
     -> Result<Vec<f32>, Box<dyn Error>> {
        let mut payload = Vec::with_capacity(STEP_PAYLOAD_HEADER_BYTES + 4 * tokens.len());
        payload.extend_from_slice(&STEP_PAYLOAD_MAGIC.to_le_bytes());
        payload.extend_from_slice(&u32::try_from(tokens.len())?.to_le_bytes());
        payload.extend_from_slice(&first.to_le_bytes());
        for token in tokens {
            payload.extend_from_slice(&token.to_le_bytes());
        }
        let event = adapter.copy_from_host(device, input, 0, &payload)?;
        adapter.wait_event(event, u64::MAX)?;
        intent += 1;
        let info = ExecuteInfoRepr {
            struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
            identity: conformance::identity_for(&world, intent),
            exact_preconditions: SliceRepr::empty(),
            publication_contracts: SliceRepr::empty(),
            inputs: SliceRepr::empty(),
            outputs: SliceRepr::empty(),
        };
        let inputs = [ExecutionBufferRepr::new(
            input,
            0,
            payload.len() as u64,
            0,
            ExecutionBufferRepr::ACCESS_READ,
        )];
        let outputs = [ExecutionBufferRepr::new(
            output,
            0,
            row_bytes as u64,
            1,
            ExecutionBufferRepr::ACCESS_WRITE,
        )];
        let result = adapter.execute(
            executable,
            &info,
            &[conformance::requirement_for(2)],
            &[conformance::region_address()],
            &[],
            ExecutionBuffers::new(&inputs, &outputs),
        )?;
        adapter.wait_event(result.event, u64::MAX)?;
        let mut row = vec![0_u8; row_bytes];
        let event = adapter.copy_to_host(device, output, 0, &mut row)?;
        adapter.wait_event(event, u64::MAX)?;
        Ok(row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    };

    let tokenizer = model.tokenizer().map_err(|refusal| refusal.to_string())?;
    let prompt = match &arguments.text {
        // **The model's own chat framing**: ChatML in both families' templates, its markers parsed.
        // The Bielik v3 template writes its beginning-of-sequence token first; the Qwen3.5
        // template writes none and, asked without `enable_thinking`, opens the answer with an
        // empty thinking block.
        Some(path) => {
            let text = std::fs::read_to_string(path)?;
            let qwen35 = model.class().family == tenta_core_types::ModelFamily::Qwen35Hybrid;
            let framed = if qwen35 {
                format!(
                    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                    text.trim()
                )
            } else {
                format!(
                    "<s><|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                    text.trim()
                )
            };
            tokenizer.encode(
                framed.as_bytes(),
                tenta_tokenizer::EncodeOptions::without_framing(),
            )?
        }
        None => synthetic(arguments.prompt),
    };
    let prompt_tokens = prompt.len();
    let started = std::time::Instant::now();
    let first_logits = step(&mut adapter, 0, &prompt)?;
    // Every logits row of the run, hashed bit for bit: two runs answer the same values exactly when
    // their digests are equal (the streamed run against the run held whole).
    let mut digest = <sha2::Sha256 as sha2::Digest>::new();
    let mut absorb = |row: &[f32]| {
        for value in row {
            sha2::Digest::update(&mut digest, value.to_bits().to_le_bytes());
        }
    };
    absorb(&first_logits);
    let prefill_seconds = started.elapsed().as_secs_f64();
    let mut margins = vec![top_two(&first_logits).ok_or("an empty row")?];
    let mut tokens = vec![u32::try_from(margins[0].0.0)?];
    let started = std::time::Instant::now();
    let end_of_sequence = model.end_of_sequence();
    for index in 0..arguments.predict {
        if arguments.text.is_some() && tokens[tokens.len() - 1] == end_of_sequence {
            break;
        }
        let position = (prompt_tokens + index) as u64;
        // Teacher forcing feeds the record's token at this position; the free run feeds its own.
        let fed = arguments
            .follow
            .get(index.wrapping_sub(1))
            .copied()
            .filter(|_| index > 0)
            .unwrap_or(tokens[tokens.len() - 1]);
        let logits = step(&mut adapter, position, &[fed])?;
        absorb(&logits);
        let ranked = top_two(&logits).ok_or("an empty row")?;
        if let Some(record) = arguments.follow.get(index) {
            let record_logit = logits.get(*record as usize).copied().unwrap_or(f32::NAN);
            println!(
                "dense-first-token follow position={} fed={fed} record={record} \
                 record_logit={record_logit:.4} top={} top_logit={:.4} gap_to_top={:.4} \
                 agrees={}",
                position + 1,
                ranked.0.0,
                ranked.0.1,
                ranked.0.1 - record_logit,
                ranked.0.0 == *record as usize
            );
        }
        tokens.push(u32::try_from(ranked.0.0)?);
        margins.push(ranked);
    }
    let decode_seconds = started.elapsed().as_secs_f64();
    if arguments.text.is_some() {
        let answer = tokenizer.decode(
            &tokens,
            tenta_tokenizer::DecodeOptions::as_reader_text(true),
        )?;
        println!(
            "dense-first-token real_prompt prompt_tokens={prompt_tokens} answer_tokens={}",
            tokens.len()
        );
        println!(
            "----- answer -----\n{}\n----- end -----",
            String::from_utf8_lossy(&answer)
        );
    }
    let (first, rest) = tokens.split_first().ok_or("no token")?;
    println!(
        "dense-first-token logits_sha256={}",
        sha2::Digest::finalize(digest)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    println!("dense-first-token next_token={first}");
    println!("dense-first-token produced={rest:?}");
    for (index, ((top, top_logit), (second, second_logit))) in margins.iter().enumerate() {
        println!(
            "dense-first-token step={index} top={top} logit={top_logit:.4} runner_up={second} \
             logit={second_logit:.4} margin={:.4}",
            top_logit - second_logit
        );
    }
    println!(
        "dense-first-token prompt_tokens_per_s={:.1} decode_tokens_per_s={:.2} prefill_s={:.3} \
         decode_s={:.3} (through ABI group 4; host wall clock, diagnostic)",
        prompt_tokens as f64 / prefill_seconds,
        (tokens.len() - 1) as f64 / decode_seconds,
        prefill_seconds,
        decode_seconds
    );

    if arguments.reference > 0 {
        let tokens = synthetic(arguments.reference);
        let device_logits = step(&mut adapter, 0, &tokens)?;
        let reference = tenta_reference::gguf::ReferenceGguf::open(&arguments.model)?;
        let shape = tenta_reference::bielik::BielikShape::read(&reference)?;
        let registry = tenta_quant::NumericRegistry::with_standard_formats()?;
        let storage = |alias: &str| -> Result<tenta_quant::RegisteredSemanticRef, Box<dyn Error>> {
            let id = tenta_quant::standard_alias(&registry, alias)?;
            Ok(tenta_quant::RegisteredSemanticRef::of(
                registry.resolve(&id)?,
            )?)
        };
        let (q4, q6) = (storage("gguf-q4-k")?, storage("gguf-q6-k")?);
        let mut budget = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: u64::MAX,
            input_bytes: u64::MAX,
            output_elements: u64::MAX,
        });
        let indices: Vec<usize> = tokens.iter().map(|token| *token as usize).collect();
        let cpu = tenta_reference::bielik::whole_model_logits(
            &reference,
            &shape,
            &indices,
            &|_, _| {},
            (&registry, &q4, &q6),
            &mut budget,
        )?;
        let ranked = tenta_reference::bielik::rank_logits(&cpu)?;
        let device_ranked = tenta_reference::bielik::rank_logits(&device_logits)?;
        let largest = cpu
            .iter()
            .zip(&device_logits)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "dense-first-token reference prompt={} cpu_top={} cpu_gap={:.4} metal_top={} \
             metal_gap={:.4} max_abs_diff={largest:.5} agree={}",
            arguments.reference,
            ranked.top_token,
            ranked.gap,
            device_ranked.top_token,
            device_ranked.gap,
            ranked.top_token == device_ranked.top_token
        );
    }

    adapter.free(device, input)?;
    adapter.free(device, output)?;
    adapter.unload_region(executable)?;
    adapter.release_workspace(pair.workspace, &context)?;
    adapter.release_model(sealed, &context)?;
    adapter.close_device(device)?;
    adapter.destroy(backend)?;
    Ok(())
}
