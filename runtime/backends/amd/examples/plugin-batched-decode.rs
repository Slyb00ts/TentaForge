// =============================================================================
// File: plugin-batched-decode.rs
// Description: Diagnostic timing of a model-bound serving executor's batched decode against the
//              same number of single decodes, over this backend's own tables on the card.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance \
//              --example plugin-batched-decode -- --model <test models>/bench/bielik-7b-Q4_K_M.gguf
// =============================================================================

//! **What this measures.** `AdapterModelStepExecutor::decode_batched` and the `decode` calls that
//! claim its rows, against one `decode` per seat, for the same seats, the same prompts and the same
//! number of steps — both through the serving executor, bound to a model sealed through the ABI 9
//! model group, over the plugin's tables in this process. It is the serving path's own cost of a
//! decode token, host round trips included; nothing is timed around the engine alone.
//!
//! **Diagnostic, not a gate result.** The loop is this probe's and not the serving flow's
//! scheduler: every run prefills each seat once, then takes `--steps` decode steps on every seat,
//! either as one batched decode per step or as one decode per seat per step, and reports the
//! decoded tokens a second. Each configuration is run `--runs` times, alternating the two modes, so
//! a drift of the card's clock does not land on one mode only.
//!
//! **Agreement is printed, not asserted.** The batched pass and the single step are different
//! kernels, so their rows are not bit-identical and a greedy chain may part; how many of the
//! batched tokens equal the single ones is printed beside the timing, so a batch that answered the
//! wrong seat's row would be visible as a collapse of that figure.

mod source_parent;

use std::error::Error;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Instant;
use tenta_backend_amd::plugin::hosting;
use tenta_device::concurrency::{BatchMutationCapabilities, ExecutionConcurrencyCapabilities};
use tenta_device::isolation::ExecutionIsolationCapabilities;
use tenta_device::plugin::api::{BackendCreateInfo, BindInfoRepr};
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{
    ArtifactRepr, ContentHashRepr, ExecutionBufferRepr, ModelShapeRepr, ModelSnapshotRepr,
    ProfileRefRepr, SecurityEnvelope, SliceRepr, WorkspacePolicyRepr,
};
use tenta_device::plugin::session::{
    EventRetentionPolicy, ExecutionBufferBinding, ExecutionResourceOwner, ModelCall, ModelOperation,
};
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_executor::slot::RequestSlotId;
use tenta_serving::execute::{
    AdapterModelStepExecutor, AdapterModelStepExecutorOptions, BackendDeclarations, BatchedStep,
    ModelBinding, ModelStepExecutor,
};
use tenta_serving::model::AdmittedModel;
use tenta_serving::producer::ManifestProducer;

struct Arguments {
    model: PathBuf,
    seats: Vec<usize>,
    steps: usize,
    runs: usize,
    prompt: usize,
    context: u64,
}

impl Arguments {
    fn parse() -> Result<Self, Box<dyn Error>> {
        let mut model = None;
        let mut seats = vec![4_usize, 8];
        let mut steps = 32_usize;
        let mut runs = 5_usize;
        let mut prompt = 32_usize;
        let mut context = 512_u64;
        let mut arguments = std::env::args().skip(1);
        while let Some(flag) = arguments.next() {
            let mut value = || {
                arguments
                    .next()
                    .ok_or_else(|| format!("{flag} takes a value"))
            };
            match flag.as_str() {
                "--model" => model = Some(PathBuf::from(value()?)),
                "--seats" => {
                    seats = value()?
                        .split(',')
                        .map(str::parse)
                        .collect::<Result<_, _>>()?;
                }
                "--steps" => steps = value()?.parse()?,
                "--runs" => runs = value()?.parse()?,
                "--prompt" => prompt = value()?.parse()?,
                "--context" => context = value()?.parse()?,
                other => return Err(format!("unknown flag {other}").into()),
            }
        }
        Ok(Self {
            model: model.ok_or("--model names the model file")?,
            seats,
            steps,
            runs,
            prompt,
            context,
        })
    }
}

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

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0_usize;
    for (index, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = index;
        }
    }
    best as u32
}

/// Prefills every seat of `seats` from nothing and answers each seat's first decoded token.
fn prefill_all(
    executor: &mut AdapterModelStepExecutor,
    seats: usize,
    prompt: usize,
    context: u64,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let mut first = Vec::with_capacity(seats);
    for seat in 0..seats {
        let slot = RequestSlotId::new(seat as u32);
        executor
            .truncate_seat(slot, 0)
            .map_err(|refusal| format!("truncate: {refusal}"))?;
        if let Some((wanted, room)) = executor
            .reserve_seat(slot, context as usize)
            .map_err(|refusal| format!("reserve: {refusal}"))?
        {
            return Err(format!("seat {seat}: {wanted} blocks wanted, {room} free").into());
        }
        let tokens: Vec<u32> = (0..prompt)
            .map(|index| 1_000 + 17 * index as u32 + 101 * seat as u32)
            .collect();
        let row = executor
            .prefill(slot, &tokens, 0, true)
            .map_err(|refusal| format!("prefill: {refusal}"))?
            .ok_or("a prefill that decides a token answered no row")?;
        first.push(argmax(&row));
    }
    Ok(first)
}

/// What one run answers: the elapsed seconds and every seat's token chain.
struct Run {
    seconds: f64,
    chains: Vec<Vec<u32>>,
}

/// One timed run: `steps` decode steps on each of `seats` seats.
fn run(
    executor: &mut AdapterModelStepExecutor,
    seats: usize,
    arguments: &Arguments,
    batched: bool,
) -> Result<Run, Box<dyn Error>> {
    let mut current = prefill_all(executor, seats, arguments.prompt, arguments.context)?;
    let mut chains: Vec<Vec<u32>> = current.iter().map(|token| vec![*token]).collect();
    let started = Instant::now();
    for position in (arguments.prompt as u64..).take(arguments.steps) {
        if batched {
            let steps: Vec<BatchedStep> = (0..seats)
                .map(|seat| BatchedStep {
                    slot: RequestSlotId::new(seat as u32),
                    token: current[seat],
                    position,
                })
                .collect();
            let prepared = executor
                .decode_batched(&steps)
                .map_err(|refusal| format!("decode_batched: {refusal}"))?;
            if prepared != seats {
                return Err(format!("the batch prepared {prepared} of {seats} rows").into());
            }
        }
        for seat in 0..seats {
            let row = executor
                .decode(RequestSlotId::new(seat as u32), current[seat], position)
                .map_err(|refusal| format!("decode: {refusal}"))?;
            current[seat] = argmax(&row);
            chains[seat].push(current[seat]);
        }
    }
    Ok(Run {
        seconds: started.elapsed().as_secs_f64(),
        chains,
    })
}

fn main() -> std::process::ExitCode {
    let mut construction = tenta_device::plugin::registry::HostedBackendConstruction::prepare();
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    let outcome = (|| -> Result<(), Box<dyn Error>> {
        let arguments = Arguments::parse()?;
        let widest = arguments.seats.iter().copied().max().unwrap_or(1).max(1);
        println!(
            "plugin-batched-decode model={} seats={:?} steps={} runs={} prompt={} context={} (diagnostic)",
            arguments.model.display(),
            arguments.seats,
            arguments.steps,
            arguments.runs,
            arguments.prompt,
            arguments.context
        );

        let mut registry = AdapterRegistry::new();
        let retention = EventRetentionPolicy::new(
            NonZeroUsize::new(1 << 20).ok_or("a nonzero event allowance")?,
        );
        hosting::hosted(&mut registry, retention, &mut construction);
        if let Some(cause) = construction.cause() {
            return Err(format!("{cause:?}").into());
        }
        let registered = construction
            .take_host()
            .ok_or("the original registered host is incomplete")?;
        let (execution, port) = registered.split();
        let security = SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        };
        let backend = execution
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: 1,
                security,
            })
            .map_err(|refusal| format!("create: {refusal:?}"))?;
        let card =
            tenta_backend_amd::discovery::probe(tenta_backend_amd::discovery::Device::selected())
                .map_err(|error| format!("{error:?}"))?;
        println!("device bdf={} gpu_id={}", card.bdf, card.gpu_id);
        let device = execution
            .open_device(&backend, u64::from(card.gpu_id), security)
            .map_err(|refusal| format!("open_device: {refusal:?}"))?;

        let parent = source_parent::publish(&port, &[&device])?;
        let loan = parent
            .issue(0)
            .map_err(|refusal| format!("loan: {refusal}"))?;
        let source = loan
            .current()
            .map_err(|refusal| format!("source: {refusal:?}"))?;

        // ---- the model, sealed through the typed model port ---------------------------------------
        if !AdmittedModel::admit(&mut original, &arguments.model) {
            return Err(original
                .refusal()
                .map_or_else(
                    || "the original admission did not complete".to_owned(),
                    |cause| cause.to_string(),
                )
                .into());
        }
        let model = original.model().ok_or("the original model is absent")?;
        let snapshot = model.snapshot()?;
        let schema = tenta_plan::BindingSchema::seal(
            tenta_plan::BindingSchemaId::new("decode-v1")
                .map_err(|refusal| format!("{refusal:?}"))?,
            tenta_plan::BindingSchemaVersion::new(1),
            Vec::new(),
            Vec::new(),
        )
        .map_err(|refusal| format!("{refusal:?}"))?;
        let produced = ManifestProducer::produce(model, &schema)?;
        let manifest_bytes = produced.manifest().encode()?;
        let artifact_hash = ContentHashRepr::of(produced.content_address())?;
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_FIT_DEVICE,
            pool_reserved: 0,
            pool_value: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: u32::try_from(widest)?,
            seats_reserved: 0,
            selected_context: arguments.context,
            prefill_chunk_tokens: tenta_backend_amd::kernels::working::CHUNK_TOKENS as u64,
        };
        let snapshot_wire = snapshot_repr(&snapshot)?;
        let pair = match port
            .try_begin_call(ModelOperation::BeginModelLoad)
            .map_err(|refusal| format!("{refusal:?}"))?
        {
            ModelCall::BeginModelLoad(call) => {
                let mut prepared = call
                    .prepare(
                        &source,
                        security,
                        &device,
                        &manifest_bytes,
                        artifact_hash,
                        &snapshot_wire,
                        &policy,
                    )
                    .map_err(|refusal| format!("begin: {refusal:?}"))?;
                prepared
                    .check_authenticated_owner()
                    .map_err(|refusal| format!("{refusal:?}"))?;
                prepared
                    .dispatch()
                    .settle_with(|result| result)
                    .map_err(|refusal| format!("begin: {refusal:?}"))?
            }
            _ => return Err("the port answered another call".into()),
        };
        let (load, workspace) = pair.split();
        // ADR-0035: the producer cuts every component into the writes the manifest describes and
        // hands each over with the hash the plugin checks it against.
        produced.upload(model, |chunk| -> Result<(), Box<dyn Error>> {
            let hash = ContentHashRepr::of(&chunk.hash)?;
            match port
                .try_begin_call(ModelOperation::WriteModelChunk)
                .map_err(|refusal| format!("{refusal:?}"))?
            {
                ModelCall::WriteModelChunk(call) => {
                    let mut prepared = call
                        .prepare(
                            &source,
                            security,
                            &load,
                            chunk.component,
                            chunk.offset,
                            chunk.bytes,
                            hash,
                        )
                        .map_err(|refusal| format!("write: {refusal:?}"))?;
                    prepared
                        .check_authenticated_owner()
                        .map_err(|refusal| format!("{refusal:?}"))?;
                    prepared
                        .dispatch()
                        .settle_with(|result| result)
                        .map_err(|refusal| format!("write: {refusal:?}"))?;
                }
                _ => return Err("the port answered another call".into()),
            }
            Ok(())
        })?;
        let sealed = match port
            .try_begin_call(ModelOperation::SealModel)
            .map_err(|refusal| format!("{refusal:?}"))?
        {
            ModelCall::SealModel(call) => {
                let mut prepared = call
                    .prepare(&source, security, &load, &workspace)
                    .map_err(|refusal| format!("seal: {refusal:?}"))?;
                prepared
                    .check_authenticated_owner()
                    .map_err(|refusal| format!("{refusal:?}"))?;
                prepared
                    .dispatch()
                    .settle_with(|result| result)
                    .map_err(|refusal| format!("seal: {refusal:?}"))?
            }
            _ => return Err("the port answered another call".into()),
        };
        loan.settle()
            .map_err(|_| "the source operation did not settle")?;
        let binding = ModelBinding {
            model: sealed.handle(),
            workspace: workspace.handle(),
            device_incarnation: sealed.retained_owner().device_incarnation(),
        };
        let vocabulary = u32::try_from(snapshot.shape().vocabulary)?;
        println!("model sealed vocabulary={vocabulary} seats={widest}");

        // ---- the bound serving executor -------------------------------------------------------------
        let executable = execution
            .compile_region(&device, &ArtifactRepr::NULL)
            .map_err(|refusal| format!("compile_region: {refusal:?}"))?;
        let input_bytes = 64 * 1024_u64;
        let output_bytes = u64::from(vocabulary) * 4 * widest as u64;
        let input = execution
            .alloc(&device, input_bytes)
            .map_err(|refusal| format!("alloc: {refusal:?}"))?;
        let output = execution
            .alloc(&device, output_bytes)
            .map_err(|refusal| format!("alloc: {refusal:?}"))?;
        let input_binding = ExecutionBufferBinding::new(
            &input,
            0,
            input_bytes,
            0,
            ExecutionBufferRepr::ACCESS_READ,
        )
        .map_err(|refusal| format!("{refusal:?}"))?;
        let output_binding = ExecutionBufferBinding::new(
            &output,
            0,
            output_bytes,
            1,
            ExecutionBufferRepr::ACCESS_WRITE,
        )
        .map_err(|refusal| format!("{refusal:?}"))?;
        execution
            .bind(
                &executable,
                &BindInfoRepr {
                    struct_size: std::mem::size_of::<BindInfoRepr>(),
                    constraint_profile: ProfileRefRepr::new(
                        "decoder",
                        1,
                        ContentHashRepr::ZERO,
                        ContentHashRepr::ZERO,
                    )?,
                    carries_exact_requirement: 0,
                    security,
                    allocations: SliceRepr::empty(),
                },
                &[input_binding, output_binding],
            )
            .map_err(|refusal| format!("bind: {refusal:?}"))?;
        let resources =
            ExecutionResourceOwner::new(execution, backend, device, executable, input, output)
                .map_err(|error| format!("resources: {:?}", error.refusal()))?;
        let recovery = tenta_executor::recovery::AttemptRecoveryCapabilities::declare(
            vec![
                tenta_executor::recovery::AttemptRecoveryOperationCapability::new(
                    tenta_executor::recovery::BackendOperationKind::Submit,
                    tenta_executor::recovery::AttemptRecoveryLevel::None,
                    None,
                    None,
                ),
            ],
            tenta_executor::identity::BackendIncarnationId::new(1)
                .map_err(|refusal| format!("{refusal:?}"))?,
            tenta_executor::identity::AttemptRecoveryDomainId::new(1)
                .map_err(|refusal| format!("{refusal:?}"))?,
            Vec::new(),
            std::time::Duration::from_secs(1),
        )
        .map_err(|refusal| format!("{refusal:?}"))?;
        let mut concurrency = ExecutionConcurrencyCapabilities::serial();
        concurrency.request_slots = 1..=u32::try_from(widest)?;
        let options = AdapterModelStepExecutorOptions {
            resources,
            vocabulary,
            declarations: BackendDeclarations {
                recovery,
                concurrency,
                isolation: ExecutionIsolationCapabilities::single_context(),
                batch_mutation: BatchMutationCapabilities {
                    safe_points: vec![
                        tenta_device::concurrency::BatchMutationSafePoint::CommittedSafePoint,
                    ],
                    active_mask: false,
                    slot_remap: false,
                    slot_permutation: false,
                    compaction: tenta_device::concurrency::CompactionMode::None,
                    max_changes_per_step: 0,
                    state_move: tenta_device::concurrency::StateMoveSemantics::RemapOnly,
                    deterministic_mutation: true,
                },
            },
            versions: tenta_serving::fixture::versions(),
            security,
            attestation_provider: None,
            model: None,
            eos_token: None,
            model_binding: Some(binding),
            prefix_store_budget: None,
            observer: None,
            host_available: None,
        };
        let mut executor = AdapterModelStepExecutor::new(options)
            .map_err(|error| format!("executor: {:?}", error.refusal()))?;
        executor
            .bind_default()
            .map_err(|refusal| format!("bind_default: {refusal}"))?;

        // The workspace's prefix figures, as the host reads them off `get_seat_capacity`: one block's
        // bytes, the block, and what that prices a whole window at beside the store's own widest.
        if let Some(capacity) = executor.seat_capacity() {
            println!(
                "capacity pool_blocks={} prefix_bytes_per_block={} prefix_block_positions={} \
             prefix_bytes(context)={} widest_parked_prefix_bytes={}",
                capacity.pool_blocks,
                capacity.prefix_bytes_per_block,
                capacity.prefix_block_positions,
                executor.prefix_bytes(arguments.context as usize),
                capacity.widest_parked_prefix_bytes
            );
        }

        // ---- the runs ---------------------------------------------------------------------------------
        for &seats in &arguments.seats {
            for index in 0..arguments.runs {
                // Alternated, so neither mode always runs on a warmer card.
                let order = if index % 2 == 0 {
                    [true, false]
                } else {
                    [false, true]
                };
                let mut chains = [Vec::new(), Vec::new()];
                for batched in order {
                    let Run {
                        seconds,
                        chains: chain,
                    } = run(&mut executor, seats, &arguments, batched)?;
                    let tokens = (seats * arguments.steps) as f64;
                    println!(
                        "run seats={seats} index={index} mode={} steps={} elapsed_ms={:.2} tokens_per_s={:.1}",
                        if batched { "batched" } else { "single" },
                        arguments.steps,
                        seconds * 1_000.0,
                        tokens / seconds
                    );
                    chains[usize::from(!batched)] = chain;
                }
                let agree: usize = chains[0]
                    .iter()
                    .zip(&chains[1])
                    .map(|(batched, single)| {
                        batched
                            .iter()
                            .zip(single)
                            .take_while(|(left, right)| left == right)
                            .count()
                    })
                    .sum();
                let total: usize = chains[0].iter().map(Vec::len).sum();
                println!(
                    "agreement seats={seats} index={index} leading_tokens_equal={agree}/{total}"
                );
            }
        }
        std::mem::forget((load, workspace, sealed, port));
        println!("verdict=measured (diagnostic)");
        Ok(())
    })();
    match outcome {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(cause) => {
            eprintln!("Error: {cause:?}");
            std::process::ExitCode::FAILURE
        }
    }
}
