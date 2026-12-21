// =============================================================================
// File: plugin-model-differential.rs
// Description: Runs one real model through this backend's ABI 9 model group and through a direct engine cut from the same manifest, and compares the logits bit for bit.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance --example plugin-model-differential -- --model <test models>/bench/bielik-7b-Q4_K_M.gguf --prompt-tokens 512 --decode 128
// =============================================================================

//! **A probe, and it says so: nothing it prints is a gate number and it measures no rate.**
//!
//! ADR-0034 Stage 1, witness one. The claim under test is that a model loaded through the plugin's
//! model group and stepped through the plugin's `execute` answers the **same bits** as an engine
//! cut directly from the same plan and stepped through the same kernels. Both sides run the same
//! kernels through the same plan builder, so any difference is a marshalling defect — the chunk
//! protocol, the `TFS1` payload or the row written back — which is exactly what this checks.
//!
//! **What it crosses and what it does not.** The load and the step go through
//! `plugin::executor::AmdBackend`, which is the body every `extern "C"` function of `tables.rs`
//! calls; the C thunks themselves are a guard, a pointer check and that call, and the probe that
//! crosses them is `plugin-serving-step`. Nothing here is a claim about the C layer.
//!
//! **Two engines are resident at once**, one per side, so the card holds two copies of the model's
//! arena for the duration of the run. That is the cost of comparing them in one process over one
//! context, which is what makes a difference a marshalling defect rather than a second card's. Both
//! copies are placed under the *same* workspace policy — see [`DirectPlacement`] — so a model whose
//! two arenas do not both fit spills the same way on both sides rather than on one.
//!
//! **Either schedule class.** The manifest's `schedule_class` picks the plan and the engine on both
//! halves: class 0 is the dense engine, class 1 the mixed recurrence-and-attention one, and the
//! class that was compared is printed beside the verdict. Neither half re-derives a layout — both
//! are cut by `kernels::plan` from the one manifest this run produced.

use std::error::Error;
use std::path::PathBuf;
use std::rc::Rc;
use tenta_backend_amd::kernels::chunk::{
    CacheExtent, KvPoolSize, NativePrefillEngine, Seat, WeightsOnCard,
};
use tenta_backend_amd::kernels::plan;
use tenta_backend_amd::kernels::schedule::ScheduleEngine;
use tenta_backend_amd::plugin::executor;
use tenta_device::plugin::api::{BackendCreateInfo, BindInfoRepr};
use tenta_device::plugin::hosting::ExecutionBuffers;
use tenta_device::plugin::repr::SliceRepr;
use tenta_device::plugin::repr::{
    ArtifactRepr, ContentHashRepr, DeviceHandle, ExecutionBufferRepr, ModelLoadContextRepr,
    ModelShapeRepr, ModelSnapshotRepr, ProfileRefRepr, SecurityEnvelope, SourceOperationContext,
    WorkspacePolicyRepr,
};
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ResidentMetadata, ResidentMetadataContext,
    lookup_resident_profile, write_resident_tensor,
};
use tenta_serving::model::AdmittedModel;
use tenta_serving::producer::ManifestProducer;

struct Arguments {
    model: PathBuf,
    prompt_tokens: usize,
    decode: usize,
    seats: usize,
    context: usize,
}

impl Arguments {
    fn parse() -> Result<Self, Box<dyn Error>> {
        let mut model = None;
        let mut prompt_tokens = 512_usize;
        let mut decode = 16_usize;
        let mut seats = 1_usize;
        let mut context = 4096_usize;
        let mut arguments = std::env::args().skip(1);
        while let Some(flag) = arguments.next() {
            let mut value = || {
                arguments
                    .next()
                    .ok_or_else(|| format!("{flag} takes a value"))
            };
            match flag.as_str() {
                "--model" => model = Some(PathBuf::from(value()?)),
                "--prompt-tokens" => prompt_tokens = value()?.parse()?,
                "--decode" => decode = value()?.parse()?,
                "--seats" => seats = value()?.parse()?,
                "--context" => context = value()?.parse()?,
                other => return Err(format!("unknown flag {other}").into()),
            }
        }
        Ok(Self {
            model: model.ok_or("--model names the frozen file to run")?,
            prompt_tokens,
            decode,
            seats,
            context,
        })
    }
}

/// The wire form of one admitted snapshot.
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

/// One source tensor's destination bytes, transcoded through the one transcode.
fn destination_bytes(
    model: &AdmittedModel,
    source: &tenta_execution_artifact::ResidentMetadataSource,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let tensor = model.tensor(&source.name)?;
    let length = usize::try_from(source.source_byte_length)?;
    let bytes = tensor.read(0, length)?;
    let mut destination = vec![0_u8; usize::try_from(source.destination_length)?];
    let written = write_resident_tensor(source, &bytes, &mut destination)?;
    if written != destination.len() {
        return Err(format!(
            "the transcode wrote {written} of {} bytes for {}",
            destination.len(),
            source.name
        )
        .into());
    }
    Ok(destination)
}

/// The constants span, laid out as the manifest declares it.
fn constants_span(
    model: &AdmittedModel,
    metadata: &ResidentMetadata,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut end = 0_u64;
    for source in &metadata.sources {
        if source.destination_span == 1 {
            end = end.max(source.destination_offset + source.destination_length);
        }
    }
    let mut span = vec![0_u8; usize::try_from(end)?];
    for source in &metadata.sources {
        if source.destination_span != 1 {
            continue;
        }
        let bytes = destination_bytes(model, source)?;
        let at = usize::try_from(source.destination_offset)?;
        span[at..at + bytes.len()].copy_from_slice(&bytes);
    }
    Ok(span)
}

/// The placement the workspace policy declares, in the engines' own types.
///
/// The plugin half is handed `WorkspacePolicyRepr` across the ABI and reads it inside
/// `plugin::resident`, whose reading is private to that module. The direct half has to be cut for
/// the same seats, the same window, the same pool and the same weight placement, or a difference
/// between the two logits rows is a difference in *placement* rather than the marshalling defect
/// this probe is looking for. Reading the same struct here is what keeps the two halves together
/// when the flags this example takes change.
struct DirectPlacement {
    seats: usize,
    context: usize,
    pool: KvPoolSize,
    weights_on_card: WeightsOnCard,
    kv_in_host: u64,
}

impl DirectPlacement {
    fn of(policy: &WorkspacePolicyRepr) -> Result<Self, Box<dyn Error>> {
        let pool = match policy.pool_kind {
            WorkspacePolicyRepr::POOL_WHOLE => KvPoolSize::Whole,
            WorkspacePolicyRepr::POOL_POSITIONS => {
                KvPoolSize::Positions(usize::try_from(policy.pool_value)?)
            }
            WorkspacePolicyRepr::POOL_FIT_DEVICE => KvPoolSize::FitDevice,
            WorkspacePolicyRepr::POOL_FIT_BUDGET => KvPoolSize::FitBudget(policy.pool_value),
            other => return Err(format!("pool kind {other} has no reading").into()),
        };
        let weights_on_card = match policy.weights_on_card_kind {
            WorkspacePolicyRepr::WEIGHTS_FIT => WeightsOnCard::Fit,
            WorkspacePolicyRepr::WEIGHTS_WHOLE => WeightsOnCard::Whole,
            WorkspacePolicyRepr::WEIGHTS_AT_MOST => {
                WeightsOnCard::AtMost(policy.weights_on_card_value)
            }
            other => return Err(format!("weights placement kind {other} has no reading").into()),
        };
        Ok(Self {
            seats: usize::try_from(policy.seats)?.max(1),
            context: usize::try_from(policy.selected_context)?,
            pool,
            weights_on_card,
            kv_in_host: policy.kv_in_host,
        })
    }

    /// The same extent `plugin::resident` cuts the dense cache for.
    const fn extent(&self) -> CacheExtent {
        CacheExtent {
            regions: self.seats,
            positions: self.context,
            pool: self.pool,
        }
    }
}

/// The direct half's engine, one variant per schedule class ADR-0016 declares.
///
/// The plugin half holds the same pair behind `plugin::resident::ResidentEngine`, and the three
/// methods below are that enum's own `LoadedModel::step_into` read back out: the seat is selected
/// before every step, a span of one token is a decode, and a longer span is a prefill chunk that
/// decides a token. The two engines spell the seat and the decode position differently, and this is
/// the only place that difference is written down.
enum DirectEngine {
    Dense(Box<NativePrefillEngine>),
    Mixed(Box<ScheduleEngine>),
}

impl DirectEngine {
    /// The name this probe prints for the class it compared.
    fn class(&self) -> &'static str {
        match self {
            Self::Dense(_) => "dense",
            Self::Mixed(_) => "mixed",
        }
    }

    /// Points every step that follows at `seat`.
    fn select(&mut self, seat: Seat) -> Result<(), Box<dyn Error>> {
        match self {
            Self::Dense(engine) => engine.set_sequence(seat)?,
            Self::Mixed(engine) => engine.select_seat(seat)?,
        }
        Ok(())
    }

    /// One prefill chunk from `base`, answering the logits row of its last position.
    fn prefill(&mut self, tokens: &[u32], base: usize) -> Result<Vec<f32>, Box<dyn Error>> {
        let (row, _) = match self {
            Self::Dense(engine) => engine.prefill_span(tokens, base, true)?,
            Self::Mixed(engine) => engine.prefill_span(tokens, base, true)?,
        };
        Ok(row.ok_or("the direct prefill decided no token")?)
    }

    /// One decode step at `position`.
    fn decode(&mut self, token: u32, position: usize) -> Result<Vec<f32>, Box<dyn Error>> {
        let (row, _) = match self {
            Self::Dense(engine) => engine.decode_logits(token, u32::try_from(position)?)?,
            Self::Mixed(engine) => engine.decode_logits(token, position)?,
        };
        Ok(row)
    }
}

fn main() -> std::process::ExitCode {
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    let outcome = (|| -> Result<(), Box<dyn Error>> {
        let arguments = Arguments::parse()?;
        println!(
            "plugin-model-differential model={} prompt_tokens={} decode={} (diagnostic)",
            arguments.model.display(),
            arguments.prompt_tokens,
            arguments.decode
        );

        // ---- the host half: admission, the manifest and the metadata ----------------------------
        if !AdmittedModel::admit(&mut original, &arguments.model) {
            return Err(original
                .refusal()
                .map_or_else(
                    || "the original admission did not complete".to_owned(),
                    |cause| cause.to_string(),
                )
                .into());
        }
        let model = Rc::clone(original.model().ok_or("the original model is absent")?);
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

        let profile = lookup_resident_profile(&produced.manifest().profile)?;
        let admitted_source = AdmittedSourceDescriptor {
            identity: snapshot.source().clone(),
            length: snapshot.source_length(),
        };
        let expected_binding_schema = BindingSchemaExpectation {
            id: produced.manifest().binding_schema_id.clone(),
            version: produced.manifest().binding_schema_version,
            hash: produced.manifest().binding_schema_hash.clone(),
        };
        let metadata = ResidentMetadata::decode(
            produced.metadata(),
            &ResidentMetadataContext {
                profile,
                manifest: Some(produced.manifest()),
                admitted_source: &admitted_source,
                expected_model_snapshot: snapshot.hash(),
                expected_binding_schema: &expected_binding_schema,
            },
        )?;
        let constants = constants_span(&model, &metadata)?;

        // ---- the plugin half: open, load, seal ----------------------------------------------------
        let security = SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        };
        let device = tenta_backend_amd::discovery::Device::selected();
        let card = tenta_backend_amd::discovery::probe(device)?;
        println!("device bdf={} gpu_id={}", card.bdf, card.gpu_id);

        let backend = executor::backend()
            .create(&BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: 1,
                security,
            })
            .map_err(|refusal| format!("create: {refusal}"))?;
        let opened: DeviceHandle = executor::backend()
            .open_device(backend, u64::from(card.gpu_id), security)
            .map_err(|refusal| format!("open_device: {refusal}"))?;

        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
            pool_reserved: 0,
            pool_value: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: u32::try_from(arguments.seats)?,
            seats_reserved: 0,
            selected_context: arguments.context as u64,
            // The chunk the dense engine works in, which is what the ABI's non-zero rule is
            // satisfied with here; neither engine's prefill is driven by this field in Stage 1.
            prefill_chunk_tokens: tenta_backend_amd::kernels::working::CHUNK_TOKENS as u64,
        };
        let load_context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security,
            device_incarnation: opened.generation(),
            // This witness calls the backend's tables directly, with no source parent behind it:
            // the model-load calls admit only the shape of this context, so a well-formed one
            // stands in for the operation a hosted session would have borrowed.
            source_operation: SourceOperationContext {
                struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
                revision: 1,
                reserved: 0,
                endpoint_id: 1,
                parent_incarnation: 1,
                row_id: 1,
                row_incarnation: 1,
                transport_incarnation: 1,
                operation_nonce: 1,
            },
        };

        // A load for a card other than the one the retained context opened is refused before anything
        // is allocated; this binary opens exactly the card it loads for, so that refusal is not
        // reachable from here and is witnessed by
        // `a_model_load_for_another_card_allocates_nothing_on_the_card` instead.
        let pair = executor::backend()
            .begin_model_load(
                opened,
                &load_context,
                &manifest_bytes,
                artifact_hash,
                &snapshot_repr,
                &policy,
            )
            .map_err(|refusal| format!("begin_model_load: {refusal}"))?;

        // The order the protocol requires: the metadata, then the constants, then the weights. The
        // producer's own loader cuts them into the writes the manifest describes (ADR-0035).
        produced.upload(&model, |chunk| -> Result<(), Box<dyn Error>> {
            executor::backend()
                .write_model_chunk(
                    pair.load,
                    &load_context,
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    ContentHashRepr::of(&chunk.hash)?,
                )
                .map_err(|refusal| format!("write_model_chunk: {refusal}"))?;
            Ok(())
        })?;
        executor::backend()
            .seal_model(pair.load, pair.workspace, &load_context)
            .map_err(|refusal| format!("seal_model: {refusal}"))?;
        println!("plugin-side model sealed");

        // ---- the direct half: the same plan, cut again -------------------------------------------
        // One fill for either class: the record the manifest names, read out of the admitted file and
        // transcoded by the one ADR-0016 transcode, exactly as the plugin half's chunks were.
        let mut fill = |index: u32, _offset: u64, target: &mut [u8]| -> std::io::Result<usize> {
            let source = metadata
                .sources
                .get(index as usize)
                .ok_or_else(|| std::io::Error::other("a source index left the manifest"))?;
            let tensor = model
                .tensor(&source.name)
                .map_err(|refusal| std::io::Error::other(refusal.to_string()))?;
            let length = usize::try_from(source.source_byte_length)
                .map_err(|_| std::io::Error::other("a source exceeds this host"))?;
            let bytes = tensor
                .read(0, length)
                .map_err(|refusal| std::io::Error::other(refusal.to_string()))?;
            write_resident_tensor(source, &bytes, target)
                .map_err(|refusal| std::io::Error::other(refusal.to_string()))
        };
        let placement = DirectPlacement::of(&policy)?;
        // The same two arms `plugin::resident` takes on the same field, so neither half can pick an
        // engine the other did not.
        let (mut direct, vocabulary) = match metadata.schedule_class {
            0 => {
                let direct_plan = plan::dense_plan(&metadata, &constants)?;
                let vocabulary = direct_plan.vocabulary;
                let engine = plan::resident_dense_engine(
                    &direct_plan,
                    placement.extent(),
                    placement.weights_on_card,
                    // The policy's host allowance, as the plugin's dense arm now reads it (slice D2).
                    placement.kv_in_host,
                    &mut fill,
                )?;
                (DirectEngine::Dense(Box::new(engine)), vocabulary)
            }
            1 => {
                let direct_plan = plan::mixed_plan(&metadata, &constants)?;
                let vocabulary = direct_plan.vocabulary;
                let engine = plan::resident_mixed_engine(
                    &direct_plan,
                    placement.seats,
                    placement.context,
                    placement.pool,
                    placement.weights_on_card,
                    placement.kv_in_host,
                    &mut fill,
                )?;
                (DirectEngine::Mixed(Box::new(engine)), vocabulary)
            }
            other => {
                return Err(format!("schedule class {other} has no engine in this backend").into());
            }
        };
        let class = direct.class();
        println!("direct-side engine cut class={class}");

        // ---- the comparison ------------------------------------------------------------------------
        let row_bytes = vocabulary * 4;
        let prompt: Vec<u32> = (0..arguments.prompt_tokens)
            .map(|index| ((index * 7 + 11) % vocabulary) as u32)
            .collect();

        let executable = executor::backend()
            .compile_region(opened, &ArtifactRepr::NULL)
            .map_err(|refusal| format!("compile_region: {refusal}"))?;
        let input = executor::backend()
            .alloc(opened, row_bytes as u64)
            .map_err(|refusal| format!("alloc input: {refusal}"))?;
        let output = executor::backend()
            .alloc(opened, row_bytes as u64)
            .map_err(|refusal| format!("alloc output: {refusal}"))?;
        let bindings = [
            ExecutionBufferRepr::new(
                input,
                0,
                row_bytes as u64,
                0,
                ExecutionBufferRepr::ACCESS_READ,
            ),
            ExecutionBufferRepr::new(
                output,
                0,
                row_bytes as u64,
                1,
                ExecutionBufferRepr::ACCESS_WRITE,
            ),
        ];
        let bind_info = BindInfoRepr {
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
        };
        executor::backend()
            .bind(executable, &bind_info, &bindings)
            .map_err(|refusal| format!("bind: {refusal}"))?;

        let mut intent = 0_u64;
        let mut step = |tokens: &[u32], first_position: u64| -> Result<Vec<f32>, Box<dyn Error>> {
            intent += 1;
            let payload = tenta_serving::execute::step_payload(tokens, first_position);
            executor::backend()
                .copy_from_host(opened, input, 0, &payload)
                .map_err(|refusal| format!("copy_from_host: {refusal}"))?;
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
            let world = tenta_device::plugin::conformance::ConformanceWorld::fixed();
            // The conformance world's own envelope is not this device's: the identity has to carry the
            // security context the device was opened under, or `execute` refuses it as another context.
            let mut identity = tenta_device::plugin::conformance::identity_for(&world, intent);
            identity.security = security;
            let preconditions = [tenta_device::plugin::conformance::requirement_for(2)];
            let contracts = [tenta_device::plugin::conformance::region_address()];
            executor::backend()
                .execute(
                    executable,
                    &identity,
                    &preconditions,
                    &contracts,
                    ExecutionBuffers::new(&inputs, &outputs),
                )
                .map_err(|refusal| format!("execute: {refusal}"))?;
            let mut row = vec![0_u8; row_bytes];
            executor::backend()
                .copy_to_host(opened, output, 0, &mut row)
                .map_err(|refusal| format!("copy_to_host: {refusal}"))?;
            Ok(row
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect())
        };

        let compare = |name: &str, plugin: &[f32], direct: &[f32]| -> Result<(), Box<dyn Error>> {
            if plugin.len() != direct.len() {
                return Err(
                    format!("{name}: {} words against {}", plugin.len(), direct.len()).into(),
                );
            }
            for (index, (left, right)) in plugin.iter().zip(direct).enumerate() {
                if left.to_bits() != right.to_bits() {
                    return Err(format!(
                        "{name}: word {index} is {:#010x} through the plugin and {:#010x} directly",
                        left.to_bits(),
                        right.to_bits()
                    )
                    .into());
                }
            }
            Ok(())
        };

        let plugin_prefill = step(&prompt, 0)?;
        direct.select(Seat::admitted(0))?;
        let direct_prefill = direct.prefill(&prompt, 0)?;
        compare("prefill", &plugin_prefill, &direct_prefill)?;
        println!(
            "prefill rows agree over {} words (class={class})",
            plugin_prefill.len()
        );

        let mut token = highest_bit_pattern(&plugin_prefill) as u32;
        for step_index in 0..arguments.decode {
            let position = prompt.len() + step_index;
            let plugin_row = step(&[token], position as u64)?;
            direct.select(Seat::admitted(0))?;
            let direct_row = direct.decode(token, position)?;
            compare(&format!("decode {step_index}"), &plugin_row, &direct_row)?;
            token = highest_bit_pattern(&plugin_row) as u32;
        }
        println!(
            "decode rows agree over {} steps (class={class}); last chained index={token} \
         (highest bit pattern, not a model argmax)",
            arguments.decode
        );
        println!("verdict=identical class={class} (diagnostic)");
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

/// **The index of the largest word in raw bit-pattern order, first one wins. Not an argmax.**
///
/// `f32::to_bits` orders negative logits *backwards* — the most negative word has the largest bit
/// pattern — so the index this answers is not the token a sampler would choose and no line printed
/// from it may be read as model output.
///
/// It is kept anyway because of what it is for: this run needs a deterministic next token to drive
/// the decode chain, and both halves are fed the **same** index from the **same** row, so the
/// comparison it feeds is exact whatever the ordering is. A real argmax here would compare the two
/// engines no better and would invite exactly the misreading this doc refuses.
fn highest_bit_pattern(words: &[f32]) -> usize {
    let mut best = 0_usize;
    for (index, word) in words.iter().enumerate() {
        if word.to_bits() > words[best].to_bits() {
            best = index;
        }
    }
    best
}
