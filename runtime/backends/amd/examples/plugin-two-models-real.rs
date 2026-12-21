// =============================================================================
// File: plugin-two-models-real.rs
// Description: Real chat prompts, greedy long answers, through a model-bound serving executor over
//              this backend's own tables: one model alone, two models resident on one card in one
//              process with their steps interleaved, and two seats of one model through
//              `decode_batched` against the same requests run one at a time.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance \
//              --example plugin-two-models-real -- --mode alone \
//              --model a=<test models>/bench/bielik-7b-Q4_K_M.gguf \
//              --request case1-bielik,a,300,prompts/case1-bielik.user.txt --out out/
// =============================================================================

//! **A probe, and it says so.** Nothing it prints is a gate number; every rate is diagnostic.
//!
//! ADR-0034 Stage 2 asks that several models be resident on one card in one process. The on-card
//! witnesses so far compared single logit rows and short token chains. This probe asks the question
//! a user asks: given a real document and a question, rendered by the model file's own chat
//! template and encoded by its own tokenizer, does each model write the same long greedy answer
//! when it is the only model on the card and when another model's steps are interleaved with its
//! own, one step at a time?
//!
//! **Three modes.**
//!
//! * `alone` — one model, one seat, driven through `AdapterModelStepExecutor` with a
//!   `ModelBinding`. The reference.
//! * `pair` — two models resident on the one card in the one process, **each driven through its
//!   own `AdapterModelStepExecutor`**. Each executor owns its whole resource bundle over the same
//!   session and plugin: its own backend and device on the card, the model sealed on that device,
//!   its executable (bound with `bind_model` to its own model) and its allocations. `--executor`
//!   names the model sealed first. Prefill chunks and decode steps alternate between the two
//!   models.
//!   Setup opens every backend and device first and only then seals the models one after another, so the
//!   `seconds=` printed per sealed model measures seal time alone, not the device opens.
//! * `batched` — one model, two seats, the same executor: each request run alone on its seat, then
//!   both together through `decode_batched`, and the token chains compared.
//! * `prefix` — one model, two seats, the executor built with `--prefix-ram BYTES` as its
//!   composition's prefix-store budget (ADR-0037): each request runs fresh on seat 0, its prompt's
//!   whole-block prefix is parked, seat 0 is released, the prefix is unparked into seat 1, only the
//!   rest of the prompt is prefilled there, and the answer is compared with the fresh one. With a
//!   budget of zero every park is a miss and the second run prefills everything. The executor's
//!   placement ledger and the last step's occupancy word are printed.
//!
//! **Why each executor has its own backend.** An executor owns an `ExecutionResourceOwner`, whose
//! bundle holds its backend and device exactly once (ADR-0026: no shared parent). So the plugin
//! admits a second `create` of the live generation, and each backend's `destroy` is held up only by
//! what that backend opened; both backends' devices are the same card, through the plugin's one
//! native context.

mod source_parent;

use std::error::Error;
use std::fmt::Write as _;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;
use tenta_backend_amd::plugin::hosting;
use tenta_device::concurrency::{BatchMutationCapabilities, ExecutionConcurrencyCapabilities};
use tenta_device::isolation::ExecutionIsolationCapabilities;
use tenta_device::plugin::api::{BackendCreateInfo, BindInfoRepr};
use tenta_device::plugin::repr::{
    ArtifactRepr, ContentHashRepr, ExecutionBufferRepr, ModelShapeRepr, ModelSnapshotRepr,
    ProfileRefRepr, SecurityEnvelope, SliceRepr, WorkspacePolicyRepr,
};
use tenta_device::plugin::session::{
    AllocationFront, BackendFront, DeviceFront, EventRetentionPolicy, ExecutableFront,
    ExecutionBufferBinding, ExecutionFront, ExecutionResourceOwner, ModelCall, ModelFront,
    ModelLoadFront, ModelOperation, ModelPort, WorkspaceFront,
};
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_executor::slot::RequestSlotId;
use tenta_serving::execute::{
    AdapterModelStepExecutor, AdapterModelStepExecutorOptions, BackendDeclarations, BatchedStep,
    ModelBinding, ModelStepExecutor,
};
use tenta_serving::model::AdmittedModel;
use tenta_serving::ports::{ChatTemplateRenderer, PromptEncoder, PromptTurn};
use tenta_serving::producer::ManifestProducer;
use tenta_serving::template::ModelDeclaredTemplate;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
/// The two highest logits of one row, as `(token, logit)`.
type Top = [(u32, f32); 2];
/// One decided token and the top two of its row.
type Step = (u32, Top);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Alone,
    Pair,
    Batched,
    Prefix,
}

/// One request: a name, the model key it is for, the tokens it must generate, and its user turn.
#[derive(Clone, Debug)]
struct RequestSpec {
    name: String,
    model: String,
    generate: usize,
    user: PathBuf,
}

#[derive(Clone)]
struct Arguments {
    mode: Mode,
    models: Vec<(String, PathBuf)>,
    executor: String,
    requests: Vec<RequestSpec>,
    context: u64,
    chunk: usize,
    out: PathBuf,
    label: String,
    reference: Option<PathBuf>,
    render_only: bool,
    prefix_ram: Option<u64>,
}

impl Arguments {
    fn parse() -> Result<Self> {
        let mut mode = None;
        let mut models = Vec::new();
        let mut executor = "a".to_owned();
        let mut requests = Vec::new();
        let mut context = 8192_u64;
        let mut chunk = 512_usize;
        let mut out = None;
        let mut label = None;
        let mut reference = None;
        let mut render_only = false;
        let mut prefix_ram = None;
        let mut arguments = std::env::args().skip(1);
        while let Some(flag) = arguments.next() {
            if flag == "--render-only" {
                render_only = true;
                continue;
            }
            let value = arguments
                .next()
                .ok_or_else(|| format!("{flag} takes a value"))?;
            match flag.as_str() {
                "--mode" => {
                    mode = Some(match value.as_str() {
                        "alone" => Mode::Alone,
                        "pair" => Mode::Pair,
                        "batched" => Mode::Batched,
                        "prefix" => Mode::Prefix,
                        other => return Err(format!("unknown mode {other}").into()),
                    });
                }
                "--model" => {
                    let (key, path) = value.split_once('=').ok_or("--model takes KEY=PATH")?;
                    models.push((key.to_owned(), PathBuf::from(path)));
                }
                "--executor" => executor = value,
                "--request" => {
                    let parts: Vec<&str> = value.splitn(4, ',').collect();
                    let [name, model, generate, user] = parts[..] else {
                        return Err("--request takes NAME,MODEL,GENERATE,USER_FILE".into());
                    };
                    requests.push(RequestSpec {
                        name: name.to_owned(),
                        model: model.to_owned(),
                        generate: generate.parse()?,
                        user: PathBuf::from(user),
                    });
                }
                "--context" => context = value.parse()?,
                "--chunk" => chunk = value.parse()?,
                "--out" => out = Some(PathBuf::from(value)),
                "--label" => label = Some(value),
                "--reference" => reference = Some(PathBuf::from(value)),
                "--prefix-ram" => prefix_ram = Some(value.parse()?),
                other => return Err(format!("unknown flag {other}").into()),
            }
        }
        let mode = mode.ok_or("--mode names alone, pair, batched or prefix")?;
        if (mode == Mode::Prefix) != prefix_ram.is_some() {
            return Err("--prefix-ram is the prefix mode's budget, and only its".into());
        }
        let label = label.unwrap_or_else(|| {
            match mode {
                Mode::Alone => "alone",
                Mode::Pair => "interleaved",
                Mode::Batched => "batched",
                Mode::Prefix => "prefix",
            }
            .to_owned()
        });
        Ok(Self {
            mode,
            models,
            executor,
            requests,
            context,
            chunk: chunk.max(1),
            out: out.ok_or("--out names the output directory")?,
            label,
            reference,
            render_only,
            prefix_ram,
        })
    }
}

// ---- host half: admission, manifest, chunks ------------------------------------------------------

fn snapshot_repr(
    snapshot: &tenta_serving::model::AdmittedModelSnapshot,
) -> Result<ModelSnapshotRepr> {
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

/// What one sealed model leaves behind: its binding, its vocabulary and the fronts that must stay
/// alive for the handles in the binding to keep naming something.
struct Sealed {
    binding: ModelBinding,
    vocabulary: u32,
    _keep: (ModelLoadFront, WorkspaceFront, ModelFront),
}

/// Admits, produces, loads and seals one model through the typed model port.
fn seal(
    port: &ModelPort,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    device: &DeviceFront,
    security: SecurityEnvelope,
    model: &AdmittedModel,
    seats: u32,
    context: u64,
) -> Result<Sealed> {
    let snapshot = model.snapshot()?;
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").map_err(|refusal| format!("{refusal:?}"))?,
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .map_err(|refusal| format!("{refusal:?}"))?;
    let produced = ManifestProducer::produce(model, &schema)?;
    let manifest_bytes = produced.manifest().encode()?;
    let artifact_hash = ContentHashRepr::of(produced.content_address())?;
    // The pool is cut for the whole window of every seat, so the placement is the same whether the
    // model is alone on the card or beside another: a pool fitted to free memory would differ
    // between the two runs and make a difference a placement difference.
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats,
        seats_reserved: 0,
        selected_context: context,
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
                    source,
                    security,
                    device,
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
    produced.upload(model, |chunk| -> Result<()> {
        let hash = ContentHashRepr::of(&chunk.hash)?;
        match port
            .try_begin_call(ModelOperation::WriteModelChunk)
            .map_err(|refusal| format!("{refusal:?}"))?
        {
            ModelCall::WriteModelChunk(call) => {
                let mut prepared = call
                    .prepare(
                        source,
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
                .prepare(source, security, &load, &workspace)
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
    let binding = ModelBinding {
        model: sealed.handle(),
        workspace: workspace.handle(),
        device_incarnation: sealed.retained_owner().device_incarnation(),
    };
    Ok(Sealed {
        binding,
        vocabulary: u32::try_from(snapshot.shape().vocabulary)?,
        _keep: (load, workspace, sealed),
    })
}

// ---- the driver ------------------------------------------------------------------------------------

/// What a generation loop needs of whatever steps a model.
trait Driver {
    fn reset(&mut self, slot: RequestSlotId, context: u64) -> Result<()>;
    fn prefill(
        &mut self,
        slot: RequestSlotId,
        tokens: &[u32],
        first: u64,
        decide: bool,
    ) -> Result<Option<Vec<f32>>>;
    fn decode(&mut self, slot: RequestSlotId, token: u32, position: u64) -> Result<Vec<f32>>;
    fn describe(&self) -> &'static str;
}

impl Driver for AdapterModelStepExecutor {
    fn reset(&mut self, slot: RequestSlotId, context: u64) -> Result<()> {
        self.truncate_seat(slot, 0)
            .map_err(|refusal| format!("truncate: {refusal}"))?;
        if let Some((wanted, room)) = self
            .reserve_seat(slot, usize::try_from(context)?)
            .map_err(|refusal| format!("reserve: {refusal}"))?
        {
            return Err(format!("seat {}: {wanted} blocks wanted, {room} free", slot.get()).into());
        }
        Ok(())
    }

    fn prefill(
        &mut self,
        slot: RequestSlotId,
        tokens: &[u32],
        first: u64,
        decide: bool,
    ) -> Result<Option<Vec<f32>>> {
        Ok(
            ModelStepExecutor::prefill(self, slot, tokens, first, decide)
                .map_err(|refusal| format!("prefill: {refusal}"))?,
        )
    }

    fn decode(&mut self, slot: RequestSlotId, token: u32, position: u64) -> Result<Vec<f32>> {
        Ok(ModelStepExecutor::decode(self, slot, token, position)
            .map_err(|refusal| format!("decode: {refusal}"))?)
    }

    fn describe(&self) -> &'static str {
        "AdapterModelStepExecutor"
    }
}

// ---- one generation --------------------------------------------------------------------------------

/// One decided token and the two highest logits of the row it came from.
#[derive(Clone, Copy, Debug)]
struct Decided {
    token: u32,
    top: Top,
}

fn top_two(row: &[f32]) -> Top {
    let mut best = (0_u32, f32::NEG_INFINITY);
    let mut second = (0_u32, f32::NEG_INFINITY);
    for (index, value) in row.iter().enumerate() {
        let value = if value.is_nan() {
            f32::NEG_INFINITY
        } else {
            *value
        };
        if value > best.1 {
            second = best;
            best = (index as u32, value);
        } else if value > second.1 {
            second = (index as u32, value);
        }
    }
    [best, second]
}

fn decided(row: &[f32]) -> Decided {
    let top = top_two(row);
    Decided {
        token: top[0].0,
        top,
    }
}

/// One request's state through its generation.
struct Generation {
    spec: RequestSpec,
    slot: RequestSlotId,
    prompt: Vec<u32>,
    prefilled: usize,
    decided: Vec<Decided>,
    eos: u32,
    eos_at: Option<usize>,
    decode_seconds: f64,
    prefill_seconds: f64,
}

impl Generation {
    fn position(&self) -> u64 {
        (self.prompt.len() + self.decided.len() - 1) as u64
    }

    fn done(&self) -> bool {
        self.eos_at.is_some() || self.decided.len() >= self.spec.generate
    }

    fn push(&mut self, row: &[f32]) {
        let next = decided(row);
        if next.token == self.eos {
            self.eos_at = Some(self.decided.len());
        }
        self.decided.push(next);
    }

    /// One prefill chunk; the last one decides the first generated token.
    fn prefill_chunk(&mut self, driver: &mut dyn Driver, chunk: usize) -> Result<()> {
        let end = (self.prefilled + chunk).min(self.prompt.len());
        let last = end == self.prompt.len();
        let started = Instant::now();
        let row = driver.prefill(
            self.slot,
            &self.prompt[self.prefilled..end],
            self.prefilled as u64,
            last,
        )?;
        self.prefill_seconds += started.elapsed().as_secs_f64();
        self.prefilled = end;
        if last {
            let row = row.ok_or("the last prefill chunk decided no token")?;
            self.push(&row);
        }
        Ok(())
    }

    fn prefill_done(&self) -> bool {
        self.prefilled == self.prompt.len()
    }

    fn decode_one(&mut self, driver: &mut dyn Driver) -> Result<()> {
        let token = self.decided.last().ok_or("no token decided yet")?.token;
        let position = self.position();
        let started = Instant::now();
        let row = driver.decode(self.slot, token, position)?;
        self.decode_seconds += started.elapsed().as_secs_f64();
        self.push(&row);
        Ok(())
    }
}

/// A rendered, encoded request.
struct Prepared {
    rendered: String,
    tokens: Vec<u32>,
}

fn prepare(model: &AdmittedModel, spec: &RequestSpec) -> Result<Prepared> {
    let template = ModelDeclaredTemplate::of(model)?;
    let user = std::fs::read_to_string(&spec.user)?;
    let rendered = template.render(&[PromptTurn::of("user", user.trim_end())])?;
    // The template writes the model's framing itself, so the tokenizer adds none (the pairing
    // `tenta` refuses is template-and-framing both).
    let tokens = model.encoder_without_framing()?.encode(&rendered)?;
    Ok(Prepared {
        rendered: rendered.as_str().to_owned(),
        tokens,
    })
}

fn answer_text(model: &AdmittedModel, generation: &Generation) -> Result<String> {
    let mut bytes = Vec::new();
    for step in &generation.decided {
        if step.token == generation.eos {
            break;
        }
        bytes.extend_from_slice(&model.token_bytes(step.token)?);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn steps_text(generation: &Generation) -> String {
    let mut text = String::new();
    for (index, step) in generation.decided.iter().enumerate() {
        let _ = writeln!(
            text,
            "{index} {} {} {:.6} {} {:.6}",
            step.token, step.top[0].0, step.top[0].1, step.top[1].0, step.top[1].1
        );
    }
    text
}

/// One reference line: the token and the two highest logits.
fn read_steps(path: &Path) -> Result<Vec<Step>> {
    let mut steps = Vec::new();
    for line in std::fs::read_to_string(path)?.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.len() != 6 {
            return Err(format!("{}: malformed line {line}", path.display()).into());
        }
        steps.push((
            words[1].parse()?,
            [
                (words[2].parse()?, words[3].parse()?),
                (words[4].parse()?, words[5].parse()?),
            ],
        ));
    }
    Ok(steps)
}

/// The first index at which two chains differ, with both rows' top two there.
fn first_divergence(left: &[Step], right: &[Step]) -> Option<(usize, Top, Top)> {
    left.iter()
        .zip(right)
        .enumerate()
        .find(|(_, (a, b))| a.0 != b.0)
        .map(|(index, (a, b))| (index, a.1, b.1))
}

fn chain(generation: &Generation) -> Vec<Step> {
    generation
        .decided
        .iter()
        .map(|step| (step.token, step.top))
        .collect()
}

fn report_divergence(what: &str, name: &str, ours: &[Step], theirs: &[Step]) {
    match first_divergence(ours, theirs) {
        None if ours.len() == theirs.len() => {
            println!(
                "compare request={name} against={what} identical tokens={}",
                ours.len()
            );
        }
        None => println!(
            "compare request={name} against={what} common_prefix_identical lengths={}/{}",
            ours.len(),
            theirs.len()
        ),
        Some((index, a, b)) => println!(
            "compare request={name} against={what} first_divergence={index} \
             ours=({}:{:.6},{}:{:.6}) margin={:.6} theirs=({}:{:.6},{}:{:.6}) margin={:.6}",
            a[0].0,
            a[0].1,
            a[1].0,
            a[1].1,
            a[0].1 - a[1].1,
            b[0].0,
            b[0].1,
            b[1].0,
            b[1].1,
            b[0].1 - b[1].1
        ),
    }
}

fn write_outputs(
    arguments: &Arguments,
    model: &AdmittedModel,
    generation: &Generation,
    rendered: &str,
    driver: &str,
) -> Result<()> {
    let stem = format!("{}-{}", generation.spec.name, arguments.label);
    let answer = answer_text(model, generation)?;
    std::fs::write(arguments.out.join(format!("{stem}.answer.txt")), &answer)?;
    std::fs::write(
        arguments.out.join(format!("{stem}.steps")),
        steps_text(generation),
    )?;
    std::fs::write(
        arguments
            .out
            .join(format!("{}.prompt.rendered.txt", generation.spec.name)),
        rendered,
    )?;
    let decoded = generation.decided.len().saturating_sub(1);
    println!(
        "result request={} model={} mode={} driver={driver} prompt_tokens={} generated_tokens={} \
         eos_at={} prefill_s={:.2} decode_tokens_per_s={:.2} (diagnostic)",
        generation.spec.name,
        generation.spec.model,
        arguments.label,
        generation.prompt.len(),
        generation.decided.len(),
        generation
            .eos_at
            .map_or_else(|| "none".to_owned(), |at| at.to_string()),
        generation.prefill_seconds,
        decoded as f64 / generation.decode_seconds.max(1e-9),
    );
    if let Some(at) = generation.eos_at
        && at < generation.spec.generate
    {
        println!(
            "note request={} hit EOS early at generated index {at} (minimum {})",
            generation.spec.name, generation.spec.generate
        );
    }
    if let Some(reference) = &arguments.reference {
        let path = reference.join(format!("{}-alone.steps", generation.spec.name));
        match read_steps(&path) {
            Ok(theirs) => {
                report_divergence("alone", &generation.spec.name, &chain(generation), &theirs)
            }
            Err(error) => println!(
                "compare request={} no reference: {error}",
                generation.spec.name
            ),
        }
    }
    Ok(())
}

// ---- the host session and the executor ------------------------------------------------------------

fn declarations(seats: u32) -> Result<BackendDeclarations> {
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
    concurrency.request_slots = 1..=seats;
    Ok(BackendDeclarations {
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
    })
}

fn bind_buffers(
    execution: &ExecutionFront,
    executable: &ExecutableFront,
    input: &AllocationFront,
    output: &AllocationFront,
    security: SecurityEnvelope,
) -> Result<()> {
    let input_binding =
        ExecutionBufferBinding::new(input, 0, input.bytes(), 0, ExecutionBufferRepr::ACCESS_READ)
            .map_err(|refusal| format!("{refusal:?}"))?;
    let output_binding = ExecutionBufferBinding::new(
        output,
        0,
        output.bytes(),
        1,
        ExecutionBufferRepr::ACCESS_WRITE,
    )
    .map_err(|refusal| format!("{refusal:?}"))?;
    execution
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
                security,
                allocations: SliceRepr::empty(),
            },
            &[input_binding, output_binding],
        )
        .map_err(|refusal| format!("bind: {refusal:?}"))?;
    Ok(())
}

// One argument per part of the executor's composition; the budget is the eighth (ADR-0037), and a
// struct for one caller would only name the same parts twice.
#[allow(clippy::too_many_arguments)]
fn build_executor(
    execution: ExecutionFront,
    backend: BackendFront,
    device: DeviceFront,
    sealed: &Sealed,
    model: Rc<AdmittedModel>,
    seats: u32,
    security: SecurityEnvelope,
    prefix_store_budget: Option<u64>,
) -> Result<AdapterModelStepExecutor> {
    let executable = execution
        .compile_region(&device, &ArtifactRepr::NULL)
        .map_err(|refusal| format!("compile_region: {refusal:?}"))?;
    let input_bytes = 64 * 1024_u64;
    let output_bytes = u64::from(sealed.vocabulary) * 4 * u64::from(seats);
    let input = execution
        .alloc(&device, input_bytes)
        .map_err(|refusal| format!("alloc: {refusal:?}"))?;
    let output = execution
        .alloc(&device, output_bytes)
        .map_err(|refusal| format!("alloc: {refusal:?}"))?;
    bind_buffers(&execution, &executable, &input, &output, security)?;
    let resources =
        ExecutionResourceOwner::new(execution, backend, device, executable, input, output)
            .map_err(|error| format!("resources: {:?}", error.refusal()))?;
    let eos = model.end_of_sequence();
    let options = AdapterModelStepExecutorOptions {
        resources,
        vocabulary: sealed.vocabulary,
        declarations: declarations(seats)?,
        versions: tenta_serving::fixture::versions(),
        security,
        attestation_provider: None,
        model: Some(model),
        eos_token: Some(eos),
        model_binding: Some(sealed.binding),
        prefix_store_budget,
        observer: None,
        host_available: None,
    };
    let mut executor = AdapterModelStepExecutor::new(options)
        .map_err(|error| format!("executor: {:?}", error.refusal()))?;
    executor
        .bind_default()
        .map_err(|refusal| format!("bind_default: {refusal}"))?;
    Ok(executor)
}

fn model_path<'a>(arguments: &'a Arguments, key: &str) -> Result<&'a Path> {
    arguments
        .models
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, path)| path.as_path())
        .ok_or_else(|| format!("no --model {key}=PATH").into())
}

fn generation_for(
    spec: &RequestSpec,
    model: &AdmittedModel,
    slot: u32,
) -> Result<(Generation, String)> {
    let prepared = prepare(model, spec)?;
    println!(
        "prompt request={} model={} prompt_tokens={} rendered_bytes={}",
        spec.name,
        spec.model,
        prepared.tokens.len(),
        prepared.rendered.len()
    );
    Ok((
        Generation {
            spec: spec.clone(),
            slot: RequestSlotId::new(slot),
            prompt: prepared.tokens,
            prefilled: 0,
            decided: Vec::new(),
            eos: model.end_of_sequence(),
            eos_at: None,
            decode_seconds: 0.0,
            prefill_seconds: 0.0,
        },
        prepared.rendered,
    ))
}

/// Runs one generation to its end on one driver.
fn run_alone(
    driver: &mut dyn Driver,
    generation: &mut Generation,
    context: u64,
    chunk: usize,
) -> Result<()> {
    driver.reset(generation.slot, context)?;
    while !generation.prefill_done() {
        generation.prefill_chunk(driver, chunk)?;
    }
    while !generation.done() {
        generation.decode_one(driver)?;
    }
    Ok(())
}

/// **The prefix mode (ADR-0037).** Each request fresh on seat 0; its whole-block prompt prefix
/// parked; seat 0 released; the prefix unparked into seat 1 and only the rest prefilled; the two
/// answers compared token for token.
fn run_prefix(
    arguments: &Arguments,
    model: &Rc<AdmittedModel>,
    executor: &mut AdapterModelStepExecutor,
) -> Result<()> {
    let block = executor
        .seat_capacity()
        .map_or(0, |capacity| capacity.prefix_block_positions as usize);
    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    let (mut parks, mut unparks, mut identical) = (0_usize, 0_usize, 0_usize);
    for (index, spec) in arguments.requests.iter().enumerate() {
        let handle = index as u64 + 1;
        let (mut fresh, rendered) = generation_for(spec, model, 0)?;
        run_alone(executor, &mut fresh, arguments.context, arguments.chunk)?;
        let stem_label = format!("{}-fresh", arguments.label);
        write_outputs(
            &Arguments {
                label: stem_label,
                ..arguments.clone()
            },
            model,
            &fresh,
            &rendered,
            Driver::describe(&*executor),
        )?;
        // The prompt's whole blocks, leaving at least one token to prefill so the last chunk
        // decides the first generated token.
        let positions = (fresh.prompt.len() - 1)
            .checked_div(block)
            .map_or(0, |blocks| blocks * block);
        let parked = positions != 0
            && executor
                .park_prefix(first, positions, handle)
                .map_err(|refusal| format!("park: {refusal}"))?;
        parks += usize::from(parked);
        executor
            .release_seat(first)
            .map_err(|refusal| format!("release: {refusal}"))?;

        let (mut reused, _) = generation_for(spec, model, 1)?;
        Driver::reset(executor, second, arguments.context)?;
        let unparked = executor
            .unpark_prefix(second, handle)
            .map_err(|refusal| format!("unpark: {refusal}"))?;
        if let Some(held) = unparked {
            if held != positions {
                return Err(format!("unparked {held} positions of {positions}").into());
            }
            unparks += 1;
            reused.prefilled = held;
        }
        while !reused.prefill_done() {
            reused.prefill_chunk(executor, arguments.chunk)?;
        }
        while !reused.done() {
            reused.decode_one(executor)?;
        }
        // The backend's word for seat 1's last decode step, before the seat is released.
        let occupancy = ModelStepExecutor::last_device_occupancy(&*executor);
        println!(
            "prefix request={} block={block} prefix_positions={positions} parked={parked} \
             unparked={} prefill_s_fresh={:.2} prefill_s_reused={:.2} last_step_occupancy_ns={} \
             (diagnostic)",
            spec.name,
            unparked.unwrap_or(0),
            fresh.prefill_seconds,
            reused.prefill_seconds,
            occupancy.map_or_else(|| "unknown".to_owned(), |it| it.as_nanos().to_string())
        );
        write_outputs(
            arguments,
            model,
            &reused,
            &rendered,
            Driver::describe(&*executor),
        )?;
        report_divergence("fresh", &spec.name, &chain(&reused), &chain(&fresh));
        if chain(&reused)
            .iter()
            .map(|step| step.0)
            .eq(chain(&fresh).iter().map(|step| step.0))
        {
            identical += 1;
        }
        if parked {
            let _dropped = executor.drop_parked_prefix(handle);
        }
        executor
            .release_seat(second)
            .map_err(|refusal| format!("release: {refusal}"))?;
    }
    println!(
        "prefix budget={} parks={parks} unparks={unparks} identical={identical}/{} (diagnostic)",
        arguments.prefix_ram.unwrap_or(0),
        arguments.requests.len()
    );
    let occupancy = ModelStepExecutor::last_device_occupancy(&*executor);
    println!(
        "occupancy after_release last_step_ns={} (backend word)",
        occupancy.map_or_else(|| "unknown".to_owned(), |it| it.as_nanos().to_string())
    );
    let ledger = executor
        .placement_ledger()
        .map_err(|refusal| format!("ledger: {refusal}"))?;
    println!("ledger {ledger:?}");
    Ok(())
}

fn main() -> std::process::ExitCode {
    let mut construction = tenta_device::plugin::registry::HostedBackendConstruction::prepare();
    let mut originals: [_; 2] =
        std::array::from_fn(|_| tenta_serving::model::ModelAdmissionBody::prepare());
    let outcome = (|| -> Result<()> {
        let arguments = Arguments::parse()?;
        std::fs::create_dir_all(&arguments.out)?;
        println!(
            "plugin-two-models-real mode={:?} label={} context={} chunk={} (diagnostic)",
            arguments.mode, arguments.label, arguments.context, arguments.chunk
        );

        // ---- admission and prompts, before the card is touched --------------------------------------
        let mut admitted: Vec<(String, Rc<AdmittedModel>)> = Vec::new();
        let keys: Vec<String> = match arguments.mode {
            Mode::Pair => {
                let other = if arguments.executor == "a" { "b" } else { "a" };
                vec![arguments.executor.clone(), other.to_owned()]
            }
            Mode::Alone | Mode::Batched | Mode::Prefix => {
                let mut keys: Vec<String> = arguments
                    .requests
                    .iter()
                    .map(|request| request.model.clone())
                    .collect();
                keys.dedup();
                if keys.len() != 1 {
                    return Err("alone, batched and prefix modes run one model".into());
                }
                keys
            }
        };
        for (index, key) in keys.iter().enumerate() {
            let original = originals
                .get_mut(index)
                .ok_or("the two-model source owner is absent")?;
            let path = model_path(&arguments, key)?;
            if !AdmittedModel::admit(original, path) {
                return Err(original
                    .refusal()
                    .map_or_else(
                        || "the original admission did not complete".to_owned(),
                        |cause| cause.to_string(),
                    )
                    .into());
            }
            let model = Rc::clone(original.model().ok_or("the original model is absent")?);
            println!(
                "admitted model={key} path={} vocabulary={} declared_context={} eos={}",
                path.display(),
                model.vocabulary_size()?,
                model.declared_context()?,
                model.end_of_sequence()
            );
            admitted.push((key.clone(), model));
        }
        let model_of = |key: &str| -> Result<Rc<AdmittedModel>> {
            admitted
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, model)| Rc::clone(model))
                .ok_or_else(|| format!("model {key} is not admitted").into())
        };
        if arguments.render_only {
            for spec in &arguments.requests {
                let model = model_of(&spec.model)?;
                let (_, rendered) = generation_for(spec, &model, 0)?;
                std::fs::write(
                    arguments
                        .out
                        .join(format!("{}.prompt.rendered.txt", spec.name)),
                    rendered,
                )?;
            }
            return Ok(());
        }

        // ---- the session, the backend and the one card ----------------------------------------------
        let mut registry = tenta_device::plugin::registry::AdapterRegistry::new();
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
        let create_info = BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: 1,
            security,
        };
        let card =
            tenta_backend_amd::discovery::probe(tenta_backend_amd::discovery::Device::selected())
                .map_err(|error| format!("{error:?}"))?;
        println!("device bdf={} gpu_id={}", card.bdf, card.gpu_id);

        // **One backend and one device per resident model, all on the one card.** Each executor's
        // resource bundle owns its parents exactly once, so each model is sealed on the device its own
        // executor will run on.
        let seats: u32 = if matches!(arguments.mode, Mode::Batched | Mode::Prefix) {
            2
        } else {
            1
        };
        let mut opened = Vec::new();
        for _ in &admitted {
            let backend = execution
                .create(create_info)
                .map_err(|refusal| format!("create: {refusal:?}"))?;
            let device = execution
                .open_device(&backend, u64::from(card.gpu_id), security)
                .map_err(|refusal| format!("open_device: {refusal:?}"))?;
            opened.push((backend, device));
        }
        // One source parent over every device, published after all are open; row `i` serves the
        // model resident on device `i`.
        let devices: Vec<_> = opened.iter().map(|(_, device)| device).collect();
        let parent = source_parent::publish(&port, &devices)?;
        let mut resident = Vec::new();
        for (row, ((key, model), (backend, device))) in admitted.iter().zip(opened).enumerate() {
            let started = Instant::now();
            let loan = parent
                .issue(row)
                .map_err(|refusal| format!("loan: {refusal}"))?;
            let one = {
                let source = loan
                    .current()
                    .map_err(|refusal| format!("source: {refusal:?}"))?;
                seal(
                    &port,
                    &source,
                    &device,
                    security,
                    model,
                    seats,
                    arguments.context,
                )?
            };
            loan.settle()
                .map_err(|_| "the source operation did not settle")?;
            println!(
                "sealed model={key} vocabulary={} seats={seats} seconds={:.1}",
                one.vocabulary,
                started.elapsed().as_secs_f64()
            );
            resident.push((backend, device, one));
        }
        let mut resident = resident.into_iter();
        let mut next_executor =
            |model: &Rc<AdmittedModel>| -> Result<(AdapterModelStepExecutor, Sealed)> {
                let (backend, device, sealed) = resident.next().ok_or("no sealed model is left")?;
                let executor = build_executor(
                    execution.clone(),
                    backend,
                    device,
                    &sealed,
                    Rc::clone(model),
                    seats,
                    security,
                    arguments.prefix_ram,
                )?;
                Ok((executor, sealed))
            };

        match arguments.mode {
            Mode::Alone => {
                let (key, model) = &admitted[0];
                let (mut executor, sealed) = next_executor(model)?;
                for spec in arguments.requests.iter().filter(|spec| &spec.model == key) {
                    let (mut generation, rendered) = generation_for(spec, model, 0)?;
                    run_alone(
                        &mut executor,
                        &mut generation,
                        arguments.context,
                        arguments.chunk,
                    )?;
                    write_outputs(
                        &arguments,
                        model,
                        &generation,
                        &rendered,
                        Driver::describe(&executor),
                    )?;
                }
                std::mem::forget((executor, sealed));
            }
            Mode::Pair => {
                let (key_x, model_x) = (&admitted[0].0, Rc::clone(&admitted[0].1));
                let (key_y, model_y) = (&admitted[1].0, Rc::clone(&admitted[1].1));
                let (mut executor, sealed_x) = next_executor(&model_x)?;
                let (mut other, sealed_y) = next_executor(&model_y)?;
                println!(
                    "pair model={key_x} ({}) model={key_y} ({}) one session, one card, one executor each",
                    Driver::describe(&executor),
                    Driver::describe(&other)
                );
                let specs_x: Vec<&RequestSpec> = arguments
                    .requests
                    .iter()
                    .filter(|spec| &spec.model == key_x)
                    .collect();
                let specs_y: Vec<&RequestSpec> = arguments
                    .requests
                    .iter()
                    .filter(|spec| &spec.model == key_y)
                    .collect();
                if specs_x.len() != specs_y.len() {
                    return Err("a pair run takes one request per model per round".into());
                }
                for (spec_x, spec_y) in specs_x.into_iter().zip(specs_y) {
                    let (mut x, rendered_x) = generation_for(spec_x, &model_x, 0)?;
                    let (mut y, rendered_y) = generation_for(spec_y, &model_y, 0)?;
                    Driver::reset(&mut executor, x.slot, arguments.context)?;
                    Driver::reset(&mut other, y.slot, arguments.context)?;
                    let started = Instant::now();
                    let mut interleavings = 0_usize;
                    // Prefill chunks alternate, then decode steps alternate, one step each.
                    while !x.prefill_done() || !y.prefill_done() {
                        if !x.prefill_done() {
                            x.prefill_chunk(&mut executor, arguments.chunk)?;
                        }
                        if !y.prefill_done() {
                            y.prefill_chunk(&mut other, arguments.chunk)?;
                        }
                        interleavings += 1;
                    }
                    while !x.done() || !y.done() {
                        if !x.done() {
                            x.decode_one(&mut executor)?;
                        }
                        if !y.done() {
                            y.decode_one(&mut other)?;
                        }
                        if !x.done() && !y.done() {
                            interleavings += 1;
                        }
                    }
                    println!(
                        "round {}+{} wall_s={:.1} alternations={interleavings} (diagnostic)",
                        spec_x.name,
                        spec_y.name,
                        started.elapsed().as_secs_f64()
                    );
                    write_outputs(
                        &arguments,
                        &model_x,
                        &x,
                        &rendered_x,
                        Driver::describe(&executor),
                    )?;
                    write_outputs(
                        &arguments,
                        &model_y,
                        &y,
                        &rendered_y,
                        Driver::describe(&other),
                    )?;
                }
                std::mem::forget((executor, other, sealed_x, sealed_y));
            }
            Mode::Batched => {
                let (_, model) = &admitted[0];
                let (mut executor, sealed) = next_executor(model)?;
                if arguments.requests.len() != 2 {
                    return Err("a batched run takes exactly two requests".into());
                }
                // One at a time, each on its own seat, through single decodes.
                let mut singles = Vec::new();
                for (seat, spec) in arguments.requests.iter().enumerate() {
                    let (mut generation, _) = generation_for(spec, model, seat as u32)?;
                    run_alone(
                        &mut executor,
                        &mut generation,
                        arguments.context,
                        arguments.chunk,
                    )?;
                    println!(
                        "single request={} seat={seat} generated={} decode_tokens_per_s={:.2} (diagnostic)",
                        spec.name,
                        generation.decided.len(),
                        (generation.decided.len() - 1) as f64 / generation.decode_seconds.max(1e-9)
                    );
                    let stem = format!("{}-single", spec.name);
                    std::fs::write(
                        arguments.out.join(format!("{stem}.answer.txt")),
                        answer_text(model, &generation)?,
                    )?;
                    std::fs::write(
                        arguments.out.join(format!("{stem}.steps")),
                        steps_text(&generation),
                    )?;
                    singles.push(generation);
                }
                // Both together: each step, one batched decode, then the decodes that claim its rows.
                let mut batch = Vec::new();
                let mut rendered = Vec::new();
                for (seat, spec) in arguments.requests.iter().enumerate() {
                    let (generation, text) = generation_for(spec, model, seat as u32)?;
                    Driver::reset(&mut executor, generation.slot, arguments.context)?;
                    batch.push(generation);
                    rendered.push(text);
                }
                for generation in &mut batch {
                    while !generation.prefill_done() {
                        generation.prefill_chunk(&mut executor, arguments.chunk)?;
                    }
                }
                let started = Instant::now();
                let mut batched_steps = 0_usize;
                let mut full_batches = 0_usize;
                while batch.iter().any(|generation| !generation.done()) {
                    let steps: Vec<BatchedStep> = batch
                        .iter()
                        .filter(|generation| !generation.done())
                        .map(|generation| BatchedStep {
                            slot: generation.slot,
                            token: generation.decided.last().map_or(0, |step| step.token),
                            position: generation.position(),
                        })
                        .collect();
                    let prepared = executor
                        .decode_batched(&steps)
                        .map_err(|refusal| format!("decode_batched: {refusal}"))?;
                    if prepared != steps.len() {
                        return Err(format!(
                            "the batch prepared {prepared} of {} rows",
                            steps.len()
                        )
                        .into());
                    }
                    if steps.len() == 2 {
                        full_batches += 1;
                    }
                    batched_steps += steps.len();
                    for generation in batch.iter_mut().filter(|generation| !generation.done()) {
                        generation.decode_one(&mut executor)?;
                    }
                }
                let seconds = started.elapsed().as_secs_f64();
                println!(
                    "batched decoded_tokens={batched_steps} full_batches={full_batches} \
                 tokens_per_s={:.2} (diagnostic)",
                    batched_steps as f64 / seconds.max(1e-9)
                );
                for ((generation, single), text) in batch.iter().zip(&singles).zip(&rendered) {
                    write_outputs(
                        &arguments,
                        model,
                        generation,
                        text,
                        Driver::describe(&executor),
                    )?;
                    report_divergence(
                        "single",
                        &generation.spec.name,
                        &chain(generation),
                        &chain(single),
                    );
                }
                std::mem::forget((executor, sealed));
            }
            Mode::Prefix => {
                let (_, model) = &admitted[0];
                let (mut executor, sealed) = next_executor(model)?;
                run_prefix(&arguments, model, &mut executor)?;
                std::mem::forget((executor, sealed));
            }
        }
        std::mem::forget(port);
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
