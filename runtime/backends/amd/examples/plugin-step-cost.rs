// =============================================================================
// File: plugin-step-cost.rs
// Description: Times one real-prompt decode workload on either the direct engine or the model-bound
//              serving adapter over this backend's own ABI tables, at several seat counts, with the
//              load broken into its phases; the two paths are run as separate, interleaved processes
//              and their token chains are compared.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance \
//              --example plugin-step-cost -- --path abi \
//              --model <test models>/bench/bielik-7b-Q4_K_M.gguf --user prompt.txt \
//              --widths 1,2,4,8 --steps 300 --out out/ --label abi-t1
// =============================================================================

//! **A probe, and it says so.** ADR-0034 Stage 3, slice S1. Nothing it prints is a gate number.
//!
//! The question: what does one decode step cost through `AdapterModelStepExecutor` over the plugin
//! ABI, against the same step on the same engine called directly, and where does the difference go.
//!
//! **Two paths, one process each.** `--path direct` cuts the engine from the manifest's plan exactly
//! as `plugin::resident` does at seal (the construction `plugin-model-differential` already uses)
//! and steps it the way `tenta`'s `Session` does: `select_seat` + `decode_logits` for one row,
//! `decode_batch` + `run_output_head_batch_logits` (dense) or `decode_batch_logits` (mixed) for
//! several. `--path abi` loads the same manifest through the model group, binds a model-bound
//! `AdapterModelStepExecutor` and drives `ModelStepExecutor::decode` / `decode_batched` the way
//! the serving flow does. A 27B model cannot be resident twice on one card, so the two paths are
//! separate processes; a caller interleaves them (ABBA) and passes `--reference` to compare chains.
//!
//! **The workload.** One user turn, rendered by the model file's own chat template and encoded by its
//! own tokenizer, prefilled into each of `w` seats; then `--steps` greedy decode steps with all `w`
//! seats advancing together (one row a step at `w = 1`, one batched step at `w > 1`, as the serving
//! flow does with `--batched-decode on`). Every width starts from freshly truncated seats.
//!
//! **The refusal.** With `--reference DIR`, the chain of every seat at every width must equal the
//! chain recorded in `DIR` by the other path; the first difference ends the run with an error.
//!
//! **The load breakdown.** Admission with the manifest production overlapped
//! (`admit_and_produce`, ADR-0035), constants, the pipelined upload (the
//! producer's workers convert the weights while this thread makes the writes; the time it waited on
//! them is reported), the `write_model_chunk` calls (the plugin's own leaf hashes, placement and
//! upload) and the seal are timed separately on the ABI path; admission, production and the engine
//! cut (split into read+transcode and the rest) on the direct path. The waiting and the calls are
//! parts of the pipelined upload and are not added to `total_s`; compare the paths on `ready_s`
//! (see [`Phases`]), and the ABI path against the direct one's `ready_less_manifest_s` for the
//! direct CLI's interval.
//!
//! **The copy probe.** On the ABI path, before the executor is built, a `V × 4 × rows` allocation
//! is made through the ABI and `copy_from_host` / `copy_to_host` of one and of `max(widths)` rows
//! are timed through the same fronts the executor uses. That is the host half of a step that the
//! direct path does not pay.

mod source_parent;

use std::error::Error;
use std::fmt::Write as _;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::{Duration, Instant};
use tenta_backend_amd::kernels::chunk::{
    BatchStream, CacheExtent, KvPoolSize, NativePrefillEngine, Seat, WeightsOnCard,
};
use tenta_backend_amd::kernels::plan;
use tenta_backend_amd::kernels::schedule::ScheduleEngine;
use tenta_backend_amd::plugin::hosting;
use tenta_device::concurrency::{BatchMutationCapabilities, ExecutionConcurrencyCapabilities};
use tenta_device::isolation::ExecutionIsolationCapabilities;
use tenta_device::plugin::api::{BackendCreateInfo, BindInfoRepr};
use tenta_device::plugin::repr::{
    ArtifactRepr, ContentHashRepr, ExecutionBufferRepr, ModelShapeRepr, ModelSnapshotRepr,
    ProfileRefRepr, SecurityEnvelope, SliceRepr, WorkspacePolicyRepr,
};
use tenta_device::plugin::session::{
    AllocationFront, EventRetentionPolicy, ExecutionBufferBinding, ExecutionFront,
    ExecutionResourceOwner, ModelCall, ModelOperation, ModelPort,
};
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ResidentMetadata, ResidentMetadataContext,
    lookup_resident_profile, write_resident_tensor,
};
use tenta_executor::slot::RequestSlotId;
use tenta_serving::execute::{
    AdapterModelStepExecutor, AdapterModelStepExecutorOptions, BackendDeclarations, BatchedStep,
    ModelBinding, ModelStepExecutor,
};
use tenta_serving::model::AdmittedModel;
use tenta_serving::ports::{ChatTemplateRenderer, PromptEncoder, PromptTurn};
use tenta_serving::producer::{ManifestProducer, ProducedManifest};
use tenta_serving::template::ModelDeclaredTemplate;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The prefill chunk, as the Stage 2 real-prompt probe used.
const PREFILL_CHUNK: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PathKind {
    Direct,
    Abi,
}

struct Arguments {
    path: PathKind,
    model: PathBuf,
    user: PathBuf,
    widths: Vec<usize>,
    steps: usize,
    context: usize,
    out: PathBuf,
    label: String,
    reference: Option<PathBuf>,
}

impl Arguments {
    fn parse() -> Result<Self> {
        let mut path = None;
        let mut model = None;
        let mut user = None;
        let mut widths = vec![1, 2, 4, 8];
        let mut steps = 300;
        let mut context = 4096;
        let mut out = None;
        let mut label = None;
        let mut reference = None;
        let mut arguments = std::env::args().skip(1);
        while let Some(flag) = arguments.next() {
            let value = arguments
                .next()
                .ok_or_else(|| format!("{flag} takes a value"))?;
            match flag.as_str() {
                "--path" => {
                    path = Some(match value.as_str() {
                        "direct" => PathKind::Direct,
                        "abi" => PathKind::Abi,
                        other => return Err(format!("unknown path {other}").into()),
                    });
                }
                "--model" => model = Some(PathBuf::from(value)),
                "--user" => user = Some(PathBuf::from(value)),
                "--widths" => {
                    widths = value
                        .split(',')
                        .map(str::parse)
                        .collect::<std::result::Result<_, _>>()?;
                }
                "--steps" => steps = value.parse()?,
                "--context" => context = value.parse()?,
                "--out" => out = Some(PathBuf::from(value)),
                "--label" => label = Some(value),
                "--reference" => reference = Some(PathBuf::from(value)),
                other => return Err(format!("unknown flag {other}").into()),
            }
        }
        if widths.is_empty() || widths.contains(&0) {
            return Err("--widths names one or more positive seat counts".into());
        }
        let path = path.ok_or("--path names direct or abi")?;
        Ok(Self {
            path,
            model: model.ok_or("--model names the GGUF file")?,
            user: user.ok_or("--user names the user-turn file")?,
            widths,
            steps,
            context,
            out: out.ok_or("--out names the output directory")?,
            label: label.unwrap_or_else(|| format!("{path:?}").to_lowercase()),
            reference,
        })
    }

    fn seats(&self) -> usize {
        self.widths.iter().copied().max().unwrap_or(1)
    }
}

// ---- timing ---------------------------------------------------------------------------------------

/// Named phase durations, in the order they were first recorded, and whether each is **nested**
/// inside another (a part of it, and so not added to the total).
///
/// **Why `total_s` and `ready_s` differed** (S2b logs: ~24 s against ~19 s on the ABI path): the
/// ABI path's `write_model_chunk_calls` and `upload_waiting_for_conversion` are parts of
/// `upload_pipelined`, and the total used to add them to it a second time. `total_s` now sums the
/// top-level phases only. **`ready_s` is the comparable figure**: on both paths it is the same
/// interval, process start to an engine ready to step (admission and the prompt's encoding
/// included). On the direct path it also includes `produce_manifest`, which this example needs for
/// the plan and `tenta serve` does not, so `ready_less_manifest_s` is printed beside it as the
/// direct CLI's equivalent; the ABI path cannot drop its manifest.
#[derive(Default)]
struct Phases(Vec<(&'static str, Duration, bool)>);

impl Phases {
    fn add(&mut self, name: &'static str, spent: Duration) {
        self.record(name, spent, false);
    }

    /// Records a part of another phase: printed, never added to `total_s`.
    fn add_within(&mut self, name: &'static str, spent: Duration) {
        self.record(name, spent, true);
    }

    fn record(&mut self, name: &'static str, spent: Duration, nested: bool) {
        if let Some(entry) = self.0.iter_mut().find(|(known, _, _)| *known == name) {
            entry.1 += spent;
        } else {
            self.0.push((name, spent, nested));
        }
    }

    fn spent(&self, name: &str) -> Duration {
        self.0
            .iter()
            .find(|(known, _, _)| *known == name)
            .map_or(Duration::ZERO, |entry| entry.1)
    }

    fn time<T>(&mut self, name: &'static str, run: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let value = run();
        self.add(name, started.elapsed());
        value
    }

    fn print(&self, what: &str) {
        let total: Duration = self
            .0
            .iter()
            .filter(|(_, _, nested)| !nested)
            .map(|(_, spent, _)| *spent)
            .sum();
        let mut line = format!("load path={what} total_s={:.2}", total.as_secs_f64());
        for (name, spent, _) in &self.0 {
            let _ = write!(line, " {name}_s={:.2}", spent.as_secs_f64());
        }
        println!("{line} (diagnostic)");
    }
}

/// This process's peak resident set (`VmHWM`), in KiB, or zero where `/proc` does not say. S2d:
/// the mixed load no longer stages the arena, so the ABI path's peak should fall by about the
/// arena's size (17.7 GiB for `qwen38-27b`).
fn host_peak_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find_map(|line| line.strip_prefix("VmHWM:"))
                .and_then(|value| value.trim().trim_end_matches("kB").trim().parse().ok())
        })
        .unwrap_or(0)
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() as f64 - 1.0) * q).round() as usize]
}

// ---- the prompt -----------------------------------------------------------------------------------

fn prompt_tokens(model: &AdmittedModel, user: &std::path::Path) -> Result<Vec<u32>> {
    let template = ModelDeclaredTemplate::of(model)?;
    let text = std::fs::read_to_string(user)?;
    let rendered = template.render(&[PromptTurn::of("user", text.trim_end())])?;
    Ok(model.encoder_without_framing()?.encode(&rendered)?)
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = (0_u32, f32::NEG_INFINITY);
    for (index, value) in row.iter().enumerate() {
        if !value.is_nan() && *value > best.1 {
            best = (index as u32, *value);
        }
    }
    best.0
}

// ---- the manifest, shared by both paths -----------------------------------------------------------

#[allow(clippy::large_enum_variant)]
enum ManifestSource {
    Produced(ProducedManifest),
    Retained(Rc<tenta_serving::producer::OriginalModelProductionReady>),
}

impl ManifestSource {
    fn produced(&self) -> Result<&ProducedManifest> {
        match self {
            Self::Produced(produced) => Ok(produced),
            Self::Retained(source) => source
                .produced()
                .ok_or_else(|| "the original produced manifest is absent".into()),
        }
    }
}

struct Manifest {
    source: ManifestSource,
    metadata: ResidentMetadata,
    constants: Vec<u8>,
}

fn destination_bytes(
    model: &AdmittedModel,
    source: &tenta_execution_artifact::ResidentMetadataSource,
) -> Result<Vec<u8>> {
    let tensor = model.tensor(&source.name)?;
    let bytes = tensor.read(0, usize::try_from(source.source_byte_length)?)?;
    let mut destination = vec![0_u8; usize::try_from(source.destination_length)?];
    let written = write_resident_tensor(source, &bytes, &mut destination)?;
    if written != destination.len() {
        return Err(format!("the transcode of {} was short", source.name).into());
    }
    Ok(destination)
}

fn binding_schema() -> Result<tenta_plan::BindingSchema> {
    Ok(tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").map_err(|refusal| format!("{refusal:?}"))?,
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .map_err(|refusal| format!("{refusal:?}"))?)
}

/// The manifest, produced here unless admission already produced it (`admit_and_produce`).
fn manifest(
    model: &AdmittedModel,
    phases: &mut Phases,
    produced: Option<Rc<tenta_serving::producer::OriginalModelProductionReady>>,
) -> Result<Manifest> {
    let snapshot = model.snapshot()?;
    let schema = binding_schema()?;
    let source = match produced {
        Some(source) => ManifestSource::Retained(source),
        None => ManifestSource::Produced(phases.time("produce_manifest", || {
            ManifestProducer::produce(model, &schema)
        })?),
    };
    let produced = source.produced()?;
    let profile = lookup_resident_profile(&produced.manifest().profile)?;
    let metadata = ResidentMetadata::decode(
        produced.metadata(),
        &ResidentMetadataContext {
            profile,
            manifest: Some(produced.manifest()),
            admitted_source: &AdmittedSourceDescriptor {
                identity: snapshot.source().clone(),
                length: snapshot.source_length(),
            },
            expected_model_snapshot: snapshot.hash(),
            expected_binding_schema: &BindingSchemaExpectation {
                id: produced.manifest().binding_schema_id.clone(),
                version: produced.manifest().binding_schema_version,
                hash: produced.manifest().binding_schema_hash.clone(),
            },
        },
    )?;
    let started = Instant::now();
    let mut end = 0_u64;
    for source in &metadata.sources {
        if source.destination_span == 1 {
            end = end.max(source.destination_offset + source.destination_length);
        }
    }
    let mut constants = vec![0_u8; usize::try_from(end)?];
    for source in &metadata.sources {
        if source.destination_span == 1 {
            let bytes = destination_bytes(model, source)?;
            let at = usize::try_from(source.destination_offset)?;
            constants[at..at + bytes.len()].copy_from_slice(&bytes);
        }
    }
    phases.add("constants", started.elapsed());
    Ok(Manifest {
        source,
        metadata,
        constants,
    })
}

fn policy(seats: usize, context: usize) -> WorkspacePolicyRepr {
    WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: seats as u32,
        seats_reserved: 0,
        selected_context: context as u64,
        prefill_chunk_tokens: tenta_backend_amd::kernels::working::CHUNK_TOKENS as u64,
    }
}

// ---- one engine, however it is reached -------------------------------------------------------------

/// What the workload needs of whatever steps the model.
trait Stepper {
    fn reset(&mut self, seat: usize, context: usize) -> Result<()>;
    fn prefill(&mut self, seat: usize, tokens: &[u32], first: usize) -> Result<Vec<f32>>;
    /// One step for every `(seat, token, position)`, answering one row per step in order.
    fn step(&mut self, steps: &[(usize, u32, usize)]) -> Result<Vec<u32>>;
    /// The device time of the last step, doorbell to completion, as this path reports it: the
    /// engine's own `Duration` on the direct path, the ABI 12 `last_step_occupancy` word through
    /// the adapter (ADR-0037). Read outside the timed step.
    fn occupancy(&self) -> Option<Duration>;
}

// ---- the direct path ------------------------------------------------------------------------------

enum DirectEngine {
    Dense(Box<NativePrefillEngine>, Option<Duration>),
    Mixed(Box<ScheduleEngine>, Option<Duration>),
}

impl Stepper for DirectEngine {
    fn reset(&mut self, seat: usize, context: usize) -> Result<()> {
        let seat = Seat::admitted(seat);
        let short = match self {
            Self::Dense(engine, _) => {
                engine.truncate_sequence(seat, 0)?;
                engine.reserve_sequence(seat, context)?
            }
            Self::Mixed(engine, _) => {
                engine.truncate_sequence(seat, 0)?;
                engine.reserve_sequence(seat, context)?
            }
        };
        if let Some((wanted, room)) = short {
            return Err(
                format!("seat {}: {wanted} blocks wanted, {room} free", seat.index()).into(),
            );
        }
        Ok(())
    }

    fn prefill(&mut self, seat: usize, tokens: &[u32], first: usize) -> Result<Vec<f32>> {
        let seat = Seat::admitted(seat);
        // `LoadedModel::step_into`'s own arms: select, then a chunk that decides a token.
        let (row, _) = match self {
            Self::Dense(engine, _) => {
                engine.set_sequence(seat)?;
                engine.prefill_span(tokens, first, true)?
            }
            Self::Mixed(engine, _) => {
                engine.select_seat(seat)?;
                engine.prefill_span(tokens, first, true)?
            }
        };
        Ok(row.ok_or("the direct prefill decided no token")?)
    }

    fn step(&mut self, steps: &[(usize, u32, usize)]) -> Result<Vec<u32>> {
        // `Session::decode_logits` for one row, `Session::decode_batch_logits` for several.
        if let [(seat, token, position)] = steps {
            let seat = Seat::admitted(*seat);
            let (row, elapsed) = match self {
                Self::Dense(engine, _) => {
                    engine.set_sequence(seat)?;
                    engine.decode_logits(*token, u32::try_from(*position)?)?
                }
                Self::Mixed(engine, _) => {
                    engine.select_seat(seat)?;
                    engine.decode_logits(*token, *position)?
                }
            };
            self.record(elapsed);
            return Ok(vec![argmax(&row)]);
        }
        let tokens: Vec<u32> = steps.iter().map(|step| step.1).collect();
        let streams: Vec<BatchStream> = steps
            .iter()
            .map(|(seat, _, position)| {
                Ok(BatchStream {
                    position: u32::try_from(*position)?,
                    region: u32::try_from(*seat)?,
                })
            })
            .collect::<Result<_>>()?;
        let (rows, elapsed) = match self {
            Self::Dense(engine, _) => {
                let elapsed = engine.decode_batch(&tokens, &streams)?;
                (engine.run_output_head_batch_logits()?, elapsed)
            }
            Self::Mixed(engine, _) => engine.decode_batch_logits(&tokens, &streams)?,
        };
        self.record(elapsed);
        Ok(rows.iter().map(|row| argmax(row)).collect())
    }

    fn occupancy(&self) -> Option<Duration> {
        match self {
            Self::Dense(_, last) | Self::Mixed(_, last) => *last,
        }
    }
}

impl DirectEngine {
    /// Keeps the engine's own step time, the interval the direct path records as
    /// `device-occupancy-submit-to-completion-v1`.
    fn record(&mut self, elapsed: Duration) {
        match self {
            Self::Dense(_, last) | Self::Mixed(_, last) => *last = Some(elapsed),
        }
    }
}

fn direct(
    arguments: &Arguments,
    model: &AdmittedModel,
    phases: &mut Phases,
) -> Result<DirectEngine> {
    let manifest = manifest(model, phases, None)?;
    let placement = policy(arguments.seats(), arguments.context);
    let mut transcode = Duration::ZERO;
    let started = Instant::now();
    let metadata = &manifest.metadata;
    let mut fill = |index: u32, _offset: u64, target: &mut [u8]| -> std::io::Result<usize> {
        let begun = Instant::now();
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
        let written = write_resident_tensor(source, &bytes, target)
            .map_err(|refusal| std::io::Error::other(refusal.to_string()));
        transcode += begun.elapsed();
        written
    };
    let engine = match metadata.schedule_class {
        0 => {
            let direct_plan = plan::dense_plan(metadata, &manifest.constants)?;
            let extent = CacheExtent {
                regions: arguments.seats(),
                positions: arguments.context,
                pool: KvPoolSize::Whole,
            };
            DirectEngine::Dense(
                Box::new(plan::resident_dense_engine(
                    &direct_plan,
                    extent,
                    // A diagnostic measures the card's own memory: every weight on it, and every
                    // block of a `Whole` pool.
                    WeightsOnCard::Whole,
                    0,
                    &mut fill,
                )?),
                None,
            )
        }
        1 => {
            let direct_plan = plan::mixed_plan(metadata, &manifest.constants)?;
            DirectEngine::Mixed(
                Box::new(plan::resident_mixed_engine(
                    &direct_plan,
                    arguments.seats(),
                    arguments.context,
                    KvPoolSize::Whole,
                    WeightsOnCard::Fit,
                    placement.kv_in_host,
                    &mut fill,
                )?),
                None,
            )
        }
        other => return Err(format!("schedule class {other} has no engine").into()),
    };
    let whole = started.elapsed();
    phases.add("engine_read_transcode", transcode);
    phases.add("engine_cut_upload_rest", whole.saturating_sub(transcode));
    Ok(engine)
}

// ---- the ABI path ---------------------------------------------------------------------------------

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

/// Loads and seals one model through the typed model port, timing each phase.
#[allow(clippy::too_many_arguments)]
fn seal(
    port: &ModelPort,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    device: &tenta_device::plugin::session::DeviceFront,
    security: SecurityEnvelope,
    model: &AdmittedModel,
    produced: Option<Rc<tenta_serving::producer::OriginalModelProductionReady>>,
    arguments: &Arguments,
    phases: &mut Phases,
) -> Result<(ModelBinding, Box<dyn std::any::Any>)> {
    let manifest = manifest(model, phases, produced)?;
    let snapshot = model.snapshot()?;
    let manifest_bytes = manifest.source.produced()?.manifest().encode()?;
    let artifact_hash = ContentHashRepr::of(manifest.source.produced()?.content_address())?;
    let wire = snapshot_repr(&snapshot)?;
    let workspace_policy = policy(arguments.seats(), arguments.context);
    let pair = phases.time("begin_model_load", || -> Result<_> {
        match port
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
                        &wire,
                        &workspace_policy,
                    )
                    .map_err(|refusal| format!("begin: {refusal:?}"))?;
                prepared
                    .check_authenticated_owner()
                    .map_err(|refusal| format!("{refusal:?}"))?;
                Ok(prepared
                    .dispatch()
                    .settle_with(|result| result)
                    .map_err(|refusal| format!("begin: {refusal:?}"))?)
            }
            _ => Err("the port answered another call".into()),
        }
    })?;
    let (load, workspace) = pair.split();
    // ADR-0035: the producer's loader converts the weights on worker threads while this thread
    // makes the writes, and hashes nothing: each write carries the node over the manifest's own
    // leaves. The plugin hashes each leaf once, on its own pool, inside `write_model_chunk`.
    let mut written = Duration::ZERO;
    let begun_upload = Instant::now();
    let report = manifest
        .source
        .produced()?
        .upload(model, |chunk| -> Result<()> {
            let hash = ContentHashRepr::of(&chunk.hash)?;
            let begun = Instant::now();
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
            written += begun.elapsed();
            Ok(())
        })?;
    phases.add("upload_pipelined", begun_upload.elapsed());
    phases.add_within("upload_waiting_for_conversion", report.waited);
    phases.add_within("write_model_chunk_calls", written);
    println!(
        "load chunks={} weight_bytes={} chunk_bytes={} (diagnostic)",
        report.chunks,
        report.weight_bytes,
        tenta_serving::producer::UPLOAD_CHUNK_BYTES
    );
    let sealed = phases.time("seal_model", || -> Result<_> {
        match port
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
                Ok(prepared
                    .dispatch()
                    .settle_with(|result| result)
                    .map_err(|refusal| format!("seal: {refusal:?}"))?)
            }
            _ => Err("the port answered another call".into()),
        }
    })?;
    let binding = ModelBinding {
        model: sealed.handle(),
        workspace: workspace.handle(),
        device_incarnation: sealed.retained_owner().device_incarnation(),
    };
    Ok((
        binding,
        Box::new((load, workspace, sealed, manifest.source)),
    ))
}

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
        Duration::from_secs(1),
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

/// Times `copy_from_host` and `copy_to_host` of `rows` logits rows through the ABI fronts.
fn copy_probe(
    execution: &ExecutionFront,
    allocation: &AllocationFront,
    row_bytes: usize,
    rows: usize,
) -> Result<()> {
    let mut host = vec![0x5a_u8; row_bytes * rows];
    let mut to_device = Vec::new();
    let mut to_host = Vec::new();
    for round in 0..24 {
        let begun = Instant::now();
        let event = execution
            .copy_from_host(allocation, 0, &host)
            .map_err(|refusal| format!("copy_from_host: {refusal:?}"))?;
        execution
            .wait_event(&event, u64::MAX)
            .map_err(|refusal| format!("wait: {refusal:?}"))?;
        let from = begun.elapsed().as_secs_f64() * 1e3;
        let begun = Instant::now();
        let event = execution
            .copy_to_host(allocation, 0, &mut host)
            .map_err(|refusal| format!("copy_to_host: {refusal:?}"))?;
        execution
            .wait_event(&event, u64::MAX)
            .map_err(|refusal| format!("wait: {refusal:?}"))?;
        let back = begun.elapsed().as_secs_f64() * 1e3;
        if round >= 4 {
            to_device.push(from);
            to_host.push(back);
        }
    }
    to_device.sort_by(f64::total_cmp);
    to_host.sort_by(f64::total_cmp);
    let bytes = (row_bytes * rows) as f64;
    println!(
        "copy_probe rows={rows} bytes={} copy_from_host_ms_p50={:.3} copy_to_host_ms_p50={:.3} \
         copy_to_host_ms_p95={:.3} copy_to_host_MBps={:.1} copy_from_host_MBps={:.1} (diagnostic)",
        row_bytes * rows,
        quantile(&to_device, 0.5),
        quantile(&to_host, 0.5),
        quantile(&to_host, 0.95),
        bytes / quantile(&to_host, 0.5) / 1e3,
        bytes / quantile(&to_device, 0.5) / 1e3,
    );
    Ok(())
}

struct Adapter(AdapterModelStepExecutor);

impl Stepper for Adapter {
    fn reset(&mut self, seat: usize, context: usize) -> Result<()> {
        let slot = RequestSlotId::new(u32::try_from(seat)?);
        self.0
            .truncate_seat(slot, 0)
            .map_err(|refusal| format!("truncate: {refusal}"))?;
        if let Some((wanted, room)) = self
            .0
            .reserve_seat(slot, context)
            .map_err(|refusal| format!("reserve: {refusal}"))?
        {
            return Err(format!("seat {seat}: {wanted} blocks wanted, {room} free").into());
        }
        Ok(())
    }

    fn prefill(&mut self, seat: usize, tokens: &[u32], first: usize) -> Result<Vec<f32>> {
        let slot = RequestSlotId::new(u32::try_from(seat)?);
        Ok(
            ModelStepExecutor::prefill(&mut self.0, slot, tokens, first as u64, true)
                .map_err(|refusal| format!("prefill: {refusal}"))?
                .ok_or("the adapter prefill decided no token")?,
        )
    }

    fn step(&mut self, steps: &[(usize, u32, usize)]) -> Result<Vec<u32>> {
        let slots: Vec<(RequestSlotId, u32, u64)> = steps
            .iter()
            .map(|(seat, token, position)| {
                Ok((
                    RequestSlotId::new(u32::try_from(*seat)?),
                    *token,
                    *position as u64,
                ))
            })
            .collect::<Result<_>>()?;
        // The serving flow's shape: offer the batch, then each request's turn claims its row.
        if slots.len() > 1 {
            let offered: Vec<BatchedStep> = slots
                .iter()
                .map(|(slot, token, position)| BatchedStep {
                    slot: *slot,
                    token: *token,
                    position: *position,
                })
                .collect();
            let prepared = self
                .0
                .decode_batched(&offered)
                .map_err(|refusal| format!("decode_batched: {refusal}"))?;
            if prepared != offered.len() {
                return Err(format!("the batch prepared {prepared} of {}", offered.len()).into());
            }
        }
        let mut next = Vec::with_capacity(slots.len());
        for (slot, token, position) in slots {
            let row = ModelStepExecutor::decode(&mut self.0, slot, token, position)
                .map_err(|refusal| format!("decode: {refusal}"))?;
            next.push(argmax(&row));
        }
        Ok(next)
    }
    fn occupancy(&self) -> Option<Duration> {
        ModelStepExecutor::last_device_occupancy(&self.0)
    }
}

fn abi(
    arguments: &Arguments,
    model: Rc<AdmittedModel>,
    produced: Option<Rc<tenta_serving::producer::OriginalModelProductionReady>>,
    phases: &mut Phases,
    construction: &mut tenta_device::plugin::registry::HostedBackendConstruction,
) -> Result<(Adapter, Box<dyn std::any::Any>)> {
    let seats = u32::try_from(arguments.seats())?;
    let mut registry = tenta_device::plugin::registry::AdapterRegistry::new();
    let retention =
        EventRetentionPolicy::new(NonZeroUsize::new(1 << 20).ok_or("a nonzero event allowance")?);
    hosting::hosted(&mut registry, retention, construction);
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
    let card =
        tenta_backend_amd::discovery::probe(tenta_backend_amd::discovery::Device::selected())
            .map_err(|error| format!("{error:?}"))?;
    println!("device bdf={} gpu_id={}", card.bdf, card.gpu_id);
    let backend = execution
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: 1,
            security,
        })
        .map_err(|refusal| format!("create: {refusal:?}"))?;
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
    let (binding, keep) = seal(
        &port, &source, &device, security, &model, produced, arguments, phases,
    )?;
    loan.settle()
        .map_err(|_| "the source operation did not settle")?;
    let vocabulary = model.vocabulary_size()?;
    let row_bytes = vocabulary as usize * 4;

    let probe = execution
        .alloc(&device, (row_bytes * arguments.seats()) as u64)
        .map_err(|refusal| format!("alloc: {refusal:?}"))?;
    copy_probe(&execution, &probe, row_bytes, 1)?;
    copy_probe(&execution, &probe, row_bytes, arguments.seats())?;

    let executable = execution
        .compile_region(&device, &ArtifactRepr::NULL)
        .map_err(|refusal| format!("compile_region: {refusal:?}"))?;
    let input = execution
        .alloc(&device, 64 * 1024)
        .map_err(|refusal| format!("alloc: {refusal:?}"))?;
    let output = execution
        .alloc(&device, u64::from(vocabulary) * 4 * u64::from(seats))
        .map_err(|refusal| format!("alloc: {refusal:?}"))?;
    let input_binding = ExecutionBufferBinding::new(
        &input,
        0,
        input.bytes(),
        0,
        ExecutionBufferRepr::ACCESS_READ,
    )
    .map_err(|refusal| format!("{refusal:?}"))?;
    let output_binding = ExecutionBufferBinding::new(
        &output,
        0,
        output.bytes(),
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
    let resources = ExecutionResourceOwner::new(
        execution.clone(),
        backend,
        device,
        executable,
        input,
        output,
    )
    .map_err(|error| format!("resources: {:?}", error.refusal()))?;
    let eos = model.end_of_sequence();
    let mut executor = AdapterModelStepExecutor::new(AdapterModelStepExecutorOptions {
        resources,
        vocabulary,
        declarations: declarations(seats)?,
        versions: tenta_serving::fixture::versions(),
        security,
        attestation_provider: None,
        model: Some(model),
        eos_token: Some(eos),
        model_binding: Some(binding),
        prefix_store_budget: None,
        observer: None,
        host_available: None,
    })
    .map_err(|error| format!("executor: {:?}", error.refusal()))?;
    executor
        .bind_default()
        .map_err(|refusal| format!("bind_default: {refusal}"))?;
    Ok((Adapter(executor), Box::new((keep, probe, port, registry))))
}

// ---- the workload ---------------------------------------------------------------------------------

/// This process's resident set, in kibibytes, read off `/proc/self/status`; zero if unreadable.
fn resident_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find_map(|line| line.strip_prefix("VmRSS:"))
                .and_then(|value| value.trim().trim_end_matches("kB").trim().parse().ok())
        })
        .unwrap_or(0)
}

/// How many steps apart the resident set is sampled, outside the timed step.
const RSS_EVERY: usize = 250;

fn run(
    arguments: &Arguments,
    stepper: &mut dyn Stepper,
    prompt: &[u32],
) -> Result<(String, String, String)> {
    let mut chains = String::new();
    let mut per_step = String::new();
    let mut rss = String::new();
    for &width in &arguments.widths {
        let mut next = Vec::with_capacity(width);
        let prefill_started = Instant::now();
        for seat in 0..width {
            stepper.reset(seat, arguments.context)?;
            let mut first = 0;
            let mut row = Vec::new();
            while first < prompt.len() {
                let end = (first + PREFILL_CHUNK).min(prompt.len());
                row = stepper.prefill(seat, &prompt[first..end], first)?;
                first = end;
            }
            next.push(argmax(&row));
        }
        let prefill_s = prefill_started.elapsed().as_secs_f64();
        let mut decided: Vec<Vec<u32>> = next.iter().map(|token| vec![*token]).collect();
        let mut durations = Vec::with_capacity(arguments.steps);
        let mut occupancies = Vec::with_capacity(arguments.steps);
        let decode_started = Instant::now();
        for index in 0..arguments.steps {
            let steps: Vec<(usize, u32, usize)> = (0..width)
                .map(|seat| (seat, next[seat], prompt.len() + index))
                .collect();
            let begun = Instant::now();
            next = stepper.step(&steps)?;
            let spent = begun.elapsed().as_secs_f64();
            durations.push(spent);
            // Outside the timed step: the ABI path's word is one more call.
            let occupied = stepper.occupancy().map(|device| device.as_secs_f64());
            if let Some(device) = occupied {
                occupancies.push(device);
            }
            let _ = writeln!(
                per_step,
                "{width}\t{index}\t{:.6}\t{}",
                spent,
                occupied.map_or_else(|| "unknown".to_owned(), |device| format!("{device:.6}"))
            );
            if index % RSS_EVERY == 0 || index + 1 == arguments.steps {
                let _ = writeln!(rss, "{width}\t{index}\t{}", resident_kib());
            }
            for (seat, token) in next.iter().enumerate() {
                decided[seat].push(*token);
            }
        }
        let decode_s = decode_started.elapsed().as_secs_f64();
        let mut sorted = durations.clone();
        sorted.sort_by(f64::total_cmp);
        occupancies.sort_by(f64::total_cmp);
        let occupancy_p50 = if occupancies.is_empty() {
            "unknown".to_owned()
        } else {
            format!("{:.3}", quantile(&occupancies, 0.5) * 1e3)
        };
        println!(
            "width={width} path={:?} prompt_tokens={} steps={} prefill_s={prefill_s:.2} \
             decode_s={decode_s:.3} tokens_per_s={:.2} step_ms_p50={:.3} step_ms_p95={:.3} \
             step_ms_min={:.3} occupancy_ms_p50={occupancy_p50} occupancy_known={} (diagnostic)",
            arguments.path,
            prompt.len(),
            arguments.steps,
            (width * arguments.steps) as f64 / decode_s,
            quantile(&sorted, 0.5) * 1e3,
            quantile(&sorted, 0.95) * 1e3,
            quantile(&sorted, 0.0) * 1e3,
            occupancies.len(),
        );
        for (seat, chain) in decided.iter().enumerate() {
            let words: Vec<String> = chain.iter().map(u32::to_string).collect();
            let _ = writeln!(chains, "{width} {seat} {}", words.join(" "));
        }
    }
    Ok((chains, per_step, rss))
}

fn compare(reference: &std::path::Path, ours: &str) -> Result<()> {
    let theirs = std::fs::read_to_string(reference)?;
    for (index, (a, b)) in ours.lines().zip(theirs.lines()).enumerate() {
        if a != b {
            let (x, y): (Vec<&str>, Vec<&str>) = (a.split(' ').collect(), b.split(' ').collect());
            let at = x.iter().zip(&y).position(|(p, q)| p != q).unwrap_or(0);
            return Err(format!(
                "chain line {index} ({}) differs from {} at word {at}: {} vs {}",
                x.iter().take(2).copied().collect::<Vec<_>>().join(" "),
                reference.display(),
                x.get(at).unwrap_or(&"-"),
                y.get(at).unwrap_or(&"-"),
            )
            .into());
        }
    }
    if ours.lines().count() != theirs.lines().count() {
        return Err("the chains hold a different number of lines".into());
    }
    println!("compare against={} identical", reference.display());
    Ok(())
}

fn main() -> std::process::ExitCode {
    let mut construction = tenta_device::plugin::registry::HostedBackendConstruction::prepare();
    let mut original = Some(tenta_serving::producer::OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Declared,
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::AMD_REALIZATION_ID,
            tenta_serving::producer::WeightBridges::NONE,
        ),
    ));
    let mut pending_ready = None;
    let mut ready = None;
    let outcome = (|| -> Result<()> {
        let arguments = Arguments::parse()?;
        std::fs::create_dir_all(&arguments.out)?;
        println!(
            "plugin-step-cost path={:?} model={} widths={:?} steps={} context={} label={} (diagnostic)",
            arguments.path,
            arguments.model.display(),
            arguments.widths,
            arguments.steps,
            arguments.context,
            arguments.label
        );
        let process_started = Instant::now();
        let mut phases = Phases::default();
        // The ABI path admits and produces in one call, with the producer's pass overlapping the
        // admission hash (ADR-0035); the direct path needs only the admission for its own load.
        let (model, produced) = match arguments.path {
            PathKind::Direct => {
                let original = original
                    .as_mut()
                    .ok_or("the original source body is absent")?;
                if !phases.time("admit", || {
                    AdmittedModel::admit(original.admission_mut(), &arguments.model)
                }) {
                    return Err(original
                        .refusal()
                        .map_or_else(
                            || "the original admission did not complete".to_owned(),
                            |cause| cause.to_string(),
                        )
                        .into());
                }
                (
                    Rc::clone(original.model().ok_or("the original model is absent")?),
                    None,
                )
            }
            PathKind::Abi => {
                let schema = binding_schema()?;
                let source = original
                    .as_mut()
                    .ok_or("the original source body is absent")?;
                if !phases.time("admit_and_produce", || {
                    ManifestProducer::admit_and_produce(source, &arguments.model, &schema)
                }) {
                    return Err(source
                        .refusal()
                        .map_or_else(
                            || "the original production did not complete".to_owned(),
                            |cause| cause.to_string(),
                        )
                        .into());
                }
                let source = original
                    .take()
                    .ok_or("the original source body is absent")?;
                pending_ready = match source.into_ready() {
                    Ok(source) => Some(source),
                    Err(source) => {
                        original = Some(source);
                        return Err("the whole original source did not complete".into());
                    }
                };
                let source = pending_ready
                    .take()
                    .ok_or("the original ready source is absent")?;
                ready = Some(Rc::new(source));
                let source = ready
                    .as_ref()
                    .ok_or("the retained original ready source is absent")?;
                let model = Rc::clone(source.model().ok_or("the original model is absent")?);
                println!(
                    "producer_pass={:?}",
                    source
                        .pass()
                        .ok_or("the original producer pass is absent")?
                );
                (model, Some(Rc::clone(source)))
            }
        };
        let prompt = prompt_tokens(&model, &arguments.user)?;
        println!(
            "prompt tokens={} vocabulary={}",
            prompt.len(),
            model.vocabulary_size()?
        );
        let (chains, per_step, rss) = match arguments.path {
            PathKind::Direct => {
                let mut engine = direct(&arguments, &model, &mut phases)?;
                phases.print("direct");
                let ready = process_started.elapsed();
                println!(
                    "ready_s={:.2} ready_less_manifest_s={:.2} host_peak_kib={} (diagnostic)",
                    ready.as_secs_f64(),
                    ready
                        .saturating_sub(phases.spent("produce_manifest"))
                        .as_secs_f64(),
                    host_peak_kib()
                );
                run(&arguments, &mut engine, &prompt)?
            }
            PathKind::Abi => {
                let (mut adapter, keep) = abi(
                    &arguments,
                    Rc::clone(&model),
                    produced,
                    &mut phases,
                    &mut construction,
                )?;
                phases.print("abi");
                println!(
                    "ready_s={:.2} host_peak_kib={} (diagnostic)",
                    process_started.elapsed().as_secs_f64(),
                    host_peak_kib()
                );
                let answer = run(&arguments, &mut adapter, &prompt)?;
                std::mem::forget((adapter, keep));
                answer
            }
        };
        std::fs::write(
            arguments.out.join(format!("{}.tokens", arguments.label)),
            &chains,
        )?;
        std::fs::write(
            arguments.out.join(format!("{}.steps.tsv", arguments.label)),
            &per_step,
        )?;
        std::fs::write(
            arguments.out.join(format!("{}.rss.tsv", arguments.label)),
            &rss,
        )?;
        if let Some(reference) = &arguments.reference {
            compare(reference, &chains)?;
        }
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
