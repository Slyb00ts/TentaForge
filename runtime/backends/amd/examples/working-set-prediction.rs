// =============================================================================
// File: working-set-prediction.rs
// Description: ADR-0039's on-card witness. Before a model is loaded, asks this backend through the
//              plugin ABI (ABI 14 group 18) for the working set its engine will open; loads the
//              model through the same ABI; reads the placement ledger; and compares the prediction
//              with the ledger's `working`, to the byte. Also runs conformance check 24's classifier
//              against this backend's own placement report on the card.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance \
//              --example working-set-prediction -- \
//              <test models>/bench/qwen38-27b-Q4_K_M.gguf 2 4096
// =============================================================================

//! **A witness, and it says so.** One model, one process: the card's ledger is one per card per
//! process, so a second model in the same process would be counted into the first one's `working`
//! (which is what the S7 report read as a 6.50 GiB working set). Run once per model, seat count and
//! window; it exits non-zero when the prediction and the ledger differ, or when check 24 does not
//! hold for this backend's report.

mod source_parent;

use std::error::Error;
use std::num::NonZeroUsize;
use tenta_backend_amd::plugin::hosting;
use tenta_device::plugin::CurrentSourceOperation;
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::conformance::{
    CheckOutcome, conformance_shape, placement_capabilities_follow_declaration,
};
use tenta_device::plugin::repr::{
    ContentHashRepr, KvBlockBytesRepr, ModelShapeRepr, ModelSnapshotRepr, ProfileRefRepr,
    SecurityEnvelope, WorkspacePolicyRepr,
};
use tenta_device::plugin::session::{
    DeviceFront, EventRetentionPolicy, ModelCall, ModelOperation, ModelPort,
};
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_executor::slot::RequestSlotId;
use tenta_serving::execute::ModelBinding;
use tenta_serving::model::AdmittedModel;
use tenta_serving::producer::ManifestProducer;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn shape_repr(model: &AdmittedModel) -> Result<(ModelSnapshotRepr, ModelShapeRepr)> {
    let snapshot = model.snapshot()?;
    let shape = snapshot.shape();
    let recurrence = shape.recurrence;
    let shape_wire = ModelShapeRepr {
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
    };
    let snapshot_wire = ModelSnapshotRepr {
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
        shape: shape_wire,
        pinned_model_hash: ContentHashRepr::of(snapshot.model_pin())?,
        pinned_processors_hash: ContentHashRepr::of(snapshot.processors_pin())?,
        pinned_configuration_hash: ContentHashRepr::of(snapshot.configuration_pin())?,
        snapshot_hash: ContentHashRepr::of(snapshot.hash())?,
    };
    Ok((snapshot_wire, shape_wire))
}

/// Admits, produces, loads and seals one model through the typed model port, the pool cut for
/// every block of every seat (a pool fitted to free memory does not change the working set, and a
/// whole one does not depend on what else the card holds).
#[allow(clippy::too_many_arguments)]
fn seal(
    port: &ModelPort,
    source: &CurrentSourceOperation<'_, ()>,
    device: &DeviceFront,
    security: SecurityEnvelope,
    model: &AdmittedModel,
    snapshot_wire: &ModelSnapshotRepr,
    seats: u32,
    context: u64,
) -> Result<(ModelBinding, Box<dyn std::any::Any>)> {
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
                    snapshot_wire,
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
    Ok((binding, Box::new((load, workspace, sealed))))
}

fn main() -> std::process::ExitCode {
    let mut construction = tenta_device::plugin::registry::HostedBackendConstruction::prepare();
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    let outcome = (|| -> Result<()> {
        let mut arguments = std::env::args().skip(1);
        let path = arguments
            .next()
            .ok_or("usage: working-set-prediction MODEL SEATS POSITIONS")?;
        let seats: u32 = arguments.next().ok_or("SEATS")?.parse()?;
        let positions: u64 = arguments.next().ok_or("POSITIONS")?.parse()?;
        if !AdmittedModel::admit(&mut original, std::path::Path::new(&path)) {
            return Err(original
                .refusal()
                .map_or_else(
                    || "the original admission did not complete".to_owned(),
                    |cause| cause.to_string(),
                )
                .into());
        }
        let model = original.model().ok_or("the original model is absent")?;
        let (snapshot_wire, shape_wire) = shape_repr(model)?;

        let mut registry = tenta_device::plugin::registry::AdapterRegistry::new();
        let retention = EventRetentionPolicy::new(
            NonZeroUsize::new(1 << 16).ok_or("a nonzero event allowance")?,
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
        let device = execution
            .open_device(&backend, u64::from(card.gpu_id), security)
            .map_err(|refusal| format!("open_device: {refusal:?}"))?;
        println!("device bdf={} gpu_id={}", card.bdf, card.gpu_id);

        // ---- check 24's rule, on this backend's report on the card ---------------------------------
        let idle = execution.placement_capabilities(&device);
        let held = 1_u64 << 20;
        let allocation = execution
            .alloc(&device, held)
            .map_err(|refusal| format!("alloc: {refusal:?}"))?;
        let while_held = execution.placement_capabilities(&device);
        execution
            .free(&allocation)
            .map_err(|refusal| format!("free: {refusal:?}"))?;
        let small = conformance_shape();
        let fp16 = KvBlockBytesRepr::ENCODING_FP16;
        let sized = [
            execution
                .kv_block_bytes(&device, &small, fp16, fp16)
                .map(|_| ()),
            execution
                .working_set(&device, &small, 1, 256, 256)
                .map(|_| ()),
        ];
        let malformed = execution.kv_block_bytes(&device, &small, 0, 0).map(|_| ());
        let check_24 = placement_capabilities_follow_declaration(
            true,
            &idle,
            Some((held, &while_held)),
            &sized,
            &malformed,
            execution.terminally_fenced(),
        );
        let figures = idle.map_err(|refusal| format!("capabilities: {refusal:?}"))?;
        println!(
            "placement tiers={} device_free={} device_total={} host_free={} host_total={} \
         granule={} alignment={} headroom={} block_positions={} check_24={check_24}",
            figures.tier_count,
            figures.device_free,
            figures.device_total,
            figures.host_free,
            figures.host_total,
            figures.allocation_granule,
            figures.alignment,
            figures.driver_headroom,
            figures.block_positions,
        );

        // ---- the prediction, before anything is loaded -----------------------------------------------
        let predicted = execution
            .working_set(&device, &shape_wire, u64::from(seats), positions, 256)
            .map_err(|refusal| format!("working_set: {refusal:?}"))?;
        let blocks = execution
            .kv_block_bytes(&device, &shape_wire, fp16, fp16)
            .map_err(|refusal| format!("kv_block_bytes: {refusal:?}"))?;
        println!(
            "predicted model={path} seats={seats} positions={positions} allocations={} bytes={} \
         budgeted={} cache_layers={} key_bytes_per_block={} value_bytes_per_block={} \
         key_slack={} value_slack={}",
            predicted.allocations,
            predicted.bytes,
            predicted.budgeted,
            blocks.cache_layers,
            blocks.key_bytes_per_block,
            blocks.value_bytes_per_block,
            blocks.key_slack_bytes,
            blocks.value_slack_bytes,
        );

        // ---- the load, and the ledger ----------------------------------------------------------------
        let parent = source_parent::publish(&port, &[&device])?;
        let loan = parent
            .issue(0)
            .map_err(|refusal| format!("loan: {refusal}"))?;
        let source = loan
            .current()
            .map_err(|refusal| format!("source: {refusal:?}"))?;
        let (binding, _keep) = seal(
            &port,
            &source,
            &device,
            security,
            model,
            &snapshot_wire,
            seats,
            positions,
        )?;
        loan.settle()
            .map_err(|_| "the source operation did not settle")?;
        let ledger = execution
            .get_placement_ledger(&binding.seat_context(security, RequestSlotId::new(0)))
            .map_err(|refusal| format!("ledger: {refusal:?}"))?;
        let equal = ledger.working == predicted.bytes;
        println!(
            "ledger model={path} seats={seats} positions={positions} working={} weights_on_card={} \
         cache_on_card={} on_card_total={} predicted={} equal={equal}",
            ledger.working,
            ledger.weights_on_card,
            ledger.cache_on_card,
            ledger.on_card_total,
            predicted.bytes,
        );
        if !equal || check_24 != CheckOutcome::Held {
            return Err(format!(
                "the prediction {} is not the ledger's working {}, or check 24 did not hold \
             ({check_24})",
                predicted.bytes, ledger.working
            )
            .into());
        }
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
