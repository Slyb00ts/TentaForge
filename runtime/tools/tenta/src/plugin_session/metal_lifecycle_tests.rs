// =============================================================================
// File: metal_lifecycle_tests.rs
// Description: Exercises real Metal model loading, source-operation loans and ordered typed cleanup through the CLI host.
// Example: TENTA_METAL_LIFECYCLE_MODEL=/path/model.gguf cargo test -p tenta --features apple-gpu metal_cli_encoder_loans -- --ignored --nocapture
// =============================================================================

use super::*;
use tenta_serving::execute::ModelStepExecutor;
use tenta_serving::placement::{KvPoolSize, WeightsOnCard};
use tenta_serving::ports::EncoderModel;

fn operation_context(operation: &SourceOperation<'_>) -> [u64; 6] {
    let context = operation.context();
    [
        context.endpoint_id,
        context.parent_incarnation,
        context.row_id,
        context.row_incarnation,
        context.transport_incarnation,
        context.operation_nonce,
    ]
}

#[allow(clippy::too_many_lines)]
fn loaded_flow(
    arguments: &crate::Arguments,
    opening: &mut OriginalPluginHostOpening,
    sources: &OriginalCommandSources,
    encoder: bool,
    negative: bool,
    retired: bool,
) -> io::Result<()> {
    let host = PluginHost::opened_on(opening, crate::backend::Backend::AppleGpu)?;
    host.admit_model_roads()?;
    let declared = &arguments.models[0];
    let source = sources.original(0, declared)?;
    let prepared = source.prepare_original(&declared.path)?;
    host.publish_sources(sources)?;
    {
        let published = host.sources.borrow();
        let (_, device) = published
            .as_ref()
            .and_then(|published| published.opened.first())
            .and_then(Option::as_ref)
            .expect("the actual published source row retains its opened device");
        let (manifest, hash) = prepared.manifest();
        let reports = host.read_placement(
            device,
            &[(
                declared.name.as_str(),
                prepared.shape(),
                1,
                256,
                manifest,
                hash,
                prepared.metadata(),
            )],
            crate::backend::declared_cache_encodings(crate::backend::Backend::AppleGpu)?,
        )?;
        let (blocks, working) = reports.models[0];
        eprintln!(
            "real Metal CLI before_Begin actual_row=0 device_free={} granule={} headroom={} working_bytes={} working_budgeted={} working_allocations={} kv_layers={} key_block={} value_block={}",
            reports.capabilities.device_free,
            reports.capabilities.allocation_granule,
            reports.capabilities.driver_headroom,
            working.bytes,
            working.budgeted,
            working.allocations,
            blocks.cache_layers,
            blocks.key_bytes_per_block,
            blocks.value_bytes_per_block,
        );
    }
    let plan = WorkspacePlan {
        seats: 1,
        context: 256,
        pool: KvPoolSize::Positions(256),
        weights_on_card: WeightsOnCard::Whole,
        kv_in_host: 0,
        tiers: None,
        prefill_chunk: crate::serve::chunk_tokens_per_prefill_chunk(),
        span: None,
    };
    let session = host.seal(source, &plan)?;
    let parent = Rc::clone(&session.source_parent);
    let row = session.source_row;
    let mut observations = Vec::new();
    for _ in 0..2 {
        let replay = sourced(&parent, row, "the real Seal replay", |operation| {
            observations.push(operation_context(operation));
            seal(
                &session.port,
                operation,
                &session.sealed._load,
                &session.sealed.workspace,
            )
        })?;
        assert_eq!(replay.handle(), session.sealed.front.handle());
    }
    assert!(observations.iter().all(|context| context[5] > 0));
    assert_ne!(observations[0][5], observations[1][5]);
    assert_eq!(observations[0][..5], observations[1][..5]);
    if negative {
        let before = session.placement_ledger()?;
        let (wrong, _) = parent
            .with_operation(1, |operation| -> PluginResult<()> {
                assert_ne!(operation_context(operation)[..5], observations[0][..5]);
                let call = session.port.try_begin_call(ModelOperation::SealModel)?;
                let ModelCall::SealModel(call) = call else {
                    panic!("the port answered another seal operation");
                };
                let mut prepared = call.prepare(
                    operation,
                    SECURITY,
                    &session.sealed._load,
                    &session.sealed.workspace,
                )?;
                prepared.check_authenticated_owner()?;
                prepared.dispatch().settle_with(|answer| answer).map(|_| ())
            })
            .map_err(|refusal| refused("the other actual source row", &refusal))?;
        let refused = wrong.expect_err("the other actual source row cannot name this load");
        assert!(matches!(
            refused,
            tenta_serving::plugin::PluginRefusal::MalformedBuffer {
                function: tenta_serving::plugin::GroupFunction::SealModel,
            }
        ));
        let after = session.placement_ledger()?;
        assert_eq!(
            (
                after.on_card_total,
                after.weights,
                after.cache,
                after.working
            ),
            (
                before.on_card_total,
                before.weights,
                before.cache,
                before.working
            )
        );
        assert_eq!(
            parent.with_operation(row, |_| ()),
            Err(tenta_serving::plugin::SourceOperationRefusal::Row(
                tenta_serving::plugin::SourceRowCause::Registration,
            ))
        );
        eprintln!(
            "real Metal CLI wrong_actual_row typed_reason={refused:?} owned_backing_unchanged={} following_original_loan=Registration retained_fenced_parent=no_cleanup_authority",
            after.on_card_total
        );
        return Ok(());
    }
    assert_eq!(session.workspace_window()?, 256);
    let model = session.model_handle()?;
    let versions = model
        .pinned_versions(256)
        .map_err(crate::serve::refusal_as_io)?;
    let mut retirement =
        Retirement::over(session.execution.clone(), session.backend, session.device);
    let mut executor = PluginSession::build_executor(
        &mut retirement,
        &session.execution,
        BuildInputs {
            binding: session.sealed.binding,
            declarations: crate::serve::declarations_for(1)?,
            versions: versions.clone(),
            attestation: None,
            model: Some(model),
            vocabulary: session.vocabulary,
            seats: session.seats,
            output_rows: logits_rows_in_flight(
                crate::backend::Backend::AppleGpu,
                session.vocabulary,
                session.seats,
            ),
            prefix_store_budget: None,
            snapshot_budget: None,
            observer: None,
        },
    )?;
    if encoder {
        let retained = Rc::new(std::cell::RefCell::new(executor));
        {
            let mut model = tenta_serving::encoder_model::ExecutorEncoderModel::pooling(
                retained.clone(),
                RequestSlotId::new(0),
                prepared.shape().hidden as usize,
                versions,
            );
            let hidden = model
                .encode_and_pool(&[1, 2, 3])
                .map_err(crate::serve::refusal_as_io)?;
            assert_eq!(hidden.len(), prepared.shape().hidden as usize);
            assert!(hidden.iter().all(|value| value.is_finite()));
        }
        executor = Rc::try_unwrap(retained)
            .map_err(|_| io::Error::other("the encoder retained its executor"))?
            .into_inner();
    } else {
        let logits = executor
            .decode(RequestSlotId::new(0), 1, 0)
            .map_err(crate::serve::refusal_as_io)?;
        assert_eq!(logits.len(), session.vocabulary as usize);
        assert!(logits.iter().all(|value| value.is_finite()));
    }
    assert!(release_the_workspace(
        &session.port,
        (&parent, row),
        &session.sealed.workspace
    ));
    assert!(release_the_model(
        &session.port,
        (&parent, row),
        &session.sealed.front
    ));
    parent
        .retire_row(row)
        .map_err(|refusal| refused("retiring the released source row", &refusal))?;
    let owner = executor.into_resource_owner();
    if retired {
        let (answer, _) = parent
            .with_operation(row, |operation| -> PluginResult<()> {
                assert_eq!(operation_context(operation)[..5], observations[0][..5]);
                assert!(operation.context().operation_nonce > observations[1][5]);
                let call = session
                    .port
                    .try_begin_call(ModelOperation::GetModelLoadCapability)?;
                let ModelCall::GetModelLoadCapability(call) = call else {
                    panic!("the port answered another capability operation");
                };
                let mut prepared_call = call.prepare(
                    operation,
                    SECURITY,
                    owner.device(),
                    prepared.artifact.snapshot.profile,
                )?;
                prepared_call.check_authenticated_owner()?;
                prepared_call
                    .dispatch()
                    .settle_with(|answer| answer)
                    .map(|_| ())
            })
            .map_err(|refusal| refused("the retired row's actual model capability", &refusal))?;
        let refusal = answer.expect_err("a retired row has no retained original expected session");
        assert!(matches!(
            refusal,
            tenta_serving::plugin::PluginRefusal::MalformedBuffer {
                function: tenta_serving::plugin::GroupFunction::GetModelLoadCapability,
            }
        ));
        assert_eq!(
            parent.with_operation(row, |_| ()),
            Err(tenta_serving::plugin::SourceOperationRefusal::Row(
                tenta_serving::plugin::SourceRowCause::Registration,
            ))
        );
        eprintln!(
            "real Metal CLI retired_row typed_reason={refusal:?} live_original_device=true original_expected_session=retired following_original_loan=Registration retained_fenced_parent=no_cleanup_authority"
        );
        return Ok(());
    }
    owner
        .close()
        .map_err(|retained| refused("the complete typed execution cleanup", retained.refusal()))?;
    eprintln!(
        "real Metal CLI lifecycle encoder={encoder} fresh_positive_nonces={:?} immutable_affiliation={:?} live_seal_replay=identical typed_workspace_model_release=OK executable_allocations_device_backend_close=OK operation_loan_settlement=OK",
        observations
            .iter()
            .map(|context| context[5])
            .collect::<Vec<_>>(),
        &observations[0][..5],
    );
    Ok(())
}

fn original_flow(variable: &str, encoder: bool, negative: bool, retired: bool) {
    let path = std::env::var(variable)
        .unwrap_or_else(|_| panic!("{variable} names the pinned real model"));
    let mut words = vec![
        "serve".to_owned(),
        "--backend".to_owned(),
        "apple-gpu".to_owned(),
        "--model".to_owned(),
        format!("actual={path}"),
        "--positions".to_owned(),
        "256".to_owned(),
        "--framing".to_owned(),
        "as-model-declares".to_owned(),
    ];
    if negative {
        words.extend(["--model".to_owned(), format!("other={path}")]);
    }
    let mut original = crate::original_host::OriginalCommandStartup::prepare();
    original.observe_original();
    original.parse_original(|body| {
        *body = Some(crate::original_parser::OriginalParserPartial::holding(
            words.into_iter(),
        ));
        body.as_mut()
            .expect("the actual parser construction")
            .parse_original();
    });
    assert!(original.parser_completed(), "{:?}", original.io_error());
    assert!(
        original.resolve_original_window(),
        "{:?}",
        original.io_error()
    );
    assert!(
        original.dispatch_original(|arguments, opening, sources| loaded_flow(
            arguments, opening, sources, encoder, negative, retired
        )),
        "{:?}",
        original.io_error(),
    );
}

#[test]
#[ignore = "requires the M4 and a pinned Qwen3/Jina model in TENTA_METAL_LIFECYCLE_MODEL"]
fn metal_cli_encoder_loans_replay_and_close_the_real_model() {
    original_flow("TENTA_METAL_LIFECYCLE_MODEL", true, false, false);
}

#[test]
#[ignore = "requires the M4 and a pinned verified decoder in TENTA_METAL_DECODER_LIFECYCLE_MODEL"]
fn metal_cli_decoder_loans_replay_and_close_the_real_model() {
    original_flow("TENTA_METAL_DECODER_LIFECYCLE_MODEL", false, false, false);
}

#[test]
#[ignore = "requires the M4, a pinned Qwen3/Jina file and a separate filtered test process because the genuine wrong row fences its original parent"]
fn metal_cli_wrong_original_row_refuses_and_retains_the_source_fence() {
    original_flow("TENTA_METAL_LIFECYCLE_MODEL", true, true, false);
}

#[test]
#[ignore = "requires the M4, a pinned Qwen3/Jina file and a separate filtered test process because retired-row model authorization fences its original parent"]
fn metal_cli_retired_row_cannot_authorize_a_model_capability() {
    original_flow("TENTA_METAL_LIFECYCLE_MODEL", true, false, true);
}
