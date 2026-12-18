// =============================================================================
// File: voxcpm2_road.rs
// Description: The road a VoxCPM2 GGUF takes: `tenta serve --model voxcpm2=<gguf>` answers /v1/audio/speech with a WAVE file or raw PCM and `tenta run --model <gguf> --speech <text> --out <file>` speaks once, over the one resident load path and group 51 (ADR-0071).
// Example: tenta serve --backend apple-gpu --model voxcpm2=voxcpm2-q8_0.gguf
// =============================================================================

//! **A patch-speaking model is neither a text model nor a graph**: it has a prompt and a pool of seats, but no sampler of
//! the text composition and no window a client reads. It takes its own road, chosen by the file's family
//! (`general.architecture = voxcpm2`, ADR-0070). The file is read into one resident artifact
//! (`tenta_serving::voxcpm2_artifact`), written through the model-load words of the chosen backend, sealed, and spoken
//! through group 51 over the ordinary adapter executor: every live request's next patch is one row of one call
//! (`tenta_serving::patch_model`). The seats' keys, values and stream state are records of one pool, `P` under the
//! one-budget accounting where the plan names it (ADR-0071 §4): what the card leaves past the weights under `--vram`.

use std::io;
use std::time::Instant;

use tenta_serving::patch_model::{ExecutorPatches, PatchSpeechModel, ReferenceEncoder};
use tenta_serving::plugin::WorkspacePolicyRepr;
use tenta_serving::voxcpm2_artifact::{artifact_from_path, text_ids, tokenizer_directory};
use tenta_serving::{ServingRefusal, ServingResult, SpeechModel};

use crate::{Arguments, Command, DEFAULT_BIND, plugin_session, serve};

/// The most seats one VoxCPM2 server is cut with: one round's rows (group 51's `SPEECH_STEP_MAX_ROWS`).
const MOST_SEATS: usize = tenta_serving::plugin::SPEECH_STEP_MAX_ROWS;

/// The license the release is served under (the catalogue's `voxcpm2` entry).
const LICENSE: &str = "Apache-2.0";

/// **Whether `path` is a VoxCPM2 GGUF** (the file's own family).
pub(crate) fn is_voxcpm2_model(path: &std::path::Path) -> bool {
    tenta_serving::voxcpm2_artifact::is_voxcpm2_file(path)
}

fn refusal(message: impl std::fmt::Display) -> io::Error {
    io::Error::other(message.to_string())
}

/// **The pool a VoxCPM2 server's seats share**: under the one-budget accounting `P`, what the loading card leaves under
/// the ceiling past the driver's headroom and the weights; elsewhere the same bytes as the pool's own budget. Printed as
/// `tenta voxcpm2 pool kind=<one-budget|fit-budget> bytes=.. room=.. weights=..`. A card that leaves nothing refuses the
/// start by name.
fn pool_under_the_ceiling(
    arguments: &Arguments,
    host: &plugin_session::PluginHost,
    artifact: &tenta_serving::voxcpm2_artifact::VoxArtifact,
) -> io::Result<(u32, u64)> {
    host.hold_under(crate::memory_ceiling::MemoryCeiling::device(arguments.vram));
    let encodings = crate::backend::declared_cache_encodings(arguments.backend)?;
    let reports = host.placement_reports_on(host.loading_card(), &[], encodings)?;
    let room = reports
        .capabilities
        .device_free
        .saturating_sub(reports.capabilities.driver_headroom);
    let weights = artifact
        .manifest
        .spans
        .iter()
        .fold(0_u64, |sum, span| sum.saturating_add(span.length));
    let bytes = room.checked_sub(weights).filter(|bytes| *bytes > 0).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "VoxCPM2 does not fit the card under the ceiling: {room} bytes of room and its weights {weights}"
            ),
        )
    })?;
    // **one byte budget where the backend takes it** (ADR-0071 §4, ABI 50): the plan asks the one-budget accounting and
    // the policy's pool kind follows it, one statement, as the text road's `server_seats` makes it
    if host.declares_seat_lifecycle()? && host.declares_one_budget_pool()? {
        crate::precision::set_pool_accounting();
    }
    let one_budget = crate::precision::names_pool_accounting();
    println!(
        "tenta voxcpm2 pool kind={} bytes={bytes} room={room} weights={weights}",
        if one_budget {
            "one-budget"
        } else {
            "fit-budget"
        }
    );
    Ok((
        if one_budget {
            WorkspacePolicyRepr::POOL_ONE_BUDGET
        } else {
            WorkspacePolicyRepr::POOL_FIT_BUDGET
        },
        bytes,
    ))
}

/// **`serve` and `run --speech` over one VoxCPM2 model.**
pub(crate) fn execute_voxcpm2(
    arguments: &Arguments,
    opening: &mut plugin_session::OriginalPluginHostOpening,
) -> io::Result<()> {
    let [declared] = arguments.models.as_slice() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a speech model is served alone: one `--model` that is a VoxCPM2 GGUF",
        ));
    };
    if arguments.command != Command::Serve
        && !(arguments.command == Command::Run && arguments.speech.is_some())
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "VoxCPM2 is served by `serve` and speaks once by `run --speech <text> --out <file>`",
        ));
    }
    let started = Instant::now();
    let tokenizer = tokenizer_directory(&declared.path).map_err(refusal)?;
    let ids = text_ids(&tokenizer).map_err(refusal)?;
    let (artifact, file) = artifact_from_path(&declared.path).map_err(refusal)?;
    let read_ms = started.elapsed().as_millis();
    let host = plugin_session::PluginHost::opened_on(opening, arguments.backend)?;
    host.admit_model_roads()?;
    let seats: u32 = if arguments.command == Command::Serve {
        u32::try_from(MOST_SEATS).map_err(refusal)?
    } else {
        1
    };
    let pool = pool_under_the_ceiling(arguments, &host, &artifact)?;
    let session = host.load_voxcpm2(&artifact, &file, seats, pool)?;
    drop(file);
    let info = session.speech_patches_info()?;
    println!(
        "tenta voxcpm2 model={} path={} backend={} read_ms={read_ms} load_ms={} seats={seats} out_rate={} \
         patch_samples={} max_patches={} state_bytes={} tokenizer={}",
        declared.name,
        declared.path.display(),
        arguments.backend.as_str(),
        started.elapsed().as_millis(),
        info.out_sample_rate,
        info.patch_samples,
        info.max_patches,
        info.stream_state_bytes,
        tokenizer.display()
    );
    let (executor, kept) =
        serve::diagnostic_executor(session, seats, artifact.pinned_versions().map_err(refusal)?)?;
    let kept_session = kept
        .downcast_ref::<plugin_session::KeptSession>()
        .ok_or_else(|| io::Error::other("the executor's session is not a model's"))?;
    // a reference recording is encoded by the model's own word, beside the executor's seat words
    let encoder: ReferenceEncoder<'_> = Box::new(|samples: &[f32], latents: &mut [f32]| {
        kept_session
            .encode_reference(samples, latents)
            .map_err(|error| ServingRefusal::ExecutorRefused {
                subject: "a reference recording",
                reason: error.to_string(),
            })
    });
    let speaker = ExecutorPatches::new(executor, info, seats as usize).with_encoder(encoder);
    let mut model = PatchSpeechModel::new(&declared.name, speaker, ids, Some(LICENSE));
    if arguments.command == Command::Run {
        return serve::speak_once(arguments, &mut model);
    }
    serve_voxcpm2(arguments, &mut model)
}

/// `serve`: the socket, the credential and the loop.
fn serve_voxcpm2(arguments: &Arguments, model: &mut dyn SpeechModel) -> io::Result<()> {
    let address = arguments.bind.as_deref().unwrap_or(DEFAULT_BIND);
    let server = tenta_serving::HttpServer::bound(address, tenta_serving::HttpLimits::strict())
        .map_err(serve::refusal_as_io)?
        .with_speech_uploads(tenta_serving::DEFAULT_SPEECH_UPLOAD_BYTES);
    let mut front = serve::GraphFront::over(Vec::new(), 1)?;
    println!(
        "tenta serve address={} routes=\"{} {},GET /v1/models\" entry=tenta-serving::ServingEntry::check_credential \
         composition=speech-patches models=1 requests={}",
        server.address().map_err(serve::refusal_as_io)?,
        tenta_serving::SPEECH_ROUTE.0,
        tenta_serving::SPEECH_ROUTE.1,
        if arguments.requests == 0 {
            "until-killed".to_owned()
        } else {
            arguments.requests.to_string()
        },
    );
    println!(
        "{}",
        crate::serve::credential_line(front.operator().material())
    );
    println!("tenta serve ready warm_ups=none");
    let (mut served, mut refused) = (0_usize, 0_usize);
    let mut models: [&mut dyn SpeechModel; 1] = [model];
    front
        .serve_speaking(
            &server,
            &mut models,
            arguments.requests,
            &mut |result: ServingResult<()>| {
                let sequence = served + refused + 1;
                match result {
                    Ok(()) => {
                        served += 1;
                        println!("tenta serve request={sequence} status=200 route=speech");
                    }
                    Err(refusal) => {
                        refused += 1;
                        println!(
                            "tenta serve request={sequence} status={} refusal={} detail={:?}",
                            refusal.http_status(),
                            refusal.public_reason(),
                            refusal.to_string()
                        );
                    }
                }
            },
        )
        .map_err(serve::refusal_as_io)?;
    println!("tenta serve served={served} refused={refused}");
    Ok(())
}
