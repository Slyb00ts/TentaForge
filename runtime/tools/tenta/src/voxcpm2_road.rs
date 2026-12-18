// =============================================================================
// File: voxcpm2_road.rs
// Description: The road a VoxCPM2 GGUF takes: `tenta serve --model voxcpm2=<gguf>` answers /v1/audio/speech with a WAVE file or raw PCM and `tenta run --model <gguf> --speech <text> --out <file>` speaks once, over the one resident load path and group 51 (ADR-0071); `--devices` serves a replica a listed card behind the one name.
// Example: tenta serve --backend nvidia --devices 0,1 --model voxcpm2=voxcpm2-q8_0.gguf
// =============================================================================

//! **A patch-speaking model is neither a text model nor a graph**: it has a prompt and a pool of seats, but no sampler of
//! the text composition and no window a client reads. It takes its own road, chosen by the file's family
//! (`general.architecture = voxcpm2`, ADR-0070). The file is read into one resident artifact
//! (`tenta_serving::voxcpm2_artifact`), written through the model-load words of the chosen backend, sealed, and spoken
//! through group 51 over the ordinary adapter executor: every live request's next patch is one row of one call
//! (`tenta_serving::patch_model`). The seats' keys, values and stream state are records of one pool, `P` under the
//! one-budget accounting where the plan names it (ADR-0071 §4): what the card leaves past the weights under `--vram`.
//!
//! **`serve --devices` loads one replica a listed card** (AMD and NVIDIA): each a whole model with its own pool and its own
//! round, served under the one name by `tenta_serving::speech_replicas`, a request handed to the least-loaded replica and
//! kept there. A speech model is never split over cards, so `--span tensor` and a one-shot `run` beside `--devices` are
//! refused by name, and so is `--devices` on a backend that runs on one device.

use std::io;
use std::time::Instant;

use tenta_serving::patch_model::{ExecutorPatches, PatchSpeechModel, ReferenceEncoder};
use tenta_serving::plugin::WorkspacePolicyRepr;
use tenta_serving::voxcpm2_artifact::{artifact_from_path, text_ids, tokenizer_directory};
use tenta_serving::{ServingRefusal, ServingResult, SpeechModel, SpeechReplicas};

use crate::{Arguments, Command, DEFAULT_BIND, plugin_session, serve};

/// The most seats one VoxCPM2 server is cut with: one round's rows (group 51's `SPEECH_STEP_MAX_ROWS`).
const MOST_SEATS: usize = tenta_serving::plugin::SPEECH_STEP_MAX_ROWS;

/// The license the release is served under (the catalogue's `voxcpm2` entry).
const LICENSE: &str = "Apache-2.0";

/// **Whether `path` is VoxCPM2**: a GGUF or an MLX release, by its own family.
pub(crate) fn is_voxcpm2_model(path: &std::path::Path) -> bool {
    tenta_serving::voxcpm2_artifact::is_voxcpm2_model(path)
}

fn refusal(message: impl std::fmt::Display) -> io::Error {
    io::Error::other(message.to_string())
}

/// **The pool a VoxCPM2 server's seats share**: under the one-budget accounting `P`, what the loading card leaves under
/// the ceiling past the driver's headroom, the weights and the engine's working set as the backend prices it beside the
/// model's manifest and metadata (`plan_working_set_bytes`: its step buffers and its graphs' budget; the manifest's arena
/// and no working set where it answers nothing); elsewhere the same bytes as the pool's own budget. The card's fixed parts
/// are noted for the post-load `vram_parts` line. Printed as `tenta voxcpm2 pool kind=<one-budget|fit-budget> bytes=..
/// room=.. weights=.. working_set=.. working_set_answered=yes|no`. A card that leaves nothing past the weights and the
/// working set refuses the start by name.
fn pool_under_the_ceiling(
    arguments: &Arguments,
    host: &plugin_session::PluginHost,
    artifact: &tenta_serving::voxcpm2_artifact::VoxArtifact,
    seats: u32,
) -> io::Result<(u32, u64)> {
    host.hold_under(crate::memory_ceiling::MemoryCeiling::device(arguments.vram));
    let encodings = crate::backend::declared_cache_encodings(arguments.backend)?;
    let card = host.loading_card();
    let reports = host.placement_reports_on(card, &[], encodings)?;
    let room = reports
        .capabilities
        .device_free
        .saturating_sub(reports.capabilities.driver_headroom);
    // **one byte budget where the backend takes it** (ADR-0071 §4, ABI 50): the plan asks the one-budget accounting and
    // the policy's pool kind follows it, one statement, as the text road's `server_seats` makes it; the working set is
    // priced under that plan
    if host.declares_seat_lifecycle()? && host.declares_one_budget_pool()? {
        crate::precision::set_pool_accounting();
    }
    let one_budget = crate::precision::names_pool_accounting();
    let working = host.voxcpm2_working_set(artifact, seats)?;
    let arena = artifact
        .manifest
        .spans
        .iter()
        .fold(0_u64, |sum, span| sum.saturating_add(span.length));
    let weights = working.as_ref().map_or(arena, |working| {
        crate::backend::weights_on_card_beside(arena, working)
    });
    let charged = working.as_ref().map_or(0, |working| {
        tenta_serving::placement::charged_working_set(
            working,
            reports.capabilities.allocation_granule,
        )
    });
    let bytes = room
        .checked_sub(weights)
        .and_then(|left| left.checked_sub(charged))
        .filter(|bytes| *bytes > 0)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!(
                    "VoxCPM2 does not fit the card under the ceiling: {room} bytes of room, its weights {weights} and \
                     its working set {charged} leave no pool"
                ),
            )
        })?;
    // **every backend's parts are noted**, so the `vram_parts` line prints after the load on every road: a backend that
    // answers no working set is noted by its weights alone, and its gap is the working set it has not priced
    let overhead = host.process_overhead_charged(card);
    crate::memory_ceiling::note_memory_parts(
        card,
        working.as_ref().map_or_else(
            || crate::memory_ceiling::MemoryParts {
                weights,
                driver_overhead: overhead,
                p: bytes,
                ..crate::memory_ceiling::MemoryParts::default()
            },
            |working| {
                crate::memory_ceiling::MemoryParts::of(
                    weights,
                    0,
                    (working, charged),
                    overhead,
                    bytes,
                )
            },
        ),
    );
    println!(
        "tenta voxcpm2 pool kind={} bytes={bytes} room={room} weights={weights} working_set={charged} \
         working_set_answered={}",
        if one_budget {
            "one-budget"
        } else {
            "fit-budget"
        },
        if working.is_some() { "yes" } else { "no" }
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

/// **The cards a VoxCPM2 start loads its replicas on**: `None` for the one card the host loads on (no `--devices`),
/// else the backend's ordinal of each listed card, one replica a card.
///
/// # Errors
///
/// `--devices` beside `run`, beside `--span tensor`, or on a backend that runs on one device.
fn replica_cards(arguments: &Arguments) -> io::Result<Option<Vec<u64>>> {
    if arguments.devices.is_empty() {
        return Ok(None);
    }
    let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidInput, message.to_owned());
    if arguments.command != Command::Serve {
        return Err(invalid(
            "--devices serves a VoxCPM2 replica a card; `run --speech` speaks once on the one card it loads on",
        ));
    }
    if arguments.tensor_span {
        return Err(invalid(
            "a speech model is not split over cards: --devices loads one VoxCPM2 replica a listed card (no --span tensor)",
        ));
    }
    let replicates = match arguments.backend {
        crate::backend::Backend::Amd => true,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        crate::backend::Backend::Nvidia => true,
        _ => false,
    };
    if !replicates {
        return Err(invalid(
            "--devices loads a VoxCPM2 replica on each AMD or NVIDIA card; this backend runs on one device",
        ));
    }
    crate::backend::device_ordinals(arguments.backend, &arguments.devices).map(Some)
}

/// **`serve` and `run --speech` over one VoxCPM2 model**, a replica a card under `--devices`.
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
    let cards = replica_cards(arguments)?;
    let started = Instant::now();
    let tokenizer = tokenizer_directory(&declared.path).map_err(refusal)?;
    let (artifact, file) = artifact_from_path(&declared.path).map_err(refusal)?;
    let read_ms = started.elapsed().as_millis();
    let host = plugin_session::PluginHost::opened_on(opening, arguments.backend)?;
    host.admit_model_roads()?;
    let seats: u32 = if arguments.command == Command::Serve {
        u32::try_from(MOST_SEATS).map_err(refusal)?
    } else {
        1
    };
    // one load a card, each its own pool under the card's ceiling, every one held before the next is planned
    let ordinals: Vec<Option<u64>> = cards.as_ref().map_or_else(
        || vec![None],
        |cards| cards.iter().copied().map(Some).collect(),
    );
    let rows = host.publish_voxcpm2_rows(cards.as_deref().unwrap_or_default())?;
    let mut executors = Vec::with_capacity(ordinals.len());
    let mut kept = Vec::with_capacity(ordinals.len());
    for (replica, (ordinal, row)) in ordinals.iter().zip(&rows).enumerate() {
        if let Some(ordinal) = ordinal {
            host.span_on(*ordinal);
        }
        let pool = pool_under_the_ceiling(arguments, &host, &artifact, seats)?;
        let session = host.load_voxcpm2(row, &artifact, &file, seats, pool)?;
        // **the pool the sealed load maps on its card** (the text road's reading, group 15's placement report): bytes of
        // `P`, taken off the post-load figure so the `vram_parts` line reads the fixed parts alone (the Apple GPU's pool
        // maps its first blocks at the load)
        let pool_mapped = session.capacity()?.1.cache_bytes;
        crate::memory_ceiling::note_pool_held(host.loading_card(), pool_mapped);
        let info = session.speech_patches_info()?;
        println!(
            "tenta voxcpm2 model={} path={} backend={}{} read_ms={read_ms} load_ms={} seats={seats} out_rate={} \
             patch_samples={} max_patches={} state_bytes={} pool_mapped={pool_mapped} tokenizer={}",
            declared.name,
            declared.path.display(),
            arguments.backend.as_str(),
            cards.as_ref().map_or_else(String::new, |_| format!(
                " replica={replica} device={}",
                arguments.devices.get(replica).copied().unwrap_or(replica)
            )),
            started.elapsed().as_millis(),
            info.out_sample_rate,
            info.patch_samples,
            info.max_patches,
            info.stream_state_bytes,
            tokenizer.display()
        );
        let (executor, session_kept) = serve::diagnostic_executor(
            session,
            seats,
            artifact.pinned_versions().map_err(refusal)?,
        )?;
        executors.push((executor, info));
        kept.push(session_kept);
    }
    drop(file);
    // **once loaded, each card's real holding is held to its ceiling** (the review of the GB10's round-speed series, its
    // High 4): the `vram_held` and `vram_parts` lines, and a card past its ceiling refuses the start by name
    crate::hold_every_card_to_its_ceiling(arguments, &host)?;
    let mut models = Vec::with_capacity(executors.len());
    for ((executor, info), kept) in executors.into_iter().zip(&kept) {
        let kept_session = kept
            .downcast_ref::<plugin_session::KeptSession>()
            .ok_or_else(|| io::Error::other("the executor's session is not a model's"))?;
        // a reference recording is encoded by the model's own word, beside the executor's seat words, on the thread that
        // published the rows: the source parent admits a model word only there, and a replica's round runs on a thread
        // of its own (`SpeechReplicas`), so the word is lent to the serving thread
        let encoder: ReferenceEncoder<'_> = Box::new(|samples: &[f32], latents: &mut [f32]| {
            tenta_serving::plugin::overlap::on_the_lender(|| {
                kept_session.encode_reference(samples, latents)
            })
            .map_err(|error| ServingRefusal::ExecutorRefused {
                subject: "a reference recording",
                reason: error.to_string(),
            })
        });
        let speaker = ExecutorPatches::new(executor, info, seats as usize).with_encoder(encoder);
        let ids = text_ids(&tokenizer).map_err(refusal)?;
        models.push(PatchSpeechModel::new(
            &declared.name,
            speaker,
            ids,
            Some(LICENSE),
        ));
    }
    if cards.is_none()
        && let Some(mut model) = models.pop()
    {
        if arguments.command == Command::Run {
            return serve::speak_once(arguments, &mut model);
        }
        return serve_voxcpm2(arguments, &mut model, 1);
    }
    let replicas = models.len();
    println!(
        "tenta voxcpm2 replicas devices={} replicas={replicas} router=least-loaded,lowest-index never_moves=running_requests",
        arguments
            .devices
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    let mut group = SpeechReplicas::new(models).map_err(serve::refusal_as_io)?;
    serve_voxcpm2(arguments, &mut group, replicas)
}

/// `serve`: the socket, the credential and the loop, over `replicas` replicas behind the one name.
fn serve_voxcpm2(
    arguments: &Arguments,
    model: &mut dyn SpeechModel,
    replicas: usize,
) -> io::Result<()> {
    let address = arguments.bind.as_deref().unwrap_or(DEFAULT_BIND);
    let server = tenta_serving::HttpServer::bound(address, tenta_serving::HttpLimits::strict())
        .map_err(serve::refusal_as_io)?
        .with_speech_uploads(tenta_serving::DEFAULT_SPEECH_UPLOAD_BYTES);
    let mut front = serve::GraphFront::over(Vec::new(), 1)?;
    println!(
        "tenta serve address={} routes=\"{} {},GET /v1/models\" entry=tenta-serving::ServingEntry::check_credential \
         composition=speech-patches models=1 replicas={replicas} requests={}",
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
