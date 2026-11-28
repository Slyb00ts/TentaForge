// =============================================================================
// File: host-overhead.rs
// Description: The host path of the serving entry, measured under the ADR-0003 protocol, with the
//              measurement point ADR-0004 fixes and no device under it.
// Example: cargo run -p tenta-serving --features fixture --example host-overhead
// =============================================================================

//! `ADR-0004` point 9 makes host overhead a measured quantity in every P02 measurement report, and
//! puts it in an internal regression set rather than in the parity gate matrix — because the gate
//! is a ratio against a frozen reference whose host path does not decompose the same way.
//!
//! This is that measurement, and it is honest about two things.
//!
//! **There is no device under it.** The backend is `tenta-request-runtime`'s `StubBackend`, which
//! executes nothing. So what comes out is the cost of the serving entry's own path — authentication,
//! validation, the configuration resolution, the template, the tokenizer, admission, the quota, the
//! flow, the commits, the detokenizer and the emission — and nothing else. It is not comparable
//! with any number that had a GPU under it, and the report says so rather than leaving it to be
//! inferred.
//!
//! **The protocol is `ADR-0003`'s.** One declared warm-up, ten counted trials, the arithmetic mean,
//! the `n - 1` deviation, the 95% Student interval and the coefficient of variation — all read out
//! of `MeasurementProtocol::PARITY_GATE_SHORT` and computed by `tenta-telemetry`, never by this file.
//! Nothing is discarded after its value is known.

use tenta_security::RecordingAudit;
use tenta_serving::fixture::{
    FixtureCatalog, FixtureEncoder, FixtureEncoderModel, FixtureResultCache, FixtureRuntime,
    FixtureTemplate, FixtureVerifier, MODEL, SECRET, clock, configuration, quota, tenant,
};
use tenta_serving::{
    AuthenticationGate, CollectingTransport, InstalledPorts, MeasurementProtocol, MetricKind,
    PresentedCredential, PromptTurn, SERVING_EMISSION_POINT, ServingAnswer, ServingCell,
    ServingEntry, ServingOutcome, ServingQuantity, ServingRequest, TenantGovernor,
};
use tenta_telemetry::HostOverheadPart;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let protocol = MeasurementProtocol::PARITY_GATE_SHORT;
    let counted = protocol.counted_trials() as usize;
    let warmup = protocol.minimum_declared_warmup() as usize;
    // How many served requests make up one trial. One by default, which is what the first three
    // runs of this harness used. A longer trial is `ADR-0003`-legal and is the one lever this
    // harness has against a noisy host — the *bound* on the coefficient of variation is not a lever
    // and is never touched. It is declared in the header below, so two runs with different trial
    // lengths cannot be read as the same measurement.
    let requests_per_trial = requests_per_trial()?;

    println!("point={SERVING_EMISSION_POINT}");
    println!(
        "protocol={} counted_trials={counted} declared_warmup={warmup} maximum_variation={} \
         requests_per_trial={requests_per_trial}",
        protocol.profile(),
        protocol.maximum_variation()
    );
    println!("backend=tenta-request-runtime::StubBackend device=none");
    // No path is announced here, and that is the correction of 2026-08-25. This line used to print
    // `tenta_serving::measured_path_name()` — a constant that said `production-serving` whatever ran
    // — beside a note explaining that there was no device under the entry. The note was true and the
    // label was what a tool read. The path is now decided by the cell, out of what its answers
    // attested, and is printed by `report` for each one; with `StubBackend` under the entry it is
    // `diagnostic-harness`.

    // Each cell names the quantity it reads and the metric it is published under, and `opened`
    // refuses a pair that does not agree: a duration cannot be opened under a throughput's name.
    let mut cells = [
        ServingCell::opened(
            ServingQuantity::EntryWallClock,
            MetricKind::HostOverheadPerDecodeStep,
        )?,
        ServingCell::opened(
            ServingQuantity::TimeToFirstToken,
            MetricKind::HostOverheadPerDecodeStep,
        )?,
        ServingCell::opened(
            ServingQuantity::HostPart(HostOverheadPart::SchedulerTick),
            MetricKind::HostOverheadPerDecodeStep,
        )?,
        ServingCell::opened(
            ServingQuantity::HostPart(HostOverheadPart::Emission),
            MetricKind::HostOverheadPerDecodeStep,
        )?,
    ];
    let mut intervals = 0_usize;

    for index in 0..warmup + counted {
        let mut answers = Vec::with_capacity(requests_per_trial);
        for repetition in 0..requests_per_trial {
            // The trace is printed once, from the first request of the warm-up trial.
            let answer = serve_one(index == 0 && repetition == 0)?;
            intervals += answer.timeline().inter_token_intervals().len();
            answers.push(answer);
        }
        let borrowed = answers.iter().collect::<Vec<_>>();
        let counted_trial = index >= warmup;
        if !counted_trial {
            // A warm-up trial is served and its answers are dropped. `ADR-0003` declares the
            // warm-up up front; recording it and excluding it later would be exactly the
            // after-the-fact discard the protocol forbids.
            println!("trial={index} counted=false requests={requests_per_trial}");
            continue;
        }
        let mut rendered = String::new();
        for cell in &mut cells {
            let mean = cell.trial(&borrowed)?;
            rendered.push_str(&format!(
                " {}={mean:.3}{}",
                cell.quantity().as_str(),
                cell.metric().unit()
            ));
        }
        println!("trial={index} counted=true requests={requests_per_trial}{rendered}");
    }

    for cell in &cells {
        report(cell)?;
    }
    println!(
        "inter-emission-samples={intervals} note=one-sample-per-handover-inside-the-decode-loop"
    );
    println!(
        "host-parts-not-collected=sampling,constraints,detokenization \
         reason=they-happen-inside-decode_step-which-the-entry-does-not-decompose"
    );
    Ok(())
}

/// Serves one request through the entry and hands back the answer the entry produced.
///
/// A fresh world per request: a request identifier is handed out once and a quota window is spent
/// once, so reusing one entry would make the tenth request a different request from the first.
///
/// The answer is what comes back rather than a bundle of numbers this file computed, because after
/// 2026-08-22 a production-path cell can only be built out of answers: `ServingCell` reads the
/// quantity off the answer, so there is no line here that could put a number of its own under the
/// `production-serving` label.
fn serve_one(print_trace: bool) -> Result<ServingAnswer, Box<dyn std::error::Error>> {
    let verifier = FixtureVerifier::new();
    let template = FixtureTemplate::new();
    let prompt_encoder = FixtureEncoder::over(11);
    let catalog = FixtureCatalog::new();
    let ports = InstalledPorts {
        verifier: Some(&verifier),
        template: Some(&template),
        encoder: Some(&prompt_encoder),
        catalog: Some(&catalog),
    };
    let mut runtime = FixtureRuntime::new();
    let mut model = FixtureEncoderModel::new();
    let mut results = FixtureResultCache::new();
    let mut audit = RecordingAudit::new();
    let mut transport = CollectingTransport::new();
    let secure = clock();
    let mut serving = ServingEntry::new(
        AuthenticationGate::new()?,
        configuration()?,
        TenantGovernor::new().with(tenant(), quota()?),
    );
    let request = ServingRequest::generation(
        PresentedCredential::presented(SECRET),
        MODEL,
        vec![PromptTurn::of("user", "Witaj")],
    );

    let served = serving.serve(
        &request,
        &ports,
        &mut runtime,
        &mut model,
        &mut results,
        None,
        &secure,
        &mut audit,
        &mut transport,
    )?;

    let ServingOutcome::Generated(answer) = served else {
        return Err("the generation request produced an encoder answer".into());
    };
    if print_trace {
        // The steps of chapter 38.1 this entry entered, in the chapter's order, with the position
        // the chapter numbers each one.
        println!("trace={}", answer.trace().render());
        println!(
            "absent={}",
            answer
                .trace()
                .absent()
                .iter()
                .map(|step| format!(
                    "{}:{}",
                    step.position().unwrap_or_default(),
                    step.as_str().replace(' ', "-")
                ))
                .collect::<Vec<_>>()
                .join(" ")
        );
        for line in answer.configuration() {
            println!("config {}", line.citation());
        }
        println!(
            "generated_tokens={} commits={} emissions={}",
            answer.generated_tokens(),
            answer.commits(),
            answer.timeline().emissions().len()
        );
    }

    // The three parts `RequestFlow` exposes no per-step hook for are not collected, and a part that
    // *starts* being collected must not be dropped here: a decomposition quietly missing a term is
    // the shape of a measurement that lies. `HostOverheadPart` is `#[non_exhaustive]`, so this is a
    // refusal on an unknown part rather than a wildcard that does nothing.
    for (part, _) in answer.host_overhead().parts() {
        match part {
            HostOverheadPart::SchedulerTick | HostOverheadPart::Emission => {}
            other => {
                return Err(format!(
                    "host overhead part {other} is collected now, and this harness does not reduce \
                     it; the report would be missing a term"
                )
                .into());
            }
        }
    }
    Ok(*answer)
}

/// How many served requests make up one trial, from the one optional argument.
///
/// Untrusted input, so it is parsed rather than assumed: a value that is not a positive integer, or
/// one past the bound, is a refusal. The bound exists because a trial is a whole number of requests
/// held in memory only as a running sum, and a run that would take hours is a mistake rather than a
/// measurement.
fn requests_per_trial() -> Result<usize, Box<dyn std::error::Error>> {
    const MOST: usize = 10_000;
    let mut arguments = std::env::args().skip(1);
    let Some(named) = arguments.next() else {
        return Ok(1);
    };
    if arguments.next().is_some() {
        return Err("usage: host-overhead [requests-per-trial]".into());
    }
    let requests: usize = named
        .parse()
        .map_err(|_| format!("requests-per-trial is not a number: {named}"))?;
    if requests == 0 || requests > MOST {
        return Err(
            format!("requests-per-trial must be between 1 and {MOST}, not {requests}").into(),
        );
    }
    Ok(requests)
}

/// One reduced cell, computed by `tenta-telemetry` through `ServingCell` and printed with
/// everything `ADR-0003` requires a cell to carry.
fn report(cell: &ServingCell) -> Result<(), Box<dyn std::error::Error>> {
    let name = cell.quantity().as_str();
    if cell.raw().is_empty() {
        println!("cell={name} trials=0 note=not-collected");
        return Ok(());
    }
    let reduction = cell.reduce()?;
    let protocol = MeasurementProtocol::PARITY_GATE_SHORT;
    println!(
        "cell={name} path={} unit={} trials={} mean={:.3} sd={:.3} ci95={:.3} t={} \
         df={} cv={:.4} within_variation_bound={} discarded_after_the_fact={}",
        reduction.measured_path(),
        reduction.unit(),
        reduction.trials(),
        reduction.mean(),
        reduction.sample_deviation(),
        reduction.half_width(),
        reduction.t(),
        reduction.degrees_of_freedom(),
        reduction.coefficient_of_variation(),
        reduction.coefficient_of_variation() <= protocol.maximum_variation(),
        reduction.discarded_after_the_fact(),
    );
    println!("  raw={:?}", cell.raw());
    Ok(())
}
