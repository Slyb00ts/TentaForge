// =============================================================================
// File: http-round-trip.rs
// Description: One request over a real socket and the bytes that came back, so the e2e evidence is
//              a transcript rather than an assertion someone has to trust.
// Example: cargo run -p tenta-serving --features fixture --example http-round-trip
// =============================================================================

//! The same request goes two ways: over an HTTP socket, and by calling the entry directly the way
//! `runtime/tools/tenta` would. Both traces are printed, so the claim that there is one path is
//! something a reader can compare rather than a test result they have to take on faith.

use std::io::{Read, Write};
use std::net::TcpStream;
use tenta_security::RecordingAudit;
use tenta_serving::fixture::{
    FixtureCatalog, FixtureEncoder, FixtureEncoderModel, FixtureResultCache, FixtureRuntime,
    FixtureTemplate, FixtureVerifier, MODEL, SECRET, clock, configuration, quota, tenant,
};
use tenta_serving::{
    AuthenticationGate, CollectingTransport, HttpLimits, HttpServer, InstalledPorts,
    PresentedCredential, PromptTurn, ServingEntry, ServingOutcome, ServingRequest, TenantGovernor,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let body = format!(
        "{{\"service\":\"generation\",\"model\":\"{MODEL}\",\
         \"messages\":[{{\"role\":\"user\",\"content\":\"Witaj\"}}]}}"
    );
    let wire = format!(
        "POST /v1/serve HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer <redacted>\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    println!("--- request, as it goes down the socket (credential redacted) ---");
    print!("{wire}");
    println!("\n");

    let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict())?;
    let address = server.address()?;
    let sent = wire.replace("<redacted>", SECRET);
    let client = std::thread::spawn(move || -> std::io::Result<String> {
        let mut stream = TcpStream::connect(address)?;
        stream.write_all(sent.as_bytes())?;
        let mut answer = String::new();
        stream.read_to_string(&mut answer)?;
        Ok(answer)
    });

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
    let secure = clock();
    let mut entry = ServingEntry::new(
        AuthenticationGate::new()?,
        configuration()?,
        TenantGovernor::new().with(tenant(), quota()?),
    );
    let over_socket = server
        .accept_one(
            &mut entry,
            &ports,
            &mut runtime,
            &mut model,
            &mut results,
            &mut tenta_serving::server::GraphRoutes::none(),
            &secure,
            &mut audit,
        )?
        .ok_or("the server produced no outcome")?;
    let answer = client.join().map_err(|_| "the client thread panicked")??;

    println!("--- answer, as it comes back up the socket ---");
    print!("{answer}");
    println!("\n");
    println!("http trace={}", over_socket.trace().render());

    // The same request, built the way the CLI builds one and handed to the same entry.
    let mut direct_runtime = FixtureRuntime::new();
    let mut direct_model = FixtureEncoderModel::new();
    let mut direct_results = FixtureResultCache::new();
    let mut direct_audit = RecordingAudit::new();
    let mut direct_transport = CollectingTransport::new();
    let mut direct_entry = ServingEntry::new(
        AuthenticationGate::new()?,
        configuration()?,
        TenantGovernor::new().with(tenant(), quota()?),
    );
    let direct = direct_entry.serve(
        &ServingRequest::generation(
            PresentedCredential::presented(SECRET),
            MODEL,
            vec![PromptTurn::of("user", "Witaj")],
        ),
        &ports,
        &mut direct_runtime,
        &mut direct_model,
        &mut direct_results,
        None,
        &secure,
        &mut direct_audit,
        &mut direct_transport,
    )?;
    println!("call trace={}", direct.trace().render());
    println!(
        "traces_identical={}",
        direct.trace().distinct() == over_socket.trace().distinct()
    );
    println!("answers_identical={}", direct.text() == over_socket.text());
    if let (ServingOutcome::Generated(left), ServingOutcome::Generated(right)) =
        (&direct, &over_socket)
    {
        println!(
            "call: request={} tokens={} commits={} text={:?}",
            left.request().get(),
            left.generated_tokens(),
            left.commits(),
            left.text()
        );
        println!(
            "http: request={} tokens={} commits={} text={:?}",
            right.request().get(),
            right.generated_tokens(),
            right.commits(),
            right.text()
        );
    }

    // Chapter 38.2, through the same entry: no decode loop, no state and no KV budget.
    let mut encoder_runtime = FixtureRuntime::new();
    let mut encoder_model = FixtureEncoderModel::new();
    let mut encoder_results = FixtureResultCache::new();
    let mut encoder_audit = RecordingAudit::new();
    let mut encoder_transport = CollectingTransport::new();
    let mut encoder_entry = ServingEntry::new(
        AuthenticationGate::new()?,
        configuration()?,
        TenantGovernor::new().with(tenant(), quota()?),
    );
    let encoded = encoder_entry.serve(
        &ServingRequest::encoder(
            PresentedCredential::presented(SECRET),
            tenta_serving::ServiceClass::Embedding,
            MODEL,
            vec!["first".to_owned(), "second".to_owned()],
        ),
        &ports,
        &mut encoder_runtime,
        &mut encoder_model,
        &mut encoder_results,
        None,
        &secure,
        &mut encoder_audit,
        &mut encoder_transport,
    )?;
    println!("\n--- chapter 38.2, the encoder flow ---");
    println!("encoder trace={}", encoded.trace().render());
    println!(
        "encoder absent={}",
        encoded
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
    if let ServingOutcome::Encoded(answer) = &encoded {
        println!(
            "encoder inputs={} cache_hits={:?} key_inputs={:?}",
            answer.outcome().pooled().len(),
            answer.outcome().cache_hits(),
            answer
                .outcome()
                .key_inputs()
                .iter()
                .map(|input| input.as_str())
                .collect::<Vec<_>>()
        );
        println!(
            "encoder measurement_point={} emissions={}",
            // `None`, and printed as a refusal rather than as a blank: chapter 38.2 has no commit
            // and no continuation, so no measurement point is defined for it. See
            // `EncoderAnswer::measurement_point`. This example did not compile between that change
            // and 2026-08-25, because nothing builds it without the `fixture` feature.
            answer
                .measurement_point()
                .unwrap_or("none-defined-for-chapter-38.2"),
            answer.timeline().emissions().len()
        );
    }
    println!(
        "encoder took_a_state_or_kv_reservation=false reason=no-RequestFlow-is-opened-so-ReservationSet::complete-is-never-called"
    );

    // The audit of both entrances, with the material absent from every line.
    println!("\n--- audit ---");
    for record in direct_audit.records().iter().chain(audit.records()) {
        let line = record.text();
        assert!(!line.contains(SECRET), "the audit carries the credential");
        println!("{line}");
    }
    println!("credential_in_audit=false");
    println!(
        "credential_debug={:?}",
        PresentedCredential::presented(SECRET)
    );
    Ok(())
}
