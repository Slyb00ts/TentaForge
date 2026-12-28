// =============================================================================
// File: stats.rs
// Description: The live statistics report `GET /v1/stats` answers: uptime, and per served model its
//              seats, its KV pool, the requests it holds and the figures its start-up lines printed.
// Example: let json = StatsReport { uptime_ms: 1, models: Vec::new() }.to_json();
// =============================================================================

//! **A read-only report, built by the serving loop between two turns and written as JSON.**
//!
//! Nothing here touches a device. The loop that owns the seats and the executors reads the figures
//! it already holds — the seat pool's occupancy, each seated request's counters, the pool figures
//! the backend reports — fills these plain structs and hands them to
//! [`crate::server::HttpServer::write_stats`]. There is no shared snapshot, no lock and no thread:
//! the loop is single-threaded, so the report is exactly as live as the moment it is read, and
//! building it costs a few counter reads per seated request.
//!
//! The JSON is written by hand, like every other body in this crate (`crate::wire`): a fixed key
//! order, every number an unsigned integer, `null` only where the contract says so.

use crate::auth::PresentedCredential;
use crate::keepalive::KeptConnection;
use std::fmt::Write as _;
use std::net::TcpStream;

/// Where a request is in its life, as `/v1/stats` names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestPhase {
    /// Read and routed, waiting for a free seat of its model.
    Queued,
    /// Its prompt is being prefilled. Part of the vocabulary, but this single-threaded loop runs a
    /// seat's whole prefill before it can answer an ask, so `GET /v1/stats` never reports it today.
    Prefill,
    /// Seated and generating.
    Decode,
}

impl RequestPhase {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

/// One request a model holds, seated or waiting for a seat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestStats {
    /// The request identifier. A waiting request has none yet; it is named `queued-<ticket>`.
    pub id: String,
    pub phase: RequestPhase,
    /// The prompt's tokens as admitted; zero while the request is queued (it is not tokenized
    /// until it is seated).
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    /// The most tokens it may generate; `None` when the request does not say and none is known.
    pub max_tokens: Option<u64>,
    /// The key and value blocks this request holds in the shared pool right now; zero while it
    /// is queued or on a model with no pool.
    pub kv_blocks: u64,
    /// Why a queued request is not seated yet: `seat` (waiting for a free seat); `None` once seated.
    pub waiting_for: Option<&'static str>,
    /// How long a queued request has waited, in milliseconds; zero once seated.
    pub waited_ms: u64,
    /// Live speculation for this request: `(rounds, drafted, accepted)`, `None` when it does not
    /// speculate or has not yet.
    pub speculation: Option<(u64, u64, u64)>,
}

/// A model's seats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeatStats {
    pub total: u64,
    pub busy: u64,
}

/// A model's KV pool, as its backend reports it now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvStats {
    pub blocks_total: u64,
    pub blocks_free: u64,
    /// The window the model is served at, in tokens.
    pub window_tokens: u64,
}

/// One served model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelStats {
    pub name: String,
    /// Which replica of its name this is, for a model served by data-parallel replicas
    /// (TF-P02-109); `None` for a model served alone, whose JSON is unchanged.
    pub replica: Option<usize>,
    /// Whether this replica's card is lost (TF-P02-121): it takes no request and its seats stay
    /// empty. Written as the replica's `state` (`serving` or `lost`); a model served alone has no
    /// such field and this is `false`.
    pub lost: bool,
    pub seats: SeatStats,
    /// `None` for a model with no KV pool (an encoder).
    pub kv: Option<KvStats>,
    /// The shared prompt prefix cache's counters (ADR-0052), `None` where the model shares none.
    pub prefix_cache: Option<crate::prefix_cache::PrefixCacheCounts>,
    /// What a short pool did (ADR-0055): answers sent to host memory and back, turns taken and requests held back for the
    /// answers seated. `None` where no seat can go out.
    pub preemption: Option<crate::concurrent::PreemptionCounts>,
    /// Whether a drafter model is attached to this model (TF-P02-021): a request that speculates
    /// without one drafts by prompt lookup alone.
    pub drafter_attached: bool,
    /// What the start-up lines said of this model (`tenta placement`, `tenta weight_tiers`,
    /// `tenta drafter_plan`, `tenta serve drafter_room`, `tenta span`, `tenta defaults`), held from
    /// the values those lines were printed from; `None` for a model whose start printed none.
    pub start: Option<StartFigures>,
    pub requests: Vec<RequestStats>,
}

/// **What a model's start-up lines said of it**, kept so `GET /v1/stats` answers the same figures
/// the start line printed: one struct the lines are printed from and the report is written from,
/// so the two cannot disagree.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StartFigures {
    /// The weights and cache as the sealed model's placement ledger counts them (`tenta placement`
    /// and `tenta weight_tiers`); `None` where no ledger was read.
    pub placement: Option<StartPlacement>,
    /// The drafter the start planned and attached (`tenta drafter_plan`, `tenta serve
    /// drafter_room`); `None` when no drafter is attached.
    pub drafter: Option<DrafterFigures>,
    /// How the model is composed and decided (`tenta span`, `tenta span composition`, `tenta
    /// defaults`).
    pub composition: CompositionFigures,
}

/// The weight and cache figures of `tenta placement` and `tenta weight_tiers`, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StartPlacement {
    pub weights: u64,
    pub weights_on_card: u64,
    pub weights_in_host: u64,
    /// The arena less the card's part less host memory's: what a disk tier streams.
    pub weights_on_disk: u64,
    /// `cache=` of the placement line: the key and value pool.
    pub cache_bytes: u64,
    pub cache_on_card: u64,
    pub on_card_total: u64,
}

/// The drafter of `tenta drafter_plan` and `tenta serve drafter_room`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DrafterFigures {
    /// The catalogue id (`drafter_plan=`).
    pub id: String,
    /// `dflash`, `dspine` or `mtp` (`kind=`).
    pub kind: String,
    /// The device bytes it is planned to hold (`device_bytes=`).
    pub device_bytes: u64,
    /// What each rank of a tensor group holds of it, in rank order (`rank_bytes=`); empty where
    /// the backend charges it to one card whole.
    pub rank_bytes: Vec<u64>,
    /// Where the target's embedding it reads is held: `host` or `device` (`drafter_embedding=`);
    /// `None` where the start printed no drafter room.
    pub embedding: Option<String>,
    /// The rings of its pool (`drafter_rings=`); `None` where the start printed no drafter room.
    pub rings: Option<u64>,
}

/// The composition facts the start-up lines state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompositionFigures {
    /// The `--devices` the model spans (`tenta span devices=`); empty for a model on one card it
    /// was not given.
    pub devices: Vec<u64>,
    /// `tensor`, `layers`, `replicas` or `none` (`tenta span road=`).
    pub span: String,
    /// A tensor group's exchange encoding (`exchange_precision=` of `tenta span composition`);
    /// `None` for one card.
    pub exchange_precision: Option<String>,
    /// Which definition a sampled request draws by and where its picks are computed (`tenta
    /// defaults sampler= picks=`); `None` where not decided.
    pub sampler: Option<String>,
    pub picks: Option<String>,
    /// What drafts for the model, or why nothing does (`tenta defaults drafter=`); `None` where
    /// not decided.
    pub drafter_choice: Option<String>,
}

impl StartFigures {
    /// The figures as a JSON object, in a fixed key order.
    fn write_json(&self, body: &mut String) {
        body.push_str("{\"placement\":");
        match &self.placement {
            Some(p) => {
                let _ = write!(
                    body,
                    "{{\"weights\":{},\"weights_on_card\":{},\"weights_in_host\":{},\
                     \"weights_on_disk\":{},\"cache_bytes\":{},\"cache_on_card\":{},\
                     \"on_card_total\":{}}}",
                    p.weights,
                    p.weights_on_card,
                    p.weights_in_host,
                    p.weights_on_disk,
                    p.cache_bytes,
                    p.cache_on_card,
                    p.on_card_total
                );
            }
            None => body.push_str("null"),
        }
        body.push_str(",\"drafter\":");
        match &self.drafter {
            Some(d) => {
                let ranks = d
                    .rank_bytes
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                let _ = write!(
                    body,
                    "{{\"id\":\"{}\",\"kind\":\"{}\",\"device_bytes\":{},\"rank_bytes\":[{ranks}],\
                     \"embedding\":",
                    crate::wire::escape(&d.id),
                    crate::wire::escape(&d.kind),
                    d.device_bytes
                );
                write_optional_text(body, d.embedding.as_deref());
                body.push_str(",\"rings\":");
                match d.rings {
                    Some(rings) => {
                        let _ = write!(body, "{rings}");
                    }
                    None => body.push_str("null"),
                }
                body.push('}');
            }
            None => body.push_str("null"),
        }
        let c = &self.composition;
        let devices = c
            .devices
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let _ = write!(
            body,
            ",\"composition\":{{\"devices\":[{devices}],\"span\":\"{}\",\"exchange_precision\":",
            crate::wire::escape(&c.span)
        );
        write_optional_text(body, c.exchange_precision.as_deref());
        body.push_str(",\"sampler\":");
        write_optional_text(body, c.sampler.as_deref());
        body.push_str(",\"picks\":");
        write_optional_text(body, c.picks.as_deref());
        body.push_str(",\"drafter_choice\":");
        write_optional_text(body, c.drafter_choice.as_deref());
        body.push_str("}}");
    }
}

/// A JSON string, escaped, or `null`.
fn write_optional_text(body: &mut String, text: Option<&str>) {
    match text {
        Some(text) => {
            let _ = write!(body, "\"{}\"", crate::wire::escape(text));
        }
        None => body.push_str("null"),
    }
}

/// The whole report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatsReport {
    pub uptime_ms: u64,
    pub models: Vec<ModelStats>,
}

impl StatsReport {
    /// The `application/json` body of `GET /v1/stats`.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut body = String::with_capacity(256 + 160 * self.models.len());
        let _ = write!(body, "{{\"uptime_ms\":{},\"models\":[", self.uptime_ms);
        for (index, model) in self.models.iter().enumerate() {
            if index > 0 {
                body.push(',');
            }
            let replica = model.replica.map_or_else(String::new, |replica| {
                let state = if model.lost { "lost" } else { "serving" };
                format!("\"replica\":{replica},\"state\":\"{state}\",")
            });
            let _ = write!(
                body,
                "{{\"name\":\"{}\",{replica}\"seats\":{{\"total\":{},\"busy\":{}}},\"kv\":",
                crate::wire::escape(&model.name),
                model.seats.total,
                model.seats.busy
            );
            match model.kv {
                Some(kv) => {
                    let _ = write!(
                        body,
                        "{{\"blocks_total\":{},\"blocks_free\":{},\"blocks_used\":{},\"window_tokens\":{}}}",
                        kv.blocks_total,
                        kv.blocks_free,
                        kv.blocks_total.saturating_sub(kv.blocks_free),
                        kv.window_tokens
                    );
                }
                None => body.push_str("null"),
            }
            body.push_str(",\"prefix_cache\":");
            match model.prefix_cache {
                Some(counts) => {
                    let _ = write!(
                        body,
                        "{{\"lookups\":{},\"hits\":{},\"reused_tokens\":{},\"published\":{},\
                         \"subsumed\":{},\"evicted\":{},\"live\":{},\"branch_published\":{},\
                         \"snapshot_evicted\":{},\"publish_skipped\":{},\"publish_missed\":{}}}",
                        counts.lookups,
                        counts.hits,
                        counts.reused_tokens,
                        counts.published,
                        counts.subsumed,
                        counts.evicted,
                        counts.live,
                        counts.branch_published,
                        counts.snapshot_evicted,
                        counts.publish_skipped,
                        counts.publish_missed
                    );
                }
                None => body.push_str("null"),
            }
            body.push_str(",\"preemption\":");
            match model.preemption {
                Some(counts) => {
                    let _ = write!(
                        body,
                        "{{\"preempted\":{},\"resumed\":{},\"capacity_stops\":{},\
                         \"longest_wait_ms\":{},\"turns\":{},\"turns_lost\":{},\"turns_waited\":{},\"stood_ms\":{}}}",
                        counts.preempted,
                        counts.resumed,
                        counts.capacity_stops,
                        counts.longest_wait_ms,
                        counts.turns,
                        counts.turns_lost,
                        counts.turns_waited,
                        counts.stood_ms
                    );
                }
                None => body.push_str("null"),
            }
            let _ = write!(body, ",\"drafter_attached\":{}", model.drafter_attached);
            body.push_str(",\"start\":");
            match &model.start {
                Some(start) => start.write_json(&mut body),
                None => body.push_str("null"),
            }
            body.push_str(",\"requests\":[");
            for (position, request) in model.requests.iter().enumerate() {
                if position > 0 {
                    body.push(',');
                }
                let _ = write!(
                    body,
                    "{{\"id\":\"{}\",\"phase\":\"{}\",\"prompt_tokens\":{},\
                     \"generated_tokens\":{},\"kv_blocks\":{},\"max_tokens\":",
                    crate::wire::escape(&request.id),
                    request.phase.as_str(),
                    request.prompt_tokens,
                    request.generated_tokens,
                    request.kv_blocks
                );
                match request.max_tokens {
                    Some(limit) => {
                        let _ = write!(body, "{limit}");
                    }
                    None => body.push_str("null"),
                }
                if let Some(reason) = request.waiting_for {
                    let _ = write!(
                        body,
                        ",\"waiting_for\":\"{reason}\",\"waited_ms\":{}",
                        request.waited_ms
                    );
                }
                if let Some((rounds, drafted, accepted)) = request.speculation {
                    let per_round = if rounds > 0 {
                        (accepted + rounds) as f64 / rounds as f64
                    } else {
                        0.0
                    };
                    let _ = write!(
                        body,
                        ",\"speculation\":{{\"rounds\":{rounds},\"drafted\":{drafted},\
                         \"accepted\":{accepted},\"tokens_per_round\":{per_round:.2}}}"
                    );
                }
                body.push('}');
            }
            body.push_str("]}");
        }
        body.push_str("]}");
        body
    }
}

/// **A `GET /v1/stats` that was read and not yet answered**: the credential it presented and the
/// connection to answer on. The loop that owns the entry authenticates it, builds the report and
/// writes it with [`crate::server::HttpServer::write_stats`].
pub struct StatsAsk {
    pub credential: PresentedCredential,
    pub stream: TcpStream,
    pub connection: KeptConnection,
}
