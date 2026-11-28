// =============================================================================
// File: metrics.rs
// Description: Live numbers for the chat header and the dashboard, measured from the stream the UI
//              itself relays, per conversation and across all of them.
// Example: let mut active = hub.begin(turn); active.first_token(180.0); active.token();
// =============================================================================

//! The UI measures what it can see: tokens per second from the relayed stream, time to first token,
//! host memory, and (from the operating system, see `gpu.rs`) the GPU. Each chat turn in flight is
//! kept with its conversation (`chats` of the snapshot), joined to the engine's own `/v1/stats`
//! entry for its request where the engine lists it, so a chat view shows its own conversation's
//! figures and only the dashboard sums them. Anything a platform cannot say stays `null`, and the bar shows "—" instead of
//! inventing a number.
//! Nothing here blocks a request: counters sit behind one short mutex and subscribers are bounded
//! channels that drop a tick rather than wait for a slow browser.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::gpu::{self, GpuSample};

/// **One gigabyte, decimal**: every size the UI shows is in decimal units (GB = 10⁹ bytes, MB = 10⁶),
/// as the engine's start lines and the vendors' tools print them.
pub const GB: f64 = 1e9;

const SERIES: usize = 240; // one minute at 4 Hz
const SUBSCRIBER_QUEUE: usize = 64;

#[derive(Default, Clone, Copy)]
struct Sample {
    decode_tps: f64,
    gpu_util: Option<f64>,
}

#[derive(Default)]
struct Inner {
    reading: u32,
    generating: u32,
    decode_tps: f64,
    prefill_tps: f64,
    ttft_ms: f64,
    /// Tokens generated across every chat, as `(when counted, how many)`: the dashboard's sum.
    token_steps: VecDeque<(Instant, u64)>,
    series: VecDeque<Sample>,
    subscribers: Vec<SyncSender<Arc<str>>>,
    host_ram_gb: Option<(f64, f64)>,
    /// Bytes the engine reserved on the card (from its own startup report) and the card's size, in GB.
    vram_gb: Option<(f64, f64)>,
    /// The served context window of the loaded chat model.
    kv_window: Option<u64>,
    /// The chat turns in flight, each with the conversation it belongs to.
    live: Vec<Live>,
    next_key: u64,
    /// The turn whose first token came last: its prompt rate is the dashboard's "last request" prefill
    /// as soon as the engine reports its prompt size, not only once the turn has finished.
    last_first: Option<u64>,
    gpu: Option<GpuSample>,
    /// The engine's own `/v1/stats` (seats, KV pool, in-flight requests), when it has the route.
    engine_stats: Option<Value>,
    requests_total: u64,
    tokens_out_total: u64,
    tokens_in_total: u64,
    last_error: Option<String>,
}

/// What a chat turn is, as the hub needs it before the engine has answered anything.
#[derive(Debug, Clone, Default)]
pub struct Turn {
    pub conversation_id: i64,
    pub title: String,
    /// The UI's own request id (`req_…`), the one the request log and the message carry.
    pub request_id: String,
    /// The conversation's context before this turn, in tokens: the last turn's exact usage plus an
    /// estimate for what was added since.
    pub base_context: u64,
}

/// One chat turn in flight, for the per-conversation figures.
struct Live {
    key: u64,
    turn: Turn,
    began: Instant,
    first_at: Option<Instant>,
    ttft_ms: Option<f64>,
    /// Content and reasoning chunks relayed so far.
    chunks: u64,
    /// The engine's request number (the `chatcmpl-<n>` of its chunks), which its `/v1/stats` names.
    engine_request: Option<String>,
    /// The tokens of this turn already added to the hub's `token_steps`.
    counted: u64,
}

/// The outcome of one finished request, for the totals and for `RequestDone`.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub ttft_ms: f64,
    pub decode_ms: f64,
}

impl Stats {
    pub fn decode_tps(&self) -> f64 {
        if self.decode_ms > 0.0 && self.output_tokens > 1 { (self.output_tokens - 1) as f64 / (self.decode_ms / 1000.0) } else { 0.0 }
    }

    pub fn prefill_tps(&self) -> f64 {
        if self.ttft_ms > 0.0 && self.prompt_tokens > 0 { self.prompt_tokens as f64 / (self.ttft_ms / 1000.0) } else { 0.0 }
    }
}

pub struct Hub {
    inner: Mutex<Inner>,
    started: Instant,
}

fn now_secs() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or_default()
}

impl Hub {
    pub fn new() -> Arc<Self> {
        Arc::new(Self { inner: Mutex::new(Inner::default()), started: Instant::now() })
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A panic in another request thread must not take the metrics bar down with it.
        self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn begin(self: &Arc<Self>, turn: Turn) -> Active {
        let mut inner = self.lock();
        inner.reading += 1;
        let key = inner.next_key;
        inner.next_key += 1;
        let frame = Self::frame("req", &json!({ "phase": "queued", "conversation_id": turn.conversation_id, "request_id": turn.request_id, "t": now_secs() }));
        let (conversation_id, request_id) = (turn.conversation_id, turn.request_id.clone());
        inner.live.push(Live { key, turn, began: Instant::now(), first_at: None, ttft_ms: None, chunks: 0, engine_request: None, counted: 0 });
        Self::broadcast(&mut inner, frame);
        Active { hub: Arc::clone(self), key, conversation_id, request_id, got_first: false, done: false }
    }

    pub fn note_error(&self, message: &str) {
        self.lock().last_error = Some(message.to_owned());
    }

    pub fn subscribe(&self) -> Receiver<Arc<str>> {
        let (sender, receiver) = mpsc::sync_channel(SUBSCRIBER_QUEUE);
        self.lock().subscribers.push(sender);
        receiver
    }

    fn state(inner: &Inner) -> &'static str {
        if inner.generating > 0 {
            "generating"
        } else if inner.reading > 0 {
            "reading"
        } else {
            "idle"
        }
    }

    fn frame(name: &str, data: &Value) -> Arc<str> {
        Arc::from(format!("event: {name}\ndata: {data}\n\n"))
    }

    fn broadcast(inner: &mut Inner, frame: Arc<str>) {
        inner.subscribers.retain(|sub| match sub.try_send(Arc::clone(&frame)) {
            Ok(()) => true,
            // A browser that cannot keep up loses this frame, not its place in the stream.
            Err(TrySendError::Full(_)) => true,
            Err(TrySendError::Disconnected(_)) => false,
        });
    }

    /// **One chat turn in flight, as its conversation's figures**: its own time to first token, its
    /// own tokens and decode rate, and its own context. Where the engine's `/v1/stats` lists the
    /// turn's request (matched by the engine's request number), the token counts are the engine's;
    /// otherwise they are the chunks the UI relayed, and the context is marked estimated.
    /// The engine's `/v1/stats` entry for a turn's request (its model and the request), if listed.
    fn engine_entry<'a>(live: &Live, engine_stats: Option<&'a Value>) -> Option<(&'a Value, &'a Value)> {
        let id = live.engine_request.as_deref()?;
        engine_stats?["models"].as_array()?.iter().find_map(|m| m["requests"].as_array()?.iter().find(|r| r["id"].as_str() == Some(id)).map(|r| (m, r)))
    }

    /// A turn's tokens so far: the engine's count where it lists the request, else the relayed chunks.
    /// A speculative round sends several tokens in one chunk, so the chunks alone undercount.
    fn live_tokens(live: &Live, engine_stats: Option<&Value>) -> u64 {
        Self::engine_entry(live, engine_stats).map_or(live.chunks, |(_, r)| r["generated_tokens"].as_u64().unwrap_or(0).max(live.chunks))
    }

    fn chat_figures(live: &Live, now: Instant, engine_stats: Option<&Value>) -> Value {
        let engine = Self::engine_entry(live, engine_stats);
        let tokens = Self::live_tokens(live, engine_stats);
        let prompt_tokens = engine.and_then(|(_, r)| r["prompt_tokens"].as_u64().filter(|&p| p > 0));
        // The rate over the turn so far, the first token excluded as a finished turn's is.
        let decode_tps = live.first_at.map(|first| now.saturating_duration_since(first).as_secs_f64()).filter(|&s| s >= 0.25 && tokens > 1).map(|s| (tokens - 1) as f64 / s);
        let prefill_tps = match (prompt_tokens, live.ttft_ms) {
            (Some(p), Some(ms)) if ms > 0.0 => Some(p as f64 / (ms / 1000.0)),
            _ => None,
        };
        let (context, exact) = match prompt_tokens {
            Some(p) => (p + tokens, true),
            None => (live.turn.base_context + tokens, false),
        };
        json!({
            "conversation_id": live.turn.conversation_id, "title": live.turn.title, "request_id": live.turn.request_id,
            "engine_request": live.engine_request, "state": if live.first_at.is_some() { "generating" } else { "reading" },
            "engine_phase": engine.map(|(_, r)| r["phase"].clone()), "model": engine.map(|(m, _)| m["name"].clone()),
            "elapsed_ms": now.saturating_duration_since(live.began).as_secs_f64() * 1000.0, "ttft_ms": live.ttft_ms,
            "tokens": tokens, "tokens_source": if engine.is_some() { "engine" } else { "stream" },
            "prompt_tokens": prompt_tokens, "decode_tps": decode_tps, "prefill_tps": prefill_tps,
            "context": { "tokens": context, "exact": exact },
            "kv_blocks": engine.and_then(|(_, r)| r["kv_blocks"].as_u64()), "speculation": engine.map_or(Value::Null, |(_, r)| r["speculation"].clone()),
        })
    }

    /// `(used GB, total GB, live)`: the OS's live figure when it has one, else the engine's startup report.
    fn vram(inner: &Inner) -> Option<(f64, f64, bool)> {
        let (reserved, total) = inner.vram_gb?;
        let live = inner.gpu.as_ref().and_then(|g| g.mem_used).map(|b| b as f64 / GB);
        let total = inner.gpu.as_ref().and_then(|g| g.mem_total).map(|b| b as f64 / GB).unwrap_or(total);
        Some((live.unwrap_or(reserved), total, live.is_some()))
    }

    fn snapshot_of(&self, inner: &Inner, with_series: bool) -> Value {
        let mut value = json!({
            "t": now_secs(),
            "state": Self::state(inner),
            "decode_tps": inner.decode_tps,
            "prefill_tps": inner.prefill_tps,
            "ttft_ms": inner.ttft_ms,
            "active": inner.reading + inner.generating,
            "host_ram_gb": inner.host_ram_gb.map(|(used, total)| json!([used, total])),
            // What the card holds: live from the operating system where it can say, else the bytes the
            // engine reserved at startup. Null until a model is loaded.
            "vram_gb": Self::vram(inner).map(|(used, total, _)| json!([used, total])),
            "vram_source": Self::vram(inner).map(|(_, _, live)| if live { "live" } else { "engine startup report" }),
            // The served window of the loaded chat model, in tokens: what one conversation may hold.
            "window": inner.kv_window,
            // Every chat turn in flight with its own conversation's figures, so a chat view shows its
            // own numbers and the dashboard can name who holds the pool.
            "chats": inner.live.iter().map(|live| Self::chat_figures(live, Instant::now(), inner.engine_stats.as_ref())).collect::<Vec<_>>(),
            "engine_stats": inner.engine_stats,
            // From the operating system, not the engine. A field is null where the platform has no source.
            "gpu": inner.gpu.as_ref().map(|g| json!({ "util": g.util, "temp_c": g.temp_c, "power_w": g.power_w, "clock_mhz": g.clock_mhz, "temp_scope": g.temp_scope, "source": g.source })),
            "totals": { "requests": inner.requests_total, "tokens_in": inner.tokens_in_total, "tokens_out": inner.tokens_out_total },
            "uptime_s": self.started.elapsed().as_secs(),
            "last_error": inner.last_error,
        });
        if with_series {
            value["series"] = json!({ "decode_tps": inner.series.iter().map(|s| s.decode_tps).collect::<Vec<_>>(),
                                      "gpu_util": inner.series.iter().map(|s| s.gpu_util).collect::<Vec<_>>() });
        }
        value
    }

    pub fn snapshot(&self) -> Value {
        let inner = self.lock();
        self.snapshot_of(&inner, true)
    }

    /// Adds each turn's tokens since the last count to `token_steps`.
    fn count_tokens(inner: &mut Inner, now: Instant) {
        let Inner { live, engine_stats, token_steps, .. } = inner;
        for turn in live.iter_mut() {
            let tokens = Self::live_tokens(turn, engine_stats.as_ref());
            if tokens > turn.counted {
                token_steps.push_back((now, tokens - turn.counted));
                turn.counted = tokens;
            }
        }
    }

    /// One 4 Hz step: count every turn's new tokens, window them, sample, tell the subscribers.
    /// The generation figure is every chat's tokens in the last second, summed.
    pub fn tick(&self) {
        let mut inner = self.lock();
        let now = Instant::now();
        Self::count_tokens(&mut inner, now);
        let latest = inner.last_first.and_then(|key| inner.live.iter().find(|l| l.key == key)).and_then(|l| Self::chat_figures(l, now, inner.engine_stats.as_ref())["prefill_tps"].as_f64());
        if let Some(rate) = latest {
            inner.prefill_tps = rate;
        }
        let horizon = now - Duration::from_secs(1);
        while inner.token_steps.front().is_some_and(|(at, _)| *at < horizon) {
            inner.token_steps.pop_front();
        }
        if inner.generating > 0 {
            inner.decode_tps = inner.token_steps.iter().map(|(_, n)| *n as f64).sum();
        }
        // The chart's sample is what is generated now: zero while nothing generates, even though the
        // stat tile keeps showing the last request's rate.
        let now_tps = if inner.generating > 0 { inner.decode_tps } else { 0.0 };
        let sample = Sample { decode_tps: now_tps, gpu_util: inner.gpu.as_ref().and_then(|g| g.util) };
        inner.series.push_back(sample);
        while inner.series.len() > SERIES {
            inner.series.pop_front();
        }
        let frame = Self::frame("tick", &self.snapshot_of(&inner, false));
        Self::broadcast(&mut inner, frame);
    }

    /// Lets any part of the process push a named event to every connected browser.
    pub fn publish(&self, name: &str, data: &Value) {
        let frame = Self::frame(name, data);
        Self::broadcast(&mut self.lock(), frame);
    }

    pub fn set_engine_view(&self, vram_gb: Option<(f64, f64)>, window: Option<u64>) {
        let mut inner = self.lock();
        inner.vram_gb = vram_gb;
        inner.kv_window = window;
    }

    pub fn set_engine_stats(&self, stats: Option<Value>) {
        self.lock().engine_stats = stats;
    }

    pub fn set_gpu(&self, sample: Option<GpuSample>) {
        self.lock().gpu = sample;
    }

    pub fn set_host_ram(&self, used_gb: f64, total_gb: f64) {
        self.lock().host_ram_gb = Some((used_gb, total_gb));
    }

    /// Runs the ticker and the host-memory sampler on their own threads for the life of the process.
    pub fn spawn_background(self: &Arc<Self>) {
        let hub = Arc::clone(self);
        std::thread::Builder::new()
            .name("ui-ticker".into())
            .spawn(move || {
                let mut gpu_sampler = gpu::Sampler::new();
                let mut n = 0u32;
                loop {
                    if n.is_multiple_of(8)
                        && let Some((used, total)) = host_memory_gb() {
                            hub.set_host_ram(used, total);
                        }
                    if n.is_multiple_of(4) {
                        hub.set_gpu(gpu_sampler.sample());
                    }
                    hub.tick();
                    n = n.wrapping_add(1);
                    std::thread::sleep(Duration::from_millis(250));
                }
            })
            .expect("spawn ticker");
    }
}

/// A request in flight. Dropping it, finished or not, releases its place in the state.
pub struct Active {
    hub: Arc<Hub>,
    key: u64,
    conversation_id: i64,
    request_id: String,
    got_first: bool,
    done: bool,
}

impl Active {
    fn with_live(&self, inner: &mut Inner, f: impl FnOnce(&mut Live)) {
        if let Some(live) = inner.live.iter_mut().find(|l| l.key == self.key) {
            f(live);
        }
    }

    pub fn first_token(&mut self, ttft_ms: f64) {
        if self.got_first {
            return;
        }
        self.got_first = true;
        let mut inner = self.hub.lock();
        inner.reading = inner.reading.saturating_sub(1);
        inner.generating += 1;
        inner.ttft_ms = ttft_ms;
        self.with_live(&mut inner, |live| {
            live.first_at = Some(Instant::now());
            live.ttft_ms = Some(ttft_ms);
        });
        inner.last_first = Some(self.key);
        let frame = Hub::frame("req", &json!({ "phase": "first_token", "conversation_id": self.conversation_id, "ttft_ms": ttft_ms, "t": now_secs() }));
        Hub::broadcast(&mut inner, frame);
    }

    pub fn token(&mut self) {
        let mut inner = self.hub.lock();
        self.with_live(&mut inner, |live| live.chunks += 1);
    }

    /// The engine's request number this turn is running as now (a tool round is a new request).
    pub fn engine_request(&mut self, id: &str) {
        let mut inner = self.hub.lock();
        self.with_live(&mut inner, |live| {
            if live.engine_request.as_deref() != Some(id) {
                live.engine_request = Some(id.to_owned());
            }
        });
    }

    pub fn finish(mut self, stats: &Stats) {
        self.done = true;
        let mut inner = self.hub.lock();
        inner.requests_total += 1;
        inner.tokens_in_total += stats.prompt_tokens;
        inner.tokens_out_total += stats.output_tokens;
        if stats.decode_tps() > 0.0 {
            inner.decode_tps = stats.decode_tps();
        }
        if stats.prefill_tps() > 0.0 {
            inner.prefill_tps = stats.prefill_tps();
        }
        let frame = Hub::frame(
            "req",
            &json!({ "phase": "done", "conversation_id": self.conversation_id, "request_id": self.request_id, "decode_tps": stats.decode_tps(), "prefill_tps": stats.prefill_tps(), "ttft_ms": stats.ttft_ms,
                     "tokens": stats.output_tokens, "t": now_secs() }),
        );
        Hub::broadcast(&mut inner, frame);
    }
}

impl Drop for Active {
    fn drop(&mut self) {
        let mut inner = self.hub.lock();
        if self.got_first {
            inner.generating = inner.generating.saturating_sub(1);
        } else {
            inner.reading = inner.reading.saturating_sub(1);
        }
        Hub::count_tokens(&mut inner, Instant::now()); // the last tokens of this turn count for the sum
        inner.live.retain(|l| l.key != self.key);
        if !self.done {
            let frame = Hub::frame("req", &json!({ "phase": "aborted", "conversation_id": self.conversation_id, "request_id": self.request_id, "t": now_secs() }));
            Hub::broadcast(&mut inner, frame);
        }
    }
}

/// Used and total host memory in GB, or `None` where this platform has no cheap source.
pub fn host_memory_gb() -> Option<(f64, f64)> {
    if cfg!(target_os = "linux") {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb = |key: &str| -> Option<f64> { text.lines().find(|l| l.starts_with(key))?.split_whitespace().nth(1)?.parse().ok() };
        let (total, available) = (kb("MemTotal:")?, kb("MemAvailable:")?);
        return Some(((total - available) * 1024.0 / GB, total * 1024.0 / GB));
    }
    if cfg!(target_os = "macos") {
        let run = |program: &str, args: &[&str]| std::process::Command::new(program).args(args).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
        let total: f64 = run("sysctl", &["-n", "hw.memsize"])?.trim().parse().ok()?;
        let vm = run("vm_stat", &[])?;
        let page: f64 = vm.lines().next()?.split("page size of ").nth(1)?.split_whitespace().next()?.parse().ok()?;
        let pages = |key: &str| -> f64 {
            vm.lines().find(|l| l.starts_with(key)).and_then(|l| l.split(':').nth(1)).and_then(|v| v.trim().trim_end_matches('.').parse().ok()).unwrap_or(0.0)
        };
        let used = (pages("Pages active") + pages("Pages wired down") + pages("Pages occupied by compressor")) * page;
        return Some((used / GB, total / GB));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(conversation_id: i64) -> Turn {
        Turn { conversation_id, title: format!("chat {conversation_id}"), request_id: format!("req_{conversation_id}"), base_context: 1000 }
    }

    fn chat(snapshot: &Value, conversation_id: i64) -> Value {
        snapshot["chats"].as_array().unwrap().iter().find(|c| c["conversation_id"] == conversation_id).cloned().unwrap_or(Value::Null)
    }

    #[test]
    fn state_follows_the_requests_in_flight() {
        let hub = Hub::new();
        assert_eq!(Hub::state(&hub.lock()), "idle");
        let mut a = hub.begin(turn(1));
        assert_eq!(Hub::state(&hub.lock()), "reading");
        a.first_token(150.0);
        assert_eq!(Hub::state(&hub.lock()), "generating");
        drop(a);
        assert_eq!(Hub::state(&hub.lock()), "idle");
        assert_eq!(hub.snapshot()["chats"], json!([]), "a finished turn leaves no figures behind");
    }

    #[test]
    fn tokens_in_the_last_second_are_the_speed() {
        let hub = Hub::new();
        let mut a = hub.begin(turn(1));
        a.first_token(100.0);
        for _ in 0..40 {
            a.token();
        }
        hub.tick();
        assert_eq!(hub.snapshot()["decode_tps"].as_f64(), Some(40.0));
    }

    /// **The dashboard's generation figure is every chat's tokens summed, by the engine's count**:
    /// a speculative round arrives as one chunk carrying several tokens, so counting chunks read
    /// 65 t/s on the real engine while the one running chat made 107. **Mutation caught:** the sum
    /// counted relayed chunks, or one chat only.
    #[test]
    fn the_sum_over_all_chats_counts_the_engines_tokens_not_the_chunks() {
        let hub = Hub::new();
        hub.set_engine_stats(Some(json!({ "models": [{ "name": "m", "requests": [{ "id": "7", "phase": "decode", "prompt_tokens": 10, "generated_tokens": 40 }] }] })));
        let mut a = hub.begin(turn(1));
        a.engine_request("7");
        a.first_token(5.0);
        for _ in 0..8 {
            a.token(); // 8 chunks carrying 40 tokens
        }
        let mut b = hub.begin(turn(2));
        b.first_token(5.0);
        for _ in 0..10 {
            b.token(); // not listed by the engine: its chunks
        }
        hub.tick();
        assert_eq!(hub.snapshot()["decode_tps"].as_f64(), Some(50.0));
        hub.tick();
        assert_eq!(hub.snapshot()["decode_tps"].as_f64(), Some(50.0), "a token is counted once");
        b.token();
        drop(b); // its last token still counts
        hub.tick();
        assert_eq!(hub.snapshot()["decode_tps"].as_f64(), Some(51.0));
    }

    /// **The last request's prefill is known once its first token is and the engine has named its
    /// prompt**, not only when it finishes: three running chats showed TTFT 94 ms beside a prefill of
    /// "—". **Mutation caught:** the prefill set at `finish` alone.
    #[test]
    fn the_prefill_of_the_latest_first_token_is_shown_while_it_runs() {
        let hub = Hub::new();
        hub.set_engine_stats(Some(json!({ "models": [{ "name": "m", "requests": [
            { "id": "1", "phase": "decode", "prompt_tokens": 400, "generated_tokens": 3 },
            { "id": "2", "phase": "decode", "prompt_tokens": 90, "generated_tokens": 1 }] }] })));
        let mut a = hub.begin(turn(1));
        a.engine_request("1");
        a.first_token(200.0);
        hub.tick();
        assert_eq!(hub.snapshot()["prefill_tps"].as_f64(), Some(2000.0));
        let mut b = hub.begin(turn(2));
        b.engine_request("2");
        b.first_token(90.0);
        hub.tick();
        assert_eq!((hub.snapshot()["prefill_tps"].as_f64(), hub.snapshot()["ttft_ms"].as_f64()), (Some(1000.0), Some(90.0)), "the newest first token's turn");
    }

    /// **The chart's series falls to zero when generation stops**: the stat keeps the last request's
    /// rate, but a plateau at 110 t/s after the last token is a line that lies. **Mutation caught:**
    /// the series sampled `decode_tps` whatever the state.
    #[test]
    fn the_series_reads_zero_once_nothing_generates() {
        let hub = Hub::new();
        let mut a = hub.begin(turn(1));
        a.first_token(10.0);
        for _ in 0..30 {
            a.token();
        }
        hub.tick();
        a.finish(&Stats { prompt_tokens: 10, output_tokens: 31, ttft_ms: 10.0, decode_ms: 300.0 });
        hub.tick();
        let s = hub.snapshot();
        let series: Vec<f64> = s["series"]["decode_tps"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(series, [30.0, 0.0]);
        assert_eq!(s["decode_tps"].as_f64(), Some(100.0), "the stat keeps the finished request's own rate");
    }

    #[test]
    fn a_slow_subscriber_loses_ticks_and_a_gone_one_is_dropped() {
        let hub = Hub::new();
        let slow = hub.subscribe();
        let gone = hub.subscribe();
        drop(gone);
        for _ in 0..(SUBSCRIBER_QUEUE + 10) {
            hub.tick();
        }
        assert_eq!(hub.lock().subscribers.len(), 1);
        assert_eq!(slow.try_iter().count(), SUBSCRIBER_QUEUE);
    }

    #[test]
    fn unknown_device_numbers_are_null_not_zero() {
        let snapshot = Hub::new().snapshot();
        assert!(snapshot["vram_gb"].is_null() && snapshot["window"].is_null() && snapshot["gpu"].is_null());
    }

    #[test]
    fn each_conversation_keeps_its_own_figures_while_two_run_at_once() {
        let hub = Hub::new();
        let mut a = hub.begin(turn(1));
        let mut b = hub.begin(Turn { base_context: 50, ..turn(2) });
        a.first_token(120.0);
        for _ in 0..30 {
            a.token();
        }
        for _ in 0..5 {
            b.token();
        }
        let s = hub.snapshot();
        let (one, two) = (chat(&s, 1), chat(&s, 2));
        assert_eq!((one["state"].as_str(), one["ttft_ms"].as_f64(), one["tokens"].as_u64()), (Some("generating"), Some(120.0), Some(30)));
        assert_eq!((two["state"].as_str(), two["ttft_ms"].as_f64(), two["tokens"].as_u64()), (Some("reading"), None, Some(5)));
        assert_eq!(one["context"], json!({ "tokens": 1030, "exact": false }), "the last exact size plus what streamed, marked estimated");
        assert_eq!(two["context"], json!({ "tokens": 55, "exact": false }));
        assert_eq!((one["title"].as_str(), one["request_id"].as_str()), (Some("chat 1"), Some("req_1")));
        drop(a);
        let s = hub.snapshot();
        assert!(chat(&s, 1).is_null() && !chat(&s, 2).is_null(), "ending one turn leaves the other's figures alone");
    }

    #[test]
    fn the_engines_own_counts_replace_the_streamed_ones_for_the_request_it_names() {
        let hub = Hub::new();
        hub.set_engine_stats(Some(json!({ "models": [{ "name": "m", "seats": { "total": 2, "busy": 2 },
            "kv": { "blocks_total": 1024, "blocks_free": 724, "window_tokens": 8192 },
            "requests": [{ "id": "7", "phase": "decode", "prompt_tokens": 1800, "generated_tokens": 40, "kv_blocks": 116, "max_tokens": null,
                           "speculation": { "rounds": 10, "drafted": 40, "accepted": 30, "tokens_per_round": 4.0 } },
                         { "id": "8", "phase": "decode", "prompt_tokens": 90, "generated_tokens": 3, "kv_blocks": 6, "max_tokens": null }] }] })));
        let mut a = hub.begin(turn(1));
        a.engine_request("7");
        a.first_token(900.0);
        for _ in 0..12 {
            a.token(); // fewer chunks than tokens: a speculative round sends several at once
        }
        let one = chat(&hub.snapshot(), 1);
        assert_eq!((one["tokens"].as_u64(), one["tokens_source"].as_str(), one["prompt_tokens"].as_u64()), (Some(40), Some("engine"), Some(1800)));
        assert_eq!(one["context"], json!({ "tokens": 1840, "exact": true }));
        assert_eq!((one["kv_blocks"].as_u64(), one["model"].as_str(), one["engine_phase"].as_str()), (Some(116), Some("m"), Some("decode")));
        assert_eq!(one["prefill_tps"].as_f64(), Some(2000.0), "its prompt over its own time to first token");
        assert_eq!(one["speculation"]["accepted"], 30);
        let mut b = hub.begin(turn(2));
        b.engine_request("99"); // not listed (yet): the stream's own counts
        assert_eq!(chat(&hub.snapshot(), 2)["tokens_source"], "stream");
    }

    #[test]
    fn a_turns_decode_rate_is_its_own_tokens_over_its_own_time() {
        let hub = Hub::new();
        let mut a = hub.begin(turn(1));
        a.first_token(10.0);
        for _ in 0..21 {
            a.token();
        }
        let inner = hub.lock();
        let live = &inner.live[0];
        let at = live.first_at.unwrap() + Duration::from_secs(2);
        let figures = Hub::chat_figures(live, at, None);
        assert_eq!(figures["decode_tps"].as_f64(), Some(10.0), "20 tokens after the first in 2 s");
        let early = Hub::chat_figures(live, live.first_at.unwrap() + Duration::from_millis(100), None);
        assert!(early["decode_tps"].is_null(), "too early to say");
    }

    #[test]
    fn the_phase_events_name_their_conversation() {
        let hub = Hub::new();
        let events = hub.subscribe();
        let mut a = hub.begin(turn(42));
        a.first_token(5.0);
        a.finish(&Stats { prompt_tokens: 10, output_tokens: 3, ttft_ms: 5.0, decode_ms: 20.0 });
        let b = hub.begin(turn(43));
        drop(b);
        let frames: Vec<String> = events.try_iter().map(|f| f.to_string()).collect();
        let phases: Vec<(String, i64)> = frames
            .iter()
            .filter_map(|f| serde_json::from_str::<Value>(f.split("data: ").nth(1)?.trim()).ok())
            .map(|v| (v["phase"].as_str().unwrap_or_default().to_owned(), v["conversation_id"].as_i64().unwrap_or(0)))
            .collect();
        assert_eq!(phases, [("queued".into(), 42), ("first_token".into(), 42), ("done".into(), 42), ("queued".into(), 43), ("aborted".into(), 43)]);
    }

    #[test]
    fn a_live_gpu_reading_beats_the_startup_report_for_what_the_card_holds() {
        let hub = Hub::new();
        hub.set_engine_view(Some((6.5, 96.0)), None);
        assert_eq!(hub.snapshot()["vram_source"], "engine startup report");
        hub.set_gpu(Some(GpuSample { util: Some(80.0), mem_used: Some(8_000_000_000), ..Default::default() }));
        let s = hub.snapshot();
        assert_eq!((s["vram_gb"][0].as_f64(), s["vram_source"].as_str()), (Some(8.0), Some("live")));
        assert_eq!(s["gpu"]["util"], 80.0);
    }

    #[test]
    fn the_engine_view_fills_the_card_and_the_window() {
        let hub = Hub::new();
        hub.set_engine_view(Some((6.5, 96.0)), Some(8192));
        let s = hub.snapshot();
        assert_eq!((s["vram_gb"].clone(), s["window"].as_u64()), (json!([6.5, 96.0]), Some(8192)));
    }

    #[test]
    fn per_request_speeds_ignore_the_first_token() {
        let s = Stats { prompt_tokens: 1000, output_tokens: 101, ttft_ms: 500.0, decode_ms: 1000.0 };
        assert_eq!(s.decode_tps(), 100.0);
        assert_eq!(s.prefill_tps(), 2000.0);
    }
}
