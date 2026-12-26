// =============================================================================
// File: chained_greedy.rs
// Description: A chained decode (group 41, greedy and, ABI 70, drawn) answers the picks of the unchained road, bit for bit: eight
//              seats decode 200 rounds, once with the host reading each round's picks before it queues the next, and
//              once with round r + 1 queued behind round r before round r is collected (its tokens read from round r's
//              picks on the card, resolved by seat, the pick slots alternating). A seat sits out stretches of rounds and
//              the rows come in the other order half the time, so the source of a row is never its position in the call.
//              The next unchained step of every seat after the chain answers the same picks as after the unchained run.
//              Both engines run it greedy and again with rounds that go greedy, mixed and drawn in turn.
//              Dense engine (Bielik 7B) and hybrid engine (Qwen 3.8 27B Q4_K_M), eight layers each; the dense engine's
//              tensor group on a pair (Bielik 7B whole, both wires), each rank picking on its own card.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test chained_greedy -- --ignored --nocapture --test-threads=1
// Environment: TENTA_BIELIK and TENTA_QWEN_Q4K name the model files.
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::collections::VecDeque;

use tenta_backend_nvidia::dense::{DenseEngine, DenseShape};
use tenta_backend_nvidia::driver::Driver;
use tenta_backend_nvidia::emitter::kernels::elementwise::CHAIN_SOURCE_NONE;
use tenta_backend_nvidia::engine::{
    CUDA_POOL_BLOCK_POSITIONS, CardStepFlight, Engine, EngineError, EngineLimits, KQuantWeight,
    StepRow, WeightKind, WeightSource,
};
use tenta_backend_nvidia::loader::GgufFile;
use tenta_backend_nvidia::tp::{ExchangeWire, TensorGroup};
use tenta_device::plugin::repr::SamplingParamsRepr;

fn bielik_file() -> &'static str {
    tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf")
}
fn qwen_q4k_file() -> &'static str {
    tenta_test_models::path("bench/Qwen3.8-27B-Q4_K_M.gguf")
}

/// **The model file a test opens, or `None` after a skip line naming it**, where this machine lacks it: a test of a
/// model that is not here returns (a skip, read as one by the end-run scripts), and a file that is here but does not
/// open still fails the test.
fn open_model(path: &str) -> Option<GgufFile> {
    if !std::path::Path::new(path).is_file() {
        eprintln!("SKIPPED: {path} is not here");
        return None;
    }
    Some(GgufFile::open(path).unwrap_or_else(|e| panic!("{path}: {e:?}")))
}
const LAYERS: usize = 8;
const CHAINED_SEATS: usize = 8;
const ROUNDS: usize = 200;
const PROMPT: usize = 2;
const CHAINED_POSITIONS: usize = 256;

type Pick = [u32; 4];
/// The rows of a round whose pick is drawn, each with its parameters.
type Draws = [(u32, SamplingParamsRepr)];
/// Every round's pick of each seat that took part (`None` for a seat that sat the round out).
type Rounds = Vec<Vec<Option<Pick>>>;

trait ChainSubject {
    fn set_table(&mut self, slot: usize, row: &[u32]);
    fn reset(&mut self, slot: usize);
    fn prompt(&mut self, rows: &[StepRow], width: usize);
    fn unchained(&mut self, rows: &[StepRow], draws: &Draws) -> Vec<Pick>;
    fn submit(
        &mut self,
        rows: &[StepRow],
        chain: Option<(usize, Vec<u32>)>,
        draws: &Draws,
        slot: usize,
    ) -> CardStepFlight;
    fn collect(&self, flight: &CardStepFlight, slot: usize) -> Vec<Pick>;
}

impl ChainSubject for DenseEngine {
    fn set_table(&mut self, slot: usize, row: &[u32]) {
        self.set_table_row(slot, row).unwrap();
    }
    fn reset(&mut self, _slot: usize) {}
    fn prompt(&mut self, rows: &[StepRow], width: usize) {
        self.step(rows, width).unwrap();
    }
    fn unchained(&mut self, rows: &[StepRow], draws: &Draws) -> Vec<Pick> {
        self.select_pick_slot(0);
        let mut picks = self.step_picks(rows).unwrap();
        for ((row, _), drawn) in draws.iter().zip(self.sampled_picks(draws).unwrap()) {
            picks[*row as usize] = drawn;
        }
        picks
    }
    fn submit(
        &mut self,
        rows: &[StepRow],
        chain: Option<(usize, Vec<u32>)>,
        draws: &Draws,
        slot: usize,
    ) -> CardStepFlight {
        self.submit_picks(rows, chain, draws, slot).unwrap()
    }
    fn collect(&self, flight: &CardStepFlight, slot: usize) -> Vec<Pick> {
        self.collect_picks(flight, slot).unwrap()
    }
}

impl ChainSubject for TensorGroup<DenseEngine> {
    fn set_table(&mut self, slot: usize, row: &[u32]) {
        self.set_table_row(slot, row).unwrap();
    }
    fn reset(&mut self, slot: usize) {
        self.reset_slot(slot).unwrap();
    }
    fn prompt(&mut self, rows: &[StepRow], width: usize) {
        self.step(rows, width).unwrap();
    }
    fn unchained(&mut self, rows: &[StepRow], draws: &Draws) -> Vec<Pick> {
        assert!(draws.is_empty(), "a group chains greedy rounds");
        self.step_picks(rows).unwrap()
    }
    fn submit(
        &mut self,
        rows: &[StepRow],
        chain: Option<(usize, Vec<u32>)>,
        draws: &Draws,
        slot: usize,
    ) -> CardStepFlight {
        assert!(draws.is_empty(), "a group chains greedy rounds");
        self.submit_greedy(rows, chain, slot).unwrap()
    }
    fn collect(&self, flight: &CardStepFlight, slot: usize) -> Vec<Pick> {
        self.collect_greedy(flight, slot).unwrap()
    }
}

impl ChainSubject for Engine {
    fn set_table(&mut self, slot: usize, row: &[u32]) {
        self.set_table_row(slot, row).unwrap();
    }
    fn reset(&mut self, slot: usize) {
        self.reset_slot(slot).unwrap();
    }
    fn prompt(&mut self, rows: &[StepRow], width: usize) {
        self.step(rows, width).unwrap();
    }
    fn unchained(&mut self, rows: &[StepRow], draws: &Draws) -> Vec<Pick> {
        self.select_pick_slot(0);
        let mut picks = self.step_picks(rows).unwrap();
        for ((row, _), drawn) in draws.iter().zip(self.sampled_picks(draws).unwrap()) {
            picks[*row as usize] = drawn;
        }
        picks
    }
    fn submit(
        &mut self,
        rows: &[StepRow],
        chain: Option<(usize, Vec<u32>)>,
        draws: &Draws,
        slot: usize,
    ) -> CardStepFlight {
        self.submit_picks(rows, chain, draws, slot).unwrap()
    }
    fn collect(&self, flight: &CardStepFlight, slot: usize) -> Vec<Pick> {
        self.collect_picks(flight, slot).unwrap()
    }
}

fn limits() -> EngineLimits {
    let max_blocks = CHAINED_POSITIONS.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
    EngineLimits {
        seats: CHAINED_SEATS,
        pool_blocks: CHAINED_SEATS * max_blocks,
        max_blocks,
        max_rows: 64,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    }
}

/// The seats of round `r` in call order: one seat sits out each stretch of 25 rounds after the first, and the order reverses
/// in the second half of every 50.
fn schedule(r: usize) -> Vec<usize> {
    let sitting = (r >= 25).then_some((r / 25) % CHAINED_SEATS);
    let mut seats: Vec<usize> = (0..CHAINED_SEATS).filter(|s| Some(*s) != sitting).collect();
    if r % 50 >= 25 {
        seats.reverse();
    }
    seats
}

fn row(slot: usize, token: u32, position: usize) -> StepRow {
    StepRow {
        slot: slot as u32,
        token,
        position: position as u32,
    }
}

/// Fills the seats with their prompts and answers each seat's first decode token and position.
fn prepare<S: ChainSubject>(subject: &mut S, vocabulary: u64) -> (Vec<u32>, Vec<usize>) {
    let max_blocks = limits().max_blocks;
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut first = Vec::new();
    for slot in 0..CHAINED_SEATS {
        let table: Vec<u32> = (0..max_blocks)
            .map(|b| (slot * max_blocks + b) as u32)
            .collect();
        subject.set_table(slot, &table);
        subject.reset(slot);
        let tokens: Vec<u32> = (0..=PROMPT)
            .map(|_| 1 + (next() % (vocabulary - 1)) as u32)
            .collect();
        let rows: Vec<StepRow> = (0..PROMPT).map(|p| row(slot, tokens[p], p)).collect();
        subject.prompt(&rows, PROMPT);
        first.push(tokens[PROMPT]);
    }
    (first, vec![PROMPT; CHAINED_SEATS])
}

/// **The rows of round `r` that are drawn**, `seats` its seats in the rows' order: none where `drawn` is off, else the rounds
/// go greedy, every second seat drawn, every seat drawn and every seat drawn under a soft-cap, in turn; a seat has its own
/// temperature, nucleus, top-k bound and seed.
fn draws_of(drawn: bool, r: usize, seats: &[usize]) -> Vec<(u32, SamplingParamsRepr)> {
    (0_u32..)
        .zip(seats)
        .filter(|&(_, &seat)| {
            drawn
                && match r % 4 {
                    0 => false,
                    1 => seat % 2 == 1,
                    _ => true,
                }
        })
        .map(|(row, &seat)| {
            let params = SamplingParamsRepr {
                temperature: [0.7, 1.0, 1.3][seat % 3],
                top_p: [0.95, 0.8][seat % 2],
                top_k: [0, 40, 5][seat % 3],
                soft_cap: if r % 4 == 3 { 30.0 } else { 0.0 },
                seed: 0x9E37_79B9 + seat as u64,
                position: r as u64,
            };
            (row, params)
        })
        .collect()
}

/// The unchained road: every round's picks by seat, and the tokens each seat was given each round.
fn unchained_run<S: ChainSubject>(
    subject: &mut S,
    vocabulary: u64,
    drawn: bool,
) -> (Rounds, Vec<Vec<u32>>, Vec<Pick>) {
    let (mut token, mut position) = prepare(subject, vocabulary);
    let mut picks = Vec::new();
    let mut given = Vec::new();
    for r in 0..ROUNDS {
        let seats = schedule(r);
        let rows: Vec<StepRow> = seats
            .iter()
            .map(|&s| row(s, token[s], position[s]))
            .collect();
        let answered = subject.unchained(&rows, &draws_of(drawn, r, &seats));
        let mut by_seat = vec![None; CHAINED_SEATS];
        given.push(token.clone());
        for (&s, pick) in seats.iter().zip(&answered) {
            by_seat[s] = Some(*pick);
            token[s] = pick[0];
            position[s] += 1;
        }
        picks.push(by_seat);
    }
    let rows: Vec<StepRow> = (0..CHAINED_SEATS)
        .map(|s| row(s, token[s], position[s]))
        .collect();
    let after = subject.unchained(&rows, &[]);
    (picks, given, after)
}

fn chained_matches_unchained<S: ChainSubject>(
    subject: &mut S,
    vocabulary: u64,
    drawn: bool,
    label: &str,
) {
    let (want, given, want_after) = unchained_run(subject, vocabulary, drawn);
    let (mut token, mut position) = prepare(subject, vocabulary);
    let mut flights: VecDeque<(CardStepFlight, usize, Vec<usize>)> = VecDeque::new();
    let mut got: Rounds = Vec::new();
    let collect = |subject: &S,
                   flights: &mut VecDeque<(CardStepFlight, usize, Vec<usize>)>,
                   got: &mut Rounds| {
        let (flight, slot, seats) = flights.pop_front().unwrap();
        let answered = subject.collect(&flight, slot);
        let mut by_seat = vec![None; CHAINED_SEATS];
        for (&s, pick) in seats.iter().zip(&answered) {
            by_seat[s] = Some(*pick);
        }
        got.push(by_seat);
    };
    let mut previous: Option<Vec<usize>> = None;
    for (r, given_now) in given.iter().enumerate() {
        let seats = schedule(r);
        let mut sources = Vec::new();
        let mut rows = Vec::new();
        for &s in &seats {
            let source = previous
                .as_ref()
                .and_then(|p| p.iter().position(|&x| x == s))
                .map_or(CHAIN_SOURCE_NONE, |at| at as u32);
            sources.push(source);
            rows.push(row(
                s,
                if source == CHAIN_SOURCE_NONE {
                    given_now[s]
                } else {
                    0
                },
                position[s],
            ));
            position[s] += 1;
        }
        let plan = previous.as_ref().map(|_| ((r + 1) & 1, sources));
        let flight = subject.submit(&rows, plan, &draws_of(drawn, r, &seats), r & 1);
        flights.push_back((flight, r & 1, seats.clone()));
        previous = Some(seats);
        // two rounds are in flight: the older one is collected behind the newer one's enqueue
        if flights.len() == 2 {
            collect(subject, &mut flights, &mut got);
        }
    }
    while !flights.is_empty() {
        collect(subject, &mut flights, &mut got);
    }
    for r in 0..ROUNDS {
        for s in 0..CHAINED_SEATS {
            if let Some(token_picked) = got[r][s] {
                token[s] = token_picked[0];
            }
            assert_eq!(got[r][s], want[r][s], "{label}: round {r} seat {s}");
        }
    }
    let rows: Vec<StepRow> = (0..CHAINED_SEATS)
        .map(|s| row(s, token[s], position[s]))
        .collect();
    let after = subject.unchained(&rows, &[]);
    assert_eq!(
        after, want_after,
        "{label}: the next unchained step of every seat"
    );
    eprintln!(
        "{label}: {ROUNDS} rounds of up to {CHAINED_SEATS} seats, chained picks equal the unchained picks"
    );
}

#[test]
#[ignore = "opens card 0"]
fn dense_chained_picks_are_the_unchained_picks() {
    let path = std::env::var("TENTA_BIELIK").unwrap_or_else(|_| bielik_file().to_owned());
    let Some(mut file) = open_model(&path) else {
        return;
    };
    let card = Driver::load().unwrap().open(0).expect("open card 0");
    let mut engine = DenseEngine::from_gguf(&card, &mut file, limits(), Some(LAYERS)).unwrap();
    chained_matches_unchained(&mut engine, 32_000, false, "dense");
    chained_matches_unchained(&mut engine, 32_000, true, "dense, drawn");
}

/// **A dense tensor group's chained picks are its unchained picks** (ABI 44 group 41 on a pair, AMD's design): Bielik 7B
/// whole on cards 0 and 1, each rank queueing its pass and making the picks on its own card with no host turn between
/// two rounds, under the BF16 and the `f32` wire; every round's picks are the group's unchained picks (rank zero's
/// head), and the group answers a round only where both ranks picked the same.
#[test]
#[ignore = "opens cards 0 and 1"]
fn dense_group_chained_picks_are_the_unchained_picks() {
    let path = std::env::var("TENTA_BIELIK").unwrap_or_else(|_| bielik_file().to_owned());
    if open_model(&path).is_none() {
        return;
    }
    let driver = Driver::load().unwrap();
    let cards: Vec<_> = (0..2)
        .map(|ordinal| driver.open(ordinal).expect("a card of the pair"))
        .collect();
    for wire in [ExchangeWire::Bf16, ExchangeWire::F32] {
        let mut group = TensorGroup::<DenseEngine>::load(
            &cards,
            std::path::Path::new(&path),
            limits(),
            None,
            Some(wire),
        )
        .unwrap();
        chained_matches_unchained(
            &mut group,
            32_000,
            false,
            &format!("dense pair {}", wire.name()),
        );
    }
}

#[test]
#[ignore = "opens card 0"]
fn hybrid_chained_picks_are_the_unchained_picks() {
    let path = std::env::var("TENTA_QWEN_Q4K").unwrap_or_else(|_| qwen_q4k_file().to_owned());
    let Some(mut file) = open_model(&path) else {
        return;
    };
    let card = Driver::load().unwrap().open(0).expect("open card 0");
    let mut engine = Engine::from_gguf(&card, &mut file, limits(), Some(LAYERS)).unwrap();
    chained_matches_unchained(&mut engine, 240_000, false, "hybrid");
    chained_matches_unchained(&mut engine, 240_000, true, "hybrid, drawn");
}

/// A llama model of random Q4_K weights (two layers) whose embedding row of token [`NAN_TOKEN`] is NaN (its blocks' scale
/// half is a NaN): a seat fed that token has a row of nothing but NaN logits, whose greedy pick is the no-token value.
struct NanEmbedding {
    shape: DenseShape,
}

const NAN_TOKEN: u32 = 7;

impl WeightSource for NanEmbedding {
    fn scalar(&mut self, _name: &str) -> Result<Option<f32>, EngineError> {
        Ok(None)
    }
    fn mxfp4(
        &mut self,
        name: &str,
    ) -> Result<tenta_backend_nvidia::engine::Mxfp4Weight, EngineError> {
        Err(EngineError(format!("{name}: no MXFP4 here")))
    }
    fn kind(&mut self, _name: &str) -> Result<WeightKind, EngineError> {
        Ok(WeightKind::Q4K)
    }
    fn kquant(&mut self, name: &str) -> Result<KQuantWeight, EngineError> {
        let s = &self.shape;
        let (attention, kv) = (s.q_heads * s.head_dim, s.kv_heads * s.head_dim);
        let tensor = name.rsplit('.').nth(1).unwrap_or(name);
        let (k, n) = match tensor {
            "token_embd" | "output" => (s.hidden, s.vocabulary),
            "attn_q" => (s.hidden, attention),
            "attn_k" | "attn_v" => (s.hidden, kv),
            "attn_output" => (attention, s.hidden),
            "ffn_gate" | "ffn_up" => (s.hidden, s.feed_forward),
            "ffn_down" => (s.feed_forward, s.hidden),
            other => return Err(EngineError(format!("{name}: no tensor {other}"))),
        };
        let mut state = name.bytes().fold(0x9e37_79b9_7f4a_7c15_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let blocks_per_row = k as usize / 256;
        let mut raw = Vec::with_capacity(n as usize * blocks_per_row * 144);
        for row in 0..n as usize {
            for _ in 0..blocks_per_row {
                for _ in 0..2 {
                    let half = if tensor == "token_embd" && row == NAN_TOKEN as usize {
                        0x7e00_u16
                    } else {
                        0x1c00 + (next() % 0x800) as u16
                    };
                    raw.extend_from_slice(&half.to_le_bytes());
                }
                raw.extend((0..140).map(|_| next() as u8));
            }
        }
        Ok(KQuantWeight { raw, k, n })
    }
    fn bf16(&mut self, name: &str) -> Result<Vec<u8>, EngineError> {
        Err(EngineError(format!("{name}: no BF16 here")))
    }
    fn f32s(&mut self, _name: &str) -> Result<Vec<u8>, EngineError> {
        Ok((0..self.shape.hidden)
            .flat_map(|_| 1.0f32.to_le_bytes())
            .collect())
    }
}

/// **A chained round behind a row of nothing but NaN leaves every other row bit-equal to the unchained road**: a round of
/// `seats` seats in which the middle seat (seat `seats / 2`) is fed the NaN-embedding token answers the no-token pick for that seat; the round chained
/// behind it (every row `PREVIOUS_PICK`, the NaN seat's token fed as 0 by `chain_ids`) answers every healthy seat the pick
/// the unchained road answers, and the healthy seats' next unchained step is bit-equal to the run that never chained.
/// The no-token seat's own second row is undefined and is not compared (the plugin answers it as the no-token record; the
/// host ends that seat's request). Two seats and five seats. The host loop cannot be made to produce a NaN row of its own
/// accord (no served model has one), so this engine-level round is the case's proof next to the unchained pick rule of the
/// kernel check and the plugin's unit test of the rewrite.
fn no_token_row_round(seats: usize) {
    let shape = DenseShape {
        layers: 2,
        hidden: 512,
        q_heads: 16,
        kv_heads: 2,
        head_dim: 64,
        rope_base: 10_000.0,
        eps: 1e-5,
        feed_forward: 768,
        vocabulary: 512,
    };
    let mut source = NanEmbedding { shape };
    let card = Driver::load().unwrap().open(0).expect("open card 0");
    let max_blocks = 4;
    let limits = EngineLimits {
        seats,
        pool_blocks: seats * max_blocks,
        max_blocks,
        max_rows: 64,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut engine =
        DenseEngine::from_source_kv(&card, &shape, &mut source, limits, None, false).unwrap();
    let nan_seat = seats / 2;
    let prepare = |engine: &mut DenseEngine| -> Vec<u32> {
        let mut tokens = Vec::new();
        for slot in 0..seats {
            let table: Vec<u32> = (0..max_blocks)
                .map(|b| (slot * max_blocks + b) as u32)
                .collect();
            engine.set_table_row(slot, &table).unwrap();
            let (a, b) = (10 + slot as u32, 100 + 3 * slot as u32);
            engine.step(&[row(slot, a, 0), row(slot, b, 1)], 2).unwrap();
            tokens.push(if slot == nan_seat {
                NAN_TOKEN
            } else {
                200 + slot as u32
            });
        }
        tokens
    };
    // the unchained road: round one, round two with the picks fed back (token 0 for the no-token seat), round three
    let given = prepare(&mut engine);
    let rows1: Vec<StepRow> = (0..seats).map(|s| row(s, given[s], 2)).collect();
    engine.select_pick_slot(0);
    let want1 = engine.step_picks(&rows1).unwrap();
    assert_eq!(
        want1[nan_seat][0],
        u32::MAX,
        "the NaN row answers the no-token pick"
    );
    assert_eq!(want1[nan_seat][1], 0, "no candidate");
    let fed: Vec<u32> = want1
        .iter()
        .map(|pick| if pick[0] == u32::MAX { 0 } else { pick[0] })
        .collect();
    let rows2: Vec<StepRow> = (0..seats).map(|s| row(s, fed[s], 3)).collect();
    let want2 = engine.step_picks(&rows2).unwrap();
    let rows3: Vec<StepRow> = (0..seats)
        .filter(|s| *s != nan_seat)
        .map(|s| row(s, want2[s][0], 4))
        .collect();
    let want3 = engine.step_picks(&rows3).unwrap();
    // the chained road
    let given = prepare(&mut engine);
    let rows1: Vec<StepRow> = (0..seats).map(|s| row(s, given[s], 2)).collect();
    let first = engine.submit_picks(&rows1, None, &[], 0).unwrap();
    let plan = (0, (0..seats as u32).collect::<Vec<u32>>());
    let rows2: Vec<StepRow> = (0..seats).map(|s| row(s, 0, 3)).collect();
    let second = engine.submit_picks(&rows2, Some(plan), &[], 1).unwrap();
    let got1 = engine.collect_picks(&first, 0).unwrap();
    let got2 = engine.collect_picks(&second, 1).unwrap();
    assert_eq!(got1, want1, "{seats} seats: round one");
    for s in (0..seats).filter(|s| *s != nan_seat) {
        assert_eq!(
            got2[s], want2[s],
            "{seats} seats: seat {s} behind the no-token row"
        );
    }
    let rows3: Vec<StepRow> = (0..seats)
        .filter(|s| *s != nan_seat)
        .map(|s| row(s, got2[s][0], 4))
        .collect();
    engine.select_pick_slot(0);
    let got3 = engine.step_picks(&rows3).unwrap();
    assert_eq!(
        got3, want3,
        "{seats} seats: the healthy seats' next unchained step"
    );
}

#[test]
#[ignore = "opens card 0"]
fn a_no_token_row_among_two_seats_leaves_the_other_bit_equal() {
    no_token_row_round(2);
}

#[test]
#[ignore = "opens card 0"]
fn a_no_token_row_among_five_seats_leaves_the_others_bit_equal() {
    no_token_row_round(5);
}
