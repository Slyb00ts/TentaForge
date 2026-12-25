// =============================================================================
// File: hybrid_cut_card_tests.rs
// Description: A prompt pass of a recurrent model without a routed stream (Qwen3.8 27B, Qwen3.5 0.8B) that stops at a
//              layer's end for a decode round, on one card as a server loads it: the prompt's rows and the decoder's have
//              the bits of a prompt written whole, also where another seat's prompt takes a stopped call's place, under the
//              FP8 prompt mode and with the seat's oldest blocks coming back from the host store; and a drafter attached to
//              it proposes what it proposes behind a prompt written whole.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::hybrid_cut_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::vision_card_tests::{Host, Resident};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{PrecisionRoleRepr, WorkspacePolicyRepr, precision_role};

/// The rows of a whole prompt call.
const CHUNK: usize = crate::kernels::working::CHUNK_TOKENS;
/// The rows of the prompt's last call.
const LAST: usize = 40;
/// Steps of the decoder beside it.
const DECODES: usize = 24;
/// The one byte budget of the load.
const POOL: u64 = 2 << 30;

/// **What is loaded and how long its prompt is**: `calls` whole calls of `chunk` rows and one of [`LAST`], and from the
/// third call on `spill` of the seat's oldest blocks moved to the host store before each.
struct Load {
    file: &'static str,
    drafter: Option<(&'static str, &'static str)>,
    chunk: usize,
    calls: usize,
    plan: Vec<PrecisionRoleRepr>,
    spill: u64,
}

impl Load {
    fn of(file: &str) -> Self {
        Self {
            file: tenta_test_models::path(file),
            drafter: None,
            chunk: CHUNK,
            calls: 2,
            plan: Vec::new(),
            spill: 0,
        }
    }
}

/// A role the load is refused without.
fn required(role: u32, encoding: u32, parameter: u64) -> PrecisionRoleRepr {
    PrecisionRoleRepr::request(
        role,
        PrecisionRoleRepr::REQUIRED,
        encoding,
        [parameter, 0, 0, 0],
    )
}

/// How the prompt is written: every call whole, every call under a budget of a millisecond, or that and its last whole
/// call left at its third stop for another seat's prompt.
#[derive(Clone, Copy, PartialEq, Eq)]
enum How {
    Whole,
    Cut,
    Abandoned,
}

/// What a run answered, as bits, and how often each call stopped.
#[derive(Default)]
struct Answer {
    prompt: Vec<Vec<u32>>,
    steps: Vec<Vec<u32>>,
    other: Vec<u32>,
    stops: Vec<usize>,
    drafts: Vec<Vec<u32>>,
}

struct Rig {
    host: Host,
    text: Resident,
    vocabulary: usize,
    prompt: Vec<u32>,
    decoder: Vec<u32>,
    other: Vec<u32>,
    chunk: usize,
    spill: u64,
    drafts: bool,
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

impl Rig {
    fn call(&mut self, slot: u32, first: usize, tokens: &[u32], cut_ms: u16) -> Option<Vec<u32>> {
        let row = self.host.prefill_cut(
            &self.text,
            slot,
            first as u64,
            tokens,
            cut_ms,
            self.vocabulary,
        );
        row.map(|row| {
            assert!(
                row.iter().all(|value| value.is_finite()),
                "a row of numbers"
            );
            bits(&row)
        })
    }

    fn decode(&mut self, answer: &mut Answer) {
        let at = answer.steps.len();
        if at < DECODES {
            let (token, position) = (self.prompt[at], (self.decoder.len() + at) as u64);
            let row = self
                .host
                .step(&self.text, 1, token, position, self.vocabulary);
            answer.steps.push(bits(&row.expect("a decode step")));
        }
    }

    fn run(&mut self, how: How) -> Answer {
        let budget = u16::from(how != How::Whole);
        let mut answer = Answer::default();
        for (slot, length) in [
            (0, self.prompt.len()),
            (1, self.decoder.len() + DECODES),
            (2, self.other.len()),
        ] {
            self.host.fresh_seat(&self.text, slot, length as u64 + 16);
        }
        let decoder = self.decoder.clone();
        self.call(1, 0, &decoder, 0).expect("the decoder's prompt");
        let (prompt, other) = (self.prompt.clone(), self.other.clone());
        let (chunk, last) = (self.chunk, prompt.len() / self.chunk);
        for (at, tokens) in prompt.chunks(chunk).enumerate() {
            if at > 1 && self.spill > 0 {
                let seat = self.host.seat(&self.text, 0);
                let moved = self.host.adapter.spill_seat(&seat, self.spill);
                assert_eq!(moved.expect("a spill"), self.spill, "before call {at}");
                assert_eq!(self.stored(), self.spill, "before call {at}");
            }
            let mut stops = 0;
            let row = loop {
                if let Some(row) = self.call(0, at * chunk, tokens, budget) {
                    break row;
                }
                stops += 1;
                self.decode(&mut answer);
                if how == How::Abandoned && at + 1 == last && stops == 3 {
                    answer.other = loop {
                        if let Some(row) = self.call(2, 0, &other, budget) {
                            break row;
                        }
                        self.decode(&mut answer);
                    };
                }
            };
            // the card has room, so the blocks come back beside the pass and are the card's from the next word on: a whole
            // pass reads them in the store to its end, a stopped one in its first part alone
            if at > 1 && self.spill > 0 {
                let left = if stops == 0 { self.spill } else { 0 };
                assert_eq!(self.stored(), left, "behind call {at}, {stops} stops");
            }
            answer.prompt.push(row);
            answer.stops.push(stops);
        }
        if how == How::Whole {
            answer.other = self.call(2, 0, &other, 0).expect("the other prompt");
        }
        while answer.steps.len() < DECODES {
            self.decode(&mut answer);
        }
        if self.drafts {
            answer.drafts = [0, 1].map(|slot| self.draft(slot)).to_vec();
        }
        answer
    }

    /// The blocks of the prompt's seat that lie in the host store.
    fn stored(&self) -> u64 {
        let cards = executor::host_tier_for_a_test(self.text.model.0.raw, 0);
        let (_, (_, stored, _), _) = cards.expect("the card's pool")[0];
        stored as u64
    }

    fn draft(&mut self, slot: u32) -> Vec<u32> {
        let seat = self.host.seat(&self.text, slot);
        let mut proposals = [0; 7];
        let adapter = &mut self.host.adapter;
        let written = adapter
            .draft(self.text.executable, &seat, self.prompt[0], &mut proposals)
            .expect("a draft");
        assert!(written > 0, "seat {slot} has no context to draft from");
        proposals[..written as usize].to_vec()
    }
}

/// **A stopped prompt pass answers the whole pass's bits** (ABI 80): from position zero, from a seat's state and with a
/// call shorter than its pass, a decoder's step between every two parts; and a call whose place another seat's prompt
/// took begins again, its seat's state as it was. A `drafter` proposes the same from either prompt; a call whose captures
/// wait in its stash runs whole.
///
/// **Mutation caught:** the residual rows not kept (the decoder's pass writes over them); the segments walking the seat's
/// own record; a kept cut continued for another seat's call; the drafter's projected context not kept, or its ring moved by
/// a call that stopped.
fn a_stopped_prompt_answers_the_whole_prompts_bits(load: Load) {
    let Load {
        file,
        drafter,
        chunk,
        calls,
        mut plan,
        spill,
    } = load;
    let length = calls * chunk + LAST;
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    let native = PrecisionRoleRepr::NATIVE;
    plan.push(required(precision_role::POOL_ACCOUNTING, native, 1));
    if spill > 0 {
        plan.push(required(precision_role::KV_HOST_STORE, native, 1 << 30));
    }
    host.plan = Some(plan);
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, POOL));
    let path = std::path::Path::new(file);
    let window = (length as u64 + 1_024).next_multiple_of(2_048);
    let loaded = try_load_qwen_spanning(&mut host, path, 4, window, false, chunk as u64);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    if let Some((id, directory)) = drafter {
        let directory = std::path::Path::new(directory);
        executor::attach_pinned_dflash_for_a_test(text.model.0.raw, id, directory)
            .expect("the drafter attached");
    }
    let workspace = host.seat(&text, 0);
    for slot in 0..3 {
        let answer = host.adapter.acquire_seat(&workspace).expect("an answer");
        assert_eq!(answer.seat, slot, "the lowest free id");
    }
    let prompt = prompts.concat().into_iter().cycle().take(length).collect();
    let mut rig = Rig {
        host,
        text,
        vocabulary,
        prompt,
        decoder: prompts[2].clone(),
        other: prompts[1].clone(),
        chunk,
        spill,
        drafts: drafter.is_some(),
    };
    let whole = rig.run(How::Whole);
    assert_eq!(whole.stops, vec![0; calls + 1], "no budget, no stop");
    for how in [How::Cut, How::Abandoned] {
        let cut = rig.run(how);
        println!(
            "hybrid_cut file={file} chunk={chunk} spill={spill} drafter={} abandoned={} stops={:?} drafts={:?}",
            drafter.is_some(),
            how == How::Abandoned,
            cut.stops,
            cut.drafts
        );
        let (tail, calls) = cut.stops.split_last().expect("the calls");
        assert!(calls.iter().all(|&stops| stops >= 3), "{:?}", cut.stops);
        assert_eq!(*tail == 0, drafter.is_some(), "{:?}", cut.stops);
        assert!(cut.drafts == whole.drafts, "{file}: the proposals");
        assert!(cut.prompt == whole.prompt, "{file}: the prompt's rows");
        assert!(cut.steps == whole.steps, "{file}: the decoder's rows");
        if how == How::Abandoned {
            assert!(cut.other == whole.other, "{file}: the other prompt's row");
        }
    }
    drop(rig);
    executor::reset();
}

#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-Q4_K_M.gguf; card 0 under its lock"]
fn a_stopped_prompt_of_qwen38_27b_answers_the_whole_prompts_bits() {
    a_stopped_prompt_answers_the_whole_prompts_bits(Load::of("bench/qwen38-27b-Q4_K_M.gguf"));
}

#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-Q4_K_M.gguf and its DFlash 2 drafter; card 0 under its lock"]
fn a_stopped_prompt_of_qwen38_27b_leaves_its_drafter_the_whole_prompts_context() {
    let id = "mirai-qwen3.8-27b-dflash2";
    let directory = tenta_test_models::path("drafter-cache/mirai-qwen3.8-27b-dflash2");
    a_stopped_prompt_answers_the_whole_prompts_bits(Load {
        drafter: Some((id, directory)),
        ..Load::of("bench/qwen38-27b-Q4_K_M.gguf")
    });
}

/// The host store of a default start: the seat's oldest blocks move back to the card between two parts of a stopped call,
/// which reads them in the store before and on the card behind.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-Q4_K_M.gguf; card 0 under its lock"]
fn a_stopped_prompt_with_blocks_in_the_host_store_answers_the_whole_prompts_bits() {
    a_stopped_prompt_answers_the_whole_prompts_bits(Load {
        calls: 5,
        spill: 8,
        ..Load::of("bench/qwen38-27b-Q4_K_M.gguf")
    });
}

/// The FP8 prompt mode over a half-precision cache (`--kv-cache f16`), its call of 2,048 rows. Under the FP8 cache a load
/// has no cut (`stream_layer::CutLoad::fp8_cache`).
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf; card 0 under its lock"]
fn a_stopped_prompt_of_the_fp8_mode_answers_the_whole_prompts_bits() {
    use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_FP16};
    let plan = [
        (precision_role::PROMPT_ACTIVATION, PLAN_FP8_E4M3),
        (precision_role::ATTENTION_QK, PLAN_FP8_E4M3),
        (precision_role::ATTENTION_PV, PLAN_FP8_E4M3),
        (precision_role::KV_CACHE_KEY, PLAN_FP16),
        (precision_role::KV_CACHE_VALUE, PLAN_FP16),
    ];
    a_stopped_prompt_answers_the_whole_prompts_bits(Load {
        chunk: crate::kernels::precision::FP8_PROMPT_PASS,
        plan: plan.map(|(role, code)| required(role, code, 0)).to_vec(),
        ..Load::of("bench/qwen38-27b-mxfp4-w4a4.gguf")
    });
}

#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf; card 0 under its lock"]
fn a_stopped_prompt_of_qwen35_0_8b_answers_the_whole_prompts_bits() {
    a_stopped_prompt_answers_the_whole_prompts_bits(Load::of("bench/Qwen3.5-0.8B-Q4_K_M.gguf"));
}
