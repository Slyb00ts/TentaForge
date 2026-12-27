// =============================================================================
// File: hybrid.rs
// Description: The hybrid Metal engine (TF-P02-077): the seats of a Qwen3.5-style decoder — blocks
//              of gated-delta-rule recurrence between full-attention blocks — run over a sealed
//              ADR-0016 mixed arena, prompt and continuation, with one shared paged f16 key-value
//              pool for the attention blocks and each seat's own f32 state and convolution window
//              for the recurrent ones.
// Example: let mut engine = HybridEngine::new(&device, &metadata, constants, weights_base, seats, None)?;
//          let logits = engine.step_from(&device, &arena, 0, 0, &tokens, 512)?;
// =============================================================================

//! **What this is.** The plan is the neutral `tenta_schedule::mixed::mixed_plan`, read from the
//! metadata the arena was sealed against and admitted at this backend's strides: every product
//! reads its plane in place from the arena, interleaved by the plane's own group shift, and every
//! dispatch goes through [`KernelSet`]'s checked constructors. A pass is one command buffer.
//!
//! **One block, as the CPU reference (`tenta_reference::qwen35`) computes it.**
//!
//! - *Full attention.* `attn_q` answers `[query | gate]` per head (a gated block) or the query
//!   alone; the query and key heads are RMS-normalised by their own weights, the first
//!   `rotary_dim` elements of each head turn (element `i` with `i + rotary_dim / 2`), the cache
//!   takes the keys and values in f16, and a gated block multiplies the attention's output by the
//!   logistic of its gate.
//! - *Recurrence.* `attn_qkv` answers the query, key and value blocks the convolution (`conv_kernel`
//!   taps, then SiLU) runs over, carrying its window across calls; query and key heads are
//!   L2-normalised; the gated delta rule advances the state; each value head's output is
//!   RMS-normalised by `ssm_norm` and multiplied by `silu(z)`, `z` being `attn_gate`'s answer.
//! - *Feed-forward.* `post_attention_norm`, then `down(silu(gate) * up)`.
//!
//! **A recurrent seat does not rewind** (CLAUDE.md, "Models and IR"): a step starts at position
//! zero — the state and window are cleared — or where the seat stands. A pass that fails on the
//! device leaves the state unknown, so the seat then holds nothing and the next step must start at
//! zero; a pass refused before it encoded anything moved no state and leaves the seat where it
//! stood (an ordinary `BUSY` has no effect). The top layers may stream from disk (ADR-0040): a
//! streamed run reads them from two staging slots and cuts its pass at each slot reuse.
//!
//! **Seats** (TF-P02-077 slice S3). The attention blocks' caches are one pool shared by every seat
//! through `crate::seats::SeatPool`, as on the dense engine. Each seat owns its recurrent states and
//! windows; the buffers of the seat a pass runs for sit in the engine's persistent set at the
//! recurrent layers' places, and the other seats' wait beside it. Bringing a seat in moves buffer
//! handles, not bytes, so a pass reads its own seat's state at the same slots whichever seat it is.

use crate::device::{MetalBatch, MetalBuffer, MetalDevice, MetalView, MetalViewMut};
use crate::engine::{
    ATTENTION_PROMPT_MIN_ROWS, ArenaView, EngineStream, LayerSource, PassAnswers, PickBuffers,
    encode_picks, floats, format_of, kernel_block_bytes, narrow, read_answers, stage_picks,
    uploaded,
};
use crate::error::MetalError;
use crate::kernels::KernelSet;
use crate::placement::{
    HYBRID_PASS_ROLES, HybridWidths as Widths, hybrid_pass_rows as pass_rows,
    hybrid_vector_elements as vector_elements,
};
use crate::platform::{ImageCall, Pick};
use crate::refusal::{AppleHandleKind, AppleRefusal, AppleResult};
use crate::shape::{
    AppendShape, AttentionShape, BlockFormat, ConvShape, DeltaShape, ElementwiseShape, GateShape,
    GatherShape, GemmShape, GemvShape, L2NormShape, PagedAppendShape, PreworkShape, RmsNormShape,
    RotaryPairing, RotaryShape,
};
use tenta_pool_runtime::weights::StreamStep;
use tenta_schedule::image_rows::ImageCursor;
use tenta_schedule::imrope::{SeatRope, row_position_ids};
use tenta_schedule::mixed::{MixedPlan, mixed_plan};
use tenta_schedule::plane::{Kind, Plane};

/// **Encodes a product behind a barrier when `ordered`, beside the product before it when not**:
/// the products of a group that share one input write distinct outputs and read nothing the group
/// writes, so only the first of them waits for what came before.
macro_rules! encode_product_dispatch {
    ($batch:expr, $ordered:expr, |$set:ident| $body:expr) => {
        if $ordered {
            $batch.encode(move |$set| $body)?;
        } else {
            $batch.encode_unordered(move |$set| $body)?;
        }
    };
}

/// **The model files whose prompts this engine has been shown to answer the same cut at any multiple
/// of 16 positions** (ABI 63 `FLAG_STANDING_CUT_EXACT`), by the SHA-256 of the file: each row is a
/// file both permanent tests ran on, `*_a_prompt_cut_at_its_last_16_point_answers_the_uncut_prompts_rows`
/// and `*_the_cuts_the_host_can_make_answer_the_uncut_prompts_rows` (plain and FP8 cache, alone and
/// beside another seat; `evidence/TF-P02-104/apple-hybrid-standing-cut-20261120.md`). A file joins
/// with its tests; another file, a re-export of one of these included, answers no row and makes no
/// promise. (The 0.8B's walk is `qwen35_every_cut_the_host_can_make_answers_the_uncut_prompts_rows`;
/// every file also runs `*_a_turn_continued_off_the_grid_answers_the_uncut_prompts_rows`.)
///
/// **Each row names the widest prompt pass its file's tests ran under** (the coordinator's order of 2026-11-24): 256
/// for the tests above, 512 where `*_the_standing_cuts_hold_at_a_512_pass` also passed (the 16-point lengths cut at
/// 512, the host's cuts walked on both sides of the 512 boundary, the continuations up to 448 rows; plain and FP8,
/// alone and beside a seat; `evidence/TF-P02-104/apple-hybrid-standing-cut-512-20261124.md`). A file is never
/// promised a pass wider than its own row.
const STANDING_CUT_TESTED: &[(&str, [u8; 32], usize)] = &[
    (
        "Qwen3.5-0.8B-Q4_K_M.gguf",
        hex32("bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"),
        512,
    ),
    (
        "Qwen3.5-4B-Q4_K_M.gguf",
        hex32("00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"),
        512,
    ),
    (
        "qwen38-27b-Q4_K_M.gguf",
        hex32("31629f53165ab6a7dad8c9847dcfd1fdf55829dac1e6e748f4a68581b0033d34"),
        512,
    ),
    (
        "qwen38-27b-mxfp4-w4a4.gguf",
        hex32("7446d05a736c74692b02060d53b6422478b63e63a4acba87512b4776c2ff584a"),
        512,
    ),
    (
        // the stock `lmstudio-community` file (866 tensors), the one the backend runs
        "qwen38-27b-Q4_K_M.gguf (stock)",
        hex32("e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520"),
        512,
    ),
    (
        "qwen36-27b-NVFP4.gguf",
        hex32("d627e7e4abeac0ddefe92278bc2c37103116ac03e271ce0d44cb7763ded63b3a"),
        512,
    ),
];

/// Thirty-two bytes from sixty-four lowercase hexadecimal digits (a table's constant).
const fn hex32(text: &str) -> [u8; 32] {
    const fn digit(byte: u8) -> u8 {
        match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            _ => panic!("a hexadecimal digit"),
        }
    }
    let bytes = text.as_bytes();
    assert!(bytes.len() == 64, "sixty-four digits");
    let mut out = [0_u8; 32];
    let mut index = 0;
    while index < 32 {
        out[index] = digit(bytes[2 * index]) << 4 | digit(bytes[2 * index + 1]);
        index += 1;
    }
    out
}

/// **Whether a load may promise that a prompt cut at any multiple of 16 answers the uncut prompt's
/// bits**: its file is one the cut tests ran on, the prompt is computed exactly (the W8A8 prompt
/// product's answers are a function of the 256-row grid, so it never promises) in passes no wider
/// than its file's row names, its layers are held in memory (a streamed run has not run the cut
/// tests), and the device answered its open-time probes as the tested one did.
pub(crate) fn promises_standing_cuts(
    source_file: &[u8; 32],
    (prompt_int8, pass): (bool, usize),
    streams: bool,
    device_probed_as_tested: bool,
) -> bool {
    !prompt_int8
        && !streams
        && device_probed_as_tested
        && STANDING_CUT_TESTED
            .iter()
            .any(|(_, hash, tested)| hash == source_file && pass <= *tested)
}

#[cfg(test)]
mod standing_cut_tests {
    /// **A load promises standing cuts only for a tested file, the exact prompt, layers in memory and
    /// the tested device class**; the table's constants are the files' SHA-256 written out.
    /// Mutation: drop one condition, or key the table by anything but the file: this fails.
    #[test]
    fn a_standing_cut_is_promised_for_a_tested_file_alone() {
        let tested = super::STANDING_CUT_TESTED[0].1;
        assert_eq!(
            tested[..4],
            [0xbd, 0x25, 0x87, 0x82],
            "the table reads its digits"
        );
        assert!(super::promises_standing_cuts(
            &tested,
            (false, 256),
            false,
            true
        ));
        assert!(super::promises_standing_cuts(
            &tested,
            (false, 128),
            false,
            true
        ));
        assert!(super::promises_standing_cuts(
            &tested,
            (false, 512),
            false,
            true
        ));
        assert!(
            !super::promises_standing_cuts(&tested, (false, 1024), false, true),
            "a pass wider than the file's row"
        );
        assert!(
            !super::promises_standing_cuts(&tested, (true, 256), false, true),
            "w8a8"
        );
        assert!(
            !super::promises_standing_cuts(&tested, (false, 256), true, true),
            "streamed"
        );
        assert!(
            !super::promises_standing_cuts(&tested, (false, 256), false, false),
            "device"
        );
        assert!(
            !super::promises_standing_cuts(&[0; 32], (false, 256), false, true),
            "a file not tested"
        );
        let mut other = tested;
        other[31] ^= 1;
        assert!(!super::promises_standing_cuts(
            &other,
            (false, 256),
            false,
            true
        ));
        let names: Vec<&str> = super::STANDING_CUT_TESTED.iter().map(|row| row.0).collect();
        assert_eq!(
            names,
            [
                "Qwen3.5-0.8B-Q4_K_M.gguf",
                "Qwen3.5-4B-Q4_K_M.gguf",
                "qwen38-27b-Q4_K_M.gguf",
                "qwen38-27b-mxfp4-w4a4.gguf",
                "qwen38-27b-Q4_K_M.gguf (stock)",
                "qwen36-27b-NVFP4.gguf"
            ]
        );
        let passes: Vec<usize> = super::STANDING_CUT_TESTED.iter().map(|row| row.2).collect();
        assert_eq!(passes, [512, 512, 512, 512, 512, 512]);
    }
}

/// Where a product's weights are when its dispatch is encoded.
#[derive(Clone, Copy)]
enum PlaneAt<'s> {
    /// A view of the arena held in memory (or of any other buffer the caller viewed).
    View(MetalView<'s>),
    /// `bytes` at `offset` of the pass's set buffer `index`: a streamed layer's staging slot.
    Slot {
        index: usize,
        offset: usize,
        bytes: usize,
    },
}

fn malformed(reason: String) -> AppleRefusal {
    AppleRefusal::ModelManifest(reason)
}

/// A pass of at most this many rows commits its command buffer every [`FLUSH_LAYERS`] layers.
pub(crate) const FLUSH_MAX_ROWS: usize = 32;
pub(crate) const FLUSH_LAYERS: usize = 8;

/// **The recurrent layers a commit's replay runs side by side** (`HybridEngine::replay`): each has rows of its own in the
/// replay's scratch, so three groups of a 30-layer model stand behind three barriers a stage and not thirty.
const REPLAY_LANES: usize = 10;

/// Prints one pass's stage times: the spans of its command buffers summed under the stage each
/// ended (`stages[i]` names `spans[i]`), in the order the stages first appear, after the position each
/// run's seat stood at when the pass began (`from`, the context its rows attend over beside their own).
fn report_stage_times(
    stages: &[&'static str],
    spans: &[f64],
    (rows, from): (usize, &[usize]),
    total: f64,
) {
    let mut sums: Vec<(&str, f64)> = Vec::new();
    for (name, span) in stages.iter().zip(spans) {
        match sums.iter_mut().find(|(known, _)| known == name) {
            Some((_, sum)) => *sum += span,
            None => sums.push((name, *span)),
        }
    }
    let parts: Vec<String> = sums
        .iter()
        .map(|(name, sum)| format!("{name} {:.2}", sum * 1e3))
        .collect();
    eprintln!(
        "stage times, {rows} rows from {from:?}, ms: {} | stages {:.2} of {:.2} on the device",
        parts.join(", "),
        sums.iter().map(|(_, sum)| sum).sum::<f64>() * 1e3,
        total * 1e3
    );
}

/// **`--diagnostics stage-times` prints, for every pass, the device time of each stage** (the products
/// that read the layers' inputs, the attention or delta rule, the output products, the feed-forward
/// products and the head), to standard error. A diagnostic only: it cuts the command buffer at each
/// stage so the device reports each one's span, and changes no arithmetic. A streamed pass is not cut by stage: it
/// prints each round's cut (its wait on the device) and stage-in (blocks, bytes, wall time) instead
/// (`crate::kv_stream::encode_layer`).
fn stage_times() -> bool {
    crate::diagnostics::get().stage_times
}

/// **The `dump-features` recorder of an engine of `layers` layers `hidden` wide**, or `None` when the
/// instrument is off — or when the model has no layer past the DSpine target layers, refused on
/// standard error by name and nothing recorded.
fn feature_dump_for(layers: usize, hidden: usize) -> Option<Box<crate::feature_dump::FeatureDump>> {
    use crate::feature_dump::{DSPINE_TARGET_LAYERS, FeatureDump};
    let directory = crate::diagnostics::get().dump_features.clone()?;
    if DSPINE_TARGET_LAYERS.iter().any(|layer| *layer >= layers) {
        eprintln!(
            "tenta dump-features refused: the model has {layers} layers and the DSpine target layers \
             are {DSPINE_TARGET_LAYERS:?}; nothing is recorded"
        );
        return None;
    }
    eprintln!(
        "tenta dump-features dir={} layers={DSPINE_TARGET_LAYERS:?} hidden={hidden}",
        directory.display()
    );
    Some(Box::new(FeatureDump::new(
        directory,
        DSPINE_TARGET_LAYERS.to_vec(),
        hidden,
    )))
}

/// **What the `dump-features` recorder answered for `seat`**, on standard error: the directory a
/// record starting at zero claimed, or why the record was dropped (serving goes on either way).
fn dump_said(seat: usize, outcome: std::io::Result<Option<std::path::PathBuf>>) {
    match outcome {
        Ok(Some(directory)) => eprintln!(
            "tenta dump-features seat={seat} writes {}",
            directory.display()
        ),
        Ok(None) => {}
        Err(error) => eprintln!("tenta dump-features seat={seat} record dropped: {error}"),
    }
}

/// How a pass's rows reach the `dump-features` recorder.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DumpFeed {
    /// Prompt chunks (the prefill words): the pass answers its last row only.
    Prompt,
    /// Decode steps, one row a seat.
    Step,
    /// A verify pass, held until its commit.
    Verify,
}

// The pass's slots, in the order `crate::placement::hybrid_pass_rows` sizes them.
/// **The engine's widths of a plan** (its own, or the constants-free geometry a working set is priced from).
pub(crate) fn widths_of(plan: &MixedPlan) -> Widths {
    let (shape, recurrence) = (plan.shape, plan.recurrence);
    Widths {
        hidden: shape.hidden,
        feed_forward: shape.feed_forward,
        query_heads: shape.query_heads,
        kv_heads: shape.kv_heads,
        head_dim: shape.head_dim,
        rotary_dim: shape.rotary_dim,
        gated: shape.recurrence.is_some(),
        key_heads: recurrence.key_heads,
        value_heads: recurrence.value_heads,
        state: recurrence.state,
        conv_kernel: recurrence.conv_kernel,
        vocabulary: plan.vocabulary,
    }
}

/// **The most bytes a role of the pass's scratch is kept at from pass to pass**
/// ([`crate::pass_scratch::PassScratch::take_within`]): the split attention's partials up to `partials`, their priced
/// figure (`HybridEngine::partials_kept`); the capture up to `capture` (`HybridEngine::capture_kept`);
/// the W8A8 scratch and the image rows as the one-word placeholder of a pass that does not use them; every other role
/// whatever a pass asked.
const fn kept_bound(role: usize, partials: u64, capture: u64) -> u64 {
    match role {
        PARTIALS => partials,
        CAPTURE => capture,
        I8_ACT | I8_SCALE | I8_SUMS | IMAGE_MAP | IMAGE_ROWS => {
            crate::placement::PASS_PLACEHOLDER_BYTES
        }
        _ => u64::MAX,
    }
}

const HIDDEN: usize = 0;
const SPARE: usize = 1;
const NORMED: usize = 2;
const PROJECTED: usize = 3;
const QUERY_PROJECTION: usize = 4;
const KEY: usize = 5;
const VALUE: usize = 6;
const QUERY: usize = 7;
const KEY_NORMED: usize = 8;
const ATTENDED: usize = 9;
const MIXED: usize = 10;
const CONVOLVED: usize = 11;
const Z: usize = 12;
const ALPHA: usize = 13;
const BETA: usize = 14;
const DELTA: usize = 15;
const DELTA_NORMED: usize = 16;
const GATED: usize = 17;
const FFN_GATE: usize = 18;
const FFN_UP: usize = 19;
const ACTIVATED: usize = 20;
/// After the per-token buffers: the last row normalised, the logits, the tokens, the rotary table.
const LAST_NORMED: usize = HYBRID_PASS_ROLES;
const LOGITS: usize = HYBRID_PASS_ROLES + 1;
const TOKENS: usize = HYBRID_PASS_ROLES + 2;
const ROTARY: usize = HYBRID_PASS_ROLES + 3;
/// The half copy of a projection's input, for the matrix-unit products.
const HALF_INPUT: usize = HYBRID_PASS_ROLES + 4;
/// The split decode attention's per-chunk partial records (a word when the pass does not use them).
const PARTIALS: usize = HYBRID_PASS_ROLES + 5;
/// The post-norm hidden rows of every row of the pass, kept for the MTP head (a word otherwise).
const POST_HIDDEN: usize = HYBRID_PASS_ROLES + 6;
/// The residual rows of the layers a DFlash drafter captures, layer after layer.
const CAPTURE: usize = HYBRID_PASS_ROLES + 7;
/// The W8A8 product's scratch: the int8 activations, their scales a token and the int32 sums.
const I8_ACT: usize = HYBRID_PASS_ROLES + 8;
const I8_SCALE: usize = HYBRID_PASS_ROLES + 9;
const I8_SUMS: usize = HYBRID_PASS_ROLES + 10;
/// The image rows a prompt pass substitutes: per row the one-based index of the half row that
/// replaces it (zero for a text row), and the half rows (a word when the pass takes none).
const IMAGE_MAP: usize = HYBRID_PASS_ROLES + 11;
const IMAGE_ROWS: usize = HYBRID_PASS_ROLES + 12;

/// Where one layer's persistent buffers sit in the seat: its key and value caches, or its state
/// and convolution window.
#[derive(Clone, Copy, Debug)]
enum Seat {
    Attention { keys: usize, values: usize },
    Recurrence { state: usize, window: usize },
}

/// **The seats of a hybrid model on the Metal device.**
pub(crate) struct HybridEngine {
    /// **The replays left on the device** (first of the fields: a drop waits for them before any buffer goes).
    replaying: Vec<ReplayFlight>,
    /// The row buffers of the replays waited for, taken by the next ones: a buffer made for a replay is one more change of
    /// the device's residency set to commit before it, 0.1 ms a round.
    replay_rows: Vec<MetalBuffer>,
    kernels: KernelSet,
    /// The tokens no pick of the model's rows answers (ABI 85), masked out of every row the head answers; `None` for
    /// a model that names none.
    pub(crate) suppressed: Option<crate::engine::picks::SuppressedList>,
    plan: MixedPlan,
    widths: Widths,
    /// The RMS norms' epsilon, which also floors the L2 norms' divisor.
    epsilon: f32,
    rope_base: f32,
    /// Where the weights span starts in the arena: every plane offset is relative to it.
    weights_base: usize,
    /// The embedding table's interleave: zero row-major, five the 32-row groups of code 8.
    embedding_group_shift: u32,
    /// The plan's vector arena — norms, convolution weights, decay scales and step biases — on the
    /// device; a layer reads its vectors through views at the plan's offsets.
    vectors: MetalBuffer,
    /// The persistent buffers in layer order, two per layer ([`Seat`]): an attention layer's key
    /// and value caches over the shared pool, and a recurrent layer's state and window of the seat
    /// in [`Self::active`].
    seat: Vec<MetalBuffer>,
    seats: Vec<Seat>,
    /// **The streamed run's state, when layers stream** (ADR-0040): its two staging slots are the last
    /// two buffers of [`Self::seat`], after every layer's pair.
    stream: Option<EngineStream>,
    /// **Every seat's recurrent buffers but the active one's**, by seat, in the order of
    /// [`Self::recurrent`]: `None` where the buffer is in [`Self::seat`] now.
    states: Vec<Vec<Option<MetalBuffer>>>,
    /// The places in [`Self::seat`] of every recurrent state and window, in layer order.
    recurrent: Vec<usize>,
    /// The seat whose recurrent buffers are in [`Self::seat`].
    active: usize,
    /// **Which seats own recurrent buffers**: a seat is a handle, its states and windows are taken
    /// at `acquire_seat` (or at the first word that uses it) and given back at `retire_seat`. The
    /// active seat's buffers are in [`Self::seat`] whether it owns them or not (one set is always
    /// resident, the one a loaded model needs to serve a request); no other seat has any until it
    /// owns them.
    owned: Vec<bool>,
    /// **The workspace's seats over one shared paged pool** (TF-P02-077 slice S3): each seat's
    /// block-table row and the positions it holds; the attention caches above are cut for it.
    pool: crate::seats::SeatPool,
    /// Whether the pass being encoded is a verify pass: products take the multi-row kernels (not
    /// the prefill ones) so that every row is the row a single step answers.
    rows_mode: std::cell::Cell<bool>,
    /// **Whether the passes being encoded are a prompt chunk's** (a group 31/33 chunk not marked a decode row, ABI 65;
    /// the coordinator's decision of 2026-12-03): under the W8A8 plan such a pass takes the int8 product at any row count,
    /// so a prompt's tail under the prompt product's floor is a prompt token's bits, never the decode tile's. Every other
    /// call (a step word, a batch of seats, a verify) is a decode road and leaves it off.
    prompt_rows: bool,
    /// **Whether a pass of one decode row runs its own order** (`lone-decode-row`, role 23; ADR-0050 amendments of
    /// 2026-12-05 and 2026-12-07, and of 2026-12-10 for the Stream program): read by the Stream program alone, whose lone
    /// decode row runs its MLX affine products as `vec_decode_affine_lone_row` (`stream::MetalStream`'s
    /// `lone_row_pass`). Every other pass of this engine runs no product it would change.
    lone_decode_row: bool,
    /// **The operands of the Stream program's prompt expert products** (`prompt-precision`, ADR-0050).
    expert_operands: crate::kernels::ExpertOperands,
    /// Whether the half copy of the current group's shared input has been made: the products of
    /// a group share one conversion, but only if an earlier product of the group made it.
    half_ready: std::cell::Cell<bool>,
    /// The activation that made the next product's half copy has made it (dense engine's `half_given`).
    half_given: std::cell::Cell<bool>,
    /// **The Stream program's bf16 activation road** (ADR-0050 amendment of 2026-12-13): set for the products of a pass
    /// that runs it, each an affine prompt product over bf16 rows into bf16 rows (`stream_product`).
    bf16_words: std::cell::Cell<bool>,
    /// An MXFP4 group's input still to be quantized: the first product of the group sets it, and
    /// the branch of `encode_product_view` that runs consumes it (fused with the half copy where one
    /// is made, alone otherwise).
    qdq_pending: std::cell::Cell<bool>,
    /// Per seat: the buffers of the Shadow record (its verify checkpoint) it holds from a verify to its commit.
    verify: Vec<Option<VerifyBuffers>>,
    /// Per seat: the verify pass it has not committed yet.
    pending: Vec<Option<PendingVerify>>,
    /// **Per seat: the image runs its prompt held and the rows it took** (ABI 38). A seat with no
    /// run turns every row at its sequence index, exactly as before image runs existed.
    ropes: Vec<SeatRope>,
    cursors: Vec<ImageCursor>,
    /// **The model's own MTP head, when attached as a drafter** (TF-P02-096 S4a).
    mtp: Option<Box<MtpState>>,
    /// The post-norm hidden rows of the last pass, made when a head is attached.
    post_hidden: Option<MetalBuffer>,
    /// **The pass's working buffers, kept from pass to pass** (the memory contract's C1.3: one scratch, not a set allocated
    /// every pass): one a role, [`HIDDEN`] to [`IMAGE_ROWS`], each the widest a pass has asked of it, so a pass allocates
    /// only where it is wider than every one before it. The split attention's partials (which grow with the rows' context),
    /// the capture, the W8A8 scratch and the image rows are kept up to [`kept_bound`] and cut for the pass alone past it. A role a pass took out (the post-norm rows the MTP head follows,
    /// the capture a drafter appends) comes back when its reader is done or is cut again.
    scratch: crate::pass_scratch::PassScratch,
    /// **The split attention's partials the scratch keeps**: [`crate::placement::PASS_PARTIALS_KEPT_BYTES`], or a verify's
    /// partials at the pool's window once a drafter is attached ([`Self::keep_verify_partials`]; the coordinator's ruling
    /// of 2026-12-04: the growth is charged with the drafter, and a start that cannot verify keeps none).
    partials_kept: u64,
    /// **A verify's partials at the pool's window** ([`crate::placement::verify_partials_kept_bytes`]), read at the cut.
    verify_partials: u64,
    /// Whether a drafter is attached, so the scratch keeps [`Self::verify_partials`].
    verifies: bool,
    /// **The bytes the capture role is kept at**: the one-word placeholder, or the rows a DFlash drafter's follow reads at
    /// the widest pass once one is attached (`crate::dspine::dflash_capture_bytes`), kept from pass to pass as its charge
    /// prices them.
    capture_kept: u64,
    /// **The prompt passes the engine cuts at a layer's end** (ABI 80): what is kept between their segments.
    cuts: cut::PassCuts,
    /// The prompt pass's rows the scratch was cut for ([`Self::cut_pass_scratch`]), the DFlash drafter's widest follow.
    pass_chunk: u64,
    /// **The Stream program's wide word** (`prompt-pass` `parameters[2]`, one of
    /// [`crate::stream_program::STREAM_WIDE_PASS_WORDS`]): its scratch is cut at it, a lone prompt's joined chunk run
    /// runs in passes of it and several seats' prompt chunks pack into one pass of at most it; `None` none offered.
    wide_pass: Option<u64>,
    /// **The DFlash block-diffusion drafter, when attached as a drafter** (TF-P02-096 S4b).
    dflash: Option<Box<DflashState>>,
    /// **The DSpine drafter, when attached** (TF-P02-104 Apple port slice A2): its image and the
    /// walk's tables; it drafts nothing until the draft pass lands (slices A3 and A4).
    dspine: Option<Box<DspineState>>,
    /// The captured residual rows of the last pass, made when a DFlash drafter is attached or the
    /// features are dumped.
    capture: Option<MetalBuffer>,
    /// **The stash row the last pass captured into** (a DSpine drafter's short pass,
    /// `dflash::DRAFTER_STASH_PASS_ROWS`, a DSpine or a DFlash drafter's): its follow is planned, not run.
    capture_stash: Option<usize>,
    /// **Where the prompt of the next prefill call ends** (ABI 48, `prompt_end`), `(seat, end)`:
    /// taken by that call, whose passes the attached drafter's window will not hold by then are
    /// passed over (`pass_over`).
    prompt_end: Option<(usize, usize)>,
    /// Whether the pass being run is passed over by the drafter: it captures nothing for it.
    pass_over: bool,
    /// **Whether the last pass encoded anything on the device**: a pass refused before its first
    /// command buffer opened (a record the budget cannot hold, a staging fault) moved no state, so
    /// its word leaves the seat where it stood, as a `BUSY` must.
    pass_encoded: bool,
    /// The SHA-256 of the file the model's weights were produced from (its metadata's first
    /// source): what [`STANDING_CUT_TESTED`] names.
    source_file: [u8; 32],
    /// Prompt passes the drafter passed over (ABI 48), since the engine was cut.
    passed_over: u64,
    /// **The seats the host's gate let go** (ABI 86, the review of `8bdb5ba7b`, High 5): the engine's mark for a DSpine
    /// or an MTP head (the DFlash drafter keeps its own, `DflashState::let_go`), from the word until the seat's next
    /// request starts (a run from position zero, a clear, a retire). Such a seat is drafted for by no head, directly or
    /// ahead; its proposals made ahead were dropped at the word, and its head's context goes at the next pass that
    /// carries it.
    drafting_let_go: Vec<bool>,
    /// **`--diagnostics dump-features`'s recorder** (`crate::feature_dump`): `None` unless the
    /// operator switched it on, and then no DFlash drafter attaches beside it.
    dump: Option<Box<crate::feature_dump::FeatureDump>>,
    /// **The persistent pick buffers** (ABI group 33): lent to every pass's set and given back;
    /// `None` only inside a pass, or after a pass that failed before giving them back.
    picks: Option<PickBuffers>,
    /// **The lanes of its chained rounds** (ABI 44 group 41, [`chained`]), cut at its first.
    chain_lanes: crate::engine::ChainLanes,
    /// **Whether the W8A8 prompt product runs** (the plan's required `int8` prompt activation, set
    /// when the engine is cut: [`Self::set_prompt_int8`]).
    prompt_int8: bool,
    /// **The planes the W8A8 prefill product reads**, set when the engine is cut under it.
    i8: Option<Box<I8Planes>>,
    /// Whether the current group's input is quantised, and where the product's scratch sits.
    i8_ready: std::cell::Cell<bool>,
    i8_slots: std::cell::Cell<(usize, usize, usize)>,
    /// **The seats' state records** (ADR-0069 step 4, the shared `tenta_pool_runtime::PoolRecords`, `OneBudget(P)`
    /// only): a seat past the first owner takes a State record of `P` at `acquire_seat`; a retired seat's record stays
    /// mapped as a spare (still charged, the plan's hysteresis), taken by the next `acquire_seat` and given back when a
    /// block or a record wants its bytes. The first owner uses the resident set, a fixed record of `P` outside the table.
    records: tenta_pool_runtime::PoolRecords,
    /// **The buffers of each spare State or Shadow record**, by its slot (one shape: a checkpoint is a copy of a state): a
    /// held state's buffers are its seat's (`states`, or the resident set while the seat is active), a held checkpoint's
    /// in `verify`; a record given back is put here, whichever physical set it was.
    record_sets: Vec<Option<Vec<MetalBuffer>>>,
    /// **The replay rows behind each spare Replay record**, by its slot; a held record's are its call's.
    replay_sets: Vec<Option<ReplaySet>>,
    /// The bytes the attached DFlash and DSpine drafters' rings are charged to the pool's budget
    /// (`OneBudget(P)`).
    dflash_ring_bytes: u64,
    dspine_ring_bytes: u64,
    /// **The spare states a backing's give-back keeps** ([`Self::back_import`]): one while an import into a seat that owns
    /// none is backed beside another seat that does, which the import takes as its own; zero otherwise.
    keep_spare_states: usize,
    /// **The replay rows of the verify calls a seat has not committed**, by call ([`VerifySaves`]).
    verify_saves: Vec<Option<VerifySaves>>,
    /// Per seat: the call and the row its replay rows start at, while its verify is pending.
    verify_rows_at: Vec<Option<(usize, usize)>>,
    /// The replay rows the pass being made has taken, until its teardown gives them to the call (or, from a pass that
    /// failed before it, to the spare at the next pass).
    call_saves: Option<VerifySaves>,
    /// **The stream window a pass's attention layers read a seat's blocks on the disk tier through** (ADR-0069 B3,
    /// commit 3; the dense engine's road, `crate::kv_stream`), cut only where the pool has a disk store
    /// ([`Self::cut_stream_window`]). The recurrent layers' state is not in the pool's blocks and never streams.
    stream_window: Option<crate::kv_stream::StreamWindow>,
    /// **The Metal Stream program of a routed-stream model** (schedule class 5, TF-P02-140 phase 3, `stream`): its own
    /// kernels, the plan's stream part, the places of its index lanes, rings and n-gram history among the seat's buffers
    /// and the side rows the host staged; `None` for every Qwen3.5-style model, whose pass is [`Self::pass`]'s own.
    program: Option<Box<stream::MetalStream>>,
}

use crate::placement::VERIFY_MAX_ROWS;

/// **What a seat keeps for a verify pass**: the state and window of every recurrent layer before the pass (in the order
/// of [`HybridEngine::recurrent`]), the shadow a commit of fewer rows than the pass ran restores and replays from (the
/// memory contract's C2.3).
struct VerifyBuffers {
    checkpoint: Vec<MetalBuffer>,
}

/// **The replay rows of one verify call** (the memory contract's C3: not a seat's for life): per recurrent layer the
/// pass's inputs of the recurrence (the convolution's input rows, then the two gate rows), and on the Stream program
/// after them each attention layer's projected index rows (its ring's raw keys) and the n-gram layer's normed rows (its
/// history), of every checkpointing run of the call, packed run after run, cut for the call's rows alone, one buffer a
/// width of [`HybridEngine::replay_row_bytes`]. A record of the pool's budget while a seat of the call has not committed,
/// given back with the last commit.
struct VerifySaves {
    buffers: Vec<MetalBuffer>,
    /// The call's seats that have not committed.
    holders: usize,
    /// The Replay record of the shared table they are (taken "at least this wide", one spare kept, the widest).
    slot: u32,
}

/// A verify pass the host has not committed: the seat held `first` positions before it and `rows`
/// were run.
#[derive(Clone, Copy)]
struct PendingVerify {
    first: usize,
    rows: usize,
}

pub(crate) mod chained;
pub(crate) mod cut;
mod dflash;
mod dspine;
pub(crate) mod i8;
mod mtp;
mod seat_image;
mod share;
pub(crate) mod stream;
mod transfer;
use crate::dspine::DSPINE_STASH_ROWS;
pub(crate) use dflash::DFLASH_STASH_ROWS;
#[cfg(test)]
pub(crate) use dflash::DflashCost;
#[cfg(test)]
pub(crate) use dflash::DflashRequest;
#[cfg(test)]
pub(crate) use dflash::proposals_of as dflash_proposals_of;
pub(crate) use dflash::{
    DRAFTER_STASH_PASS_ROWS, DflashDrive, DflashImage, DflashRun, DflashState, DrafterHost,
    DrafterWidths,
};
#[cfg(test)]
pub(crate) use dspine::DspineRows;
use dspine::DspineState;
use i8::I8Planes;
use mtp::MtpState;

/// One run of a pass: a seat and the tokens it takes at the positions it holds.
pub(crate) struct PassRun<'t> {
    pub(crate) seat: usize,
    pub(crate) tokens: &'t [u32],
    /// The image rows this run's pad tokens take (a prompt pass of one run only).
    pub(crate) images: Option<RowSubstitution<'t>>,
}

/// **The image rows of one prompt pass**: per token the one-based index of the half row of `rows`
/// that replaces its embedding (zero for another token), and the half rows, `hidden` values each.
pub(crate) struct RowSubstitution<'t> {
    pub(crate) map: Vec<u32>,
    pub(crate) rows: &'t [u8],
}

/// **The image rows of the pass that takes `count` tokens of the call from call offset `offset`**:
/// `None` where none of its tokens is a pad. The rows the call's segments name are `call.rows`,
/// the plan's first row on.
fn pass_images<'t>(
    call: &ImageCall<'t>,
    offset: usize,
    count: usize,
    width_bytes: usize,
) -> Option<RowSubstitution<'t>> {
    let origin = call.plan.segments.first()?.row;
    let mut map = vec![0_u32; count];
    let mut any = false;
    for segment in &call.plan.segments {
        let (lo, hi) = (
            segment.offset.max(offset),
            (segment.offset + segment.count).min(offset + count),
        );
        for at in lo..hi {
            let row = segment.row + (at - segment.offset) - origin;
            map[at - offset] = u32::try_from(row + 1).ok()?;
            any = true;
        }
    }
    (any && call.rows.len().is_multiple_of(width_bytes)).then_some(RowSubstitution {
        map,
        rows: call.rows,
    })
}

/// **The rotary position (the `t` id) of row `index` of `seat`** under `ropes`.
pub(super) fn rotary_at(ropes: &[SeatRope], seat: usize, index: usize) -> usize {
    let runs = ropes.get(seat).map_or(&[][..], SeatRope::runs);
    if runs.is_empty() {
        return index;
    }
    row_position_ids(runs, index).map_or(index, |ids| usize::try_from(ids[0]).unwrap_or(index))
}

/// A layer's vector at `offset` of `length` elements, checked inside the arena.
fn vector_view(
    vectors: &MetalBuffer,
    offset: u64,
    length: usize,
) -> Result<MetalView<'_>, MetalError> {
    let at = usize::try_from(offset)
        .ok()
        .and_then(|offset| offset.checked_mul(4))
        .ok_or_else(|| MetalError::InvalidShape {
            kernel: "hybrid engine",
            reason: format!("a vector offset of {offset} elements past a word"),
        })?;
    MetalView::new(vectors, at, length * 4)
}

/// **The Apple GPU's give-back order** (ADR-0069 step 4a-2, a device-stated order): the replay rows, then the
/// checkpoints, then the states, the dearest to make again last.
const APPLE_GIVE_BACK_ORDER: tenta_pool_runtime::GiveBackOrder =
    tenta_pool_runtime::GiveBackOrder(&[
        &[tenta_pool_runtime::RecordKind::Replay],
        &[tenta_pool_runtime::RecordKind::Shadow],
        &[tenta_pool_runtime::RecordKind::State],
    ]);

/// **The replay rows behind a free Replay slot**: a buffer a width of [`HybridEngine::replay_row_bytes`], and what they
/// are charged.
type ReplaySet = (Vec<MetalBuffer>, u64);

/// **A commit's replay left on the device** ([`HybridEngine::replay`]): its buffers are the engine's own (the seat's state,
/// the checkpoint, the call's replay rows), moved between their holders as handles while it runs, and its scratch, kept here.
/// What the next command buffers read of them the device orders by its own hazard tracking; the host neither reads, writes
/// nor drops one before the replay is waited for ([`HybridEngine::settle_replays`], [`StateRecords`]'s unmap).
struct ReplayFlight {
    /// `None` once waited for.
    flight: Option<crate::device::MetalInFlight>,
    failed: bool,
    /// The seat whose state it rebuilds.
    seat: usize,
    /// The kept run's rows as the Stream program's kernels read them, written by the host: the next replay's once this
    /// one is waited for ([`HybridEngine::replay_rows`]).
    rows: Option<MetalBuffer>,
}

impl ReplayFlight {
    fn wait(&mut self) {
        if let Some(flight) = self.flight.take() {
            self.failed = flight.finish().is_err();
        }
    }
}

/// **The hybrid engine's records as the shared table's device** (`tenta_pool_runtime::RecordDevice`, ADR-0069 step 4):
/// a State or a Shadow record (a seat's state, a verify checkpoint: one shape) is a set of recurrent buffers, a Replay
/// record a verify call's replay rows, each charged in whole pages to the pool's budget. A map is held to what the
/// device can give before it is made (`SeatPool::guard`) and charged after (`hold_record`), a want of room answered
/// `NeedsRoom`; an unmap credits the record and drops the buffers behind its slot. A zero clears a state on the device;
/// a checkpoint and replay rows are written whole by the pass before they are read, so their zero does nothing.
struct StateRecords<'a> {
    /// The replays on the device, waited for before a record's buffers are dropped.
    replaying: &'a mut Vec<ReplayFlight>,
    sets: &'a mut Vec<Option<Vec<MetalBuffer>>>,
    replays: &'a mut Vec<Option<ReplaySet>>,
    pool: &'a mut crate::seats::SeatPool,
    /// The device a map allocates on (`None` on a give-back, which maps nothing).
    device: Option<&'a MetalDevice>,
    kernels: &'a KernelSet,
    /// The bytes of each recurrent buffer a set holds.
    sizes: Vec<usize>,
    /// What one state or checkpoint record is charged.
    bytes: u64,
    /// Whether a spare taken is cleared (a State take: the seat starts from zero).
    clear: bool,
    /// The bytes of a replay row in each of a Replay record's buffers ([`HybridEngine::replay_row_bytes`]), and the rows
    /// a Replay map is cut for.
    replay_shape: (Vec<usize>, usize),
}

impl StateRecords<'_> {
    fn set_mut(&mut self, slot: tenta_pool_runtime::RecordSlot) -> &mut Option<Vec<MetalBuffer>> {
        let at = slot.slot as usize;
        if self.sets.len() <= at {
            self.sets.resize_with(at + 1, || None);
        }
        &mut self.sets[at]
    }

    fn replay_mut(&mut self, slot: u32) -> &mut Option<ReplaySet> {
        let at = slot as usize;
        if self.replays.len() <= at {
            self.replays.resize_with(at + 1, || None);
        }
        &mut self.replays[at]
    }
}

/// **What a refused map or charge was short of**, from the refusal's own figures.
fn record_short(refusal: &AppleRefusal) -> Option<tenta_pool_runtime::Short> {
    let short = match refusal {
        AppleRefusal::BudgetShort { asked, free } => tenta_cache::one_budget::Shortfall {
            asked: *asked,
            free: *free,
            why: tenta_cache::one_budget::ShortOf::Budget,
        },
        AppleRefusal::PoolShrunk { asked, .. } => tenta_cache::one_budget::Shortfall {
            asked: *asked,
            free: 0,
            why: tenta_cache::one_budget::ShortOf::Room,
        },
        _ => return None,
    };
    Some(tenta_pool_runtime::Short::Ledger(short))
}

impl tenta_pool_runtime::DeviceErrors for StateRecords<'_> {
    type Error = AppleRefusal;

    fn pool_refusal(refusal: tenta_pool_runtime::PoolRefusal) -> AppleRefusal {
        AppleRefusal::NotComputed(format!("the record pools refused: {refusal}"))
    }

    fn is_ordinary_busy(error: &AppleRefusal) -> bool {
        error.refusal_class() == tenta_device::plugin::refusal::RefusalClass::Busy
    }

    fn torn(error: AppleRefusal) -> AppleRefusal {
        error
    }
}

impl tenta_pool_runtime::RecordDevice for StateRecords<'_> {
    fn map_record(
        &mut self,
        ask: tenta_pool_runtime::RecordAsk<'_>,
    ) -> AppleResult<tenta_pool_runtime::RecordMapped> {
        let device = self.device.ok_or_else(|| {
            AppleRefusal::NotComputed("a record mapped with no device".to_owned())
        })?;
        let bytes = ask.reserve;
        let needs_room = |refusal: AppleRefusal| match record_short(&refusal) {
            Some(short) => Ok(tenta_pool_runtime::RecordMapped::NeedsRoom { short }),
            None => Err(refusal),
        };
        // a map past what the device can give is refused before it is made (plan 3.5)
        let free = || crate::seats::device_can_give(device);
        if let Err(refusal) = self.pool.guard(bytes, free) {
            return needs_room(refusal);
        }
        let holding = self.pool.holding();
        if ask.kind == tenta_pool_runtime::RecordKind::Replay {
            let (widths, rows) = &self.replay_shape;
            let made: AppleResult<Vec<MetalBuffer>> = widths
                .iter()
                .map(|width| Ok(device.allocate_as(holding, (rows * width).max(4))?))
                .collect();
            // a map the device refused shrinks the budget (plan 3.5)
            let set = match self.pool.backed(bytes, free, made) {
                Ok(set) => set,
                Err(refusal) => return needs_room(refusal),
            };
            if let Err(refusal) = self.pool.hold_record(bytes) {
                return needs_room(refusal);
            }
            *self.replay_mut(ask.slot.slot) = Some((set, bytes));
            return Ok(tenta_pool_runtime::RecordMapped::Mapped);
        }
        let made: AppleResult<Vec<MetalBuffer>> = self
            .sizes
            .iter()
            .map(|bytes| zeroed(device, holding, *bytes))
            .collect();
        // a map the device refused shrinks the budget (plan 3.5)
        let set = match self.pool.backed(bytes, free, made) {
            Ok(set) => set,
            Err(refusal) => return needs_room(refusal),
        };
        if let Err(refusal) = self.pool.hold_record(bytes) {
            return needs_room(refusal);
        }
        *self.set_mut(ask.slot) = Some(set);
        Ok(tenta_pool_runtime::RecordMapped::Mapped)
    }

    fn resize_record(
        &mut self,
        _ask: tenta_pool_runtime::RecordResize<'_>,
    ) -> AppleResult<tenta_pool_runtime::RecordMapped> {
        Err(AppleRefusal::NotComputed(
            "a state record is not resized".to_owned(),
        ))
    }

    fn unmap_record(&mut self, slot: tenta_pool_runtime::RecordSlot) -> AppleResult<u64> {
        self.replaying.iter_mut().for_each(ReplayFlight::wait);
        // the charge first: a refused release leaves the buffers behind their slot, still a spare
        if slot.table == tenta_pool_runtime::RecordTable::Replay {
            let charged = self.replay_mut(slot.slot).as_ref().map_or(0, |set| set.1);
            self.pool.release_record(charged)?;
            drop(self.replay_mut(slot.slot).take());
            return Ok(charged);
        }
        self.pool.release_record(self.bytes)?;
        drop(self.set_mut(slot).take());
        Ok(self.bytes)
    }

    fn zero_record(&mut self, slot: tenta_pool_runtime::RecordSlot) -> AppleResult<()> {
        if !self.clear || slot.table != tenta_pool_runtime::RecordTable::States {
            return Ok(());
        }
        let device = self.device.ok_or_else(|| {
            AppleRefusal::NotComputed("a record zeroed with no device".to_owned())
        })?;
        let kernels = self.kernels;
        let set = self
            .set_mut(slot)
            .as_mut()
            .ok_or(AppleRefusal::OutOfRange)?;
        clear_on_device(kernels, device, set.iter_mut())
    }
}

/// A buffer of `bytes` bytes, every one zero: a recurrent state or window before its first step. Metal clears a new
/// buffer (`newBufferWithLength:options:`, [`MetalDevice::allocate`]), so nothing writes it here: no page is touched
/// before the device writes the state.
fn zeroed(
    device: &MetalDevice,
    holding: crate::device::HeldAs,
    bytes: usize,
) -> AppleResult<MetalBuffer> {
    Ok(device.allocate_as(holding, bytes)?)
}

/// **Clears `buffers` to zero on the device** (the memory contract's C2.2: a state record a seat takes again is cleared on
/// the device, not written by the CPU through the shared mapping): one `fill_u32` a buffer in one command buffer, waited for.
fn clear_on_device<'a>(
    kernels: &KernelSet,
    device: &MetalDevice,
    buffers: impl IntoIterator<Item = &'a mut MetalBuffer>,
) -> AppleResult<()> {
    let dispatches = buffers
        .into_iter()
        .map(|buffer| kernels.fill_u32(buffer, 0))
        .collect::<Result<Vec<_>, _>>()?;
    if !dispatches.is_empty() {
        device.run(&dispatches)?;
    }
    Ok(())
}

impl HybridEngine {
    #[cfg(test)]
    pub(crate) fn report_host_backings(&self) {
        crate::host_backings::mixed_plan(
            "hybrid-until-host-owner-and-final-binding-drop",
            &self.plan,
        );
    }

    /// The engine for the mixed model `metadata` describes, over an arena whose weights span starts
    /// at `weights_base` and whose constants span is `constants`: `seats.seats` seats of
    /// `seats.window` positions over a pool of `seats.pool_blocks` blocks. Where `streaming`
    /// streams layers (ADR-0040) the engine holds two staging slots and its plain pass reads a
    /// streamed layer from its slot (a verify pass too); a DFlash or DSpine drafter and the MTP
    /// head attach beside it.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn new(
        device: &MetalDevice,
        metadata: &tenta_execution_artifact::ResidentMetadata,
        constants: &[u8],
        weights_base: usize,
        seats: crate::placement::SeatPlan,
        streaming: Option<&tenta_pool_runtime::weights::WeightPlan>,
    ) -> AppleResult<Self> {
        // **A routed-stream image is the Metal Stream program's** (schedule class 5, `crate::stream_program`): its plan the
        // shared routed-stream plan at this backend's recipes, every plane already held to a product there, and its
        // vector arena the landed values in `constants` (the plan reserves them as zeros)
        let (mut plan, stream_plan) =
            if metadata.schedule_class == tenta_execution_artifact::STREAM_SCHEDULE_CLASS {
                let program = crate::stream_program::stream_program_plan(metadata)?;
                let form = program.form();
                if form != tenta_execution_artifact::StreamForm::Checkpoint {
                    return Err(AppleRefusal::NotComputed(
                        crate::stream_program::STREAM_LLAMA_CPP_FORM_NOT_RUN.to_owned(),
                    ));
                }
                let crate::stream_program::StreamProgramPlan {
                    plan,
                    figures,
                    seat: seat_bytes,
                    ..
                } = program;
                (plan, Some((figures, seat_bytes, form)))
            } else {
                (
                    mixed_plan(metadata, constants, kernel_block_bytes)
                        .map_err(|error| malformed(error.to_string()))?,
                    None,
                )
            };
        let shape = plan.shape;
        let full_attention = |layer: usize| {
            plan.layers
                .get(layer)
                .is_some_and(|layer| layer.query.is_some())
        };
        // **The hybrids gate their attention; dense `qwen3` does not** — the AMD engine's rule
        // (`AttentionGeometry::gated`): a shape that declares a recurrence carries `[query | gate]`
        // per head, a shape of attention blocks only carries the query. The query plane's width
        // is then checked against it below, so a plane of the other width is refused.
        let widths = widths_of(&plan);
        if shape.query_heads == 0
            || shape.kv_heads == 0
            || shape.query_heads % shape.kv_heads != 0
            || shape.head_dim == 0
            || shape.head_dim > crate::shape::MAX_ATTENTION_WIDTH as usize
            || shape.kv_elements != widths.kv()
        {
            return Err(malformed(format!(
                "{} query heads over {} key-value heads of {} elements ({} cache elements) is not \
                 an attention this engine computes",
                shape.query_heads, shape.kv_heads, shape.head_dim, shape.kv_elements
            )));
        }
        // **Every plane is the matrix its role names**, its columns the input it multiplies and its
        // stored rows at least the rows a product reads: a plane past what the shape says would be
        // read short, or past its bytes, with nothing reported.
        let admit = |plane: Option<Plane>, rows: usize, columns: usize, what: &str| {
            let Some(plane) = plane else {
                return Err(malformed(format!("the plan lost its {what} plane")));
            };
            format_of(plane.kind)?;
            // The groups a product answers are the real rows, in thirty-twos: a plane of another
            // width — a gated query read as a plain one — would be read short or long.
            if plane.columns != columns || plane.rows < rows || plane.groups != rows.div_ceil(32) {
                return Err(malformed(format!(
                    "a {what} plane of {} rows ({} groups) by {} columns, and the shape reads {rows} \
                     by {columns}",
                    plane.rows, plane.groups, plane.columns
                )));
            }
            Ok(())
        };
        for (index, layer) in plan.layers.iter().enumerate() {
            if stream_plan.is_some() {
                // the routed-stream plan's planes were held to the program's products by `stream_program_plan`
                break;
            }
            if full_attention(index) {
                admit(layer.query, widths.query_rows(), widths.hidden, "query")?;
                admit(layer.key, widths.kv(), widths.hidden, "key")?;
                admit(layer.value, widths.kv(), widths.hidden, "value")?;
                admit(
                    layer.output,
                    widths.hidden,
                    widths.attended(),
                    "attention output",
                )?;
            } else {
                if widths.value_heads == 0
                    || widths.key_heads == 0
                    || !widths.value_heads.is_multiple_of(widths.key_heads)
                    || widths.state > crate::shape::MAX_DELTA_WIDTH as usize
                    || widths.conv_kernel < 2
                {
                    return Err(malformed(format!(
                        "a recurrence of {} key heads, {} value heads of {}, {} taps is not one \
                         this engine computes",
                        widths.key_heads, widths.value_heads, widths.state, widths.conv_kernel
                    )));
                }
                admit(layer.qkv, widths.channels(), widths.hidden, "qkv")?;
                admit(layer.gate, widths.inner(), widths.hidden, "recurrence gate")?;
                admit(layer.alpha, widths.value_heads, widths.hidden, "alpha")?;
                admit(layer.beta, widths.value_heads, widths.hidden, "beta")?;
                admit(
                    layer.ssm_out,
                    widths.hidden,
                    widths.inner(),
                    "recurrence output",
                )?;
            }
            admit(
                Some(layer.ffn_gate),
                widths.feed_forward,
                widths.hidden,
                "ffn gate",
            )?;
            admit(
                Some(layer.ffn_up),
                widths.feed_forward,
                widths.hidden,
                "ffn up",
            )?;
            admit(
                Some(layer.ffn_down),
                widths.hidden,
                widths.feed_forward,
                "ffn down",
            )?;
        }
        if stream_plan.is_none() {
            admit(Some(plan.head), widths.vocabulary, widths.hidden, "head")?;
        }
        // **The vector arena is the length the shape implies** (the AMD engine's
        // `admit_vector_table`): every vector is read at its plan offset for the length its role
        // has, so an arena of another length would put a norm where a convolution is read.
        let attention_layers = (0..plan.layers.len())
            .filter(|layer| full_attention(*layer))
            .count();
        let expected = if stream_plan.is_some() {
            // the program's vector arena is the plan's, landed: one value a reserved place
            if constants.len() != plan.vector_values.len() * 4 {
                return Err(malformed(format!(
                    "the Stream program's vector arena holds {} bytes and its plan reserves {} values",
                    constants.len(),
                    plan.vector_values.len()
                )));
            }
            plan.vector_values.len()
        } else {
            vector_elements(&widths, plan.layers.len(), attention_layers)
        };
        if plan.vector_values.len() != expected {
            return Err(malformed(format!(
                "the manifest's vectors hold {} values and this shape's hold {expected}",
                plan.vector_values.len()
            )));
        }
        let embedding_source = metadata
            .sources
            .get(metadata.embedding_source_index as usize)
            .ok_or_else(|| malformed("the embedding source is not in the manifest".to_owned()))?;
        // the Stream program re-lays its planes as they land, the embedding's groups the plan's
        let embedding_group_shift = if stream_plan.is_some() {
            plan.embedding_group_shift
        } else {
            embedding_source.destination_group_shift
        };
        if !matches!(
            (plan.embedding_kind, embedding_group_shift),
            (Kind::Q4, 0 | 5) | (Kind::Q6 | Kind::Q8 | Kind::Bf16, 5)
        ) && !(stream_plan.is_some()
            && matches!(plan.embedding_kind, Kind::Affine(_) | Kind::Bf16))
        {
            return Err(AppleRefusal::NotComputed(format!(
                "no Metal gather reads a {:?} embedding at group shift {embedding_group_shift}",
                plan.embedding_kind
            )));
        }
        let seat_count = seats.seats;
        let mut pool = crate::seats::SeatPool::new(
            device,
            narrow(widths.kv(), "key-value elements")?,
            narrow(widths.head_dim, "head width")?,
            seats,
        )?;
        // **Under `OneBudget(P)`** the caches start no larger than the budget holds.
        // (a routed-stream pool's index lanes, a kilobyte a block a layer, are charged as one more cache buffer: ten
        // lanes of Qwen4-35B-A3B are 10 KiB a block against a key buffer's 16 KiB)
        let cache_buffers = 2
            * (0..plan.layers.len())
                .filter(|layer| full_attention(*layer))
                .count() as u64
            + u64::from(stream_plan.is_some());
        let budget = match seats.budget {
            Some(bytes) => Some((
                bytes,
                crate::platform::page_bytes().ok_or(AppleRefusal::OutOfRange)?,
            )),
            None => None,
        };
        let mut kernels = KernelSet::compile(device)?;
        // the Stream program's bf16 road keeps the recurrent state in `f32`, as oMLX does (ADR-0050 amendment of
        // 2026-12-13): the records of `P` are twice as large, the exact road's stays half. The load chose it by the one rule
        // the passes read (`stream::bf16_road_serves`, `LoadPrecision::decide_stream_road`), so an `f32` state for a model
        // whose metadata cannot run the road is refused here, before anything is cut
        if seats.recurrent_state_f32 && !(stream_plan.is_some() && stream::bf16_road_serves(&plan))
        {
            return Err(malformed(
                "an f32 recurrent state for a model whose metadata does not run the Stream program's bf16 road"
                    .to_owned(),
            ));
        }
        kernels.set_recurrent_state_half(!seats.recurrent_state_f32);
        let state_element_bytes = if kernels.state_is_half(narrow(widths.state, "state width")?) {
            2
        } else {
            4
        };
        // the caches start within what the budget leaves beside the resident set of recurrent buffers, its record
        let recurrent_layers = plan.layers.len() - attention_layers;
        let stream_extras = stream_plan.as_ref().map_or(0, |(_, seat_bytes, _)| {
            seat_bytes.history.saturating_add(seat_bytes.rings)
        });
        let resident_record = |page: u64| {
            (crate::seats::paged(widths.state_elements() * state_element_bytes, page)
                + crate::seats::paged(widths.window_elements() * 4, page))
                * recurrent_layers as u64
                + stream_extras.next_multiple_of(page.max(1))
        };
        let start = budget.map_or(crate::seats::INITIAL_COMMIT_BLOCKS, |(bytes, page)| {
            let room = pool
                .first_cut_bytes(bytes)
                .saturating_sub(resident_record(page));
            crate::seats::INITIAL_COMMIT_BLOCKS
                .min(pool.cache_blocks_within(room, cache_buffers, page))
                .max(1)
        });
        pool.start_lazy(start, cache_buffers as usize)?;
        let paging = pool.paging();
        // under one byte budget the caches and the resident set are the pool's account's (charged below), else the
        // model's fixed holding
        let held = if budget.is_some() {
            crate::device::HeldAs::Pooled
        } else {
            crate::device::HeldAs::Fixed
        };
        let whole = pool.paging_at(pool.pool_blocks())?;
        let mut seat = Vec::with_capacity(2 * plan.layers.len());
        let mut kinds = Vec::with_capacity(plan.layers.len());
        let mut recurrent = Vec::new();
        // a routed-stream program's own places: each attention layer's index lane (over the pool's blocks) and ring (a
        // recurrent place of the seat), and the n-gram layer's history (a recurrent place)
        let mut stream_places = stream::StreamPlaces::default();
        let ngram_layer = plan.stream.as_deref().map(|parts| parts.ngram.layer);
        for index in 0..plan.layers.len() {
            let (first, second) = (seat.len(), seat.len() + 1);
            if full_attention(index) {
                for (bytes, reach) in [
                    (paging.key_cache_bytes(), whole.key_cache_bytes()),
                    (paging.value_cache_bytes(), whole.value_cache_bytes()),
                ] {
                    seat.push(device.allocate_growing(held, bytes, reach)?);
                }
                kinds.push(Seat::Attention {
                    keys: first,
                    values: second,
                });
                if stream_plan.is_some() {
                    stream_places.lanes.push(seat.len());
                    seat.push(device.allocate_growing(
                        held,
                        stream::lane_bytes(paging),
                        stream::lane_bytes(whole),
                    )?);
                    stream_places.rings.push(seat.len());
                    recurrent.push(seat.len());
                    seat.push(zeroed(device, held, stream::RING_BYTES)?);
                }
            } else {
                seat.push(zeroed(
                    device,
                    held,
                    widths.state_elements() * state_element_bytes,
                )?);
                seat.push(zeroed(device, held, widths.window_elements() * 4)?);
                recurrent.extend([first, second]);
                kinds.push(Seat::Recurrence {
                    state: first,
                    window: second,
                });
            }
            if let (Some((_, seat_bytes, _)), Some(true)) = (
                stream_plan.as_ref(),
                ngram_layer.map(|layer| layer == index),
            ) {
                let bytes =
                    usize::try_from(seat_bytes.history).map_err(|_| AppleRefusal::OutOfRange)?;
                stream_places.history = Some(seat.len());
                recurrent.push(seat.len());
                seat.push(zeroed(device, held, bytes)?);
            }
        }
        // **Two staging slots after the layers' buffers, when layers stream** (ADR-0040): a pass reads a
        // streamed layer from the slot its unit was staged into, and a slot is written only between
        // command buffers.
        let stream = match streaming.filter(|tiers| tiers.streams()) {
            Some(tiers) => {
                // the units are this plan's layers from the first streamed one to the last
                if tiers.first_layer + tiers.units.len() != plan.layers.len() {
                    return Err(AppleRefusal::WeightTiers(format!(
                        "the tier plan streams {} units from layer {} and the model has {} layers",
                        tiers.units.len(),
                        tiers.first_layer,
                        plan.layers.len()
                    )));
                }
                let slot_bytes =
                    usize::try_from(tiers.slot_bytes).map_err(|_| AppleRefusal::OutOfRange)?;
                let slot_base = seat.len();
                for _ in 0..tenta_spill::STAGING_SLOTS {
                    seat.push(device.allocate(slot_bytes)?);
                }
                Some(EngineStream {
                    driver: tenta_pool_runtime::weights::WeightStream::default(),
                    slot_base,
                })
            }
            None => None,
        };
        // **Under `OneBudget(P)`** the cache buffers and every record are charged to one budget, the one resident set of
        // recurrent buffers among them (the memory contract's C2.2: a record a live seat, the resident set the first seat's,
        // kept as a spare is while nobody owns it; `placement::working_set` prices it nowhere)
        if let Some((bytes, page)) = budget {
            pool.hold_under(device.budget_ledger(), bytes, cache_buffers, page)?;
            let granule = pool.budget().map_or(1, crate::seats::PoolBudget::granule);
            let resident: u64 = recurrent
                .iter()
                .filter_map(|place| seat.get(*place))
                .map(|buffer| crate::seats::paged(buffer.byte_len(), granule))
                .sum();
            if resident != 0 {
                pool.hold_record(resident)?;
            }
        }
        // One set of recurrent buffers is in the set, zeroed and nobody's; every seat's own are cut
        // when the seat is taken.
        let states: Vec<Vec<Option<MetalBuffer>>> = (0..seat_count)
            .map(|_| (0..recurrent.len()).map(|_| None).collect())
            .collect();
        let vectors = if stream_plan.is_some() {
            uploaded(device, constants)?
        } else {
            uploaded(device, &floats(&plan.vector_values))?
        };
        let program = match stream_plan {
            Some((figures, _, form)) => Some(Box::new(stream::MetalStream::new(
                device,
                metadata,
                &plan,
                figures,
                form,
                stream_places,
                kernels.hand_layout(),
            )?)),
            None => None,
        };
        // the device holds them now; the host keeps no second copy (the memory contract's C5)
        plan.vector_values = Vec::new();
        let picks = PickBuffers::new(device, pool.seats())?;
        let dump = feature_dump_for(plan.layers.len(), widths.hidden);
        Ok(Self {
            kernels,
            suppressed: None,
            epsilon: shape.epsilon,
            rope_base: shape.rope_base,
            plan,
            widths,
            weights_base,
            embedding_group_shift,
            vectors,
            seat,
            seats: kinds,
            stream,
            states,
            recurrent,
            active: 0,
            owned: vec![false; seat_count],
            verify: (0..pool.seats()).map(|_| None).collect(),
            pending: vec![None; pool.seats()],
            ropes: vec![SeatRope::default(); pool.seats()],
            cursors: vec![ImageCursor::default(); pool.seats()],
            mtp: None,
            post_hidden: None,
            scratch: crate::pass_scratch::PassScratch::new(IMAGE_ROWS + 1),
            partials_kept: crate::placement::PASS_PARTIALS_KEPT_BYTES,
            verify_partials: crate::placement::PASS_PARTIALS_KEPT_BYTES,
            verifies: false,
            capture_kept: crate::placement::PASS_PLACEHOLDER_BYTES,
            cuts: cut::PassCuts::default(),
            pass_chunk: crate::placement::METAL_PROMPT_PASS,
            wide_pass: None,
            dflash: None,
            dspine: None,
            capture: None,
            capture_stash: None,
            prompt_end: None,
            pass_over: false,
            pass_encoded: false,
            source_file: metadata
                .sources
                .first()
                .map_or([0; 32], |source| *source.source_artifact_hash.digest()),
            passed_over: 0,
            drafting_let_go: Vec::new(),
            dump,
            picks: Some(picks),
            chain_lanes: crate::engine::ChainLanes::default(),
            prompt_int8: false,
            i8: None,
            i8_ready: std::cell::Cell::new(false),
            i8_slots: std::cell::Cell::new((0, 0, 0)),
            replaying: Vec::new(),
            replay_rows: Vec::new(),
            records: tenta_pool_runtime::PoolRecords::new(
                pool.seats(),
                tenta_pool_runtime::RecordCaps::ONE_BUDGET,
                tenta_pool_runtime::RecordRule::default(),
            )
            .give_back_in(APPLE_GIVE_BACK_ORDER),
            record_sets: Vec::new(),
            replay_sets: Vec::new(),
            dflash_ring_bytes: 0,
            dspine_ring_bytes: 0,
            verify_saves: Vec::new(),
            verify_rows_at: vec![None; seat_count],
            call_saves: None,
            stream_window: None,
            program,
            keep_spare_states: 0,
            rows_mode: std::cell::Cell::new(false),
            prompt_rows: false,
            lone_decode_row: false,
            expert_operands: crate::kernels::ExpertOperands::Bf16,
            half_ready: std::cell::Cell::new(false),
            half_given: std::cell::Cell::new(false),
            bf16_words: std::cell::Cell::new(false),
            qdq_pending: std::cell::Cell::new(false),
            pool,
        })
    }

    /// **Cuts the stream window** (ADR-0069 B3, commit 3) once the pool has its disk store, for passes of at most `rows`
    /// rows: one attention layer's blocks ([`crate::kv_stream::StreamWindow::for_steps`], the dense engine's figures).
    ///
    /// # Errors
    /// A pool with no store, or a buffer the device refuses.
    pub(crate) fn cut_stream_window(
        &mut self,
        device: &MetalDevice,
        rows: usize,
    ) -> AppleResult<()> {
        self.stream_window = Some(crate::kv_stream::StreamWindow::for_steps(
            device,
            &self.pool,
            (self.widths.query_heads, self.widths.head_dim),
            rows,
            crate::shape::prompt_carry_bytes,
        )?);
        Ok(())
    }

    /// The workspace's seats and their pool.
    pub(crate) const fn seat_pool(&self) -> &crate::seats::SeatPool {
        &self.pool
    }

    /// **Cuts the caches down past the live blocks where another workspace of the device can use the bytes** (the memory
    /// plan's A12, [`crate::seats::SeatPool::trim_target`]): after a seat or a prefix gave blocks back, so a give-back the
    /// room broker asked for returns its bytes to the device's ledger. The blocks held past the cut move below it first
    /// (the shared manager's relocation and cut, `crate::pool_view::trim_to`), each block's bytes copied into its new place in the smaller buffers, so a cached prefix
    /// above the freed blocks does not keep them; answers the moves `(from, to)`, which the caller applies to every prefix
    /// handle and seat import. A word's work under the backend's lock: no pass of this engine is in flight.
    pub(crate) fn trim_released(&mut self, device: &MetalDevice) -> AppleResult<Vec<(u32, u32)>> {
        let Some(target) = self.pool.trim_target() else {
            return Ok(Vec::new());
        };
        // the new buffers are made beside the old before anything is charged: a device that cannot give them leaves the
        // caches as they are, and a refused allocation changes nothing (no rewind, no shrink of the budget)
        let (_, bytes) = self.pool.cut_paging(target)?;
        if self
            .pool
            .past_device(bytes, || crate::seats::device_can_give(device))
            .is_some()
        {
            return Ok(Vec::new());
        }
        // every block past the target moves below it first (the shared manager's relocation under this device's rule):
        // a cached prefix above the blocks a release freed would otherwise keep them all; a trim that cannot bring the
        // held blocks below it is not asked
        if !self.pool.renumbers_below(target) {
            return Ok(Vec::new());
        }
        crate::pool_view::trim_to(self, device, target)
    }

    /// **Refits the pool's block limit to its account's reach now** (`OneBudget(P)`), before the host reads the seat
    /// figures: another workspace's map or give-back shows in the free blocks.
    pub(crate) fn refit_budget(&mut self) {
        self.pool.refit_budget();
    }

    /// **Cuts the attention caches for every block a pass that writes `writes` (`(seat, first, reach)`) needs past
    /// them** (ADR-0069 A2-3: the shared backing, [`crate::pool_view::back_for`]), before the table hands one out:
    /// between command buffers, before the pass is encoded. `first` is each step's first written position. A growth
    /// refused maps nothing.
    pub(crate) fn back_seats(
        &mut self,
        device: &MetalDevice,
        writes: &[(usize, usize, usize)],
    ) -> AppleResult<()> {
        // what refused maps took comes back where the device has it again (plan 3.5)
        self.pool.recover(|| crate::seats::device_can_give(device));
        crate::pool_view::back_for(self, device, writes)
    }

    /// **Replaces the attention caches for `target` blocks**, larger or smaller (never below a live
    /// block), keeping every byte below it, with `moves` made in the same replacement (the shared manager's cut,
    /// ADR-0069 A2): each moved block's bytes are copied once from its old place in the old buffers into its new place
    /// in the new ones; the map already names the targets (the manager relocated it first), so no live block lies past
    /// `target`. A growth is held to the device's room, then charges the pool's budget
    /// ([`crate::seats::SeatPool::plan_up`]); a cut down builds the smaller buffers first and credits them after
    /// ([`crate::seats::SeatPool::plan_down`]). Between command buffers. **Reached only through
    /// [`crate::pool_view::ArenaHost::recut`] and `recut_moving`**, which order it behind the card's jobs and swap the
    /// copy queue's places after.
    fn cut_attention_for(
        &mut self,
        device: &MetalDevice,
        target: usize,
        moves: &[(u32, u32)],
    ) -> AppleResult<()> {
        let before = self.pool.committed_blocks();
        if target < before {
            // **a cut down builds the smaller buffers first and commits after**: the commit credits the bytes the old
            // buffers hold, so it comes only once they can be dropped; a refusal before it changes nothing
            let paging = self
                .pool
                .plan_down(target, || crate::seats::device_can_give(device))?;
            let regrown = self.recut_buffers(device, paging, moves)?;
            self.pool.commit(target)?;
            device.replace(&mut self.seat, regrown);
            return Ok(());
        }
        // **a growth past what the device can give is refused before it is made, and before it is charged** (plan
        // 3.5; [`crate::seats::SeatPool::plan_up`]): the device's room counts what the ledger backs, so a charged growth
        // would be counted twice
        let free = || crate::seats::device_can_give(device);
        let paging = self.pool.paging_at(target)?;
        let in_place = crate::seats::grow_in_place(
            self.cache_cuts(paging)?
                .1
                .iter()
                .map(|&(cache, bytes, _)| (cache, bytes)),
        );
        self.pool.plan_up(target, in_place, free)?;
        let charged = self.pool.budget_caches();
        // the budget is charged next: a growth past it is refused before anything is cut
        self.pool.commit(target)?;
        let grown = self
            .pool
            .budget_caches()
            .zip(charged)
            .map_or(0, |(now, was)| now.saturating_sub(was));
        let paging = self.pool.paging();
        let regrown = self.recut_buffers(device, paging, moves);
        let regrown = match regrown {
            Ok(regrown) => regrown,
            Err(error) => {
                // a growth the device refused shrinks the budget by what it asked (plan 3.5)
                self.pool.rewind_commit(before)?;
                return self.pool.backed(grown, free, Err(error));
            }
        };
        device.replace(&mut self.seat, regrown);
        Ok(())
    }

    /// The attention caches re-cut for `paging`, each holding what the old one held below it.
    fn recut_buffers(
        &self,
        device: &MetalDevice,
        paging: crate::shape::KvPaging,
        moves: &[(u32, u32)],
    ) -> AppleResult<Vec<(usize, MetalBuffer)>> {
        let (places, cuts) = self.cache_cuts(paging)?;
        let regrown = crate::seats::recut_set(device, self.pool.holding(), &cuts, moves)?;
        Ok(places.into_iter().zip(regrown).collect())
    }

    /// Every buffer cut with the pool, by its place in the set, with its bytes under `paging` and those of a block of it.
    #[allow(clippy::type_complexity)]
    fn cache_cuts(
        &self,
        paging: crate::shape::KvPaging,
    ) -> AppleResult<(Vec<usize>, Vec<(&MetalBuffer, usize, usize)>)> {
        let mut cuts = Vec::new();
        for kind in &self.seats {
            if let Seat::Attention { keys, values } = kind {
                for (place, bytes, block) in [
                    (*keys, paging.key_cache_bytes(), paging.key_block_bytes()),
                    (
                        *values,
                        paging.value_cache_bytes(),
                        paging.value_block_bytes(),
                    ),
                ] {
                    cuts.push((place, bytes, block));
                }
            }
        }
        // a routed-stream pool's index lanes are cut with its caches, block for block
        if let Some(program) = self.program.as_deref() {
            for &place in &program.places.lanes {
                cuts.push((place, stream::lane_bytes(paging), stream::LANE_BLOCK_BYTES));
            }
        }
        let held = cuts
            .iter()
            .map(|&(place, bytes, block)| {
                let old = self.seat.get(place).ok_or(AppleRefusal::OutOfRange)?;
                Ok((old, bytes, block))
            })
            .collect::<AppleResult<_>>()?;
        Ok((cuts.into_iter().map(|(place, _, _)| place).collect(), held))
    }

    /// **Makes room under the pool's budget for a record of `bytes`** (`OneBudget(P)`): spare states
    /// are given back first, then the attention caches are cut down past their live blocks. Refused
    /// when the record does not fit. Nothing to do without a budget.
    fn room_for_record(&mut self, device: &MetalDevice, bytes: u64) -> AppleResult<()> {
        // what refused maps took comes back where the device has it again (plan 3.5)
        self.pool.recover(|| crate::seats::device_can_give(device));
        loop {
            match self.pool.record_room(bytes) {
                crate::seats::RecordRoom::Now => return Ok(()),
                crate::seats::RecordRoom::AfterRecut(target) if self.no_spares() => {
                    crate::pool_view::ArenaHost::recut(self, device, target)?;
                    if self.pool.record_room(bytes) != crate::seats::RecordRoom::Now {
                        return Err(no_room(&self.pool, bytes));
                    }
                    return Ok(());
                }
                crate::seats::RecordRoom::None(_) if self.no_spares() => {
                    return Err(no_room(&self.pool, bytes));
                }
                _ => {
                    self.release_spare()?;
                }
            }
        }
    }

    /// **Whether `seat`'s next verify can back its checkpoint now** (its Shadow record): it holds one, a spare record
    /// serves, or the budget has the record's bytes beside the caches as cut or once they are cut down. A seat that cannot
    /// drafts nothing this round (AMD's `draft_skipped=no-room`), so no verify is sent only to be refused; where the
    /// answer is wrong the verify still answers `records-short bytes=<N> need=shadow` with nothing moved.
    pub(crate) fn can_back_a_shadow(&self, seat: usize) -> bool {
        self.verify.get(seat).is_some_and(Option::is_some)
            || self.spare_state_count() > 0
            || !matches!(
                self.pool.record_room(self.checkpoint_record_bytes()),
                crate::seats::RecordRoom::None(_)
            )
    }

    /// The page the pool's budget charges in (1 without a budget, where nothing is charged).
    fn charge_page(&self) -> u64 {
        self.pool
            .budget()
            .map_or(1, crate::seats::PoolBudget::granule)
    }

    /// **What of the pool's budget this engine cannot give an imported image** (the rule of
    /// [`crate::seats::SeatPool::import_fit`]): one set of recurrent buffers and one ring of each attached drafter.
    /// The resident set is a record of `P` from the cut that no seat's release returns, and it is the importing
    /// seat's own state where no other seat stands. A drafter cuts one ring at its attach and holds it until it is
    /// detached; the rings it cuts later are for seats that follow and are counted as those seats' (an under-count
    /// where they stay cut: the rule then names a wait, never a false "never"). A second seat's state, a verify
    /// checkpoint and a snapshot page are other holders' and go with them. Zero for a pool of seats, whose states
    /// and rings are outside its blocks.
    pub(crate) fn import_fixed_bytes(&self) -> u64 {
        if self.pool.budget().is_none() {
            return 0;
        }
        let one_ring = |charged: u64, cut: usize| charged / (cut.max(1) as u64);
        let dflash_cut = self.dflash.as_ref().map_or(0, |state| state.rings_cut());
        self.state_record_bytes()
            .saturating_add(one_ring(self.dspine_ring_bytes, self.dspine_rings_cut()))
            .saturating_add(one_ring(self.dflash_ring_bytes, dflash_cut))
    }

    /// **The bytes a set of recurrent buffers is charged**, each in whole pages.
    fn state_record_bytes(&self) -> u64 {
        let page = self.charge_page();
        self.recurrent
            .iter()
            .map(|place| {
                self.seat
                    .get(*place)
                    .map_or(0, |buffer| crate::seats::paged(buffer.byte_len(), page))
            })
            .sum()
    }

    /// **The bytes a seat's verify checkpoint is charged**: its copy of a set of recurrent buffers, each buffer in whole
    /// pages (what `verify_buffers` allocates); the replay rows are their call's ([`VerifySaves`]).
    pub(crate) fn checkpoint_record_bytes(&self) -> u64 {
        self.state_record_bytes()
    }

    /// **The bytes `buffers` ring buffers of `bytes` each are charged** (`OneBudget(P)`), each in
    /// whole pages; 0 without a budget.
    fn ring_charge(&self, buffers: usize, bytes: usize) -> u64 {
        if self.pool.budget().is_none() {
            return 0;
        }
        buffers as u64 * crate::seats::paged(bytes, self.charge_page())
    }

    /// **Makes room for an attaching drafter's rings** under the pool's budget (`OneBudget(P)`),
    /// before they are allocated; [`Self::hold_drafter_rings`] charges them once they are.
    fn room_for_drafter_rings(&mut self, device: &MetalDevice, bytes: u64) -> AppleResult<()> {
        if self.pool.budget().is_none() {
            return Ok(());
        }
        self.room_for_record(device, bytes)
    }

    /// **Charges a drafter's allocated rings** (`dspine` names which drafter) to the pool's budget.
    fn hold_drafter_rings(&mut self, dspine: bool, bytes: u64) -> AppleResult<()> {
        if self.pool.budget().is_none() {
            return Ok(());
        }
        // the difference to what is charged: a refusal leaves the charge as it was
        let held = if dspine {
            self.dspine_ring_bytes
        } else {
            self.dflash_ring_bytes
        };
        if bytes >= held {
            self.pool.hold_record(bytes - held)?;
        } else {
            self.pool.release_record(held - bytes)?;
        }
        if dspine {
            self.dspine_ring_bytes = bytes;
        } else {
            self.dflash_ring_bytes = bytes;
        }
        Ok(())
    }

    /// Gives a detached drafter's rings back to the pool's budget.
    fn release_drafter_rings(&mut self, dspine: bool) {
        let bytes = if dspine {
            std::mem::take(&mut self.dspine_ring_bytes)
        } else {
            std::mem::take(&mut self.dflash_ring_bytes)
        };
        if bytes > 0 {
            let _ = self.pool.release_record(bytes);
        }
    }

    /// Whether no spare record (a state, a checkpoint or replay rows) is kept.
    fn no_spares(&self) -> bool {
        self.spare_state_count() == 0 && self.spare_replay_count() == 0
    }

    /// **The shared record table and the engine's records as its device** (ADR-0069 step 4), lent to `f`: `device` the
    /// one a map allocates on (`None` on a give-back, which maps nothing), `clear` whether a spare a take reaches is
    /// cleared (a State take), `replay_rows` the rows a Replay map is cut for.
    fn with_records<R>(
        &mut self,
        device: Option<&MetalDevice>,
        clear: bool,
        replay_rows: usize,
        f: impl FnOnce(&mut tenta_pool_runtime::PoolRecords, &mut StateRecords<'_>) -> R,
    ) -> R {
        let bytes = self.state_record_bytes();
        let sizes: Vec<usize> = self
            .recurrent
            .iter()
            .map(|place| self.seat.get(*place).map_or(0, MetalBuffer::byte_len))
            .collect();
        let replay_shape = (self.replay_row_bytes(), replay_rows);
        let Self {
            replaying,
            records,
            record_sets,
            replay_sets,
            pool,
            kernels,
            ..
        } = self;
        let mut device_records = StateRecords {
            replaying,
            sets: record_sets,
            replays: replay_sets,
            pool,
            device,
            kernels,
            sizes,
            bytes,
            clear,
            replay_shape,
        };
        f(records, &mut device_records)
    }

    /// Gives one spare record back to the budget, if there is one, in the engine's order (the spare replay rows, then a
    /// spare checkpoint, then a spare state: [`APPLE_GIVE_BACK_ORDER`]); answers whether there was.
    fn release_spare(&mut self) -> AppleResult<bool> {
        if self.no_spares() {
            return Ok(false);
        }
        let given = self.with_records(None, false, 0, |records, device| {
            records.give_back_spare(device, tenta_pool_runtime::GiveAsk::Records, |freed| {
                freed.records > 0
            })
        })?;
        Ok(matches!(given, tenta_pool_runtime::GiveBack::Enough(_)))
    }

    /// **Every spare record unmapped** (a pool with no budget keeps none, and a set a failed pass left short is no
    /// spare): the shared table's give-back of all its spares.
    fn give_back_every_spare(&mut self) -> AppleResult<()> {
        self.with_records(None, false, 0, |records, device| {
            records.give_back_all_spares(device)
        })?;
        Ok(())
    }

    /// The spare Replay records mapped (charged, held by no call).
    fn spare_replay_count(&self) -> usize {
        self.records.spares(tenta_pool_runtime::RecordTable::Replay)
    }

    /// The spare State and Shadow records mapped (charged, held by no seat; one shape, either serves as the other).
    fn spare_state_count(&self) -> usize {
        self.records.spares(tenta_pool_runtime::RecordTable::States)
    }

    /// **The spare states an import of `reaches` keeps** ([`Self::admit_import`]): one where the importing seat owns none
    /// while another seat does (it takes that spare as its own, [`Self::own_state`]), else none.
    fn spare_states_an_import_keeps(&self, reaches: &[(usize, usize)]) -> usize {
        let takes_a_spare = self.owned.iter().any(|owned| *owned)
            && reaches
                .iter()
                .any(|&(seat, _)| !self.owned.get(seat).copied().unwrap_or(true));
        usize::from(takes_a_spare)
    }

    /// **[`Self::back_seats`] for an import's reach**: the backing's give-back keeps the spare state the import takes
    /// ([`Self::spare_states_an_import_keeps`]), as [`Self::admit_import`] does.
    pub(crate) fn back_import(
        &mut self,
        device: &MetalDevice,
        writes: &[(usize, usize, usize)],
    ) -> AppleResult<()> {
        let reaches: Vec<(usize, usize)> = writes
            .iter()
            .map(|&(seat, _, reach)| (seat, reach))
            .collect();
        self.keep_spare_states = self.spare_states_an_import_keeps(&reaches);
        let backed = self.back_seats(device, writes);
        self.keep_spare_states = 0;
        backed
    }

    /// Gives every spare state back to the budget; answers whether there was one.
    fn release_spares(&mut self) -> AppleResult<bool> {
        let mut any = false;
        while self.release_spare()? {
            any = true;
        }
        Ok(any)
    }

    /// **Admits an import's reach**, giving back once what the engine holds for nobody where the pool cannot hold
    /// the blocks beside it (as a map and a promise do): the spare replay rows, the spare checkpoints and the spare
    /// states of retired seats. An image the model can hold must not read as a wait for them. One spare state is
    /// kept where the importing seat owns none while another seat does: it takes that spare as its own
    /// ([`Self::own_state`]), and without it would cut a fresh state the admitted blocks leave no room for.
    pub(crate) fn admit_import(&mut self, reaches: &[(usize, usize)]) -> AppleResult<()> {
        let outcome = self.pool.admit_batch(reaches);
        if outcome.is_ok() {
            return outcome;
        }
        let keep = self.spare_states_an_import_keeps(reaches);
        let mut gave = false;
        while (self.spare_replay_count() != 0 || self.spare_state_count() > keep)
            && self.release_spare()?
        {
            gave = true;
        }
        if gave {
            self.pool.admit_batch(reaches)
        } else {
            outcome
        }
    }

    /// **Maps `seat` through `positions` for a step that writes from `first`**, giving the spare states back to the
    /// budget once when the pool cannot hold the blocks beside them.
    fn map_seat(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        first: usize,
        positions: usize,
    ) -> AppleResult<()> {
        // what refused maps took comes back first, where the device has it again (plan 3.5)
        self.pool.recover(|| crate::seats::device_can_give(device));
        // the caches hold the blocks before the table hands them out (the backing gives the spare states back once
        // between two tries of a map the budget refused)
        crate::pool_view::back_for(self, device, &[(seat, first, positions)])?;
        match self.pool.map_through(seat, positions) {
            Err(_) if self.release_spares()? => self.pool.map_through(seat, positions),
            outcome => outcome,
        }
    }

    /// **Puts an empty engine's pool under one budget of `bytes`** (`OneBudget(P)`, a test's way to the
    /// budget ABI 50's `POOL_ONE_BUDGET` cuts the pool under): refused while any seat holds anything.
    /// The caches are first cut down to what the budget can hold, where they are cut larger.
    #[cfg(test)]
    pub(crate) fn hold_under_budget(
        &mut self,
        device: &MetalDevice,
        bytes: u64,
    ) -> AppleResult<()> {
        if self.owned.iter().any(|owned| *owned)
            || (0..self.pool.seats()).any(|seat| self.pool.held_blocks(seat) != 0)
            || self.dflash.is_some()
            || self.dspine.is_some()
            || !self.no_spares()
            || self.verify.iter().any(Option::is_some)
        {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        let page = crate::platform::page_bytes().ok_or(AppleRefusal::OutOfRange)?;
        let buffers = self
            .seats
            .iter()
            .filter(|seat| matches!(seat, Seat::Attention { .. }))
            .count() as u64
            * 2;
        // the caches fit beside the resident set of recurrent buffers, a record of the budget as at the cut
        let resident: u64 = self
            .recurrent
            .iter()
            .filter_map(|place| self.seat.get(*place))
            .map(|buffer| crate::seats::paged(buffer.byte_len(), page))
            .sum();
        let fits = self
            .pool
            .cache_blocks_within(bytes.saturating_sub(resident), buffers, page)
            .max(1);
        if fits < self.pool.held_extent()? {
            // a published prefix's blocks stand past what the budget holds
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        if self.pool.committed_blocks() > fits {
            crate::pool_view::ArenaHost::recut(self, device, fits)?;
        }
        self.pool
            .hold_under(device.budget_ledger(), bytes, buffers, page)?;
        // the resident set of recurrent buffers is a record, as at the cut
        let resident = self.state_record_bytes();
        if resident == 0 {
            return Ok(());
        }
        self.pool.hold_record(resident)
    }

    /// **Tests: takes the pool off its budget**, giving the device's account back (the device holds one `P`, so a test that
    /// puts another engine of the device under another `P` takes this one off first).
    #[cfg(test)]
    pub(crate) fn leave_budget(&mut self) {
        self.pool.leave_budget();
    }

    /// **Tests: what the device allocated for everything the pool's budget charges**: the attention
    /// caches, every seat's own recurrent buffers and the spares, the verify checkpoints, the DFlash
    /// and DSpine rings and the MTP head's caches, each as the device sized it.
    #[cfg(test)]
    pub(crate) fn allocated_request_bytes(&self) -> u64 {
        let caches: usize = self
            .seats
            .iter()
            .filter_map(|seat| match seat {
                Seat::Attention { keys, values } => Some([*keys, *values]),
                Seat::Recurrence { .. } => None,
            })
            .flatten()
            .filter_map(|place| self.seat.get(place).map(MetalBuffer::allocated_bytes))
            .sum();
        // every seat's own set and the spares, and under a budget the resident set, its record
        let resident = self
            .recurrent
            .iter()
            .filter(|_| self.pool.budget().is_some())
            .filter_map(|place| self.seat.get(*place));
        let states: usize = self
            .states
            .iter()
            .flatten()
            .flatten()
            .chain(self.record_sets.iter().flatten().flatten())
            .chain(resident)
            .map(MetalBuffer::allocated_bytes)
            .sum();
        let checkpoints: usize = self
            .verify
            .iter()
            .flatten()
            .flat_map(|own| own.checkpoint.iter())
            .map(MetalBuffer::allocated_bytes)
            .sum();
        let rings = self
            .dflash
            .as_ref()
            .map_or(0, |state| state.ring_allocated_bytes())
            + self.dspine_ring_allocated_bytes();
        // the MTP head's caches, records of `P` under one budget
        let heads: u64 = (0..self.pool.seats())
            .map(|seat| self.mtp_cache_bytes(seat).0)
            .sum();
        // the replay rows of the verify calls not yet committed
        let saves: usize = self
            .verify_saves
            .iter()
            .flatten()
            .chain(&self.call_saves)
            .flat_map(|saves| saves.buffers.iter())
            .chain(
                self.replay_sets
                    .iter()
                    .flatten()
                    .flat_map(|set| set.0.iter()),
            )
            .map(MetalBuffer::allocated_bytes)
            .sum();
        (caches + states + checkpoints + saves) as u64 + rings + heads
    }

    /// Tests: gives every spare state back to the budget.
    #[cfg(test)]
    pub(crate) fn release_budget_spares(&mut self) -> AppleResult<()> {
        self.release_spares().map(|_| ())
    }

    /// Tests: cuts the attention caches down to their live top and answers the seconds it took.
    #[cfg(test)]
    pub(crate) fn cut_budget_caches(&mut self, device: &MetalDevice) -> AppleResult<f64> {
        let live = self.pool.held_extent()?.max(1);
        let started = std::time::Instant::now();
        crate::pool_view::ArenaHost::recut(self, device, live)?;
        Ok(started.elapsed().as_secs_f64())
    }

    /// Tests: the bytes a seat's own recurrent buffers are charged under the pool's budget.
    #[cfg(test)]
    pub(crate) fn state_record_charge(&self) -> u64 {
        self.state_record_bytes()
    }

    /// Tests: the bytes of the smallest of a seat's recurrent buffers.
    #[cfg(test)]
    pub(crate) fn smallest_state_buffer(&self) -> usize {
        self.recurrent
            .iter()
            .filter_map(|place| self.seat.get(*place).map(MetalBuffer::byte_len))
            .min()
            .unwrap_or(usize::MAX)
    }

    /// Tests: the pool's budget figures, the spare states kept among them.
    #[cfg(test)]
    pub(crate) fn budget_figures(&self) -> Option<crate::seats::BudgetFigures> {
        self.pool
            .budget_figures()
            .map(|figures| crate::seats::BudgetFigures {
                spares: self.spare_state_count(),
                ..figures
            })
    }

    /// What the pool's attention caches (a routed-stream pool's index lanes among them) and every seat's recurrent states
    /// and windows occupy.
    pub(crate) fn cache_bytes(&self) -> u64 {
        let attention = self
            .seats
            .iter()
            .filter(|seat| matches!(seat, Seat::Attention { .. }))
            .count();
        let recurrent: usize = self
            .recurrent
            .iter()
            .map(|place| self.seat.get(*place).map_or(0, MetalBuffer::byte_len))
            .sum();
        // a routed-stream pool's index lanes are its caches too, cut with them block for block
        let lanes = self.program.as_deref().map_or(0, |program| {
            program.places.lanes.len() * stream::lane_bytes(self.pool.paging())
        });
        (attention
            * (self.pool.paging().key_cache_bytes() + self.pool.paging().value_cache_bytes())
            + lanes
            + recurrent * self.resident_state_sets()) as u64
    }

    /// **One seat's figures and its pool's**, read at one instant.
    pub(crate) fn seat_figures(&self, seat: usize) -> AppleResult<crate::placement::SeatFigures> {
        self.pool.admit(seat)?;
        Ok(crate::placement::SeatFigures {
            held_positions: self.pool.held(seat) as u64,
            held_blocks: self.pool.held_blocks(seat) as u64,
            pool_blocks: self.pool.pool_blocks() as u64,
            free_blocks: self.pool.room_blocks() as u64,
            cache_bytes: self.cache_bytes(),
            occupancy: self.pool.occupancy(seat),
            rewinds: false,
        })
    }

    /// Promises `seat` room for `positions`, or answers the shortfall.
    pub(crate) fn reserve(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        positions: usize,
    ) -> AppleResult<Option<(usize, usize)>> {
        self.pool.recover(|| crate::seats::device_can_give(device));
        // the caches are cut for what the promise lacks first (ADR-0069 A2-3); the spare states go back once where
        // the promise is still refused
        match crate::pool_view::reserve_backed(self, device, |engine| {
            engine.pool.reserve(seat, positions)
        })? {
            Some(_) if self.release_spares()? => {
                crate::pool_view::reserve_backed(self, device, |engine| {
                    engine.pool.reserve(seat, positions)
                })
            }
            answer => Ok(answer),
        }
    }

    /// **Cuts `seat` to `positions`**: zero or what it holds, and nothing between — its recurrent
    /// state folds every position it took (`tenta_schedule::seat::admit_truncation`). Zero clears
    /// the state and window and gives back every block; the other is a no-op. Answers the blocks
    /// given back.
    pub(crate) fn truncate(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        positions: usize,
    ) -> AppleResult<usize> {
        // (ABI 80) a word that moves the seat gives up a prompt pass a cut left on it
        self.drop_cut_of(seat);
        self.pool.admit(seat)?;
        let held = self.pool.held(seat);
        tenta_schedule::seat::admit_truncation(false, seat, positions, held)
            .map_err(|error| AppleRefusal::NotComputed(error.to_string()))?;
        if positions >= held {
            return Ok(0);
        }
        let returned = self.pool.truncate(seat, 0)?;
        self.clear(device, seat)?;
        Ok(returned)
    }

    /// **Gives `seat` back whole**: its state cleared, its blocks and its promise returned.
    pub(crate) fn release(&mut self, device: &MetalDevice, seat: usize) -> AppleResult<()> {
        // (ABI 80) a word that moves the seat gives up a prompt pass a cut left on it
        self.drop_cut_of(seat);
        self.pool.admit(seat)?;
        self.clear(device, seat)?;
        self.pool.release(seat)
    }

    /// The sets of recurrent buffers that exist: every owning seat's, and the resident one when
    /// nobody owns it.
    fn resident_state_sets(&self) -> usize {
        self.owned.iter().filter(|owned| **owned).count()
            + usize::from(!self.owned.get(self.active).copied().unwrap_or(false))
    }

    /// What one seat takes beyond the resident set: its recurrent buffers, read from the buffers
    /// themselves (a DFlash drafter's rings are a pool of their own, cut at attach).
    /// **What a seat's state is charged**, each buffer rounded to the page: what an acquire the budget cannot
    /// back was short of.
    pub(crate) fn seat_state_charge(&self) -> u64 {
        self.state_record_bytes()
    }

    pub(crate) fn seat_state_bytes(&self) -> u64 {
        self.recurrent
            .iter()
            .map(|place| self.seat.get(*place).map_or(0, MetalBuffer::byte_len))
            .sum::<usize>() as u64
    }

    /// **Gives `seat` its recurrent buffers, zeroed**, when it has none: the resident set when
    /// nobody owns it (a handle moves, no byte does), cut buffers otherwise. Refused, with nothing
    /// taken, when the device cannot allocate them.
    fn own_state(&mut self, device: &MetalDevice, seat: usize) -> AppleResult<()> {
        self.pool.admit(seat)?;
        if self.owned[seat] {
            return Ok(());
        }
        if !self.owned.iter().any(|owned| *owned) {
            // The resident set was zeroed at the cut or when its last owner left.
            self.active = seat;
        } else {
            // **a State record of the shared table** (ADR-0069 step 4): a spare is taken first (zeroed on the device),
            // else one is mapped, the room made for it before
            let bytes = self.state_record_bytes();
            if self.spare_state_count() == 0 {
                self.room_for_record(device, bytes)?;
            }
            let parts = [tenta_pool_runtime::RecordPart {
                place: tenta_pool_runtime::RecordPlace::Card(0),
                bytes,
            }];
            let taken = self.with_records(Some(device), true, 0, |records, device_records| {
                records.take_mapped(
                    device_records,
                    tenta_pool_runtime::RecordKind::State,
                    seat,
                    &parts,
                    (bytes, bytes),
                )
            })?;
            let slot = match taken {
                tenta_pool_runtime::TakeOutcome::Taken { slot, .. } => slot,
                tenta_pool_runtime::TakeOutcome::Dry { .. }
                | tenta_pool_runtime::TakeOutcome::NoSlot => {
                    return Err(no_room(&self.pool, bytes));
                }
            };
            let set = self
                .record_sets
                .get_mut(slot as usize)
                .and_then(Option::take)
                .ok_or(AppleRefusal::OutOfRange)?;
            self.states[seat] = set.into_iter().map(Some).collect();
        }
        self.owned[seat] = true;
        Ok(())
    }

    /// **`acquire_seat`**: the lowest id nobody took, with its recurrent buffers; `Err(pool)` (the
    /// ABI's pool code) with nothing taken when there is none or the device cannot give them.
    pub(crate) fn acquire(&mut self, device: &MetalDevice) -> AppleResult<Result<usize, u32>> {
        let Some(seat) = self.pool.first_free() else {
            return Ok(Err(
                tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_SEAT_IDS,
            ));
        };
        match self.own_state(device, seat) {
            Ok(()) => {}
            // the budget or the device cannot back the seat's state now: the pool that could not give
            Err(refusal)
                if refusal.refusal_class() == tenta_device::plugin::refusal::RefusalClass::Busy =>
            {
                return Ok(Err(
                    tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_STATE_PAGES,
                ));
            }
            // anything else is not a shortage and is answered as itself
            Err(refusal) => return Err(refusal),
        }
        self.pool.mark_live(seat);
        Ok(Ok(seat))
    }

    /// **Takes `seat`'s recurrent buffers back**: zeroed (they are the resident set once the seat is
    /// brought in), then another owner's take their place in the set and the seat's own are dropped.
    fn disown(&mut self, device: &MetalDevice, seat: usize) -> AppleResult<()> {
        if self.owned[seat] {
            self.clear(device, seat)?;
            self.owned[seat] = false;
            if let Some(other) = self.owned.iter().position(|owned| *owned) {
                self.bring(other)?;
                let given: Vec<MetalBuffer> = self.states[seat]
                    .iter_mut()
                    .filter_map(Option::take)
                    .collect();
                // **the seat's State record goes back to the shared table** (the first owner holds none: then the record
                // of another owner, who takes the resident set's place, goes): under a budget it stays mapped and
                // charged and serves the next seat (hysteresis), the set given back put behind its slot; a set a failed
                // pass left short is unmapped
                let holder = if self
                    .records
                    .slot(tenta_pool_runtime::RecordKind::State, seat)
                    .is_some()
                {
                    Some(seat)
                } else {
                    (0..self.owned.len()).find(|&other| {
                        self.owned[other]
                            && self
                                .records
                                .slot(tenta_pool_runtime::RecordKind::State, other)
                                .is_some()
                    })
                };
                if let Some(slot) = holder.and_then(|holder| {
                    self.records
                        .give(tenta_pool_runtime::RecordKind::State, holder)
                }) {
                    let at = slot as usize;
                    if self.record_sets.len() <= at {
                        self.record_sets.resize_with(at + 1, || None);
                    }
                    self.record_sets[at] = Some(given);
                    let whole = self.record_sets[at]
                        .as_ref()
                        .is_some_and(|set| set.len() == self.recurrent.len());
                    if !whole || self.pool.budget().is_none() {
                        self.give_back_every_spare()?;
                    }
                }
            }
        }
        Ok(())
    }

    /// **`retire_seat`**: the seat's recurrent buffers and id go back. `INVALID` for a seat nobody
    /// took, `BUSY` with no effect while it holds blocks or positions or has a verify to commit.
    pub(crate) fn retire(&mut self, device: &MetalDevice, seat: usize) -> AppleResult<()> {
        // (ABI 80) a word that moves the seat gives up a prompt pass a cut left on it
        self.drop_cut_of(seat);
        self.pool.admit(seat)?;
        if self.verify_pending(seat) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        // Refuses a stranger and a seat in use before anything moves.
        self.pool.retire(seat)?;
        self.disown(device, seat)?;
        // Its drafter ring goes back to the pool.
        self.dflash_reset(seat);
        self.clear_let_go(seat);
        // its checkpoint goes back to the shared table, a spare (the one hysteresis rule)
        self.spare_checkpoint(seat)?;
        self.end_pending(seat)
    }

    /// **Puts `seat`'s recurrent buffers into the persistent set**, the active seat's back beside
    /// it: handles move, bytes do not. The replays on the device are waited for first: whoever brings a seat reads or
    /// writes its state (a commit, whose replay the device orders behind them, asks [`Self::bring_handles`]).
    fn bring(&mut self, seat: usize) -> AppleResult<()> {
        self.settle_replays()?;
        self.bring_handles(seat)
    }

    /// **Waits for the replays left on the device.** A seat whose replay failed holds no state: it starts again, and this
    /// answers the failure once.
    fn settle_replays(&mut self) -> AppleResult<()> {
        let mut failed = false;
        for mut replay in std::mem::take(&mut self.replaying) {
            replay.wait();
            self.replay_rows.extend(replay.rows.take());
            if replay.failed {
                failed = true;
                self.lost_state(replay.seat);
            }
        }
        if failed {
            return Err(AppleRefusal::NotComputed(
                "a commit's replay failed on the device".to_owned(),
            ));
        }
        Ok(())
    }

    /// A state that could not be rebuilt is no state: `seat` starts again.
    fn lost_state(&mut self, seat: usize) {
        self.pool.set_held(seat, 0);
        self.mtp_reset(seat);
        self.dflash_reset(seat);
        self.dspine_reset(seat);
        self.forget_dump(seat);
    }

    /// [`Self::bring`]'s move alone.
    fn bring_handles(&mut self, seat: usize) -> AppleResult<()> {
        self.pool.admit(seat)?;
        if seat == self.active {
            return Ok(());
        }
        let active = self.active;
        for (index, place) in self.recurrent.iter().enumerate() {
            let incoming = self
                .states
                .get_mut(seat)
                .and_then(|own| own.get_mut(index))
                .and_then(Option::take)
                .ok_or(AppleRefusal::OutOfRange)?;
            let slot = self.seat.get_mut(*place).ok_or(AppleRefusal::OutOfRange)?;
            let outgoing = std::mem::replace(slot, incoming);
            if let Some(parked) = self
                .states
                .get_mut(active)
                .and_then(|own| own.get_mut(index))
            {
                *parked = Some(outgoing);
            }
        }
        self.active = seat;
        Ok(())
    }

    /// The vocabulary the head answers.
    pub(crate) const fn vocabulary(&self) -> usize {
        self.widths.vocabulary
    }

    /// Positions the first seat holds: for the tests that a refused step leaves it where it was.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.pool.held(0)
    }

    /// **A start again at 0 of a seat with blocks on the key/value disk tier gives them back first**, after every
    /// admission check ([`crate::kv_stream::restart_lets_the_tier_go`]): the step then runs resident, as on a seat
    /// wholly on the card.
    ///
    /// # Errors
    /// The pool's refusal of the give-back.
    fn restart_lets_the_tier_go(&mut self, steps: &[(usize, usize, usize)]) -> AppleResult<()> {
        crate::kv_stream::restart_lets_the_tier_go(&mut self.pool, steps)
    }

    /// **Makes the room a start again over the tier needs once its blocks are given back**, before the give-back: the
    /// room road counts a seat's disk blocks as held, so it is asked for the reach plus those blocks' positions, and its
    /// wanted figure is then the blocks the start again maps past the seat's own card blocks (backing more extents or
    /// spilling other seats, as for any step; never this seat's own, which it writes from 0). What it cannot make it
    /// refuses as its shortage, with nothing of this seat moved. Nothing for a step from where a seat stands or a seat
    /// wholly on the card.
    ///
    /// # Errors
    /// The room road's refusal.
    fn room_for_a_restart_on_disk(
        &mut self,
        device: &MetalDevice,
        steps: &[(usize, usize, usize)],
    ) -> AppleResult<()> {
        let writes = crate::kv_stream::room_a_restart_asks(&self.pool, steps)?;
        if writes.is_empty() {
            return Ok(());
        }
        crate::pool_view::back_for(self, device, &writes)
    }

    /// **What a word that steps this engine must find**: the arena streams exactly when the engine was
    /// cut to stream, and the stream is not poisoned. Asked before a seat moves, so a streamed run's
    /// first fault answers every later step with the seat where it stood.
    fn admit_stream(&self, arena: &ArenaView<'_>) -> AppleResult<()> {
        match (self.stream.as_ref(), arena.stream) {
            (None, None) => Ok(()),
            (None, Some(_)) => Err(AppleRefusal::StreamedEngine(
                crate::refusal::STREAMED_HYBRID_ARENA,
            )),
            (Some(_), None) => Err(AppleRefusal::StreamedEngine(
                crate::refusal::STREAMED_HYBRID_RUN,
            )),
            (Some(stream), Some(_)) => stream
                .driver
                .admit()
                .map_err(|error| crate::engine::stream_refusal(&error)),
        }
    }

    /// **Whether this load promises standing cuts** ([`promises_standing_cuts`]) for prompt passes of
    /// `pass` rows: asked when the host reads the snapshot store, after the plan has set the prompt
    /// mode.
    pub(crate) fn standing_cut_exact(&self, pass: usize) -> bool {
        promises_standing_cuts(
            &self.source_file,
            (self.prompt_int8, pass),
            self.stream.is_some(),
            self.kernels.probed_as_the_cut_tests_ran(),
        )
    }

    /// Whether each staging slot holds nothing but zeros (tests only): what a refused staging leaves.
    #[cfg(test)]
    pub(crate) fn staging_slots_zeroed(&self) -> Vec<bool> {
        self.stream.as_ref().map_or_else(Vec::new, |stream| {
            (0..tenta_spill::STAGING_SLOTS)
                .filter_map(|slot| self.seat.get(stream.slot_base + slot))
                .map(|slot| slot.as_bytes().iter().all(|byte| *byte == 0))
                .collect()
        })
    }

    /// The plane's bytes inside the arena held in memory.
    fn weights<'a>(&self, arena: &ArenaView<'a>, plane: Plane) -> AppleResult<MetalView<'a>> {
        let offset = usize::try_from(plane.offset)
            .ok()
            .and_then(|offset| offset.checked_add(self.weights_base))
            .ok_or(AppleRefusal::OutOfRange)?;
        arena.view(offset, plane.bytes)
    }

    /// Whether a product of `plane` over `tokens` rows takes the matrix-unit decode kernel with no
    /// input rewrite (not W4A4 MXFP4, not the W8A8 prefill copy): the activation before it may then
    /// write the half copy itself.
    fn decode_reads_half(&self, plane: Plane, tokens: u32) -> bool {
        plane.kind != Kind::Mxfp4
            && (self.rows_mode.get() || tokens < crate::kernels::MPP_MIN_TOKENS)
            && format_of(plane.kind).is_ok_and(|format| {
                u32::try_from(plane.columns)
                    .is_ok_and(|columns| self.kernels.nax_decode_serves(format, columns))
            })
    }

    /// Whether a product of `plane` over `tokens` rows is a prompt product on the matrix units reading a half copy of
    /// its input (not W4A4 MXFP4): the kernel that writes the input may then write the copy itself. A product that
    /// takes the int8 road instead drops the copy given (`encode_product`), so the answer moves no bit.
    fn prompt_reads_half(&self, plane: Plane, tokens: usize) -> bool {
        plane.kind != Kind::Mxfp4
            && !self.rows_mode.get()
            && u32::try_from(tokens).is_ok_and(|tokens| {
                tokens >= crate::kernels::MPP_MIN_TOKENS
                    && format_of(plane.kind).is_ok_and(|format| {
                        u32::try_from(plane.columns).is_ok_and(|columns| {
                            self.kernels.mpp_gemm_serves(format, tokens, columns)
                        })
                    })
            })
    }

    /// **Encodes `output = input · planeᵀ` over the plane's first `rows` rows** for `tokens` rows
    /// of input: the vector product for one token, the matrix product for more, each reading the
    /// plane interleaved by its own group shift.
    #[allow(clippy::too_many_arguments)]
    fn encode_product<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        (arena, source): (&ArenaView<'s>, LayerSource),
        plane: Plane,
        rows: usize,
        tokens: u32,
        input: usize,
        output: usize,
        half: usize,
        convert: bool,
    ) -> AppleResult<()> {
        if self.encode_i8_product(batch, arena, plane, rows, tokens, input, output, convert)? {
            // a group the int8 product starts drops the half copy a fused norm or activation gave (it was made for a
            // decode tile, and a prompt chunk's short pass takes the int8 product instead), as the dense engine does: a
            // later product of another input makes its own conversion
            if convert {
                self.half_given.set(false);
                self.half_ready.set(false);
            }
            return Ok(());
        }
        // **W4A4** (ADR-0016 amendment of 2026-10-16): an MXFP4 plane's input is quantized to MXFP4
        // per 32 at run time, in place, once for the group of products that shares it; the branch
        // of the product that runs makes it (`qdq_pending`).
        if plane.kind == Kind::Mxfp4 && convert {
            self.qdq_pending.set(true);
        }
        // the plane in the arena held in memory, or — for a streamed layer — in the staging slot its
        // unit was staged into, at its place inside the unit
        let weights = match source {
            LayerSource::Arena => PlaneAt::View(self.weights(arena, plane)?),
            LayerSource::Slot { index, unit } => PlaneAt::Slot {
                index,
                offset: arena
                    .stream
                    .ok_or(AppleRefusal::StreamedEngine(
                        crate::refusal::STREAMED_HYBRID_RUN,
                    ))?
                    .1
                    .offset_in_unit(unit, plane.offset, plane.bytes as u64)
                    .map_err(|error| crate::engine::stream_refusal(&error))?,
                bytes: plane.bytes,
            },
        };
        let format = format_of(plane.kind)?;
        let rows = narrow(rows, "plane rows")?;
        let columns = narrow(plane.columns, "plane columns")?;
        self.encode_product_at(
            batch,
            weights,
            format,
            (rows, columns, plane.group_shift),
            tokens,
            input,
            output,
            half,
            convert,
        )?;
        // An NVFP4 plane carries one scale for its whole tensor, beside its group scales.
        if plane.tensor_scale.to_bits() != 1.0_f32.to_bits() {
            let kernels = &self.kernels;
            let (count, scale) = (rows * tokens, plane.tensor_scale);
            batch.encode(move |set| {
                let ([], [values]) = set.slots([], [output])?;
                kernels.scale_in_place(count, scale, values)
            })?;
        }
        Ok(())
    }

    /// [`Self::encode_product`] over weights already viewed: any matrix of this engine's formats,
    /// the MTP head's among them.
    #[allow(clippy::too_many_arguments)]
    fn encode_product_view<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        weights: MetalView<'s>,
        format: BlockFormat,
        shape: (u32, u32, u32),
        tokens: u32,
        input: usize,
        output: usize,
        half: usize,
        convert: bool,
    ) -> AppleResult<()> {
        self.encode_product_at(
            batch,
            PlaneAt::View(weights),
            format,
            shape,
            tokens,
            input,
            output,
            half,
            convert,
        )
    }

    /// [`Self::encode_product_view`] over weights wherever they are ([`PlaneAt`]): the same products,
    /// so a streamed layer answers what the layer held in memory does.
    #[allow(clippy::too_many_arguments)]
    fn encode_product_at<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        weights: PlaneAt<'s>,
        format: BlockFormat,
        (rows, columns, shift): (u32, u32, u32),
        tokens: u32,
        input: usize,
        output: usize,
        half: usize,
        convert: bool,
    ) -> AppleResult<()> {
        let kernels = &self.kernels;
        // A product that starts a group of products sharing an input drops the previous group's
        // conversion, whether or not it makes one itself.
        if convert {
            self.half_ready.set(self.half_given.take());
        }
        let quantize = self.qdq_pending.replace(false);
        // **The decode product** (TF-P02-096): one matrix-unit kernel for the single step, a
        // verify pass and a batch of seats, so every row is the row that token alone would give;
        // a prefill chunk of 32 tokens or more takes the prefill product instead.
        if kernels.nax_decode_serves(format, columns)
            && (self.rows_mode.get() || tokens < crate::kernels::MPP_MIN_TOKENS)
        {
            let shape = GemvShape::new(format, rows, columns)?.with_group_shift(shift)?;
            // A product that made the conversion waits for it; one that shares it does not wait
            // for the product that came before.
            let mut ordered = convert;
            if !self.half_ready.get() {
                batch.encode(move |set| {
                    if quantize {
                        let ([], [values, copy]) = set.slots([], [input, half])?;
                        kernels.mxfp4_qdq_convert_f16(tokens * columns, values, copy)
                    } else {
                        let ([source], [copy]) = set.slots([input], [half])?;
                        kernels.convert_f16(tokens * columns, source, copy)
                    }
                })?;
                self.half_ready.set(true);
                ordered = true;
            }
            encode_product_dispatch!(batch, ordered, |set| {
                match weights {
                    PlaneAt::View(weights) => {
                        let ([copy], [output]) = set.slots([half], [output])?;
                        kernels.gemv_nax_decode(shape, tokens, weights, copy, output)
                    }
                    PlaneAt::Slot {
                        index,
                        offset,
                        bytes,
                    } => {
                        let ([copy, staged], [output]) = set.slots([half, index], [output])?;
                        let weights = MetalView::new(staged, offset, bytes)?;
                        kernels.gemv_nax_decode(shape, tokens, weights, copy, output)
                    }
                }
            });
            return Ok(());
        }
        // A prefill product on the matrix units reads a half copy of its input, made first.
        if kernels.mpp_gemm_serves(format, tokens, columns) {
            let mut ordered = convert;
            if !self.half_ready.get() {
                batch.encode(move |set| {
                    if quantize {
                        let ([], [values, copy]) = set.slots([], [input, half])?;
                        kernels.mxfp4_qdq_convert_f16(tokens * columns, values, copy)
                    } else {
                        let ([source], [copy]) = set.slots([input], [half])?;
                        kernels.convert_f16(tokens * columns, source, copy)
                    }
                })?;
                self.half_ready.set(true);
                ordered = true;
            }
            encode_product_dispatch!(batch, ordered, |set| {
                let shape =
                    GemmShape::new(format, tokens, rows, columns)?.with_group_shift(shift)?;
                match weights {
                    PlaneAt::View(weights) => {
                        let ([copy], [output]) = set.slots([half], [output])?;
                        kernels.gemm_mpp_f16(shape, weights, copy, output)
                    }
                    PlaneAt::Slot {
                        index,
                        offset,
                        bytes,
                    } => {
                        let ([copy, staged], [output]) = set.slots([half, index], [output])?;
                        let weights = MetalView::new(staged, offset, bytes)?;
                        kernels.gemm_mpp_f16(shape, weights, copy, output)
                    }
                }
            });
            return Ok(());
        }
        Err(KernelSet::product_refusal(format, columns).into())
    }

    /// Marks the passes that follow as a prompt chunk's or not ([`Self::prompt_rows`]).
    pub(crate) fn set_prompt_rows(&mut self, prompt: bool) {
        self.prompt_rows = prompt;
    }

    /// Sets [`Self::lone_decode_row`] from the load's plan.
    pub(crate) fn set_lone_decode_row(&mut self, on: bool) {
        self.lone_decode_row = on;
    }

    /// **The operands of the engine's prompt expert products**: a Stream program's; `None` for every other program.
    pub(crate) fn prompt_expert_operands(&self) -> Option<crate::kernels::ExpertOperands> {
        self.program.as_ref().map(|_| self.expert_operands)
    }

    /// Sets [`Self::expert_operands`] from the load's plan.
    pub(crate) fn set_expert_operands(&mut self, operands: crate::kernels::ExpertOperands) {
        self.expert_operands = operands;
    }

    /// **Binds the arena's buffers once at the load** (one copy of four values out of each): the first command buffer
    /// that binds a buffer of many GB pays its mapping (153 ms for Qwen4-35B-A3B's 23 GB on an M5 Max), which the
    /// first prompt paid before. No bit of any step moves.
    pub(crate) fn touch_arena(
        &self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
    ) -> AppleResult<()> {
        // a buffer of fewer than four values is read by nothing (a streamed run's 1-byte stand-in below it): not touched
        let touched = touched_buffers(
            arena.resident.byte_len(),
            arena.tail.map(|(tail, start)| (tail.byte_len(), start)),
        );
        let mut outs = Vec::with_capacity(touched.len());
        for _ in &touched {
            outs.push(device.allocate(16)?);
        }
        let mut dispatches = Vec::with_capacity(touched.len());
        for (at, out) in touched.iter().zip(&mut outs) {
            dispatches.push(self.kernels.copy_f32(4, arena.view(*at, 16)?, out)?);
        }
        if dispatches.is_empty() {
            return Ok(());
        }
        device.run(&dispatches)?;
        Ok(())
    }

    /// **Runs `tokens` from position `first` in passes of at most `chunk` tokens and answers the
    /// last one's logits.** A recurrent seat does not rewind: `first` is zero — the seat is cleared
    /// — or the position the seat holds; anything else is refused before the seat moves, as is an
    /// empty step, a pass of no tokens and a step past the seat's capacity.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_from(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        first: usize,
        tokens: &[u32],
        chunk: usize,
        pick: Pick,
    ) -> AppleResult<PassAnswers> {
        self.step_from_images(device, arena, seat, first, tokens, chunk, None, pick)
    }

    /// **[`Self::step_from`] with the image rows of a prompt call** (ABI 38): the call's pad tokens
    /// take the rows `images` names instead of their embeddings, the runs it opens join the seat's
    /// rope before the first pass, and the seat's cursor is the plan's once every pass is done. A
    /// pass that ran on the device and failed leaves the seat holding nothing, runs and cursor
    /// included; a first pass refused before it encoded anything (no room for a record, a streamed
    /// layer that failed its check) leaves the seat where it stood. `pick`
    /// answers the last position's greedy pick, computed on the device, instead of its logits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_from_images(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        first: usize,
        tokens: &[u32],
        chunk: usize,
        images: Option<&ImageCall<'_>>,
        pick: Pick,
    ) -> AppleResult<PassAnswers> {
        self.step_in_passes(
            device,
            arena,
            seat,
            first,
            tokens,
            (chunk, None),
            images,
            pick,
        )
    }

    /// **[`Self::step_from`] in the Stream program's wide passes** (`prompt-pass` `parameters[2]`): `tokens`, a lone
    /// prompt's joined chunk run, in passes of the wide word ([`stream::prompt_pass_lengths`], a short tail of the
    /// `chunk` grid kept a pass of its own), each row the bits of its passes of `chunk`. Refused by name where the engine
    /// runs no wide pass ([`Self::wide_pass_rows`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_wide(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        first: usize,
        tokens: &[u32],
        chunk: usize,
        pick: Pick,
    ) -> AppleResult<PassAnswers> {
        let wide = self.wide_pass_rows().ok_or_else(|| {
            AppleRefusal::NotComputed(
                "a wide prompt pass on an engine that runs none (no wide word offered, streamed weights, a disk-tier \
                 window, or a DSpine drafter, MTP head or feature dump following its passes)"
                    .to_owned(),
            )
        })?;
        self.step_in_passes(
            device,
            arena,
            seat,
            first,
            tokens,
            (chunk, Some(wide)),
            None,
            pick,
        )
    }

    /// [`Self::step_from_images`] in passes of `chunk` rows, or (`wide`) in the Stream program's wide passes.
    #[allow(clippy::too_many_arguments)]
    fn step_in_passes(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        first: usize,
        tokens: &[u32],
        (chunk, wide): (usize, Option<usize>),
        images: Option<&ImageCall<'_>>,
        pick: Pick,
    ) -> AppleResult<PassAnswers> {
        // ABI 48: the note of where this call's prompt ends is this call's alone, refused or not.
        let prompt_end = self
            .prompt_end
            .take()
            .filter(|(at, _)| *at == seat)
            .map(|(_, end)| end);
        self.pool.admit(seat)?;
        // a streamed run's first fault answers every later step, before anything of the seat is read
        self.admit_stream(arena)?;
        // A seat with a verify pass to commit takes no other step (ABI 20: BUSY).
        if self.pending.get(seat).is_some_and(Option::is_some) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        let held = self.pool.held(seat);
        let capacity = self.pool.window();
        if first != 0 && first != held {
            return Err(AppleRefusal::NotComputed(format!(
                "a step from position {first} of a recurrent seat that holds {held}: a recurrent \
                 seat continues where it stands or starts again at zero"
            )));
        }
        self.admit_unfrozen(seat, first)?;
        if tokens.is_empty() || chunk == 0 || first + tokens.len() > capacity {
            return Err(AppleRefusal::NotComputed(format!(
                "{} tokens from position {first} in passes of {chunk} do not fit a seat of \
                 {capacity} positions",
                tokens.len(),
            )));
        }
        if let Some(token) = tokens
            .iter()
            .find(|token| **token as usize >= self.widths.vocabulary)
        {
            return Err(AppleRefusal::NotComputed(format!(
                "token {token} is outside a {}-token vocabulary",
                self.widths.vocabulary
            )));
        }
        // **A lone prompt pass cut at a layer's end** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut by
        // its layers): the layers it runs within the word's budget, from where a cut of the same call left it, read
        // before anything of the seat moves; a pass that goes on clears nothing (its first segment did)
        let segment = if images.is_none() && wide.is_none() {
            self.cut_segment_of(&[(seat, first, tokens, pick)], chunk)
        } else {
            None
        };
        let goes_on = segment.is_some_and(|segment| segment.from > 0);
        // **The seat's blocks are mapped through every position this step writes**, before any
        // state moves: refused, with nothing mapped and nothing cleared, when the pool cannot hold
        // them.
        self.own_state(device, seat)?;
        // a start again over the tier: its room first, then the trial and the give-back (nothing moved if refused)
        self.room_for_a_restart_on_disk(device, &[(seat, first, first + tokens.len())])?;
        self.restart_lets_the_tier_go(&[(seat, first, first + tokens.len())])?;
        self.map_seat(device, seat, first, first + tokens.len())?;
        self.bring(seat)?;
        if first == 0 && !goes_on {
            self.clear(device, seat)?;
        }
        if let Some(call) = images {
            let rope = self
                .ropes
                .get(seat)
                .ok_or(AppleRefusal::OutOfRange)?
                .extended(&call.plan.runs, self.pool.held(seat))
                .map_err(|refusal| AppleRefusal::NotComputed(refusal.to_string()))?;
            self.ropes[seat] = rope;
        }
        let mut logits = PassAnswers::default();
        let mut gpu_seconds = 0.0_f64;
        let mut chunk_first = first;
        let width_bytes = self.widths.hidden * 2;
        let lengths = stream::prompt_pass_lengths(tokens.len(), chunk, wide);
        let passes = lengths.len();
        for (index, length) in lengths.into_iter().enumerate() {
            let offset = chunk_first - first;
            let pass = &tokens[offset..offset + length];
            let taken = images.and_then(|call| pass_images(call, offset, pass.len(), width_bytes));
            // ABI 48: a pass the drafter's window will not hold at the prompt's end is passed over.
            let over = prompt_end
                .is_some_and(|end| self.drafter_passes_over(seat, chunk_first, pass.len(), end));
            self.pass_over = over;
            self.set_segment_next(segment);
            let outcome = self.pass(
                device,
                arena,
                &[PassRun {
                    seat,
                    tokens: pass,
                    images: taken,
                }],
                false,
                false,
                &[if index + 1 == passes {
                    pick
                } else {
                    Pick::Nothing
                }],
            );
            self.pass_over = false;
            match outcome {
                Ok((answer, seconds)) => {
                    logits = answer;
                    gpu_seconds += seconds;
                    self.follow_mtp(device, arena, &[(seat, chunk_first, pass, 0)], false);
                    self.follow_dump(&[(seat, chunk_first, pass, 0)], &logits, DumpFeed::Prompt);
                    if over {
                        self.passed_over += 1;
                        self.drafter_pass_over(device, seat, chunk_first, pass.len());
                    } else {
                        self.follow_drafter(device, &[(seat, chunk_first, pass.len(), 0)]);
                    }
                    chunk_first += pass.len();
                }
                // (ABI 80) **a pass cut at a layer's end committed nothing**: the seat stands where it stood, its blocks
                // mapped for the call that goes on with it
                Err(AppleRefusal::PromptPassCut) if segment.is_some() => {
                    return Err(AppleRefusal::PromptPassCut);
                }
                Err(refusal) if !self.pass_encoded && index == 0 && images.is_none() => {
                    // the call's first pass ran nothing: the seat stands where it stood (cleared, from
                    // zero), past it unmapped again
                    self.pool.unmap_past_held([seat]);
                    return Err(refusal);
                }
                Err(refusal) => {
                    // The state of a pass the device did not finish is unknown.
                    self.pool.set_held(seat, 0);
                    self.forget_dump(seat);
                    self.forget_images(seat);
                    return Err(refusal);
                }
            }
        }
        if let Some(call) = images
            && let Some(cursor) = self.cursors.get_mut(seat)
        {
            *cursor = call.plan.after;
        }
        self.pool.set_occupancy(seat, gpu_seconds);
        Ok(logits)
    }

    /// Forgets the image runs and the rows `seat` took: what a seat cut to zero holds.
    fn forget_images(&mut self, seat: usize) {
        if let Some(rope) = self.ropes.get_mut(seat) {
            *rope = SeatRope::default();
        }
        if let Some(cursor) = self.cursors.get_mut(seat) {
            *cursor = ImageCursor::default();
        }
    }

    /// **The rotary position the target turns row `index` of `seat` by** (its `t` id): the index
    /// itself for a seat with no image run. A drafter keeps its keys at these, so its block turns
    /// at the distances the target's own rows have.
    pub(crate) fn rotary_position(&self, seat: usize, index: usize) -> usize {
        rotary_at(&self.ropes, seat, index)
    }

    /// What `seat`'s prompt has taken of its tower seat's rows.
    pub(crate) fn image_cursor(&self, seat: usize) -> ImageCursor {
        self.cursors.get(seat).copied().unwrap_or_default()
    }

    /// The hidden width, which is the width of an image row.
    pub(crate) const fn hidden_width(&self) -> usize {
        self.widths.hidden
    }

    /// **One decode step for each of several seats in one pass**: seat `seat` takes `token` at
    /// position `first` (its next position, or zero to start again), and every seat's logits
    /// come back row after row, in step order. The weights are read once for all the seats; each
    /// row is bit for bit what that seat's single step answers. Everything a refusal can name is
    /// checked before any seat moves. A step `picked` flags answers its greedy pick, computed on
    /// the device, instead of its logits.
    pub(crate) fn step_batch(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        steps: &[(usize, usize, u32)],
        picked: &[Pick],
    ) -> AppleResult<PassAnswers> {
        if steps.is_empty() {
            return Err(AppleRefusal::NotComputed("a batch of no steps".to_owned()));
        }
        let capacity = self.pool.window();
        for (index, &(seat, first, token)) in steps.iter().enumerate() {
            self.pool.admit(seat)?;
            if self.pending.get(seat).is_some_and(Option::is_some) {
                return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
            }
            let held = self.pool.held(seat);
            if first != 0 && first != held {
                return Err(AppleRefusal::NotComputed(format!(
                    "a step from position {first} of a recurrent seat that holds {held}: a \
                     recurrent seat continues where it stands or starts again at zero"
                )));
            }
            self.admit_unfrozen(seat, first)?;
            if first + 1 > capacity {
                return Err(AppleRefusal::NotComputed(format!(
                    "a step at position {first} is past a seat of {capacity} positions"
                )));
            }
            if token as usize >= self.widths.vocabulary {
                return Err(AppleRefusal::NotComputed(format!(
                    "token {token} is outside a {}-token vocabulary",
                    self.widths.vocabulary
                )));
            }
            if steps[..index].iter().any(|other| other.0 == seat) {
                return Err(AppleRefusal::NotComputed(
                    "a batch that names one seat twice".to_owned(),
                ));
            }
        }
        self.admit_stream(arena)?;
        for &(seat, _, _) in steps {
            self.own_state(device, seat)?;
        }
        // one growth for the whole pass, before any seat's block is handed out
        let writes: Vec<(usize, usize, usize)> = steps
            .iter()
            .map(|&(seat, first, _)| (seat, first, first + 1))
            .collect();
        self.back_seats(device, &writes)?;
        // every seat's start again over the tier, once the batch's room is made and its maps shown to fit
        self.room_for_a_restart_on_disk(device, &writes)?;
        self.restart_lets_the_tier_go(&writes)?;
        for &(seat, first, _) in steps {
            self.map_seat(device, seat, first, first + 1)?;
        }
        for &(seat, first, _) in steps {
            if first == 0 {
                self.bring(seat)?;
                self.clear(device, seat)?;
            }
        }
        let tokens: Vec<[u32; 1]> = steps.iter().map(|step| [step.2]).collect();
        let runs: Vec<PassRun<'_>> = steps
            .iter()
            .zip(&tokens)
            .map(|(step, token)| PassRun {
                images: None,
                seat: step.0,
                tokens: token,
            })
            .collect();
        match self.pass(device, arena, &runs, false, true, picked) {
            Ok((logits, seconds)) => {
                let positioned: Vec<(usize, usize, usize)> =
                    steps.iter().map(|step| (step.0, step.1, 1)).collect();
                self.note_selected(&positioned, &logits);
                let followed: Vec<(usize, usize, &[u32], usize)> = steps
                    .iter()
                    .zip(&tokens)
                    .enumerate()
                    .map(|(row, (step, token))| (step.0, step.1, token.as_slice(), row))
                    .collect();
                self.follow_mtp(device, arena, &followed, false);
                self.follow_dump(&followed, &logits, DumpFeed::Step);
                let counted: Vec<(usize, usize, usize, usize)> = followed
                    .iter()
                    .map(|&(seat, first, tokens, row)| (seat, first, tokens.len(), row))
                    .collect();
                self.follow_drafter(device, &counted);
                // `TF_HOT_TRACE=1` only: the device time of a decode pass, against the call that carried it.
                if tenta_device::hot_trace::enabled() {
                    tenta_device::hot_trace::add(
                        tenta_device::hot_trace::Point::BatchDeviceTime,
                        (seconds * 1e9) as u64,
                    );
                }
                for &(seat, _, _) in steps {
                    self.pool.set_occupancy(seat, seconds / steps.len() as f64);
                }
                Ok(logits)
            }
            Err(refusal) if !self.pass_encoded => {
                // nothing ran: every seat stands where it stood, past it unmapped again
                self.pool.unmap_past_held(steps.iter().map(|step| step.0));
                Err(refusal)
            }
            Err(refusal) => {
                for &(seat, _, _) in steps {
                    self.pool.set_held(seat, 0);
                    self.forget_dump(seat);
                }
                Err(refusal)
            }
        }
    }

    /// **A speculative verify pass of several seats in one pass**: each run is a seat, the
    /// position it stands at and the tokens to check; every row of every run is bit for bit what
    /// a single step answers, the rows row after row in run then token order. Each seat is left
    /// verify-pending, as [`Self::verify_from`] leaves it. A row `picked` flags (run then token
    /// order) answers its greedy pick, computed on the device, instead of its logits.
    pub(crate) fn verify_batch(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[(usize, usize, &[u32])],
        picked: &[Pick],
    ) -> AppleResult<PassAnswers> {
        if runs.is_empty() {
            return Err(AppleRefusal::NotComputed("a verify of no runs".to_owned()));
        }
        for (index, &(seat, first, tokens)) in runs.iter().enumerate() {
            self.pool.admit(seat)?;
            if self.verify_pending(seat) {
                return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
            }
            let held = self.pool.held(seat);
            if first != held {
                return Err(AppleRefusal::NotComputed(format!(
                    "a verify from position {first} of a seat that holds {held}"
                )));
            }
            // a verify steps on from where its seat stands, never from 0 over a held history
            if tokens.is_empty()
                || tokens.len() > VERIFY_MAX_ROWS
                || first + tokens.len() > self.pool.window()
            {
                return Err(AppleRefusal::NotComputed(format!(
                    "{} tokens from position {first} do not fit a verify of at most \
                     {VERIFY_MAX_ROWS} rows in a seat of {} positions",
                    tokens.len(),
                    self.pool.window(),
                )));
            }
            if let Some(token) = tokens
                .iter()
                .find(|token| **token as usize >= self.widths.vocabulary)
            {
                return Err(AppleRefusal::NotComputed(format!(
                    "token {token} is outside a {}-token vocabulary",
                    self.widths.vocabulary
                )));
            }
            if runs[..index].iter().any(|other| other.0 == seat) {
                return Err(AppleRefusal::NotComputed(
                    "a verify that names one seat twice".to_owned(),
                ));
            }
        }
        self.admit_stream(arena)?;
        for &(seat, _, _) in runs {
            self.own_state(device, seat)?;
        }
        // one growth for the whole pass, before any seat's block is handed out
        let writes: Vec<(usize, usize, usize)> = runs
            .iter()
            .map(|&(seat, first, tokens)| (seat, first, first + tokens.len()))
            .collect();
        self.back_seats(device, &writes)?;
        // the whole pass's claim admitted before any seat maps (a claim short of blocks is an ordinary `BUSY` that moved
        // nothing, `SeatPool::admit_batch`): a later run's refusal never leaves an earlier run's block mapped
        let reaches: Vec<(usize, usize)> = runs
            .iter()
            .map(|&(seat, first, tokens)| (seat, first + tokens.len()))
            .collect();
        self.pool.admit_batch(&reaches)?;
        for &(seat, first, tokens) in runs {
            self.map_seat(device, seat, first, first + tokens.len())?;
        }
        self.bring(runs[0].0)?;
        let pass_runs: Vec<PassRun<'_>> = runs
            .iter()
            .map(|&(seat, _, tokens)| PassRun {
                seat,
                tokens,
                images: None,
            })
            .collect();
        match self.pass(device, arena, &pass_runs, true, true, picked) {
            Ok((logits, seconds)) => {
                let positioned: Vec<(usize, usize, usize)> = runs
                    .iter()
                    .map(|&(seat, first, tokens)| (seat, first, tokens.len()))
                    .collect();
                self.note_selected(&positioned, &logits);
                let total: usize = runs.iter().map(|run| run.2.len()).sum();
                let mut row = 0;
                let followed: Vec<(usize, usize, &[u32], usize)> = runs
                    .iter()
                    .map(|&(seat, first, tokens)| {
                        let item = (seat, first, tokens, row);
                        row += tokens.len();
                        item
                    })
                    .collect();
                self.follow_mtp(device, arena, &followed, true);
                self.follow_dump(&followed, &logits, DumpFeed::Verify);
                let counted: Vec<(usize, usize, usize, usize)> = followed
                    .iter()
                    .map(|&(seat, first, tokens, row)| (seat, first, tokens.len(), row))
                    .collect();
                self.follow_drafter(device, &counted);
                for &(seat, first, tokens) in runs {
                    self.pool.set_held(seat, first + tokens.len());
                    if let Some(slot) = self.pending.get_mut(seat) {
                        *slot = Some(PendingVerify {
                            first,
                            rows: tokens.len(),
                        });
                    }
                    self.pool
                        .set_occupancy(seat, seconds * tokens.len() as f64 / total as f64);
                }
                Ok(logits)
            }
            Err(refusal) if !self.pass_encoded => {
                // nothing ran (a checkpoint or replay rows the budget cannot hold, say): every seat
                // stands where it stood, with no verify pending, past it unmapped again
                self.pool.unmap_past_held(runs.iter().map(|run| run.0));
                if let Some(left) = self.call_saves.take() {
                    let _ = self.give_saves(left);
                }
                Err(refusal)
            }
            Err(refusal) => {
                for &(seat, _, _) in runs {
                    self.pool.set_held(seat, 0);
                    self.forget_dump(seat);
                }
                // replay rows a pass refused before its teardown left go to the spare now, where the budget can take them
                if let Some(left) = self.call_saves.take() {
                    let _ = self.give_saves(left);
                }
                Err(refusal)
            }
        }
    }

    /// Clears `seat`'s recurrent states and windows (on the device, [`clear_on_device`]), and the positions it holds.
    fn clear(&mut self, device: &MetalDevice, seat: usize) -> AppleResult<()> {
        self.end_dump(seat);
        // A seat that owns no buffers has no state to clear. A clear the device did not finish still leaves the seat's
        // bookkeeping cleared (its positions, its pending verify, its images and drafters), and answers its error after.
        let cleared = if self.owned.get(seat).copied().unwrap_or(false) {
            self.bring(seat).and_then(|()| {
                let recurrent = &self.recurrent;
                let buffers = self
                    .seat
                    .iter_mut()
                    .enumerate()
                    .filter(|(place, _)| recurrent.contains(place))
                    .map(|(_, buffer)| buffer);
                clear_on_device(&self.kernels, device, buffers)
            })
        } else {
            Ok(())
        };
        self.pool.set_held(seat, 0);
        let ended = self.end_pending(seat);
        self.forget_images(seat);
        self.mtp_reset(seat);
        self.dflash_reset(seat);
        self.dspine_reset(seat);
        self.clear_let_go(seat);
        cleared.and(ended)
    }

    /// **The buffers a verify pass checkpoints and saves into**, sized for the largest verify and
    /// the engine's recurrent layers.
    fn verify_buffers(
        &self,
        device: &MetalDevice,
        held: crate::device::HeldAs,
        seat_set: &[MetalBuffer],
    ) -> AppleResult<VerifyBuffers> {
        let mut checkpoint = Vec::with_capacity(self.recurrent.len());
        for place in &self.recurrent {
            let bytes = seat_set
                .get(*place)
                .ok_or(AppleRefusal::OutOfRange)?
                .byte_len();
            checkpoint.push(device.allocate_as(held, bytes)?);
        }
        Ok(VerifyBuffers { checkpoint })
    }

    /// The bytes the replay rows of a call of `rows` rows are charged (`OneBudget(P)`), each buffer in whole pages; 0
    /// without a budget.
    fn saves_record_bytes(&self, rows: usize) -> u64 {
        self.replay_row_bytes()
            .iter()
            .map(|width| self.ring_charge(1, rows * width))
            .sum()
    }

    /// The exact bytes the replay rows of a call of `rows` rows hold (what `StateRecords` allocates for them).
    fn saves_exact_bytes(&self, rows: usize) -> u64 {
        self.replay_row_bytes()
            .iter()
            .map(|width| (rows * width).max(4) as u64)
            .sum()
    }

    /// **The bytes a replay row takes in each buffer of a Replay record**, in the record's order: per recurrent layer the
    /// convolution's input row and the two gate rows; on the Stream program then each attention layer's projected index
    /// row (its ring replays from it) and the n-gram layer's normed row (its history replays from it).
    fn replay_row_bytes(&self) -> Vec<usize> {
        let (channels, heads) = (self.widths.channels(), self.widths.value_heads);
        let recurrent_layers = self
            .seats
            .iter()
            .filter(|seat| matches!(seat, Seat::Recurrence { .. }))
            .count();
        let mut widths: Vec<usize> =
            std::iter::repeat_n([channels * 4, heads * 4, heads * 4], recurrent_layers)
                .flatten()
                .collect();
        if let Some(program) = self.program.as_deref() {
            widths.extend(program.replay_row_bytes());
        }
        widths
    }

    /// **Whether a spare Replay record (free, with memory) holds `parts`**: one a take reaches without a map. A record a
    /// pending call holds does not count.
    fn replay_spare_holds(&self, parts: &[tenta_pool_runtime::RecordPart]) -> bool {
        let asked: u64 = parts.iter().map(|part| part.bytes).sum();
        self.records
            .free_slots(tenta_pool_runtime::RecordTable::Replay)
            .into_iter()
            .filter_map(|slot| {
                self.records.backing(tenta_pool_runtime::RecordSlot {
                    table: tenta_pool_runtime::RecordTable::Replay,
                    slot,
                })
            })
            .any(|backing| backing.parts.iter().map(|part| part.bytes).sum::<u64>() >= asked)
    }

    /// Tests: the bytes a verify call's replay rows of `rows` rows are charged.
    #[cfg(test)]
    pub(crate) fn verify_rows_record_bytes(&self, rows: usize) -> u64 {
        self.saves_record_bytes(rows)
    }

    /// **Ends `seat`'s pending verify**: its share of its call's replay rows goes, and the rows with their charge once the
    /// call's last seat has committed.
    fn end_pending(&mut self, seat: usize) -> AppleResult<()> {
        if let Some(slot) = self.pending.get_mut(seat) {
            *slot = None;
        }
        let Some((call, _)) = self.verify_rows_at.get_mut(seat).and_then(Option::take) else {
            return Ok(());
        };
        let Some(saves) = self.verify_saves.get_mut(call).and_then(Option::as_mut) else {
            return Ok(());
        };
        saves.holders = saves.holders.saturating_sub(1);
        if saves.holders == 0
            && let Some(done) = self.verify_saves[call].take()
        {
            self.give_saves(done)?;
        }
        Ok(())
    }

    /// **Gives replay rows no call holds back to the shared table** (its Replay record: one spare kept, the widest, still
    /// charged). Rows a failed replay lost buffers of, and every rows of a pool cut by seats (which prices the rows a
    /// seat, never a spare beside fresh ones), are unmapped before they are given.
    fn give_saves(&mut self, saves: VerifySaves) -> AppleResult<()> {
        let whole = saves.buffers.len() == self.replay_row_bytes().len();
        let at = tenta_pool_runtime::RecordSlot {
            table: tenta_pool_runtime::RecordTable::Replay,
            slot: saves.slot,
        };
        let charged = self
            .records
            .backing(at)
            .map_or(0, |backing| backing.reserve);
        let index = saves.slot as usize;
        if self.replay_sets.len() <= index {
            self.replay_sets.resize_with(index + 1, || None);
        }
        self.replay_sets[index] = Some((saves.buffers, charged));
        let keep = whole && self.pool.budget().is_some();
        self.with_records(None, false, 0, |records, device| {
            if !keep {
                tenta_pool_runtime::RecordDevice::unmap_record(device, at)?;
                records.set_backing(at, None);
            }
            records.give_replay(device, at.slot).map(|_| ())
        })
    }

    /// The rows of the verify pass `seat` has not committed, if it has one.
    pub(crate) fn pending_rows(&self, seat: usize) -> Option<usize> {
        self.pending
            .get(seat)
            .copied()
            .flatten()
            .map(|pending| pending.rows)
    }

    /// Whether `seat` has a verify pass nobody has committed.
    pub(crate) fn verify_pending(&self, seat: usize) -> bool {
        self.pending.get(seat).is_some_and(Option::is_some)
    }

    /// **Ends `seat`'s verify keeping its first `kept` rows** (`kept <= rows`): the positions above
    /// are given back, and the recurrent state becomes, bit for bit, the state after decoding only
    /// those rows — the checkpoint restored and the kept rows' recurrence replayed from the inputs
    /// the pass saved. Keeping every row is free.
    pub(crate) fn commit_verified(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        kept: usize,
    ) -> AppleResult<()> {
        self.pool.admit(seat)?;
        let pending =
            self.pending
                .get(seat)
                .copied()
                .flatten()
                .ok_or(AppleRefusal::NotComputed(
                    "a commit of a seat with no verify pending".to_owned(),
                ))?;
        if kept > pending.rows || (pending.rows == 1 && kept != 1) {
            return Err(AppleRefusal::NotComputed(format!(
                "a commit of {kept} rows of a verify of {}",
                pending.rows
            )));
        }
        if kept == pending.rows {
            self.end_pending(seat)?;
            self.spare_checkpoint(seat)?;
            self.mtp_commit(seat, kept);
            self.dflash_commit(seat, pending.first, kept);
            self.dspine_commit(seat, pending.first, kept);
            if let Some(dump) = self.dump.as_mut() {
                dump_said(seat, dump.commit(seat, kept).map(|()| None));
            }
            return Ok(());
        }
        self.bring_handles(seat)?;
        let replayed = self.replay(device, seat, kept);
        self.end_pending(seat)?;
        if replayed.is_err() {
            self.lost_state(seat);
            return replayed;
        }
        self.pool.truncate(seat, pending.first + kept)?;
        self.spare_checkpoint(seat)?;
        self.mtp_commit(seat, kept);
        self.dflash_commit(seat, pending.first, kept);
        self.dspine_commit(seat, pending.first, kept);
        if let Some(dump) = self.dump.as_mut() {
            dump_said(seat, dump.commit(seat, kept).map(|()| None));
        }
        Ok(())
    }

    /// **Gives a committed (or retired) seat's Shadow record back to the shared table** (the memory plan's S4a: a
    /// checkpoint is a record a seat holds from its verify to its commit, not for life): its buffers stay behind the slot,
    /// still charged, a spare the next verify or state of any seat takes (the one hysteresis rule); a seat whose replay
    /// lost its checkpoint gives a slot with no memory ([`Self::lose_checkpoint`]).
    fn spare_checkpoint(&mut self, seat: usize) -> AppleResult<()> {
        let buffers = self.verify.get_mut(seat).and_then(Option::take);
        let Some(slot) = self
            .records
            .give(tenta_pool_runtime::RecordKind::Shadow, seat)
        else {
            return Ok(());
        };
        let Some(buffers) = buffers else {
            // no buffers behind a slot that still holds memory: the record goes back to the device
            let at = tenta_pool_runtime::RecordSlot {
                table: tenta_pool_runtime::RecordTable::States,
                slot,
            };
            if self.records.backing(at).is_none() {
                return Ok(());
            }
            return self.with_records(None, false, 0, |records, device| {
                tenta_pool_runtime::RecordDevice::unmap_record(device, at)?;
                records.set_backing(at, None);
                Ok(())
            });
        };
        let at = slot as usize;
        if self.record_sets.len() <= at {
            self.record_sets.resize_with(at + 1, || None);
        }
        self.record_sets[at] = Some(buffers.checkpoint);
        Ok(())
    }

    /// **A checkpoint a replay that failed part way lost**: its Shadow record is unmapped (its charge given back), the
    /// seat still holding the slot with no memory, which its next verify maps again (`take_mapped`).
    fn lose_checkpoint(&mut self, seat: usize) -> AppleResult<()> {
        let Some(slot) = self
            .records
            .slot(tenta_pool_runtime::RecordKind::Shadow, seat)
        else {
            return Ok(());
        };
        let at = tenta_pool_runtime::RecordSlot {
            table: tenta_pool_runtime::RecordTable::States,
            slot,
        };
        if self.records.backing(at).is_none() {
            return Ok(());
        }
        self.with_records(None, false, 0, |records, device| {
            tenta_pool_runtime::RecordDevice::unmap_record(device, at)?;
            records.set_backing(at, None);
            Ok(())
        })
    }

    /// **Hands the `dump-features` recorder the rows the last pass captured** for `runs` (seat,
    /// first position, tokens, first row among the pass's rows): the features of each row, in `f32`,
    /// layer after layer, and the target's pick after it. A no-op unless the instrument is on.
    fn follow_dump(
        &mut self,
        runs: &[(usize, usize, &[u32], usize)],
        answers: &PassAnswers,
        how: DumpFeed,
    ) {
        let Some(dump) = self.dump.as_mut() else {
            return;
        };
        let layers = dump.layers().len();
        let hidden = self.widths.hidden;
        let Some(captured) = self.capture.as_ref() else {
            for run in runs {
                dump.forget(run.0);
            }
            return;
        };
        let values: Vec<f32> = captured
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        // The capture holds every layer's rows of the whole pass: `layer × pass rows × hidden`.
        let pass_rows = values.len() / (layers * hidden).max(1);
        for &(seat, first, tokens, row) in runs {
            if row + tokens.len() > pass_rows {
                dump.forget(seat);
                continue;
            }
            let mut features = Vec::with_capacity(tokens.len() * layers * hidden);
            for at in row..row + tokens.len() {
                for layer in 0..layers {
                    let start = (layer * pass_rows + at) * hidden;
                    features.extend_from_slice(&values[start..start + hidden]);
                }
            }
            let outcome = match how {
                DumpFeed::Prompt => {
                    dump.record(seat, first, tokens, &features, answers.token(0), false)
                }
                DumpFeed::Step => dump.record(
                    seat,
                    first,
                    tokens,
                    &features,
                    answers.token(row + tokens.len() - 1),
                    true,
                ),
                DumpFeed::Verify => {
                    let picks = (row..row + tokens.len())
                        .map(|at| answers.token(at))
                        .collect();
                    dump.hold_verify(seat, first, tokens, &features, picks)
                }
            };
            dump_said(seat, outcome);
        }
    }

    /// Forgets `seat`'s `dump-features` record (the seat moved where the record cannot follow).
    fn forget_dump(&mut self, seat: usize) {
        if let Some(dump) = self.dump.as_mut() {
            dump.forget(seat);
        }
    }

    /// **Ends `seat`'s request for the `dump-features` recorder**: its record (on disk since its
    /// last pass) is closed, and what it holds is printed on standard error.
    fn end_dump(&mut self, seat: usize) {
        if let Some(written) = self.dump.as_mut().and_then(|dump| dump.end(seat)) {
            eprintln!(
                "tenta dump-features closed {} prompt_tokens={} positions={}",
                written.directory.display(),
                written.prompt,
                written.positions
            );
        }
    }

    /// **Rebuilds `seat`'s recurrent state after `kept` of the rows its verify ran**: every state
    /// and window is the checkpoint's again (the two sets are of one shape, so their buffers change places and nothing is
    /// copied; what the verify left is the checkpoint's place to write over), then each recurrent layer takes the kept rows of
    /// the convolution, the L2 norm and the delta rule again from the inputs the pass saved. On the Stream program the
    /// rings and the n-gram history are restored with them and the kept rows' raw index keys and normed n-gram rows
    /// written again by the pass's own kernels ([`Self::stream_replay`]), so the record is the one `kept` plain steps
    /// leave.
    ///
    /// **The replay is left on the device** ([`ReplayFlight`]): the drafter's follow and draft are encoded while it runs, and
    /// the next pass, or whoever touches the state before it, waits for it.
    #[allow(clippy::too_many_lines)]
    fn replay(&mut self, device: &MetalDevice, seat: usize, kept: usize) -> AppleResult<()> {
        let first = self
            .pending
            .get(seat)
            .copied()
            .flatten()
            .map_or(0, |pending| pending.first);
        let Some(mut own) = self.verify.get_mut(seat).and_then(Option::take) else {
            // a record mapped behind no buffers is unmapped, as a failed replay's
            let _ = self.lose_checkpoint(seat);
            return Err(AppleRefusal::NotComputed(
                "a replay with no checkpoint".to_owned(),
            ));
        };
        let widths = self.widths;
        // the seat's rows among its call's replay rows, lent to the replay and given back after it
        let rows = self
            .verify_rows_at
            .get(seat)
            .copied()
            .flatten()
            .and_then(|(call, row_at)| {
                self.verify_saves
                    .get_mut(call)
                    .and_then(Option::as_mut)
                    .map(|saves| (call, row_at, std::mem::take(&mut saves.buffers)))
            });
        let Some((call, row_at, mut lent)) = rows else {
            // the checkpoint taken above goes with this answer: its record is unmapped, as a failed replay's
            self.replaying.iter_mut().for_each(ReplayFlight::wait);
            drop(own);
            let _ = self.lose_checkpoint(seat);
            return Err(AppleRefusal::NotComputed(
                "a replay with no saved rows".to_owned(),
            ));
        };
        // The seat's places, the restored state in its own; then the call's replay rows, then the scratch of the replayed
        // rows (never read after).
        for (place, restored) in self.recurrent.iter().zip(&mut own.checkpoint) {
            if let Some(state) = self.seat.get_mut(*place) {
                std::mem::swap(state, restored);
            }
        }
        let mut set = std::mem::take(&mut self.seat);
        let base = set.len();
        set.append(&mut lent);
        let scratch_at = set.len();
        let result = (|| -> AppleResult<()> {
            if kept == 0 {
                return Ok(());
            }
            let channels = widths.channels();
            // each layer of a group has rows of its own in the two scratch buffers
            let recurring = |kind: &&Seat| matches!(kind, Seat::Recurrence { .. });
            let lanes = self
                .seats
                .iter()
                .filter(recurring)
                .count()
                .min(REPLAY_LANES);
            let (convolved_slot, delta_slot) = (set.len(), set.len() + 1);
            let stream_rows_slot = set.len() + 2;
            let (channel_row, gate_row) = (channels * 4, widths.value_heads * 4);
            let (convolved_lane, delta_lane) = (kept * channel_row, kept * widths.inner() * 4);
            // the pass's own buffers of the same roles, which no pass on the device reads after them: a wider need drops the
            // narrower, once no replay on the device writes it
            let needs = [lanes * convolved_lane, lanes * delta_lane];
            let (scratch, roles) = self.replay_scratch();
            let widens = |(role, need): (&usize, &usize)| {
                scratch.role_bytes(*role).is_none_or(|kept| kept < *need)
            };
            if roles.iter().zip(&needs).any(widens) {
                self.replaying.iter_mut().for_each(ReplayFlight::wait);
            }
            let (scratch, _) = self.replay_scratch();
            for (role, need) in roles.into_iter().zip(needs) {
                set.push(scratch.take(device, role, need)?);
            }
            if let Some(rows) = self.stream_replay_rows(first, kept)? {
                let mut buffer = match self.replay_rows.pop() {
                    Some(buffer) if buffer.byte_len() >= rows.len() => buffer,
                    _ => device.allocate(rows.len() / kept * VERIFY_MAX_ROWS)?,
                };
                buffer.as_bytes_mut()[..rows.len()].copy_from_slice(&rows);
                set.push(buffer);
            }
            let layers: Vec<(&tenta_schedule::mixed::Layer, usize, usize)> = self
                .plan
                .layers
                .iter()
                .zip(&self.seats)
                .filter_map(|(layer, kind)| match *kind {
                    Seat::Recurrence { state, window } => Some((layer, state, window)),
                    Seat::Attention { .. } => None,
                })
                .collect();
            let this: &Self = self;
            let kernels = &this.kernels;
            let vectors = &this.vectors;
            // **the layers are replayed in groups**: no launch of a group reads or writes what another of it writes
            let mut batch = device.batch_with(&mut set, true)?;
            {
                let rows = narrow(kept, "tokens")?;
                let state = narrow(widths.state, "state width")?;
                let key_heads = narrow(widths.key_heads, "key heads")?;
                let value_heads = narrow(widths.value_heads, "value heads")?;
                let conv = ConvShape::new(
                    rows,
                    narrow(channels, "channels")?,
                    narrow(widths.conv_kernel, "taps")?,
                )?;
                let l2 = L2NormShape::new(rows * 2 * key_heads, state, this.epsilon)?
                    .grouped(2 * key_heads, narrow(channels, "channels")?)?;
                // the convolution and the l2 norms in one launch where the heads are whole SIMD rows
                // (`gdn_prework_f32`, the two kernels' words)
                let prework = PreworkShape::new(conv, state, 2 * key_heads, this.epsilon).ok();
                let delta = DeltaShape::new(
                    rows,
                    key_heads,
                    value_heads,
                    state,
                    (state as f32).sqrt().recip(),
                )?
                .with_order(this.delta_order())?;
                let saves_of = |ordinal: usize| base + 3 * ordinal;
                // the Stream program's rings and history, from the saves past the recurrent layers'
                this.stream_replay(
                    &mut batch,
                    saves_of(layers.len()),
                    stream_rows_slot,
                    (first, row_at, kept),
                )?;
                for (group, members) in layers.chunks(REPLAY_LANES).enumerate() {
                    for (lane, (layer, _, window)) in members.iter().enumerate() {
                        let saves = saves_of(group * REPLAY_LANES + lane);
                        let (conv_weight, window) = (layer.conv, *window);
                        batch.encode_beside(lane > 0, move |set| {
                            let ([input], [history, output]) =
                                set.slots([saves], [window, convolved_slot])?;
                            let input =
                                MetalView::new(input, row_at * channel_row, convolved_lane)?;
                            let output =
                                MetalViewMut::new(output, lane * convolved_lane, convolved_lane)?;
                            let weight = vector_view(
                                vectors,
                                conv_weight,
                                widths.channels() * widths.conv_kernel,
                            )?;
                            match prework {
                                Some(prework) => {
                                    kernels.gdn_prework_f32(prework, input, weight, history, output)
                                }
                                None => kernels
                                    .causal_conv_silu_f32(conv, input, weight, history, output),
                            }
                        })?;
                    }
                    for lane in (0..members.len()).filter(|_| prework.is_none()) {
                        batch.encode_beside(lane > 0, move |set| {
                            let ([], [values]) = set.slots([], [convolved_slot])?;
                            kernels.l2_norm_f32(
                                l2,
                                MetalViewMut::new(values, lane * convolved_lane, convolved_lane)?,
                            )
                        })?;
                    }
                    for (lane, (layer, state, _)) in members.iter().enumerate() {
                        let saves = saves_of(group * REPLAY_LANES + lane);
                        let (ssm_a, dt_bias, state) = (layer.ssm_a, layer.dt_bias, *state);
                        batch.encode_beside(lane > 0, move |set| {
                            let ([input, alpha, beta], [state, output]) = set.slots(
                                [convolved_slot, saves + 1, saves + 2],
                                [state, delta_slot],
                            )?;
                            let input =
                                MetalView::new(input, lane * convolved_lane, convolved_lane)?;
                            let output = MetalViewMut::new(output, lane * delta_lane, delta_lane)?;
                            let alpha = MetalView::new(alpha, row_at * gate_row, kept * gate_row)?;
                            let beta = MetalView::new(beta, row_at * gate_row, kept * gate_row)?;
                            let dt_bias = vector_view(vectors, dt_bias, widths.value_heads)?;
                            let decay = vector_view(vectors, ssm_a, widths.value_heads)?;
                            kernels.gated_delta_f32(
                                delta, input, alpha, beta, dt_bias, decay, state, output,
                            )
                        })?;
                    }
                }
            }
            // SAFETY: the set's buffers go back to the engine (the seat's state, the call's rows, the pass's scratch) and to
            // the flight (the kept run's rows), and the checkpoint's are the engine's too. The host drops, reads or writes none
            // of them before the flight is waited for: a pass waits first, and so does a record's unmap ([`ReplayFlight`])
            #[allow(unsafe_code)]
            let flight = unsafe { batch.detach() };
            self.replaying.push(ReplayFlight {
                flight: Some(flight),
                failed: false,
                seat,
                rows: None,
            });
            Ok(())
        })();
        // A replay that was not committed leaves its buffers to those before it on the device: waited for before one drops.
        if result.is_err() {
            self.replaying.iter_mut().for_each(ReplayFlight::wait);
        }
        // Every buffer back to its holder: the scratch, the kept run's rows to the flight, the replay rows to their call.
        let mut scratch = set.split_off(scratch_at.min(set.len())).into_iter();
        let (kept_scratch, roles) = self.replay_scratch();
        for (role, buffer) in roles.into_iter().zip(scratch.by_ref()) {
            kept_scratch.keep(role, buffer);
        }
        if let Some(replay) = self.replaying.last_mut().filter(|_| result.is_ok()) {
            replay.rows = scratch.next().or(replay.rows.take());
        }
        lent.extend(set.split_off(base));
        self.seat = set;
        if let Some(saves) = self.verify_saves.get_mut(call).and_then(Option::as_mut) {
            saves.buffers = std::mem::take(&mut lent);
        }
        if let Some(slot) = self.verify.get_mut(seat) {
            *slot = Some(own);
        }
        result
    }

    /// **A working buffer of `bytes` for `role`** ([`Self::scratch`]).
    fn scratch_take(
        &mut self,
        device: &MetalDevice,
        role: usize,
        bytes: usize,
    ) -> AppleResult<MetalBuffer> {
        self.scratch.take(device, role, bytes)
    }

    /// **A working buffer of `bytes` for a role kept only up to its bound** ([`kept_bound`],
    /// [`crate::pass_scratch::PassScratch::take_within`]).
    fn scratch_take_within(
        &mut self,
        device: &MetalDevice,
        role: usize,
        bytes: usize,
    ) -> AppleResult<MetalBuffer> {
        self.scratch.take_within(
            device,
            role,
            bytes,
            kept_bound(role, self.partials_kept, self.capture_kept),
        )
    }

    /// **[`Self::scratch_take_within`] holding `bytes` at its start** (an image's map and rows: past the role's bound they
    /// are the pass's alone and the kept placeholder stays for the next pass).
    fn scratch_upload_within(
        &mut self,
        device: &MetalDevice,
        role: usize,
        bytes: &[u8],
    ) -> AppleResult<MetalBuffer> {
        let mut buffer = self.scratch_take_within(device, role, bytes.len())?;
        buffer
            .as_bytes_mut()
            .get_mut(..bytes.len())
            .ok_or(AppleRefusal::OutOfRange)?
            .copy_from_slice(bytes);
        Ok(buffer)
    }

    /// **[`Self::scratch_take`] holding `bytes` at its start**.
    fn scratch_upload(
        &mut self,
        device: &MetalDevice,
        role: usize,
        bytes: &[u8],
    ) -> AppleResult<MetalBuffer> {
        self.scratch.upload(device, role, bytes)
    }

    /// Keeps `buffer` as `role`'s working buffer, the wider of it and the one kept.
    pub(super) fn scratch_keep(&mut self, role: usize, buffer: MetalBuffer) {
        self.scratch.keep(role, buffer);
    }

    /// **Cuts the pass's kept scratch for passes of at most `chunk` rows**, each role at what
    /// [`crate::placement::hybrid_pass_scratch_buffers`] prices it (the memory contract's C1.3 and C6: the device holds the
    /// working set the plan priced from the cut, and no pass allocates a kept role): the row roles through the half copy,
    /// then the post-norm rows the MTP head follows.
    pub(crate) fn cut_pass_scratch(&mut self, device: &MetalDevice, chunk: u64) -> AppleResult<()> {
        // **the Stream program's pass reads its own scratch alone** (`stream::MetalStream::cut_scratch`, what the working
        // set prices for class 5): the hybrid's roles are never cut beside it
        if let Some(program) = self.program.as_deref_mut() {
            self.pass_chunk = chunk;
            // at the wide word where one is offered (the working set prices it there, `stream_program::stream_held`)
            let widest = self.wide_pass.map_or(chunk, |wide| wide.max(chunk));
            let spares = program.cut_scratch(
                device,
                self.widths.rotary_dim,
                widest,
                self.pool.window() as u64,
            )?;
            // the one-word capture placeholder a pass no drafter follows takes (`stream_program::stream_held` prices it)
            self.scratch.cut(device, [(CAPTURE, 4)])?;
            // (ABI 80) the records a cut prompt pass walks, one a run of the widest packed pass (ABI 82)
            let records = crate::stream_program::cut_walked_records(chunk, widest);
            return self.make_cuts(device, spares, records);
        }
        let priced = crate::placement::hybrid_pass_scratch_buffers(&self.widths, chunk)
            .ok_or(AppleRefusal::OutOfRange)?;
        self.pass_chunk = chunk;
        self.verify_partials = crate::placement::verify_partials_bytes(
            self.widths.query_heads as u64,
            self.widths.head_dim as u64,
            self.pool.window() as u64,
        )
        .ok_or(AppleRefusal::OutOfRange)?;
        let roles = (0..=HALF_INPUT).chain([
            POST_HIDDEN,
            PARTIALS,
            CAPTURE,
            I8_ACT,
            I8_SCALE,
            I8_SUMS,
            IMAGE_MAP,
            IMAGE_ROWS,
        ]);
        debug_assert_eq!(roles.clone().count(), priced.len());
        self.partials_kept = if self.verifies {
            self.verify_partials
        } else {
            crate::placement::PASS_PARTIALS_KEPT_BYTES
        };
        let kept = self.partials_kept;
        self.scratch.cut(
            device,
            roles
                .zip(priced)
                .map(|(role, bytes)| (role, if role == PARTIALS { kept } else { bytes })),
        )?;
        // (ABI 80) a cut pass is a lone chunk's: the rows it keeps between its segments and the one record it walks, priced
        // for a shape with a recurrence (`crate::placement::hybrid_cut_buffers`); any other's passes run whole
        if self.widths.value_heads == 0 {
            return Ok(());
        }
        let rows = crate::placement::cut_rows_bytes(&self.widths, chunk)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or(AppleRefusal::OutOfRange)?;
        self.make_cuts(device, [rows; 2], 1)
    }

    /// **Makes what the engine's cut passes take** ([`cut::PassCuts::make`]): the two spares of `spares` bytes and
    /// `records` walked records, each one buffer as wide as each of the seat's recurrent places.
    fn make_cuts(
        &mut self,
        device: &MetalDevice,
        spares: [usize; 2],
        records: usize,
    ) -> AppleResult<()> {
        let places: Vec<usize> = self
            .recurrent
            .iter()
            .map(|place| self.seat.get(*place).map_or(0, MetalBuffer::byte_len))
            .collect();
        self.cuts.make(device, spares, &places, records)
    }

    /// **Keeps a verify's partials at the pool's window**, a drafter being attached (the coordinator's ruling of
    /// 2026-12-04): its verifies keep their rows side by side, and the host charges the growth with the drafter
    /// (`crate::placement::verify_partials_growth_bytes`). The role is cut now, at the figure the last scratch cut read (a cut after the attach keeps it).
    pub(crate) fn keep_verify_partials(&mut self, device: &MetalDevice) -> AppleResult<()> {
        self.verifies = true;
        self.partials_kept = self.verify_partials;
        // a Stream program's attention keeps its partials in the program's own scratch, by its runs: the engine's role is
        // never read there, so nothing is cut for it (TF-P02-140)
        if self.program.is_some() {
            return Ok(());
        }
        self.scratch.cut(device, [(PARTIALS, self.partials_kept)])
    }

    /// **Gives back what a drafter grew**, the drafter detached: the partials cut back to
    /// [`crate::placement::PASS_PARTIALS_KEPT_BYTES`] and the capture to its placeholder, so the device holds the target's
    /// own price again (the host charges the drafter no more).
    pub(crate) fn drop_drafter_scratch(&mut self, device: &MetalDevice) -> AppleResult<()> {
        let grown = self.verifies || self.capture_kept != crate::placement::PASS_PLACEHOLDER_BYTES;
        self.verifies = false;
        self.partials_kept = crate::placement::PASS_PARTIALS_KEPT_BYTES;
        self.capture_kept = crate::placement::PASS_PLACEHOLDER_BYTES;
        if !grown {
            return Ok(());
        }
        let partials = PARTIALS;
        self.scratch
            .narrow(device, partials, self.partials_kept as usize)?;
        self.scratch
            .narrow(device, CAPTURE, self.capture_kept as usize)
    }

    /// Tests: what the kept partials grew by past [`crate::placement::PASS_PARTIALS_KEPT_BYTES`], in whole pages.
    #[cfg(test)]
    pub(crate) fn verify_partials_growth(&self) -> u64 {
        let page = crate::ffi::page_bytes() as u64;
        crate::placement::charged(self.partials_kept, page).saturating_sub(
            crate::placement::charged(crate::placement::PASS_PARTIALS_KEPT_BYTES, page),
        )
    }

    /// Tests: poison every kept working buffer before each pass takes it ([`crate::pass_scratch::PassScratch`]).
    #[cfg(test)]
    pub(crate) fn poison_pass_scratch(&mut self, poison: bool) {
        self.scratch.set_poison(poison);
    }

    /// Tests: the bytes the pass's kept working buffers hold.
    #[cfg(test)]
    pub(crate) fn pass_scratch_bytes(&self) -> usize {
        self.scratch.kept_bytes()
            + self.cuts.kept_bytes()
            + self
                .program
                .as_deref()
                .map_or(0, stream::MetalStream::scratch_bytes)
    }

    /// **The records a verify's checkpointing runs take before the pass takes any buffer** (`checkpointing`: each such
    /// run's seat and rows, in run order): the call's replay rows, cut for those rows alone (the memory contract's C3),
    /// each run's at its offset among them, made before any checkpoint is taken (so a refusal here takes nothing) and under
    /// `OneBudget(P)` charged as a record until the call's last seat commits (the spare where it is wide enough, else new
    /// ones; rows a pass that failed before its teardown left go to the spare first); then each seat's Shadow record (a
    /// spare state or checkpoint of the shared table first, else one mapped and charged: spare records give way, the caches
    /// are cut down past their live blocks). A checkpoint the budget cannot hold refuses the pass before any buffer is
    /// taken, as the host's shortage `records-short bytes=<N> need=shadow` (`BUSY`, nothing moved). Answers each run's
    /// first row among the call's replay rows. The hybrid's pass and the Stream program's take them alike.
    fn take_verify_records(
        &mut self,
        device: &MetalDevice,
        checkpointing: &[(usize, usize)],
    ) -> AppleResult<Vec<usize>> {
        if let Some(left) = self.call_saves.take() {
            self.give_saves(left)?;
        }
        let mut save_rows = 0_usize;
        let mut saved_at = Vec::with_capacity(checkpointing.len());
        for &(_, count) in checkpointing {
            saved_at.push(save_rows);
            save_rows += count;
        }
        let holders = checkpointing.len();
        if save_rows > 0 {
            // a Replay record of the shared table: a spare at least this wide, else one mapped, the room made for it before
            // the part is the rows' exact bytes (a spare is taken only where it holds at least as many rows; the charge,
            // in whole pages, can be one figure for several row counts)
            let bytes = self.saves_record_bytes(save_rows);
            let parts = [tenta_pool_runtime::RecordPart {
                place: tenta_pool_runtime::RecordPlace::Card(0),
                bytes: self.saves_exact_bytes(save_rows),
            }];
            if !self.replay_spare_holds(&parts) {
                self.room_for_record(device, bytes)?;
            }
            let taken =
                self.with_records(Some(device), false, save_rows, |records, device_records| {
                    records.take_replay(device_records, &parts, (bytes, bytes))
                })?;
            let slot = match taken {
                tenta_pool_runtime::TakeOutcome::Taken { slot, .. } => slot,
                tenta_pool_runtime::TakeOutcome::Dry { .. }
                | tenta_pool_runtime::TakeOutcome::NoSlot => {
                    return Err(no_room(&self.pool, bytes));
                }
            };
            let buffers = self
                .replay_sets
                .get_mut(slot as usize)
                .and_then(Option::take)
                .ok_or(AppleRefusal::OutOfRange)?
                .0;
            self.call_saves = Some(VerifySaves {
                buffers,
                holders,
                slot,
            });
        }
        for &(seat, _) in checkpointing {
            if self.verify.get(seat).is_some_and(Option::is_none) {
                let bytes = self.checkpoint_record_bytes();
                // **a checkpoint the budget cannot back is the host's shortage, by the sentence it matches**
                // (`records-short bytes=<N> need=shadow`, `BUSY`): refused before the pass takes any buffer or writes
                // any state, so the verify moved nothing
                let shadow_short = || AppleRefusal::RecordsShort {
                    bytes,
                    need: "shadow",
                };
                if self.spare_state_count() == 0 {
                    self.room_for_record(device, bytes)
                        .map_err(|refusal| match refusal {
                            AppleRefusal::BudgetShort { .. } | AppleRefusal::RoomShort(_) => {
                                shadow_short()
                            }
                            other => other,
                        })?;
                }
                let parts = [tenta_pool_runtime::RecordPart {
                    place: tenta_pool_runtime::RecordPlace::Card(0),
                    bytes,
                }];
                let taken =
                    self.with_records(Some(device), false, 0, |records, device_records| {
                        records.take_mapped(
                            device_records,
                            tenta_pool_runtime::RecordKind::Shadow,
                            seat,
                            &parts,
                            (bytes, bytes),
                        )
                    })?;
                let slot = match taken {
                    tenta_pool_runtime::TakeOutcome::Taken { slot, .. } => slot,
                    tenta_pool_runtime::TakeOutcome::Dry { .. }
                    | tenta_pool_runtime::TakeOutcome::NoSlot => {
                        return Err(shadow_short());
                    }
                };
                let checkpoint = self
                    .record_sets
                    .get_mut(slot as usize)
                    .and_then(Option::take)
                    .ok_or(AppleRefusal::OutOfRange)?;
                self.verify[seat] = Some(VerifyBuffers { checkpoint });
            }
        }
        Ok(saved_at)
    }

    /// **The call's replay rows go to the call** (each checkpointing seat, `(seat, its first row among them)`, holding
    /// its rows until it commits), the rows of a pass that failed given back at once; `saves` the buffers the pass's set
    /// held, in [`Self::replay_row_bytes`]'s order. The hybrid's pass and the Stream program's hand them back alike.
    fn keep_call_saves(
        &mut self,
        saves: impl Iterator<Item = MetalBuffer>,
        ran: bool,
        checkpointing: &[(usize, usize)],
    ) {
        let Some(mut call_saves) = self.call_saves.take() else {
            return;
        };
        let widths = self.replay_row_bytes().len();
        call_saves.buffers.extend(saves.take(widths));
        if ran && call_saves.buffers.len() == widths {
            let call = match self.verify_saves.iter().position(Option::is_none) {
                Some(free) => free,
                None => {
                    self.verify_saves.push(None);
                    self.verify_saves.len() - 1
                }
            };
            for &(seat, save_at) in checkpointing {
                if let Some(slot) = self.verify_rows_at.get_mut(seat) {
                    *slot = Some((call, save_at));
                }
            }
            self.verify_saves[call] = Some(call_saves);
        } else {
            // a failed pass's rows are no call's: the shared table keeps them as a spare while they are whole
            let _ = self.give_saves(call_saves);
        }
    }

    /// **One pass over `runs`**, one command buffer: each run is a seat and the tokens it takes at
    /// the positions it holds. The norms, products, feed-forward and head run over every run's rows
    /// at once, so the weights are read once for all the seats; attention, the cache append, the
    /// convolution and the recurrence run per seat on views of the shared row buffers, each seat
    /// with its own block table, recurrent state and verify checkpoint.
    ///
    /// `verify` leaves the positions un-held (the verify keeps them pending) and checkpoints a run
    /// of more than one row; `all_rows` answers every row rather than the last row of the single
    /// run. Answered rows are in run order then token order; one `picked` flags answers its greedy
    /// pick, computed on the device (`pick_rows_f32`), and its logits are not read back.
    #[allow(clippy::too_many_lines)]
    fn pass(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[PassRun<'_>],
        verify: bool,
        all_rows: bool,
        picked: &[Pick],
    ) -> AppleResult<(PassAnswers, f64)> {
        self.settle_replays()?;
        for run in runs {
            self.dflash_note_text(run.seat, run.tokens);
        }
        if self.program.is_some() {
            let answered = if all_rows {
                stream::PassAnswered::All
            } else {
                stream::PassAnswered::Last
            };
            return self.stream_pass(device, arena, runs, verify, answered, picked);
        }
        let all_rows = all_rows || verify || runs.len() > 1;
        self.pass_encoded = false;
        if let Some(stream) = self.stream.as_mut() {
            stream
                .driver
                .begin_pass()
                .map_err(|error| crate::engine::stream_refusal(&error))?;
        }
        let want_hp = self.mtp.is_some();
        // **The layers this pass runs** (ABI 80): every one, or a lone prompt chunk's segment
        let cuts = !verify
            && runs.len() == 1
            && runs
                .iter()
                .all(|run| run.seat == self.active && run.images.is_none());
        let segment = self.take_segment(cuts)?;
        // The pass-over flag is this pass's alone: taken here, so nothing later inherits it.
        let passed_over = std::mem::take(&mut self.pass_over);
        let capture_layers = self.segment_captures(segment, |engine| {
            if passed_over {
                Vec::new()
            } else if engine.dflash.is_some() {
                // (the shared idle rule) a pass none of whose seats feeds the drafter captures nothing
                if engine.dflash_pass_feeds(
                    runs.iter()
                        .map(|run| (run.seat, engine.pool.held(run.seat))),
                ) {
                    engine.dflash_capture_layers()
                } else {
                    Vec::new()
                }
            } else if engine.dspine.is_some() {
                engine.dspine_capture_layers()
            } else {
                engine
                    .dump
                    .as_ref()
                    .map_or_else(Vec::new, |dump| dump.layers().to_vec())
            }
        });
        let active = self.active;
        // What each run is: where its seat stands, how many rows it has and where they start among
        // the pass's rows; whether it checkpoints; and where its extra buffers sit in the set.
        struct Info {
            seat: usize,
            first: usize,
            count: usize,
            offset: usize,
            checkpointing: bool,
            verify_at: Option<usize>,
            extra_at: Option<usize>,
            /// The row its replay rows start at among the call's (a checkpointing run's).
            save_at: usize,
        }
        let mut infos: Vec<Info> = Vec::with_capacity(runs.len());
        let mut count = 0_usize;
        for run in runs {
            if run.tokens.is_empty() || infos.iter().any(|info| info.seat == run.seat) {
                return Err(AppleRefusal::NotComputed(
                    "a pass with an empty run, or two runs of one seat".to_owned(),
                ));
            }
            infos.push(Info {
                seat: run.seat,
                first: self.pool.held(run.seat),
                count: run.tokens.len(),
                offset: count,
                // A verify pass of one row is an ordinary step; of more, it checkpoints and keeps
                // what a commit of fewer rows replays.
                checkpointing: verify && run.tokens.len() > 1,
                verify_at: None,
                extra_at: None,
                save_at: 0,
            });
            count += run.tokens.len();
        }
        let checkpointing: Vec<(usize, usize)> = infos
            .iter()
            .filter(|info| info.checkpointing)
            .map(|info| (info.seat, info.count))
            .collect();
        let saved_at = self.take_verify_records(device, &checkpointing)?;
        for (info, at) in infos
            .iter_mut()
            .filter(|info| info.checkpointing)
            .zip(saved_at)
        {
            info.save_at = at;
        }
        let tokens: Vec<u32> = runs
            .iter()
            .flat_map(|run| run.tokens.iter().copied())
            .collect();
        self.rows_mode.set(verify || runs.len() > 1);
        let rows = narrow(count, "tokens")?;
        let widths = self.widths;
        let hidden = narrow(widths.hidden, "width")?;
        let head_dim = narrow(widths.head_dim, "head width")?;
        let query_heads = narrow(widths.query_heads, "query heads")?;
        let kv_heads = narrow(widths.kv_heads, "key-value heads")?;
        let epsilon = self.epsilon;
        let mut positions: Vec<u32> = Vec::with_capacity(count);
        for info in &infos {
            for position in info.first..info.first + info.count {
                positions.push(narrow(position, "position")?);
            }
        }
        // **A seat with image runs turns by three position ids a row** (IMROPE): its image rows at
        // their run's `[t, row, col]`, its text rows at their rotary position in all three.
        let mut position_ids: Vec<[u32; 3]> = Vec::new();
        if infos.iter().any(|info| {
            self.ropes
                .get(info.seat)
                .is_some_and(|rope| !rope.is_plain())
        }) {
            for info in &infos {
                let runs = self.ropes.get(info.seat).map_or(&[][..], SeatRope::runs);
                for position in info.first..info.first + info.count {
                    let ids = row_position_ids(runs, position).ok_or(AppleRefusal::OutOfRange)?;
                    position_ids.push(ids.map(|id| u32::try_from(id).unwrap_or(0)));
                }
            }
        }
        let image_pass = runs.iter().find_map(|run| run.images.as_ref());
        let query_rotary = RotaryShape::new(
            rows,
            query_heads,
            head_dim,
            narrow(widths.rotary_dim, "rotary width")?,
            RotaryPairing::Split,
        )?;
        let key_rotary = RotaryShape::new(
            rows,
            kv_heads,
            head_dim,
            narrow(widths.rotary_dim, "rotary width")?,
            RotaryPairing::Split,
        )?;
        let embedding_format = format_of(self.plan.embedding_kind)?;
        let gather = GatherShape::new(
            embedding_format,
            narrow(widths.vocabulary, "vocabulary")?,
            hidden,
            rows,
        )?
        .with_group_shift(self.embedding_group_shift)?;
        let embedding = arena.view(
            self.weights_base
                + usize::try_from(self.plan.embedding_offset)
                    .map_err(|_| AppleRefusal::OutOfRange)?,
            gather.table_bytes(),
        )?;
        let norm_shape = RmsNormShape::new(rows, hidden, epsilon)?;
        let last_norm = RmsNormShape::new(1, hidden, epsilon)?;
        let query_norm = RmsNormShape::new(rows * query_heads, head_dim, epsilon)?
            .with_input_stride(if widths.gated { 2 * head_dim } else { head_dim })?;
        let key_norm = RmsNormShape::new(rows * kv_heads, head_dim, epsilon)?;
        let gate = GateShape::new(rows * query_heads, head_dim, 2 * head_dim)?;
        let residual = ElementwiseShape::new(narrow(widths.hidden * count, "residual")?)?;
        let activation = ElementwiseShape::new(narrow(widths.feed_forward * count, "activation")?)?;
        // Each run's attention and cache-append shapes; a decode row (one token, or each row of a
        // verify or batched pass) runs the split attention. A run's split partials lie at its own
        // place in the partials buffer: runs do not share them, so their attention can run side by side.
        let mut attention_runs: Vec<crate::kv_stream::AttentionRun> =
            Vec::with_capacity(infos.len());
        let mut partials_bytes = 4_usize;
        let mut partials_end = 0_usize;
        for info in &infos {
            let attention = AttentionShape::new(
                query_heads,
                kv_heads,
                head_dim,
                narrow(info.count, "tokens")?,
                narrow(info.first, "position")?,
                (head_dim as f32).sqrt().recip(),
            )?;
            let split = (all_rows || info.count < ATTENTION_PROMPT_MIN_ROWS)
                && KernelSet::attention_chunk_serves(attention);
            let partials_at = partials_end;
            if split {
                let bytes = KernelSet::attention_chunk_bytes(attention);
                partials_end += bytes.next_multiple_of(256);
                partials_bytes = partials_end.max(4);
            }
            attention_runs.push(crate::kv_stream::AttentionRun {
                append: PagedAppendShape::new(
                    self.pool.paging(),
                    narrow(info.first, "position")?,
                    narrow(info.count, "tokens")?,
                )?,
                attention,
                split,
                offset: info.offset,
                rows: info.count,
                partials_at,
            });
        }
        // **A pass whose seats hold blocks on the disk tier reads them through the stream window in its attention layers**
        // (ADR-0069 B3, commit 3, the dense engine's road): the shared plan of its rows, or nothing at all where no seat
        // is on disk (today's dispatches). Each run steps from where its seat stands (`held`, a recurrent seat never
        // rewinds; a start again at 0 of a seat on disk gives its blocks back first, `restart_lets_the_tier_go`), so the
        // history the plan reads is the one the seat's recurrent state integrated.
        let stream_runs: Vec<(usize, usize, usize)> = infos
            .iter()
            .map(|info| (info.seat, info.first, info.count))
            .collect();
        let pass_stream = crate::kv_stream::StreamedPass::of(
            device,
            &self.pool,
            self.stream_window.as_ref(),
            &stream_runs,
            0,
        )?;
        // The recurrence's shapes exist only for a model that has one: the row-wide ones, and each
        // run's own convolution, normalisation and delta shapes.
        struct RecurrenceRun {
            conv: ConvShape,
            l2: L2NormShape,
            /// The convolution and the l2 norms in one launch, where the heads are whole SIMD rows.
            prework: Option<PreworkShape>,
            delta: DeltaShape,
        }
        let recurrent = if widths.value_heads == 0 {
            None
        } else {
            let state = narrow(widths.state, "state width")?;
            let key_heads = narrow(widths.key_heads, "key heads")?;
            let value_heads = narrow(widths.value_heads, "value heads")?;
            let mut per_run = Vec::with_capacity(infos.len());
            for info in &infos {
                let run_rows = narrow(info.count, "tokens")?;
                let conv = ConvShape::new(
                    run_rows,
                    narrow(widths.channels(), "channels")?,
                    narrow(widths.conv_kernel, "taps")?,
                )?;
                per_run.push(RecurrenceRun {
                    conv,
                    prework: PreworkShape::new(conv, state, 2 * key_heads, epsilon).ok(),
                    l2: L2NormShape::new(run_rows * 2 * key_heads, state, epsilon)?
                        .grouped(2 * key_heads, narrow(widths.channels(), "channels")?)?,
                    delta: DeltaShape::new(
                        run_rows,
                        key_heads,
                        value_heads,
                        state,
                        (state as f32).sqrt().recip(),
                    )?,
                });
            }
            Some((
                per_run,
                RmsNormShape::new(rows * value_heads, state, epsilon)?,
                ElementwiseShape::new(narrow(widths.inner() * count, "recurrence output")?)?,
            ))
        };

        let answer_rows = if all_rows { count } else { 1 };
        // the picks as the call names them (a cut keeps them: the call that goes on names the same)
        let asked = picked;
        let picked = picked.get(..answer_rows.min(picked.len())).unwrap_or(&[]);
        // **the dump records every pass's pick** (`follow_dump` reads its row): under it a row that answers nothing is
        // answered as logits, as before `Pick::Nothing`
        let dumped: Vec<Pick>;
        let picked = if self.dump.is_some() {
            dumped = picked
                .iter()
                .map(|pick| match pick {
                    Pick::Nothing => Pick::Logits,
                    other => *other,
                })
                .collect();
            &dumped[..]
        } else {
            picked
        };
        // **a pass that answers nothing runs no head** (`Pick::Nothing`): no last-row norm, head or pick; the post-norm
        // rows the MTP head follows are still kept
        let headless = !all_rows && Pick::none_answered(picked);
        crate::platform::count_headless(headless);
        let pick_list = stage_picks(picked)?;
        let picks = PickBuffers::staged(self.picks.take(), device, self.pool.seats(), &pick_list)?;
        let pick_params = picks.params_offset();
        // The stash row a drafter's short pass captures into (set with the capture's buffer).
        let mut stash_rows: Option<usize> = None;
        // The rows a target layer the drafter's stash holds.
        let stash_stride = if self.dspine.is_some() {
            DSPINE_STASH_ROWS
        } else {
            DFLASH_STASH_ROWS
        };
        // **Nothing an earlier pass left decides this one's conversions**: a pass that failed between a half copy and the
        // product that reads it would otherwise make this pass's first product read the kept half rows of another pass
        self.fresh_product_group();
        self.i8_ready.set(false);
        // the carry and the store are taken out for the pass and given back after it, whatever it answers (as the dense
        // pass does): nothing between here and the set refuses
        let mut carry = match (&pass_stream, self.stream_window.as_mut()) {
            (Some(kv), Some(window)) => {
                Some(window.take_carry(device, kv.carries(&attention_runs).1)?)
            }
            _ => None,
        };
        // The set: the seat's buffers, then the pick buffers, then this pass's working buffers (a streamed pass's carry
        // the set's last).
        let mut store = if pass_stream.is_some() {
            self.pool.jobs_mut().take_store()
        } else {
            None
        };
        let carry_slot = std::cell::Cell::new(None::<usize>);
        // **A cut pass begins or goes on** (ABI 80): the rows the segment before kept, the record it walks in the seat's
        // places, the capture its taps go to
        let mut cut = self.open_cut(
            runs.iter().map(|run| run.seat),
            segment,
            !capture_layers.is_empty(),
        );
        let mut set = std::mem::take(&mut self.seat);
        // the streamed run's ledger is the pass's while it runs (the set holds its two slots)
        let mut stream = self.stream.take();
        let pick_capacity = picks.lend(&mut set);
        let base = set.len();
        let (pick_indices, pick_records) = (base - 2, base - 1);
        let slot = |role: usize| base + role;
        let places = self.recurrent.len();
        let recurrent_places = places;
        let encoded = std::cell::Cell::new(false);
        let outcome = (|| -> AppleResult<(PassAnswers, f64)> {
            // A role the shape does not have (dense `qwen3`'s recurrence) still takes the
            // allocator's floor of one word.
            for (role, elements) in pass_rows(&widths).into_iter().enumerate() {
                let own = self.scratch_take(device, role, elements * count * 4)?;
                set.push(if role == HIDDEN || role == NORMED {
                    cut.resume_rows(&mut self.cuts, own)
                } else {
                    own
                });
            }
            set.push(self.scratch_take(device, LAST_NORMED, widths.hidden * answer_rows * 4)?);
            set.push(self.scratch_take(device, LOGITS, widths.vocabulary * answer_rows * 4)?);
            set.push(
                self.scratch_upload(
                    device,
                    TOKENS,
                    &tokens
                        .iter()
                        .flat_map(|token| token.to_le_bytes())
                        .collect::<Vec<_>>(),
                )?,
            );
            let table = if position_ids.is_empty() {
                query_rotary.table(self.rope_base, &positions)?
            } else {
                query_rotary.table_ids(self.rope_base, &position_ids)?
            };
            set.push(self.scratch_upload(device, ROTARY, &floats(&table))?);
            // The half copy of a projection's input: the widest input any product reads.
            let widest = widths
                .hidden
                .max(widths.feed_forward)
                .max(widths.inner())
                .max(widths.query_heads * widths.head_dim);
            set.push(self.scratch_take(device, HALF_INPUT, widest * count * 2)?);
            set.push(self.scratch_take_within(device, PARTIALS, partials_bytes)?);
            // the post-norm rows an earlier pass kept for a head that did not follow them go back first, so the role is
            // never held twice
            if let Some(kept) = self.post_hidden.take() {
                self.scratch_keep(POST_HIDDEN, kept);
            }
            set.push(self.scratch_take(
                device,
                POST_HIDDEN,
                if want_hp {
                    widths.hidden * count * 4
                } else {
                    4
                },
            )?);
            // A drafter's short pass captures into its stash, its follow planned for later.
            self.capture_stash = None;
            let stash_at = if capture_layers.is_empty() || segment.is_some() {
                None
            } else if self.dspine.is_some() {
                self.dspine_stash_at(device, count)
            } else if self.dflash.is_some() {
                self.dflash_stash_at(device, count)
            } else {
                None
            };
            let stash = stash_at.and_then(|_| {
                if self.dspine.is_some() {
                    self.dspine_take_stash()
                } else {
                    self.dflash_take_stash()
                }
            });
            stash_rows = stash.as_ref().and(stash_at);
            set.push(match stash {
                Some(stash) => stash,
                None if segment.is_some() && !capture_layers.is_empty() => {
                    cut.take_capture(capture_layers.len() * widths.hidden * count * 4)?
                }
                None => self.scratch_take_within(
                    device,
                    CAPTURE,
                    if capture_layers.is_empty() {
                        4
                    } else {
                        capture_layers.len() * widths.hidden * count * 4
                    },
                )?,
            });
            let [i8_act, i8_scale, i8_sums] = self.i8.as_ref().map_or([4; 3], |planes| {
                planes.scratch(count).map(|bytes| bytes.max(4))
            });
            set.push(self.scratch_take_within(device, I8_ACT, i8_act)?);
            set.push(self.scratch_take_within(device, I8_SCALE, i8_scale)?);
            set.push(self.scratch_take_within(device, I8_SUMS, i8_sums)?);
            self.i8_slots
                .set((slot(I8_ACT), slot(I8_SCALE), slot(I8_SUMS)));
            match image_pass {
                Some(images) => {
                    set.push(
                        self.scratch_upload_within(
                            device,
                            IMAGE_MAP,
                            &images
                                .map
                                .iter()
                                .flat_map(|index| index.to_le_bytes())
                                .collect::<Vec<_>>(),
                        )?,
                    );
                    set.push(self.scratch_upload_within(device, IMAGE_ROWS, images.rows)?);
                }
                None => {
                    set.push(self.scratch_take_within(device, IMAGE_MAP, 4)?);
                    set.push(self.scratch_take_within(device, IMAGE_ROWS, 4)?);
                }
            }
            // The buffers a verify pass checkpoints and saves into, after every working buffer:
            // each checkpointing run's, in run order; then the recurrent buffers of every run whose
            // seat is not the one the persistent set holds.
            for info in &mut infos {
                if !info.checkpointing {
                    continue;
                }
                let own = match self.verify.get_mut(info.seat).and_then(Option::take) {
                    Some(buffers) => buffers,
                    // made here with no record of the pool charged for it (the loop above makes and charges every
                    // checkpoint first): the engine's own holding
                    None => {
                        self.verify_buffers(device, crate::device::HeldAs::Fixed, &set[..base])?
                    }
                };
                info.verify_at = Some(set.len());
                set.extend(own.checkpoint);
            }
            // the call's replay rows, once, after the checkpoints
            let saves_at = set.len();
            if let Some(saves) = self.call_saves.as_mut() {
                set.append(&mut saves.buffers);
            }
            for info in &mut infos {
                if info.seat == active {
                    continue;
                }
                info.extra_at = Some(set.len());
                for index in 0..places {
                    let buffer = self
                        .states
                        .get_mut(info.seat)
                        .and_then(|own| own.get_mut(index))
                        .and_then(Option::take)
                        .ok_or(AppleRefusal::OutOfRange)?;
                    set.push(buffer);
                }
            }
            // (ABI 80) a cut pass walks a copy of its seat's record
            cut.walk(
                &mut set,
                &self.recurrent,
                infos.iter().map(|info| info.extra_at),
            )?;
            // the streamed pass's carry, after every other buffer (taken back before the teardown splits the set)
            if let Some(carry) = carry.take() {
                carry_slot.set(Some(set.len()));
                set.push(carry);
            }
            let this: &Self = self;
            let kernels = &this.kernels;
            let vectors = &this.vectors;
            // a streamed run binds its card table (its row, no store id); every other run the pool's own row
            let tables: Vec<MetalView<'_>> = infos
                .iter()
                .enumerate()
                .map(|(run, info)| {
                    pass_stream
                        .as_ref()
                        .and_then(|kv| kv.card_table(run))
                        .map_or_else(|| this.pool.row(info.seat), Ok)
                })
                .collect::<AppleResult<_>>()?;
            // Where run `run`'s buffer at persistent place `place` sits in the set.
            let place_slot = |run: usize, place: usize| -> usize {
                match infos[run].extra_at {
                    None => place,
                    Some(at) => {
                        at + this
                            .recurrent
                            .iter()
                            .position(|candidate| *candidate == place)
                            .unwrap_or(0)
                    }
                }
            };
            let (mut hidden_slot, mut spare_slot) = (slot(HIDDEN), slot(SPARE));
            let (normed, projected) = (slot(NORMED), slot(PROJECTED));
            // **When layers stream** (ADR-0040) the pass is cut at each slot reuse, as the dense engine's
            // is: every streamed layer a command buffer reads is staged into its slot before the buffer
            // opens (read from the spill file and checked leaf by leaf where it lies), and a streamed
            // layer whose slot the open buffer already names ends the buffer there. The hidden rows and
            // each seat's recurrent state and window cross the cut in the set, where they live.
            let mut cut_seconds = 0.0_f64;
            // the layer the open command buffer began at
            let mut opened_at = cut.span().start;
            if let (Some(stream), Some((spill, tiers))) = (stream.as_mut(), arena.stream) {
                let mut slots = crate::engine::SetSlots {
                    set: &mut set,
                    base: stream.slot_base,
                };
                stream
                    .driver
                    .stage_from(0, tiers, spill, &mut slots)
                    .map_err(|error| crate::engine::stream_refusal(&error))?;
            }
            encoded.set(true);
            let mut batch = device.batch_with(&mut set, true)?;
            let (token_slot, rotary) = (slot(TOKENS), slot(ROTARY));
            cut.encode_opening(&mut batch, kernels)?;
            // (a cut pass that goes on starts from the rows its segment before kept)
            if !cut.goes_on() {
                batch.encode(move |set| {
                    let ([tokens], [output]) = set.slots([token_slot], [hidden_slot])?;
                    kernels.gather_rows_f32(gather, embedding, tokens, output)
                })?;
            }
            if image_pass.is_some() {
                let (map_slot, rows_slot) = (slot(IMAGE_MAP), slot(IMAGE_ROWS));
                batch.encode(move |set| {
                    let ([map, source], [output]) =
                        set.slots([map_slot, rows_slot], [hidden_slot])?;
                    kernels.substitute_rows_f32(rows, hidden, map, source, output)
                })?;
            }
            for (run, info) in infos.iter().enumerate() {
                if let Some(verify_at) = info.verify_at {
                    for (index, place) in this.recurrent.iter().enumerate().take(recurrent_places) {
                        let (source_slot, target) = (place_slot(run, *place), verify_at + index);
                        batch.encode(move |set| {
                            let ([source], [destination]) = set.slots([source_slot], [target])?;
                            kernels.copy_f32((source.byte_len() / 4) as u32, source, destination)
                        })?;
                    }
                }
            }
            // (a streamed pass is several command buffers: its stages are not timed)
            let stage_times = stage_times() && stream.is_none();
            let mut stages: Vec<&'static str> = Vec::new();
            // Ends the stage just encoded: its command buffer goes to the device under its name.
            macro_rules! stage {
                ($name:expr) => {
                    if stage_times {
                        batch.flush()?;
                        stages.push($name);
                    }
                };
            }
            let mut recurrent_ordinal = 0_usize;
            // the pool's ordinal of the next attention layer (its arenas, `ArenaHost::arenas`)
            let mut attention_ordinal = 0_usize;
            // (the segment before made the norm of the layer a cut pass goes on from)
            let mut norm_done = cut.goes_on();
            for (layer_index, (layer, seat)) in this.plan.layers.iter().zip(&this.seats).enumerate()
            {
                // **a cut pass's segment runs its own layers** (ABI 80), the ordinals stepping past the ones before them
                if layer_index >= cut.span().end {
                    break;
                }
                if layer_index < cut.span().start {
                    if matches!(seat, Seat::Attention { .. }) {
                        attention_ordinal += 1;
                    } else {
                        recurrent_ordinal += 1;
                    }
                    continue;
                }
                // Where this layer's planes are: the arena held in memory, or its unit's staging slot,
                // the command buffer cut first where the open one already names that slot.
                let source = match (stream.as_mut(), arena.stream) {
                    (Some(stream), Some((spill, tiers))) => {
                        if stream.driver.step(layer_index, tiers) == StreamStep::CutFirst {
                            cut_seconds += batch.finish()?.gpu_seconds;
                            stream.driver.cut();
                            let mut slots = crate::engine::SetSlots {
                                set: &mut set,
                                base: stream.slot_base,
                            };
                            let from = layer_index.saturating_sub(tiers.first_layer);
                            stream
                                .driver
                                .stage_from(from, tiers, spill, &mut slots)
                                .map_err(|error| crate::engine::stream_refusal(&error))?;
                            batch = device.batch_with(&mut set, true)?;
                            opened_at = layer_index;
                        }
                        match stream.driver.step(layer_index, tiers) {
                            StreamStep::Arena => LayerSource::Arena,
                            StreamStep::Slot { slot, unit } => LayerSource::Slot {
                                index: stream.slot_base + slot,
                                unit,
                            },
                            StreamStep::CutFirst => {
                                return Err(AppleRefusal::WeightTiers(format!(
                                    "streamed layer {layer_index} found no staging slot free"
                                )));
                            }
                        }
                    }
                    (Some(_), None) => {
                        return Err(AppleRefusal::StreamedEngine(
                            crate::refusal::STREAMED_HYBRID_RUN,
                        ));
                    }
                    _ => LayerSource::Arena,
                };
                // A narrow pass is bound by the device's own time, which the encoding of the layers
                // still to come would otherwise start after: what is encoded goes to the device
                // now and the rest follows in the next command buffer of the queue. The first
                // commit comes after two layers, so the device starts as early as it can.
                // (never right after a cut: the buffer it opened holds nothing yet)
                if !stage_times
                    && count <= FLUSH_MAX_ROWS
                    && layer_index > opened_at
                    && (layer_index == 2 || layer_index % FLUSH_LAYERS == 0)
                {
                    batch.flush()?;
                }
                // The previous layer's closing residual add made this norm in the same dispatch.
                if !std::mem::take(&mut norm_done) {
                    let attn_norm = layer.attn_norm;
                    batch.encode(move |set| {
                        let ([input], [output]) = set.slots([hidden_slot], [normed])?;
                        let weight = vector_view(vectors, attn_norm, widths.hidden)?;
                        kernels.rms_norm_f32(norm_shape, input, weight, output)
                    })?;
                }
                match (*seat, layer.query, layer.key, layer.value, layer.output) {
                    (
                        Seat::Attention { keys, values },
                        Some(query_plane),
                        Some(key_plane),
                        Some(value_plane),
                        Some(output_plane),
                    ) => {
                        let (projection, key, value) =
                            (slot(QUERY_PROJECTION), slot(KEY), slot(VALUE));
                        let (query, key_normed, attended) =
                            (slot(QUERY), slot(KEY_NORMED), slot(ATTENDED));
                        // The three projections share `normed`: converted once.
                        for (index, (plane, rows_read, output)) in [
                            (query_plane, widths.query_rows(), projection),
                            (key_plane, widths.kv(), key),
                            (value_plane, widths.kv(), value),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            this.encode_product(
                                &mut batch,
                                (arena, source),
                                plane,
                                rows_read,
                                rows,
                                normed,
                                output,
                                slot(HALF_INPUT),
                                index == 0,
                            )?;
                        }
                        stage!("projections");
                        let (q_norm, k_norm) = (layer.q_norm, layer.k_norm);
                        batch.encode(move |set| {
                            let ([input], [output]) = set.slots([projection], [query])?;
                            let weight = vector_view(vectors, q_norm, widths.head_dim)?;
                            kernels.rms_norm_f32(query_norm, input, weight, output)
                        })?;
                        batch.encode_unordered(move |set| {
                            let ([input], [output]) = set.slots([key], [key_normed])?;
                            let weight = vector_view(vectors, k_norm, widths.head_dim)?;
                            kernels.rms_norm_f32(key_norm, input, weight, output)
                        })?;
                        batch.encode(move |set| {
                            let ([table], [values]) = set.slots([rotary], [query])?;
                            kernels.rotary_f32(query_rotary, values, table)
                        })?;
                        batch.encode_unordered(move |set| {
                            let ([table], [values]) = set.slots([rotary], [key_normed])?;
                            kernels.rotary_f32(key_rotary, values, table)
                        })?;
                        let kv_row_bytes = widths.kv() * 4;
                        let query_row_bytes = widths.query_heads * widths.head_dim * 4;
                        // The runs' cache appends and attention are independent of one another (each seat has its
                        // own blocks, rows and partials): the dense pass's one layer road (`crate::kv_stream`), the
                        // window's rounds after the resident runs where a seat is on disk.
                        let streamed =
                            match (&pass_stream, this.stream_window.as_ref(), store.as_mut()) {
                                (Some(kv), Some(window), Some(store)) => {
                                    Some(crate::kv_stream::Streamed {
                                        stream: kv,
                                        window,
                                        store,
                                        carry: carry_slot.get().ok_or(AppleRefusal::OutOfRange)?,
                                        layer: attention_ordinal,
                                    })
                                }
                                (None, ..) => None,
                                _ => {
                                    return Err(AppleRefusal::NotComputed(
                                        "a streamed pass with no stream window or no disk store"
                                            .to_owned(),
                                    ));
                                }
                            };
                        attention_ordinal += 1;
                        crate::kv_stream::encode_layer(
                            &mut batch,
                            kernels,
                            this.pool.paging(),
                            &attention_runs,
                            &tables,
                            crate::kv_stream::LayerSlots {
                                key_rows: key_normed,
                                value_rows: value,
                                keys,
                                values,
                                query,
                                attended,
                                partials: slot(PARTIALS),
                                kv_row_bytes,
                                query_row_bytes,
                            },
                            streamed,
                        )?;
                        if widths.gated {
                            let offset = widths.head_dim * 4;
                            batch.encode(move |set| {
                                let ([projection], [values]) =
                                    set.slots([projection], [attended])?;
                                let gates = MetalView::new(projection, offset, gate.gate_bytes())?;
                                kernels.sigmoid_gate_f32(gate, gates, values)
                            })?;
                        }
                        stage!("attention");
                        this.encode_product(
                            &mut batch,
                            (arena, source),
                            output_plane,
                            widths.hidden,
                            rows,
                            attended,
                            projected,
                            slot(HALF_INPUT),
                            true,
                        )?;
                        stage!("output product");
                    }
                    (Seat::Recurrence { state, window }, None, None, None, None) => {
                        let (Some((per_run, head_norm, gated_shape)), Some(qkv_plane)) =
                            (recurrent.as_ref(), layer.qkv)
                        else {
                            return Err(malformed(
                                "a recurrent layer of a shape with no recurrence".to_owned(),
                            ));
                        };
                        let (head_norm, gated_shape) = (*head_norm, *gated_shape);
                        let (Some(z_plane), Some(alpha_plane), Some(beta_plane), Some(out_plane)) =
                            (layer.gate, layer.alpha, layer.beta, layer.ssm_out)
                        else {
                            return Err(malformed(
                                "a recurrent layer lost one of its planes".to_owned(),
                            ));
                        };
                        let (mixed, convolved, z) = (slot(MIXED), slot(CONVOLVED), slot(Z));
                        let (alpha, beta, delta_out) = (slot(ALPHA), slot(BETA), slot(DELTA));
                        let (delta_normed, gated) = (slot(DELTA_NORMED), slot(GATED));
                        // The four projections share `normed`: converted once.
                        for (index, (plane, rows_read, output)) in [
                            (qkv_plane, widths.channels(), mixed),
                            (z_plane, widths.inner(), z),
                            (alpha_plane, widths.value_heads, alpha),
                            (beta_plane, widths.value_heads, beta),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            this.encode_product(
                                &mut batch,
                                (arena, source),
                                plane,
                                rows_read,
                                rows,
                                normed,
                                output,
                                slot(HALF_INPUT),
                                index == 0,
                            )?;
                        }
                        stage!("projections");
                        let channel_row = widths.channels() * 4;
                        let gate_row = widths.value_heads * 4;
                        let inner_row = widths.inner() * 4;
                        let (conv_weight, ssm_a, dt_bias, ssm_norm) =
                            (layer.conv, layer.ssm_a, layer.dt_bias, layer.ssm_norm);
                        // Each stage is one group over the runs: a seat's convolution, norm and delta
                        // rule touch only its own rows, window and state, so the seats' dispatches of
                        // a stage sit behind one barrier and run side by side.
                        let mut first_dispatch = true;
                        for info in &infos {
                            if info.verify_at.is_some() {
                                // The recurrence's inputs, kept for the replay of a shorter commit, at the run's rows
                                // among the call's.
                                let saves = saves_at + 3 * recurrent_ordinal;
                                for (source_slot, target, row_bytes) in [
                                    (mixed, saves, channel_row),
                                    (alpha, saves + 1, gate_row),
                                    (beta, saves + 2, gate_row),
                                ] {
                                    let (at, length) =
                                        (info.offset * row_bytes, info.count * row_bytes);
                                    let saved_at = info.save_at * row_bytes;
                                    encode_grouped!(batch, first_dispatch, |set| {
                                        let ([source], [destination]) =
                                            set.slots([source_slot], [target])?;
                                        let source = MetalView::new(source, at, length)?;
                                        let destination =
                                            MetalViewMut::new(destination, saved_at, length)?;
                                        kernels.copy_f32((length / 4) as u32, source, destination)
                                    });
                                }
                            }
                        }
                        let mut first_dispatch = true;
                        for (run, info) in infos.iter().enumerate() {
                            let planned = &per_run[run];
                            let window_slot = place_slot(run, window);
                            let (conv_shape, prework) = (planned.conv, planned.prework);
                            let (at, length) =
                                (info.offset * channel_row, info.count * channel_row);
                            encode_grouped!(batch, first_dispatch, |set| {
                                let ([input], [history, output]) =
                                    set.slots([mixed], [window_slot, convolved])?;
                                let input = MetalView::new(input, at, length)?;
                                let output = MetalViewMut::new(output, at, length)?;
                                let weight = vector_view(
                                    vectors,
                                    conv_weight,
                                    widths.channels() * widths.conv_kernel,
                                )?;
                                match prework {
                                    Some(prework) => kernels
                                        .gdn_prework_f32(prework, input, weight, history, output),
                                    None => kernels.causal_conv_silu_f32(
                                        conv_shape, input, weight, history, output,
                                    ),
                                }
                            });
                        }
                        let mut first_dispatch = true;
                        for (run, info) in infos
                            .iter()
                            .enumerate()
                            .filter(|(run, _)| per_run[*run].prework.is_none())
                        {
                            let l2 = per_run[run].l2;
                            let (at, length) =
                                (info.offset * channel_row, info.count * channel_row);
                            encode_grouped!(batch, first_dispatch, |set| {
                                let ([], [values]) = set.slots([], [convolved])?;
                                let values = MetalViewMut::new(values, at, length)?;
                                kernels.l2_norm_f32(l2, values)
                            });
                        }
                        let mut first_dispatch = true;
                        for (run, info) in infos.iter().enumerate() {
                            let planned = &per_run[run];
                            let state_slot = place_slot(run, state);
                            let delta = planned.delta;
                            let (at, length) =
                                (info.offset * channel_row, info.count * channel_row);
                            let (alpha_at, alpha_length) =
                                (info.offset * gate_row, info.count * gate_row);
                            let (out_at, out_length) =
                                (info.offset * inner_row, info.count * inner_row);
                            encode_grouped!(batch, first_dispatch, |set| {
                                let ([input, alpha, beta], [state, output]) =
                                    set.slots([convolved, alpha, beta], [state_slot, delta_out])?;
                                let input = MetalView::new(input, at, length)?;
                                let alpha = MetalView::new(alpha, alpha_at, alpha_length)?;
                                let beta = MetalView::new(beta, alpha_at, alpha_length)?;
                                let output = MetalViewMut::new(output, out_at, out_length)?;
                                let dt_bias = vector_view(vectors, dt_bias, widths.value_heads)?;
                                let decay = vector_view(vectors, ssm_a, widths.value_heads)?;
                                kernels.gated_delta_f32(
                                    delta, input, alpha, beta, dt_bias, decay, state, output,
                                )
                            });
                        }
                        recurrent_ordinal += 1;
                        batch.encode(move |set| {
                            let ([input], [output]) = set.slots([delta_out], [delta_normed])?;
                            let weight = vector_view(vectors, ssm_norm, widths.state)?;
                            kernels.rms_norm_f32(head_norm, input, weight, output)
                        })?;
                        if this.decode_reads_half(out_plane, rows) {
                            batch.encode(move |set| {
                                let ([gate, up], [output, copy]) =
                                    set.slots([z, delta_normed], [gated, slot(HALF_INPUT)])?;
                                kernels.gated_silu_convert_f16(gated_shape, gate, up, output, copy)
                            })?;
                            this.half_given.set(true);
                        } else {
                            batch.encode(move |set| {
                                let ([gate, up], [output]) =
                                    set.slots([z, delta_normed], [gated])?;
                                kernels.gated_silu_f32(gated_shape, gate, up, output)
                            })?;
                        }
                        stage!("delta rule");
                        this.encode_product(
                            &mut batch,
                            (arena, source),
                            out_plane,
                            widths.hidden,
                            rows,
                            gated,
                            projected,
                            slot(HALF_INPUT),
                            true,
                        )?;
                        stage!("output product");
                    }
                    _ => {
                        return Err(malformed(
                            "a layer's planes disagree with its seat's kind".to_owned(),
                        ));
                    }
                }
                // The residual add and the norm that follows it are one dispatch.
                // The product that reads the norm first takes the half copy from the same pass when it reads one.
                let post_norm = layer.post_norm;
                if this.decode_reads_half(layer.ffn_gate, rows) {
                    batch.encode(move |set| {
                        let ([left, right], [sum, output, copy]) = set.slots(
                            [hidden_slot, projected],
                            [spare_slot, normed, slot(HALF_INPUT)],
                        )?;
                        let weight = vector_view(vectors, post_norm, widths.hidden)?;
                        kernels.residual_rms_norm_f16_f32(
                            norm_shape, left, right, sum, weight, output, copy,
                        )
                    })?;
                    this.half_given.set(true);
                } else {
                    batch.encode(move |set| {
                        let ([left, right], [sum, output]) =
                            set.slots([hidden_slot, projected], [spare_slot, normed])?;
                        let weight = vector_view(vectors, post_norm, widths.hidden)?;
                        kernels.residual_rms_norm_f32(norm_shape, left, right, sum, weight, output)
                    })?;
                }
                std::mem::swap(&mut hidden_slot, &mut spare_slot);
                let (gate_slot, up_slot, activated) =
                    (slot(FFN_GATE), slot(FFN_UP), slot(ACTIVATED));
                for (index, (plane, output)) in
                    [(layer.ffn_gate, gate_slot), (layer.ffn_up, up_slot)]
                        .into_iter()
                        .enumerate()
                {
                    this.encode_product(
                        &mut batch,
                        (arena, source),
                        plane,
                        widths.feed_forward,
                        rows,
                        normed,
                        output,
                        slot(HALF_INPUT),
                        index == 0,
                    )?;
                }
                stage!("feed-forward gate and up");
                if this.decode_reads_half(layer.ffn_down, rows) {
                    batch.encode(move |set| {
                        let ([gate, up], [output, copy]) =
                            set.slots([gate_slot, up_slot], [activated, slot(HALF_INPUT)])?;
                        kernels.gated_silu_convert_f16(activation, gate, up, output, copy)
                    })?;
                    this.half_given.set(true);
                } else {
                    batch.encode(move |set| {
                        let ([gate, up], [output]) =
                            set.slots([gate_slot, up_slot], [activated])?;
                        kernels.gated_silu_f32(activation, gate, up, output)
                    })?;
                }
                this.encode_product(
                    &mut batch,
                    (arena, source),
                    layer.ffn_down,
                    widths.hidden,
                    rows,
                    activated,
                    projected,
                    slot(HALF_INPUT),
                    true,
                )?;
                stage!("feed-forward down");
                if let Some((next_norm, next_first)) = this
                    .plan
                    .layers
                    .get(layer_index + 1)
                    .map(|next| (next.attn_norm, next.qkv.or(next.query)))
                {
                    if next_first.is_some_and(|plane| this.decode_reads_half(plane, rows)) {
                        batch.encode(move |set| {
                            let ([left, right], [sum, output, copy]) = set.slots(
                                [hidden_slot, projected],
                                [spare_slot, normed, slot(HALF_INPUT)],
                            )?;
                            let weight = vector_view(vectors, next_norm, widths.hidden)?;
                            kernels.residual_rms_norm_f16_f32(
                                norm_shape, left, right, sum, weight, output, copy,
                            )
                        })?;
                        this.half_given.set(true);
                    } else {
                        batch.encode(move |set| {
                            let ([left, right], [sum, output]) =
                                set.slots([hidden_slot, projected], [spare_slot, normed])?;
                            let weight = vector_view(vectors, next_norm, widths.hidden)?;
                            kernels
                                .residual_rms_norm_f32(norm_shape, left, right, sum, weight, output)
                        })?;
                    }
                    norm_done = true;
                } else {
                    batch.encode(move |set| {
                        let ([left, right], [output]) =
                            set.slots([hidden_slot, projected], [spare_slot])?;
                        kernels.residual_add_f32(residual, left, right, output)
                    })?;
                }
                std::mem::swap(&mut hidden_slot, &mut spare_slot);
                // A layer the DFlash drafter reads: its residual rows are kept for the context.
                if let Some(captured) = capture_layers
                    .iter()
                    .position(|wanted| *wanted == layer_index)
                {
                    let (capture_slot, source_slot) = (slot(CAPTURE), hidden_slot);
                    let row_bytes = count * widths.hidden * 4;
                    // Layer after layer, `stride` rows each: the pass's own rows, or the stash's.
                    let (stride, first_row) =
                        stash_rows.map_or((count, 0), |at| (stash_stride, at));
                    let at_bytes = (captured * stride + first_row) * widths.hidden * 4;
                    let words = narrow(count * widths.hidden, "capture")?;
                    batch.encode(move |set| {
                        let ([source], [target]) = set.slots([source_slot], [capture_slot])?;
                        kernels.copy_f32(
                            words,
                            source,
                            MetalViewMut::new(target, at_bytes, row_bytes)?,
                        )
                    })?;
                }
            }
            // (ABI 80) the last segment copies the record it walked over the seat's own; one that stops answers nothing
            cut.encode_closing(&mut batch, kernels)?;
            let cutting = cut.stops();
            // The last row: the output norm, then the head. A verify or batched pass answers every row.
            let (last_normed, logits) = (slot(LAST_NORMED), slot(LOGITS));
            let output_norm = this.plan.output_norm;
            let answered = answer_rows;
            let post_hidden = slot(POST_HIDDEN);
            // With a drafter attached every row's post-norm hidden state is kept; a pass that
            // answers every row norms them straight into that buffer and reads the head from it.
            let norm_target = if want_hp { post_hidden } else { last_normed };
            if cutting {
            } else if all_rows {
                batch.encode(move |set| {
                    let ([input], [output]) = set.slots([hidden_slot], [norm_target])?;
                    let weight = vector_view(vectors, output_norm, widths.hidden)?;
                    kernels.rms_norm_f32(norm_shape, input, weight, output)
                })?;
            } else {
                if want_hp {
                    batch.encode(move |set| {
                        let ([input], [output]) = set.slots([hidden_slot], [post_hidden])?;
                        let weight = vector_view(vectors, output_norm, widths.hidden)?;
                        kernels.rms_norm_f32(norm_shape, input, weight, output)
                    })?;
                }
                if !headless {
                    let last = (count - 1) * widths.hidden * 4;
                    batch.encode(move |set| {
                        let ([input], [output]) = set.slots([hidden_slot], [last_normed])?;
                        let weight = vector_view(vectors, output_norm, widths.hidden)?;
                        kernels.rms_norm_f32(
                            last_norm,
                            MetalView::new(input, last, widths.hidden * 4)?,
                            weight,
                            output,
                        )
                    })?;
                }
            }
            if !headless && !cutting {
                this.encode_product(
                    &mut batch,
                    (arena, LayerSource::Arena),
                    this.plan.head,
                    widths.vocabulary,
                    answered as u32,
                    if all_rows { norm_target } else { last_normed },
                    logits,
                    slot(HALF_INPUT),
                    true,
                )?;
                encode_picks(
                    &mut batch,
                    &kernels.picks,
                    &pick_list,
                    widths.vocabulary,
                    pick_params,
                    (logits, pick_indices, pick_records),
                    (answered, this.suppressed.as_ref()),
                )?;
            }
            let (report, spans) = batch.finish_spans()?;
            if let Some(stream) = stream.as_mut() {
                stream.driver.completed();
            }
            let seconds = report.gpu_seconds + cut_seconds;
            if stage_times {
                stages.push("head");
                let from: Vec<usize> = infos.iter().map(|info| info.first).collect();
                report_stage_times(&stages, &spans, (count, &from), seconds);
            }
            let answers = if headless || cutting {
                PassAnswers {
                    vocabulary: widths.vocabulary,
                    ..PassAnswers::default()
                }
            } else {
                read_answers(
                    &set[logits],
                    &set[pick_records],
                    widths.vocabulary,
                    answered,
                    picked,
                )?
            };
            Ok((answers, seconds))
        })();
        self.pass_encoded = encoded.get();
        self.stream = stream;
        // the streamed pass's carry and store go back first (the carry is the set's last)
        if let Some(at) = carry_slot.get()
            && set.len() > at
        {
            let carry = set.remove(at);
            if let Some(window) = self.stream_window.as_mut() {
                window.keep_carry(carry);
            }
        }
        if let Some(store) = store.take() {
            self.pool.jobs_mut().set_store(store);
        }
        // a pass refused before its set held the carry keeps it all the same
        if let (Some(carry), Some(window)) = (carry.take(), self.stream_window.as_mut()) {
            window.keep_carry(carry);
        }
        // (ABI 80) the seat's own record back in its places, the walked copy back to the cuts
        cut.unwalk(&mut set, places);
        // The extra buffers sit after the working buffers: hand them back to their seats.
        let verify_base = base + IMAGE_ROWS + 1;
        let mut tail = if set.len() > verify_base {
            set.split_off(verify_base).into_iter()
        } else {
            Vec::new().into_iter()
        };
        // **The working buffers go back to the scratch**, but the capture a drafter or the dump reads after the pass (a
        // drafter's stash going back to it) and the post-norm rows the MTP head follows
        self.capture = None;
        self.post_hidden = None;
        let working: Vec<MetalBuffer> = if set.len() > base {
            set.split_off(base)
        } else {
            Vec::new()
        };
        for (role, buffer) in working.into_iter().enumerate() {
            match role {
                CAPTURE if stash_rows.is_some() => {
                    if self.dspine.is_some() {
                        self.dspine_return_stash(buffer);
                    } else {
                        self.dflash_return_stash(buffer);
                    }
                    self.capture_stash = stash_rows;
                }
                CAPTURE if !capture_layers.is_empty() && segment.is_some() => {
                    self.land_cut_taps(&mut cut, buffer, outcome.is_ok());
                }
                CAPTURE if !capture_layers.is_empty() => self.capture = Some(buffer),
                POST_HIDDEN if want_hp && !cut.stops() => self.post_hidden = Some(buffer),
                HIDDEN | NORMED => {
                    let rows = cut.leave_rows(&mut self.cuts, buffer, outcome.is_ok());
                    self.scratch.keep_within(
                        role,
                        rows,
                        kept_bound(role, self.partials_kept, self.capture_kept),
                    );
                }
                // kept up to a bound, a wider one having been the pass's alone: the split attention's partials grow with
                // the rows' context, not with the pass (kept whole, the widest of a long batch would stay held); a
                // capture is the drafter's or the dump's, read by its length; an image's rows have no bound but the
                // image; the W8A8 scratch runs only under that plan. A pass that uses none of them keeps their
                // placeholders, so a decode step allocates nothing.
                _ => self.scratch.keep_within(
                    role,
                    buffer,
                    kept_bound(role, self.partials_kept, self.capture_kept),
                ),
            }
        }
        self.return_cut(&mut cut);
        self.picks = PickBuffers::take_back(&mut set, pick_capacity);
        self.seat = set;
        for info in &infos {
            if info.verify_at.is_none() {
                continue;
            }
            let checkpoint: Vec<MetalBuffer> = tail.by_ref().take(places).collect();
            if let Some(slot) = self.verify.get_mut(info.seat) {
                *slot = Some(VerifyBuffers { checkpoint });
            }
        }
        // **The call's replay rows go to the call**, each checkpointing seat holding its rows until it commits; a pass that
        // failed gives them and their charge back at once
        let saved: Vec<(usize, usize)> = infos
            .iter()
            .filter(|info| info.checkpointing)
            .map(|info| (info.seat, info.save_at))
            .collect();
        self.keep_call_saves(tail.by_ref(), outcome.is_ok(), &saved);
        for info in &infos {
            if info.extra_at.is_none() {
                continue;
            }
            for index in 0..places {
                if let (Some(buffer), Some(parked)) = (
                    tail.next(),
                    self.states
                        .get_mut(info.seat)
                        .and_then(|own| own.get_mut(index)),
                ) {
                    *parked = Some(buffer);
                }
            }
        }
        self.rows_mode.set(false);
        // a norm's half copy no product of this pass read (a cut segment's last norm, a pass that failed between the two)
        // is never given to the engine's next pass
        self.fresh_product_group();
        let answer = outcome?;
        // **a cut segment committed nothing** (ABI 80): the call goes on from the layer it reached
        self.close_cut(
            cut,
            runs.iter()
                .zip(&infos)
                .enumerate()
                .map(|(at, (run, info))| {
                    let pick = asked.get(at).copied().unwrap_or(Pick::Nothing);
                    (run.seat, info.first, run.tokens, pick)
                }),
            count,
        )?;
        if !verify {
            for info in &infos {
                self.pool.set_held(info.seat, info.first + info.count);
            }
        }
        Ok(answer)
    }
}

/// The refusal of a record the pool's budget cannot hold (`OneBudget(P)`).
/// **A record the pool's budget cannot hold**: a shortfall the host resolves (`BUSY`), never the
/// caller's error.
fn no_room(pool: &crate::seats::SeatPool, bytes: u64) -> AppleRefusal {
    AppleRefusal::BudgetShort {
        asked: bytes,
        free: pool.budget().map_or(0, crate::seats::PoolBudget::free),
    }
}

impl crate::pool_view::ArenaHost for HybridEngine {
    fn pool(&self) -> &crate::seats::SeatPool {
        &self.pool
    }

    fn pool_mut(&mut self) -> &mut crate::seats::SeatPool {
        &mut self.pool
    }

    fn arenas(&self) -> Vec<(tenta_pool_runtime::ArenaKind, &MetalBuffer)> {
        let mut arenas = Vec::new();
        let mut layer = 0_u32;
        for kind in &self.seats {
            if let Seat::Attention { keys, values } = kind {
                if let (Some(keys), Some(values)) = (self.seat.get(*keys), self.seat.get(*values)) {
                    arenas.push((tenta_pool_runtime::ArenaKind::Key { layer }, keys));
                    arenas.push((tenta_pool_runtime::ArenaKind::Value { layer }, values));
                }
                layer += 1;
            }
        }
        arenas
    }

    fn arenas_mut(&mut self) -> Vec<&mut MetalBuffer> {
        let places: Vec<usize> = self
            .seats
            .iter()
            .filter_map(|kind| match kind {
                Seat::Attention { keys, values } => Some([*keys, *values]),
                _ => None,
            })
            .flatten()
            .collect();
        // the cache places are distinct and ascending (keys then values a layer), so one pass hands each out once
        let mut wanted = places.into_iter().peekable();
        self.seat
            .iter_mut()
            .enumerate()
            .filter_map(|(place, buffer)| (wanted.next_if_eq(&place).is_some()).then_some(buffer))
            .collect()
    }

    fn replace_arenas(&mut self, device: &MetalDevice, blocks: usize) -> AppleResult<()> {
        self.cut_attention_for(device, blocks, &[])
    }

    fn replace_arenas_moving(
        &mut self,
        device: &MetalDevice,
        blocks: usize,
        moves: &[(u32, u32)],
    ) -> AppleResult<()> {
        self.cut_attention_for(device, blocks, moves)
    }

    /// **The record bytes the promised seats (and `region`) still want** (ADR-0069 A2-5, the shared backing's
    /// `RecordDemand::records_still_wanted`): a state for a seat that owns none; with `optional`, a verify checkpoint for
    /// a seat of a drafting engine that holds none and a ring of each attached drafter it would cut; less what the
    /// spare records hold (a spare state, checkpoint or replay rows is given back first, or taken).
    fn records_still_wanted(&self, region: Option<usize>, optional: bool) -> u64 {
        if self.pool.budget().is_none() {
            return 0;
        }
        let state = self.state_record_bytes();
        let checkpoint = self.checkpoint_record_bytes();
        let drafting = self.dflash.is_some() || self.dspine.is_some() || self.mtp.is_some();
        let one_ring = |charged: u64, cut: usize| charged / (cut.max(1) as u64);
        let dflash_ring = one_ring(
            self.dflash_ring_bytes,
            self.dflash.as_ref().map_or(0, |dflash| dflash.rings_cut()),
        );
        let dspine_ring = one_ring(self.dspine_ring_bytes, self.dspine_rings_cut());
        let mut seats: Vec<usize> = self.pool.promised_seats().collect();
        if let Some(region) = region
            && !seats.contains(&region)
        {
            seats.push(region);
        }
        let wanted: u64 = seats
            .into_iter()
            .map(|seat| {
                let mut bytes = if self.owned.get(seat).copied().unwrap_or(true) {
                    0
                } else {
                    state
                };
                if optional {
                    if drafting
                        && !self
                            .records
                            .backed(tenta_pool_runtime::RecordKind::Shadow, seat)
                    {
                        bytes += checkpoint;
                    }
                    if self
                        .dflash
                        .as_ref()
                        .is_some_and(|dflash| dflash.ring_wanted(seat))
                    {
                        bytes += dflash_ring;
                    }
                    if self.dspine_ring_wanted(seat) {
                        bytes += dspine_ring;
                    }
                }
                bytes
            })
            .sum();
        // the first owner takes the resident set, which costs nothing (`own_state`)
        let resident = if self.owned.iter().any(|owned| *owned) {
            0
        } else {
            state
        };
        wanted
            .saturating_sub(resident)
            .saturating_sub(self.spare_record_bytes())
    }

    /// **The bytes the spare records hold** (charged, held by no seat): the spare states, checkpoints and replay rows.
    fn spare_record_bytes(&self) -> u64 {
        // every spare's charge, as the shared table noted it at its map
        self.records
            .give_back_candidates(tenta_pool_runtime::GiveAsk::Records)
            .iter()
            .map(|(_, backing)| backing.reserve)
            .sum()
    }

    /// The spare states, checkpoints and replay rows go back to the budget ([`Self::release_spares`]), but the spare
    /// state an import being backed takes ([`Self::back_import`]).
    fn give_back_spare_records(&mut self) -> AppleResult<()> {
        let keep = self.keep_spare_states;
        while (self.spare_replay_count() != 0 || self.spare_state_count() > keep)
            && self.release_spare()?
        {}
        Ok(())
    }

    fn pending_verify(&self) -> bool {
        self.pending.iter().any(Option::is_some)
    }
}

/// **The arena offsets [`HybridEngine::touch_arena`] reads four values at**: the resident buffer's start and the tail's,
/// each only where its buffer holds 16 bytes (`resident` and `tail` its lengths, `tail` with its arena offset).
fn touched_buffers(resident: usize, tail: Option<(usize, usize)>) -> Vec<usize> {
    let mut at = Vec::new();
    if resident >= 16 {
        at.push(0);
    }
    if let Some((length, start)) = tail
        && length >= 16
    {
        at.push(start);
    }
    at
}

#[cfg(test)]
mod touched_buffers_tests {
    use super::touched_buffers;

    #[test]
    fn a_streamed_runs_stand_in_and_an_empty_tail_are_not_touched() {
        assert_eq!(touched_buffers(1, Some((4096, 1 << 20))), vec![1 << 20]);
        assert_eq!(touched_buffers(23 << 30, None), vec![0]);
        assert_eq!(touched_buffers(4096, Some((0, 4096))), vec![0]);
        assert_eq!(touched_buffers(15, Some((15, 15))), Vec::<usize>::new());
    }
}
