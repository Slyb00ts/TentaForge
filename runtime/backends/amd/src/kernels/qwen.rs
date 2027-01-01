// =============================================================================
// File: qwen.rs
// Description: Device runner for the operations the Qwen 3.5/3.8 block layouts need beyond the ones the Bielik path already has. It holds one queue and a set of resident programs, so a caller can dispatch a normalization, a rotary or a recurrence step against buffers it owns.
// Example: let mut runner = DispatchRunner::open()?; runner.rms_row(out, input, weight, width, rows, eps)?
// =============================================================================

use crate::aql::{BarrierAndPacket, FenceScope, KernelDispatchPacket};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::queue::{CompletionSignal, NativeQueue};
use crate::submit::NativeContext;
use std::io;
use std::time::Duration;

use super::fences::{Access, Fences, Order};
use super::fresh_reads;
use super::program::{Dispatch, KERNARG_BLOCK, MAX_DISPATCHES, Program};

// The programs this runner keeps resident are `Program`. There was a second list here — twenty-eight
// of the forty-six this backend builds, seven of them also in the dense engine's list, one program
// under a different name and two names that meant different programs in the two lists. `TF-P02-055`
// step two made it one list, and the geometry travels with it.

/// **Programs `qwen38-ops` does not answer for, and it says which.**
///
/// The conformance example drives from the program list and compares each one against an
/// independent reference. When the list was this engine's own it covered all of it. Since
/// `TF-P02-055` step two there is one list of forty-six, and this example is the harness of the
/// recurrence half — the dense half's programs are compared by examples that build them
/// directly rather than through the list, which is why they are named here rather than
/// silently excused by a looser assertion.
///
/// **This list is a debt, not a design.** That a dedicated example exists for each of these is
/// a claim nobody has checked program by program; `TF-P02-055` carries it as a question.
pub const COMPARED_ELSEWHERE: [&str; 380] = [
    // examples/nano-delta.rs compares every Nano GDP output and state cell to the wide CPU trace.
    "NanoDelta",
    // `kernels::nemochonk::device_tests::a_lone_row_holds_the_definition` holds both to the host's definition.
    "NanoProduct",
    "NanoGridProduct",
    "NanoBookProduct",
    // TF-P02-142 amd172: compared with NanoProduct word by word, on made-up blocks and on the model.
    "NanoProductTiles",
    // TF-P02-142 amd371: compared with NanoProduct word by word by the same device test.
    "NanoExpertTiles",
    // TF-P02-142 amd448: the same test, for Q6_K and Q8_0.
    "NanoWideTiles",
    // `kernels::nemochonk::matrix_device_tests` holds each to the host's `Q8B32` definition bit for bit.
    "NanoInt8Quantize",
    "NanoInt8Q8",
    "NanoInt8Q8Up",
    "NanoInt8Mxfp4",
    "NanoInt8Mxfp4Up",
    "NanoInt8Q6k",
    "NanoInt8Q6kUp",
    "NanoInt8Iq3s",
    "NanoInt8Iq3xxs",
    "NanoInt8Q5k",
    "NanoInt8Q5kUp",
    "NanoInt8Q4k",
    "NanoInt8Q4kUp",
    "NanoInt8Iq4xs",
    "NanoInt8Iq4xsUp",
    "NanoInt8Iq2s",
    "NanoInt8Iq2xs",
    "NanoInt8Iq2xsUp",
    "NanoInt8Iq2xxs",
    "NanoInt8Iq2xxsUp",
    "NanoInt8Iq1s",
    "NanoInt16Quantize",
    "NanoInt16Q8",
    "NanoInt16Q8Up",
    "NanoInt16Mxfp4",
    "NanoInt16Mxfp4Up",
    "NanoInt8Mxfp4Turned",
    "NanoInt16Mxfp4Live",
    "NanoInt16Mxfp4Picked",
    "NanoInt16Q6k",
    "NanoInt16Q6kUp",
    "NanoInt16Iq3s",
    "NanoInt16Iq3xxs",
    "NanoInt16Q5k",
    "NanoInt16Q5kUp",
    "NanoInt16Q4k",
    "NanoInt16Q4kUp",
    "NanoInt16Iq4xs",
    "NanoInt16Iq4xsUp",
    "NanoInt16Iq2s",
    "NanoInt16Iq2xs",
    "NanoInt16Iq2xsUp",
    "NanoInt16Iq2xxs",
    "NanoInt16Iq2xxsUp",
    "NanoInt16Iq1s",
    // `kernels::nemochonk::pick_device_tests` compares the peaks and final records with the host's greedy picks.
    "NanoPickPeaks",
    "NanoPickGreedy",
    // Nano draw lanes and their point judgments, compared with the host in pick_device_tests.
    "NanoSamplePeak",
    "NanoSampleMass",
    "NanoSampleDraw",
    "NanoSampleSend",
    // `kernels::nemochonk::rows_device_tests` holds each to the host's rows bit for bit.
    "NanoRowsVisit",
    "NanoRowsCombine",
    "NanoRowsJoin",
    "NanoRowsMix",
    "NanoRowsFold",
    "NanoStepRoute",
    "NanoStepRates",
    "NanoStepStore",
    "NanoLoneVisit",
    "NanoLoneCombine",
    "NanoStepVisit",
    "NanoStepCombine",
    "NanoStepMix",
    "NanoStepDelta",
    "NanoStepNorm",
    "NanoStepOrder",
    "NanoStepGather",
    "NanoStepEmbedQ8",
    "NanoStepEmbedQ4k",
    "NanoStepEmbedQ5k",
    "NanoStepEmbedQ6k",
    "NanoStepEmbedBf16",
    // `kernels::nemochonk::sparse_device_tests` holds each to its host definition bit for bit.
    "NanoSparseNorm",
    "NanoSparseTurn",
    "NanoSparseScores",
    "NanoBf16Product",
    "NanoBf16Grouped",
    "NanoBf16GroupedUp",
    "NanoBf16Expert",
    "NanoBf16ExpertUp",
    "NanoSparseSeek",
    "NanoSparseMatch",
    "NanoSparseWeigh",
    "NanoSparseGather",
    "NanoSparseSelect",
    "NanoSparseDots",
    "NanoSparseShares",
    "NanoSparseSums",
    "NanoSparseJoin",
    // `kernels::nemochonk::head_device_tests` holds each to its host definition.
    "NanoHeadJoin",
    "NanoHeadKept",
    // `kernels::nemochonk::unsure_device_tests` holds both to the programs of a step.
    "NanoUnsureMix",
    "NanoUnsureDelta",
    // `kernels::nemochonk::coarse_device_tests` holds them to the definition of the coarse pick.
    "NanoCoarseCodes",
    "NanoCoarseRanks",
    "NanoCoarseList",
    "NanoCoarseRows",
    "NanoCoarsePick",
    // the prompt's delta rule over split bfloat16 halves (ADR-0050 amendment of 2026-12-10), held by
    // `kernels::delta_split_device_tests` against a binary64 walk of the recurrence
    "DeltaSplit",
    // the qwen4exp cache's decode reader and append (ADR-0068 §9), held by `kernels::qwen4_attention_device_tests`
    "AttentionWideIndexed",
    "KvAppendBatched512Indexed",
    // the qwen4exp sparse attention's indexer (ADR-0068 §9), held by `kernels::qwen4_qsa_device_tests` against
    // `tenta_schedule::qsa`'s host reference
    "QsaIndexPrep",
    "QsaIndexScores",
    "QsaIndexSelect",
    // the backend's device test `kernels::qwen4_route_device_tests` (ADR-0068): the qwen4exp router bit for bit against
    // `tenta_reference::olmoe::{router_logits, route}` and its sort against a host counting sort
    "MoeRouteE256Shared",
    "MoeRoutePartialsE256",
    "MoeRoutePartialsE256Rows",
    "MoeGroupE256",
    // the qwen4exp prompt attention: `AttentionFlashWide`'s body at eight query heads to a key head, held with the
    // routed-stream layer's card test (ADR-0068)
    "AttentionFlashWideQ16Kv2",
    // its head-rows twin for the sparse attention's deep rows, held to its bits row by row by
    // `kernels::qwen4_attention_device_tests`
    "AttentionHeadRowsQ16Kv2",
    // their twins, the decode reader's and the append's over one rank's key head of a tensor group (ADR-0049 amendment of
    // 2026-12-11), held head by head to the whole programs' bits by `kernels::qwen4_attention_device_tests`
    "AttentionFlashWideQ8Kv1",
    "AttentionHeadRowsQ8Kv1",
    "AttentionWideIndexedKv1",
    "KvAppendBatched256Indexed",
    // the stream programs, held by `kernels::stream::device_tests` against the Flash-Next oracle where the class-5
    // engine dispatches them (ADR-0068, TF-P02-138)
    "StreamNorm",
    "StreamOps",
    "StreamPleGate",
    "StreamPleConv",
    // the backend's device test `kernels::lone_row_device_tests` (plan role 23, ADR-0050 amendment of 2026-12-07):
    // the lone decode row's `Q4_K` products bit for bit against their host definition over Bielik's shapes
    "Q4LoneRow",
    "Q4LoneRowC",
    // the backend's device test `kernels::q4_0_product_device_tests` (ADR-0016 amendment of 2026-12-02,
    // slice 5): Gemma 4's `Q4_0` and `F16` products at every tile against an exact reference, a row
    // alone equal to every wider pass
    "Q40GemmF16",
    "Q40GemmF16T128",
    "Q40GemmF16T48",
    "Q40GemmF16T32",
    "Q40GemmF16T16",
    "Q40GemmF16T1c",
    "F16GemmF16",
    "F16GemmF16T32",
    "F16GemmF16T16",
    "F16GemmF16T128",
    // the backend's device test `kernels::dense_fp8_device_tests` (ADR-0050 amendment of 2026-11-27),
    // which holds every byte the append writes to the host's E4M3 codec on the card, and the prompt
    // attention to the four-bit key program's bits over a cache both formats hold exactly.
    "KvAppendFp8H128",
    "KvAppendFp8H128Keys1",
    "KvAppendFp8H128Keys2",
    "KvAppendFp8H128Keys3",
    "KvAppendFp8H128Keys4",
    "AttentionFlashFp8KeysFp8Values",
    "AttentionFlashFp8KeysFp8ValuesH4",
    "AttentionFlashFp8KeysFp8ValuesH8",
    "AttentionFlashFp8KeysFp8ValuesH12",
    "AttentionFlashFp8KeysFp8ValuesH16",
    "AttentionDecodeFusedFp8",
    "AttentionDecodeFusedFp8H4",
    "AttentionDecodeFusedFp8H8",
    "AttentionDecodeFusedFp8H12",
    "AttentionDecodeFusedFp8H16",
    "AttentionDecodeRowsFp8",
    "AttentionDecodeRowsFp8H4",
    "AttentionDecodeRowsFp8H8",
    "AttentionDecodeRowsFp8H12",
    "AttentionDecodeRowsFp8H16",
    // the backend's device tests `kernels::fp8_channel_device_tests` (TF-P02-139), which hold the
    // quantizer and every product shape bit for bit to the FP8 W8A8 definition on the card, and
    // kernel-forge's wave-interpreter tests of the same programs.
    "Fp8ChannelActivation",
    "Fp8ChannelMaximum",
    "Fp8ChannelT256",
    "Fp8ChannelR32T16",
    "Fp8ChannelR64T16",
    "Fp8ChannelR64T64",
    // the backend's device test `the_gated_activations_fp8_form_is_the_activation_then_the_quantization_on_the_card`
    // (TF-P02-104, S2-2), which holds every half it writes to `SiluHalfFlat` then `Fp8QuantizeHalf`.
    "SiluHalfFlatFp8",
    // the backend's device test `the_fp8_activation_quantization_is_per_token_and_batch_invariant_on_the_card`
    // (TF-P02-104, the decode-activation FP8 option), which holds every half it writes to a host model of
    // the E4M3 rounding under the token's scale, in the row layout and in tiles of 2 to 64 tokens.
    "Fp8QuantizeHalf",
    // The chained greedy step's prologue (ABI 44 group 41): every row's id against the host's
    // model of the rule, the armed page and the follower's word (`kernels::argmax_pick_device_tests`,
    // `chain_ids_writes_the_hosts_tokens`).
    "ChainIds",
    // Lever B's shared verify attentions (TF-P02-104): every row of a run of 1 to 64 rows against
    // the one-wave `AttentionFp8`'s row of its single step, byte for byte, in every workgroup shape
    // (`kernels::schedule::fp8_attention_device_tests`, T1), and the frozen digests of T2.
    "AttentionFp8Shared3",
    "AttentionFp8Shared4",
    "AttentionFp8Shared5",
    "AttentionFp8Shared6",
    // `kernels::argmax_pick_device_tests` (ADR-0063, ABI 32 group 33): every record held to
    // `GreedyPickRepr::of_row` and every selection word to `F32Argmax`'s, over adversarial rows.
    "F32ArgmaxPick",
    // `kernels::sampled_pick_device_tests` (ABI 45 group 42): every record and selection word held
    // to `SampledPickRepr::of_row` over adversarial and model-shaped rows, alone and side by side.
    "F32SampledPick",
    // `kernels::speculative_pick_device_tests` (ABI 46 group 42): every record and selection word
    // held to `SpeculativePickRepr::of_row` over adversarial and model-shaped rows, alone and side by
    // side, and its kept tokens to the target's distribution.
    "F32SpeculativePick",
    // A diagnostic (TF-P02-095 S16, `--diagnostics gpu-stamps`) that computes no value of a model: it stores
    // the device clock, and `examples/tp-hybrid-pass-cost.rs` reads it back as a pass's breakdown.
    "Stamp",
    // `kernels::rotary_imrope_device_tests` (ADR-0065 slice S4a-2): rows of three equal ids held to
    // `RotaryPartial` bit for bit, image rows to an f64 definition of the interleaved sections.
    "RotaryImrope",
    // `kernels::delta_state_f16_device_tests` (the recurrent state in half precision): the same
    // walk as `DeltaRule`, held to its outputs bit for bit and to its state rounded to nearest even.
    "DeltaRuleF16",
    // `kernels::qwen4_gate_device_tests` (ADR-0068): the recurrence's output gate through the logistic alone, each
    // within a relative bound of the oracle's gated norm, the rows program the one-row program's bits, and the delta
    // rule's state and unnormed output the hybrid rule's bits.
    "RmsRowSigmoid",
    "RmsRowsSigmoid",
    "DeltaRuleSigmoid",
    // `examples/mxfp4-ops.rs` (TF-P02-095 S16), which holds every byte of its tile to what
    // `PrefillHalf` and then `MxQuantizeHalf` write from the same rows.
    "PrefillHalfMx",
    "SiluHalfMx",
    // `examples/mxfp4-ops.rs` (TF-P02-104), which holds every half it writes to what `SiluHalfFlat`
    // and then `MxQuantizeHalf` write from the same gate and up rows.
    "SiluHalfFlatMx",
    // `kernels::schedule::flat_rows_device_tests` (TF-P02-104), which holds every half it writes to
    // what `HalfFlat` and then `MxQuantizeHalf` write from the same rows.
    "HalfFlatMx",
    // `kernels::schedule::dispatch_levers_device_tests` (TF-P02-104), which holds every byte each writes to
    // what the programs it replaces write from the same rows.
    "SigmoidGateHalfMx",
    "HeadNormRotaryFp8",
    // `examples/mxfp4-ops.rs --w4a8` (TF-P02-095 S14, the lossy W4A8 prototype), which holds the
    // eight-bit product to the `f64` sum of the exact weights times the dequantized activations on
    // real tensors of the MXFP4 file, after the two halves of the activation quantization.
    "Mxfp4W4a8T256",
    // `kernels::gemma4_fp8_prompt_device_tests` (Gemma 4 31B's FP8 prompt mode), which holds every row to the host's
    // definition of the block-scaled sum over the E4M3 codes, and a row's bits alone to its bits in a full tile.
    "Q40W4a8T256",
    // `kernels::schedule::q8_t1_ahead_device_tests`, which holds it to `Q8GemmF16T1`'s bits on every plane shape it is
    // chosen for (it is that product with its loads issued earlier; `Q8GemmF16T1` is the one compared here).
    "Q8GemmF16T1Ahead",
    // `kernels::gemma4_fp8_prompt_device_tests` (an MLX release's FP8 prompt mode), which holds every row to the host's
    // definition of the group's scaled and biased sums over the E4M3 codes, and a row's bits alone to its bits in a tile.
    "MlxAffineQ4W4a8T256",
    // `examples/product-tile-crossover.rs target-planes` (TF-P02-104 S2-3), which holds every row
    // of each to the prompt W4A8 product's bits on the target's planes.
    "Mxfp4W4a8R32T16",
    "Mxfp4W4a8R64T16",
    "Mxfp4W4a8R64T64",
    "MxActivationFp8",
    "MxActivationFp8Maximum",
    // `examples/mxfp4-ops.rs --w4a8` holds it to the CPU's normalization and E4M3 rounding
    // (TF-P02-095 S17).
    "RmsFp8",
    // the same example holds the gated product's mode and this quantization to the CPU's
    "HalfFp8",
    // `kernels::verify_attention` (its two on-card tests) and `examples/verify-attention-cost.rs`,
    // which hold every row of a verify pass to the single step's attention at its position bit for
    // bit, and `examples/verify-rows-differential.rs`, which does the same through whole models
    // (TF-P02-021).
    "AttentionDecodeRows",
    "AttentionWideRows",
    // `examples/tile-column-products.rs` (speculation phase 2), which holds each to token zero of
    // the sixteen-token tile bit for bit on valid planes, and `examples/verify-rows-differential.rs`,
    // which holds a dense model's single step to its batched rows bit for bit on the card.
    "Q4GemmF16T1c",
    "Q6GemmF16T1c",
    // `examples/mlx-affine-ops.rs` (TF-P02-079, MLX), which holds every product to an `f64`
    // product of the reference's dequantized weights on real tensors of the MLX files, and the
    // gather to the reference bit for bit. No plan dispatches them until MLX model admission.
    // The Gemma conformance example compares these against independent host arithmetic.
    "AttentionFlashGemmaSliding",
    "AttentionFlashGemmaFull",
    "GeluTanhHalf",
    "MlxAffineQ2GemmF16",
    "MlxAffineQ2GemmF16T32",
    "MlxAffineQ2GemmF16T16",
    "MlxAffineQ2GemmF16T1",
    "MlxAffineQ3GemmF16",
    "MlxAffineQ3GemmF16T32",
    "MlxAffineQ3GemmF16T16",
    "MlxAffineQ3GemmF16T1",
    "MlxAffineQ4GemmF16",
    "MlxAffineQ4GemmF16T32",
    "MlxAffineQ4GemmF16T16",
    "Q4kStepGemmF16",
    "Q4kStepGemmF16T32",
    "Q4kStepGemmF16T16",
    // Muse Glimmer's Q4_K x INT8 products: `q4k_int8_device_tests` holds them to `tenta_quant::token_int8`
    "Q4kInt8Quantize",
    "Q4kInt8T32",
    "Q4kInt8C32",
    "Q4kInt8T64",
    "Q4kInt8C64",
    "Q4kInt8T128",
    "Q4kInt8C128",
    "Q4kInt8D16",
    "Q4kInt8Compact",
    "MlxAffineQ4GemmF16T1",
    "MlxAffineQ4GemmF16T1c",
    "MlxAffineQ5GemmF16",
    "MlxAffineQ5GemmF16T32",
    "MlxAffineQ5GemmF16T16",
    "MlxAffineQ5GemmF16T1",
    "MlxAffineQ6GemmF16",
    "MlxAffineQ6GemmF16T32",
    "MlxAffineQ6GemmF16T16",
    "MlxAffineQ6GemmF16T1",
    "MlxAffineQ8GemmF16",
    "MlxAffineQ8GemmF16T32",
    "MlxAffineQ8GemmF16T16",
    "MlxAffineQ8GemmF16T1",
    "MlxAffineQ8GemmF16T1c",
    "MlxAffineGather",
    // `examples/llama-bidirectional-ops.rs` (TF-P02-079, Nemotron), which holds each to the CPU
    // reference's arithmetic on the card.
    "RotaryPairsTable",
    "RowMean",
    "KvAppendBatched512",
    "AttentionFlashH64x32Bidirectional",
    // `examples/dflash-drafter.rs` (TF-P02-021), which holds the drafter's block attention and its
    // convolution to host arithmetic on the card.
    "AttentionFlashDflash",
    "DflashConv",
    // `kernels::dspine_device_tests` (TF-P02-104 S3): the bridge's three programs held to the
    // CPU model of their arithmetic `kernel-forge`'s wave interpreter also runs them against, and
    // the causal windowed attention held to an f64 attention and to its own mask on the card.
    "AttentionFlashDspine",
    "AttentionFlashDspineSeats",
    "AttentionFlashDspineSeatsH16",
    // `kernels::argmax_pick_device_tests::the_drafter_mask_answers_the_hosts_rows_and_picks` (ADR-0016 amendment of
    // 2026-12-16): every masked row held to the host's masked row and its pick to the host's pick.
    "F32MaskWords",
    "AttentionFlashGemma4DflashSlidingSeats",
    "AttentionFlashGemma4DflashFullSeats",
    "AttentionFlashGemma4DflashRankSlidingSeats",
    "AttentionFlashGemma4DflashRankFullSeats",
    "AttentionFlashGemma4Dflash12bSlidingSeats",
    "AttentionFlashGemma4Dflash12bFullSeats",
    "AttentionFlashGemma4Dflash12bRankSlidingSeats",
    "AttentionFlashGemma4Dflash12bRankFullSeats",
    // `kernels::muse_dflash_device_tests` (ADR-0016 amendment of 2026-12-19): every seat's rows held to a binary64
    // reference of the non-causal window, its mask exact, each seat alone the batch's bits
    "AttentionFlashMuseDflashSeats",
    "AttentionFlashMuseDflashRankSeats",
    "AttentionFlashDspineSeatsH8",
    "AttentionFlashQwen4DflashSlidingSeats",
    "AttentionFlashQwen4DflashRankSlidingSeats",
    "DspineRowScale",
    "DspineMessage",
    "DspineFinish",
    "DspineRankSum",
    "DspineResolve",
    "HeadNormRotaryRows",
    // `examples/dflash2-drafter.rs` (TF-P02-095), which holds it to a host top sixteen.
    "F32Top16",
    // `examples/qwen3-ops.rs` (TF-P02-079 speed slice), which holds it to `RmsRow` then
    // `RotaryPartial` bit for bit on the card.
    "HeadNormRotary",
    // The one of the eighteen another example does name, so the label is literally true for it
    // and a question for the rest.
    "AttentionFlash",
    "RmsBatched",
    "RmsSum",
    "Q8Quantize",
    "AttentionDecode",
    "AttentionDecodeFused",
    // `examples/int4-decode-differential.rs`, which builds it directly and holds it to an exact
    // reference of its own arithmetic rather than to the half-precision variant beside it.
    "AttentionDecodeInt4Keys",
    "AttentionDecodeInt4KeysFp8Values",
    // `examples/int4-append-differential.rs`, beside it.
    "KvAppendBatchedInt4Keys",
    "KvAppendBatchedInt4KeysFp8Values",
    // `examples/wide-narrow-differential.rs`, which holds it to a reference of its own
    // arithmetic and, where every softmax weight is exactly one, bit for bit.
    "AttentionWideInt4KeysFp8Values",
    "AttentionFlashWideInt4KeysFp8Values",
    // `examples/int4-prefill-differential.rs`.
    "AttentionFlashInt4Keys",
    "AttentionFlashInt4KeysFp8Values",
    "Q4GemmF16T32",
    "Q6GemmF16T32",
    "Q4GemmF16T16",
    "Q6GemmF16T16",
    "RotaryBatched",
    "RotaryHalf",
    // `examples/span-graft.rs`, which moves a span over a packed row and reads it back.
    "RotaryInt4",
    "GatedSiluQ8",
    "F32Add",
    "Q4GemvWave32",
    "Q6Gemv",
    "CopyFlat",
    // the backend's device test `the_startup_measurement_runs_and_two_shot_is_one_shots_bits_on_
    // the_card` (ADR-0049 S24-9), whose two-shot all-reduce moves every slice through the list
    // copy and is held bit for bit to the rank tree's sum on every rank of three to eight
    "CopyList",
    "Q4GemvC2",
    // `examples/nvfp4-gemm-f16.rs` (TF-P02-068 phase C item 3), which runs the four NVFP4 products
    // on real tensors of the frozen NVFP4 file through `kernels::product` and holds them to the
    // kernels' own arithmetic, and the `Q8_0` embedding gather bit for bit.
    "Nvfp4GemmF16",
    "Nvfp4GemmF16T1",
    "Nvfp4GemmF16T16",
    "Nvfp4GemmF16T32",
    // and its prompt product with the shared unpack (TF-P02-139), held bit for bit to the wide one
    // on the same tensors there
    "Nvfp4GemmF16T256",
    "EmbedGatherQ8",
    // `examples/mxfp4-ops.rs` (TF-P02-095), which holds the MXFP4 and BF16 products, the MXFP4
    // activation quantization and the BF16 gather to `tenta_reference::mxfp4` on real tensors of
    // the converted Quark file.
    "Mxfp4GemmF16",
    "Mxfp4GemmF16T48",
    "Mxfp4GemmF16T1",
    "Mxfp4GemmF16T16",
    "Mxfp4GemmF16T32",
    "Mxfp4GemmF16T256",
    "Mxfp4GemmF16T64",
    "Mxfp4GemmF16T256Glu",
    "Mxfp4GemmF16T16Glu",
    "Mxfp4GemmF16T64Glu",
    "Bf16Rerank",
    // `kernels::dspine_device_tests::the_q6_rerank_is_the_hosts_dot_of_the_decoded_row` (TF-P02-104), which
    // holds every candidate to the registry's decode of its row in the rerank's order, bit for bit.
    "Q6Rerank",
    "MxQuantizeHalf",
    "Bf16GemmF16",
    "Bf16GemmF16T1",
    "Bf16GemmF16T16",
    "Bf16GemmF16T32",
    "EmbedGatherBf16",
    // `examples/mxfp4-ops.rs --prefill`: the FP8 path's cost, not a product (TF-P02-095 S4).
    "Mxfp4Fp8CostProbe",
    // `examples/q5-gemm-f16.rs` (TF-P02-079), which holds the wide, thirty-two and sixteen-token
    // products to the registry's own `Q5_K` decode on a real tensor. The single-token form reads a
    // different activation layout and is compared through the engine's own differential once the
    // dense `qwen3` profile dispatches it.
    "Q5GemmF16",
    // `kernels::q4_0_product_device_tests::a_step_of_33_to_48_rows_answers_the_wide_products_bits` (2026-12-25): the
    // products over the first 48 tokens of a 64-token tile, every row the wide product's, bit for bit
    "Q4GemmF16T48",
    "Q5GemmF16T48",
    "Q6GemmF16T48",
    "Q5GemmF16T32",
    "Q5GemmF16T16",
    "Q5GemmF16T1",
    // `examples/qwen3-ops.rs` (TF-P02-079), which holds dense qwen3's prompt attention to
    // `tenta_reference::qwen::attend` at its own geometry and the `Q6_K` gather to the registry's
    // `gguf-q6-k` decode of a real embedding table, exactly.
    "AttentionFlashH128",
    // The same example holds Qwen3-Reranker 4B's thirty-two-head prompt attention to the same
    // reference at its geometry (TF-P02-079 slice 4).
    "AttentionFlashH128x32",
    "EmbedGatherQ5",
    "EmbedGatherQ6",
    // `kernels::embed_gather_q4_device_tests`: every gathered row of the interleaved `Q4_K` table,
    // written by the ADR-0016 transcode, held to the registry's `gguf-q4-k` decode bit for bit.
    "EmbedGatherQ4",
    // `kernels::routed_attention_device_tests` (ADR-0066, the routed engine): the prompt attention
    // of sixteen heads of 128 over sixteen key heads within `5e-3` of a binary64 softmax and a row's
    // bits alone against inside chunks of 2, 8 and 32; the append at a row of 2,048 bit for bit.
    "AttentionFlashMha128",
    "KvAppendBatched2048",
    // The same tests' decode and verify readers at that geometry: within `5e-3` of a binary64
    // softmax, every verify row bit for bit its single step, and a row's bits alone against a step
    // of 2, 8 and 32 rows.
    "AttentionDecodeMha128",
    "AttentionDecodeRowsMha128",
    // `kernels::schedule::routed_share_device_tests` (OLMoE's split cache on a tensor group): a card's four or eight
    // key heads, taken by the column copy, attended by the share's prompt, decode and verify readers bit for bit as
    // the whole programs answer those heads; the column copy moves every row's window and nothing past it.
    "AttentionFlashMha128H4",
    "AttentionFlashMha128H8",
    // `kernels::schedule::plain_share_device_tests` (Qwen3-Reranker 4B's split cache on a tensor group): a card's four
    // or two key heads attended by the share's prompt reader bit for bit as the whole program answers those heads.
    "AttentionFlashH128x32H16",
    "AttentionFlashH128x32H8",
    // a card's key head of Qwen3.5's small hybrids on a tensor group: held to the whole programs' bits by
    // `small_share_device_tests`
    "AttentionFlashWideQ4",
    "AttentionDecodeMha128H4",
    "AttentionDecodeMha128H8",
    "AttentionDecodeRowsMha128H4",
    "AttentionDecodeRowsMha128H8",
    "CopyColumns",
    // `kernels::group::flag_device_tests` (the tensor group's in-kernel handoff, `tenta_tensor_parallel::flags`): a
    // pair's exchanges over the flags sum bit for bit as the gated road's, round after round, and a wait
    // whose peer never raises ends within its budget with the failure record the host fences the group by.
    "ExchangeFlags",
    // `kernels::sync_probe_device_tests` (the persistent-kernel road's stage 0, a diagnostic's program): its rounds
    // and times, printed; no served plan names it.
    "SyncProbe",
    // `kernels::voxcpm2_device_tests` (ADR-0071): every operation held to the host's `f32` definition, and each
    // attention to a binary64 softmax over a seat's block table, alone and beside other seats.
    "VoxOps",
    "AttentionFlashVoxSeats",
    "AttentionFlashVoxBidirectionalSeats",
    // `plugin::qwen4_card_tests::qwen4_phases_answer_the_launches_bits*` (TF-P02-140 stage 1): the routed block's
    // one-row phases walked by the persistent program, the pair's exchange its last phase, bit for bit as the launched
    // and gated road, on one card and on a pair's ranks.
    "Phases",
    "PhaseQ8GemmF16T1",
    "PhaseMoeRoutePartialsE256",
    "PhaseMoeRouteE256Shared",
    "PhaseQ4GemmF16ExpertsGluT1",
    "PhaseQ4GemmF16ExpertsT1",
    "PhaseExchangeFlags",
    "PhaseStreamNorm",
    "PhaseBf16GemmF16T1",
    "PhaseConvCausal",
    "PhasePrefetchLines",
    "PhaseElementwise",
    "PrefetchLines",
    // `kernels::routed_experts_device_tests` (ADR-0066, the routed feed-forward): the router's
    // experts and weights bit for bit `tenta_reference::olmoe::route` on OLMoE's layer-0 router and
    // on hostile logits; the sort against a host counting sort; a row's expert outputs bit for bit
    // `Q4GemmF16T16` / `Q6GemmF16T16` on that plane after `PrefillHalf`; the combine bit for bit
    // `tenta_reference::olmoe::combine`; the whole block's rows alone against batches of 2, 8 and 32.
    "MoeRoute",
    "MoeGroup",
    "MoeGatherHalf",
    "Q4GemmF16Experts",
    // the one-row forms of the qwen4exp experts (gate, up and SiLU over the row's flat half; the down product over the
    // tile's flat half), held word for word against the tile road by `schedule::qwen4_experts_device_tests`
    "Q4GemmF16ExpertsGluT1",
    // the tile's gate and up with their activation, held to the three launches by `qwen4_experts_device_tests`
    "Q4GemmF16ExpertsGlu",
    "Q4GemmF16ExpertsT1",
    "Q6GemmF16Experts",
    "MoeCombine",
];

/// The tile the `Q4_K` matrix product covers when a prompt runs it: output rows one workgroup
/// answers, and tokens one wave's accumulators hold. The activation tile is read once per wave, so
/// widening the row tile is what divides the activation traffic — measured `1276 -> 1318 t/s` at
/// two row tiles, and `1212` at four, where the weight re-reads a narrower token tile forces
/// overtake what the activation saves.
pub const GEMM_Q4_ROWS_PER_GROUP: usize = 128;

/// Threads of a workgroup of the wide `Q4_K` product: four waves, `kernel-forge`'s
/// `gemm_q4::WIDE_WAVES`, so the group answers the 128 rows above (two row tiles of sixteen a wave).
pub const GEMM_Q4_WIDE_WORKGROUP_THREADS: u16 = 128;
pub const GEMM_Q4_TOKENS_PER_TILE: usize = 64;
/// The same for `Q8_0`, which keeps the wider token tile: its weight is a byte an element rather
/// than half of one, so halving the token tile to buy a wider row tile doubles a stream that is
/// already the larger of the two. Measured `1318 -> 1206 t/s`.
pub const GEMM_Q8_ROWS_PER_GROUP: usize = 128;
pub const GEMM_Q8_TOKENS_PER_TILE: usize = 128;

/// **Rows a workgroup of the wide `Q8_0` product answers**: four waves of sixteen, `kernel-forge`'s
/// `gemm_q8::WIDE_WAVES`. Not [`GEMM_Q8_ROWS_PER_GROUP`], which is also the padding of a `Q8_0`
/// plane's rows and the stride of the coefficient rows, and which the narrow tiles keep.
pub const GEMM_Q8_WIDE_ROWS_PER_GROUP: usize = 64;

/// Threads of a workgroup of the wide `Q8_0` product: four waves.
pub const GEMM_Q8_WIDE_WORKGROUP_THREADS: u16 = 128;
/// And for `Q6_K`, which takes the wider row tile at the token tile it already had.
pub const GEMM_Q6_ROWS_PER_GROUP: usize = 128;
pub const GEMM_Q6_TOKENS_PER_TILE: usize = 64;
/// And for NVFP4, whose product is the `Q6_K` one with the weight path replaced: the same row tile
/// and the same wide token tile.
pub const GEMM_NVFP4_ROWS_PER_GROUP: usize = 128;
pub const GEMM_NVFP4_TOKENS_PER_TILE: usize = 64;
/// And for `Q5_K` (TF-P02-079): the `Q4_K` program body at one row tile, because two row tiles
/// with the fifth bits held for the whole super-block need more than the 256 registers a lane has.
pub const GEMM_Q5_ROWS_PER_GROUP: usize = 128;
pub const GEMM_Q5_TOKENS_PER_TILE: usize = 64;
/// Where an NVFP4 product reads its plane's tensor scale times `2^14`, as `f32` bits, among its
/// arguments. A slot no other product's argument block uses.
pub const GEMM_TENSOR_SCALE_ARGUMENT: usize = 96;
/// The super-block stride each matrix product walks its weight plane by, in bytes.
///
/// **This is the third pair of the same shape.** The number is a `s_mul_i32 s18, s10, N` operand in
/// every generated product, and on the host it was a bare literal in the resident packer, a second
/// bare literal in the weight-byte accounting and a third in the prefill runner. The packer writes
/// the plane at one stride and the program strides it at the other, so a divergence reads every
/// super-block further out than the last with nothing said. Declared once here and bound to the
/// emitted operand by `kernel-forge --check`.
pub const GEMM_Q4_BLOCK_BYTES: usize = 144;
pub const GEMM_Q6_BLOCK_BYTES: usize = 210;
/// A `Q5_K` block: the `Q4_K` header, thirty-two bytes of fifth bits and the low nibbles
/// (TF-P02-079). Bound to the emitted operand the same way.
pub const GEMM_Q5_BLOCK_BYTES: usize = 176;
/// A resident NVFP4 step: sixteen E4M3 scales and a hundred and twenty-eight bytes of E2M1 codes.
/// A literal because `kernel-forge --check` reads it as one; held to the transcoder's step below.
pub const GEMM_NVFP4_BLOCK_BYTES: usize = 144;
const _: () = assert!(
    GEMM_NVFP4_BLOCK_BYTES == tenta_execution_artifact::NVFP4_STEP_BYTES,
    "the products stride the step the transcoder writes"
);
/// **The Quark MXFP4 profile's products** (TF-P02-095, ADR-0016 amendment of 2026-10-16): the
/// NVFP4 product's row and token tiles over a 136-byte step, eight E8M0 scales then the codes, and
/// the BF16 head's over a 512-byte step. Literals because `kernel-forge --check` reads them as
/// such; held to the transcoder's steps below.
pub const GEMM_MXFP4_ROWS_PER_GROUP: usize = 128;
pub const GEMM_MXFP4_TOKENS_PER_TILE: usize = 64;
/// The pipelined sixteen-token tile's workgroup (TF-P02-095 S12).
pub const GEMM_MXFP4_MICRO_ROWS_PER_GROUP: usize = 64;
/// **Features one workgroup of the sixteen-token gated product answers** (TF-P02-095 S18): one
/// 32-element block of the activation's quantization, from two waves of gate rows and two of up
/// rows. Bound to `kernel-forge`'s `GLU_T16_FEATURES`.
pub const GEMM_MXFP4_MICRO_GLU_FEATURES: usize = 32;
/// Where that product reads its up projection's weights. Bound to `kernel-forge`'s
/// `GLU_T16_UP_ARGUMENT`.
pub const GEMM_MXFP4_T16_GLU_UP_ARGUMENT: usize = 64;
/// The prompt product's workgroup (TF-P02-095 S11): thirty-two rows by 256 tokens, its four waves
/// sharing one unpack of the rows' weights.
pub const GEMM_MXFP4_SHARED_ROWS_PER_GROUP: usize = 32;
pub const GEMM_MXFP4_SHARED_TOKENS_PER_TILE: usize = 256;
/// The NVFP4 prompt product's workgroup (TF-P02-139): the MXFP4 prompt product's, thirty-two rows by
/// 256 tokens.
pub const GEMM_NVFP4_SHARED_ROWS_PER_GROUP: usize = 32;
pub const GEMM_NVFP4_SHARED_TOKENS_PER_TILE: usize = 256;
/// **The streamed 64-token product's workgroup** (TF-P02-131): two waves of sixteen rows, each
/// carrying the pass's sixty-four tokens, `kernel-forge`'s `gemm_mxfp4_streamed::STREAMED_WAVES`.
pub const GEMM_MXFP4_STREAMED_ROWS_PER_GROUP: usize = 32;
/// **Features one workgroup of the gated streamed products answers** (TF-P02-131): one 32-element
/// block of the activation's quantization, from two waves of gate rows and two of up rows,
/// `kernel-forge`'s `gemm_mxfp4_streamed::STREAMED_GLU_FEATURES`.
pub const GEMM_MXFP4_STREAMED_GLU_FEATURES: usize = 32;
/// The lossy W4A8 prompt product's workgroup (TF-P02-095 S17): 128 rows by the shared product's
/// 256 tokens, `kernel-forge`'s `mxfp4_w4a8::ROWS`.
pub const GEMM_MXFP4_W4A8_ROWS_PER_GROUP: usize = 128;
/// **The W4A8 decode and verify products' workgroups** (TF-P02-104 S2-3): waves of sixteen rows,
/// two or four of them, every wave over all the workgroup's tokens (`kernel-forge`'s
/// `mxfp4_w4a8::R32_T16`, `R64_T16` and `R64_T64`).
pub const GEMM_MXFP4_W4A8_R32_ROWS_PER_GROUP: usize = 32;
pub const GEMM_MXFP4_W4A8_R64_ROWS_PER_GROUP: usize = 64;
/// Tokens a workgroup of the narrow W4A8 products answers: one sixteen-token tile, or four.
pub const GEMM_MXFP4_W4A8_T16_TOKENS_PER_TILE: usize = 16;
pub const GEMM_MXFP4_W4A8_T64_TOKENS_PER_TILE: usize = 64;
/// The W4A8 gated product's features a workgroup (TF-P02-095 S17), `kernel-forge`'s
/// `mxfp4_w4a8::GLU_FEATURES`.
pub const GEMM_MXFP4_W4A8_GLU_FEATURES: usize = 64;
/// The gated prompt product's workgroup (TF-P02-095 S16): thirty-two features of the gate and of
/// the up projection over 256 tokens, the shared product's grid.
pub const GEMM_MXFP4_GLU_FEATURES_PER_GROUP: usize = 32;
/// Where the gated prompt product reads the up projection's weights, `kernel-forge`'s
/// `gemm_mxfp4::GLU_UP_ARGUMENT`.
pub const GEMM_MXFP4_GLU_UP_ARGUMENT: usize = 0x80;
pub const GEMM_MXFP4_BLOCK_BYTES: usize = 136;
pub const GEMM_BF16_ROWS_PER_GROUP: usize = 128;
pub const GEMM_BF16_TOKENS_PER_TILE: usize = 64;
/// **The token tile of the `F16` product's widest form** (2026-12-16): eight sixteen-token tiles a wave, the prompt
/// of a Gemma 4 release narrowed from BF16 at the load. A column's sums are its own, in the same order, at every tile.
pub const GEMM_F16_WIDE_TOKENS_PER_TILE: usize = 128;
/// **The local memory of the `F16` product's 128-token tile** (kernel-forge's `gemm_f16_blocked::GROUP_SEGMENT`): a
/// workgroup's staged slice, the weights' 128 rows at a 144-byte pitch and the activations' eight 2 KiB token-tile runs.
pub const GEMM_F16_WIDE_GROUP_SEGMENT: u32 = 34816;

/// **The token tile of the `Q4_0` product's widest form** (2026-12-16): a workgroup of 128 rows by 128 tokens, its
/// operands staged through local memory; a column's sums are the 64-token tile's, in the same order.
pub const GEMM_Q40_WIDE_TOKENS_PER_TILE: usize = 128;

/// **The local memory of the `Q4_0` product's 128-token tile** (kernel-forge's `gemm_q4_0_blocked::GROUP_SEGMENT`): a
/// workgroup's staged slice, the blocks' 128 rows at a 36-byte pitch, the activations' eight 2 KiB token-tile runs and
/// a spare word.
pub const GEMM_Q40_WIDE_GROUP_SEGMENT: u32 = 21008;
pub const GEMM_BF16_BLOCK_BYTES: usize = 512;
/// **Where an MXFP4 product reads the canonical pieces its rows' sums are cut into** (TF-P02-095
/// S9, ADR-0049 slice S24-3), `kernel-forge`'s `gemm_mxfp4::SPLIT_ARGUMENT`; zero is a sum that is
/// not cut. Every MXFP4 dispatch writes it (the argument arena is reused), and only the products a
/// tensor-parallel group splits by their contraction write a cut (`product::cut_sum` on one card,
/// `product::cut` with a share's `product::canonical_word` on a card of a group).
pub const GEMM_MXFP4_SPLIT_ARGUMENT: usize = 104;
/// **The levels a cut sum keeps at most** (ADR-0049 slice S24-3): `2^3` pieces, the canonical depth
/// on one card. `kernel-forge`'s `gemm_mxfp4::CUT_LEVELS`.
pub const GEMM_MXFP4_CUT_LEVELS: u32 = 3;
/// **Where a tiled MXFP4 product keeps levels one and two of a cut sum** (ADR-0049 slice S24-3):
/// two buffers laid out as its output, read only when the cut holds four pieces or more.
/// `kernel-forge`'s `gemm_mxfp4::CUT_LEVEL_ONE_ARGUMENT` and `CUT_LEVEL_TWO_ARGUMENT`.
pub const GEMM_MXFP4_CUT_LEVEL_ONE_ARGUMENT: usize = 136;
pub const GEMM_MXFP4_CUT_LEVEL_TWO_ARGUMENT: usize = 144;
/// **The group segment the pipelined single- and sixteen-token MXFP4 products keep levels one and
/// two of a cut sum in** (ADR-0049 slice S24-3): a lane's eight values a level, two and four waves.
/// `kernel-forge`'s `gemm_mxfp4::pipelined_cut_segment`.
pub const GEMM_MXFP4_T1_CUT_SEGMENT: u32 = 4_096;
pub const GEMM_MXFP4_T16_CUT_SEGMENT: u32 = 8_192;
/// **Where an MXFP4 product reads whether it adds its result to what the output holds**
/// (TF-P02-095 S18), the residual stream: the 256-token product and the pipelined single- and
/// sixteen-token ones. `kernel-forge`'s `gemm_mxfp4::ACCUMULATE_ARGUMENT`, which is
/// `gemm_arguments`' accumulate word.
pub const GEMM_MXFP4_ACCUMULATE_ARGUMENT: usize = 48;
/// Where it reads the rows a cut sum's first half is kept in, zero for the output itself
/// (TF-P02-095 S18): a product that adds into the residual stream keeps them out of it.
/// `kernel-forge`'s `gemm_mxfp4::CUT_ROWS_ARGUMENT`.
pub const GEMM_MXFP4_CUT_ROWS_ARGUMENT: usize = 56;
/// **Where a pipelined MXFP4 product (single-token and sixteen-token) reads a second output
/// address** it also stores its rows to (TF-P02-095 S12), zero for none, and the high word of the
/// split argument's eight bytes the count of tokens it mirrors: a tensor-parallel pair's partial,
/// written into the other card's buffer by the product itself. `kernel-forge`'s
/// `gemm_mxfp4::MIRROR_ARGUMENT` and `MIRROR_ROWS_ARGUMENT`.
pub const GEMM_MXFP4_MIRROR_ARGUMENT: usize = 112;
pub const GEMM_MXFP4_MIRROR_ROWS_ARGUMENT: usize = 108;
/// **The bit of the mirror's tokens word that sends the mirror as BF16** (TF-P02-104, the AMD
/// tensor group's default exchange, owner decision of 2026-11-08): `2^31`, each value rounded to
/// BF16 (ties to even, every NaN `0x7fc0`) and stored two bytes a value at half the `f32` offset.
/// `kernel-forge`'s `gemm_mxfp4::MIRROR_BF16`.
pub const GEMM_MXFP4_MIRROR_BF16: u64 = 2_147_483_648;
/// **Where the sixteen-token product, the elementwise pass and the row normalization read the
/// byte offset of a compressed tensor-parallel exchange's scales** (TF-P02-095 S19, the lossy
/// decode mode), zero for `f32` partials. Bound to `kernel-forge`'s `gemm_mxfp4`, `small` and
/// `norm_row` `EXCHANGE_ARGUMENT`s.
pub const GEMM_MXFP4_EXCHANGE_ARGUMENT: usize = 88;
pub const ELEMENTWISE_EXCHANGE_ARGUMENT: usize = 64;
pub const RMS_EXCHANGE_ARGUMENT: usize = 100;
/// **The bit of the row normalization's exchange word that names its partials' forms**
/// (TF-P02-104, the BF16 exchange of every group size): `2^31`, the low bits the two partials'
/// forms as [`OPERAND_ROUNDED`] and [`OPERAND_STORED`] name them for the elementwise pass.
/// `kernel-forge`'s `norm_row::EXCHANGE_FORMS`.
pub const RMS_EXCHANGE_FORMS: u64 = 2_147_483_648;
/// **How the elementwise pass's additions (`Add`, `AddAdd`) and the folding normalization read an
/// operand** (TF-P02-104): the word at [`ELEMENTWISE_EXCHANGE_ARGUMENT`] (the normalization's
/// exchange word under [`RMS_EXCHANGE_FORMS`]) holds the first operand's form in bits 0-1 and the
/// second's from [`OPERAND_B_SHIFT`]: zero an `f32` value, [`OPERAND_ROUNDED`] an `f32` value rounded
/// to BF16 (a card's own partial), [`OPERAND_STORED`] a BF16 value two bytes at the element's index
/// (a peer's partial). `kernel-forge`'s `small::OPERAND_*`.
pub const OPERAND_ROUNDED: u64 = 1;
pub const OPERAND_STORED: u64 = 2;
pub const OPERAND_B_SHIFT: u64 = 2;
/// Threads of a workgroup of the MXFP4 activation quantization: one 32-element block each.
pub const MX_QUANTIZE_THREADS: usize = 256;
/// Group segment of the per-token E4M3 quantize-dequantize (`Fp8QuantizeHalf`, the `decode-activation`
/// FP8 option): a word a thread, a word a lane of wave zero, and the token's maximum.
pub const FP8_QUANTIZE_GROUP_SEGMENT: usize = 1_280;
/// **Where `Fp8QuantizeHalf` reads the E4M3 tile its codes form writes**, zero for the halves in
/// place, and the token scales beside it (TF-P02-104 S2-2b, `kernel-forge`'s
/// `mx_quantize::FP8_CODES_ARGUMENT` and `FP8_SCALES_ARGUMENT`).
pub const FP8_CODES_ARGUMENT: usize = 0x18;
pub const FP8_SCALES_ARGUMENT: usize = 0x20;
const _: () = assert!(
    GEMM_MXFP4_BLOCK_BYTES == tenta_execution_artifact::MXFP4_STEP_BYTES
        && GEMM_BF16_BLOCK_BYTES == tenta_execution_artifact::BF16_STEP_BYTES,
    "the products stride the steps the transcoder writes"
);
/// One resident `Q8_0` step, as the embedding gather walks it; bound to the gather's own number by
/// `kernel-forge --check` and to the resident layout's here.
pub const EMBED_Q8_STEP_BYTES: usize = 272;
const _: () = assert!(
    EMBED_Q8_STEP_BYTES == super::resident::Q8_STEP_BYTES,
    "the gather walks the step the packer writes"
);

/// Threads a workgroup of the matrix products runs with, which is the wave count the generator
/// built the program for times a wave.
///
/// The generators declare `FLAT_WAVES` and `TILED_WAVES` and the row group they emit is derived
/// from them; these two were the same numbers written a second time, in a second crate, with
/// nothing comparing them. `kernel-forge --check` compares them now, once per generator, so
/// doubling a wave count in the generator stops the tool instead of moving a frozen token.
pub const GEMM_SINGLE_WORKGROUP_THREADS: u16 = 64;
pub const GEMM_TILED_WORKGROUP_THREADS: u16 = 256;

/// **The token tile of the narrow matrix products, which is what a small batch runs on.**
///
/// Thirty-two, half the wide tile. A batch is padded up to its product's token tile and pays for the
/// whole of it, so the tile is the floor on what a batch of a few requests costs — and the wide one
/// is far too coarse for that. `TF-P02-050` measured `llama.cpp` on this board at `1.93×` for two
/// sequences and `3.60×` for four; this is the shape that reaches for the upper half of that range.
pub const GEMM_NARROW_TOKENS_PER_TILE: usize = 32;

/// **Rows a workgroup of the narrow matrix products answers, which is how many waves the grid has.**
///
/// Sixteen: the `Q4_K` narrow pair splits its *contraction* across the group's waves rather than its
/// rows, so all eight of them answer the same sixteen and the grid is eight times wider for the same
/// work. `TF-P02-053` measured why. A wave used to carry its own rows, which made a four-thousand-row
/// projection two hundred and fifty-six waves in thirty-two workgroups — half a sixty-four
/// compute-unit board holding eight waves each and the other half holding none — and it read
/// `494 GB/s` where the same program on a fourteen-thousand-row projection read `603`. Split, it is
/// two hundred and fifty-six workgroups and sixteen waves to a compute unit across all of them.
pub const GEMM_NARROW_ROWS_PER_GROUP: usize = 128;

/// **Rows a workgroup of the `Q4_K` narrow products answers** (sixteen and thirty-two tokens): two
/// waves of sixteen rows, `kernel-forge`'s `NARROW_WAVES`. The `Q5_K` pair keeps the eight-wave
/// group above.
pub const GEMM_Q4_NARROW_ROWS_PER_GROUP: usize = 32;

/// Threads of a workgroup of the `Q4_K` narrow products: two waves.
pub const GEMM_Q4_NARROW_WORKGROUP_THREADS: u16 = 64;

/// Rows a workgroup of the `Q6_K` narrow products answers: two waves of sixteen rows, `kernel-forge`'s
/// `gemm_q6::NARROW_WAVES`.
pub const GEMM_Q6_NARROW_ROWS_PER_GROUP: usize = 32;

/// Threads of a workgroup of the `Q6_K` narrow products: two waves.
pub const GEMM_Q6_NARROW_WORKGROUP_THREADS: u16 = 64;

/// **Rows a workgroup of the micro tile answers, which is one wave's worth for all eight of them.**
///
/// Sixteen, because that product splits its *contraction* across the group's waves rather than its
/// rows: all eight answer the same sixteen and the grid is eight times wider for the same work.
/// `TF-P02-053` measured it on a four-thousand-row projection — `411 GB/s` with the rows split and
/// `692` with the contraction split — and measured why the thirty-two-token tile does not do the
/// same: two token tiles double the accumulators a wave folds through local memory, and there it
/// costs `494 GB/s` against `349`.
pub const GEMM_MICRO_ROWS_PER_GROUP: usize = 16;

/// Local memory the micro tile folds its partial sums through: a slot for half the group's waves,
/// reused each round of the tree. Bound to the generator by `kernel-forge --check`, because a
/// workgroup handed less than it stores would read a neighbour's partials and answer from them.
pub const GEMM_MICRO_GROUP_SEGMENT: u32 = 4_096;

/// **The token tile below the narrow one, which is what a handful of requests runs on.**
///
/// Sixteen, one matrix instruction wide, so the tile stops being padding for any batch that reaches
/// it. `TF-P02-052` records why it did not exist until now: the generator emitted it, it assembled,
/// and it answered its second row tile from weights still in flight, because the load barrier was
/// counted from the row tile rather than from the token tile that follows it.
pub const GEMM_MICRO_TOKENS_PER_TILE: usize = 16;

/// Rows the resident layout groups together, which the products take as a shift of five. It was a
/// bare `32` at the caller two lines under the named row-group constants; it is declared here so the
/// grouping and the shift cannot part company.
pub const RESIDENT_ROW_GROUP: usize = 32;

/// **Rows a workgroup of a lone decode row's `Q4_K` product answers** (`Program::Q4LoneRow`, plan role 23).
/// `kernel-forge --check` holds the emitted programs to it.
pub const LONE_ROW_ROWS_PER_GROUP: usize = 2;

/// **Waves a row's steps are split over in a lone decode row's `Q4_K` product** (wave `w` its steps `w`, `w + W`, …;
/// their sums added by the pairwise tree in the workgroup's memory). `kernel-forge --check` holds the emitted programs
/// to it.
pub const LONE_ROW_WAVES_PER_ROW: usize = 2;

/// The threads of a lone decode row's `Q4_K` workgroup: a wave32 a row's share.
pub const LONE_ROW_WORKGROUP_THREADS: u16 =
    (32 * LONE_ROW_ROWS_PER_GROUP * LONE_ROW_WAVES_PER_ROW) as u16;

/// The workgroup memory of a lone decode row's `Q4_K` product: one `f32` sum a wave.
pub const LONE_ROW_GROUP_SEGMENT: u32 =
    (4 * LONE_ROW_ROWS_PER_GROUP * LONE_ROW_WAVES_PER_ROW) as u32;

/// The shift the products apply to reach `RESIDENT_ROW_GROUP`, derived rather than written twice.
pub const RESIDENT_ROW_SHIFT: u32 = RESIDENT_ROW_GROUP.trailing_zeros();

/// Elements of the key and value cache one position occupies, which the batched append kernel
/// derives by a shift rather than from an argument — `s_lshl_b32 s15, s12, 10` — so the program is
/// generated for exactly this width. The host computes the same quantity from the admitted model's
/// shape, `kv_heads * head_dim`, and the two are a pair that must agree: a model declaring anything
/// else would have its cache written at the wrong offsets with nothing said. `caller_cache_row`
/// refuses that before a single dispatch instead of leaving the pair to be remembered.
pub const KV_APPEND_CACHE_ROW: usize = 1_024;

/// **The second row an append is generated for** (`KvAppendBatched512`, TF-P02-079 Nemotron): eight
/// key heads of sixty-four.
pub const KV_APPEND_512_CACHE_ROW: usize = 512;

/// **The third** (`KvAppendBatched2048`, the routed engine, ADR-0066): sixteen key heads of 128.
pub const KV_APPEND_2048_CACHE_ROW: usize = 2_048;

/// The cache row the caller must use, proven against the widths the append kernels were generated
/// for: [`KV_APPEND_CACHE_ROW`], or [`KV_APPEND_512_CACHE_ROW`] for the program of its own.
pub fn caller_cache_row(kv_heads: usize, head_dim: usize) -> Result<usize, String> {
    let row = kv_heads * head_dim;
    if row != KV_APPEND_CACHE_ROW
        && row != KV_APPEND_512_CACHE_ROW
        && row != KV_APPEND_2048_CACHE_ROW
    {
        return Err(format!(
            "the batched cache appends are generated for cache rows of {KV_APPEND_CACHE_ROW}, {KV_APPEND_512_CACHE_ROW} and {KV_APPEND_2048_CACHE_ROW} elements and this model declares {row}"
        ));
    }
    Ok(row)
}

/// Workgroups the chunked delta rule cuts a recurrence head into. The kernel is generated with
/// this number and every caller must dispatch it, so it is declared once here rather than written
/// out at each call.
pub const DELTA_CHUNKED_SPLIT: usize = 2;
/// Workgroups the W4A8 mode's delta rule on the matrix unit cuts a value head into (TF-P02-095
/// S17), `kernel-forge`'s `delta_wmma::SLICES`.
pub const DELTA_WMMA_SLICES: usize = 4;
/// Workgroups the delta rule over split bfloat16 halves cuts a value head into (ADR-0050 amendment
/// of 2026-12-10), `kernel-forge`'s `delta_split::SLICES`: the chunked form's, so either program
/// takes the other's dispatch.
pub const DELTA_SPLIT_SLICES: usize = 2;
const _: () = assert!(DELTA_SPLIT_SLICES == DELTA_CHUNKED_SPLIT);

/// **The row fold: one dispatch of a per-row stage over every row of a batched step.**
///
/// A batched step's rows are different requests at different positions in different seats, and
/// the five stages that walk one row's state — the rotary, the cache append, the attention, the
/// convolution and the delta rule — were dispatched once a row: `1280` packets a step at eight
/// rows against `160` at one. A folded dispatch carries row zero's arguments as it always did and
/// names a *row table*: for every row, sixteen 64-bit deltas the program adds to the arguments
/// that vary with the row. The workgroup identifier is `group << shift | row`, so the rows of one
/// stage interleave in one grid, and a dispatch that names no rows is the dispatch it always was.
///
/// The fold's three words — the table, the shift and the row count — stand at a program-specific
/// offset after its own arguments, sixteen bytes and aligned to sixteen, and are written only by
/// the batched step; every other caller leaves them at the cleared block's zero.
pub const ROW_ENTRY_BYTES: usize = 128;
/// Deltas one row's entry holds.
pub const ROW_ENTRY_SLOTS: usize = ROW_ENTRY_BYTES / 8;
/// Where each folded program reads its fold.
pub const ROTARY_FOLD_OFFSET: usize = 48;
pub const KV_APPEND_FOLD_OFFSET: usize = 48;
pub const ATTENTION_FOLD_OFFSET: usize = 96;
pub const CONV_FOLD_OFFSET: usize = 64;
pub const DELTA_FOLD_OFFSET: usize = 144;
/// Where the FP8 attention's fold (not its attention, which reads [`ATTENTION_FOLD_OFFSET`]) reads its
/// fold (TF-P02-104); `kernel-forge`'s `attention_fp8::FOLD_FOLD_ARGUMENT`.
pub const FP8_FOLD_FOLD_OFFSET: usize = 48;

/// The fold's words for one dispatch: the table's row zero, the shift that cuts the row out of the
/// workgroup identifier, and the rows the table holds.
pub fn fold_arguments(offset: usize, table: u64, shift: u32, rows: usize) -> [(usize, u64); 2] {
    [
        (offset, table),
        (offset + 8, u64::from(shift) | ((rows as u64) << 32)),
    ]
}

/// Tokens of a prompt one workgroup of the tiled attention answers. The kernel is generated with
/// this number and the caller has to dispatch the workgroup count it implies, so it is declared
/// once here rather than written out at each call.
pub const ATTENTION_TILE_TOKENS: usize = 4;

/// Threads a workgroup of the nucleus sampler runs with, and the workgroups it is dispatched with.
///
/// **Sixty-four workgroups is the measurement and not a preference.**
/// `evidence/TF-P02-034/sampling-on-the-card.md` §1.3 timed one pass over the
/// `qwen38-27b-Q4_K_M` row at `42.44 us` from one workgroup and below the instrument's resolution
/// from a hundred and twenty-two, because a workgroup lives on one compute unit and this board has
/// sixty-four of them.
pub const SAMPLING_THREADS: u16 = 256;
pub const SAMPLING_WORKGROUPS: u32 = 64;

/// Reduction slots the row is cut into: one per wave of every workgroup.
///
/// **The slot is the ordering unit.** Slot `s` owns a contiguous run of the row and comes before
/// slot `s + 1` in token order, which is what lets the draw name the `m`-th token holding a value
/// with two running totals instead of a prefix sum over the vocabulary.
pub const SAMPLING_SLOTS: usize = 512;

/// Distinct logit values one submission's walk may visit.
///
/// The tables in the scratch block hold this many rows; a request asking for more is refused by
/// [`sampling_plan`] rather than truncated, because a truncated walk is a wrong token.
pub const SAMPLING_MAX_WALK: u32 = 8;

/// Bytes of scratch the passes publish their partials in.
pub const SAMPLING_STATE_BYTES: usize = 40960;

/// Elements a workgroup's run is rounded up to, which is what the fourfold unrolled loop needs.
pub const SAMPLING_GRANULE: usize = 1024;

/// The passes, in the order they run.
pub const SAMPLING_PASS_SCALE: u32 = 0;
pub const SAMPLING_PASS_TOTAL: u32 = 1;
pub const SAMPLING_PASS_WALK: u32 = 2;
pub const SAMPLING_PASS_RESOLVE: u32 = 3;

/// What the third word of the answer says.
///
/// **`TooWide` is a refusal and not a fallback token.** It says the nucleus needed more distinct
/// values than the walk was given, so the row is one the host's own path must answer; the kernel
/// has computed no token and claims none.
pub const SAMPLING_STATUS_DRAWN: u32 = 0;
pub const SAMPLING_STATUS_TOO_WIDE: u32 = 1;
pub const SAMPLING_STATUS_NO_CANDIDATE: u32 = 2;
pub const SAMPLING_STATUS_NOT_A_NUMBER: u32 = 3;

/// Bytes of the answer the host reads back: the token, the candidate count, the status and how
/// many groups the walk settled.
///
/// **Sixteen, against a row of a million.** That is the whole of what crosses the bus once the
/// sampler is on the card, and it is why `DECODE_LOGITS_RESIDENCE` is a question this kernel
/// reopens.
pub const SAMPLING_ANSWER_BYTES: u64 = 16;

/// Elements one workgroup's run of the row holds, for a vocabulary.
///
/// The row is cut into sixty-four equal runs rounded up to the granule the loop unrolls by, so the
/// last runs reach past the vocabulary. Everything past it is written as `+inf` by the first pass
/// and is a value no later pass can mistake for a candidate — see the kernel's own comment.
#[must_use]
pub fn sampling_elements_per_workgroup(vocabulary: usize) -> usize {
    vocabulary
        .div_ceil(SAMPLING_WORKGROUPS as usize)
        .div_ceil(SAMPLING_GRANULE)
        .max(1)
        * SAMPLING_GRANULE
}

/// Elements the scaled row must hold, which is the padded length and not the vocabulary.
#[must_use]
pub fn sampling_scaled_elements(vocabulary: usize) -> usize {
    sampling_elements_per_workgroup(vocabulary) * SAMPLING_WORKGROUPS as usize
}

/// What one pass of the sampler is handed.
///
/// The seed and the position are arguments and not state: the host's generator is a pure function
/// of the two, and the only way the card can keep that property is to be handed both and derive
/// nothing locally. `tenta_rng::device` is the decomposition the kernel transcribes.
#[allow(clippy::too_many_arguments)]
pub fn sampling_arguments(
    logits: u64,
    scaled: u64,
    state: u64,
    answer: u64,
    vocabulary: usize,
    elements_per_workgroup: usize,
    pass: u32,
    walk: u32,
    walk_limit: u32,
    temperature: f32,
    narrows: bool,
    mass: f64,
    seed: u64,
    position: u64,
) -> Vec<(usize, u64)> {
    vec![
        (0, logits),
        (8, scaled),
        (16, state),
        (24, answer),
        (
            32,
            vocabulary as u64 | ((elements_per_workgroup as u64) << 32),
        ),
        (
            40,
            u64::from(pass) | (u64::from(walk) << 32) | (u64::from(walk_limit) << 48),
        ),
        (
            48,
            u64::from(temperature.to_bits()) | (u64::from(narrows) << 32),
        ),
        (56, mass.to_bits()),
        (64, seed),
        (72, position),
    ]
}

/// The whole sampler as one submission: the temperature and the peak, the total, `walk_limit`
/// passes of the descending walk, and the draw.
///
/// **Every pass needs a global barrier and the packet is the cheapest one there is.** A barrier
/// bought by keeping the work in one workgroup was measured at `42.4 us` a pass; a barriered packet
/// of this kernel at `10.6 us` in a short plan and at `2.04 us` inside a decode plan of several
/// hundred, where the queue is already deep. Four times cheaper at worst and twenty at best, which
/// is the whole reason this is a chain of dispatches rather than one kernel with a spin.
///
/// **The caller arms the answer before submitting.** A refusal — `TooWide`, `NoCandidate`,
/// `NotANumber` — writes a status and *no token*, so a token word left over from a previous draw
/// would read back as this draw's answer. Write a value outside every vocabulary into the first
/// four bytes first; `SAMPLING_ANSWER_BYTES` is the whole of what comes back.
#[allow(clippy::too_many_arguments)]
pub fn sampling_plan(
    logits: u64,
    scaled: u64,
    state: u64,
    answer: u64,
    vocabulary: usize,
    walk_limit: u32,
    temperature: f32,
    mass: f64,
    seed: u64,
    position: u64,
) -> Result<Vec<Dispatch>, String> {
    if walk_limit == 0 || walk_limit > SAMPLING_MAX_WALK {
        return Err(format!(
            "the walk visits between one and {SAMPLING_MAX_WALK} distinct values and {walk_limit}              was asked for; a truncated walk is a wrong token, not a cheaper one"
        ));
    }
    if vocabulary == 0 {
        return Err("a row of no logits has no token to draw".to_string());
    }
    let per_workgroup = sampling_elements_per_workgroup(vocabulary);
    let narrows = mass < 1.0;
    let mut plan = Vec::with_capacity(walk_limit as usize + 3);
    let mut push = |pass: u32, walk: u32| {
        plan.push(Dispatch {
            program: Program::NucleusSampling,
            barrier: true,
            workgroups: SAMPLING_WORKGROUPS,
            arguments: sampling_arguments(
                logits,
                scaled,
                state,
                answer,
                vocabulary,
                per_workgroup,
                pass,
                walk,
                walk_limit,
                temperature,
                narrows,
                mass,
                seed,
                position,
            ),
        });
    };
    push(SAMPLING_PASS_SCALE, 0);
    push(SAMPLING_PASS_TOTAL, 0);
    for walk in 0..walk_limit {
        push(SAMPLING_PASS_WALK, walk);
    }
    push(SAMPLING_PASS_RESOLVE, 0);
    Ok(plan)
}

/// **What every packet of `plan` asks for** ([`DispatchRunner::synchronisation`]) under a runner's probes and its
/// list of unordered operations.
fn ask_orders(
    orders: &mut Vec<Order>,
    plan: &[Dispatch],
    (probes, free): (SubmitProbes, Option<&[String]>),
    behind_turns: &[usize],
) {
    orders.clear();
    orders.extend(plan.iter().enumerate().map(|(index, dispatch)| {
        // A diagnostic only: what the plan would cost if nothing waited for anything, which
        // is what separates the cost of the work from the cost of ordering it. `free` names
        // the operations to unorder, so the same question can be asked of one family at a
        // time; both produce wrong answers and are never a result.
        let freed =
            free.is_some_and(|names| names.iter().any(|name| *name == dispatch.program.name()));
        DispatchRunner::synchronisation(
            probes,
            index,
            index + 1 == plan.len(),
            dispatch.barrier,
            freed,
            behind_turns.contains(&index),
        )
    }));
}

/// **How a runner publishes `plan`** whose dispatches state `stated`, with no card (a host test's view of
/// [`DispatchRunner::take_orders`]).
#[cfg(test)]
pub(crate) fn orders_of(plan: &[Dispatch], stated: &[Option<Access>]) -> Vec<Order> {
    let mut orders = Vec::new();
    ask_orders(&mut orders, plan, (SubmitProbes::default(), None), &[]);
    Fences::default().orders(&mut orders, |index| stated[index].as_ref());
    orders
}

/// The four deliberately-wrong-answer switches the submission decision reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SubmitProbes {
    relaxed_acquire: bool,
    relaxed_release: bool,
    widened_acquire: bool,
    unordered: bool,
}

/// **The submission runner both engines use.**
///
/// It was `QwenOpRunner` until 2026-09-05 and lived only in the mixed engine. `TF-P02-055` step
/// five made the dense engine hold one too — the two carried the same seven fields and the same
/// forty-line dispatch loop — and the name then said one engine while serving both. Renamed here
/// rather than left as a documented debt: a type whose name is untrue teaches every reader the
/// wrong thing about the tree, and this one is read from ten files.
/// **Every runner of the process acquires at system scope at every packet** while a card test holds this
/// (`plugin::qwen4_card_tests`' guard of [`fresh_reads`]): the run every acquire kept, which the run under the
/// walk must answer bit for bit.
#[cfg(test)]
pub(crate) static WIDEN_EVERY_ACQUIRE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
fn widened_by_a_test() -> bool {
    WIDEN_EVERY_ACQUIRE.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(test))]
const fn widened_by_a_test() -> bool {
    false
}

pub struct DispatchRunner {
    unordered: bool,
    free: Option<Vec<String>>,
    /// **The dense engine's three fence probes**, off unless that engine turns them on.
    ///
    /// They live here since `TF-P02-055` step five merged the two submission loops. The loops were
    /// the same forty lines apart from these switches and one difference in the acquire scope; the
    /// switches are a value now, and the difference is gone — see [`Self::submit`].
    relaxed_acquire: bool,
    relaxed_release: bool,
    widened_acquire: bool,
    /// **The acquire walk's buffers** (TF-P02-140 lever B): every dispatch's derived ranges, the proof's account and
    /// the packets' orders, kept from one plan to the next.
    stated: Vec<Option<Access>>,
    fences: Fences,
    orders: Vec<Order>,
    queue: NativeQueue,
    signal: CompletionSignal,
    /// The code of every program, shared with the runners [`Self::open_beside`] opened: they are of one engine and move with it.
    code: std::rc::Rc<MemoryBuffer>,
    kernargs: MemoryBuffer,
    /// What the argument arena holds, block for block, as far as the last submissions wrote it:
    /// the host copy [`Self::submit`] compares a plan's blocks against, so an unchanged block is
    /// not written again. Empty until the first submission, which writes every block it uses.
    written: Vec<u8>,
    /// **The host buffer a submission's argument blocks are assembled in**, kept from one submission to the next so a
    /// step allocates and faults in no page of it (a 1,000-dispatch plan's blocks are 192 KB).
    assembly: Vec<u8>,
    kernarg_va: u64,
    descriptor_vas: [u64; Program::COUNT],
    context: NativeContext,
    /// **The cross-card link of the next submissions** (multi-GPU slice E2): a signal the next
    /// submission waits on before its first dispatch, and the handoff the submission that writes
    /// the next stage's rows signals. Both empty for a whole model and between a stage's words.
    gate: Option<u64>,
    handoff: Option<super::stage::Handoff>,
    /// **The next submission's turns to the host** (ADR-0068 §6.1, TF-P02-138 F3d): after the
    /// dispatch each names, a barrier that lowers the turn's posted signal once every dispatch
    /// before it retired (released at system scope), then a barrier-AND that holds the queue until
    /// the host lowers the turn's done signal (acquired at system scope). In dispatch order.
    turns: Vec<HostTurn>,
    /// Dispatches of the next submission that lower a signal themselves ([`Self::lower_with`]).
    lowering: Vec<(usize, u64)>,
    /// Diagnostic (`--diagnostics gpu-stamps`, TF-P02-095 S16): the device stamps of this runner's passes.
    stamps: Option<super::stamp::Stamps>,
    /// **A plan enqueued with the completion signal that nothing has waited for yet**
    /// (TF-P02-095 S17, a draft run ahead): every submission first waits for it, so no plan
    /// re-arms the signal or writes the argument blocks of one still in flight.
    pending: Option<u64>,
    /// **The outcome of the last pending plan a later submission waited for** (ADR-0064): its
    /// index and whether it completed, kept for that plan's own waiter ([`Self::wait_deferred`]).
    finished_pending: Option<(u64, PendingOutcome)>,
    /// **A plan enqueued behind the queue's work** (TF-P02-095 S19, a commit's replay in the
    /// lossy decode mode): its last packet's index. Its argument blocks are the arena's last
    /// [`BEHIND_BLOCKS`]; its last dispatch signals [`Self::behind_signal`] when it has finished.
    /// A later plan that reaches its blocks, and every host write of memory it reads or writes
    /// ([`Self::wait_behind`]), waits for that signal first (S20 review: the queue's read pointer
    /// only says the packets were fetched, not that they ran).
    behind: Option<u64>,
    /// The completion signal of the plan [`Self::behind`] names, separate from [`Self::signal`] so
    /// a plan run ahead and the replay are each waited for on their own.
    behind_signal: CompletionSignal,
    /// Diagnostic (`round-clock`, TF-P02-095 S28): this runner's number on the round clock,
    /// and whether it rang its doorbell since it last saw its completion signal.
    clock: usize,
    clock_busy: bool,
    /// Where this runner's argument arena is cut ([`Self::kernarg_kind`]), for its second lane.
    kernarg_kind: MemoryKind,
    /// **The second argument lane** (ABI 44 group 41): an arena and a completion signal of its
    /// own, so a chained greedy pass is published while the one before it, on the first lane (this
    /// runner's own arena and signal), still runs. Opened by [`Self::open_chain_lane`] on an engine
    /// that chains; `None` on every other.
    /// Behind it, where [`Self::open_side_lane`] was asked, the lane of a plan that neither of the two waits for.
    further: Vec<ChainLane>,
    /// **The queue index of the chained plan on each lane** that nothing has waited for yet.
    chained: [Option<u64>; LANES],
    /// The outcome of a chained plan a later submission waited for, for its own waiter.
    chained_outcome: [Option<(u64, PendingOutcome)>; LANES],
    /// **The lane a tensor group's chained pass publishes its segments on**
    /// ([`Self::select_lane`]); `None` for every other plan.
    lane: Option<usize>,
    /// **The phase tables of this runner's arena** (TF-P02-140 stage 1): the tail past the plans' blocks.
    phase_store: super::phases::PhaseStore,
    /// **The persistent program's grid on this card** ([`super::phases::resident_grid`]), `None` where its target has
    /// no row: the runner then never folds.
    persistent_grid: Option<u32>,
    /// Whether this runner owns its card's persistent road ([`super::phases::claim`]), asked once.
    persistent_owned: Option<bool>,
    /// This runner's name in the card's claim, and the card's KFD id.
    runner_id: u64,
    gpu_id: u32,
    /// Whether a persistent dispatch was ever placed, so the record is read only then.
    folded_any: bool,
    /// **The real rows of the pass this runner's plans belong to** ([`Self::set_real_rows`]): only a pass of one folds
    /// ([`super::phases::fold`]); zero outside a pass, where nothing folds.
    real_rows: usize,
}

/// **The argument lanes a chained greedy step alternates between** (ABI 44 group 41): one a pass
/// in flight, two in flight at most.
pub(crate) const CHAIN_LANES: usize = 2;
/// The lane of [`DispatchRunner::open_side_lane`], and how many there are with it.
pub(crate) const SIDE_LANE: usize = CHAIN_LANES;
const LANES: usize = SIDE_LANE + 1;

/// **A runner's second argument lane** (ABI 44 group 41): what a plan publishes into besides the
/// queue — its argument arena, the host copy of what the arena holds, and the completion signal
/// its last dispatch decrements.
#[derive(Debug)]
struct ChainLane {
    kernargs: MemoryBuffer,
    kernarg_va: u64,
    written: Vec<u8>,
    signal: CompletionSignal,
    phase_store: super::phases::PhaseStore,
}

impl Drop for DispatchRunner {
    /// Prints the round clock's last partial block (`round-clock`); nothing without the clock.
    ///
    /// **A plan still in flight is waited for first** (ADR-0064): a deferred step's ticket that was
    /// never collected, or a draft run ahead, still reads the argument arena and the engine's
    /// buffers, which drop with the engine; nothing is released under a dispatch that may still
    /// reference it.
    fn drop(&mut self) {
        let _ = self.finish_pending();
        if self.persistent_owned == Some(true) {
            super::phases::release(self.gpu_id, self.runner_id);
        }
        super::round_clock::flush();
    }
}

/// How a pending plan another submission waited for ended: completed, or the error's kind and
/// message, for that plan's own waiter ([`DispatchRunner::wait_deferred`]).
type PendingOutcome = Result<(), (io::ErrorKind, String)>;

/// **A plan [`DispatchRunner::submit_deferred`] put on the queue and nothing has waited for yet**
/// (ADR-0064): its queue index, whether a handoff packet follows it, and when its doorbell rang.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SubmittedPlan {
    index: u64,
    handed: bool,
    started: std::time::Instant,
    /// The barrier packets of the plan's turns to the host (two a turn), between its dispatches.
    turn_packets: u64,
}

impl SubmittedPlan {
    /// The time since its doorbell rang.
    #[must_use]
    pub(crate) fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }
}

/// **The argument blocks a plan enqueued behind the queue's work keeps** (TF-P02-095 S19): the
/// arena's last, which no verify, draft or commit plan of this engine reaches.
pub const BEHIND_BLOCKS: usize = 512;

/// Whether a plan of `blocks` argument blocks from `block` reaches the blocks a plan enqueued
/// behind keeps ([`BEHIND_BLOCKS`], the arena's last).
const fn behind_blocks_reached(block: usize, blocks: usize) -> bool {
    block.saturating_add(blocks) > MAX_DISPATCHES - BEHIND_BLOCKS
}

/// **What a runner asks the allocator for, for a buffer of `bytes`**: at least a page, since an
/// allocation of nothing is refused. One function `allocate` and `allocate_device` call and a
/// working-set prediction reads (`ScratchBytes`, ADR-0039), so the floor is not two literals.
#[must_use]
pub(crate) const fn allocation_bytes(bytes: u64) -> u64 {
    if bytes < 4_096 { 4_096 } else { bytes }
}

/// **The byte ranges of `blocks` that differ from what `written` says the arena holds**, whole
/// blocks of `block` bytes, adjacent changed blocks joined into one range. A block `written` does
/// not cover is changed.
fn changed_block_spans(written: &[u8], blocks: &[u8], block: usize) -> Vec<std::ops::Range<usize>> {
    let count = blocks.len() / block;
    let unchanged = |index: usize| {
        let range = index * block..(index + 1) * block;
        written.get(range.clone()) == blocks.get(range)
    };
    let mut spans = Vec::new();
    let mut index = 0usize;
    while index < count {
        if unchanged(index) {
            index += 1;
            continue;
        }
        let start = index;
        while index < count && !unchanged(index) {
            index += 1;
        }
        spans.push(start * block..index * block);
    }
    spans
}

/// **Writes the blocks of `blocks` that changed, through `write`, and records them in `written`**:
/// each changed span whole, at its own offset, and the host copy updated only after its write
/// succeeded — so `written` never claims a block the arena does not hold. The one loop
/// `DispatchRunner::submit` writes the argument arena by (TF-P02-079 review M1).
fn write_changed_blocks(
    written: &mut Vec<u8>,
    blocks: &[u8],
    block: usize,
    mut write: impl FnMut(usize, &[u8]) -> io::Result<()>,
) -> io::Result<()> {
    for span in changed_block_spans(written, blocks, block) {
        let bytes = blocks
            .get(span.clone())
            .ok_or_else(|| io::Error::other("a changed span lies outside the assembled blocks"))?;
        write(span.start, bytes)?;
        if written.len() < span.end {
            written.resize(span.end, 0);
        }
        written
            .get_mut(span)
            .ok_or_else(|| io::Error::other("the host copy is shorter than a written span"))?
            .copy_from_slice(bytes);
    }
    Ok(())
}

/// The argument arena of one runner: a block for each dispatch one submission may carry.
pub const KERNARG_ARENA_BYTES: u64 =
    (MAX_DISPATCHES * KERNARG_BLOCK + super::phases::PHASE_TABLE_BYTES) as u64;
/// Every runner's name in a card's persistent claim ([`super::phases::claim`]).
static NEXT_RUNNER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// **Where a runner's phase tables start in its arena** (TF-P02-140 stage 1, [`super::phases::PhaseStore`]): past
/// every plan's argument blocks.
const PHASE_TABLES_AT: usize = MAX_DISPATCHES * KERNARG_BLOCK;

impl DispatchRunner {
    /// **Where the argument arena is cut**: the card's own memory.
    pub(crate) const fn kernarg_kind() -> MemoryKind {
        MemoryKind::DeviceData
    }

    /// **What a runner puts in the card's own memory**, allocation by allocation, in the order
    /// [`Self::open`] makes them: the code of every program, the argument arena (unless the probe
    /// moved it to host memory) and its queue's end-of-pipe buffer, for an argument arena of
    /// `kernarg_kind` ([`Self::kernarg_kind`] of the runner's probes). What an engine's working-set prediction starts from (ADR-0039).
    #[must_use]
    pub(crate) fn device_allocations(kernarg_kind: MemoryKind) -> Vec<u64> {
        let mut allocations = vec![super::program::CODE_BYTES];
        if kernarg_kind.on_the_card() {
            allocations.push(KERNARG_ARENA_BYTES);
        }
        allocations.push(crate::queue::EOP_BYTES);
        allocations
    }

    /// **What [`Self::open_chain_lane`] adds to the card's memory** (ABI 44 group 41): the second
    /// argument arena, unless the arena is cut in host memory. What an engine that chains adds to
    /// its working-set prediction (ADR-0039).
    #[must_use]
    pub(crate) fn chain_lane_allocations(kernarg_kind: MemoryKind) -> Vec<u64> {
        if kernarg_kind.on_the_card() {
            vec![KERNARG_ARENA_BYTES]
        } else {
            Vec::new()
        }
    }

    /// **Opens the second argument lane** (ABI 44 group 41): an arena cut where the first is, and a
    /// completion signal of this queue's. Once a runner; a second call changes nothing.
    pub(crate) fn open_chain_lane(&mut self) -> io::Result<()> {
        self.open_lanes(CHAIN_LANES)
    }

    /// Opens the lane [`SIDE_LANE`] behind the chained two: a plan on it goes on while the next one goes out on either of them.
    /// It takes the card's memory of one more [`Self::chain_lane_allocations`].
    pub(crate) fn open_side_lane(&mut self) -> io::Result<()> {
        self.open_lanes(LANES)
    }

    fn open_lanes(&mut self, count: usize) -> io::Result<()> {
        while self.further.len() + 1 < count {
            self.open_lane()?;
        }
        Ok(())
    }

    fn open_lane(&mut self) -> io::Result<()> {
        let mut kernargs =
            MemoryBuffer::allocate(&self.context, KERNARG_ARENA_BYTES, self.kernarg_kind)?;
        kernargs.zero()?;
        let kernarg_va = kernargs.va();
        let signal = self.queue.create_signal()?;
        self.further.push(ChainLane {
            kernargs,
            kernarg_va,
            written: Vec::new(),
            signal,
            phase_store: super::phases::PhaseStore::default(),
        });
        Ok(())
    }

    /// **Why a chained greedy pass cannot be published on this runner now** (ABI 44 group 41);
    /// `None` when it can. A diagnostic that waits inside a pass, a submission probe, a plan run
    /// ahead and a replay behind the queue all keep their passes one at a time.
    #[must_use]
    pub(crate) fn chain_refusal(&self) -> Option<&'static str> {
        if self.further.is_empty() {
            return Some("this runner has no second argument lane");
        }
        if self.stamps.is_some() {
            return Some("device stamps are read between passes");
        }
        if self.unordered || self.free.is_some() || self.probes() != SubmitProbes::default() {
            return Some("a submission probe is declared");
        }
        if self.pending.is_some() {
            return Some("a plan run ahead is still in flight");
        }
        if self.behind.is_some() {
            return Some("a replay behind the queue has not finished");
        }
        None
    }

    /// **Runs `work` with lane `lane` as this runner's arena and signal** (ABI 44 group 41): lane
    /// zero is the runner's own, another one is swapped in for the length of `work` and back after it.
    fn with_lane<T>(&mut self, lane: usize, work: impl FnOnce(&mut Self) -> T) -> T {
        let swapped = self.swap_lane(lane);
        let answer = work(self);
        if swapped {
            self.swap_lane(lane);
        }
        answer
    }

    /// Exchanges the runner's own arena and signal with those of `lane`; `false` for its own lane and for none.
    fn swap_lane(&mut self, lane: usize) -> bool {
        let further = lane.checked_sub(1);
        let Some(lane) = further.and_then(|lane| self.further.get_mut(lane)) else {
            return false;
        };
        std::mem::swap(&mut self.kernargs, &mut lane.kernargs);
        std::mem::swap(&mut self.kernarg_va, &mut lane.kernarg_va);
        std::mem::swap(&mut self.written, &mut lane.written);
        std::mem::swap(&mut self.signal, &mut lane.signal);
        std::mem::swap(&mut self.phase_store, &mut lane.phase_store);
        true
    }

    /// **Publishes a chained greedy pass on lane `lane` and returns without waiting** (ABI 44 group
    /// 41): a plan run ahead and a chained plan still on the same lane are waited for first, the
    /// chained plan on the other lane is not — it stays on the queue ahead of this one, which the
    /// first packet's barrier holds behind it. [`Self::wait_chained`] is its waiter.
    pub(crate) fn submit_chained(
        &mut self,
        plan: &[Dispatch],
        lane: usize,
    ) -> io::Result<SubmittedPlan> {
        if self.further.is_empty() || lane > self.further.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a chained plan on a lane this runner does not have",
            ));
        }
        self.finish_plain()?;
        self.finish_chained_lane(lane)?;
        self.settle_behind(0, plan.len())?;
        let submitted = self.with_lane(lane, |runner| runner.publish(plan))?;
        self.chained[lane] = Some(submitted.index);
        self.chained_outcome[lane] = None;
        Ok(submitted)
    }

    /// **Whether the chained plan `submitted` on `lane` has completed**, without waiting.
    pub(crate) fn chained_done(&self, submitted: &SubmittedPlan, lane: usize) -> io::Result<bool> {
        if lane >= LANES || self.chained[lane] != Some(submitted.index) {
            return Ok(true);
        }
        let signal = if lane == 0 {
            &self.signal
        } else {
            match self.further.get(lane - 1) {
                Some(further) => &further.signal,
                None => return Ok(true),
            }
        };
        Ok(signal.value()? == 0)
    }

    /// **Waits for the chained plan `submitted` on `lane`**, as [`Self::submit`] waits for its own;
    /// a later submission that already waited for it left its outcome, which this answers.
    pub(crate) fn wait_chained(
        &mut self,
        submitted: &SubmittedPlan,
        plan: &[Dispatch],
        lane: usize,
    ) -> io::Result<Duration> {
        if lane < LANES && self.chained[lane] == Some(submitted.index) {
            self.chained[lane] = None;
            // a plan published segment by segment names no stop (it is not one submission)
            if plan.is_empty() {
                let index = submitted.index;
                return self.with_lane(lane, |runner| {
                    runner.queue.wait_completion(
                        &runner.signal,
                        index,
                        Duration::from_secs(120),
                    )?;
                    runner.clock_done();
                    Ok(submitted.started.elapsed())
                });
            }
            return self.with_lane(lane, |runner| runner.submit_wait(submitted, plan));
        }
        match self.chained_outcome.get_mut(lane).and_then(Option::take) {
            Some((index, outcome)) if index == submitted.index => match outcome {
                Ok(()) => Ok(submitted.started.elapsed()),
                Err((kind, message)) => Err(io::Error::new(kind, message)),
            },
            _ => Err(io::Error::other(
                "a chained pass was neither in flight nor seen to finish",
            )),
        }
    }

    /// **Waits for the chained plan on `lane`**, if there is one, keeping its outcome for its own
    /// waiter ([`Self::wait_chained`]).
    fn finish_chained_lane(&mut self, lane: usize) -> io::Result<()> {
        let Some(index) = self.chained.get_mut(lane).and_then(Option::take) else {
            return Ok(());
        };
        let waited = self.with_lane(lane, |runner| {
            let waited =
                runner
                    .queue
                    .wait_completion(&runner.signal, index, Duration::from_secs(120));
            if waited.is_err() {
                // as `submit_wait`: a stop may have come with a stray write into the blocks
                runner.written.clear();
            }
            waited.and_then(|()| runner.phases_record())
        });
        self.chained_outcome[lane] = Some((
            index,
            waited
                .as_ref()
                .copied()
                .map_err(|error| (error.kind(), error.to_string())),
        ));
        waited
    }

    /// **Opens a runner that reads no environment at all**, for an engine that declares its own
    /// diagnostics.
    ///
    /// The same runner [`Self::open`] opens: no runner reads the environment.
    pub fn open_unprobed() -> io::Result<Self> {
        Self::open_unprobed_on(NativeContext::open_primary()?)
    }

    /// [`Self::open_unprobed`] on the card `context` is open on: a pipeline stage's engine runs on
    /// the card its stage was placed on (ADR-0034 group 23), not on the selected one.
    pub fn open_unprobed_on(context: NativeContext) -> io::Result<Self> {
        Self::open_reading(context)
    }

    pub fn open() -> io::Result<Self> {
        Self::open_on(NativeContext::open_primary()?)
    }

    /// [`Self::open`] on the card `context` is open on.
    pub fn open_on(context: NativeContext) -> io::Result<Self> {
        Self::open_reading(context)
    }

    #[cfg(test)]
    pub(crate) const fn queue_for_a_test(&self) -> &NativeQueue {
        &self.queue
    }

    /// The expert runner on this card, with its own higher-priority queue and argument blocks.
    /// The two runners share code and the caller orders them by signals.
    pub(crate) fn open_beside(&self) -> io::Result<Self> {
        Self::open_over(
            self.context.clone(),
            NativeQueue::create_preferred(&self.context)?,
            std::rc::Rc::clone(&self.code),
            self.descriptor_vas,
        )
    }

    /// **What [`Self::open_beside`] adds to the card's memory**: [`Self::device_allocations`] but for the code.
    #[must_use]
    pub(crate) fn beside_allocations(kernarg_kind: MemoryKind) -> Vec<u64> {
        Self::device_allocations(kernarg_kind).split_off(1)
    }

    fn open_reading(context: NativeContext) -> io::Result<Self> {
        // **Driven from the one program list, not from a hand-written array.** The array that stood
        // here loaded modules by their position in it and wrote each descriptor at that position,
        // while a dispatch read its descriptor at `Program::index`. The two orders were the same
        // list written twice, and when `TF-P02-055` step two merged the lists they stopped being —
        // every descriptor came from the wrong slot and the first dispatch refused on alignment.
        //
        // The loading itself moved to `program::load_every_program` on 2026-09-05: it stood here
        // and in the dense engine's constructor as two character-identical copies, which is the
        // same defect one floor up.
        let (code, descriptor_vas) = super::program::load_every_program(&context)?;
        let queue = NativeQueue::create(&context)?;
        Self::open_over(context, queue, std::rc::Rc::new(code), descriptor_vas)
    }

    fn open_over(
        context: NativeContext,
        queue: NativeQueue,
        code: std::rc::Rc<MemoryBuffer>,
        descriptor_vas: [u64; Program::COUNT],
    ) -> io::Result<Self> {
        // The argument blocks live where the command processor reads them from, not where the host
        // writes them most cheaply: `HostData` is system memory marked uncached, so every dispatch
        // fetched its block across the bus before it could launch.
        let kernarg_kind = Self::kernarg_kind();
        let mut kernargs = MemoryBuffer::allocate(&context, KERNARG_ARENA_BYTES, kernarg_kind)?;
        kernargs.zero()?;
        // the persistent program's grid, from the card's own topology and its target's row
        let (persistent_grid, gpu_id) = {
            let profile = context.profile();
            (super::phases::card_grid(&context), profile.gpu_id)
        };
        let kernarg_va = kernargs.va();
        let signal = queue.create_signal()?;
        let behind_signal = queue.create_signal()?;
        let stamps = if super::stamp::requested() {
            Some(super::stamp::Stamps::open(&context)?)
        } else {
            None
        };
        Ok(Self {
            unordered: false,
            free: None,
            relaxed_acquire: false,
            relaxed_release: false,
            widened_acquire: false,
            stated: Vec::new(),
            fences: Fences::default(),
            orders: Vec::new(),
            queue,
            signal,
            code,
            kernargs,
            written: Vec::new(),
            assembly: Vec::new(),
            kernarg_va,
            descriptor_vas,
            context,
            gate: None,
            handoff: None,
            turns: Vec::new(),
            lowering: Vec::new(),
            stamps,
            pending: None,
            finished_pending: None,
            behind: None,
            behind_signal,
            clock: super::round_clock::runner_id(),
            clock_busy: false,
            kernarg_kind,
            further: Vec::new(),
            chained: [None; LANES],
            chained_outcome: [const { None }; LANES],
            lane: None,
            phase_store: super::phases::PhaseStore::default(),
            persistent_grid,
            persistent_owned: None,
            runner_id: NEXT_RUNNER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            gpu_id,
            folded_any: false,
            real_rows: 0,
        })
    }

    /// Diagnostic (`round-clock`): marks the first doorbell after this runner went idle.
    fn clock_go(&mut self) {
        if !self.clock_busy {
            self.clock_busy = true;
            super::round_clock::mark("go", self.clock);
        }
    }

    /// Diagnostic (`round-clock`): marks this runner seeing its completion signal.
    fn clock_done(&mut self) {
        self.clock_busy = false;
        super::round_clock::mark("done", self.clock);
    }

    /// **Publishes a stamp** (`--diagnostics gpu-stamps`), when this runner stamps and has room: a dispatch of
    /// [`Program::Stamp`] that keeps its barrier, signalling `completion` when that is not zero.
    /// Answers the queue index it was published at.
    fn publish_stamp(&mut self, completion: u64) -> io::Result<Option<u64>> {
        let Some(at) = self.stamps.as_mut().and_then(super::stamp::Stamps::take) else {
            return Ok(None);
        };
        let threads = Program::Stamp.threads();
        let packet = KernelDispatchPacket::new(
            [threads, 1, 1],
            [u32::from(threads), 1, 1],
            self.descriptor_vas[Program::Stamp.index()],
            at,
            completion,
        )
        .map_err(|error| io::Error::other(format!("invalid stamp packet: {error:?}")))?
        .with_fence_scopes(
            FenceScope::Agent,
            if completion == 0 {
                FenceScope::Agent
            } else {
                FenceScope::System
            },
        );
        Ok(Some(self.queue.publish_deferred(packet)?))
    }

    /// Notes a dispatch for the next stamp's label.
    fn note_stamp(&mut self, dispatch: &Dispatch) {
        if let Some(stamps) = self.stamps.as_mut() {
            stamps.note(dispatch.program.name(), dispatch.workgroups);
        }
    }

    /// Reads the stamps of a completed submission.
    fn harvest_stamps(&mut self) -> io::Result<()> {
        match self.stamps.as_mut() {
            Some(stamps) => stamps.harvest(),
            None => Ok(()),
        }
    }

    /// **Holds the next submission behind `signal`** (multi-GPU slice E2): a barrier-AND packet
    /// ahead of its first dispatch keeps this card's queue waiting until the card that writes this
    /// stage's rows has signalled them, so the host does not wait for that card in between.
    pub fn gate_next(&mut self, signal: u64) {
        self.gate = Some(signal);
    }

    /// **Signals `handoff` from the submission that writes into its range** (multi-GPU slice E2):
    /// a barrier-AND packet after that submission's last dispatch, so the next card's queue sees
    /// the rows only once they are written.
    pub(crate) fn handoff_from(&mut self, handoff: super::stage::Handoff) {
        self.handoff = Some(handoff);
    }

    /// Whether a handoff is still waiting for the submission that writes its rows.
    #[must_use]
    pub const fn handoff_open(&self) -> bool {
        self.handoff.is_some()
    }

    /// Drops whatever link a word left: a gate no submission took, a handoff nothing wrote, turns
    /// no submission took.
    pub fn unlink(&mut self) {
        self.gate = None;
        self.handoff = None;
        self.turns.clear();
        self.lowering.clear();
    }

    /// **Hands the queue to the host after dispatch `after` of the next submission** (ADR-0068 §6.1,
    /// gap G8): a barrier packet with its barrier bit, released at system scope, lowers `posted` once
    /// every dispatch up to `after` retired — their writes are visible to the host first — and a
    /// barrier-AND, acquired at system scope, holds the queue until the host lowers `done`. The
    /// command processor waits; no kernel spins. Turns are taken in dispatch order by the next
    /// [`Self::submit`]; a turn after the plan's last dispatch is refused there (the last dispatch
    /// carries the completion signal, and nothing would read what the host wrote).
    ///
    /// A signal of zero is none: a turn that only says where the queue is has no `done`, and one that only waits has no
    /// `posted`. A turn's signals may also be another card's. Several turns behind one dispatch follow each other.
    ///
    /// # Errors
    ///
    /// A signal address that is not eight-byte aligned, or a turn before the previous one.
    pub fn turn_to_host_after(&mut self, after: usize, posted: u64, done: u64) -> io::Result<()> {
        if !posted.is_multiple_of(8)
            || !done.is_multiple_of(8)
            || self.turns.last().is_some_and(|turn| turn.after > after)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a turn to the host names aligned signals, not before the previous turn",
            ));
        }
        self.turns.push(HostTurn {
            after,
            posted,
            done,
        });
        Ok(())
    }

    /// **Dispatch `index` of the next submission lowers `signal` itself**, once it has completed and its writes are where
    /// the host and the other cards see them. The queue does not turn on it: what runs beside the dispatch and behind it
    /// goes on, so a card has work while its answer is on the way. The last dispatch carries the submission's own signal.
    ///
    /// # Errors
    ///
    /// A signal address that is not eight-byte aligned, or a dispatch not behind the last one that was named.
    pub fn lower_with(&mut self, index: usize, signal: u64) -> io::Result<()> {
        if signal == 0
            || !signal.is_multiple_of(8)
            || self.lowering.last().is_some_and(|&(last, _)| last >= index)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a dispatch lowers one aligned signal, and the dispatches are named in their order",
            ));
        }
        self.lowering.push((index, signal));
        Ok(())
    }

    /// **What one packet asks for, as a value**: whether it waits, the least acquire it needs and its release.
    /// [`Fences::orders`] raises the acquire where the plan's ranges, or their absence, need it.
    ///
    /// Pulled out of [`Self::submit`] on 2026-09-05 because the merge of the two engines' submission loops
    /// changed this rule for both of them and **nothing tested it** — its only guard was three
    /// frozen prompts, which exercise the cases they exercise and say nothing about the rest. That merge gave a
    /// packet beside others the dense engine's agent-scope acquire, where the mixed engine's rule gave it none, and
    /// the mixed engine's was right ([`super::fences`], 2026-12-24).
    ///
    /// A pure function of the position in the plan, the dispatch's own declaration and the probes,
    /// so `the_merged_synchronisation_is_the_stronger_of_what_it_replaced` can walk every case of
    /// both engines' pre-merge rules against it.
    #[must_use]
    const fn synchronisation(
        probes: SubmitProbes,
        index: usize,
        last: bool,
        barrier: bool,
        freed: bool,
        behind_a_turn: bool,
    ) -> Order {
        let waits = last || index == 0 || behind_a_turn || !(probes.unordered || freed || !barrier);
        let acquire = if index == 0 || (waits && probes.widened_acquire) {
            FenceScope::System
        } else if behind_a_turn {
            // (the host wrote while the plan waited, which no range states)
            FenceScope::Agent
        } else {
            FenceScope::None
        };
        let release = if last {
            FenceScope::System
        } else if probes.relaxed_release {
            FenceScope::None
        } else {
            FenceScope::Agent
        };
        Order {
            waits,
            acquire,
            release,
        }
    }

    /// **How every packet of `plan` is published**: [`Self::synchronisation`], then the acquires of [`Fences`] over
    /// the ranges every dispatch reads and writes ([`fresh_reads`], TF-P02-140 lever B). Under a probe, an unordering
    /// diagnostic, or where not `proved`, nothing is stated, so every packet that waits acquires. `behind_turns` names the
    /// packets behind a turn to the host. The buffer is the runner's, lent for one plan
    /// ([`Self::give_back_orders`]).
    fn take_orders(
        &mut self,
        plan: &[Dispatch],
        behind_turns: &[usize],
        proved: bool,
    ) -> Vec<Order> {
        let probes = self.probes();
        let mut orders = std::mem::take(&mut self.orders);
        ask_orders(
            &mut orders,
            plan,
            (probes, self.free.as_deref()),
            behind_turns,
        );
        if probes.relaxed_acquire {
            return orders;
        }
        self.stated.clear();
        if proved && probes == SubmitProbes::default() && self.free.is_none() {
            fresh_reads::derive_accesses(plan, &mut self.stated);
        }
        let stated = &self.stated;
        self.fences
            .orders(&mut orders, |index| stated.get(index)?.as_ref());
        orders
    }

    /// Keeps the orders' buffer for the next plan, so a warm runner allocates nothing for it.
    fn give_back_orders(&mut self, orders: Vec<Order>) {
        self.orders = orders;
    }

    /// **Drops every acquire but the plan's first** (a card test's probe: the hazard [`fresh_reads`] guards
    /// against, made on purpose).
    #[cfg(test)]
    pub(crate) fn set_relaxed_acquire(&mut self, relaxed: bool) {
        self.relaxed_acquire = relaxed;
    }

    /// The probes this runner was opened or configured with, as a value the decision reads.
    #[must_use]
    fn probes(&self) -> SubmitProbes {
        SubmitProbes {
            relaxed_acquire: self.relaxed_acquire,
            relaxed_release: self.relaxed_release,
            widened_acquire: self.widened_acquire || widened_by_a_test(),
            unordered: self.unordered,
        }
    }

    pub fn context(&self) -> &NativeContext {
        &self.context
    }

    /// The serial the card's retention owner counts this runner's queue under (a diagnostic's
    /// name for it).
    pub(crate) fn queue_serial(&self) -> Option<u64> {
        self.queue.serial()
    }

    /// **What this runner left committed and nothing has waited yet**, named (a diagnostic,
    /// `--diagnostics seat-trace`): `pending=<index|none> behind=<index|none> chained=<lanes>`.
    pub(crate) fn left_work_named(&self) -> String {
        let named = |index: Option<u64>| index.map_or_else(|| "none".to_owned(), |i| i.to_string());
        format!(
            "pending={} behind={} chained={}",
            named(self.pending),
            named(self.behind),
            self.chained.iter().filter(|lane| lane.is_some()).count()
        )
    }

    /// Whether this runner was told to drop every barrier, which is a wrong answer.
    #[must_use]
    pub const fn is_unordered(&self) -> bool {
        self.unordered
    }

    /// The argument block of one dispatch slot, as words, for a refusal that has to name what the
    /// processor was looking at.
    #[must_use]
    pub fn kernarg_dump(&self, slot: usize) -> String {
        if slot >= MAX_DISPATCHES {
            return "outside the argument arena".to_string();
        }
        let base = slot * KERNARG_BLOCK;
        (0..KERNARG_BLOCK / 8)
            .map(|word| {
                self.kernargs
                    .read_u64_volatile(base + word * 8)
                    .map_or_else(|_| "?".to_string(), |value| format!("{value:#x}"))
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// **Publishes a plan and returns without waiting for it** (E3-0, device-side chains).
    ///
    /// The plan's argument blocks go at `block` in the arena, so every earlier submission still in
    /// flight keeps the blocks it was given; the gate and the handoff are the same as in
    /// [`Self::submit`]; the doorbell is rung and the call returns the submitted index. The plan's
    /// last dispatch signals this runner's completion signal only when `completion` is true; wait for
    /// it with [`Self::wait_enqueued`]. Nothing here waits on the host, so a chain of plans on two
    /// cards can be enqueued at once and ordered by the barrier packets alone.
    ///
    /// Test-only until a production step is enqueued this way: see the device-side chain test.
    #[cfg(test)]
    pub(crate) fn enqueue_at(
        &mut self,
        plan: &[Dispatch],
        block: usize,
        completion: bool,
    ) -> io::Result<u64> {
        let folded = self.fold_phases(plan)?;
        let plan = folded.as_deref().unwrap_or(plan);
        self.finish_pending()?;
        self.settle_behind(block, plan.len())?;
        if plan.is_empty() || plan.len() > MAX_DISPATCHES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "an enqueued plan carries at least one dispatch and at most the arena holds",
            ));
        }
        let base = block
            .checked_mul(KERNARG_BLOCK)
            .filter(|base| base + plan.len() * KERNARG_BLOCK <= PHASE_TABLES_AT)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "an enqueued plan's argument blocks lie outside the arena",
                )
            })?;
        let mut blocks = vec![0u8; plan.len() * KERNARG_BLOCK];
        for (index, dispatch) in plan.iter().enumerate() {
            let at = index * KERNARG_BLOCK;
            for (offset, value) in &dispatch.arguments {
                let bytes = value.to_le_bytes();
                blocks
                    .get_mut(at + offset..at + offset + bytes.len())
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "a dispatch argument lies outside its argument block",
                        )
                    })?
                    .copy_from_slice(&bytes);
            }
        }
        self.kernargs.write(base, &blocks)?;
        if completion {
            self.signal.arm()?;
        }
        let handing = self
            .handoff
            .as_ref()
            .and_then(|handoff| handoff.written_by(plan));
        let gated = self.gate.take();
        if let Some(signal) = gated {
            let barrier = BarrierAndPacket::new(&[signal], 0, FenceScope::System, FenceScope::None)
                .map_err(|error| io::Error::other(format!("invalid gate packet: {error:?}")))?;
            self.queue.publish_barrier_deferred(barrier)?;
        }
        let mut submitted = 0u64;
        let orders = self.take_orders(plan, &[], true);
        for (index, dispatch) in plan.iter().enumerate() {
            let last = index + 1 == plan.len();
            let threads = dispatch.program.threads();
            let packet = KernelDispatchPacket::new(
                [threads, 1, 1],
                [dispatch.workgroups * u32::from(threads), 1, 1],
                self.descriptor_vas[dispatch.program.index()],
                self.kernarg_va + (base + index * KERNARG_BLOCK) as u64,
                if last && completion {
                    self.signal.va()
                } else {
                    0
                },
            )
            .map_err(|error| io::Error::other(format!("invalid dispatch packet: {error:?}")))?;
            let mut packet = orders[index].on(packet);
            packet.group_segment_size = dispatch.program.group_segment();
            submitted = self.queue.publish_deferred(packet)?;
        }
        self.give_back_orders(orders);
        if let Some(written) = handing {
            let signal = self.handoff.as_ref().map_or(0, |handoff| handoff.signal);
            let barrier = BarrierAndPacket::new(&[], signal, FenceScope::None, FenceScope::System)
                .map_err(|error| io::Error::other(format!("invalid handoff packet: {error:?}")))?;
            submitted = self.queue.publish_barrier_deferred(barrier)?;
            if let Some(mut handoff) = self.handoff.take() {
                (handoff.on_commit)(written);
            }
        }
        self.queue.commit_deferred(submitted)?;
        self.clock_go();
        Ok(submitted)
    }

    /// **Publishes a plan behind an explicit gate and ahead of an explicit handoff, and returns**
    /// (E3, tensor-parallel steps).
    ///
    /// Like [`Self::enqueue_at`], but the two cross-card signals are named by the caller instead of
    /// being matched to a copy: barrier-AND packets on every signal of `gate` ahead of the plan's
    /// first dispatch (the queue waits on the other cards' signals, on the device: five a packet,
    /// chained when a gate waits on more peers, ADR-0049 decision 5 — each packet keeps its barrier
    /// bit, so the next waits for it), and a barrier-AND that decrements each signal of `handoff`
    /// after the plan's last dispatch has retired (the other cards' gates open on it). The plan's
    /// argument blocks go at `block` in the arena, so a segment still in flight keeps its own. Only a
    /// plan enqueued with `completion` signals this runner's completion signal; wait for it with
    /// [`Self::wait_enqueued`].
    ///
    /// **A chained greedy pass of a tensor group** (ABI 44 group 41) publishes its segments on the
    /// lane [`Self::select_lane`] named: the chained pass on the other lane stays on the queue
    /// ahead of it, and only a plan run ahead is waited for.
    pub(crate) fn enqueue_linked(
        &mut self,
        plan: &[Dispatch],
        block: usize,
        gate: &[u64],
        handoff: &[u64],
        completion: bool,
    ) -> io::Result<u64> {
        match self.lane {
            None => {
                self.finish_pending()?;
                self.publish_linked(plan, block, gate, handoff, completion)
            }
            Some(lane) => {
                self.finish_plain()?;
                if self.chained.get(lane).copied().flatten().is_some() {
                    self.finish_chained_lane(lane)?;
                }
                self.with_lane(lane, |runner| {
                    runner.publish_linked(plan, block, gate, handoff, completion)
                })
            }
        }
    }

    /// **Names the lane a tensor group's chained pass publishes its segments on** (ABI 44 group
    /// 41), `None` for every other pass: set for the length of one pass's plan.
    pub(crate) fn select_lane(&mut self, lane: Option<usize>) {
        self.lane = lane.filter(|lane| *lane < CHAIN_LANES && !self.further.is_empty());
    }

    /// **Records the last packet of a chained pass published segment by segment** (ABI 44 group
    /// 41) as the plan in flight on `lane`, so [`Self::wait_chained`] and [`Self::finish_pending`]
    /// wait for it as for one published whole.
    pub(crate) fn adopt_chained(
        &mut self,
        lane: usize,
        index: u64,
        started: std::time::Instant,
    ) -> io::Result<SubmittedPlan> {
        if lane >= CHAIN_LANES || self.chained[lane].is_some() {
            return Err(io::Error::other(
                "a chained plan on a lane another one still holds",
            ));
        }
        self.chained[lane] = Some(index);
        self.chained_outcome[lane] = None;
        Ok(SubmittedPlan {
            index,
            handed: false,
            started,
            turn_packets: 0,
        })
    }

    /// [`Self::enqueue_linked`] past its waits.
    fn publish_linked(
        &mut self,
        plan: &[Dispatch],
        block: usize,
        gate: &[u64],
        handoff: &[u64],
        completion: bool,
    ) -> io::Result<u64> {
        let folded = self.fold_phases(plan)?;
        let plan = folded.as_deref().unwrap_or(plan);
        self.settle_behind(block, plan.len())?;
        // **a segment's turns to the host** ([`Self::turn_to_host_after`], ABI 79 on a tensor group): taken by this
        // segment, every turn before its last dispatch
        let turns = std::mem::take(&mut self.turns);
        let lowering = std::mem::take(&mut self.lowering);
        if plan.is_empty() || plan.len() > MAX_DISPATCHES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "an enqueued plan carries at least one dispatch and at most the arena holds",
            ));
        }
        let last = [
            turns.last().map(|turn| turn.after),
            lowering.last().map(|named| named.0),
        ];
        if last.iter().flatten().any(|last| last + 1 >= plan.len()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a turn to the host after a segment's last dispatch",
            ));
        }
        let base = block
            .checked_mul(KERNARG_BLOCK)
            .filter(|base| base + plan.len() * KERNARG_BLOCK <= PHASE_TABLES_AT)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "an enqueued plan's argument blocks lie outside the arena",
                )
            })?;
        let mut blocks = vec![0u8; plan.len() * KERNARG_BLOCK];
        for (index, dispatch) in plan.iter().enumerate() {
            let at = index * KERNARG_BLOCK;
            for (offset, value) in &dispatch.arguments {
                let bytes = value.to_le_bytes();
                blocks
                    .get_mut(at + offset..at + offset + bytes.len())
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "a dispatch argument lies outside its argument block",
                        )
                    })?
                    .copy_from_slice(&bytes);
            }
        }
        self.kernargs.write(base, &blocks)?;
        // What this arena holds is no longer what `submit` last wrote into it: the next `submit`
        // writes every block it uses again.
        self.written.clear();
        if completion {
            self.signal.arm()?;
        }
        let stamping = self
            .stamps
            .as_ref()
            .is_some_and(|stamps| stamps.room() > plan.len() + 1);
        for signals in gate.chunks(tenta_tensor_parallel::partition::BARRIER_AND_DEPENDENCIES) {
            let barrier =
                BarrierAndPacket::new(signals, 0, FenceScope::System, FenceScope::None)
                    .map_err(|error| io::Error::other(format!("invalid gate packet: {error:?}")))?;
            self.queue.publish_barrier_deferred(barrier)?;
        }
        if let (false, true, Some(stamps)) = (gate.is_empty(), stamping, self.stamps.as_mut()) {
            stamps.note_gate();
        }
        if stamping {
            self.publish_stamp(0)?;
        }
        let mut submitted = 0u64;
        let behind_turns: Vec<usize> = turns.iter().map(|turn| turn.after + 1).collect();
        let orders = self.take_orders(plan, &behind_turns, true);
        let mut next_turn = 0usize;
        for (index, dispatch) in plan.iter().enumerate() {
            let last = index + 1 == plan.len();
            let threads = dispatch.program.threads();
            let packet = KernelDispatchPacket::new(
                [threads, 1, 1],
                [dispatch.workgroups * u32::from(threads), 1, 1],
                self.descriptor_vas[dispatch.program.index()],
                self.kernarg_va + (base + index * KERNARG_BLOCK) as u64,
                if last && completion && !stamping {
                    self.signal.va()
                } else {
                    0
                },
            )
            .map_err(|error| io::Error::other(format!("invalid dispatch packet: {error:?}")))?;
            if stamping && index > 0 && orders[index].waits {
                self.publish_stamp(0)?;
            }
            let mut packet = orders[index].on(packet);
            if let Some(&(_, signal)) = lowering.iter().find(|named| named.0 == index) {
                packet = packet.lowering(signal).map_err(|error| {
                    io::Error::other(format!("invalid dispatch packet: {error:?}"))
                })?;
            }
            packet.group_segment_size = dispatch.program.group_segment();
            submitted = self.queue.publish_deferred(packet)?;
            if stamping {
                self.note_stamp(dispatch);
            }
            while let Some(turn) = turns.get(next_turn).filter(|turn| turn.after == index) {
                // A stamp in front of a wait prices it apart from the dispatches before it.
                if stamping && turn.done != 0 {
                    self.publish_stamp(0)?;
                }
                for barrier in turn.packets()? {
                    submitted = self.queue.publish_barrier_deferred(barrier)?;
                }
                if let (true, Some(stamps)) = (stamping && turn.done != 0, self.stamps.as_mut()) {
                    stamps.note_gate();
                }
                next_turn += 1;
            }
        }
        self.give_back_orders(orders);
        if stamping {
            let signal = if completion { self.signal.va() } else { 0 };
            if let Some(index) = self.publish_stamp(signal)? {
                submitted = index;
            }
        }
        for &signal in handoff {
            let barrier = BarrierAndPacket::new(&[], signal, FenceScope::None, FenceScope::System)
                .map_err(|error| io::Error::other(format!("invalid handoff packet: {error:?}")))?;
            submitted = self.queue.publish_barrier_deferred(barrier)?;
        }
        self.queue.commit_deferred(submitted)?;
        self.clock_go();
        Ok(submitted)
    }

    /// Waits for a plan enqueued with `completion` set, up to `timeout`.
    pub(crate) fn wait_enqueued(&mut self, submitted: u64, timeout: Duration) -> io::Result<()> {
        if self.pending == Some(submitted) {
            self.pending = None;
        }
        self.queue
            .wait_completion(&self.signal, submitted, timeout)?;
        self.clock_done();
        self.harvest_stamps()?;
        self.phases_record()
    }

    /// **Leaves a plan enqueued with `completion` running past this call** (TF-P02-095 S17): the
    /// next submission, or [`Self::finish_pending`], waits for it.
    pub(crate) fn leave_pending(&mut self, submitted: u64) {
        self.pending = Some(submitted);
    }

    /// **Waits for every plan left running**: the chained greedy passes on both lanes (ABI 44
    /// group 41), oldest first, then the plan [`Self::leave_pending`] left. Every submission that
    /// re-arms a signal or rewrites an arena calls this first.
    pub(crate) fn finish_pending(&mut self) -> io::Result<()> {
        let mut lanes: Vec<(u64, usize)> = self
            .chained
            .iter()
            .enumerate()
            .filter_map(|(lane, index)| index.map(|index| (index, lane)))
            .collect();
        lanes.sort_unstable();
        for (_, lane) in lanes {
            self.finish_chained_lane(lane)?;
        }
        self.finish_plain()
    }

    /// **Waits every plan this runner left running and the plan behind, taking none of them**
    /// (the committed queue of 2026-11-20): the chained greedy lanes oldest first, the plan
    /// [`Self::leave_pending`] left, then the plan [`Self::enqueue_behind`] left, each to its own
    /// completion signal. Every one stays this runner's: its own waiter
    /// ([`Self::finish_pending`], [`Self::wait_deferred`], [`Self::wait_behind`], a chained lane's
    /// collect) waits it again, finds it complete at once and reads its own outcome, so a failure is
    /// still its waiter's to see. Nothing is submitted. What another model's word asks of a card it
    /// shares when records given back there wait for this runner's queue: the wait of the latest
    /// commit proves the queue idle to the card's retention owner (ADR-0032).
    ///
    /// # Errors
    /// A wait that failed or timed out (the queue is then `WaitFailed` for the card).
    pub(crate) fn wait_left_work(&mut self) -> io::Result<()> {
        let mut lanes: Vec<(u64, usize)> = self
            .chained
            .iter()
            .enumerate()
            .filter_map(|(lane, index)| index.map(|index| (index, lane)))
            .collect();
        lanes.sort_unstable();
        for (index, lane) in lanes {
            self.with_lane(lane, |runner| {
                runner
                    .queue
                    .wait_completion(&runner.signal, index, Duration::from_secs(120))
            })?;
        }
        if let Some(index) = self.pending {
            self.queue
                .wait_completion(&self.signal, index, Duration::from_secs(120))?;
        }
        if let Some(index) = self.behind {
            self.queue
                .wait_completion(&self.behind_signal, index, Duration::from_secs(120))?;
        }
        Ok(())
    }

    /// **Waits for the plan [`Self::leave_pending`] left running**, if there is one.
    fn finish_plain(&mut self) -> io::Result<()> {
        match self.pending.take() {
            Some(submitted) => {
                let waited = self.wait_enqueued(submitted, Duration::from_secs(120));
                if waited.is_err() {
                    // as `submit_wait`: a stop may have come with a stray write into the blocks
                    self.written.clear();
                }
                // what a deferred pass's own waiter answers ([`Self::wait_deferred`])
                self.finished_pending = Some((
                    submitted,
                    waited
                        .as_ref()
                        .copied()
                        .map_err(|error| (error.kind(), error.to_string())),
                ));
                waited
            }
            None => Ok(()),
        }
    }

    /// **A plan's routed blocks folded into persistent dispatches** (TF-P02-140 stage 1, [`super::phases::fold`]),
    /// their tables placed in this runner's store and the next submission's turns moved with their dispatches;
    /// `None` where the plan holds none, the card's target has no resident grid, another runner of this process holds
    /// the card's persistent road, or a new table finds no room in the store (the plan then runs its launches, the
    /// same bits; a tensor group's handoff then runs launched over the same flags, so the ranks agree whatever each
    /// folds).
    fn fold_phases(&mut self, plan: &[Dispatch]) -> io::Result<Option<Vec<Dispatch>>> {
        let Some(grid) = self.persistent_grid().filter(|_| self.lowering.is_empty()) else {
            return Ok(None);
        };
        // a run ends at a dispatch a host turn follows, so no turn falls inside a persistent dispatch
        let turns: Vec<usize> = self.turns.iter().map(|turn| turn.after).collect();
        let Some((mut folded, landed)) = super::phases::fold(plan, grid, &turns, self.real_rows)
        else {
            return Ok(None);
        };
        if !self.owns_persistent() {
            return Ok(None);
        }
        // a barrier that failed fenced the card: no plan runs behind it
        self.phases_record()?;
        for dispatch in &mut folded {
            if dispatch.program != Program::Phases {
                continue;
            }
            let descriptor_vas = &self.descriptor_vas;
            let kernargs = &mut self.kernargs;
            let Some(placed) = self.phase_store.place(
                dispatch,
                (PHASE_TABLES_AT, self.kernarg_va + PHASE_TABLES_AT as u64),
                |index| {
                    descriptor_vas
                        .get(index)
                        .map(|&descriptor| descriptor + crate::emitter::CODE_PAST_DESCRIPTOR)
                },
                |at, bytes| kernargs.write(at, bytes),
            )?
            else {
                return Ok(None);
            };
            *dispatch = placed;
            self.folded_any = true;
            #[cfg(test)]
            super::phases::FOLDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(test)]
        super::phases::FOLDED_ONE_WAVE.fetch_add(
            plan.iter()
                .zip(&landed)
                .filter(|(dispatch, at)| {
                    dispatch.program == Program::ExchangeFlags
                        && folded[**at].program == Program::Phases
                })
                .count(),
            std::sync::atomic::Ordering::Relaxed,
        );
        let mut last = None;
        for turn in &mut self.turns {
            turn.after = landed[turn.after];
            if last.is_some_and(|last| last >= turn.after) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "two turns to the host inside one persistent dispatch",
                ));
            }
            last = Some(turn.after);
        }
        Ok(Some(folded))
    }

    /// **Names the real rows of the pass whose plans this runner publishes next** (TF-P02-140 stage 2, the review's
    /// High 4): the pass's own count, the same on every rank of a group, never read off its programs; zero once the
    /// pass is planned.
    pub(crate) fn set_real_rows(&mut self, rows: usize) {
        self.real_rows = rows;
    }

    /// **The grid this runner folds into**: its card's resident grid ([`super::phases::resident_grid`]), `None`
    /// where the card's target has no row.
    fn persistent_grid(&self) -> Option<u32> {
        let grid = self.persistent_grid?;
        #[cfg(test)]
        if let Some(grid) = super::phases::grid_override() {
            return Some(grid);
        }
        Some(grid)
    }

    /// **Whether this runner holds its card's persistent road** ([`super::phases::claim`]), asked at the first plan
    /// that folds and kept: one runner a card runs persistent dispatches, so two never wait on each other's groups.
    fn owns_persistent(&mut self) -> bool {
        let (card, runner) = (self.gpu_id, self.runner_id);
        *self
            .persistent_owned
            .get_or_insert_with(|| super::phases::claim(card, runner))
    }

    /// **The persistent program's record, read after a pass**: a barrier that did not meet within its bound wrote its
    /// code there, which is never cleared, so every later word of this runner is refused and the card fenced by name.
    fn phases_record(&mut self) -> io::Result<()> {
        if !self.folded_any {
            return Ok(());
        }
        let (code, phase, calls) = super::phases::RECORD_WORDS;
        let line = [
            self.kernargs.read_u32_volatile(PHASE_TABLES_AT + code)?,
            self.kernargs.read_u32_volatile(PHASE_TABLES_AT + phase)?,
        ];
        #[cfg(test)]
        self.phase_store
            .count_calls(self.kernargs.read_u32_volatile(PHASE_TABLES_AT + calls)?);
        #[cfg(not(test))]
        let _ = calls;
        match super::phases::record_failure(line) {
            None => Ok(()),
            Some(phase) => Err(io::Error::other(format!(
                "the persistent program's barrier before phase {phase} did not meet within its bound: the card is fenced"
            ))),
        }
    }

    /// **Settles the plan [`Self::enqueue_behind`] left on the queue** before a plan of `blocks`
    /// argument blocks from `block` is written (TF-P02-095 S19): a plan that reaches the blocks it
    /// keeps waits for it to have finished ([`Self::wait_behind`]); any other plan leaves it, since
    /// the queue runs it first. It stays known until something waits for it, so a later host
    /// write of the memory it touches still waits.
    fn settle_behind(&mut self, block: usize, blocks: usize) -> io::Result<()> {
        if behind_blocks_reached(block, blocks) {
            self.wait_behind()?;
        }
        Ok(())
    }

    /// **Waits until the plan [`Self::enqueue_behind`] left on the queue has finished**, if there
    /// is one (TF-P02-095 S20 review): its last dispatch's own completion signal, not the read
    /// pointer. Every host write of memory a commit's replay reads or writes — the fold tables, a
    /// seat's recurrent states and windows — calls this first.
    pub(crate) fn wait_behind(&mut self) -> io::Result<()> {
        match self.behind.take() {
            Some(index) => {
                super::round_clock::mark("behind.wait", self.clock);
                let waited = self.queue.wait_completion(
                    &self.behind_signal,
                    index,
                    Duration::from_secs(120),
                );
                super::round_clock::mark("behind.done", self.clock);
                waited
            }
            None => Ok(()),
        }
    }

    /// **Settles the plan [`Self::enqueue_behind`] left where it has already finished, without waiting**
    /// (ABI 44 group 41): its completion signal is read once, and where it is clear the plan is waited as its
    /// every waiter waits it ([`Self::wait_behind`], which then returns at once, reads its outcome and records
    /// the queue's use). A plan still running stays known, so [`Self::chain_refusal`] still names it.
    ///
    /// What a chained step asks before that rule: a seat's clearing is enqueued behind when its sequence
    /// starts and nothing waits for it (`ScheduleEngine::clear_carried_states_of`), so it stood as "a replay
    /// behind the queue" long after the card had run it and refused every chained step of the seat's request
    /// unless another word happened to wait for it.
    ///
    /// # Errors
    /// The signal could not be read, or the finished plan's wait refused.
    pub(crate) fn settle_finished_behind(&mut self) -> io::Result<()> {
        if self.behind.is_some() && self.behind_signal.value()? == 0 {
            return self.wait_behind();
        }
        Ok(())
    }

    /// **Enqueues `plan` behind the queue's work and returns without waiting** (TF-P02-095 S19,
    /// the lossy decode mode's commit replay): its argument blocks are the arena's last
    /// [`BEHIND_BLOCKS`], its first dispatch waits for everything before it, and its last signals
    /// its own completion signal, which [`Self::wait_behind`] waits for. A plan run ahead
    /// ([`Self::leave_pending`]) stays pending, so its reader waits for it alone.
    pub(crate) fn enqueue_behind(&mut self, plan: &[Dispatch]) -> io::Result<()> {
        let folded = self.fold_phases(plan)?;
        let plan = folded.as_deref().unwrap_or(plan);
        if plan.is_empty() || plan.len() > BEHIND_BLOCKS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a plan enqueued behind carries at least one dispatch and at most the blocks it \
                 keeps",
            ));
        }
        // a plan still behind from before keeps its blocks and its signal until it has finished
        self.wait_behind()?;
        let base = (MAX_DISPATCHES - BEHIND_BLOCKS) * KERNARG_BLOCK;
        let mut blocks = vec![0u8; plan.len() * KERNARG_BLOCK];
        for (index, dispatch) in plan.iter().enumerate() {
            let at = index * KERNARG_BLOCK;
            for (offset, value) in &dispatch.arguments {
                let bytes = value.to_le_bytes();
                blocks
                    .get_mut(at + offset..at + offset + bytes.len())
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "a dispatch argument lies outside its argument block",
                        )
                    })?
                    .copy_from_slice(&bytes);
            }
        }
        self.kernargs.write(base, &blocks)?;
        self.written.clear();
        self.behind_signal.arm()?;
        let mut submitted = 0u64;
        // the first waits for the work before it and acquires at system scope; every one
        // releases at agent scope and the last at system scope, as in any plan
        let orders = self.take_orders(plan, &[], false);
        for (index, dispatch) in plan.iter().enumerate() {
            let threads = dispatch.program.threads();
            let packet = KernelDispatchPacket::new(
                [threads, 1, 1],
                [dispatch.workgroups * u32::from(threads), 1, 1],
                self.descriptor_vas[dispatch.program.index()],
                self.kernarg_va + (base + index * KERNARG_BLOCK) as u64,
                if index + 1 == plan.len() {
                    self.behind_signal.va()
                } else {
                    0
                },
            )
            .map_err(|error| io::Error::other(format!("invalid dispatch packet: {error:?}")))?;
            let mut packet = orders[index].on(packet);
            packet.group_segment_size = dispatch.program.group_segment();
            submitted = self.queue.publish_deferred(packet)?;
        }
        self.give_back_orders(orders);
        self.queue.commit_deferred(submitted)?;
        super::round_clock::mark("behind.go", self.clock);
        self.behind = Some(submitted);
        Ok(())
    }

    /// Runs a chain of dispatches as one submission and waits for it: [`Self::submit_begin`], then
    /// [`Self::submit_wait`], with nothing between them.
    pub fn submit(&mut self, plan: &[Dispatch]) -> io::Result<Duration> {
        let submitted = self.submit_begin(plan)?;
        let took = self.submit_wait(&submitted, plan)?;
        self.phases_record()?;
        Ok(took)
    }

    /// **[`Self::submit`]'s first half, left in flight** (ADR-0064, group 35): the plan is published
    /// and the doorbell rung exactly as `submit` does it, and the call returns. The plan stays
    /// pending ([`Self::leave_pending`]): every later submission of this runner first waits for it,
    /// so no plan re-arms the signal or writes the argument blocks while it runs, and its waiter is
    /// [`Self::wait_deferred`].
    pub(crate) fn submit_deferred(&mut self, plan: &[Dispatch]) -> io::Result<SubmittedPlan> {
        let submitted = self.submit_begin(plan)?;
        self.pending = Some(submitted.index);
        self.finished_pending = None;
        Ok(submitted)
    }

    /// **Whether the plan [`Self::submit_deferred`] left has completed**, without waiting: its
    /// completion signal reached zero, or something already waited for it.
    pub(crate) fn deferred_done(&self, submitted: &SubmittedPlan) -> io::Result<bool> {
        if self.pending != Some(submitted.index) {
            return Ok(true);
        }
        Ok(self.signal.value()? == 0)
    }

    /// **Waits for the plan [`Self::submit_deferred`] left**, as [`Self::submit`] waits for its own
    /// (the stop named by the dispatch the read pointer sits on). A later submission that already
    /// waited for it ([`Self::finish_pending`]) left its outcome, which this answers.
    pub(crate) fn wait_deferred(
        &mut self,
        submitted: &SubmittedPlan,
        plan: &[Dispatch],
    ) -> io::Result<Duration> {
        if self.pending == Some(submitted.index) {
            self.pending = None;
            return self.submit_wait(submitted, plan);
        }
        match self.finished_pending.take() {
            Some((index, outcome)) if index == submitted.index => match outcome {
                Ok(()) => Ok(submitted.started.elapsed()),
                Err((kind, message)) => Err(io::Error::new(kind, message)),
            },
            _ => Err(io::Error::other(
                "a deferred pass was neither pending nor seen to finish",
            )),
        }
    }

    /// **[`Self::submit`] up to the doorbell**: the blocks written, the signal armed, the packets
    /// published and committed, and the handoff announced. Nothing is waited for.
    fn submit_begin(&mut self, plan: &[Dispatch]) -> io::Result<SubmittedPlan> {
        self.finish_pending()?;
        self.settle_behind(0, plan.len())?;
        self.publish(plan)
    }

    /// **[`Self::submit_begin`] past its waits**: the blocks written into the runner's arena, its
    /// signal armed, the packets published and committed, and the handoff announced.
    fn publish(&mut self, plan: &[Dispatch]) -> io::Result<SubmittedPlan> {
        let folded = self.fold_phases(plan)?;
        let plan = folded.as_deref().unwrap_or(plan);
        if plan.is_empty() || plan.len() > MAX_DISPATCHES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a submission carries at least one dispatch and at most the arena holds",
            ));
        }
        // **An FP8 product that names its half-precision activation was never given its E4M3 tile**
        // (TF-P02-139, `fp8_channel::rewrite`): it would multiply whatever its tile word points at.
        if super::fp8_channel::unquantized(plan) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a plan holds an FP8 product whose activation was never quantized to E4M3",
            ));
        }
        // **The named words go over a cleared block, not over the last dispatch's.**
        //
        // These blocks are reused submission after submission and were cleared once, at
        // construction. A program reads every field of its own argument block whether or not the
        // caller wrote it, so a field one builder leaves out is read as whatever the previous
        // occupant of the slot put there. `prefill_half` reads a contraction-slice shift at `0x1c`
        // and `half_arguments` does not write it; `gemm_arguments` writes a row count there. The
        // shift only stayed harmless because AMD takes the low five bits of a shift and those rows
        // happened to be multiples of thirty-two.
        //
        // The dense engine has cleared each block since the same class cost this backend months of
        // intermittent card resets — a page fault the faulting wave never retires from, so the
        // queue stops and the driver resets the card. Its comment says the clearing removes the
        // class rather than the field. `TF-P02-055` step three.
        //
        // **The blocks are assembled on the host and only the ones that changed cross the bus**
        // (TF-P02-079 review M1). The arena is the card's memory, and a write per field was
        // thousands of small writes across it — measured at about 0.3 ms of a 534-dispatch prompt
        // pass of dense `qwen3`, and the pass itself ran slower behind them. The order of the
        // writes is the old one: a block is cleared, then its fields are written in order, a later
        // field over an earlier one where they overlap.
        let used = plan.len() * KERNARG_BLOCK;
        let mut blocks = std::mem::take(&mut self.assembly);
        blocks.clear();
        blocks.resize(used + 8, 0);
        for (index, dispatch) in plan.iter().enumerate() {
            let base = index * KERNARG_BLOCK;
            blocks[base..base + KERNARG_BLOCK].fill(0);
            for (offset, value) in &dispatch.arguments {
                let bytes = value.to_le_bytes();
                blocks
                    .get_mut(base + offset..base + offset + bytes.len())
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "a dispatch argument lies outside the argument arena",
                        )
                    })?
                    .copy_from_slice(&bytes);
            }
        }
        let kernargs = &mut self.kernargs;
        write_changed_blocks(
            &mut self.written,
            &blocks[..used],
            KERNARG_BLOCK,
            |at, bytes| kernargs.write(at, bytes),
        )?;
        self.assembly = blocks;
        self.signal.arm()?;
        let started = std::time::Instant::now();
        // **The cross-card link** (multi-GPU slice E2): a gate ahead of the first dispatch, and the
        // handoff when this plan is the one that writes the next stage's rows.
        let handing = self
            .handoff
            .as_ref()
            .and_then(|handoff| handoff.written_by(plan));
        let gated = self.gate.take();
        let turns = std::mem::take(&mut self.turns);
        let lowering = std::mem::take(&mut self.lowering);
        let last = [
            turns.last().map(|turn| turn.after),
            lowering.last().map(|named| named.0),
        ];
        if last.iter().flatten().any(|last| last + 1 >= plan.len()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a turn to the host after a plan's last dispatch",
            ));
        }
        let (mut next_turn, mut turn_packets) = (0usize, 0u64);
        let mut submitted = 0u64;
        // Diagnostic (`--diagnostics gpu-stamps`): a stamp after the gate, before every dispatch that waits
        // and after the last, which then carries the completion signal.
        let stamping = self
            .stamps
            .as_ref()
            .is_some_and(|stamps| stamps.room() > plan.len() + 1);
        if let Some(signal) = gated {
            let barrier = BarrierAndPacket::new(&[signal], 0, FenceScope::System, FenceScope::None)
                .map_err(|error| io::Error::other(format!("invalid gate packet: {error:?}")))?;
            self.queue.publish_barrier_deferred(barrier)?;
            if let (true, Some(stamps)) = (stamping, self.stamps.as_mut()) {
                stamps.note_gate();
            }
        }
        if stamping {
            self.publish_stamp(0)?;
        }
        let behind_turns: Vec<usize> = turns.iter().map(|turn| turn.after + 1).collect();
        let orders = self.take_orders(plan, &behind_turns, true);
        for (index, dispatch) in plan.iter().enumerate() {
            let last = index + 1 == plan.len();
            let threads = dispatch.program.threads();
            let packet = KernelDispatchPacket::new(
                [threads, 1, 1],
                [dispatch.workgroups * u32::from(threads), 1, 1],
                self.descriptor_vas[dispatch.program.index()],
                self.kernarg_va + (index * KERNARG_BLOCK) as u64,
                if last && !stamping {
                    self.signal.va()
                } else {
                    0
                },
            )
            .map_err(|error| io::Error::other(format!("invalid dispatch packet: {error:?}")))?;
            if stamping && index > 0 && orders[index].waits {
                self.publish_stamp(0)?;
            }
            let mut packet = orders[index].on(packet);
            if let Some(&(_, signal)) = lowering.iter().find(|named| named.0 == index) {
                packet = packet.lowering(signal).map_err(|error| {
                    io::Error::other(format!("invalid dispatch packet: {error:?}"))
                })?;
            }
            packet.group_segment_size = dispatch.program.group_segment();
            submitted = self.queue.publish_deferred(packet)?;
            if stamping {
                self.note_stamp(dispatch);
            }
            while let Some(turn) = turns.get(next_turn).filter(|turn| turn.after == index) {
                // A stamp in front of a wait prices it apart from the dispatches before it.
                if stamping && turn.done != 0 {
                    self.publish_stamp(0)?;
                }
                for barrier in turn.packets()? {
                    submitted = self.queue.publish_barrier_deferred(barrier)?;
                    turn_packets += 1;
                }
                if let (true, Some(stamps)) = (stamping && turn.done != 0, self.stamps.as_mut()) {
                    stamps.note_gate();
                }
                next_turn += 1;
            }
        }
        self.give_back_orders(orders);
        if stamping {
            let signal = self.signal.va();
            if let Some(index) = self.publish_stamp(signal)? {
                submitted = index;
            }
        }
        let handed = match handing {
            Some(written) => {
                let signal = self.handoff.as_ref().map_or(0, |handoff| handoff.signal);
                let barrier =
                    BarrierAndPacket::new(&[], signal, FenceScope::None, FenceScope::System)
                        .map_err(|error| {
                            io::Error::other(format!("invalid handoff packet: {error:?}"))
                        })?;
                submitted = self.queue.publish_barrier_deferred(barrier)?;
                Some(written)
            }
            None => None,
        };
        self.queue.commit_deferred(submitted)?;
        self.clock_go();
        // **The next stage may build its pass now**: the rows it waits for are on their way, and
        // its own queue holds its pass behind the handoff signal.
        let handed = handed.is_some_and(|written| {
            if let Some(mut handoff) = self.handoff.take() {
                (handoff.on_commit)(written);
            }
            true
        });
        Ok(SubmittedPlan {
            index: submitted,
            handed,
            started,
            turn_packets,
        })
    }

    /// **[`Self::submit`]'s second half**: waits for the plan [`Self::submit_begin`] published.
    fn submit_wait(
        &mut self,
        submitted: &SubmittedPlan,
        plan: &[Dispatch],
    ) -> io::Result<Duration> {
        let (handed, started, turn_packets, submitted) = (
            submitted.handed,
            submitted.started,
            submitted.turn_packets,
            submitted.index,
        );
        // A stop names the dispatch it stopped on: the read pointer is where the processor is, and
        // the plan says what sits there.
        if let Err(error) =
            self.queue
                .wait_completion(&self.signal, submitted, Duration::from_secs(120))
        {
            // **A stop has to name the dispatch it stopped on**, and this is the dense engine's
            // naming, which the merge keeps because it says more: the read pointer sits on the
            // packet the processor has not retired, so it points into this plan, and the stage, the
            // grid and the argument block turn "the queue stopped" into a defect that can be looked
            // for.
            // A plan with turns to the host names a packet index past its turns' barriers only
            // approximately; the first index is still exact.
            let trailing = u64::from(handed);
            let first = submitted + 1 - trailing - turn_packets - plan.len() as u64;
            let stopped = self.queue.read_index().unwrap_or(0);
            let named = usize::try_from(stopped.saturating_sub(first))
                .ok()
                .and_then(|offset| plan.get(offset).map(|dispatch| (offset, dispatch)))
                .map(|(offset, dispatch)| {
                    format!(
                        "the read pointer is on dispatch {offset} of {}, which is {} over {} workgroups of {} threads, arguments {}",
                        plan.len(),
                        dispatch.program.name(),
                        dispatch.workgroups,
                        dispatch.program.threads(),
                        self.kernarg_dump(offset),
                    )
                })
                .unwrap_or_else(|| {
                    format!("the read pointer at {stopped} is outside this submission")
                });
            // **A submission that did not complete forgets what the arena holds** (second review
            // LOW-3): a fault that stopped the queue may have come with a stray write into the
            // argument blocks, so the next submission writes every block it uses again, as every
            // submission did before only changed blocks were written.
            self.written.clear();
            return Err(io::Error::new(error.kind(), format!("{error}; {named}")));
        }
        let elapsed = started.elapsed();
        self.clock_done();
        self.harvest_stamps()?;
        Ok(elapsed)
    }

    /// Allocates a host-visible buffer, for the small ones a run reads back.
    #[track_caller]
    pub fn allocate(&self, bytes: u64) -> io::Result<MemoryBuffer> {
        let mut buffer =
            MemoryBuffer::allocate(&self.context, allocation_bytes(bytes), MemoryKind::HostData)?;
        buffer.zero()?;
        Ok(buffer)
    }

    /// Allocates device memory, which is where weights, state and activations belong: a
    /// host-visible allocation is system memory over the bus and destroys the matrix rate.
    #[track_caller]
    pub fn allocate_device(&self, bytes: u64) -> io::Result<MemoryBuffer> {
        let mut buffer = MemoryBuffer::allocate(
            &self.context,
            allocation_bytes(bytes),
            MemoryKind::DeviceData,
        )?;
        buffer.zero()?;
        Ok(buffer)
    }
}

/// **One turn of a submission to the host** ([`DispatchRunner::turn_to_host_after`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HostTurn {
    after: usize,
    posted: u64,
    done: u64,
}

impl HostTurn {
    /// The turn's barrier packets, one for each signal it names: the posted barrier (no dependency, released at
    /// system scope, its barrier bit holding it behind every earlier packet), then the done gate (one dependency,
    /// acquired at system scope).
    fn packets(self) -> io::Result<impl Iterator<Item = BarrierAndPacket>> {
        let packet = |signal: u64, depends: &[u64], posts: u64, scopes: [FenceScope; 2]| {
            (signal != 0)
                .then(|| BarrierAndPacket::new(depends, posts, scopes[0], scopes[1]))
                .transpose()
                .map_err(|error| io::Error::other(format!("invalid turn packet: {error:?}")))
        };
        let (none, system) = (FenceScope::None, FenceScope::System);
        let posted = packet(self.posted, &[], self.posted, [none, system])?;
        let done = packet(self.done, &[self.done], 0, [system, none])?;
        Ok(posted.into_iter().chain(done))
    }
}

/// The matrix products take the same block except that `Q8_0` also reads a scale plane.
// The list is the kernel's own argument block, one parameter per word it reads; a struct would
// carry exactly the same names one indirection further away.
#[allow(clippy::too_many_arguments)]
pub fn gemm_arguments(
    output: u64,
    weights: u64,
    activation: u64,
    rows: usize,
    columns: usize,
    token_tiles: usize,
    scales: u64,
    // whether the product adds into what the output already holds, which is how a residual
    // reaches the next block without a pass of its own
    accumulate: bool,
    // how many rows of the plane hold their steps together, as a shift: zero is row-major
    group_shift: u32,
) -> Vec<(usize, u64)> {
    // The tiled products index their token tiles by this shift and mask; `product::token_tiles`
    // refuses any other count where a pass is planned, and this holds a hand-built one to it.
    assert!(
        token_tiles.is_power_of_two(),
        "a tiled product's token tiles are a power of two, not {token_tiles}"
    );
    vec![
        (0, output),
        (8, weights),
        (16, activation),
        (24, (columns / 256) as u64),
        (28, rows as u64),
        (32, token_tiles.trailing_zeros() as u64),
        (36, (token_tiles - 1) as u64),
        (40, scales),
        (48, u64::from(accumulate)),
        (120, u64::from(group_shift)),
        // The normalization a single-token product can run at the end of itself, off by default.
        // These are written whether the caller asks for it or not: the argument arena is reused
        // across submissions, so a slot left alone holds whatever the dispatch that had it last
        // wrote there.
        (56, 0),
        (64, 0),
        (72, 0),
        (80, 0),
        (88, 0),
    ]
}

/// Asks the product to normalize the row it writes, at the end of itself, instead of leaving that to
/// a dispatch of its own: the weight vector the normalization applies, the epsilon of the mean and
/// one over the width, where the half-precision form the next product reads goes, and the counter
/// the workgroups announce themselves through together with how many of them there are.
///
/// The counter must be zero when the dispatch starts. The workgroup that closes the row resets it,
/// so a caller that runs the same product again finds it as it left it.
pub fn carry_normalization(
    arguments: &mut Vec<(usize, u64)>,
    weights: u64,
    epsilon: f32,
    inverse_width: f32,
    half_output: u64,
    counter: u64,
    groups: usize,
) {
    arguments.push((56, weights));
    arguments.push((
        64,
        u64::from(epsilon.to_bits()) | (u64::from(inverse_width.to_bits()) << 32),
    ));
    arguments.push((72, half_output));
    arguments.push((80, counter));
    arguments.push((88, groups as u64));
}

/// Local memory a single-token product reserves: the eight wave sums of the normalization it can
/// carry, and the word that tells the workgroup whether it was the one that closed the row.
pub const GEMV_GROUP_SEGMENT_BYTES: u32 = 64;

pub fn embed_arguments(
    hidden: u64,
    table: u64,
    tokens: u64,
    hidden_width: usize,
    row_bytes: usize,
) -> Vec<(usize, u64)> {
    vec![
        (0, hidden),
        (8, table),
        (16, tokens),
        (32, (hidden_width / 256) as u64),
        (36, row_bytes as u64),
    ]
}

/// **How many slices a width of `columns` is cut into, as a shift.** The even part of its block
/// count, so the slices divide it exactly and none of them is short: five thousand one hundred and
/// twenty columns is forty blocks and eight slices of five; the feed-forward's seventeen thousand
/// four hundred and eight is a hundred and thirty-six blocks and eight slices of seventeen.
///
/// The tiled conversions take their grid as token groups times slices, and the mixed engine
/// dispatched them over the groups alone. A batched step is one group, so each of the hundred and
/// ninety-two conversions and sixty-four activations in a step was one workgroup on a sixty-four
/// unit board walking the whole width serially. `TF-P02-061` priced the gated activation alone at
/// `2.2 ms` of a `45.2 ms` step, and cutting both grids returned `2.6 ms` of it at every width. The
/// dense engine cut the same grid in `TF-P02-053`.
///
/// A width under one block has no slices and is left as one, which the kernel then walks once.
pub fn width_slice_shift(columns: usize) -> u32 {
    let steps = columns / 128;
    if steps == 0 {
        0
    } else {
        steps.trailing_zeros()
    }
}

/// The workgroups a tiled conversion over `columns` for `tokens` takes: one per token group per
/// slice, which is the grid `half_arguments` and `silu_half_arguments` describe.
pub fn sliced_workgroups(columns: usize, tokens: usize) -> u32 {
    ((tokens / 16) << width_slice_shift(columns)) as u32
}

/// **Bytes one group of sixteen tokens occupies in the lane-major half-precision tile**: sixteen
/// rows of `columns` halves. Any width that is whole 128-column steps — the tile's own walk — has
/// one; it was written `columns / 256 * 8192`, which is the same number for a multiple of 256 and
/// short by half a step's worth for 384 or 896 (TF-P02-079, MLX serving).
#[must_use]
pub const fn tile_group_bytes(columns: usize) -> usize {
    columns * 16 * 2
}

/// The block of `PrefillHalf`, which `HalfFlat` also reads the first three words of. The slice shift
/// is the fourth: it went unwritten until `TF-P02-061`, and a cleared block read it as one slice.
/// `columns` is any multiple of 128.
pub fn half_arguments(output: u64, input: u64, columns: usize) -> Vec<(usize, u64)> {
    let shift = width_slice_shift(columns);
    vec![
        (0, output),
        (8, input),
        (16, columns as u64),
        (20, u64::from((columns / 128) as u32 >> shift)),
        (24, tile_group_bytes(columns) as u64),
        (28, u64::from(shift)),
    ]
}

/// The block of `SiluHalf`, and the words of it `SiluHalfFlat` reads; the slice shift at `48` is
/// the tiled form's alone, as above.
pub fn silu_half_arguments(output: u64, gate: u64, up: u64, width: usize) -> Vec<(usize, u64)> {
    let shift = width_slice_shift(width);
    vec![
        (0, output),
        (8, gate),
        (16, up),
        (24, u64::from((-std::f32::consts::LOG2_E).to_bits())),
        (28, u64::from(1.0f32.to_bits())),
        (32, width as u64),
        (36, u64::from((width / 128) as u32 >> shift)),
        (40, tile_group_bytes(width) as u64),
        (48, u64::from(shift)),
    ]
}

/// The tanh-GELU gate and up product, in the matrix operand's tiled or flat layout.
/// A flat token has its explicit element count; a tiled pass uses whole sixteen-token groups.
pub fn gelu_half_arguments(
    output: u64,
    gate: u64,
    up: u64,
    width: usize,
    flat: bool,
) -> Vec<(usize, u64)> {
    let mut arguments = silu_half_arguments(output, gate, up, width);
    arguments.insert(arguments.len() - 1, (44, width as u64));
    arguments.push((52, u64::from(!flat)));
    arguments
}

pub fn argmax_arguments(selection: u64, logits: u64, rows: usize) -> Vec<(usize, u64)> {
    vec![(0, selection), (8, logits), (16, rows as u64)]
}

/// **The greedy pick's arguments** (ADR-0063): [`argmax_arguments`]' three, then where the
/// sixteen-byte record goes.
pub fn argmax_pick_arguments(
    selection: u64,
    logits: u64,
    rows: usize,
    record: u64,
) -> Vec<(usize, u64)> {
    vec![(0, selection), (8, logits), (16, rows as u64), (24, record)]
}

/// **The most workgroups a greedy pick spreads over**, and the bytes of the share buffer one spread pick uses:
/// the counter alone on the first line, then sixteen bytes a workgroup (kernel-forge `argmax::PICK_SHARE_BASE`).
pub const PICK_MOST_SHARES: usize = 64;
pub const PICK_SHARE_BYTES: usize = 64 + PICK_MOST_SHARES * 16;
/// A share is whole passes of the pick's 1,024 threads, four elements each.
const PICK_SHARE_GRAIN: usize = 4_096;

/// **How a row of `rows` logits is cut over workgroups**: the workgroups and the elements of a share, a share at
/// least one pass and at most [`PICK_MOST_SHARES`] of them.
#[must_use]
pub const fn pick_shares(rows: usize) -> (usize, usize) {
    let even = rows.div_ceil(PICK_MOST_SHARES).div_ceil(PICK_SHARE_GRAIN) * PICK_SHARE_GRAIN;
    let share = if even > PICK_SHARE_GRAIN {
        even
    } else {
        PICK_SHARE_GRAIN
    };
    let workgroups = rows.div_ceil(share);
    (if workgroups > 1 { workgroups } else { 1 }, share)
}

/// **The greedy pick spread over workgroups** ([`pick_shares`]): [`argmax_pick_arguments`], then the share buffer
/// ([`PICK_SHARE_BYTES`], its counter zero between picks), the workgroups and the share's length. The dispatch is
/// that many workgroups; the answer is the one workgroup's, word for word.
pub fn argmax_pick_spread(
    selection: u64,
    logits: u64,
    rows: usize,
    record: u64,
    shares: u64,
) -> (u32, Vec<(usize, u64)>) {
    let (workgroups, share) = pick_shares(rows);
    let mut arguments = argmax_pick_arguments(selection, logits, rows, record);
    arguments.push((32, shares));
    arguments.push((40, workgroups as u64 | ((share as u64) << 32)));
    (workgroups as u32, arguments)
}

/// **The sampled pick's arguments** (ABI 45 group 42, `Program::F32SampledPick`): the row and its
/// length, the top-k bound, the scale and the mass the parameters derive
/// (`SamplingParamsRepr::scale`, `SamplingParamsRepr::mass`), the seed, the generator counter, the
/// selection word and the sixteen-byte record. `params` is held to its admission by the caller.
pub fn sampled_pick_arguments(
    selection: u64,
    logits: u64,
    rows: usize,
    record: u64,
    params: &tenta_device::plugin::repr::SamplingParamsRepr,
) -> Vec<(usize, u64)> {
    let pair = |low: u32, high: u32| u64::from(low) | (u64::from(high) << 32);
    vec![
        (0, logits),
        (8, pair(rows as u32, params.top_k)),
        (16, pair(params.scale().to_bits(), params.mass())),
        (24, params.seed),
        (32, params.position),
        (40, selection),
        (48, record),
    ]
}

/// **What the speculative pick program judges a row's draft token by** (ABI 46 group 42,
/// `Program::F32SpeculativePick`): the proposal's candidate ids, the drafter's weights `V` over them
/// (`DraftProposalRepr::weights`: its nucleus weights under the row's parameters, zero outside it;
/// `M_d` is their sum) and the draft token's lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JudgedProposal {
    pub ids: [u32; 16],
    pub weights: [u32; 16],
    pub lane: u32,
    pub count: u32,
}

impl JudgedProposal {
    /// **The judge of `proposal` for a row of `rows` elements under `params`**, or `None` where
    /// `SpeculativePickRepr::of_row` judges it as no proposal and answers the plain draw: scores
    /// the definition refuses, a token that is not one of its candidates, a token whose drafter
    /// weight is zero, or a token past the row.
    #[must_use]
    pub fn of(
        proposal: &tenta_device::plugin::repr::DraftProposalRepr,
        params: &tenta_device::plugin::repr::SamplingParamsRepr,
        rows: usize,
    ) -> Option<Self> {
        let count = (proposal.count as usize).min(16);
        let (weights, _) = proposal.weights(params)?;
        let lane = proposal
            .ids
            .get(..count)?
            .iter()
            .position(|id| *id == proposal.token)?;
        if *weights.get(lane)? == 0 || proposal.token as usize >= rows {
            return None;
        }
        let mut judge = Self {
            ids: [0; 16],
            weights: [0; 16],
            lane: lane as u32,
            count: count as u32,
        };
        for (at, (id, weight)) in proposal.ids.iter().zip(&weights).enumerate().take(count) {
            judge.ids[at] = *id;
            judge.weights[at] = *weight;
        }
        Some(judge)
    }
}

/// **The speculative pick's arguments** (ABI 46 group 42, `Program::F32SpeculativePick`): the
/// sampled pick's (`sampled_pick_arguments`), then the draft token's lane and the candidate count,
/// the sixteen candidate ids and their sixteen drafter weights: 192 bytes.
pub fn speculative_pick_arguments(
    selection: u64,
    logits: u64,
    rows: usize,
    record: u64,
    params: &tenta_device::plugin::repr::SamplingParamsRepr,
    judge: &JudgedProposal,
) -> Vec<(usize, u64)> {
    let pair = |low: u32, high: u32| u64::from(low) | (u64::from(high) << 32);
    let mut arguments = sampled_pick_arguments(selection, logits, rows, record, params);
    arguments.push((56, pair(judge.lane, judge.count)));
    for at in 0..8 {
        arguments.push((64 + 8 * at, pair(judge.ids[2 * at], judge.ids[2 * at + 1])));
        arguments.push((
            128 + 8 * at,
            pair(judge.weights[2 * at], judge.weights[2 * at + 1]),
        ));
    }
    arguments
}

/// One dispatch of the attention covers one token: `heads` workgroups starting at `row_base`,
/// each scanning `positions` of the cache.
#[allow(clippy::too_many_arguments)]
pub fn attention_arguments(
    output: u64,
    query: u64,
    keys: u64,
    values: u64,
    positions: usize,
    heads: usize,
    group: usize,
    cache_row: usize,
    scale: f32,
    row_base: usize,
    // when set, every row reaches only as far as its own token, so one dispatch covers a chunk
    causal: bool,
    // **This seat's row of the block table**, as `attention_sliced_arguments` takes it: the scan
    // places every read by one entry of it. A reader over a flat cache passes an identity row,
    // which names block `i` at entry `i` and therefore addresses exactly what it used to.
    block_row: crate::kernels::chunk::RowVa,
) -> Vec<(usize, u64)> {
    attention_sliced_arguments(
        output, query, keys, values, positions, heads, group, cache_row, scale, row_base, causal,
        0, 0, 0, 1, 0, block_row,
    )
}

/// The same dispatch with the cache cut into slices across workgroups.
///
/// **A continuation dispatches one workgroup to a query head**, and twenty-four of them leave two
/// thirds of this board idle. Cutting the cache into `slices` pieces multiplies the grid by that
/// number; each piece publishes the row it accumulated with its maximum and its total, and the piece
/// that finds itself last folds them. `slices` of one is the whole head and the three pointers are
/// then never read.
///
/// The counter buffer has to start at zero and is left at zero by the fold, so one allocation serves
/// every step.
#[allow(clippy::too_many_arguments)]
pub fn attention_sliced_arguments(
    output: u64,
    query: u64,
    keys: u64,
    values: u64,
    positions: usize,
    heads: usize,
    group: usize,
    cache_row: usize,
    scale: f32,
    row_base: usize,
    causal: bool,
    slice_rows: u64,
    slice_pairs: u64,
    slice_counters: u64,
    slices: usize,
    per_slice: usize,
    // **Where this seat's row of the block table begins.** The scan reads one entry per read and
    // places the read by it, so the seat never reaches the kernel as a stride — the same crossing
    // `attention_flash_wide_arguments` made for the prompt (`TF-P02-068` step two).
    block_row: crate::kernels::chunk::RowVa,
) -> Vec<(usize, u64)> {
    vec![
        (0, output),
        (8, query),
        (16, keys),
        (24, values),
        (32, positions as u64),
        (36, heads as u64),
        (40, group as u64),
        (44, cache_row as u64),
        // **The scale carries `log2 e`.** The program folds it into the query once and then works
        // in base-two units throughout, so its loop pays neither the scaling multiply nor the
        // conversion the hardware's exponential would otherwise need.
        (48, u64::from((scale * std::f32::consts::LOG2_E).to_bits())),
        (52, row_base as u64),
        (56, u64::from(causal)),
        (64, slice_rows),
        (72, slice_pairs),
        (80, slice_counters),
        (88, slices as u64),
        (92, per_slice as u64),
        // Above the row fold at ninety-six, which is why the declared kernarg segment of both wide
        // programs grew from a hundred and twelve to a hundred and twenty.
        block_row.argument(112),
    ]
}

/// The same arguments the wide attention takes, plus the length of the chunk. A tile can reach
/// past the last token there is, and the kernel needs to know where to stop reading and what not
/// to store; there is no such thing as a non-causal tile, so no flag for it.
///
/// **The scale carries `log2 e`.** The tiled program folds it into the query once and then works in
/// base-two units throughout, so its loop pays neither the scaling multiply nor the conversion the
/// hardware's exponential would otherwise need. The untiled program takes the plain scale and is
/// unaffected.
#[allow(clippy::too_many_arguments)]
pub fn attention_tiled_arguments(
    output: u64,
    query: u64,
    keys: u64,
    values: u64,
    first: usize,
    heads: usize,
    group: usize,
    cache_row: usize,
    scale: f32,
    row_base: usize,
    count: usize,
    block_row: crate::kernels::chunk::RowVa,
) -> Vec<(usize, u64)> {
    vec![
        (0, output),
        (8, query),
        (16, keys),
        (24, values),
        (32, first as u64),
        (36, heads as u64),
        (40, group as u64),
        (44, cache_row as u64),
        (48, u64::from((scale * std::f32::consts::LOG2_E).to_bits())),
        (52, row_base as u64),
        (56, 1),
        (60, count as u64),
        // **This seat's row of the block table.** The tiled prompt places every read by one entry
        // of it, the same crossing the scan and the flash kernel made; it stands at sixty-four,
        // which is where this program's arguments ended, and the declared segment grew to seventy-two.
        block_row.argument(64),
    ]
}

/// The matrix-unit prompt attention: one workgroup answers sixteen query tokens of one head, so the
/// grid is `ceil(count / 16) * heads`. `layer` is the first element of this layer's cache when the
/// pointers are not already offset, and zero when they are.
#[allow(clippy::too_many_arguments)]
pub fn attention_flash_wide_arguments(
    output: u64,
    query: u64,
    keys: u64,
    values: u64,
    first: usize,
    layer: usize,
    count: usize,
    // **Where this seat's row of the block table begins.** The program reads one entry a key tile
    // and places the tile by it, so the seat never reaches the kernel as a stride — which is what
    // lets the table be a pool rather than the identity (`TF-P02-068` step two).
    block_row: crate::kernels::chunk::RowVa,
) -> Vec<(usize, u64)> {
    vec![
        (0, output),
        (8, query),
        (16, keys),
        (24, values),
        block_row.argument(32),
        (48, first as u64),
        (52, layer as u64),
        (56, count as u64),
    ]
}

/// The cache write: one element a thread, from the single-precision chunk the projections wrote
/// into the half-precision cache the attention reads. `layer` and `first` are in elements and
/// positions of the cache the layer owns.
pub fn kv_append_arguments(
    keys: u64,
    values: u64,
    key_source: u64,
    value_source: u64,
    first: usize,
    layer: usize,
    block_row: crate::kernels::chunk::RowVa,
) -> Vec<(usize, u64)> {
    vec![
        (0, keys),
        (8, values),
        (16, key_source),
        (24, value_source),
        (32, first as u64),
        // **The layer used to be an element offset and is now the row of the block table.** Both
        // engines share this program, and since `TF-P02-054` it turns a position into an address
        // through the table and nothing else — so a caller that also shifted by the layer would
        // shift by it twice. `layer` stays in the signature and must be zero: a caller that has an
        // offset to add has not been converted, and this says so rather than adding it.
        (36, layer as u64),
        block_row.argument(40),
    ]
}

/// What the elementwise program does with its sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementwiseOp {
    /// `out = a * sigmoid(b)`, the gate the attention output passes through.
    SigmoidGate = 0,
    /// `out = a * silu(b)`, the gate the recurrence output passes through.
    SiluGate = 1,
    /// `out = softplus(a + b) * c`, the recurrence decay.
    Decay = 2,
    /// `out = a + b`.
    Add = 4,
    /// `out = a * c[0]`.
    Scale = 5,
    /// `out = (a + b) * c[0]`.
    AddScale = 6,
    /// `out = c + (a + b)`, element by element: a tensor-parallel pass's two partials summed, then
    /// the residual added to them, which is the two passes it used to take in one.
    AddAdd = 7,
    /// `out = c + (a + b)` over a compressed exchange (TF-P02-095 S19, the lossy decode mode):
    /// `a` and `b` are E4M3 codes at the element's index under one scale a sixteen elements at
    /// [`ELEMENTWISE_EXCHANGE_ARGUMENT`].
    AddAddCompressed = 8,
    /// `out = decode(a)` (ADR-0049 slice S24-9): `a`'s E4M3 code at the element's index times its
    /// sixteen's scale at [`ELEMENTWISE_EXCHANGE_ARGUMENT`] — operation 8's decoding alone, so a
    /// group past a pair decodes every card's compressed partial, its own included, and sums the
    /// rank tree over the values.
    Decode = 9,
    /// `out = bf16(a)`, two bytes a value: a partial no product mirrors, packed for the BF16
    /// exchange into the other card's slot (a pair) or the staging every peer's copy reads (a
    /// group past a pair). The BF16 sum is [`Self::AddAdd`] (and [`Self::Add`]) with its operands'
    /// forms ([`OPERAND_ROUNDED`], [`OPERAND_STORED`]).
    PackBf16 = 10,
}

/// Every source is addressed as workgroup times its own stride plus the thread, so a flat pass is
/// the case where each stride equals the width. A base belongs in the pointer the caller passes.
#[allow(clippy::too_many_arguments)]
pub fn elementwise_arguments(
    output: u64,
    a: u64,
    b: u64,
    c: u64,
    count: usize,
    op: ElementwiseOp,
    width: usize,
    strides: [usize; 4],
) -> Vec<(usize, u64)> {
    elementwise_half(output, a, b, c, count, op, width, strides, 0)
}

/// The same pass, also writing the flat half-precision form the next product reads.
#[allow(clippy::too_many_arguments)]
pub fn elementwise_half(
    output: u64,
    a: u64,
    b: u64,
    c: u64,
    count: usize,
    op: ElementwiseOp,
    width: usize,
    strides: [usize; 4],
    half_output: u64,
) -> Vec<(usize, u64)> {
    vec![
        (0, output),
        (8, a),
        (16, b),
        (24, count as u64),
        (28, op as u64),
        (32, c),
        (40, width as u64),
        (44, strides[0] as u64),
        (48, strides[1] as u64),
        (52, strides[2] as u64),
        (56, strides[3] as u64),
        (72, half_output),
    ]
}

/// The flat case: `count` elements, two hundred and fifty-six to a workgroup.
pub fn elementwise_flat(
    output: u64,
    a: u64,
    b: u64,
    c: u64,
    count: usize,
    op: ElementwiseOp,
) -> Vec<(usize, u64)> {
    elementwise_arguments(output, a, b, c, count, op, 256, [256, 256, 256, 256])
}

/// The rotary reads the row's own position from the row index and the head count.
pub fn rotary_arguments(
    values: u64,
    head_dim: usize,
    rotary_dim: usize,
    heads: usize,
    first_position: usize,
    base: f32,
) -> Vec<(usize, u64)> {
    vec![
        (0, values),
        (8, head_dim as u64),
        (12, rotary_dim as u64),
        (16, heads as u64),
        (20, first_position as u64),
        (32, u64::from(base.to_bits())),
        // the kernel doubles the pair index itself, so this is one over the rotated width
        (36, u64::from((1.0f32 / rotary_dim as f32).to_bits())),
    ]
}

/// **The interleaved multi-section rotary's arguments** ([`crate::kernels::program::Program::RotaryImrope`],
/// ADR-0065 slice S4a-2): [`rotary_arguments`] at a first position of zero, which the program does
/// not read, then where the dispatch's row zero stands in the position table (sixteen bytes a row:
/// `t`, `row`, `column`, a pad) and the three section lengths of `t`, `row` and `column`, in pairs.
pub fn rotary_imrope_arguments(
    values: u64,
    head_dim: usize,
    rotary_dim: usize,
    heads: usize,
    base: f32,
    positions: u64,
    sections: [u32; 3],
) -> Vec<(usize, u64)> {
    let mut arguments = rotary_arguments(values, head_dim, rotary_dim, heads, 0, base);
    arguments.extend([
        (0x40, positions),
        (0x48, u64::from(sections[0])),
        (0x4c, u64::from(sections[1])),
        (0x50, u64::from(sections[2])),
    ]);
    arguments
}

/// **The table rotary's arguments** ([`crate::kernels::program::Program::RotaryPairsTable`],
/// TF-P02-079 Nemotron): the rows turned in place, the head width and the rotated width, the heads
/// a row holds, the position of row zero, and where the per-pair frequency table stands — one
/// `f32` a pair, each the base raised to the pair's negative fraction over its Llama-3 divisor.
pub fn rotary_pairs_table_arguments(
    values: u64,
    head_dim: usize,
    rotary_dim: usize,
    heads: usize,
    first_position: usize,
    table: u64,
) -> Vec<(usize, u64)> {
    vec![
        (0, values),
        (8, head_dim as u64),
        (12, rotary_dim as u64),
        (16, heads as u64),
        (20, first_position as u64),
        (40, table),
    ]
}

/// **The row mean's arguments** ([`crate::kernels::program::Program::RowMean`], TF-P02-079): where
/// the mean goes, the run's first row, the row width, the rows, and one over the rows.
pub fn row_mean_arguments(
    output: u64,
    rows_va: u64,
    width: usize,
    rows: usize,
) -> Vec<(usize, u64)> {
    vec![
        (0, output),
        (8, rows_va),
        (16, width as u64),
        (20, rows as u64),
        (24, u64::from((1.0f32 / rows as f32).to_bits())),
    ]
}

/// The fused head preparation's arguments ([`crate::kernels::program::Program::HeadNormRotary`]):
/// where the normalized and turned heads go, where they are read from, the norm's weights, the
/// heads a row holds, the position of row zero, the norm's epsilon and one over the head width,
/// and the rotary's base and one over the rotated width.
#[allow(clippy::too_many_arguments)]
pub fn head_norm_rotary_arguments(
    output: u64,
    source: u64,
    weights: u64,
    heads: usize,
    first_position: usize,
    epsilon: f32,
    inverse_head: f32,
    base: f32,
    inverse_rotated: f32,
) -> Vec<(usize, u64)> {
    vec![
        (0, output),
        (8, source),
        (16, weights),
        (24, heads as u64),
        (28, first_position as u64),
        (32, u64::from(epsilon.to_bits())),
        (36, u64::from(inverse_head.to_bits())),
        (40, u64::from(base.to_bits())),
        (44, u64::from(inverse_rotated.to_bits())),
    ]
}

/// The convolution walks the whole chunk, because its window is what makes it sequential and that
/// window fits in registers.
#[allow(clippy::too_many_arguments)]
pub fn conv_arguments(
    output: u64,
    input: u64,
    window: u64,
    weight: u64,
    channels: usize,
    kernel: usize,
    tokens: usize,
    // the length normalization this pass carries: the clamp on its divisor, the scale the query
    // half folds in, and where the two normalized halves end in workgroups
    epsilon: f32,
    query_scale: f32,
    query_heads: usize,
    normalized_heads: usize,
) -> Vec<(usize, u64)> {
    vec![
        (0, output),
        (8, input),
        (16, window),
        (24, channels as u64),
        (28, kernel as u64),
        (32, weight),
        (40, tokens as u64),
        (44, u64::from(epsilon.to_bits())),
        (48, u64::from(query_scale.to_bits())),
        (52, query_heads as u64),
        (56, normalized_heads as u64),
    ]
}

#[allow(clippy::too_many_arguments)]
pub fn delta_arguments(
    output: u64,
    state: u64,
    query: u64,
    width: usize,
    key: u64,
    value: u64,
    gate: u64,
    beta: u64,
    key_heads: usize,
    tokens: usize,
    source_stride: usize,
    output_stride: usize,
    coefficient_stride: usize,
    // the output normalization this pass carries, if the caller wants one: epsilon, one over the
    // width, the weight it multiplies by, the gate over it, and where the half-precision form goes
    epsilon: f32,
    inverse_width: f32,
    weight: u64,
    gate_stream: u64,
    half_output: u64,
    // the two per-head coefficient vectors, when this pass is to form its own decay and write
    // strength rather than be handed them
    dt_bias: u64,
    ssm_a: u64,
) -> Vec<(usize, u64)> {
    vec![
        (0, output),
        (8, state),
        (16, query),
        (24, width as u64),
        (32, key),
        (40, value),
        (48, gate),
        (56, beta),
        (64, key_heads as u64),
        (68, tokens as u64),
        (72, source_stride as u64),
        (76, output_stride as u64),
        (80, coefficient_stride as u64),
        (88, u64::from(epsilon.to_bits())),
        (92, u64::from(inverse_width.to_bits())),
        (96, weight),
        (104, gate_stream),
        (112, half_output),
        (120, dt_bias),
        (128, ssm_a),
    ]
}

/// **Where the delta rule reads its convolution and tile words** (TF-P02-095 S22, `kernel-forge`
/// `recurrence::CONV_ARGUMENT`): the seat's window, the shadow's with the flag, the weights and
/// the tile, eight bytes each; zero for the plain walk.
pub const DELTA_CONV_ARGUMENT: usize = 160;

/// Where `RmsRow` reads whether to MXFP4-quantize the half form it writes (TF-P02-095 S17,
/// `kernel-forge` `norm_row::MX_ARGUMENT`); zero writes the plain half form.
pub const NORM_MX_ARGUMENT: usize = 0x68;
/// The value of [`NORM_MX_ARGUMENT`] that asks the normalization for the per-token E4M3 half form of
/// the `decode-activation` FP8 option (TF-P02-104, S2-1): `kernel-forge`'s `norm_row::FP8_MODE`.
pub const NORM_FP8_MODE: u64 = 2;
/// **The codes form of the folded E4M3 quantization** (TF-P02-104 S2-2b, `kernel-forge`'s
/// `norm_row::FP8_CODES_MODE`): the plain half form, then the row's E4M3 codes into the narrow W4A8
/// products' tile at [`NORM_FP8_CODES_ARGUMENT`] and its scale at [`NORM_FP8_SCALES_ARGUMENT`].
pub const NORM_FP8_CODES_MODE: u64 = 3;
/// The codes form with the MXFP4 half form in place of the plain one (`norm_row::FP8_CODES_MX_MODE`).
pub const NORM_FP8_CODES_MX_MODE: u64 = 4;
pub const NORM_FP8_CODES_ARGUMENT: usize = 0x70;
pub const NORM_FP8_SCALES_ARGUMENT: usize = 0x78;
/// Where `SiluHalfFlatFp8` reads the address of the row's maximum and closing-counter words, and its
/// workgroup count (`kernel-forge` `activation::FP8_TAIL_ARGUMENT`, `FP8_GROUPS_ARGUMENT`).
pub const SILU_FP8_TAIL_ARGUMENT: usize = 40;
pub const SILU_FP8_GROUPS_ARGUMENT: usize = 48;
/// Where the folded gated activation's codes form reads its E4M3 tile and scale (TF-P02-104 S2-2b,
/// `kernel-forge`'s `activation::FP8_CODES_ARGUMENT`); zero rounds the halves in place.
pub const SILU_FP8_CODES_ARGUMENT: usize = 0x38;
pub const SILU_FP8_SCALES_ARGUMENT: usize = 0x40;
/// Group segment of `SiluHalfFlatFp8`: eight waves' maxima and the closing flag.
pub const SILU_FP8_GROUP_SEGMENT: usize = 64;

/// The argument block both normalization programs read.
/// `source_stride` of zero means the rows are contiguous; anything else is the stride of a source
/// whose rows are interleaved with something, as an attention query is with its gate.
#[allow(clippy::too_many_arguments)]
pub fn norm_arguments(
    output: u64,
    input: u64,
    weight: u64,
    width: usize,
    epsilon: f32,
    inverse_width: f32,
    source_stride: usize,
    source_base: usize,
    group: usize,
    group_stride: usize,
    // the half-precision copy the matrix products read, or zero when nothing wants one
    half_output: u64,
    // the gate this normalization is multiplied by, through its own logistic, or zero
    gate: u64,
) -> Vec<(usize, u64)> {
    vec![
        (0, output),
        (8, input),
        (16, weight),
        (24, width as u64),
        (32, u64::from(epsilon.to_bits())),
        (36, u64::from(inverse_width.to_bits())),
        (40, source_stride as u64),
        (44, source_base as u64),
        (48, group as u64),
        (52, group_stride as u64),
        (56, half_output),
        (64, gate),
    ]
}

/// The same block, with the half form going to the lane-major tile a batched step's products read
/// — `reference_half_activation_tile`, `columns` wide — rather than to a flat row. `rows` is how
/// many of this dispatch's rows make one token of the tile: one for a hidden-width normalization,
/// a head count for a per-head one. Only the plain, ungrouped form has a tile; a grouped row's
/// token is not its workgroup index.
pub fn norm_tile_arguments(
    arguments: Vec<(usize, u64)>,
    columns: usize,
    rows: usize,
) -> Vec<(usize, u64)> {
    debug_assert!(
        arguments
            .iter()
            .all(|(offset, value)| !matches!(offset, 40 | 48) || *value == 0),
        "a grouped normalization has no tile"
    );
    let mut arguments = arguments;
    arguments.push((72, columns as u64));
    arguments.push((76, rows as u64));
    arguments
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_argument_writes_preserve_slice_shift_and_mode() {
        for width in [512, 2048] {
            for flat in [false, true] {
                let mut block = [0u8; 64];
                for (offset, value) in gelu_half_arguments(1, 2, 3, width, flat) {
                    block[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
                }
                assert_eq!(
                    u32::from_le_bytes(block[44..48].try_into().expect("count")),
                    width as u32
                );
                assert_eq!(
                    u32::from_le_bytes(block[48..52].try_into().expect("shift")),
                    width_slice_shift(width)
                );
                assert_eq!(
                    u32::from_le_bytes(block[52..56].try_into().expect("mode")),
                    u32::from(!flat)
                );
            }
        }
    }

    /// **The activation conversions cut any width of whole 128-column steps into the tile the
    /// products read** (TF-P02-079, MLX serving): a token group is sixteen rows of `columns`
    /// halves, so 384 and 896 — three and seven steps, one slice each — take 12,288 and 28,672
    /// bytes a group, and a multiple of 256 takes what it always took. The slices still multiply
    /// back to the whole width.
    ///
    /// **Mutation caught:** the group stride written as `columns / 256 * 8192` again (384 would
    /// read 8,192, 896 24,576), or a slice count that does not divide the steps.
    #[test]
    fn the_conversions_take_every_width_of_whole_steps() {
        for (columns, slices, group) in [
            (384_usize, 1_u32, 12_288_u64),
            (896, 1, 28_672),
            (1_024, 8, 32_768),
            (3_072, 8, 98_304),
            (5_120, 8, 163_840),
        ] {
            let half = half_arguments(1, 2, columns);
            let silu = silu_half_arguments(1, 2, 3, columns);
            let at = |arguments: &[(usize, u64)], offset: usize| {
                arguments
                    .iter()
                    .find(|(at, _)| *at == offset)
                    .map(|(_, value)| *value)
                    .expect("written")
            };
            assert_eq!(at(&half, 24), group, "{columns}");
            assert_eq!(at(&silu, 40), group, "{columns}");
            assert_eq!(1 << at(&half, 28), u64::from(slices), "{columns}");
            assert_eq!(at(&half, 20) << at(&half, 28), (columns / 128) as u64);
            assert_eq!(at(&silu, 36) << at(&silu, 48), (columns / 128) as u64);
            assert_eq!(sliced_workgroups(columns, 32), 2 * slices);
        }
    }

    /// **A walk the tables cannot hold is refused, and a walk of nothing is refused too.**
    ///
    /// The kernel's group tables have `SAMPLING_MAX_WALK` rows. A plan asking for more would have
    /// the later passes write past the last row and into the counts of the first, which is a wrong
    /// token rather than a slower one — so the refusal is here, at the only place a plan is built,
    /// and not left to the caller to remember.
    /// **The merged synchronisation is the stronger of the two rules it replaced, in every case.**
    ///
    /// `TF-P02-055` step five merged two submission loops that differed in three semantic places,
    /// not one: the acquire scope of a dispatch whose plan needed no barrier, the release scope
    /// under a probe, and the condition for dropping the barrier bit. The round claimed "the
    /// stronger of every difference"; a critic built this table and found one row where it was
    /// **weaker** — the dense engine's first packet kept its barrier under the unordering probe and
    /// the merged rule dropped it.
    ///
    /// So the claim is a test now. `strength` orders the scopes by how much they
    /// synchronise, and every case of both pre-merge rules is walked against the merged one: a packet that
    /// waits is the stronger of the two, and one beside others acquires nothing, the mixed engine's rule (the dense
    /// engine's agent-scope acquire there broke a running neighbour's lines, [`super::super::fences`]).
    #[test]
    fn the_merged_synchronisation_is_the_stronger_of_what_it_replaced() {
        const fn strength(scope: FenceScope) -> u8 {
            match scope {
                FenceScope::None => 0,
                FenceScope::Agent => 1,
                FenceScope::System => 2,
            }
        }

        // The two rules as they stood before the merge, transcribed from `c402d9e^`.
        fn dense_before(
            index: usize,
            last: bool,
            barrier: bool,
            probes: (bool, bool, bool),
        ) -> (FenceScope, FenceScope, bool) {
            let (relaxed, unordered, released) = probes;
            let widened = false;
            (
                if index == 0 || widened {
                    FenceScope::System
                } else if relaxed {
                    FenceScope::None
                } else {
                    FenceScope::Agent
                },
                if last {
                    FenceScope::System
                } else if released {
                    FenceScope::None
                } else {
                    FenceScope::Agent
                },
                !(!barrier || (unordered && index > 0)),
            )
        }
        fn mixed_before(
            index: usize,
            last: bool,
            barrier: bool,
            unordered: bool,
        ) -> (FenceScope, FenceScope, bool) {
            (
                if index == 0 {
                    FenceScope::System
                } else if barrier {
                    FenceScope::Agent
                } else {
                    FenceScope::None
                },
                if last {
                    FenceScope::System
                } else {
                    FenceScope::Agent
                },
                !(!last && (unordered || !barrier)),
            )
        }

        let mut checked = 0_usize;
        for index in 0..3_usize {
            for last in [false, true] {
                for barrier in [false, true] {
                    for unordered in [false, true] {
                        // The dense engine's arm: its own probes, no `free` list.
                        let probes = SubmitProbes {
                            unordered,
                            ..SubmitProbes::default()
                        };
                        let mut merged = [DispatchRunner::synchronisation(
                            probes, index, last, barrier, false, false,
                        )];
                        let beside = !merged[0].waits;
                        if !beside {
                            Fences::default().orders(&mut merged, |_| None);
                        }
                        let [merged] = merged;
                        for before in [
                            dense_before(index, last, barrier, (false, unordered, false)),
                            mixed_before(index, last, barrier, unordered),
                        ] {
                            assert!(
                                beside || strength(merged.acquire) >= strength(before.0),
                                "acquire weaker at index {index} last={last} barrier={barrier} unordered={unordered}"
                            );
                            assert!(
                                strength(merged.release) >= strength(before.1),
                                "release weaker at index {index} last={last} barrier={barrier} unordered={unordered}"
                            );
                            assert!(
                                merged.waits || !before.2,
                                "the barrier is dropped where it was kept, at index {index} last={last} barrier={barrier} unordered={unordered}"
                            );
                            assert!(!beside || merged.acquire == FenceScope::None);
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(
            checked, 48,
            "the table stopped covering what it was written for"
        );
    }

    #[test]
    fn a_walk_the_tables_cannot_hold_is_refused_and_not_truncated() {
        for walk in [0, SAMPLING_MAX_WALK + 1, u32::MAX] {
            assert!(
                sampling_plan(1, 2, 3, 4, 32_128, walk, 0.7, 0.9, 7, 0).is_err(),
                "a walk of {walk} was accepted"
            );
        }
        for walk in 1..=SAMPLING_MAX_WALK {
            let plan = sampling_plan(1, 2, 3, 4, 32_128, walk, 0.7, 0.9, 7, 0)
                .expect("a walk the tables hold is a plan");
            assert_eq!(plan.len() as u32, walk + 3, "walk {walk}");
        }
        assert!(
            sampling_plan(1, 2, 3, 4, 0, 1, 0.7, 0.9, 7, 0).is_err(),
            "a row of no logits has no token to draw"
        );
    }

    /// **Every run covers the row, and every run is a whole number of granules.**
    ///
    /// The kernel's loops take four elements a thread and never mask: what a run reaches past the
    /// vocabulary is padding the first pass writes. Both halves of that have to hold — a run short
    /// of the row would leave logits unread, and a run that is not a whole granule would leave the
    /// last pass half-outside its own loop bound.
    #[test]
    fn every_workgroups_run_covers_the_row_and_is_a_whole_number_of_granules() {
        for vocabulary in [
            1_usize, 2, 255, 256, 1_024, 1_025, 32_000, 32_128, 65_536, 248_320, 1_000_003,
        ] {
            let run = sampling_elements_per_workgroup(vocabulary);
            assert_eq!(run % SAMPLING_GRANULE, 0, "vocabulary {vocabulary}");
            assert!(run > 0, "vocabulary {vocabulary}");
            assert!(
                run * (SAMPLING_WORKGROUPS as usize) >= vocabulary,
                "vocabulary {vocabulary}: {run} a workgroup leaves the row short"
            );
            assert_eq!(
                sampling_scaled_elements(vocabulary),
                run * SAMPLING_WORKGROUPS as usize
            );
            // And not wastefully long: one granule less would not cover the row.
            assert!(
                run == SAMPLING_GRANULE
                    || (run - SAMPLING_GRANULE) * (SAMPLING_WORKGROUPS as usize) < vocabulary,
                "vocabulary {vocabulary}: {run} a workgroup is a granule wider than it needs"
            );
        }
    }

    /// **Every word a pass writes is inside the block the kernel fetches.**
    ///
    /// The program reads its arguments with one `s_load_dwordx16` and one `s_load_dwordx4`, which
    /// is eighty bytes, and `NucleusSamplingKernelIr::V1` declares that number to the descriptor. A
    /// word written past it is a word the card never fetches, so the kernel would run on whatever
    /// the arena held last.
    #[test]
    fn the_argument_block_stays_inside_what_the_kernel_fetches() {
        let plan = sampling_plan(1, 2, 3, 4, 248_320, 2, 0.7, 0.9, 7, 0).expect("a plan");
        for dispatch in &plan {
            for (offset, _) in &dispatch.arguments {
                assert!(
                    offset + 8 <= 80,
                    "an argument at {offset} reaches past the eighty bytes the kernel fetches"
                );
                assert_eq!(offset % 8, 0, "an argument at {offset} is not aligned");
            }
        }
    }

    /// **The plan is the passes in the order the algorithm runs, and the walk is numbered.**
    ///
    /// Everything but the pass word is the same in every dispatch: the same row, the same scratch,
    /// the same temperature, the same seed. What separates them is one word, and a plan that
    /// repeated a walk index or lost the order would run the descending walk over the same
    /// threshold twice and answer a token from a group it had already admitted.
    #[test]
    fn a_plan_is_the_passes_in_the_order_the_algorithm_runs() {
        let walk_limit = 3_u32;
        let plan = sampling_plan(1, 2, 3, 4, 248_320, walk_limit, 0.7, 0.9, 7, 0).expect("a plan");
        let word = |dispatch: &Dispatch, offset: usize| {
            dispatch
                .arguments
                .iter()
                .find(|(at, _)| *at == offset)
                .map(|(_, value)| *value)
                .expect("the argument is written")
        };
        let passes: Vec<(u32, u32)> = plan
            .iter()
            .map(|dispatch| {
                let packed = word(dispatch, 40);
                (
                    (packed & 0xffff_ffff) as u32,
                    (packed >> 32) as u32 & 0xffff,
                )
            })
            .collect();
        assert_eq!(
            passes,
            vec![
                (SAMPLING_PASS_SCALE, 0),
                (SAMPLING_PASS_TOTAL, 0),
                (SAMPLING_PASS_WALK, 0),
                (SAMPLING_PASS_WALK, 1),
                (SAMPLING_PASS_WALK, 2),
                (SAMPLING_PASS_RESOLVE, 0),
            ]
        );
        for dispatch in &plan {
            assert_eq!(word(dispatch, 40) >> 48, u64::from(walk_limit));
            assert_eq!(dispatch.workgroups, SAMPLING_WORKGROUPS);
            assert_eq!(dispatch.program, Program::NucleusSampling);
            // **Every one of them waits.** Every pass reads what the pass before it wrote, and a
            // barrier dropped here is the wrong-answer probe and not an optimization.
            assert!(dispatch.barrier);
            assert_eq!(word(dispatch, 0), 1);
            assert_eq!(word(dispatch, 64), 7);
        }
        // A mass of one narrows nothing, and the flag says so rather than the kernel comparing.
        let identity = sampling_plan(1, 2, 3, 4, 248_320, 1, 0.7, 1.0, 7, 0).expect("a plan");
        assert_eq!(word(&identity[0], 48) >> 32, 0);
        assert_eq!(word(&plan[0], 48) >> 32, 1);
    }

    fn operations_without_a_comparison(example: &str) -> Vec<String> {
        let condensed: String = example
            .chars()
            .filter(|character| !character.is_whitespace())
            .collect();
        Program::ALL
            .iter()
            .filter(|op| !super::COMPARED_ELSEWHERE.contains(&op.name().as_str()))
            .filter(|op| !condensed.contains(&format!("compare(Program::{},", op.name())))
            .map(|op| op.name())
            .collect()
    }

    #[test]
    fn every_operation_has_a_comparison_in_the_conformance_example() {
        let example = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/examples/qwen38-ops.rs"
        ))
        .expect("the conformance example is readable");
        let missing = operations_without_a_comparison(&example);
        assert!(
            missing.is_empty(),
            "nothing in qwen38-ops compares these operations against a reference: {missing:?}"
        );
    }

    /// Every name in [`COMPARED_ELSEWHERE`] is a program, so the debt cannot outlive its subject.
    #[test]
    fn the_uncompared_list_names_programs_that_exist() {
        for name in super::COMPARED_ELSEWHERE {
            assert!(
                Program::ALL.iter().any(|op| op.name() == name),
                "{name} is excused from the conformance example and is not a program"
            );
        }
    }

    #[test]
    fn a_longer_variants_comparison_does_not_cover_the_variant_it_is_prefixed_by() {
        let example = "compare(Program::HalfFlat, \"half_flat\", &native, &expected, 0.0)?;";
        let missing = operations_without_a_comparison(example);
        assert!(
            missing.contains(&"PrefillHalf".to_owned()),
            "a prefix of a longer variant is not covered by it"
        );
        assert!(
            !missing.contains(&"HalfFlat".to_owned()),
            "the variant the file does compare is covered"
        );
    }

    /// The cache row is a width a batched append program was generated for: a thousand and
    /// twenty-four, five hundred and twelve since the Llama encoders (TF-P02-079 Nemotron), or two
    /// thousand and forty-eight since the routed engine (ADR-0066). A
    /// model declaring anything else would have its cache written at the wrong offsets with nothing
    /// said, so the mismatch is refused before a dispatch rather than left to a comment.
    #[test]
    fn a_cache_row_the_append_was_not_generated_for_is_refused() {
        assert_eq!(caller_cache_row(8, 128), Ok(KV_APPEND_CACHE_ROW));
        assert_eq!(caller_cache_row(8, 64), Ok(KV_APPEND_512_CACHE_ROW));
        assert_eq!(caller_cache_row(16, 128), Ok(KV_APPEND_2048_CACHE_ROW));
        let refused = caller_cache_row(8, 96).expect_err("a row no append was generated for");
        assert!(refused.contains(&format!("{KV_APPEND_CACHE_ROW}")));
        assert!(refused.contains("768"));
        assert!(caller_cache_row(4, 64).is_err());
    }

    /// The shift the products apply has to be the shift of the group they are grouped by, or a
    /// resident row lands in the wrong group with nothing said.
    #[test]
    fn the_resident_row_shift_is_the_shift_of_the_group() {
        assert_eq!(1usize << RESIDENT_ROW_SHIFT, RESIDENT_ROW_GROUP);
        assert!(RESIDENT_ROW_GROUP.is_power_of_two());
    }

    /// Each matrix product's token tile is a whole number of the sixteen-token groups its
    /// activation tile is packed in, and a power of two, because the program derives it by a shift.
    #[test]
    fn every_token_tile_is_a_shift_of_whole_sixteen_token_groups() {
        for tile in [
            GEMM_Q4_TOKENS_PER_TILE,
            GEMM_Q6_TOKENS_PER_TILE,
            GEMM_Q8_TOKENS_PER_TILE,
        ] {
            assert!(tile.is_power_of_two(), "{tile} is derived by a shift");
            assert_eq!(tile % 16, 0, "{tile} is whole sixteen-token groups");
        }
    }

    /// **Only the changed argument blocks are written, whole, and adjacent ones joined** — the
    /// rule `submit` writes the arena by (TF-P02-079 review M1). A block the host copy does not
    /// cover is written; an unchanged one is not.
    ///
    /// **Mutation.** Compare a block's first byte only, or skip the uncovered tail: a span is
    /// missing and this fails.
    #[test]
    fn only_changed_argument_blocks_are_written() {
        let written = [1u8, 1, 2, 2, 3, 3];
        let same = [1u8, 1, 2, 2, 3, 3];
        assert!(super::changed_block_spans(&written, &same, 2).is_empty());
        let middle = [1u8, 1, 2, 9, 3, 3];
        assert_eq!(super::changed_block_spans(&written, &middle, 2), vec![2..4]);
        let two = [9u8, 1, 9, 2, 3, 3, 4, 4];
        assert_eq!(
            super::changed_block_spans(&written, &two, 2),
            vec![0..4, 6..8]
        );
        assert_eq!(super::changed_block_spans(&[], &same, 2), vec![0..6]);
    }

    /// **After any sequence of submissions the arena holds exactly what the last one assembled**
    /// (TF-P02-079 second review, MEDIUM-2): `write_changed_blocks` over a fake arena, for plans
    /// that change one block, several adjacent ones, a run at the end, and that grow and shrink.
    /// A block a plan does not use keeps what it held, and is never read by that plan.
    ///
    /// **Mutation.** Write only the first block of a changed span, update the host copy before the
    /// write, or skip a span: the arena differs from a plan's blocks and this fails.
    #[test]
    fn the_arena_holds_exactly_the_last_plans_blocks() {
        let block = 4usize;
        let mut arena = [0u8; 64];
        let mut written = Vec::new();
        let plans: [&[u8]; 6] = [
            &[1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            &[1, 1, 1, 1, 9, 9, 9, 9, 8, 8, 8, 8],
            &[1, 1, 1, 1, 9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6],
            &[5, 1, 1, 1, 9, 9, 9, 9],
            &[5, 1, 1, 1, 9, 9, 9, 9, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
            &[
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ],
        ];
        for plan in plans {
            super::write_changed_blocks(&mut written, plan, block, |at, bytes| {
                arena[at..at + bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .expect("the writes");
            assert_eq!(&arena[..plan.len()], plan, "the arena after a plan");
            assert_eq!(&written[..plan.len()], plan, "the host copy after a plan");
        }
        // a write that fails leaves the host copy claiming nothing it did not write
        let mut fresh = Vec::new();
        let refused = super::write_changed_blocks(&mut fresh, &[1, 2, 3, 4], block, |_, _| {
            Err(std::io::Error::other("the bus"))
        });
        assert!(refused.is_err());
        assert!(
            fresh.is_empty(),
            "the host copy recorded a block the arena never got"
        );
    }
}

#[cfg(test)]
mod behind_tests {
    //! The block range a commit replay left behind keeps (TF-P02-095 S19, S20 review M1).
    use super::*;

    /// A plan whose argument blocks reach the arena's last [`BEHIND_BLOCKS`] waits for the replay;
    /// one that stops short of them does not.
    #[test]
    fn a_plan_reaching_the_replays_blocks_waits_for_it() {
        let first = MAX_DISPATCHES - BEHIND_BLOCKS;
        assert!(!behind_blocks_reached(0, 1));
        assert!(!behind_blocks_reached(0, first));
        assert!(behind_blocks_reached(0, first + 1));
        assert!(!behind_blocks_reached(first - 10, 10));
        assert!(behind_blocks_reached(first - 10, 11));
        assert!(behind_blocks_reached(first, 1));
        assert!(behind_blocks_reached(MAX_DISPATCHES - 1, 1));
        assert!(behind_blocks_reached(usize::MAX, 1));
    }
}
