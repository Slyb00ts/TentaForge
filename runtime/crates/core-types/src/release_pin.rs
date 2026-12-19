// =============================================================================
// File: release_pin.rs
// Description: The catalogued releases' pins (ADR-0070): each served file's exact length, SHA-256 and tensor count, its
//              record label, family, source lineage and converter recipe, for downloads, converters and test goldens.
// Example: let bytes = tenta_core_types::releases::BIELIK_7B_Q4_K_M.file_len();
// =============================================================================

//! A release pin is **what a download, a conversion and a golden test check a file against**, and nothing else: since
//! ADR-0070 admission recognises a file by its own metadata, whatever its bytes, and compares no pin. A pin is the
//! catalogue's (`tenta-catalog` points at it for every entry it downloads) and the converters' (a conversion writes the
//! pin's exact bytes or says it did not); a test names a file and checks its golden against the pin.
//!
//! It sits in this leaf crate because the catalogue, the converters in `tenta-serving` and the tests of several crates
//! all read the same numbers, and none of them should have to reach another to learn them. A file's numbers (rotary
//! base, epsilon, end tokens) are read from the file and never written here.

const BIELIK_SHA256: [u8; 32] =
    hex_digest(b"c16841621efe93c7c8ebf1b374709a96276f3741e649f83ed90131a7b5ad23a8");
const BIELIK_7B_SHA256: [u8; 32] =
    hex_digest(b"0c1475426645924970b9ed1383df1ce89c47b991e7b78ce9a12d3fde94455b16");
const QWEN_SHA256: [u8; 32] =
    hex_digest(b"d627e7e4abeac0ddefe92278bc2c37103116ac03e271ce0d44cb7763ded63b3a");
/// **The converted Quark MXFP4 file**: length and SHA-256 of what `convert_quark_mxfp4` writes
/// from the pinned sources below.
const QWEN_38_27B_MXFP4: (u64, [u8; 32]) = (
    18_043_403_968,
    hex_digest(b"7446d05a736c74692b02060d53b6422478b63e63a4acba87512b4776c2ff584a"),
);

/// **The published GGUF of the same Quark export**, the one file a download takes for the converted
/// file above. It holds the 851 text tensors under llama.cpp's own conversion of the release (and
/// the multi-token-prediction block 64, which the served file does not carry): 845 are the served
/// file's bytes, six `ssm_a` vectors differ in one element's last bit because llama.cpp computes
/// `-exp(A_log)` in single precision, and its metadata words three entries differently. The
/// rebuild (`tenta_serving::convert::convert_fetched`) undoes exactly those and the result is the
/// identity above or nothing.
const QWEN_38_27B_MXFP4_PUBLISHED: PublishedRebuild = PublishedRebuild {
    repository: "magiccodingman/Qwen3.8-27B-MXFP4-MagicQuant-GGUF",
    revision: "3ae9728099cc03206096d3ffeeb05e8d24b5f62c",
    files: &[PinnedSourceFile {
        path: "Qwen3.8-27B-Quark-AWQ-MXFP4-native.gguf",
        bytes: 18_892_854_880,
        sha256: hex_digest(b"1a37c48570811215fa1a9d2a493211293ca375d17287771e85d28642946e88fc"),
    }],
};

/// **The Quark export and the `Q4_K_M` GGUF whose metadata and tokenizer it keeps** (TF-P02-095).
/// The donor is the frozen `Qwen3827BQ4Km` file itself; its tokenizer, merges and chat template
/// are the export's own, which the conversion checks.
const QWEN_38_27B_MXFP4_LINEAGE: WeightLineage = WeightLineage {
    repository: "amd/Qwen3.8-27B-Quark-AWQ-MXFP4 (weights); qwen38-27b-Q4_K_M.gguf (metadata, tokenizer)",
    revision: "5233554c5fa56afda40150556b95573c2d7d29c0",
    files: &[
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 19_798_196_184,
            sha256: hex_digest(b"be1d745bc7312fdf1486059ec57cdeb514cc4d1aa06528c6677a0ebc0a0e1272"),
        },
        PinnedSourceFile {
            path: "config.json",
            bytes: 10_905,
            sha256: hex_digest(b"4a139d3e01df039e17b4c8b8362f7944674d76051a8cd96f213c6bc332d69f55"),
        },
        PinnedSourceFile {
            path: "tokenizer.json",
            bytes: 12_809_320,
            sha256: hex_digest(b"0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"),
        },
        PinnedSourceFile {
            path: "chat_template.jinja",
            bytes: 8_952,
            sha256: hex_digest(b"c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"),
        },
        // the frozen `Q4_K_M` file, read for its metadata entries and tensor directory only
        PinnedSourceFile {
            path: "qwen38-27b-Q4_K_M.gguf",
            bytes: 18_973_870_432,
            sha256: QWEN_38_27B_SHA256,
        },
    ],
    transformation: WeightTransformation::QuarkMxfp4Exact,
    quality: WeightQualityProfile {
        evaluation: "real prompts and greedy agreement with the CPU reference",
        rule: "every weight exact; W4A4 activations as the export declares",
        measured_worst: 1.0,
        evidence: "evidence/TF-P02-095/mxfp4/README.md",
    },
};

/// **The converted compressed-tensors NVFP4 file**: length and SHA-256 of what
/// `convert_compressed_nvfp4` writes from the pinned sources below (TF-P02-139).
const QWEN_38_27B_NVFP4: (u64, [u8; 32]) = (
    21_662_813_728,
    hex_digest(b"9e6bd447e3ce756a1b21284acb18c2dbba676c07fe6410516db3d38859d50c44"),
);

/// **Unsloth's NVFP4 export of Qwen 3.8 27B and the `Q4_K_M` GGUF whose metadata and tokenizer it
/// keeps** (TF-P02-139): a compressed-tensors `mixed-precision` release, every feed-forward matrix
/// of layers 0-55 NVFP4 and the attention, recurrence projections, the last eight layers'
/// feed-forward and the head E4M3 under a channel scale, carried as released (owner decision of
/// 2026-11-13). Its shard index and both members are
/// pinned; the vocabulary and merges are checked equal to the donor's, the chat template is the
/// release's own.
const QWEN_38_27B_NVFP4_LINEAGE: WeightLineage = WeightLineage {
    repository: "unsloth/Qwen3.8-27B-NVFP4 (weights, chat template); qwen38-27b-Q4_K_M.gguf (metadata, tokenizer)",
    revision: "f0b7c9e722f5565102fff8481c99e4d86ae099c7",
    files: &[
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 22_568_192_096,
            sha256: hex_digest(b"c473512c70eace07e2256fe9fd76596ac03e3295bee7d54cfb72676416afcc05"),
        },
        PinnedSourceFile {
            path: "model_mtp.safetensors",
            bytes: 849_400_392,
            sha256: hex_digest(b"1d8268aa85ace093a561e3e7b63b9d390dac1cd55a90cd55b5ec509c3c9da9fe"),
        },
        PinnedSourceFile {
            path: "model.safetensors.index.json",
            bytes: 164_371,
            sha256: hex_digest(b"429430e1b9e65b2cb98eff8cd10a06e70a09cee89c48487a3914684aeb6df57f"),
        },
        PinnedSourceFile {
            path: "config.json",
            bytes: 22_564,
            sha256: hex_digest(b"1b3c71868d1299e52df6fc907deb202d5132b1ef0f72aae0ef6d15185dd53a5c"),
        },
        PinnedSourceFile {
            path: "tokenizer.json",
            bytes: 19_989_325,
            sha256: hex_digest(b"06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"),
        },
        PinnedSourceFile {
            path: "chat_template.jinja",
            bytes: 9_993,
            sha256: hex_digest(b"12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce"),
        },
        // the frozen `Q4_K_M` file, read for its metadata entries and tensor directory only
        PinnedSourceFile {
            path: "qwen38-27b-Q4_K_M.gguf",
            bytes: 18_973_870_432,
            sha256: QWEN_38_27B_SHA256,
        },
    ],
    transformation: WeightTransformation::CompressedNvfp4,
    quality: WeightQualityProfile {
        evaluation: "dequantized values against the BF16 base model Qwen/Qwen3.8-27B",
        rule: "every NVFP4 code and block scale, FP8 E4M3 code and BF16 channel scale and BF16 value as released; the NVFP4 tensor scales 1/global rounded once to f32",
        // the largest relative RMS error of a plane against the release's own values: an NVFP4
        // plane's, from its tensor scale held as `1 / global` (layers 0, 3 and 55, 2026-11-12)
        measured_worst: 4.2e-8,
        evidence: "evidence/TF-P02-139/qwen38-27b-safetensors-sources-20261112.md",
    },
};

/// `lmstudio-community/Qwen3.8-27B-GGUF`, `Qwen3.8-27B-Q4_K_M.gguf` (the Hugging Face LFS object id).
const QWEN_38_27B_STOCK_SHA256: [u8; 32] =
    hex_digest(b"e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520");
const QWEN_38_27B_SHA256: [u8; 32] =
    hex_digest(b"31629f53165ab6a7dad8c9847dcfd1fdf55829dac1e6e748f4a68581b0033d34");
/// `jinaai/jina-embeddings-v5-text-small-retrieval-GGUF` at revision
/// `78b0ebcb4c870fdfef409e578b65288b49a4fa90`, file `v5-small-retrieval-Q5_K_M.gguf` (TF-P02-079).
const JINA_V5_SMALL_SHA256: [u8; 32] =
    hex_digest(b"a0780ce70c26a89122ab2dd1e65f5a0cb4180f6654de1878f89b0a97420b1138");
/// `Mungert/Qwen3-Reranker-0.6B-GGUF` at revision `041387f8ed7ead711b9496b153b682c5b2f5d158`, file
/// `Qwen3-Reranker-0.6B-q5_k_m.gguf` (TF-P02-079).
const QWEN3_RERANKER_SHA256: [u8; 32] =
    hex_digest(b"176f8665e460ffd1d1c6a24c48a8e795441eb7b9df0849d5730bc89a55d61065");

/// The converted `Q8_0` files' identities (TF-P02-079 slice 4). Each is a pure function of its
/// pinned source files and the converter version: converting again gives these bytes. The Jina
/// embedding files were converted again on 2026-12-04 to declare llama.cpp's `qwen3.pooling_type` 3
/// (ADR-0070), their tensor data byte for byte the earlier conversion's.
const JINA_V5_SMALL_RETRIEVAL_Q8_LEN: u64 = 639_447_712;
const JINA_V5_SMALL_RETRIEVAL_Q8_SHA256: [u8; 32] =
    hex_digest(b"d1d8e0fda69b9e188ba3486947f3582a7bf43125ee17c47f9b64bc8ccb8d46c9");
const QWEN3_RERANKER_06B_Q8_LEN: u64 = 639_150_848;
const QWEN3_RERANKER_06B_Q8_SHA256: [u8; 32] =
    hex_digest(b"860503d9e52c2c661fc66a42e9f7c07d23bcced4ae7b9e6755eeae632da0815b");

/// **One file of a pinned safetensors release**: its path in the repository, its length and its
/// SHA-256. A source directory either holds exactly these bytes or is not this release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedSourceFile {
    pub path: &'static str,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

/// **What was done to a model's weights on their way to the served file.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightTransformation {
    /// Weight matrices stored in 16-bit floats become `Q8_0`; existing `Q8_0` matrices stay exact.
    /// Norms are widened to `f32` exactly. Converter version 1.
    Q8_0FromSixteenBit,
    /// **Nothing lossy in the weights** (ADR-0016 amendment of 2026-10-16, TF-P02-095): AMD's Quark
    /// W4A4 export — every decoder matrix's E2M1 codes and E8M0 scales carried unchanged into
    /// ggml `MXFP4` blocks, the recurrent value heads moved to the tiled order, the BF16 embedding
    /// and head kept as stored, the norms widened to `f32` (plus one where llama.cpp's `qwen35`
    /// converter adds it). The activations are quantized MXFP4 at run time, as the export declares.
    QuarkMxfp4Exact,
    /// **Nothing lossy** (ADR-0016 amendment of 2026-10-07, MLX serving): every MLX affine weight's
    /// codes, scales and biases carried byte for byte — the `u32` code words as GGUF `I32`, the
    /// scales and biases in their own dtype — and every norm widened to `f32` exactly. Converter
    /// version 1.
    MlxAffineExact,
    /// **Qwen3.8-Flash-Next from AMD's Quark MXFP4 export** (ADR-0068 §1, TF-P02-138 F2b): every
    /// routed and shared expert's E2M1 codes and E8M0 scales carried byte for byte into expert
    /// units; the GDN and QSA projections of the main layers and the MTP layer, and the MTP
    /// module's experts and shared expert, quantized MXFP4 by Quark's static rule (`even` scale,
    /// half-even E2M1, lossy); every other tensor BF16 as stored; the n-gram table read in place
    /// from the export and written a second time as `Q4_0` rows by ADR-0068 §1.4's exact search
    /// (lossy). Converter version 1.
    QuarkFlashNextExact,
    /// **A compressed-tensors NVFP4 export** (TF-P02-139, ADR-0016 amendment of 2026-11-12): every
    /// `nvfp4-pack-quantized` matrix's E2M1 codes and E4M3 block scales carried unchanged into
    /// ggml `NVFP4` blocks, its tensor scale `1 / weight_global_scale` rounded once to `f32`; every
    /// `float-quantized` matrix (E4M3 under a BF16 channel scale) and every 16-bit matrix, the
    /// embedding and the head included, re-quantized to `Q8_0` (lossy); the recurrent value heads
    /// moved to the tiled order; the norms widened to `f32` (plus one where llama.cpp's `qwen35`
    /// converter adds it). Converter version 1.
    CompressedNvfp4,
    /// **Nothing done to a number** (TF-P02-104, the Polish reranker): every tensor `F32` as released; the one row
    /// of the token-type table added into every row of the word table (HF's own first sum, in its order, so every
    /// embedding sum is the same `f32`); the position table's two rows below the padding offset dropped, so position
    /// `p` is row `p`. Converter version 1.
    F32AsReleased,
    /// **Nothing done to a number** (owner decision of 2026-12-02: performance is compared on identical weights only):
    /// every matrix and the embedding `BF16` as released, byte for byte; every norm widened to `f32` exactly. Converter
    /// version 1.
    Bf16AsReleased,
}

/// **The measured quality a lossy weight transformation was admitted under** — the accepted rule
/// of 2026-10-04 on eval set v2, against the same model with its weights as published.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightQualityProfile {
    /// The evaluation set the figures were measured on.
    pub evaluation: &'static str,
    /// The rule: embedding cosine floor on every cut, or rerank margin bound and tie width (nat).
    pub rule: &'static str,
    /// The worst figure measured on the CPU reference: the lowest cosine for an embedder, the
    /// largest margin change in nat for a reranker.
    pub measured_worst: f64,
    /// The evidence document that holds the measurement.
    pub evidence: &'static str,
}

/// **The recorded history of a converted model's weights**: the release they came from, what was
/// done to them, and the quality profile that admits the result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightLineage {
    pub repository: &'static str,
    pub revision: &'static str,
    pub files: &'static [PinnedSourceFile],
    pub transformation: WeightTransformation,
    pub quality: WeightQualityProfile,
}

/// **A published file a converted profile's served file is rebuilt from, byte for byte.** A
/// lineage records how a file was made; where its sources are not all on the hub (a donor GGUF the
/// project holds, say), a download cannot repeat it. This names one repository, one commit and the
/// files a download takes instead. The served file is still the lineage's: the rebuild writes the
/// profile's exact bytes or refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublishedRebuild {
    pub repository: &'static str,
    pub revision: &'static str,
    pub files: &'static [PinnedSourceFile],
}

/// **The format a file's matrix products read their activations in** (TF-P02-095 S21).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationFormat {
    /// Half precision or wider: the engine's own working precision.
    Working,
    /// MXFP4: E2M1 codes under an E8M0 scale a block of 32, quantized at run time (the Quark W4A4
    /// export's declaration).
    Mxfp4Block32,
}

impl ActivationFormat {
    /// **The precision a file of this activation format is served at when the operator chooses none**
    /// (`--precision auto`, TF-P02-095 S21), with the measurement that admits it; `None` is the exact path.
    ///
    /// A file whose own products read four-bit MX blocks is a candidate for eight-bit E4M3 activations, which are
    /// finer than its own, and its declaration holds the quality profile that decided which parts join the default
    /// (FP8 prompt products, the FP8 decode head and the FP8 cache, `MXFP4_ACTIVATION_PRECISION`). A file whose
    /// products read half precision declares nothing and is served exact.
    #[must_use]
    pub const fn default_precision(self) -> Option<&'static PrecisionLineage> {
        match self {
            Self::Mxfp4Block32 => Some(&MXFP4_ACTIVATION_PRECISION),
            Self::Working => None,
        }
    }
}

/// **A lossy precision a model is served at by default, and what admitted it** (TF-P02-095 S21):
/// the numerical-lineage entry of a transformation of the activations rather than the weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrecisionLineage {
    /// Whether the prompt pass's products read E4M3 activations (the W4A8 product, the E4M3 prompt
    /// attention, 2,048-row passes).
    pub prompt_fp8: bool,
    /// The decode mode's level: 0 exact, 1 the MXFP4 head with an exact BF16 rerank, 2 that and an
    /// E4M3 exchange of a pair's verify passes.
    pub decode_level: u8,
    /// Whether the key and value cache is E4M3.
    pub cache_fp8: bool,
    /// **Whether the E4M3 cache goes with the FP8 prompt** (Gemma 4 31B's, ADR-0050 amendment of 2026-12-07): a written
    /// `--prompt-precision exact` takes the model's cache back to `f16` too, where otherwise each part is its own.
    pub cache_with_prompt: bool,
    /// The quality profile it was admitted under.
    pub quality: PrecisionQualityProfile,
}

/// **The measured quality a default precision was admitted under**, against the exact path of the
/// same file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrecisionQualityProfile {
    /// The evaluation the figures were measured on.
    pub evaluation: &'static str,
    /// The rule a component had to meet to become part of the default.
    pub rule: &'static str,
    /// What was measured, exact path first.
    pub measured: &'static str,
    /// The evidence document that holds the measurement.
    pub evidence: &'static str,
}

/// **The Quark W4A4 export's default precision** (TF-P02-095 S21): **FP8 prompt products, the FP8
/// decode head and the FP8 E4M3 key and value cache**, the pair's exchange exact, by the owner's
/// decisions of 2026-10-19 on the 62-problem GSM8K checks. This combination was run as one
/// configuration twice (58/62 both times, byte-identical answers), each product part on its own as
/// well. `--precision exact` serves the bit-identical path and `--kv-cache f16` the exact cache.
const MXFP4_ACTIVATION_PRECISION: PrecisionLineage = PrecisionLineage {
    prompt_fp8: true,
    decode_level: 1,
    cache_fp8: true,
    cache_with_prompt: false,
    quality: PrecisionQualityProfile {
        evaluation: "GSM8K test problems 12, 16 and 30-89 (0-based, 62 problems), zero-shot, \
                     thinking on, greedy, 6,000-token limit, one card, DFlash 2 and prompt lookup",
        rule: "a part joins the default only if GSM8K stays within one problem of the exact path",
        measured: "exact 59/62; this default (FP8 prompt products, FP8 decode head, FP8 cache) \
                   58/62, run twice with byte-identical answers (concluded wrong answers on 12 \
                   and 45 where exact was right, 16 and 85 out of tokens, right on 86 and 87 \
                   where exact ran out of tokens); FP8 prompt and decode with the f16 cache 58/62, \
                   the same misses; FP8 prompt products alone 58/62; FP8 decode head alone 59/62 \
                   with all 62 answer texts byte-identical to exact; admitted by the owner \
                   2026-10-19",
        evidence: "evidence/TF-P02-095/s21-precision/quality-cache-fp8.md",
    },
};

/// **Gemma 4 31B's default precision on a backend that computes it** (the owner's word of 2026-12-07, "Yes, like
/// Qwen"; ADR-0016 amendment of 2026-12-07): **the FP8 prompt products alone** — each prompt row's activations rounded
/// to E4M3 under one `f32` scale `max |x| / 448` a token, multiplied on the eight-bit matrix instruction by the file's
/// own weights (`Q4_0` codes `q - 8` exact in E4M3, its `f16` block scale applied a 32-block in `f32`; MXFP4 codes with
/// their E8M0 scales folded in, Qwen's W4A8 product; an MLX release's 4-bit affine codes exact in E4M3, its group's
/// scale and bias applied a group in `f32`, 2026-12-11) — **and the E4M3 key and value cache with it**, as Qwen's default
/// carries its own (ADR-0050 amendment of 2026-12-07: a key stored as the code of `16 · k`, a value as its own code, a
/// byte an element); a prompt wave's full layers' attention on the eight-bit matrix instruction too, as Qwen's mode
/// runs its own (ADR-0016 amendment of 2026-12-10). The decode products and the head stay the exact road's. Declared by the
/// class (the architecture and its shape, ADR-0070), so every fine-tune and quantization of the 31B whose products the
/// backend computes inherits it; `--prompt-precision exact` keeps the exact road, the cache included
/// (`cache_with_prompt`), and `--kv-cache f16` the exact cache alone.
pub const GEMMA4_31B_PROMPT_PRECISION: PrecisionLineage = PrecisionLineage {
    prompt_fp8: true,
    decode_level: 0,
    cache_fp8: true,
    cache_with_prompt: true,
    quality: PrecisionQualityProfile {
        evaluation: "GSM8K test problems 12, 16 and 30-89 (0-based, 62 problems), eight-shot in one user turn \
                     (every prompt 1,121 tokens or more, so every one is computed by the FP8 waves), thinking off, \
                     greedy, 2,048-token limit, eight requests at once, one AMD card, speculation off, the QAT Q4_0 \
                     file, the Quark MXFP4 release and the MLX 4-bit release",
        rule: "the FP8 prompt products, and the FP8 cache beside them, join the default only if GSM8K stays within \
               one problem of the exact path on each file",
        measured: "Q4_0: exact 61/62, FP8 prompt 61/62 (both miss 12); MXFP4: exact 61/62, FP8 prompt 60/62 \
                   (12, and 87, whose wording the exact paths of both models argue); admitted by the owner \
                   2026-12-07. The FP8 cache beside the FP8 prompt (Q4_0, one card): 60/62 (12 and 85) against \
                   61/62 (12) with the f16 cache on the same binary. MLX 4-bit (2026-12-11, \
                   evidence/TF-P02-104/amd-gemma4-31b-mlx-fp8-prompt-20261211.md): FP8 prompt and cache 60/62 (12 \
                   and 87) against exact 60/62 (12 and 85)",
        evidence: "evidence/TF-P02-104/gemma4-31b-amd-fp8-cache-20261207.md",
    },
};

const EMBEDDING_RULE: &str = "embedding cosine >= 0.9995 on the full vector and every cut";
const RERANK_RULE: &str = "rerank margin within 0.5 nat, same order, neighbours under 1 nat tied";
const Q8_EVIDENCE: &str = "evidence/TF-P02-079/q8-accuracy-20261006.md";

const JINA_V5_SMALL_RETRIEVAL_LINEAGE: WeightLineage = WeightLineage {
    repository: "jinaai/jina-embeddings-v5-text-small-retrieval",
    revision: "6856e76bb72982e58de0620458a4e8b3614da340",
    files: &[
        PinnedSourceFile {
            path: "config.json",
            bytes: 1_510,
            sha256: hex_digest(b"d6cc749796016b49553e3892f27184bd1cfc440f1ad1a7252e22e72dbfb5be90"),
        },
        PinnedSourceFile {
            path: "tokenizer.json",
            bytes: 11_422_654,
            sha256: hex_digest(b"aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        },
        PinnedSourceFile {
            path: "tokenizer_config.json",
            bytes: 670,
            sha256: hex_digest(b"9da9b391de9bb545e047bdfd5d9abefe32ee41937acf6c3b06aae33d85d0a4b4"),
        },
        PinnedSourceFile {
            path: "chat_template.jinja",
            bytes: 4_168,
            sha256: hex_digest(b"a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"),
        },
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 1_192_133_232,
            sha256: hex_digest(b"0362107c2b13e18284c5152c4d4f667a4dec4665abdfe4f5e43a9bb799ba2276"),
        },
    ],
    transformation: WeightTransformation::Q8_0FromSixteenBit,
    quality: WeightQualityProfile {
        evaluation: "eval-set-v2",
        rule: EMBEDDING_RULE,
        measured_worst: 0.999_878_8,
        evidence: Q8_EVIDENCE,
    },
};

const QWEN3_RERANKER_06B_LINEAGE: WeightLineage = WeightLineage {
    repository: "Qwen/Qwen3-Reranker-0.6B",
    revision: "e61197ed45024b0ed8a2d74b80b4d909f1255473",
    files: &[
        PinnedSourceFile {
            path: "config.json",
            bytes: 727,
            sha256: hex_digest(b"d479c427a9ca5295218063d4f9aca4f297ab4ac27487cca7af42c84643d51ef0"),
        },
        PinnedSourceFile {
            path: "tokenizer.json",
            bytes: 11_422_654,
            sha256: hex_digest(b"aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        },
        PinnedSourceFile {
            path: "tokenizer_config.json",
            bytes: 9_706,
            sha256: hex_digest(b"253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0"),
        },
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 1_191_588_280,
            sha256: hex_digest(b"27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b"),
        },
    ],
    transformation: WeightTransformation::Q8_0FromSixteenBit,
    quality: WeightQualityProfile {
        evaluation: "eval-set-v2",
        rule: RERANK_RULE,
        measured_worst: 0.3158,
        evidence: Q8_EVIDENCE,
    },
};

/// **The rule an exact MLX conversion is held to** (PM decision D4): the served model against the
/// CPU reference run on the same dequantized weights; the distance from the 16-bit release is a
/// property of the publisher's quantization, recorded, never a gate.
const MLX_EXACT_RULE: &str = "exact transformation: served against the CPU reference on its own dequantized weights, embedding cosine >= 0.9995 on the full vector and every cut (PM decision D4); measured_worst is the reference's distance from the 16-bit release, reported and not gated";
const MLX_SERVE_EVIDENCE: &str = "evidence/TF-P02-079/mlx-serve-20261007.md";

/// The files of jina's MLX repository a conversion reads: the configuration, the tokenizer and one
/// of its three weight files.
const fn jina_v5_small_retrieval_mlx_files(weights: PinnedSourceFile) -> [PinnedSourceFile; 4] {
    [
        PinnedSourceFile {
            path: "config.json",
            bytes: 430,
            sha256: hex_digest(b"90710e6be40956c280d9c7ebdfec68ae91415c5a5ee74cd85b7095371b49cae9"),
        },
        PinnedSourceFile {
            path: "tokenizer.json",
            bytes: 11_422_654,
            sha256: hex_digest(b"aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        },
        PinnedSourceFile {
            path: "tokenizer_config.json",
            bytes: 668,
            sha256: hex_digest(b"803c3cdd114bee013c08da4aafb2fa9ccb9655281ae801ff272ce5a9d9a52b6b"),
        },
        weights,
    ]
}

const JINA_V5_SMALL_RETRIEVAL_MLX_4BIT_FILES: [PinnedSourceFile; 4] =
    jina_v5_small_retrieval_mlx_files(PinnedSourceFile {
        path: "model-4bit.safetensors",
        bytes: 372_830_201,
        sha256: hex_digest(b"ab664ec298c85d952e8f877d24f73d068cab250e172652eeeb67f58b16908ce9"),
    });
const JINA_V5_SMALL_RETRIEVAL_MLX_8BIT_FILES: [PinnedSourceFile; 4] =
    jina_v5_small_retrieval_mlx_files(PinnedSourceFile {
        path: "model-8bit.safetensors",
        bytes: 670_822_673,
        sha256: hex_digest(b"f38ca5687f175228109302dd11927d89b8fdf318703a80040a70c18a16762eb4"),
    });

/// `jinaai/jina-embeddings-v5-text-small-retrieval-mlx` at `cd3d9e431c5b` (PM decision D5), its
/// 4-bit file: every matrix at 4 bits, group 64, F32 scales and biases.
const JINA_V5_SMALL_RETRIEVAL_MLX_4BIT_LINEAGE: WeightLineage = WeightLineage {
    repository: "jinaai/jina-embeddings-v5-text-small-retrieval-mlx",
    revision: "cd3d9e431c5b56f04ca9f305c1cfe611e2d57db9",
    files: &JINA_V5_SMALL_RETRIEVAL_MLX_4BIT_FILES,
    transformation: WeightTransformation::MlxAffineExact,
    quality: WeightQualityProfile {
        evaluation: "eval-set-v2",
        rule: MLX_EXACT_RULE,
        measured_worst: 0.976_254_0,
        evidence: MLX_SERVE_EVIDENCE,
    },
};

/// The same repository's 8-bit file: every matrix at 8 bits, group 64.
const JINA_V5_SMALL_RETRIEVAL_MLX_8BIT_LINEAGE: WeightLineage = WeightLineage {
    repository: "jinaai/jina-embeddings-v5-text-small-retrieval-mlx",
    revision: "cd3d9e431c5b56f04ca9f305c1cfe611e2d57db9",
    files: &JINA_V5_SMALL_RETRIEVAL_MLX_8BIT_FILES,
    transformation: WeightTransformation::MlxAffineExact,
    quality: WeightQualityProfile {
        evaluation: "eval-set-v2",
        rule: MLX_EXACT_RULE,
        measured_worst: 0.999_900_4,
        evidence: MLX_SERVE_EVIDENCE,
    },
};

/// The exact MLX conversions' identities (length, SHA-256), pinned after the first conversion.
const JINA_V5_SMALL_RETRIEVAL_MLX_4BIT: (u64, [u8; 32]) = (
    378_724_416,
    hex_digest(b"a00601555a50c4834f84104736c15f5bd764a624e9387094b37794634ca02d6b"),
);
const JINA_V5_SMALL_RETRIEVAL_MLX_8BIT: (u64, [u8; 32]) = (
    676_716_608,
    hex_digest(b"fad351843b02f089bb5b6c11277d1c13e97aead6d6385e868e18cee23be8649a"),
);

/// The converted files' identities (length, SHA-256), pinned after the first conversion.
const JINA_V5_SMALL_TEXT_MATCHING_Q8: (u64, [u8; 32]) = (
    639_447_712,
    hex_digest(b"30812f39f3619f7ddcbb16306cae83739e88100c8e33983bb01bb03e923f782b"),
);
const JINA_RERANKER_V3_Q8: (u64, [u8; 32]) = (
    642_594_016,
    hex_digest(b"44d9caaa31ba8ccb6eece2da0aff691b582196ef250db82aeb3329187f03cc57"),
);
const JINA_RERANKER_V3_MLX_Q8: (u64, [u8; 32]) = (
    642_594_336,
    hex_digest(b"6fb82e8f6e60cdb6ac2ffedf23aad936aa475f7a880d2f357497aefd564470aa"),
);
/// The `BF16` file `convert_pinned_release` writes from the same release (pinned after the first conversion,
/// 2026-12-02; converting again gives these bytes).
const QWEN3_RERANKER_4B_BF16: (u64, [u8; 32]) = (
    8_049_912_704,
    hex_digest(b"9b084481bb68e0a3ca5031e154f5bcf3bfbffa4e0591a8d8a3e370a7ec3eef84"),
);
const QWEN3_RERANKER_4B_Q8: (u64, [u8; 32]) = (
    4_279_673_376,
    hex_digest(b"a8cd8bc3d6cf5af22c5fec657e1548bef81313a54f22f90134d3efbe68cab179"),
);

/// The listwise reranker's rule, accepted by the PM on 2026-10-06 (TF-P02-079 review M-3): its
/// scores are cosines, so the nat rule does not apply; each moves at most 0.01 from the reference,
/// and the order is the reference's except for documents scored closer than 0.02, which are ties.
const LISTWISE_RULE: &str = "listwise cosine scores: each within 0.01 of the reference, same order, neighbours under 0.02 tied";

/// The Nemotron embedder's named exception (PM decision C, 2026-10-06): served all-`Q8_0` under a
/// cosine floor of 0.9990 on the full vector and every cut, against the accepted rule's 0.9995.
///
/// **The exception is used often, not once** (Nemotron review L-2, 2026-10-07): on the review's 12
/// real texts, 5 fall below 0.9995 at some cut against the published BF16 model (worst 0.99930, a
/// code passage at 32 dimensions; every full vector at least 0.99950), and the conversion alone
/// explains each figure. The margin to this floor is about 0.0003.
const NEMOTRON_EMBED_RULE: &str = "embedding cosine >= 0.9990 on the full vector and every cut (named exception, PM decision C: all-Q8_0 measured 0.999497 full, 0.99932 at 32 dimensions; 384, 768 and 1024 also below 0.9995)";

const NEMOTRON_EMBED_LINEAGE: WeightLineage = WeightLineage {
    repository: "nvidia/llama-nemotron-embed-1b-v2",
    revision: "113abe4acafa848e77ead9c0623205e511932348",
    files: &[
        PinnedSourceFile {
            path: "config.json",
            bytes: 1_158,
            sha256: hex_digest(b"ddf5697053b34611da16ea2dd565f86d4341f14a05fc460b54d20e50a10b9895"),
        },
        PinnedSourceFile {
            path: "tokenizer.json",
            bytes: 9_085_657,
            sha256: hex_digest(b"79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4"),
        },
        PinnedSourceFile {
            path: "tokenizer_config.json",
            bytes: 50_534,
            sha256: hex_digest(b"a800da9323f6bc65b8a87ae3d209f46a18eb09cf381b6c416551d30372cf1ce6"),
        },
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 2_471_644_736,
            sha256: hex_digest(b"45f8440682a89ac577cc8d53b1bb345804772adb7b34e0573562e2fca4e62b0d"),
        },
    ],
    transformation: WeightTransformation::Q8_0FromSixteenBit,
    quality: WeightQualityProfile {
        evaluation: "eval-set-v2",
        rule: NEMOTRON_EMBED_RULE,
        measured_worst: 0.999_323_9,
        evidence: Q8_EVIDENCE,
    },
};

const POLISH_RERANKER_LINEAGE: WeightLineage = WeightLineage {
    repository: "sdadas/polish-reranker-roberta-v3",
    revision: "8943df3d4ffa6b829bd80acf3a9aca17c553da4e",
    files: &[
        PinnedSourceFile {
            path: "config.json",
            bytes: 732,
            sha256: hex_digest(b"9b6f62df65b527f7323e16e7135e6df0887a43ca8de4de452ab1f60d0589e648"),
        },
        PinnedSourceFile {
            path: "tokenizer.json",
            bytes: 8_598_455,
            sha256: hex_digest(b"5220e6ece9473a6e3ccd333b33e75d81a9487c90d6da13bfb4b23b076cd4b239"),
        },
        PinnedSourceFile {
            path: "tokenizer_config.json",
            bytes: 12_715,
            sha256: hex_digest(b"2531fb40950c200471ca88efd441163498453faf6651e49149c629576047cfad"),
        },
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 1_771_613_516,
            sha256: hex_digest(b"3043a8d96704ebec7dc9921ba4bc97dee6ba24b9ced9c8ca9813b79e8ec2b535"),
        },
    ],
    transformation: WeightTransformation::F32AsReleased,
    quality: WeightQualityProfile {
        evaluation: "polish-reranker-reference-20261130",
        rule: "exact: no lossy step; the served logits are held to the frozen reference's",
        measured_worst: 0.0,
        evidence: "evidence/TF-P02-104/polish-reranker-reference-20261130/README.md",
    },
};

/// The converted Polish reranker's identity, pinned after the first conversion.
const POLISH_RERANKER_F32: (u64, [u8; 32]) = (
    1_774_951_104,
    hex_digest(b"25fdb33eca6329ca47bbad49a4b6545e406fdce7e977956413716aec50f8afed"),
);

const NEMOTRON_RERANK_LINEAGE: WeightLineage = WeightLineage {
    repository: "nvidia/llama-nemotron-rerank-1b-v2",
    revision: "828765652b05bd439c9789d2a6d093db1caa1443",
    files: &[
        PinnedSourceFile {
            path: "config.json",
            bytes: 1_311,
            sha256: hex_digest(b"34d45f095f896f950db008c19e2bb4c935fc2866f71212c0cd26022eb1167d7b"),
        },
        PinnedSourceFile {
            path: "tokenizer.json",
            bytes: 9_085_657,
            sha256: hex_digest(b"79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4"),
        },
        PinnedSourceFile {
            path: "tokenizer_config.json",
            bytes: 50_532,
            sha256: hex_digest(b"c201a1b5b69f8692cb614d087de6b5f40f691d06a2033f9ee78dc58e6f391080"),
        },
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 2_471_649_792,
            sha256: hex_digest(b"7d60ff24db62fe6a639c4c6f4aeac3a3b32ed20939ab72a0be4b019c2219e5e0"),
        },
    ],
    transformation: WeightTransformation::Q8_0FromSixteenBit,
    quality: WeightQualityProfile {
        evaluation: "eval-set-v2",
        rule: RERANK_RULE,
        measured_worst: 0.147_7,
        evidence: Q8_EVIDENCE,
    },
};

/// The converted Nemotron files' identities, pinned after the first conversion.
const NEMOTRON_EMBED_Q8: (u64, [u8; 32]) = (
    1_321_079_680,
    hex_digest(b"eead0b841b1614a46be5dfd172ec192f15226cb97a4e47df29bd26d4ae6a885f"),
);
const NEMOTRON_RERANK_Q8: (u64, [u8; 32]) = (
    1_321_087_808,
    hex_digest(b"ea87436915ee10bc21769c949b78116f7343f3cfe32ab6b53b8ec25ad503dc0c"),
);

const JINA_V5_SMALL_TEXT_MATCHING_LINEAGE: WeightLineage = WeightLineage {
    repository: "jinaai/jina-embeddings-v5-text-small-text-matching",
    revision: "69890c317b81d4e1f412e66ebe68b6ebf9534d24",
    files: &[
        PinnedSourceFile {
            path: "config.json",
            bytes: 1_510,
            sha256: hex_digest(b"d6cc749796016b49553e3892f27184bd1cfc440f1ad1a7252e22e72dbfb5be90"),
        },
        PinnedSourceFile {
            path: "tokenizer.json",
            bytes: 11_422_654,
            sha256: hex_digest(b"aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        },
        PinnedSourceFile {
            path: "tokenizer_config.json",
            bytes: 670,
            sha256: hex_digest(b"9da9b391de9bb545e047bdfd5d9abefe32ee41937acf6c3b06aae33d85d0a4b4"),
        },
        PinnedSourceFile {
            path: "chat_template.jinja",
            bytes: 4_168,
            sha256: hex_digest(b"a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"),
        },
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 1_192_133_232,
            sha256: hex_digest(b"030f08ea0e2be8a58eb549a9daa90e9ed3b5db3f562df2625eee26b3ef1c5baf"),
        },
    ],
    transformation: WeightTransformation::Q8_0FromSixteenBit,
    quality: WeightQualityProfile {
        evaluation: "eval-set-v2",
        rule: EMBEDDING_RULE,
        measured_worst: 0.999_806_6,
        evidence: Q8_EVIDENCE,
    },
};
const JINA_RERANKER_V3_LINEAGE: WeightLineage = WeightLineage {
    repository: "jinaai/jina-reranker-v3",
    revision: "d7d7e73b6ea138ced340b83865931b5dfb6c97aa",
    files: &[
        PinnedSourceFile {
            path: "config.json",
            bytes: 828,
            sha256: hex_digest(b"625aea6b08e6062e334c4a5009af01ba50140d2d3994084f6f1b05c67dadf98a"),
        },
        PinnedSourceFile {
            path: "tokenizer.json",
            bytes: 11_423_225,
            sha256: hex_digest(b"4e95945ab0cef486709f760b81efcc7a6e75747f9165d13ead29159737455803"),
        },
        PinnedSourceFile {
            path: "tokenizer_config.json",
            bytes: 10_723,
            sha256: hex_digest(b"88bbd231e995ec6cadadf7115691703b0376a64e9dae124fd59aa1508ad02ee3"),
        },
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 1_193_708_120,
            sha256: hex_digest(b"200d852626fd18ce3f3a97c55b689f1f842031f1488055b4cdcfa274924b8f3d"),
        },
    ],
    transformation: WeightTransformation::Q8_0FromSixteenBit,
    quality: WeightQualityProfile {
        evaluation: "eval-set-v2",
        rule: LISTWISE_RULE,
        measured_worst: 0.004_34,
        evidence: Q8_EVIDENCE,
    },
};
const JINA_RERANKER_V3_MLX_LINEAGE: WeightLineage = WeightLineage {
    repository: "jinaai/jina-reranker-v3-mlx",
    revision: "1d19fe38ae4e6658221479747c1152d6136dd6ab",
    files: &[
        PinnedSourceFile {
            path: "config.json",
            bytes: 856,
            sha256: hex_digest(b"d2ef3c39674159f39417f0e5c80d1b2981e52cd5d95c11372b5d1950aa00034a"),
        },
        PinnedSourceFile {
            path: "tokenizer.json",
            bytes: 11_423_225,
            sha256: hex_digest(b"4e95945ab0cef486709f760b81efcc7a6e75747f9165d13ead29159737455803"),
        },
        PinnedSourceFile {
            path: "tokenizer_config.json",
            bytes: 5_763,
            sha256: hex_digest(b"6393f55ff4049d3de786dede13a37b8edfdbf13f875156b9792993d2108fc2a9"),
        },
        PinnedSourceFile {
            path: "chat_template.jinja",
            bytes: 4_761,
            sha256: hex_digest(b"8428c815ac94d82064e35ff1e841dcbe260e7e53a8d0bd3b94afa2eefa9bccab"),
        },
        PinnedSourceFile {
            path: "model.safetensors.index.json",
            bytes: 22_187,
            sha256: hex_digest(b"90681e31419773af1b89d8597c1f4f5153f092fec6e55d09ac268e62462a008e"),
        },
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 1_192_134_935,
            sha256: hex_digest(b"f946fde81e39405f6eeaf3f2c2d39aff683ead6841fa84c6f958dd496c28aab8"),
        },
        PinnedSourceFile {
            path: "projector.safetensors",
            bytes: 3_145_904,
            sha256: hex_digest(b"20b8d39269d5f1fc6e2bcb0b2412fd2ebba61bf5aceb44d4f5f69ae41a299e9c"),
        },
    ],
    transformation: WeightTransformation::Q8_0FromSixteenBit,
    quality: WeightQualityProfile {
        evaluation: "eval-set-v2",
        rule: LISTWISE_RULE,
        measured_worst: 0.004_34,
        evidence: Q8_EVIDENCE,
    },
};
/// **The official Qwen3-Reranker 4B release** at its pinned revision: both the `Q8_0` and the `BF16` profile are
/// written from exactly these files.
const QWEN3_RERANKER_4B_REVISION: &str = "22e683669bc0f0bd69640a1354a6d0aebcfeede5";
const QWEN3_RERANKER_4B_FILES: &[PinnedSourceFile] = &[
    PinnedSourceFile {
        path: "config.json",
        bytes: 727,
        sha256: hex_digest(b"38bff5eac700032a185745e4076eccad7aa453473cafc2a27de412cdb7b79e19"),
    },
    PinnedSourceFile {
        path: "tokenizer.json",
        bytes: 11_422_654,
        sha256: hex_digest(b"aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    },
    PinnedSourceFile {
        path: "tokenizer_config.json",
        bytes: 9_706,
        sha256: hex_digest(b"253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0"),
    },
    PinnedSourceFile {
        path: "model.safetensors.index.json",
        bytes: 32_819,
        sha256: hex_digest(b"18a783f197360068da36d2ff9ecffce0121542a87598fd1fef3079ead1c3cc08"),
    },
    PinnedSourceFile {
        path: "model-00001-of-00002.safetensors",
        bytes: 4_058_781_760,
        sha256: hex_digest(b"cf2e87cbf71fa628961532232e04dd6c19702a0a057f5e2aff95ea1aca4fd488"),
    },
    PinnedSourceFile {
        path: "model-00002-of-00002.safetensors",
        bytes: 3_984_833_200,
        sha256: hex_digest(b"78946d22b7f6456ea7a5358dbdf3982de36c5bac1f166a5fd58e18e31db8048a"),
    },
];
const QWEN3_RERANKER_4B_LINEAGE: WeightLineage = WeightLineage {
    repository: "Qwen/Qwen3-Reranker-4B",
    revision: QWEN3_RERANKER_4B_REVISION,
    files: QWEN3_RERANKER_4B_FILES,
    transformation: WeightTransformation::Q8_0FromSixteenBit,
    quality: WeightQualityProfile {
        evaluation: "eval-set-v2",
        rule: RERANK_RULE,
        measured_worst: 0.0847,
        evidence: Q8_EVIDENCE,
    },
};
/// **The same release with every weight as released** (owner decision of 2026-12-02): the file a comparison against
/// PyTorch on the same weights reads. Nothing is lossy, so the rule is identity: each matrix's bytes are the release's.
const QWEN3_RERANKER_4B_BF16_LINEAGE: WeightLineage = WeightLineage {
    repository: "Qwen/Qwen3-Reranker-4B",
    revision: QWEN3_RERANKER_4B_REVISION,
    files: QWEN3_RERANKER_4B_FILES,
    transformation: WeightTransformation::Bf16AsReleased,
    quality: WeightQualityProfile {
        evaluation: "none: no lossy step",
        rule: "exact: every matrix and the embedding BF16 byte for byte as released, every norm widened to f32 exactly",
        measured_worst: 0.0,
        evidence: "tenta-serving convert::tests::a_bf16_release_keeps_every_matrix_byte_for_byte",
    },
};

/// `Qwen3.5-0.8B-Q4_K_M.gguf`'s SHA-256 (ADR-0016 amendment of 2026-10-06).
const QWEN35_08B_SHA256: [u8; 32] =
    hex_digest(b"bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517");
/// `Qwen3.5-4B-Q4_K_M.gguf`'s SHA-256.
/// `olmoe-1b-7b-0924-instruct-q4_k_m.gguf`'s SHA-256 (ADR-0066).
const OLMOE_1B_7B_SHA256: [u8; 32] =
    hex_digest(b"8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f");
const QWEN35_4B_SHA256: [u8; 32] =
    hex_digest(b"00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4");
/// `gemma-4-E2B_q4_0-it.gguf`'s SHA-256 (`google/gemma-4-E2B-it-qat-q4_0-gguf` at
/// `675cff42a74c774d6cb76f76d8eacb49b48c9b93`; ADR-0016 amendment of 2026-12-02).
const GEMMA4_E2B_QAT_Q4_0_SHA256: [u8; 32] =
    hex_digest(b"fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634");
/// `gemma-4-E4B_q4_0-it.gguf`'s SHA-256 (`google/gemma-4-E4B-it-qat-q4_0-gguf` at
/// `4b4a2c1d584be7264f87aac328a1bc739ce81b6c`; ADR-0016 amendment of 2026-12-02, slice 9).
const GEMMA4_E4B_QAT_Q4_0_SHA256: [u8; 32] =
    hex_digest(b"676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee");
/// `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`'s SHA-256 (`meta-models/Muse-Glimmer-1.5-30B-GGUF` at
/// `916bf4e6737f6e99751310a7d4c569f21da516aa`; ADR-0016 amendment of 2026-12-19).
const MUSE_GLIMMER_30B_INT4_Q4_K_SHA256: [u8; 32] =
    hex_digest(b"ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91");

const GEMMA_EMBEDDING2_Q8_LINEAGE: WeightLineage = WeightLineage {
    repository: "ggml-org/embeddinggemma-2-GGUF",
    revision: "bfcd298762cc34d0357ece5ebdd31791a3a374d8",
    files: &[PinnedSourceFile {
        path: "embeddinggemma-2-Q8_0.gguf",
        bytes: 309_855_456,
        sha256: hex_digest(b"2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135"),
    }],
    transformation: WeightTransformation::Q8_0FromSixteenBit,
    quality: WeightQualityProfile {
        evaluation: "EmbeddingGemma 2 eval set v1 and long set v1",
        rule: "embedding cosine >= 0.9995 on the full vector and every trained cut",
        measured_worst: 0.9998489,
        evidence: "evidence/TF-P02-089/reference-sources-20261007.md",
    },
};

const GEMMA_EMBEDDING2_BF16_LINEAGE: WeightLineage = WeightLineage {
    repository: "ggml-org/embeddinggemma-2-GGUF",
    revision: "bfcd298762cc34d0357ece5ebdd31791a3a374d8",
    files: &[PinnedSourceFile {
        path: "embeddinggemma-2-BF16.gguf",
        bytes: 557_950_176,
        sha256: hex_digest(b"68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216"),
    }],
    transformation: WeightTransformation::Q8_0FromSixteenBit,
    quality: WeightQualityProfile {
        evaluation: "EmbeddingGemma 2 eval set v1 and long set v1",
        rule: "embedding cosine >= 0.9995 on the full vector and every trained cut",
        measured_worst: 0.9998614,
        evidence: "evidence/TF-P02-089/bf16-conversion-20261015.md",
    },
};

const GEMMA_EMBEDDING2_SAFETENSORS_LINEAGE: WeightLineage = WeightLineage {
    repository: "google/embeddinggemma-2 (weights); ggml-org/embeddinggemma-2-GGUF (metadata, tokenizer)",
    revision: "914f7f89142e33e77833254d9c9b90c3cef7303b",
    files: &[
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 1_488_915_288,
            sha256: hex_digest(b"197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"),
        },
        // the BF16 GGUF of the same weights, read for its 46 metadata entries and its tensor
        // directory only: no tensor of it is written
        PinnedSourceFile {
            path: "embeddinggemma-2-BF16.gguf",
            bytes: 557_950_176,
            sha256: hex_digest(b"68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216"),
        },
    ],
    transformation: WeightTransformation::Q8_0FromSixteenBit,
    quality: WeightQualityProfile {
        evaluation: "EmbeddingGemma 2 eval set v1 and long set v1",
        rule: "embedding cosine >= 0.9995 on the full vector and every trained cut",
        measured_worst: 0.9998614,
        evidence: "evidence/TF-P02-089/safetensors-conversion-20261015.md",
    },
};

const GEMMA_EMBEDDING2_MLX_4BIT_LINEAGE: WeightLineage = WeightLineage {
    repository: "mlx-community/embeddinggemma-2-4bit (weights); ggml-org/embeddinggemma-2-GGUF (metadata, tokenizer)",
    revision: "8ab839e127cb8cb305edd71fb7a02c82f2d49ab3",
    files: &[
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 1098381958,
            sha256: hex_digest(b"c02e89e903650186b79b4aad7fd4bdccaeb07a91f6046487ad0bd209e7d4b0c0"),
        },
        // the BF16 GGUF of the same weights, read for its metadata entries and its tensor
        // directory only: no tensor of it is written
        PinnedSourceFile {
            path: "embeddinggemma-2-BF16.gguf",
            bytes: 557_950_176,
            sha256: hex_digest(b"68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216"),
        },
    ],
    transformation: WeightTransformation::MlxAffineExact,
    quality: WeightQualityProfile {
        evaluation: "EmbeddingGemma 2 eval set v1 and long set v1",
        rule: MLX_EXACT_RULE,
        measured_worst: 0.966_716_3,
        evidence: "evidence/TF-P02-089/mlx-conversion-20261015.md",
    },
};

const GEMMA_EMBEDDING2_MLX_5BIT_LINEAGE: WeightLineage = WeightLineage {
    repository: "mlx-community/embeddinggemma-2-5bit (weights); ggml-org/embeddinggemma-2-GGUF (metadata, tokenizer)",
    revision: "261866f6805342b010554507220e02199a579c74",
    files: &[
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 1132345990,
            sha256: hex_digest(b"b044510bd7e383369681e2e8dd87846c847c56f273bd60bdd3d0789da0b8624a"),
        },
        // the BF16 GGUF of the same weights, read for its metadata entries and its tensor
        // directory only: no tensor of it is written
        PinnedSourceFile {
            path: "embeddinggemma-2-BF16.gguf",
            bytes: 557_950_176,
            sha256: hex_digest(b"68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216"),
        },
    ],
    transformation: WeightTransformation::MlxAffineExact,
    quality: WeightQualityProfile {
        evaluation: "EmbeddingGemma 2 eval set v1 and long set v1",
        rule: MLX_EXACT_RULE,
        measured_worst: 0.985_685_3,
        evidence: "evidence/TF-P02-089/mlx-conversion-20261015.md",
    },
};

const GEMMA_EMBEDDING2_MLX_6BIT_LINEAGE: WeightLineage = WeightLineage {
    repository: "mlx-community/embeddinggemma-2-6bit (weights); ggml-org/embeddinggemma-2-GGUF (metadata, tokenizer)",
    revision: "a61f0b6dcee35cf68475e91b8b28ed830057d7c4",
    files: &[
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 1166310022,
            sha256: hex_digest(b"11944a87521e832d2f723bf7e751a07aa4bc9560615c055fa05338b431d6f704"),
        },
        // the BF16 GGUF of the same weights, read for its metadata entries and its tensor
        // directory only: no tensor of it is written
        PinnedSourceFile {
            path: "embeddinggemma-2-BF16.gguf",
            bytes: 557_950_176,
            sha256: hex_digest(b"68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216"),
        },
    ],
    transformation: WeightTransformation::MlxAffineExact,
    quality: WeightQualityProfile {
        evaluation: "EmbeddingGemma 2 eval set v1 and long set v1",
        rule: MLX_EXACT_RULE,
        measured_worst: 0.994_784_4,
        evidence: "evidence/TF-P02-089/mlx-conversion-20261015.md",
    },
};

const GEMMA_EMBEDDING2_MLX_8BIT_LINEAGE: WeightLineage = WeightLineage {
    repository: "mlx-community/embeddinggemma-2-8bit (weights); ggml-org/embeddinggemma-2-GGUF (metadata, tokenizer)",
    revision: "7505ef2f8ddef45efef6d060865f27989b3c9cec",
    files: &[
        PinnedSourceFile {
            path: "model.safetensors",
            bytes: 1234238431,
            sha256: hex_digest(b"6b7e97f9687ad422ab3625a1cdf6002892187d7dd04d01b2a09253fa1e5d4cfd"),
        },
        // the BF16 GGUF of the same weights, read for its metadata entries and its tensor
        // directory only: no tensor of it is written
        PinnedSourceFile {
            path: "embeddinggemma-2-BF16.gguf",
            bytes: 557_950_176,
            sha256: hex_digest(b"68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216"),
        },
    ],
    transformation: WeightTransformation::MlxAffineExact,
    quality: WeightQualityProfile {
        evaluation: "EmbeddingGemma 2 eval set v1 and long set v1",
        rule: MLX_EXACT_RULE,
        measured_worst: 0.999_540_0,
        evidence: "evidence/TF-P02-089/mlx-conversion-20261015.md",
    },
};

const GEMMA_EMBEDDING2_UD_Q6_K_XL_LINEAGE: WeightLineage = WeightLineage {
    repository: "unsloth/embeddinggemma-2-GGUF",
    revision: "031f0d4b35536f69ab3509d4893c923264fcf253",
    files: &[PinnedSourceFile {
        path: "embeddinggemma-2-UD-Q6_K_XL.gguf",
        bytes: 248_812_032,
        sha256: hex_digest(b"dc84f042bc3ffbe6122b3b38b2fb299d66f5f37b276c9d458db85d4a4f1e6ba3"),
    }],
    transformation: WeightTransformation::Q8_0FromSixteenBit,
    quality: WeightQualityProfile {
        evaluation: "EmbeddingGemma 2 eval set v1 and long set v1",
        rule: "embedding cosine >= 0.9995 on the full vector and every trained cut",
        measured_worst: 0.9999949,
        evidence: "evidence/TF-P02-089/udq6-conversion-20261015.md",
    },
};

/// Decodes a 64-character hexadecimal digest written in the source into the thirty-two bytes it
/// spells, so that a reader can compare the literal against `sha256sum` output directly.
///
/// `clippy::indexing_slicing` and `clippy::panic` are denied for this crate and are allowed here
/// with a proof rather than a preference. Both this function and [`hex_nibble`] are private, and the
/// only callers are the `const` digests of this module, so every index and the one `panic!` is
/// evaluated by the compiler: an index past the end or a character that is not a hexadecimal digit
/// fails the build. Neither is reachable at run time, because no run-time caller exists — `pub`
/// would change that, which is why they are not.
#[allow(clippy::indexing_slicing)]
const fn hex_digest(input: &[u8; 64]) -> [u8; 32] {
    let mut output = [0; 32];
    let mut index = 0;
    while index < 32 {
        output[index] = (hex_nibble(input[index * 2]) << 4) | hex_nibble(input[index * 2 + 1]);
        index += 1;
    }
    output
}

/// See [`hex_digest`] for why the crate-wide `clippy::panic` denial is lifted here.
#[allow(clippy::panic)]
const fn hex_nibble(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        _ => panic!("invalid frozen hexadecimal digest"),
    }
}

/// **How a converted release's served file is written from its pinned sources** (ADR-0070): the converters' recipe,
/// read by `tenta_serving::convert_pinned_release` and nothing else. What is done to the numbers is the lineage's
/// [`WeightTransformation`]; the recipe says which converter writes the file and the few choices it makes per release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConversionRecipe {
    /// A dense `qwen3` or bidirectional Llama encoder from its safetensors or MLX release. `last_position_pooling`: the
    /// file declares llama.cpp's `qwen3.pooling_type` 3, an embedding model that pools its last position (Jina v5); a
    /// reranker declares none.
    Encoder { last_position_pooling: bool },
    /// The post-norm RoBERTa encoder, every tensor `F32` as released.
    PostNormEncoder,
    /// EmbeddingGemma 2 from the official safetensors, under the BF16 GGUF's metadata.
    GemmaSafetensors,
    /// EmbeddingGemma 2 from an MLX release, exactly.
    GemmaMlx,
    /// EmbeddingGemma 2 canonicalized from a published GGUF.
    GemmaGguf(GemmaGguf),
    /// Qwen 3.8 27B from AMD's Quark MXFP4 export.
    QuarkMxfp4,
    /// Qwen 3.8 27B from a compressed-tensors NVFP4 export.
    CompressedNvfp4,
}

/// **What a published EmbeddingGemma 2 GGUF keeps as it is.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmaGguf {
    /// The `ggml-org` `Q8_0` file: its `Q8_0` and `F32` tensors.
    KeepQ8,
    /// The `unsloth` `UD-Q6_K_XL` file: its `Q6_K` matrices too.
    KeepQ6K,
    /// The `ggml-org` BF16 file: only its `F32` tensors; every BF16 matrix goes to `Q8_0`.
    FromBf16,
}

/// **One catalogued release's pin** (ADR-0070): the exact length, SHA-256 and tensor count of the file the
/// catalogue serves, the label a measurement record names it by, its family, and for a converted file the lineage
/// of its sources and the converter's recipe. Read by the downloader, the converters and the tests' goldens; never
/// by admission, which recognises a file by its own metadata whatever its bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReleasePin {
    label: &'static str,
    family: crate::ModelFamily,
    bytes: u64,
    sha256: [u8; 32],
    tensors: usize,
    lineage: Option<&'static WeightLineage>,
    rebuilt_from: Option<&'static PublishedRebuild>,
    recipe: Option<ConversionRecipe>,
}

impl ReleasePin {
    /// The label a measurement record names this release by (`ADR-0003`'s labels for the matrix's models).
    #[must_use]
    pub const fn label(&self) -> &'static str {
        self.label
    }

    /// The family the release's file is recognised as.
    #[must_use]
    pub const fn family(&self) -> crate::ModelFamily {
        self.family
    }

    /// The architecture prefix of the release's metadata keys.
    #[must_use]
    pub const fn architecture(&self) -> &'static str {
        self.family.architecture()
    }

    /// The served file's exact length.
    #[must_use]
    pub const fn file_len(&self) -> u64 {
        self.bytes
    }

    /// The served file's exact SHA-256.
    #[must_use]
    pub const fn sha256(&self) -> [u8; 32] {
        self.sha256
    }

    /// The served file's tensor count.
    #[must_use]
    pub const fn tensor_count(&self) -> usize {
        self.tensors
    }

    /// **Where a converted file's weights came from and what was done to them**: the exact source files by length
    /// and SHA-256, the transformation and the quality profile it was measured against; `None` for a file served as
    /// published.
    #[must_use]
    pub const fn lineage(&self) -> Option<&'static WeightLineage> {
        self.lineage
    }

    /// **The published file a download rebuilds the served file from**, where the lineage's own sources are not all
    /// on the hub.
    #[must_use]
    pub const fn rebuilt_from(&self) -> Option<&'static PublishedRebuild> {
        self.rebuilt_from
    }

    /// The converter's recipe, for a converted file.
    #[must_use]
    pub const fn recipe(&self) -> Option<ConversionRecipe> {
        self.recipe
    }
}

/// **The catalogued releases' pins.**
pub mod releases {
    use super::{ConversionRecipe, GemmaGguf, ReleasePin, hex_digest};

    pub const BIELIK_11B_Q4_K_M: ReleasePin = ReleasePin {
        label: "bielik-11b",
        family: crate::ModelFamily::LlamaDense,
        bytes: 6_724_051_584,
        sha256: super::BIELIK_SHA256,
        tensors: 453,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// The 40-layer Bielik of the same mix, kept as its own entry because the frozen contract is
    /// an exact identity and the two files are different files.
    pub const BIELIK_7B_Q4_K_M: ReleasePin = ReleasePin {
        label: "bielik-7b",
        family: crate::ModelFamily::LlamaDense,
        bytes: 4_501_556_256,
        sha256: super::BIELIK_7B_SHA256,
        tensors: 363,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    pub const QWEN36_27B_NVFP4: ReleasePin = ReleasePin {
        label: "qwen36-27b",
        family: crate::ModelFamily::Qwen35Hybrid,
        bytes: 18_207_473_312,
        sha256: super::QWEN_SHA256,
        tensors: 1_378,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// Qwen 3.8 27B in the `Q4_K_M` mix. Sixty-four blocks of which every fourth is gated full
    /// attention and the rest are gated linear recurrence, so the file carries two block layouts
    /// and three quantizations at once.
    pub const QWEN38_27B_Q4_K_M: ReleasePin = ReleasePin {
        label: "qwen38-27b",
        family: crate::ModelFamily::Qwen35Hybrid,
        bytes: 18_973_870_432,
        sha256: super::QWEN_38_27B_SHA256,
        tensors: 851,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// The stock `Q4_K_M` of the same model as published by `lmstudio-community` (866 tensors: the
    /// 851 text tensors and the multi-token-prediction block 64), the file the Apple backend runs.
    pub const QWEN38_27B_STOCK_Q4_K_M: ReleasePin = ReleasePin {
        label: "qwen38-27b-stock",
        family: crate::ModelFamily::Qwen35Hybrid,
        bytes: 16_810_714_336,
        sha256: super::QWEN_38_27B_STOCK_SHA256,
        tensors: 866,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// **Qwen 3.8 27B in AMD's Quark W4A4 MXFP4 export** (`amd/Qwen3.8-27B-Quark-AWQ-MXFP4`,
    /// TF-P02-095), converted exactly: the `Q4_K_M` model's hybrid block, every decoder matrix MXFP4
    /// (E2M1 codes under an E8M0 scale per 32) with activations quantized MXFP4 per 32 at run time,
    /// the embedding and head BF16 as published.
    pub const QWEN38_27B_MXFP4: ReleasePin = ReleasePin {
        label: "qwen38-27b-mxfp4",
        family: crate::ModelFamily::Qwen35Hybrid,
        bytes: super::QWEN_38_27B_MXFP4.0,
        sha256: super::QWEN_38_27B_MXFP4.1,
        tensors: 851,
        lineage: Some(&super::QWEN_38_27B_MXFP4_LINEAGE),
        rebuilt_from: Some(&super::QWEN_38_27B_MXFP4_PUBLISHED),
        recipe: Some(ConversionRecipe::QuarkMxfp4),
    };

    /// Jina embeddings v5 small, retrieval adapter, in the `Q5_K_M` mix (TF-P02-079). A dense
    /// `qwen3` block — per-head query and key norms, a tied head — run as an encoder: its answer is
    /// the last position's hidden state, never a generated token.
    pub const JINA_V5_SMALL_Q5_K_M: ReleasePin = ReleasePin {
        label: "jina-v5-small",
        family: crate::ModelFamily::Qwen3Dense,
        bytes: 444_415_360,
        sha256: super::JINA_V5_SMALL_SHA256,
        tensors: 310,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// Qwen3-Reranker 0.6B in the `Q5_K_M` mix (TF-P02-079). The same dense `qwen3` block; its
    /// answer is the last position's `yes` and `no` logits.
    pub const QWEN3_RERANKER_06B_Q5_K_M: ReleasePin = ReleasePin {
        label: "qwen3-reranker-06b",
        family: crate::ModelFamily::Qwen3Dense,
        bytes: 445_856_096,
        sha256: super::QWEN3_RERANKER_SHA256,
        tensors: 310,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// Jina embeddings v5 small, retrieval adapter, from **jina's MLX repository at 4 bits**,
    /// converted exactly (ADR-0016 amendment of 2026-10-07, MLX serving): every matrix MLX's own
    /// affine codes, scales and biases, unchanged. The same block and answer as
    /// [`Self::JinaV5SmallRetrievalQ8`].
    pub const JINA_V5_SMALL_RETRIEVAL_MLX_4BIT: ReleasePin = ReleasePin {
        label: "jina-v5-small-mlx-4bit",
        family: crate::ModelFamily::Qwen3Dense,
        bytes: super::JINA_V5_SMALL_RETRIEVAL_MLX_4BIT.0,
        sha256: super::JINA_V5_SMALL_RETRIEVAL_MLX_4BIT.1,
        tensors: 704,
        lineage: Some(&super::JINA_V5_SMALL_RETRIEVAL_MLX_4BIT_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::Encoder {
            last_position_pooling: true,
        }),
    };

    /// The same at **8 bits**, from the same repository and revision.
    pub const JINA_V5_SMALL_RETRIEVAL_MLX_8BIT: ReleasePin = ReleasePin {
        label: "jina-v5-small-mlx-8bit",
        family: crate::ModelFamily::Qwen3Dense,
        bytes: super::JINA_V5_SMALL_RETRIEVAL_MLX_8BIT.0,
        sha256: super::JINA_V5_SMALL_RETRIEVAL_MLX_8BIT.1,
        tensors: 704,
        lineage: Some(&super::JINA_V5_SMALL_RETRIEVAL_MLX_8BIT_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::Encoder {
            last_position_pooling: true,
        }),
    };

    /// Jina embeddings v5 small, retrieval adapter, **converted from its pinned BF16 safetensors
    /// release to `Q8_0`** (TF-P02-079 slice 4, PM decisions 1 and 2 of 2026-10-06). The same block
    /// and answer as [`Self::JinaV5SmallQ5Km`]; its weights' history is [`Self::lineage`].
    pub const JINA_V5_SMALL_RETRIEVAL_Q8_0: ReleasePin = ReleasePin {
        label: "jina-v5-small-q8",
        family: crate::ModelFamily::Qwen3Dense,
        bytes: super::JINA_V5_SMALL_RETRIEVAL_Q8_LEN,
        sha256: super::JINA_V5_SMALL_RETRIEVAL_Q8_SHA256,
        tensors: 310,
        lineage: Some(&super::JINA_V5_SMALL_RETRIEVAL_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::Encoder {
            last_position_pooling: true,
        }),
    };

    /// Qwen3-Reranker 0.6B **converted from its pinned BF16 safetensors release to `Q8_0`**
    /// (TF-P02-079 slice 4). The same block and answer as [`Self::Qwen3Reranker06BQ5Km`].
    pub const QWEN3_RERANKER_06B_Q8_0: ReleasePin = ReleasePin {
        label: "qwen3-reranker-06b-q8",
        family: crate::ModelFamily::Qwen3Dense,
        bytes: super::QWEN3_RERANKER_06B_Q8_LEN,
        sha256: super::QWEN3_RERANKER_06B_Q8_SHA256,
        tensors: 310,
        lineage: Some(&super::QWEN3_RERANKER_06B_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::Encoder {
            last_position_pooling: false,
        }),
    };

    /// Jina embeddings v5 small, **text-matching** adapter, converted to `Q8_0`: its own weights,
    /// the retrieval model's shape and answer.
    pub const JINA_V5_SMALL_TEXT_MATCHING_Q8_0: ReleasePin = ReleasePin {
        label: "jina-v5-small-text-matching-q8",
        family: crate::ModelFamily::Qwen3Dense,
        bytes: super::JINA_V5_SMALL_TEXT_MATCHING_Q8.0,
        sha256: super::JINA_V5_SMALL_TEXT_MATCHING_Q8.1,
        tensors: 310,
        lineage: Some(&super::JINA_V5_SMALL_TEXT_MATCHING_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::Encoder {
            last_position_pooling: true,
        }),
    };

    /// **jina-reranker-v3** converted to `Q8_0`: a listwise reranker over the dense `qwen3` block.
    /// Its answer is the hidden state at each document's marker and at the query's, through the
    /// projector the file carries as two `F32` tensors, scored by cosine on the host.
    pub const JINA_RERANKER_V3_Q8_0: ReleasePin = ReleasePin {
        label: "jina-reranker-v3-q8",
        family: crate::ModelFamily::Qwen3Dense,
        bytes: super::JINA_RERANKER_V3_Q8.0,
        sha256: super::JINA_RERANKER_V3_Q8.1,
        tensors: 312,
        lineage: Some(&super::JINA_RERANKER_V3_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::Encoder {
            last_position_pooling: false,
        }),
    };

    /// jina-reranker-v3 **from jina's MLX repository** (the same BF16 weights, the projector in a
    /// separate F32 file), converted to `Q8_0`.
    pub const JINA_RERANKER_V3_MLX_Q8_0: ReleasePin = ReleasePin {
        label: "jina-reranker-v3-mlx-q8",
        family: crate::ModelFamily::Qwen3Dense,
        bytes: super::JINA_RERANKER_V3_MLX_Q8.0,
        sha256: super::JINA_RERANKER_V3_MLX_Q8.1,
        tensors: 312,
        lineage: Some(&super::JINA_RERANKER_V3_MLX_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::Encoder {
            last_position_pooling: false,
        }),
    };

    /// Qwen3-Reranker 4B converted to `Q8_0`: 36 layers of width 2560, 32 query heads.
    pub const QWEN3_RERANKER_4B_Q8_0: ReleasePin = ReleasePin {
        label: "qwen3-reranker-4b-q8",
        family: crate::ModelFamily::Qwen3Dense,
        bytes: super::QWEN3_RERANKER_4B_Q8.0,
        sha256: super::QWEN3_RERANKER_4B_Q8.1,
        tensors: 398,
        lineage: Some(&super::QWEN3_RERANKER_4B_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::Encoder {
            last_position_pooling: false,
        }),
    };

    /// **Qwen3.5 0.8B** in the `Q4_K_M` mix, `unsloth/Qwen3.5-0.8B-GGUF` at
    /// `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0` (ADR-0016 amendment of 2026-10-06, TF-P02-077):
    /// the 27B's hybrid block — every fourth layer gated full attention, the rest the gated delta
    /// rule — at 24 layers of width 1024, with `Q5_K` matrices and the head tied to its `Q6_K`
    /// embedding.
    pub const QWEN35_08B_Q4_K_M: ReleasePin = ReleasePin {
        label: "qwen35-08b",
        family: crate::ModelFamily::Qwen35Hybrid,
        bytes: 532_517_120,
        sha256: super::QWEN35_08B_SHA256,
        tensors: 320,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// **Qwen3.5 4B** in the `Q4_K_M` mix, `unsloth/Qwen3.5-4B-GGUF` at
    /// `e87f176479d0855a907a41277aca2f8ee7a09523`: the same block at 32 layers of width 2560, 32
    /// recurrent value heads over 16 key heads.
    pub const QWEN35_4B_Q4_K_M: ReleasePin = ReleasePin {
        label: "qwen35-4b",
        family: crate::ModelFamily::Qwen35Hybrid,
        bytes: 2_740_937_888,
        sha256: super::QWEN35_4B_SHA256,
        tensors: 426,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// **NVIDIA llama-nemotron-embed-1b-v2** converted to `Q8_0` (TF-P02-079, PM decision C): a
    /// Llama 3.2 1B block run **bidirectionally** — every position sees every other — with Llama-3
    /// rotary scaling, answered as the mean of every position's final hidden state. Admitted under
    /// its own named tolerance, recorded in its lineage.
    pub const NEMOTRON_EMBED_1B_Q8_0: ReleasePin = ReleasePin {
        label: "nemotron-embed-1b-q8",
        family: crate::ModelFamily::LlamaBidirectional,
        bytes: super::NEMOTRON_EMBED_Q8.0,
        sha256: super::NEMOTRON_EMBED_Q8.1,
        tensors: 147,
        lineage: Some(&super::NEMOTRON_EMBED_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::Encoder {
            last_position_pooling: false,
        }),
    };

    /// **NVIDIA llama-nemotron-rerank-1b-v2** converted to `Q8_0`: the same block; its answer is the
    /// mean of every position's final hidden state through a one-row score head the file carries
    /// as `F32` for the host.
    pub const NEMOTRON_RERANK_1B_Q8_0: ReleasePin = ReleasePin {
        label: "nemotron-rerank-1b-q8",
        family: crate::ModelFamily::LlamaBidirectional,
        bytes: super::NEMOTRON_RERANK_Q8.0,
        sha256: super::NEMOTRON_RERANK_Q8.1,
        tensors: 148,
        lineage: Some(&super::NEMOTRON_RERANK_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::Encoder {
            last_position_pooling: false,
        }),
    };

    /// The pinned ggml-org Gemma text Q8 GGUF with its BF16 per-layer projection converted to Q8.
    pub const EMBEDDINGGEMMA2_Q8_0: ReleasePin = ReleasePin {
        label: "embeddinggemma-2-q8",
        family: crate::ModelFamily::GemmaEmbedding2,
        bytes: 303_957_984,
        sha256: hex_digest(b"1adbe4eb7d262c31f1a6a0cb2524871bc11351ec93d213041795fa1829b44522"),
        tensors: 413,
        lineage: Some(&super::GEMMA_EMBEDDING2_Q8_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::GemmaGguf(GemmaGguf::KeepQ8)),
    };

    /// **The `unsloth` EmbeddingGemma 2 `UD-Q4_K_XL` file as published** (TF-P02-089, ADR-0016
    /// amendment of 2026-10-07: the K-quant row set), `unsloth/embeddinggemma-2-GGUF` at
    /// `031f0d4b35536f69ab3509d4893c923264fcf253`. The same 413 tensors as the Q8 file, mixed:
    /// F32 norms, `Q8_0` for the per-layer gate and projection, `Q4_K` for the matrices and the
    /// embedding, `Q5_K` for the per-layer input projection and `Q6_K` for `output.weight`.
    pub const EMBEDDINGGEMMA2_UD_Q4_K_XL: ReleasePin = ReleasePin {
        label: "embeddinggemma-2-ud-q4-k-xl",
        family: crate::ModelFamily::GemmaEmbedding2,
        bytes: 175_673_856,
        sha256: hex_digest(b"ea905fd08e8061db77a0031cbb5096d459d7cfd2bdd0ad2ba66e483f16719493"),
        tensors: 413,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// **The `unsloth` EmbeddingGemma 2 `UD-Q5_K_XL` file as published** (TF-P02-089), the same
    /// revision: `Q5_K` for the embedding and the matrices (twelve layers' `attn_v` and `ffn_down`
    /// promoted to `Q6_K`), `Q6_K` for the per-layer input projection and `output.weight`, `Q8_0`
    /// for the per-layer gate and projection, `F32` norms.
    pub const EMBEDDINGGEMMA2_UD_Q5_K_XL: ReleasePin = ReleasePin {
        label: "embeddinggemma-2-ud-q5-k-xl",
        family: crate::ModelFamily::GemmaEmbedding2,
        bytes: 210_055_680,
        sha256: hex_digest(b"a9d7a3b7eb421113f05e964e10882676f10fff83811b7876d5bb983db7c7ac41"),
        tensors: 413,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// **The `unsloth` `UD-Q6_K_XL` file with its one BF16 tensor converted to `Q8_0`**
    /// (TF-P02-089, ADR-0016 amendment of 2026-10-07 section 7, option A): `per_layer_model_proj`,
    /// the file's only 16-bit tensor, becomes `Q8_0` and every other tensor (`Q6_K` embedding and
    /// matrices and head, `Q8_0` gates and projections, `F32` norms) is copied byte for byte.
    pub const EMBEDDINGGEMMA2_UD_Q6_K_XL_Q8_PLE: ReleasePin = ReleasePin {
        label: "embeddinggemma-2-ud-q6-k-xl-q8-ple",
        family: crate::ModelFamily::GemmaEmbedding2,
        bytes: 242_914_560,
        sha256: hex_digest(b"189c2427bdce956a79714da413953748e860591be3180aca91cf9684a1063930"),
        tensors: 413,
        lineage: Some(&super::GEMMA_EMBEDDING2_UD_Q6_K_XL_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::GemmaGguf(GemmaGguf::KeepQ6K)),
    };

    /// **The `ggml-org` EmbeddingGemma 2 BF16 GGUF converted** (TF-P02-089, ADR-0016 amendment of
    /// 2026-10-07 section 7, option A): every BF16 matrix, the embedding and the per-layer
    /// projection become `Q8_0` (the rounding `llama-quantize` makes), the host's `output.weight`
    /// is widened to `F32` exactly, the `F32` norms are copied. The same weights as the published
    /// `Q8_0` file's, from the 16-bit source.
    pub const EMBEDDINGGEMMA2_BF16_Q8_0: ReleasePin = ReleasePin {
        label: "embeddinggemma-2-bf16-q8",
        family: crate::ModelFamily::GemmaEmbedding2,
        bytes: 305_113_120,
        sha256: hex_digest(b"43eddd0c42c12d6eae7ddd68f4fdf5bb47ea2d5f335b727fee7ec6db05840bf0"),
        tensors: 413,
        lineage: Some(&super::GEMMA_EMBEDDING2_BF16_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::GemmaGguf(GemmaGguf::FromBf16)),
    };

    /// **The official `google/embeddinggemma-2` safetensors converted** (TF-P02-089, option A):
    /// the text model's 413 tensors out of the composite release's file, every matrix, the
    /// embedding and the per-layer projection `Q8_0`, `output.weight` widened to `F32`, the norms
    /// and the layer scalars widened to `F32`; the metadata and the tokenizer are the `ggml-org` BF16
    /// GGUF's, verified against the same release, pinned beside the weights.
    pub const EMBEDDINGGEMMA2_SAFETENSORS_Q8_0: ReleasePin = ReleasePin {
        label: "embeddinggemma-2-safetensors-q8",
        family: crate::ModelFamily::GemmaEmbedding2,
        bytes: 305_113_312,
        sha256: hex_digest(b"aa3e66f30848b1f55b09be82d156d3ca1d0435986389fe44f8dc5c55f5b680b0"),
        tensors: 413,
        lineage: Some(&super::GEMMA_EMBEDDING2_SAFETENSORS_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::GemmaSafetensors),
    };

    /// **The `mlx-community/embeddinggemma-2-4bit` MLX release converted exactly** (TF-P02-089,
    /// ADR-0016 amendment of 2026-10-07, MLX serving): every text matrix, the embedding, the
    /// per-layer projection and the host's `output.weight` as MLX's own 4-bit affine codes with
    /// their scales and biases beside them, unchanged; the norms and layer scalars widened to `F32`.
    pub const EMBEDDINGGEMMA2_MLX_4BIT: ReleasePin = ReleasePin {
        label: "embeddinggemma-2-mlx-4bit",
        family: crate::ModelFamily::GemmaEmbedding2,
        bytes: 168521952,
        sha256: hex_digest(b"5f8fe6fd2915e12955e19aa474c965db6657022ffb5679bee3b2ba7b3783bca6"),
        tensors: 851,
        lineage: Some(&super::GEMMA_EMBEDDING2_MLX_4BIT_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::GemmaMlx),
    };

    /// **The `mlx-community/embeddinggemma-2-5bit` MLX release converted exactly** (TF-P02-089,
    /// ADR-0016 amendment of 2026-10-07, MLX serving): every text matrix, the embedding, the
    /// per-layer projection and the host's `output.weight` as MLX's own 5-bit affine codes with
    /// their scales and biases beside them, unchanged; the norms and layer scalars widened to `F32`.
    pub const EMBEDDINGGEMMA2_MLX_5BIT: ReleasePin = ReleasePin {
        label: "embeddinggemma-2-mlx-5bit",
        family: crate::ModelFamily::GemmaEmbedding2,
        bytes: 202387680,
        sha256: hex_digest(b"04487642063884c7484c95b5c90f07726d5bf038445336cc2e029d1818517098"),
        tensors: 851,
        lineage: Some(&super::GEMMA_EMBEDDING2_MLX_5BIT_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::GemmaMlx),
    };

    /// **The `mlx-community/embeddinggemma-2-6bit` MLX release converted exactly** (TF-P02-089,
    /// ADR-0016 amendment of 2026-10-07, MLX serving): every text matrix, the embedding, the
    /// per-layer projection and the host's `output.weight` as MLX's own 6-bit affine codes with
    /// their scales and biases beside them, unchanged; the norms and layer scalars widened to `F32`.
    pub const EMBEDDINGGEMMA2_MLX_6BIT: ReleasePin = ReleasePin {
        label: "embeddinggemma-2-mlx-6bit",
        family: crate::ModelFamily::GemmaEmbedding2,
        bytes: 236253408,
        sha256: hex_digest(b"0bb585a2be92f16aadc6484244eae61e94e3d278dd68bf9feb79e911accd0001"),
        tensors: 851,
        lineage: Some(&super::GEMMA_EMBEDDING2_MLX_6BIT_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::GemmaMlx),
    };

    /// **The `mlx-community/embeddinggemma-2-8bit` MLX release converted exactly** (TF-P02-089,
    /// ADR-0016 amendment of 2026-10-07, MLX serving): every text matrix, the embedding, the
    /// per-layer projection and the host's `output.weight` as MLX's own 8-bit affine codes with
    /// their scales and biases beside them, unchanged; the norms and layer scalars widened to `F32`.
    pub const EMBEDDINGGEMMA2_MLX_8BIT: ReleasePin = ReleasePin {
        label: "embeddinggemma-2-mlx-8bit",
        family: crate::ModelFamily::GemmaEmbedding2,
        bytes: 303984832,
        sha256: hex_digest(b"b12193ddbdb2b58a2a91a48abe9f0f11921f114c5c572fd1d2ace5e9c7721dc1"),
        tensors: 851,
        lineage: Some(&super::GEMMA_EMBEDDING2_MLX_8BIT_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::GemmaMlx),
    };

    /// **OLMoE-1B-7B-0924-Instruct in the `Q4_K_M` mix** (ADR-0066): sixteen layers of dense
    /// attention (16 heads of 128, every head its own key head, a norm over the whole projected
    /// query and key) and a routed feed-forward of 64 experts, 8 used a token. 195 tensors: twelve
    /// a layer (the experts' three are three-dimensional, `[in, out, 64]`), the embedding, the
    /// output norm and an untied head.
    pub const OLMOE_1B_7B_Q4_K_M: ReleasePin = ReleasePin {
        label: "olmoe-1b-7b",
        family: crate::ModelFamily::OlmoeRouted,
        bytes: 4_213_512_672,
        sha256: super::OLMOE_1B_7B_SHA256,
        tensors: 195,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// **Qwen 3.8 27B from unsloth's NVFP4 safetensors export** (`unsloth/Qwen3.8-27B-NVFP4`,
    /// TF-P02-139), converted: the `Q4_K_M` model's hybrid block under the `amd-qwen36-nvfp4`
    /// resident profile, layers 0-55's feed-forward matrices NVFP4 exactly as published (E2M1
    /// codes, an E4M3 scale per 16, a tensor scale), every other matrix, the embedding and the
    /// head `Q8_0` from the release's E4M3 or BF16.
    pub const QWEN38_27B_NVFP4: ReleasePin = ReleasePin {
        label: "qwen38-27b-nvfp4",
        family: crate::ModelFamily::Qwen35Hybrid,
        bytes: super::QWEN_38_27B_NVFP4.0,
        sha256: super::QWEN_38_27B_NVFP4.1,
        tensors: 1_452,
        lineage: Some(&super::QWEN_38_27B_NVFP4_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::CompressedNvfp4),
    };

    /// **`sdadas/polish-reranker-roberta-v3` with its weights as released** (TF-P02-104, ADR-0043 amendment of
    /// 2026-12-01): a RoBERTa-large post-norm cross-encoder, 24 layers of width 1024, learned absolute positions
    /// and no rotary. Every tensor `F32` as published; its one token type folded into the word table. Its answer is
    /// the first position's final hidden state through the two-layer classifier the file carries for the host.
    pub const POLISH_RERANKER_ROBERTA_V3_F32: ReleasePin = ReleasePin {
        label: "polish-reranker-roberta-v3",
        family: crate::ModelFamily::RobertaPostNorm,
        bytes: super::POLISH_RERANKER_F32.0,
        sha256: super::POLISH_RERANKER_F32.1,
        tensors: 392,
        lineage: Some(&super::POLISH_RERANKER_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::PostNormEncoder),
    };

    /// **Gemma 4 E2B, instruction-tuned, Google's QAT `Q4_0` GGUF as published** (ADR-0016 amendment of
    /// 2026-12-02, `google/gemma-4-E2B-it-qat-q4_0-gguf` at `675cff42a74c774d6cb76f76d8eacb49b48c9b93`): the text
    /// model only, 35 causal layers of width 1,536 (four sliding of 512 positions, then one full, seven times; the
    /// last 20 read the keys and values of an earlier layer and carry none), per-layer embeddings, a head tied to
    /// the `Q6_K` word table and soft-capped at 30. Admitted by identity; no engine serves it yet.
    pub const GEMMA4_E2B_QAT_Q4_0: ReleasePin = ReleasePin {
        label: "gemma-4-e2b-qat-q4-0",
        family: crate::ModelFamily::Gemma4Text,
        bytes: 3_349_516_256,
        sha256: super::GEMMA4_E2B_QAT_Q4_0_SHA256,
        tensors: 541,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// **Qwen3-Reranker 4B with every weight as released** (owner decision of 2026-12-02): the same release, block,
    /// tensor names, shapes and yes/no answer as [`Self::Qwen3Reranker4BQ8`], every matrix and the tied embedding
    /// `BF16` byte for byte, every norm widened to `F32` exactly. The identical-weights twin a comparison against
    /// PyTorch reads; no backend declares its `BF16` encoder product yet, so a load is refused by name.
    pub const QWEN3_RERANKER_4B_BF16: ReleasePin = ReleasePin {
        label: "qwen3-reranker-4b-bf16",
        family: crate::ModelFamily::Qwen3Dense,
        bytes: super::QWEN3_RERANKER_4B_BF16.0,
        sha256: super::QWEN3_RERANKER_4B_BF16.1,
        tensors: 398,
        lineage: Some(&super::QWEN3_RERANKER_4B_BF16_LINEAGE),
        rebuilt_from: None,
        recipe: Some(ConversionRecipe::Encoder {
            last_position_pooling: false,
        }),
    };

    /// **Gemma 4 E4B, instruction-tuned, Google's QAT `Q4_0` GGUF as published** (ADR-0016 amendment of
    /// 2026-12-02, slice 9; `google/gemma-4-E4B-it-qat-q4_0-gguf` at `4b4a2c1d584be7264f87aac328a1bc739ce81b6c`):
    /// E2B's architecture, tokenizer and template at 42 causal layers of width 2,560 (five sliding of 512
    /// positions, then one full, seven times; the last 18 read the keys and values of layers 22 and 23), one
    /// feed-forward width of 10,240, 8 query heads over 2 key/value heads, and a per-layer table 10,752 wide.
    pub const GEMMA4_E4B_QAT_Q4_0: ReleasePin = ReleasePin {
        label: "gemma-4-e4b-qat-q4-0",
        family: crate::ModelFamily::Gemma4Text,
        bytes: 5_154_941_280,
        sha256: super::GEMMA4_E4B_QAT_Q4_0_SHA256,
        tensors: 666,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// **Muse Glimmer 1.5 30B, Meta's INT4 file** (ADR-0016 amendment of 2026-12-19, profile kind 18;
    /// `meta-models/Muse-Glimmer-1.5-30B-GGUF` at `916bf4e6737f6e99751310a7d4c569f21da516aa`): the
    /// quantization-aware-trained weights stored without loss, every matrix `Q4_K` of one run a super-block (eight equal
    /// sub-scales and sub-mins), the norms `F32`; 52 layers of width 6,656, three sliding of 2,048 positions then one
    /// full, 32 query heads over 2 key/value heads of 128, an untied head over 202,048 words.
    pub const MUSE_GLIMMER_30B_INT4_Q4_K: ReleasePin = ReleasePin {
        label: "muse-glimmer-1.5-30b-int4-q4-k",
        family: crate::ModelFamily::MuseGlimmerText,
        bytes: 15_686_273_440,
        sha256: super::MUSE_GLIMMER_30B_INT4_Q4_K_SHA256,
        tensors: 731,
        lineage: None,
        rebuilt_from: None,
        recipe: None,
    };

    /// **Every catalogued release**, in the order the catalogue was first written in.
    pub const ALL: [&ReleasePin; 37] = [
        &BIELIK_11B_Q4_K_M,
        &BIELIK_7B_Q4_K_M,
        &QWEN36_27B_NVFP4,
        &QWEN38_27B_Q4_K_M,
        &QWEN38_27B_STOCK_Q4_K_M,
        &QWEN38_27B_MXFP4,
        &JINA_V5_SMALL_Q5_K_M,
        &QWEN3_RERANKER_06B_Q5_K_M,
        &JINA_V5_SMALL_RETRIEVAL_MLX_4BIT,
        &JINA_V5_SMALL_RETRIEVAL_MLX_8BIT,
        &JINA_V5_SMALL_RETRIEVAL_Q8_0,
        &QWEN3_RERANKER_06B_Q8_0,
        &JINA_V5_SMALL_TEXT_MATCHING_Q8_0,
        &JINA_RERANKER_V3_Q8_0,
        &JINA_RERANKER_V3_MLX_Q8_0,
        &QWEN3_RERANKER_4B_Q8_0,
        &QWEN35_08B_Q4_K_M,
        &QWEN35_4B_Q4_K_M,
        &NEMOTRON_EMBED_1B_Q8_0,
        &NEMOTRON_RERANK_1B_Q8_0,
        &EMBEDDINGGEMMA2_Q8_0,
        &EMBEDDINGGEMMA2_UD_Q4_K_XL,
        &EMBEDDINGGEMMA2_UD_Q5_K_XL,
        &EMBEDDINGGEMMA2_UD_Q6_K_XL_Q8_PLE,
        &EMBEDDINGGEMMA2_BF16_Q8_0,
        &EMBEDDINGGEMMA2_SAFETENSORS_Q8_0,
        &EMBEDDINGGEMMA2_MLX_4BIT,
        &EMBEDDINGGEMMA2_MLX_5BIT,
        &EMBEDDINGGEMMA2_MLX_6BIT,
        &EMBEDDINGGEMMA2_MLX_8BIT,
        &OLMOE_1B_7B_Q4_K_M,
        &QWEN38_27B_NVFP4,
        &POLISH_RERANKER_ROBERTA_V3_F32,
        &GEMMA4_E2B_QAT_Q4_0,
        &QWEN3_RERANKER_4B_BF16,
        &GEMMA4_E4B_QAT_Q4_0,
        &MUSE_GLIMMER_30B_INT4_Q4_K,
    ];
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every release is listed once, and no two share a label, a digest or a length and digest** (ADR-0070): the
    /// catalogue walks [`releases::ALL`], a record names a release by its label, and a download checks a digest.
    #[test]
    fn every_release_is_listed_once_with_its_own_label_and_digest() {
        let mut labels = std::collections::BTreeSet::new();
        let mut digests = std::collections::BTreeSet::new();
        for release in releases::ALL {
            assert!(labels.insert(release.label()), "{}", release.label());
            assert!(digests.insert(release.sha256()), "{}", release.label());
            assert!(
                release.file_len() > 0 && release.tensor_count() > 0,
                "{}",
                release.label()
            );
        }
        assert_eq!(labels.len(), 37);
    }

    /// **A converted release names its recipe, a published one none** (ADR-0070): the converters dispatch on the
    /// recipe, and a recipe without a lineage would convert from nothing.
    #[test]
    fn a_release_has_a_recipe_exactly_where_it_has_a_lineage() {
        for release in releases::ALL {
            assert_eq!(
                release.recipe().is_some(),
                release.lineage().is_some(),
                "{}",
                release.label()
            );
        }
        assert_eq!(
            releases::JINA_V5_SMALL_RETRIEVAL_Q8_0.recipe(),
            Some(ConversionRecipe::Encoder {
                last_position_pooling: true
            })
        );
        assert_eq!(
            releases::QWEN3_RERANKER_06B_Q8_0.recipe(),
            Some(ConversionRecipe::Encoder {
                last_position_pooling: false
            })
        );
    }

    /// **Only MXFP4 activations declare a default precision with a quality profile** (TF-P02-095 S21): the
    /// declaration follows from the activation format and from nothing else, and what it admits follows from the
    /// measurement.
    #[test]
    fn only_mxfp4_activations_declare_a_lossy_default() {
        assert_eq!(ActivationFormat::Working.default_precision(), None);
        // The 62-problem profiles admitted the FP8 prompt products, the FP8 decode head and the
        // FP8 cache; the declaration states the exact path's figure and the default's.
        let lineage = ActivationFormat::Mxfp4Block32
            .default_precision()
            .expect("declared");
        assert!(lineage.prompt_fp8 && lineage.decode_level == 1 && lineage.cache_fp8);
        for figure in ["exact 59/62", "58/62", "byte-identical"] {
            assert!(lineage.quality.measured.contains(figure), "{figure}");
        }
        assert_eq!(
            lineage.quality.evidence,
            "evidence/TF-P02-095/s21-precision/quality-cache-fp8.md"
        );
    }

    /// **No two profiles share an identity.** Admission looks a profile up by length; where two
    /// converted files share one (Jina's retrieval and text-matching adapters), the digest chooses,
    /// so length and digest together must differ.
    #[test]
    fn every_profile_has_its_own_identity() {
        for (index, profile) in releases::ALL.iter().enumerate() {
            for other in &releases::ALL[index + 1..] {
                assert_ne!(
                    profile.sha256(),
                    other.sha256(),
                    "{} {}",
                    profile.label(),
                    other.label()
                );
            }
        }
    }

    /// **A converted profile records its whole source**: the configuration, the tokenizer files
    /// and at least one safetensors file, each path once, under a full 40-character revision; a
    /// published profile records none.
    #[test]
    fn a_converted_profile_records_its_pinned_release() {
        for &&profile in &releases::ALL {
            let Some(lineage) = profile.lineage() else {
                assert!(
                    profile.family() != crate::ModelFamily::Qwen3Dense
                        || profile == releases::JINA_V5_SMALL_Q5_K_M
                        || profile == releases::QWEN3_RERANKER_06B_Q5_K_M
                );
                continue;
            };
            if profile.family() == crate::ModelFamily::GemmaEmbedding2 {
                // each converted Gemma identity pins one published GGUF (the `ggml-org` Q8_0 and
                // BF16 files, the `unsloth` `UD-Q6_K_XL` file)
                if matches!(
                    profile,
                    releases::EMBEDDINGGEMMA2_MLX_4BIT
                        | releases::EMBEDDINGGEMMA2_MLX_5BIT
                        | releases::EMBEDDINGGEMMA2_MLX_6BIT
                        | releases::EMBEDDINGGEMMA2_MLX_8BIT
                ) {
                    assert_eq!(lineage.files.len(), 2);
                    assert_eq!(lineage.files[0].path, "model.safetensors");
                    assert_eq!(lineage.files[1].path, "embeddinggemma-2-BF16.gguf");
                    assert_eq!(lineage.revision.len(), 40);
                    assert_eq!(lineage.transformation, WeightTransformation::MlxAffineExact);
                    assert_eq!(profile.tensor_count(), 851);
                    continue;
                }
                if profile == releases::EMBEDDINGGEMMA2_SAFETENSORS_Q8_0 {
                    // the official safetensors and the BF16 GGUF whose metadata it keeps
                    assert_eq!(lineage.files.len(), 2);
                    assert_eq!(lineage.files[0].path, "model.safetensors");
                    assert_eq!(lineage.files[1].path, "embeddinggemma-2-BF16.gguf");
                    assert_eq!(lineage.revision.len(), 40);
                    assert_eq!(profile.tensor_count(), 413);
                    continue;
                }
                assert_eq!(lineage.files.len(), 1);
                let (path, bytes) = match profile {
                    releases::EMBEDDINGGEMMA2_Q8_0 => ("embeddinggemma-2-Q8_0.gguf", 309_855_456),
                    releases::EMBEDDINGGEMMA2_BF16_Q8_0 => {
                        ("embeddinggemma-2-BF16.gguf", 557_950_176)
                    }
                    releases::EMBEDDINGGEMMA2_UD_Q6_K_XL_Q8_PLE => {
                        ("embeddinggemma-2-UD-Q6_K_XL.gguf", 248_812_032)
                    }
                    other => panic!("{other:?} is published, not converted"),
                };
                assert_eq!(lineage.files[0].path, path);
                assert_eq!(lineage.files[0].bytes, bytes);
                assert_eq!(lineage.revision.len(), 40);
                assert_eq!(profile.tensor_count(), 413);
                continue;
            }
            if profile == releases::QWEN38_27B_MXFP4 {
                // the Quark export's weights, configuration, tokenizer and template, and the
                // frozen `Q4_K_M` file whose metadata it keeps, under the export's revision
                assert_eq!(
                    lineage.transformation,
                    WeightTransformation::QuarkMxfp4Exact
                );
                assert_eq!(lineage.revision.len(), 40);
                let paths: Vec<&str> = lineage.files.iter().map(|file| file.path).collect();
                assert_eq!(
                    paths,
                    [
                        "model.safetensors",
                        "config.json",
                        "tokenizer.json",
                        "chat_template.jinja",
                        "qwen38-27b-Q4_K_M.gguf"
                    ]
                );
                let donor = &lineage.files[4];
                assert_eq!(donor.bytes, releases::QWEN38_27B_Q4_K_M.file_len());
                assert_eq!(donor.sha256, releases::QWEN38_27B_Q4_K_M.sha256());
                continue;
            }
            if profile == releases::QWEN38_27B_NVFP4 {
                // the release's two members and their index, its configuration, tokenizer and
                // template, and the frozen `Q4_K_M` file whose metadata it keeps
                assert_eq!(
                    lineage.transformation,
                    WeightTransformation::CompressedNvfp4
                );
                assert_eq!(lineage.revision.len(), 40);
                let paths: Vec<&str> = lineage.files.iter().map(|file| file.path).collect();
                assert_eq!(
                    paths,
                    [
                        "model.safetensors",
                        "model_mtp.safetensors",
                        "model.safetensors.index.json",
                        "config.json",
                        "tokenizer.json",
                        "chat_template.jinja",
                        "qwen38-27b-Q4_K_M.gguf"
                    ]
                );
                let donor = &lineage.files[6];
                assert_eq!(donor.bytes, releases::QWEN38_27B_Q4_K_M.file_len());
                assert_eq!(donor.sha256, releases::QWEN38_27B_Q4_K_M.sha256());
                continue;
            }
            assert_eq!(lineage.revision.len(), 40);
            if profile.family() == crate::ModelFamily::RobertaPostNorm {
                // the Polish reranker: every tensor `F32` as released
                assert_eq!(lineage.transformation, WeightTransformation::F32AsReleased);
                continue;
            }
            assert!(
                matches!(
                    profile.family(),
                    crate::ModelFamily::Qwen3Dense | crate::ModelFamily::LlamaBidirectional
                ),
                "{}",
                profile.label()
            );
            for required in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
                assert!(
                    lineage.files.iter().any(|file| file.path == required),
                    "{required}"
                );
            }
            assert!(
                lineage
                    .files
                    .iter()
                    .any(|file| file.path.ends_with(".safetensors"))
            );
            for (index, file) in lineage.files.iter().enumerate() {
                assert!(file.bytes > 0);
                assert!(
                    lineage.files[index + 1..]
                        .iter()
                        .all(|other| other.path != file.path)
                );
            }
            // An MLX release's quantized file is converted exactly, the 4B reranker's BF16 twin keeps every weight
            // as released; every other one goes through `Q8_0`.
            let exact = lineage
                .files
                .iter()
                .any(|file| file.path.ends_with("bit.safetensors"));
            assert_eq!(
                lineage.transformation,
                if exact {
                    WeightTransformation::MlxAffineExact
                } else if profile == releases::QWEN3_RERANKER_4B_BF16 {
                    WeightTransformation::Bf16AsReleased
                } else {
                    WeightTransformation::Q8_0FromSixteenBit
                }
            );
        }
    }

    /// **Gemma 4 E2B's QAT file is its own identity** (ADR-0016 amendment of 2026-12-02): the length, digest,
    /// tensor count and keys of the published file, and its family.
    #[test]
    fn gemma4_e2b_is_the_published_qat_file() {
        let gemma = releases::GEMMA4_E2B_QAT_Q4_0;
        assert_eq!(gemma.file_len(), 3_349_516_256);
        assert_eq!(gemma.sha256()[0], 0xfa);
        assert_eq!(gemma.sha256()[31], 0x34);
        assert_eq!(gemma.tensor_count(), 541);
        assert_eq!(gemma.architecture(), "gemma4");
        assert_eq!(gemma.family().source_model_type(), "gemma4");
        assert!(gemma.lineage().is_none());
        let e4b = releases::GEMMA4_E4B_QAT_Q4_0;
        for &&profile in &releases::ALL {
            let text = profile == gemma || profile == e4b;
            assert_eq!(
                profile.family() == crate::ModelFamily::Gemma4Text,
                text,
                "{profile:?}"
            );
        }
    }

    /// **Gemma 4 E4B's QAT file is its own identity** (ADR-0016 amendment of 2026-12-02, slice 9): the length,
    /// digest and tensor count of the published file; every key E2B's.
    #[test]
    fn gemma4_e4b_is_the_published_qat_file() {
        let e2b = releases::GEMMA4_E2B_QAT_Q4_0;
        let e4b = releases::GEMMA4_E4B_QAT_Q4_0;
        assert_eq!(e4b.file_len(), 5_154_941_280);
        assert_eq!(e4b.sha256()[0], 0x67);
        assert_eq!(e4b.sha256()[31], 0xee);
        assert_eq!(e4b.tensor_count(), 666);
        assert_eq!(e4b.architecture(), e2b.architecture());
        assert_eq!(
            e4b.family().source_model_type(),
            e2b.family().source_model_type()
        );
        assert!(e4b.lineage().is_none());
    }

    /// Moved here with the digests it decodes, unchanged, when the profiles left
    /// `tenta-model-formats` on 2026-08-22.
    #[test]
    fn frozen_hexadecimal_digests_decode_exactly() {
        assert_eq!(BIELIK_SHA256[0], 0xc1);
        assert_eq!(BIELIK_SHA256[31], 0xa8);
        assert_eq!(QWEN_SHA256[0], 0xd6);
        assert_eq!(QWEN_SHA256[31], 0x3a);
    }

    /// The identities the frozen contract is: six profiles, six lengths, six digests, no two the
    /// same. A duplicated length or digest would let one file be admitted as another.
    #[test]
    fn the_six_frozen_identities_are_six_distinct_identities() {
        let profiles = [
            releases::BIELIK_11B_Q4_K_M,
            releases::BIELIK_7B_Q4_K_M,
            releases::QWEN36_27B_NVFP4,
            releases::QWEN38_27B_Q4_K_M,
            releases::JINA_V5_SMALL_Q5_K_M,
            releases::QWEN3_RERANKER_06B_Q5_K_M,
        ];
        let mut lengths = std::collections::BTreeSet::new();
        let mut digests = std::collections::BTreeSet::new();
        for profile in profiles {
            assert!(
                lengths.insert(profile.file_len()),
                "{profile:?} shares a length"
            );
            assert!(
                digests.insert(profile.sha256()),
                "{profile:?} shares a digest"
            );
            assert!(profile.tensor_count() > 0);
        }
        assert_eq!(releases::BIELIK_11B_Q4_K_M.file_len(), 6_724_051_584);
        assert_eq!(releases::QWEN38_27B_Q4_K_M.tensor_count(), 851);
        assert_eq!(releases::BIELIK_11B_Q4_K_M.architecture(), "llama");
        assert_eq!(releases::QWEN36_27B_NVFP4.architecture(), "qwen35");
        assert_eq!(releases::JINA_V5_SMALL_Q5_K_M.architecture(), "qwen3");
        assert_eq!(releases::QWEN3_RERANKER_06B_Q5_K_M.tensor_count(), 310);
        assert_eq!(
            releases::JINA_V5_SMALL_Q5_K_M.family(),
            crate::ModelFamily::Qwen3Dense
        );
        assert_ne!(
            releases::QWEN38_27B_Q4_K_M.family(),
            crate::ModelFamily::Qwen3Dense
        );
    }
}
