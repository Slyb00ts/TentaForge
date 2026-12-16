// =============================================================================
// File: products.rs
// Description: Each backend's product table (ADR-0070): which encodings its kernels compute for a tensor of each role of each resident kind, natively or over a named temporary bridge, and the refusal by tensor, type and the types it computes otherwise.
// Example: ProductTable::of_backend(AMD_REALIZATION_ID, WeightBridges::NONE).check(kind, &tensors)?;
// =============================================================================

//! **What a backend computes, by tensor and type** (ADR-0070, item 7 of the decision). A recognised file says what its
//! tensors are; this table says which of their encodings a backend's kernels read for a resident kind, per role, so a
//! file whose type mix no kernel reads is refused at the load by the tensor's name, its type and the types the backend
//! computes there, never handed to a kernel that would misread it. The answer is native, a named temporary bridge
//! ([`WeightBridges`], dropped in the slice that lands the kernel), or that refusal.
//!
//! The rows are what each backend's loaders admit (its own load refusals stay as the second check) narrowed to what a
//! served release proved: a role's types are those its kernels read for that kind, and where the backends differ the
//! row differs (the dense engine's embedding gather on AMD, NVIDIA and the CPU reads `Q4_K` alone; the Apple GPU's reads
//! `Q6_K` rows too). Where an engine reads one tensor narrower than its role (NVIDIA's hybrid engine takes its first
//! feed-forward gate as the model's activation format and its convolution taps as `F32` rows), the row names that
//! tensor and its types, and a row may say what a head tied to the embedding is read in. A kind a backend lists no row
//! for is not checked here: its load is refused by name by the kind rules that already hold it
//! (`moe_artifact::routed_admission`, each backend's profile list).

use tenta_execution_artifact::ResidentProfileKind;

use crate::QuantizationType;
use crate::producer::{NativeEncodings, WeightBridges};
use crate::{ServingRefusal, ServingResult};

/// **A tensor's role in a product table**: what its kernels do with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorRole {
    /// A table rows are gathered from: `token_embd.weight`, `per_layer_token_embd.weight`, `position_embd.weight`.
    Embedding,
    /// The untied vocabulary head, `output.weight`.
    Head,
    /// Every other tensor of two or more dimensions: a matrix product's weights, a convolution's taps.
    Matrix,
    /// A matrix's own scales or offsets stored beside it (`.scales`, `.biases`, `.weight_scale`).
    Sidecar,
    /// A one-dimensional tensor: a norm, a bias, a tensor scale.
    Vector,
}

impl TensorRole {
    /// The role of the tensor `name` of `dimensions`.
    #[must_use]
    pub fn of(name: &str, dimensions: &[u64]) -> Self {
        if [".scales", ".biases", ".weight_scale"]
            .iter()
            .any(|suffix| name.ends_with(suffix))
        {
            Self::Sidecar
        } else if dimensions.len() < 2 {
            Self::Vector
        } else if matches!(
            name,
            "token_embd.weight" | "per_layer_token_embd.weight" | "position_embd.weight"
        ) {
            Self::Embedding
        } else if name == "output.weight" {
            Self::Head
        } else {
            Self::Matrix
        }
    }

    /// The word a refusal uses.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Embedding => "an embedding",
            Self::Head => "a head",
            Self::Matrix => "a matrix",
            Self::Sidecar => "a scale plane",
            Self::Vector => "a vector",
        }
    }
}

/// **How a backend computes a tensor of a type it admits.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorProduct {
    /// Its own kernel reads the encoding as released.
    Native,
    /// A named temporary bridge converts it at load to a step the backend has ([`WeightBridges`]).
    Bridge(&'static str),
}

/// The bridge that takes an FP8 E4M3 channel matrix (`I8` codes) as the resident `Q8_0` step.
pub const FP8_CHANNEL_TO_Q8_0: &str = "fp8-e4m3-channel to Q8_0";
/// The bridge that takes a BF16 matrix as the resident `Q8_0` step.
pub const BF16_TO_Q8_0: &str = "BF16 to Q8_0";

/// The types one role of one kind is computed in.
type RoleTypes = (TensorRole, &'static [QuantizationType]);

/// **A tensor an engine reads narrower than its role**: its name (one layer's, `blk.<n>.` written, matched whole; any
/// layer's, written without it, matched whole or past any `blk.<digits>.`), the word a refusal calls it and the types it
/// is computed in, natively (the bridges are the roles' alone). It is checked in place of its role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NamedTypes {
    name: &'static str,
    word: &'static str,
    types: &'static [QuantizationType],
}

impl NamedTypes {
    /// Whether this row is the tensor `tensor`'s: its whole name, or, for a row that names no layer, its name past a
    /// layer's `blk.<digits>.`.
    fn names(&self, tensor: &str) -> bool {
        tensor == self.name
            || !self.name.starts_with("blk.")
                && tensor
                    .strip_prefix("blk.")
                    .and_then(|rest| rest.split_once('.'))
                    .is_some_and(|(layer, rest)| {
                        !layer.is_empty()
                            && layer.bytes().all(|byte| byte.is_ascii_digit())
                            && rest == self.name
                    })
    }
}

/// **One resident kind's rows**: the types each role of it is computed in, the tensors read narrower than their role,
/// and, where it is set, the types a head tied to the embedding (a file with no `output.weight`) is read in, checked on
/// `token_embd.weight` beside its embedding row. A role absent here is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KindProducts {
    kind: ResidentProfileKind,
    roles: &'static [RoleTypes],
    named: &'static [NamedTypes],
    tied_head: Option<&'static [QuantizationType]>,
}

/// **A backend's product table**: its kinds' rows and the bridges its card crosses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProductTable {
    backend: &'static str,
    kinds: &'static [KindProducts],
    bridges: WeightBridges,
}

/// What a refusal says a role computes when the table lists none of its tensors.
const NOTHING: &str = "no type";
/// The word a refusal uses for a head tied to the embedding.
const TIED_HEAD: &str = "a tied head";

/// The types a refusal names, [`NOTHING`] for none.
fn listed(types: Option<&[QuantizationType]>) -> String {
    match types {
        Some(types) if !types.is_empty() => types
            .iter()
            .map(|quantization| quantization.name())
            .collect::<Vec<_>>()
            .join(", "),
        _ => NOTHING.to_owned(),
    }
}

impl ProductTable {
    /// **The table of the backend `backend_id`** (a realization id, `crate::graph`'s) on a card that crosses
    /// `bridges`. An unknown id lists no kind, so nothing is checked here and the backend's own load refuses.
    #[must_use]
    pub fn of_backend(backend_id: &str, bridges: WeightBridges) -> Self {
        let (backend, kinds): (&'static str, &'static [KindProducts]) = match backend_id {
            crate::graph::AMD_REALIZATION_ID => (crate::graph::AMD_REALIZATION_ID, AMD),
            crate::graph::NVIDIA_REALIZATION_ID => (crate::graph::NVIDIA_REALIZATION_ID, NVIDIA),
            crate::graph::APPLE_GPU_REALIZATION_ID => {
                (crate::graph::APPLE_GPU_REALIZATION_ID, APPLE_GPU)
            }
            crate::graph::CPU_REALIZATION_ID => (crate::graph::CPU_REALIZATION_ID, CPU),
            _ => ("an unknown backend", &[]),
        };
        Self {
            backend,
            kinds,
            bridges,
        }
    }

    /// The backend the table is of.
    #[must_use]
    pub const fn backend(&self) -> &'static str {
        self.backend
    }

    /// The bridges its card crosses, for the producer's layout of the bridged records.
    #[must_use]
    pub const fn bridges(&self) -> WeightBridges {
        self.bridges
    }

    /// The source encodings its encoders compute as released, for the producer: the dense `qwen3` encoder's `BF16`
    /// matrices where its row lists them.
    #[must_use]
    pub fn native(&self) -> NativeEncodings {
        NativeEncodings {
            qwen3_encoder_bf16: self
                .types(ResidentProfileKind::Qwen3Dense, TensorRole::Matrix)
                .is_some_and(|types| types.contains(&QuantizationType::Bf16)),
        }
    }

    fn rows(&self, kind: ResidentProfileKind) -> Option<&'static KindProducts> {
        self.kinds.iter().find(|row| row.kind == kind)
    }

    fn types(
        &self,
        kind: ResidentProfileKind,
        role: TensorRole,
    ) -> Option<&'static [QuantizationType]> {
        self.rows(kind)?
            .roles
            .iter()
            .find(|(listed, _)| *listed == role)
            .map(|(_, types)| *types)
    }

    fn named(&self, kind: ResidentProfileKind, tensor: &str) -> Option<&'static NamedTypes> {
        self.rows(kind)?
            .named
            .iter()
            .find(|named| named.names(tensor))
    }

    /// **How this backend computes the tensor `tensor` of a `kind` file**: by its named row where the kind's row names
    /// it (natively), else by its role's; `None` where it does not. A head tied to the embedding is a fact of the whole
    /// file, so [`Self::check`] alone weighs it.
    #[must_use]
    pub fn answer(
        &self,
        kind: ResidentProfileKind,
        tensor: &crate::TensorDescriptor,
    ) -> Option<TensorProduct> {
        let quantization = tensor.quantization;
        if let Some(named) = self.named(kind, &tensor.name) {
            return named
                .types
                .contains(&quantization)
                .then_some(TensorProduct::Native);
        }
        let role = TensorRole::of(&tensor.name, &tensor.dimensions);
        if !self.types(kind, role)?.contains(&quantization) {
            return None;
        }
        // the bridges are the NVFP4 profile's alone (`producer::bridge_sources`)
        let bridged = kind == ResidentProfileKind::Qwen36Nvfp4Mixed
            && role != TensorRole::Sidecar
            && role != TensorRole::Vector;
        Some(match quantization {
            QuantizationType::I8 if bridged && self.bridges.fp8_channel_to_q8_0 => {
                TensorProduct::Bridge(FP8_CHANNEL_TO_Q8_0)
            }
            QuantizationType::Bf16 if bridged && self.bridges.bf16_to_q8_0 => {
                TensorProduct::Bridge(BF16_TO_Q8_0)
            }
            _ => TensorProduct::Native,
        })
    }

    /// **Every tensor of a `kind` file checked against the table**, before any is read: the first tensor no kernel of
    /// this backend computes is refused by its name, its type and the types the backend computes for that role of
    /// that kind (for a tensor the row names, for that tensor; for the embedding of a file whose head is tied to it, for
    /// the tied head too). A kind the table lists no row for is left to the kind rules that refuse it.
    ///
    /// # Errors
    ///
    /// The refusal naming the tensor.
    pub fn check(
        &self,
        kind: ResidentProfileKind,
        tensors: &[crate::TensorDescriptor],
    ) -> ServingResult<()> {
        let Some(row) = self.rows(kind) else {
            return Ok(());
        };
        let tied = !tensors.iter().any(|tensor| tensor.name == "output.weight");
        for tensor in tensors {
            let quantization = tensor.quantization;
            let refused = self
                .answer(kind, tensor)
                .is_none()
                .then(|| match self.named(kind, &tensor.name) {
                    Some(named) => (named.word, Some(named.types)),
                    None => {
                        let role = TensorRole::of(&tensor.name, &tensor.dimensions);
                        (role.as_str(), self.types(kind, role))
                    }
                })
                .or_else(|| {
                    row.tied_head
                        .filter(|types| {
                            tied && tensor.name == "token_embd.weight"
                                && !types.contains(&quantization)
                        })
                        .map(|types| (TIED_HEAD, Some(types)))
                });
            if let Some((word, types)) = refused {
                return Err(ServingRefusal::ModelAdmissionRefused {
                    subject: "product table",
                    reason: format!(
                        "tensor {} is stored as {}; the {} backend computes {word} of a {kind:?} model in {}",
                        tensor.name,
                        quantization.name(),
                        self.backend,
                        listed(types),
                    ),
                });
            }
        }
        Ok(())
    }
}

use QuantizationType::{Bf16, F16, F32, I8, I32, Mxfp4, Nvfp4, Q4_0, Q4K, Q5K, Q6K, Q8_0};

const VECTORS: RoleTypes = (TensorRole::Vector, &[F32]);
/// The scale and offset planes of an MLX affine matrix.
const AFFINE_SIDECARS: RoleTypes = (TensorRole::Sidecar, &[F32, F16, Bf16]);
/// The scale and offset planes of an MLX affine matrix where the product reads them as the release's `BF16` words
/// (Gemma 4's program on NVIDIA): a release that stores them in another type is refused at admission by tensor and type.
const AFFINE_BF16_SIDECARS: RoleTypes = (TensorRole::Sidecar, &[Bf16]);

/// The dense decoder (Bielik) where its embedding gather reads `Q4_K` rows alone (AMD's `EmbedGather`, NVIDIA's dense
/// engine, the CPU's).
const DENSE_NATIVE_Q4K_GATHER: KindProducts = KindProducts {
    kind: ResidentProfileKind::DenseNative,
    roles: &[
        (TensorRole::Embedding, &[Q4K]),
        (TensorRole::Head, &[Q4K, Q6K]),
        (TensorRole::Matrix, &[Q4K, Q6K]),
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};
/// The dense decoder where its embedding reads `Q4_K` and `Q6_K` rows (the Apple GPU).
const DENSE_NATIVE: KindProducts = KindProducts {
    kind: ResidentProfileKind::DenseNative,
    roles: &[
        (TensorRole::Embedding, &[Q4K, Q6K]),
        (TensorRole::Head, &[Q4K, Q6K]),
        (TensorRole::Matrix, &[Q4K, Q6K]),
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};
/// The Qwen3.5 hybrid in its own K-quant mix; the convolution taps are `F32`.
const QWEN35_HYBRID: KindProducts = KindProducts {
    kind: ResidentProfileKind::Qwen35Hybrid,
    roles: &[
        (TensorRole::Embedding, &[Q4K, Q5K, Q6K, Q8_0]),
        (TensorRole::Head, &[Q6K, Q8_0]),
        (TensorRole::Matrix, &[Q4K, Q5K, Q6K, Q8_0, F32]),
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};
/// The mix AMD's mixed engine fixes (the kind is only recognised at it, `model::hybrid_kind`).
const QWEN38_MIXED: KindProducts = KindProducts {
    kind: ResidentProfileKind::Qwen38Mixed,
    roles: &[
        (TensorRole::Embedding, &[Q4K]),
        (TensorRole::Head, &[Q6K]),
        (TensorRole::Matrix, &[Q4K, Q6K, Q8_0, F32]),
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};
/// The NVFP4 profile: NVFP4 and `Q8_0` matrices, FP8 E4M3 channel matrices (`I8` codes, a `BF16` scale beside each)
/// and `BF16` gates and embedding, the last two over a bridge where the card's table names one.
const QWEN36_NVFP4: KindProducts = KindProducts {
    kind: ResidentProfileKind::Qwen36Nvfp4Mixed,
    roles: &[
        (TensorRole::Embedding, &[Q8_0, Bf16]),
        (TensorRole::Head, &[Q8_0, I8]),
        (TensorRole::Matrix, &[Nvfp4, Q8_0, I8, Bf16, F32]),
        (TensorRole::Sidecar, &[Bf16]),
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};
/// The Quark W4A4 export: MXFP4 matrices, a `BF16` embedding and head.
const QWEN38_MXFP4: KindProducts = KindProducts {
    kind: ResidentProfileKind::Qwen38Mxfp4,
    roles: &[
        (TensorRole::Embedding, &[Bf16]),
        (TensorRole::Head, &[Bf16]),
        (TensorRole::Matrix, &[Mxfp4, F32]),
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};
/// The dense `qwen3` encoder: K-quant and `Q8_0` files, MLX affine codes; the listwise projector is `F32`.
const QWEN3_DENSE: KindProducts = KindProducts {
    kind: ResidentProfileKind::Qwen3Dense,
    roles: &[
        (TensorRole::Embedding, &[Q6K, Q8_0, I32]),
        (TensorRole::Head, &[Q6K, Q8_0]),
        (TensorRole::Matrix, &[Q5K, Q6K, Q8_0, I32, F32]),
        AFFINE_SIDECARS,
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};
/// The dense `qwen3` encoder where it computes `BF16` as released (the Apple GPU).
const QWEN3_DENSE_BF16: KindProducts = KindProducts {
    kind: ResidentProfileKind::Qwen3Dense,
    roles: &[
        (TensorRole::Embedding, &[Q6K, Q8_0, I32, Bf16]),
        (TensorRole::Head, &[Q6K, Q8_0, Bf16]),
        (TensorRole::Matrix, &[Q5K, Q6K, Q8_0, I32, Bf16, F32]),
        AFFINE_SIDECARS,
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};
/// The Llama bidirectional encoder: `Q8_0` matrices, an `F32` score row.
const LLAMA_BIDIRECTIONAL: KindProducts = KindProducts {
    kind: ResidentProfileKind::LlamaBidirectional,
    roles: &[
        (TensorRole::Embedding, &[Q8_0]),
        (TensorRole::Matrix, &[Q8_0, F32]),
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};
/// EmbeddingGemma 2: K-quant and `Q8_0` files, MLX affine codes.
const GEMMA_EMBEDDING2: KindProducts = KindProducts {
    kind: ResidentProfileKind::GemmaEmbedding2,
    roles: &[
        (TensorRole::Embedding, &[Q4K, Q5K, Q6K, Q8_0, I32]),
        (TensorRole::Head, &[Q4K, Q5K, Q6K, Q8_0, I32]),
        (TensorRole::Matrix, &[Q4K, Q5K, Q6K, Q8_0, I32]),
        AFFINE_SIDECARS,
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};
/// OLMoE's routed experts: `Q4_K` and `Q6_K` planes, an `F32` router.
const ROUTED_EXPERTS: KindProducts = KindProducts {
    kind: ResidentProfileKind::RoutedExperts,
    roles: &[
        (TensorRole::Embedding, &[Q4K]),
        (TensorRole::Head, &[Q6K]),
        (TensorRole::Matrix, &[Q4K, Q6K, F32]),
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};
/// The post-norm encoder (the Polish reranker): `F32` throughout.
const POST_NORM: KindProducts = KindProducts {
    kind: ResidentProfileKind::PostNormEncoder,
    roles: &[
        (TensorRole::Embedding, &[F32]),
        (TensorRole::Matrix, &[F32]),
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};
/// Gemma 4's text decoder: `Q4_0` layer matrices, `Q6_K` embeddings (the head tied to the first), an `F16`
/// per-layer projection.
const GEMMA4_TEXT: KindProducts = KindProducts {
    kind: ResidentProfileKind::Gemma4Text,
    roles: &[
        (TensorRole::Embedding, &[Q6K]),
        (TensorRole::Matrix, &[Q4_0, F16]),
        VECTORS,
    ],
    named: &[],
    tied_head: None,
};

/// Gemma 4's text decoder on AMD's program: [`GEMMA4_TEXT`]'s, AMD's Quark MXFP4 release (ADR-0012 amendment of
/// 2026-12-07): MXFP4 layer matrices (their activations quantized MX FP4 at run time, as the release declares), the
/// word table and its tied head `BF16`, and `BF16` vectors; and a safetensors release's MLX affine matrices and word
/// table (code words `I32` with their sidecars, the affine resident products and gather the dense engine reads;
/// the release door's ADR-0016 amendment of 2026-12-07, its note of 2026-12-11); and a release's `BF16` matrices as
/// released (Google's Gemma 4 12B), the dense engine's exact `BF16` products in the resident layout (2026-12-15).
const GEMMA4_TEXT_AMD: KindProducts = KindProducts {
    kind: ResidentProfileKind::Gemma4Text,
    roles: &[
        (TensorRole::Embedding, &[Q6K, Bf16, I32]),
        (TensorRole::Matrix, &[Q4_0, F16, Mxfp4, I32, Bf16]),
        AFFINE_SIDECARS,
        (TensorRole::Vector, &[F32, Bf16]),
    ],
    named: &[],
    tied_head: None,
};

/// NVIDIA's hybrid engine reads a delta layer's convolution taps as `F32` rows and no other matrix in `F32`.
const CONVOLUTION_TAPS: NamedTypes = NamedTypes {
    name: "ssm_conv1d.weight",
    word: "a convolution's taps",
    types: &[F32],
};
/// The word for the first layer's feed-forward gate, whose type NVIDIA's hybrid engine takes as the model's activation
/// format (`Engine::build`).
const FIRST_GATE: &str = "the first layer's feed-forward gate";
/// The Qwen3.5 hybrid on NVIDIA's hybrid engine: the first layer's feed-forward gate is a K-quant (a `Q8_0` one is
/// refused at the build, a gate of a later layer is any matrix type), a head tied to the embedding is read from `Q6_K`
/// rows alone.
const QWEN35_HYBRID_NVIDIA: KindProducts = KindProducts {
    kind: ResidentProfileKind::Qwen35Hybrid,
    roles: &[
        (TensorRole::Embedding, &[Q4K, Q5K, Q6K, Q8_0]),
        (TensorRole::Head, &[Q6K, Q8_0]),
        (TensorRole::Matrix, &[Q4K, Q5K, Q6K, Q8_0]),
        VECTORS,
    ],
    named: &[
        NamedTypes {
            name: "blk.0.ffn_gate.weight",
            word: FIRST_GATE,
            types: &[Q4K, Q5K, Q6K],
        },
        CONVOLUTION_TAPS,
    ],
    tied_head: Some(&[Q6K]),
};
/// The fixed mix on NVIDIA's hybrid engine: no `F32` matrix but the convolution taps.
const QWEN38_MIXED_NVIDIA: KindProducts = KindProducts {
    kind: ResidentProfileKind::Qwen38Mixed,
    roles: &[
        (TensorRole::Embedding, &[Q4K]),
        (TensorRole::Head, &[Q6K]),
        (TensorRole::Matrix, &[Q4K, Q6K, Q8_0]),
        VECTORS,
    ],
    named: &[CONVOLUTION_TAPS],
    tied_head: None,
};
/// The NVFP4 profile on NVIDIA's hybrid engine: the first layer's feed-forward gate is NVFP4 (it selects the NVFP4
/// products; a bridged gate lands as `Q8_0`, which the build refuses), no `F32` matrix but the convolution taps, and no
/// head tied to a `Q8_0` or `BF16` embedding. The table knows no architecture: sm_86 and sm_89 have no block-scaled
/// matrix unit and refuse every NVFP4 matrix at the build, by its name.
const QWEN36_NVFP4_NVIDIA: KindProducts = KindProducts {
    kind: ResidentProfileKind::Qwen36Nvfp4Mixed,
    roles: &[
        (TensorRole::Embedding, &[Q8_0, Bf16]),
        (TensorRole::Head, &[Q8_0, I8]),
        (TensorRole::Matrix, &[Nvfp4, Q8_0, I8, Bf16]),
        (TensorRole::Sidecar, &[Bf16]),
        VECTORS,
    ],
    named: &[
        NamedTypes {
            name: "blk.0.ffn_gate.weight",
            word: FIRST_GATE,
            types: &[Nvfp4],
        },
        CONVOLUTION_TAPS,
    ],
    tied_head: Some(&[]),
};
/// The Quark W4A4 export on NVIDIA's hybrid engine: no `F32` matrix but the convolution taps, and no head tied to a
/// `BF16` embedding.
const QWEN38_MXFP4_NVIDIA: KindProducts = KindProducts {
    kind: ResidentProfileKind::Qwen38Mxfp4,
    roles: &[
        (TensorRole::Embedding, &[Bf16]),
        (TensorRole::Head, &[Bf16]),
        (TensorRole::Matrix, &[Mxfp4]),
        VECTORS,
    ],
    named: &[CONVOLUTION_TAPS],
    tied_head: Some(&[]),
};
/// The listwise projector a `qwen3` reranker carries for the host (`encoder_model::ListwiseProjector`), `F32`.
const LISTWISE_PROJECTOR: &str = "a listwise projector";
/// The dense `qwen3` encoder on NVIDIA's encoder: no `F32` matrix but the host's listwise projector. The encoder never
/// reads an `output.weight` (its head is tied to the embedding by the profile, `plugin::span`), so the head row is the
/// shared one: a file that ships the head loads, and the head stays unread.
const QWEN3_DENSE_NVIDIA: KindProducts = KindProducts {
    kind: ResidentProfileKind::Qwen3Dense,
    roles: &[
        (TensorRole::Embedding, &[Q6K, Q8_0, I32]),
        (TensorRole::Head, &[Q6K, Q8_0]),
        (TensorRole::Matrix, &[Q5K, Q6K, Q8_0, I32]),
        AFFINE_SIDECARS,
        VECTORS,
    ],
    named: &[
        NamedTypes {
            name: "projector.0.weight",
            word: LISTWISE_PROJECTOR,
            types: &[F32],
        },
        NamedTypes {
            name: "projector.2.weight",
            word: LISTWISE_PROJECTOR,
            types: &[F32],
        },
    ],
    tied_head: None,
};
/// Gemma 4's text decoder on the Apple GPU's program: [`GEMMA4_TEXT`]'s, and a safetensors release's MLX affine
/// matrices (code words `I32` with their sidecars, the affine resident products Qwen3 reads) and `BF16` vectors,
/// widened at upload.
const GEMMA4_TEXT_APPLE: KindProducts = KindProducts {
    kind: ResidentProfileKind::Gemma4Text,
    roles: &[
        (TensorRole::Embedding, &[Q6K, I32]),
        (TensorRole::Matrix, &[Q4_0, F16, I32]),
        AFFINE_SIDECARS,
        (TensorRole::Vector, &[F32, Bf16]),
    ],
    named: &[],
    tied_head: None,
};
/// The Llama bidirectional encoder on NVIDIA's encoder: no `F32` matrix but the host's score head
/// (`encoder_model::ScoreRow`).
const LLAMA_BIDIRECTIONAL_NVIDIA: KindProducts = KindProducts {
    kind: ResidentProfileKind::LlamaBidirectional,
    roles: &[
        (TensorRole::Embedding, &[Q8_0]),
        (TensorRole::Matrix, &[Q8_0]),
        VECTORS,
    ],
    named: &[NamedTypes {
        name: "cls.output.weight",
        word: "a score head",
        types: &[F32],
    }],
    tied_head: None,
};
/// Gemma 4's text decoder on NVIDIA's program: `Q4_0` layer matrices, `F16` in its per-layer projection alone, a
/// safetensors release's MLX affine matrices (code words `I32` with their sidecars, read as packed by the program's
/// affine products) and `BF16` vectors, widened at upload, and a Quark release's MXFP4 matrices (the block-scaled W4A4
/// products over MXFP4 activations, sm_121a's) and its `BF16` word table (the gather and the head's `BF16` product), and
/// a ModelOpt release's NVFP4 feed-forward matrices (the block-scaled W4A4 products over activations quantised under
/// the release's static scales, sm_121a's) and the `BF16` attention matrices it keeps (`bf16_gemm` over `f32` rows;
/// ADR-0012 amendment of 2026-12-11).
const GEMMA4_TEXT_NVIDIA: KindProducts = KindProducts {
    kind: ResidentProfileKind::Gemma4Text,
    roles: &[
        (TensorRole::Embedding, &[Q6K, I32, Bf16]),
        (TensorRole::Matrix, &[Q4_0, I32, Mxfp4, Nvfp4, Bf16]),
        AFFINE_BF16_SIDECARS,
        (TensorRole::Vector, &[F32, Bf16]),
    ],
    named: &[NamedTypes {
        name: "per_layer_model_proj.weight",
        word: "a per-layer projection",
        types: &[F16, I32],
    }],
    tied_head: None,
};

/// AMD: every kind, the routed experts included; its dense gather reads `Q4_K` rows alone.
const AMD: &[KindProducts] = &[
    DENSE_NATIVE_Q4K_GATHER,
    QWEN35_HYBRID,
    QWEN38_MIXED,
    QWEN36_NVFP4,
    QWEN38_MXFP4,
    QWEN3_DENSE,
    LLAMA_BIDIRECTIONAL,
    GEMMA_EMBEDDING2,
    ROUTED_EXPERTS,
    POST_NORM,
    GEMMA4_TEXT_AMD,
];
/// NVIDIA: no routed experts; its dense gather reads `Q4_K` rows alone, and its hybrid engine, encoder and Gemma 4
/// program each list only what they compute.
const NVIDIA: &[KindProducts] = &[
    DENSE_NATIVE_Q4K_GATHER,
    QWEN35_HYBRID_NVIDIA,
    QWEN38_MIXED_NVIDIA,
    QWEN36_NVFP4_NVIDIA,
    QWEN38_MXFP4_NVIDIA,
    QWEN3_DENSE_NVIDIA,
    LLAMA_BIDIRECTIONAL_NVIDIA,
    GEMMA_EMBEDDING2,
    POST_NORM,
    GEMMA4_TEXT_NVIDIA,
];
/// The Apple GPU: no routed experts; its dense `qwen3` encoder computes `BF16` as released.
const APPLE_GPU: &[KindProducts] = &[
    DENSE_NATIVE,
    QWEN35_HYBRID,
    QWEN38_MIXED,
    QWEN36_NVFP4,
    QWEN38_MXFP4,
    QWEN3_DENSE_BF16,
    LLAMA_BIDIRECTIONAL,
    GEMMA_EMBEDDING2,
    POST_NORM,
    GEMMA4_TEXT_APPLE,
];
/// The CPU: no mixed, NVFP4, MXFP4 or routed engine; its dense gather reads `Q4_K` rows alone.
const CPU: &[KindProducts] = &[
    DENSE_NATIVE_Q4K_GATHER,
    QWEN35_HYBRID,
    QWEN3_DENSE,
    LLAMA_BIDIRECTIONAL,
    GEMMA_EMBEDDING2,
    POST_NORM,
    GEMMA4_TEXT,
];

#[cfg(test)]
mod tests {
    use super::{BF16_TO_Q8_0, FP8_CHANNEL_TO_Q8_0, ProductTable, TensorProduct, TensorRole};
    use crate::producer::WeightBridges;
    use crate::{QuantizationType, TensorDescriptor};
    use tenta_execution_artifact::ResidentProfileKind;

    fn tensor(name: &str, dimensions: &[u64], quantization: QuantizationType) -> TensorDescriptor {
        TensorDescriptor {
            name: name.to_owned(),
            dimensions: dimensions.to_vec(),
            quantization,
            relative_offset: 0,
            byte_len: 0,
        }
    }

    fn table(backend: &str) -> ProductTable {
        ProductTable::of_backend(backend, WeightBridges::NONE)
    }

    /// A dense decoder (Bielik's tensor names) with its embedding stored as `embedding`.
    fn dense(embedding: QuantizationType) -> Vec<TensorDescriptor> {
        vec![
            tensor("token_embd.weight", &[4096, 32128], embedding),
            tensor("blk.0.attn_norm.weight", &[4096], QuantizationType::F32),
            tensor("blk.0.attn_q.weight", &[4096, 4096], QuantizationType::Q4K),
            tensor(
                "blk.0.ffn_down.weight",
                &[11264, 4096],
                QuantizationType::Q6K,
            ),
            tensor("output.weight", &[4096, 32128], QuantizationType::Q6K),
        ]
    }

    /// **A role is what a kernel does with the tensor**: the scale planes by suffix before the vector rule (an FP8
    /// channel scale is one-dimensional), the gathered tables and the untied head by name, every other two-dimensional
    /// tensor a matrix.
    #[test]
    fn a_tensors_role_is_read_from_its_name_and_rank() {
        assert_eq!(
            TensorRole::of("token_embd.weight", &[8, 8]),
            TensorRole::Embedding
        );
        assert_eq!(
            TensorRole::of("per_layer_token_embd.weight", &[8, 8]),
            TensorRole::Embedding
        );
        assert_eq!(TensorRole::of("output.weight", &[8, 8]), TensorRole::Head);
        assert_eq!(
            TensorRole::of("blk.3.ffn_up.weight", &[8, 8]),
            TensorRole::Matrix
        );
        assert_eq!(
            TensorRole::of("blk.3.ssm_conv1d.weight", &[4, 8]),
            TensorRole::Matrix
        );
        assert_eq!(
            TensorRole::of("blk.3.attn_q.weight_scale", &[8]),
            TensorRole::Sidecar
        );
        assert_eq!(
            TensorRole::of("blk.3.attn_q.scales", &[8, 8]),
            TensorRole::Sidecar
        );
        assert_eq!(
            TensorRole::of("blk.3.attn_norm.weight", &[8]),
            TensorRole::Vector
        );
        assert_eq!(
            TensorRole::of("blk.3.ffn_up.scale", &[1]),
            TensorRole::Vector
        );
    }

    /// **The dense engine's embedding gather on AMD, NVIDIA and the CPU reads `Q4_K` rows alone**: a file whose
    /// embedding is `Q6_K` is refused there by the tensor, its type and the types computed. On AMD and the CPU this is
    /// before a kernel could read its 210-byte blocks as 144-byte ones; NVIDIA's dense engine refuses it by name at the
    /// build, and its table now says so first. The Apple GPU gathers `Q6_K` rows and computes it. The `Q4_K` release
    /// passes everywhere.
    ///
    /// **Mutation caught.** AMD's, NVIDIA's or the CPU's table taking the wide dense row; a check that skips the
    /// embedding.
    #[test]
    fn a_dense_q6_k_embedding_is_refused_where_the_gather_reads_q4_k_alone() {
        let wide = dense(QuantizationType::Q6K);
        for backend in [
            crate::graph::AMD_REALIZATION_ID,
            crate::graph::NVIDIA_REALIZATION_ID,
            crate::graph::CPU_REALIZATION_ID,
        ] {
            let refusal = table(backend)
                .check(ResidentProfileKind::DenseNative, &wide)
                .expect_err("no Q6_K gather");
            assert!(
                refusal.to_string().contains(&format!(
                    "tensor token_embd.weight is stored as q6-k; the {backend} backend computes an embedding of a \
                     DenseNative model in q4-k"
                )),
                "{backend}: {refusal}"
            );
        }
        table(crate::graph::APPLE_GPU_REALIZATION_ID)
            .check(ResidentProfileKind::DenseNative, &wide)
            .expect("the Apple GPU gathers Q6_K rows");
        for backend in [
            crate::graph::AMD_REALIZATION_ID,
            crate::graph::NVIDIA_REALIZATION_ID,
            crate::graph::APPLE_GPU_REALIZATION_ID,
            crate::graph::CPU_REALIZATION_ID,
        ] {
            table(backend)
                .check(
                    ResidentProfileKind::DenseNative,
                    &dense(QuantizationType::Q4K),
                )
                .unwrap_or_else(|refusal| panic!("{backend}: {refusal}"));
        }
    }

    /// The refusal `backend`'s table gives a `kind` file of `tensors`, whole.
    fn refusal(backend: &str, kind: ResidentProfileKind, tensors: &[TensorDescriptor]) -> String {
        table(backend)
            .check(kind, tensors)
            .expect_err("refused")
            .to_string()
    }

    /// Every backend but NVIDIA computes `tensors` of `kind`.
    fn others_compute(kind: ResidentProfileKind, tensors: &[TensorDescriptor]) {
        for backend in [
            crate::graph::AMD_REALIZATION_ID,
            crate::graph::APPLE_GPU_REALIZATION_ID,
            crate::graph::CPU_REALIZATION_ID,
        ] {
            table(backend)
                .check(kind, tensors)
                .unwrap_or_else(|refusal| panic!("{backend}: {refusal}"));
        }
    }

    /// **NVIDIA's hybrid engine takes its first feed-forward gate as the model's activation format and refuses a
    /// `Q8_0` one at the build**: its table refuses it at admission by the tensor, its type and the gate's own types,
    /// where every other backend computes it. A later layer's `Q8_0` gate is an ordinary matrix there.
    ///
    /// **Mutation caught.** The gate row dropped (the matrix row's `q8-0` admits it again); a row keyed on every layer's
    /// gate; the named row leaking into AMD's, the Apple GPU's or the CPU's table.
    #[test]
    fn nvidia_refuses_a_q8_0_feed_forward_gate_of_a_hybrid_by_tensor_and_type() {
        let kind = ResidentProfileKind::Qwen35Hybrid;
        let file = [
            tensor("token_embd.weight", &[1024, 248_320], QuantizationType::Q6K),
            tensor(
                "blk.0.ffn_gate.weight",
                &[1024, 3584],
                QuantizationType::Q8_0,
            ),
        ];
        assert_eq!(
            refusal(crate::graph::NVIDIA_REALIZATION_ID, kind, &file),
            "product table was not admitted: tensor blk.0.ffn_gate.weight is stored as q8-0; the nvidia-cuda backend \
             computes the first layer's feed-forward gate of a Qwen35Hybrid model in q4-k, q5-k, q6-k"
        );
        others_compute(kind, &file);
        table(crate::graph::NVIDIA_REALIZATION_ID)
            .check(
                kind,
                &[
                    tensor("token_embd.weight", &[1024, 248_320], QuantizationType::Q6K),
                    tensor(
                        "blk.0.ffn_gate.weight",
                        &[1024, 3584],
                        QuantizationType::Q5K,
                    ),
                    tensor(
                        "blk.1.ffn_gate.weight",
                        &[1024, 3584],
                        QuantizationType::Q8_0,
                    ),
                ],
            )
            .expect("a later gate is a matrix");
    }

    /// **NVIDIA's hybrid engine ties a head to `Q6_K` embedding rows alone**: a file with no `output.weight` and a
    /// `Q8_0` embedding is refused on its embedding as a tied head, where the others compute it; an untied `Q8_0` head
    /// or a `Q6_K` embedding passes. The NVFP4 profile's `Q8_0` and `BF16` embeddings tie no head there at all.
    ///
    /// **Mutation caught.** The tied head unchecked; checked on an untied file; checked in place of the embedding row.
    #[test]
    fn nvidia_refuses_a_tied_head_it_cannot_read() {
        let nvidia = crate::graph::NVIDIA_REALIZATION_ID;
        let kind = ResidentProfileKind::Qwen35Hybrid;
        let tied = [tensor(
            "token_embd.weight",
            &[1024, 248_320],
            QuantizationType::Q8_0,
        )];
        assert_eq!(
            refusal(nvidia, kind, &tied),
            "product table was not admitted: tensor token_embd.weight is stored as q8-0; the nvidia-cuda backend \
             computes a tied head of a Qwen35Hybrid model in q6-k"
        );
        others_compute(kind, &tied);
        let untied = [
            tied[0].clone(),
            tensor("output.weight", &[1024, 248_320], QuantizationType::Q8_0),
        ];
        table(nvidia).check(kind, &untied).expect("an untied head");
        table(nvidia)
            .check(
                kind,
                &[tensor(
                    "token_embd.weight",
                    &[1024, 248_320],
                    QuantizationType::Q6K,
                )],
            )
            .expect("a Q6_K tied head");
        let refused = refusal(
            nvidia,
            ResidentProfileKind::Qwen36Nvfp4Mixed,
            &[tensor(
                "token_embd.weight",
                &[5120, 248_320],
                QuantizationType::Bf16,
            )],
        );
        assert!(
            refused.ends_with("computes a tied head of a Qwen36Nvfp4Mixed model in no type"),
            "{refused}"
        );
    }

    /// **NVIDIA's hybrid engine reads `F32` in a delta layer's convolution taps alone**: an `F32` recurrence gate is
    /// refused as a matrix whose types name no `f32`, a `Q8_0` convolution as taps of `f32`, on every hybrid kind; AMD
    /// still computes the `F32` matrix.
    ///
    /// **Mutation caught.** NVIDIA's matrix rows keeping `F32`; the taps row dropped (the real files' `F32` taps refused).
    #[test]
    fn nvidia_reads_f32_taps_only_in_the_convolution() {
        let nvidia = crate::graph::NVIDIA_REALIZATION_ID;
        let taps = tensor("blk.3.ssm_conv1d.weight", &[4, 6144], QuantizationType::F32);
        let alpha = tensor("blk.3.ssm_alpha.weight", &[1024, 16], QuantizationType::F32);
        for kind in [
            ResidentProfileKind::Qwen35Hybrid,
            ResidentProfileKind::Qwen38Mixed,
            ResidentProfileKind::Qwen36Nvfp4Mixed,
            ResidentProfileKind::Qwen38Mxfp4,
        ] {
            table(nvidia)
                .check(kind, std::slice::from_ref(&taps))
                .unwrap_or_else(|refusal| panic!("{kind:?}: {refusal}"));
            let refused = refusal(nvidia, kind, std::slice::from_ref(&alpha));
            assert!(
                refused.contains(&format!(
                    "tensor blk.3.ssm_alpha.weight is stored as f32; the nvidia-cuda backend computes a matrix of a \
                     {kind:?} model in"
                )) && !refused.contains("f32,")
                    && !refused.ends_with("f32"),
                "{refused}"
            );
            table(crate::graph::AMD_REALIZATION_ID)
                .check(kind, std::slice::from_ref(&alpha))
                .unwrap_or_else(|refusal| panic!("AMD {kind:?}: {refusal}"));
        }
        assert_eq!(
            refusal(
                nvidia,
                ResidentProfileKind::Qwen35Hybrid,
                &[tensor(
                    "blk.3.ssm_conv1d.weight",
                    &[4, 6144],
                    QuantizationType::Q8_0,
                )]
            ),
            "product table was not admitted: tensor blk.3.ssm_conv1d.weight is stored as q8-0; the nvidia-cuda backend \
             computes a convolution's taps of a Qwen35Hybrid model in f32"
        );
    }

    /// **The NVFP4 profile's first feed-forward gate is NVFP4 on NVIDIA**: it selects the NVFP4 products, so a `Q8_0`
    /// gate, an FP8 or `BF16` one over the card's bridge (it lands as `Q8_0`, which the build refuses) or as released
    /// (the build would take the MXFP4 products) is refused by name; a later layer's FP8 gate (layers 56 to 63 of the
    /// release) is an ordinary matrix. AMD computes every one.
    ///
    /// **Mutation caught.** The gate row dropped; widened to the matrix row's types.
    #[test]
    fn nvidia_takes_no_q8_0_or_bridged_nvfp4_gate() {
        let kind = ResidentProfileKind::Qwen36Nvfp4Mixed;
        let gate = |quantization| tensor("blk.0.ffn_gate.weight", &[5120, 17408], quantization);
        let bridged = ProductTable::of_backend(
            crate::graph::NVIDIA_REALIZATION_ID,
            WeightBridges {
                fp8_channel_to_q8_0: true,
                bf16_to_q8_0: true,
            },
        );
        for nvidia in [table(crate::graph::NVIDIA_REALIZATION_ID), bridged] {
            nvidia
                .check(kind, &[gate(QuantizationType::Nvfp4)])
                .expect("an NVFP4 gate");
            nvidia
                .check(
                    kind,
                    &[tensor(
                        "blk.60.ffn_gate.weight",
                        &[5120, 17408],
                        QuantizationType::I8,
                    )],
                )
                .expect("a later FP8 gate");
            for quantization in [
                QuantizationType::Q8_0,
                QuantizationType::I8,
                QuantizationType::Bf16,
            ] {
                let refused = nvidia
                    .check(kind, &[gate(quantization)])
                    .expect_err("no gate");
                assert!(
                    refused.to_string().ends_with(&format!(
                        "is stored as {}; the nvidia-cuda backend computes the first layer's feed-forward gate of a \
                         Qwen36Nvfp4Mixed model in nvfp4",
                        quantization.name()
                    )),
                    "{refused}"
                );
                table(crate::graph::AMD_REALIZATION_ID)
                    .check(kind, &[gate(quantization)])
                    .unwrap_or_else(|refusal| panic!("AMD: {refusal}"));
            }
        }
    }

    /// **NVIDIA's Gemma 4 program reads `F16` in its per-layer projection alone**: an `F16` layer matrix is refused as a
    /// matrix of `q4-0`, a `Q4_0` projection as a projection of `f16`; the release's own mix passes, and AMD still
    /// computes the `F16` layer matrix.
    ///
    /// **Mutation caught.** NVIDIA's Gemma 4 matrix row keeping `F16`; the projection row dropped; the affine codes, the
    /// `BF16` vectors or the `BF16` scale planes of an MLX release dropped, or its `F16` planes admitted; a Quark release's
    /// MXFP4 matrices or `BF16` table dropped; a ModelOpt release's NVFP4 or `BF16` matrices dropped.
    #[test]
    fn nvidia_gemma4_reads_f16_in_its_projection_alone() {
        let nvidia = crate::graph::NVIDIA_REALIZATION_ID;
        let kind = ResidentProfileKind::Gemma4Text;
        let projection =
            |quantization| tensor("per_layer_model_proj.weight", &[1536, 8960], quantization);
        let query = |quantization| tensor("blk.0.attn_q.weight", &[1536, 2048], quantization);
        table(nvidia)
            .check(
                kind,
                &[
                    projection(QuantizationType::F16),
                    query(QuantizationType::Q4_0),
                ],
            )
            .expect("the release's mix");
        assert!(
            refusal(nvidia, kind, &[query(QuantizationType::F16)]).ends_with(
                "tensor blk.0.attn_q.weight is stored as f16; the nvidia-cuda backend computes a matrix of a \
                 Gemma4Text model in q4-0, i32, mxfp4, nvfp4, bf16"
            )
        );
        // an MLX release's affine code words and its `BF16` vectors
        table(nvidia)
            .check(
                kind,
                &[
                    query(QuantizationType::I32),
                    tensor("blk.0.attn_norm.weight", &[1536], QuantizationType::Bf16),
                ],
            )
            .expect("an MLX release's mix");
        // its scales and biases as the `BF16` words the program reads; an `F16` plane refused at admission
        let scales = |quantization| tensor("blk.0.attn_q.scales", &[24, 2048], quantization);
        table(nvidia)
            .check(kind, &[scales(QuantizationType::Bf16)])
            .expect("BF16 scales");
        assert!(
            refusal(nvidia, kind, &[scales(QuantizationType::F16)])
                .contains("tensor blk.0.attn_q.scales is stored as f16"),
            "an F16 scale plane"
        );
        // a Quark release's MXFP4 matrices and its `BF16` word table
        table(nvidia)
            .check(
                kind,
                &[
                    query(QuantizationType::Mxfp4),
                    tensor(
                        "token_embd.weight",
                        &[1536, 262_144],
                        QuantizationType::Bf16,
                    ),
                ],
            )
            .expect("a Quark release's mix");
        // a ModelOpt release's NVFP4 feed-forward, its `BF16` attention and the `F32` scalars beside each NVFP4 matrix
        table(nvidia)
            .check(
                kind,
                &[
                    tensor(
                        "blk.0.ffn_gate.weight",
                        &[1536, 6144],
                        QuantizationType::Nvfp4,
                    ),
                    query(QuantizationType::Bf16),
                    tensor("blk.0.ffn_gate.input_scale", &[1], QuantizationType::F32),
                ],
            )
            .expect("a ModelOpt release's mix");
        assert!(
            refusal(nvidia, kind, &[projection(QuantizationType::Q4_0)]).ends_with(
                "tensor per_layer_model_proj.weight is stored as q4-0; the nvidia-cuda backend computes a per-layer \
                 projection of a Gemma4Text model in f16, i32"
            )
        );
        table(crate::graph::AMD_REALIZATION_ID)
            .check(kind, &[query(QuantizationType::F16)])
            .expect("AMD's row");
    }

    /// **NVIDIA's encoder reads no `F32` matrix**: the host's `F32` heads (a listwise projector, a score row) pass by
    /// name, an `F32` layer matrix is refused. A `qwen3` file that ships an `output.weight` the encoder never reads
    /// loads as it does elsewhere.
    ///
    /// **Mutation caught.** The encoder rows keeping `F32`; the host's heads refused; the `qwen3` head row dropped.
    #[test]
    fn nvidia_encoders_read_the_hosts_f32_heads_by_name() {
        let nvidia = crate::graph::NVIDIA_REALIZATION_ID;
        let qwen3 = ResidentProfileKind::Qwen3Dense;
        table(nvidia)
            .check(
                qwen3,
                &[
                    tensor("projector.0.weight", &[1024, 512], QuantizationType::F32),
                    tensor("projector.2.weight", &[512, 512], QuantizationType::F32),
                ],
            )
            .expect("the host's projector");
        table(nvidia)
            .check(
                qwen3,
                &[tensor(
                    "output.weight",
                    &[1024, 151_669],
                    QuantizationType::Q6K,
                )],
            )
            .expect("a shipped head the encoder does not read");
        assert!(
            refusal(
                nvidia,
                qwen3,
                &[tensor(
                    "blk.0.attn_q.weight",
                    &[1024, 2048],
                    QuantizationType::F32
                )]
            )
            .ends_with("computes a matrix of a Qwen3Dense model in q5-k, q6-k, q8-0, i32")
        );
        let llama = ResidentProfileKind::LlamaBidirectional;
        table(nvidia)
            .check(
                llama,
                &[tensor(
                    "cls.output.weight",
                    &[2048, 1],
                    QuantizationType::F32,
                )],
            )
            .expect("the host's score row");
        assert!(
            refusal(
                nvidia,
                llama,
                &[tensor(
                    "blk.0.attn_q.weight",
                    &[2048, 2048],
                    QuantizationType::F32
                )]
            )
            .ends_with("computes a matrix of a LlamaBidirectional model in q8-0")
        );
    }

    /// **Only NVIDIA's rows narrow a tensor by name or a tied head**: AMD's, the Apple GPU's and the CPU's rows check
    /// every tensor by its role, as before.
    ///
    /// **Mutation caught.** A named row or a tied-head row put on a shared const another backend lists.
    #[test]
    fn only_nvidia_rows_narrow_by_name() {
        for (backend, rows) in [
            ("amd", super::AMD),
            ("apple-gpu", super::APPLE_GPU),
            ("cpu", super::CPU),
        ] {
            for row in rows {
                assert!(
                    row.named.is_empty() && row.tied_head.is_none(),
                    "{backend} {:?}",
                    row.kind
                );
            }
        }
        assert!(super::NVIDIA.iter().any(|row| !row.named.is_empty()));
    }

    /// **A named row matches its tensor's exact spelling**: a row keyed on one layer (`blk.0.`) matches that name whole,
    /// not another spelling of the layer (`blk.00.`), another layer (`blk.10.`) or the name past a further `blk.<n>.`;
    /// a row that names no layer matches its name whole or past any `blk.<digits>.` and nowhere else; no name matches
    /// by prefix (`.weight_scale` is the matrix's scale plane).
    /// [`ProductTable::answer`] reads the same rows as [`ProductTable::check`]: NVIDIA computes an `F32`
    /// `ssm_conv1d` natively and no `F32` matrix beside it.
    ///
    /// **Mutation caught.** A layer compared by number rather than by spelling; a name compared by prefix; `answer`
    /// reading the role row alone.
    #[test]
    fn a_named_row_matches_its_tensor_whole() {
        let first_gate = super::NamedTypes {
            name: "blk.0.ffn_gate.weight",
            word: "",
            types: &[],
        };
        assert!(first_gate.names("blk.0.ffn_gate.weight"));
        for other in [
            "blk.00.ffn_gate.weight",
            "blk.10.ffn_gate.weight",
            "blk.0.ffn_gate.weight_scale",
            "blk.1.blk.0.ffn_gate.weight",
        ] {
            assert!(!first_gate.names(other), "{other}");
        }
        let taps = super::NamedTypes {
            name: "ssm_conv1d.weight",
            word: "",
            types: &[],
        };
        for layer in [
            "ssm_conv1d.weight",
            "blk.0.ssm_conv1d.weight",
            "blk.00.ssm_conv1d.weight",
            "blk.47.ssm_conv1d.weight",
        ] {
            assert!(taps.names(layer), "{layer}");
        }
        for other in [
            "blk..ssm_conv1d.weight",
            "blk.x.ssm_conv1d.weight",
            "blk.3.ssm_conv1d.weight_scale",
            "mtp.ssm_conv1d.weight",
            "ssm_conv1d.weight.scales",
        ] {
            assert!(!taps.names(other), "{other}");
        }
        let nvidia = table(crate::graph::NVIDIA_REALIZATION_ID);
        let kind = ResidentProfileKind::Qwen35Hybrid;
        assert_eq!(
            nvidia.answer(
                kind,
                &tensor("blk.3.ssm_conv1d.weight", &[4, 6144], QuantizationType::F32)
            ),
            Some(TensorProduct::Native)
        );
        assert_eq!(
            nvidia.answer(
                kind,
                &tensor("blk.3.ssm_alpha.weight", &[1024, 16], QuantizationType::F32)
            ),
            None
        );
        assert_eq!(
            nvidia.answer(
                kind,
                &tensor(
                    "blk.0.ffn_gate.weight",
                    &[1024, 3584],
                    QuantizationType::Q8_0
                )
            ),
            None
        );
    }

    /// **A type no kernel reads is refused by name, whatever the role**: an `IQ4_XS` matrix in a hybrid, a `Q4_K`
    /// matrix in Gemma 4 (its layers are `Q4_0`), a role a kind computes nothing in (a head on the Llama encoder).
    #[test]
    fn a_type_no_kernel_reads_names_the_tensor_and_the_types_computed() {
        let amd = table(crate::graph::AMD_REALIZATION_ID);
        let refusal = amd
            .check(
                ResidentProfileKind::Qwen35Hybrid,
                &[tensor(
                    "blk.7.ffn_up.weight",
                    &[1024, 3584],
                    QuantizationType::Iq4Xs,
                )],
            )
            .expect_err("no IQ4_XS product");
        assert!(
            refusal.to_string().contains(
                "tensor blk.7.ffn_up.weight is stored as iq4-xs; the amd-gfx1201 backend computes a matrix of a \
                 Qwen35Hybrid model in q4-k, q5-k, q6-k, q8-0, f32"
            ),
            "{refusal}"
        );
        let refusal = amd
            .check(
                ResidentProfileKind::Gemma4Text,
                &[tensor(
                    "blk.0.attn_q.weight",
                    &[1536, 2048],
                    QuantizationType::Q4K,
                )],
            )
            .expect_err("Gemma 4's layers are Q4_0");
        assert!(refusal.to_string().contains("in q4-0, f16"), "{refusal}");
        let refusal = amd
            .check(
                ResidentProfileKind::LlamaBidirectional,
                &[tensor(
                    "output.weight",
                    &[2048, 128_256],
                    QuantizationType::Q8_0,
                )],
            )
            .expect_err("the encoder has no head");
        assert!(
            refusal
                .to_string()
                .contains("computes a head of a LlamaBidirectional model in no type"),
            "{refusal}"
        );
    }

    /// **A kind the backend lists no row for is left to the kind rules**: the CPU has no NVFP4 engine, and its load is
    /// refused by name there, not by this table.
    #[test]
    fn a_kind_without_a_row_is_left_to_the_kind_rules() {
        table(crate::graph::CPU_REALIZATION_ID)
            .check(
                ResidentProfileKind::Qwen36Nvfp4Mixed,
                &[tensor(
                    "blk.0.ffn_up.weight",
                    &[5120, 17408],
                    QuantizationType::Nvfp4,
                )],
            )
            .expect("not this table's to refuse");
    }

    /// **The bridges are answers of the table**: on a card that crosses them, an NVFP4 profile's FP8 channel and BF16
    /// matrices are computed over the named bridge, their scale planes natively, and every other kind's BF16 as
    /// released; without them each is native. The producer's encodings follow the rows: the dense `qwen3` encoder's
    /// BF16 is native on the Apple GPU alone.
    #[test]
    fn the_bridges_and_the_native_encodings_are_the_tables() {
        let kind = ResidentProfileKind::Qwen36Nvfp4Mixed;
        let bridged = ProductTable::of_backend(
            crate::graph::NVIDIA_REALIZATION_ID,
            WeightBridges {
                fp8_channel_to_q8_0: true,
                bf16_to_q8_0: true,
            },
        );
        assert_eq!(
            bridged.answer(
                kind,
                &tensor("blk.0.ffn_up.weight", &[5120, 17408], QuantizationType::I8)
            ),
            Some(TensorProduct::Bridge(FP8_CHANNEL_TO_Q8_0))
        );
        assert_eq!(
            bridged.answer(
                kind,
                &tensor(
                    "token_embd.weight",
                    &[5120, 248_320],
                    QuantizationType::Bf16
                )
            ),
            Some(TensorProduct::Bridge(BF16_TO_Q8_0))
        );
        assert_eq!(
            bridged.answer(
                kind,
                &tensor(
                    "blk.0.ffn_up.weight_scale",
                    &[17408, 1],
                    QuantizationType::Bf16
                )
            ),
            Some(TensorProduct::Native)
        );
        assert_eq!(
            bridged.answer(
                ResidentProfileKind::Qwen38Mxfp4,
                &tensor("output.weight", &[5120, 248_320], QuantizationType::Bf16)
            ),
            Some(TensorProduct::Native)
        );
        let amd = table(crate::graph::AMD_REALIZATION_ID);
        assert_eq!(
            amd.answer(
                kind,
                &tensor("blk.0.ffn_up.weight", &[5120, 17408], QuantizationType::I8)
            ),
            Some(TensorProduct::Native)
        );
        assert!(!amd.native().qwen3_encoder_bf16);
        assert!(
            !table(crate::graph::NVIDIA_REALIZATION_ID)
                .native()
                .qwen3_encoder_bf16
        );
        assert!(
            !table(crate::graph::CPU_REALIZATION_ID)
                .native()
                .qwen3_encoder_bf16
        );
        assert!(
            table(crate::graph::APPLE_GPU_REALIZATION_ID)
                .native()
                .qwen3_encoder_bf16
        );
    }

    /// **Bielik 7B in `Q8_0` is recognised and refused by tensor and type** (ignored: reads the file's header under the
    /// test-models directory, skipped where absent): the dense engine computes `Q4_K` and `Q6_K`, so every backend names
    /// the first `Q8_0` tensor, where before ADR-0070 the file was refused as an unknown identity.
    #[test]
    #[ignore = "reads a Bielik 7B Q8_0 header under the test-models directory"]
    fn a_dense_file_in_another_quantization_is_refused_by_tensor_and_type() {
        use tenta_model_formats::{
            GgufHeader, GgufLimits, GgufMetadata, GgufReadConstruction, GgufReadInput, recognise,
        };
        let path = tenta_test_models::path("bench/bielik-7b-Q8_0.gguf");
        if !std::path::Path::new(path).is_file() {
            eprintln!("skipped (absent): {path}");
            return;
        }
        let mut original = GgufReadConstruction::<std::fs::File>::holding(
            GgufReadInput::Path { path: path.into() },
            GgufLimits::default(),
        );
        let header = GgufHeader::read(&mut original).expect("the header reads");
        let model = recognise(&header).expect("a Llama dense file is recognised");
        let kind = crate::model::resident_profile_kind(model.family, header.tensors());
        assert_eq!(kind, ResidentProfileKind::DenseNative);
        for backend in [
            crate::graph::AMD_REALIZATION_ID,
            crate::graph::NVIDIA_REALIZATION_ID,
            crate::graph::APPLE_GPU_REALIZATION_ID,
            crate::graph::CPU_REALIZATION_ID,
        ] {
            let refusal = table(backend)
                .check(kind, header.tensors())
                .expect_err("no Q8_0 dense product");
            eprintln!("{backend}: {refusal}");
            assert!(
                refusal.to_string().contains("is stored as q8-0"),
                "{backend}: {refusal}"
            );
        }
    }

    /// **A Qwen3.5 0.8B fine-tune's three quantizations against every table** (ignored: reads the files' headers under
    /// the test-models directory, each skipped where absent): its `Q4_K_M` passes every backend; its `Q8_0` passes AMD,
    /// the Apple GPU and the CPU and is refused on NVIDIA by tensor and type (a tied head of `Q8_0` rows, which the
    /// hybrid engine ties from `Q6_K` alone), not at the seal; its `Q2_K` is refused everywhere by its first `Q2_K`
    /// matrix.
    #[test]
    #[ignore = "reads the ADR-0070 fine-tune's headers under the test-models directory"]
    fn a_fine_tunes_quantizations_are_admitted_or_refused_by_tensor_and_type() {
        use tenta_model_formats::{
            GgufHeader, GgufLimits, GgufMetadata, GgufReadConstruction, GgufReadInput, recognise,
        };
        let backends = [
            crate::graph::AMD_REALIZATION_ID,
            crate::graph::NVIDIA_REALIZATION_ID,
            crate::graph::APPLE_GPU_REALIZATION_ID,
            crate::graph::CPU_REALIZATION_ID,
        ];
        for (name, refused_on) in [
            ("Qwen3.5-0.8B.Q4_K_M.gguf", &[][..]),
            (
                "Qwen3.5-0.8B.Q8_0.gguf",
                &[crate::graph::NVIDIA_REALIZATION_ID][..],
            ),
            ("Qwen3.5-0.8B.Q2_K.gguf", &backends[..]),
        ] {
            let path = tenta_test_models::path(&format!("finetune-adr0070/{name}"));
            if !std::path::Path::new(path).is_file() {
                eprintln!("skipped (absent): {path}");
                continue;
            }
            let mut original = GgufReadConstruction::<std::fs::File>::holding(
                GgufReadInput::Path { path: path.into() },
                GgufLimits::default(),
            );
            let header = GgufHeader::read(&mut original).expect("the header reads");
            let model = recognise(&header).expect("a Qwen3.5 file is recognised");
            let kind = crate::model::resident_profile_kind(model.family, header.tensors());
            assert_eq!(kind, ResidentProfileKind::Qwen35Hybrid, "{name}");
            for backend in backends {
                let answer = table(backend).check(kind, header.tensors());
                match answer {
                    Err(refusal) if refused_on.contains(&backend) => {
                        eprintln!("{name} on {backend}: {refusal}");
                    }
                    Ok(()) if !refused_on.contains(&backend) => {}
                    other => panic!("{name} on {backend}: {other:?}"),
                }
            }
        }
    }
}
