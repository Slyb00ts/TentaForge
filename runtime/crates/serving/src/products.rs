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
//! row differs (the dense engine's embedding gather on AMD and the CPU reads `Q4_K` alone; NVIDIA's and the Apple GPU's
//! read `Q6_K` rows too). A kind a backend lists no row for is not checked here: its load is refused by name by the kind
//! rules that already hold it (`moe_artifact::routed_admission`, each backend's profile list).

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

/// **One resident kind's rows**: the types each role of it is computed in. A role absent here is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KindProducts {
    kind: ResidentProfileKind,
    roles: &'static [RoleTypes],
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

    /// **How this backend computes a `role` tensor of `kind` stored as `quantization`**: `None` where it does not.
    #[must_use]
    pub fn answer(
        &self,
        kind: ResidentProfileKind,
        role: TensorRole,
        quantization: QuantizationType,
    ) -> Option<TensorProduct> {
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
    /// that kind. A kind the table lists no row for is left to the kind rules that refuse it.
    ///
    /// # Errors
    ///
    /// The refusal naming the tensor.
    pub fn check(
        &self,
        kind: ResidentProfileKind,
        tensors: &[crate::TensorDescriptor],
    ) -> ServingResult<()> {
        if self.rows(kind).is_none() {
            return Ok(());
        }
        for tensor in tensors {
            let role = TensorRole::of(&tensor.name, &tensor.dimensions);
            if self.answer(kind, role, tensor.quantization).is_none() {
                let computed = self.types(kind, role).map_or_else(
                    || NOTHING.to_owned(),
                    |types| {
                        types
                            .iter()
                            .map(|quantization| quantization.name())
                            .collect::<Vec<_>>()
                            .join(", ")
                    },
                );
                return Err(ServingRefusal::ModelAdmissionRefused {
                    subject: "product table",
                    reason: format!(
                        "tensor {} is stored as {}; the {} backend computes {} of a {kind:?} model in {computed}",
                        tensor.name,
                        tensor.quantization.name(),
                        self.backend,
                        role.as_str(),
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

/// The dense decoder (Bielik) where its embedding gather reads `Q4_K` rows alone (AMD's `EmbedGather`, the CPU's).
const DENSE_NATIVE_Q4K_GATHER: KindProducts = KindProducts {
    kind: ResidentProfileKind::DenseNative,
    roles: &[
        (TensorRole::Embedding, &[Q4K]),
        (TensorRole::Head, &[Q4K, Q6K]),
        (TensorRole::Matrix, &[Q4K, Q6K]),
        VECTORS,
    ],
};
/// The dense decoder where its embedding reads `Q4_K` and `Q6_K` rows (NVIDIA, the Apple GPU).
const DENSE_NATIVE: KindProducts = KindProducts {
    kind: ResidentProfileKind::DenseNative,
    roles: &[
        (TensorRole::Embedding, &[Q4K, Q6K]),
        (TensorRole::Head, &[Q4K, Q6K]),
        (TensorRole::Matrix, &[Q4K, Q6K]),
        VECTORS,
    ],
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
};
/// The Llama bidirectional encoder: `Q8_0` matrices, an `F32` score row.
const LLAMA_BIDIRECTIONAL: KindProducts = KindProducts {
    kind: ResidentProfileKind::LlamaBidirectional,
    roles: &[
        (TensorRole::Embedding, &[Q8_0]),
        (TensorRole::Matrix, &[Q8_0, F32]),
        VECTORS,
    ],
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
};
/// The post-norm encoder (the Polish reranker): `F32` throughout.
const POST_NORM: KindProducts = KindProducts {
    kind: ResidentProfileKind::PostNormEncoder,
    roles: &[
        (TensorRole::Embedding, &[F32]),
        (TensorRole::Matrix, &[F32]),
        VECTORS,
    ],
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
    GEMMA4_TEXT,
];
/// NVIDIA: no routed experts.
const NVIDIA: &[KindProducts] = &[
    DENSE_NATIVE,
    QWEN35_HYBRID,
    QWEN38_MIXED,
    QWEN36_NVFP4,
    QWEN38_MXFP4,
    QWEN3_DENSE,
    LLAMA_BIDIRECTIONAL,
    GEMMA_EMBEDDING2,
    POST_NORM,
    GEMMA4_TEXT,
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
    GEMMA4_TEXT,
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

    /// **The dense engine's embedding gather on AMD and the CPU reads `Q4_K` rows alone**: a file whose embedding is
    /// `Q6_K` is refused there by the tensor, its type and the types computed, before a kernel could read its 210-byte
    /// blocks as 144-byte ones; NVIDIA and the Apple GPU gather `Q6_K` rows and compute it. The `Q4_K` release passes
    /// everywhere.
    ///
    /// **Mutation caught.** AMD's or the CPU's table taking the wide dense row; a check that skips the embedding.
    #[test]
    fn a_dense_q6_k_embedding_is_refused_where_the_gather_reads_q4_k_alone() {
        let wide = dense(QuantizationType::Q6K);
        for backend in [
            crate::graph::AMD_REALIZATION_ID,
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
        for backend in [
            crate::graph::NVIDIA_REALIZATION_ID,
            crate::graph::APPLE_GPU_REALIZATION_ID,
        ] {
            table(backend)
                .check(ResidentProfileKind::DenseNative, &wide)
                .unwrap_or_else(|refusal| panic!("{backend}: {refusal}"));
        }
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
            bridged.answer(kind, TensorRole::Matrix, QuantizationType::I8),
            Some(TensorProduct::Bridge(FP8_CHANNEL_TO_Q8_0))
        );
        assert_eq!(
            bridged.answer(kind, TensorRole::Embedding, QuantizationType::Bf16),
            Some(TensorProduct::Bridge(BF16_TO_Q8_0))
        );
        assert_eq!(
            bridged.answer(kind, TensorRole::Sidecar, QuantizationType::Bf16),
            Some(TensorProduct::Native)
        );
        assert_eq!(
            bridged.answer(
                ResidentProfileKind::Qwen38Mxfp4,
                TensorRole::Head,
                QuantizationType::Bf16
            ),
            Some(TensorProduct::Native)
        );
        let amd = table(crate::graph::AMD_REALIZATION_ID);
        assert_eq!(
            amd.answer(kind, TensorRole::Matrix, QuantizationType::I8),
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
}
