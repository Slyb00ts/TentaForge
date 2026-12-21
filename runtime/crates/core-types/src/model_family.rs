// =============================================================================
// File: model_family.rs
// Description: The model families this runtime recognises from a file's own metadata (ADR-0070): the architecture name
//              each answers to and the facts that follow from the family alone. Reading a file is the format crate's.
// Example: assert_eq!(ModelFamily::Gemma4Text.architecture(), "gemma4");
// =============================================================================

//! **A family, not an identity** (ADR-0070). A file is recognised as llama.cpp recognises it: `general.architecture`
//! names a family, the family's `<arch>.*` keys give the shape, and every tensor is checked against that shape. Any
//! fine-tune and any quantization of a family's base is the same family. What a family decides is written here once; what
//! a file decides (its widths, its rotary bases, its epsilon, its tensors' types) is read from the file, never from here.
//!
//! The type sits in this leaf crate for the reason `ModelShape` does: backends, the tokenizer and the serving host all
//! name a family, and none of them should reach the format reader to learn one.

/// **The families a file is recognised as** (ADR-0070). Each answers to one `general.architecture`; `llama` answers to
/// two, told apart by the file's `llama.attention.causal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelFamily {
    /// A causal Llama decoder (`llama`): Bielik.
    LlamaDense,
    /// A Llama block run bidirectionally (`llama` with `llama.attention.causal` false), pooled: the Nemotron embedder
    /// and reranker.
    LlamaBidirectional,
    /// The Qwen 3.5 hybrid (`qwen35`; Qwen 3.5, 3.6 and 3.8): gated full attention every `full_attention_interval`
    /// layers, a gated delta-rule recurrence between, optional multi-token-prediction blocks after the decoder.
    Qwen35Hybrid,
    /// The dense `qwen3` block with per-head query and key norms, served as an encoder (embedding, yes/no and listwise
    /// rerankers).
    Qwen3Dense,
    /// EmbeddingGemma 2 (`gemma-embedding2`): a bidirectional Gemma block with per-layer inputs and a host projection.
    GemmaEmbedding2,
    /// OLMoE (`olmoe`): dense attention with whole-projection query and key norms and a routed feed-forward.
    OlmoeRouted,
    /// A RoBERTa post-norm cross-encoder (`roberta`): learned absolute positions, biases, a classifier for the host.
    RobertaPostNorm,
    /// Gemma 4's text decoder (`gemma4`): sliding and full layers of two head widths, shared key/value layers,
    /// per-layer embeddings and a soft-capped tied head.
    Gemma4Text,
    /// The `qwen4_exp` / `qwen4_moe` family as llama.cpp stores it (`qwen4exp`; Qwen4-35B-A3B, profile kind 14, ADR-0068
    /// amendment of 2026-12-08): Gated DeltaNet and sparse attention over a residual stream of four branches, routed
    /// experts with a sigmoid-gated shared expert, an n-gram table. Its keys and tensors are read by its own reader
    /// (`tenta_model_formats::read_qwen4exp`), not by the generic shape reader, so the generic geometry's predicates
    /// below (recurrence, prediction blocks, routed experts) answer false for it.
    Qwen4Exp,
    /// Muse Glimmer's text decoder (`muse-glimmer`; Muse Glimmer 1.5 30B, profile kind 18, ADR-0016 amendment of
    /// 2026-12-19): a dense block of one head width, sliding layers under rotary and full layers without it, a normed
    /// embedding, sandwich norms, weightless query and key norms, a sigmoid-gated attention output, a SiLU feed-forward
    /// and an untied head scaled inside its soft cap.
    MuseGlimmerText,
    /// Nano Preview uses a validated GDP layer schedule and its own expert grammar.
    NemoChonkNano,
}

impl ModelFamily {
    /// Every family, in declaration order.
    pub const ALL: [Self; 11] = [
        Self::LlamaDense,
        Self::LlamaBidirectional,
        Self::Qwen35Hybrid,
        Self::Qwen3Dense,
        Self::GemmaEmbedding2,
        Self::OlmoeRouted,
        Self::RobertaPostNorm,
        Self::Gemma4Text,
        Self::Qwen4Exp,
        Self::MuseGlimmerText,
        Self::NemoChonkNano,
    ];

    /// **The `general.architecture` this family answers to**, which is also the prefix of every one of its keys.
    #[must_use]
    pub const fn architecture(self) -> &'static str {
        match self {
            Self::LlamaDense | Self::LlamaBidirectional => "llama",
            Self::Qwen35Hybrid => "qwen35",
            Self::Qwen3Dense => "qwen3",
            Self::GemmaEmbedding2 => "gemma-embedding2",
            Self::OlmoeRouted => "olmoe",
            Self::RobertaPostNorm => "roberta",
            Self::Gemma4Text => "gemma4",
            Self::Qwen4Exp => "qwen4exp",
            Self::MuseGlimmerText => "muse-glimmer",
            Self::NemoChonkNano => "nemochonk",
        }
    }

    /// **The `model_type` a release's `config.json` declares for this family**: the GGUF architecture but where
    /// llama.cpp's name differs from the release's (`llama_bidirec` for the bidirectional Llama, `embedding_gemma2`).
    #[must_use]
    pub const fn source_model_type(self) -> &'static str {
        match self {
            Self::GemmaEmbedding2 => "embedding_gemma2",
            Self::LlamaBidirectional => "llama_bidirec",
            Self::MuseGlimmerText => "muse_glimmer",
            _ => self.architecture(),
        }
    }

    /// **Whether the family's file is a generator, with a vocabulary head** (tied or untied): every family but the
    /// encoders whose answer is a host projection or a classifier (EmbeddingGemma 2, the RoBERTa cross-encoder).
    #[must_use]
    pub const fn has_vocabulary_head(self) -> bool {
        !matches!(self, Self::GemmaEmbedding2 | Self::RobertaPostNorm)
    }

    /// **Whether the family is served as an encoder** (embedding or reranking), never as a generator.
    #[must_use]
    pub const fn is_encoder(self) -> bool {
        matches!(
            self,
            Self::GemmaEmbedding2
                | Self::Qwen3Dense
                | Self::LlamaBidirectional
                | Self::RobertaPostNorm
        )
    }

    /// The family's key `<arch>.<suffix>`.
    #[must_use]
    pub fn key(self, suffix: &str) -> String {
        format!("{}.{suffix}", self.architecture())
    }

    /// **Whether the family's positions rotate.** A post-norm encoder learns absolute positions; its file declares no
    /// rotary base, and one it declares is refused.
    #[must_use]
    pub const fn has_rotary(self) -> bool {
        !matches!(self, Self::RobertaPostNorm | Self::NemoChonkNano)
    }

    /// **The suffix of the key carrying the family's normalization epsilon**: RMS everywhere but the post-norm
    /// encoder's LayerNorm.
    #[must_use]
    pub const fn epsilon_suffix(self) -> &'static str {
        match self {
            Self::RobertaPostNorm => "attention.layer_norm_epsilon",
            _ => "attention.layer_norm_rms_epsilon",
        }
    }

    /// **Whether the family declares its key widths sliding and full apart** (`attention.key_length_swa` beside
    /// `attention.key_length`, a sliding-window pattern a layer).
    #[must_use]
    pub const fn has_sliding_layers(self) -> bool {
        matches!(self, Self::GemmaEmbedding2 | Self::Gemma4Text)
    }

    /// **Whether the family's geometry holds a recurrence** (`full_attention_interval`, `ssm.*`): only the Qwen 3.5
    /// hybrid's. Another family's file that declares one is refused by the key, never read as a hybrid.
    #[must_use]
    pub const fn has_recurrence(self) -> bool {
        matches!(self, Self::Qwen35Hybrid)
    }

    /// **Whether the family stores prediction blocks after its decoder** (`nextn_predict_layers`): only the Qwen 3.5
    /// hybrid's.
    #[must_use]
    pub const fn has_prediction_blocks(self) -> bool {
        matches!(self, Self::Qwen35Hybrid)
    }

    /// **Whether the family routes its feed-forward over experts** (`expert_count`, `expert_*`): only OLMoE's.
    #[must_use]
    pub const fn routes_experts(self) -> bool {
        matches!(self, Self::OlmoeRouted)
    }

    /// **The tokens that end a generated run beside the file's own end-of-sequence token, by spelling** (ADR-0070,
    /// decision 1.5 and its amendment of 2026-12-17): each is found in the file's own vocabulary, and a vocabulary
    /// that spells one of them nowhere is refused. The file's end-of-sequence token stands as the file declares it,
    /// as llama.cpp takes it. Empty for a family whose file declares its own (`tokenizer.ggml.eot_token_id`,
    /// `tokenizer.ggml.eom_token_id`) or ends a run on its end-of-sequence token alone.
    ///
    /// Gemma 4's release ends a run on `<eos>` (its `generation_config.json`), a turn on `<turn|>`, which closes every
    /// turn of the chat template, and on `<|tool_response>`, which the template writes after a model turn's tool call.
    /// Google's files declare `<eos>` their end-of-sequence token, a conversion may declare `<turn|>`: either ends a
    /// run, and so does the other.
    #[must_use]
    pub const fn turn_stop_spellings(self) -> &'static [&'static str] {
        match self {
            Self::Gemma4Text => &["<eos>", "<turn|>", "<|tool_response>"],
            _ => &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every family answers to its own architecture**, `llama` alone to two.
    #[test]
    fn each_architecture_names_its_families() {
        for family in ModelFamily::ALL {
            let sharing = ModelFamily::ALL
                .iter()
                .filter(|other| other.architecture() == family.architecture())
                .count();
            assert_eq!(
                sharing,
                if family.architecture() == "llama" {
                    2
                } else {
                    1
                }
            );
            assert!(family.key("block_count").starts_with(family.architecture()));
        }
        assert!(!ModelFamily::RobertaPostNorm.has_rotary());
        assert_eq!(
            ModelFamily::Gemma4Text.key("rope.freq_base"),
            "gemma4.rope.freq_base"
        );
    }
}
