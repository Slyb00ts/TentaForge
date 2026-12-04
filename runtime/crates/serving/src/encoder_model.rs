// =============================================================================
// File: encoder_model.rs
// Description: The encoder port over the plugin ABI's encode word (ADR-0043): last-token pooling with L2 normalization, a cross-encoder's yes/no score, a listwise reranker's projector and cosine, and the reranking template a deployment declares.
// Example: let encoder = ExecutorEncoderModel::pooling(executor, slot, hidden, versions);
// =============================================================================

//! **What the host does and the device does not** (ADR-0043). The encode word answers raw `f32`
//! words: the last position's hidden state after the output normalization, or the last position's
//! logits at named token ids. Everything that turns those words into an answer is a model or
//! deployment declaration, and it lives here, on the host, in one place both the CLI and HTTP reach
//! through `ServingEntry::serve`:
//!
//! - **pooling** — the last token (the encode word's own answer) — and **L2 normalization**,
//!   accumulated in `f64`;
//! - **the cross-encoder score** — `σ(ℓ_yes − ℓ_no)`, the two-way softmax over the two logits a
//!   Qwen3-Reranker reads its answer from;
//! - **the listwise projector** — jina-reranker-v3's `linear2 · relu(linear1 · h)` over the hidden
//!   state at each document's marker and at the query's, scored by cosine (TF-P02-079 slice 4);
//! - **the reranking template** — how a query and a document become one input. It is declared by
//!   the deployment and never guessed from the file, for `--framing`'s reason: a model file does
//!   not say which prompt its reranker was trained on.
//!
//! Matryoshka truncation is applied by the encoder flow, after the result cache, so one cached
//! vector answers every requested width.

use crate::error::{ServingRefusal, ServingResult};
use crate::execute::SharedExecutor;
use crate::ports::{EncoderModel, PromptText};
use tenta_device::plugin::repr::{EncodeInput, EncodeOutput};
use tenta_executor::slot::RequestSlotId;
use tenta_request_runtime::intake::PinnedVersions;

/// **The most inputs one encoder request carries** — embedding inputs, or rerank documents (slice 2
/// review M3). The same number as the encode word's per-call bound,
/// [`tenta_device::plugin::repr::ENCODE_MAX_INPUTS`], so a request is at most one call of the word
/// when the port batches. OpenAI's embeddings route takes 2,048; this server takes 1,024 and says so.
pub const ENCODER_MAX_INPUTS: usize = tenta_device::plugin::repr::ENCODE_MAX_INPUTS;

/// **The most rows requests share in one forward pass** (TF-P02-105): concurrent encoder requests
/// are encoded together until their tokens reach this many (a request larger than it runs alone),
/// and never beyond the model's window. Sharing amortises the launches and the host's per-request
/// work of short inputs; past about a thousand rows a pass is arithmetic-bound and larger groups
/// only delay every request in them. Measured on the GB10 over HTTP (jina-v5-small, EmbeddingGemma 2
/// and the Qwen3 0.6B reranker, 4/8/32 clients, 5 bursts, two runs, `evidence/TF-P02-105/
/// encoder-coalescing-20261103.md`): short inputs gain 2.4-3.5x at every bound from 512 up, while
/// inputs of about 560 tokens lose 3-13 % throughput and 10-40 % p50 latency at 2,048 and 4,096
/// rows and lose nothing at 1,024.
pub const ENCODER_SHARED_PASS_ROWS: usize = 1024;

/// **The most bytes one rendered (query, document) pair may be**, checked before it is tokenized. A
/// cross-encoder writes the query into every pair, so without it a large query and many small
/// documents render a request quadratically larger than its body.
pub const RERANK_MAX_RENDERED_BYTES: usize = 256 * 1024;

/// **The most tokens one encoder request may encode, all inputs together**, checked while
/// tokenizing, before the next input is tokenized. Each input is one forward pass on a borrowed
/// seat, so this bounds the work one request can buy.
pub const ENCODER_MAX_REQUEST_TOKENS: usize = 262_144;

/// **How a deployment turns a reranking request into scores.**
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum RerankScoring {
    /// Every document and the query rendered into one prompt with a marker token after each; a
    /// document scores the cosine of the projected hidden states at its marker and at the query's
    /// (jina-reranker-v3, TF-P02-079 slice 4).
    Listwise(ListwiseTemplate),
    /// The cosine of each document's pooled vector against the query's: a bi-encoder. What the
    /// encoder flow has always done, and the answer for an embedding model asked to rerank.
    #[default]
    PooledCosine,
    /// Each (query, document) pair rendered by the template and scored by the encoder as one
    /// input: a cross-encoder.
    CrossEncoder(RerankTemplate),
}

/// **jina-reranker-v3's listwise prompt**, as its `modeling.py` writes it
/// (`format_docs_prompts_func`): a system turn on ranking passages, then every document in a
/// `<passage id="i">` element followed by the document marker, then the query in a `<query>`
/// element followed by the query marker, then an assistant turn opened with an empty thinking
/// span. The marker spellings are removed from the query and the documents first, as the model's
/// own `sanitize_input` does, so text can never add or move a marker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListwiseTemplate {
    document_marker: (String, u32),
    query_marker: (String, u32),
}

/// **The most documents one listwise prompt holds**: the block jina-reranker-v3's own `rerank()`
/// scores in one forward (`max_doc_len`'s neighbour `block_size = 125`). Past it the published code
/// splits the documents into blocks and averages the query's state across them, which one prompt
/// does not reproduce, so a larger request is refused rather than scored differently (TF-P02-079
/// review L-10).
pub const LISTWISE_MAX_DOCUMENTS: usize = 125;
/// **The most tokens of one document**, and of the query, that the published `rerank()` keeps: it
/// truncates a document to 2048 tokens and the query to 512. A longer one is refused, for the same
/// reason.
pub const LISTWISE_MAX_DOCUMENT_TOKENS: usize = 2048;
pub const LISTWISE_MAX_QUERY_TOKENS: usize = 512;

/// The system turn of jina-reranker-v3's prompt, verbatim.
const LISTWISE_SYSTEM: &str = "<|im_start|>system\nYou are a search relevance expert who can \
    determine a ranking of the passages based on how relevant they are to the query. If the query \
    is a question, how relevant a passage is depends on how well it answers the question. If not, \
    try to analyze the intent of the query and assess how well each passage satisfies the intent. \
    If an instruction is provided, you should follow the instruction when determining the \
    ranking.<|im_end|>\n<|im_start|>user\n";

impl ListwiseTemplate {
    /// The template over the two markers, each spelled and with the id the model's tokenizer gives
    /// it (`<|embed_token|>` after a document, `<|rerank_token|>` after the query).
    #[must_use]
    pub fn jina_reranker_v3(document_marker: (String, u32), query_marker: (String, u32)) -> Self {
        Self {
            document_marker,
            query_marker,
        }
    }

    /// A text as the prompt holds it: the marker spellings removed (`sanitize_input`).
    #[must_use]
    pub fn sanitize(&self, text: &str) -> String {
        text.replace(self.document_marker.0.as_str(), "")
            .replace(self.query_marker.0.as_str(), "")
    }

    /// Bytes the rendering adds around the texts, per document and once: an upper bound used to
    /// refuse a request too large to render before rendering it.
    #[must_use]
    pub fn text_bytes(&self, documents: usize) -> usize {
        LISTWISE_SYSTEM
            .len()
            .saturating_add(256)
            .saturating_add(documents.saturating_mul(64 + self.document_marker.0.len()))
    }

    /// **The one prompt** for `query` over `documents`.
    ///
    /// The template's text and its markers are markup; the query and every document are content,
    /// so a document that spells `<|im_end|>` or a marker the sanitizer does not know is text and
    /// never a marker (see [`PromptText`]).
    #[must_use]
    pub fn render(&self, query: &str, documents: &[String]) -> PromptText {
        let query = self.sanitize(query);
        let mut prompt = PromptText::markup(LISTWISE_SYSTEM);
        prompt.push_markup(&format!(
            "I will provide you with {} passages, each indicated by a numerical identifier. \
             Rank the passages based on their relevance to query: ",
            documents.len()
        ));
        prompt.push_content(&query);
        prompt.push_markup("\n");
        for (index, document) in documents.iter().enumerate() {
            if index > 0 {
                prompt.push_markup("\n");
            }
            prompt.push_markup(&format!("<passage id=\"{index}\">\n"));
            prompt.push_content(&self.sanitize(document));
            prompt.push_markup(&self.document_marker.0);
            prompt.push_markup("\n</passage>");
        }
        prompt.push_markup("\n");
        prompt.push_markup("<query>\n");
        prompt.push_content(&query);
        prompt.push_markup(&self.query_marker.0);
        prompt.push_markup("\n</query>");
        prompt.push_markup("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        prompt
    }

    /// **The marker positions in a tokenized prompt**: every document's, then the query's.
    /// Refused unless there is one document marker per document, in order, and one query marker
    /// after them — a tokenizer that split a marker, or a text that smuggled one in, never scores.
    pub fn markers(&self, tokens: &[u32], documents: usize) -> ServingResult<Vec<usize>> {
        let positions = |id: u32| -> Vec<usize> {
            tokens
                .iter()
                .enumerate()
                .filter(|(_, token)| **token == id)
                .map(|(position, _)| position)
                .collect()
        };
        let mut markers = positions(self.document_marker.1);
        let query = positions(self.query_marker.1);
        match (markers.len() == documents, query.as_slice()) {
            (true, [query]) if markers.last().is_none_or(|last| last < query) => {
                markers.push(*query);
                Ok(markers)
            }
            _ => Err(ServingRefusal::ExecutorRefused {
                subject: "listwise reranking",
                reason: format!(
                    "the prompt holds {} document markers for {documents} documents and {} query \
                     markers",
                    markers.len(),
                    query.len()
                ),
            }),
        }
    }

    /// The two marker ids, which a result-cache key carries.
    #[must_use]
    pub fn marker_ids(&self) -> [u32; 2] {
        [self.document_marker.1, self.query_marker.1]
    }
}

/// **The text a cross-encoder reads one (query, document) pair as.**
///
/// A template with exactly one `{query}` and one `{document}`, and optionally one `{instruction}`,
/// filled verbatim. Marker strings such as `<|im_start|>` in the template's own text become marker
/// tokens; the query, the document and the instruction are content, where the same spellings are
/// text (see [`PromptText`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RerankTemplate {
    text: String,
    instruction: String,
}

/// RoBERTa's begin-of-sequence spelling, which opens a pair (`<s>`, the classifier's first position).
pub const ROBERTA_BEGIN: &str = "<s>";

/// RoBERTa's separator, the spelling of its end-of-sequence token: written twice between the two
/// texts of a pair and once after the document.
pub const ROBERTA_SEPARATOR: &str = "</s>";

/// The default instruction the Qwen3-Reranker model card writes for web search.
pub const QWEN3_RERANK_INSTRUCTION: &str =
    "Given a web search query, retrieve relevant passages that answer the query";

impl RerankTemplate {
    /// A template from its text, refusing one that does not name the query and the document
    /// exactly once each, or names the instruction more than once.
    pub fn parse(text: &str, instruction: &str) -> ServingResult<Self> {
        let count = |placeholder: &str| text.matches(placeholder).count();
        if count("{query}") != 1 || count("{document}") != 1 || count("{instruction}") > 1 {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "a rerank template with one {query} and one {document}",
            });
        }
        Ok(Self {
            text: text.to_owned(),
            instruction: instruction.to_owned(),
        })
    }

    /// **The Qwen3-Reranker prompt**, as its model card writes it: the system turn that asks for
    /// `yes` or `no`, the instruction, query and document in the user turn, and an assistant turn
    /// opened with an empty thinking span, so the next token is the answer.
    pub fn qwen3_yes_no(instruction: &str) -> ServingResult<Self> {
        Self::parse(
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the \
             Query and the Instruct provided. Note that the answer can only be \"yes\" or \
             \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: {instruction}\n<Query>: {query}\n\
             <Document>: {document}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            instruction,
        )
    }

    /// **llama-nemotron-rerank-1b-v2's pair**, as its model card writes it:
    /// `question:{query} \n \n passage:{document}` — the literal spaces around the two newlines
    /// included. The tokenizer adds the begin-of-text token, as the release's own does.
    pub fn nemotron_pair() -> ServingResult<Self> {
        Self::parse("question:{query} \n \n passage:{document}", "")
    }

    /// **RoBERTa's pair** (the Polish reranker, ADR-0043 amendment of 2026-12-01):
    /// `<s>{query}</s></s>{document}</s>`, what its own tokenizer writes for the text
    /// `query</s></s>document`. The frame is the template's markup, so its markers are the model's
    /// begin and end of sequence ids and a `<s>` or `</s>` the client wrote is text; the server adds
    /// no framing token to it. A pair past the window is refused, never truncated.
    pub fn roberta_pair() -> ServingResult<Self> {
        Self::parse(
            &format!(
                "{ROBERTA_BEGIN}{{query}}{ROBERTA_SEPARATOR}{ROBERTA_SEPARATOR}{{document}}\
                 {ROBERTA_SEPARATOR}"
            ),
            "",
        )
    }

    /// Bytes of the template text, placeholders included: an upper bound on what rendering adds
    /// to the query and the document.
    #[must_use]
    pub fn text_bytes(&self) -> usize {
        self.text.len().saturating_add(self.instruction.len())
    }

    /// The input one (query, document) pair is encoded as.
    ///
    /// The placeholders are found in the template once, before anything is substituted, so a query
    /// or a document that itself contains `{document}` is text and not a second slot.
    #[must_use]
    pub fn render(&self, query: &str, document: &str) -> PromptText {
        let mut rendered = PromptText::new();
        let mut rest = self.text.as_str();
        while let Some(open) = rest.find('{') {
            let (before, from_brace) = rest.split_at(open);
            rendered.push_markup(before);
            let replaced = [
                ("{query}", query),
                ("{document}", document),
                ("{instruction}", self.instruction.as_str()),
            ]
            .into_iter()
            .find(|(placeholder, _)| from_brace.starts_with(placeholder));
            match replaced {
                Some((placeholder, value)) => {
                    rendered.push_content(value);
                    rest = &from_brace[placeholder.len()..];
                }
                None => {
                    rendered.push_markup("{");
                    rest = &from_brace[1..];
                }
            }
        }
        rendered.push_markup(rest);
        rendered
    }
}

/// What the encoder answers for one input.
#[derive(Clone, Debug, PartialEq)]
enum Head {
    /// The last position's hidden state, `hidden` wide, L2-normalized.
    Pooled { hidden: usize },
    /// The average over every position of the hidden state (ABI 19's mean output), `hidden` wide,
    /// L2-normalized: a mean-pooling embedder such as Nemotron embed.
    MeanPooled { hidden: usize },
    /// The mean hidden state through a bias-free host projection, then L2-normalized.
    ProjectedMean(std::rc::Rc<EmbeddingProjection>),
    /// `σ(ℓ_yes − ℓ_no)` at the last position.
    YesNo { yes: u32, no: u32 },
    /// The hidden state at each marker, through the projector, scored by cosine.
    Listwise(std::rc::Rc<ListwiseProjector>),
    /// **The score row of the mean over every position** (Nemotron rerank): `row · mean /
    /// temperature`, the raw logit, in `f64` on the host.
    ScoreRow(std::rc::Rc<ScoreRow>),
    /// **RoBERTa's sequence classifier over the first position** (the Polish reranker, ABI 68):
    /// `out · tanh(dense · h₀ + b) + b`, the raw logit, in `f64` on the host.
    FirstPositionClassifier(std::rc::Rc<FirstPositionClassifier>),
}

/// A bias-free embedding projection, applied to the mean hidden state before normalization.
/// Its weights are row-major, `output × input`, and dot products accumulate in `f64`.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddingProjection {
    input: usize,
    output: usize,
    weights: Vec<f32>,
}

impl EmbeddingProjection {
    /// A projection whose finite weights match two nonzero, checked dimensions.
    pub fn new(input: usize, output: usize, weights: Vec<f32>) -> ServingResult<Self> {
        if input == 0
            || output == 0
            || input.checked_mul(output) != Some(weights.len())
            || weights.iter().any(|weight| !weight.is_finite())
        {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "a finite embedding projection matching its nonzero shape",
            });
        }
        Ok(Self {
            input,
            output,
            weights,
        })
    }

    /// The admitted Gemma head, `output.weight`, stored as F32 or as a published `Q8_0` or `Q6_K`.
    /// A block format is reconstructed through its registered numeric contract, with an exact
    /// decode budget.
    pub fn from_admitted(model: &crate::model::AdmittedModel) -> ServingResult<Self> {
        use tenta_quant::{
            BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry,
            RegisteredSemanticRef, ScalarByteOrder, decode_block, standard_alias,
        };
        let refused = |reason: String| ServingRefusal::ModelTensorRefused {
            tensor: "output.weight".to_owned(),
            reason,
        };
        let tensor = model.tensor("output.weight")?;
        // An MLX file stores the projection as affine code words (`[words, 768]`) with scales and
        // biases beside them (TF-P02-089): its width is the 512 the words and the bits make.
        if tensor.quantization() == crate::QuantizationType::I32 {
            return Self::from_affine(model, &tensor);
        }
        let (input, output) = (tensor.dimension(0)?, tensor.dimension(1)?);
        if input != 512 || output != 768 || tensor.descriptor().dimensions.len() != 2 {
            return Err(refused(
                "the Gemma projection must be a 768 × 512 matrix".to_owned(),
            ));
        }
        let count = input
            .checked_mul(output)
            .ok_or_else(|| refused("projection element count overflowed".to_owned()))?;
        let weights = match tensor.quantization() {
            crate::QuantizationType::F32 => tensor.read_f32(count)?,
            // The published block formats: `Q8_0` (32 elements, 34 bytes) and `Q6_K` (256
            // elements, 210 bytes, the head of the `unsloth` K-quant files), each reconstructed
            // through its registered numeric contract.
            quantization @ (crate::QuantizationType::Q8_0 | crate::QuantizationType::Q6K) => {
                let (alias, elements, block_bytes) = if quantization == crate::QuantizationType::Q6K
                {
                    ("gguf-q6-k", 256, 210)
                } else {
                    ("gguf-q8-0", 32, 34)
                };
                let registry = NumericRegistry::with_standard_formats()
                    .map_err(|error| refused(error.to_string()))?;
                let id =
                    standard_alias(&registry, alias).map_err(|error| refused(error.to_string()))?;
                let storage = RegisteredSemanticRef::of(
                    registry
                        .resolve(&id)
                        .map_err(|error| refused(error.to_string()))?,
                )
                .map_err(|error| refused(error.to_string()))?;
                let blocks = count / elements;
                let bytes = tensor.read(0, blocks * block_bytes)?;
                let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                    blocks: blocks as u64,
                    input_bytes: bytes.len() as u64,
                    output_elements: count as u64,
                });
                let mut weights = Vec::new();
                weights
                    .try_reserve_exact(count)
                    .map_err(|_| refused("projection allocation failed".to_owned()))?;
                let mut bits = vec![0u32; elements];
                for offset in (0..bytes.len()).step_by(block_bytes) {
                    let values = decode_block(
                        &registry,
                        &storage,
                        BlockInput {
                            bytes: &bytes,
                            offset: offset as u64,
                            order: ScalarByteOrder::Little,
                        },
                        &mut bits,
                        &mut budget,
                    )
                    .map_err(|error| refused(error.to_string()))?;
                    weights.extend(values.bits().iter().copied().map(f32::from_bits));
                }
                weights
            }
            other => return Err(refused(format!("unsupported projection storage {other:?}"))),
        };
        Self::new(input, output, weights)
    }

    /// **The projection of an MLX file**, dequantized as MLX does and as the resident affine step is
    /// read: `scale · code + bias` rounded once, the codes an LSB-first bit stream of `bits`-wide
    /// values a row, the scales and biases `F32`, `F16` or `BF16` beside them.
    fn from_affine(
        model: &crate::model::AdmittedModel,
        codes: &crate::model::AdmittedTensor<'_>,
    ) -> ServingResult<Self> {
        let refused = |reason: String| ServingRefusal::ModelTensorRefused {
            tensor: "output.weight".to_owned(),
            reason,
        };
        const COLUMNS: usize = 512;
        const ROWS: usize = 768;
        let words = codes.dimension(0)?;
        if codes.dimension(1)? != ROWS || codes.descriptor().dimensions.len() != 2 {
            return Err(refused(
                "the Gemma affine projection must hold 768 rows of code words".to_owned(),
            ));
        }
        let bits = (words * 32) / COLUMNS;
        if bits * COLUMNS != words * 32 || !matches!(bits, 2..=8) {
            return Err(refused(format!(
                "{words} code words a row of {COLUMNS} columns are no MLX width"
            )));
        }
        let read_sidecar = |name: &str| -> ServingResult<Vec<f32>> {
            let tensor = model.tensor(name)?;
            let groups = tensor.dimension(0)?;
            if tensor.dimension(1)? != ROWS
                || groups == 0
                || !COLUMNS.is_multiple_of(groups)
                || tensor.descriptor().dimensions.len() != 2
            {
                return Err(ServingRefusal::ModelTensorRefused {
                    tensor: name.to_owned(),
                    reason: "an affine sidecar must hold one value a group a row".to_owned(),
                });
            }
            let count = groups * ROWS;
            Ok(match tensor.quantization() {
                crate::QuantizationType::F32 => tensor.read_f32(count)?,
                crate::QuantizationType::Bf16 => tensor
                    .read(0, count * 2)?
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|half| f32::from_bits(u32::from(u16::from_le_bytes(*half)) << 16))
                    .collect(),
                crate::QuantizationType::F16 => tensor
                    .read(0, count * 2)?
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|half| tenta_quant::fp16_to_f32(u16::from_le_bytes(*half)))
                    .collect(),
                other => {
                    return Err(ServingRefusal::ModelTensorRefused {
                        tensor: name.to_owned(),
                        reason: format!("unsupported affine sidecar storage {other:?}"),
                    });
                }
            })
        };
        let scales = read_sidecar("output.scales")?;
        let biases = read_sidecar("output.biases")?;
        let groups = scales.len() / ROWS;
        if biases.len() != scales.len() {
            return Err(refused(
                "the projection's scales and biases differ".to_owned(),
            ));
        }
        let group = COLUMNS / groups;
        let bytes = codes.read(0, words * ROWS * 4)?;
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(COLUMNS * ROWS)
            .map_err(|_| refused("projection allocation failed".to_owned()))?;
        let short = || refused("an affine projection record is shorter than its shape".to_owned());
        for (row, row_bytes) in bytes.chunks_exact(words * 4).enumerate() {
            for column in 0..COLUMNS {
                let at = column * bits;
                let mut code = 0_u32;
                for bit in 0..bits {
                    let position = at + bit;
                    let byte = row_bytes.get(position / 8).ok_or_else(short)?;
                    code |= u32::from(byte >> (position % 8) & 1) << bit;
                }
                let slot = row * groups + column / group;
                let (scale, bias) = scales.get(slot).zip(biases.get(slot)).ok_or_else(short)?;
                let value = scale.mul_add(code as f32, *bias);
                if !value.is_finite() {
                    return Err(refused(
                        "an affine projection value is not finite".to_owned(),
                    ));
                }
                weights.push(value);
            }
        }
        Self::new(COLUMNS, ROWS, weights)
    }

    /// The hidden width read from the device.
    #[must_use]
    pub const fn input_width(&self) -> usize {
        self.input
    }

    /// The full vector width before Matryoshka truncation.
    #[must_use]
    pub const fn output_width(&self) -> usize {
        self.output
    }

    /// Projects one finite mean hidden state. Pooling is linear, so the device may answer the
    /// mean through ABI 19 instead of transferring every token's hidden state.
    pub fn project(&self, mean: &[f32]) -> ServingResult<Vec<f32>> {
        if mean.len() != self.input || mean.iter().any(|value| !value.is_finite()) {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "the embedding projection",
                reason: "the mean hidden state does not match the finite input shape".to_owned(),
            });
        }
        let projected: Vec<f32> = self
            .weights
            .chunks_exact(self.input)
            .map(|row| {
                row.iter()
                    .zip(mean)
                    .map(|(weight, value)| f64::from(*weight) * f64::from(*value))
                    .sum::<f64>() as f32
            })
            .collect();
        if projected.iter().any(|value| !value.is_finite()) {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "the embedding projection",
                reason: "the projected vector is not finite".to_owned(),
            });
        }
        Ok(projected)
    }

    /// **[`Self::project`] of several mean hidden states, bit for bit each its own.** The inputs of
    /// one pass are projected together: eight of them share each weight row's read and run eight
    /// independent sums at once, which the sequential `f64` sum of one input cannot (its adds
    /// wait on each other). Every input's sum adds the same products in the same order, from the
    /// same identity, so its vector is the one [`Self::project`] gives it alone.
    pub fn project_many(&self, means: &[&[f32]]) -> ServingResult<Vec<Vec<f32>>> {
        const LANES: usize = 8;
        for mean in means {
            if mean.len() != self.input || mean.iter().any(|value| !value.is_finite()) {
                return Err(ServingRefusal::ExecutorRefused {
                    subject: "the embedding projection",
                    reason: "the mean hidden state does not match the finite input shape"
                        .to_owned(),
                });
            }
        }
        // The identity `Iterator::sum` starts an `f64` sum from, so an empty or all-zero sum keeps
        // the sign of zero that `project` gives it.
        let identity: f64 = std::iter::empty::<f64>().sum();
        let mut projected: Vec<Vec<f32>> = means
            .iter()
            .map(|_| Vec::with_capacity(self.output))
            .collect();
        let mut columns = vec![[0.0_f64; LANES]; self.input];
        for (group, lanes) in means.chunks(LANES).zip(projected.chunks_mut(LANES)) {
            // The group's values column by column, one lane an input, so a weight meets every
            // lane's value from one contiguous run (a lane past the group's last input holds zero
            // and is never read out).
            columns.fill([0.0; LANES]);
            for (lane, mean) in group.iter().enumerate() {
                for (run, value) in columns.iter_mut().zip(mean.iter()) {
                    if let Some(slot) = run.get_mut(lane) {
                        *slot = f64::from(*value);
                    }
                }
            }
            for row in self.weights.chunks_exact(self.input) {
                let mut sums = [identity; LANES];
                for (weight, run) in row.iter().zip(&columns) {
                    let weight = f64::from(*weight);
                    for (sum, value) in sums.iter_mut().zip(run) {
                        *sum += weight * *value;
                    }
                }
                for (vector, sum) in lanes.iter_mut().zip(sums) {
                    vector.push(sum as f32);
                }
            }
        }
        if projected
            .iter()
            .any(|vector| vector.iter().any(|value| !value.is_finite()))
        {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "the embedding projection",
                reason: "the projected vector is not finite".to_owned(),
            });
        }
        Ok(projected)
    }
}

/// **A sequence-classification head of one row** (llama-nemotron-rerank-1b-v2's `score.weight`,
/// carried as the converted file's F32 `cls.output.weight`, TF-P02-079 Nemotron): the score of a
/// pair is the row's dot product with the mean over every position of the normalized hidden
/// state, divided by the configured temperature — the raw logit the model card prints, not a
/// probability. A head on the host like the yes/no softmax and the listwise projector: the encode
/// word answers the mean (ABI 19), and the product is computed here in `f64`.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreRow {
    row: Vec<f32>,
    temperature: f64,
}

impl ScoreRow {
    /// A head from its row and temperature, refused when the row is empty or holds a value that is
    /// not finite, or the temperature is not a positive finite number.
    pub fn new(row: Vec<f32>, temperature: f64) -> ServingResult<Self> {
        if row.is_empty()
            || row.iter().any(|weight| !weight.is_finite())
            || !(temperature.is_finite() && temperature > 0.0)
        {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "a score row of finite weights and a positive temperature",
            });
        }
        Ok(Self { row, temperature })
    }

    /// **The row from the admitted file**: `cls.output.weight`, F32, `[hidden, 1]`, and the
    /// temperature the admitted identity pins from its release's `config.json`. Refused for an
    /// identity with no score head.
    pub fn from_admitted(model: &crate::model::AdmittedModel) -> ServingResult<Self> {
        let Some(temperature) = model.recognised().score_temperature() else {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "a score head on this model",
            });
        };
        let tensor = model.tensor("cls.output.weight")?;
        let (hidden, rows) = (tensor.dimension(0)?, tensor.dimension(1)?);
        if rows != 1 || tensor.quantization() != crate::QuantizationType::F32 {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "a score head of one F32 row",
            });
        }
        Self::new(tensor.read_f32(hidden)?, temperature)
    }

    /// The width of the mean it reads.
    #[must_use]
    pub fn hidden(&self) -> usize {
        self.row.len()
    }

    /// **The logit of one mean-pooled state**: `row · mean / temperature`, summed in `f64`.
    pub fn score(&self, mean: &[f32]) -> ServingResult<f32> {
        if mean.len() != self.row.len() {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "the score row",
                reason: format!(
                    "a mean of {} values, the row reads {}",
                    mean.len(),
                    self.row.len()
                ),
            });
        }
        let dot: f64 = self
            .row
            .iter()
            .zip(mean)
            .map(|(weight, value)| f64::from(*weight) * f64::from(*value))
            .sum();
        Ok((dot / self.temperature) as f32)
    }
}

/// **RoBERTa's sequence classifier** (`RobertaClassificationHead`, the Polish reranker
/// `sdadas/polish-reranker-roberta-v3`, ADR-0043 amendment of 2026-12-01): the score of a pair is
/// `out · tanh(dense · h₀ + dense_bias) + out_bias` over `h₀`, the final hidden state of the first
/// position (`<s>`, ABI 68's `ENCODE_OUTPUT_FIRST_HIDDEN`). One label and no sigmoid: the raw logit,
/// what `transformers` returns and what the model card's `sentence-transformers` `CrossEncoder`
/// returns, built there with `default_activation_function=torch.nn.Identity()` (the release carries
/// no `sentence_transformers` activation of its own). The products are summed in `f64` and the logit is
/// rounded once to `f32`. The four tensors are the converted file's F32 `cls.dense.weight`
/// (`hidden × hidden`, row-major, one output a row), `cls.dense.bias`, `cls.output.weight` (one row)
/// and `cls.output.bias`.
#[derive(Clone, Debug, PartialEq)]
pub struct FirstPositionClassifier {
    hidden: usize,
    dense: Vec<f32>,
    dense_bias: Vec<f32>,
    output: Vec<f32>,
    output_bias: f32,
}

impl FirstPositionClassifier {
    /// A classifier from its four tensors, refused unless `dense` is `hidden × hidden`, both the
    /// bias and the output row are `hidden` wide, `hidden` is not zero and every value is finite.
    pub fn new(
        hidden: usize,
        dense: Vec<f32>,
        dense_bias: Vec<f32>,
        output: Vec<f32>,
        output_bias: f32,
    ) -> ServingResult<Self> {
        if hidden == 0
            || hidden.checked_mul(hidden) != Some(dense.len())
            || dense_bias.len() != hidden
            || output.len() != hidden
            || dense
                .iter()
                .chain(&dense_bias)
                .chain(&output)
                .chain(std::iter::once(&output_bias))
                .any(|value| !value.is_finite())
        {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "a first-position classifier of finite values matching its nonzero width",
            });
        }
        Ok(Self {
            hidden,
            dense,
            dense_bias,
            output,
            output_bias,
        })
    }

    /// **The classifier from the admitted file**: the four `cls.*` tensors, F32, admitted by their
    /// shapes (`[hidden, hidden]`, `[hidden]`, `[hidden, 1]`, `[1]` as GGUF lists them, the fastest
    /// dimension first). Refused for an identity with no classifier head.
    pub fn from_admitted(model: &crate::model::AdmittedModel) -> ServingResult<Self> {
        if !model.recognised().has_classifier_head() {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "a first-position classifier on this model",
            });
        }
        let read = |name: &str, shape: &[usize]| -> ServingResult<Vec<f32>> {
            let tensor = model.tensor(name)?;
            let dimensions = &tensor.descriptor().dimensions;
            let admitted = tensor.quantization() == crate::QuantizationType::F32
                && dimensions.len() == shape.len()
                && dimensions
                    .iter()
                    .zip(shape)
                    .all(|(dimension, want)| usize::try_from(*dimension) == Ok(*want));
            if !admitted {
                return Err(ServingRefusal::ModelTensorRefused {
                    tensor: name.to_owned(),
                    reason: format!("is not an F32 tensor of shape {shape:?}"),
                });
            }
            tensor.read_f32(shape.iter().product())
        };
        let hidden = model.tensor("cls.dense.bias")?.dimension(0)?;
        let dense = read("cls.dense.weight", &[hidden, hidden])?;
        let dense_bias = read("cls.dense.bias", &[hidden])?;
        let output = read("cls.output.weight", &[hidden, 1])?;
        let [output_bias] = read("cls.output.bias", &[1])?[..] else {
            return Err(ServingRefusal::ModelTensorRefused {
                tensor: "cls.output.bias".to_owned(),
                reason: "is not one value".to_owned(),
            });
        };
        Self::new(hidden, dense, dense_bias, output, output_bias)
    }

    /// The width of the first position's state it reads.
    #[must_use]
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// **The logit of one first-position state**: `out · tanh(dense · h₀ + dense_bias) + out_bias`,
    /// summed in `f64`, rounded once to `f32`.
    pub fn score(&self, first: &[f32]) -> ServingResult<f32> {
        if first.len() != self.hidden {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "the first-position classifier",
                reason: format!(
                    "a state of {} values, the classifier reads {}",
                    first.len(),
                    self.hidden
                ),
            });
        }
        let logit = self
            .dense
            .chunks_exact(self.hidden)
            .zip(&self.dense_bias)
            .zip(&self.output)
            .map(|((row, bias), weight)| {
                let pooled = row
                    .iter()
                    .zip(first)
                    .map(|(w, h)| f64::from(*w) * f64::from(*h))
                    .sum::<f64>()
                    + f64::from(*bias);
                f64::from(*weight) * pooled.tanh()
            })
            .sum::<f64>()
            + f64::from(self.output_bias);
        Ok(logit as f32)
    }
}

/// **jina-reranker-v3's projector**: `linear2 · relu(linear1 · h)`, 1024 → 512 → 512 for the
/// published model, no bias — the model's `projector.0.weight` and `projector.2.weight`, or the MLX
/// export's `linear1.weight` and `linear2.weight` (TF-P02-079 slice 4).
///
/// It is a head on the host, like the yes/no softmax: the encode word answers the hidden state after
/// the output normalization at a position, and the projection and the cosine are computed here in
/// `f64`. Both matrices are held widened to `f32`, row-major, `rows × columns`.
#[derive(Clone, Debug, PartialEq)]
pub struct ListwiseProjector {
    hidden: usize,
    inner: usize,
    output: usize,
    first: Vec<f32>,
    second: Vec<f32>,
}

impl ListwiseProjector {
    /// A projector from its two matrices: `first` is `inner × hidden`, `second` is
    /// `output × inner`. Refused when a length does not match its shape, a width is zero or a
    /// weight is not finite.
    pub fn new(
        hidden: usize,
        inner: usize,
        output: usize,
        first: Vec<f32>,
        second: Vec<f32>,
    ) -> ServingResult<Self> {
        let shaped = hidden > 0
            && inner > 0
            && output > 0
            && inner.checked_mul(hidden) == Some(first.len())
            && output.checked_mul(inner) == Some(second.len());
        if !shaped || first.iter().chain(&second).any(|value| !value.is_finite()) {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "a listwise projector whose matrices match their shapes",
            });
        }
        Ok(Self {
            hidden,
            inner,
            output,
            first,
            second,
        })
    }

    /// **Reads the projector from a safetensors file** through the one container reader
    /// (`tenta-model-formats`), under either export's names, widening BF16, F16 or F32 to `f32`.
    pub fn from_safetensors(path: &std::path::Path) -> ServingResult<Self> {
        use std::io::{Read, Seek, SeekFrom};
        use tenta_model_formats::{SafetensorsDocument, SafetensorsDtype, SafetensorsLimits};
        let refused = |reason: String| ServingRefusal::ExecutorRefused {
            subject: "the listwise projector",
            reason,
        };
        let document = SafetensorsDocument::read_file(path, SafetensorsLimits::default())
            .map_err(|error| refused(format!("{}: {error:?}", path.display())))?;
        let names = if document.tensor("projector.0.weight").is_some() {
            ["projector.0.weight", "projector.2.weight"]
        } else {
            ["linear1.weight", "linear2.weight"]
        };
        let mut file = std::fs::File::open(path).map_err(|error| refused(error.to_string()))?;
        let mut read = |name: &str| -> ServingResult<(usize, usize, Vec<f32>)> {
            let tensor = document
                .tensor(name)
                .ok_or_else(|| refused(format!("no tensor `{name}`")))?;
            let [rows, columns] = tensor.shape[..] else {
                return Err(refused(format!("`{name}` is not a matrix")));
            };
            let (rows, columns) = (
                usize::try_from(rows).map_err(|error| refused(error.to_string()))?,
                usize::try_from(columns).map_err(|error| refused(error.to_string()))?,
            );
            let width = match tensor.dtype {
                SafetensorsDtype::Bf16 | SafetensorsDtype::F16 => 2,
                SafetensorsDtype::F32 => 4,
                other => return Err(refused(format!("`{name}` is {other:?}"))),
            };
            let length = rows
                .checked_mul(columns)
                .and_then(|count| count.checked_mul(width))
                .filter(|length| *length as u64 == tensor.byte_len)
                .ok_or_else(|| refused(format!("`{name}` is not {rows} × {columns}")))?;
            let mut bytes = vec![0_u8; length];
            file.seek(SeekFrom::Start(
                document.data_offset() + tensor.relative_offset,
            ))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|error| refused(error.to_string()))?;
            let values = match tensor.dtype {
                SafetensorsDtype::Bf16 => bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
                    .collect(),
                SafetensorsDtype::F16 => bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| half_to_f32(u16::from_le_bytes(*pair)))
                    .collect(),
                _ => bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect(),
            };
            Ok((rows, columns, values))
        };
        let (inner, hidden, first) = read(names[0])?;
        let (output, second_columns, second) = read(names[1])?;
        if second_columns != inner {
            return Err(refused(format!(
                "`{}` reads {second_columns} values, `{}` makes {inner}",
                names[1], names[0]
            )));
        }
        Self::new(hidden, inner, output, first, second)
    }

    /// **Reads the projector a converted jina-reranker-v3 file carries**, as two `F32` tensors
    /// `projector.0.weight` (`[hidden, inner]` in GGUF order) and `projector.2.weight`
    /// (`[inner, output]`), from the admitted file itself — so the projector is bounded with the
    /// rest of the model by the file's recognised shape (ADR-0070).
    pub fn from_admitted(model: &crate::model::AdmittedModel) -> ServingResult<Self> {
        let first = model.tensor("projector.0.weight")?;
        let second = model.tensor("projector.2.weight")?;
        let (hidden, inner) = (first.dimension(0)?, first.dimension(1)?);
        let (second_columns, output) = (second.dimension(0)?, second.dimension(1)?);
        if second_columns != inner
            || first.quantization() != crate::QuantizationType::F32
            || second.quantization() != crate::QuantizationType::F32
        {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "a listwise projector of two F32 matrices that chain",
            });
        }
        Self::new(
            hidden,
            inner,
            output,
            first.read_f32(hidden * inner)?,
            second.read_f32(inner * output)?,
        )
    }

    /// The width of the hidden state it reads.
    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// **The projected vector of one hidden state**, every sum in `f64`.
    pub fn project(&self, hidden: &[f32]) -> ServingResult<Vec<f64>> {
        if hidden.len() != self.hidden {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "the listwise projector",
                reason: format!(
                    "a hidden state of {} values, the projector reads {}",
                    hidden.len(),
                    self.hidden
                ),
            });
        }
        let inner: Vec<f64> = self
            .first
            .chunks_exact(self.hidden)
            .map(|row| {
                row.iter()
                    .zip(hidden)
                    .map(|(weight, value)| f64::from(*weight) * f64::from(*value))
                    .sum::<f64>()
                    .max(0.0)
            })
            .collect();
        Ok(self
            .second
            .chunks_exact(self.inner)
            .map(|row| {
                row.iter()
                    .zip(&inner)
                    .map(|(weight, value)| f64::from(*weight) * value)
                    .sum::<f64>()
            })
            .collect())
    }

    /// **The listwise scores**: `hidden` holds the state at every document's marker, then the
    /// query's; each document scores the cosine of its projection against the query's.
    pub fn scores(&self, hidden: &[Vec<f32>]) -> ServingResult<Vec<f32>> {
        let projected = hidden
            .iter()
            .map(|state| self.project(state))
            .collect::<ServingResult<Vec<_>>>()?;
        let Some((query, documents)) = projected.split_last() else {
            return Err(ServingRefusal::RequestFieldMissing { field: "query" });
        };
        documents
            .iter()
            .map(|document| cosine(query, document))
            .collect()
    }

    #[cfg(test)]
    fn output(&self) -> usize {
        self.output
    }
}

/// The cosine of two vectors in `f64`; a vector of no length is refused.
fn cosine(left: &[f64], right: &[f64]) -> ServingResult<f32> {
    let dot: f64 = left.iter().zip(right).map(|(a, b)| a * b).sum();
    let norms = left.iter().map(|a| a * a).sum::<f64>().sqrt()
        * right.iter().map(|b| b * b).sum::<f64>().sqrt();
    if !(norms.is_finite() && norms > 0.0) {
        return Err(ServingRefusal::ExecutorRefused {
            subject: "the listwise projector",
            reason: "a projected vector has no length".to_owned(),
        });
    }
    Ok((dot / norms) as f32)
}

/// IEEE 754 binary16 to `f32`, exactly.
fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0_f32 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let fraction = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * fraction * 2.0_f32.powi(-24),
        0x1f if fraction == 0.0 => sign * f32::INFINITY,
        0x1f => f32::NAN,
        _ => sign * (1.0 + fraction / 1024.0) * 2.0_f32.powi(exponent - 15),
    }
}

/// **The encoder port over a plugin executor's encode word** (ADR-0043).
///
/// It borrows one seat of the executor's workspace as scratch for every input; the encode word
/// requires the seat empty and leaves it empty, so an encoder deployment holds no state between
/// requests and between inputs.
pub struct ExecutorEncoderModel {
    executor: SharedExecutor,
    /// The seats it may borrow, tried in order: a seat the backend answers held is skipped for
    /// the next (TF-P02-079 review M2). Never empty.
    slots: Vec<RequestSlotId>,
    head: Head,
    versions: PinnedVersions,
}

impl ExecutorEncoderModel {
    /// An embedding model: last-token pooling of a `hidden`-wide state, L2-normalized.
    #[must_use]
    pub fn pooling(
        executor: SharedExecutor,
        slot: RequestSlotId,
        hidden: usize,
        versions: PinnedVersions,
    ) -> Self {
        Self {
            executor,
            slots: vec![slot],
            head: Head::Pooled { hidden },
            versions,
        }
    }

    /// A mean-pooling embedding model (ABI 19): the average over every position of a
    /// `hidden`-wide state, L2-normalized. A backend that does not declare `model-encode-mean`
    /// refuses it, and the refusal reaches the caller rather than a last-token vector.
    #[must_use]
    pub fn mean_pooling(
        executor: SharedExecutor,
        slot: RequestSlotId,
        hidden: usize,
        versions: PinnedVersions,
    ) -> Self {
        Self {
            executor,
            slots: vec![slot],
            head: Head::MeanPooled { hidden },
            versions,
        }
    }

    /// A mean-pooling embedding with a host projection before L2 normalization.
    #[must_use]
    pub fn projected_mean_pooling(
        executor: SharedExecutor,
        slot: RequestSlotId,
        projection: EmbeddingProjection,
        versions: PinnedVersions,
    ) -> Self {
        Self {
            executor,
            slots: vec![slot],
            head: Head::ProjectedMean(std::rc::Rc::new(projection)),
            versions,
        }
    }

    /// The hidden width and the output code a pooling head reads, or `None` for a scoring head.
    fn pooled_output(&self) -> Option<(usize, EncodeOutput<'static>)> {
        match &self.head {
            Head::Pooled { hidden } => Some((*hidden, EncodeOutput::Hidden)),
            Head::MeanPooled { hidden } => Some((*hidden, EncodeOutput::MeanHidden)),
            Head::ProjectedMean(projection) => {
                Some((projection.input_width(), EncodeOutput::MeanHidden))
            }
            Head::YesNo { .. }
            | Head::Listwise(_)
            | Head::ScoreRow(_)
            | Head::FirstPositionClassifier(_) => None,
        }
    }

    fn normalize_pooled(&self, pooled: &[f32]) -> ServingResult<Vec<f32>> {
        match &self.head {
            Head::ProjectedMean(projection) => l2_normalized(&projection.project(pooled)?),
            _ => l2_normalized(pooled),
        }
    }

    /// A Qwen3-style yes/no cross-encoder: the score is the two-way softmax of the `yes` and `no`
    /// logits, whose token ids the caller read from the model's own tokenizer.
    #[must_use]
    pub fn yes_no(
        executor: SharedExecutor,
        slot: RequestSlotId,
        yes: u32,
        no: u32,
        versions: PinnedVersions,
    ) -> Self {
        Self {
            executor,
            slots: vec![slot],
            head: Head::YesNo { yes, no },
            versions,
        }
    }

    /// **A listwise reranker** (jina-reranker-v3): the deployment renders every document and the
    /// query into one prompt with a marker token after each, and the score of a document is the
    /// cosine of the projected hidden states at its marker and at the query's.
    #[must_use]
    pub fn listwise(
        executor: SharedExecutor,
        slot: RequestSlotId,
        projector: ListwiseProjector,
        versions: PinnedVersions,
    ) -> Self {
        Self {
            executor,
            slots: vec![slot],
            head: Head::Listwise(std::rc::Rc::new(projector)),
            versions,
        }
    }

    /// **A score-row reranker** (Nemotron rerank): each rendered pair's mean over every position
    /// (ABI 19), scored by the row on the host — the raw logit.
    #[must_use]
    pub fn score_row(
        executor: SharedExecutor,
        slot: RequestSlotId,
        row: ScoreRow,
        versions: PinnedVersions,
    ) -> Self {
        Self {
            executor,
            slots: vec![slot],
            head: Head::ScoreRow(std::rc::Rc::new(row)),
            versions,
        }
    }

    /// **A first-position classifier** (the Polish reranker): each rendered pair's first position
    /// (ABI 68), through RoBERTa's classification head on the host — the raw logit.
    #[must_use]
    pub fn first_position_classifier(
        executor: SharedExecutor,
        slot: RequestSlotId,
        classifier: FirstPositionClassifier,
        versions: PinnedVersions,
    ) -> Self {
        Self {
            executor,
            slots: vec![slot],
            head: Head::FirstPositionClassifier(std::rc::Rc::new(classifier)),
            versions,
        }
    }

    /// **The classifier's logits of several rendered pairs**: each pair's first position, then the
    /// head.
    fn classify_firsts(
        &mut self,
        classifier: &FirstPositionClassifier,
        inputs: &[&[u32]],
    ) -> ServingResult<Vec<f32>> {
        let firsts = self.run_many(
            inputs
                .iter()
                .map(|tokens| EncodeInput {
                    tokens,
                    output: EncodeOutput::FirstHidden,
                })
                .collect(),
            classifier.hidden(),
        )?;
        firsts.iter().map(|first| classifier.score(first)).collect()
    }

    /// **The logits of a head computed on the host from a hidden state**, or `None` for a head that
    /// is not one.
    fn host_head_scores(&mut self, inputs: &[&[u32]]) -> Option<ServingResult<Vec<f32>>> {
        match &self.head {
            Head::ScoreRow(row) => {
                let row = std::rc::Rc::clone(row);
                Some(self.score_rows(&row, inputs))
            }
            Head::FirstPositionClassifier(classifier) => {
                let classifier = std::rc::Rc::clone(classifier);
                Some(self.classify_firsts(&classifier, inputs))
            }
            Head::Pooled { .. }
            | Head::MeanPooled { .. }
            | Head::ProjectedMean(_)
            | Head::YesNo { .. }
            | Head::Listwise(_) => None,
        }
    }

    /// **The score-row logits of several rendered pairs**: each pair's mean, then the row.
    fn score_rows(&mut self, row: &ScoreRow, inputs: &[&[u32]]) -> ServingResult<Vec<f32>> {
        let means = self.run_many(
            inputs
                .iter()
                .map(|tokens| EncodeInput {
                    tokens,
                    output: EncodeOutput::MeanHidden,
                })
                .collect(),
            row.hidden(),
        )?;
        means.iter().map(|mean| row.score(mean)).collect()
    }

    /// **Borrows these seats for the next inputs, in this order** — the seats a concurrent driver
    /// found free ([`crate::concurrent::ConcurrentServing::free_encoder_seats`]), since a server's
    /// seats are lent to generations between encoder requests. An empty list keeps the seats it
    /// had.
    pub fn on_seats(&mut self, slots: &[RequestSlotId]) {
        if !slots.is_empty() {
            self.slots = slots.to_vec();
        }
    }

    /// **Many inputs through the encode word**, as few calls as its per-call bound allows, each
    /// answer `width` words: one call carries every input it can, so a backend may run them in one
    /// forward pass (varlen, TF-P02-079 step 5).
    fn run_many(
        &mut self,
        inputs: Vec<EncodeInput<'_>>,
        width: usize,
    ) -> ServingResult<Vec<Vec<f32>>> {
        let mut answers = Vec::with_capacity(inputs.len());
        for chunk in inputs.chunks(ENCODER_MAX_INPUTS) {
            answers.extend(self.run_call(chunk, width)?);
        }
        Ok(answers)
    }

    /// One call of the encode word over `inputs`, on the first lent seat that is not held.
    fn run_call(
        &mut self,
        inputs: &[EncodeInput<'_>],
        width: usize,
    ) -> ServingResult<Vec<Vec<f32>>> {
        let mut words = vec![vec![0.0_f32; width]; inputs.len()];
        // **A held seat is skipped for the next**: the backend answers it `BUSY` before running
        // anything, so the next seat is asked with the same inputs and the destinations untouched.
        // The seat that answered goes first from then on.
        let mut last = None;
        let mut answered = None;
        for (index, slot) in self.slots.iter().enumerate() {
            let mut destinations: Vec<&mut [f32]> =
                words.iter_mut().map(Vec::as_mut_slice).collect();
            match self
                .executor
                .borrow_mut()
                .encode(*slot, inputs, &mut destinations)
            {
                Ok(written) => {
                    answered = Some((index, written));
                    break;
                }
                Err(refusal @ ServingRefusal::EncoderSeatHeld { .. }) => last = Some(refusal),
                // the one budget short: every seat draws on it, so another seat is not asked (AMD's review M2)
                Err(refusal) => return Err(refusal),
            }
        }
        let Some((index, written)) = answered else {
            return Err(last.unwrap_or(ServingRefusal::PortNotInstalled {
                port: "a seat the encoder may borrow",
            }));
        };
        self.slots.swap(0, index);
        if written != inputs.len() as u64 {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "a non-generating forward pass",
                reason: format!(
                    "the encode word wrote {written} of {} destinations",
                    inputs.len()
                ),
            });
        }
        if words.iter().flatten().any(|word| !word.is_finite()) {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "a non-generating forward pass",
                reason: "the encode word answered a word that is not a finite number".to_owned(),
            });
        }
        Ok(words)
    }

    fn run(&mut self, input: EncodeInput<'_>, width: usize) -> ServingResult<Vec<f32>> {
        self.run_call(std::slice::from_ref(&input), width)?
            .pop()
            .ok_or_else(|| ServingRefusal::ExecutorRefused {
                subject: "a non-generating forward pass",
                reason: "the encode word answered no destination".to_owned(),
            })
    }
}

impl std::fmt::Debug for ExecutorEncoderModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ExecutorEncoderModel")
            .field("slots", &self.slots)
            .field("head", &self.head)
            .finish_non_exhaustive()
    }
}

impl EncoderModel for ExecutorEncoderModel {
    fn encode_and_pool(&mut self, tokens: &[u32]) -> ServingResult<Vec<f32>> {
        let Some((hidden, output)) = self.pooled_output() else {
            return Err(ServingRefusal::NotAnEncoderRequest {
                subject: "an embedding from a cross-encoder",
            });
        };
        let pooled = self.run(EncodeInput { tokens, output }, hidden)?;
        self.normalize_pooled(&pooled)
    }

    fn score(&mut self, tokens: &[u32]) -> ServingResult<f32> {
        if let Some(scores) = self.host_head_scores(&[tokens]) {
            return scores?
                .pop()
                .ok_or_else(|| ServingRefusal::ExecutorRefused {
                    subject: "a host scoring head",
                    reason: "the encode word answered no destination".to_owned(),
                });
        }
        let Head::YesNo { yes, no } = self.head else {
            return Err(ServingRefusal::PortNotInstalled {
                port: "cross-encoder scoring",
            });
        };
        let selected = [yes, no];
        let logits = self.run(
            EncodeInput {
                tokens,
                output: EncodeOutput::SelectedLogits(&selected),
            },
            selected.len(),
        )?;
        let [yes_logit, no_logit] = logits.as_slice() else {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "cross-encoder scoring",
                reason: "the encode word answered other than two logits".to_owned(),
            });
        };
        Ok(yes_no_score(*yes_logit, *no_logit))
    }

    fn score_selection(&self) -> Vec<u32> {
        match &self.head {
            Head::YesNo { yes, no } => vec![*yes, *no],
            Head::Pooled { .. }
            | Head::MeanPooled { .. }
            | Head::ProjectedMean(_)
            | Head::Listwise(_)
            | Head::ScoreRow(_)
            | Head::FirstPositionClassifier(_) => Vec::new(),
        }
    }

    /// **The hidden state at each marker is the last position of the prompt cut after it.** The
    /// model is causal, so a position's state depends only on the tokens up to it: the encode word's
    /// one answer per input — the last position's hidden state after the output normalization —
    /// read over each prefix is exactly the state at that marker in the whole prompt. That costs a
    /// forward pass per marker instead of one; an encode word answering several positions of one
    /// input is a Plugin ABI decision (formats-design-20261006.md, decision 4).
    fn score_listwise(&mut self, prompt: &[u32], markers: &[usize]) -> ServingResult<Vec<f32>> {
        let Head::Listwise(projector) = &self.head else {
            return Err(ServingRefusal::PortNotInstalled {
                port: "listwise reranking",
            });
        };
        let projector = std::rc::Rc::clone(projector);
        if markers.len() < 2 {
            return Err(ServingRefusal::RequestFieldMissing { field: "documents" });
        }
        let prefixes = markers
            .iter()
            .map(|marker| {
                prompt
                    .get(..=*marker)
                    .ok_or(ServingRefusal::RequestFieldOutOfRange {
                        field: "markers",
                        value: *marker as f64,
                        lowest: 0.0,
                        highest: prompt.len().saturating_sub(1) as f64,
                    })
            })
            .collect::<ServingResult<Vec<_>>>()?;
        let hidden = self.run_many(
            prefixes
                .into_iter()
                .map(|tokens| EncodeInput {
                    tokens,
                    output: EncodeOutput::Hidden,
                })
                .collect(),
            projector.hidden(),
        )?;
        projector.scores(&hidden)
    }

    fn encode_and_pool_many(&mut self, inputs: &[&[u32]]) -> ServingResult<Vec<Vec<f32>>> {
        let Some((hidden, output)) = self.pooled_output() else {
            return Err(ServingRefusal::NotAnEncoderRequest {
                subject: "an embedding from a cross-encoder",
            });
        };
        let words = self.run_many(
            inputs
                .iter()
                .map(|tokens| EncodeInput { tokens, output })
                .collect(),
            hidden,
        )?;
        if let Head::ProjectedMean(projection) = &self.head {
            let means: Vec<&[f32]> = words.iter().map(Vec::as_slice).collect();
            return projection
                .project_many(&means)?
                .iter()
                .map(|vector| l2_normalized(vector))
                .collect();
        }
        words
            .iter()
            .map(|vector| self.normalize_pooled(vector))
            .collect()
    }

    fn score_many(&mut self, inputs: &[&[u32]]) -> ServingResult<Vec<f32>> {
        if let Some(scores) = self.host_head_scores(inputs) {
            return scores;
        }
        let Head::YesNo { yes, no } = self.head else {
            return Err(ServingRefusal::PortNotInstalled {
                port: "cross-encoder scoring",
            });
        };
        let selected = [yes, no];
        let words = self.run_many(
            inputs
                .iter()
                .map(|tokens| EncodeInput {
                    tokens,
                    output: EncodeOutput::SelectedLogits(&selected),
                })
                .collect(),
            selected.len(),
        )?;
        words
            .iter()
            .map(|logits| match logits.as_slice() {
                [yes_logit, no_logit] => Ok(yes_no_score(*yes_logit, *no_logit)),
                _ => Err(ServingRefusal::ExecutorRefused {
                    subject: "cross-encoder scoring",
                    reason: "the encode word answered other than two logits".to_owned(),
                }),
            })
            .collect()
    }

    fn current_versions(&self) -> ServingResult<PinnedVersions> {
        Ok(self.versions.clone())
    }
}

/// **`σ(ℓ_yes − ℓ_no)`**, the two-way softmax over the `yes` and `no` logits, in `f64`.
#[must_use]
pub fn yes_no_score(yes: f32, no: f32) -> f32 {
    (1.0 / (1.0 + (f64::from(no) - f64::from(yes)).exp())) as f32
}

/// The vector divided by its L2 norm, accumulated in `f64`; a vector of no length is refused
/// rather than answered as a direction it does not have.
pub fn l2_normalized(vector: &[f32]) -> ServingResult<Vec<f32>> {
    let norm = vector
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    if !(norm.is_finite() && norm > 0.0) {
        return Err(ServingRefusal::ExecutorRefused {
            subject: "pooling",
            reason: "the pooled vector has no length to normalize".to_owned(),
        });
    }
    Ok(vector
        .iter()
        .map(|value| (f64::from(*value) / norm) as f32)
        .collect())
}

/// **Matryoshka truncation**: the first `dimensions` elements, L2-normalized again. A count of zero
/// or one past the vector is refused.
pub fn truncate_normalized(vector: &[f32], dimensions: u32) -> ServingResult<Vec<f32>> {
    let kept = usize::try_from(dimensions)
        .ok()
        .filter(|kept| *kept > 0)
        .and_then(|kept| vector.get(..kept))
        .ok_or(ServingRefusal::RequestFieldWrongType {
            field: "dimensions",
            expected: "a count from one to the model's embedding width",
        })?;
    l2_normalized(kept)
}

#[cfg(test)]
mod tests {
    use super::{
        ListwiseProjector, RerankTemplate, half_to_f32, l2_normalized, truncate_normalized,
        yes_no_score,
    };

    #[test]
    fn projected_pooling_commutes_with_mean_and_normalizes_after_projection() {
        let projection =
            super::EmbeddingProjection::new(2, 3, vec![2.0, 1.0, -1.0, 3.0, 1.0, -2.0])
                .expect("finite matrix");
        let first = projection.project(&[1.0, 2.0]).expect("first");
        let second = projection.project(&[3.0, -2.0]).expect("second");
        let mean = projection.project(&[2.0, 0.0]).expect("mean");
        assert_eq!(mean, vec![4.0, -2.0, 2.0]);
        for ((a, b), pooled) in first.iter().zip(&second).zip(&mean) {
            assert_eq!((*a + *b) / 2.0, *pooled);
        }
        let normalized = l2_normalized(&mean).expect("direction");
        let truncated = truncate_normalized(&normalized, 2).expect("two dimensions");
        assert!((truncated[0] - (4.0f64 / 20.0f64.sqrt()) as f32).abs() < 1e-7);
        assert!((truncated[1] - (-2.0f64 / 20.0f64.sqrt()) as f32).abs() < 1e-7);
        assert_eq!(projection.input_width(), 2);
        assert_eq!(projection.output_width(), 3);
    }

    /// **Projecting inputs together gives each the bits of projecting it alone** (the pass's inputs
    /// share each weight row's read): counts around the eight-lane group, values that cancel and
    /// round, an all-zero mean (the sign of a zero sum) and a refusal that names no partial answer.
    ///
    /// **Mutation caught.** Adding a lane's products in another order, or from another identity.
    #[test]
    fn projecting_inputs_together_gives_each_the_bits_of_projecting_it_alone() {
        let (input, output) = (37_usize, 11_usize);
        let mut state = 0x9e37_79b9_u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = (state >> 8) as f32 / (1_u32 << 24) as f32;
            (unit - 0.5) * if state & 0x7000 == 0 { 1.0e-3 } else { 40.0 }
        };
        let weights: Vec<f32> = (0..input * output).map(|_| next()).collect();
        let projection =
            super::EmbeddingProjection::new(input, output, weights).expect("finite matrix");
        for count in [0_usize, 1, 3, 8, 9, 17] {
            let mut means: Vec<Vec<f32>> = (0..count)
                .map(|_| (0..input).map(|_| next()).collect())
                .collect();
            if let Some(zero) = means.get_mut(count / 2) {
                zero.fill(0.0);
            }
            let views: Vec<&[f32]> = means.iter().map(Vec::as_slice).collect();
            let together = projection.project_many(&views).expect("together");
            assert_eq!(together.len(), count);
            for (mean, vector) in means.iter().zip(&together) {
                let alone = projection.project(mean).expect("alone");
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(vector), bits(&alone), "{count} inputs");
            }
        }
        let bad = vec![f32::NAN; input];
        let good = vec![1.0_f32; input];
        assert!(projection.project_many(&[&good, &bad]).is_err());
        assert!(projection.project_many(&[&good[..3]]).is_err());
    }

    #[test]
    fn embedding_projection_refuses_invalid_shape_nonfinite_and_overflow() {
        assert!(super::EmbeddingProjection::new(0, 2, vec![]).is_err());
        assert!(super::EmbeddingProjection::new(usize::MAX, 2, vec![]).is_err());
        assert!(super::EmbeddingProjection::new(2, 2, vec![1.0]).is_err());
        assert!(super::EmbeddingProjection::new(1, 1, vec![f32::NAN]).is_err());
        let projection = super::EmbeddingProjection::new(1, 1, vec![f32::MAX]).expect("finite");
        assert!(projection.project(&[]).is_err());
        assert!(projection.project(&[f32::INFINITY]).is_err());
        assert!(projection.project(&[2.0]).is_err());
        assert!(l2_normalized(&projection.project(&[0.0]).expect("zero")).is_err());
    }

    fn jina_template() -> super::ListwiseTemplate {
        super::ListwiseTemplate::jina_reranker_v3(
            ("<|embed_token|>".to_owned(), 151_670),
            ("<|rerank_token|>".to_owned(), 151_671),
        )
    }

    /// **The listwise prompt is jina-reranker-v3's `format_docs_prompts_func`, byte for byte**
    /// (the expected string is that Python function's output for the same input), and marker
    /// spellings in the texts are removed first, as its `sanitize_input` does.
    ///
    /// Mutation caught: a missing space or newline anywhere in the template; not sanitizing (the
    /// second document would carry a second marker); the query marker before the documents.
    #[test]
    fn the_listwise_prompt_is_the_model_cards() {
        let expected = "<|im_start|>system\nYou are a search relevance expert who can determine a ranking of the passages based on how relevant they are to the query. If the query is a question, how relevant a passage is depends on how well it answers the question. If not, try to analyze the intent of the query and assess how well each passage satisfies the intent. If an instruction is provided, you should follow the instruction when determining the ranking.<|im_end|>\n<|im_start|>user\nI will provide you with 2 passages, each indicated by a numerical identifier. Rank the passages based on their relevance to query: q\n<passage id=\"0\">\na<|embed_token|>\n</passage>\n<passage id=\"1\">\nbc<|embed_token|>\n</passage>\n<query>\nq<|rerank_token|>\n</query><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let rendered = jina_template().render(
            "q<|rerank_token|>",
            &["a".to_owned(), "b<|embed_token|>c".to_owned()],
        );
        assert_eq!(rendered.as_str(), expected);
    }

    /// **Markers are found in order, one per document then the query's; anything else is
    /// refused.**
    #[test]
    fn listwise_markers_are_one_per_document_then_the_query() {
        let template = jina_template();
        assert_eq!(
            template
                .markers(&[1, 151_670, 2, 151_670, 3, 151_671, 4], 2)
                .expect("markers"),
            vec![1, 3, 5]
        );
        assert!(
            template.markers(&[151_670, 151_671], 2).is_err(),
            "a missing document"
        );
        assert!(
            template.markers(&[151_671, 151_670, 151_670], 2).is_err(),
            "query first"
        );
        assert!(
            template
                .markers(&[151_670, 151_670, 151_671, 151_671], 2)
                .is_err(),
            "two queries"
        );
    }

    /// **The score row's logit is `row · mean / temperature` in `f64`**, and a row of a wrong
    /// width, a non-finite weight or a temperature that is not positive is refused (TF-P02-079
    /// Nemotron).
    ///
    /// Mutation caught: the temperature multiplied instead of divided, the dot product over the
    /// wrong width, or a sigmoid applied to the logit.
    #[test]
    fn the_score_row_is_the_dot_product_over_the_temperature() {
        let row = super::ScoreRow::new(vec![0.5, -2.0, 4.0], 2.0).expect("a row");
        assert_eq!(row.hidden(), 3);
        // (0.5 * 2 - 2 * 1 + 4 * 3) / 2 = 5.5
        assert_eq!(row.score(&[2.0, 1.0, 3.0]).expect("a score"), 5.5);
        assert!(row.score(&[1.0, 1.0]).is_err(), "a mean of the wrong width");
        assert!(super::ScoreRow::new(vec![f32::NAN], 1.0).is_err());
        assert!(super::ScoreRow::new(vec![1.0], 0.0).is_err());
        assert!(super::ScoreRow::new(Vec::new(), 1.0).is_err());
    }

    /// **RoBERTa's classifier is `out · tanh(dense · h₀ + b) + b` in `f64`**, pinned by values
    /// worked by hand, and a tensor of a wrong width or a value that is not finite is refused.
    ///
    /// `dense = [[1, 0], [0, 2]]`, `dense_bias = [0, -1]`, `out = [2, -3]`, `out_bias = 0.5`. For
    /// `h₀ = [0.5, 1]`: `dense · h₀ + b = [0.5, 1]`, `tanh = [0.46211715726000974,
    /// 0.7615941559557649]`, logit `0.9242343145200195 - 2.2847824678672946 + 0.5 =
    /// -0.8605481533472752`.
    ///
    /// Mutation caught: the `tanh` dropped (logit `-1.5`), a bias left out, the matrix transposed (a
    /// symmetric case would hide it, so `dense` is not symmetric: `[[1, 0.25], [0, 2]]` below).
    #[test]
    fn the_first_position_classifier_is_robertas_head() {
        let classifier = super::FirstPositionClassifier::new(
            2,
            vec![1.0, 0.0, 0.0, 2.0],
            vec![0.0, -1.0],
            vec![2.0, -3.0],
            0.5,
        )
        .expect("a classifier");
        assert_eq!(classifier.hidden(), 2);
        let logit = classifier.score(&[0.5, 1.0]).expect("a logit");
        assert!(
            (f64::from(logit) - -0.860_548_153_347_275_2).abs() < 1e-6,
            "{logit}"
        );
        // Rows are outputs: `dense · h₀` with `dense = [[1, 0.25], [0, 2]]` and `h₀ = [0, 1]` is
        // `[0.25, 2]`, `+ b = [0.25, 1]`; its transpose would give `[0, 1]`.
        let rows = super::FirstPositionClassifier::new(
            2,
            vec![1.0, 0.25, 0.0, 2.0],
            vec![0.0, -1.0],
            vec![1.0, 0.0],
            0.0,
        )
        .expect("a classifier");
        let logit = rows.score(&[0.0, 1.0]).expect("a logit");
        assert!((f64::from(logit) - 0.25_f64.tanh()).abs() < 1e-7, "{logit}");
        assert!(
            classifier.score(&[1.0]).is_err(),
            "a state of the wrong width"
        );
        let refused = |dense: Vec<f32>, bias: Vec<f32>, out: Vec<f32>, out_bias: f32| {
            super::FirstPositionClassifier::new(2, dense, bias, out, out_bias).is_err()
        };
        assert!(refused(vec![1.0; 3], vec![0.0; 2], vec![1.0; 2], 0.0));
        assert!(refused(vec![1.0; 4], vec![0.0; 3], vec![1.0; 2], 0.0));
        assert!(refused(vec![1.0; 4], vec![0.0; 2], vec![1.0; 1], 0.0));
        assert!(refused(vec![1.0; 4], vec![0.0; 2], vec![1.0; 2], f32::NAN));
        assert!(refused(
            vec![1.0, f32::INFINITY, 0.0, 0.0],
            vec![0.0; 2],
            vec![1.0; 2],
            0.0
        ));
        assert!(
            super::FirstPositionClassifier::new(0, Vec::new(), Vec::new(), Vec::new(), 0.0)
                .is_err()
        );
    }

    /// **RoBERTa's pair is `<s>{query}</s></s>{document}</s>`, its frame markup and the texts
    /// content**: a `<s>` or `</s>` the client wrote stays text.
    #[test]
    fn the_roberta_pair_writes_its_frame_as_markup() {
        let template = super::RerankTemplate::roberta_pair().expect("a template");
        let rendered = template.render("Jak dożyć 100 lat?", "a <s></s> b");
        assert_eq!(
            rendered.as_str(),
            "<s>Jak dożyć 100 lat?</s></s>a <s></s> b</s>"
        );
        let query = 3..3 + "Jak dożyć 100 lat?".len();
        let document = query.end + 8..rendered.as_str().len() - 4;
        assert_eq!(&rendered.as_str()[document.clone()], "a <s></s> b");
        assert_eq!(rendered.content_ranges(), &[query, document]);
    }

    /// **The served Polish reranker frames every reference pair to Hugging Face's ids** (ignored: it
    /// reads the converted 1.77 GB file). Each (query, document) of `pairs.json` is rendered through
    /// [`RerankTemplate::roberta_pair`] and encoded by the admitted file's own tokenizer with no
    /// framing added — the road `/v1/rerank` takes — and the ids are `reference.txt`'s, the ids
    /// `transformers`' tokenizer wrote, exactly. The admitted classifier is read and admitted by its
    /// shapes on the way.
    #[test]
    #[ignore = "reads the converted Polish reranker from <test models>"]
    fn the_roberta_pair_frames_the_reference_pairs_to_the_models_ids() {
        use crate::model::{AdmittedModel, ModelAdmissionBody};
        use crate::ports::PromptEncoder as _;
        use tenta_structured_output::json::{JsonValue, parse_json};
        let path = tenta_test_models::path("bench/polish-reranker-roberta-v3-f32.gguf");
        let mut body = ModelAdmissionBody::prepare();
        assert!(
            AdmittedModel::admit(&mut body, std::path::Path::new(path)),
            "admitted: {:?}",
            body.refusal().map(|cause| cause.to_string())
        );
        let model = body.model().expect("the admitted reranker");
        let classifier = super::FirstPositionClassifier::from_admitted(model).expect("the head");
        assert_eq!(classifier.hidden(), 1024);
        let encoder = model
            .encoder_without_framing()
            .expect("the template's frame");
        let template = super::RerankTemplate::roberta_pair().expect("the template");
        let reference_dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../evidence/TF-P02-104/polish-reranker-reference-20261130"
        );
        let pairs = std::fs::read_to_string(format!("{reference_dir}/pairs.json")).expect("pairs");
        let pairs = parse_json(
            &pairs,
            &tenta_structured_output::limits::GrammarLimits::for_request_body(1 << 20),
        )
        .expect("pairs.json");
        let JsonValue::Array(cases) = pairs.get("cases").expect("cases") else {
            panic!("cases is not an array");
        };
        let reference =
            std::fs::read_to_string(format!("{reference_dir}/reference.txt")).expect("reference");
        let mut checked = 0;
        for line in reference.lines().filter(|line| line.starts_with("rerank ")) {
            let fields: Vec<&str> = line.split_whitespace().collect();
            let (case, document): (usize, usize) = (
                fields[1].parse().expect("a case"),
                fields[2].parse().expect("a document"),
            );
            let want: Vec<u32> = fields[6]
                .strip_prefix("ids=")
                .expect("ids")
                .split(',')
                .map(|id| id.parse().expect("an id"))
                .collect();
            let Some(JsonValue::String(query)) = cases[case].get("query") else {
                panic!("case {case} has no query");
            };
            let Some(JsonValue::Array(documents)) = cases[case].get("documents") else {
                panic!("case {case} has no documents");
            };
            let JsonValue::String(text) = &documents[document] else {
                panic!("case {case} document {document} is not text");
            };
            let ids = encoder
                .encode(&template.render(query, text))
                .expect("the pair encodes");
            assert_eq!(ids, want, "case {case} document {document}");
            checked += 1;
        }
        assert_eq!(checked, 13);
    }

    /// **Nemotron's pair is the model card's text exactly**: `question:`, the query, a space, a
    /// newline, a space, a newline, a space, `passage:` and the document — what the reference's
    /// tokens were taken over (`hf_tokens.py`).
    #[test]
    fn the_nemotron_pair_is_the_model_cards_text() {
        let template = super::RerankTemplate::nemotron_pair().expect("a template");
        assert_eq!(
            template
                .render("What is the capital of China?", "Beijing.")
                .as_str(),
            "question:What is the capital of China? \n \n passage:Beijing."
        );
    }

    /// **The projector is `linear2 · relu(linear1 · h)` and the score the cosine against the
    /// query's projection**, pinned by values worked by hand.
    ///
    /// `linear1 = [[1, 0], [0, -1], [1, 1]]`, `linear2 = [[1, 0, 0], [0, 1, 1]]`. For the query
    /// `h = [2, 1]`: `linear1 · h = [2, -1, 3]`, relu `[2, 0, 3]`, projection `[2, 3]`. For a
    /// document `h = [1, -2]`: `[1, 2, -1]` → `[1, 2, 0]` → `[1, 2]`; cosine `(2 + 6) / (√13 · √5)
    /// = 0.992277876713668`. For `h = [-1, 0]`: `[-1, 0, -1]` → `[0, 0, 0]`, a vector of no length,
    /// refused.
    ///
    /// Mutation caught: dropping the relu (the first document projects `[1, 1]`, cosine
    /// 0.980580676); scoring against the first state instead of the last; transposing a matrix
    /// (the shapes refuse it).
    #[test]
    fn the_listwise_projector_scores_the_cosine_of_projections() {
        let projector = ListwiseProjector::new(
            2,
            3,
            2,
            vec![1.0, 0.0, 0.0, -1.0, 1.0, 1.0],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        )
        .expect("a projector");
        assert_eq!(projector.output(), 2);
        assert_eq!(
            projector.project(&[2.0, 1.0]).expect("projected"),
            vec![2.0, 3.0]
        );
        let scores = projector
            .scores(&[vec![1.0, -2.0], vec![2.0, 1.0]])
            .expect("one score");
        assert!(
            (f64::from(scores[0]) - 0.992_277_876_713_668).abs() < 1e-7,
            "{scores:?}"
        );
        assert!(
            projector
                .scores(&[vec![-1.0, 0.0], vec![2.0, 1.0]])
                .is_err()
        );
        assert!(
            projector.project(&[1.0]).is_err(),
            "a state of the wrong width"
        );
        assert!(ListwiseProjector::new(3, 2, 2, vec![0.0; 6], vec![0.0; 3]).is_err());
        assert!(ListwiseProjector::new(1, 1, 1, vec![f32::NAN], vec![1.0]).is_err());
    }

    /// **Half precision widens exactly**: one, the smallest subnormal, the largest finite value,
    /// a negative and infinity.
    #[test]
    fn half_precision_widens_exactly() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0x0001), 2.0_f32.powi(-24));
        assert_eq!(half_to_f32(0x7bff), 65_504.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x7c00), f32::INFINITY);
        assert!(half_to_f32(0x7e00).is_nan());
    }

    /// **The score is σ(ℓ_yes − ℓ_no), pinned by values computed by hand**, not by calling the
    /// function under test. A larger `yes` logit scores above one half; swapping the two logits
    /// moves the score to the other side of it.
    ///
    /// Mutation: computing σ(ℓ_no − ℓ_yes) fails every assertion below.
    #[test]
    fn the_yes_no_score_is_the_logistic_of_yes_minus_no() {
        // 1 / (1 + e^-3) = 0.952574126822433
        assert!((f64::from(yes_no_score(2.0, -1.0)) - 0.952_574_126_822_433).abs() < 1e-7);
        // 1 / (1 + e^3) = 0.047425873177567
        assert!((f64::from(yes_no_score(-1.0, 2.0)) - 0.047_425_873_177_567).abs() < 1e-7);
        assert_eq!(yes_no_score(0.5, 0.5), 0.5);
        assert!(yes_no_score(7.6, 13.9) < 0.5 && yes_no_score(21.5, 13.9) > 0.5);
    }

    /// **Normalization divides by the length, not by its square**: `[3, 4]` is `[0.6, 0.8]`, and
    /// every answer has length one.
    ///
    /// Mutation: dropping the square root answers `[0.12, 0.16]` and fails here.
    #[test]
    fn normalization_divides_by_the_euclidean_length() {
        assert_eq!(
            l2_normalized(&[3.0, 4.0]).expect("a length"),
            vec![0.6, 0.8]
        );
        assert_eq!(
            l2_normalized(&[0.0, -2.0]).expect("a length"),
            vec![0.0, -1.0]
        );
        let unit = l2_normalized(&[1.0, 2.0, 2.0]).expect("a length");
        let length: f64 = unit
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>()
            .sqrt();
        assert!((length - 1.0).abs() < 1e-6, "length {length}");
        assert!(l2_normalized(&[0.0, 0.0]).is_err());
        // [3, 4, 12] truncated to two dimensions is [3, 4] normalized again.
        assert_eq!(
            truncate_normalized(&[3.0, 4.0, 12.0], 2).expect("two of three"),
            vec![0.6, 0.8]
        );
    }

    #[test]
    fn a_template_renders_each_slot_once() {
        let template =
            RerankTemplate::parse("<{query}|{document}|{instruction}>", "i").expect("a template");
        assert_eq!(template.render("q", "d").as_str(), "<q|d|i>");
    }
}
