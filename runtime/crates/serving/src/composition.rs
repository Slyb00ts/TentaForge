// =============================================================================
// File: composition.rs
// Description: The identity of what a sealed model is composed as (ABI 24 group 26, ADR-0049
//              decision 10): the backend's answer held to the span the host declared, one line for
//              the operator, and the model's pinned versions recorded against it.
// Example: let pins = composed_versions(&pins, &composition)?;
// =============================================================================

//! **Why the composition is part of the pins.** A model run as a tensor group of three cards adds
//! its partial sums in another order than one card, and answers other bits (ADR-0049 ruling O1:
//! groups of 1, 2, 4 and 8 share one card's bits only for the MXFP4 contractions the canonical depth
//! cuts; every other product, and every other group size, is reproducible per topology only). The
//! model's own versions — its file, its tokenizer, its configuration — are the same whatever it is
//! composed as, so anything keyed by them alone (a request's pins, which `still_current` holds every
//! step to; the semantic fingerprint a result cache is keyed by) would mix two compositions'
//! answers. (An admitted model's snapshot hash is a pre-load identity over the uncomposed pins: it
//! names the model before any load composed it.) The host therefore records the composition the backend answers
//! (`get_tensor_composition`) inside the configuration pin of a model that is a tensor group:
//! [`composed_versions`]. A model that is no group — one card, or a span of layer stages, each layer
//! whole on one card and so one card's bits — keeps the pins it always had, byte for byte.
//!
//! **What the identity covers**: the group's size, its attention layout and grid, its sum rule, the
//! canonical depth, the exchange algorithm of every pass class and the precision partials cross in
//! — the facts the backend's load settled. One-shot and two-shot answer the same bits by
//! construction (ADR-0049 decision 4: both end in the rank tree), so keying on the measured
//! algorithm is conservative: a restart that measures the other algorithm misses rather than mixes.
//!
//! **What it does not cover**: an order the backend fixes from the model's shape and its own build, which the
//! answer does not name (the decode attention's position streams, a function of the rank's query heads). Within
//! one process that order is one for the model; across builds the pins move with [`COMPOSITION_VERSION`] and a
//! persistent tier's rows with the executable's bytes (`prefix_persist::computation_identity`).

use std::io;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::repr::{
    PrecisionCapabilityRepr, PrecisionRoleRepr, TensorCompositionRepr, TensorPlacementRepr,
    precision_role,
};
use tenta_request_runtime::intake::PinnedVersions;
use tenta_security::CanonicalWriter;

/// The domain a composition's identity is hashed under.
const COMPOSITION_DOMAIN: &str = "tensor-composition";
/// The domain a configuration pin recorded against a composition is hashed under.
const COMPOSED_CONFIGURATION_DOMAIN: &str = "composed-configuration";
/// The version of both hashes. It moves when a backend's summation order changes under an unchanged composition
/// (version 2: the NVIDIA decode attention takes 32 or 64 position streams on a rank of few query heads; version 3: 16
/// on a rank of many; version 4: the NVIDIA tensor group's prompt attention is the key-split half-probability one by
/// default; version 5: the NVIDIA tensor group's exchange carries BF16 values by default; version 6: the NVIDIA decode
/// flash attention of a rank of one or two key heads cuts a row into finer position splits; version 7: a rank of one
/// key head cuts a row of more than 32,768 positions into up to 128 splits instead of 64; version 8: an encoder that
/// multiplies Q8 activation blocks on the integer unit records that choice in its pins; version 9: a graph whose
/// convolutions multiply `f16` operands on the matrix unit records the format in its configuration pin; version 10: an
/// encoder whose attention runs in half precision on the matrix unit records the format in its pins, and EmbeddingGemma 2's
/// attention does by default; version 11: the NVIDIA graph engine's global average pool sums a plane in one fixed tree order, so every graph
/// loaded under a plan records it; version 12: the AMD tensor pair's exchange carries BF16 values by default; version 13: the
/// AMD FP8 cache attention leaves each slice's record in half precision; version 14: the AMD FP8 cache attention cuts a
/// stepping row into slices by its own length, doubling the slice past 128 on the pair's cards; version 15: past 256;
/// version 16: an AMD hybrid tensor group of more than two cards exchanges BF16 values by default, summed by the rank tree;
/// version 17: the NVIDIA graph engine's matrix-unit Conv cuts a sum of 288 terms or more over few tiles of one image into shares and combines them
/// in order, by the target's rows of `conv_mma_split_rule`, so a graph on `f16` operands sums in another order on sm_121a and sm_86),
/// so a pin, a cache address or a persisted row from before the change never matches one after it.
const COMPOSITION_VERSION: u32 = 17;
/// The domain a configuration pin recorded against an encoder's activation format is hashed under.
const ACTIVATION_DOMAIN: &str = "encoder-activation";
/// One FP16 term per prompt operand has different logits from exact and paired products.
const SINGLE_HALF_PROMPT_DOMAIN: &str = "single-half-prompt";
/// The original Nano matrices multiplied by a single BF16 term, independent of legacy BF16.
const SINGLE_BFLOAT_PROMPT_DOMAIN: &str = "single-bf16-prompt";
/// The same prompt on a card whose kernels are built for one of several architectures, which the pin names.
const SINGLE_BFLOAT_PROMPT_ON_DOMAIN: &str = "single-bf16-prompt-on";
/// The domain a graph's configuration pin recorded against the format its convolutions multiply in is hashed under.
const GRAPH_CONV_DOMAIN: &str = "graph-conv-operands";

fn hashing(error: impl std::fmt::Display) -> io::Error {
    io::Error::other(format!("hashing a tensor composition: {error}"))
}

/// **Holds the backend's composition to the span the host declared** (ABI 24): a tensor span of
/// `ranks` cards (one for a load that declared no group) answers that many ranks, and a group
/// answers the layout and grid its placement answered (`placement`, rank zero's answer to the
/// declared size; `None` for a load whose placement the host did not ask, an emulated group). A
/// composition that is not the declared one is refused by name: the pool was cut, and the pins
/// would be recorded, against the declared group.
///
/// # Errors
///
/// The two figures that differ, by name.
pub fn admit_composition(
    composition: &TensorCompositionRepr,
    ranks: usize,
    placement: Option<&TensorPlacementRepr>,
) -> io::Result<()> {
    let answered = usize::try_from(composition.ranks).unwrap_or(usize::MAX);
    // a load that declared no group may still be one the backend's developer mode runs as a group
    // of rank engines on one card (emulation): the host records what was run
    if ranks > 1 && answered != ranks {
        return Err(io::Error::other(format!(
            "the backend composed the model as {answered} ranks and the span declared {ranks}"
        )));
    }
    if let Some(placement) = placement
        && (
            composition.layout,
            composition.key_groups,
            composition.slices,
        ) != (placement.layout, placement.key_groups, placement.slices)
    {
        return Err(io::Error::other(format!(
            "the backend composed the group's attention as layout {} {}x{} and its placement \
             answered layout {} {}x{}",
            composition.layout,
            composition.key_groups,
            composition.slices,
            placement.layout,
            placement.key_groups,
            placement.slices
        )));
    }
    Ok(())
}

/// **Holds the exchange a group answers to what the backend advertised** (ABI 24 admits the codes
/// `bf16` and `f16` beside `f32` and `e4m3-block16` without a version bump, so the capability row of
/// the `tensor-parallel-exchange` role is what says which a backend computes): a tensor group whose
/// composition names an exchange encoding that is neither the exact `f32` one nor advertised by the
/// role's row (or by no row) is refused by name. One card has no exchange and is never refused.
///
/// # Errors
///
/// The encoding the composition answers and the fact that the backend did not advertise it.
pub fn admit_exchange_advertised(
    composition: &TensorCompositionRepr,
    capabilities: &[PrecisionCapabilityRepr],
) -> io::Result<()> {
    let encoding = composition.exchange_encoding;
    if !composition.is_group() || encoding == TensorCompositionRepr::ENCODING_F32 {
        return Ok(());
    }
    let advertised = capabilities
        .iter()
        .find(|row| row.role == precision_role::TENSOR_PARALLEL_EXCHANGE)
        .is_some_and(|row| row.computes(encoding));
    if advertised {
        return Ok(());
    }
    let name = TensorCompositionRepr::precision_name(encoding, composition.exchange_block)
        .map_or_else(|| encoding.to_string(), str::to_owned);
    Err(io::Error::other(format!(
        "the backend composed the group's exchange as {name} (encoding {encoding}) and its capability row for \
         tensor-parallel-exchange does not advertise it"
    )))
}

/// **The identity of a group's composition**, or `None` for a model that is no group: every field
/// [`TensorCompositionRepr`] answers, in its order, hashed under one domain.
///
/// # Errors
///
/// The hash's own refusal.
pub fn composition_identity(
    composition: &TensorCompositionRepr,
) -> io::Result<Option<ContentHash>> {
    if !composition.is_group() {
        return Ok(None);
    }
    let mut writer = CanonicalWriter::new();
    writer.text(COMPOSITION_DOMAIN);
    for word in [
        composition.ranks,
        composition.layout,
        composition.key_groups,
        composition.slices,
        composition.sum_rule,
        composition.canonical_depth,
        composition.step_exchange,
        composition.verify_exchange,
        composition.chunk_exchange,
        composition.exchange_encoding,
        composition.exchange_block,
    ] {
        writer.u32(word);
    }
    let schema = SchemaId::new(COMPOSITION_DOMAIN, COMPOSITION_VERSION).map_err(hashing)?;
    writer.hash(schema).map(Some).map_err(hashing)
}

/// **`pins` recorded against what the model is composed as**: unchanged for a model that is no
/// group; for a tensor group, the configuration pin replaced by the hash of the old one and the
/// composition's [`composition_identity`], so two compositions of one model never share a pin (and
/// nothing keyed by the pins — a request's `still_current`, a semantic fingerprint — mixes them),
/// while the model and processor pins and the context window stay what admission
/// derived.
///
/// # Errors
///
/// The hash's own refusal.
pub fn composed_versions(
    pins: &PinnedVersions,
    composition: &TensorCompositionRepr,
) -> io::Result<PinnedVersions> {
    let Some(identity) = composition_identity(composition)? else {
        return Ok(pins.clone());
    };
    let mut writer = CanonicalWriter::new();
    writer.text(COMPOSED_CONFIGURATION_DOMAIN);
    writer.digest(pins.configuration());
    writer.digest(&identity);
    let schema =
        SchemaId::new(COMPOSED_CONFIGURATION_DOMAIN, COMPOSITION_VERSION).map_err(hashing)?;
    let configuration = writer.hash(schema).map_err(hashing)?;
    Ok(PinnedVersions::pin(
        pins.model().clone(),
        pins.processors().clone(),
        configuration,
        pins.context_window(),
    ))
}

/// **Bind the configuration to the effective activation and attention plan** (ABI 22).
/// Integer products, FP8 decode, half attention with typed activations and distinct
/// accumulation rules can change a row's bits. Hash the existing configuration and
/// the effective roles so a cached result can only serve the matching plan.
///
/// One-term FP16 and BF16 prompts have separate domains. Encoding alone would
/// collide with earlier products. Plans outside these cases keep their original pins.
///
/// **The architecture of the card.** NVIDIA leaves the order inside a BF16 `mma` open, so one executable answers other bits for
/// one BF16 term on another kernel target. `architecture` names the target of the card the model was opened on, or `None` for a
/// backend whose bits do not depend on it. It is asked under that plan alone.
///
/// # Errors
///
/// The refusal of `architecture`, an architecture without a name, or the hash's own refusal.
pub fn activation_versions(
    pins: &PinnedVersions,
    plan: &[PrecisionRoleRepr],
    architecture: impl FnOnce() -> io::Result<Option<&'static str>>,
) -> io::Result<PinnedVersions> {
    let encoding_of = |which: u32| {
        plan.iter()
            .find(|entry| entry.role == which)
            .map(|entry| entry.encoding)
    };
    let (prompt, decode) = (
        encoding_of(precision_role::PROMPT_ACTIVATION),
        encoding_of(precision_role::DECODE_ACTIVATION),
    );
    let (query_key, probability_value) = (
        encoding_of(precision_role::ATTENTION_QK),
        encoding_of(precision_role::ATTENTION_PV),
    );
    let has_format =
        |encoding: Option<u32>| encoding.is_some_and(|e| e != PrecisionRoleRepr::NATIVE);
    let prompt_domain = plan.iter().find_map(|entry| {
        if entry.role != precision_role::PROMPT_ACTIVATION || entry.parameters != [1, 0, 0, 0] {
            return None;
        }
        match entry.encoding {
            tenta_core_types::encoding_code::PLAN_FP16 => Some(SINGLE_HALF_PROMPT_DOMAIN),
            tenta_core_types::encoding_code::PLAN_BF16 => Some(SINGLE_BFLOAT_PROMPT_DOMAIN),
            _ => None,
        }
    });
    let half_attention =
        [query_key, probability_value].contains(&Some(tenta_core_types::encoding_code::PLAN_FP16));
    // integer products: Q8 activation blocks (the CPU), `int8` activations under a scale a token (the Apple GPU's W8A8
    // prompt product) or 16-bit codes (NemoChonk Nano's decode rows), each other bits than the half-precision or `f32`
    // products
    let integer = [
        tenta_core_types::encoding_code::PLAN_Q8_BLOCKS,
        tenta_core_types::encoding_code::PLAN_INT8,
        tenta_core_types::encoding_code::PLAN_INT16,
    ]
    .iter()
    .any(|code| prompt == Some(*code) || decode == Some(*code));
    // the attention's accumulation: half-precision accumulators, or the block-capped split rule (its blocks are the answer's first
    // parameter); a model on neither keeps the pins it had
    let accumulate = plan
        .iter()
        .find(|entry| entry.role == precision_role::ATTENTION_ACCUMULATE);
    let half_accumulate = accumulate.is_some_and(|entry| {
        entry.encoding == tenta_core_types::encoding_code::PLAN_FP16 || entry.parameters[0] != 0
    });
    // the decode passes' activations rounded to E4M3 (the `decode-activation` FP8 option, TF-P02-104): every step and verify
    // row answers other bits than the native MXFP4 activations do
    let fp8_decode = decode == Some(tenta_core_types::encoding_code::PLAN_FP8_E4M3);
    if !integer
        && prompt_domain.is_none()
        && !half_accumulate
        && !fp8_decode
        && !((has_format(prompt) || has_format(decode)) && half_attention)
    {
        return Ok(pins.clone());
    }
    let architecture = match prompt_domain {
        Some(SINGLE_BFLOAT_PROMPT_DOMAIN) => architecture()?,
        _ => None,
    };
    if architecture.is_some_and(|name| name.trim().is_empty()) {
        return Err(io::Error::other(
            "the card of a single-term BF16 prompt has an architecture without a name",
        ));
    }
    let mut writer = CanonicalWriter::new();
    let domain = match architecture {
        Some(_) => SINGLE_BFLOAT_PROMPT_ON_DOMAIN,
        None => prompt_domain.unwrap_or(ACTIVATION_DOMAIN),
    };
    writer.text(domain);
    writer.digest(pins.configuration());
    if let Some(name) = architecture {
        writer.text(name);
    }
    for encoding in [prompt, decode, query_key, probability_value] {
        writer.u32(encoding.unwrap_or(PrecisionRoleRepr::NATIVE));
    }
    if let Some(entry) = accumulate.filter(|_| half_accumulate) {
        writer.u32(entry.encoding);
        writer.u32(u32::try_from(entry.parameters[0]).unwrap_or(u32::MAX));
    }
    let schema = SchemaId::new(domain, COMPOSITION_VERSION).map_err(hashing)?;
    let configuration = writer.hash(schema).map_err(hashing)?;
    Ok(PinnedVersions::pin(
        pins.model().clone(),
        pins.processors().clone(),
        configuration,
        pins.context_window(),
    ))
}

/// **A graph's `configuration` pin recorded against the plan it loaded under** (the `prompt-activation` and `decode-activation`
/// roles, ABI 22): a graph whose convolutions round their operands to half precision answers other bits than one that
/// computes in `f32`, and the NVIDIA engine's order of sums (the global average pool's fixed tree) is part of the composition
/// version, so a graph that loaded under a plan has the hash of the old pin, the two roles' encodings and the version, and nothing
/// keyed by the pins mixes two compositions. A graph under no plan (a backend the host sends none) keeps the pin it always had, byte for byte.
///
/// **The activation storage** (`parameters[1]`, ADR-0050 amendment of 2026-12-02): a nonzero storage word is hashed after the
/// operand terms (the terms then written even where they are zero, so no pair of words spells another), and a half-stored graph
/// shares no pin or golden with the `f32`-stored road; a storage of `0` hashes nothing, so every pin written before the word is
/// unchanged and `COMPOSITION_VERSION` does not move. The Conv a half storage starts at (`parameters[2]`, the amendment of
/// 2026-12-04) is hashed after the storage where it is nonzero, so a graph half-stored from a Conv shares no pin with the whole graph's.
///
/// # Errors
///
/// The hash's own refusal.
pub fn graph_conv_configuration(
    configuration: &ContentHash,
    plan: &[PrecisionRoleRepr],
) -> io::Result<ContentHash> {
    let encoding_of = |which: u32| {
        plan.iter()
            .find(|entry| entry.role == which)
            .map(|entry| entry.encoding)
    };
    let (prompt, decode) = (
        encoding_of(precision_role::PROMPT_ACTIVATION),
        encoding_of(precision_role::DECODE_ACTIVATION),
    );
    if prompt.is_none() && decode.is_none() {
        return Ok(configuration.clone());
    }
    let mut writer = CanonicalWriter::new();
    writer.text(GRAPH_CONV_DOMAIN);
    writer.digest(configuration);
    for encoding in [prompt, decode] {
        writer.u32(encoding.unwrap_or(PrecisionRoleRepr::NATIVE));
    }
    // one binary16 term an operand (ADR-0050 amendment of 2026-12-01) and the pairs on the MatMuls too (the amendment of
    // 2026-12-04) answer other bits than the pairs: a nonzero term count is hashed; the pair road's zero keeps the pin it always had
    let (terms, storage, from) = plan
        .iter()
        .find(|entry| entry.role == precision_role::PROMPT_ACTIVATION)
        .map_or((0, 0, 0), |entry| {
            (
                entry.parameters[0],
                entry.parameters[1],
                entry.parameters[2],
            )
        });
    if terms != 0 || storage != 0 {
        writer.u64(terms);
    }
    if storage != 0 {
        writer.u64(storage);
        if from != 0 {
            writer.u64(from);
        }
    }
    let schema = SchemaId::new(GRAPH_CONV_DOMAIN, COMPOSITION_VERSION).map_err(hashing)?;
    writer.hash(schema).map_err(hashing)
}

/// **The composition as the startup line spells it**: `ranks=N layout=<..> sum=<..>
/// canonical_depth=d exchange=step:<..>,verify:<..>,chunk:<..> exchange_precision=<..>`, or
/// `ranks=1 canonical_depth=d` for a model that is no group.
#[must_use]
pub fn composition_label(composition: &TensorCompositionRepr) -> String {
    use TensorCompositionRepr as Composition;
    if !composition.is_group() {
        return format!("ranks=1 canonical_depth={}", composition.canonical_depth);
    }
    let layout = match TensorPlacementRepr::layout_name(composition.layout) {
        Some("grid") => format!("grid:{}x{}", composition.key_groups, composition.slices),
        Some(name) => name.to_owned(),
        None => composition.layout.to_string(),
    };
    let word = |name: Option<&'static str>| name.unwrap_or("?");
    format!(
        "ranks={} layout={layout} sum={} canonical_depth={} exchange=step:{},verify:{},chunk:{} \
         exchange_precision={}",
        composition.ranks,
        word(Composition::sum_name(composition.sum_rule)),
        composition.canonical_depth,
        word(Composition::exchange_name(composition.step_exchange)),
        word(Composition::exchange_name(composition.verify_exchange)),
        word(Composition::exchange_name(composition.chunk_exchange)),
        word(exchange_precision(composition)),
    )
}

/// **A group's exchange encoding, as `exchange_precision=` of [`composition_label`] names it**
/// (`bf16`, `f32`, ...); `None` for one card, which exchanges nothing, or a code this build does
/// not name. The one word the label and `GET /v1/stats` both read.
#[must_use]
pub fn exchange_precision(composition: &TensorCompositionRepr) -> Option<&'static str> {
    if !composition.is_group() {
        return None;
    }
    TensorCompositionRepr::precision_name(composition.exchange_encoding, composition.exchange_block)
}

/// The pins of a model whose prompts run under one BF16 term on a card of this architecture.
#[cfg(test)]
pub(crate) fn pins_of_one_bfloat_term(
    base: &PinnedVersions,
    architecture: &'static str,
) -> PinnedVersions {
    let plan = [PrecisionRoleRepr::request(
        precision_role::PROMPT_ACTIVATION,
        PrecisionRoleRepr::PREFERRED,
        tenta_core_types::encoding_code::PLAN_BF16,
        [1, 0, 0, 0],
    )];
    activation_versions(base, &plan, || Ok(Some(architecture))).expect("the pins of a BF16 prompt")
}

#[cfg(test)]
mod tests {
    use super::*;
    use TensorCompositionRepr as Composition;

    fn pins() -> PinnedVersions {
        crate::fixture::versions()
    }

    /// The pins on a backend whose bits depend on no architecture.
    fn activation_versions(
        pins: &PinnedVersions,
        plan: &[PrecisionRoleRepr],
    ) -> io::Result<PinnedVersions> {
        super::activation_versions(pins, plan, || Ok(None))
    }

    /// **A group's exchange encoding the backend did not advertise is refused**: BF16 and f16 are admitted by the
    /// composition's layout check without a version bump, so this check against the capability row is what keeps a
    /// backend from answering a wire it never claimed. The exact `f32` exchange and one card need no row.
    /// **Mutation caught:** the row not consulted, the role not matched, or one card refused.
    #[test]
    fn an_exchange_the_backend_did_not_advertise_is_refused() {
        use PrecisionCapabilityRepr as Row;
        let with_encoding = |encoding, block| Composition {
            exchange_encoding: encoding,
            exchange_block: block,
            ..pair()
        };
        let bf16 = with_encoding(Composition::ENCODING_BF16, 0);
        let f16 = with_encoding(Composition::ENCODING_F16, 0);
        let e4m3 = with_encoding(Composition::ENCODING_E4M3, Composition::E4M3_BLOCK);
        let nvidia = [
            Row::native(precision_role::KV_CACHE_KEY).with(Composition::ENCODING_BF16),
            Row::native(precision_role::TENSOR_PARALLEL_EXCHANGE)
                .with(Composition::ENCODING_BF16)
                .with(Composition::ENCODING_F32),
        ];
        let amd = [Row::native(precision_role::TENSOR_PARALLEL_EXCHANGE)
            .with(Composition::ENCODING_F32)
            .with(Composition::ENCODING_E4M3)];
        // advertised wires pass
        assert!(admit_exchange_advertised(&bf16, &nvidia).is_ok());
        assert!(admit_exchange_advertised(&e4m3, &amd).is_ok());
        // the exact exchange needs no row, even for a backend whose row names nothing else
        let bare = [Row::native(precision_role::TENSOR_PARALLEL_EXCHANGE)];
        assert!(admit_exchange_advertised(&pair(), &bare).is_ok());
        assert!(admit_exchange_advertised(&pair(), &[]).is_ok());
        // a wire the row does not advertise is refused, and so is one with no row at all
        let refused =
            admit_exchange_advertised(&bf16, &amd).expect_err("amd never advertised bf16");
        assert!(refused.to_string().contains("bf16"), "{refused}");
        assert!(admit_exchange_advertised(&f16, &nvidia).is_err());
        assert!(admit_exchange_advertised(&e4m3, &nvidia).is_err());
        assert!(admit_exchange_advertised(&bf16, &bare).is_err());
        assert!(admit_exchange_advertised(&bf16, &[]).is_err());
        // another role's advertisement does not count
        let wrong_role =
            [Row::native(precision_role::KV_CACHE_KEY).with(Composition::ENCODING_BF16)];
        assert!(admit_exchange_advertised(&bf16, &wrong_role).is_err());
        // one card has no exchange
        let one_card = Composition {
            exchange_encoding: Composition::ENCODING_BF16,
            ..Composition::single(3)
        };
        assert!(admit_exchange_advertised(&one_card, &[]).is_ok());
    }

    fn pair() -> Composition {
        Composition {
            struct_size: std::mem::size_of::<Composition>(),
            ranks: 2,
            layout: TensorPlacementRepr::LAYOUT_KEY_HEADS,
            key_groups: 1,
            slices: 1,
            sum_rule: Composition::SUM_PAIR,
            canonical_depth: 3,
            step_exchange: Composition::EXCHANGE_PAIR,
            verify_exchange: Composition::EXCHANGE_PAIR,
            chunk_exchange: Composition::EXCHANGE_PAIR,
            exchange_encoding: Composition::ENCODING_F32,
            exchange_block: 0,
            reserved: 0,
        }
    }

    fn three() -> Composition {
        Composition {
            ranks: 3,
            sum_rule: Composition::SUM_RANK_TREE,
            step_exchange: Composition::EXCHANGE_ONE_SHOT,
            verify_exchange: Composition::EXCHANGE_ONE_SHOT,
            chunk_exchange: Composition::EXCHANGE_TWO_SHOT,
            ..pair()
        }
    }

    /// What [`activation_versions`] gave before it could be asked for a card, one a plan (`plans`), on one card and in a group.
    const PINS_WITHOUT_A_CARD: [[&str; 2]; 9] = [
        [
            "0303030303030303030303030303030303030303030303030303030303030303",
            "609d41f265656acc5cebd862985956d756fb981d7af0a051a37f9a6a59d88e3c",
        ],
        [
            "507187d5e3fa156ff5afa1be2d828b39af11e499d7a746c425b620d30b23dd15",
            "0428207fabf88acf0dc15276fa3094bf73c764bbaa4eacadd2a6dfded12a96ae",
        ],
        [
            "9a035139a5cf645a1917c5d97587718cc559490a0facb85028dea6f3c5fac86c",
            "11fe3f0fb8226eec32411a8dc7d2322cd26edf6a427ee4488b259a5d6ead4833",
        ],
        [
            "f7731a55f3b2ce5f063910aa7d4fbb30d3918135d663246799b9753ea977c4c8",
            "ac1e642825ec11ca8424c58337e81abc166f3d4b48f30a9238efa936c0975165",
        ],
        [
            "fa0b3384a613552857ceab3ed26b607e8a35ef0b7e8f4e098b8a6feb93a6c8b6",
            "f1cf85b4d529fcaf1eb28892fc3e4d98d448beb8ad2443a1be36632e9cb1d0f4",
        ],
        [
            "b315bfa2b3de9bc9d9d88d7b1ec502ce3a6ffed86114c112ff619e51dd9e8c94",
            "385a6f4c7e7b254d4d98034fd906c62029728b256b1a669500f001571301c4f7",
        ],
        [
            "a52e567115be43674537d47bc13a222f547df06b2c1662b02341038fc74bafa0",
            "f8d730aab5920ec4ea6aebc68c402ba01a9bf73fbb943a5620fcdeffb7a8873b",
        ],
        [
            "0303030303030303030303030303030303030303030303030303030303030303",
            "609d41f265656acc5cebd862985956d756fb981d7af0a051a37f9a6a59d88e3c",
        ],
        [
            "0303030303030303030303030303030303030303030303030303030303030303",
            "609d41f265656acc5cebd862985956d756fb981d7af0a051a37f9a6a59d88e3c",
        ],
    ];

    /// One plan of each kind that the function tells apart: exact, INT8 blocks, INT8, 16-bit decode codes, FP8 decode, one FP16
    /// term, half accumulators, a declined BF16 term and the legacy BF16 form.
    fn plans() -> [Vec<PrecisionRoleRepr>; 9] {
        use PrecisionRoleRepr as Role;
        use tenta_core_types::encoding_code as code;
        let asked =
            |which, format, terms| Role::request(which, Role::PREFERRED, format, [terms, 0, 0, 0]);
        let prompt = precision_role::PROMPT_ACTIVATION;
        let decode = precision_role::DECODE_ACTIVATION;
        let declined = Role::answer(
            &asked(prompt, code::PLAN_BF16, 1),
            Role::NATIVE,
            [0; 4],
            Role::REASON_NOT_COMPUTED,
        );
        [
            vec![
                asked(prompt, Role::NATIVE, 0),
                asked(decode, Role::NATIVE, 0),
            ],
            vec![asked(prompt, code::PLAN_Q8_BLOCKS, 0)],
            vec![asked(prompt, code::PLAN_INT8, 0)],
            vec![asked(decode, code::PLAN_INT16, 0)],
            vec![asked(decode, code::PLAN_FP8_E4M3, 0)],
            vec![asked(prompt, code::PLAN_FP16, 1)],
            vec![asked(
                precision_role::ATTENTION_ACCUMULATE,
                code::PLAN_FP16,
                192,
            )],
            vec![declined],
            vec![asked(prompt, code::PLAN_BF16, 0)],
        ]
    }

    fn hex(hash: &ContentHash) -> String {
        hash.digest().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// **Every plan but one BF16 term keeps the pins it had, and never asks for the card.**
    ///
    /// **Mutation.** Ask before the plan is known, or hash the architecture under every plan: a row fails.
    #[test]
    fn other_plans_keep_their_pins_and_never_ask_for_the_card() {
        let base = pins();
        let group = composed_versions(&base, &pair()).expect("group");
        for (plan, known) in plans().iter().zip(PINS_WITHOUT_A_CARD) {
            for (base, known) in [&base, &group].into_iter().zip(known) {
                let asked = || panic!("{plan:?} asked for the card");
                let found = super::activation_versions(base, plan, asked).expect("pins");
                assert_eq!(hex(found.configuration()), known, "{plan:?}");
            }
        }
    }

    fn one_bfloat_term() -> [PrecisionRoleRepr; 1] {
        [PrecisionRoleRepr::request(
            precision_role::PROMPT_ACTIVATION,
            PrecisionRoleRepr::PREFERRED,
            tenta_core_types::encoding_code::PLAN_BF16,
            [1, 0, 0, 0],
        )]
    }

    /// **One BF16 term has a pin for each architecture**, on one card and in a group, under one executable. A backend without
    /// architectures keeps the pin that it had. Root key and digest of a persisted row follow the pin. A script of its own computed
    /// the known answers, and the two that the function gave before.
    ///
    /// **Mutation.** Leave the name out of the hash, or write it into the old domain's pin: a row fails.
    #[test]
    fn one_bfloat_term_has_a_pin_for_each_architecture() {
        use crate::prefix_cache::{PrefixScope, root_key};
        use crate::prefix_tiers::pins_digest;
        let base = pins();
        let group = composed_versions(&base, &pair()).expect("group");
        let plan = one_bfloat_term();
        let scope = PrefixScope::Tenant { tenant: 1 };
        let mut seen = Vec::new();
        for (base, known) in [
            (
                &base,
                [
                    "8333b1ea819fbd5e60139867cc50396221d6e99196d5c735122cded19e616e88",
                    "4a24b34e5e6dd94610da538c550c3fc4faf397e83d26b8502974de924a008323",
                    "8359b05789da2427dfe4596223beb3cf5cc0567bbb3af46acbfb9c93a47d517d",
                    "2577ee4e6ad2ef64d48a6eae419a721bfc5a18c38772d2560a442acdda094fb4",
                ],
            ),
            (
                &group,
                [
                    "7c2d83c50cc96422209a27a6da3a11cbbfef28a267a7857f639fa769d82065a2",
                    "2d76efdeea0aee9788b440c1e68219adc84af060eb9ea96cb2466371f5b361f0",
                    "680d8e221a1720bb3aecd19fb065ddd84d79b1d210df4dfe3139dbdf2e7db8bc",
                    "f7ee3eb6c3b9a828c01fadf9be0c1f7fe2426cda1f719dee6ccd30e798bb9ffd",
                ],
            ),
        ] {
            let on = |name| super::activation_versions(base, &plan, || Ok(name)).expect("pins");
            let names = [None, Some("sm86"), Some("sm89"), Some("sm121a")];
            for (name, known) in names.into_iter().zip(known) {
                assert_eq!(hex(on(name).configuration()), known, "{name:?}");
                let found = on(name);
                assert_eq!(found, on(name));
                assert_eq!(
                    (found.model(), found.processors(), found.context_window()),
                    (base.model(), base.processors(), base.context_window())
                );
                seen.push((root_key(&found, scope), pins_digest(&found, &[7; 32])));
            }
        }
        for (index, (root, digest)) in seen.iter().enumerate() {
            for (other_root, other_digest) in &seen[..index] {
                assert_ne!(root, other_root);
                assert_ne!(digest, other_digest);
            }
        }
    }

    /// **No pin without the architecture where a backend owes one**: its refusal is handed on, and an empty name is refused.
    ///
    /// **Mutation.** Take a refusal or an empty name for a backend without architectures: a row fails.
    #[test]
    fn one_bfloat_term_is_refused_without_its_architecture() {
        let base = pins();
        let on = |answer: io::Result<Option<&'static str>>| {
            super::activation_versions(&base, &one_bfloat_term(), || answer)
                .expect_err("no pin")
                .to_string()
        };
        assert_eq!(
            on(Err(io::Error::other("card 3 is silent"))),
            "card 3 is silent"
        );
        for empty in ["", " "] {
            assert!(on(Ok(Some(empty))).contains("without a name"));
        }
    }

    /// The release's single BF16 term must not share a prefix with an earlier BF16 plan.
    #[test]
    fn one_bfloat_term_keeps_its_prefixes_separate_from_half_exact_and_legacy_bfloat() {
        use crate::prefix_cache::{PrefixScope, root_key};
        use crate::prefix_tiers::pins_digest;
        use PrecisionRoleRepr as Role;
        use tenta_core_types::encoding_code::{PLAN_BF16, PLAN_FP16};
        let base = pins();
        let request =
            |which, format, terms| Role::request(which, Role::PREFERRED, format, [terms, 0, 0, 0]);
        let pin = |plan: &[Role]| activation_versions(&base, plan).expect("pins");
        let prompt = precision_role::PROMPT_ACTIVATION;
        let wanted = request(prompt, PLAN_BF16, 1);
        let honoured = Role::answer(&wanted, PLAN_BF16, [1, 0, 0, 0], Role::REASON_HONOURED);
        let declined = Role::answer(&wanted, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED);
        let word = pin(&[honoured]);
        let scope = PrefixScope::Context {
            tenant: 1,
            context: 7,
        };
        let single_half = pin(&[request(prompt, PLAN_FP16, 1)]);
        assert_eq!(pin(&[request(prompt, PLAN_BF16, 0)]), base);
        assert_eq!(pin(&[declined]), base);
        for other in [&base, &single_half] {
            assert_ne!(word.configuration(), other.configuration());
            assert_ne!(root_key(&word, scope), root_key(other, scope));
            assert_ne!(pins_digest(&word, &[0; 32]), pins_digest(other, &[0; 32]));
        }
        let qk = request(precision_role::ATTENTION_QK, PLAN_FP16, 0);
        assert_ne!(pin(&[honoured, qk]), word);
        assert_eq!(pin(&[honoured, qk]), pin(&[qk, honoured]));
        assert_eq!(
            pin(&[request(precision_role::DECODE_ACTIVATION, PLAN_BF16, 1)]),
            base
        );
        let group = composed_versions(&base, &pair()).expect("group");
        assert_ne!(
            activation_versions(&group, &[honoured]).expect("pins"),
            word
        );
    }

    /// One binary16 term on a prompt cannot reuse an exact prefix. The old paired encoder
    /// form, a declined preference and an unqualified decode entry keep their original pins.
    #[test]
    fn one_fp16_term_binds_the_effective_prompt_to_its_configuration() {
        use crate::prefix_cache::{PrefixScope, root_key};
        use crate::prefix_tiers::pins_digest;
        use PrecisionRoleRepr as Role;
        use tenta_core_types::encoding_code::{PLAN_FP16, PLAN_Q8_BLOCKS};

        let base = pins();
        let request =
            |which, format, terms| Role::request(which, Role::PREFERRED, format, [terms, 0, 0, 0]);
        let prompt = precision_role::PROMPT_ACTIVATION;
        let wanted = request(prompt, PLAN_FP16, 1);
        let half = Role::answer(&wanted, PLAN_FP16, [1, 0, 0, 0], Role::REASON_HONOURED);
        let declined = Role::answer(&wanted, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED);
        let pin = |plan: &[Role]| activation_versions(&base, plan).expect("pins");
        let word = pin(&[half]);
        assert_ne!(word.configuration(), base.configuration());
        let scope = PrefixScope::Context {
            tenant: 1,
            context: 7,
        };
        assert_ne!(root_key(&word, scope), root_key(&base, scope));
        assert_ne!(pins_digest(&word, &[0; 32]), pins_digest(&base, &[0; 32]));
        assert_eq!(word.model(), base.model());
        assert_eq!(word.processors(), base.processors());
        assert_eq!(word.context_window(), base.context_window());
        assert_eq!(pin(&[declined]), base);
        assert_eq!(pin(&[request(prompt, PLAN_FP16, 0)]), base);
        assert_ne!(pin(&[request(prompt, PLAN_Q8_BLOCKS, 0)]), word);

        let decode = request(precision_role::DECODE_ACTIVATION, Role::NATIVE, 0);
        assert_eq!(pin(&[decode, half]), word);
        assert_eq!(pin(&[half, decode]), word);
        // Half attention already hashed both forms by their encodings alone.
        let qk = request(precision_role::ATTENTION_QK, PLAN_FP16, 0);
        let paired = request(prompt, PLAN_FP16, 0);
        assert_ne!(pin(&[qk, half]), pin(&[qk, paired]));
        assert_ne!(pin(&[qk, half]), word);
        let group = composed_versions(&base, &pair()).expect("group");
        assert_ne!(activation_versions(&group, &[half]).expect("pins"), word);
    }

    /// **An encoder on Q8 activation blocks has pins of its own**; every other format keeps the pins it always had.
    ///
    /// **Mutation.** Fold the half-precision or `f32` format, ignore either role, or leave the encodings out of the hash: a
    /// row below fails.
    #[test]
    fn q8_activation_blocks_give_an_encoder_pins_of_its_own() {
        let pins = pins();
        let plan = |prompt, decode| {
            [
                PrecisionRoleRepr::request(
                    precision_role::PROMPT_ACTIVATION,
                    PrecisionRoleRepr::PREFERRED,
                    prompt,
                    [0; 4],
                ),
                PrecisionRoleRepr::request(
                    precision_role::DECODE_ACTIVATION,
                    PrecisionRoleRepr::PREFERRED,
                    decode,
                    [0; 4],
                ),
            ]
        };
        let fp16 = tenta_core_types::encoding_code::PLAN_FP16;
        // half precision, f32 and the native choice of a model with no format: the pins admission made
        for (prompt, decode) in [
            (fp16, fp16),
            (0, 0),
            (PrecisionRoleRepr::NATIVE, PrecisionRoleRepr::NATIVE),
        ] {
            assert_eq!(
                activation_versions(&pins, &plan(prompt, decode)).expect("pins"),
                pins
            );
        }
        assert_eq!(activation_versions(&pins, &[]).expect("pins"), pins);
        let q8 = activation_versions(&pins, &plan(9, 9)).expect("pins");
        assert_ne!(q8, pins);
        // the W8A8 prompt product's `int8` activations are their own identity too
        let int8 = tenta_core_types::encoding_code::PLAN_INT8;
        let w8a8 =
            activation_versions(&pins, &plan(int8, PrecisionRoleRepr::NATIVE)).expect("pins");
        assert_ne!(w8a8, pins);
        assert_ne!(w8a8, q8);
        // so are the 16-bit codes of a decode row, beside a prompt that has the same activations either way
        let int16 = tenta_core_types::encoding_code::PLAN_INT16;
        let coded = activation_versions(&pins, &plan(9, int16)).expect("pins");
        let exact = activation_versions(&pins, &plan(9, PrecisionRoleRepr::NATIVE)).expect("pins");
        assert_ne!(coded, exact);
        assert_ne!(
            activation_versions(&pins, &plan(PrecisionRoleRepr::NATIVE, int16)).expect("pins"),
            pins
        );
        assert_eq!(q8.model(), pins.model());
        assert_eq!(q8.context_window(), pins.context_window());
        // either role alone, and each pair, is its own identity
        let prompt_only = activation_versions(&pins, &plan(9, fp16)).expect("pins");
        let decode_only = activation_versions(&pins, &plan(fp16, 9)).expect("pins");
        assert_ne!(prompt_only, q8);
        assert_ne!(decode_only, q8);
        assert_ne!(prompt_only, decode_only);
        // the decode passes' E4M3 activations (TF-P02-104) are their own identity, whatever the prompt's; the prompt's
        // E4M3 products alone keep the pins (the W4A4 model's declared default, unchanged)
        let e4m3 = tenta_core_types::encoding_code::PLAN_FP8_E4M3;
        let fp8_decode = activation_versions(&pins, &plan(e4m3, e4m3)).expect("pins");
        assert_ne!(fp8_decode, pins);
        assert_ne!(
            activation_versions(&pins, &plan(PrecisionRoleRepr::NATIVE, e4m3)).expect("pins"),
            fp8_decode
        );
        assert_eq!(
            activation_versions(&pins, &plan(e4m3, PrecisionRoleRepr::NATIVE)).expect("pins"),
            pins
        );
        // a group's composition and its encoder format compose
        let grouped = composed_versions(&pins, &pair()).expect("pins");
        assert_ne!(
            activation_versions(&grouped, &plan(9, 9)).expect("pins"),
            q8
        );
    }

    /// **A graph under a plan has a configuration pin of its own, one for each pair of encodings**; no plan keeps the pin.
    ///
    /// **Mutation.** Fold another format into half precision, ignore either role, or leave the encodings or the term count out of the
    /// hash: a row below fails.
    #[test]
    fn a_graph_under_a_plan_has_a_configuration_pin_of_its_own() {
        let configuration = pins().configuration().clone();
        let plan = |prompt, decode| {
            [
                PrecisionRoleRepr::request(
                    precision_role::PROMPT_ACTIVATION,
                    PrecisionRoleRepr::PREFERRED,
                    prompt,
                    [0; 4],
                ),
                PrecisionRoleRepr::request(
                    precision_role::DECODE_ACTIVATION,
                    PrecisionRoleRepr::PREFERRED,
                    decode,
                    [0; 4],
                ),
            ]
        };
        let fp16 = tenta_core_types::encoding_code::PLAN_FP16;
        // no plan: the pin the graph always had; a graph under any plan records its encodings and the composition version
        assert_eq!(
            graph_conv_configuration(&configuration, &[]).expect("pin"),
            configuration
        );
        let f32_pin = graph_conv_configuration(&configuration, &plan(0, 0)).expect("pin");
        assert_ne!(f32_pin, configuration);
        for (prompt, decode) in [
            (PrecisionRoleRepr::NATIVE, PrecisionRoleRepr::NATIVE),
            (9, 9),
            (1, 1),
        ] {
            assert_ne!(
                graph_conv_configuration(&configuration, &plan(prompt, decode)).expect("pin"),
                f32_pin
            );
        }
        let half = graph_conv_configuration(&configuration, &plan(fp16, fp16)).expect("pin");
        assert_ne!(half, configuration);
        let one_role = graph_conv_configuration(&configuration, &plan(fp16, 0)).expect("pin");
        assert_ne!(one_role, half);
        assert_ne!(one_role, configuration); // one binary16 term an operand (`parameters[0] = 1`) is a pin of its own; the pairs' zero is the pin above
        let one_term = [
            precision_role::PROMPT_ACTIVATION,
            precision_role::DECODE_ACTIVATION,
        ]
        .map(|which| {
            PrecisionRoleRepr::request(which, PrecisionRoleRepr::PREFERRED, fp16, [1, 0, 0, 0])
        });
        let one_term = graph_conv_configuration(&configuration, &one_term).expect("pin");
        assert_ne!(one_term, half);
        assert_ne!(one_term, configuration);
        // the pairs on the Convs and the MatMuls (`parameters[0] = 2`, ADR-0050 amendment of 2026-12-04) are a pin of their own
        let both = [
            precision_role::PROMPT_ACTIVATION,
            precision_role::DECODE_ACTIVATION,
        ]
        .map(|which| {
            PrecisionRoleRepr::request(which, PrecisionRoleRepr::PREFERRED, fp16, [2, 0, 0, 0])
        });
        let both = graph_conv_configuration(&configuration, &both).expect("pin");
        assert_ne!(both, half);
        assert_ne!(both, one_term);
        assert_ne!(both, configuration);
    }

    /// The pairs' pin of [`pins`]'s configuration under `FP16`, as the function wrote it before it read the storage word.
    const PAIRS_PIN: &str = "5ce0180dac0894cc484a8438ace277420c8a3ec487abbf602621c65059482213";
    /// One term's pin, likewise.
    const ONE_TERM_PIN: &str = "150519cb77668321690705d4e40e1355b4b899c76aee52b440ed8ba528879f7f";
    /// The pairs stored in half over the whole graph, as the function wrote it before it read the Conv a storage starts at.
    const PAIRS_HALF_PIN: &str = "85f363afcfd1a8a8de0933961489da796eee9601e550869f1f6cae1e75cc85c3";

    /// **A half-stored graph has a pin of its own, and storage `0` keeps every pin it had** (ADR-0050 amendment of 2026-12-02):
    /// the storage word `0` hashes nothing, so the pairs' and the one-term pins are those written before the word (frozen below as
    /// the hex of the hashes this function gave before it read the word); the storage word `1` beside either term count is a pin
    /// that differs from both counts' `f32`-stored pins and from each other.
    ///
    /// The Conv a half storage starts at (the amendment of 2026-12-04) is a pin of its own a Conv, and zero keeps the whole graph's.
    ///
    /// **Mutation.** Hash the storage word where it is `0`, leave it out where it is `1`, write it without the terms (the pairs
    /// stored in half then spell one term stored in `f32`), hash the Conv where it is zero, or leave it out: a row below fails.
    #[test]
    fn a_half_stored_graph_has_a_pin_of_its_own_and_storage_zero_keeps_the_pin() {
        let configuration = pins().configuration().clone();
        let fp16 = tenta_core_types::encoding_code::PLAN_FP16;
        let pin_from = |terms: u64, storage: u64, from: u64| {
            let plan = [
                precision_role::PROMPT_ACTIVATION,
                precision_role::DECODE_ACTIVATION,
            ]
            .map(|which| {
                PrecisionRoleRepr::request(
                    which,
                    PrecisionRoleRepr::PREFERRED,
                    fp16,
                    [terms, storage, from, 0],
                )
            });
            graph_conv_configuration(&configuration, &plan).expect("pin")
        };
        let pin = |terms: u64, storage: u64| pin_from(terms, storage, 0);
        let hex = |hash: &ContentHash| {
            hash.digest()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        };
        // storage 0: the pins of the pairs and of one term, as they were before the word
        assert_eq!(hex(&pin(0, 0)), PAIRS_PIN);
        assert_eq!(hex(&pin(1, 0)), ONE_TERM_PIN);
        // storage 1 beside either count: a pin of its own
        let (pairs_half, one_term_half) = (pin(0, 1), pin(1, 1));
        for half in [&pairs_half, &one_term_half] {
            assert_ne!(half, &pin(0, 0));
            assert_ne!(half, &pin(1, 0));
            assert_ne!(half, &configuration);
        }
        assert_ne!(pairs_half, one_term_half);
        // a half storage from a Conv (the amendment of 2026-12-04): a pin of its own a Conv; the whole graph's (zero) is the pin the
        // storage word had before the Conv was read
        assert_eq!(hex(&pairs_half), PAIRS_HALF_PIN);
        let neck = pin_from(0, 1, 34);
        assert_ne!(neck, pairs_half);
        assert_ne!(neck, pin(0, 0));
        assert_ne!(neck, pin_from(0, 1, 33));
    }

    /// **An encoder's attention precision is part of its pins**: half-precision attention beside a format the model computes
    /// its products in has pins of its own, the `f32` kernels do not move an encoder on half activations, and a decoder
    /// (no activation format) keeps its pins whatever its attention.
    ///
    /// **Mutation.** Ignore either attention role, fold a decoder, or leave the attention encodings out of the hash: a row
    /// below fails.
    #[test]
    fn half_precision_attention_gives_an_encoder_pins_of_its_own() {
        let pins = pins();
        let fp16 = tenta_core_types::encoding_code::PLAN_FP16;
        let plan = |activation, query_key, probability_value| {
            [
                PrecisionRoleRepr::request(
                    precision_role::PROMPT_ACTIVATION,
                    PrecisionRoleRepr::PREFERRED,
                    activation,
                    [0; 4],
                ),
                PrecisionRoleRepr::request(
                    precision_role::DECODE_ACTIVATION,
                    PrecisionRoleRepr::PREFERRED,
                    activation,
                    [0; 4],
                ),
                PrecisionRoleRepr::request(
                    precision_role::ATTENTION_QK,
                    PrecisionRoleRepr::PREFERRED,
                    query_key,
                    [0; 4],
                ),
                PrecisionRoleRepr::request(
                    precision_role::ATTENTION_PV,
                    PrecisionRoleRepr::PREFERRED,
                    probability_value,
                    [0; 4],
                ),
            ]
        };
        // an encoder on half activations: the f32 attention keeps the pins, the half one has its own
        assert_eq!(
            activation_versions(&pins, &plan(fp16, 0, 0)).expect("pins"),
            pins
        );
        let half = activation_versions(&pins, &plan(fp16, fp16, fp16)).expect("pins");
        assert_ne!(half, pins);
        assert_ne!(
            activation_versions(&pins, &plan(fp16, fp16, 0)).expect("pins"),
            half
        );
        // a decoder (native activations) keeps its pins whatever the attention
        for attention in [0, fp16] {
            assert_eq!(
                activation_versions(
                    &pins,
                    &plan(PrecisionRoleRepr::NATIVE, attention, attention)
                )
                .expect("pins"),
                pins
            );
        }
        // Q8 blocks: the attention format separates the two, and each differs from the half-activation pins
        let q8_half = activation_versions(&pins, &plan(9, fp16, fp16)).expect("pins");
        let q8_f32 = activation_versions(&pins, &plan(9, 0, 0)).expect("pins");
        assert_ne!(q8_half, q8_f32);
        assert_ne!(q8_f32, pins);
        assert_ne!(q8_half, half);
    }

    /// **A decoder whose attention accumulates in half precision has pins of its own**; one that accumulates in `f32` or
    /// names no width keeps the pins it always had.
    #[test]
    fn half_precision_accumulators_give_a_decoder_pins_of_its_own() {
        let pins = pins();
        let fp16 = tenta_core_types::encoding_code::PLAN_FP16;
        let accumulate = |encoding, blocks| {
            [PrecisionRoleRepr::request(
                precision_role::ATTENTION_ACCUMULATE,
                PrecisionRoleRepr::PREFERRED,
                encoding,
                [blocks, 0, 0, 0],
            )]
        };
        let sm86 = activation_versions(&pins, &accumulate(fp16, 192)).expect("pins");
        let sm86_exact = activation_versions(&pins, &accumulate(0, 192)).expect("pins");
        assert_ne!(sm86, pins);
        assert_ne!(sm86_exact, pins);
        assert_ne!(sm86, sm86_exact);
        // the GB10's and the earlier cap's answers (single precision, no blocks) and a native word keep the pins byte for byte
        for (encoding, blocks) in [(0, 0), (PrecisionRoleRepr::NATIVE, 0)] {
            assert_eq!(
                activation_versions(&pins, &accumulate(encoding, blocks)).expect("pins"),
                pins
            );
        }
    }

    /// **One card keeps its pins byte for byte; every composition of a group has pins of its own**,
    /// which `still_current` then refuses to continue across.
    ///
    /// **Mutation.** Drop any field from [`composition_identity`]'s list, or fold one card's
    /// composition: a row below fails.
    #[test]
    fn a_composition_gives_a_group_pins_of_its_own() {
        let pins = pins();
        let single = Composition::single(3);
        assert_eq!(composed_versions(&pins, &single).expect("pins"), pins);
        assert_eq!(composition_identity(&single).expect("identity"), None);
        let pair_pins = composed_versions(&pins, &pair()).expect("pins");
        assert_ne!(pair_pins, pins);
        assert_eq!(pair_pins.model(), pins.model());
        assert_eq!(pair_pins.processors(), pins.processors());
        assert_eq!(pair_pins.context_window(), pins.context_window());
        assert!(pins.still_current(&pair_pins).is_err());
        assert_eq!(
            composed_versions(&pins, &pair()).expect("pins"),
            pair_pins,
            "the same composition, the same pins"
        );
        let mut seen = vec![
            pins.configuration().clone(),
            pair_pins.configuration().clone(),
        ];
        let changed: [(&str, Composition); 12] = [
            ("three ranks", three()),
            (
                "a grid",
                Composition {
                    layout: TensorPlacementRepr::LAYOUT_GRID,
                    key_groups: 1,
                    slices: 3,
                    ..three()
                },
            ),
            (
                "whole attention",
                Composition {
                    layout: TensorPlacementRepr::LAYOUT_WHOLE,
                    ..three()
                },
            ),
            (
                "another grid",
                Composition {
                    layout: TensorPlacementRepr::LAYOUT_GRID,
                    key_groups: 3,
                    slices: 1,
                    ranks: 3,
                    ..three()
                },
            ),
            (
                "depth one",
                Composition {
                    canonical_depth: 1,
                    ..pair()
                },
            ),
            (
                "a two-shot step",
                Composition {
                    step_exchange: Composition::EXCHANGE_TWO_SHOT,
                    ..three()
                },
            ),
            (
                "a two-shot verify pass",
                Composition {
                    verify_exchange: Composition::EXCHANGE_TWO_SHOT,
                    ..three()
                },
            ),
            (
                "a one-shot chunk",
                Composition {
                    chunk_exchange: Composition::EXCHANGE_ONE_SHOT,
                    ..three()
                },
            ),
            (
                "the E4M3 exchange",
                Composition {
                    exchange_encoding: Composition::ENCODING_E4M3,
                    exchange_block: Composition::E4M3_BLOCK,
                    ..pair()
                },
            ),
            (
                "the Nano pair summed on the host",
                Composition::NANO_HOST_PAIR,
            ),
            (
                "four ranks",
                Composition {
                    ranks: 4,
                    ..three()
                },
            ),
            (
                "thirty-two ranks",
                Composition {
                    ranks: 32,
                    layout: TensorPlacementRepr::LAYOUT_GRID,
                    key_groups: 4,
                    slices: 8,
                    ..three()
                },
            ),
        ];
        for (case, composition) in changed {
            let composed = composed_versions(&pins, &composition).expect("pins");
            assert!(
                !seen.contains(composed.configuration()),
                "{case}: a composition shares another's pins"
            );
            seen.push(composed.configuration().clone());
        }
    }

    /// **A pin from before the decode attention's stream count moved matches nothing now**: the identity of a
    /// composition, the configuration pin recorded against it, a prefix cache's block root and a persisted row's pins
    /// digest are each another value from the one the build before the change computed for the same inputs
    /// (literals taken from that build).
    ///
    /// **Mutation.** Put any of the four versions back: its row below fails.
    #[test]
    fn a_pin_from_before_the_stream_count_does_not_match() {
        let hex = |d: &[u8]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let four = Composition {
            ranks: 4,
            sum_rule: Composition::SUM_RANK_TREE,
            step_exchange: Composition::EXCHANGE_ONE_SHOT,
            verify_exchange: Composition::EXCHANGE_ONE_SHOT,
            chunk_exchange: Composition::EXCHANGE_TWO_SHOT,
            ..pair()
        };
        let pins = pins();
        let composed = composed_versions(&pins, &four).expect("pins");
        let identity = composition_identity(&four)
            .expect("identity")
            .expect("a group");
        assert_ne!(
            hex(identity.digest()),
            "95ef6725321e71b8dfce0cfef5959e0b7c92c2d1534e219c47ffbd9bfcd94e94"
        );
        assert_ne!(
            hex(identity.digest()),
            "6fd41c22b56a60857ba111fc46bd535096ee7d26eec533a7d9b1ebad3190c699"
        );
        assert_ne!(
            hex(composed.configuration().digest()),
            "d3d916a54e6cfbac51871bd584729f2c85ecfe5556bbd53cf2d8ed69e83998ec"
        );
        assert_ne!(
            hex(composed.configuration().digest()),
            "9275929a56cc12234233325924b2e257cf07795804cc6dce443926569ec054be"
        );
        let root = crate::prefix_cache::root_key(&pins, crate::prefix_cache::PrefixScope::All);
        assert_ne!(
            hex(&root),
            "04b2bddf595685c6139928ccd8d043d4d9fb071fce28ad0de5994a9609eac1ee"
        );
        assert_ne!(
            hex(&root),
            "6c77e907e0d338cc4ac0223d9b68166a65c8a43b3db7b13a7acecc5d9e98a585"
        );
        assert_ne!(
            hex(&crate::prefix_tiers::pins_digest(&pins, &[7_u8; 32])),
            "6c58c39665f1b9ae48687199bb37e3622b1806d814afb81009447429d5d2af5c"
        );
        assert_ne!(
            hex(&crate::prefix_tiers::pins_digest(&pins, &[7_u8; 32])),
            "f3cf3102986d47400f447f2a7bc8bd38979ebf804a5fbdf3b7e898c54aab8f3b"
        );
    }

    /// **The backend's composition is held to the declared span**: its rank count, and its layout
    /// and grid against the placement the host cut the pool beside.
    #[test]
    fn a_composition_unlike_the_declared_span_is_refused_by_name() {
        let placement = TensorPlacementRepr {
            layout: TensorPlacementRepr::LAYOUT_KEY_HEADS,
            key_groups: 1,
            slices: 1,
            ..TensorPlacementRepr::UNWRITTEN
        };
        assert!(admit_composition(&pair(), 2, Some(&placement)).is_ok());
        assert!(admit_composition(&Composition::single(3), 1, None).is_ok());
        // an emulated group on one card declared no span: what ran is recorded
        assert!(admit_composition(&three(), 1, None).is_ok());
        let ranks = admit_composition(&three(), 2, Some(&placement)).expect_err("ranks");
        assert!(ranks.to_string().contains("3 ranks"), "{ranks}");
        let grid = TensorPlacementRepr {
            layout: TensorPlacementRepr::LAYOUT_GRID,
            key_groups: 1,
            slices: 2,
            ..placement
        };
        let layout = admit_composition(&pair(), 2, Some(&grid)).expect_err("layout");
        assert!(layout.to_string().contains("placement"), "{layout}");
    }

    #[test]
    fn the_line_names_every_fact() {
        assert_eq!(
            composition_label(&Composition::single(3)),
            "ranks=1 canonical_depth=3"
        );
        assert_eq!(
            composition_label(&pair()),
            "ranks=2 layout=key-heads sum=pair canonical_depth=3 \
             exchange=step:pair,verify:pair,chunk:pair exchange_precision=f32"
        );
        let grid = Composition {
            ranks: 6,
            layout: TensorPlacementRepr::LAYOUT_GRID,
            key_groups: 2,
            slices: 3,
            exchange_encoding: Composition::ENCODING_E4M3,
            exchange_block: Composition::E4M3_BLOCK,
            ..three()
        };
        assert_eq!(
            composition_label(&grid),
            "ranks=6 layout=grid:2x3 sum=rank-tree canonical_depth=3 \
             exchange=step:one-shot,verify:one-shot,chunk:two-shot exchange_precision=e4m3-block16"
        );
        assert_eq!(
            composition_label(&Composition::NANO_HOST_PAIR),
            "ranks=2 layout=grid:1x2 sum=nano-host canonical_depth=0 \
             exchange=step:nano-host,verify:nano-host,chunk:nano-host exchange_precision=f32"
        );
    }
}
