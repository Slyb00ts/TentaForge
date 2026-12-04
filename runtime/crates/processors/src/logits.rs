// =============================================================================
// File: logits.rs
// Description: One step's logits, validated on the way in, plus the candidate set a pipeline
//              narrows and the deterministic order a tie is broken in.
// Example: let mut logits = Logits::new(size, values)?;
// =============================================================================

//! Three decisions live here and each of them is load-bearing further up.
//!
//! **A non-finite logit is a refusal.** `NaN` compares false against everything, so a `NaN` in a
//! logit vector silently loses every `max` and silently wins every `<` depending on which side of
//! the comparison it lands on. A backend that produced one has a defect, and the sampler is not the
//! place to paper over it. `-inf` is legal and means "suppressed": [`Logits::suppress`] writes it,
//! and it survives every later stage as the value that cannot win.
//!
//! **The candidate set is a [`TokenMask`].** The same type the constraint engine produces, so a
//! constraint mask and a top-k truncation are combined by intersection rather than by two different
//! filtering mechanisms that could disagree about what "allowed" means.
//!
//! **Ties break on the lowest token id.** Deterministic and stated once, in
//! [`Logits::argmax_in`]. A tie broken by iteration order is a result that changes when a container
//! changes.

use crate::error::{ProcessorRefusal, ProcessorResult};
use tenta_request_runtime::TokenId;
use tenta_structured_output::{TokenMask, VocabularySize};

/// One position's logits.
#[derive(Clone, Debug, PartialEq)]
pub struct Logits {
    size: VocabularySize,
    values: Vec<f32>,
}

impl Logits {
    /// Takes a logit vector, refusing a wrong length and a non-finite value.
    ///
    /// `-inf` is accepted: it is how a suppressed token is spelled and it is finite enough for
    /// every comparison the pipeline makes. `+inf` and `NaN` are not.
    pub fn new(size: VocabularySize, values: Vec<f32>) -> ProcessorResult<Self> {
        let found =
            u32::try_from(values.len()).map_err(|_| ProcessorRefusal::LogitCountMismatch {
                expected: size.get(),
                found: u32::MAX,
            })?;
        if found != size.get() {
            return Err(ProcessorRefusal::LogitCountMismatch {
                expected: size.get(),
                found,
            });
        }
        if let Some(token) = first_refused_logit(&values) {
            return Err(ProcessorRefusal::NonFiniteLogit { token });
        }
        Ok(Self { size, values })
    }

    /// The values, consumed.
    ///
    /// The counterpart of [`Self::new`]: a caller that owns the transformed row and is finished
    /// with the type takes the vector rather than copying it out of [`Self::values`]. The step-19
    /// consumer in `tenta-serving` is the reason it exists — it wrote the row back with
    /// `values.values().to_vec()`, which is a vocabulary-sized allocation and a megabyte of
    /// `memcpy` per decoded token at `qwen38-27b-Q4_K_M`, to hand back a vector nothing reads
    /// again.
    #[must_use]
    pub fn into_values(self) -> Vec<f32> {
        self.values
    }

    #[must_use]
    pub const fn vocabulary(&self) -> VocabularySize {
        self.size
    }

    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// The logit of one token, refusing one outside the vocabulary.
    #[inline]
    pub fn get(&self, token: TokenId) -> ProcessorResult<f32> {
        self.values
            .get(token.get() as usize)
            .copied()
            .ok_or(ProcessorRefusal::LogitCountMismatch {
                expected: self.size.get(),
                found: token.get(),
            })
    }

    /// Replaces the logit of one token, refusing a non-finite replacement.
    #[inline]
    pub fn set(&mut self, token: TokenId, value: f32) -> ProcessorResult<()> {
        if value.is_nan() || value == f32::INFINITY {
            return Err(ProcessorRefusal::NonFiniteLogit { token: token.get() });
        }
        let slot = self.values.get_mut(token.get() as usize).ok_or(
            ProcessorRefusal::LogitCountMismatch {
                expected: self.size.get(),
                found: token.get(),
            },
        )?;
        *slot = value;
        Ok(())
    }

    /// Adds to the logit of one token, refusing a sum that is not a number.
    pub fn add(&mut self, token: TokenId, delta: f32) -> ProcessorResult<()> {
        let value = self.get(token)? + delta;
        if value.is_nan() {
            return Err(ProcessorRefusal::NonFiniteLogit { token: token.get() });
        }
        // A sum that overflows to `+inf` would make one token win every draw. It is refused for the
        // same reason a `NaN` is: it is a number the caller did not ask for.
        if value == f32::INFINITY {
            return Err(ProcessorRefusal::NonFiniteLogit { token: token.get() });
        }
        self.set(token, value)
    }

    /// **The model's final logit soft-cap over the whole row** (ABI 71): every value through
    /// `tenta_numerics::tenta_soft_cap`, which keeps `-inf` (a suppressed token stays suppressed) and never makes a
    /// finite value infinite.
    pub fn soft_cap(&mut self, cap: f32) {
        for slot in &mut self.values {
            *slot = tenta_numerics::tenta_soft_cap(*slot, cap);
        }
    }

    /// Suppresses one token: it can never be selected again, whatever a later stage does.
    pub fn suppress(&mut self, token: TokenId) -> ProcessorResult<()> {
        self.set(token, f32::NEG_INFINITY)
    }

    /// The largest logit among the candidates, refusing an empty candidate set.
    ///
    /// The tie-break is the lowest token id, and it is written here once.
    pub fn argmax_in(&self, candidates: &TokenMask) -> ProcessorResult<TokenId> {
        let mut best: Option<(TokenId, f32)> = None;
        for token in candidates.allowed_tokens() {
            let value = self.get(token)?;
            let better = match best {
                None => true,
                Some((_, current)) => value > current,
            };
            if better {
                best = Some((token, value));
            }
        }
        best.map(|(token, _)| token)
            .ok_or(ProcessorRefusal::NoCandidateRemains {
                stage: "the candidate set before selection",
            })
    }

    /// Divides the logit of every candidate by a temperature, in place.
    ///
    /// The same arithmetic as a `get`/`set` pair per token — `f32` division, `NaN` and `+inf`
    /// refused, a token outside the vector refused — with the per-token detour through two
    /// bounds-checked accessors and the `Vec` of candidate identifiers taken out. That detour cost
    /// 1.89 ms per decode step at `qwen38-27b-Q4_K_M`'s vocabulary; see
    /// `evidence/TF-P02-034/step19-sampling-cost.md`.
    pub fn divide_in(&mut self, candidates: &TokenMask, temperature: f32) -> ProcessorResult<()> {
        if self.admits_everything(candidates) {
            for (index, slot) in self.values.iter_mut().enumerate() {
                let value = *slot / temperature;
                if value.is_nan() || value == f32::INFINITY {
                    return Err(ProcessorRefusal::NonFiniteLogit {
                        token: index as u32,
                    });
                }
                *slot = value;
            }
            return Ok(());
        }
        for token in candidates.allowed_tokens() {
            let slot = self.values.get_mut(token.get() as usize).ok_or(
                ProcessorRefusal::LogitCountMismatch {
                    expected: self.size.get(),
                    found: token.get(),
                },
            )?;
            let value = *slot / temperature;
            if value.is_nan() || value == f32::INFINITY {
                return Err(ProcessorRefusal::NonFiniteLogit { token: token.get() });
            }
            *slot = value;
        }
        Ok(())
    }

    /// The softmax probabilities of the candidates, in token order.
    ///
    /// Shifted by the maximum before exponentiating, so a large logit does not overflow. A
    /// candidate at `-inf` gets probability zero exactly, which is what suppression has to mean.
    ///
    /// The additions happen in token order and the division by the total happens last, which is
    /// what makes the answer a function of the candidate set rather than of the order a caller
    /// walked it in. `top_p` depends on that: it reproduces this crate's own cumulative sum over a
    /// prefix of the same values, and a total summed in another order would not be the same total.
    ///
    /// **The answer is a [`CandidateProbabilities`] and not a `Vec<(TokenId, f64)>`, and the
    /// reason is a measured one.** Over `qwen38-27b-Q4_K_M`'s 248 320-token vocabulary the pair
    /// vector was 3.97 MB a step whose `TokenId` half was, on the only path that costs anything,
    /// the entry's own index — allocated, written, walked three more times and freed for every
    /// decoded token. Materialising it and normalising it cost `608 µs` of this function's
    /// `1 085 µs`, against `475 µs` for the exponential itself; see
    /// `evidence/TF-P02-034/the-vector-of-pairs.md`. The arithmetic below is the arithmetic that
    /// was here — same peak, same order of additions, same division last.
    pub fn probabilities_in(
        &self,
        candidates: &TokenMask,
    ) -> ProcessorResult<CandidateProbabilities> {
        let mut peak = f64::NEG_INFINITY;
        // Two shapes of pool and one rule for each half of the arithmetic. Where the candidate set
        // is the whole vocabulary the row is walked for its peak and nothing is stored — a
        // candidate's position *is* its token there, so a stored identifier would be a second copy
        // of the index. Where it is not, the identifiers are the mask's and the logits are read
        // once through the bounds-checked accessor and held, because reading them a second time
        // would double the only expensive thing on that path.
        let (tokens, mut pool) = if self.admits_everything(candidates) {
            for value in &self.values {
                let value = f64::from(*value);
                if value > peak {
                    peak = value;
                }
            }
            (None, Vec::new())
        } else {
            let mut tokens = Vec::with_capacity(candidates.allowed_count() as usize);
            let mut values = Vec::with_capacity(candidates.allowed_count() as usize);
            for token in candidates.allowed_tokens() {
                let value = f64::from(self.get(token)?);
                if value > peak {
                    peak = value;
                }
                tokens.push(token);
                values.push(value);
            }
            (Some(tokens), values)
        };
        let count = match &tokens {
            Some(listed) => listed.len(),
            None => self.values.len(),
        };
        if count == 0 {
            return Err(ProcessorRefusal::NoCandidateRemains {
                stage: "the candidate set before selection",
            });
        }
        if peak == f64::NEG_INFINITY {
            // Every candidate is suppressed. Answering with a uniform distribution here would
            // select a token every stage said must not be selected.
            return Err(ProcessorRefusal::NoCandidateRemains {
                stage: "suppression, which left every candidate at negative infinity",
            });
        }
        let mut total = 0.0_f64;
        if tokens.is_none() {
            pool = vec![0.0_f64; count];
            for (slot, value) in pool.iter_mut().zip(self.values.iter()) {
                let weight = weight_of(f64::from(*value), peak);
                total += weight;
                *slot = weight;
            }
        } else {
            for slot in &mut pool {
                let weight = weight_of(*slot, peak);
                total += weight;
                *slot = weight;
            }
        }
        if total <= 0.0 || total.is_nan() {
            return Err(ProcessorRefusal::NoCandidateRemains {
                stage: "the softmax, whose mass over the candidates is zero",
            });
        }
        for slot in &mut pool {
            *slot /= total;
        }
        Ok(CandidateProbabilities {
            tokens,
            probabilities: pool,
        })
    }

    /// Whether a candidate set is this vocabulary, whole.
    ///
    /// Both halves are needed: a mask over a *different* vocabulary that happens to allow as many
    /// tokens as this one has is not this vocabulary, and answering `true` for it would index the
    /// logit vector by a token the mask never named.
    fn admits_everything(&self, candidates: &TokenMask) -> bool {
        candidates.vocabulary() == self.size && candidates.allowed_count() == self.size.get()
    }

    /// A candidate set allowing every token of the vocabulary.
    ///
    /// The only place a full mask is built. It is built *from* the vocabulary size rather than by
    /// widening an existing mask, so there is no operation anywhere that turns a narrowed candidate
    /// set back into a full one.
    pub fn all_candidates(&self) -> ProcessorResult<TokenMask> {
        Ok(TokenMask::allow_all(self.size))
    }
}

/// One candidate's unnormalised softmax weight.
///
/// Written once because the two loops in [`Logits::probabilities_in`] differ only in where the
/// logit comes from, and two spellings of one exponential are two distributions waiting to
/// disagree. `-inf` answers exactly zero rather than an exponential that underflows to it, because
/// suppression has to mean zero mass and not almost none.
fn weight_of(value: f64, peak: f64) -> f64 {
    if value == f64::NEG_INFINITY {
        0.0
    } else {
        (value - peak).exp()
    }
}

/// The first token [`Logits::new`] refuses the logit of, or nothing where the row is admissible.
///
/// The rule is [`Logits::new`]'s and is written once: a `NaN` of either sign and `+inf` are
/// refused, and `-inf` is admitted because it is how a suppressed token is spelled.
///
/// **Why it is a fold over the bits and not the plain `is_nan() || == INFINITY` loop.** The plain
/// loop carries a conditional return out of the body on every element, which stops it vectorising;
/// over `qwen38-27b-Q4_K_M`'s 248 320 logits it cost `45 µs` of every sampled decode step against
/// `17 µs` here. The fold answers only *whether* the row holds a refused value, so a row that does
/// is walked a second time by the plain rule and the token it names is the token the plain rule
/// names. A row that does not — every row on a healthy path — is walked once.
///
/// The bit rule and the value rule are the same rule. An `f32` is a `NaN` or an infinity exactly
/// when its exponent field is all ones; among those, a non-zero mantissa is a `NaN` and a zero
/// mantissa is an infinity whose sign bit says which one. So a value is refused when its exponent
/// is all ones **and** either its mantissa is non-zero (a `NaN`) or its sign bit is clear (`+inf`).
fn first_refused_logit(values: &[f32]) -> Option<u32> {
    let mut refused = 0u32;
    for value in values {
        let bits = value.to_bits();
        let exponent_all_ones = u32::from(bits & 0x7f80_0000 == 0x7f80_0000);
        let has_mantissa = u32::from(bits & 0x007f_ffff != 0);
        let positive = u32::from(bits & 0x8000_0000 == 0);
        refused |= exponent_all_ones & (has_mantissa | positive);
    }
    if refused == 0 {
        return None;
    }
    values
        .iter()
        .position(|value| value.is_nan() || *value == f32::INFINITY)
        .map(|index| index as u32)
}

/// The token a pool position names where the pool holds no identifiers of its own.
///
/// A vocabulary is a `u32` and a pool is never longer than one, so a position names a token. A
/// position that did not fit would be a pool longer than any vocabulary; answering nothing is the
/// only answer that cannot invent an identifier, and both walks end rather than guess.
fn token_at(index: usize) -> Option<TokenId> {
    u32::try_from(index).ok().map(TokenId::new)
}

/// The candidates' softmax probabilities, in token order, and how to name the candidate they
/// belong to.
///
/// **The identifiers are stored only where they are not the index.** A candidate set that is the
/// whole vocabulary numbers its members `0..vocabulary`, which is what the position in
/// `probabilities` already is; storing it a second time is eight bytes a token of the same number,
/// and at `qwen38-27b-Q4_K_M` that was 1.99 MB of the 3.97 MB this pool used to be. A narrowed set
/// carries its identifiers, because there the position and the token are different numbers.
///
/// The pool is produced in token order and every consumer that needs another order sorts a copy of
/// what it needs. [`Self::into_pairs`] is the one place the pair representation is built, and it is
/// built for the callers that genuinely hold a ranking — the terminal selection, whose
/// [`crate::sampling::SamplingDraw::ranked`] is a published contract, and the entropy walk of
/// typical sampling.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateProbabilities {
    tokens: Option<Vec<TokenId>>,
    probabilities: Vec<f64>,
}

impl CandidateProbabilities {
    /// How many candidates the pool holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.probabilities.len()
    }

    /// Whether the pool holds no candidate at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.probabilities.is_empty()
    }

    /// The probabilities alone, in token order.
    ///
    /// For the consumers that need the numbers and not the names: the histogram that estimates a
    /// nucleus threshold, and the largest-probability scan `min-p` takes its floor from.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// The candidates whose probability reaches `threshold`, with their probabilities, in token
    /// order.
    ///
    /// The same answer [`Self::iter`] filtered would give, and it exists because the filter is the
    /// one walk of this pool that happens over a whole vocabulary. Deciding once, outside the loop,
    /// whether identifiers are stored or are the position turns the walk into a compare over a
    /// contiguous run of `f64`; deciding it per candidate cost `36 µs` a decoded token at
    /// `qwen38-27b-Q4_K_M`. The rule that names a candidate is [`token_at`]'s either way.
    #[must_use]
    pub fn above(&self, threshold: f64) -> Vec<(TokenId, f64)> {
        match &self.tokens {
            Some(listed) => listed
                .iter()
                .zip(self.probabilities.iter())
                .filter(|(_, probability)| **probability >= threshold)
                .map(|(token, probability)| (*token, *probability))
                .collect(),
            None => self
                .probabilities
                .iter()
                .enumerate()
                .filter(|(_, probability)| **probability >= threshold)
                .filter_map(|(index, probability)| Some((token_at(index)?, *probability)))
                .collect(),
        }
    }

    /// Every candidate with its probability, in token order.
    #[must_use]
    pub fn iter(&self) -> CandidateProbabilityIter<'_> {
        CandidateProbabilityIter {
            tokens: self.tokens.as_deref().map(<[TokenId]>::iter),
            probabilities: self.probabilities.iter().enumerate(),
        }
    }

    /// The pool as the pairs a ranking is held in, in token order, consumed.
    #[must_use]
    pub fn into_pairs(self) -> Vec<(TokenId, f64)> {
        self.iter().collect()
    }
}

impl<'pool> IntoIterator for &'pool CandidateProbabilities {
    type Item = (TokenId, f64);
    type IntoIter = CandidateProbabilityIter<'pool>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// A walk over a [`CandidateProbabilities`], naming each candidate.
///
/// The identifier comes from the stored list where there is one and from the position where there
/// is not, which is the whole of what "the token is its own index" means. It is written here once
/// rather than at every consumer, so there is no second place that could decide the index means
/// something else.
pub struct CandidateProbabilityIter<'pool> {
    tokens: Option<std::slice::Iter<'pool, TokenId>>,
    probabilities: std::iter::Enumerate<std::slice::Iter<'pool, f64>>,
}

impl Iterator for CandidateProbabilityIter<'_> {
    type Item = (TokenId, f64);

    fn next(&mut self) -> Option<Self::Item> {
        let (index, probability) = self.probabilities.next()?;
        let token = match &mut self.tokens {
            Some(listed) => *listed.next()?,
            None => token_at(index)?,
        };
        Some((token, *probability))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.probabilities.size_hint()
    }
}

impl ExactSizeIterator for CandidateProbabilityIter<'_> {}
