// =============================================================================
// File: hash.rs
// Description: The n-gram hash of one PLE layer: its constants derived from a checkpoint's configuration (`_build_layer_multipliers`, `_find_nth_prime_after`) or taken from a file's own buffers, a token's context under the end-of-text rule, its table rows, the per-seat token history and the convolution history's rows.
// Example: let hash = NgramHash::derive(&NgramConfig::flash_next(), 248_044)?; let rows = hash.rows(&hash.context(5, &seat));
// =============================================================================

use crate::NgramError;

/// The longest n-gram a table hashes (`LLAMA_MAX_PLE_NGRAM`'s order of magnitude; the checkpoints hash trigrams).
pub const MAX_ORDER: usize = 8;
/// The most heads one PLE layer holds.
pub const MAX_HEADS: usize = 64;

/// `0x9E3779B97F4A7C15`, splitmix64's increment and the multipliers' seed step.
const MIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_FIRST: u64 = 0xbf58_476d_1ce4_e5b9;
const MIX_SECOND: u64 = 0x94d0_49bb_1331_11eb;
/// The per-PLE-layer seed stride of `_build_layer_multipliers`.
const SEED_STRIDE: u64 = 10_007;

fn splitmix64(value: u64) -> u64 {
    let mut value = value.wrapping_add(MIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(MIX_FIRST);
    value = (value ^ (value >> 27)).wrapping_mul(MIX_SECOND);
    value ^ (value >> 31)
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3_u64;
    while divisor.saturating_mul(divisor) <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// The least prime strictly above `value`.
fn next_prime(value: u64) -> u64 {
    let mut candidate = value.saturating_add(1);
    while !is_prime(candidate) {
        candidate = candidate.saturating_add(1);
    }
    candidate
}

/// **A checkpoint's n-gram configuration** (the Hugging Face `qwen4_exp` / `qwen4_moe` text configuration): the
/// vocabulary the multipliers are bounded by, `ngram_size`, `heads_per_ngram`, `ngram_vocab_size_base`,
/// `make_ngram_vocab_size_divisible_by`, `seed`, and which PLE layer (zero-based among the PLE layers) the table is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramConfig {
    pub vocabulary: u64,
    pub order: usize,
    pub heads_per_order: usize,
    pub base: u64,
    pub divisor: u64,
    pub seed: u64,
    pub ple_index: u64,
}

impl NgramConfig {
    /// Qwen3.8-Flash-Next's (`config.json`: vocabulary 248,320, trigrams, eight heads an order, base 20,000,000,
    /// divisor 128, seed 1234, the first PLE layer).
    #[must_use]
    pub const fn flash_next() -> Self {
        Self {
            vocabulary: 248_320,
            order: 3,
            heads_per_order: 8,
            base: 20_000_000,
            divisor: 128,
            seed: 1234,
            ple_index: 0,
        }
    }

    /// Qwen4-35B-A3B's (`config.json`: vocabulary 248,320, trigrams, eight heads an order, base 10,000,000, divisor
    /// 512, the default seed 1234, the first PLE layer).
    #[must_use]
    pub const fn qwen4_35b_a3b() -> Self {
        Self {
            vocabulary: 248_320,
            order: 3,
            heads_per_order: 8,
            base: 10_000_000,
            divisor: 512,
            seed: 1234,
            ple_index: 0,
        }
    }

    /// `(order − 1) · heads_per_order`: the heads of one PLE layer.
    #[must_use]
    pub const fn heads(&self) -> usize {
        self.order.saturating_sub(1) * self.heads_per_order
    }
}

/// **The hash of one PLE layer**: the order-`n` multipliers, each head's sub-table size and offset, the end-of-text
/// id and the table's padded row count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramHash {
    order: usize,
    heads_per_order: usize,
    multipliers: Vec<i64>,
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    eos: u32,
    rows: u64,
}

fn refuse(why: impl Into<String>) -> NgramError {
    NgramError::Table(why.into())
}

impl NgramHash {
    /// **The constants a configuration derives** (`Qwen4ExpTextNGramEmbedding`): head `h` (bigram heads first, then
    /// trigram) of PLE layer `p` has the `(p · heads + h + 1)`-th prime above `base − 1` rows at the running offset; the
    /// table is padded up to a multiple of `divisor`; multiplier `i` is `2 · (splitmix64(seed + 10007 p + γ(i + 1)) mod
    /// ⌊⌊(2⁶³ − 1) / vocabulary⌋ / 2⌋) + 1`.
    ///
    /// # Errors
    ///
    /// A count of zero or past [`MAX_ORDER`] / [`MAX_HEADS`], a base below two or a divisor of zero.
    pub fn derive(config: &NgramConfig, eos: u32) -> Result<Self, NgramError> {
        let heads = config.heads();
        if config.order < 2 || config.order > MAX_ORDER || heads == 0 || heads > MAX_HEADS {
            return Err(refuse(format!(
                "an order of {} with {} heads an order",
                config.order, config.heads_per_order
            )));
        }
        if config.base < 2 || config.divisor == 0 || config.vocabulary == 0 {
            return Err(refuse(
                "a base below two, a divisor of zero or an empty vocabulary",
            ));
        }
        let mut prime = config.base - 1;
        for _ in 0..config.ple_index.saturating_mul(heads as u64) {
            prime = next_prime(prime);
        }
        let (mut sizes, mut offsets, mut total) =
            (Vec::with_capacity(heads), Vec::with_capacity(heads), 0_u64);
        for _ in 0..heads {
            prime = next_prime(prime);
            sizes.push(prime);
            offsets.push(total);
            total = total
                .checked_add(prime)
                .ok_or_else(|| refuse("the heads' rows overflow"))?;
        }
        let half = ((i64::MAX as u64) / config.vocabulary / 2).max(1);
        let start = config
            .seed
            .wrapping_add(SEED_STRIDE.wrapping_mul(config.ple_index));
        let multipliers = (0..config.order as u64)
            .map(|index| {
                let value = start.wrapping_add(MIX_GAMMA.wrapping_mul(index + 1));
                (2 * (splitmix64(value) % half) + 1) as i64
            })
            .collect();
        let rows = total
            .div_ceil(config.divisor)
            .checked_mul(config.divisor)
            .ok_or_else(|| refuse("the padded rows overflow"))?;
        Ok(Self {
            order: config.order,
            heads_per_order: config.heads_per_order,
            multipliers,
            sizes,
            offsets,
            eos,
            rows,
        })
    }

    /// **The constants a file states as its own buffers** (llama.cpp's `qwen4exp.ple.layer_multipliers`,
    /// `.head_offsets`, `.head_vocab_sizes`, or a checkpoint's three `I64` buffers), with the table's row count
    /// (`rows`, its tensor's rows) and the end-of-text id the hash cuts at. The derivation is not asked for: the
    /// file's values are the model's (ADR-0070), held only to what the hash needs.
    ///
    /// # Errors
    ///
    /// Counts that disagree with `order` and `heads_per_order`, a size of zero, a head whose rows lie past `rows`, or
    /// a multiplier that is zero or past `i64`.
    pub fn from_buffers(
        order: usize,
        heads_per_order: usize,
        multipliers: &[u64],
        sizes: &[u64],
        offsets: &[u64],
        rows: u64,
        eos: u32,
    ) -> Result<Self, NgramError> {
        let heads = order.saturating_sub(1) * heads_per_order;
        if !(2..=MAX_ORDER).contains(&order) || !(1..=MAX_HEADS).contains(&heads) {
            return Err(refuse(format!(
                "an order of {order} with {heads_per_order} heads an order"
            )));
        }
        if multipliers.len() != order || sizes.len() != heads || offsets.len() != heads {
            return Err(refuse(format!(
                "{} multipliers, {} sizes and {} offsets for an order of {order} and {heads} heads",
                multipliers.len(),
                sizes.len(),
                offsets.len()
            )));
        }
        for (head, (size, offset)) in sizes.iter().zip(offsets).enumerate() {
            if *size == 0
                || *size > i64::MAX as u64
                || offset.checked_add(*size).is_none_or(|end| end > rows)
            {
                return Err(refuse(format!(
                    "head {head}'s {size} rows at {offset} lie past the table's {rows}"
                )));
            }
        }
        let multipliers = multipliers
            .iter()
            .map(|value| i64::try_from(*value).ok().filter(|value| *value > 0))
            .collect::<Option<Vec<i64>>>()
            .ok_or_else(|| refuse("a multiplier of zero or past i64"))?;
        Ok(Self {
            order,
            heads_per_order,
            multipliers,
            sizes: sizes.to_vec(),
            offsets: offsets.to_vec(),
            eos,
            rows,
        })
    }

    /// The longest n-gram hashed.
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// The heads one n-gram order holds.
    #[must_use]
    pub const fn heads_per_order(&self) -> usize {
        self.heads_per_order
    }

    /// The rows one token reads: one a head.
    #[must_use]
    pub fn heads(&self) -> usize {
        self.sizes.len()
    }

    /// The table's rows, padded.
    #[must_use]
    pub const fn table_rows(&self) -> u64 {
        self.rows
    }

    /// The end-of-text id the context is cut at.
    #[must_use]
    pub const fn eos(&self) -> u32 {
        self.eos
    }

    /// The three buffers' values: multipliers, sizes, offsets.
    #[must_use]
    pub fn constants(&self) -> (&[i64], &[u64], &[u64]) {
        (&self.multipliers, &self.sizes, &self.offsets)
    }

    /// **The context ids of `token`** given the seat's history: `c₀` the token, and `c_s` (`s ≥ 1`) the token `s`
    /// places back when it exists and no end-of-text id lies strictly between it and `token`, else the end-of-text id
    /// (`_shift_right_ignore_eos`). Entries past the order are the end-of-text id.
    #[must_use]
    pub fn context(&self, token: u32, seat: &NgramSeat) -> [u32; MAX_ORDER] {
        let mut context = [self.eos; MAX_ORDER];
        context[0] = token;
        for (shift, slot) in context.iter_mut().enumerate().take(self.order).skip(1) {
            let between = &seat.previous[..shift - 1];
            if between
                .iter()
                .any(|id| *id == Some(self.eos) || id.is_none())
            {
                break;
            }
            match seat.previous[shift - 1] {
                Some(id) => *slot = id,
                None => break,
            }
        }
        context
    }

    /// **The table rows of a token with context `context`**, appended to `into` in head order: for order `n` in
    /// `2..=order`, `mixed = c₀·m₀ ⊕ … ⊕ c_{n−1}·m_{n−1}` (wrapping `i64`, as `torch.long`), and for each of the order's
    /// heads `mixed mod size + offset` (`torch.remainder`, never negative for a positive size).
    pub fn rows_into(&self, context: &[u32; MAX_ORDER], into: &mut Vec<u64>) {
        for n in 2..=self.order {
            let mut mixed = i64::from(context[0]).wrapping_mul(self.multipliers[0]);
            for (token, multiplier) in context.iter().zip(&self.multipliers).take(n).skip(1) {
                mixed ^= i64::from(*token).wrapping_mul(*multiplier);
            }
            let first = (n - 2) * self.heads_per_order;
            for head in first..first + self.heads_per_order {
                into.push(mixed.rem_euclid(self.sizes[head] as i64) as u64 + self.offsets[head]);
            }
        }
    }

    /// [`Self::rows_into`] into a vector of its own.
    #[must_use]
    pub fn rows(&self, context: &[u32; MAX_ORDER]) -> Vec<u64> {
        let mut rows = Vec::with_capacity(self.heads());
        self.rows_into(context, &mut rows);
        rows
    }
}

/// **A seat's token history as the hash reads it**: the ids before the seat's next token, the latest first, `None`
/// before the sequence. A seat cannot rewind (its PLE convolution history is recurrent state): it is advanced once a
/// token and emptied with the seat.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NgramSeat {
    previous: [Option<u32>; MAX_ORDER - 1],
}

impl NgramSeat {
    /// The seat's previous ids, the latest first.
    #[must_use]
    pub const fn previous(&self) -> &[Option<u32>; MAX_ORDER - 1] {
        &self.previous
    }

    /// **`token` was fed**: it becomes the latest previous id.
    pub fn advance(&mut self, token: u32) {
        self.previous.rotate_right(1);
        self.previous[0] = Some(token);
    }

    /// The seat emptied.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// **The PLE layer's dilated depthwise convolution** (`ple_conv_kernel_size` taps at a dilation of `ngram_size`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleConvolution {
    pub kernel: usize,
    pub dilation: usize,
}

impl PleConvolution {
    /// **The rows of stream width a seat keeps for it**, `(kernel − 1) · dilation` (`short_conv_state_len`): nine for
    /// both members so far (four taps at a dilation of three).
    #[must_use]
    pub const fn history_rows(&self) -> usize {
        self.kernel.saturating_sub(1) * self.dilation
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flash_next_derives_its_checkpoints_buffers() {
        let hash = NgramHash::derive(&NgramConfig::flash_next(), 248_044).expect("derive");
        let (multipliers, sizes, offsets) = hash.constants();
        assert_eq!(
            multipliers,
            [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        assert_eq!(sizes[0], 20_000_003);
        assert_eq!(sizes[15], 20_000_171);
        assert_eq!(offsets[1], 20_000_003);
        assert_eq!(offsets[15], 300_001_275);
        assert_eq!(hash.table_rows(), 320_001_536);
    }

    /// The buffers `ggml-org/Qwen4-35B-A3B-GGUF` carries as `qwen4exp.ple.*` (read from the published Q8_0 file's
    /// header on 2026-12-08), and its `per_layer_token_embd` rows.
    #[test]
    fn qwen4_35b_a3b_derives_the_buffers_its_gguf_carries() {
        let hash = NgramHash::derive(&NgramConfig::qwen4_35b_a3b(), 248_044).expect("derive");
        let (multipliers, sizes, offsets) = hash.constants();
        assert_eq!(
            multipliers,
            [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        assert_eq!(
            sizes,
            [
                10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
                10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
                10_000_303, 10_000_339,
            ]
        );
        assert_eq!(offsets[15], 150_002_747);
        assert_eq!(hash.table_rows(), 160_003_584);
        let stated = NgramHash::from_buffers(
            3,
            8,
            &[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            sizes,
            offsets,
            160_003_584,
            248_044,
        )
        .expect("the file's buffers");
        assert_eq!(stated, hash);
    }

    #[test]
    fn the_end_of_text_cuts_the_context() {
        let hash = NgramHash::derive(&NgramConfig::flash_next(), 248_044).expect("derive");
        let eos = 248_044;
        let mut seat = NgramSeat::default();
        assert_eq!(hash.context(5, &seat)[..3], [5, eos, eos]);
        seat.advance(3);
        seat.advance(4);
        assert_eq!(hash.context(5, &seat)[..3], [5, 4, 3]);
        let mut cut = NgramSeat::default();
        cut.advance(3);
        cut.advance(eos);
        assert_eq!(hash.context(5, &cut)[..3], [5, eos, eos]);
        let mut one = NgramSeat::default();
        one.advance(4);
        assert_eq!(hash.context(5, &one)[..3], [5, 4, eos]);
        let rows = hash.rows(&hash.context(5, &seat));
        assert_eq!(rows.len(), 16);
        let (_, sizes, offsets) = hash.constants();
        for (head, row) in rows.iter().enumerate() {
            assert!(*row >= offsets[head] && *row < offsets[head] + sizes[head]);
        }
        seat.reset();
        assert_eq!(seat, NgramSeat::default());
    }

    #[test]
    fn buffers_that_are_not_a_table_are_refused() {
        assert!(NgramHash::from_buffers(3, 8, &[1, 3], &[1; 16], &[0; 16], 16, 0).is_err());
        assert!(NgramHash::from_buffers(3, 1, &[1, 3, 5], &[4, 4], &[0, 4], 7, 0).is_err());
        assert!(NgramHash::from_buffers(3, 1, &[1, 0, 5], &[4, 4], &[0, 4], 8, 0).is_err());
        assert!(NgramHash::from_buffers(3, 1, &[1, 3, 5], &[4, 4], &[0, 4], 8, 0).is_ok());
        assert_eq!(
            PleConvolution {
                kernel: 4,
                dilation: 3
            }
            .history_rows(),
            9
        );
    }
}
