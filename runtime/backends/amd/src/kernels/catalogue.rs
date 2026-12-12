// =============================================================================
// File: catalogue.rs
// Description: The catalogue of state encodings a caller may ask this board for, named the way the numeric registry names them, and what each one resolves to here — an executable pair of cache streams, or a refusal that says why not.
// Example: streams_of("fp8-e4m3", "fp8-e4m3")
// =============================================================================

//! **The catalogue is the contract; what is underneath it is ours.**
//!
//! A caller asks for an encoding by name — `fp16`, `int4`, `fp8-e4m3` — and this file says what
//! that means on this board. Two of the pairs it lists are executed by programs this tree owns;
//! the rest are refused, each with the reason it is refused, and the reason is a measurement or a
//! decision recorded elsewhere rather than "not implemented".
//!
//! **The names are the numeric registry's names and not a second spelling of them.**
//! `tenta_quant::NumericRegistry::with_standard_formats` is where `fp8-e4m3` is defined, and the
//! test at the bottom of this file resolves every name here through it. That registry is a
//! development dependency of this crate and not a run-time one: the backend carries the names and
//! the checking happens where the names are written, which keeps the measured-path closure exactly
//! as it was while making a third spelling of FP8 impossible to add without a failing test.
//!
use crate::kernels::chunk::{INT4_KEY_ROW_BYTES, KV_ELEMENTS};
use crate::kernels::program::Program;

/// Which of the two narrow streams a resolved entry turns on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheStreams {
    /// The key row is four bits an element under a half-precision scale a block of thirty-two.
    pub int4_keys: bool,
    /// The value row is one byte an element, `e4m3`, no block scale.
    pub fp8_values: bool,
    /// **The key row is one byte an element, `e4m3`, under a single-precision scale a position and
    /// key head**: the lossy FP8 cache, the operator's word only. On the hybrid engine the value
    /// row is scaled the same way (TF-P02-095 S14); on the dense engine it is plain codes
    /// (ADR-0050 amendment of 2026-11-27, [`Self::dense_rows`]). Set only with
    /// [`Self::fp8_values`] and without [`Self::int4_keys`].
    pub fp8_keys: bool,
    /// **The FP8 cache's keys under one fixed scale for the whole model and no scale a position**
    /// (Gemma 4 31B's, ADR-0050 amendment of 2026-12-07): its keys are head-normed by weights the
    /// file states, so `16 · k` holds inside E4M3's range and both rows are plain codes, a byte an
    /// element. Set only with [`Self::fp8_keys`].
    pub fixed_key_scale: bool,
}

impl CacheStreams {
    /// The pair every accepted kernel of this tree has always read.
    pub const HALF: Self = Self {
        int4_keys: false,
        fp8_values: false,
        fp8_keys: false,
        fixed_key_scale: false,
    };

    /// The FP8 cache, each engine's own rows of it.
    pub const FP8: Self = Self {
        int4_keys: false,
        fp8_values: true,
        fp8_keys: true,
        fixed_key_scale: false,
    };

    /// **Gemma 4 31B's FP8 cache** (ADR-0050 amendment of 2026-12-07): what the plan's [`Self::FP8`]
    /// is on its engine, both rows plain codes ([`Self::fixed_key_scale`]).
    pub const GEMMA4_FP8: Self = Self {
        fixed_key_scale: true,
        ..Self::FP8
    };

    /// **Whether this cache keeps a tensor group's attention whole on every card**: the four-bit
    /// key cache and the eight-bit value stream beside another key stream, whose readers are
    /// emitted for the whole model. The dense engine's FP8 cache splits by key heads as half
    /// precision does (ADR-0050 amendment of 2026-11-27, the group's slice).
    #[must_use]
    pub const fn keeps_attention_whole(self) -> bool {
        self.int4_keys || (self.fp8_values && !self.fp8_keys)
    }

    /// Whether this pair answers differently from half precision, which is what the guard asks.
    #[must_use]
    pub const fn is_lossy(self) -> bool {
        self.int4_keys || self.fp8_values || self.fp8_keys
    }
}

/// **How wide one element of one half of the cache is, and how a position of it is addressed.**
///
/// The key row in four bits is not a scaling of an element count at all — it is half a byte an
/// element and then a half-precision scale a block — so a pool is sized from the positions it holds
/// rather than from its elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheRow {
    Half,
    Int4Keys,
    Fp8Values,
    /// One byte an element under a single-precision scale a position and key head of 256
    /// elements, the scales after the codes of each block (TF-P02-095 S14).
    Fp8Scaled,
    /// The dense engine's key row of the FP8 cache: one byte an element under a single-precision
    /// scale a position and key head of 128 elements, a block's scales after its sixteen
    /// positions of codes (ADR-0050 amendment of 2026-11-27).
    Fp8Keys128,
    /// **The qwen4exp sparse attention's key row** (ADR-0068 §9): half precision, a pool block's sixteen positions
    /// and then one more row holding its four blocks' keys of the indexer (128 halves each), so the block is
    /// seventeen rows: `elements / 16` more halves.
    HalfIndexed,
    /// **The same key row on a tensor group's card of one key head** (ADR-0049 amendment of 2026-12-11): a row of
    /// 256, a pool block's sixteen positions then the two rows its four block keys take (every card holds every block
    /// key: the indexer is replicated), so the block is eighteen rows: `elements / 8` more halves.
    HalfIndexedKv1,
}

impl CacheRow {
    /// Bytes an element count occupies in this format.
    #[must_use]
    pub const fn bytes(self, elements: usize) -> usize {
        match self {
            Self::Half => elements * 2,
            Self::Int4Keys => elements / KV_ELEMENTS * INT4_KEY_ROW_BYTES,
            Self::Fp8Values => elements,
            Self::Fp8Scaled => elements + elements / 64,
            Self::Fp8Keys128 => elements + elements / 32,
            Self::HalfIndexed => elements * 2 + elements / 8,
            Self::HalfIndexedKv1 => elements * 2 + elements / 4,
        }
    }
}

/// **The three programs that write and read one cache, chosen together.**
///
/// They used to be chosen in three places, and on the recurrent engine one of the three was written
/// by a different rule than the other two — the append wrote half-precision values and the readers
/// read them as eight-bit codes, which answered `NaN`. Every criterion of that engine's differential
/// passed, because each ran one program over a cache it had filled itself; nothing compared the
/// rule that picks the writer with the rule that picks the reader.
///
/// One `match` is what makes that divergence unrepresentable rather than testable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CachePrograms {
    /// The batched write, which a prompt runs once a chunk.
    pub append: Program,
    /// The prompt attention.
    pub prompt: Program,
    /// The continuation attention, which on the dense engine also appends the step's own position.
    pub decode: Program,
}

impl CacheStreams {
    /// The key row's format, as the pools and the prefix copies count it.
    #[must_use]
    pub const fn key_row(self) -> CacheRow {
        if self.fp8_keys {
            CacheRow::Fp8Scaled
        } else if self.int4_keys {
            CacheRow::Int4Keys
        } else {
            CacheRow::Half
        }
    }

    /// The value row's format, likewise.
    #[must_use]
    pub const fn value_row(self) -> CacheRow {
        if self.fp8_keys {
            CacheRow::Fp8Scaled
        } else if self.fp8_values {
            CacheRow::Fp8Values
        } else {
            CacheRow::Half
        }
    }

    /// **The dense engine's rows of this pair**, key then value: its FP8 cache scales the keys by
    /// heads of 128 and holds the values as plain codes, where the hybrid engine's scales both by
    /// heads of 256 ([`Self::key_row`], [`Self::value_row`]).
    #[must_use]
    pub const fn dense_rows(self) -> (CacheRow, CacheRow) {
        if self.fixed_key_scale {
            (CacheRow::Fp8Values, CacheRow::Fp8Values)
        } else if self.fp8_keys {
            (CacheRow::Fp8Keys128, CacheRow::Fp8Values)
        } else {
            (self.key_row(), self.value_row())
        }
    }

    /// The dense engine's three, for this pair of streams.
    #[must_use]
    pub const fn dense_programs(self) -> CachePrograms {
        if self.fp8_keys {
            return CachePrograms {
                append: Program::KvAppendFp8H128,
                prompt: Program::AttentionFlashFp8KeysFp8Values,
                decode: Program::AttentionDecodeFusedFp8,
            };
        }
        match (self.int4_keys, self.fp8_values) {
            (true, true) => CachePrograms {
                append: Program::KvAppendBatchedInt4KeysFp8Values,
                prompt: Program::AttentionFlashInt4KeysFp8Values,
                decode: Program::AttentionDecodeInt4KeysFp8Values,
            },
            (true, false) => CachePrograms {
                append: Program::KvAppendBatchedInt4Keys,
                prompt: Program::AttentionFlashInt4Keys,
                decode: Program::AttentionDecodeInt4Keys,
            },
            // **The fourth pair is half precision and not "values only".** Eight-bit values beside a
            // key row of halves has no reader, is not in the catalogue, and is refused before this
            // is reached; naming it here as the half-precision trio would be a fourth place where
            // the rule could drift from the pool's.
            (false, _) => CachePrograms {
                append: Program::KvAppendBatched,
                prompt: Program::AttentionFlash,
                decode: Program::AttentionDecodeFused,
            },
        }
    }
}

/// One entry of the catalogue: what it is called, and what it is here.
pub struct CatalogueEntry {
    /// The registry alias of the key stream's storage format.
    pub keys: &'static str,
    /// The registry alias of the value stream's storage format.
    pub values: &'static str,
    /// What this board executes it as, or `None` when it does not.
    pub runs: Option<CacheStreams>,
    /// Bytes one position of one layer costs, for the entries this board runs.
    pub position_bytes: usize,
    /// Why it is not executed here, when it is not. Empty for the entries that are.
    pub note: &'static str,
}

/// **Everything a caller may name, and what each one is on this board.**
///
/// The refusals are the interesting half. None of them says "not implemented": each names the
/// measurement or the decision that put the entry where it is, so a caller reading the refusal
/// learns why rather than only that.
pub const CATALOGUE: [CatalogueEntry; 8] = [
    CatalogueEntry {
        keys: "fp16",
        values: "fp16",
        runs: Some(CacheStreams::HALF),
        position_bytes: 4096,
        note: "",
    },
    CatalogueEntry {
        keys: "int4",
        values: "fp16",
        runs: Some(CacheStreams {
            int4_keys: true,
            fp8_values: false,
            fp8_keys: false,
            fixed_key_scale: false,
        }),
        position_bytes: 2624,
        note: "",
    },
    CatalogueEntry {
        keys: "int4",
        values: "fp8-e4m3",
        runs: Some(CacheStreams {
            int4_keys: true,
            fp8_values: true,
            fp8_keys: false,
            fixed_key_scale: false,
        }),
        position_bytes: 1600,
        note: "",
    },
    CatalogueEntry {
        keys: "fp16",
        values: "fp8-e4m3",
        runs: None,
        position_bytes: 0,
        note: "the eight-bit value programs read a four-bit key row beside them and there is no \
               reader for a row of halves next to a row of codes; ask for int4/fp8-e4m3",
    },
    // **The lossy FP8 cache** (default off): on the hybrid engine both rows one byte an element
    // under a single-precision scale a position and key head (TF-P02-095 S14), on the dense
    // engine scaled keys beside plain value codes (ADR-0050 amendment of 2026-11-27,
    // `CacheStreams::dense_rows`). The figure is the hybrid engine's row of four key heads.
    CatalogueEntry {
        keys: "fp8-e4m3",
        values: "fp8-e4m3",
        runs: Some(CacheStreams::FP8),
        position_bytes: 2 * (KV_ELEMENTS + KV_ELEMENTS / 64),
        note: "",
    },
    CatalogueEntry {
        keys: "int8",
        values: "int8",
        runs: None,
        position_bytes: 0,
        note: "priced and not built: TF-P02-067's capability map put int8 at half the saving of \
               int4 for the same kind of reader",
    },
    CatalogueEntry {
        keys: "nvfp4",
        values: "nvfp4",
        runs: None,
        position_bytes: 0,
        note: "nvfp4 is a tier storage and reference format on this board and not a resident cache \
               format; TF-P02-067 decided that by measuring instructions, not by counting bytes",
    },
    CatalogueEntry {
        keys: "mxfp4",
        values: "mxfp4",
        runs: None,
        position_bytes: 0,
        note: "the same as nvfp4: this board has no matrix instruction that reads it, so it is \
               storage rather than a format a reader computes over",
    },
];

/// **The catalogue pair `keys`/`values` names, if this board runs it** — the names are the
/// registry's (`fp16`, `int4`, `fp8-e4m3`).
#[must_use]
pub fn streams_of(keys: &str, values: &str) -> Option<CacheStreams> {
    CATALOGUE
        .iter()
        .find(|entry| entry.keys == keys && entry.values == values)
        .and_then(|entry| entry.runs)
}

/// **The catalogue's names of `streams`**, as `(keys, values)`.
#[must_use]
pub fn names_of(streams: CacheStreams) -> Option<(&'static str, &'static str)> {
    CATALOGUE
        .iter()
        .find(|entry| entry.runs == Some(streams))
        .map(|entry| (entry.keys, entry.values))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every name here is the numeric registry's name.**
    ///
    /// The registry is where a format is defined; this file only says what one means on this board.
    /// A name that does not resolve there is a second spelling, which is the thing chapter 8 is
    /// built to prevent, and this is what makes adding one fail rather than pass review.
    #[test]
    fn every_catalogue_name_is_a_registered_storage_format() {
        let registry =
            tenta_quant::NumericRegistry::with_standard_formats().expect("the standard formats");
        for entry in &CATALOGUE {
            for name in [entry.keys, entry.values] {
                let alias = tenta_quant::standard_alias(&registry, name)
                    .unwrap_or_else(|error| panic!("{name} does not resolve: {error:?}"));
                let resolved = registry
                    .resolve(&alias)
                    .unwrap_or_else(|error| panic!("{name} has no entry: {error:?}"));
                let tenta_quant::SemanticBody::NumericFormat(format) = resolved.body() else {
                    panic!("{name} is in this catalogue and is not a numeric format");
                };
                assert!(
                    format.roles().contains(tenta_quant::NumericRole::Storage),
                    "{name} is in this catalogue and does not declare the storage role"
                );
            }
        }
    }

    /// A refusal that names no reason is a refusal nobody can act on.
    #[test]
    fn every_entry_this_board_does_not_run_says_why() {
        for entry in &CATALOGUE {
            assert_eq!(
                entry.runs.is_none(),
                !entry.note.is_empty(),
                "{}/{} has to carry a reason exactly when it is refused",
                entry.keys,
                entry.values
            );
        }
    }

    /// The bytes a position costs are the two rows added, not a number typed twice.
    #[test]
    fn the_position_bytes_are_the_two_rows_this_board_reads() {
        use crate::kernels::chunk::{FP8_VALUE_ROW_BYTES, INT4_KEY_ROW_BYTES, KV_ELEMENTS};
        for entry in &CATALOGUE {
            let Some(streams) = entry.runs else {
                assert_eq!(entry.position_bytes, 0);
                continue;
            };
            let keys = if streams.fp8_keys {
                KV_ELEMENTS + KV_ELEMENTS / 64
            } else if streams.int4_keys {
                INT4_KEY_ROW_BYTES
            } else {
                KV_ELEMENTS * 2
            };
            let values = if streams.fp8_keys {
                KV_ELEMENTS + KV_ELEMENTS / 64
            } else if streams.fp8_values {
                FP8_VALUE_ROW_BYTES
            } else {
                KV_ELEMENTS * 2
            };
            assert_eq!(
                entry.position_bytes,
                keys + values,
                "{}/{} declares a position it does not cost",
                entry.keys,
                entry.values
            );
        }
    }
}
