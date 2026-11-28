// =============================================================================
// File: qwen4_exp_stream.rs
// Description: The f32 oracle's store over Qwen3.8-Flash-Next's converted file (TF-P02-138 F3b, quality gate A): the frozen GGUF's BF16 tensors widened, its ggml MXFP4 matrices and its quark-unit/1 expert units dequantized exactly (an expert fetched and kept the first time a row reaches it), the shared expert's three planes read out of its unit, and the n-gram table's Q4_0 rows read one at a time from the table file.
// Example: let store = ConvertedFlashNext::open(&frozen, &table)?; let logits = teacher_forced(&config, &store, &sequences, &mut |_| {})?;
// =============================================================================

//! **The reference the engine is held to, on the file the engine serves** (ADR-0050 amendment of
//! 2026-11-12 §11, comparison A): the same converted weights, every one exactly dequantized to
//! `f32` (the MXFP4 values are `E2M1 · 2^(e − 127)`, the `Q4_0` rows `d · (q − 8)`), the activations
//! never quantized. Read with this crate's own GGUF reader and decoders (ADR-0002); nothing is
//! shared with a backend.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::gguf::{ReferenceGguf, ReferenceQuantization};
use crate::mxfp4::{e2m1_value, e8m0_value};
use crate::qwen4_exp::{
    ExpertFetch, ExpertWeights, Experts, Qwen4ExpError, Qwen4ExpStore, RowFetch, TableValues,
};

/// Rows of one table shard of the converted `Q4_0` file.
const SHARD_ROWS: u64 = 2_500_012;
/// Values of one table row.
const ROW_VALUES: usize = 160;

fn failed(what: impl std::fmt::Display) -> Qwen4ExpError {
    Qwen4ExpError::Config(what.to_string())
}

/// **The converted file as an oracle store.**
pub struct ConvertedFlashNext {
    frozen: Arc<Mutex<ReferenceGguf>>,
    table: Arc<Mutex<ReferenceGguf>>,
    hidden: usize,
    width: usize,
}

impl ConvertedFlashNext {
    /// Opens the frozen GGUF and the `Q4_0` table file; `hidden` and `width` the expert's shape.
    ///
    /// # Errors
    ///
    /// A file the reader refuses.
    pub fn open(
        frozen: &Path,
        table: &Path,
        hidden: usize,
        width: usize,
    ) -> Result<Self, Qwen4ExpError> {
        Ok(Self {
            frozen: Arc::new(Mutex::new(ReferenceGguf::open(frozen).map_err(failed)?)),
            table: Arc::new(Mutex::new(ReferenceGguf::open(table).map_err(failed)?)),
            hidden,
            width,
        })
    }

    /// The converted file's name of an oracle name (`model.` dropped).
    fn name(oracle: &str) -> &str {
        oracle.strip_prefix("model.").unwrap_or(oracle)
    }

    fn read_whole(&self, name: &str) -> Result<(Vec<f32>, usize), Qwen4ExpError> {
        let file = self
            .frozen
            .lock()
            .map_err(|_| failed("the frozen file's lock"))?;
        let tensor = file.tensor(name).map_err(failed)?.clone();
        let rows = tensor.rows().map_err(failed)?;
        let columns = tensor.columns().map_err(failed)?;
        let bytes = file.read_rows(&tensor, 0, rows).map_err(failed)?;
        let row_bytes = tensor.quantization.row_bytes(columns).map_err(failed)?;
        let mut values = vec![0.0_f32; rows * columns];
        for (row, source) in values.chunks_mut(columns).zip(bytes.chunks(row_bytes)) {
            tensor
                .quantization
                .decode_row(source, row)
                .map_err(failed)?;
        }
        Ok((values, rows * columns))
    }

    fn unit_bytes(&self) -> usize {
        let planes = 2 * (2 * self.width * self.hidden / 2 + 2 * self.width * self.hidden / 32) / 2
            + self.hidden * self.width / 2
            + self.hidden * self.width / 32;
        planes.next_multiple_of(4_096)
    }

    /// One unit's bytes: unit `unit` of the `[unit bytes, units]` tensor `name`.
    fn unit(&self, name: &str, unit: usize) -> Result<Vec<u8>, Qwen4ExpError> {
        let file = self
            .frozen
            .lock()
            .map_err(|_| failed("the frozen file's lock"))?;
        let tensor = file.tensor(name).map_err(failed)?.clone();
        file.read_rows(&tensor, unit, 1).map_err(failed)
    }

    /// **A unit's three planes as `f32`** (`quark-unit/1`: each plane's codes, element `2j` in the
    /// low nibble, then its E8M0 scales; the gate rows, the up rows, the down rows): `[2 · width][hidden]`
    /// gate then up, and `[hidden][width]` down.
    fn dequantize(&self, bytes: &[u8]) -> (Vec<f32>, Vec<f32>) {
        let (hidden, width) = (self.hidden, self.width);
        let plane = |codes: &[u8], scales: &[u8], rows: usize, columns: usize| -> Vec<f32> {
            let mut values = Vec::with_capacity(rows * columns);
            for row in 0..rows {
                for column in 0..columns {
                    let byte = codes[(row * columns + column) / 2];
                    let code = if column % 2 == 0 {
                        byte & 15
                    } else {
                        byte >> 4
                    };
                    let scale = scales[row * columns / 32 + column / 32];
                    values.push(e2m1_value(code) * e8m0_value(scale));
                }
            }
            values
        };
        let gate_codes = width * hidden / 2;
        let gate_scales = width * hidden / 32;
        let mut at = 0;
        let mut take = |length: usize| {
            let piece = &bytes[at..at + length];
            at += length;
            piece
        };
        let (g_codes, g_scales) = (take(gate_codes), take(gate_scales));
        let (u_codes, u_scales) = (take(gate_codes), take(gate_scales));
        let (d_codes, d_scales) = (take(hidden * width / 2), take(hidden * width / 32));
        let mut gate_up = plane(g_codes, g_scales, width, hidden);
        gate_up.extend(plane(u_codes, u_scales, width, hidden));
        (gate_up, plane(d_codes, d_scales, hidden, width))
    }
}

impl Qwen4ExpStore for ConvertedFlashNext {
    fn read(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Qwen4ExpError> {
        let elements: usize = shape.iter().product();
        let converted = Self::name(name);
        if let Some(prefix) = converted.strip_suffix(".weight").and_then(|rest| {
            ["gate_proj", "up_proj", "down_proj"]
                .iter()
                .find_map(|projection| rest.strip_suffix(&format!(".shared_expert.{projection}")))
                .map(|prefix| (prefix, rest))
        }) {
            let (layer, whole) = prefix;
            let unit = self.unit(&format!("{layer}.shared_expert_unit"), 0)?;
            let (gate_up, down) = self.dequantize(&unit);
            let half = self.width * self.hidden;
            let values = if whole.ends_with("gate_proj") {
                gate_up[..half].to_vec()
            } else if whole.ends_with("up_proj") {
                gate_up[half..].to_vec()
            } else {
                down
            };
            return if values.len() == elements {
                Ok(values)
            } else {
                Err(failed(format!(
                    "{name}: {} values, not {elements}",
                    values.len()
                )))
            };
        }
        let (values, count) = self.read_whole(converted)?;
        if count != elements {
            return Err(failed(format!("{name}: {count} values, not {elements}")));
        }
        Ok(values)
    }

    fn has(&self, name: &str) -> bool {
        self.frozen
            .lock()
            .is_ok_and(|file| file.tensor(Self::name(name)).is_ok())
    }

    fn integers(&self, name: &str, length: usize) -> Result<Vec<i64>, Qwen4ExpError> {
        let file = self
            .frozen
            .lock()
            .map_err(|_| failed("the frozen file's lock"))?;
        let tensor = file.tensor(Self::name(name)).map_err(failed)?.clone();
        if tensor.quantization != ReferenceQuantization::I64 {
            return Err(failed(format!("{name} is not I64")));
        }
        let rows = tensor.rows().map_err(failed)?;
        let bytes = file.read_rows(&tensor, 0, rows).map_err(failed)?;
        let values: Vec<i64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| i64::from_le_bytes(*word))
            .collect();
        if values.len() != length {
            return Err(failed(format!(
                "{name}: {} values, not {length}",
                values.len()
            )));
        }
        Ok(values)
    }

    fn experts(
        &self,
        prefix: &str,
        _experts: usize,
        _width: usize,
        _hidden: usize,
    ) -> Result<Experts, Qwen4ExpError> {
        Ok(Experts::Fetched(Arc::new(UnitFetch {
            store: ConvertedFlashNext {
                frozen: Arc::clone(&self.frozen),
                table: Arc::clone(&self.table),
                hidden: self.hidden,
                width: self.width,
            },
            tensor: format!("{}.expert_units", Self::name(prefix)),
            kept: Mutex::new(HashMap::new()),
        })))
    }

    fn table(
        &self,
        _prefix: &str,
        _rows: usize,
        _per_head: usize,
        _parts: usize,
    ) -> Result<TableValues, Qwen4ExpError> {
        Ok(TableValues::Fetched(Arc::new(TableFetch {
            table: Arc::clone(&self.table),
        })))
    }
}

/// A layer's experts, each dequantized the first time a row reaches it.
struct UnitFetch {
    store: ConvertedFlashNext,
    tensor: String,
    kept: Mutex<HashMap<usize, ExpertWeights>>,
}

impl ExpertFetch for UnitFetch {
    fn expert(&self, expert: usize) -> Result<ExpertWeights, Qwen4ExpError> {
        if let Some(kept) = self
            .kept
            .lock()
            .map_err(|_| failed("an expert cache's lock"))?
            .get(&expert)
        {
            return Ok(Arc::clone(kept));
        }
        let bytes = self.store.unit(&self.tensor, expert)?;
        let _ = self.store.unit_bytes();
        let weights = Arc::new(self.store.dequantize(&bytes));
        self.kept
            .lock()
            .map_err(|_| failed("an expert cache's lock"))?
            .insert(expert, Arc::clone(&weights));
        Ok(weights)
    }
}

/// The `Q4_0` table, a row at a time: row `r` is row `r mod 2,500,012` of shard `r / 2,500,012`.
struct TableFetch {
    table: Arc<Mutex<ReferenceGguf>>,
}

impl RowFetch for TableFetch {
    fn row(&self, row: u64) -> Result<Vec<f32>, Qwen4ExpError> {
        let file = self
            .table
            .lock()
            .map_err(|_| failed("the table file's lock"))?;
        let shard = row / SHARD_ROWS;
        // the table file names its shards `…shard_K` (`ngram.shard_K` as converted)
        let name = file
            .tensor_names()
            .find(|name| {
                name.rsplit("shard_")
                    .next()
                    .and_then(|rest| rest.split('.').next())
                    .and_then(|digits| digits.parse::<u64>().ok())
                    == Some(shard)
            })
            .ok_or_else(|| failed(format!("no table shard {shard}")))?
            .to_owned();
        let tensor = file.tensor(&name).map_err(failed)?.clone();
        if tensor.quantization != ReferenceQuantization::Q4_0 {
            return Err(failed(format!("{name} is not Q4_0")));
        }
        let bytes = file
            .read_rows(
                &tensor,
                usize::try_from(row % SHARD_ROWS).map_err(failed)?,
                1,
            )
            .map_err(failed)?;
        let mut values = vec![0.0_f32; ROW_VALUES];
        ReferenceQuantization::Q4_0
            .decode_row(&bytes, &mut values)
            .map_err(failed)?;
        Ok(values)
    }
}
