// =============================================================================
// File: side_rows.rs
// Description: The serving host's side rows of an admitted model (ABI 78, group 50): a `qwen4exp` document's n-gram
//              gather and its table read in place from the admitted bytes (`tenta_ngram::TableFile`: a llama.cpp file's
//              one tensor, or an MLX release's codes, scales and biases in its shards), built once where the device
//              declares `step-side-rows`; the records and the gather are `tenta_pool_runtime`'s.
// Example: let side = side_rows_of(&model)?; // None for a model whose step reads no side rows
// =============================================================================

use crate::error::{ServingRefusal, ServingResult};
use tenta_execution_artifact::StreamEncoding;
use tenta_ngram::{NgramGather, NgramHash, PositionalRead, TableFile};
use tenta_pool_runtime::side_rows::NgramSideRows;

/// Threads a step's table rows are read on (positional reads through the system's file cache).
pub const SIDE_ROW_READ_THREADS: usize = 4;

fn refusal(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ExecutorRefused {
        subject: "the step side rows",
        reason: reason.into(),
    }
}

/// **The side rows of `model`**, `None` for a model whose step reads none (every family but `qwen4exp`): its document's
/// ([`side_rows_of_document`]) over a reader of its own on the admitted bytes.
///
/// # Errors
///
/// What [`side_rows_of_document`] refuses, or a descriptor the system does not duplicate.
pub fn side_rows_of(model: &crate::model::AdmittedModel) -> ServingResult<Option<NgramSideRows>> {
    if model.recognised().family != tenta_core_types::ModelFamily::Qwen4Exp {
        return Ok(None);
    }
    let bytes = model
        .source()
        .admitted_bytes()
        .map_err(|error| refusal(format!("the admitted bytes' descriptor: {error}")))?;
    side_rows_of_document(model.source().document(), bytes).map(Some)
}

/// **The side rows of a `qwen4exp` document read from `bytes`**: the document's own hash buffers (`StreamTable`), the
/// table's row encoding, width and parts (one tensor of a GGUF file; an MLX release's codes, scales and biases, a staged
/// side row the three laid back to back), read in place by [`SIDE_ROW_READ_THREADS`] threads.
///
/// # Errors
///
/// A document whose table the reader or the hash refuses, or a table stored past the encoding's row size.
pub fn side_rows_of_document(
    document: &tenta_model_formats::GgufDocument,
    bytes: impl PositionalRead + 'static,
) -> ServingResult<NgramSideRows> {
    let (_, block) = crate::qwen4exp_artifact::qwen4exp_block(document)?;
    let StreamEncoding::Stored { table: tensor, .. } = &block.encoding else {
        return Err(refusal(
            "a qwen4exp file's stream block names no table tensor",
        ));
    };
    let hash = NgramHash::from_buffers(
        block.table.order as usize,
        block.table.heads_per_order as usize,
        &block.table.multipliers,
        &block.table.sizes,
        &block.table.offsets,
        tensor.rows,
        block.table.eos,
    )
    .map_err(|error| refusal(error.to_string()))?;
    let width = block.stream.table_width;
    let gather = NgramGather::new(hash, tensor.encoding, width)
        .map_err(|error| refusal(error.to_string()))?;
    let parts = tensor
        .parts(width)
        .filter(|parts| parts.iter().map(|(_, bytes)| bytes).sum::<usize>() == gather.row_bytes())
        .ok_or_else(|| {
            refusal(format!(
                "{} rows of {} bytes where its {} encoding of {width} values takes {}",
                tensor.name,
                tensor.stride,
                tensor.encoding.name(),
                gather.row_bytes()
            ))
        })?;
    let table = TableFile::in_parts(bytes, &parts, tensor.rows, SIDE_ROW_READ_THREADS);
    Ok(NgramSideRows::new(gather, Box::new(table)))
}

#[cfg(test)]
mod tests {
    use crate::execute::side_rows_offered;
    use tenta_device::plugin::groups::CapabilityPredicate;

    /// **A model whose device does not declare `step-side-rows` gets no payload** (ABI 78): no predicate, no bound
    /// model, or no admitted model, and the executor stages nothing before its step words.
    #[test]
    fn no_payload_without_the_predicate() {
        let every = u64::MAX;
        let without = every & !(1_u64 << CapabilityPredicate::StepSideRows.bit());
        assert!(side_rows_offered(without, true, None).is_none());
        assert!(side_rows_offered(0, true, None).is_none());
        assert!(side_rows_offered(every, false, None).is_none());
        // the predicate beside a bound model the executor was handed none of: nothing to read
        assert!(side_rows_offered(every, true, None).is_none());
    }

    /// **A model whose step reads no side rows gets none, whatever the device declares**: a dense Llama file beside
    /// `step-side-rows`.
    #[cfg(feature = "fixture")]
    #[test]
    fn no_payload_for_a_model_that_reads_none() {
        let (path, model) = crate::model::tests::tiny_model("no-side-rows");
        assert!(side_rows_offered(u64::MAX, true, Some(&model)).is_none());
        drop(model);
        let _ = std::fs::remove_file(path);
    }

    /// **A release's side rows are its table's stored rows** (ADR-0013 amendment of 2026-12-09): a small MLX release of
    /// Qwen4 MoE through the door, its side rows staged for three tokens of one seat, are the hash's rows of those tokens
    /// read from the release's shards, each its codes, scale and bias laid back to back (80 bytes a row of 32 at 4 bits
    /// a group of 32 under `BF16` parameters: 16 + 2 + 2), and decode to `scale · code + bias`; the producer records the
    /// table's three spans and the checkpoint's form, and keeps the release's affine sources (version 3).
    ///
    /// **Mutation caught.** The scales and biases parts swapped in the reader; the table's row zero taken from the codes
    /// of the first shard alone (the second shard's rows wrong).
    #[cfg(feature = "fixture")]
    #[test]
    fn side_rows_from_a_release_are_its_stored_rows() {
        use tenta_device::plugin::repr::SideRowKey;
        use tenta_model_formats::qwen4exp_fixture::{
            EOS, RELEASE_TABLE_WIDTH, ReleaseFixture, release_table_config, release_table_row,
            write_release,
        };
        let directory =
            std::env::temp_dir().join(format!("tenta-side-rows-release-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        write_release(&directory, ReleaseFixture::default());
        let (document, files) = tenta_model_formats::read_release(&directory).expect("the release");
        let (_, block) = crate::qwen4exp_artifact::qwen4exp_block(&document).expect("the block");
        let table = block.table_tensor().expect("the table");
        let encoding =
            tenta_ngram::RowEncoding::mlx_affine(4, 32, tenta_ngram::AffineParameter::Bf16)
                .expect("admitted");
        assert_eq!((table.encoding, table.stride), (encoding, 16));
        assert_eq!(table.spans().len(), 3);
        assert_eq!(
            block.form(),
            Some(tenta_execution_artifact::StreamForm::Checkpoint)
        );
        let spans = crate::qwen4exp_artifact::qwen4exp_source_spans(&document)
            .expect("version 3's sources");
        assert!(
            spans
                .iter()
                .any(|span| span.encoding == tenta_execution_artifact::STREAM_MLX_AFFINE)
        );

        let mut side = super::side_rows_of_document(&document, files).expect("the side rows");
        let tokens = [5_u32, 7, 9];
        let keys: Vec<SideRowKey> = tokens
            .iter()
            .enumerate()
            .map(|(position, token)| SideRowKey {
                slot: 0,
                token: *token,
                position: position as u64,
            })
            .collect();
        let staged = side.stage(&keys).expect("staged");
        let hash = tenta_ngram::NgramHash::derive(&release_table_config(), EOS).expect("derive");
        let gather = tenta_ngram::NgramGather::new(hash, encoding, RELEASE_TABLE_WIDTH as usize)
            .expect("gather");
        let mut seat = tenta_ngram::NgramSeat::default();
        let mut rows = Vec::new();
        for token in tokens {
            gather.rows_of(token, &mut seat, &mut rows);
        }
        let expected: Vec<u8> = rows
            .iter()
            .flat_map(|row| {
                let (codes, scale, bias) = release_table_row(*row);
                [codes, scale.to_vec(), bias.to_vec()].concat()
            })
            .collect();
        assert_eq!(staged.rows.row_bytes(), 20);
        assert_eq!(staged.rows.bytes(), expected.as_slice());
        let mut values = [0.0_f32; 32];
        for (row, stored) in rows.iter().zip(expected.chunks(20)) {
            encoding.decode(stored, &mut values).expect("decode");
            let (scale, bias) = ((row % 4 + 1) as f32 / 8.0, -((row % 3) as f32));
            assert_eq!(values[3], scale * ((row + 3) % 16) as f32 + bias);
        }
        let _ = std::fs::remove_dir_all(&directory);
    }
}
