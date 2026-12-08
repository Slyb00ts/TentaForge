// =============================================================================
// File: side_rows.rs
// Description: The serving host's side rows of an admitted model (ABI 78, group 50): a llama.cpp `qwen4exp` file's
//              n-gram gather and its table read in place from the admitted file (`tenta_ngram::TableFile`), built once
//              where the device declares `step-side-rows`; the records and the gather are `tenta_pool_runtime`'s.
// Example: let side = side_rows_of(&model)?; // None for a model whose step reads no side rows
// =============================================================================

use crate::error::{ServingRefusal, ServingResult};
use tenta_execution_artifact::StreamEncoding;
use tenta_ngram::{NgramGather, NgramHash, TableFile};
use tenta_pool_runtime::side_rows::NgramSideRows;

/// Threads a step's table rows are read on (positional reads through the system's file cache).
pub const SIDE_ROW_READ_THREADS: usize = 4;

fn refusal(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ExecutorRefused {
        subject: "the step side rows",
        reason: reason.into(),
    }
}

/// **The side rows of `model`**, `None` for a model whose step reads none (every family but `qwen4exp`): the file's
/// own hash buffers (`StreamTable`), the table tensor's row encoding, width and place in the file, and a descriptor of
/// the admitted file of its own, read in place by [`SIDE_ROW_READ_THREADS`] threads.
///
/// # Errors
///
/// A `qwen4exp` file whose table the reader or the hash refuses, a table stored past the encoding's row size, or a
/// model read from a release directory (its table is not one region of one file).
pub fn side_rows_of(model: &crate::model::AdmittedModel) -> ServingResult<Option<NgramSideRows>> {
    if model.recognised().family != tenta_core_types::ModelFamily::Qwen4Exp {
        return Ok(None);
    }
    let (_, block) = crate::qwen4exp_artifact::qwen4exp_block(model.source().document())?;
    let StreamEncoding::Gguf { table: tensor } = &block.encoding else {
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
    let gather = NgramGather::new(hash, tensor.encoding, block.stream.table_width)
        .map_err(|error| refusal(error.to_string()))?;
    if gather.row_bytes() as u64 != tensor.stride {
        return Err(refusal(format!(
            "{} rows of {} bytes where its {} encoding of {} values takes {}",
            tensor.name,
            tensor.stride,
            tensor.encoding.name(),
            block.stream.table_width,
            gather.row_bytes()
        )));
    }
    let file = model
        .source()
        .admitted_file()
        .ok_or_else(|| refusal("a model read from a release directory has no table file"))?
        .map_err(|error| refusal(format!("the admitted file's descriptor: {error}")))?;
    let table = TableFile::whole(
        file,
        tensor.offset,
        tensor.rows,
        gather.row_bytes(),
        SIDE_ROW_READ_THREADS,
    );
    Ok(Some(NgramSideRows::new(gather, Box::new(table))))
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
}
