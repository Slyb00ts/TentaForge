// =============================================================================
// File: reference_differential.rs
// Description: The CPU backend executed through the Plugin ABI, compared against `tenta-reference`
//              on the rows it actually read, at a tolerance that was written down first.
// Example: cargo test -p tenta-backend-cpu --test reference_differential -- --nocapture
// =============================================================================

//! `ADR-0002`'s second layer: the exact CPU reference is the only source of truth about the
//! numerics, and a backend is compared against it at a tolerance relative to the scale of the
//! answer. The tolerances are in `evidence/TF-P02-028/tolerances.md`, they were written before this
//! file was run for the first time, and [`tolerance_for`] is where they live in code.
//!
//! Two things this test is careful about.
//!
//! **The inputs are the backend's own.** They are read back out of the backend after the execute
//! rather than regenerated here, so the reference is handed the numbers the kernel saw. A test that
//! regenerated them would be comparing two generators as well as two kernels.
//!
//! **A refusal is a result.** Three of the five input distributions exist to be refused — a NaN, an
//! infinity, magnitudes at the top of the `f32` range. For those the contract is that *both* sides
//! refuse, and one side answering is a failure whichever side it is.

use tenta_backend_cpu::region::{CpuOperation, CpuRegion, CpuRegionOutput, CpuRowInputs};
use tenta_backend_cpu::{CpuWorld, host, hosting, matrix, region};
use tenta_conformance::numeric::{self, RelativeTolerance};
use tenta_device::plugin::hosting::BackendAdapter;
use tenta_device::plugin::repr::ArtifactRepr;

/// The relative tolerance declared for one operator, before any of this was run.
///
/// The numbers are `evidence/TF-P02-028/tolerances.md`, and every one of them is at or below
/// `ADR-0002`'s ceiling — `RelativeTolerance::declared` refuses anything else, so a tolerance
/// widened past the profile cannot even be built.
fn tolerance_for(operation: CpuOperation) -> Option<RelativeTolerance> {
    let relative = match operation {
        // Integers, compared with equality. There is nothing to tolerate.
        CpuOperation::FillU32 => return None,
        CpuOperation::ResidualAdd => 1.0e-7,
        CpuOperation::RmsNorm => 1.0e-6,
        CpuOperation::GatedSilu => 1.0e-6,
        CpuOperation::RotaryInterleaved => 1.0e-6,
        CpuOperation::Q8RowDot => 1.0e-5,
    };
    Some(RelativeTolerance::declared(relative).expect("a tolerance within the profile ceiling"))
}

/// What the reference says about one row, in `f32`, computed independently.
enum ReferenceRow {
    Floats(Vec<f32>),
    Words(Vec<u32>),
    Refused(String),
}

fn reference_row(
    region: &CpuRegion,
    row: &CpuRowInputs,
    registry: &tenta_quant::NumericRegistry,
    storage: &tenta_quant::RegisteredSemanticRef,
    budget: &mut tenta_quant::BlockDecodeBudget,
) -> ReferenceRow {
    let answer: Result<Vec<f32>, tenta_reference::ReferenceError> = match region.operation {
        CpuOperation::FillU32 => {
            let case = tenta_reference::FillU32Case::new(
                row.primary.len(),
                (region.seed & 0xffff_ffff) as u32,
                region.seed,
            );
            return match case {
                Ok(case) => ReferenceRow::Words(case.evaluate()),
                Err(error) => ReferenceRow::Refused(format!("{error:?}")),
            };
        }
        CpuOperation::ResidualAdd => tenta_reference::residual_add(&row.primary, &row.secondary),
        CpuOperation::RmsNorm => {
            tenta_reference::rms_norm(&row.primary, &row.secondary, region.scalar())
        }
        CpuOperation::GatedSilu => tenta_reference::gated_silu(&row.primary, &row.secondary),
        CpuOperation::RotaryInterleaved => {
            tenta_reference::rotary_interleaved(&row.primary, region.position, region.scalar())
        }
        CpuOperation::Q8RowDot => {
            return match tenta_reference::q8_0_row_dot(
                registry,
                storage,
                budget,
                &row.blocks,
                &row.primary,
            ) {
                Ok(value) => ReferenceRow::Floats(vec![value]),
                Err(error) => ReferenceRow::Refused(format!("{error:?}")),
            };
        }
    };
    match answer {
        Ok(values) => ReferenceRow::Floats(values),
        Err(error) => ReferenceRow::Refused(format!("{error:?}")),
    }
}

/// One line of the differential report.
struct ReportLine {
    region: CpuRegion,
    elements: usize,
    max_abs_error: f32,
    reference_scale: f32,
    tolerance_at_scale: f32,
    headroom: f32,
}

#[test]
fn cpu_backend_matches_reference_on_random_and_edge_inputs() {
    let numeric = tenta_quant::NumericRegistry::with_standard_formats().expect("original registry");
    let id = tenta_quant::standard_alias(&numeric, "gguf-q8-0").expect("Q8 ID");
    let storage = tenta_quant::RegisteredSemanticRef::of(numeric.resolve(&id).expect("Q8 body"))
        .expect("reference");
    let _lock = host::plugin_lock();
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let generation = adapter.generation();
    let world = CpuWorld::fixed();
    let backend = adapter
        .create(world.create_info(u32::try_from(generation).unwrap_or(1)))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");

    let mut compared = Vec::new();
    let mut refusals = 0_usize;
    let mut exact_words = 0_usize;

    for region in region::catalogue() {
        let bytes = region.canonical_bytes();
        let artifact = ArtifactRepr::of(region.content_hash(), &bytes);
        let executable = adapter
            .compile_region(device, &artifact)
            .expect("every catalogue address compiles");
        adapter
            .bind(executable, &matrix::probe_bind(&world), &[])
            .expect("bound");
        let info = matrix::execute_probe(&world);
        let preconditions = matrix::probe_preconditions();
        let contracts = matrix::probe_contracts();
        let executed = adapter.execute(
            executable,
            &info,
            &preconditions,
            &contracts,
            &[],
            matrix::no_buffers(),
        );

        // The rows the kernel read, taken from the backend rather than regenerated.
        let rows = host::region_inputs(executable).expect("the rows the kernel read");
        let blocks = rows
            .iter()
            .try_fold(0_u64, |total, row| {
                total.checked_add((row.blocks.len() / tenta_quant::Q8_0_BLOCK_BYTES) as u64)
            })
            .expect("bounded complete region blocks");
        let mut budget = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks,
            input_bytes: blocks.checked_mul(34).expect("bounded input bytes"),
            output_elements: blocks.checked_mul(32).expect("bounded output elements"),
        });
        let reference: Vec<ReferenceRow> = rows
            .iter()
            .map(|row| reference_row(&region, row, &numeric, &storage, &mut budget))
            .collect();
        let reference_refused = reference
            .iter()
            .any(|row| matches!(row, ReferenceRow::Refused(_)));

        let Ok(_) = executed else {
            assert!(
                reference_refused,
                "the backend refused {:?}/{:?} and the reference answered: that is a disagreement, \
                 not a tolerance question",
                region.operation.name(),
                region.distribution.name()
            );
            refusals += 1;
            continue;
        };
        assert!(
            !reference_refused,
            "the backend answered {:?}/{:?} and the reference refused: {:?}",
            region.operation.name(),
            region.distribution.name(),
            reference.iter().find_map(|row| match row {
                ReferenceRow::Refused(why) => Some(why.clone()),
                _ => None,
            })
        );

        let outputs = host::region_outputs(executable).expect("outputs after an execute");
        assert_eq!(outputs.len(), reference.len(), "row counts disagree");

        let mut worst = None::<numeric::FloatAgreement>;
        for (observed, expected) in outputs.iter().zip(&reference) {
            match (observed, expected) {
                (CpuRegionOutput::Words(observed), ReferenceRow::Words(expected)) => {
                    let mismatches =
                        numeric::exact_words(expected, observed).expect("comparable integer rows");
                    assert_eq!(
                        mismatches,
                        0,
                        "{} disagrees with the reference on {mismatches} of {} integers",
                        region.operation.name(),
                        expected.len()
                    );
                    exact_words += 1;
                }
                (CpuRegionOutput::Floats(observed), ReferenceRow::Floats(expected)) => {
                    let tolerance = tolerance_for(region.operation)
                        .expect("every float operator has a declared tolerance");
                    let found = numeric::agreement(expected, observed, tolerance)
                        .expect("two finite rows of the same length");
                    assert!(
                        found.within_tolerance,
                        "{}/{}: {} elements, max |error| {:e}, reference scale {:e}, tolerance {:e}, \
                         headroom {:e} at index {}",
                        region.operation.name(),
                        region.distribution.name(),
                        found.elements,
                        found.max_abs_error,
                        found.reference_scale,
                        found.tolerance_at_scale,
                        found.headroom,
                        found.worst_index
                    );
                    worst = Some(match worst {
                        Some(previous) if previous.headroom <= found.headroom => previous,
                        _ => found,
                    });
                }
                (observed, expected) => panic!(
                    "the backend and the reference answered different kinds of thing for {}: {:?} \
                     against {}",
                    region.operation.name(),
                    matches!(observed, CpuRegionOutput::Words(_)),
                    matches!(expected, ReferenceRow::Words(_))
                ),
            }
        }
        if let Some(found) = worst {
            compared.push(ReportLine {
                region,
                elements: found.elements,
                max_abs_error: found.max_abs_error,
                reference_scale: found.reference_scale,
                tolerance_at_scale: found.tolerance_at_scale,
                headroom: found.headroom,
            });
        }
    }

    // The table the evidence carries, printed rather than described.
    println!(
        "| Operator | Distribution | Shape | Elements | Max abs error | Reference scale | Tolerance at scale | Headroom |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for line in &compared {
        println!(
            "| {} | {} | {}x{} step {} stride {} | {} | {:e} | {:e} | {:e} | {:e} |",
            line.region.operation.name(),
            line.region.distribution.name(),
            line.region.rows,
            line.region.row_elements,
            line.region.ragged_step,
            line.region.stride,
            line.elements,
            line.max_abs_error,
            line.reference_scale,
            line.tolerance_at_scale,
            line.headroom
        );
    }
    println!(
        "compared {} regions, {} refused by both sides, {} integer rows compared exactly",
        compared.len(),
        refusals,
        exact_words
    );

    assert!(
        compared.len() >= 20,
        "only {} regions were actually compared; the catalogue is not exercising the operators",
        compared.len()
    );
    assert!(
        refusals >= 5,
        "only {refusals} regions were refused by both sides; the boundary cases are not reaching \
         the kernels"
    );
    assert!(exact_words > 0, "no integer row was compared");
    host::reset();
}

/// A backend that answered differently from the reference is a failure, and this proves the
/// comparison would say so.
///
/// Without it the differential test above could pass by comparing nothing: every assertion in it is
/// conditional on the rows lining up, and a comparison that never runs asserts nothing. This feeds
/// the same comparison a deliberately wrong answer and requires it to be outside the tolerance.
#[test]
fn the_comparison_rejects_an_answer_that_is_wrong() {
    let tolerance = tolerance_for(CpuOperation::RmsNorm).expect("a declared tolerance");
    let reference = vec![1.0_f32, 2.0, 3.0];
    let wrong = vec![1.0_f32, 2.0, 3.0001];
    let found = numeric::agreement(&reference, &wrong, tolerance).expect("comparable");
    assert!(!found.within_tolerance);
    assert!(found.headroom < 0.0);
    // And a difference that is not a number fails always, rather than slipping through an inverted
    // comparison.
    assert!(numeric::agreement(&reference, &[1.0, 2.0, f32::NAN], tolerance).is_err());
}
