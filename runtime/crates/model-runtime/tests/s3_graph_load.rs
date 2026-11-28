// =============================================================================
// File: s3_graph_load.rs
// Description: The host's `GraphLoad` phase in the retained construction (TF-P02-080 S3, charge
//              table §2): no charge before a completed build, and the lender's first cause sticks.
// Example: cargo test -p tenta-model-runtime --test s3_graph_load
// =============================================================================

use tenta_graph::{
    ConstructionCharge, ConstructionChargeEvent, ConstructionChargeRequest, ConstructionChargeSite,
    ConstructionCharges, ConstructionInterrupted, ConstructionPhase,
};
use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};

fn source() -> Vec<u8> {
    std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/s2-onnx/corpus/a01_conv_relu_maxpool.onnx"
    ))
    .expect("the corpus file")
}

fn site(event: ConstructionChargeEvent, item: u64) -> ConstructionChargeSite {
    ConstructionChargeSite::new(ConstructionPhase::GraphLoad, event, item)
}

fn units(objects: u64, text_bytes: u64, work: u64) -> ConstructionChargeRequest {
    ConstructionChargeRequest::Units(ConstructionCharge {
        objects,
        text_bytes,
        work,
        shape_slots: 0,
    })
}

#[test]
fn a_graph_load_charge_needs_a_completed_build() {
    let bytes = source();
    let mut construction =
        prepare_onnx_graph(&bytes, Vec::new(), &OnnxGraphAllowance::DEFAULT).expect("prepared");
    assert_eq!(
        construction.charge_after_build(site(ConstructionChargeEvent::PlanLoad, 0), units(2, 0, 1)),
        Err(ConstructionInterrupted::Protocol {
            phase: ConstructionPhase::GraphLoad
        })
    );
    build_onnx_graph(&mut construction).expect("built");
    let before = construction.body().charges().usage();
    construction
        .charge_after_build(
            site(ConstructionChargeEvent::ResolveRealization, 0),
            units(2, 7, 1),
        )
        .expect("charged");
    let after = construction.body().charges().usage();
    assert_eq!(after.objects - before.objects, 2);
    assert_eq!(after.text_bytes - before.text_bytes, 7);
    assert_eq!(
        construction.body().progress(),
        Some(site(ConstructionChargeEvent::ResolveRealization, 0)),
        "the site is recorded before the request"
    );
}

#[test]
fn the_first_cause_of_a_graph_load_charge_sticks() {
    let bytes = source();
    let mut construction =
        prepare_onnx_graph(&bytes, Vec::new(), &OnnxGraphAllowance::DEFAULT).expect("prepared");
    build_onnx_graph(&mut construction).expect("built");
    let refused = construction.charge_after_build(
        site(ConstructionChargeEvent::ResolveRealization, 3),
        units(u64::MAX / 2, 0, 1),
    );
    assert_eq!(
        refused,
        Err(ConstructionInterrupted::Budget {
            phase: ConstructionPhase::GraphLoad
        })
    );
    let usage = construction.body().charges().usage();
    let cause = format!("{:?}", construction.body().charges().cause());
    // A later, small charge is refused too, and the first cause is unchanged.
    assert!(
        construction
            .charge_after_build(site(ConstructionChargeEvent::PlanLoad, 0), units(1, 0, 1))
            .is_err()
    );
    assert_eq!(
        construction.body().charges().usage(),
        usage,
        "nothing charged after the cause"
    );
    assert_eq!(
        format!("{:?}", construction.body().charges().cause()),
        cause
    );
}
