// =============================================================================
// File: served_tests.rs
// Description: Host tests of `served`: the shape a load's block states, the wire's noise and request, and the release read as a backend serves it.
// Example: cargo test -p tenta-voxcpm2 served
// =============================================================================

use super::*;
use crate::resident::{GROUP_SHIFT, ResidentArena};
use crate::weights::GgufTensors;
use std::path::Path;
use tenta_device::plugin::repr::{SpeechFlowStepRepr, SpeechPositionRepr};

#[test]
fn the_wires_noise_is_laid_frame_major() {
    // two channels of three frames: (channel, frame) on the wire
    let wire = [0.0, 1.0, 2.0, 10.0, 11.0, 12.0];
    assert_eq!(
        frame_major(&wire, 2, 3),
        Some(vec![0.0, 10.0, 1.0, 11.0, 2.0, 12.0])
    );
    assert_eq!(frame_major(&wire, 4, 3), None, "noise of another size");
    assert_eq!(frame_major(&[], 0, 3), None);
}

#[test]
fn a_prefill_maps_onto_its_prompt_and_its_flow() {
    let prefill = SpeechPrefill {
        positions: vec![
            SpeechPositionRepr {
                kind: SPEECH_POSITION_TEXT,
                value: 7,
            },
            SpeechPositionRepr {
                kind: SPEECH_POSITION_TEXT + 1,
                value: 0,
            },
        ],
        latents: vec![0.5; 4],
        flow: vec![SpeechFlowStepRepr {
            t: 1.0,
            dt: 0.1,
            guided: 1,
            reserved: 0,
        }],
        cfg: 2.0,
        min_patches: 2,
        max_patches: 9,
    };
    let request = VoxRequest::of_wire(&prefill);
    assert_eq!(
        request.prompt.positions,
        vec![Position::Text(7), Position::Audio(0)]
    );
    assert_eq!(request.prompt.latents, vec![0.5; 4]);
    assert_eq!(
        request.walk,
        vec![EulerStep {
            t: 1.0,
            dt: 0.1,
            guided: true
        }]
    );
    assert_eq!(
        (request.cfg, request.min_patches, request.max_patches),
        (2.0, 2, 9)
    );
}

/// **The release read as a backend serves it**: the shape its block states is the file's, every plane an engine reads
/// is found and agrees with the shape, the record ends past the decoder's contexts and the facts are in bounds.
#[test]
#[ignore = "reads the voxcpm2 release from the test models' directory"]
fn the_release_reads_as_a_backend_serves_it() {
    let mut file = GgufTensors::open(Path::new(tenta_test_models::cached(
        "voxcpm2/voxcpm2-q8_0.gguf",
    )))
    .expect("the release");
    let shape = VoxShape::of_gguf(file.header()).expect("the shape");
    let block = shape.metadata_block().expect("the block");
    assert_eq!(
        VoxShape::of_metadata(&block).expect("the block's shape"),
        shape
    );
    let arena = ResidentArena::of_gguf(&mut file).expect("the arena");
    let planes: BTreeMap<String, PlaneAt> = arena
        .planes
        .iter()
        .map(|plane| {
            (
                plane.name.clone(),
                PlaneAt {
                    offset: plane.offset,
                    bytes: plane.bytes,
                    form: plane.form,
                    group_shift: if matches!(
                        plane.form,
                        VoxPlaneForm::Q8Step | VoxPlaneForm::Q4kStep
                    ) {
                        GROUP_SHIFT
                    } else {
                        0
                    },
                    rows: plane.rows,
                    cols: plane.cols,
                },
            )
        })
        .collect();
    let model = VoxResident::of_planes(
        shape.clone(),
        &planes,
        &HostWeights(&arena.bytes),
        Q8_PRODUCTS,
    )
    .expect("the served model");
    assert_eq!(model.planes.base.layers.len(), shape.base_lm.layers);
    assert_eq!(model.planes.dit.layers.len(), shape.dit.layers);
    assert_eq!(model.planes.vae.blocks.len(), shape.vae.decoder_rates.len());
    // the record: two LM rows, the last patch and every context, as the shared formula prices it
    assert_eq!(
        model.record_floats * 4,
        usize::try_from(stream_state::seat_state_bytes(
            &shape.vae,
            shape.patch_values(),
            shape.base_lm.width
        ))
        .expect("bytes")
    );
    assert_eq!(
        model.planes.rope.count,
        shape.max_length * shape.base_lm.head_dim
    );
    let info = model
        .shape
        .speech_info(2_048, (model.record_floats * 4) as u64)
        .expect("the facts");
    assert_eq!(info.patch_samples, 7_680);
    assert_eq!(info.max_positions as usize, shape.max_length);
    assert_eq!(info.max_prompt_positions, 2_048);
    assert_eq!(info.max_patches, 2_000);
    // a plane absent is refused by name
    let mut short = planes.clone();
    short.remove("stop.head.weight");
    let refusal = VoxResident::of_planes(shape, &short, &HostWeights(&arena.bytes), Q8_PRODUCTS)
        .expect_err("a plane absent");
    assert!(refusal.0.contains("stop.head.weight"), "{}", refusal.0);
}

/// **A product plane of a form the backend does not compute is refused by tensor and type**: a `Q4_K` step plane under
/// the `Q8_0` release's products, admitted where the backend names the `Q4_K` step; a kept `Q4_0` plane is no product.
///
/// **Mutation caught.** The products not consulted, or a refusal that names neither the tensor nor its type.
#[test]
fn a_product_the_backend_does_not_compute_is_refused_by_name_and_type() {
    let name = "tslm.blk.0.attn_q.weight";
    let plane = |form| PlaneAt {
        offset: 0,
        bytes: 32 * 8 * 144,
        form,
        group_shift: 5,
        rows: 2,
        cols: 2048,
    };
    let planes = BTreeMap::from([
        (name.to_owned(), plane(VoxPlaneForm::Q4kStep)),
        (
            "locdit.in_proj.weight".to_owned(),
            plane(VoxPlaneForm::Q4_0),
        ),
    ]);
    let look = |products| Lookup {
        planes: &planes,
        weights: &ZeroWeights,
        products,
    };
    let refusal = look(Q8_PRODUCTS).product(name).expect_err("Q4_K under Q8");
    assert_eq!(
        refusal.0,
        "`tslm.blk.0.attn_q.weight` is Q4_K, which this backend computes no product of"
    );
    let four = [
        VoxPlaneForm::Q8Step,
        VoxPlaneForm::Q4kStep,
        VoxPlaneForm::F16,
    ];
    let product = look(&four).product(name).expect("Q4_K admitted");
    assert_eq!(
        (product.form, product.rows, product.cols),
        (VoxPlaneForm::Q4kStep, 2, 2048)
    );
    assert!(
        look(&four).product("locdit.in_proj.weight").is_err(),
        "a kept Q4_0 plane is no product"
    );
}

/// **A kept `Q4_0` in-projection is dequantised** by the registry's definition: `d · (q − 8)`.
#[test]
fn a_q4_0_in_projection_is_dequantised() {
    // two rows of one block each: d = 1 (0x3c00), codes 0..16 low and 16 - 1 - i high
    let mut bytes = Vec::new();
    for _ in 0..2 {
        bytes.extend_from_slice(&0x3c00_u16.to_le_bytes());
        bytes.extend((0..16_u8).map(|i| i | ((15 - i) << 4)));
    }
    let planes = BTreeMap::from([(
        "locdit.in_proj.weight".to_owned(),
        PlaneAt {
            offset: 0,
            bytes: bytes.len(),
            form: VoxPlaneForm::Q4_0,
            group_shift: 0,
            rows: 2,
            cols: 32,
        },
    )]);
    let look = Lookup {
        planes: &planes,
        weights: &HostWeights(&bytes),
        products: Q8_PRODUCTS,
    };
    let values = look
        .dequantised("locdit.in_proj.weight", 2, 32)
        .expect("Q4_0");
    assert_eq!(values[0], -8.0);
    assert_eq!(values[15], 7.0);
    assert_eq!(values[16], 7.0);
    assert_eq!(values[32 + 31], -8.0);
    assert!(
        look.dequantised("locdit.in_proj.weight", 2, 64).is_err(),
        "another shape"
    );
}
