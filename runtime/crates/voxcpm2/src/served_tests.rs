// =============================================================================
// File: served_tests.rs
// Description: Host tests of `served`: the shape a load's block states, the wire's noise and request, the loader's half vectors, affine code words and channels-last convolutions, and the GGUF and MLX int4 releases read as a backend serves them.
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
    reads_as_served(
        Path::new(tenta_test_models::cached("voxcpm2/voxcpm2-q8_0.gguf")),
        Q8_PRODUCTS,
    );
}

/// **The MLX int4 release read as a backend serves it**, through the release door: its matrices resident affine (a
/// backend naming no affine product refuses it by tensor and type), its in-projections kept as code words and
/// dequantised, its half norms widened and its channels-last convolutions turned and folded, as the GGUF's are.
#[test]
#[ignore = "reads the voxcpm2 MLX int4 release from the test models' directory"]
fn the_mlx_int4_release_reads_as_a_backend_serves_it() {
    let release = tenta_test_models::path("voxcpm2/mlx-int4");
    let products = affine_products().expect("the products");
    let model = reads_as_served(Path::new(&release), &products);
    assert!(matches!(
        model.planes.base.layers[0].qkv.form,
        VoxPlaneForm::Affine(_)
    ));
    assert!(matches!(
        model.planes.stop_head.form,
        VoxPlaneForm::Affine(_)
    ));
    assert_eq!(model.planes.embed.form, VoxPlaneForm::F16);
}

/// The release at `path` read by the shared load under `products`, held to its shape; the model it answers.
fn reads_as_served(path: &Path, products: &[VoxPlaneForm]) -> VoxResident {
    let mut file = GgufTensors::open(path).expect("the release");
    let shape = VoxShape::of_tensors(&mut file).expect("the shape");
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
                        VoxPlaneForm::Q8Step | VoxPlaneForm::Q4kStep | VoxPlaneForm::Affine(_)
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
    let model =
        VoxResident::of_planes(shape.clone(), &planes, &HostWeights(&arena.bytes), products)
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
    let refusal =
        VoxResident::of_planes(shape.clone(), &short, &HostWeights(&arena.bytes), products)
            .expect_err("a plane absent");
    assert!(refusal.0.contains("stop.head.weight"), "{}", refusal.0);
    model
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
        derived: RefCell::default(),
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
        derived: RefCell::default(),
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

/// A plane of `form` lying at `offset`, `bytes` long, `rows × cols`.
const fn plane_at(
    offset: usize,
    bytes: usize,
    form: VoxPlaneForm,
    (rows, cols): (usize, usize),
) -> PlaneAt {
    PlaneAt {
        offset,
        bytes,
        form,
        group_shift: 0,
        rows,
        cols,
    }
}

/// **An affine matrix kept as its code words is dequantised as MLX reads it**: `scale · q + bias` a group, its 4-bit
/// codes the row's little-endian word stream's, its half pairs from its `.scales` and `.biases` planes beside it.
///
/// **Mutation caught.** Codes read high nibble first, a pair of another group, or a bias subtracted.
#[test]
fn an_affine_in_projection_kept_as_code_words_is_dequantised() {
    // two rows of 64 values, one group a row: row r's code at column c is (c + r) % 16
    let mut bytes = Vec::new();
    for row in 0..2_u32 {
        for word in 0..8_u32 {
            let mut packed = 0_u32;
            for nibble in 0..8 {
                packed |= ((word * 8 + nibble + row) % 16) << (4 * nibble);
            }
            bytes.extend_from_slice(&packed.to_le_bytes());
        }
    }
    let halves = |values: [f32; 2]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| tenta_quant::f32_to_fp16(*v).to_le_bytes())
            .collect()
    };
    let scales_at = bytes.len();
    bytes.extend(halves([0.5, 2.0]));
    let biases_at = bytes.len();
    bytes.extend(halves([-1.0, 3.0]));
    let name = "locenc.in_proj.weight";
    let planes = BTreeMap::from([
        (
            name.to_owned(),
            plane_at(0, 64, VoxPlaneForm::AffineCodes, (2, 8)),
        ),
        (
            "locenc.in_proj.scales".to_owned(),
            plane_at(scales_at, 4, VoxPlaneForm::F16, (2, 1)),
        ),
        (
            "locenc.in_proj.biases".to_owned(),
            plane_at(biases_at, 4, VoxPlaneForm::F16, (2, 1)),
        ),
    ]);
    let look = Lookup {
        planes: &planes,
        weights: &HostWeights(&bytes),
        products: Q8_PRODUCTS,
        derived: RefCell::default(),
    };
    let values = look.dequantised(name, 2, 64).expect("affine codes");
    for (at, value) in values.iter().enumerate() {
        let (row, column) = (at / 64, at % 64);
        let code = ((column + row) % 16) as f32;
        let expected = if row == 0 {
            0.5 * code - 1.0
        } else {
            2.0 * code + 3.0
        };
        assert_eq!(
            value.to_bits(),
            expected.to_bits(),
            "row {row} column {column}"
        );
    }
    assert!(
        look.dequantised(name, 2, 48).is_err(),
        "a width the words are no whole codes of"
    );
}

/// **A half vector is widened exactly into the derived values**, an `f32` one read where it lies.
///
/// **Mutation caught.** A half plane refused, or read in place as `f32`.
#[test]
fn a_half_vector_is_widened_into_the_derived_values() {
    let values = [1.5_f32, -0.25, 65504.0, 0.0];
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| tenta_quant::f32_to_fp16(*v).to_le_bytes())
        .collect();
    let planes = BTreeMap::from([(
        "tslm.output_norm.weight".to_owned(),
        plane_at(0, 8, VoxPlaneForm::F16, (1, 4)),
    )]);
    let look = Lookup {
        planes: &planes,
        weights: &HostWeights(&bytes),
        products: Q8_PRODUCTS,
        derived: RefCell::default(),
    };
    let floats = look
        .floats("tslm.output_norm.weight", 4)
        .expect("a half vector");
    assert_eq!(floats.of, FloatsIn::Derived);
    let derived = look.derived.into_inner().values;
    assert_eq!(&derived[floats.offset / 4..floats.offset / 4 + 4], &values);
}

/// **A release's folded channels-last convolution is turned into PyTorch's layout**, a weight-normed one folded: the
/// two roads answer one layout.
///
/// **Mutation caught.** The release's weight read in its own layout, or a transposed one turned as a plain one.
#[test]
fn a_release_s_channels_last_convolution_reads_as_the_gguf_s_fold() {
    // a convolution of 2 outputs, 3 taps and 2 inputs, its release value at (o, k, i) o·100 + k·10 + i
    let (outputs, kernel, inputs) = (2_usize, 3_usize, 2_usize);
    let release: Vec<f32> = (0..outputs)
        .flat_map(|o| {
            (0..kernel).flat_map(move |k| (0..inputs).map(move |i| (o * 100 + k * 10 + i) as f32))
        })
        .collect();
    let bytes: Vec<u8> = release.iter().flat_map(|v| v.to_le_bytes()).collect();
    let planes = BTreeMap::from([(
        "vae.dec.layer.0.weight".to_owned(),
        plane_at(0, bytes.len(), VoxPlaneForm::F32, (1, release.len())),
    )]);
    let look = Lookup {
        planes: &planes,
        weights: &HostWeights(&bytes),
        products: Q8_PRODUCTS,
        derived: RefCell::default(),
    };
    let conv = look
        .folded(
            "vae.dec.layer.0",
            outputs,
            inputs * kernel,
            ConvLayout::Conv { kernel },
        )
        .expect("a convolution");
    let up = look
        .folded(
            "vae.dec.layer.0",
            inputs,
            outputs * kernel,
            ConvLayout::Transposed { kernel },
        )
        .expect("a transposed convolution");
    for o in 0..outputs {
        for k in 0..kernel {
            for i in 0..inputs {
                let value = (o * 100 + k * 10 + i) as f32;
                assert_eq!(conv[(o * inputs + i) * kernel + k], value);
                assert_eq!(up[(i * outputs + o) * kernel + k], value);
            }
        }
    }
}

/// **A product is held to the width its producer writes, whatever its form**: the MLX int4 release's stop head is
/// `[2, 256]` code words, 2,048 columns, read after `stop.proj`'s 2,048 outputs; a head of half that width would be read at
/// a 1,024 stride, where a batch's second request reads the first's activation, so it is refused by name, and so are a
/// step form's and a half plane's (Astra's review of `2471f169f`).
///
/// **Mutation caught.** `shaped` comparing the rows alone, or the stop head admitted through `product` unshaped.
#[test]
fn a_product_read_at_another_width_is_refused_by_name() {
    let affine = affine_products().expect("the products");
    let resident = affine
        .iter()
        .copied()
        .find(|form| matches!(form, VoxPlaneForm::Affine(_)))
        .expect("the affine form");
    for (form, products) in [
        (resident, &affine[..]),
        (VoxPlaneForm::Q8Step, Q8_PRODUCTS),
        (VoxPlaneForm::F16, Q8_PRODUCTS),
    ] {
        for cols in [1024, 2048] {
            let planes = BTreeMap::from([(
                "stop.head.weight".to_owned(),
                plane_at(0, 0, form, (2, cols)),
            )]);
            let look = Lookup {
                planes: &planes,
                weights: &ZeroWeights,
                products,
                derived: RefCell::default(),
            };
            let product = look.product("stop.head.weight").expect("a product");
            let head = shaped(product, "stop.head", 2, 2048);
            if cols == 2048 {
                assert_eq!(head.expect("the head").cols, 2048, "{form:?}");
            } else {
                assert_eq!(
                    head.expect_err("a narrow head").0,
                    "`stop.head` is 2 x 1024, not 2 x 2048",
                    "{form:?}"
                );
            }
        }
    }
}

/// **A VAE convolution's weight in half is refused by name**, weight-normed or folded, as it was before the MLX release
/// (a backend prices it as stored): only a norm, a bias, an affine matrix's scales and biases and the class token are
/// widened from half (Astra's review of `2471f169f`).
///
/// **Mutation caught.** `widens_from_half` answering every name.
#[test]
fn a_half_convolution_weight_is_refused_by_name() {
    let (outputs, rest) = (2_usize, 6_usize);
    let half = |count: usize| plane_at(0, count * 2, VoxPlaneForm::F16, (1, count));
    let planes = BTreeMap::from([
        ("vae.dec.layer.2.block.1.weight_g".to_owned(), half(outputs)),
        (
            "vae.dec.layer.2.block.1.weight_v".to_owned(),
            half(outputs * rest),
        ),
        ("vae.dec.layer.0.weight".to_owned(), half(outputs * rest)),
        ("vae.dec.layer.0.bias".to_owned(), half(outputs)),
    ]);
    let look = Lookup {
        planes: &planes,
        weights: &ZeroWeights,
        products: Q8_PRODUCTS,
        derived: RefCell::default(),
    };
    for (stem, layout) in [
        ("vae.dec.layer.2.block.1", ConvLayout::Conv { kernel: 3 }),
        ("vae.dec.layer.0", ConvLayout::Conv { kernel: 3 }),
    ] {
        let refusal = look
            .folded(stem, outputs, rest, layout)
            .expect_err("a half convolution");
        assert!(
            refusal.0.contains(stem) && refusal.0.contains("is a half plane"),
            "{}",
            refusal.0
        );
    }
    assert!(look.floats("vae.dec.layer.0.bias", outputs).is_ok());
}

/// **A kept plane is held to its declared shape, not its bytes** (Astra's review of `e46865526`): a `1024 × 64`
/// in-projection declared `2048 × 32` has the same bytes in every kept form, and read by its bytes it would join two
/// declared rows into one. Each form's misdeclared plane is refused by name and shape; the same bytes declared right are
/// read.
///
/// **Mutation caught.** `dequantised` checking a plane's bytes alone, or an affine plane's code words as values.
#[test]
fn a_kept_plane_declared_another_shape_is_refused_by_name() {
    let name = "locdit.in_proj.weight";
    let (rows, cols) = (1024_usize, 64_usize);
    for (form, bytes, right, wrong) in [
        (
            VoxPlaneForm::Q4_0,
            rows * cols / 32 * 18,
            (rows, cols),
            (2 * rows, cols / 2),
        ),
        (
            VoxPlaneForm::Q8_0,
            rows * cols / 32 * 34,
            (rows, cols),
            (2 * rows, cols / 2),
        ),
        (
            VoxPlaneForm::F32,
            rows * cols * 4,
            (rows, cols),
            (2 * rows, cols / 2),
        ),
        // 4-bit code words: eight a row, declared as four words over twice the rows
        (
            VoxPlaneForm::AffineCodes,
            rows * cols / 2,
            (rows, cols / 8),
            (2 * rows, cols / 16),
        ),
    ] {
        let look_with = |declared: (usize, usize)| {
            BTreeMap::from([(name.to_owned(), plane_at(0, bytes, form, declared))])
        };
        let planes = look_with(wrong);
        let look = Lookup {
            planes: &planes,
            weights: &ZeroWeights,
            products: Q8_PRODUCTS,
            derived: RefCell::default(),
        };
        let refusal = look
            .dequantised(name, rows, cols)
            .expect_err("a misdeclared plane");
        assert_eq!(
            refusal.0,
            format!(
                "`{name}` is declared {} x {} ({form:?}), not {rows} x {cols}",
                wrong.0, wrong.1
            )
        );
        if form != VoxPlaneForm::AffineCodes {
            let planes = look_with(right);
            let look = Lookup {
                planes: &planes,
                weights: &ZeroWeights,
                products: Q8_PRODUCTS,
                derived: RefCell::default(),
            };
            assert_eq!(
                look.dequantised(name, rows, cols).expect("the plane").len(),
                rows * cols,
                "{form:?}"
            );
        }
    }
}

/// **A joined product's planes are each held to their own rows** (Astra's review of `c5fbc7c65`): a gate of 224 rows
/// beside an up of 288 (the shape's 256 each, the same sum) would be split at 256 by the fused gate, reading 32 up rows
/// as gate rows, and a query of 224 rows beside a key of 288 likewise. Each is refused by the plane's name and rows.
///
/// **Mutation caught.** `stack_planes` checking the joined rows' sum alone.
#[test]
fn a_joined_products_plane_of_other_rows_is_refused_by_name() {
    let shape = StackShape {
        stem: "locdit",
        layers: 1,
        width: 256,
        heads: 1,
        kv_heads: 1,
        head_dim: 256,
        ffn: 256,
        eps: 1e-6,
        rope: true,
    };
    for (q, k, gate, up, refused_plane, its_rows, rows) in [
        (256, 256, 224, 288, "ffn_gate", 224, 256),
        (224, 288, 256, 256, "attn_q", 224, 256),
    ] {
        let mut planes = BTreeMap::new();
        let mut at = 0;
        for (part, part_rows) in [
            ("attn_q", q),
            ("attn_k", k),
            ("attn_v", 256),
            ("ffn_gate", gate),
            ("ffn_up", up),
            ("attn_output", 256),
            ("ffn_down", 256),
        ] {
            let bytes = part_rows * shape.width * 2;
            planes.insert(
                format!("locdit.blk.0.{part}.weight"),
                plane_at(at, bytes, VoxPlaneForm::F16, (part_rows, shape.width)),
            );
            at += bytes;
        }
        let look = Lookup {
            planes: &planes,
            weights: &ZeroWeights,
            products: Q8_PRODUCTS,
            derived: RefCell::default(),
        };
        let refusal = stack_planes(&look, &shape).expect_err("a plane of other rows");
        assert_eq!(
            refusal.0,
            format!("`locdit.blk.0.{refused_plane}.weight` has {its_rows} rows, not {rows}")
        );
    }
}
