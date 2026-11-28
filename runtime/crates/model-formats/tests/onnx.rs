// =============================================================================
// File: onnx.rs
// Description: Real TensorProto dtype/raw/typed/external fixtures and independent storage-boundary controls.
// Example: cargo test --test onnx
// =============================================================================

use std::collections::BTreeSet;
use tenta_model_formats::onnx::{DTYPES, OnnxBudget, OnnxError, OnnxLimits, Payload, read_tensor};
use tenta_model_formats::onnx::{ProtoLimits, WireValue};

fn varint(bytes: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 127) as u8;
        value >>= 7;
        bytes.push(byte | if value != 0 { 128 } else { 0 });
        if value == 0 {
            break;
        }
    }
}
fn scalar(bytes: &mut Vec<u8>, field: u32, value: u64) {
    varint(bytes, u64::from(field) * 8);
    varint(bytes, value);
}
fn blob(bytes: &mut Vec<u8>, field: u32, value: &[u8]) {
    varint(bytes, u64::from(field) * 8 + 2);
    varint(bytes, value.len() as u64);
    bytes.extend_from_slice(value);
}
fn header(dtype: u32, dimensions: &[u64]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut dims = Vec::new();
    for &dim in dimensions {
        varint(&mut dims, dim);
    }
    blob(&mut bytes, 1, &dims);
    scalar(&mut bytes, 2, u64::from(dtype));
    blob(&mut bytes, 8, b"w");
    bytes
}
fn budget() -> OnnxBudget {
    OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).expect("bounds")
}
fn entry(bytes: &mut Vec<u8>, field: u32, key: &str, value: &str) {
    let mut nested = Vec::new();
    blob(&mut nested, 1, key.as_bytes());
    blob(&mut nested, 2, value.as_bytes());
    blob(bytes, field, &nested);
}

#[test]
fn all_28_dtype_and_raw_lowbit_geometry_identities_are_exact_source_facts() {
    let mut ids = BTreeSet::new();
    for dtype in DTYPES {
        assert!(ids.insert(dtype.id()));
        let mut message = header(dtype.id(), &[5]);
        if dtype.id() == 8 {
            for value in [b"".as_slice(), b"a", b"b", b"c", b"d"] {
                blob(&mut message, 6, value);
            }
        } else {
            let bits = dtype.bits().expect("fixed dtype");
            let length = (5 * bits).div_ceil(8) as usize;
            let mut data: Vec<u8> = (0..length).map(|n| (n * 47 + 128) as u8).collect();
            if dtype.id() == 9 {
                data = vec![0, 1, 1, 0, 1];
            }
            if matches!(dtype.id(), 27 | 28) {
                *data.last_mut().expect("five-element payload") &= 0x3f;
            }
            blob(&mut message, 9, &data);
        }
        let doc = read_tensor(&message, &[], &mut budget()).expect("every pinned raw dtype");
        assert_eq!(doc.dtype(), dtype);
        assert_eq!(doc.shape(), vec![5]);
        assert_eq!(doc.name(), Some("w"));
        if let Payload::Raw(data) = doc.payload() {
            let encoded = doc
                .fields()
                .iter()
                .find(|field| field.number() == 9)
                .expect("raw field");
            let WireValue::Bytes(original) = encoded.value() else {
                panic!("bytes");
            };
            assert_eq!(data.as_ptr(), original.as_ptr());
            assert_eq!(data, *original);
        } else {
            assert_eq!(
                doc.payload(),
                Payload::Typed {
                    field_number: 6,
                    slots: 5
                }
            );
        }
    }
    assert_eq!(ids, (1..=28).collect());
}

#[test]
fn every_typed_representation_retains_encoded_bits_without_allocating_weights() {
    for dtype in DTYPES {
        let mut message = header(dtype.id(), &[5]);
        let mut data = Vec::new();
        let mut slots = 5u64;
        if dtype.id() == 8 {
            for value in ["", "a", "😀", "b", "c"] {
                blob(&mut message, 6, value.as_bytes());
            }
        } else if matches!(dtype.typed_field(), 4 | 10) {
            if matches!(dtype.id(), 14 | 15) {
                slots *= 2;
            }
            for lane in 0..slots {
                if dtype.typed_field() == 4 {
                    data.extend_from_slice(
                        &(0x8000_0000u32.wrapping_add(lane as u32 * 12345)).to_le_bytes(),
                    );
                } else {
                    data.extend_from_slice(
                        &(0x3ff0_0000_0000_0001u64.wrapping_add(lane * 12345)).to_le_bytes(),
                    );
                }
            }
            blob(&mut message, dtype.typed_field(), &data);
        } else {
            if matches!(dtype.id(), 21..=23) {
                slots = 3;
            } else if matches!(dtype.id(), 25 | 26) {
                slots = 2;
            }
            let values: Vec<u64> = match dtype.id() {
                3 => vec![(-128i64) as u64, 127, (-1i64) as u64, 0, 1],
                5 => vec![(-32768i64) as u64, 32767, (-1i64) as u64, 0, 1],
                6 => vec![
                    (i64::from(i32::MIN)) as u64,
                    i32::MAX as u64,
                    (-1i64) as u64,
                    0,
                    1,
                ],
                7 => vec![i64::MIN as u64, i64::MAX as u64, (-1i64) as u64, 0, 1],
                13 => vec![u64::MAX, u64::MAX - 1, 0, 1, 2],
                9 => vec![0, 1, 0, 1, 1],
                27 | 28 => vec![0, 1, 31, 32, 63],
                _ => vec![128; slots as usize],
            };
            for value in values {
                varint(&mut data, value);
            }
            blob(&mut message, dtype.typed_field(), &data);
        }
        let doc = read_tensor(&message, &[], &mut budget()).expect("all typed source layouts");
        assert_eq!(
            doc.payload(),
            Payload::Typed {
                field_number: dtype.typed_field(),
                slots
            }
        );
        if dtype.id() != 8 {
            let field = doc
                .fields()
                .iter()
                .find(|field| field.number() == dtype.typed_field())
                .expect("typed field");
            assert_eq!(field.value(), &WireValue::Bytes(data.as_slice()));
        }
    }
    let mut unpacked = header(6, &[2]);
    scalar(&mut unpacked, 5, 1);
    scalar(&mut unpacked, 5, (-1i64) as u64);
    assert_eq!(
        read_tensor(&unpacked, &[], &mut budget())
            .expect("unpacked int32")
            .payload(),
        Payload::Typed {
            field_number: 5,
            slots: 2
        }
    );
    let mut fixed = header(1, &[]);
    varint(&mut fixed, 4 * 8 + 5);
    fixed.extend_from_slice(&0x7fc0_1234u32.to_le_bytes());
    let doc = read_tensor(&fixed, &[], &mut budget()).expect("unpacked fixed32 scalar");
    assert_eq!(
        doc.payload(),
        Payload::Typed {
            field_number: 4,
            slots: 1
        }
    );
}

#[test]
fn subbyte_scalar_zero_and_odd_counts_use_onnx_ceil_storage_not_safetensors_alignment() {
    for id in [21, 22, 23, 25, 26] {
        let mut message = header(id, &[]);
        blob(&mut message, 9, &[255]);
        let doc = read_tensor(&message, &[], &mut budget()).expect("subbyte scalar");
        assert!(doc.shape().is_empty());
        assert_eq!(doc.payload(), Payload::Raw(&[255]));
    }
    for id in 1..=28 {
        let message = header(id, &[3, 0, 999]);
        assert_eq!(
            read_tensor(&message, &[], &mut budget())
                .expect("empty tensor")
                .payload(),
            Payload::Typed {
                field_number: DTYPES[(id - 1) as usize].typed_field(),
                slots: 0
            }
        );
    }
    for data in [&[0x80, 0xff][..], &[0x80][..]] {
        let mut message = header(21, &[3]);
        blob(&mut message, 9, data);
        assert_eq!(
            read_tensor(&message, &[], &mut budget()).is_ok(),
            data.len() == 2
        );
    }
}

#[test]
fn external_artifacts_bind_exact_ranges_and_preserve_unverified_checksum_declaration() {
    let mut message = header(11, &[]);
    scalar(&mut message, 14, 1);
    entry(&mut message, 13, "location", "parts/w.bin");
    entry(&mut message, 13, "offset", "2");
    entry(&mut message, 13, "length", "8");
    entry(&mut message, 13, "checksum", "declared-not-verified");
    entry(&mut message, 16, "origin", "fixture");
    blob(&mut message, 100, b"opaque");
    let mut data = vec![255, 128];
    data.extend_from_slice(&0x3ff0_0000_0000_0001u64.to_le_bytes());
    data.push(0);
    let doc =
        read_tensor(&message, &[("parts/w.bin", &data)], &mut budget()).expect("supplied artifact");
    assert_eq!(
        doc.payload(),
        Payload::External {
            location: "parts/w.bin",
            offset: 2,
            length: 8,
            bytes: &data[2..10],
            declared_checksum: Some("declared-not-verified")
        }
    );
    assert_eq!(doc.metadata(), vec![("origin", "fixture")]);
    assert_eq!(doc.unknown_fields().len(), 1);
    let unresolved = read_tensor(&message, &[("other.bin", &data)], &mut budget()).unwrap();
    assert_eq!(unresolved.data_location(), Some(1));
    assert_eq!(
        unresolved.payload(),
        Payload::ExternalUnresolved {
            location: "parts/w.bin",
            offset: Some(2),
            length: Some(8),
            declared_checksum: Some("declared-not-verified"),
        }
    );
    assert!(read_tensor(&message, &[("parts/w.bin", &data[..9])], &mut budget()).is_err());
    assert!(
        read_tensor(
            &message,
            &[("parts/w.bin", &data), ("parts/w.bin", &data)],
            &mut budget()
        )
        .is_err()
    );
    let mut escaped = header(2, &[1]);
    scalar(&mut escaped, 14, 1);
    entry(&mut escaped, 13, "location", "../w.bin");
    assert_eq!(
        read_tensor(&escaped, &[], &mut budget()).unwrap_err(),
        OnnxError::InvalidArtifact
    );
}

#[test]
fn malformed_conflicting_counts_values_segments_and_dtype_fields_refuse() {
    for id in [0, 29, u32::MAX] {
        let message = header(id, &[0]);
        assert_eq!(
            read_tensor(&message, &[], &mut budget()).unwrap_err(),
            OnnxError::UnknownDtype
        );
    }
    let mut negative = header(2, &[u64::MAX]);
    blob(&mut negative, 9, &[]);
    assert_eq!(
        read_tensor(&negative, &[], &mut budget()).unwrap_err(),
        OnnxError::InvalidGeometry
    );
    let mut overflow = header(15, &[i64::MAX as u64, 3]);
    blob(&mut overflow, 9, &[]);
    assert_eq!(
        read_tensor(&overflow, &[], &mut budget()).unwrap_err(),
        OnnxError::Overflow
    );
    for (id, value) in [
        (2, 256),
        (3, 128),
        (4, 65536),
        (5, 32768),
        (9, 2),
        (10, 65536),
        (12, u64::from(u32::MAX) + 1),
        (17, 256),
        (21, 256),
    ] {
        let mut message = header(id, &[1]);
        scalar(&mut message, DTYPES[(id - 1) as usize].typed_field(), value);
        assert_eq!(
            read_tensor(&message, &[], &mut budget()).unwrap_err(),
            OnnxError::InvalidValue
        );
    }
    let mut mixed = header(6, &[1]);
    blob(&mut mixed, 9, &[0; 4]);
    scalar(&mut mixed, 5, 0);
    assert_eq!(
        read_tensor(&mixed, &[], &mut budget()).unwrap_err(),
        OnnxError::Conflict
    );
    let mut duplicate = header(1, &[0]);
    scalar(&mut duplicate, 2, 2);
    let last_scalar = read_tensor(&duplicate, &[], &mut budget()).unwrap();
    assert_eq!(last_scalar.dtype().id(), 2);
    assert_eq!(last_scalar.shape(), [0]);
    let mut segment = header(2, &[0]);
    blob(&mut segment, 3, &[]);
    assert_eq!(
        read_tensor(&segment, &[], &mut budget()).unwrap_err(),
        OnnxError::SegmentPending
    );
    let mut bool_data = header(9, &[1]);
    blob(&mut bool_data, 9, &[2]);
    assert_eq!(
        read_tensor(&bool_data, &[], &mut budget()).unwrap_err(),
        OnnxError::InvalidValue
    );
    for data in [&[255][..], &[0xef, 0xbb, 0xbf, 65][..], &[65, 0][..]] {
        let mut message = header(8, &[1]);
        blob(&mut message, 6, data);
        assert!(read_tensor(&message, &[], &mut budget()).is_err());
    }
}

#[test]
fn metadata_payload_and_aggregate_tensor_shape_validation_work_limits_are_independent() {
    let mut message = header(2, &[1024]);
    blob(&mut message, 9, &vec![255; 1024]);
    let mut bounded = OnnxBudget::new(
        OnnxLimits::default(),
        ProtoLimits {
            metadata_bytes: 32,
            payload_bytes: 1024,
            ..ProtoLimits::default()
        },
    )
    .expect("bounds");
    assert!(read_tensor(&message, &[], &mut bounded).is_ok());
    assert_eq!(bounded.wire.usage.payload_bytes, 1024);
    assert!(bounded.wire.usage.metadata_bytes < 32);
    let mut second = header(9, &[2]);
    blob(&mut second, 9, &[0, 1]);
    let mut aggregate = OnnxBudget::new(
        OnnxLimits {
            shape_elements: 1,
            ..OnnxLimits::default()
        },
        ProtoLimits::default(),
    )
    .expect("bounds");
    assert!(read_tensor(&second, &[], &mut aggregate).is_ok());
    assert_eq!(
        read_tensor(&second, &[], &mut aggregate).unwrap_err(),
        OnnxError::Limit("shape elements")
    );
    let mut aggregate = OnnxBudget::new(
        OnnxLimits {
            tensors: 1,
            ..OnnxLimits::default()
        },
        ProtoLimits::default(),
    )
    .expect("bounds");
    assert!(read_tensor(&second, &[], &mut aggregate).is_ok());
    assert_eq!(
        read_tensor(&second, &[], &mut aggregate).unwrap_err(),
        OnnxError::Limit("tensors")
    );
    let mut aggregate = OnnxBudget::new(
        OnnxLimits {
            validation_bytes: 3,
            ..OnnxLimits::default()
        },
        ProtoLimits::default(),
    )
    .expect("bounds");
    assert!(read_tensor(&second, &[], &mut aggregate).is_ok());
    assert_eq!(
        read_tensor(&second, &[], &mut aggregate).unwrap_err(),
        OnnxError::Limit("validation bytes")
    );
    let mut external = header(9, &[1]);
    scalar(&mut external, 14, 1);
    entry(&mut external, 13, "location", "b.bin");
    assert_eq!(
        read_tensor(&external, &[("b.bin", &[2])], &mut budget()).unwrap_err(),
        OnnxError::InvalidValue
    );
}

#[test]
fn catalogue_equals_independently_recorded_v1_23_1_tensorproto_schema_facts() {
    let expected: [(u32, &str, Option<u64>, u32); 28] = [
        (1, "FLOAT", Some(32), 4),
        (2, "UINT8", Some(8), 5),
        (3, "INT8", Some(8), 5),
        (4, "UINT16", Some(16), 5),
        (5, "INT16", Some(16), 5),
        (6, "INT32", Some(32), 5),
        (7, "INT64", Some(64), 7),
        (8, "STRING", None, 6),
        (9, "BOOL", Some(8), 5),
        (10, "FLOAT16", Some(16), 5),
        (11, "DOUBLE", Some(64), 10),
        (12, "UINT32", Some(32), 11),
        (13, "UINT64", Some(64), 11),
        (14, "COMPLEX64", Some(64), 4),
        (15, "COMPLEX128", Some(128), 10),
        (16, "BFLOAT16", Some(16), 5),
        (17, "FLOAT8E4M3FN", Some(8), 5),
        (18, "FLOAT8E4M3FNUZ", Some(8), 5),
        (19, "FLOAT8E5M2", Some(8), 5),
        (20, "FLOAT8E5M2FNUZ", Some(8), 5),
        (21, "UINT4", Some(4), 5),
        (22, "INT4", Some(4), 5),
        (23, "FLOAT4E2M1", Some(4), 5),
        (24, "FLOAT8E8M0", Some(8), 5),
        (25, "UINT2", Some(2), 5),
        (26, "INT2", Some(2), 5),
        (27, "FLOAT6E2M3", Some(6), 5),
        (28, "FLOAT6E3M2", Some(6), 5),
    ];
    let actual = DTYPES.map(|dtype| (dtype.id(), dtype.name(), dtype.bits(), dtype.typed_field()));
    assert_eq!(actual, expected);
    assert_eq!(
        actual.into_iter().map(|row| row.0).collect::<BTreeSet<_>>(),
        (1..=28).collect()
    );
}

#[test]
fn float6_literal_raw_cross_byte_vectors_and_zero_padding_are_exact() {
    let vectors: &[(&[u8], u64, u64)] = &[
        (&[0x3f], 1, 1),
        (&[0x81, 0x00], 2, 1),
        (&[0x81, 0x30, 0x00], 3, 1),
        (&[0x81, 0x30, 0x10], 4, 0),
        (&[0x81, 0x30, 0x10, 0x3f], 5, 1),
        (&[0x81, 0x30, 0x10, 0x85, 0x71, 0x20], 8, 0),
    ];
    for id in [27, 28] {
        for &(raw, elements, charged) in vectors {
            let mut message = header(id, &[elements]);
            blob(&mut message, 9, raw);
            let mut limits = budget();
            let parsed = read_tensor(&message, &[], &mut limits).unwrap();
            assert_eq!(parsed.payload(), Payload::Raw(raw));
            assert_eq!(limits.usage.validation_bytes, charged);
            let field = parsed
                .fields()
                .iter()
                .find(|field| field.number() == 9)
                .unwrap();
            let WireValue::Bytes(original) = field.value() else {
                panic!("raw bytes");
            };
            let Payload::Raw(actual) = parsed.payload() else {
                panic!("raw payload");
            };
            assert_eq!(actual.as_ptr(), original.as_ptr());
            let valid = (elements * 6 % 8) as u8;
            if valid != 0 {
                for bit in valid..8 {
                    let mut mutant = raw.to_vec();
                    *mutant.last_mut().unwrap() |= 1 << bit;
                    let mut message = header(id, &[elements]);
                    blob(&mut message, 9, &mutant);
                    assert_eq!(
                        read_tensor(&message, &[], &mut budget()).unwrap_err(),
                        OnnxError::InvalidValue
                    );
                }
            }
        }
    }
}

#[test]
fn float6_all_sixty_four_raw_codes_match_independent_contiguous_literal() {
    let raw = [
        0x40, 0x20, 0x0c, 0x44, 0x61, 0x1c, 0x48, 0xa2, 0x2c, 0x4c, 0xe3, 0x3c, 0x50, 0x24, 0x4d,
        0x54, 0x65, 0x5d, 0x58, 0xa6, 0x6d, 0x5c, 0xe7, 0x7d, 0x60, 0x28, 0x8e, 0x64, 0x69, 0x9e,
        0x68, 0xaa, 0xae, 0x6c, 0xeb, 0xbe, 0x70, 0x2c, 0xcf, 0x74, 0x6d, 0xdf, 0x78, 0xae, 0xef,
        0x7c, 0xef, 0xff,
    ];
    for id in [27, 28] {
        let mut message = header(id, &[2, 32]);
        blob(&mut message, 9, &raw);
        let parsed = read_tensor(&message, &[], &mut budget()).unwrap();
        assert_eq!(parsed.payload(), Payload::Raw(&raw));
        for code in 0..64_u16 {
            let bit = usize::from(code) * 6;
            let word =
                u16::from(raw[bit / 8]) | (u16::from(*raw.get(bit / 8 + 1).unwrap_or(&0)) << 8);
            assert_eq!((word >> (bit % 8)) & 63, code);
        }
    }
}

#[test]
fn float6_packed_unpacked_and_mixed_typed_slots_preserve_every_code() {
    for id in [27, 28] {
        for layout in 0..3 {
            let mut message = header(id, &[64]);
            let packed: Vec<u8> = (0..64).collect();
            if layout == 0 {
                blob(&mut message, 5, &packed);
            } else if layout == 1 {
                for value in 0..64 {
                    scalar(&mut message, 5, value);
                }
            } else {
                blob(&mut message, 5, &packed[..32]);
                for value in 32..64 {
                    scalar(&mut message, 5, value);
                }
            }
            let parsed = read_tensor(&message, &[], &mut budget()).unwrap();
            assert_eq!(
                parsed.payload(),
                Payload::Typed {
                    field_number: 5,
                    slots: 64
                }
            );
            assert_eq!(parsed.dtype().elements_per_slot(), 1);
            assert_eq!(
                parsed
                    .fields()
                    .iter()
                    .filter(|field| field.number() == 5)
                    .map(|field| field.value_slots().unwrap())
                    .sum::<u64>(),
                64
            );
        }
        let mut message = header(id, &[2]);
        blob(&mut message, 5, &[0x80, 0x00, 0xbf, 0x00]);
        let parsed = read_tensor(&message, &[], &mut budget()).unwrap();
        let field = parsed
            .fields()
            .iter()
            .find(|field| field.number() == 5)
            .unwrap();
        assert_eq!(field.value_raw(), &[0x80, 0x00, 0xbf, 0x00]);
        assert_eq!(
            parsed.payload(),
            Payload::Typed {
                field_number: 5,
                slots: 2
            }
        );
    }
}

#[test]
fn float6_typed_upper_bits_negative_codes_and_cardinality_refuse() {
    for id in [27, 28] {
        for value in [64, 255, u32::MAX as u64, u32::MAX as u64 + 1, u64::MAX] {
            for packed in [false, true] {
                let mut message = header(id, &[]);
                if packed {
                    let mut bytes = Vec::new();
                    varint(&mut bytes, value);
                    blob(&mut message, 5, &bytes);
                } else {
                    scalar(&mut message, 5, value);
                }
                assert_eq!(
                    read_tensor(&message, &[], &mut budget()).unwrap_err(),
                    OnnxError::InvalidValue
                );
            }
        }
        for slots in [0, 1, 3] {
            let mut message = header(id, &[2]);
            for _ in 0..slots {
                scalar(&mut message, 5, 63);
            }
            assert_eq!(
                read_tensor(&message, &[], &mut budget()).unwrap_err(),
                OnnxError::InvalidGeometry
            );
        }
        let mut wrong_field = header(id, &[]);
        scalar(&mut wrong_field, 7, 63);
        assert_eq!(
            read_tensor(&wrong_field, &[], &mut budget()).unwrap_err(),
            OnnxError::Conflict
        );
        let mut conflict = header(id, &[]);
        blob(&mut conflict, 9, &[63]);
        scalar(&mut conflict, 5, 63);
        assert_eq!(
            read_tensor(&conflict, &[], &mut budget()).unwrap_err(),
            OnnxError::Conflict
        );
    }
}

#[test]
fn float6_tail_read_is_admitted_once_and_aligned_empty_paths_read_no_tail() {
    for id in [27, 28] {
        for (shape, raw, required) in [
            (vec![], vec![63], 1),
            (vec![4], vec![0xff, 0xff, 0xff], 0),
            (vec![3, 0, 999], vec![], 0),
        ] {
            let mut message = header(id, &shape);
            blob(&mut message, 9, &raw);
            let mut exact = budget();
            exact.limits.validation_bytes = required;
            assert!(read_tensor(&message, &[], &mut exact).is_ok());
            assert_eq!(exact.usage.validation_bytes, required);
            if required != 0 {
                let mut short = budget();
                short.limits.validation_bytes = 0;
                assert_eq!(
                    read_tensor(&message, &[], &mut short).unwrap_err(),
                    OnnxError::Limit("validation bytes")
                );
                assert_eq!(short.usage.validation_bytes, 1);
                let mut overflow = budget();
                overflow.usage.validation_bytes = u64::MAX;
                assert_eq!(
                    read_tensor(&message, &[], &mut overflow).unwrap_err(),
                    OnnxError::Overflow
                );
                let mut malformed = header(id, &shape);
                blob(&mut malformed, 9, &[0xff]);
                let mut unadmitted = budget();
                unadmitted.limits.validation_bytes = 0;
                assert_eq!(
                    read_tensor(&malformed, &[], &mut unadmitted).unwrap_err(),
                    OnnxError::Limit("validation bytes")
                );
            }
        }
    }
}

#[test]
fn float6_external_ranges_use_same_packing_and_actual_byte_validation() {
    for id in [27, 28] {
        let mut message = header(id, &[3]);
        scalar(&mut message, 14, 1);
        entry(&mut message, 13, "location", "w.bin");
        entry(&mut message, 13, "offset", "1");
        entry(&mut message, 13, "length", "3");
        let bytes = [0xfe, 0x81, 0x30, 0x00, 0xfd];
        let parsed = read_tensor(&message, &[("w.bin", &bytes)], &mut budget()).unwrap();
        assert!(
            matches!(parsed.payload(), Payload::External { bytes: actual, offset: 1, length: 3, .. } if actual == &bytes[1..4])
        );
        let unresolved = read_tensor(&message, &[], &mut budget()).unwrap();
        assert!(matches!(
            unresolved.payload(),
            Payload::ExternalUnresolved {
                length: Some(3),
                ..
            }
        ));
        for bit in 2..8 {
            let mut mutant = bytes;
            mutant[3] |= 1 << bit;
            assert_eq!(
                read_tensor(&message, &[("w.bin", &mutant)], &mut budget()).unwrap_err(),
                OnnxError::InvalidValue
            );
        }
        assert_eq!(
            read_tensor(&message, &[("w.bin", &bytes[..3])], &mut budget()).unwrap_err(),
            OnnxError::InvalidGeometry
        );
        for length in [0, 1, 2, 4, 5] {
            let mut malformed = header(id, &[3]);
            blob(&mut malformed, 9, &vec![0; length]);
            assert_eq!(
                read_tensor(&malformed, &[], &mut budget()).unwrap_err(),
                OnnxError::InvalidGeometry
            );
        }
    }
}

#[test]
fn float6_complete_shape_accepts_late_zero_before_volume_multiplication() {
    for id in [27, 28] {
        let late = header(id, &[i64::MAX as u64, i64::MAX as u64, 0]);
        let parsed = read_tensor(&late, &[], &mut budget()).unwrap();
        assert_eq!(parsed.shape(), &[i64::MAX as u64, i64::MAX as u64, 0]);
        let early = header(id, &[0, i64::MAX as u64, i64::MAX as u64]);
        let parsed = read_tensor(&early, &[], &mut budget()).unwrap();
        assert_eq!(parsed.shape(), &[0, i64::MAX as u64, i64::MAX as u64]);
        assert_eq!(
            parsed.payload(),
            Payload::Typed {
                field_number: 5,
                slots: 0
            }
        );
    }
}

#[test]
fn float6_each_external_tail_case_matches_literal_raw_extent_and_charge() {
    let vectors: &[(&[u8], &[u64])] = &[
        (&[63], &[]),
        (&[], &[3, 0, 999]),
        (&[0x81, 0x00], &[2]),
        (&[0x81, 0x30, 0x00], &[3]),
        (&[0x81, 0x30, 0x10], &[4]),
        (&[0x81, 0x30, 0x10, 0x3f], &[5]),
        (&[0x81, 0x30, 0x10, 0x85, 0x71, 0x20], &[2, 4]),
    ];
    for id in [27, 28] {
        for &(raw, shape) in vectors {
            let mut backing = vec![0xfd];
            backing.extend_from_slice(raw);
            backing.push(0xfe);
            let mut message = header(id, shape);
            scalar(&mut message, 14, 1);
            entry(&mut message, 13, "location", "w.bin");
            entry(&mut message, 13, "offset", "1");
            entry(&mut message, 13, "length", &raw.len().to_string());
            let mut limits = budget();
            let parsed = read_tensor(&message, &[("w.bin", &backing)], &mut limits).unwrap();
            assert!(
                matches!(parsed.payload(), Payload::External { bytes, offset: 1, length, .. } if bytes == raw && length == raw.len() as u64)
            );
            let elements = shape.iter().product::<u64>();
            let tail_charge = u64::from(elements * 6 % 8 != 0);
            assert_eq!(limits.usage.validation_bytes, 5 + tail_charge);
        }
    }
}

#[test]
fn complete_empty_matrix_matches_independent_literal_bytes_and_all_dtype_geometry() {
    use sha2::{Digest, Sha256};
    let maximum = i64::MAX as u64;
    let widths = [
        Some(32u64),
        Some(8),
        Some(8),
        Some(16),
        Some(16),
        Some(32),
        Some(64),
        None,
        Some(8),
        Some(16),
        Some(64),
        Some(32),
        Some(64),
        Some(64),
        Some(128),
        Some(16),
        Some(8),
        Some(8),
        Some(8),
        Some(8),
        Some(4),
        Some(4),
        Some(4),
        Some(8),
        Some(2),
        Some(2),
        Some(6),
        Some(6),
    ];
    let mut shapes = Vec::new();
    for rank in 1..=4 {
        for zero in 0..rank {
            let mut shape = vec![maximum; rank];
            shape[zero] = 0;
            shapes.push(shape);
        }
    }
    shapes.push(vec![0, 0]);
    shapes.push(vec![maximum, 0, maximum, 0]);
    let mut full_rank = vec![maximum; 64];
    full_rank[63] = 0;
    shapes.push(full_rank);
    let mut digest = Sha256::new();
    let mut inputs = 0;
    for (index, width) in widths.into_iter().enumerate() {
        let dtype = (index + 1) as u32;
        for shape in &shapes {
            for framing in 0..3 {
                for raw in [false, true] {
                    if raw && width.is_none() {
                        continue;
                    }
                    let mut message = Vec::new();
                    if framing == 1 {
                        for &extent in shape {
                            scalar(&mut message, 1, extent);
                        }
                    } else {
                        let mut dims = Vec::new();
                        for (axis, &extent) in shape.iter().enumerate() {
                            if framing == 2 && axis == 0 {
                                scalar(&mut message, 1, extent);
                            } else {
                                varint(&mut dims, extent);
                            }
                        }
                        blob(&mut message, 1, &dims);
                    }
                    scalar(&mut message, 2, u64::from(dtype));
                    blob(&mut message, 8, b"w");
                    if raw {
                        blob(&mut message, 9, &[]);
                    }
                    digest.update((message.len() as u64).to_be_bytes());
                    digest.update(&message);
                    inputs += 1;
                    let mut limits = OnnxLimits {
                        rank: shape.len() as u64,
                        shape_elements: shape.len() as u64,
                        validation_bytes: 0,
                        ..OnnxLimits::default()
                    };
                    let mut admitted = OnnxBudget::new(limits, ProtoLimits::default()).unwrap();
                    let parsed = read_tensor(&message, &[], &mut admitted).unwrap();
                    assert_eq!(parsed.shape(), shape);
                    assert_eq!(parsed.dtype().id(), dtype);
                    assert_eq!(admitted.usage.shape_elements, shape.len() as u64);
                    assert_eq!(admitted.usage.validation_bytes, 0);
                    if raw {
                        assert_eq!(parsed.payload(), Payload::Raw(&[]));
                    } else {
                        assert_eq!(
                            parsed.payload(),
                            Payload::Typed {
                                field_number: parsed.dtype().typed_field(),
                                slots: 0
                            }
                        );
                    }
                    limits.shape_elements -= 1;
                    let mut short = OnnxBudget::new(limits, ProtoLimits::default()).unwrap();
                    assert_eq!(
                        read_tensor(&message, &[], &mut short).unwrap_err(),
                        OnnxError::Limit("shape elements")
                    );
                    assert_eq!(short.usage.shape_elements, shape.len() as u64 - 1);
                }
            }
        }
        for shape in [&[][..], &[1][..]] {
            let mut message = Vec::new();
            for &extent in shape {
                scalar(&mut message, 1, extent);
            }
            scalar(&mut message, 2, u64::from(dtype));
            blob(&mut message, 8, b"w");
            if let Some(width) = width {
                blob(&mut message, 9, &vec![0; width.div_ceil(8) as usize]);
            } else {
                blob(&mut message, 6, &[]);
            }
            digest.update((message.len() as u64).to_be_bytes());
            digest.update(&message);
            inputs += 1;
            let mut admitted = OnnxBudget::new(
                OnnxLimits {
                    rank: shape.len() as u64,
                    shape_elements: shape.len() as u64,
                    ..OnnxLimits::default()
                },
                ProtoLimits::default(),
            )
            .unwrap();
            let parsed = read_tensor(&message, &[], &mut admitted).unwrap();
            assert_eq!(parsed.shape(), shape);
            assert_eq!(admitted.usage.shape_elements, shape.len() as u64);
            if width.is_none() {
                assert_eq!(
                    parsed.payload(),
                    Payload::Typed {
                        field_number: 6,
                        slots: 1
                    }
                );
            }
        }
    }
    assert_eq!(inputs, 2201);
    assert_eq!(
        <[u8; 32]>::from(digest.finalize()),
        [
            204, 207, 219, 99, 232, 85, 142, 124, 90, 153, 248, 102, 215, 146, 65, 102, 5, 245,
            112, 239, 180, 177, 213, 71, 182, 40, 201, 167, 223, 224, 58, 31,
        ]
    );
}

#[test]
fn complete_shape_keeps_later_signed_dimensions_and_rank_admission_mandatory() {
    let maximum = i64::MAX as u64;
    for shape in [
        vec![0, 1u64 << 63],
        vec![0, u64::MAX],
        vec![maximum, maximum, 1u64 << 63],
        vec![maximum, maximum, 0, u64::MAX],
    ] {
        let mut admitted = budget();
        assert_eq!(
            read_tensor(&header(27, &shape), &[], &mut admitted).unwrap_err(),
            OnnxError::InvalidGeometry
        );
        assert_eq!(admitted.usage.shape_elements, shape.len() as u64 - 1);
    }
    for shape in [vec![maximum, maximum, 0], vec![0, maximum, maximum]] {
        let message = header(27, &shape);
        let mut limited = OnnxBudget::new(
            OnnxLimits {
                rank: 2,
                ..OnnxLimits::default()
            },
            ProtoLimits::default(),
        )
        .unwrap();
        assert_eq!(
            read_tensor(&message, &[], &mut limited).unwrap_err(),
            OnnxError::Limit("rank")
        );
        assert_eq!(limited.usage.shape_elements, 2);
    }
    let mut shape = vec![maximum; 65];
    shape[0] = 0;
    let mut limited = budget();
    assert_eq!(
        read_tensor(&header(27, &shape), &[], &mut limited).unwrap_err(),
        OnnxError::Limit("rank")
    );
    assert_eq!(limited.usage.shape_elements, 64);
}

#[test]
fn deferred_nonempty_product_follows_complete_field_visits_and_precedes_dtype_association() {
    let maximum = i64::MAX as u64;
    for shape in [&[maximum, maximum][..], &[maximum, maximum, 1][..]] {
        for dtype in [27, 29] {
            assert_eq!(
                read_tensor(&header(dtype, shape), &[], &mut budget()).unwrap_err(),
                OnnxError::Overflow
            );
        }
        let mut bad_typed = header(27, shape);
        scalar(&mut bad_typed, 5, 64);
        assert_eq!(
            read_tensor(&bad_typed, &[], &mut budget()).unwrap_err(),
            OnnxError::InvalidValue
        );
        let mut segment = header(27, shape);
        blob(&mut segment, 3, &[]);
        assert_eq!(
            read_tensor(&segment, &[], &mut budget()).unwrap_err(),
            OnnxError::Overflow
        );
        let mut invalid_text = header(27, shape);
        blob(&mut invalid_text, 12, &[255]);
        assert_eq!(
            read_tensor(&invalid_text, &[], &mut budget()).unwrap_err(),
            OnnxError::InvalidUtf8
        );
        let mut limited = OnnxBudget::new(
            OnnxLimits {
                shape_elements: 1,
                ..OnnxLimits::default()
            },
            ProtoLimits::default(),
        )
        .unwrap();
        assert_eq!(
            read_tensor(&header(27, shape), &[], &mut limited).unwrap_err(),
            OnnxError::Limit("shape elements")
        );
    }
    let missing = [
        0x0a, 18, 255, 255, 255, 255, 255, 255, 255, 255, 127, 255, 255, 255, 255, 255, 255, 255,
        255, 127,
    ];
    assert_eq!(
        read_tensor(&missing, &[], &mut budget()).unwrap_err(),
        OnnxError::Overflow
    );
    for malformed in [
        &[0x10, 0x1b, 0x08, 0, 0x08, 0x80][..],
        &[0x10, 0x1b, 0x08, 0, 0x0a, 1, 0x80][..],
    ] {
        assert_eq!(
            read_tensor(malformed, &[], &mut budget()).unwrap_err(),
            OnnxError::Wire(tenta_model_formats::onnx::ProtoError::Truncated)
        );
    }
}

#[test]
fn complete_empty_payloads_still_require_zero_extent_and_original_conflict_checks() {
    let shape = [i64::MAX as u64, i64::MAX as u64, 0];
    for dtype in [27, 28] {
        for (field, data, error) in [
            (9, vec![0], OnnxError::InvalidGeometry),
            (5, vec![0], OnnxError::InvalidGeometry),
            (5, vec![64], OnnxError::InvalidValue),
            (7, vec![0], OnnxError::Conflict),
        ] {
            let mut message = header(dtype, &shape);
            blob(&mut message, field, &data);
            assert_eq!(
                read_tensor(&message, &[], &mut budget()).unwrap_err(),
                error
            );
        }
        let mut conflict = header(dtype, &shape);
        blob(&mut conflict, 9, &[]);
        blob(&mut conflict, 5, &[]);
        assert_eq!(
            read_tensor(&conflict, &[], &mut budget()).unwrap_err(),
            OnnxError::Conflict
        );
    }
}

#[test]
fn complete_empty_external_ranges_keep_all_original_offset_and_length_checks() {
    let shape = [i64::MAX as u64, i64::MAX as u64, 0];
    let backing = [0xa5, 0xf0];
    for dtype in DTYPES.into_iter().filter(|dtype| dtype.id() != 8) {
        for offset in 0..=3 {
            let mut message = header(dtype.id(), &shape);
            scalar(&mut message, 14, 1);
            entry(&mut message, 13, "location", "w.bin");
            entry(&mut message, 13, "offset", &offset.to_string());
            entry(&mut message, 13, "length", "0");
            let mut admitted = budget();
            let result = read_tensor(&message, &[("w.bin", &backing)], &mut admitted);
            if offset <= 2 {
                let parsed = result.unwrap();
                assert_eq!(parsed.shape(), shape);
                assert!(
                    matches!(parsed.payload(), Payload::External { offset: actual, length: 0, bytes: [], .. } if actual == offset)
                );
                assert_eq!(admitted.usage.validation_bytes, 5);
            } else {
                assert_eq!(result.unwrap_err(), OnnxError::InvalidGeometry);
            }
            let parsed = read_tensor(&message, &[], &mut budget()).unwrap();
            assert!(
                matches!(parsed.payload(), Payload::ExternalUnresolved { offset: Some(actual), length: Some(0), .. } if actual == offset)
            );
        }
    }
    for (offset, length, expected) in [
        (0, 1, OnnxError::InvalidGeometry),
        (u64::MAX, 1, OnnxError::Overflow),
    ] {
        let mut message = header(27, &shape);
        scalar(&mut message, 14, 1);
        entry(&mut message, 13, "location", "w.bin");
        entry(&mut message, 13, "offset", &offset.to_string());
        entry(&mut message, 13, "length", &length.to_string());
        assert_eq!(
            read_tensor(&message, &[("w.bin", &backing)], &mut budget()).unwrap_err(),
            expected
        );
    }
    for (offset, accepted) in [(1, false), (2, true)] {
        let mut message = header(27, &shape);
        scalar(&mut message, 14, 1);
        entry(&mut message, 13, "location", "w.bin");
        entry(&mut message, 13, "offset", &offset.to_string());
        let result = read_tensor(&message, &[("w.bin", &backing)], &mut budget());
        if accepted {
            assert!(matches!(
                result.unwrap().payload(),
                Payload::External { length: 0, .. }
            ));
        } else {
            assert_eq!(result.unwrap_err(), OnnxError::InvalidGeometry);
        }
    }
}

#[test]
fn complete_shape_wire_value_caps_charge_every_dimension_before_deferred_product() {
    let maximum = i64::MAX as u64;
    for shape in [
        [maximum, maximum, 0],
        [0, maximum, maximum],
        [maximum, 0, maximum],
        [maximum, maximum, 1],
    ] {
        for packed in [true, false] {
            let message = if packed {
                header(27, &shape)
            } else {
                let mut message = Vec::new();
                for extent in shape {
                    scalar(&mut message, 1, extent);
                }
                scalar(&mut message, 2, 27);
                blob(&mut message, 8, b"w");
                message
            };
            let mut exact = OnnxBudget::new(
                OnnxLimits::default(),
                ProtoLimits {
                    values: 3,
                    ..ProtoLimits::default()
                },
            )
            .unwrap();
            let parsed = read_tensor(&message, &[], &mut exact);
            if shape.contains(&0) {
                assert_eq!(parsed.unwrap().shape(), shape);
            } else {
                assert_eq!(parsed.unwrap_err(), OnnxError::Overflow);
            }
            assert_eq!(exact.wire.usage.values, 3);
            assert_eq!(exact.usage.shape_elements, 3);
            let mut short = OnnxBudget::new(
                OnnxLimits::default(),
                ProtoLimits {
                    values: 2,
                    ..ProtoLimits::default()
                },
            )
            .unwrap();
            assert_eq!(
                read_tensor(&message, &[], &mut short).unwrap_err(),
                OnnxError::Wire(tenta_model_formats::onnx::ProtoError::Limit("values"))
            );
            assert_eq!(short.wire.usage.values, 3);
            assert_eq!(short.usage.shape_elements, 2);
        }
    }
    let mut message = header(27, &[maximum, maximum]);
    blob(&mut message, 9, &[0]);
    let mut zero_payload = OnnxBudget::new(
        OnnxLimits::default(),
        ProtoLimits {
            payload_bytes: 0,
            ..ProtoLimits::default()
        },
    )
    .unwrap();
    assert_eq!(
        read_tensor(&message, &[], &mut zero_payload).unwrap_err(),
        OnnxError::Wire(tenta_model_formats::onnx::ProtoError::Limit(
            "payload bytes"
        ))
    );
    assert_eq!(zero_payload.wire.usage.payload_bytes, 1);
}

#[test]
fn published_dtype_ir_policy_matches_the_independent_392_cell_table() {
    let minimum = [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 9, 9, 9, 9, 10, 10, 11, 12, 13, 13, 14, 14,
    ];
    let mut allowed = 0;
    for (dtype, minimum) in DTYPES.into_iter().zip(minimum) {
        for ir in 1..=14 {
            assert_eq!(
                dtype.supports_ir(ir),
                ir >= minimum,
                "{} IR{ir}",
                dtype.name()
            );
            allowed += usize::from(dtype.supports_ir(ir));
        }
        for ir in [0, 15, u64::MAX] {
            assert!(!dtype.supports_ir(ir));
        }
    }
    assert_eq!(allowed, 268);
}
