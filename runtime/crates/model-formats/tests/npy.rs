// =============================================================================
// File: npy.rs
// Description: Actual NPY version/type/order byte fixtures and hostile literal/geometry boundaries.
// Example: cargo test --test npy
// =============================================================================

use tenta_model_formats::npy::NpyEndian;
use tenta_model_formats::npy::{
    ByteOrder, Error, MlxNumericDtype, MlxSourceProfile, NpyLimits, StoredKind, read_npy,
};

fn file(version: u8, header: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut bytes = b"\x93NUMPY".to_vec();
    bytes.extend_from_slice(&[version, 0]);
    if version == 1 {
        bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
    } else {
        bytes.extend_from_slice(&(header.len() as u32).to_le_bytes());
    }
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(payload);
    bytes
}
fn tensor(version: u8, dtype: &str, shape: &str, fortran: bool, payload: &[u8]) -> Vec<u8> {
    let header = format!(
        "{{'shape': {shape}, 'descr': '{dtype}', 'fortran_order': {}}}\n",
        if fortran { "True" } else { "False" }
    );
    file(version, header.as_bytes(), payload)
}
const TYPES: [(&str, u64, MlxNumericDtype); 14] = [
    ("b1", 1, MlxNumericDtype::Bool),
    ("i1", 1, MlxNumericDtype::Int8),
    ("i2", 2, MlxNumericDtype::Int16),
    ("i4", 4, MlxNumericDtype::Int32),
    ("i8", 8, MlxNumericDtype::Int64),
    ("u1", 1, MlxNumericDtype::Uint8),
    ("u2", 2, MlxNumericDtype::Uint16),
    ("u4", 4, MlxNumericDtype::Uint32),
    ("u8", 8, MlxNumericDtype::Uint64),
    ("f2", 2, MlxNumericDtype::Float16),
    ("f4", 4, MlxNumericDtype::Float32),
    ("f8", 8, MlxNumericDtype::Float64),
    ("V2", 2, MlxNumericDtype::Bfloat16),
    ("c8", 8, MlxNumericDtype::Complex64),
];

#[test]
fn every_mlx_primitive_version_and_declared_order_preserves_source_bytes() {
    for version in 1..=3 {
        for (descriptor, width, expected) in TYPES {
            for (endian, fortran) in [("<", false), (">", true)] {
                let payload: Vec<u8> = (0..6 * width).map(|n| (n * 47 + 128) as u8).collect();
                let bytes = tensor(
                    version,
                    &format!("{endian}{descriptor}"),
                    "(2, 3)",
                    fortran,
                    &payload,
                );
                let doc = read_npy(&bytes, NpyLimits::default(), None)
                    .expect("all primitive source frames");
                assert_eq!(doc.dtype().item_bytes, width);
                assert_eq!(
                    doc.dtype().mlx_numeric_dtype(MlxSourceProfile::V0_31_0),
                    Ok(expected)
                );
                assert_eq!(
                    doc.dtype().order,
                    if endian == "<" {
                        ByteOrder::Little
                    } else {
                        ByteOrder::Big
                    }
                );
                assert_eq!(
                    doc.byte_strides(),
                    if fortran {
                        vec![width, 2 * width]
                    } else {
                        vec![3 * width, width]
                    }
                );
                assert_eq!(doc.payload(), payload);
                assert_eq!(
                    doc.payload().as_ptr(),
                    bytes
                        .get(
                            bytes
                                .len()
                                .checked_sub(payload.len())
                                .expect("literal payload offset")..
                        )
                        .expect("literal payload range")
                        .as_ptr()
                );
            }
        }
    }
}

#[test]
fn mlx_void2_requires_explicit_profile_and_generic_opaque_strings_stay_distinct() {
    for spelling in ["|V2", "<V2", ">V2"] {
        let bytes = tensor(1, spelling, "(1,)", false, &[0x81, 0xff]);
        let doc = read_npy(&bytes, NpyLimits::default(), None).expect("opaque source");
        assert_eq!(doc.dtype().kind, StoredKind::Void);
        assert_eq!(
            doc.dtype().mlx_numeric_dtype(MlxSourceProfile::V0_31_0),
            Ok(MlxNumericDtype::Bfloat16)
        );
    }
    for (spelling, width, kind) in [
        ("|V3", 3, StoredKind::Void),
        ("|S3", 3, StoredKind::ByteString),
        ("<U3", 12, StoredKind::Unicode),
    ] {
        let bytes = tensor(3, spelling, "(1,)", false, &vec![0; width]);
        let doc = read_npy(&bytes, NpyLimits::default(), None).expect("known source storage");
        assert_eq!(doc.dtype().kind, kind);
        assert_eq!(
            doc.dtype().mlx_numeric_dtype(MlxSourceProfile::V0_31_0),
            Err(Error::UnsupportedMlxDtype)
        );
    }
    let bytes = tensor(1, "=i8", "()", false, &i64::MIN.to_le_bytes());
    assert_eq!(
        read_npy(&bytes, NpyLimits::default(), None),
        Err(Error::MissingProducerEndian)
    );
    assert_eq!(
        read_npy(&bytes, NpyLimits::default(), Some(NpyEndian::Big))
            .expect("explicit producer")
            .dtype()
            .order,
        ByteOrder::Native(NpyEndian::Big)
    );
}

#[test]
fn scalar_zero_empty_types_and_complex_wide_bits_are_not_narrowed() {
    for (dtype, payload) in [
        ("<i8", i64::MIN.to_le_bytes()),
        ("<f8", 0x3ff0_0000_0000_0001u64.to_le_bytes()),
        ("<c8", 0x8000_0000_7fc0_1234u64.to_le_bytes()),
    ] {
        let bytes = tensor(2, dtype, "()", false, &payload);
        let doc = read_npy(&bytes, NpyLimits::default(), None).expect("scalar");
        assert!(doc.shape().is_empty());
        assert!(doc.byte_strides().is_empty());
        assert_eq!(doc.payload(), payload);
    }
    let bytes = tensor(3, "<f4", "(3, 0, 999)", true, &[]);
    let doc = read_npy(&bytes, NpyLimits::default(), None).expect("zero extent");
    assert_eq!(doc.byte_strides(), vec![4, 12, 12]);
    let bytes = tensor(1, "|V0", "(4,)", false, &[]);
    assert_eq!(
        read_npy(&bytes, NpyLimits::default(), None)
            .expect("empty opaque")
            .dtype()
            .item_bytes,
        0
    );
}

#[test]
fn literal_dictionary_order_escaping_and_header_encodings_are_bounded() {
    for version in 1..=3 {
        let header = br#" {"fortran_order":False, 'shape':(2,), 'descr':'\x3c\u0069\U00000031',}  
"#;
        let bytes = file(version, header, &[1, 255]);
        assert!(read_npy(&bytes, NpyLimits::default(), None).is_ok());
    }
    let latin1 = b"{'descr':'<i1', 'shape':(0,), 'fortran_order':False, '\xe9':False}";
    assert_eq!(
        read_npy(&file(1, latin1, &[]), NpyLimits::default(), None),
        Err(Error::Schema)
    );
    assert_eq!(
        read_npy(&file(3, latin1, &[]), NpyLimits::default(), None),
        Err(Error::InvalidUtf8)
    );
    let utf8 = "{'descr':'<i1', 'shape':(0,), 'fortran_order':False, '😀':False}";
    assert_eq!(
        read_npy(&file(3, utf8.as_bytes(), &[]), NpyLimits::default(), None),
        Err(Error::Schema)
    );
    for bad in [
        "{'descr':'<i1','descr':'<i1','shape':(0,),'fortran_order':False}",
        "{'descr':'<i1','shape':(1),'fortran_order':False}",
        "{'descr':'<i1','shape':[0],'fortran_order':False}",
        "{'descr':'<i1','shape':(-1,),'fortran_order':False}",
        "{'descr':'<i1','shape':(1e0,),'fortran_order':False}",
        "{'descr':__import__('os'),'shape':(0,),'fortran_order':False}",
    ] {
        assert!(read_npy(&file(1, bad.as_bytes(), &[]), NpyLimits::default(), None).is_err());
    }
}

#[test]
fn object_structured_future_truncation_overflow_and_policy_limits_refuse() {
    assert_eq!(
        read_npy(
            &tensor(1, "|O8", "(1,)", false, &[]),
            NpyLimits::default(),
            None
        ),
        Err(Error::ObjectPickle)
    );
    let structured = b"{'descr':[('field','<i4')], 'shape':(0,), 'fortran_order':False}";
    assert_eq!(
        read_npy(&file(1, structured, &[]), NpyLimits::default(), None),
        Err(Error::UnsupportedStructured)
    );
    let bytes = tensor(3, "<f4", "(2,3)", false, &[0; 24]);
    for cut in 0..bytes.len() {
        assert!(
            read_npy(
                bytes.get(..cut).expect("literal truncated extent"),
                NpyLimits::default(),
                None
            )
            .is_err()
        );
    }
    let mut future = bytes.clone();
    *future.get_mut(7).expect("literal version minor") = 1;
    assert_eq!(
        read_npy(&future, NpyLimits::default(), None),
        Err(Error::Version)
    );
    for (shape, payload) in [
        ("(18446744073709551615,2)", vec![]),
        ("(1,)", vec![]),
        ("(0,)", vec![1]),
    ] {
        assert!(
            read_npy(
                &tensor(2, "<i8", shape, false, &payload),
                NpyLimits::default(),
                None
            )
            .is_err()
        );
    }
    for limits in [
        NpyLimits {
            header_bytes: 1,
            ..NpyLimits::default()
        },
        NpyLimits {
            values: 1,
            ..NpyLimits::default()
        },
        NpyLimits {
            rank: 1,
            ..NpyLimits::default()
        },
        NpyLimits {
            shape_elements: 1,
            ..NpyLimits::default()
        },
        NpyLimits {
            depth: 1,
            ..NpyLimits::default()
        },
        NpyLimits {
            token_bytes: 16,
            string_bytes: 16,
            ..NpyLimits::default()
        },
        NpyLimits {
            depth: 65,
            ..NpyLimits::default()
        },
    ] {
        assert!(read_npy(&bytes, limits, None).is_err());
    }
}
