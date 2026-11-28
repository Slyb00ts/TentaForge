// =============================================================================
// File: protobuf.rs
// Description: Authentic wire varints, fixed values, borrowed payloads and bounded legal group fixtures.
// Example: cargo test --test protobuf
// =============================================================================

use super::{ProtoBudget, ProtoError, ProtoLimits, WireValue, read_message, read_varint};

#[test]
fn every_wire_class_and_legal_groups_preserve_raw_bytes() {
    let bytes = [
        8, 0x81, 0, 17, 1, 2, 3, 4, 5, 6, 7, 8, 26, 3, 255, 0, 128, 35, 40, 9, 36, 53, 1, 2, 3, 4,
    ];
    let mut budget = ProtoBudget::new(ProtoLimits::default()).expect("policy");
    let fields = read_message([bytes.as_slice()], &mut budget, 0).expect("wire");
    assert_eq!(fields.len(), 5);
    assert_eq!(fields[0].value, WireValue::Varint(1));
    assert_eq!(fields[0].raw, &bytes[..3]);
    assert_eq!(fields[1].value, WireValue::Fixed64(&bytes[4..12]));
    assert_eq!(fields[2].value, WireValue::Bytes(&bytes[14..17]));
    let WireValue::Group(group) = &fields[3].value else {
        panic!("group");
    };
    assert_eq!(group[0].number, 5);
    assert_eq!(group[0].value, WireValue::Varint(9));
    assert_eq!(fields[3].raw, &bytes[17..21]);
    assert_eq!(budget.usage.fields, 7);
}

#[test]
fn varint_extremes_truncations_overflow_invalid_tags_and_wires_refuse() {
    let mut maximum = vec![255; 9];
    maximum.push(1);
    assert_eq!(read_varint(&maximum, &mut 0), Ok(u64::MAX));
    let mut negative = vec![255; 9];
    negative.push(127);
    assert_eq!(read_varint(&negative, &mut 0), Err(ProtoError::Overflow));
    for bytes in [vec![128; 10], vec![128], vec![]] {
        assert!(read_varint(&bytes, &mut 0).is_err());
    }
    for bytes in [
        vec![0],
        vec![14],
        vec![15],
        vec![12],
        vec![35, 44],
        vec![35],
        vec![10, 3, 1],
        vec![9, 1],
        vec![13, 1],
    ] {
        assert!(
            read_message(
                [bytes.as_slice()],
                &mut ProtoBudget::new(ProtoLimits::default()).expect("policy"),
                0
            )
            .is_err(),
            "bytes={bytes:?}"
        );
    }
    assert!(
        read_message(
            [&[0x80, 0x80, 0x80, 0x80, 0x10, 0][..]],
            &mut ProtoBudget::new(ProtoLimits::default()).expect("policy"),
            0
        )
        .is_err()
    );
}

#[test]
fn metadata_and_payload_geometry_are_separate_and_group_depth_is_bounded() {
    let mut bytes = vec![10, 128, 8];
    bytes.resize(1027, 255);
    let limits = ProtoLimits {
        metadata_bytes: 3,
        payload_bytes: 1024,
        source_bytes: 1027,
        ..ProtoLimits::default()
    };
    let mut budget = ProtoBudget::new(limits).expect("policy");
    let fields = read_message([bytes.as_slice()], &mut budget, 0)
        .expect("large borrowed LEN is not metadata");
    assert_eq!(budget.usage.metadata_bytes, 3);
    assert_eq!(budget.usage.payload_bytes, 0);
    let WireValue::Bytes(data) = fields[0].value else {
        panic!("bytes");
    };
    assert_eq!(data.as_ptr(), bytes[3..].as_ptr());
    budget.payload(data.len() as u64).expect("declared payload");
    assert!(budget.payload(1).is_err());
    for limits in [
        ProtoLimits {
            metadata_bytes: 2,
            ..limits
        },
        ProtoLimits {
            source_bytes: 1026,
            ..limits
        },
        ProtoLimits {
            fields: 0,
            ..limits
        },
    ] {
        assert!(
            read_message(
                [bytes.as_slice()],
                &mut ProtoBudget::new(limits).expect("policy"),
                0
            )
            .is_err()
        );
    }
    let groups = [11, 11, 11, 12, 12, 12];
    let limits = ProtoLimits {
        depth: 3,
        ..ProtoLimits::default()
    };
    assert_eq!(
        read_message(
            [groups.as_slice()],
            &mut ProtoBudget::new(limits).expect("policy"),
            0
        ),
        Err(ProtoError::Depth)
    );
    assert!(
        read_message(
            [groups.as_slice()],
            &mut ProtoBudget::new(ProtoLimits { depth: 4, ..limits }).expect("policy"),
            0
        )
        .is_ok()
    );
}

#[test]
fn separate_message_spans_preserve_borrowed_order_and_refuse_cross_span_fields() {
    let first = [8, 1, 18, 2, 255, 0];
    let second = [8, 2, 29, 1, 2, 3, 4];
    let mut budget = ProtoBudget::new(ProtoLimits::default()).unwrap();
    let fields = read_message([first.as_slice(), &[], second.as_slice()], &mut budget, 0).unwrap();
    assert_eq!(fields.len(), 4);
    assert_eq!(fields[0].value, WireValue::Varint(1));
    assert_eq!(fields[1].value, WireValue::Bytes(&first[4..]));
    assert_eq!(fields[2].value, WireValue::Varint(2));
    assert_eq!(fields[3].value, WireValue::Fixed32(&second[3..]));
    assert_eq!(fields[1].raw.as_ptr(), first[2..].as_ptr());
    assert_eq!(fields[2].raw.as_ptr(), second.as_ptr());
    assert_eq!(budget.usage.spans, 3);
    let incomplete = [8, 128];
    let continuation = [1];
    assert_eq!(
        read_message(
            [incomplete.as_slice(), continuation.as_slice()],
            &mut ProtoBudget::new(ProtoLimits::default()).unwrap(),
            0
        )
        .unwrap_err(),
        ProtoError::Truncated
    );
    let fixed = [13, 1, 2];
    assert_eq!(
        read_message(
            [fixed.as_slice(), &[3, 4]],
            &mut ProtoBudget::new(ProtoLimits::default()).unwrap(),
            0
        )
        .unwrap_err(),
        ProtoError::Truncated
    );
    let mut budget = ProtoBudget::new(ProtoLimits {
        spans: 2,
        ..ProtoLimits::default()
    })
    .unwrap();
    assert_eq!(
        read_message([&[][..]; 3], &mut budget, 0).unwrap_err(),
        ProtoError::Limit("message spans")
    );
    assert_eq!(budget.usage.spans, 2);
    let mut budget = ProtoBudget::new(ProtoLimits {
        source_bytes: 2,
        ..ProtoLimits::default()
    })
    .unwrap();
    assert_eq!(
        read_message([&[8, 1][..], &[8, 2][..]], &mut budget, 0).unwrap_err(),
        ProtoError::Limit("source bytes")
    );
    assert_eq!(budget.usage.fields, 1);
    let mut budget = ProtoBudget::new(ProtoLimits {
        fields: 1,
        ..ProtoLimits::default()
    })
    .unwrap();
    assert_eq!(
        read_message([&[8, 1][..], &[8, 2][..]], &mut budget, 0).unwrap_err(),
        ProtoError::Limit("fields")
    );
}
