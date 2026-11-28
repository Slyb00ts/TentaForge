// =============================================================================
// File: safetensors_index.rs
// Description: Literal indexed-source association and shared grammar budget tests.
// Example: cargo test -p tenta-model-formats --test safetensors_index
// =============================================================================

use tenta_model_formats::{
    JsonValue, SafetensorsCollectionLimits, SafetensorsError, read_indexed_files, read_indexed_set,
};

const A: &[u8] = include_bytes!("fixtures/safetensors-index-source/a.st");
const B: &[u8] = include_bytes!("fixtures/safetensors-index-source/b.st");
const TWO: &[u8] = include_bytes!("fixtures/safetensors-index-source/two.index.json");

#[test]
fn actual_members_share_one_budget_and_total_size_remains_a_hint() {
    let set = read_indexed_set(
        "model.index.json",
        TWO,
        &[("b.st", B), ("a.st", A)],
        SafetensorsCollectionLimits::default(),
    )
    .expect("literal source set");
    let usage = set.usage();
    assert_eq!(usage.member_files, 2);
    assert_eq!(usage.artifact_bytes, 203);
    assert_eq!(usage.header_bytes, 179);
    assert_eq!(usage.locator_bytes, 24);
    assert_eq!(usage.tensors, 2);
    assert_eq!(usage.shape_axes, 2);
    assert_eq!(usage.metadata_entries, 1);
    assert_eq!(usage.json_values, 22);
    assert_eq!(usage.decoded_string_bytes, 90);
    assert_eq!(usage.raw_number_bytes, 8);
    assert_eq!(
        set.metadata()
            .and_then(|rows| rows.first())
            .map(|(_, value)| value.as_unsigned()),
        Some(Ok(Some(99)))
    );
    let overridden = read_indexed_set(
        "model.index.json",
        include_bytes!("fixtures/safetensors-index-source/override.index.json"),
        &[("a.st", A), ("b.st", B)],
        SafetensorsCollectionLimits::default(),
    )
    .expect("producer override is source metadata");
    assert_eq!(
        overridden
            .metadata()
            .and_then(|rows| rows.first())
            .map(|(_, value)| value),
        Some(&JsonValue::Text("overridden".into()))
    );
}

/// **Members read from files answer what the same bytes in memory answer**: the one association
/// rule, the same bindings and usage, and the same refusal of a member the index does not bind.
#[test]
fn member_files_are_associated_by_the_same_rule_as_member_bytes() {
    let directory = std::env::temp_dir().join(format!("tenta-index-files-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("a scratch directory");
    let (a, b) = (directory.join("a.st"), directory.join("b.st"));
    std::fs::write(&a, A).expect("member a");
    std::fs::write(&b, B).expect("member b");
    let limits = SafetensorsCollectionLimits::default();
    let files = read_indexed_files(
        "model.index.json",
        TWO,
        &[("b.st", b.as_path()), ("a.st", a.as_path())],
        limits,
    )
    .expect("the same set from files");
    let bytes = read_indexed_set("model.index.json", TWO, &[("b.st", B), ("a.st", A)], limits)
        .expect("the set from bytes");
    assert_eq!(files.bindings(), bytes.bindings());
    assert_eq!(files.usage(), bytes.usage());
    assert_eq!(files.index_sha256(), bytes.index_sha256());
    let names: Vec<&str> = files
        .members()
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(names, ["b.st", "a.st"]);
    for ((_, from_file), member) in files.members().iter().zip(bytes.members()) {
        assert_eq!(from_file.tensors(), member.document().tensors());
    }
    // the two files under each other's names: every tensor is in the wrong member
    let swapped = read_indexed_files(
        "model.index.json",
        TWO,
        &[("a.st", b.as_path()), ("b.st", a.as_path())],
        limits,
    );
    assert!(
        matches!(swapped, Err(SafetensorsError::InvalidAssociation(reason)) if reason == "wrong member"),
        "{swapped:?}"
    );
    std::fs::remove_dir_all(&directory).expect("scratch removed");
}

#[test]
fn aggregate_json_limit_fails_across_individually_small_documents() {
    let limits = SafetensorsCollectionLimits {
        json_values: 21,
        ..SafetensorsCollectionLimits::default()
    };
    assert!(matches!(
        read_indexed_set("model.index.json", TWO, &[("a.st", A), ("b.st", B)], limits),
        Err(SafetensorsError::LimitExceeded {
            name: "json_values",
            value: 22,
            limit: 21
        })
    ));
    let limits = SafetensorsCollectionLimits {
        decoded_string_bytes: 89,
        ..SafetensorsCollectionLimits::default()
    };
    assert!(matches!(
        read_indexed_set("model.index.json", TWO, &[("a.st", A), ("b.st", B)], limits),
        Err(SafetensorsError::LimitExceeded {
            name: "decoded_string_bytes",
            value: 90,
            limit: 89
        })
    ));
}

#[test]
fn filesystem_locator_collisions_are_association_errors() {
    for (members, reason) in [
        (vec![("model.index.json", A)], "equal index/member locator"),
        (vec![("a", A), ("a/b", B)], "file/ancestor collision"),
        (
            vec![("a", A), ("a-", B), ("a/b", B)],
            "file/ancestor collision",
        ),
        (vec![("a.st", A), ("a.st", B)], "duplicate locator"),
    ] {
        assert!(
            matches!(read_indexed_set("model.index.json", TWO, &members, SafetensorsCollectionLimits::default()), Err(SafetensorsError::InvalidAssociation(actual)) if actual == reason)
        );
    }
    let empty = read_indexed_set(
        "model.index.json",
        include_bytes!("fixtures/safetensors-index-source/empty.index.json"),
        &[],
        SafetensorsCollectionLimits::default(),
    )
    .expect("empty map is legal source grammar");
    assert!(empty.members().is_empty());
    assert!(empty.metadata().is_none());
}

#[test]
fn map_and_actual_member_names_are_bidirectional() {
    for (index, members, reason) in [
        (
            b"{\"weight_map\":{\"x\":\"foreign.st\"}}".as_slice(),
            vec![("a.st", A)],
            "missing member",
        ),
        (
            b"{\"weight_map\":{\"x\":\"a.st\"}}".as_slice(),
            vec![("a.st", A), ("b.st", B)],
            "unreferenced member",
        ),
        (
            b"{\"weight_map\":{\"z\":\"a.st\"}}".as_slice(),
            vec![("a.st", A)],
            "missing map entry",
        ),
        (
            b"{\"weight_map\":{\"x\":\"b.st\",\"y\":\"a.st\"}}".as_slice(),
            vec![("a.st", A), ("b.st", B)],
            "wrong member",
        ),
        (
            b"{\"weight_map\":{\"x\":\"a.st\",\"z\":\"b.st\"}}".as_slice(),
            vec![("a.st", A), ("b.st", A)],
            "duplicate tensor",
        ),
    ] {
        assert!(
            matches!(read_indexed_set("model.index.json", index, &members, SafetensorsCollectionLimits::default()), Err(SafetensorsError::InvalidAssociation(actual)) if actual == reason)
        );
    }
}

#[test]
fn segment_prefixes_and_present_empty_metadata_are_distinct_legal_facts() {
    let index = b"{\"metadata\":{},\"weight_map\":{\"x\":\"a\",\"y\":\"ab\"}}";
    let set = read_indexed_set(
        "model.index.json",
        index,
        &[("a", A), ("ab", B)],
        SafetensorsCollectionLimits::default(),
    )
    .expect("different path segments");
    assert_eq!(set.metadata(), Some([].as_slice()));
    assert_eq!(set.members().len(), 2);
}

#[test]
fn aggregate_extents_and_semantic_counts_refuse_the_first_overrun() {
    for (limits, expected_name, expected_value, expected_limit) in [
        (
            SafetensorsCollectionLimits {
                artifact_bytes: 202,
                ..SafetensorsCollectionLimits::default()
            },
            "artifact_bytes",
            203,
            202,
        ),
        (
            SafetensorsCollectionLimits {
                header_bytes: 178,
                ..SafetensorsCollectionLimits::default()
            },
            "header_bytes",
            179,
            178,
        ),
        (
            SafetensorsCollectionLimits {
                tensors: 1,
                ..SafetensorsCollectionLimits::default()
            },
            "tensors",
            2,
            1,
        ),
        (
            SafetensorsCollectionLimits {
                shape_axes: 1,
                ..SafetensorsCollectionLimits::default()
            },
            "shape_axes",
            2,
            1,
        ),
    ] {
        assert!(
            matches!(read_indexed_set("model.index.json", TWO, &[("a.st", A), ("b.st", B)], limits), Err(SafetensorsError::LimitExceeded { name, value, limit }) if name == expected_name && value == expected_value && limit == expected_limit)
        );
    }
}

#[test]
fn recursive_source_metadata_retains_exact_numbers_bool_null_and_order() {
    let set = read_indexed_set(
        "model.index.json",
        include_bytes!("fixtures/json-source/recursive.json"),
        &[],
        SafetensorsCollectionLimits::default(),
    )
    .expect("legal recursive metadata with empty source map");
    let rows = set.metadata().expect("present recursive metadata");
    assert_eq!(rows.first().map(|(name, _)| name.as_str()), Some("x"));
    let nested = rows
        .first()
        .and_then(|(_, v)| v.as_array())
        .expect("source array");
    assert_eq!(nested.first(), Some(&JsonValue::Bool(true)));
    assert_eq!(nested.get(1), Some(&JsonValue::Null));
    let number = rows.get(1).map(|(_, v)| v).expect("source total_size");
    let JsonValue::Number(number) = number else {
        panic!("expected raw source number");
    };
    assert_eq!(number.lexeme(), "1e0");
    assert_eq!(set.usage().json_values, 9);
    assert_eq!(set.usage().raw_number_bytes, 5);
}

#[test]
fn numeric_byte_budget_is_shared_across_actual_member_headers() {
    let limits = SafetensorsCollectionLimits {
        raw_number_bytes: 7,
        ..SafetensorsCollectionLimits::default()
    };
    assert!(matches!(
        read_indexed_set("model.index.json", TWO, &[("a.st", A), ("b.st", B)], limits).err(),
        Some(SafetensorsError::LimitExceeded {
            name: "raw_number_bytes",
            value: 8,
            limit: 7
        })
    ));
    let limits = SafetensorsCollectionLimits {
        index_json_depth: 65,
        ..SafetensorsCollectionLimits::default()
    };
    assert!(matches!(
        read_indexed_set("model.index.json", TWO, &[("a.st", A), ("b.st", B)], limits).err(),
        Some(SafetensorsError::LimitExceeded {
            name: "index_json_depth",
            value: 65,
            limit: 64
        })
    ));
}

#[test]
fn recursive_index_work_and_depth_caps_have_exact_literal_boundaries() {
    let bytes = include_bytes!("fixtures/json-source/recursive.json");
    let limits = SafetensorsCollectionLimits {
        index_json_values: 9,
        index_json_depth: 4,
        ..SafetensorsCollectionLimits::default()
    };
    let set = read_indexed_set("model.index.json", bytes, &[], limits)
        .expect("exact recursive boundaries");
    assert_eq!(set.usage().json_values, 9);
    let limits = SafetensorsCollectionLimits {
        index_json_values: 8,
        ..limits
    };
    assert!(matches!(
        read_indexed_set("model.index.json", bytes, &[], limits).err(),
        Some(SafetensorsError::Header(
            tenta_model_formats::JsonError::ValueLimitExceeded { limit: 8 }
        ))
    ));
    let limits = SafetensorsCollectionLimits {
        index_json_values: 9,
        index_json_depth: 3,
        ..limits
    };
    assert!(matches!(
        read_indexed_set("model.index.json", bytes, &[], limits).err(),
        Some(SafetensorsError::Header(
            tenta_model_formats::JsonError::DepthExceeded { limit: 3 }
        ))
    ));
    for bytes in [b"0".as_slice(), b"true", b"null"] {
        assert!(matches!(
            read_indexed_set(
                "model.index.json",
                bytes,
                &[],
                SafetensorsCollectionLimits::default()
            )
            .err(),
            Some(SafetensorsError::Header(
                tenta_model_formats::JsonError::NotAnObject
            ))
        ));
    }
}
