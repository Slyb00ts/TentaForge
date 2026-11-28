// =============================================================================
// File: tests.rs
// Description: Device-free tests: half conversion, the protobuf model writer, strided layout refusals.
// Example: cargo test -p tenta-backend-apple-ane
// =============================================================================

use crate::error::CoreMlError;
use crate::layout::{byte_offsets, decode_element, encode_elements, gather, is_row_major, scatter};
use crate::program::test_support::varint;
use crate::program::{
    CoreMlArrayType, CoreMlComputeUnits, CoreMlLinearProgram, f16_bits_to_f32, f32_to_f16_bits,
};
use crate::{BACKEND_AVAILABLE, CAPABILITIES_IMPLEMENTED};

#[test]
fn availability_matches_the_target_configuration() {
    assert_eq!(
        BACKEND_AVAILABLE,
        cfg!(all(
            feature = "apple-ane",
            any(target_os = "macos", target_os = "ios"),
            target_arch = "aarch64"
        ))
    );
}

#[test]
fn the_crate_does_not_declare_capabilities() {
    assert!(!std::hint::black_box(CAPABILITIES_IMPLEMENTED));
}

#[test]
fn compute_units_and_array_types_carry_core_ml_raw_values() {
    let raw: Vec<isize> = CoreMlComputeUnits::EVERY.iter().map(|u| u.raw()).collect();
    assert_eq!(raw, [0, 1, 3, 2]);
    assert_eq!(CoreMlArrayType::Float16.raw(), 65552);
    assert_eq!(CoreMlArrayType::Float32.raw(), 65568);
    assert_eq!(
        CoreMlArrayType::from_raw(65552),
        Some(CoreMlArrayType::Float16)
    );
    // `MLMultiArrayDataTypeDouble` and `Int32` are not read by this path.
    assert_eq!(CoreMlArrayType::from_raw(65600), None);
    assert_eq!(CoreMlArrayType::from_raw(131_104), None);
}

/// Every finite half, sorted by value with its bits, as an independent oracle for rounding.
fn finite_halves() -> Vec<(f64, u16)> {
    let mut halves: Vec<(f64, u16)> = (0..=u16::MAX)
        .filter(|bits| bits & 0x7c00 != 0x7c00 && *bits != 0x8000)
        .map(|bits| (f64::from(f16_bits_to_f32(bits)), bits))
        .collect();
    halves.sort_by(|a, b| a.0.total_cmp(&b.0));
    halves
}

/// The nearest half to `value` with ties to the even mantissa, or `None` beyond the finite range
/// (IEEE: a value at or above 65520 in magnitude rounds to infinity).
fn nearest_half(halves: &[(f64, u16)], value: f64) -> Option<u16> {
    if value.abs() >= 65520.0 {
        return None;
    }
    let above = halves.partition_point(|(half, _)| *half < value);
    if above < halves.len() && halves[above].0 == value {
        let bits = halves[above].1;
        // Negative zero survives as negative zero.
        return Some(if value == 0.0 && value.is_sign_negative() {
            0x8000
        } else {
            bits
        });
    }
    // Between ±65504 and ±65520 the nearest half is the largest finite one.
    if above == 0 {
        return Some(halves[0].1);
    }
    if above == halves.len() {
        return Some(halves[above - 1].1);
    }
    let (low, high) = (halves[above - 1], halves[above]);
    let pick = match (value - low.0).total_cmp(&(high.0 - value)) {
        std::cmp::Ordering::Less => low.1,
        std::cmp::Ordering::Greater => high.1,
        std::cmp::Ordering::Equal => {
            if low.1 & 1 == 0 {
                low.1
            } else {
                high.1
            }
        }
    };
    // A value that rounds to zero keeps its sign.
    Some(if pick & 0x7fff == 0 && value < 0.0 {
        0x8000
    } else {
        pick
    })
}

#[test]
fn every_finite_half_round_trips_through_f32() {
    for bits in 0..=u16::MAX {
        let value = f16_bits_to_f32(bits);
        if bits & 0x7c00 == 0x7c00 {
            assert_eq!(f32_to_f16_bits(value), None, "{bits:#06x} is not finite");
            assert!(!value.is_finite());
            assert_eq!(value.is_nan(), bits & 0x3ff != 0);
        } else {
            assert_eq!(f32_to_f16_bits(value), Some(bits), "{bits:#06x}");
        }
    }
}

#[test]
fn f32_to_half_rounds_to_nearest_even_like_an_independent_search() {
    let halves = finite_halves();
    // A stride that is odd visits every exponent, both signs and many mantissa patterns.
    let mut checked = 0;
    for bits in (0..=u32::MAX).step_by(4099) {
        let value = f32::from_bits(bits);
        if !value.is_finite() {
            assert_eq!(f32_to_f16_bits(value), None);
            continue;
        }
        assert_eq!(
            f32_to_f16_bits(value),
            nearest_half(&halves, f64::from(value)),
            "{value:e} ({bits:#010x})"
        );
        checked += 1;
    }
    assert!(checked > 1_000_000);
    // Ties and edges, each named.
    let cases: [(f32, Option<u16>); 10] = [
        (1.0 + 2f32.powi(-11), Some(0x3c00)),       // tie, down to even
        (1.0 + 3.0 * 2f32.powi(-11), Some(0x3c02)), // tie, up to even
        (65504.0, Some(0x7bff)),
        (65519.99, Some(0x7bff)),
        (65520.0, None), // tie between 65504 and 2^16, to even: infinity
        (2f32.powi(-24), Some(0x0001)),
        (2f32.powi(-25), Some(0x0000)),       // tie, to even zero
        (1.5 * 2f32.powi(-25), Some(0x0001)), // above the tie
        (2f32.powi(-14) * (1.0 - 2f32.powi(-12)), Some(0x0400)), // carry into the smallest normal
        (-0.0, Some(0x8000)),
    ];
    for (value, expected) in cases {
        assert_eq!(f32_to_f16_bits(value), expected, "{value:e}");
    }
}

#[test]
fn varints_are_little_endian_base_128() {
    assert_eq!(varint(0), [0x00]);
    assert_eq!(varint(1), [0x01]);
    assert_eq!(varint(127), [0x7f]);
    assert_eq!(varint(128), [0x80, 0x01]);
    assert_eq!(varint(300), [0xac, 0x02]);
    assert_eq!(varint(65552), [0x90, 0x80, 0x04]);
    assert_eq!(
        varint(u64::MAX),
        [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]
    );
}

/// One protobuf field as the test decoder reads it.
#[derive(Debug, PartialEq)]
enum Field<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
}

/// A strict decoder of one protobuf message level: varint and length-delimited fields only, every
/// byte consumed. Independent of the writer's code.
fn fields(mut bytes: &[u8]) -> Vec<(u64, Field<'_>)> {
    fn read_varint(bytes: &mut &[u8]) -> u64 {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = bytes[0];
            *bytes = &bytes[1..];
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return value;
            }
        }
        panic!("a varint longer than ten bytes");
    }
    let mut out = Vec::new();
    while !bytes.is_empty() {
        let key = read_varint(&mut bytes);
        let (field, wire) = (key >> 3, key & 7);
        match wire {
            0 => out.push((field, Field::Varint(read_varint(&mut bytes)))),
            2 => {
                let length = usize::try_from(read_varint(&mut bytes)).expect("a length");
                out.push((field, Field::Bytes(&bytes[..length])));
                bytes = &bytes[length..];
            }
            other => panic!("unexpected wire type {other}"),
        }
    }
    out
}

fn only<'a>(message: &'a [u8], field: u64) -> Field<'a> {
    let mut matching = fields(message).into_iter().filter(|(f, _)| *f == field);
    let found = matching
        .next()
        .unwrap_or_else(|| panic!("no field {field}"))
        .1;
    assert!(matching.next().is_none(), "field {field} repeats");
    found
}

fn message(field: Field<'_>) -> &[u8] {
    match field {
        Field::Bytes(bytes) => bytes,
        Field::Varint(value) => panic!("a varint {value} where a message was expected"),
    }
}

/// The value of a `map<string, Message>` entry whose key is `key`.
fn map_value<'a>(message_bytes: &'a [u8], field: u64, key: &str) -> &'a [u8] {
    fields(message_bytes)
        .into_iter()
        .filter(|(f, _)| *f == field)
        .map(|(_, entry)| message(entry))
        .find(|entry| only(entry, 1) == Field::Bytes(key.as_bytes()))
        .map(|entry| message(only(entry, 2)))
        .unwrap_or_else(|| panic!("no map entry `{key}` in field {field}"))
}

#[test]
fn the_linear_program_encodes_the_schema_fields_core_ml_reads() {
    let weights: Vec<f32> = (0..6)
        .map(|i| f32::from(i16::try_from(i).unwrap()) - 2.5)
        .collect();
    let program = CoreMlLinearProgram::from_f32(4, 3, 2, &weights).expect("a valid program");
    let bytes = program.encode().expect("it encodes");
    assert_eq!(
        bytes,
        program.encode().unwrap(),
        "the encoding is deterministic"
    );

    // Model: specificationVersion 7, a description, an ML Program, nothing else.
    let top: Vec<u64> = fields(&bytes).iter().map(|(f, _)| *f).collect();
    assert_eq!(top, [1, 2, 502]);
    assert_eq!(only(&bytes, 1), Field::Varint(7));

    // Description: input `x` [4, 3] and output `y` [4, 2], both FLOAT16 multi-arrays.
    let description = message(only(&bytes, 2));
    for (field, name, shape) in [(1, "x", [4u8, 3]), (10, "y", [4, 2])] {
        let feature = message(only(description, field));
        assert_eq!(only(feature, 1), Field::Bytes(name.as_bytes()));
        let array = message(only(message(only(feature, 3)), 5));
        assert_eq!(only(array, 1), Field::Bytes(&shape));
        assert_eq!(only(array, 2), Field::Varint(65552));
    }

    // Program version 1, function `main` on opset CoreML6 with one input `x`.
    let program_message = message(only(&bytes, 502));
    assert_eq!(only(program_message, 1), Field::Varint(1));
    let main = map_value(program_message, 2, "main");
    assert_eq!(only(main, 2), Field::Bytes(b"CoreML6"));
    let function_input = message(only(main, 1));
    assert_eq!(only(function_input, 1), Field::Bytes(b"x"));
    assert_eq!(dimensions(tensor(message(only(function_input, 2)))), [4, 3]);
    let block = map_value(main, 3, "CoreML6");
    assert_eq!(only(block, 2), Field::Bytes(b"y"));

    // Operations in order: the weight constant, then the linear.
    let operations: Vec<&[u8]> = fields(block)
        .into_iter()
        .filter(|(f, _)| *f == 3)
        .map(|(_, op)| message(op))
        .collect();
    assert_eq!(operations.len(), 2);
    assert_eq!(only(operations[0], 1), Field::Bytes(b"const"));
    let value = map_value(operations[0], 5, "val");
    let tensor_type = message(only(message(only(value, 2)), 1));
    assert_eq!(only(tensor_type, 1), Field::Varint(10), "FLOAT16");
    assert_eq!(only(tensor_type, 2), Field::Varint(2), "rank");
    assert_eq!(
        dimensions(tensor_type),
        [2, 3],
        "the weight is [fan_out, fan_in]"
    );
    assert_eq!(
        dimensions(tensor(message(only(message(only(operations[0], 3)), 2)))),
        [2, 3]
    );
    assert_eq!(name_attribute(operations[0]), "weight");
    let raw = message(only(
        message(only(message(only(message(only(value, 3)), 1)), 7)),
        1,
    ));
    let expected: Vec<u8> = program
        .weight_bits()
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    assert_eq!(raw, expected.as_slice());
    assert_eq!(f16_bits_to_f32(u16::from_le_bytes([raw[0], raw[1]])), -2.5);

    assert_eq!(only(operations[1], 1), Field::Bytes(b"linear"));
    for (parameter, bound) in [("x", "x"), ("weight", "weight")] {
        let argument = map_value(operations[1], 2, parameter);
        assert_eq!(
            only(message(only(argument, 1)), 1),
            Field::Bytes(bound.as_bytes())
        );
    }
    let linear_output = message(only(operations[1], 3));
    assert_eq!(only(linear_output, 1), Field::Bytes(b"y"));
    assert_eq!(dimensions(tensor(message(only(linear_output, 2)))), [4, 2]);
    assert_eq!(name_attribute(operations[1]), "y");
}

/// The `TensorType` inside a `MILSpec.ValueType` message.
fn tensor(value_type: &[u8]) -> &[u8] {
    message(only(value_type, 1))
}

/// The constant sizes of a MIL `TensorType` message, in order.
fn dimensions(tensor_type: &[u8]) -> Vec<u64> {
    fields(tensor_type)
        .into_iter()
        .filter(|(f, _)| *f == 3)
        .map(
            |(_, dimension)| match only(message(only(message(dimension), 1)), 1) {
                Field::Varint(size) => size,
                other => panic!("a dimension size {other:?}"),
            },
        )
        .collect()
}

/// The `name` attribute of a MIL operation: a rank-0 STRING tensor holding one string.
fn name_attribute(operation: &[u8]) -> String {
    let value = map_value(operation, 5, "name");
    assert_eq!(
        only(tensor(message(only(value, 2))), 1),
        Field::Varint(2),
        "STRING"
    );
    let strings = message(only(message(only(message(only(value, 3)), 1)), 4));
    match only(strings, 1) {
        Field::Bytes(text) => String::from_utf8(text.to_vec()).expect("UTF-8"),
        other => panic!("a name {other:?}"),
    }
}

#[test]
fn programs_that_cannot_be_written_are_refused_by_name() {
    assert!(matches!(
        CoreMlLinearProgram::new(0, 1, 1, vec![0]),
        Err(CoreMlError::InvalidProgram { .. })
    ));
    assert!(matches!(
        CoreMlLinearProgram::new(1, 2, 2, vec![0; 3]),
        Err(CoreMlError::InvalidProgram { .. })
    ));
    assert!(matches!(
        CoreMlLinearProgram::new(1, usize::MAX, 2, vec![]),
        Err(CoreMlError::InvalidProgram { .. })
    ));
    // An activation of `sequence × max(fan_in, fan_out)` elements that overflows.
    assert!(matches!(
        CoreMlLinearProgram::new(usize::MAX, 2, 2, vec![0; 4]),
        Err(CoreMlError::InvalidProgram { .. })
    ));
    // The largest program `new` accepts also encodes: the ceiling leaves room for the schema.
    let largest = (CoreMlLinearProgram::MAX_ENCODED_BYTES - 4096) / 2;
    let encoded = CoreMlLinearProgram::new(1, largest, 1, vec![0x3c00; largest])
        .expect("the largest program is accepted")
        .encode()
        .expect("and encodes");
    assert!(encoded.len() <= CoreMlLinearProgram::MAX_ENCODED_BYTES);
    assert!(matches!(
        CoreMlLinearProgram::new(1, largest + 1, 1, vec![0; largest + 1]),
        Err(CoreMlError::ProgramTooLarge { .. })
    ));
    let too_large = CoreMlLinearProgram::MAX_ENCODED_BYTES / 2 + 1;
    assert_eq!(
        CoreMlLinearProgram::new(1, too_large, 1, vec![0; too_large]),
        Err(CoreMlError::ProgramTooLarge {
            bytes: too_large * 2,
            maximum: CoreMlLinearProgram::MAX_ENCODED_BYTES
        })
    );
    assert_eq!(
        CoreMlLinearProgram::from_f32(1, 2, 1, &[1.0, f32::NAN]),
        Err(CoreMlError::ValueOutOfRange {
            index: 1,
            value: "NaN".to_owned()
        })
    );
    assert!(matches!(
        CoreMlLinearProgram::from_f32(1, 1, 1, &[70000.0]),
        Err(CoreMlError::ValueOutOfRange { index: 0, .. })
    ));
}

#[test]
fn strided_offsets_follow_the_strides_and_stay_inside_the_buffer() {
    let half = CoreMlArrayType::Float16;
    let single = CoreMlArrayType::Float32;
    assert_eq!(
        byte_offsets(&[2, 3], &[3, 1], half, 12).unwrap(),
        [0, 2, 4, 6, 8, 10]
    );
    // Rows padded to four elements, as a Neural Engine output may be.
    assert_eq!(
        byte_offsets(&[2, 3], &[4, 1], single, 28).unwrap(),
        [0, 4, 8, 16, 20, 24]
    );
    // Column-major strides are addressed, not assumed away.
    assert_eq!(
        byte_offsets(&[2, 2], &[1, 2], single, 16).unwrap(),
        [0, 8, 4, 12]
    );
    assert_eq!(
        byte_offsets(&[0, 5], &[5, 1], half, 0).unwrap(),
        Vec::<usize>::new()
    );
    for (shape, strides, bytes) in [
        (vec![2usize, 3], vec![4isize, 1], 27usize), // one byte short of the last element
        (vec![2, 3], vec![3], 12),                   // rank mismatch
        (vec![2, 3], vec![-3, 1], 12),               // negative stride
        (vec![usize::MAX, 2], vec![2, 1], usize::MAX), // overflow
    ] {
        assert!(
            matches!(
                byte_offsets(&shape, &strides, single, bytes),
                Err(CoreMlError::ArrayLayout { .. })
            ),
            "{shape:?} {strides:?} {bytes}"
        );
    }
}

#[test]
fn scatter_and_gather_move_elements_through_padded_and_contiguous_layouts() {
    let single = CoreMlArrayType::Float32;
    let encoded = encode_elements(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], single).unwrap();
    // Contiguous: a straight copy, and the tail past the elements is untouched.
    let mut buffer = vec![0xaa; 28];
    scatter(&encoded, &[2, 3], &[3, 1], single, &mut buffer).unwrap();
    assert_eq!(&buffer[..24], encoded.as_slice());
    assert_eq!(&buffer[24..], [0xaa; 4]);
    assert_eq!(
        gather(&buffer, &[2, 3], &[3, 1], single).unwrap(),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
    // Rows padded to four: the padding element of each row is left as it was.
    let mut buffer = vec![0u8; 32];
    scatter(&encoded, &[2, 3], &[4, 1], single, &mut buffer).unwrap();
    assert_eq!(decode_element(&buffer, 12, single), 0.0);
    assert_eq!(decode_element(&buffer, 16, single), 4.0);
    assert_eq!(
        gather(&buffer, &[2, 3], &[4, 1], single).unwrap(),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
    // A buffer too small for the layout is refused before any byte is written.
    let mut short = vec![0x55u8; 27];
    assert!(matches!(
        scatter(&encoded, &[2, 3], &[4, 1], single, &mut short),
        Err(CoreMlError::ArrayLayout { .. })
    ));
    assert_eq!(short, vec![0x55u8; 27]);
    // Strides under which two elements share storage are refused for writing, whatever the
    // buffer size, before any byte is written.
    for (shape, strides) in [
        (vec![2usize, 3], vec![0isize, 1]),
        (vec![2, 3], vec![2, 1]),
        (vec![3, 2], vec![1, 1]),
    ] {
        let mut buffer = vec![0x55u8; 64];
        assert!(
            matches!(
                scatter(&encoded, &shape, &strides, single, &mut buffer),
                Err(CoreMlError::ArrayLayout { .. })
            ),
            "{shape:?} {strides:?}"
        );
        assert_eq!(buffer, vec![0x55u8; 64]);
    }
    // Column-major is distinct and is written through its strides.
    let mut buffer = vec![0u8; 24];
    scatter(&encoded, &[2, 3], &[1, 2], single, &mut buffer).unwrap();
    assert_eq!(decode_element(&buffer, 4, single), 4.0);
    assert_eq!(
        gather(&buffer, &[2, 3], &[1, 2], single).unwrap(),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
    // A dimension of one element may carry any stride, even one that would overflow if taken.
    assert_eq!(
        gather(&buffer, &[2, 1, 3], &[1, isize::MAX, 2], single).unwrap(),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
    assert!(
        is_row_major(&[2, 1, 3], &[3, 7, 1]),
        "a unit dimension's stride is free"
    );
    assert!(!is_row_major(&[2, 3], &[4, 1]));
    assert!(!is_row_major(&[2, 3], &[1, 2]));
}

#[test]
fn elements_encode_little_endian_and_refuse_what_the_type_cannot_hold() {
    let bytes = encode_elements(&[1.0, -2.0], CoreMlArrayType::Float16).unwrap();
    assert_eq!(bytes, [0x00, 0x3c, 0x00, 0xc0]);
    assert_eq!(decode_element(&bytes, 2, CoreMlArrayType::Float16), -2.0);
    let bytes = encode_elements(&[0.1], CoreMlArrayType::Float32).unwrap();
    assert_eq!(decode_element(&bytes, 0, CoreMlArrayType::Float32), 0.1);
    assert_eq!(
        encode_elements(&[0.0, f32::INFINITY], CoreMlArrayType::Float32),
        Err(CoreMlError::ValueOutOfRange {
            index: 1,
            value: "inf".to_owned()
        })
    );
    assert!(matches!(
        encode_elements(&[65520.0], CoreMlArrayType::Float16),
        Err(CoreMlError::ValueOutOfRange { index: 0, .. })
    ));
}
