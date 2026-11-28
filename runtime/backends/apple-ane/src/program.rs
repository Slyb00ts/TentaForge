// =============================================================================
// File: program.rs
// Description: Writes a one-file Core ML ML Program (a linear layer, inline fp16 weights) from Rust.
// Example: let bytes = CoreMlLinearProgram::from_f32(1, 256, 256, &weights)?.encode()?
// =============================================================================
//! Core ML reads models as a `CoreML.Specification.Model` protobuf message. The schema is public
//! (`Model.proto`, `FeatureTypes.proto` and `MIL.proto` in Apple's coremltools repository, BSD-3);
//! the field numbers used here were read from that schema. Only the messages a linear layer needs
//! are written, by hand, so no protobuf dependency is added.
//!
//! Weights are stored as *immediate* values inside the protobuf rather than in a separate
//! `weight.bin` blob of an `.mlpackage`, so the whole model is one `.mlmodel` file that
//! `+[MLModel compileModelAtURL:error:]` takes. That keeps the writer small and is right for test
//! and probe models only: Core ML compiles inline weights into a text `model.mil` about six times
//! their size, and a 52 MB model then loads in 6.5 s on the CPU and 26.5 s on the Neural Engine,
//! against 0.006 s and 0.026 s from a blob file (`evidence/TF-P02-075/summary.md`). The inline
//! ceiling ([`CoreMlLinearProgram::MAX_ENCODED_BYTES`]) keeps the writer to small models.

use crate::error::CoreMlError;

/// `MLComputeUnits`: which processors Core ML may use. A preference, not a placement: Core ML
/// decides per operation, and an operation the Neural Engine does not run goes to the CPU or GPU
/// without an error (`evidence/TF-P02-075/summary.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreMlComputeUnits {
    CpuOnly,
    CpuAndGpu,
    All,
    /// From macOS 13 and iOS 16.
    CpuAndNeuralEngine,
}

impl CoreMlComputeUnits {
    pub const EVERY: [Self; 4] = [
        Self::CpuOnly,
        Self::CpuAndGpu,
        Self::CpuAndNeuralEngine,
        Self::All,
    ];

    /// The `MLComputeUnits` raw value.
    #[must_use]
    pub fn raw(self) -> isize {
        match self {
            Self::CpuOnly => 0,
            Self::CpuAndGpu => 1,
            Self::All => 2,
            Self::CpuAndNeuralEngine => 3,
        }
    }
}

/// The element type of a multi-array this path reads or writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreMlArrayType {
    Float16,
    Float32,
}

impl CoreMlArrayType {
    /// The `MLMultiArrayDataType` raw value, which is also `ArrayFeatureType.ArrayDataType`.
    #[must_use]
    pub fn raw(self) -> isize {
        match self {
            Self::Float16 => 0x1_0000 | 16,
            Self::Float32 => 0x1_0000 | 32,
        }
    }

    #[must_use]
    pub fn from_raw(raw: isize) -> Option<Self> {
        [Self::Float16, Self::Float32]
            .into_iter()
            .find(|kind| kind.raw() == raw)
    }

    #[must_use]
    pub fn bytes(self) -> usize {
        match self {
            Self::Float16 => 2,
            Self::Float32 => 4,
        }
    }
}

/// IEEE binary16 bits to `f32`; exact for every finite value and infinity. A NaN stays a NaN with
/// its payload, made quiet.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let magnitude = match (exponent, mantissa) {
        (0, 0) => 0,
        // Subnormal: mantissa × 2^-24, exactly representable in f32.
        (0, _) => {
            let value = f32::from_bits(mantissa_bits(mantissa)) * f32::from_bits(0x3380_0000);
            value.to_bits()
        }
        (0x1f, 0) => 0x7f80_0000,
        (0x1f, _) => 0x7fc0_0000 | (mantissa << 13),
        _ => ((exponent + 127 - 15) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// The `f32` whose value is the integer `mantissa` (< 1024), built from bits.
fn mantissa_bits(mantissa: u32) -> u32 {
    // An integer below 2^24 is exact in f32; `as` from u32 is exact for it.
    #[allow(clippy::cast_precision_loss)]
    let value = mantissa as f32;
    value.to_bits()
}

/// `f32` to IEEE binary16 bits, rounding to nearest with ties to even. `None` for a value that is
/// not finite or rounds beyond the largest finite half (65504).
#[must_use]
pub fn f32_to_f16_bits(value: f32) -> Option<u16> {
    let bits = value.to_bits();
    let sign = u16::try_from((bits >> 16) & 0x8000).expect("one bit");
    let exponent = i32::try_from((bits >> 23) & 0xff).expect("eight bits");
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return None;
    }
    if exponent == 0 {
        // Zero or an f32 subnormal, both far below the smallest half subnormal.
        return Some(sign);
    }
    let unbiased = exponent - 127;
    if unbiased >= -14 {
        let mut half_exponent = u32::try_from(unbiased + 15).expect("nonnegative");
        let mut half_mantissa = mantissa >> 13;
        let dropped = mantissa & 0x1fff;
        if dropped > 0x1000 || (dropped == 0x1000 && half_mantissa & 1 == 1) {
            half_mantissa += 1;
            if half_mantissa == 0x400 {
                half_mantissa = 0;
                half_exponent += 1;
            }
        }
        if half_exponent >= 0x1f {
            return None;
        }
        let magnitude = u16::try_from((half_exponent << 10) | half_mantissa).expect("15 bits");
        return Some(sign | magnitude);
    }
    // Half subnormal: the value in units of 2^-24 is (mantissa | 2^23) × 2^(unbiased + 1).
    let shift = u32::try_from(-(unbiased + 1)).expect("positive below -14");
    if shift > 24 {
        return Some(sign);
    }
    let full = mantissa | 0x80_0000;
    let mut quotient = full >> shift;
    let remainder = full & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    if remainder > half || (remainder == half && quotient & 1 == 1) {
        quotient += 1;
    }
    // A carry into 0x400 is the smallest normal half, which is the right encoding.
    Some(sign | u16::try_from(quotient).expect("at most 0x400"))
}

/// A protobuf message being written: tags, varints and length-delimited fields.
#[derive(Default)]
struct Message(Vec<u8>);

const VARINT: u64 = 0;
const LENGTH_DELIMITED: u64 = 2;

impl Message {
    fn varint(&mut self, mut value: u64) {
        while value >= 0x80 {
            self.0
                .push(u8::try_from(value & 0x7f).expect("seven bits") | 0x80);
            value >>= 7;
        }
        self.0.push(u8::try_from(value).expect("below 0x80"));
    }

    fn tag(&mut self, field: u64, wire: u64) {
        self.varint((field << 3) | wire);
    }

    fn uint(&mut self, field: u64, value: u64) -> &mut Self {
        self.tag(field, VARINT);
        self.varint(value);
        self
    }

    fn bytes(&mut self, field: u64, value: &[u8]) -> &mut Self {
        self.tag(field, LENGTH_DELIMITED);
        self.varint(value.len() as u64);
        self.0.extend_from_slice(value);
        self
    }

    fn string(&mut self, field: u64, value: &str) -> &mut Self {
        self.bytes(field, value.as_bytes())
    }

    fn message(&mut self, field: u64, build: impl FnOnce(&mut Message)) -> &mut Self {
        let mut inner = Message::default();
        build(&mut inner);
        self.bytes(field, &inner.0)
    }

    /// A packed `repeated int64`.
    fn packed(&mut self, field: u64, values: &[u64]) -> &mut Self {
        let mut inner = Message::default();
        for &value in values {
            inner.varint(value);
        }
        self.bytes(field, &inner.0)
    }

    /// One entry of a protobuf `map<string, V>`: key field 1, value field 2.
    fn map_entry(&mut self, field: u64, key: &str, value: impl FnOnce(&mut Message)) -> &mut Self {
        self.message(field, |entry| {
            entry.string(1, key);
            entry.message(2, value);
        })
    }
}

// Field numbers and enum values from coremltools' `Model.proto`, `FeatureTypes.proto` and
// `MIL.proto`.
mod schema {
    pub(super) const MODEL_SPECIFICATION_VERSION: u64 = 1;
    pub(super) const MODEL_DESCRIPTION: u64 = 2;
    pub(super) const MODEL_ML_PROGRAM: u64 = 502;
    pub(super) const DESCRIPTION_INPUT: u64 = 1;
    pub(super) const DESCRIPTION_OUTPUT: u64 = 10;
    pub(super) const FEATURE_NAME: u64 = 1;
    pub(super) const FEATURE_TYPE: u64 = 3;
    pub(super) const FEATURE_TYPE_MULTI_ARRAY: u64 = 5;
    pub(super) const ARRAY_SHAPE: u64 = 1;
    pub(super) const ARRAY_DATA_TYPE: u64 = 2;
    pub(super) const PROGRAM_VERSION: u64 = 1;
    pub(super) const PROGRAM_FUNCTIONS: u64 = 2;
    pub(super) const FUNCTION_INPUTS: u64 = 1;
    pub(super) const FUNCTION_OPSET: u64 = 2;
    pub(super) const FUNCTION_BLOCK_SPECIALIZATIONS: u64 = 3;
    pub(super) const BLOCK_OUTPUTS: u64 = 2;
    pub(super) const BLOCK_OPERATIONS: u64 = 3;
    pub(super) const OPERATION_TYPE: u64 = 1;
    pub(super) const OPERATION_INPUTS: u64 = 2;
    pub(super) const OPERATION_OUTPUTS: u64 = 3;
    pub(super) const OPERATION_ATTRIBUTES: u64 = 5;
    pub(super) const ARGUMENT_ARGUMENTS: u64 = 1;
    pub(super) const BINDING_NAME: u64 = 1;
    pub(super) const NAMED_VALUE_NAME: u64 = 1;
    pub(super) const NAMED_VALUE_TYPE: u64 = 2;
    pub(super) const VALUE_TYPE_TENSOR: u64 = 1;
    pub(super) const TENSOR_TYPE_DATA_TYPE: u64 = 1;
    pub(super) const TENSOR_TYPE_RANK: u64 = 2;
    pub(super) const TENSOR_TYPE_DIMENSIONS: u64 = 3;
    pub(super) const DIMENSION_CONSTANT: u64 = 1;
    pub(super) const CONSTANT_DIMENSION_SIZE: u64 = 1;
    pub(super) const VALUE_TYPE: u64 = 2;
    pub(super) const VALUE_IMMEDIATE: u64 = 3;
    pub(super) const IMMEDIATE_TENSOR: u64 = 1;
    pub(super) const TENSOR_VALUE_STRINGS: u64 = 4;
    pub(super) const TENSOR_VALUE_BYTES: u64 = 7;
    pub(super) const REPEATED_VALUES: u64 = 1;
    /// `MILSpec.DataType.STRING`.
    pub(super) const MIL_STRING: u64 = 2;
    /// `MILSpec.DataType.FLOAT16`.
    pub(super) const MIL_FLOAT16: u64 = 10;
}

/// `y = x Wᵀ` for `x` of shape `[sequence, fan_in]` and `W` of shape `[fan_out, fan_in]`, fp16 in,
/// fp16 weights, fp16 out: one `linear` operation of the `CoreML6` opset (macOS 13, iOS 16).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreMlLinearProgram {
    sequence: usize,
    fan_in: usize,
    fan_out: usize,
    weight: Vec<u16>,
}

impl CoreMlLinearProgram {
    /// The model's input feature name.
    pub const INPUT: &'static str = "x";
    /// The model's output feature name.
    pub const OUTPUT: &'static str = "y";
    /// The ceiling of an encoded model. Inline weights are for test and probe models.
    pub const MAX_ENCODED_BYTES: usize = 64 << 20;
    /// `Model.specificationVersion` 7: Core ML 6, macOS 13, iOS 16, the first with fp16 inputs.
    const SPECIFICATION_VERSION: u64 = 7;
    const OPSET: &'static str = "CoreML6";
    const WEIGHT: &'static str = "weight";
    /// Room for every field around the weights: names, shapes and tags take a few hundred bytes.
    const SCHEMA_HEADROOM_BYTES: usize = 4096;

    /// A program over fp16 weight bits, row-major `[fan_out, fan_in]`.
    ///
    /// # Errors
    ///
    /// [`CoreMlError::InvalidProgram`] for a zero dimension, a weight of the wrong length or a
    /// shape whose element count overflows; [`CoreMlError::ProgramTooLarge`] above the ceiling.
    pub fn new(
        sequence: usize,
        fan_in: usize,
        fan_out: usize,
        weight: Vec<u16>,
    ) -> Result<Self, CoreMlError> {
        if sequence == 0 || fan_in == 0 || fan_out == 0 {
            return Err(CoreMlError::InvalidProgram {
                reason: format!("dimensions {sequence}×{fan_in}→{fan_out} include zero"),
            });
        }
        let elements = fan_in
            .checked_mul(fan_out)
            .ok_or_else(|| CoreMlError::InvalidProgram {
                reason: format!("{fan_out}×{fan_in} weights overflow"),
            })?;
        if weight.len() != elements {
            return Err(CoreMlError::InvalidProgram {
                reason: format!("{} weights given for {fan_out}×{fan_in}", weight.len()),
            });
        }
        if sequence.checked_mul(fan_in.max(fan_out)).is_none() {
            return Err(CoreMlError::InvalidProgram {
                reason: format!("a {sequence}-row activation overflows"),
            });
        }
        // Two bytes per weight is the bulk of the encoding; refuse before building it, keeping
        // room for the schema around the weights so `encode` never refuses what `new` accepted.
        let weight_bytes = elements.saturating_mul(2);
        if weight_bytes > Self::MAX_ENCODED_BYTES - Self::SCHEMA_HEADROOM_BYTES {
            return Err(CoreMlError::ProgramTooLarge {
                bytes: weight_bytes,
                maximum: Self::MAX_ENCODED_BYTES,
            });
        }
        Ok(Self {
            sequence,
            fan_in,
            fan_out,
            weight,
        })
    }

    /// A program over `f32` weights, each rounded to the nearest half (ties to even).
    ///
    /// # Errors
    ///
    /// [`CoreMlError::ValueOutOfRange`] for a weight that is not finite or beyond ±65504, and every
    /// refusal of [`Self::new`].
    pub fn from_f32(
        sequence: usize,
        fan_in: usize,
        fan_out: usize,
        weight: &[f32],
    ) -> Result<Self, CoreMlError> {
        let bits = weight
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                f32_to_f16_bits(value).ok_or_else(|| CoreMlError::ValueOutOfRange {
                    index,
                    value: value.to_string(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(sequence, fan_in, fan_out, bits)
    }

    #[must_use]
    pub fn input_shape(&self) -> [usize; 2] {
        [self.sequence, self.fan_in]
    }

    #[must_use]
    pub fn output_shape(&self) -> [usize; 2] {
        [self.sequence, self.fan_out]
    }

    /// The weights the model holds, as fp16 bits, row-major `[fan_out, fan_in]`.
    #[must_use]
    pub fn weight_bits(&self) -> &[u16] {
        &self.weight
    }

    /// The serialized `CoreML.Specification.Model`, ready to be written as a `.mlmodel` file.
    ///
    /// # Errors
    ///
    /// [`CoreMlError::ProgramTooLarge`] if the encoding exceeds [`Self::MAX_ENCODED_BYTES`].
    pub fn encode(&self) -> Result<Vec<u8>, CoreMlError> {
        let input = [self.sequence as u64, self.fan_in as u64];
        let output = [self.sequence as u64, self.fan_out as u64];
        let weight_shape = [self.fan_out as u64, self.fan_in as u64];
        let weight_bytes: Vec<u8> = self.weight.iter().flat_map(|w| w.to_le_bytes()).collect();

        let mut model = Message::default();
        model.uint(
            schema::MODEL_SPECIFICATION_VERSION,
            Self::SPECIFICATION_VERSION,
        );
        model.message(schema::MODEL_DESCRIPTION, |description| {
            description.message(schema::DESCRIPTION_INPUT, |feature| {
                array_feature(feature, Self::INPUT, &input);
            });
            description.message(schema::DESCRIPTION_OUTPUT, |feature| {
                array_feature(feature, Self::OUTPUT, &output);
            });
        });
        model.message(schema::MODEL_ML_PROGRAM, |program| {
            program.uint(schema::PROGRAM_VERSION, 1);
            program.map_entry(schema::PROGRAM_FUNCTIONS, "main", |function| {
                function.message(schema::FUNCTION_INPUTS, |named| {
                    named_tensor(named, Self::INPUT, &input);
                });
                function.string(schema::FUNCTION_OPSET, Self::OPSET);
                function.map_entry(
                    schema::FUNCTION_BLOCK_SPECIALIZATIONS,
                    Self::OPSET,
                    |block| {
                        block.message(schema::BLOCK_OPERATIONS, |operation| {
                            operation.string(schema::OPERATION_TYPE, "const");
                            operation.message(schema::OPERATION_OUTPUTS, |named| {
                                named_tensor(named, Self::WEIGHT, &weight_shape);
                            });
                            name_attribute(operation, Self::WEIGHT);
                            operation.map_entry(schema::OPERATION_ATTRIBUTES, "val", |value| {
                                value.message(schema::VALUE_TYPE, |kind| {
                                    tensor_type(kind, schema::MIL_FLOAT16, &weight_shape);
                                });
                                value.message(schema::VALUE_IMMEDIATE, |immediate| {
                                    immediate.message(schema::IMMEDIATE_TENSOR, |tensor| {
                                        tensor.message(schema::TENSOR_VALUE_BYTES, |bytes| {
                                            bytes.bytes(schema::REPEATED_VALUES, &weight_bytes);
                                        });
                                    });
                                });
                            });
                        });
                        block.message(schema::BLOCK_OPERATIONS, |operation| {
                            operation.string(schema::OPERATION_TYPE, "linear");
                            for (parameter, bound) in [("x", Self::INPUT), ("weight", Self::WEIGHT)]
                            {
                                operation.map_entry(
                                    schema::OPERATION_INPUTS,
                                    parameter,
                                    |argument| {
                                        argument.message(schema::ARGUMENT_ARGUMENTS, |binding| {
                                            binding.string(schema::BINDING_NAME, bound);
                                        });
                                    },
                                );
                            }
                            operation.message(schema::OPERATION_OUTPUTS, |named| {
                                named_tensor(named, Self::OUTPUT, &output);
                            });
                            name_attribute(operation, Self::OUTPUT);
                        });
                        block.string(schema::BLOCK_OUTPUTS, Self::OUTPUT);
                    },
                );
            });
        });
        if model.0.len() > Self::MAX_ENCODED_BYTES {
            return Err(CoreMlError::ProgramTooLarge {
                bytes: model.0.len(),
                maximum: Self::MAX_ENCODED_BYTES,
            });
        }
        Ok(model.0)
    }
}

/// A `FeatureDescription` of an fp16 multi-array.
fn array_feature(feature: &mut Message, name: &str, shape: &[u64]) {
    feature.string(schema::FEATURE_NAME, name);
    feature.message(schema::FEATURE_TYPE, |kind| {
        kind.message(schema::FEATURE_TYPE_MULTI_ARRAY, |array| {
            array.packed(schema::ARRAY_SHAPE, shape);
            array.uint(
                schema::ARRAY_DATA_TYPE,
                CoreMlArrayType::Float16.raw().unsigned_abs() as u64,
            );
        });
    });
}

/// A `MILSpec.ValueType` holding a MIL tensor type of `data_type` and constant `shape`.
fn tensor_type(kind: &mut Message, data_type: u64, shape: &[u64]) {
    kind.message(schema::VALUE_TYPE_TENSOR, |tensor| {
        tensor.uint(schema::TENSOR_TYPE_DATA_TYPE, data_type);
        tensor.uint(schema::TENSOR_TYPE_RANK, shape.len() as u64);
        for &size in shape {
            tensor.message(schema::TENSOR_TYPE_DIMENSIONS, |dimension| {
                dimension.message(schema::DIMENSION_CONSTANT, |constant| {
                    constant.uint(schema::CONSTANT_DIMENSION_SIZE, size);
                });
            });
        }
    });
}

/// A `MILSpec.NamedValueType` of an fp16 tensor.
fn named_tensor(named: &mut Message, name: &str, shape: &[u64]) {
    named.string(schema::NAMED_VALUE_NAME, name);
    named.message(schema::NAMED_VALUE_TYPE, |kind| {
        tensor_type(kind, schema::MIL_FLOAT16, shape);
    });
}

/// The `name` attribute every MIL operation carries: a rank-0 string tensor.
fn name_attribute(operation: &mut Message, name: &str) {
    operation.map_entry(schema::OPERATION_ATTRIBUTES, "name", |value| {
        value.message(schema::VALUE_TYPE, |kind| {
            kind.message(schema::VALUE_TYPE_TENSOR, |tensor| {
                tensor.uint(schema::TENSOR_TYPE_DATA_TYPE, schema::MIL_STRING);
            });
        });
        value.message(schema::VALUE_IMMEDIATE, |immediate| {
            immediate.message(schema::IMMEDIATE_TENSOR, |tensor| {
                tensor.message(schema::TENSOR_VALUE_STRINGS, |strings| {
                    strings.string(schema::REPEATED_VALUES, name);
                });
            });
        });
    });
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::Message;

    /// Writes `value` as a protobuf varint, for tests that check the encoder byte by byte.
    pub(crate) fn varint(value: u64) -> Vec<u8> {
        let mut message = Message::default();
        message.varint(value);
        message.0
    }
}
