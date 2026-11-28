// =============================================================================
// File: converter.rs
// Description: A pickle stream read as data and never as a program, and the isolated process that
//              is the only way a checkpoint reaches this one.
// Example: IsolatedConverter::at(program).convert(path, &allowlist)?
// =============================================================================

//! > A PyTorch/pickle checkpoint is never deserialized by executing Python, object constructors,
//! > import hooks or any code contained in the file.
//!
//! What makes a pickle dangerous is four opcodes. `GLOBAL` and `STACK_GLOBAL` name a Python
//! attribute by string and import it; `REDUCE`, `NEWOBJ` and `INST` call it; `BUILD` hands a
//! constructed object its own `__setstate__`; `PERSID` asks the unpickler's environment to produce
//! an object for a string the file chose. A reader that implements none of them cannot be talked
//! into running anything, and this one implements none of them: [`PickleScanner`] has no table
//! mapping a name to anything, and [`PickleValue`] has no arm that could hold an object.
//!
//! Two consequences worth stating plainly rather than discovering later:
//!
//! **A stock `torch.save` file does not convert.** Its tensors are rebuilt by `REDUCE` over
//! `torch._utils._rebuild_tensor_v2`, which is a call, which is refused. That is the fail-closed
//! outcome chapter 19 asks for, not a gap in this reader: converting such a file needs a trusted
//! exporter that writes the data-only document below, and this card does not provide one.
//!
//! **A blanket rejector would pass the refusal test.** So the reader is a real reader: it parses
//! the allowlisted opcode set, builds values, and returns a [`ConvertedCheckpoint`] for a
//! well-formed data-only document. `pickle_data_only_document_converts` is the test that keeps the
//! refusals honest.
//!
//! ## Isolation, and what is and is not enforced here
//!
//! [`IsolatedConverter`] runs the scan in a separate process with an empty environment, no stdin,
//! and its output captured — so the only thing that crosses back is a fixed-grammar report.
//!
//! Chapter 19 asks the converter process for four limits — CPU, memory, time and size. Exactly one
//! of them is enforced, and saying which is the point of this paragraph:
//!
//! - **Size: enforced, over the bytes that are actually read.** The child opens the input, `fstat`s
//!   the open handle, refuses anything that is not a regular file, and reads through a `take` bound
//!   by [`MAX_CHECKPOINT_BYTES`]. A fifo, a character device, a symlink to either, and a file that
//!   grows between the stat and the read are all bounded by the same number.
//! - **Memory: bounded by the reader, not by the OS.** What the child can allocate follows from the
//!   input length above and from the reader's own bounds — opcode count, stack depth, nesting depth,
//!   memo slots, tensor count. There is no `setrlimit`, so a defect in the reader is bounded by the
//!   reader and not by the kernel.
//! - **CPU: not enforced.** No `RLIMIT_CPU`, no cgroup. [`MAX_PICKLE_OPCODES`] bounds the work per
//!   stream, which is not the same statement.
//! - **Time: not enforced.** [`IsolatedConverter::convert`] waits on the child without a deadline.
//!
//! `setrlimit`, seccomp and a network namespace all need `unsafe` or a platform crate; this crate
//! forbids the first and the workspace forbids the second. The three unenforced limits are named as
//! unenforced in this card and in its evidence rather than implied by the word "isolated".

use crate::error::{ModelRuntimeRefusal, ModelRuntimeResult, PickleDefect};
use crate::weights::MAX_ARTIFACT_TENSORS;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tenta_security::ConversionAllowlist;

/// The largest checkpoint this reader will look at.
pub const MAX_CHECKPOINT_BYTES: u64 = 64 * 1024 * 1024;
/// The largest number of opcodes one stream may contain.
pub const MAX_PICKLE_OPCODES: u64 = 1_000_000;
/// The deepest the value stack may get.
pub const MAX_PICKLE_STACK: usize = 4_096;
/// The deepest a value may nest.
pub const MAX_PICKLE_DEPTH: usize = 64;
/// The most memo slots one stream may write.
pub const MAX_PICKLE_MEMO: usize = 65_536;
/// The lowest and highest pickle protocol this reader implements.
pub const PICKLE_PROTOCOL_RANGE: (u8, u8) = (2, 5);

/// A value a data-only pickle can hold.
///
/// There is no arm for an object, a class, a function or a persistent id. That is the point: the
/// dangerous opcodes have nowhere to put their result even before they are refused.
#[derive(Clone, Debug, PartialEq)]
pub enum PickleValue {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    List(Vec<PickleValue>),
    Tuple(Vec<PickleValue>),
    Dict(BTreeMap<String, PickleValue>),
}

impl PickleValue {
    /// The type name this value would be admitted under.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::Text(_) => "str",
            Self::List(_) => "list",
            Self::Tuple(_) => "tuple",
            Self::Dict(_) => "dict",
        }
    }

    fn depth(&self) -> usize {
        match self {
            Self::None | Self::Bool(_) | Self::Int(_) | Self::Float(_) | Self::Text(_) => 1,
            Self::List(values) | Self::Tuple(values) => {
                1 + values.iter().map(Self::depth).max().unwrap_or(0)
            }
            Self::Dict(entries) => 1 + entries.values().map(Self::depth).max().unwrap_or(0),
        }
    }
}

/// One tensor a converted checkpoint declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvertedTensor {
    name: String,
    dtype: String,
    shape: Vec<u64>,
    data_offset: u64,
    byte_len: u64,
}

impl ConvertedTensor {
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn dtype(&self) -> &str {
        &self.dtype
    }

    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    #[must_use]
    pub const fn data_offset(&self) -> u64 {
        self.data_offset
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }
}

/// What comes back from a conversion: tensors, allowlisted scalar metadata, and the hash of the
/// bytes that produced them.
///
/// Nothing here can carry code, and nothing here carries the pickle's bytes. Chapter 19: "Only a
/// verified non-executable format, together with a hash and a conversion report, reaches the
/// main process."
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertedCheckpoint {
    input_sha256: [u8; 32],
    input_bytes: u64,
    opcodes: u64,
    tensors: Vec<ConvertedTensor>,
    metadata: BTreeMap<String, PickleValue>,
}

impl ConvertedCheckpoint {
    #[must_use]
    pub const fn input_sha256(&self) -> &[u8; 32] {
        &self.input_sha256
    }

    #[must_use]
    pub const fn input_bytes(&self) -> u64 {
        self.input_bytes
    }

    /// How many opcodes were read. A conversion report says what it did, not only that it finished.
    #[must_use]
    pub const fn opcodes(&self) -> u64 {
        self.opcodes
    }

    #[must_use]
    pub fn tensors(&self) -> &[ConvertedTensor] {
        &self.tensors
    }

    #[must_use]
    pub const fn metadata(&self) -> &BTreeMap<String, PickleValue> {
        &self.metadata
    }
}

/// The data-only pickle reader.
///
/// Stateless apart from its bounds; `scan` is the whole surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickleScanner {
    max_bytes: u64,
    max_opcodes: u64,
}

impl PickleScanner {
    /// The reader with this crate's bounds.
    #[must_use]
    pub const fn bounded() -> Self {
        Self {
            max_bytes: MAX_CHECKPOINT_BYTES,
            max_opcodes: MAX_PICKLE_OPCODES,
        }
    }

    /// Reads a stream into a value, refusing anything outside the data-only opcode set.
    pub fn scan(self, stream: &[u8]) -> ModelRuntimeResult<(PickleValue, u64)> {
        if stream.len() as u64 > self.max_bytes {
            return Err(ModelRuntimeRefusal::LimitExceeded {
                name: "checkpoint bytes",
                value: stream.len() as u64,
                limit: self.max_bytes,
            });
        }
        let mut machine = Machine {
            stream,
            cursor: 0,
            stack: Vec::new(),
            marks: Vec::new(),
            memo: BTreeMap::new(),
            opcodes: 0,
            max_opcodes: self.max_opcodes,
            protocol: None,
        };
        machine.run()
    }

    /// Reads a stream as a checkpoint document, holding it to the allowlisted shape.
    pub fn convert(
        self,
        stream: &[u8],
        allowlist: &ConversionAllowlist,
    ) -> ModelRuntimeResult<ConvertedCheckpoint> {
        let (value, opcodes) = self.scan(stream)?;
        let document = as_document(&value)?;
        let mut hasher = Sha256::new();
        hasher.update(stream);
        let input_sha256: [u8; 32] = hasher.finalize().into();
        let tensors = read_tensors(document, allowlist)?;
        let metadata = read_metadata(document)?;
        Ok(ConvertedCheckpoint {
            input_sha256,
            input_bytes: stream.len() as u64,
            opcodes,
            tensors,
            metadata,
        })
    }
}

fn refuse<T>(defect: PickleDefect, offset: usize) -> ModelRuntimeResult<T> {
    Err(ModelRuntimeRefusal::PickleStreamRefused {
        defect,
        offset: offset as u64,
    })
}

struct Machine<'stream> {
    stream: &'stream [u8],
    cursor: usize,
    stack: Vec<PickleValue>,
    marks: Vec<usize>,
    memo: BTreeMap<u32, PickleValue>,
    opcodes: u64,
    max_opcodes: u64,
    protocol: Option<u8>,
}

impl Machine<'_> {
    fn byte(&mut self) -> ModelRuntimeResult<u8> {
        let at = self.cursor;
        let byte =
            self.stream
                .get(at)
                .copied()
                .ok_or(ModelRuntimeRefusal::PickleStreamRefused {
                    defect: PickleDefect::Truncated,
                    offset: at as u64,
                })?;
        self.cursor = at + 1;
        Ok(byte)
    }

    fn slice(&mut self, length: usize) -> ModelRuntimeResult<&'_ [u8]> {
        let at = self.cursor;
        let end = at
            .checked_add(length)
            .ok_or(ModelRuntimeRefusal::PickleStreamRefused {
                defect: PickleDefect::LengthOutOfStream,
                offset: at as u64,
            })?;
        let taken = self
            .stream
            .get(at..end)
            .ok_or(ModelRuntimeRefusal::PickleStreamRefused {
                defect: PickleDefect::LengthOutOfStream,
                offset: at as u64,
            })?;
        self.cursor = end;
        Ok(taken)
    }

    fn push(&mut self, value: PickleValue) -> ModelRuntimeResult<()> {
        if self.stack.len() >= MAX_PICKLE_STACK {
            return Err(ModelRuntimeRefusal::LimitExceeded {
                name: "pickle stack",
                value: self.stack.len() as u64,
                limit: MAX_PICKLE_STACK as u64,
            });
        }
        if value.depth() > MAX_PICKLE_DEPTH {
            return Err(ModelRuntimeRefusal::LimitExceeded {
                name: "pickle nesting",
                value: value.depth() as u64,
                limit: MAX_PICKLE_DEPTH as u64,
            });
        }
        self.stack.push(value);
        Ok(())
    }

    fn pop(&mut self, at: usize) -> ModelRuntimeResult<PickleValue> {
        self.stack
            .pop()
            .ok_or(ModelRuntimeRefusal::PickleStreamRefused {
                defect: PickleDefect::StackUnderflow,
                offset: at as u64,
            })
    }

    /// Everything pushed since the last mark.
    fn take_from_mark(&mut self, at: usize) -> ModelRuntimeResult<Vec<PickleValue>> {
        let mark = self
            .marks
            .pop()
            .ok_or(ModelRuntimeRefusal::PickleStreamRefused {
                defect: PickleDefect::StackUnderflow,
                offset: at as u64,
            })?;
        if mark > self.stack.len() {
            return refuse(PickleDefect::StackUnderflow, at);
        }
        Ok(self.stack.split_off(mark))
    }

    fn run(&mut self) -> ModelRuntimeResult<(PickleValue, u64)> {
        loop {
            let at = self.cursor;
            self.opcodes += 1;
            if self.opcodes > self.max_opcodes {
                return Err(ModelRuntimeRefusal::LimitExceeded {
                    name: "pickle opcodes",
                    value: self.opcodes,
                    limit: self.max_opcodes,
                });
            }
            let opcode = self.byte()?;
            match opcode {
                // ---- framing ------------------------------------------------------------------
                0x80 => {
                    let protocol = self.byte()?;
                    let (lowest, highest) = PICKLE_PROTOCOL_RANGE;
                    if protocol < lowest || protocol > highest {
                        return refuse(PickleDefect::UnsupportedProtocol, at);
                    }
                    self.protocol = Some(protocol);
                }
                0x95 => {
                    // FRAME: a length hint. It is read and checked against what remains rather than
                    // trusted, because a frame longer than the stream is a truncated file.
                    let bytes = self.slice(8)?;
                    let mut length = [0_u8; 8];
                    length.copy_from_slice(bytes);
                    let declared = u64::from_le_bytes(length);
                    let remaining = (self.stream.len() - self.cursor) as u64;
                    if declared > remaining {
                        return refuse(PickleDefect::LengthOutOfStream, at);
                    }
                }
                b'.' => {
                    let value = self.pop(at)?;
                    if self.cursor != self.stream.len() {
                        return refuse(PickleDefect::TrailingBytes, self.cursor);
                    }
                    if !self.stack.is_empty() {
                        return refuse(PickleDefect::NotADataOnlyDocument, at);
                    }
                    return Ok((value, self.opcodes));
                }

                // ---- scalars ------------------------------------------------------------------
                b'N' => self.push(PickleValue::None)?,
                0x88 => self.push(PickleValue::Bool(true))?,
                0x89 => self.push(PickleValue::Bool(false))?,
                b'K' => {
                    let value = self.byte()?;
                    self.push(PickleValue::Int(i64::from(value)))?;
                }
                b'M' => {
                    let bytes = self.slice(2)?;
                    let mut value = [0_u8; 2];
                    value.copy_from_slice(bytes);
                    self.push(PickleValue::Int(i64::from(u16::from_le_bytes(value))))?;
                }
                b'J' => {
                    let bytes = self.slice(4)?;
                    let mut value = [0_u8; 4];
                    value.copy_from_slice(bytes);
                    self.push(PickleValue::Int(i64::from(i32::from_le_bytes(value))))?;
                }
                0x8a => {
                    // LONG1: a little-endian two's-complement integer with a one-byte length. More
                    // than eight bytes does not fit `i64` and is refused rather than truncated.
                    let length = usize::from(self.byte()?);
                    if length > 8 {
                        return refuse(PickleDefect::LengthOutOfStream, at);
                    }
                    let bytes = self.slice(length)?;
                    let negative = bytes.last().is_some_and(|last| last & 0x80 != 0);
                    let mut buffer = if negative { [0xff_u8; 8] } else { [0_u8; 8] };
                    for (index, byte) in bytes.iter().enumerate() {
                        // `index < length <= 8`, so the write is in range; `get_mut` keeps it so
                        // without an indexing panic.
                        if let Some(slot) = buffer.get_mut(index) {
                            *slot = *byte;
                        }
                    }
                    self.push(PickleValue::Int(i64::from_le_bytes(buffer)))?;
                }
                b'G' => {
                    let bytes = self.slice(8)?;
                    let mut value = [0_u8; 8];
                    value.copy_from_slice(bytes);
                    self.push(PickleValue::Float(f64::from_be_bytes(value)))?;
                }
                0x8c => {
                    let length = usize::from(self.byte()?);
                    let text = self.text(length, at)?;
                    self.push(PickleValue::Text(text))?;
                }
                b'X' => {
                    let bytes = self.slice(4)?;
                    let mut length = [0_u8; 4];
                    length.copy_from_slice(bytes);
                    let text = self.text(u32::from_le_bytes(length) as usize, at)?;
                    self.push(PickleValue::Text(text))?;
                }

                // ---- containers ---------------------------------------------------------------
                b'(' => {
                    if self.marks.len() >= MAX_PICKLE_DEPTH {
                        return Err(ModelRuntimeRefusal::LimitExceeded {
                            name: "pickle marks",
                            value: self.marks.len() as u64,
                            limit: MAX_PICKLE_DEPTH as u64,
                        });
                    }
                    self.marks.push(self.stack.len());
                }
                b')' => self.push(PickleValue::Tuple(Vec::new()))?,
                b']' => self.push(PickleValue::List(Vec::new()))?,
                b'}' => self.push(PickleValue::Dict(BTreeMap::new()))?,
                b't' => {
                    let values = self.take_from_mark(at)?;
                    self.push(PickleValue::Tuple(values))?;
                }
                0x85..=0x87 => {
                    let count = usize::from(opcode - 0x84);
                    if self.stack.len() < count {
                        return refuse(PickleDefect::StackUnderflow, at);
                    }
                    let values = self.stack.split_off(self.stack.len() - count);
                    self.push(PickleValue::Tuple(values))?;
                }
                b'l' => {
                    let values = self.take_from_mark(at)?;
                    self.push(PickleValue::List(values))?;
                }
                b'd' => {
                    let values = self.take_from_mark(at)?;
                    let mut entries = BTreeMap::new();
                    insert_pairs(&mut entries, values, at)?;
                    self.push(PickleValue::Dict(entries))?;
                }
                b'a' => {
                    let value = self.pop(at)?;
                    let mut target = self.pop(at)?;
                    let PickleValue::List(items) = &mut target else {
                        return refuse(PickleDefect::NotADataOnlyDocument, at);
                    };
                    items.push(value);
                    self.push(target)?;
                }
                b'e' => {
                    let values = self.take_from_mark(at)?;
                    let mut target = self.pop(at)?;
                    let PickleValue::List(items) = &mut target else {
                        return refuse(PickleDefect::NotADataOnlyDocument, at);
                    };
                    items.extend(values);
                    self.push(target)?;
                }
                b's' => {
                    let value = self.pop(at)?;
                    let key = self.pop(at)?;
                    let mut target = self.pop(at)?;
                    let PickleValue::Dict(entries) = &mut target else {
                        return refuse(PickleDefect::NotADataOnlyDocument, at);
                    };
                    insert_pairs(entries, vec![key, value], at)?;
                    self.push(target)?;
                }
                b'u' => {
                    let values = self.take_from_mark(at)?;
                    let mut target = self.pop(at)?;
                    let PickleValue::Dict(entries) = &mut target else {
                        return refuse(PickleDefect::NotADataOnlyDocument, at);
                    };
                    insert_pairs(entries, values, at)?;
                    self.push(target)?;
                }

                // ---- the memo -----------------------------------------------------------------
                b'q' => {
                    let slot = u32::from(self.byte()?);
                    self.memoize(slot, at)?;
                }
                b'r' => {
                    let bytes = self.slice(4)?;
                    let mut slot = [0_u8; 4];
                    slot.copy_from_slice(bytes);
                    self.memoize(u32::from_le_bytes(slot), at)?;
                }
                0x94 => {
                    let slot = self.memo.len() as u32;
                    self.memoize(slot, at)?;
                }
                b'h' => {
                    let slot = u32::from(self.byte()?);
                    self.recall(slot, at)?;
                }
                b'j' => {
                    let bytes = self.slice(4)?;
                    let mut slot = [0_u8; 4];
                    slot.copy_from_slice(bytes);
                    self.recall(u32::from_le_bytes(slot), at)?;
                }

                // ---- the four families that make pickle unsafe --------------------------------
                //
                // Named individually rather than swept into the catch-all so the refusal says which
                // capability the file was reaching for. None of them has an implementation to fall
                // through to: there is no import table, no call, and no arm of `PickleValue` that
                // could hold what they would produce.
                b'c' | 0x93 => return refuse(PickleDefect::GlobalReference, at),
                0x82..=0x84 => return refuse(PickleDefect::GlobalReference, at),
                b'R' | 0x81 | 0x92 | b'o' | b'i' => return refuse(PickleDefect::Call, at),
                b'b' => return refuse(PickleDefect::ObjectBuild, at),
                b'P' | b'Q' => return refuse(PickleDefect::PersistentId, at),

                // Everything else, including every text-protocol opcode and every opcode a future
                // protocol adds, is refused by its byte.
                other => {
                    return Err(ModelRuntimeRefusal::ForbiddenPickleOpcode {
                        opcode: other,
                        offset: at as u64,
                    });
                }
            }
        }
    }

    fn text(&mut self, length: usize, at: usize) -> ModelRuntimeResult<String> {
        let bytes = self.slice(length)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| ModelRuntimeRefusal::PickleStreamRefused {
            defect: PickleDefect::NotADataOnlyDocument,
            offset: at as u64,
        })
    }

    fn memoize(&mut self, slot: u32, at: usize) -> ModelRuntimeResult<()> {
        if self.memo.len() >= MAX_PICKLE_MEMO {
            return Err(ModelRuntimeRefusal::LimitExceeded {
                name: "pickle memo",
                value: self.memo.len() as u64,
                limit: MAX_PICKLE_MEMO as u64,
            });
        }
        let value = self
            .stack
            .last()
            .cloned()
            .ok_or(ModelRuntimeRefusal::PickleStreamRefused {
                defect: PickleDefect::StackUnderflow,
                offset: at as u64,
            })?;
        self.memo.insert(slot, value);
        Ok(())
    }

    fn recall(&mut self, slot: u32, at: usize) -> ModelRuntimeResult<()> {
        let value =
            self.memo
                .get(&slot)
                .cloned()
                .ok_or(ModelRuntimeRefusal::PickleStreamRefused {
                    defect: PickleDefect::UnknownMemoSlot,
                    offset: at as u64,
                })?;
        self.push(value)
    }
}

/// Folds a flat key/value run into a dictionary, refusing a non-text key.
///
/// A pickle dictionary can be keyed by anything. A data-only document cannot: a key that is a tuple
/// or a float has no place in a checkpoint's shape, and admitting one would mean carrying a value
/// type in a position nothing checks.
fn insert_pairs(
    entries: &mut BTreeMap<String, PickleValue>,
    values: Vec<PickleValue>,
    at: usize,
) -> ModelRuntimeResult<()> {
    if !values.len().is_multiple_of(2) {
        return refuse(PickleDefect::NotADataOnlyDocument, at);
    }
    let mut pairs = values.into_iter();
    while let Some(key) = pairs.next() {
        let Some(value) = pairs.next() else {
            return refuse(PickleDefect::NotADataOnlyDocument, at);
        };
        let PickleValue::Text(name) = key else {
            return refuse(PickleDefect::NotADataOnlyDocument, at);
        };
        entries.insert(name, value);
    }
    Ok(())
}

/// The top level of a checkpoint document is a dictionary and nothing else.
///
/// Every arm is written out rather than swept into a wildcard: `PickleValue` is this crate's enum,
/// and a variant added to it later has to be decided about here rather than falling into a default.
fn as_document(value: &PickleValue) -> ModelRuntimeResult<&BTreeMap<String, PickleValue>> {
    match value {
        PickleValue::Dict(entries) => Ok(entries),
        PickleValue::None
        | PickleValue::Bool(_)
        | PickleValue::Int(_)
        | PickleValue::Float(_)
        | PickleValue::Text(_)
        | PickleValue::List(_)
        | PickleValue::Tuple(_) => refuse(PickleDefect::NotADataOnlyDocument, 0),
    }
}

/// A shape or an offset: a non-negative integer, and nothing else.
fn read_u64(value: &PickleValue) -> ModelRuntimeResult<u64> {
    match value {
        // A plain `as`: the guard makes the conversion exact, so it equals `cast_unsigned`.
        #[allow(clippy::cast_sign_loss)]
        PickleValue::Int(number) if *number >= 0 => Ok(*number as u64),
        PickleValue::Int(_)
        | PickleValue::None
        | PickleValue::Bool(_)
        | PickleValue::Float(_)
        | PickleValue::Text(_)
        | PickleValue::List(_)
        | PickleValue::Tuple(_)
        | PickleValue::Dict(_) => refuse(PickleDefect::NotADataOnlyDocument, 0),
    }
}

/// The keys one tensor entry may carry. An entry with any other key is refused rather than having
/// the extra key dropped.
const TENSOR_KEYS: [&str; 4] = ["byte_len", "data_offset", "dtype", "shape"];

fn read_tensors(
    document: &BTreeMap<String, PickleValue>,
    allowlist: &ConversionAllowlist,
) -> ModelRuntimeResult<Vec<ConvertedTensor>> {
    let Some(PickleValue::Dict(declared)) = document.get("tensors") else {
        return refuse(PickleDefect::NotADataOnlyDocument, 0);
    };
    if declared.len() as u64 > MAX_ARTIFACT_TENSORS {
        return Err(ModelRuntimeRefusal::LimitExceeded {
            name: "converted tensors",
            value: declared.len() as u64,
            limit: MAX_ARTIFACT_TENSORS,
        });
    }
    let mut tensors = Vec::with_capacity(declared.len());
    for (name, entry) in declared {
        let PickleValue::Dict(fields) = entry else {
            return refuse(PickleDefect::NotADataOnlyDocument, 0);
        };
        if fields.len() != TENSOR_KEYS.len()
            || !TENSOR_KEYS.iter().all(|key| fields.contains_key(*key))
        {
            return refuse(PickleDefect::NotADataOnlyDocument, 0);
        }
        let Some(PickleValue::Text(dtype)) = fields.get("dtype") else {
            return refuse(PickleDefect::NotADataOnlyDocument, 0);
        };
        // The element type goes through `tenta-security`'s allowlist rather than through a second
        // list here. A dtype nobody named is refused.
        allowlist
            .admit(dtype)
            .map_err(|_| ModelRuntimeRefusal::ConvertedTypeNotOnAllowlist {
                name: dtype.clone(),
            })?;
        let Some(PickleValue::List(extents)) = fields.get("shape") else {
            return refuse(PickleDefect::NotADataOnlyDocument, 0);
        };
        let mut shape = Vec::with_capacity(extents.len());
        for extent in extents {
            shape.push(read_u64(extent)?);
        }
        let data_offset = fields
            .get("data_offset")
            .map_or_else(|| refuse(PickleDefect::NotADataOnlyDocument, 0), read_u64)?;
        let byte_len = fields
            .get("byte_len")
            .map_or_else(|| refuse(PickleDefect::NotADataOnlyDocument, 0), read_u64)?;
        data_offset
            .checked_add(byte_len)
            .ok_or(ModelRuntimeRefusal::ArithmeticOverflow {
                site: crate::error::ModelArithmeticSite::CheckpointOffset,
            })?;
        tensors.push(ConvertedTensor {
            name: name.clone(),
            dtype: dtype.clone(),
            shape,
            data_offset,
            byte_len,
        });
    }
    Ok(tensors)
}

fn read_metadata(
    document: &BTreeMap<String, PickleValue>,
) -> ModelRuntimeResult<BTreeMap<String, PickleValue>> {
    let Some(PickleValue::Dict(declared)) = document.get("metadata") else {
        return refuse(PickleDefect::NotADataOnlyDocument, 0);
    };
    for value in declared.values() {
        // Metadata is scalars. A nested container here would be a place to hide structure nothing
        // downstream inspects.
        match value {
            PickleValue::None
            | PickleValue::Bool(_)
            | PickleValue::Int(_)
            | PickleValue::Float(_)
            | PickleValue::Text(_) => {}
            PickleValue::List(_) | PickleValue::Tuple(_) | PickleValue::Dict(_) => {
                return Err(ModelRuntimeRefusal::ConvertedTypeNotOnAllowlist {
                    name: value.type_name().to_owned(),
                });
            }
        }
    }
    Ok(declared.clone())
}

/// The converter process.
///
/// It holds the path of the converter program and nothing else. The program is named by the caller
/// rather than discovered, so there is no search path a dropped binary could win.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsolatedConverter {
    program: PathBuf,
}

impl IsolatedConverter {
    #[must_use]
    pub const fn at(program: PathBuf) -> Self {
        Self { program }
    }

    #[must_use]
    pub fn program(&self) -> &Path {
        &self.program
    }

    /// Converts a checkpoint in a separate process, returning only the verified report.
    ///
    /// The child gets an empty environment, no stdin, and the input path. What comes back is parsed
    /// from a fixed grammar; nothing of the pickle's own bytes crosses the boundary.
    pub fn convert(
        &self,
        input: &Path,
        allowlist: &ConversionAllowlist,
    ) -> ModelRuntimeResult<ConvertedCheckpoint> {
        let mut command = std::process::Command::new(&self.program);
        command
            .arg(input)
            .env_clear()
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        for name in allowlist_names(allowlist) {
            command.arg(name);
        }
        let output =
            command
                .output()
                .map_err(|error| ModelRuntimeRefusal::ConverterProcessFailed {
                    reason: error.kind().to_string(),
                })?;
        let report = String::from_utf8(output.stdout).map_err(|_| {
            ModelRuntimeRefusal::ConverterProcessFailed {
                reason: String::from("report is not utf-8"),
            }
        })?;
        parse_report(&report, output.status.success())
    }
}

/// The dtypes a converter may emit, as argv.
///
/// `ConversionAllowlist` has no iterator, so the set this crate passes is the set it names. It is
/// written once, here, and the same value is what the child is held to.
#[must_use]
pub fn allowlist_names(allowlist: &ConversionAllowlist) -> Vec<&'static str> {
    DEFAULT_CONVERTED_DTYPES
        .iter()
        .copied()
        .filter(|name| allowlist.admit(name).is_ok())
        .collect()
}

/// The element types a converted checkpoint may declare.
///
/// One list, used to build the allowlist and to marshal it to the child, so the two cannot drift.
pub const DEFAULT_CONVERTED_DTYPES: [&str; 6] = [
    "bfloat16", "float16", "float32", "float64", "int32", "int64",
];

/// The allowlist this crate hands a converter unless a caller narrows it.
#[must_use]
pub fn default_conversion_allowlist() -> ConversionAllowlist {
    ConversionAllowlist::of(&DEFAULT_CONVERTED_DTYPES)
}

fn parse_report(report: &str, succeeded: bool) -> ModelRuntimeResult<ConvertedCheckpoint> {
    // The banner names the grammar's version. A report that does not open with the one this build
    // reads is a version skew, and reading it as if it were this version is how a field silently
    // changes meaning.
    if !report.starts_with(report::BANNER) {
        return Err(ModelRuntimeRefusal::ConverterProcessFailed {
            reason: String::from("the report does not carry this build's banner"),
        });
    }
    let mut input_sha256 = [0_u8; 32];
    let mut saw_digest = false;
    let mut input_bytes = 0_u64;
    let mut opcodes = 0_u64;
    let mut tensors = Vec::new();
    let mut metadata = BTreeMap::new();
    let mut status = None;
    let mut refusal = None;
    for line in report.lines().skip(1) {
        let Some((key, value)) = line.split_once('=') else {
            if line.is_empty() {
                continue;
            }
            return Err(ModelRuntimeRefusal::ConverterProcessFailed {
                reason: String::from("a report line is not a key/value pair"),
            });
        };
        match key {
            "input-sha256" => {
                input_sha256 = decode_digest(value)?;
                saw_digest = true;
            }
            "input-bytes" => input_bytes = parse_number(value)?,
            "opcodes" => opcodes = parse_number(value)?,
            "tensor" => tensors.push(parse_tensor(value)?),
            "metadata" => {
                let (name, scalar) = parse_metadata(value)?;
                metadata.insert(name, scalar);
            }
            "status" => status = Some(value.to_owned()),
            "refusal" => refusal = Some(value.to_owned()),
            // An unrecognised key is a report this build does not fully understand. It is refused
            // rather than skipped, because a skipped key is a field whose absence looks like a
            // default.
            _ => {
                return Err(ModelRuntimeRefusal::ConverterProcessFailed {
                    reason: String::from("the report carries a key this build does not read"),
                });
            }
        }
    }
    match status.as_deref() {
        Some("converted") if succeeded && saw_digest => Ok(ConvertedCheckpoint {
            input_sha256,
            input_bytes,
            opcodes,
            tensors,
            metadata,
        }),
        Some("refused") => Err(ModelRuntimeRefusal::ConverterProcessFailed {
            reason: refusal.unwrap_or_else(|| String::from("refused without a reason")),
        }),
        _ => Err(ModelRuntimeRefusal::ConverterProcessFailed {
            reason: String::from("the converter produced no verified report"),
        }),
    }
}

fn parse_number(value: &str) -> ModelRuntimeResult<u64> {
    value
        .parse::<u64>()
        .map_err(|_| ModelRuntimeRefusal::ConverterProcessFailed {
            reason: String::from("malformed number in report"),
        })
}

fn decode_digest(value: &str) -> ModelRuntimeResult<[u8; 32]> {
    let bytes = decode_hex(value)?;
    let digest: [u8; 32] =
        bytes
            .try_into()
            .map_err(|_| ModelRuntimeRefusal::ConverterProcessFailed {
                reason: String::from("digest is not thirty-two bytes"),
            })?;
    Ok(digest)
}

fn decode_hex(value: &str) -> ModelRuntimeResult<Vec<u8>> {
    if !value.len().is_multiple_of(2) {
        return Err(ModelRuntimeRefusal::ConverterProcessFailed {
            reason: String::from("odd-length hexadecimal in report"),
        });
    }
    let bytes = value.as_bytes();
    let mut decoded = Vec::with_capacity(value.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let high = hex_nibble(pair.first().copied())?;
        let low = hex_nibble(pair.get(1).copied())?;
        decoded.push((high << 4) | low);
    }
    Ok(decoded)
}

fn hex_nibble(byte: Option<u8>) -> ModelRuntimeResult<u8> {
    match byte {
        Some(value @ b'0'..=b'9') => Ok(value - b'0'),
        Some(value @ b'a'..=b'f') => Ok(value - b'a' + 10),
        _ => Err(ModelRuntimeRefusal::ConverterProcessFailed {
            reason: String::from("malformed hexadecimal in report"),
        }),
    }
}

fn parse_tensor(value: &str) -> ModelRuntimeResult<ConvertedTensor> {
    let fields: Vec<&str> = value.split(';').collect();
    let [name, dtype, shape, offset, length] = fields.as_slice() else {
        return Err(ModelRuntimeRefusal::ConverterProcessFailed {
            reason: String::from("malformed tensor line in report"),
        });
    };
    let mut extents = Vec::new();
    if !shape.is_empty() {
        for extent in shape.split(',') {
            extents.push(parse_number(extent)?);
        }
    }
    Ok(ConvertedTensor {
        name: String::from_utf8(decode_hex(name)?).map_err(|_| {
            ModelRuntimeRefusal::ConverterProcessFailed {
                reason: String::from("tensor name is not utf-8"),
            }
        })?,
        dtype: (*dtype).to_owned(),
        shape: extents,
        data_offset: parse_number(offset)?,
        byte_len: parse_number(length)?,
    })
}

fn parse_metadata(value: &str) -> ModelRuntimeResult<(String, PickleValue)> {
    let fields: Vec<&str> = value.split(';').collect();
    let [name, kind, encoded] = fields.as_slice() else {
        return Err(ModelRuntimeRefusal::ConverterProcessFailed {
            reason: String::from("malformed metadata line in report"),
        });
    };
    let name = String::from_utf8(decode_hex(name)?).map_err(|_| {
        ModelRuntimeRefusal::ConverterProcessFailed {
            reason: String::from("metadata key is not utf-8"),
        }
    })?;
    let scalar = match *kind {
        "none" => PickleValue::None,
        "bool" => PickleValue::Bool(parse_number(encoded)? != 0),
        #[allow(clippy::cast_possible_wrap)]
        "int" => PickleValue::Int(parse_number(encoded)? as i64),
        "float" => PickleValue::Float(f64::from_bits(parse_number(encoded)?)),
        "str" => PickleValue::Text(String::from_utf8(decode_hex(encoded)?).map_err(|_| {
            ModelRuntimeRefusal::ConverterProcessFailed {
                reason: String::from("metadata value is not utf-8"),
            }
        })?),
        _ => {
            return Err(ModelRuntimeRefusal::ConverterProcessFailed {
                reason: String::from("unknown metadata kind in report"),
            });
        }
    };
    Ok((name, scalar))
}

/// The report grammar, written by the converter process and read by [`parse_report`].
///
/// It is in this module rather than in the binary so the writer and the reader are one definition:
/// a field added to the report is added here, and both sides get it.
pub mod report {
    use super::{ConvertedCheckpoint, PickleValue};

    /// The first line of every report.
    pub const BANNER: &str = "tenta-checkpoint-converter/1";

    /// Renders a successful conversion.
    ///
    /// Built with `push_str` rather than `write!`, so no line is produced through a `Result` this
    /// function would have to discard.
    #[must_use]
    pub fn converted(checkpoint: &ConvertedCheckpoint) -> String {
        let mut report = String::new();
        report.push_str(BANNER);
        report.push('\n');
        report.push_str(&format!(
            "input-sha256={}\n",
            hex(checkpoint.input_sha256())
        ));
        report.push_str(&format!("input-bytes={}\n", checkpoint.input_bytes()));
        report.push_str(&format!("opcodes={}\n", checkpoint.opcodes()));
        for tensor in checkpoint.tensors() {
            let shape = tensor
                .shape()
                .iter()
                .map(u64::to_string)
                .collect::<Vec<String>>()
                .join(",");
            report.push_str(&format!(
                "tensor={};{};{};{};{}\n",
                hex(tensor.name().as_bytes()),
                tensor.dtype(),
                shape,
                tensor.data_offset(),
                tensor.byte_len()
            ));
        }
        for (key, value) in checkpoint.metadata() {
            let (kind, encoded) = match value {
                PickleValue::None => ("none", String::from("0")),
                PickleValue::Bool(flag) => ("bool", u64::from(*flag).to_string()),
                #[allow(clippy::cast_sign_loss)]
                PickleValue::Int(number) => ("int", (*number as u64).to_string()),
                PickleValue::Float(number) => ("float", number.to_bits().to_string()),
                PickleValue::Text(text) => ("str", hex(text.as_bytes())),
                // The reader refuses a container in metadata before a report is written, so this
                // arm is only reachable if that check is removed. It renders a kind the parser does
                // not know, which refuses, rather than dropping the entry.
                PickleValue::List(_) | PickleValue::Tuple(_) | PickleValue::Dict(_) => {
                    ("container", String::from("0"))
                }
            };
            report.push_str(&format!(
                "metadata={};{kind};{encoded}\n",
                hex(key.as_bytes())
            ));
        }
        report.push_str("status=converted\n");
        report
    }

    /// Renders a refusal. The refusal's own text only, never a byte of the input.
    #[must_use]
    pub fn refused(reason: &str) -> String {
        let sanitised: String = reason
            .chars()
            .filter(|character| character.is_ascii_graphic() || *character == ' ')
            .take(240)
            .collect();
        format!("{BANNER}\nstatus=refused\nrefusal={sanitised}\n")
    }

    fn hex(bytes: &[u8]) -> String {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        let mut text = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            // `get` rather than indexing: the nibble is always below sixteen, and a crate that
            // indexes "because it cannot be out of range" is one edit away from a panic.
            for nibble in [byte >> 4, byte & 0x0f] {
                if let Some(digit) = DIGITS.get(usize::from(nibble)) {
                    text.push(char::from(*digit));
                }
            }
        }
        text
    }
}
