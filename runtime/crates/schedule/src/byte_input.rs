// =============================================================================
// File: byte_input.rs
// Description: The planner's rule for an input port of bytes (ADR-0045 amendment of 2026-11-30, the byte input): the `Cast` that reads it and the chain of per-channel constants behind it fold into a table of 256 values a channel, computed by the host, and the program a device plans reads the port as `f32`.
// Example: let fold = fold_byte_ports(&program)?; let table = byte_table(&fold.ports[0], |weight| values_of(weight));
// =============================================================================

//! A device does not run the nodes that turn an image's bytes into the model's input: its division need not be the host's, and
//! the float tensor would cross the link. The nodes are a function of one byte and its channel, so the host computes that
//! function for every byte once ([`byte_table`]) and a backend supplies one kernel that reads the staged bytes and writes the
//! table's values where the folded port's value lives. Everything behind the port plans as it always did, over the folded
//! program ([`ByteFold::program`]).

use crate::graph::{Dim, GraphOp, GraphProgram, GraphRefusal};

/// The tensor dtype code of a port of bytes (ADR-0045: the byte).
pub const BYTE_PORT_DTYPE: u32 = 100;
/// The tensor dtype code of a table's values, which a folded port holds (ADR-0045: `f32`).
pub const TABLE_DTYPE: u32 = 66;

/// The values a byte takes.
pub const BYTE_VALUES: usize = 256;

/// The longest chain behind a port's `Cast` that one table holds.
pub const BYTE_CHAIN_CAP: usize = 16;

/// The arithmetic of one folded node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteArithmetic {
    Add,
    Sub,
    Mul,
    Div,
}

/// One folded node behind the `Cast`: its operation, the constant it reads (a weight's value index) and whether the stream is
/// its first operand (`x - c`) or its second (`c - x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteStep {
    pub arithmetic: ByteArithmetic,
    pub constant: u32,
    pub stream_first: bool,
}

/// One input port of bytes, folded: the port, its channel count (the extent of axis 1) and the chain its table computes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytePort {
    pub port: u32,
    pub channels: u64,
    pub steps: Vec<ByteStep>,
}

/// A program with its byte ports folded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteFold {
    /// The program a device plans: every folded port is an `f32` port of the same dimensions that holds its table's values,
    /// the folded nodes are gone and their readers read the port.
    pub program: GraphProgram,
    /// The folded ports, in port order.
    pub ports: Vec<BytePort>,
}

/// Whether `value` is a constant a table's chain may read for a stream of `channels` channels and rank `rank`: an `f32`
/// weight of static dimensions that is one value, or `channels` values along the stream's axis 1.
fn chain_constant(program: &GraphProgram, value: u32, channels: u64, rank: usize) -> bool {
    let weights = program.input_count..program.input_count.saturating_add(program.weight_count);
    if !weights.contains(&value) || program.dtypes.get(value as usize) != Some(&TABLE_DTYPE) {
        return false;
    }
    let Some(dims) = program.dims.get(value as usize) else {
        return false;
    };
    if dims.len() > rank {
        return false;
    }
    // aligned from the right, as a broadcast aligns them: the stream's axis 1 is this one of the constant
    let channel_axis = (dims.len() + 1).checked_sub(rank);
    dims.iter().enumerate().all(|(axis, dim)| match dim {
        Dim::Static(1) => true,
        Dim::Static(extent) => Some(axis) == channel_axis && *extent == channels,
        _ => false,
    })
}

/// **Folds every input port of bytes a node reads.**
///
/// A port folds where exactly one node reads it, a `Cast` to `f32`, and it is no output port; its axis 1 is static (the
/// channels). The chain behind the `Cast` grows while the last result is read by exactly one node and is no output port, and
/// that node is an `Add`, `Sub`, `Mul` or `Div` of the result and a constant ([`chain_constant`]), up to [`BYTE_CHAIN_CAP`]
/// nodes. A `Cast` alone is a table too: the byte's value.
///
/// A program with no byte port a node reads comes back as it is, with no port.
///
/// # Errors
/// [`GraphRefusal::PortDtype`] for a port of bytes that does not fold: no kernel moves an image's bytes any other way.
pub fn fold_byte_ports(program: &GraphProgram) -> Result<ByteFold, GraphRefusal> {
    let mut folded = program.clone();
    let mut ports = Vec::new();
    for port in 0..program.input_count {
        if program.dtypes.get(port as usize) != Some(&BYTE_PORT_DTYPE) {
            continue;
        }
        let refused = GraphRefusal::PortDtype {
            port: port as usize,
        };
        let readers_of = |program: &GraphProgram, value: u32| -> Vec<usize> {
            program
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, node)| node.operands.contains(&value))
                .map(|(index, _)| index)
                .collect()
        };
        let readers = readers_of(&folded, port);
        if readers.is_empty() && !folded.outputs.contains(&port) {
            // a port no node reads is moved by its width and computed by nothing
            continue;
        }
        let dims = folded.dims.get(port as usize).ok_or(refused)?;
        let rank = dims.len();
        let Some(Dim::Static(channels)) = dims.get(1).copied() else {
            return Err(refused);
        };
        if channels == 0 || folded.outputs.contains(&port) {
            return Err(refused);
        }
        let [cast] = readers[..] else {
            return Err(refused);
        };
        let node = folded.nodes.get(cast).ok_or(refused)?;
        if node.op
            != (GraphOp::Cast {
                from: BYTE_PORT_DTYPE,
                to: TABLE_DTYPE,
            })
            || node.operands != [port]
        {
            return Err(refused);
        }
        let mut gone = vec![cast];
        let mut last = node.result;
        let mut steps = Vec::new();
        while steps.len() < BYTE_CHAIN_CAP && !folded.outputs.contains(&last) {
            let [reader] = readers_of(&folded, last)[..] else {
                break;
            };
            let Some(node) = folded.nodes.get(reader) else {
                break;
            };
            let arithmetic = match node.op {
                GraphOp::Add => ByteArithmetic::Add,
                GraphOp::Sub => ByteArithmetic::Sub,
                GraphOp::Mul => ByteArithmetic::Mul,
                GraphOp::Div => ByteArithmetic::Div,
                _ => break,
            };
            let (constant, stream_first) = match node.operands[..] {
                [stream, constant] if stream == last && constant != last => (constant, true),
                [constant, stream] if stream == last && constant != last => (constant, false),
                _ => break,
            };
            if !chain_constant(&folded, constant, channels, rank) {
                break;
            }
            steps.push(ByteStep {
                arithmetic,
                constant,
                stream_first,
            });
            gone.push(reader);
            last = node.result;
        }
        // the port holds the chain's result: its readers read the port, and the folded nodes are gone
        let mut kept = Vec::with_capacity(folded.nodes.len());
        for (index, mut node) in std::mem::take(&mut folded.nodes).into_iter().enumerate() {
            if gone.contains(&index) {
                continue;
            }
            for operand in &mut node.operands {
                if *operand == last {
                    *operand = port;
                }
            }
            kept.push(node);
        }
        folded.nodes = kept;
        for output in &mut folded.outputs {
            if *output == last {
                *output = port;
            }
        }
        if let Some(dtype) = folded.dtypes.get_mut(port as usize) {
            *dtype = TABLE_DTYPE;
        }
        ports.push(BytePort {
            port,
            channels,
            steps,
        });
    }
    Ok(ByteFold {
        program: folded,
        ports,
    })
}

/// **A folded port's table**: `channels * 256` values, the value of channel `c` and byte `b` at `c * 256 + b`, each the
/// chain's nodes run in their order on `b as f32` with the host's `f32` operations, every one rounded and none fused.
/// `constant` answers a weight's values by its value index. `None` where a constant is missing or holds neither one value
/// nor a value a channel.
pub fn byte_table(port: &BytePort, constant: impl Fn(u32) -> Option<Vec<f32>>) -> Option<Vec<f32>> {
    let channels = usize::try_from(port.channels).ok()?;
    let constants = port
        .steps
        .iter()
        .map(|step| {
            constant(step.constant).filter(|values| values.len() == 1 || values.len() == channels)
        })
        .collect::<Option<Vec<_>>>()?;
    let mut table = Vec::with_capacity(channels.checked_mul(BYTE_VALUES)?);
    for channel in 0..channels {
        for byte in 0..=u8::MAX {
            let mut value = f32::from(byte);
            for (step, values) in port.steps.iter().zip(&constants) {
                let at = if values.len() == 1 { 0 } else { channel };
                let operand = *values.get(at)?;
                let (first, second) = if step.stream_first {
                    (value, operand)
                } else {
                    (operand, value)
                };
                value = match step.arithmetic {
                    ByteArithmetic::Add => first + second,
                    ByteArithmetic::Sub => first - second,
                    ByteArithmetic::Mul => first * second,
                    ByteArithmetic::Div => first / second,
                };
            }
            table.push(value);
        }
    }
    Some(table)
}
