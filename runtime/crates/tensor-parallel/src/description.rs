// =============================================================================
// File: description.rs
// Description: The operator's topology description (ADR-0049 section 6.1) as text: devices,
//              machines, links with or without declared figures, declared pass times — and, for a
//              plan printed as a dry run, the model, the context target and a declared composition.
//              Strict and bounded: an unknown word, a repeated key, a malformed figure or a
//              description past its bounds is refused by line, before anything is allocated for it.
// Example: let described = parse_topology(&std::fs::read_to_string(path)?)?;
// =============================================================================

//! **The grammar**, one statement a line, `#` to the end of a line a comment:
//!
//! ```text
//! device <id> node=<n> target=<gfx> memory=<size>
//! machine <node> cards=<n> target=<gfx> memory=<size> links=<kind> [latency_us=<f> bytes_per_us=<f>]
//! network <node>-<node> [latency_us=<f> bytes_per_us=<f>]
//! link <id>-<id> kind=<kind> [latency_us=<f> bytes_per_us=<f>]
//! pass degree=<n> us=<f>
//! ```
//!
//! `machine` adds `cards` devices numbered on from the highest id so far, every pair of them
//! linked by `kind` (`peer`, `host`, `unprobed`); `network` links every device of one machine to
//! every device of another. A whole number is decimal digits with no sign and no leading zero; a
//! figure (`latency_us`, `bytes_per_us`, `us`) is a finite positive decimal (`13.6`, no sign, no
//! exponent, no `NaN`); a size is a whole number of bytes or one with `KiB`, `MiB`, `GiB` or `TiB`,
//! and a device's memory is not zero. A link carries figures only when both `latency_us` and
//! `bytes_per_us` are written; they are the operator's, declared rather than measured, and the
//! plan says so. A target is ASCII letters and digits. A link or network joins two different ends.
//!
//! **Bounds**, each checked before what it bounds is allocated: [`MAX_DESCRIPTION_BYTES`] of text,
//! [`MAX_DEVICES`] devices, [`MAX_CARDS_PER_MACHINE`] cards a `machine` line, [`MAX_LINKS`] links
//! (a `machine` line's pairs and a `network` line's products counted first) and [`MAX_PASSES`]
//! pass times. A **dry-run description** ([`parse_description`]) may also hold, once each:
//!
//! ```text
//! model layers=<n> attention_layers=<n> split=<size> replicated=<size> working=<size>
//!       recurrent_seat=<size> ffn_units=<n> recurrent_units=<n> query_heads=<n> key_heads=<n>
//!       head_dim=<n> cache=f16|fp8 [group_pair=<size> group_per_sender=<size>]
//! context positions=<n> seats=<n>
//! declare tensor <id>,<id>,...
//! declare pipeline <id>,<id>,... ends=<layer>,<layer>,...
//! ```
//!
//! (`model` is one line; it is wrapped here only to be read.) Its residency is
//! [`Residency::Sharded`], the rule ADR-0049 plans for; the serving road's own whole-model
//! residency is read off the model's manifest, never off a description.

use crate::error::{TensorParallelError, TensorParallelResult};
use crate::partition::TensorUnits;
use crate::planner::{
    CacheRows, ContextTarget, Declared, DeviceSpec, GroupBytes, LinkFigures, LinkKind, LinkSpec,
    ModelSpec, PassMeasurement, Residency, TopologySpec,
};
use std::collections::BTreeMap;

/// The most text a description may be: a reader reads at most one byte more and refuses.
pub const MAX_DESCRIPTION_BYTES: usize = 1 << 20;
/// The most devices a description may name (the collectives crate's member ceiling).
pub const MAX_DEVICES: usize = 4_096;
/// The most cards one `machine` line may add (the partition core's widest group).
pub const MAX_CARDS_PER_MACHINE: u64 = crate::partition::MAX_TENSOR_RANKS as u64;
/// The most links a description may hold, every `machine` and `network` line's expansion counted.
pub const MAX_LINKS: usize = 1 << 18;
/// The most pass times a description may declare.
pub const MAX_PASSES: usize = 1_024;

/// **A topology description**: the devices and links, and the pass times declared for them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TopologyDescription {
    pub topology: TopologySpec,
    pub measured_passes: Vec<PassMeasurement>,
}

/// **A dry-run description**: a topology, and what a plan of it needs beside — the model, the
/// context target and, when the operator names one, the declared composition.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DryRunDescription {
    pub topology: TopologyDescription,
    pub model: Option<ModelSpec>,
    pub context: Option<ContextTarget>,
    pub declared: Option<Declared>,
}

/// **Parses a topology description**: devices, machines, links and passes only. A `model`,
/// `context` or `declare` line is refused: on the serving road those come from the model's
/// manifest and `--devices`.
///
/// # Errors
///
/// A description past [`MAX_DESCRIPTION_BYTES`], or a line the grammar or its bounds do not admit,
/// named by its number.
pub fn parse_topology(text: &str) -> TensorParallelResult<TopologyDescription> {
    Ok(parse(text, false)?.topology)
}

/// **Parses a dry-run description**: a topology, and optionally the model, context target and
/// declared composition a printed plan needs.
///
/// # Errors
///
/// As [`parse_topology`].
pub fn parse_description(text: &str) -> TensorParallelResult<DryRunDescription> {
    parse(text, true)
}

/// **Reads a description from `reader`**, at most [`MAX_DESCRIPTION_BYTES`]: one byte more is
/// refused rather than read on, and the text must be UTF-8.
///
/// # Errors
///
/// What the reader answers, a description past the bound, or one that is not UTF-8.
pub fn read_description(reader: impl std::io::Read) -> std::io::Result<String> {
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(
        &mut std::io::Read::take(reader, MAX_DESCRIPTION_BYTES as u64 + 1),
        &mut bytes,
    )?;
    if bytes.len() > MAX_DESCRIPTION_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("a topology description is at most {MAX_DESCRIPTION_BYTES} bytes"),
        ));
    }
    String::from_utf8(bytes).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "a topology description is UTF-8 text",
        )
    })
}

fn refused(line: usize, reason: impl std::fmt::Display) -> TensorParallelError {
    TensorParallelError::Topology {
        reason: format!("line {line} of the topology description: {reason}"),
    }
}

/// A whole number: decimal digits, no sign, no leading zero.
fn whole(word: &str) -> Option<u64> {
    let digits = !word.is_empty() && word.bytes().all(|byte| byte.is_ascii_digit());
    let canonical = word == "0" || !word.starts_with('0');
    if digits && canonical {
        word.parse().ok()
    } else {
        None
    }
}

/// A whole number of `T`.
fn whole_of<T: TryFrom<u64>>(word: &str) -> Option<T> {
    whole(word).and_then(|value| T::try_from(value).ok())
}

/// A finite positive decimal: digits with at most one inner point, no sign, no exponent.
fn figure(word: &str) -> Option<f64> {
    let points = word.bytes().filter(|byte| *byte == b'.').count();
    let shaped = !word.is_empty()
        && word
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'.')
        && points <= 1
        && !word.starts_with('.')
        && !word.ends_with('.');
    let value: f64 = if shaped {
        word.parse().ok()?
    } else {
        return None;
    };
    (value.is_finite() && value > 0.0).then_some(value)
}

/// Bytes, or a whole number with `KiB`, `MiB`, `GiB` or `TiB`.
fn size(value: &str) -> Option<u64> {
    let (number, shift) = [("TiB", 40), ("GiB", 30), ("MiB", 20), ("KiB", 10)]
        .into_iter()
        .find_map(|(suffix, shift)| value.strip_suffix(suffix).map(|number| (number, shift)))
        .unwrap_or((value, 0));
    whole(number)?.checked_mul(1_u64 << shift)
}

/// The `key=value` words of a statement, each key once.
struct Fields<'a> {
    line: usize,
    values: BTreeMap<&'a str, &'a str>,
}

impl<'a> Fields<'a> {
    fn of(line: usize, words: &[&'a str]) -> TensorParallelResult<Self> {
        let mut values = BTreeMap::new();
        for word in words {
            let Some((key, value)) = word.split_once('=') else {
                return Err(refused(line, format!("`{word}` is not key=value")));
            };
            if values.insert(key, value).is_some() {
                return Err(refused(line, format!("`{key}` written twice")));
            }
        }
        Ok(Self { line, values })
    }

    fn take(&mut self, key: &str) -> TensorParallelResult<&'a str> {
        self.values
            .remove(key)
            .ok_or_else(|| refused(self.line, format!("`{key}=` is missing")))
    }

    fn integer<T: TryFrom<u64>>(&mut self, key: &str) -> TensorParallelResult<T> {
        let value = self.take(key)?;
        whole_of(value).ok_or_else(|| {
            refused(
                self.line,
                format!("`{key}={value}` is not a whole number in range"),
            )
        })
    }

    /// A whole number that is not zero.
    fn positive<T: TryFrom<u64>>(&mut self, key: &str) -> TensorParallelResult<T> {
        let value = self.take(key)?;
        whole(value)
            .filter(|value| *value > 0)
            .and_then(|value| T::try_from(value).ok())
            .ok_or_else(|| {
                refused(
                    self.line,
                    format!("`{key}={value}` is not a positive whole number in range"),
                )
            })
    }

    fn size(&mut self, key: &str) -> TensorParallelResult<u64> {
        let value = self.take(key)?;
        size(value).ok_or_else(|| refused(self.line, format!("`{key}={value}` is not a size")))
    }

    /// A device's memory: a size that is not zero.
    fn memory(&mut self) -> TensorParallelResult<u64> {
        let bytes = self.size("memory")?;
        if bytes == 0 {
            return Err(refused(self.line, "`memory=0`: a device holds something"));
        }
        Ok(bytes)
    }

    fn target(&mut self) -> TensorParallelResult<String> {
        let value = self.take("target")?;
        if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_alphanumeric()) {
            return Err(refused(
                self.line,
                format!("`target={value}` is not a GPU target such as gfx1201"),
            ));
        }
        Ok(value.to_string())
    }

    fn figure(&mut self, key: &str) -> TensorParallelResult<f64> {
        let value = self.take(key)?;
        figure(value).ok_or_else(|| {
            refused(
                self.line,
                format!("`{key}={value}` is not a finite positive decimal"),
            )
        })
    }

    fn kind(&mut self, key: &str) -> TensorParallelResult<LinkKind> {
        let value = self.take(key)?;
        LinkKind::of_name(value).ok_or_else(|| {
            refused(
                self.line,
                format!("`{key}={value}` is not peer, host, network or unprobed"),
            )
        })
    }

    /// Both declared figures of a link, or neither.
    fn figures(&mut self) -> TensorParallelResult<Option<LinkFigures>> {
        match (
            self.values.contains_key("latency_us"),
            self.values.contains_key("bytes_per_us"),
        ) {
            (false, false) => Ok(None),
            (true, true) => Ok(Some(LinkFigures {
                latency_us: self.figure("latency_us")?,
                bytes_per_us: self.figure("bytes_per_us")?,
            })),
            _ => Err(refused(
                self.line,
                "a link's figures are `latency_us=` and `bytes_per_us=` together",
            )),
        }
    }

    /// Refuses a key nothing read.
    fn done(self) -> TensorParallelResult<()> {
        match self.values.keys().next() {
            Some(key) => Err(refused(self.line, format!("`{key}=` is not a word here"))),
            None => Ok(()),
        }
    }
}

/// `<a>-<b>` as two whole numbers that differ.
fn pair(line: usize, word: &str) -> TensorParallelResult<(u32, u32)> {
    let parsed = word
        .split_once('-')
        .and_then(|(a, b)| Some((whole_of::<u32>(a)?, whole_of::<u32>(b)?)));
    match parsed {
        Some((a, b)) if a != b => Ok((a, b)),
        Some(_) => Err(refused(line, format!("`{word}` joins an end to itself"))),
        None => Err(refused(line, format!("`{word}` is not <a>-<b>"))),
    }
}

/// A comma-separated list of whole numbers, at most [`MAX_DEVICES`] of them.
fn list<T: TryFrom<u64>>(line: usize, word: &str) -> TensorParallelResult<Vec<T>> {
    if word.split(',').count() > MAX_DEVICES {
        return Err(refused(
            line,
            format!("a list of more than {MAX_DEVICES} numbers"),
        ));
    }
    word.split(',')
        .map(|item| {
            whole_of(item)
                .ok_or_else(|| refused(line, format!("`{word}` is not a list of whole numbers")))
        })
        .collect()
}

/// Refuses `more` links past [`MAX_LINKS`] beside `held`, before they are allocated.
fn room_for_links(line: usize, held: usize, more: u128) -> TensorParallelResult<()> {
    if (held as u128).saturating_add(more) > MAX_LINKS as u128 {
        return Err(refused(
            line,
            format!("{more} more links pass the bound of {MAX_LINKS}"),
        ));
    }
    Ok(())
}

/// Refuses `more` devices past [`MAX_DEVICES`] beside `held`.
fn room_for_devices(line: usize, held: usize, more: u64) -> TensorParallelResult<()> {
    if (held as u128).saturating_add(u128::from(more)) > MAX_DEVICES as u128 {
        return Err(refused(
            line,
            format!("{more} more devices pass the bound of {MAX_DEVICES}"),
        ));
    }
    Ok(())
}

fn parse(text: &str, dry_run: bool) -> TensorParallelResult<DryRunDescription> {
    if text.len() > MAX_DESCRIPTION_BYTES {
        return Err(TensorParallelError::Topology {
            reason: format!(
                "a topology description of {} bytes; at most {MAX_DESCRIPTION_BYTES}",
                text.len()
            ),
        });
    }
    let mut described = DryRunDescription::default();
    let mut next_id = 0_u32;
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let content = raw.split_once('#').map_or(raw, |(content, _)| content);
        let words: Vec<&str> = content.split_whitespace().collect();
        let Some((statement, rest)) = words.split_first() else {
            continue;
        };
        if !dry_run && matches!(*statement, "model" | "context" | "declare") {
            return Err(refused(
                line,
                format!(
                    "`{statement}` belongs to a dry-run description; a served model's comes \
                     from its manifest and --devices"
                ),
            ));
        }
        let topology = &mut described.topology.topology;
        match *statement {
            "device" => {
                let (id, rest) = rest
                    .split_first()
                    .ok_or_else(|| refused(line, "`device` needs an id"))?;
                let id: u32 = whole_of(id)
                    .ok_or_else(|| refused(line, format!("`{id}` is not a device id")))?;
                room_for_devices(line, topology.devices.len(), 1)?;
                let mut fields = Fields::of(line, rest)?;
                topology.devices.push(DeviceSpec {
                    id,
                    node: fields.integer("node")?,
                    target: fields.target()?,
                    memory_bytes: fields.memory()?,
                });
                fields.done()?;
                next_id = next_id.max(id.saturating_add(1));
            }
            "machine" => {
                let (node, rest) = rest
                    .split_first()
                    .ok_or_else(|| refused(line, "`machine` needs a node"))?;
                let node: u32 = whole_of(node)
                    .ok_or_else(|| refused(line, format!("`{node}` is not a node")))?;
                let mut fields = Fields::of(line, rest)?;
                let cards: u64 = fields.positive("cards")?;
                if cards > MAX_CARDS_PER_MACHINE {
                    return Err(refused(
                        line,
                        format!(
                            "`cards={cards}`: a machine line adds at most \
                             {MAX_CARDS_PER_MACHINE}"
                        ),
                    ));
                }
                let target = fields.target()?;
                let memory_bytes = fields.memory()?;
                let kind = fields.kind("links")?;
                if kind == LinkKind::Network {
                    return Err(refused(
                        line,
                        "the cards of one machine are not linked by network",
                    ));
                }
                let figures = fields.figures()?;
                fields.done()?;
                room_for_devices(line, topology.devices.len(), cards)?;
                room_for_links(
                    line,
                    topology.links.len(),
                    u128::from(cards) * u128::from(cards - 1) / 2,
                )?;
                let cards =
                    u32::try_from(cards).map_err(|_| refused(line, "a card count past u32"))?;
                let first = next_id;
                let end = first
                    .checked_add(cards)
                    .ok_or_else(|| refused(line, "device ids past u32"))?;
                for id in first..end {
                    topology.devices.push(DeviceSpec {
                        id,
                        node,
                        target: target.clone(),
                        memory_bytes,
                    });
                    for b in id + 1..end {
                        topology.links.push(LinkSpec {
                            a: id,
                            b,
                            kind,
                            figures,
                        });
                    }
                }
                next_id = end;
            }
            "network" => {
                let (nodes, rest) = rest
                    .split_first()
                    .ok_or_else(|| refused(line, "`network` needs <node>-<node>"))?;
                let (left, right) = pair(line, nodes)?;
                let mut fields = Fields::of(line, rest)?;
                let figures = fields.figures()?;
                fields.done()?;
                let count = |node: u32| {
                    topology
                        .devices
                        .iter()
                        .filter(|device| device.node == node)
                        .count() as u128
                };
                let (on_left, on_right) = (count(left), count(right));
                if on_left == 0 || on_right == 0 {
                    return Err(refused(
                        line,
                        format!("`{nodes}` names a machine of no device"),
                    ));
                }
                room_for_links(line, topology.links.len(), on_left * on_right)?;
                let of = |node: u32| -> Vec<u32> {
                    topology
                        .devices
                        .iter()
                        .filter(|device| device.node == node)
                        .map(|device| device.id)
                        .collect()
                };
                let (left, right) = (of(left), of(right));
                for a in &left {
                    for b in &right {
                        topology.links.push(LinkSpec {
                            a: *a,
                            b: *b,
                            kind: LinkKind::Network,
                            figures,
                        });
                    }
                }
            }
            "link" => {
                let (ends, rest) = rest
                    .split_first()
                    .ok_or_else(|| refused(line, "`link` needs <id>-<id>"))?;
                let (a, b) = pair(line, ends)?;
                let mut fields = Fields::of(line, rest)?;
                let kind = fields.kind("kind")?;
                let figures = fields.figures()?;
                fields.done()?;
                room_for_links(line, topology.links.len(), 1)?;
                topology.links.push(LinkSpec {
                    a,
                    b,
                    kind,
                    figures,
                });
            }
            "pass" => {
                if described.topology.measured_passes.len() >= MAX_PASSES {
                    return Err(refused(line, format!("more than {MAX_PASSES} pass times")));
                }
                let mut fields = Fields::of(line, rest)?;
                let degree = fields.positive("degree")?;
                let pass_us = fields.figure("us")?;
                fields.done()?;
                described
                    .topology
                    .measured_passes
                    .push(PassMeasurement { degree, pass_us });
            }
            "model" => {
                if described.model.is_some() {
                    return Err(refused(line, "a second `model`"));
                }
                described.model = Some(model(line, rest)?);
            }
            "context" => {
                if described.context.is_some() {
                    return Err(refused(line, "a second `context`"));
                }
                let mut fields = Fields::of(line, rest)?;
                described.context = Some(ContextTarget {
                    positions: fields.positive("positions")?,
                    seats: fields.positive("seats")?,
                });
                fields.done()?;
            }
            "declare" => {
                if described.declared.is_some() {
                    return Err(refused(line, "a second `declare`"));
                }
                described.declared = Some(declared(line, rest)?);
            }
            other => return Err(refused(line, format!("`{other}` is not a statement"))),
        }
    }
    Ok(described)
}

fn model(line: usize, words: &[&str]) -> TensorParallelResult<ModelSpec> {
    let mut fields = Fields::of(line, words)?;
    let cache = match fields.take("cache")? {
        "f16" => CacheRows::F16,
        "fp8" => CacheRows::Fp8,
        other => return Err(refused(line, format!("`cache={other}` is not f16 or fp8"))),
    };
    let group_pair = fields.values.contains_key("group_pair");
    let model = ModelSpec {
        layers: fields.positive("layers")?,
        attention_layers: fields.integer("attention_layers")?,
        split_weight_bytes: fields.size("split")?,
        replicated_weight_bytes: fields.size("replicated")?,
        working_bytes: fields.size("working")?,
        recurrent_state_bytes_per_seat: fields.size("recurrent_seat")?,
        units: TensorUnits {
            feed_forward: fields.positive("ffn_units")?,
            recurrent: fields.integer("recurrent_units")?,
            query_heads: fields.integer("query_heads")?,
            key_heads: fields.integer("key_heads")?,
        },
        head_dim: fields.integer("head_dim")?,
        cache,
        group_bytes: if group_pair {
            GroupBytes {
                pair: fields.size("group_pair")?,
                per_sender_past_pair: fields.size("group_per_sender")?,
            }
        } else {
            GroupBytes::default()
        },
        residency: Residency::Sharded,
        profile: None,
        // a dry run of the design plans what the rules allow
        served_degree: crate::partition::MAX_TENSOR_RANKS,
    };
    fields.done()?;
    Ok(model)
}

fn declared(line: usize, words: &[&str]) -> TensorParallelResult<Declared> {
    match words {
        ["tensor", devices] => Ok(Declared::TensorGroup(list(line, devices)?)),
        ["pipeline", devices, ends] => {
            let ends = ends
                .strip_prefix("ends=")
                .ok_or_else(|| refused(line, "`declare pipeline` takes ends=<layer>,..."))?;
            Ok(Declared::Pipeline {
                devices: list(line, devices)?,
                ends: list(line, ends)?,
            })
        }
        _ => Err(refused(
            line,
            "`declare` is `tensor <ids>` or `pipeline <ids> ends=<layers>`",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::AttentionLayout;
    use crate::planner::{ParallelPlan, plan, plan_declared};

    const GIB: u64 = 1 << 30;

    /// The example model of the dry run (`examples/models/qwen38-27b.model`).
    const QWEN: &str = include_str!("../examples/models/qwen38-27b.model");

    /// Plans an example topology with the example model, as `examples/plan.rs` does.
    fn dry_run(topology: &str) -> ParallelPlan {
        let described = parse_description(&format!("{topology}\n{QWEN}")).unwrap();
        let inputs = crate::planner::PlanInputs {
            topology: described.topology.topology,
            model: described.model.unwrap(),
            context: described.context.unwrap(),
            measured_passes: described.topology.measured_passes,
        };
        match &described.declared {
            Some(declared) => plan_declared(&inputs, declared).unwrap(),
            None => plan(&inputs).unwrap(),
        }
    }

    fn shape(plan: &ParallelPlan) -> Vec<Vec<usize>> {
        plan.replicas
            .iter()
            .map(|replica| replica.stages.iter().map(|stage| stage.degree()).collect())
            .collect()
    }

    fn says(plan: &ParallelPlan, words: &[&str]) -> bool {
        plan.lines
            .iter()
            .any(|line| words.iter().all(|word| line.contains(word)))
    }

    /// **The described topologies of slice S24-11** plan as ADR-0049 section 6 says: one card is
    /// one replica; a pair of 32 GiB cards a model one card holds is two replicas, and the pair the
    /// serving road runs (declared) is one group of two by query heads (unverified at sharded residency); 8 and 32 cards and
    /// four machines of eight are replicas, never a pipeline, and no tensor group crosses a
    /// machine; mixed memory follows the smallest card; a refused pair is two islands.
    #[test]
    fn the_example_topologies_plan() {
        let one = dry_run(include_str!("../examples/topologies/one-card.topology"));
        assert_eq!(shape(&one), vec![vec![1]]);
        assert!(says(&one, &["tp=1", "hardware=verified"]));

        let pair = dry_run(include_str!("../examples/topologies/pair.topology"));
        assert_eq!(shape(&pair), vec![vec![1], vec![1]]);
        assert!(says(
            &pair,
            &["replicas 1..1 are the plan's: `tenta serve --span replicas`"]
        ));
        assert!(says(
            &pair,
            &["peer=1", "figures_absent=0", "passes_declared=0"]
        ));

        let declared = dry_run(include_str!(
            "../examples/topologies/pair-declared.topology"
        ));
        assert_eq!(shape(&declared), vec![vec![2]]);
        let stage = &declared.replicas[0].stages[0];
        assert_eq!(stage.devices, vec![0, 1]);
        assert_eq!(stage.layout, AttentionLayout::QueryHeads);
        assert_eq!(stage.layers, 0..64);
        assert!(stage.fits);
        assert!(says(&declared, &["rule=declared"]));
        assert!(says(
            &declared,
            &["tp=2 layout=query-heads", "fit=yes", "hardware=unverified"]
        ));

        let refused = dry_run(include_str!("../examples/topologies/refused-pair.topology"));
        assert_eq!(refused.islands, vec![vec![0], vec![1]]);
        assert_eq!(shape(&refused), vec![vec![1], vec![1]]);

        let eight = dry_run(include_str!("../examples/topologies/eight.topology"));
        assert_eq!(shape(&eight), vec![vec![1]; 8]);
        assert!(says(&eight, &["figures_absent=28", "default=conservative"]));

        let wide = dry_run(include_str!(
            "../examples/topologies/eight-measured.topology"
        ));
        assert_eq!(shape(&wide), vec![vec![4], vec![4]]);
        assert!(says(&wide, &["tp=4", "hardware=unverified"]));

        let many = dry_run(include_str!("../examples/topologies/thirty-two.topology"));
        assert_eq!(shape(&many), vec![vec![1]; 32]);

        let rigs = dry_run(include_str!(
            "../examples/topologies/four-by-eight.topology"
        ));
        assert_eq!(rigs.islands.len(), 4);
        assert_eq!(shape(&rigs), vec![vec![8]; 4]);
        for (index, replica) in rigs.replicas.iter().enumerate() {
            assert_eq!(replica.stages.len(), 1);
            assert!(
                replica.stages[0]
                    .devices
                    .iter()
                    .all(|id| *id / 8 == index as u32)
            );
        }

        let mixed = dry_run(include_str!("../examples/topologies/mixed-memory.topology"));
        assert_eq!(shape(&mixed), vec![vec![2]]);
        assert!(mixed.replicas[0].stages[0].card_bytes <= 16 * GIB);
    }

    /// **A model no machine holds, over four machines of eight, is pipelined across them**, each
    /// stage a tensor group inside its machine, and the plan is unverified on hardware.
    #[test]
    fn a_model_no_machine_holds_pipelines_across_the_described_machines() {
        let text = format!(
            "{}\n{}",
            include_str!("../examples/topologies/four-by-eight.topology"),
            QWEN.replace("split=16GiB", "split=400GiB")
        );
        let described = parse_description(&text).unwrap();
        let inputs = crate::planner::PlanInputs {
            topology: described.topology.topology,
            model: described.model.unwrap(),
            context: described.context.unwrap(),
            measured_passes: Vec::new(),
        };
        let plan = plan(&inputs).unwrap();
        // a card of eight holds 1/8 of 200 GiB, the replicated half, the exchange and its cache
        assert_eq!(shape(&plan), vec![vec![8, 8], vec![8, 8]]);
        assert!(plan.idle.is_empty());
        assert!(
            plan.lines
                .iter()
                .all(|line| !line.contains("hardware=verified"))
        );
    }

    /// **The grammar refuses what it does not admit, by line**: an unknown statement or key, a
    /// key twice, half a measurement, a network link inside a machine, a malformed size, and in a
    /// served model's description a `model`, `context` or `declare` line.
    #[test]
    fn a_malformed_description_is_refused_by_line() {
        for text in [
            "devise 0 node=0 target=gfx1201 memory=32GiB",
            "device 0 node=0 target=gfx1201 memory=32GiB colour=red",
            "device 0 node=0 node=1 target=gfx1201 memory=32GiB",
            "device 0 node=0 target=gfx1201 memory=32GB",
            "device 0 node=0 target=gfx1201",
            "machine 0 cards=2 target=gfx1201 memory=32GiB links=peer latency_us=13.6",
            "machine 0 cards=2 target=gfx1201 memory=32GiB links=network",
            "machine 0 cards=2 target=gfx1201 memory=32GiB links=fast",
            "link 0+1 kind=peer",
            "network 0-1",
            "pass degree=two us=1",
        ] {
            let error = parse_topology(text).unwrap_err();
            assert!(
                matches!(&error, TensorParallelError::Topology { reason } if reason.starts_with("line 1")),
                "{text}: {error:?}"
            );
        }
        for text in ["context positions=1 seats=1", "declare tensor 0,1"] {
            assert!(parse_topology(text).is_err(), "{text}");
            assert!(parse_description(text).is_ok(), "{text}");
        }
        assert!(parse_description("declare tensor 0,1\ndeclare tensor 0,1").is_err());
        // strict numbers, targets, sizes and ends
        for text in [
            "device +0 node=0 target=gfx1201 memory=32GiB",
            "device 00 node=0 target=gfx1201 memory=32GiB",
            "device 0 node=-1 target=gfx1201 memory=32GiB",
            "device 0 node=0 target= memory=32GiB",
            "device 0 node=0 target=gfx-1201 memory=32GiB",
            "device 0 node=0 target=gfx1201 memory=0",
            "device 0 node=0 target=gfx1201 memory=0GiB",
            "device 0 node=0 target=gfx1201 memory=+1GiB",
            "device 0 node=0 target=gfx1201 memory=99999999999TiB",
            "machine 0 cards=0 target=gfx1201 memory=32GiB links=peer",
            "machine 0 cards=2 target=gfx1201 memory=32GiB links=peer latency_us=NaN bytes_per_us=1",
            "machine 0 cards=2 target=gfx1201 memory=32GiB links=peer latency_us=inf bytes_per_us=1",
            "machine 0 cards=2 target=gfx1201 memory=32GiB links=peer latency_us=0 bytes_per_us=1",
            "machine 0 cards=2 target=gfx1201 memory=32GiB links=peer latency_us=1e3 bytes_per_us=1",
            "machine 0 cards=2 target=gfx1201 memory=32GiB links=peer latency_us=-1 bytes_per_us=1",
            "machine 0 cards=2 target=gfx1201 memory=32GiB links=peer latency_us=.5 bytes_per_us=1",
            "link 0-0 kind=peer",
            "machine 0 cards=1 target=gfx1201 memory=32GiB links=peer\nnetwork 0-0",
            "pass degree=0 us=1",
            "pass degree=1 us=NaN",
            "pass degree=1 us=+5",
        ] {
            let error = parse_topology(text).unwrap_err();
            assert!(
                matches!(&error, TensorParallelError::Topology { reason } if reason.starts_with("line ")),
                "{text}: {error:?}"
            );
        }
        assert!(parse_description("context positions=0 seats=1").is_err());
        assert!(parse_description("context positions=1 seats=0").is_err());
    }

    /// **A hostile description is refused by line before what it asks for is allocated** (review
    /// M2): a machine of more cards than a line may add, more devices than the bound, a network
    /// whose product passes the link bound, more pass times than the bound, and text past the size
    /// bound (and a reader stops one byte past it).
    #[test]
    fn a_hostile_description_is_refused_within_its_bounds() {
        use std::io::Read;
        let at_line = |text: &str, line: usize| match parse_topology(text) {
            Err(TensorParallelError::Topology { reason }) => {
                assert!(reason.starts_with(&format!("line {line} ")), "{reason}");
            }
            other => panic!("{other:?}"),
        };
        at_line(
            "machine 0 cards=3000 target=gfx1201 memory=32GiB links=peer",
            1,
        );
        at_line(
            "machine 0 cards=4294967295 target=gfx1201 memory=32GiB links=peer",
            1,
        );
        at_line(
            "machine 0 cards=99999999999999999999 target=gfx1201 memory=32GiB links=peer",
            1,
        );
        // 64 machines of 64 cards is the device bound; one more device is refused
        let mut full: String = (0..64)
            .map(|node| format!("machine {node} cards=64 target=gfx1201 memory=1GiB links=host\n"))
            .collect();
        assert_eq!(
            parse_topology(&full).unwrap().topology.devices.len(),
            MAX_DEVICES
        );
        full.push_str("device 9999 node=99 target=gfx1201 memory=1GiB\n");
        at_line(&full, 65);
        // two machines of 64 networked 64 x 64 = 4,096 links fit; networking 64 machines of 64
        // pairwise would be 8 M links, refused at the line that passes the bound, before the push
        let mut networked: String = (0..64)
            .map(|node| format!("machine {node} cards=64 target=gfx1201 memory=1GiB links=host\n"))
            .collect();
        let mut line = 64;
        let mut refused_at = None;
        'outer: for a in 0..64 {
            for b in a + 1..64 {
                networked.push_str(&format!("network {a}-{b}\n"));
                line += 1;
                if refused_at.is_none() && parse_topology(&networked).is_err() {
                    refused_at = Some(line);
                    break 'outer;
                }
            }
        }
        let refused_at = refused_at.expect("the link bound refuses some network line");
        at_line(&networked, refused_at);
        let passes: String = (0..=MAX_PASSES).map(|_| "pass degree=1 us=1\n").collect();
        at_line(&passes, MAX_PASSES + 1);
        let long = "#".repeat(MAX_DESCRIPTION_BYTES + 1);
        assert!(parse_topology(&long).is_err());
        let read = read_description(std::io::repeat(b'#').take(MAX_DESCRIPTION_BYTES as u64 * 4));
        assert!(read.is_err());
        let fits = read_description("# a comment\n".as_bytes()).unwrap();
        assert!(parse_topology(&fits).unwrap().topology.devices.is_empty());
        assert!(read_description([0xff_u8, 0xfe].as_slice()).is_err());
    }

    #[test]
    fn the_dry_run_grammar_refuses_second_statements() {
        assert!(parse_description("declare tensor 0,1\ndeclare tensor 0,1").is_err());
        assert!(parse_description("declare pipeline 0,1 30,64").is_err());
    }

    /// **A link is measured only when both figures are written**, and comments and blank lines
    /// are nothing; `machine` numbers on from the highest device so far.
    #[test]
    fn a_description_reads_what_it_says() {
        let described = parse_topology(
            "# two machines\n\ndevice 4 node=0 target=gfx1201 memory=1GiB # one card\n\
             machine 1 cards=2 target=gfx1201 memory=512MiB links=peer latency_us=13.6 \
             bytes_per_us=27000\nnetwork 0-1\npass degree=2 us=25000.5\n",
        )
        .unwrap();
        let topology = described.topology;
        assert_eq!(
            topology
                .devices
                .iter()
                .map(|device| device.id)
                .collect::<Vec<_>>(),
            vec![4, 5, 6]
        );
        assert_eq!(topology.devices[1].memory_bytes, 512 << 20);
        assert_eq!(topology.links.len(), 3);
        assert_eq!(topology.links[0].kind, LinkKind::PeerMapped);
        assert_eq!(
            topology.links[0].figures,
            Some(LinkFigures {
                latency_us: 13.6,
                bytes_per_us: 27_000.0
            })
        );
        assert!(
            topology.links[1..]
                .iter()
                .all(|link| link.kind == LinkKind::Network && link.figures.is_none())
        );
        assert_eq!(
            described.measured_passes,
            vec![PassMeasurement {
                degree: 2,
                pass_us: 25_000.5
            }]
        );
    }
}
