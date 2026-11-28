// =============================================================================
// File: toml.rs
// Description: A bounded reader for the subset of TOML profile files use. Untrusted input, so
//              everything is a Result, every entry keeps its line, and nothing is ignored.
// Example: TomlDocument::parse(text)?  // tables, arrays of tables, three scalar shapes
// =============================================================================

use crate::error::{DeviceError, DeviceResult, ProfileDefect};
use std::collections::BTreeMap;

/// The three shapes a profile value may take.
///
/// Deliberately not a general TOML value. A profile declares facts about hardware — a flag, a
/// count, a name — and a reader that also accepted floats, dates and nested arrays would be a
/// larger attack surface for no capability anybody needs.
///
/// Crate-private, together with the document: this is the loader for `runtime/config/profiles/`
/// and nothing else. A deliberately incomplete parser with a public API invites a second consumer
/// that needs the parts it does not have.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TomlValue {
    Text(String),
    Integer(u64),
    Boolean(bool),
}

impl TomlValue {
    pub(crate) fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            _ => None,
        }
    }

    pub(crate) const fn as_integer(&self) -> Option<u64> {
        match self {
            Self::Integer(value) => Some(*value),
            _ => None,
        }
    }
}

/// One value together with the line it was written on, so a refusal can point at it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TomlEntry {
    pub(crate) value: TomlValue,
    pub(crate) line: usize,
}

/// A table of keys, and the line its header was on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TomlTable {
    entries: BTreeMap<String, TomlEntry>,
    line: usize,
}

impl TomlTable {
    pub(crate) fn get(&self, key: &str) -> Option<&TomlEntry> {
        self.entries.get(key)
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &String> {
        self.entries.keys()
    }

    /// The line of the table header, or of the first key for the root table.
    pub(crate) const fn line(&self) -> usize {
        self.line
    }
}

/// One profile file, read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TomlDocument {
    root: TomlTable,
    tables: BTreeMap<String, TomlTable>,
    arrays: BTreeMap<String, Vec<TomlTable>>,
}

impl TomlDocument {
    pub(crate) const fn root(&self) -> &TomlTable {
        &self.root
    }

    pub(crate) fn table(&self, name: &str) -> Option<&TomlTable> {
        self.tables.get(name)
    }

    pub(crate) fn array(&self, name: &str) -> &[TomlTable] {
        self.arrays.get(name).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn table_names(&self) -> impl Iterator<Item = &String> {
        self.tables.keys()
    }

    pub(crate) fn array_names(&self) -> impl Iterator<Item = &String> {
        self.arrays.keys()
    }

    /// Reads a document, refusing anything outside the subset.
    ///
    /// Line numbers are reported because a profile that fails to load has to be findable; the
    /// content of the offending line is not, because it is input.
    ///
    /// One name may not be both a table and an array of tables. `[capability]` where
    /// `[[capability]]` was meant is the likeliest typo in a profile file, and a reader that
    /// accepted both would leave the declarations of a whole file in a place nobody reads.
    pub(crate) fn parse(text: &str) -> DeviceResult<Self> {
        let mut document = Self::default();
        let mut current: Option<Section> = None;

        for (index, raw) in text.lines().enumerate() {
            let line_number = index + 1;
            let line = strip_comment(raw, line_number)?.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("[[") {
                let name = rest
                    .strip_suffix("]]")
                    .ok_or(DeviceError::ProfileMalformed {
                        line: line_number,
                        defect: ProfileDefect::UnterminatedTable,
                    })?;
                let name = canonical_key(name.trim(), line_number)?;
                if document.tables.contains_key(&name) {
                    return Err(DeviceError::ProfileMalformed {
                        line: line_number,
                        defect: ProfileDefect::NameIsBothTableAndArray,
                    });
                }
                document
                    .arrays
                    .entry(name.clone())
                    .or_default()
                    .push(TomlTable {
                        entries: BTreeMap::new(),
                        line: line_number,
                    });
                current = Some(Section::Array(name));
                continue;
            }
            if let Some(rest) = line.strip_prefix('[') {
                let name = rest
                    .strip_suffix(']')
                    .ok_or(DeviceError::ProfileMalformed {
                        line: line_number,
                        defect: ProfileDefect::UnterminatedTable,
                    })?;
                let name = canonical_key(name.trim(), line_number)?;
                if document.arrays.contains_key(&name) {
                    return Err(DeviceError::ProfileMalformed {
                        line: line_number,
                        defect: ProfileDefect::NameIsBothTableAndArray,
                    });
                }
                if document.tables.contains_key(&name) {
                    return Err(DeviceError::ProfileMalformed {
                        line: line_number,
                        defect: ProfileDefect::DuplicateKey,
                    });
                }
                document.tables.insert(
                    name.clone(),
                    TomlTable {
                        entries: BTreeMap::new(),
                        line: line_number,
                    },
                );
                current = Some(Section::Table(name));
                continue;
            }

            let (key, value) = line.split_once('=').ok_or(DeviceError::ProfileMalformed {
                line: line_number,
                defect: ProfileDefect::NotAKeyValue,
            })?;
            let key = canonical_key(key.trim(), line_number)?;
            let value = parse_value(value.trim(), line_number)?;

            let table = match &current {
                None => &mut document.root,
                Some(Section::Table(name)) => {
                    document
                        .tables
                        .get_mut(name)
                        .ok_or(DeviceError::ProfileMalformed {
                            line: line_number,
                            defect: ProfileDefect::NotAKeyValue,
                        })?
                }
                Some(Section::Array(name)) => document
                    .arrays
                    .get_mut(name)
                    .and_then(|tables| tables.last_mut())
                    .ok_or(DeviceError::ProfileMalformed {
                        line: line_number,
                        defect: ProfileDefect::NotAKeyValue,
                    })?,
            };
            if table.line == 0 {
                table.line = line_number;
            }
            if table
                .entries
                .insert(
                    key,
                    TomlEntry {
                        value,
                        line: line_number,
                    },
                )
                .is_some()
            {
                return Err(DeviceError::ProfileMalformed {
                    line: line_number,
                    defect: ProfileDefect::DuplicateKey,
                });
            }
        }
        Ok(document)
    }
}

enum Section {
    Table(String),
    Array(String),
}

/// Removes a trailing comment, refusing a line whose string never closes.
fn strip_comment(line: &str, line_number: usize) -> DeviceResult<&str> {
    let mut in_string = false;
    for (index, byte) in line.bytes().enumerate() {
        match byte {
            b'"' => in_string = !in_string,
            b'#' if !in_string => return Ok(line.get(..index).unwrap_or("")),
            _ => {}
        }
    }
    if in_string {
        return Err(DeviceError::ProfileMalformed {
            line: line_number,
            defect: ProfileDefect::UnterminatedString,
        });
    }
    Ok(line)
}

fn canonical_key(key: &str, line_number: usize) -> DeviceResult<String> {
    let canonical = !key.is_empty()
        && key.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-' || byte == b'_'
        });
    if canonical {
        Ok(key.to_owned())
    } else {
        Err(DeviceError::ProfileMalformed {
            line: line_number,
            defect: ProfileDefect::MalformedKey,
        })
    }
}

fn parse_value(value: &str, line_number: usize) -> DeviceResult<TomlValue> {
    if let Some(rest) = value.strip_prefix('"') {
        let text = rest
            .strip_suffix('"')
            .ok_or(DeviceError::ProfileMalformed {
                line: line_number,
                defect: ProfileDefect::UnterminatedString,
            })?;
        if text.contains('"') || text.contains('\\') {
            // No escapes in the subset: a reader that interprets them is a reader with a parser
            // inside it, and this one is meant to be small enough to read in one sitting.
            return Err(DeviceError::ProfileMalformed {
                line: line_number,
                defect: ProfileDefect::UnsupportedValue,
            });
        }
        return Ok(TomlValue::Text(text.to_owned()));
    }
    match value {
        "true" => return Ok(TomlValue::Boolean(true)),
        "false" => return Ok(TomlValue::Boolean(false)),
        _ => {}
    }
    value
        .parse::<u64>()
        .map(TomlValue::Integer)
        .map_err(|_| DeviceError::ProfileMalformed {
            line: line_number,
            defect: ProfileDefect::UnsupportedValue,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_file_reads_as_tables_and_arrays_of_tables() {
        let document = TomlDocument::parse(
            r#"
schema_version = 1   # the shape of this file

[layer]
kind = "vendor"
selector = "amd"

[[capability]]
namespace = "memory"
name = "peer-access"
version = 1
boolean = true

[[capability]]
namespace = "limits"
name = "max-queue-depth"
version = 1
integer = 8
"#,
        )
        .expect("this is the subset");

        assert_eq!(
            document
                .root()
                .get("schema_version")
                .map(|entry| &entry.value),
            Some(&TomlValue::Integer(1))
        );
        assert_eq!(
            document
                .root()
                .get("schema_version")
                .map(|entry| entry.line),
            Some(2)
        );
        assert_eq!(
            document
                .table("layer")
                .and_then(|table| table.get("kind"))
                .and_then(|entry| entry.value.as_text()),
            Some("vendor")
        );
        assert_eq!(document.table("layer").map(TomlTable::line), Some(4));
        assert_eq!(document.array("capability").len(), 2);
        assert_eq!(
            document
                .array("capability")
                .first()
                .and_then(|entry| entry.get("boolean"))
                .map(|entry| &entry.value),
            Some(&TomlValue::Boolean(true))
        );
        // The second entry's header line, so a refusal about it points at the right place.
        assert_eq!(
            document.array("capability").get(1).map(TomlTable::line),
            Some(14)
        );
        assert!(document.table("missing").is_none());
        assert!(document.array("missing").is_empty());
    }

    #[test]
    fn one_name_cannot_be_both_a_table_and_an_array_of_tables() {
        // `[capability]` where `[[capability]]` was meant. Before this refusal existed, the file
        // parsed to a layer with no capabilities at all and no error anywhere.
        assert_eq!(
            TomlDocument::parse("[[capability]]\nname = \"a\"\n[capability]\nname = \"b\""),
            Err(DeviceError::ProfileMalformed {
                line: 3,
                defect: ProfileDefect::NameIsBothTableAndArray
            })
        );
        assert_eq!(
            TomlDocument::parse("[capability]\nname = \"a\"\n[[capability]]\nname = \"b\""),
            Err(DeviceError::ProfileMalformed {
                line: 3,
                defect: ProfileDefect::NameIsBothTableAndArray
            })
        );
    }

    #[test]
    fn malformed_profile_input_is_refused_with_its_line() {
        assert_eq!(
            TomlDocument::parse("[layer\nkind = \"vendor\""),
            Err(DeviceError::ProfileMalformed {
                line: 1,
                defect: ProfileDefect::UnterminatedTable
            })
        );
        assert_eq!(
            TomlDocument::parse("kind = \"vendor"),
            Err(DeviceError::ProfileMalformed {
                line: 1,
                defect: ProfileDefect::UnterminatedString
            })
        );
        assert_eq!(
            TomlDocument::parse("kind"),
            Err(DeviceError::ProfileMalformed {
                line: 1,
                defect: ProfileDefect::NotAKeyValue
            })
        );
        assert_eq!(
            TomlDocument::parse("Kind = \"vendor\""),
            Err(DeviceError::ProfileMalformed {
                line: 1,
                defect: ProfileDefect::MalformedKey
            })
        );
        assert_eq!(
            TomlDocument::parse("depth = 1.5"),
            Err(DeviceError::ProfileMalformed {
                line: 1,
                defect: ProfileDefect::UnsupportedValue
            })
        );
        assert_eq!(
            TomlDocument::parse("kind = \"a\"\nkind = \"b\""),
            Err(DeviceError::ProfileMalformed {
                line: 2,
                defect: ProfileDefect::DuplicateKey
            })
        );
        assert_eq!(
            TomlDocument::parse("[layer]\nkind = \"a\"\n[layer]\nkind = \"b\""),
            Err(DeviceError::ProfileMalformed {
                line: 3,
                defect: ProfileDefect::DuplicateKey
            })
        );
        // A negative number is not in the subset either: every profile number counts something.
        assert_eq!(
            TomlDocument::parse("depth = -1"),
            Err(DeviceError::ProfileMalformed {
                line: 1,
                defect: ProfileDefect::UnsupportedValue
            })
        );
        // Nor is a number past what a count can hold.
        assert_eq!(
            TomlDocument::parse("depth = 18446744073709551616"),
            Err(DeviceError::ProfileMalformed {
                line: 1,
                defect: ProfileDefect::UnsupportedValue
            })
        );
    }
}
