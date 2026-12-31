// =============================================================================
// File: diagnostics.rs
// Description: The closed table of instruments `--diagnostics` may name and the typed list one run
//              switches on, parsed once.
// Example: let on = Diagnostics::parse("apple-profile=104,stage-times")?;
// =============================================================================

//! **`--diagnostics name[=value],name,...`: the instruments of one run** (owner order of 2026-11-07: no
//! environment variable anywhere). The operator's list is parsed once, against the closed table
//! [`KNOWN`], into a typed [`Diagnostics`]; `backend::enable_diagnostics` then hands each backend its
//! part by a plain function call before any device opens. An absent flag is every instrument off.
//!
//! A backend's instrument is one row of [`KNOWN`]: its name, whether it takes a value, and which
//! backend it belongs to. Adding an instrument is appending a row (and switching it on in
//! `backend::enable_diagnostics`).

/// Whether an instrument's name takes `=value`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Takes {
    /// The plain name only; `name=value` is refused.
    Nothing,
    /// The plain name or `name=<number>`.
    OptionalNumber,
    /// `name=<number>` only; the plain name is refused.
    Number,
    /// `name=<path>` only: a nonempty path, written without a comma (the list's separator).
    Path,
    /// `name=<text>` only: a nonempty word of the instrument's own grammar, written without a comma
    /// (the list's separator; an instrument that takes several items joins them with `+`).
    Text,
}

/// Which backend an instrument belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Instrumented {
    AppleGpu,
    /// The CPU's and the Apple GPU's hybrid engines', each where this binary has it: the CPU is in every
    /// build, the Apple GPU in a macOS aarch64 one.
    CpuAndAppleGpu,
    Amd,
    Nvidia,
    /// The serving runtime's, whichever backend serves.
    Serving,
    /// This binary's own commands' (`gate`, `gate-device`, `quality`, `run --tensors`, `serve`),
    /// read through [`host_on`], [`host_number`] and [`host_text`].
    Host,
}

/// One known instrument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Known {
    pub(crate) name: &'static str,
    pub(crate) takes: Takes,
    pub(crate) backend: Instrumented,
}

/// **Every instrument a `--diagnostics` list may name**, in one place (each is described in the reference,
/// which a test holds to this table).
pub(crate) const KNOWN: &[Known] = &[
    // every dispatch its own command buffer, device time summed by kernel; `=<GB/s>` is the read peak
    Known {
        name: "apple-profile",
        takes: Takes::OptionalNumber,
        backend: Instrumented::AppleGpu,
    },
    // a command buffer at every buffer barrier, device time summed by the segment's kernels
    Known {
        name: "apple-segments",
        takes: Takes::Nothing,
        backend: Instrumented::AppleGpu,
    },
    // a tensor graph's device time by kernel (each kernel's dispatches priced together) and a run's host side
    Known {
        name: "apple-graph-profile",
        takes: Takes::Nothing,
        backend: Instrumented::AppleGpu,
    },
    // the hybrid engine prints each pass's time per stage: the Apple GPU's on the device, the CPU's on the host
    Known {
        name: "stage-times",
        takes: Takes::Nothing,
        backend: Instrumented::CpuAndAppleGpu,
    },
    // the Apple GPU's clock of every command buffer: device span, device idle before it, host encode, wait and the host
    // time between steps, printed as means of every 128
    Known {
        name: "step-clock",
        takes: Takes::Nothing,
        backend: Instrumented::AppleGpu,
    },
    // the Apple GPU's keep-warm and residency set say when they start, tick and rest (both run without it)
    Known {
        name: "apple-keep-warm",
        takes: Takes::Nothing,
        backend: Instrumented::AppleGpu,
    },
    // the AMD backend's host clock of a round's words, doorbells and waits (TF-P02-104)
    Known {
        name: "round-clock",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // the acceptance each judged row offers rejection sampling, the equality walk and a drafter over
    // the whole vocabulary (bounded), printed as running means (ABI 46)
    Known {
        name: "spec-accept",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // the AMD engines' per-program time, every timed plan serialized
    Known {
        name: "dispatch-timing",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // the AMD device stamps: a pass priced program by program on the device's own clock
    Known {
        name: "gpu-stamps",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // every stamp of a few harvests printed in order from harvest `=<n>`, beside gpu-stamps
    Known {
        name: "gpu-timeline",
        takes: Takes::Number,
        backend: Instrumented::Amd,
    },
    // the AMD stamps and the per-dispatch timing labelled by program and grid
    Known {
        name: "timing-grid",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // the verify width sweep: every drafting request's run fixed at `=<rows>` rows (TF-P02-104 S4)
    Known {
        name: "verify-width",
        takes: Takes::Number,
        backend: Instrumented::Serving,
    },
    // the serving critical path's spans, summed and printed every five seconds (`hot_trace`)
    Known {
        name: "hot-trace",
        takes: Takes::Nothing,
        backend: Instrumented::Serving,
    },
    // one line for every backend call the serving loop makes, in order (`hot_trace::round_line`)
    Known {
        name: "round-trace",
        takes: Takes::Nothing,
        backend: Instrumented::Serving,
    },
    // the AMD mixed engine's seats: blocks on the card and in host memory and the drafter's context, at every
    // sequence's first prompt chunk, every draft and every verify (`tenta seat_trace ...`)
    Known {
        name: "seat-trace",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // the AMD tensor group's per-pass trace lines (`tp-trace ...`, `tp-round ...`)
    Known {
        name: "tp-trace",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // every AMD tensor pass times its segments on a host clock both cards share (slower passes)
    Known {
        name: "tp-segments",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // the AMD tensor pass's census of its exchange dispatches
    Known {
        name: "tp-census",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // every AMD tensor group's plan printed
    Known {
        name: "plan-dump",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // the AMD passes counted by kind, width and rows, and the MXFP4 products by program
    Known {
        name: "pass-histogram",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // the two largest logits of every AMD step and the gap between them
    Known {
        name: "logit-margin",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // the AMD weight tiers' staging times
    Known {
        name: "staging-timing",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // every AMD allocation with its card, kind, bytes, the card's running total and its call site
    Known {
        name: "memory-trace",
        takes: Takes::Nothing,
        backend: Instrumented::Amd,
    },
    // a one-card AMD load runs as a tensor group of `=<ranks>` rank engines (emulation, bug-finding
    // only, no speed claims)
    Known {
        name: "tp-emulate",
        takes: Takes::Number,
        backend: Instrumented::Amd,
    },
    // the AMD tensor group's rank pairs `=<a-b[+c-d]>` exchange through host slots
    Known {
        name: "tp-host-links",
        takes: Takes::Text,
        backend: Instrumented::Amd,
    },
    // rank `r` of an emulated AMD group fails its `f`-th tensor step (`=<r:f>`)
    Known {
        name: "tp-fault",
        takes: Takes::Text,
        backend: Instrumented::Amd,
    },
    // every NVIDIA launch bracketed by events, device time summed by kernel; a tensor graph's run prints its table (no
    // decode graph recorded, no tensor graph replayed and no side lane, so every launch is seen)
    Known {
        name: "nvidia-kernel-profile",
        takes: Takes::Nothing,
        backend: Instrumented::Nvidia,
    },
    // every NVIDIA card allocation, map, module load and graph by its owner, and the context's fall, printed as a table at
    // every seat's release whose running total reaches what the process holds of the card
    Known {
        name: "nvidia-memory-audit",
        takes: Takes::Nothing,
        backend: Instrumented::Nvidia,
    },
    // every launch an NVIDIA tensor graph's load plans, printed
    Known {
        name: "nvidia-launch-trace",
        takes: Takes::Nothing,
        backend: Instrumented::Nvidia,
    },
    // one line a run of an NVIDIA tensor graph: dispatches, host stages, the stream's wait and the device time
    Known {
        name: "nvidia-graph-profile",
        takes: Takes::Nothing,
        backend: Instrumented::Nvidia,
    },
    // each NVIDIA encoder pass's stage times, printed
    Known {
        name: "nvidia-encoder-timing",
        takes: Takes::Nothing,
        backend: Instrumented::Nvidia,
    },
    // one line an NVIDIA snapshot page copied out of the cards or back into them
    Known {
        name: "nvidia-snapshot-pool-trace",
        takes: Takes::Nothing,
        backend: Instrumented::Nvidia,
    },
    // every NVIDIA encode word's inputs, printed
    Known {
        name: "nvidia-encode-trace",
        takes: Takes::Nothing,
        backend: Instrumented::Nvidia,
    },
    // an NVIDIA tensor graph's run launches none of the named kernel kinds (`=Name+Name`; wrong answers)
    Known {
        name: "nvidia-skip-kernels",
        takes: Takes::Text,
        backend: Instrumented::Nvidia,
    },
    // rank `r` of every NVIDIA tensor group runs no exchange from all-reduce epoch `e` on (`=<r:e>`; fault injection,
    // the group fences)
    Known {
        name: "nvidia-tp-fault",
        takes: Takes::Text,
        backend: Instrumented::Nvidia,
    },
    // the NVIDIA Whisper engine's wall time a window (encode, steps, logits copies), printed
    Known {
        name: "nvidia-whisper-timing",
        takes: Takes::Nothing,
        backend: Instrumented::Nvidia,
    },
    // the NVIDIA streamed steps' copy clock: bytes by kind, copies, the copy stream's busy time, the step's span and wall,
    // and a plain host-to-card copy's rate over the host store's pages, printed every 16 steps
    Known {
        name: "nvidia-copy-clock",
        takes: Takes::Nothing,
        backend: Instrumented::Nvidia,
    },
    // a tensor group's prompt passes by rows: each layer kind's products and exchanges, and a shadow of the down
    // product and an exchange alone and at once, printed a pass and rank
    Known {
        name: "nvidia-tp-overlap-probe",
        takes: Takes::Nothing,
        backend: Instrumented::Nvidia,
    },
    // Gemma 4's DFlash drafter on NVIDIA: a prompt capture's largest tap and its values past half precision, and every
    // draft's position, anchor and proposals (`tenta drafter_taps ...`, `tenta drafter_draft ...`)
    Known {
        name: "nvidia-drafter-trace",
        takes: Takes::Nothing,
        backend: Instrumented::Nvidia,
    },
    // the serving round gate's speculation decisions, printed
    Known {
        name: "speculation-gate-trace",
        takes: Takes::Nothing,
        backend: Instrumented::Serving,
    },
    // Whisper's encoder, prompt and decode times, printed
    Known {
        name: "whisper-timing",
        takes: Takes::Nothing,
        backend: Instrumented::Serving,
    },
    // the declared probe: every step's largest logit suppressed, so the committed token is the
    // runner-up (proves the token is selected from the row)
    Known {
        name: "suppress-row-argmax",
        takes: Takes::Nothing,
        backend: Instrumented::Host,
    },
    // a `gate-device` cell shorter than the profile, or without board sensors: a diagnostic
    Known {
        name: "gate-short",
        takes: Takes::Nothing,
        backend: Instrumented::Host,
    },
    // a tensor group's pool is cut by the per-rank ledger (each rank its own figures, one block id space) and its
    // ranks' spare bytes printed, until the one-budget pool kind is the host's own (memory plan S2)
    Known {
        name: "rank-ledger",
        takes: Takes::Nothing,
        backend: Instrumented::Host,
    },
    // the gate's per-pass trace (host counters, clocks, step gaps)
    Known {
        name: "gate-trace",
        takes: Takes::Nothing,
        backend: Instrumented::Host,
    },
    // beside gate-trace, every pass's step series appended to `=<file>`
    Known {
        name: "gate-trace-steps",
        takes: Takes::Path,
        backend: Instrumented::Host,
    },
    // `quality` prints every position's scored token beside the two largest logits
    Known {
        name: "quality-rows",
        takes: Takes::Nothing,
        backend: Instrumented::Host,
    },
    // `serve` sends no warm-up request before its first client
    Known {
        name: "no-warmup",
        takes: Takes::Nothing,
        backend: Instrumented::Host,
    },
    // a newcomer does not wait for an in-flight leader's prefix publication (measurement only)
    Known {
        name: "no-prefix-leader-hold",
        takes: Takes::Nothing,
        backend: Instrumented::Host,
    },
    // `serve` prints every prompt call's stated pass cost against what it took (ADR-0069 step 6 S6-1d), where the
    // backend states a row
    Known {
        name: "pass-cost",
        takes: Takes::Nothing,
        backend: Instrumented::Host,
    },
    // `serve` prints a line for every packed prompt call: chunks, rows, decoders waiting, budget, cut or whole (ABI 82)
    Known {
        name: "packed-calls",
        takes: Takes::Nothing,
        backend: Instrumented::Host,
    },
    // every step's five largest logits printed
    Known {
        name: "top5-logits",
        takes: Takes::Nothing,
        backend: Instrumented::Host,
    },
    // `run --tensors` serves its frame `=<n>` times, each wall clock printed
    Known {
        name: "graph-repeat",
        takes: Takes::Number,
        backend: Instrumented::Host,
    },
    // `run --tensors` binds a graph's free input symbols, `=<name=value[+name=value]>`
    Known {
        name: "graph-symbols",
        takes: Takes::Text,
        backend: Instrumented::Host,
    },
    // the Apple GPU hybrid engine writes the target's residuals at the DSpine target layers, every
    // request into `=<dir>/<n>`, for the CPU DSpine oracle (TF-P02-104, Apple DSpine slice A1)
    Known {
        name: "dump-features",
        takes: Takes::Path,
        backend: Instrumented::AppleGpu,
    },
    // Gemma 4's residual stream after each layer's attention sum and output, the rows a pass answers, into <dir>
    Known {
        name: "gemma4-layers",
        takes: Takes::Path,
        backend: Instrumented::CpuAndAppleGpu,
    },
    // with gemma4-layers, each layer's distance from another run's directory of the same passes, printed
    Known {
        name: "gemma4-layers-against",
        takes: Takes::Path,
        backend: Instrumented::CpuAndAppleGpu,
    },
];

/// One named instrument and what was written after its `=`.
#[derive(Clone, Debug, PartialEq)]
struct Named {
    known: &'static Known,
    number: Option<f64>,
    text: Option<String>,
}

/// **The instruments a run switched on**: a validated list of known names, each at most once, with
/// the number written after `=` where its row takes one.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Diagnostics {
    named: Vec<Named>,
}

impl Diagnostics {
    /// Parses the value of `--diagnostics`.
    ///
    /// # Errors
    ///
    /// An empty list or item, an unknown name, a name written twice, a value on a name that takes
    /// none, or a value that is not a finite number, each named.
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let mut named: Vec<Named> = Vec::new();
        for item in text.split(',') {
            let item = item.trim();
            if item.is_empty() {
                return Err(format!("--diagnostics {text}: an empty name in the list"));
            }
            let (name, value) = match item.split_once('=') {
                Some((name, value)) => (name.trim(), Some(value.trim())),
                None => (item, None),
            };
            let Some(known) = KNOWN.iter().find(|known| known.name == name) else {
                return Err(format!(
                    "--diagnostics: {name} is not a diagnostic (known: {})",
                    KNOWN
                        .iter()
                        .map(|known| known.name)
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            };
            if named.iter().any(|held| held.known.name == name) {
                return Err(format!("--diagnostics: {name} is named twice"));
            }
            let number = match (known.takes, value) {
                (Takes::Nothing, Some(value)) => {
                    return Err(format!(
                        "--diagnostics: {name} takes no value ({name}={value} is refused)"
                    ));
                }
                (Takes::Number, None) => {
                    return Err(format!("--diagnostics: {name} takes a value ({name}=<n>)"));
                }
                (Takes::Path, None | Some("")) => {
                    return Err(format!(
                        "--diagnostics: {name} takes a path ({name}=<path>)"
                    ));
                }
                (Takes::Text, None | Some("")) => {
                    return Err(format!(
                        "--diagnostics: {name} takes a value ({name}=<value>)"
                    ));
                }
                (Takes::Path | Takes::Text, Some(text)) => {
                    named.push(Named {
                        known,
                        number: None,
                        text: Some(text.to_owned()),
                    });
                    continue;
                }
                (_, None) => None,
                (_, Some(value)) => match value.parse::<f64>() {
                    Ok(number) if number.is_finite() => Some(number),
                    _ => {
                        return Err(format!(
                            "--diagnostics: {name}={value} is not a finite number"
                        ));
                    }
                },
            };
            named.push(Named {
                known,
                number,
                text: None,
            });
        }
        Ok(Self { named })
    }

    /// `None` when `name` is off, `Some(None)` when it is on without a value, `Some(Some(v))` when it
    /// is on with `v`.
    pub(crate) fn get(&self, name: &str) -> Option<Option<f64>> {
        self.named
            .iter()
            .find(|held| held.known.name == name)
            .map(|held| held.number)
    }

    /// The path or text written after `name=`, when `name` takes one and is on.
    pub(crate) fn text(&self, name: &str) -> Option<&str> {
        self.named
            .iter()
            .find(|held| held.known.name == name)
            .and_then(|held| held.text.as_deref())
    }

    /// Whether `name` is on.
    pub(crate) fn is_on(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// The rows switched on, in the order written.
    pub(crate) fn rows(&self) -> impl Iterator<Item = &'static Known> + '_ {
        self.named.iter().map(|held| held.known)
    }
}

/// The run's list, kept once for this binary's own instruments ([`Instrumented::Host`]).
static KEPT: std::sync::OnceLock<Diagnostics> = std::sync::OnceLock::new();

/// **Keeps the run's list** for [`host_on`], [`host_number`] and [`host_text`], once, before any
/// command runs (`backend::enable_diagnostics`).
pub(crate) fn keep(list: &Diagnostics) {
    let _ = KEPT.set(list.clone());
}

/// Whether this binary's instrument `name` is on.
pub(crate) fn host_on(name: &str) -> bool {
    KEPT.get().is_some_and(|list| list.is_on(name))
}

/// The number written after this binary's instrument `name=`, when it is on with one.
pub(crate) fn host_number(name: &str) -> Option<f64> {
    KEPT.get().and_then(|list| list.get(name).flatten())
}

/// The text written after this binary's instrument `name=`, when it is on with one.
pub(crate) fn host_text(name: &str) -> Option<&'static str> {
    KEPT.get().and_then(|list| list.text(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The list parses into its names and values**, and absent names are off.
    #[test]
    fn a_list_of_known_names_parses() {
        let parsed = Diagnostics::parse("apple-profile=104, stage-times").expect("parsed");
        assert_eq!(parsed.get("apple-profile"), Some(Some(104.0)));
        assert_eq!(parsed.get("stage-times"), Some(None));
        assert_eq!(parsed.get("apple-graph-profile"), None);
        assert!(!parsed.is_on("apple-graph-profile"));
        let plain = Diagnostics::parse("apple-profile").expect("parsed");
        assert_eq!(plain.get("apple-profile"), Some(None));
        assert_eq!(
            plain.rows().map(|known| known.name).collect::<Vec<_>>(),
            ["apple-profile"]
        );
        assert_eq!(Diagnostics::default().get("apple-profile"), None);
        let dump = Diagnostics::parse("dump-features=/tmp/a b/p1,stage-times").expect("parsed");
        assert_eq!(dump.text("dump-features"), Some("/tmp/a b/p1"));
        assert_eq!(dump.get("dump-features"), Some(None));
        assert_eq!(dump.text("stage-times"), None);
        assert_eq!(Diagnostics::default().text("dump-features"), None);
    }

    /// **The AMD device stamps are rows of the table** (TF-P02-104: they were environment
    /// variables): `gpu-stamps`, `timing-grid` and `gpu-timeline=<harvest>` parse, the timeline needs
    /// its harvest and is refused by name without the stamps or with a harvest that is no whole
    /// number, before anything is switched on.
    #[test]
    fn the_device_stamps_are_rows_of_the_table() {
        let on = Diagnostics::parse("gpu-stamps,gpu-timeline=40,timing-grid").expect("parsed");
        assert!(on.is_on("gpu-stamps") && on.is_on("timing-grid"));
        assert_eq!(on.get("gpu-timeline"), Some(Some(40.0)));
        assert!(
            Diagnostics::parse("gpu-timeline").is_err(),
            "a harvest is required"
        );
        for text in [
            "gpu-timeline=3",
            "gpu-stamps,gpu-timeline=1.5",
            "gpu-stamps,gpu-timeline=-2",
        ] {
            let list = Diagnostics::parse(text).expect("parsed");
            let refused = crate::backend::enable_diagnostics(&list).expect_err(text);
            assert!(refused.contains("gpu-timeline"), "{text}: {refused}");
        }
    }

    /// **The NVIDIA tensor group's fault is a row of the table** (it was the environment variable
    /// `TENTA_NVIDIA_TP_FAULT`): `nvidia-tp-fault=<rank:epoch>` parses, and a fault that is no `rank:epoch` is refused by
    /// name before anything is switched on.
    ///
    /// **Mutation** (built with the `nvidia` feature on Linux or Windows, where the rows reach the backend; without it
    /// every case is refused as an instrument of a backend this binary lacks, so the refusals hold but prove no parse).
    /// Drop the backend's parse of the fault: a case passes.
    #[test]
    fn the_nvidia_tensor_group_fault_is_a_row_of_the_table() {
        let on = Diagnostics::parse("nvidia-tp-fault=2:552").expect("parsed");
        assert_eq!(on.text("nvidia-tp-fault"), Some("2:552"));
        assert!(
            Diagnostics::parse("nvidia-tp-fault").is_err(),
            "a rank and epoch are required"
        );
        for (text, named) in [
            ("nvidia-tp-fault=2", "nvidia-tp-fault"),
            ("nvidia-tp-fault=two:552", "nvidia-tp-fault"),
            ("nvidia-tp-fault=2:-1", "nvidia-tp-fault"),
        ] {
            let list = Diagnostics::parse(text).expect("parsed");
            let refused = crate::backend::enable_diagnostics(&list).expect_err(text);
            assert!(refused.contains(named), "{text}: {refused}");
        }
    }

    /// **Every malformed list is refused by name.**
    ///
    /// **Mutation.** Drop the twice check, or accept a value on a plain name: a case passes.
    #[test]
    fn a_malformed_list_is_refused_by_name() {
        for (text, named) in [
            ("", "empty"),
            ("stage-times,", "empty"),
            ("no-such-thing", "no-such-thing is not a diagnostic"),
            ("stage-times,stage-times", "named twice"),
            ("apple-profile,apple-profile=3", "named twice"),
            ("stage-times=1", "takes no value"),
            ("apple-graph-profile=on", "takes no value"),
            ("apple-profile=fast", "not a finite number"),
            ("apple-profile=inf", "not a finite number"),
            ("verify-width", "takes a value"),
            ("round-clock=2", "takes no value"),
            ("dump-features", "takes a path"),
            ("dump-features=", "takes a path"),
            ("dump-features=a,dump-features=b", "named twice"),
        ] {
            let refused = Diagnostics::parse(text).expect_err(text);
            assert!(refused.contains(named), "{text}: {refused}");
        }
    }

    /// **`stage-times` is a row of the CPU's and the Apple GPU's, off unless written**: the table names it
    /// for both hybrid engines, the reference lists it under the CPU, and a list that does not name it leaves it off.
    ///
    /// **Mutation.** Put the row back as the Apple GPU's alone, or drop the CPU's reference line: this fails.
    #[test]
    fn the_stage_times_are_a_cpu_row_and_off_by_default() {
        let row = KNOWN
            .iter()
            .find(|known| known.name == "stage-times")
            .expect("a row");
        assert_eq!(row.backend, Instrumented::CpuAndAppleGpu);
        assert!(!Diagnostics::default().is_on("stage-times"));
        assert!(
            !Diagnostics::parse("hot-trace")
                .expect("parsed")
                .is_on("stage-times")
        );
        let cpu = crate::help::reference()
            .split_once("                     CPU:\n")
            .expect("a CPU section in the reference")
            .1;
        assert!(
            cpu.starts_with("                     stage-times  "),
            "{cpu}"
        );
    }

    /// **The table names each instrument once, and the reference describes each as it is written.**
    ///
    /// **Mutation.** Append a row without its reference line: this fails.
    #[test]
    fn every_known_name_is_one_row_and_in_the_reference() {
        for (index, known) in KNOWN.iter().enumerate() {
            assert!(
                KNOWN[index + 1..]
                    .iter()
                    .all(|other| other.name != known.name),
                "{}",
                known.name
            );
            let written = match known.takes {
                Takes::Nothing => format!("{}  ", known.name),
                Takes::OptionalNumber => format!("{}[=<", known.name),
                Takes::Number | Takes::Path | Takes::Text => format!("{}=<", known.name),
            };
            assert!(crate::help::reference().contains(&written), "{written}");
        }
    }
}
