// =============================================================================
// File: models_cmd.rs
// Description: `tenta models list|info|pull|verify|remove`: the catalogue of downloadable models, their state in the cache, and the pinned downloads (TF-P02-137). It needs no device and no model.
// Example: tenta models pull whisper-base --json
// =============================================================================

//! **The commands over `tenta-catalog` and `tenta-fetch`.** Thin by design: the pins, the resume, the token rules and the refusals are the library's (and tested
//! there against a server on 127.0.0.1); this module chooses a plan for an entry, prints progress, and runs the conversion of an entry served only as a converted
//! file. `--json` prints one object a line (NDJSON) so the GUI can drive the same code.

use std::ffi::OsString;
use std::path::Path;
use std::process::ExitCode;

use tenta_catalog::{Acquire, ModelEntry, Pin};
use tenta_fetch::{
    CurlFetch, PullEvent, PullRefusal, Settings, State, digest_file, hex, plan_for, pull, remove,
    sources_plan_for, state_of, verify,
};
use tenta_serving::dflash::DrafterEntry;

const USAGE: &str = "\
usage: tenta models list   [--json] [--role <role>]
       tenta models info   <id> [--json]
       tenta models pull   <id>... [--json] [--keep-source]
       tenta models verify [<id>...] [--json]
       tenta models remove <id>... [--yes]
       (any of them: [--no-download] fetches nothing, [--drafter-cache <dir>] names the drafters' cache)
       tenta models path

  The cache is $TENTA_MODEL_CACHE, else the platform's cache directory (see `info`). Every file is pinned by length and SHA-256; a file that does not match is
  deleted and the command ends with the refusal's name (pin-length, pin-digest, ...). Nothing downloaded is executed. A token for a gated repository is read
  from HF_TOKEN or the hub's own token file and never printed. HF_ENDPOINT may name an https mirror.
";

/// What an id names: a model of the catalogue or a pinned drafter (which `tenta-catalog` does not carry: the drafter catalogue is in `tenta-speculative`, in reach here).
#[derive(Clone, Copy)]
enum Item {
    Model(&'static ModelEntry),
    Drafter(&'static DrafterEntry),
}

fn drafters() -> impl Iterator<Item = &'static DrafterEntry> {
    tenta_serving::dflash::CATALOGUE
        .iter()
        .filter(|entry| entry.kind.pins_files())
}

fn lookup(id: &str) -> Option<Item> {
    tenta_catalog::by_id(id)
        .map(Item::Model)
        .or_else(|| drafters().find(|entry| entry.id == id).map(Item::Drafter))
}

fn all_ids() -> impl Iterator<Item = &'static str> {
    tenta_catalog::ids().chain(drafters().map(|entry| entry.id))
}

/// What a flag-parsed command line holds.
pub(crate) struct Options {
    json: bool,
    yes: bool,
    keep_source: bool,
    role: Option<String>,
    ids: Vec<String>,
}

fn parse(words: &[OsString]) -> Result<Options, String> {
    let mut options = Options {
        json: false,
        yes: false,
        keep_source: false,
        role: None,
        ids: Vec::new(),
    };
    let mut iter = words.iter();
    while let Some(word) = iter.next() {
        let text = word.to_string_lossy();
        match text.as_ref() {
            "--json" => options.json = true,
            "--yes" => options.yes = true,
            "--keep-source" => options.keep_source = true,
            // read by `main` before anything runs (`download::forbid`)
            "--no-download" => {}
            // read where a drafter is looked up (`drafter_cache::named`)
            "--drafter-cache" => {
                iter.next()
                    .filter(|value| !value.is_empty())
                    .ok_or("--drafter-cache needs a directory")?;
            }
            "--role" => {
                options.role = Some(
                    iter.next()
                        .map(|value| value.to_string_lossy().into_owned())
                        .ok_or("--role needs a role")?,
                );
            }
            flag if flag.starts_with("--") => return Err(format!("unknown flag {flag}")),
            id => options.ids.push(id.to_owned()),
        }
    }
    Ok(options)
}

/// JSON text of a string.
fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A size as the lists print it.
fn size_text(bytes: u64) -> String {
    if bytes == 0 {
        return "-".to_owned();
    }
    const GIB: f64 = 1_073_741_824.0;
    const MIB: f64 = 1_048_576.0;
    let value = bytes as f64;
    if value >= GIB {
        format!("{:.2} GiB", value / GIB)
    } else {
        format!("{:.1} MiB", value / MIB)
    }
}

/// What the catalogue says about an id, as the commands use it.
struct Row {
    id: &'static str,
    role: &'static str,
    family: &'static str,
    bytes: u64,
    license: &'static str,
    state: String,
    pinned: Result<(), String>,
    /// Where the entry is (or would be) kept: a drafter lives in the drafter cache, not in the model cache.
    cache: String,
}

fn rows(root: &Path) -> Vec<Row> {
    all_ids()
        .filter_map(lookup)
        .map(|found| row_of(root, &found))
        .collect()
}

fn row_of(root: &Path, found: &Item) -> Row {
    match found {
        Item::Drafter(entry) => Row {
            id: entry.id,
            role: "drafter",
            family: "drafter",
            bytes: entry.files.iter().map(|file| file.bytes).sum(),
            license: entry.license,
            state: if crate::drafter_cache::cached(entry).is_some() {
                "verified".to_owned()
            } else {
                "absent".to_owned()
            },
            pinned: Ok(()),
            cache: crate::drafter_cache::directory(entry)
                .map_or_else(String::new, |directory| directory.display().to_string()),
        },
        Item::Model(entry) => {
            let (state, pinned) = match entry.pin() {
                Pin::Unpinned(why) => ("unpinned".to_owned(), Err(why.to_owned())),
                Pin::Pinned => (model_state(root, entry), Ok(())),
            };
            Row {
                id: entry.id,
                role: entry.role.as_str(),
                family: entry.family,
                bytes: entry.served_bytes().unwrap_or_else(|| entry.disk_bytes()),
                license: if entry.license.is_empty() {
                    "not recorded"
                } else {
                    entry.license
                },
                state,
                pinned,
                cache: root.join(entry.id).display().to_string(),
            }
        }
    }
}

/// **Whether an entry is complete in the cache**: a converted entry by its marker (its identity is the frozen profile's, which cannot change under it); any other by
/// the marker holding the fingerprint of the entry's present pins, so a pin set that grew is fetched again.
fn is_cached(root: &Path, entry: &'static ModelEntry) -> bool {
    if matches!(entry.source, Acquire::HostedThenConvert) {
        return converted_is_cached(root, entry);
    }
    plan_for(entry).is_ok_and(|plan| state_of(root, &plan) == State::Verified)
}

/// What the marker of a converted entry holds: the served file's length and digest, which the frozen profile fixes.
fn converted_marker(entry: &ModelEntry) -> Option<String> {
    Some(format!(
        "{}:{}",
        entry.served_bytes()?,
        hex(&entry.served_sha256()?)
    ))
}

/// **A converted entry is complete** when its marker names the profile's identity (an empty marker, an earlier version's, is accepted too) **and the served file is
/// in place at its length**: a file deleted or cut by hand does not stay "verified".
fn converted_is_cached(root: &Path, entry: &ModelEntry) -> bool {
    let directory = root.join(entry.id);
    let Ok(text) = std::fs::read_to_string(directory.join(tenta_fetch::MARKER_FILE)) else {
        return false;
    };
    let named = converted_marker(entry).is_some_and(|want| text.trim() == want)
        || text.trim().is_empty()
        || text.trim() == "every pinned file verified";
    named
        && std::fs::metadata(directory.join(entry.served_file()))
            .is_ok_and(|meta| Some(meta.len()) == entry.served_bytes())
}

/// The state of a pinned model entry in the cache: `verified` once its directory is marked, else the bytes found.
fn model_state(root: &Path, entry: &'static ModelEntry) -> String {
    if is_cached(root, entry) {
        return "verified".to_owned();
    }
    let plan = if matches!(entry.source, Acquire::HostedThenConvert) {
        sources_plan_for(entry).ok()
    } else {
        plan_for(entry).ok()
    };
    match plan.map(|plan| state_of(root, &plan)) {
        Some(State::Partial { bytes, total }) => format!("partial {bytes}/{total}"),
        _ => "absent".to_owned(),
    }
}

fn settings() -> Result<Settings, PullRefusal> {
    let mut settings = Settings::from_environment()?;
    settings.downloads_off |= !downloads_allowed();
    Ok(settings)
}

fn fail(refusal: &PullRefusal, json: bool, id: &str) {
    if json {
        println!(
            "{{\"id\":{},\"state\":\"failed\",\"refusal\":{},\"detail\":{}}}",
            quote(id),
            quote(refusal.name()),
            quote(&refusal.to_string())
        );
    } else {
        eprintln!("tenta models: {id}: {refusal}");
    }
}

/// **Whether `--model <id>` may fetch a model that is not cached**: not when `--no-download` is among the arguments (anywhere: `main` reads it first,
/// before the id is resolved while the command line is read).
/// **The word the command started again after a fetch carries** ([`fetch_pending_and_rerun`]): a
/// catalogue model it still does not find is refused, never fetched twice.
pub(crate) const FETCHED_FLAG: &str = "--models-fetched";

pub(crate) fn downloads_allowed() -> bool {
    !tenta_fetch::download::forbidden()
}

/// **The file or directory a served entry lives in**, once it is in the cache: its one file, or its directory when it has several.
fn served_path(root: &Path, entry: &ModelEntry) -> std::path::PathBuf {
    let directory = root.join(entry.id);
    match entry.source {
        Acquire::Direct(Some(repository)) | Acquire::Bundle(repository) => match repository.files {
            // a model taken out of an archive is served from the extracted file
            _ if !repository.extract.is_empty() => directory.join(repository.extract[0].output),
            [only] => directory.join(only.path),
            // a Piper voice is served from its `.onnx`, its `.onnx.json` beside it
            files if entry.family == "piper" => files
                .iter()
                .find(|file| file.path.ends_with(".onnx"))
                .map_or(directory.clone(), |file| directory.join(file.path)),
            _ => directory,
        },
        Acquire::HostedThenConvert | Acquire::Direct(None) => directory.join(entry.served_file()),
    }
}

/// The path a `--model <id>` carries while its model is still to be fetched: the id behind a prefix no real path has. Nothing is fetched while the command line is
/// being read (a typo further along must cost no download); [`pending_ids`] finds these once it has been read to its end.
const PENDING: &str = "tenta-catalogue-pending:";

/// What a catalogue id comes to while the command line is read.
#[derive(Debug, PartialEq, Eq)]
enum Resolution {
    /// In the cache: this file or directory.
    Cached(std::path::PathBuf),
    /// Not cached, and fetching is allowed: it is fetched after the command line has been read.
    Pending,
    /// Refused, by name.
    Refused(String),
}

/// The decision, a pure function of what is known: no network, no download.
fn resolution(
    root: &Path,
    entry: &'static ModelEntry,
    downloads_allowed: bool,
    already_fetched: bool,
) -> Resolution {
    if is_cached(root, entry) {
        return Resolution::Cached(served_path(root, entry));
    }
    if let Pin::Unpinned(why) = entry.pin() {
        return Resolution::Refused(format!("no-pin: {}: {why}", entry.id));
    }
    if !downloads_allowed {
        return Resolution::Refused(format!(
            "model-not-cached: {} is not in {} and downloads are off (--no-download); run `tenta models pull {}`",
            entry.id,
            root.display(),
            entry.id
        ));
    }
    if already_fetched {
        // this process was started after the fetch and still does not find the model: say so, do not fetch again
        return Resolution::Refused(format!(
            "model-not-cached: {} was fetched and is still not complete in {}; run `tenta models verify {}`",
            entry.id,
            root.display(),
            entry.id
        ));
    }
    Resolution::Pending
}

/// **A `--model` word that is a catalogue id** becomes the cached file; any other word is not ours (`None`): a path that exists, a word with a separator, a name the
/// catalogue does not hold. An id that is not cached gets a placeholder path and **nothing is fetched here**: the command line is read to its end first, and
/// [`fetch_pending_and_rerun`] fetches what is pending and starts the command again.
///
/// # Errors
/// A `model-not-cached` refusal when it is absent and downloads are off, `no-pin` for an id without pins, and a drafter's id (not a model).
pub(crate) fn resolve_declared(
    word: &str,
) -> Result<Option<(&'static str, std::path::PathBuf)>, String> {
    if word.contains(['/', '\\']) || Path::new(word).exists() {
        return Ok(None);
    }
    let Some(found) = lookup(word) else {
        return Ok(None);
    };
    let Item::Model(entry) = found else {
        return Err(format!(
            "`{word}` is a drafter, which is fetched with the model that uses it; `tenta models pull {word}` fetches it by hand"
        ));
    };
    let root = tenta_fetch::cache_root().map_err(|refusal| refusal.to_string())?;
    let already_fetched = std::env::args_os().any(|word| word == FETCHED_FLAG);
    match resolution(&root, entry, downloads_allowed(), already_fetched) {
        Resolution::Cached(path) => Ok(Some((entry.id, path))),
        Resolution::Pending => Ok(Some((
            entry.id,
            std::path::PathBuf::from(format!("{PENDING}{}", entry.id)),
        ))),
        Resolution::Refused(message) => Err(message),
    }
}

/// **What a model still to be fetched will be to detection**, for the backend is chosen before the fetch; `None` for any other path. A voice of the catalogue
/// is one before its files are there, as it is after.
pub(crate) fn pending_kind(path: &Path) -> Option<crate::backend::DetectedModel> {
    use crate::backend::DetectedModel;
    let id = path.to_str()?.strip_prefix(PENDING)?;
    let Item::Model(entry) = lookup(id)? else {
        return None;
    };
    let graph = served_path(Path::new(""), entry)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("onnx"));
    Some(match (entry.family, graph) {
        ("piper", _) => DetectedModel::Voice,
        (_, true) => DetectedModel::Graph,
        (_, false) => DetectedModel::Other,
    })
}

/// The ids among `paths` that are still to be fetched.
pub(crate) fn pending_ids<'a>(paths: impl Iterator<Item = &'a Path>) -> Vec<String> {
    paths
        .filter_map(|path| path.to_str()?.strip_prefix(PENDING).map(str::to_owned))
        .collect()
}

/// **Fetches the models a command line named by id, then runs the same command line again** (the ids now resolve to files). Called once the command line has been
/// read without error, so a typo costs no download. The second run is told ([`FETCHED_FLAG`] on its command line) that the fetch happened, so it can never fetch again.
pub(crate) fn fetch_pending_and_rerun(ids: &[String]) -> ExitCode {
    let options = Options {
        json: false,
        yes: false,
        keep_source: false,
        role: None,
        ids: Vec::new(),
    };
    for id in ids {
        if let Some(Item::Model(entry)) = lookup(id) {
            eprintln!(
                "tenta models: {id} is not cached; downloading {} from the hub before it is served",
                size_text(entry.disk_bytes())
            );
        }
        if let Err(refusal) = pull_one(id, &options) {
            fail(&refusal, false, id);
            return ExitCode::FAILURE;
        }
    }
    let Ok(program) = std::env::current_exe() else {
        eprintln!("tenta models: the fetch is done; start the command again");
        return ExitCode::FAILURE;
    };
    match std::process::Command::new(program)
        .args(std::env::args_os().skip(1))
        .arg(FETCHED_FLAG)
        .status()
    {
        Ok(status) => ExitCode::from(
            status
                .code()
                .and_then(|c| u8::try_from(c).ok())
                .unwrap_or(1),
        ),
        Err(error) => {
            eprintln!("tenta models: starting the command again: {error}");
            ExitCode::FAILURE
        }
    }
}

/// `tenta models …`
pub(crate) fn run(words: Vec<OsString>) -> ExitCode {
    let Some((command, rest)) = words.split_first() else {
        eprint!("{USAGE}");
        return ExitCode::from(2);
    };
    let options = match parse(rest) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("tenta models: {message}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let command = command.to_string_lossy();
    match command.as_ref() {
        "list" => list(&options),
        "info" => info(&options),
        "pull" => pull_ids(&options),
        "verify" => verify_ids(&options),
        "remove" => remove_ids(&options),
        // the cache root, for the GUI to scan
        "path" => match tenta_fetch::cache_root() {
            Ok(root) => {
                println!("{}", root.display());
                ExitCode::SUCCESS
            }
            Err(refusal) => {
                eprintln!("tenta models: {refusal}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprint!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn root_or_exit() -> Result<std::path::PathBuf, ExitCode> {
    tenta_fetch::cache_root().map_err(|refusal| {
        eprintln!("tenta models: {refusal}");
        ExitCode::FAILURE
    })
}

fn list(options: &Options) -> ExitCode {
    let root = match root_or_exit() {
        Ok(root) => root,
        Err(code) => return code,
    };
    for row in rows(&root)
        .into_iter()
        .filter(|row| options.role.as_deref().is_none_or(|role| role == row.role))
    {
        if options.json {
            println!(
                "{{\"id\":{},\"role\":{},\"family\":{},\"bytes\":{},\"license\":{},\"state\":{},\"cache\":{}}}",
                quote(row.id),
                quote(row.role),
                quote(row.family),
                row.bytes,
                quote(row.license),
                quote(&row.state),
                quote(&row.cache)
            );
        } else {
            println!(
                "{:<34} {:<15} {:>10}  {:<22} {}",
                row.id,
                row.role,
                size_text(row.bytes),
                row.state,
                row.license
            );
        }
    }
    ExitCode::SUCCESS
}

/// The framing and chat template a text request to the entry is served with when the operator writes none.
fn framing_of(item: &Item) -> Option<(&'static str, &'static str)> {
    match item {
        Item::Model(entry) => entry.default_framing(),
        Item::Drafter(_) => None,
    }
}

/// The `default_framing` member of `info --json`: `null` or `{"framing":..,"chat_template":..}`.
fn framing_json(item: &Item) -> String {
    framing_of(item).map_or_else(
        || "null".to_owned(),
        |(framing, template)| {
            format!(
                "{{\"framing\":{},\"chat_template\":{}}}",
                quote(framing),
                quote(template)
            )
        },
    )
}

fn info(options: &Options) -> ExitCode {
    let [id] = options.ids.as_slice() else {
        eprint!("{USAGE}");
        return ExitCode::from(2);
    };
    let Some(found) = lookup(id) else {
        fail(&PullRefusal::UnknownId(id.clone()), options.json, id);
        return ExitCode::FAILURE;
    };
    let root = match root_or_exit() {
        Ok(root) => root,
        Err(code) => return code,
    };
    let row = row_of(&root, &found);
    let (repository, revision, files): (String, String, Vec<(String, u64, String)>) = match &found {
        Item::Drafter(entry) => (
            entry.repository.to_owned(),
            entry.revision.to_owned(),
            entry
                .files
                .iter()
                .map(|file| (file.path.to_owned(), file.bytes, file.sha256.to_owned()))
                .collect(),
        ),
        Item::Model(entry) => match plan_for(entry) {
            Ok(plan) => (
                plan.repository,
                plan.revision,
                plan.files
                    .iter()
                    .map(|file| (file.path.clone(), file.bytes, hex(&file.sha256)))
                    .collect(),
            ),
            Err(_) => (
                entry.repository().unwrap_or_default().to_owned(),
                String::new(),
                Vec::new(),
            ),
        },
    };
    let (needs, note, acquire): (&[&str], &str, &str) = match &found {
        Item::Model(entry) => (
            entry.needs,
            entry.note,
            match entry.source {
                Acquire::Direct(_) => "direct",
                Acquire::HostedThenConvert => "hosted-then-convert",
                Acquire::Bundle(_) => "bundle",
            },
        ),
        Item::Drafter(_) => (&[], "", "bundle"),
    };
    // the served file's own identity, from its profile (a converted entry's differs from its sources')
    let served = match &found {
        Item::Model(entry) => entry
            .served_bytes()
            .zip(entry.served_sha256())
            .map(|(bytes, sha)| (bytes, hex(&sha))),
        Item::Drafter(_) => None,
    };
    if options.json {
        let files_json: Vec<String> = files
            .iter()
            .map(|(path, bytes, sha)| {
                format!(
                    "{{\"path\":{},\"bytes\":{bytes},\"sha256\":{}}}",
                    quote(path),
                    quote(sha)
                )
            })
            .collect();
        println!(
            "{{\"id\":{},\"role\":{},\"family\":{},\"acquire\":{},\"bytes\":{},\"license\":{},\"state\":{},\"pinned\":{},\"repository\":{},\"revision\":{},\"cache\":{},\"served\":{},\"default_framing\":{},\"files\":[{}],\"needs\":[{}],\"note\":{}}}",
            quote(row.id),
            quote(row.role),
            quote(row.family),
            quote(acquire),
            row.bytes,
            quote(row.license),
            quote(&row.state),
            row.pinned.is_ok(),
            quote(&repository),
            quote(&revision),
            quote(&root.join(row.id).display().to_string()),
            served.as_ref().map_or_else(
                || "null".to_owned(),
                |(bytes, sha)| format!("{{\"bytes\":{bytes},\"sha256\":{}}}", quote(sha))
            ),
            framing_json(&found),
            files_json.join(","),
            needs
                .iter()
                .map(|need| quote(need))
                .collect::<Vec<_>>()
                .join(","),
            quote(note)
        );
    } else {
        println!("id:         {}", row.id);
        println!("role:       {} ({})", row.role, row.family);
        println!("acquire:    {acquire}");
        println!("size:       {}", size_text(row.bytes));
        println!("licence:    {} (information only)", row.license);
        println!("state:      {}", row.state);
        if let Err(why) = &row.pinned {
            println!("not downloadable yet (no-pin): {why}");
        }
        println!("cache:      {}", root.join(row.id).display());
        if let Some((framing, template)) = framing_of(&found) {
            println!(
                "framing:    --framing {framing} --chat-template {template} (served when the operator writes none)"
            );
        }
        if let Some((bytes, sha)) = &served {
            println!("served:     {bytes} bytes  sha256 {sha}");
        }
        if !repository.is_empty() {
            println!("repository: {repository} @ {revision}");
        }
        for (path, bytes, sha) in &files {
            println!("  {path}  {bytes} bytes  sha256 {sha}");
        }
        if !needs.is_empty() {
            println!("needs:      {}", needs.join(", "));
        }
        if !note.is_empty() {
            println!("note:       {note}");
        }
    }
    ExitCode::SUCCESS
}

/// A progress printer: a line a second for a person, an object a line for `--json`.
fn printer(json: bool) -> impl FnMut(&PullEvent) {
    let mut last = std::time::Instant::now() - std::time::Duration::from_secs(10);
    let mut previous: Option<(String, u64, std::time::Instant)> = None;
    move |event: &PullEvent| {
        if json {
            println!(
                "{{\"id\":{},\"file\":{},\"bytes\":{},\"total\":{},\"files_done\":{},\"files_total\":{},\"state\":{}}}",
                quote(&event.id),
                quote(&event.file),
                event.bytes,
                event.total,
                event.files_done,
                event.files_total,
                quote(event.state)
            );
            return;
        }
        let quiet = event.state == "fetching" && last.elapsed() < std::time::Duration::from_secs(1);
        if quiet {
            return;
        }
        last = std::time::Instant::now();
        let speed = previous
            .as_ref()
            .filter(|(file, _, _)| *file == event.file && event.state == "fetching")
            .map(|(_, bytes, at)| {
                let seconds = at.elapsed().as_secs_f64().max(0.001);
                event.bytes.saturating_sub(*bytes) as f64 / seconds / 1_048_576.0
            });
        previous = Some((event.file.clone(), event.bytes, std::time::Instant::now()));
        let percent = if event.total == 0 {
            100.0
        } else {
            event.bytes as f64 * 100.0 / event.total as f64
        };
        eprintln!(
            "pull {} [{}/{}] {} {} / {} {:.0} %{}",
            event.id,
            (event.files_done + 1).min(event.files_total),
            event.files_total,
            event.state,
            size_text(event.bytes),
            size_text(event.total),
            percent,
            speed.map_or_else(String::new, |mib| format!(" {mib:.1} MiB/s"))
        );
    }
}

fn pull_ids(options: &Options) -> ExitCode {
    if options.ids.is_empty() {
        eprint!("{USAGE}");
        return ExitCode::from(2);
    }
    let mut code = ExitCode::SUCCESS;
    for id in &options.ids {
        if let Err(refusal) = pull_one(id, options) {
            fail(&refusal, options.json, id);
            code = ExitCode::FAILURE;
        } else if options.json {
            println!("{{\"id\":{},\"state\":\"verified\"}}", quote(id));
        } else {
            println!("tenta models: {id} is in the cache and verified");
        }
    }
    code
}

/// Pulls one id, converting where the entry is served only as a converted file.
pub(crate) fn pull_one(id: &str, options: &Options) -> Result<(), PullRefusal> {
    let found = lookup(id).ok_or_else(|| PullRefusal::UnknownId(id.to_owned()))?;
    let settings = settings()?;
    let mut progress = printer(options.json);
    match found {
        Item::Drafter(entry) => crate::drafter_cache::ensure(entry)
            .map(|_| ())
            .map_err(|error| PullRefusal::Io(error.to_string())),
        Item::Model(entry) => {
            if let Pin::Unpinned(why) = entry.pin() {
                return Err(PullRefusal::NoPin(format!("{id}: {why}")));
            }
            if !matches!(entry.source, Acquire::HostedThenConvert) {
                let plan = plan_for(entry)?;
                return pull(&plan, &settings, &mut CurlFetch, &mut progress).map(|_| ());
            }
            pull_converted(entry, &settings, options, &mut progress)
        }
    }
}

fn pull_converted(
    entry: &'static ModelEntry,
    settings: &Settings,
    options: &Options,
    progress: &mut dyn tenta_fetch::Progress,
) -> Result<(), PullRefusal> {
    let directory = settings.root.join(entry.id);
    // one conversion of an entry at a time, across processes: the sources' own lock covers only their download
    std::fs::create_dir_all(&settings.root).map_err(PullRefusal::from)?;
    let guard = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(settings.root.join(format!("{}.convert.lock", entry.id)))
        .map_err(PullRefusal::from)?;
    guard.lock().map_err(PullRefusal::from)?;
    if converted_is_cached(&settings.root, entry) {
        return Ok(());
    }
    let served = entry.served_file();
    let profile = entry
        .profile
        .ok_or_else(|| PullRefusal::NoPin(format!("{} has no profile", entry.id)))?;
    // the project's own copy of the served file first, when one is configured
    if tenta_catalog::HOSTED.configured() {
        let plan = plan_for(entry)?;
        match pull(&plan, settings, &mut CurlFetch, progress) {
            Ok(_) => return Ok(()),
            Err(
                refusal @ (PullRefusal::DiskSpace { .. }
                | PullRefusal::PinDigest { .. }
                | PullRefusal::PinLength { .. }),
            ) => {
                return Err(refusal);
            }
            Err(other) => {
                eprintln!(
                    "tenta models: {}: the hosted copy was not used ({other}); converting from the pinned sources",
                    entry.id
                );
            }
        }
    }
    let sources = sources_plan_for(entry)?;
    // room for the sources and the file made from them
    let need = entry.disk_bytes().saturating_add(entry.disk_bytes() / 20);
    let free = (settings.free_space)(&settings.root).map_err(PullRefusal::from)?;
    if free < need {
        return Err(PullRefusal::DiskSpace { need, free });
    }
    let source_dir = pull(&sources, settings, &mut CurlFetch, progress)?;
    std::fs::create_dir_all(&directory).map_err(PullRefusal::from)?;
    let output = directory.join(&served);
    if !options.json {
        eprintln!(
            "tenta models: {}: converting the pinned sources (this takes a while)",
            entry.id
        );
    }
    let report = tenta_serving::convert::convert_fetched(profile, &source_dir, &output)
        .map_err(|error| PullRefusal::Io(format!("the conversion of {}: {error}", entry.id)))?;
    if !report.matches_profile {
        drop(std::fs::remove_file(&output));
        return Err(PullRefusal::PinDigest {
            file: served,
            want: hex(&profile.sha256()),
            got: hex(&report.sha256),
        });
    }
    std::fs::write(
        directory.join(tenta_fetch::MARKER_FILE),
        converted_marker(entry).unwrap_or_default(),
    )
    .map_err(PullRefusal::from)?;
    if !options.keep_source {
        drop(remove(&settings.root, &sources.id));
    }
    Ok(())
}

fn verify_ids(options: &Options) -> ExitCode {
    let root = match root_or_exit() {
        Ok(root) => root,
        Err(code) => return code,
    };
    let ids: Vec<String> = if options.ids.is_empty() {
        all_ids()
            .filter(|id| root.join(id).join(tenta_fetch::MARKER_FILE).is_file())
            .map(str::to_owned)
            .collect()
    } else {
        options.ids.clone()
    };
    let mut code = ExitCode::SUCCESS;
    for id in &ids {
        let result = verify_one(&root, id);
        match result {
            Ok(()) if options.json => println!("{{\"id\":{},\"state\":\"verified\"}}", quote(id)),
            Ok(()) => println!("{id}: verified"),
            Err(refusal) => {
                fail(&refusal, options.json, id);
                code = ExitCode::FAILURE;
            }
        }
    }
    code
}

fn verify_one(root: &Path, id: &str) -> Result<(), PullRefusal> {
    let found = lookup(id).ok_or_else(|| PullRefusal::UnknownId(id.to_owned()))?;
    if !root.join(id).join(tenta_fetch::MARKER_FILE).is_file() {
        return Err(PullRefusal::Io(format!("{id} is not in the cache")));
    }
    match found {
        Item::Model(entry) if matches!(entry.source, Acquire::HostedThenConvert) => {
            let (want_bytes, want_sha) = entry
                .served_bytes()
                .zip(entry.served_sha256())
                .ok_or_else(|| PullRefusal::NoPin(format!("{id} has no profile")))?;
            let file = entry.served_file();
            let (bytes, digest) = digest_file(&root.join(id).join(&file))?;
            if bytes != want_bytes {
                return Err(PullRefusal::PinLength {
                    file,
                    want: want_bytes,
                    got: bytes,
                });
            }
            if digest != want_sha {
                return Err(PullRefusal::PinDigest {
                    file,
                    want: hex(&want_sha),
                    got: hex(&digest),
                });
            }
            Ok(())
        }
        Item::Drafter(entry) => crate::drafter_cache::cached(entry)
            .map(|_| ())
            .ok_or_else(|| PullRefusal::Io(format!("{id} is not in the drafter cache"))),
        Item::Model(entry) => verify(root, &plan_for(entry)?),
    }
}

fn remove_ids(options: &Options) -> ExitCode {
    if options.ids.is_empty() {
        eprint!("{USAGE}");
        return ExitCode::from(2);
    }
    let root = match root_or_exit() {
        Ok(root) => root,
        Err(code) => return code,
    };
    let mut code = ExitCode::SUCCESS;
    for id in &options.ids {
        if lookup(id).is_none() {
            fail(&PullRefusal::UnknownId(id.clone()), false, id);
            code = ExitCode::FAILURE;
            continue;
        }
        if matches!(lookup(id), Some(Item::Drafter(_))) {
            eprintln!(
                "tenta models: {id} is a drafter; it lives in the drafter cache (--drafter-cache) and is deleted by removing its directory there"
            );
            code = ExitCode::FAILURE;
            continue;
        }
        if !options.yes {
            eprintln!(
                "tenta models: remove would delete {} (and its sources); pass --yes to do it",
                root.join(id).display()
            );
            code = ExitCode::from(2);
            continue;
        }
        let result = remove(&root, id).and_then(|()| remove(&root, &format!("{id}.sources")));
        match result {
            Ok(()) => println!("tenta models: {id} removed"),
            Err(refusal) => {
                fail(&refusal, false, id);
                code = ExitCode::FAILURE;
            }
        }
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **`info --json` carries the catalogue's default framing**, which the HTTP harnesses read instead of hard-coding one.
    #[test]
    fn info_names_the_default_framing_of_an_encoder_and_none_for_a_chat_model() {
        let gemma = lookup("embeddinggemma2-q8").expect("an entry");
        assert_eq!(
            framing_json(&gemma),
            "{\"framing\":\"as-model-declares\",\"chat_template\":\"none\"}"
        );
        let jina = lookup("qwen3-reranker-0.6b-q8").expect("an entry");
        assert_eq!(
            framing_json(&jina),
            "{\"framing\":\"none-added\",\"chat_template\":\"none\"}"
        );
        assert_eq!(
            framing_json(&lookup("bielik-7b-q4km").expect("an entry")),
            "null"
        );
    }

    fn words(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    /// **The command line is read as documented**, and an unknown flag is a usage error rather than an id.
    #[test]
    fn the_arguments_are_read_as_documented() {
        let options =
            parse(&words(&["a", "--json", "b", "--role", "chat", "--yes"])).expect("parsed");
        assert!(options.json && options.yes && !options.keep_source);
        assert_eq!(options.ids, vec!["a".to_owned(), "b".to_owned()]);
        assert_eq!(options.role.as_deref(), Some("chat"));
        assert!(parse(&words(&["--role"])).is_err());
        assert!(parse(&words(&["--nope"])).is_err());
    }

    /// **JSON text is escaped**, so an id, a note or a refusal with a quote cannot break the line.
    #[test]
    fn json_text_is_escaped() {
        assert_eq!(quote("a\"b\\c\nd"), "\"a\\\"b\\\\c\\nd\"");
        assert_eq!(quote("\u{1}"), "\"\\u0001\"");
        assert_eq!(size_text(1_610_612_736), "1.50 GiB");
        assert_eq!(size_text(5_242_880), "5.0 MiB");
        assert_eq!(size_text(0), "-");
    }

    /// **The listing covers the catalogue and the drafters, every row once, and says why an unpinned entry is not downloadable.**
    #[test]
    fn the_rows_cover_every_id_once() {
        let root = std::env::temp_dir().join("tenta-models-test-no-cache");
        let all = rows(&root);
        assert_eq!(all.len(), all_ids().count());
        let whisper = all
            .iter()
            .find(|row| row.id == "qwen3.6-nvfp4")
            .expect("listed");
        assert_eq!(whisper.state, "unpinned");
        assert!(whisper.pinned.is_err());
        let ids: std::collections::BTreeSet<_> = all.iter().map(|row| row.id).collect();
        assert_eq!(ids.len(), all.len());
    }

    /// **Every drafter that pins files is listed beside the models, under an id no model has**; an MTP head downloads nothing and is not listed.
    #[test]
    fn the_drafters_are_listed_beside_the_models() {
        let mut found = 0;
        for drafter in drafters() {
            found += 1;
            assert!(tenta_catalog::by_id(drafter.id).is_none(), "{}", drafter.id);
            assert!(matches!(lookup(drafter.id), Some(Item::Drafter(_))));
            assert!(all_ids().any(|id| id == drafter.id));
        }
        assert!(found >= 1);
        assert!(lookup("mtp-qwen38-27b").is_none());
        assert!(matches!(lookup("whisper-base"), Some(Item::Model(_))));
    }

    /// **A word that is a path, has a separator or names nothing is not a catalogue id; a drafter's id is refused; with downloads off an uncached id is refused
    /// by name before any network call.** (The environment is read once and not changed here: the case with downloads off is the unpinned id, which is refused
    /// before the switch is looked at.)
    #[test]
    fn a_model_word_is_resolved_only_when_it_is_an_id() {
        assert_eq!(resolve_declared("/srv/q.gguf"), Ok(None));
        assert_eq!(resolve_declared("C:\\models\\q.gguf"), Ok(None));
        assert_eq!(resolve_declared("no-such-model-anywhere"), Ok(None));
        let drafter = drafters().next().expect("a drafter").id;
        assert!(
            resolve_declared(drafter)
                .expect_err("not a model")
                .contains("drafter")
        );
        let unpinned = resolve_declared("qwen3.6-nvfp4").expect_err("unpinned");
        assert!(unpinned.starts_with("no-pin: qwen3.6-nvfp4"), "{unpinned}");
    }

    /// **Reading the command line never touches the network**: an uncached, pinned id is `Pending` (a placeholder path, nothing fetched), so a typo further along
    /// the line is found before any download; with downloads off it is refused by name; after a fetch that did not complete it is refused rather than fetched
    /// again; a cached one is its file.
    #[test]
    fn an_uncached_id_is_pending_not_fetched() {
        let root = std::env::temp_dir().join("tenta-models-test-empty-cache");
        let entry = tenta_catalog::by_id("whisper-tiny").expect("an entry");
        assert_eq!(resolution(&root, entry, true, false), Resolution::Pending);
        let off = resolution(&root, entry, false, false);
        assert!(
            matches!(&off, Resolution::Refused(m) if m.starts_with("model-not-cached: whisper-tiny")),
            "{off:?}"
        );
        let again = resolution(&root, entry, true, true);
        assert!(
            matches!(&again, Resolution::Refused(m) if m.contains("still not complete")),
            "{again:?}"
        );
        let unpinned = tenta_catalog::by_id("qwen3.6-nvfp4").expect("an entry");
        assert!(
            matches!(resolution(&root, unpinned, true, false), Resolution::Refused(m) if m.starts_with("no-pin"))
        );
        // the placeholder is found once the line is read, and only that
        let placeholder = std::path::PathBuf::from(format!("{PENDING}whisper-tiny"));
        let real = std::path::PathBuf::from("/srv/q.gguf");
        assert_eq!(
            pending_ids([placeholder.as_path(), real.as_path()].into_iter()),
            vec!["whisper-tiny".to_owned()]
        );
    }

    /// **A model still to be fetched is known for what it will be**: a Piper voice is a voice before its files are there, a Whisper model is neither a voice nor
    /// a graph; a path that is no placeholder has no such answer.
    #[test]
    fn a_pending_id_is_known_for_what_it_will_be() {
        use crate::backend::DetectedModel;
        let pending = |id: &str| std::path::PathBuf::from(format!("{PENDING}{id}"));
        assert_eq!(
            pending_kind(&pending("piper-pl_pl-darkman-medium")),
            Some(DetectedModel::Voice)
        );
        assert_eq!(pending_kind(&pending("yunet")), Some(DetectedModel::Graph));
        assert_eq!(
            pending_kind(&pending("whisper-tiny")),
            Some(DetectedModel::Other)
        );
        assert_eq!(
            pending_kind(&pending("supertonic-3")),
            Some(DetectedModel::Other)
        );
        assert_eq!(pending_kind(Path::new("/srv/voice.onnx")), None);
        assert_eq!(pending_kind(&pending("no-such-model")), None);
    }

    /// **An id that is not in the catalogue is refused by name before anything is fetched.**
    #[test]
    fn an_unknown_id_is_refused_by_name() {
        let options = parse(&words(&["pull", "nope"])).expect("parsed");
        let refused = pull_one("nope", &options).expect_err("unknown");
        assert_eq!(refused.name(), "unknown-id");
    }
}
