// =============================================================================
// File: lib.rs
// Description: Deterministic parser and validator for task cards, the roadmap, and references.
// Example: validate_repository(Path::new("."))
// =============================================================================

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

mod fixture_edges;

const ALLOWED_STATUSES: &[&str] = &[
    "draft",
    "ready",
    "in_progress",
    "blocked",
    "review",
    "contract",
    "done",
    "cancelled",
    "superseded",
];

const REQUIRED_FIELDS: &[&str] = &[
    "id",
    "title",
    "status",
    "phase",
    "task_type",
    "owner_role",
    "depends_on",
    "architecture_refs",
    "decision_refs",
    "code_scope",
    "evidence_required",
    "updated_at",
];

const REQUIRED_SECTIONS: &[&str] = &[
    "Goal",
    "Deliverable",
    "Required context",
    "Scope",
    "Out of scope",
    "Contracts and invariants",
    "Execution plan",
    "Definition of Ready",
    "Acceptance criteria",
    "Verification",
    "Required evidence",
    "Risks and questions",
    "Resume state",
    "Outcome",
    "Log",
];

#[derive(Debug)]
pub enum ValidatorError {
    Io(io::Error),
    Usage(String),
}

impl fmt::Display for ValidatorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "{error}"),
            Self::Usage(message) => write!(formatter, "{message}"),
        }
    }
}

impl std::error::Error for ValidatorError {}

impl From<io::Error> for ValidatorError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct ValidationError {
    pub path: PathBuf,
    pub line: usize,
    pub code: &'static str,
    pub message: String,
}

impl fmt::Display for ValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}:{} [{}] {}",
            self.path.display(),
            self.line,
            self.code,
            self.message
        )
    }
}

#[derive(Clone, Debug)]
struct Field {
    values: Vec<String>,
    line: usize,
}

#[derive(Clone, Debug)]
struct Section {
    line: usize,
    body: Vec<(usize, String)>,
}

#[derive(Clone, Debug)]
struct Task {
    relative_path: PathBuf,
    fields: BTreeMap<String, Field>,
    sections: BTreeMap<String, Section>,
}

impl Task {
    fn field(&self, name: &str) -> Option<&Field> {
        self.fields.get(name)
    }

    fn scalar(&self, name: &str) -> Option<&str> {
        self.field(name)
            .and_then(|field| field.values.first())
            .map(String::as_str)
    }

    fn list(&self, name: &str) -> &[String] {
        self.field(name)
            .map(|field| field.values.as_slice())
            .unwrap_or_default()
    }

    fn id(&self) -> &str {
        self.scalar("id").unwrap_or("")
    }

    fn status(&self) -> &str {
        self.scalar("status").unwrap_or("")
    }
}

#[derive(Clone, Debug)]
struct RoadmapEntry {
    id: String,
    path: PathBuf,
    canonical_path: Option<PathBuf>,
    checked: bool,
    status: String,
    line: usize,
}

#[derive(Clone, Debug)]
struct ArchitectureIndexRow {
    id: String,
    line: usize,
}

#[derive(Clone, Debug)]
enum TargetError {
    Missing,
    LexicalOutside,
    CanonicalOutside,
    InvalidEncoding,
    Io(String),
}

pub fn validate_repository(root: &Path) -> Result<Vec<ValidationError>, ValidatorError> {
    let root = fs::canonicalize(root)?;
    let mut errors = Vec::new();
    let task_paths = collect_markdown_files(&root.join("tasks"), true)?;
    let mut tasks = Vec::with_capacity(task_paths.len());

    for path in task_paths {
        let relative_path = relative_to(&root, &path);
        match parse_task(&path, relative_path.clone()) {
            Ok(task) => tasks.push(task),
            Err(mut parse_errors) => errors.append(&mut parse_errors),
        }
    }

    tasks.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    validate_task_fields(&root, &tasks, &mut errors);
    validate_unique_ids(&tasks, &mut errors);
    validate_dependencies(&tasks, &mut errors);
    validate_owners(&tasks, &mut errors);
    validate_architecture_refs(&root, &tasks, &mut errors)?;
    validate_decision_refs(&root, &tasks, &mut errors)?;
    validate_roadmap(&root, &tasks, &mut errors)?;
    validate_local_links(&root, &mut errors)?;
    validate_one_definition_per_concept(&root, &mut errors)?;
    validate_measured_path(&root, &mut errors)?;
    validate_shipped_crates(&root, &tasks, &mut errors)?;
    validate_declared_surface(&root, &mut errors)?;
    fixture_edges::validate_fixture_feature_edges(&root, &mut errors)?;
    validate_no_committed_credentials(&root, &mut errors);

    errors.sort();
    errors.dedup();
    Ok(errors)
}

fn collect_markdown_files(
    directory: &Path,
    exclude_support_files: bool,
) -> io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    if !directory.is_dir() {
        return Ok(files);
    }

    let mut entries = fs::read_dir(directory)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            files.extend(collect_markdown_files(&path, exclude_support_files)?);
        } else if file_type.is_file()
            && path.extension().and_then(|value| value.to_str()) == Some("md")
        {
            let name = path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or("");
            if !exclude_support_files || (name != "README.md" && name != "_template.md") {
                files.push(path);
            }
        }
    }
    Ok(files)
}

fn relative_to(root: &Path, path: &Path) -> PathBuf {
    path.strip_prefix(root).unwrap_or(path).to_path_buf()
}

/// A path as the reports spell it: `/` between components whatever the platform's separator is.
fn slashed(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

fn parse_task(path: &Path, relative_path: PathBuf) -> Result<Task, Vec<ValidationError>> {
    let content = match fs::read_to_string(path) {
        Ok(content) => content,
        Err(error) => {
            return Err(vec![validation_error(
                &relative_path,
                1,
                "E001",
                format!("cannot read task card: {error}"),
            )]);
        }
    };
    let lines = content.lines().collect::<Vec<_>>();
    let mut errors = Vec::new();
    if lines.first().copied() != Some("---") {
        errors.push(validation_error(
            &relative_path,
            1,
            "E002",
            "missing opening frontmatter delimiter",
        ));
        return Err(errors);
    }

    let closing = lines
        .iter()
        .enumerate()
        .skip(1)
        .find_map(|(index, line)| (*line == "---").then_some(index));
    let Some(closing) = closing else {
        errors.push(validation_error(
            &relative_path,
            1,
            "E003",
            "missing closing frontmatter delimiter",
        ));
        return Err(errors);
    };

    let fields = parse_frontmatter(&lines[1..closing], &relative_path, &mut errors);
    let sections = parse_sections(
        &lines[(closing + 1)..],
        closing + 2,
        &relative_path,
        &mut errors,
    );
    if errors.is_empty() {
        Ok(Task {
            relative_path,
            fields,
            sections,
        })
    } else {
        Err(errors)
    }
}

fn parse_frontmatter(
    lines: &[&str],
    path: &Path,
    errors: &mut Vec<ValidationError>,
) -> BTreeMap<String, Field> {
    let mut fields = BTreeMap::<String, Field>::new();
    let mut active_list: Option<String> = None;

    for (index, line) in lines.iter().enumerate() {
        let line_number = index + 2;
        if let Some(value) = line.strip_prefix("  - ") {
            if let Some(name) = &active_list {
                if let Some(field) = fields.get_mut(name) {
                    field.values.push(unquote(value.trim()).to_string());
                }
            } else {
                errors.push(validation_error(
                    path,
                    line_number,
                    "E004",
                    "list item does not belong to any field",
                ));
            }
            continue;
        }

        let Some((name, raw_value)) = line.split_once(':') else {
            errors.push(validation_error(
                path,
                line_number,
                "E005",
                "invalid frontmatter row",
            ));
            active_list = None;
            continue;
        };
        let name = name.trim().to_string();
        if fields.contains_key(&name) {
            errors.push(validation_error(
                path,
                line_number,
                "E006",
                format!("field `{name}` occurs more than once"),
            ));
        }
        let raw_value = raw_value.trim();
        let values = if raw_value == "[]" || raw_value.is_empty() {
            Vec::new()
        } else {
            vec![unquote(raw_value).to_string()]
        };
        active_list = raw_value.is_empty().then_some(name.clone());
        fields.insert(
            name,
            Field {
                values,
                line: line_number,
            },
        );
    }
    fields
}

fn unquote(value: &str) -> &str {
    value
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
        .or_else(|| {
            value
                .strip_prefix('\'')
                .and_then(|value| value.strip_suffix('\''))
        })
        .unwrap_or(value)
}

fn parse_sections(
    lines: &[&str],
    first_line: usize,
    path: &Path,
    errors: &mut Vec<ValidationError>,
) -> BTreeMap<String, Section> {
    let mut sections = BTreeMap::<String, Section>::new();
    let mut current: Option<String> = None;
    for (index, line) in lines.iter().enumerate() {
        let line_number = first_line + index;
        if let Some(title) = line.strip_prefix("## ") {
            if sections.contains_key(title) {
                errors.push(validation_error(
                    path,
                    line_number,
                    "E007",
                    format!("section `{title}` occurs more than once"),
                ));
            }
            sections.insert(
                title.to_string(),
                Section {
                    line: line_number,
                    body: Vec::new(),
                },
            );
            current = Some(title.to_string());
        } else if let Some(title) = &current
            && let Some(section) = sections.get_mut(title)
        {
            section.body.push((line_number, (*line).to_string()));
        }
    }
    sections
}

fn validate_task_fields(root: &Path, tasks: &[Task], errors: &mut Vec<ValidationError>) {
    for task in tasks {
        for field in REQUIRED_FIELDS {
            if !task.fields.contains_key(*field) {
                errors.push(validation_error(
                    &task.relative_path,
                    1,
                    "E100",
                    format!("missing required field `{field}`"),
                ));
            }
        }
        for section in REQUIRED_SECTIONS {
            if !task.sections.contains_key(*section) {
                errors.push(validation_error(
                    &task.relative_path,
                    1,
                    "E101",
                    format!("missing required section `{section}`"),
                ));
            }
        }

        validate_scalar_fields(task, errors);
        validate_identity(task, errors);
        validate_done_task(task, errors);
        validate_scopes(root, task, errors);
    }
}

fn validate_scalar_fields(task: &Task, errors: &mut Vec<ValidationError>) {
    for name in [
        "id",
        "title",
        "status",
        "phase",
        "task_type",
        "owner_role",
        "owner",
        "updated_at",
    ] {
        if let Some(field) = task.field(name)
            && field.values.len() != 1
        {
            errors.push(validation_error(
                &task.relative_path,
                field.line,
                "E102",
                format!("field `{name}` must have exactly one value"),
            ));
        }
    }

    if let Some(status) = task.scalar("status")
        && !ALLOWED_STATUSES.contains(&status)
    {
        let line = task.field("status").map_or(1, |field| field.line);
        errors.push(validation_error(
            &task.relative_path,
            line,
            "E103",
            format!("unsupported status `{status}`"),
        ));
    }

    if let Some(date) = task.scalar("updated_at")
        && !valid_date_shape(date)
    {
        let line = task.field("updated_at").map_or(1, |field| field.line);
        errors.push(validation_error(
            &task.relative_path,
            line,
            "E104",
            "`updated_at` must use YYYY-MM-DD format",
        ));
    }
}

fn valid_date_shape(value: &str) -> bool {
    value.len() == 10
        && value.as_bytes()[4] == b'-'
        && value.as_bytes()[7] == b'-'
        && value
            .bytes()
            .enumerate()
            .all(|(index, byte)| index == 4 || index == 7 || byte.is_ascii_digit())
}

fn validate_identity(task: &Task, errors: &mut Vec<ValidationError>) {
    let Some(id) = task.scalar("id") else {
        return;
    };
    let Some(phase) = task.scalar("phase") else {
        return;
    };
    let id_phase = id
        .strip_prefix("TF-")
        .and_then(|value| value.split('-').next());
    if !valid_task_id(id) {
        let line = task.field("id").map_or(1, |field| field.line);
        errors.push(validation_error(
            &task.relative_path,
            line,
            "E109",
            format!("ID `{id}` does not match `TF-PNN-NNN` or `TF-PNN-GATE`"),
        ));
    }
    if id_phase != Some(phase) {
        let line = task.field("id").map_or(1, |field| field.line);
        errors.push(validation_error(
            &task.relative_path,
            line,
            "E110",
            format!("ID `{id}` does not match phase `{phase}`"),
        ));
    }

    let file_name = task
        .relative_path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("");
    if !file_name.starts_with(&format!("{id}-")) {
        errors.push(validation_error(
            &task.relative_path,
            1,
            "E111",
            format!("file name does not start with `{id}-`"),
        ));
    }

    let expected_directory = phase
        .strip_prefix('P')
        .map(|number| format!("phase-{}-", number.to_ascii_lowercase()));
    let directory_name = task
        .relative_path
        .parent()
        .and_then(Path::file_name)
        .and_then(|value| value.to_str())
        .unwrap_or("");
    if let Some(expected_directory) = expected_directory
        && !directory_name.starts_with(&expected_directory)
    {
        errors.push(validation_error(
            &task.relative_path,
            1,
            "E112",
            format!("directory `{directory_name}` does not match phase `{phase}`"),
        ));
    }
}

fn valid_task_id(id: &str) -> bool {
    let parts = id.split('-').collect::<Vec<_>>();
    parts.len() == 3
        && parts[0] == "TF"
        && parts[1].len() == 3
        && parts[1].starts_with('P')
        && parts[1][1..].bytes().all(|byte| byte.is_ascii_digit())
        && (parts[2] == "GATE"
            || (parts[2].len() == 3 && parts[2].bytes().all(|byte| byte.is_ascii_digit())))
}

fn validate_done_task(task: &Task, errors: &mut Vec<ValidationError>) {
    if task.status() != "done" {
        return;
    }
    if let Some(criteria) = task.sections.get("Acceptance criteria") {
        let checklist = criteria
            .body
            .iter()
            .filter(|(_, content)| !content.trim().is_empty())
            .collect::<Vec<_>>();
        if checklist.is_empty() {
            errors.push(validation_error(
                &task.relative_path,
                criteria.line,
                "E120",
                "a `done` task must have a nonempty acceptance-criteria checklist",
            ));
        }
        for (line, content) in checklist {
            let trimmed = content.trim_start();
            if !(trimmed.starts_with("- [x] ") || trimmed.starts_with("- [X] ")) {
                errors.push(validation_error(
                    &task.relative_path,
                    *line,
                    "E120",
                    "a `done` task may contain only checked acceptance criteria",
                ));
            }
        }
    }
    if let Some(resume) = task.sections.get("Resume state") {
        let required_keys = [
            "Last completed",
            "Current work",
            "Next concrete action",
            "Changed files",
            "Last verification",
            "Known issues",
            "Blockers",
        ];
        let mut values = BTreeMap::<&str, (usize, &str)>::new();
        for (line, content) in &resume.body {
            let trimmed = content.trim();
            for key in required_keys {
                if let Some(value) = trimmed.strip_prefix(&format!("- {key}:"))
                    && values.insert(key, (*line, value.trim())).is_some()
                {
                    errors.push(validation_error(
                        &task.relative_path,
                        *line,
                        "E121",
                        format!("resume field `{key}` occurs more than once"),
                    ));
                }
            }
        }
        for key in required_keys {
            if !values.contains_key(key) {
                errors.push(validation_error(
                    &task.relative_path,
                    resume.line,
                    "E121",
                    format!("`done` task is missing resume field `{key}`"),
                ));
            } else if values.get(key).is_some_and(|(_, value)| value.is_empty()) {
                errors.push(validation_error(
                    &task.relative_path,
                    resume.line,
                    "E121",
                    format!("resume field `{key}` cannot be empty"),
                ));
            }
        }
        for key in [
            "Current work",
            "Next concrete action",
            "Known issues",
            "Blockers",
        ] {
            if let Some((line, value)) = values.get(key)
                && !means_none(value)
            {
                errors.push(validation_error(
                    &task.relative_path,
                    *line,
                    "E122",
                    format!("`done` task has open work in resume field `{key}`"),
                ));
            }
        }
    }
}

fn means_none(value: &str) -> bool {
    matches!(
        value.trim().trim_end_matches('.'),
        "none" | "not applicable"
    )
}

fn validate_scopes(root: &Path, task: &Task, errors: &mut Vec<ValidationError>) {
    if task.list("code_scope").is_empty() {
        let line = task.field("code_scope").map_or(1, |field| field.line);
        errors.push(validation_error(
            &task.relative_path,
            line,
            "E130",
            "`code_scope` cannot be empty",
        ));
    }

    for value in task.list("code_scope") {
        if !safe_relative_path(value) {
            let line = task.field("code_scope").map_or(1, |field| field.line);
            errors.push(validation_error(
                &task.relative_path,
                line,
                "E131",
                format!("unsafe `code_scope` path: `{value}`"),
            ));
        } else if matches!(task.status(), "review" | "done" | "contract")
            && canonical_repository_target(root, root, value).is_err()
        {
            let line = task.field("code_scope").map_or(1, |field| field.line);
            errors.push(validation_error(
                &task.relative_path,
                line,
                "E132",
                format!("`code_scope` path does not exist: `{value}`"),
            ));
        }
    }

    if matches!(task.status(), "review" | "done" | "contract")
        && task.list("evidence_required").is_empty()
    {
        let line = task
            .field("evidence_required")
            .map_or(1, |field| field.line);
        errors.push(validation_error(
            &task.relative_path,
            line,
            "E133",
            "a task submitted for review must declare required evidence",
        ));
    }
    if matches!(task.status(), "review" | "done" | "contract")
        && !task.list("evidence_required").is_empty()
    {
        validate_required_evidence(root, task, errors);
    }
    if let Some(section) = task.sections.get("Required evidence")
        && matches!(task.status(), "review" | "done" | "contract")
        && section.body.iter().all(|(_, line)| line.trim().is_empty())
    {
        errors.push(validation_error(
            &task.relative_path,
            section.line,
            "E134",
            "required-evidence section cannot be empty",
        ));
    }
}

fn validate_required_evidence(root: &Path, task: &Task, errors: &mut Vec<ValidationError>) {
    let evidence_relative = PathBuf::from("evidence").join(task.id()).join("summary.md");
    let evidence_path = root.join(&evidence_relative);
    let line = task
        .field("evidence_required")
        .map_or(1, |field| field.line);
    let valid_file = fs::symlink_metadata(&evidence_path).is_ok_and(|metadata| {
        metadata.file_type().is_file()
            && !metadata.file_type().is_symlink()
            && !path_contains_symlink(root, &evidence_path)
    });
    let canonical_evidence = if valid_file {
        canonical_repository_target(root, root, &evidence_relative.to_string_lossy()).ok()
    } else {
        None
    };
    let nonempty = canonical_evidence.as_ref().is_some_and(|path| {
        fs::read_to_string(path).is_ok_and(|content| !content.trim().is_empty())
    });
    if !nonempty {
        errors.push(validation_error(
            &task.relative_path,
            line,
            "E135",
            format!(
                "a nonempty regular non-symlink file is required at `{}`",
                evidence_relative.display()
            ),
        ));
    }

    let section = task.sections.get("Required evidence");
    let task_path = root.join(&task.relative_path);
    let task_directory = task_path.parent().unwrap_or(root);
    let has_link = section.is_some_and(|section| {
        section.body.iter().any(|(_, content)| {
            markdown_targets(content).into_iter().any(|target| {
                if target.contains("://") || target.starts_with("mailto:") {
                    return false;
                }
                let file_target = target.split('#').next().unwrap_or("");
                !file_target.is_empty()
                    && canonical_repository_target(root, task_directory, file_target)
                        .ok()
                        .zip(canonical_evidence.as_ref())
                        .is_some_and(|(resolved, expected)| resolved == *expected)
            })
        })
    });
    if !has_link {
        errors.push(validation_error(
            &task.relative_path,
            section.map_or(line, |section| section.line),
            "E136",
            format!(
                "the required-evidence section must contain a local link to `{}`",
                evidence_relative.display()
            ),
        ));
    }
}

fn path_contains_symlink(root: &Path, path: &Path) -> bool {
    let Ok(relative) = path.strip_prefix(root) else {
        return true;
    };
    let mut current = root.to_path_buf();
    for component in relative.components() {
        current.push(component.as_os_str());
        match fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.file_type().is_symlink() => return true,
            Ok(_) => {}
            Err(_) => return true,
        }
    }
    false
}

fn safe_relative_path(value: &str) -> bool {
    let path = Path::new(value);
    !path.is_absolute()
        && !value.is_empty()
        && path
            .components()
            .all(|component| matches!(component, Component::Normal(_) | Component::CurDir))
}

fn validate_unique_ids(tasks: &[Task], errors: &mut Vec<ValidationError>) {
    let mut ids = BTreeMap::<&str, &Task>::new();
    for task in tasks {
        if task.id().is_empty() {
            continue;
        }
        if let Some(previous) = ids.insert(task.id(), task) {
            let line = task.field("id").map_or(1, |field| field.line);
            errors.push(validation_error(
                &task.relative_path,
                line,
                "E200",
                format!(
                    "duplicate ID `{}` also used in `{}`",
                    task.id(),
                    previous.relative_path.display()
                ),
            ));
        }
    }
}

fn validate_dependencies(tasks: &[Task], errors: &mut Vec<ValidationError>) {
    let by_id = tasks
        .iter()
        .filter(|task| !task.id().is_empty())
        .map(|task| (task.id(), task))
        .collect::<BTreeMap<_, _>>();

    for task in tasks {
        for dependency in task.list("depends_on") {
            let line = task.field("depends_on").map_or(1, |field| field.line);
            match by_id.get(dependency.as_str()) {
                None => errors.push(validation_error(
                    &task.relative_path,
                    line,
                    "E210",
                    format!("dependency `{dependency}` does not exist"),
                )),
                Some(dependency_task)
                    if task.status() == "done" && dependency_task.status() != "done" =>
                {
                    errors.push(validation_error(
                        &task.relative_path,
                        line,
                        "E211",
                        format!("`done` task depends on `{dependency}`, which is not `done`"),
                    ));
                }
                _ => {}
            }
        }
    }

    let mut colors = BTreeMap::<&str, u8>::new();
    let mut stack = Vec::<&str>::new();
    for id in by_id.keys().copied() {
        detect_cycle(id, &by_id, &mut colors, &mut stack, errors);
    }
}

fn detect_cycle<'a>(
    id: &'a str,
    tasks: &BTreeMap<&'a str, &'a Task>,
    colors: &mut BTreeMap<&'a str, u8>,
    stack: &mut Vec<&'a str>,
    errors: &mut Vec<ValidationError>,
) {
    match colors.get(id).copied() {
        Some(2) => return,
        Some(1) => {
            if let Some(task) = tasks.get(id) {
                let start = stack.iter().position(|value| *value == id).unwrap_or(0);
                let mut cycle = stack[start..].to_vec();
                cycle.push(id);
                errors.push(validation_error(
                    &task.relative_path,
                    task.field("depends_on").map_or(1, |field| field.line),
                    "E212",
                    format!("dependency cycle: {}", cycle.join(" -> ")),
                ));
            }
            return;
        }
        _ => {}
    }

    colors.insert(id, 1);
    stack.push(id);
    if let Some(task) = tasks.get(id) {
        for dependency in task.list("depends_on") {
            if tasks.contains_key(dependency.as_str()) {
                detect_cycle(dependency, tasks, colors, stack, errors);
            }
        }
    }
    stack.pop();
    colors.insert(id, 2);
}

fn validate_owners(tasks: &[Task], errors: &mut Vec<ValidationError>) {
    let mut owners = BTreeMap::<&str, &Task>::new();
    for task in tasks.iter().filter(|task| task.status() == "in_progress") {
        let Some(owner) = task.scalar("owner") else {
            continue;
        };
        if owner.is_empty() {
            continue;
        }
        if let Some(previous) = owners.insert(owner, task) {
            let line = task.field("owner").map_or(1, |field| field.line);
            errors.push(validation_error(
                &task.relative_path,
                line,
                "E220",
                format!(
                    "owner `{owner}` already has active task `{}`",
                    previous.id()
                ),
            ));
        }
    }
}

fn validate_architecture_refs(
    root: &Path,
    tasks: &[Task],
    errors: &mut Vec<ValidationError>,
) -> Result<(), ValidatorError> {
    let index_relative = PathBuf::from("ARCHITECTURE_INDEX.md");
    let architecture_relative = PathBuf::from("ARCHITECTURE.md");
    let index = fs::read_to_string(root.join(&index_relative))?;
    let architecture = fs::read_to_string(root.join(&architecture_relative))?;
    let indexed = parse_architecture_index(&index, &index_relative, errors);
    let anchors = parse_architecture_anchors(&architecture, &architecture_relative, errors);

    for (id, lines) in &anchors {
        if lines.len() > 1 {
            errors.push(validation_error(
                &architecture_relative,
                lines[1],
                "E306",
                format!("anchor `{id}` occurs more than once"),
            ));
        }
        if !indexed.contains_key(id) {
            errors.push(validation_error(
                &architecture_relative,
                lines[0],
                "E308",
                format!("anchor `{id}` has no index row"),
            ));
        }
    }
    for row in indexed.values() {
        if !anchors.contains_key(&row.id) {
            errors.push(validation_error(
                &index_relative,
                row.line,
                "E301",
                format!("anchor `{}` does not exist in the architecture", row.id),
            ));
        }
    }

    for task in tasks {
        for reference in task.list("architecture_refs") {
            let line = task
                .field("architecture_refs")
                .map_or(1, |field| field.line);
            if !indexed.contains_key(reference.as_str()) {
                errors.push(validation_error(
                    &task.relative_path,
                    line,
                    "E300",
                    format!("reference `{reference}` does not exist in the index"),
                ));
            }
            if !anchors.contains_key(reference.as_str()) {
                errors.push(validation_error(
                    &task.relative_path,
                    line,
                    "E301",
                    format!("anchor `{reference}` does not exist in the architecture"),
                ));
            }
        }
    }
    Ok(())
}

fn parse_architecture_index(
    content: &str,
    path: &Path,
    errors: &mut Vec<ValidationError>,
) -> BTreeMap<String, ArchitectureIndexRow> {
    let lines = content.lines().collect::<Vec<_>>();
    let header = lines
        .iter()
        .position(|line| line.trim() == "| ID | Topic | Normative section |");
    let Some(header) = header else {
        errors.push(validation_error(
            path,
            1,
            "E303",
            "exact architecture-index table header is missing",
        ));
        return BTreeMap::new();
    };
    if lines.get(header + 1).map(|line| line.trim()) != Some("|---|---|---|") {
        errors.push(validation_error(
            path,
            header + 2,
            "E303",
            "architecture-index separator must be `|---|---|---|`",
        ));
    }
    let mut rows = BTreeMap::<String, ArchitectureIndexRow>::new();
    for (index, line) in lines.iter().enumerate().skip(header + 1) {
        let trimmed = line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('|') {
            if trimmed.contains("ARCH-") {
                errors.push(validation_error(
                    path,
                    index + 1,
                    "E303",
                    "invalid architecture-index table row",
                ));
            }
            if index > header + 1 {
                break;
            }
            continue;
        }
        if trimmed
            .chars()
            .all(|character| matches!(character, '|' | '-' | ':' | ' '))
        {
            continue;
        }
        let line_number = index + 1;
        let cells = trimmed
            .strip_prefix('|')
            .and_then(|value| value.strip_suffix('|'))
            .map(|value| value.split('|').map(str::trim).collect::<Vec<_>>());
        let Some(cells) = cells.filter(|cells| cells.len() == 3) else {
            errors.push(validation_error(
                path,
                line_number,
                "E303",
                "index row must have exactly three columns",
            ));
            continue;
        };
        let Some(id) = cells[0]
            .strip_prefix('`')
            .and_then(|value| value.strip_suffix('`'))
        else {
            errors.push(validation_error(
                path,
                line_number,
                "E303",
                "index-row ID must be enclosed in one pair of backticks",
            ));
            continue;
        };
        if !valid_architecture_id(id) {
            errors.push(validation_error(
                path,
                line_number,
                "E304",
                format!("invalid architecture identifier `{id}`"),
            ));
            continue;
        }
        if cells[1].is_empty() {
            errors.push(validation_error(
                path,
                line_number,
                "E303",
                "index-row topic cannot be empty",
            ));
        }
        let expected_target = format!("ARCHITECTURE.md#{id}");
        let target = exact_markdown_link_target(cells[2]);
        if target != Some(expected_target.as_str()) {
            errors.push(validation_error(
                path,
                line_number,
                "E305",
                format!("row `{id}` must target `{expected_target}`"),
            ));
        }
        if let Some(previous) = rows.insert(
            id.to_string(),
            ArchitectureIndexRow {
                id: id.to_string(),
                line: line_number,
            },
        ) {
            errors.push(validation_error(
                path,
                line_number,
                "E302",
                format!("ID `{id}` also occurs on line {}", previous.line),
            ));
        }
    }
    rows
}

fn exact_markdown_link_target(value: &str) -> Option<&str> {
    let label_end = value.find("](")?;
    if !value.starts_with('[') || !value.ends_with(')') || label_end <= 1 {
        return None;
    }
    let target = &value[(label_end + 2)..(value.len() - 1)];
    (!target.is_empty()).then_some(target)
}

fn valid_architecture_id(id: &str) -> bool {
    id.strip_prefix("ARCH-").is_some_and(|suffix| {
        !suffix.is_empty()
            && !suffix.starts_with('-')
            && !suffix.ends_with('-')
            && !suffix.contains("--")
            && suffix
                .bytes()
                .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'-')
    })
}

fn parse_architecture_anchors(
    content: &str,
    path: &Path,
    errors: &mut Vec<ValidationError>,
) -> BTreeMap<String, Vec<usize>> {
    let mut anchors = BTreeMap::<String, Vec<usize>>::new();
    for (index, line) in content.lines().enumerate() {
        let line_number = index + 1;
        let trimmed = line.trim();
        if !trimmed.contains("ARCH-") || !trimmed.contains("<a") {
            continue;
        }
        let id = trimmed
            .strip_prefix("<a id=\"")
            .and_then(|value| value.strip_suffix("\"></a>"));
        let Some(id) = id.filter(|id| valid_architecture_id(id)) else {
            errors.push(validation_error(
                path,
                line_number,
                "E307",
                "invalid ARCH anchor; required format is `<a id=\"ARCH-...\"></a>`",
            ));
            continue;
        };
        anchors.entry(id.to_string()).or_default().push(line_number);
    }
    anchors
}

fn validate_decision_refs(
    root: &Path,
    tasks: &[Task],
    errors: &mut Vec<ValidationError>,
) -> Result<(), ValidatorError> {
    let decision_files = collect_markdown_files(&root.join("decisions"), false)?;
    for task in tasks {
        for reference in task.list("decision_refs") {
            let exists = decision_files.iter().any(|path| {
                path.file_stem()
                    .and_then(|value| value.to_str())
                    .is_some_and(|stem| {
                        stem == reference || stem.starts_with(&format!("{reference}-"))
                    })
            });
            if !exists {
                let line = task.field("decision_refs").map_or(1, |field| field.line);
                errors.push(validation_error(
                    &task.relative_path,
                    line,
                    "E310",
                    format!("ADR `{reference}` does not exist"),
                ));
            }
        }
    }
    Ok(())
}

fn validate_roadmap(
    root: &Path,
    tasks: &[Task],
    errors: &mut Vec<ValidationError>,
) -> Result<(), ValidatorError> {
    let roadmap_relative = PathBuf::from("ROADMAP.md");
    let content = fs::read_to_string(root.join(&roadmap_relative))?;
    let entries = parse_roadmap(root, &content, &roadmap_relative, errors);
    let mut by_id = BTreeMap::<&str, &RoadmapEntry>::new();
    for entry in &entries {
        if let Some(previous) = by_id.insert(&entry.id, entry) {
            errors.push(validation_error(
                &roadmap_relative,
                entry.line,
                "E400",
                format!("entry `{}` also occurs on line {}", entry.id, previous.line),
            ));
        }
    }

    let tasks_by_id = tasks
        .iter()
        .filter(|task| !task.id().is_empty())
        .map(|task| (task.id(), task))
        .collect::<BTreeMap<_, _>>();
    for task in tasks {
        let Some(entry) = by_id.get(task.id()) else {
            errors.push(validation_error(
                &task.relative_path,
                1,
                "E401",
                format!("task `{}` has no roadmap entry", task.id()),
            ));
            continue;
        };
        let canonical_task = fs::canonicalize(root.join(&task.relative_path)).ok();
        if entry.path != task.relative_path || entry.canonical_path != canonical_task {
            errors.push(validation_error(
                &roadmap_relative,
                entry.line,
                "E402",
                format!("entry `{}` targets a different path", task.id()),
            ));
        }
        if entry.status != task.status() {
            errors.push(validation_error(
                &roadmap_relative,
                entry.line,
                "E403",
                format!(
                    "status `{}` does not match card status `{}`",
                    entry.status,
                    task.status()
                ),
            ));
        }
        if entry.checked != (task.status() == "done") {
            errors.push(validation_error(
                &roadmap_relative,
                entry.line,
                "E404",
                format!("checkbox `{}` does not match task status", task.id()),
            ));
        }
    }
    for entry in entries {
        if !tasks_by_id.contains_key(entry.id.as_str()) {
            errors.push(validation_error(
                &roadmap_relative,
                entry.line,
                "E405",
                format!("entry `{}` has no task card", entry.id),
            ));
        }
    }
    Ok(())
}

fn parse_roadmap(
    root: &Path,
    content: &str,
    path: &Path,
    errors: &mut Vec<ValidationError>,
) -> Vec<RoadmapEntry> {
    let mut entries = Vec::new();
    for (index, line) in content.lines().enumerate() {
        let line_number = index + 1;
        let candidate = line.trim_start().starts_with("- [") || line.contains("[TF-");
        if !candidate {
            continue;
        }
        let Some(rest) = line.strip_prefix("- [") else {
            errors.push(validation_error(
                path,
                line_number,
                "E412",
                "line containing a task ID is not a valid roadmap entry",
            ));
            continue;
        };
        let Some((mark, rest)) = rest.split_once("] [") else {
            errors.push(validation_error(
                path,
                line_number,
                "E412",
                "invalid roadmap checkbox or label syntax",
            ));
            continue;
        };
        let checked = match mark {
            " " => false,
            "x" | "X" => true,
            _ => {
                errors.push(validation_error(
                    path,
                    line_number,
                    "E410",
                    "checkbox has an unsupported mark",
                ));
                continue;
            }
        };
        let Some((label, rest)) = rest.split_once("](") else {
            errors.push(validation_error(
                path,
                line_number,
                "E412",
                "roadmap entry does not contain a valid link",
            ));
            continue;
        };
        let Some((id, title)) = label.split_once(" — ") else {
            errors.push(validation_error(
                path,
                line_number,
                "E412",
                "roadmap label must contain an ID, separator, and title",
            ));
            continue;
        };
        if !valid_task_id(id) || title.trim().is_empty() {
            errors.push(validation_error(
                path,
                line_number,
                "E412",
                format!("invalid ID or empty title in entry `{id}`"),
            ));
            continue;
        }
        let Some((target, status_part)) = rest.split_once(") — `") else {
            errors.push(validation_error(
                path,
                line_number,
                "E411",
                format!("entry `{id}` does not contain a textual status"),
            ));
            continue;
        };
        let Some(status) = status_part.strip_suffix('`') else {
            errors.push(validation_error(
                path,
                line_number,
                "E411",
                format!("entry `{id}` has an invalid textual status"),
            ));
            continue;
        };
        if !ALLOWED_STATUSES.contains(&status) {
            errors.push(validation_error(
                path,
                line_number,
                "E411",
                format!("entry `{id}` has unsupported status `{status}`"),
            ));
            continue;
        }
        let decoded_target = percent_decode(target);
        let safe_target = decoded_target.as_deref().is_ok_and(|decoded| {
            let path = Path::new(decoded);
            !path.is_absolute()
                && path
                    .components()
                    .all(|component| matches!(component, Component::Normal(_) | Component::CurDir))
        });
        let canonical_path = if !safe_target {
            errors.push(validation_error(
                path,
                line_number,
                "E413",
                format!("entry `{id}` has unsafe path `{target}`"),
            ));
            None
        } else {
            match canonical_repository_target(root, root, target) {
                Ok(canonical) => Some(canonical),
                Err(TargetError::Missing) => {
                    errors.push(validation_error(
                        path,
                        line_number,
                        "E414",
                        format!("entry `{id}` targets missing path `{target}`"),
                    ));
                    None
                }
                Err(TargetError::LexicalOutside)
                | Err(TargetError::CanonicalOutside)
                | Err(TargetError::InvalidEncoding) => {
                    errors.push(validation_error(
                        path,
                        line_number,
                        "E413",
                        format!("entry `{id}` escapes the repository"),
                    ));
                    None
                }
                Err(TargetError::Io(message)) => {
                    errors.push(validation_error(path, line_number, "E414", message));
                    None
                }
            }
        };
        entries.push(RoadmapEntry {
            id: id.to_string(),
            path: PathBuf::from(target),
            canonical_path,
            checked,
            status: status.to_string(),
            line: line_number,
        });
    }
    entries
}

/// Whether a link target lies inside a raw capture directory (`.../raw/...`), which is git-ignored.
fn is_raw_capture(target: &str) -> bool {
    Path::new(target)
        .components()
        .any(|component| component.as_os_str() == "raw")
}

/// A `git` command run in `directory`, blind to the repository a calling git process names.
///
/// A pre-commit hook runs with `GIT_DIR`, `GIT_WORK_TREE` and `GIT_INDEX_FILE` set to the
/// repository being committed to. A child git that inherits them acts on that repository wherever
/// it is told to run: `git init` in a scratch directory then reinitialises the real one (and marks
/// it bare). Clearing them makes `-C directory` decide which repository is meant.
fn git_at(directory: &Path) -> std::process::Command {
    let mut command = std::process::Command::new("git");
    command.arg("-C").arg(directory);
    for variable in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_COMMON_DIR",
        "GIT_CEILING_DIRECTORIES",
    ] {
        command.env_remove(variable);
    }
    command
}

/// Whether the repository's own ignore rules exclude `target`, a link resolved from `source_dir`.
///
/// A raw capture is one kind of such file; working archives kept beside a report are another
/// (`.gitignore` names them). Both live only on the machine that produced them, so a fresh clone or
/// worktree lacks them, and a link into one is not a broken link. `git check-ignore` answers with
/// git's own matching rather than a second reading of the patterns. Outside a git repository, or
/// without git, nothing is taken as ignored.
fn is_git_ignored(root: &Path, source_dir: &Path, target: &str) -> bool {
    let mut path = PathBuf::new();
    for component in source_dir.join(target).components() {
        match component {
            Component::ParentDir => {
                path.pop();
            }
            Component::CurDir => {}
            other => path.push(other),
        }
    }
    git_at(root)
        .args(["check-ignore", "--quiet", "--no-index", "--"])
        .arg(&path)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn validate_local_links(
    root: &Path,
    errors: &mut Vec<ValidationError>,
) -> Result<(), ValidatorError> {
    let mut markdown_files = collect_markdown_files(root, false)?;
    markdown_files.retain(|path| !path.starts_with(root.join("runtime/target")));
    // A raw capture is git-ignored and may hold third-party documents (a downloaded specification
    // whose own links point outside this repository); it is evidence, not documentation, so its
    // links are not this tree's to check.
    markdown_files.retain(|path| {
        !relative_to(root, path)
            .components()
            .any(|component| component.as_os_str() == "raw")
    });
    for path in markdown_files {
        let relative_path = relative_to(root, &path);
        let content = fs::read_to_string(&path)?;
        for (index, line) in content.lines().enumerate() {
            for target in markdown_targets(line) {
                if target.is_empty() || target.contains("://") || target.starts_with("mailto:") {
                    continue;
                }
                let (file_target, fragment) = target
                    .split_once('#')
                    .map_or((target, None), |(file, fragment)| (file, Some(fragment)));
                let source = fs::canonicalize(&path)?;
                let resolved = if file_target.is_empty() {
                    Ok(source.clone())
                } else {
                    canonical_repository_target(root, source.parent().unwrap_or(root), file_target)
                };
                match resolved {
                    Ok(resolved) => {
                        if let Some(fragment) = fragment {
                            validate_link_fragment(
                                &resolved,
                                fragment,
                                &relative_path,
                                index + 1,
                                errors,
                            )?;
                        }
                    }
                    // A raw capture lives only on the machine that produced it (it is git-ignored),
                    // so a link into one is not a broken link when the capture is absent.
                    Err(TargetError::Missing) if is_raw_capture(file_target) => {}
                    // The same holds for any other file the repository's ignore rules exclude.
                    Err(TargetError::Missing)
                        if is_git_ignored(root, source.parent().unwrap_or(root), file_target) => {}
                    Err(TargetError::Missing) => errors.push(validation_error(
                        &relative_path,
                        index + 1,
                        "E500",
                        format!("local link targets missing path `{file_target}`"),
                    )),
                    Err(TargetError::LexicalOutside) => errors.push(validation_error(
                        &relative_path,
                        index + 1,
                        "E501",
                        format!("local link lexically escapes the repository: `{target}`"),
                    )),
                    Err(TargetError::CanonicalOutside) => errors.push(validation_error(
                        &relative_path,
                        index + 1,
                        "E502",
                        format!("local link escapes the repository through a symlink: `{target}`"),
                    )),
                    Err(TargetError::InvalidEncoding) => errors.push(validation_error(
                        &relative_path,
                        index + 1,
                        "E504",
                        format!("local link has invalid percent encoding: `{target}`"),
                    )),
                    Err(TargetError::Io(message)) => {
                        errors.push(validation_error(&relative_path, index + 1, "E504", message))
                    }
                }
            }
        }
    }
    Ok(())
}

fn canonical_repository_target(
    root: &Path,
    base: &Path,
    raw_target: &str,
) -> Result<PathBuf, TargetError> {
    let raw_target = raw_target
        .strip_prefix('<')
        .and_then(|value| value.strip_suffix('>'))
        .unwrap_or(raw_target);
    let decoded = percent_decode(raw_target)?;
    let target = Path::new(&decoded);
    if target.is_absolute() {
        return Err(TargetError::LexicalOutside);
    }
    let lexical = lexical_normalize(&base.join(target)).ok_or(TargetError::LexicalOutside)?;
    if !lexical.starts_with(root) {
        return Err(TargetError::LexicalOutside);
    }
    if !lexical.exists() {
        return Err(TargetError::Missing);
    }
    let canonical =
        fs::canonicalize(&lexical).map_err(|error| TargetError::Io(error.to_string()))?;
    if !canonical.starts_with(root) {
        return Err(TargetError::CanonicalOutside);
    }
    Ok(canonical)
}

fn lexical_normalize(path: &Path) -> Option<PathBuf> {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return None;
                }
            }
            Component::Normal(value) => normalized.push(value),
        }
    }
    Some(normalized)
}

fn percent_decode(value: &str) -> Result<String, TargetError> {
    let bytes = value.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            if index + 2 >= bytes.len() {
                return Err(TargetError::InvalidEncoding);
            }
            let high = hex_value(bytes[index + 1]).ok_or(TargetError::InvalidEncoding)?;
            let low = hex_value(bytes[index + 2]).ok_or(TargetError::InvalidEncoding)?;
            decoded.push((high << 4) | low);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(decoded).map_err(|_| TargetError::InvalidEncoding)
}

fn hex_value(value: u8) -> Option<u8> {
    match value {
        b'0'..=b'9' => Some(value - b'0'),
        b'a'..=b'f' => Some(value - b'a' + 10),
        b'A'..=b'F' => Some(value - b'A' + 10),
        _ => None,
    }
}

fn validate_link_fragment(
    target: &Path,
    raw_fragment: &str,
    source: &Path,
    line: usize,
    errors: &mut Vec<ValidationError>,
) -> Result<(), ValidatorError> {
    let fragment = match percent_decode(raw_fragment) {
        Ok(fragment) => fragment,
        Err(_) => {
            errors.push(validation_error(
                source,
                line,
                "E504",
                format!("fragment has invalid encoding: `{raw_fragment}`"),
            ));
            return Ok(());
        }
    };
    if target.extension().and_then(|value| value.to_str()) != Some("md") {
        errors.push(validation_error(
            source,
            line,
            "E503",
            format!("fragment `{fragment}` targets a non-Markdown file"),
        ));
        return Ok(());
    }
    let content = fs::read_to_string(target)?;
    if !document_fragments(&content).contains(fragment.as_str()) {
        errors.push(validation_error(
            source,
            line,
            "E503",
            format!("fragment `{fragment}` does not exist in the target document"),
        ));
    }
    Ok(())
}

fn document_fragments(content: &str) -> BTreeSet<String> {
    let mut fragments = BTreeSet::new();
    let mut heading_counts = BTreeMap::<String, usize>::new();
    let mut in_code_block = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_code_block = !in_code_block;
            continue;
        }
        if in_code_block {
            continue;
        }
        if let Some(id) = trimmed
            .strip_prefix("<a id=\"")
            .and_then(|value| value.strip_suffix("\"></a>"))
        {
            fragments.insert(id.to_string());
        }
        if let Some(title) = markdown_heading_title(trimmed) {
            let base = markdown_heading_slug(title);
            if base.is_empty() {
                continue;
            }
            let count = heading_counts.entry(base.clone()).or_insert(0);
            let slug = if *count == 0 {
                base
            } else {
                format!("{base}-{count}")
            };
            *count += 1;
            fragments.insert(slug);
        }
    }
    fragments
}

fn markdown_heading_title(line: &str) -> Option<&str> {
    let hashes = line.bytes().take_while(|byte| *byte == b'#').count();
    if !(1..=6).contains(&hashes) || line.as_bytes().get(hashes) != Some(&b' ') {
        return None;
    }
    Some(line[(hashes + 1)..].trim_end_matches('#').trim())
}

fn markdown_heading_slug(title: &str) -> String {
    let mut slug = String::new();
    for character in title.chars().flat_map(char::to_lowercase) {
        if character.is_alphanumeric() || matches!(character, '-' | '_') {
            slug.push(character);
        } else if character.is_whitespace() {
            slug.push('-');
        }
    }
    slug
}

fn markdown_targets(line: &str) -> Vec<&str> {
    let mut targets = Vec::new();
    let mut remaining = line;
    while let Some(open) = remaining.find("](") {
        remaining = &remaining[(open + 2)..];
        let Some(close) = remaining.find(')') else {
            break;
        };
        targets.push(&remaining[..close]);
        remaining = &remaining[(close + 1)..];
    }
    targets
}

/// **No committed log carries a credential** (the coordinator's order of 2026-11-20, after eight process-local bearer
/// tokens from October sat in committed server logs until 4fc9baf7d redacted them in place): every TRACKED file under
/// `evidence/`, and every tracked `*.serverlog` and `*server*.log` anywhere, is read, and a `credential=` followed by a
/// token is refused by its file and line with code E150; the value is never printed. Raw captures are git-ignored and
/// stay on their machine, so only what git tracks is read (`git ls-files`); outside a git repository nothing is.
/// Scripts are code, not logs (`.py`, `.sh`, `.ps1`, `.rs`: a regular expression over `credential=` is not one).
fn validate_no_committed_credentials(root: &Path, errors: &mut Vec<ValidationError>) {
    let Ok(listed) = git_at(root).args(["ls-files", "-z"]).output() else {
        return;
    };
    if !listed.status.success() {
        return;
    }
    for path in listed.stdout.split(|byte| *byte == 0) {
        let Ok(path) = std::str::from_utf8(path) else {
            continue;
        };
        if !credential_rule_reads(path) {
            continue;
        }
        let Ok(bytes) = fs::read(root.join(path)) else {
            continue;
        };
        for line in lines_carrying_a_credential(&String::from_utf8_lossy(&bytes)) {
            errors.push(validation_error(
                Path::new(path),
                line,
                "E150",
                "a committed file carries a credential after `credential=`; write \
                 `credential=<redacted>` (the value is not printed here)",
            ));
        }
    }
}

/// Whether the credential rule reads the tracked file at `path` (relative, `/`-separated).
fn credential_rule_reads(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    let script = [".py", ".sh", ".ps1", ".rs"]
        .iter()
        .any(|suffix| name.ends_with(suffix));
    let server_log = name.ends_with(".serverlog")
        || (name.ends_with(".log") && name.to_ascii_lowercase().contains("server"));
    !script && (path.starts_with("evidence/") || server_log)
}

/// **The lines (1-based) of `text` that carry a credential**: a `credential=` that starts a word (not
/// `to_credential=`) followed by a token, a run of letters, digits and `-_.~+/=:`. A placeholder (`<redacted>`,
/// `[REDACTED]`, `<removed>`, an ellipsis) or nothing at all after the sign is no token.
fn lines_carrying_a_credential(text: &str) -> Vec<usize> {
    const KEY: &str = "credential=";
    let token =
        |character: char| character.is_ascii_alphanumeric() || "-_.~+/=:".contains(character);
    let mut lines = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let carries = line.match_indices(KEY).any(|(at, _)| {
            let starts_a_word = line[..at]
                .chars()
                .next_back()
                .is_none_or(|before| !(before.is_ascii_alphanumeric() || before == '_'));
            starts_a_word && line[at + KEY.len()..].chars().next().is_some_and(token)
        });
        if carries {
            lines.push(number + 1);
        }
    }
    lines
}

fn validation_error(
    path: &Path,
    line: usize,
    code: &'static str,
    message: impl Into<String>,
) -> ValidationError {
    ValidationError {
        path: path.to_path_buf(),
        line,
        code,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// **A committed log's credential is refused by its line, a redacted one is not, and the UI's fixture string is
    /// outside the rule's paths** (the coordinator's order of 2026-11-20, E150).
    ///
    /// **Mutations.** Accept any value (the first case passes); read every path (the UI's fixture is caught).
    #[test]
    fn a_committed_credential_is_refused_by_its_line_and_a_redacted_one_is_not() {
        let log = "tenta serve listening=127.0.0.1:8080\n\
                   tenta serve credential=9f2c4e7a1b3d5f60 note=process-local\n\
                   tenta serve credential=<redacted> note=process-local\n\
                   tenta serve credential=[REDACTED] credential=\u{2026}\n\
                   qwen c8 to_credential=0.570\n\
                   a time-to-`credential=` budget\n\
                   tenta serve credential=tenta-local-1";
        assert_eq!(lines_carrying_a_credential(log), [2, 7]);
        assert!(credential_rule_reads(
            "evidence/TF-P02-104/raw-x/defaults-server.log"
        ));
        assert!(credential_rule_reads("evidence/TF-P02-029/stage3.md"));
        assert!(credential_rule_reads("runtime/tests/a.serverlog"));
        assert!(credential_rule_reads("docs/gemma-server.log"));
        assert!(!credential_rule_reads(
            "evidence/TF-P02-021/scripts/concurrent_dflash.py"
        ));
        assert!(!credential_rule_reads("ui/tenta-ui/src/supervisor.rs"));
        assert!(!credential_rule_reads("runtime/tools/tenta/src/main.rs"));
    }

    static FIXTURE_NUMBER: AtomicU64 = AtomicU64::new(0);

    struct Fixture {
        root: PathBuf,
    }

    impl Fixture {
        fn new() -> Self {
            let number = FIXTURE_NUMBER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "tentaforge-task-validator-{}-{number}",
                std::process::id()
            ));
            fs::create_dir_all(root.join("tasks/phase-00-foundation"))
                .expect("cannot create fixture task directory");
            fs::create_dir_all(root.join("decisions"))
                .expect("cannot create fixture decision directory");
            fs::write(
                root.join("ARCHITECTURE_INDEX.md"),
                "| ID | Topic | Normative section |\n|---|---|---|\n| `ARCH-TEST` | Test | [Test](ARCHITECTURE.md#ARCH-TEST) |\n",
            )
            .expect("cannot write fixture index");
            fs::write(root.join("ARCHITECTURE.md"), "<a id=\"ARCH-TEST\"></a>\n")
                .expect("cannot write fixture architecture");
            Self { root }
        }

        /// Two crates: one declaring a spoken type, an unspoken one and a `pub(crate)` one, and
        /// one that names only the first.
        fn write_two_crates_one_speaking_the_others_type(&self) {
            for (directory, name, body) in [
                (
                    "crates/quiet",
                    "tenta-quiet",
                    "pub struct Spoken;\npub struct Unspoken;\npub(crate) struct Restricted;\n",
                ),
                (
                    "crates/loud",
                    "tenta-loud",
                    "pub fn speak() -> Option<tenta_quiet::Spoken> {\n    None\n}\n",
                ),
            ] {
                let source = self.root.join("runtime").join(directory).join("src");
                fs::create_dir_all(&source).expect("cannot create fixture crate");
                fs::write(source.join("lib.rs"), body).expect("cannot write fixture source");
                fs::write(
                    self.root.join("runtime").join(directory).join("Cargo.toml"),
                    format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n"),
                )
                .expect("cannot write fixture manifest");
            }
            fs::write(
                self.root.join("runtime").join("Cargo.toml"),
                "[workspace]\nmembers = [\n  \"crates/quiet\",\n  \"crates/loud\",\n]\n",
            )
            .expect("cannot write fixture workspace");
        }

        /// The unused-public-surface record, as a list of crate and count.
        fn write_unused_record(&self, counts: &[(&str, usize)]) {
            let mut content = String::from("# Counts\n\n");
            for (name, count) in counts {
                content.push_str(&format!("- `{name}` — {count}\n"));
            }
            let path = self.root.join(UNUSED_PUBLIC_TYPES);
            if let Some(directory) = path.parent() {
                fs::create_dir_all(directory).expect("cannot create fixture data directory");
            }
            fs::write(&path, content).expect("cannot write fixture record");
        }

        /// A workspace with one binary, one crate it depends on, and one crate nothing links.
        fn write_workspace_with_one_binary_and_one_orphan(&self) {
            for (directory, name, main) in [
                ("tools/thing", "tenta-thing", true),
                ("crates/shipped", "tenta-shipped", false),
                ("crates/orphan", "tenta-orphan", false),
            ] {
                let source = self.root.join("runtime").join(directory).join("src");
                fs::create_dir_all(&source).expect("cannot create fixture crate");
                let file = if main { "main.rs" } else { "lib.rs" };
                fs::write(source.join(file), "// fixture\n").expect("cannot write fixture source");
                let dependencies = if main {
                    "\n[dependencies]\ntenta-shipped = { path = \"../../crates/shipped\" }\n"
                } else {
                    "\n"
                };
                fs::write(
                    self.root.join("runtime").join(directory).join("Cargo.toml"),
                    format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n{dependencies}"),
                )
                .expect("cannot write fixture manifest");
            }
            fs::write(
                self.root.join("runtime").join("Cargo.toml"),
                "[workspace]\nmembers = [\n  \"tools/thing\",\n  \"crates/shipped\",\n  \"crates/orphan\",\n]\n",
            )
            .expect("cannot write fixture workspace");
        }

        /// A task with a chosen `code_scope` and a chosen `## Outcome`.
        fn write_task_with_scope(&self, id: &str, status: &str, scope: &[&str], outcome: &str) {
            let path = self.write_task(id, status, &[]);
            let text = fs::read_to_string(&path).expect("cannot read fixture task");
            let scope = scope
                .iter()
                .map(|entry| format!("  - {entry}"))
                .collect::<Vec<_>>()
                .join("\n");
            let text = text.replace("code_scope:\n  - tasks/", &format!("code_scope:\n{scope}"));
            let text = text.replace(
                "\n## Outcome\n\nResult.\n",
                &format!("\n## Outcome\n\n{outcome}\n"),
            );
            fs::write(&path, text).expect("cannot write fixture task");
        }

        fn write_task(&self, id: &str, status: &str, dependencies: &[&str]) -> PathBuf {
            let path = self
                .root
                .join(format!("tasks/phase-00-foundation/{id}-test.md"));
            let dependencies = if dependencies.is_empty() {
                "[]".to_string()
            } else {
                format!(
                    "\n{}",
                    dependencies
                        .iter()
                        .map(|dependency| format!("  - {dependency}"))
                        .collect::<Vec<_>>()
                        .join("\n")
                )
            };
            let unchecked = if status == "done" { "x" } else { " " };
            let content = format!(
                "---\nid: {id}\ntitle: Test\nstatus: {status}\nphase: P00\ntask_type: implementation\nowner_role: programista-rust\ndepends_on: {dependencies}\narchitecture_refs:\n  - ARCH-TEST\ndecision_refs: []\ncode_scope:\n  - tasks/\nevidence_required:\n  - unit_tests\nupdated_at: 2026-08-12\n---\n\n# {id} — Test\n\n## Goal\n\nGoal.\n\n## Deliverable\n\nDeliverable.\n\n## Required context\n\nContext.\n\n## Scope\n\nScope.\n\n## Out of scope\n\nNone.\n\n## Contracts and invariants\n\nContract.\n\n## Execution plan\n\n- [x] Step.\n\n## Definition of Ready\n\n- [x] Ready.\n\n## Acceptance criteria\n\n- [{unchecked}] Criterion.\n\n## Verification\n\nProcedure.\n\n## Required evidence\n\n- [Evidence](../../evidence/{id}/summary.md)\n\n## Risks and questions\n\n- None.\n\n## Resume state\n\n- Last completed: work.\n- Current work: none.\n- Next concrete action: none.\n- Changed files: card.\n- Last verification: test.\n- Known issues: none.\n- Blockers: none.\n\n## Outcome\n\nResult.\n\n## Log\n\n- Entry.\n"
            );
            fs::write(&path, content).expect("cannot write fixture task");
            let evidence = self.root.join("evidence").join(id);
            fs::create_dir_all(&evidence).expect("cannot create fixture evidence");
            fs::write(evidence.join("summary.md"), "# Evidence\n")
                .expect("cannot write fixture evidence");
            path
        }

        fn write_roadmap(&self, entries: &[(&str, &str, bool)]) {
            let mut content = String::from("# Roadmapa\n\n");
            for (id, status, checked) in entries {
                let mark = if *checked { "x" } else { " " };
                content.push_str(&format!(
                    "- [{mark}] [{id} — Test](tasks/phase-00-foundation/{id}-test.md) — `{status}`\n"
                ));
            }
            fs::write(self.root.join("ROADMAP.md"), content).expect("cannot write fixture roadmap");
        }

        /// A Rust workspace holding one type name and one constant defined twice, with both
        /// allowlists empty, so a run through the public entry point has something to find.
        fn write_duplicate_definitions(&self) {
            for (directory, crate_name) in [
                ("crates/left", "left-crate"),
                ("crates/right", "right-crate"),
            ] {
                let crate_root = self.root.join("runtime").join(directory);
                fs::create_dir_all(crate_root.join("src"))
                    .expect("cannot create fixture crate directory");
                fs::write(
                    crate_root.join("Cargo.toml"),
                    format!("[package]\nname = \"{crate_name}\"\nversion = \"0.1.0\"\n"),
                )
                .expect("cannot write fixture manifest");
                fs::write(
                    crate_root.join("src/lib.rs"),
                    "pub struct Anchor;\n\npub const LIMIT: usize = 8;\n",
                )
                .expect("cannot write fixture source");
            }
            let data = self.root.join("runtime/tools/task-validator/data");
            fs::create_dir_all(&data).expect("cannot create fixture data directory");
            fs::write(data.join("duplicate-type-allowlist.md"), "# no entries\n")
                .expect("cannot write fixture type allowlist");
            fs::write(
                data.join("duplicate-constant-allowlist.md"),
                "# no entries\n",
            )
            .expect("cannot write fixture constant allowlist");
        }

        fn validate(&self) -> Vec<ValidationError> {
            validate_repository(&self.root).expect("fixture validation should not return I/O")
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    /// The duplicate gate is one line of `validate_repository`, and every one of the rule's own
    /// fixture tests calls the private function directly. Until this test, deleting that line
    /// removed the gate from every tree the tool is run over and left the suite green.
    #[test]
    fn validate_repository_reports_a_duplicate_definition() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        fixture.write_duplicate_definitions();

        let errors = fixture.validate();

        assert!(
            errors
                .iter()
                .any(|error| error.code == "E137" && error.message.contains("`Anchor`")),
            "the duplicated type reaches the public entry point: {errors:#?}"
        );
        assert!(
            errors
                .iter()
                .any(|error| error.code == "E141" && error.message.contains("`LIMIT`")),
            "the duplicated constant reaches the public entry point: {errors:#?}"
        );
    }

    #[test]
    fn valid_repository_returns_no_errors() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);

        let errors = fixture.validate();

        assert!(errors.is_empty(), "unexpected errors: {errors:#?}");
    }

    #[test]
    fn duplicate_id_returns_e200() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        let duplicate = fixture
            .root
            .join("tasks/phase-00-foundation/TF-P00-001-duplicate.md");
        fs::copy(
            fixture
                .root
                .join("tasks/phase-00-foundation/TF-P00-001-test.md"),
            duplicate,
        )
        .expect("cannot create duplicate fixture");
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E200"));
    }

    #[test]
    fn missing_dependency_returns_e210() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &["TF-P00-999"]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E210"));
    }

    #[test]
    fn dependency_cycle_returns_e212() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &["TF-P00-002"]);
        fixture.write_task("TF-P00-002", "ready", &["TF-P00-001"]);
        fixture.write_roadmap(&[
            ("TF-P00-001", "ready", false),
            ("TF-P00-002", "ready", false),
        ]);

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E212"));
    }

    #[test]
    fn checked_checkbox_for_ready_returns_e404() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", true)]);

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E404"));
    }

    #[test]
    fn missing_architecture_anchor_returns_e301() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        fs::write(
            fixture.root.join("ARCHITECTURE.md"),
            "# Without an anchor\n",
        )
        .expect("cannot change fixture architecture");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E301"));
    }

    #[test]
    fn done_with_unmet_criterion_returns_e120() {
        let fixture = Fixture::new();
        let task = fixture.write_task("TF-P00-001", "done", &[]);
        let content = fs::read_to_string(&task).expect("cannot read fixture task");
        fs::write(
            &task,
            content.replace("- [x] Criterion.", "- [ ] Criterion."),
        )
        .expect("cannot change fixture task");
        fixture.write_roadmap(&[("TF-P00-001", "done", true)]);

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E120"));
    }

    #[test]
    fn traversal_link_returns_e501() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        fs::write(
            fixture.root.join("README.md"),
            "[Outside repository](../../file.md)\n",
        )
        .expect("cannot write fixture traversal link");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E501"));
    }

    #[cfg(unix)]
    #[test]
    fn symlink_link_outside_repository_returns_e502() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        let outside = fixture.root.with_extension("outside.md");
        fs::write(&outside, "# Outside\n").expect("cannot write file outside fixture");
        symlink(&outside, fixture.root.join("escape.md")).expect("cannot create fixture symlink");
        fs::write(fixture.root.join("README.md"), "[Escape](escape.md)\n")
            .expect("cannot write fixture symlink link");

        let errors = fixture.validate();
        let _ = fs::remove_file(outside);

        assert!(errors.iter().any(|error| error.code == "E502"));
    }

    /// Raw captures are git-ignored and live only where they were produced, so a fresh clone has
    /// none; a link into one must not fail the tree, while any other missing target still does.
    #[test]
    fn a_missing_raw_capture_is_not_a_broken_link() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        fs::write(
            fixture.root.join("README.md"),
            "[Log](evidence/TF-P00-001/raw/run.log)\n[Gone](evidence/TF-P00-001/report.md)\n",
        )
        .expect("cannot write fixture links");

        let errors = fixture.validate();
        let missing = errors
            .iter()
            .filter(|error| error.code == "E500")
            .collect::<Vec<_>>();

        assert_eq!(
            missing.len(),
            1,
            "only the non-raw target is missing: {errors:#?}"
        );
        assert!(missing[0].message.contains("report.md"));
    }

    /// A raw capture may hold a third-party document whose own links point outside the repository
    /// or carry characters this checker refuses; the document is not part of this tree's
    /// documentation, so its links are not checked, while the same links in a report still are.
    #[test]
    fn links_inside_a_raw_capture_are_not_checked() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        let raw = fixture.root.join("evidence/TF-P00-001/raw/spec");
        fs::create_dir_all(&raw).expect("cannot create the raw capture directory");
        fs::write(
            raw.join("Operators.md"),
            "[outside](/onnx/defs)\n[encoded](%max_trip_count, %b)\n",
        )
        .expect("cannot write the raw document");
        assert!(
            fixture
                .validate()
                .iter()
                .all(|error| !error.path.to_string_lossy().contains("/raw/")),
            "a raw capture is not checked"
        );

        fs::write(fixture.root.join("README.md"), "[outside](/onnx/defs)\n")
            .expect("cannot write the report");
        assert!(
            fixture.validate().iter().any(|error| error.code == "E501"),
            "the same link in a report still fails"
        );
    }

    /// A working archive the repository's `.gitignore` excludes is absent from a fresh clone, like
    /// a raw capture; a link into it must not fail the tree, while a missing file the rules do not
    /// exclude still does.
    #[test]
    fn a_missing_git_ignored_file_is_not_a_broken_link() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        // Through `git_at`: run from a pre-commit hook, an inheriting `git init` would
        // reinitialise the repository being committed to instead of creating one here.
        let initialised = git_at(&fixture.root)
            .args(["init", "--quiet"])
            .status()
            .expect("git runs");
        assert!(initialised.success(), "git init succeeds in the fixture");
        fs::write(
            fixture.root.join(".gitignore"),
            "/evidence/TF-P00-001/*/\n/evidence/TF-P00-001/*.tar\n",
        )
        .expect("cannot write fixture ignore rules");
        fs::write(
            fixture.root.join("README.md"),
            "[Archive](evidence/TF-P00-001/attempt/outcome.json)\n\
             [Tar](evidence/TF-P00-001/outcome.tar)\n\
             [Gone](evidence/TF-P00-001/report.md)\n",
        )
        .expect("cannot write fixture links");

        let missing = fixture
            .validate()
            .into_iter()
            .filter(|error| error.code == "E500")
            .collect::<Vec<_>>();

        assert_eq!(
            missing.len(),
            1,
            "only the unignored target is missing: {missing:#?}"
        );
        assert!(missing[0].message.contains("report.md"));
    }

    #[test]
    fn missing_fragment_returns_e503() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        fs::write(
            fixture.root.join("README.md"),
            "[Missing](ARCHITECTURE.md#DOES-NOT-EXIST)\n",
        )
        .expect("cannot write fixture fragment link");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E503"));
    }

    #[test]
    fn markdown_heading_fragment_is_recognized() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        fs::write(fixture.root.join("DOCUMENT.md"), "# Naïve GPU\n")
            .expect("cannot write fixture document");
        fs::write(
            fixture.root.join("README.md"),
            "[Heading](DOCUMENT.md#naïve-gpu)\n",
        )
        .expect("cannot write fixture heading link");

        let errors = fixture.validate();

        assert!(errors.is_empty(), "unexpected errors: {errors:#?}");
    }

    #[test]
    fn duplicate_architecture_anchor_returns_e306() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        fs::write(
            fixture.root.join("ARCHITECTURE.md"),
            "<a id=\"ARCH-TEST\"></a>\n<a id=\"ARCH-TEST\"></a>\n",
        )
        .expect("cannot write duplicate fixture anchor");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E306"));
    }

    #[test]
    fn duplicate_index_row_returns_e302() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        fs::write(
            fixture.root.join("ARCHITECTURE_INDEX.md"),
            "| ID | Topic | Normative section |\n|---|---|---|\n| `ARCH-TEST` | Test | [Test](ARCHITECTURE.md#ARCH-TEST) |\n| `ARCH-TEST` | Test | [Test](ARCHITECTURE.md#ARCH-TEST) |\n",
        )
        .expect("cannot write duplicate fixture index");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E302"));
    }

    #[test]
    fn invalid_index_row_returns_e303() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        fs::write(
            fixture.root.join("ARCHITECTURE_INDEX.md"),
            "| ID | Topic | Normative section |\n|---|---|---|\n| ARCH-TEST | Test | invalid link |\n",
        )
        .expect("cannot write invalid fixture index");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E303"));
    }

    #[test]
    fn mismatched_index_target_returns_e305() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        fs::write(
            fixture.root.join("ARCHITECTURE_INDEX.md"),
            "| ID | Topic | Normative section |\n|---|---|---|\n| `ARCH-TEST` | Test | [Test](OTHER.md#ARCH-TEST) |\n",
        )
        .expect("cannot write invalid fixture index target");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E305"));
    }

    #[test]
    fn malformed_roadmap_line_returns_e412() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fs::write(
            fixture.root.join("ROADMAP.md"),
            "- [ ] [TF-P00-001 — Test] missing-link\n",
        )
        .expect("cannot write invalid fixture roadmap");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E412"));
    }

    #[test]
    fn ghost_roadmap_entry_returns_e405() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[
            ("TF-P00-001", "ready", false),
            ("TF-P00-999", "draft", false),
        ]);

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E405"));
    }

    #[test]
    fn roadmap_traversal_returns_e413() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fs::write(
            fixture.root.join("ROADMAP.md"),
            "- [ ] [TF-P00-001 — Test](../TF-P00-001-test.md) — `ready`\n",
        )
        .expect("cannot write fixture roadmap traversal");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E413"));
    }

    #[test]
    fn encoded_roadmap_traversal_returns_e413() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fs::write(
            fixture.root.join("ROADMAP.md"),
            "- [ ] [TF-P00-001 — Test](tasks/%2e%2e/TF-P00-001-test.md) — `ready`\n",
        )
        .expect("cannot write encoded fixture roadmap traversal");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E413"));
    }

    #[test]
    fn done_without_complete_resume_state_returns_e121() {
        let fixture = Fixture::new();
        let task = fixture.write_task("TF-P00-001", "done", &[]);
        let content = fs::read_to_string(&task).expect("cannot read fixture task");
        fs::write(&task, content.replace("- Last completed: work.\n", ""))
            .expect("cannot change fixture resume state");
        fixture.write_roadmap(&[("TF-P00-001", "done", true)]);

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E121"));
    }

    #[test]
    fn done_with_duplicate_resume_field_returns_e121() {
        let fixture = Fixture::new();
        let task = fixture.write_task("TF-P00-001", "done", &[]);
        let content = fs::read_to_string(&task).expect("cannot read fixture task");
        fs::write(
            &task,
            content.replace("- Blockers: none.", "- Blockers: none.\n- Blockers: none."),
        )
        .expect("cannot duplicate fixture resume field");
        fixture.write_roadmap(&[("TF-P00-001", "done", true)]);

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E121"));
    }

    /// **A card cannot claim to have delivered a crate nothing ships without saying so.**
    ///
    /// The shape `TF-P02-044` named: a type built field by field, with its own tests, that no
    /// production path touches. Before this rule the board could not tell that apart from delivered
    /// work — `review` meant both — and `INVENTORY.md` counted the result at 93 965 lines.
    ///
    /// **Mutation.** Ship the crate, put its name in the `## Outcome`, list it in
    /// `unshipped-by-design.md`, or drop the rule: each of those makes this pass, and each is a
    /// different, visible decision.
    /// **The declared surface nothing outside its own crate names is counted, and cannot grow
    /// quietly.**
    ///
    /// `INVENTORY.md` counted 1 153 such types in the library crates — 59 % of their public
    /// vocabulary — and a number counted once grows back. The record must equal the tree in both
    /// directions: a new unspoken type raises it, wiring one up lowers it, and each is one
    /// deliberate line.
    ///
    /// **Mutation.** Compare with `<=` instead of `==`, skip the `pub ` check so `pub(crate)` types
    /// are counted, or drop the second loop that catches a record with nothing behind it: this
    /// fails.
    #[test]
    fn the_unused_public_surface_is_counted_and_ratcheted_e148() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "done", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "done", true)]);
        fixture.write_two_crates_one_speaking_the_others_type();

        // `Spoken` is named by the other crate; `Unspoken` is not; `Restricted` is `pub(crate)` and
        // is therefore not surface at all.
        fixture.write_unused_record(&[("tenta-quiet", 1), ("tenta-loud", 0)]);
        let errors = fixture.validate();
        assert!(
            !errors.iter().any(|error| error.code == "E148"),
            "a record that matches the tree was reported: {errors:?}"
        );

        for (record, why) in [
            (
                vec![("tenta-quiet", 2), ("tenta-loud", 0)],
                "a record above the tree",
            ),
            (
                vec![("tenta-quiet", 0), ("tenta-loud", 0)],
                "a record below the tree",
            ),
            (vec![("tenta-loud", 0)], "a crate missing from the record"),
        ] {
            fixture.write_unused_record(&record);
            let errors = fixture.validate();
            assert!(
                errors.iter().any(|error| error.code == "E148"),
                "{why} went unreported: {errors:?}"
            );
        }

        // And a line left behind for a crate that no longer has any.
        fixture.write_unused_record(&[("tenta-quiet", 1), ("tenta-loud", 3)]);
        let errors = fixture.validate();
        assert!(
            errors.iter().any(|error| error.code == "E148"),
            "a record with nothing behind it went unreported: {errors:?}"
        );
    }

    #[test]
    fn a_delivered_card_naming_an_unshipped_crate_returns_e146() {
        let fixture = Fixture::new();
        fixture.write_workspace_with_one_binary_and_one_orphan();
        fixture.write_task_with_scope(
            "TF-P00-001",
            "review",
            &["runtime/crates/orphan/"],
            "Nothing to declare.",
        );
        fixture.write_roadmap(&[("TF-P00-001", "review", false)]);

        let errors = fixture.validate();
        assert!(
            errors.iter().any(|error| error.code == "E146"),
            "naming a crate no binary links went unremarked: {errors:?}"
        );

        // Naming it in the Outcome is the disclosure the rule asks for, and it is enough.
        fixture.write_task_with_scope(
            "TF-P00-001",
            "review",
            &["runtime/crates/orphan/"],
            "`tenta-orphan` ships nowhere; what this card delivered is the design note.",
        );
        let errors = fixture.validate();
        assert!(
            !errors.iter().any(|error| error.code == "E146"),
            "the disclosure did not satisfy the rule: {errors:?}"
        );

        // And a crate a binary does link is not remarked on at all.
        fixture.write_task_with_scope(
            "TF-P00-001",
            "review",
            &["runtime/crates/shipped/"],
            "Nothing to declare.",
        );
        let errors = fixture.validate();
        assert!(
            !errors.iter().any(|error| error.code == "E146"),
            "a shipped crate was reported as unshipped: {errors:?}"
        );
    }

    /// **A `contract` card says the sentence out loud.**
    ///
    /// The status tells a reader of the board; this tells a reader of the card. Without it the two
    /// disagree, which is the failure this whole rule set exists to remove.
    #[test]
    fn a_contract_card_without_the_marker_returns_e147() {
        let fixture = Fixture::new();
        fixture.write_workspace_with_one_binary_and_one_orphan();
        fixture.write_task_with_scope(
            "TF-P00-001",
            "contract",
            &["runtime/crates/orphan/"],
            "`tenta-orphan` ships nowhere.",
        );
        fixture.write_roadmap(&[("TF-P00-001", "contract", false)]);

        let errors = fixture.validate();
        assert!(
            errors.iter().any(|error| error.code == "E147"),
            "a contract card kept silent about the live path: {errors:?}"
        );

        fixture.write_task_with_scope(
            "TF-P00-001",
            "contract",
            &["runtime/crates/orphan/"],
            &format!("{CONTRACT_MARKER} `tenta-orphan` ships nowhere."),
        );
        let errors = fixture.validate();
        assert!(
            !errors.iter().any(|error| error.code == "E147"),
            "the marker did not satisfy the rule: {errors:?}"
        );
    }

    #[test]
    fn review_without_evidence_returns_e135() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "review", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "review", false)]);
        fs::remove_dir_all(fixture.root.join("evidence/TF-P00-001"))
            .expect("cannot remove fixture evidence");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E135"));
    }

    #[test]
    fn malformed_architecture_anchor_returns_e307() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        fs::write(
            fixture.root.join("ARCHITECTURE.md"),
            "<a id='ARCH-TEST'></a>\n",
        )
        .expect("cannot write invalid fixture anchor");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E307"));
    }

    #[test]
    fn invalid_architecture_id_returns_e304() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "ready", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "ready", false)]);
        fs::write(
            fixture.root.join("ARCHITECTURE_INDEX.md"),
            "| ID | Topic | Normative section |\n|---|---|---|\n| `ARCH-test` | Test | [Test](ARCHITECTURE.md#ARCH-test) |\n",
        )
        .expect("cannot write invalid fixture architecture ID");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E304"));
    }

    #[test]
    fn done_with_open_work_returns_e122() {
        let fixture = Fixture::new();
        let task = fixture.write_task("TF-P00-001", "done", &[]);
        let content = fs::read_to_string(&task).expect("cannot read fixture task");
        fs::write(
            &task,
            content.replace("- Current work: none.", "- Current work: fixing code."),
        )
        .expect("cannot change fixture open work");
        fixture.write_roadmap(&[("TF-P00-001", "done", true)]);

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E122"));
    }

    #[test]
    fn same_owner_on_two_in_progress_tasks_returns_e220() {
        let fixture = Fixture::new();
        for id in ["TF-P00-001", "TF-P00-002"] {
            let task = fixture.write_task(id, "in_progress", &[]);
            let content = fs::read_to_string(&task).expect("cannot read fixture task");
            fs::write(
                task,
                content.replace(
                    "owner_role: programista-rust",
                    "owner_role: programista-rust\nowner: agent-1",
                ),
            )
            .expect("cannot write fixture owner");
        }
        fixture.write_roadmap(&[
            ("TF-P00-001", "in_progress", false),
            ("TF-P00-002", "in_progress", false),
        ]);

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E220"));
    }

    #[test]
    fn review_task_owner_is_not_an_active_owner() {
        let fixture = Fixture::new();
        for id in ["TF-P00-001", "TF-P00-002"] {
            let task = fixture.write_task(id, "review", &[]);
            let content = fs::read_to_string(&task).expect("cannot read fixture task");
            fs::write(
                task,
                content.replace(
                    "owner_role: programista-rust",
                    "owner_role: programista-rust\nowner: agent-1",
                ),
            )
            .expect("cannot write fixture owner");
        }
        fixture.write_roadmap(&[
            ("TF-P00-001", "review", false),
            ("TF-P00-002", "review", false),
        ]);

        let errors = fixture.validate();

        assert!(!errors.iter().any(|error| error.code == "E220"));
    }

    #[test]
    fn empty_evidence_summary_returns_e135() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "review", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "review", false)]);
        fs::write(fixture.root.join("evidence/TF-P00-001/summary.md"), " \n\t")
            .expect("cannot truncate fixture summary");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E135"));
    }

    #[test]
    fn directory_instead_of_evidence_summary_returns_e135() {
        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "review", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "review", false)]);
        let summary = fixture.root.join("evidence/TF-P00-001/summary.md");
        fs::remove_file(&summary).expect("cannot remove fixture summary");
        fs::create_dir(&summary).expect("cannot create fixture summary directory");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E135"));
    }

    #[cfg(unix)]
    #[test]
    fn dangling_evidence_summary_symlink_returns_e135() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "review", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "review", false)]);
        let summary = fixture.root.join("evidence/TF-P00-001/summary.md");
        fs::remove_file(&summary).expect("cannot remove fixture summary");
        symlink("missing.md", &summary).expect("cannot create dangling fixture symlink");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E135"));
    }

    #[cfg(unix)]
    #[test]
    fn evidence_summary_symlink_outside_repository_returns_e135() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();
        fixture.write_task("TF-P00-001", "review", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "review", false)]);
        let outside = fixture.root.with_extension("evidence.md");
        fs::write(&outside, "# External evidence\n")
            .expect("cannot write external fixture evidence");
        let summary = fixture.root.join("evidence/TF-P00-001/summary.md");
        fs::remove_file(&summary).expect("cannot remove fixture summary");
        symlink(&outside, &summary).expect("cannot create fixture evidence symlink");

        let errors = fixture.validate();
        let _ = fs::remove_file(outside);

        assert!(errors.iter().any(|error| error.code == "E135"));
    }

    #[test]
    fn missing_summary_link_in_card_returns_e136() {
        let fixture = Fixture::new();
        let task = fixture.write_task("TF-P00-001", "review", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "review", false)]);
        let content = fs::read_to_string(&task).expect("cannot read fixture task");
        fs::write(
            task,
            content.replace(
                "- [Evidence](../../evidence/TF-P00-001/summary.md)",
                "- Evidence without a link.",
            ),
        )
        .expect("cannot remove fixture evidence link");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E136"));
    }

    #[test]
    fn owner_as_list_returns_e102() {
        let fixture = Fixture::new();
        let task = fixture.write_task("TF-P00-001", "in_progress", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "in_progress", false)]);
        let content = fs::read_to_string(&task).expect("cannot read fixture task");
        fs::write(
            task,
            content.replace(
                "owner_role: programista-rust",
                "owner_role: programista-rust\nowner:\n  - agent-1\n  - agent-2",
            ),
        )
        .expect("cannot write fixture owner list");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E102"));
    }

    #[test]
    fn duplicate_owner_field_returns_e006() {
        let fixture = Fixture::new();
        let task = fixture.write_task("TF-P00-001", "in_progress", &[]);
        fixture.write_roadmap(&[("TF-P00-001", "in_progress", false)]);
        let content = fs::read_to_string(&task).expect("cannot read fixture task");
        fs::write(
            task,
            content.replace(
                "owner_role: programista-rust",
                "owner_role: programista-rust\nowner: agent-1\nowner: agent-2",
            ),
        )
        .expect("cannot duplicate fixture owner");

        let errors = fixture.validate();

        assert!(errors.iter().any(|error| error.code == "E006"));
    }
}

// ---- one definition per concept ---------------------------------------------------------------

/// The allowlist of type names that are defined in more than one crate.
const DUPLICATE_TYPE_ALLOWLIST: &str =
    "runtime/tools/task-validator/data/duplicate-type-allowlist.md";

/// The allowlist of constant names that are declared with one value in more than one crate.
const DUPLICATE_CONSTANT_ALLOWLIST: &str =
    "runtime/tools/task-validator/data/duplicate-constant-allowlist.md";

/// The type-declaring keywords this rule reads.
///
/// Justified by what the tree writes, not by the Rust grammar: measured on 2026-08-21 the workspace
/// holds 1229 `struct`, 540 `enum`, 53 `trait` and 33 `type` declarations with a declared
/// visibility, and **zero** `union`. `union` is therefore left out rather than added on the chance
/// that one appears; the day one does, this list is where it goes, and `evidence/TF-P02-036/`
/// records the omission so it is a decision and not an oversight.
const DECLARED_TYPE_KEYWORDS: &[&str] = &["struct", "enum", "trait", "type"];

/// How deep a `cfg` predicate may nest before this rule stops reading it.
const MAX_CFG_PREDICATE_DEPTH: usize = 16;

/// Where one type name is defined.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TypeDefinition {
    crate_name: String,
    relative_path: String,
    line: usize,
    /// Which keyword declared it, so the finding says `trait` where a trait collides with a struct.
    keyword: String,
}

/// Where one constant is declared, and what it is declared to be.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ConstantDefinition {
    crate_name: String,
    relative_path: String,
    line: usize,
    /// The literal text between `=` and `;`, whitespace collapsed, comments removed and digit
    /// separators removed from a plain decimal integer. Two crates holding one number is the
    /// defect; two crates holding one number written `16_384` and `16384` is the same defect, and
    /// so is one crate writing a comment into the middle of its copy.
    value: String,
    /// `const` or `static`. Both are one number written in a module body under a name, and a copy
    /// that changes from one keyword to the other is the same copy.
    keyword: String,
}

/// One declaration a scan of a source file found.
#[derive(Clone, Debug)]
struct ScannedDefinition {
    name: String,
    keyword: String,
    line: usize,
}

/// A type a `macro_rules!` arm declares under a macro parameter, rather than under a name.
///
/// `pub struct $name(u32);` defines a type in every crate that invokes the macro, and the name is
/// chosen at the invocation. The template records **which** parameter names the type, counted as an
/// ordinal among the `:ident` fragments the arm's pattern binds, so an invocation's identifiers can
/// be read at that ordinal without expanding anything.
#[derive(Clone, Debug)]
struct MacroTypeTemplate {
    macro_name: String,
    keyword: String,
    /// The position of the naming parameter among the arm pattern's `:ident` fragments.
    parameter_ordinal: usize,
}

/// An invocation of a macro, with the identifiers its token stream carries, in order.
#[derive(Clone, Debug)]
struct MacroInvocation {
    macro_name: String,
    identifiers: Vec<String>,
    line: usize,
}

/// One constant a scan of a source file found.
#[derive(Clone, Debug)]
struct ScannedConstant {
    name: String,
    value: String,
    line: usize,
    /// `const` or `static`, so a finding says which of the two a copy is written as.
    keyword: String,
}

/// What one source file holds, as this rule reads it.
#[derive(Debug, Default)]
struct ScannedSource {
    definitions: Vec<ScannedDefinition>,
    constants: Vec<ScannedConstant>,
    /// Types this file's `macro_rules!` arms declare under a macro parameter.
    macro_templates: Vec<MacroTypeTemplate>,
    /// Macro invocations standing at item level in this file.
    macro_invocations: Vec<MacroInvocation>,
    /// Names of submodules this file declares as a **separate file** under a `cfg` predicate that
    /// is only true in a test build. Those files are not this crate's surface, and the rule reads
    /// that from the declaration rather than from the file's name.
    test_only_submodules: Vec<String>,
    /// False when the braces of the file did not return to zero, which means the scan lost its
    /// place and the counts from this file cannot be trusted.
    balanced: bool,
}

/// Every definition the workspace holds, and every file the scanner could not read.
#[derive(Debug, Default)]
struct SourceInventory {
    types: BTreeMap<String, Vec<TypeDefinition>>,
    constants: BTreeMap<String, Vec<ConstantDefinition>>,
    /// Relative paths of files whose braces did not balance.
    unreadable: Vec<String>,
    /// Every identifier each crate's admitted source mentions.
    ///
    /// The definition side of `SourceInventory` says where a name is *declared*; this says where it
    /// is *spoken*. `E148` needs both: a public type that no crate but its own ever names is a
    /// declaration with no cover, which is `TF-P02-044`'s sentence measured instead of argued.
    words: BTreeMap<String, BTreeSet<String>>,
}

/// One open `mod name { … }` block during a scan.
#[derive(Debug)]
struct ModuleFrame {
    /// The brace depth the block closes back to.
    close_depth: i64,
    /// Whether this block, or a block around it, exists only in a test build.
    test_only: bool,
}

/// Refuses one concept declared twice: a type name defined in more than one crate, and a constant
/// declared with one name and one value in more than one crate. Both without a reason on their
/// allowlist, and both with the other direction — an allowlist line that no longer describes the
/// tree — so neither list can rot into a list nobody checks.
///
/// This is `capacity_has_one_source` one layer up. `TF-P02-015` was named for a number held in two
/// places that drifted; the same shape at the level of types is two crates each holding "their own"
/// idea of one concept, and it has already produced a duplicated durability class, a duplicated
/// commit anchor and a duplicated batch-mutation capability in this tree. A rule kept in a
/// reviewer's memory is a rule that drifts, so this one is a gate.
///
/// The codes:
///
/// - `E137` — a type name defined in two crates with no line on the type allowlist. A type named by
///   a macro parameter counts, and is attributed to the invocation that names it: see
///   [`declared_macro_invocation`] for how far that resolution reaches and what it still misses.
/// - `E138` — a line of the type allowlist for a name that is no longer defined twice, so the line
///   describes nothing. Like `E142` one list over, it is only raised when the name has stopped
///   being defined in two crates **at all**: a line whose duplicate is still live but whose crate
///   set is wrong is `E145`, because ordering the deletion of a record while its subject stands is
///   how a recorded concession turns into no record.
/// - `E145` — a line of the type allowlist that no longer describes its own duplicate: the crates
///   defining the name are not the crates the line names. This is `E144`'s counterpart for types,
///   added 2026-08-25. Until then a type entry was keyed on the **name alone**, so one argued line
///   silenced that name in whatever crates came to hold it: a third `StateAbiVersion`, generated by
///   a macro in a crate the line never named, produced no finding at all.
/// - `E141` — a constant name declared with one value in two crates with no line on the constant
///   allowlist. `TF-P02-036` added it: before that card there was **no** constant check at all,
///   although the duplicate critic's brief described `E138` as one. `E138` never checked a
///   constant and still does not; it checks the type allowlist for rot.
/// - `E142` — a line of the constant allowlist whose duplicate is gone from the tree, so the line
///   describes nothing. It is only raised when the name has stopped being declared in two crates
///   **at all**: a line whose subject is still live is `E144`, because ordering the deletion of a
///   record while its subject stands is how a recorded concession turns into no record.
/// - `E144` — a line of the constant allowlist that no longer describes its own duplicate: the
///   crates holding the value are not the crates the line names, or the value moved while the name
///   is still declared in two crates. The reason on a line names a value and a crate set, and
///   without this code those two places and the tree are bound by nothing — which is how the
///   `AUTHORIZATION_HORIZON_SECONDS` line could name two crates while the gate itself counted
///   three, the third being the serving binary's own production copy.
/// - `E143` — a source file the scanner could not read to the end. A gate that silently counts
///   less than it thinks it counts is the defect this whole card was written for, so a file the
///   scanner loses its place in is a finding rather than a quiet omission.
fn validate_one_definition_per_concept(
    root: &Path,
    errors: &mut Vec<ValidationError>,
) -> Result<(), ValidatorError> {
    // A tree with no Rust workspace has no definitions to hold to one place. The validator's own
    // fixtures are such trees, and so is a documentation-only checkout.
    let workspace = root.join("runtime");
    if !workspace.is_dir() {
        return Ok(());
    }
    let inventory = collect_source_inventory(root, &workspace)?;

    for path in &inventory.unreadable {
        errors.push(validation_error(
            Path::new(path),
            1,
            "E143",
            "the source scanner could not read this file to the end: its braces do not balance, \
             so the definitions it holds were not counted"
                .to_string(),
        ));
    }

    validate_one_definition_per_type(root, &inventory, errors);
    validate_one_definition_per_constant(root, &inventory, errors);
    Ok(())
}

/// `E137`, `E138` and `E145`: one type name, one crate that defines it.
///
/// An entry is keyed on the name **and** the set of crates that define it, the way a constant
/// allowance is keyed on the name, the value and the set of crates. A type has no value the gate
/// can read — two `struct`s under one name are a duplicate whatever their fields say — so the crate
/// set is the whole of what a type entry can pin, and pinning it is what stops one argued line from
/// silencing its name in crates nobody argued for.
///
/// The crate is the unit deliberately, and not the file: `E137` already treats two definitions
/// inside one crate as that crate's business, so an entry pinned to file paths would break on a
/// rename the rule itself does not care about and would make the allowlist a second place to
/// maintain on every move — which is the defect this card exists to remove. The argument is written
/// out in `evidence/TF-P02-036/type-allowlist-scoping.md`.
///
/// **What the pinning does not catch**, measured against the tree on 2026-08-25 rather than
/// assumed. The same list stands at the head of the allowlist file, so a reader of either finds it:
///
/// - A definition that moves **between files of a crate the line already names**. The crate set is
///   unchanged, so nothing the rule reads changes, and the paths a reason quotes stay prose that
///   nothing compares with the tree.
/// - A **second** definition inside a crate the line already names. `E137` counts crates, not
///   definitions.
/// - **What the two definitions are.** A line can be exactly right about the crate set and false
///   about the bytes: `CanonicalWriter`'s nine copies split across two incompatible wire formats,
///   and `AttemptRecoveryLevel`'s two shared no variant. Reading the reason is still a person's job.
/// - A crate that is **renamed**: it reads as one crate leaving and another arriving, so `E145`
///   fires with the wrong story. The rule cannot tell a rename from a move.
/// - Everything [`declared_macro_invocation`] cannot resolve and everything the scanner cannot see.
///   An entry cannot pin a crate the gate never counted.
/// - **Two lines for one name**: the parser keys by name, so a second line replaces the first
///   silently instead of being reported. The tree writes none.
/// - A duplicate under **two different spellings**. `Fixture` and `TestFixture` are two names here,
///   the type-level twin of the constant list's largest hole, and a hand check for the duplicate
///   critic.
fn validate_one_definition_per_type(
    root: &Path,
    inventory: &SourceInventory,
    errors: &mut Vec<ValidationError>,
) {
    let allowlist_path = root.join(DUPLICATE_TYPE_ALLOWLIST);
    let allowed = match fs::read_to_string(&allowlist_path) {
        Ok(text) => parse_type_allowlist(&text),
        Err(_) => {
            errors.push(validation_error(
                Path::new(DUPLICATE_TYPE_ALLOWLIST),
                1,
                "E137",
                "the duplicate-type allowlist is missing, so nothing checks that a type has one \
                 definition"
                    .to_string(),
            ));
            return;
        }
    };

    for (name, places) in &inventory.types {
        // Two files inside one crate are that crate's business: a module kept beside its
        // replacement is a decision the crate made and a reader can see in one place.
        let crates: BTreeSet<String> = places
            .iter()
            .map(|place| place.crate_name.clone())
            .collect();
        if crates.len() < 2 {
            continue;
        }
        let listed = places
            .iter()
            .map(|place| format!("{}:{} ({})", place.relative_path, place.line, place.keyword))
            .collect::<Vec<_>>()
            .join(", ");
        let Some(allowance) = allowed.get(name.as_str()) else {
            // The error is reported against the allowlist, because that is where the decision goes.
            errors.push(validation_error(
                Path::new(DUPLICATE_TYPE_ALLOWLIST),
                1,
                "E137",
                format!(
                    "`{name}` is defined in {} crates ({}) and is not on the allowlist: {listed}. \
                     Give it one definition, or add a line `{name} | {} = reason` saying why more \
                     than one is right.",
                    crates.len(),
                    joined(&crates),
                    joined(&crates)
                ),
            ));
            continue;
        };
        if allowance.crates != crates {
            errors.push(validation_error(
                Path::new(DUPLICATE_TYPE_ALLOWLIST),
                allowance.line,
                "E145",
                format!(
                    "`{name}` is allowed to be defined in {}, but the tree defines it in {}: \
                     {listed}. Correct this line to name the crates that hold the definitions — \
                     the duplicate is still there, so the line is a record to fix and not one to \
                     delete.",
                    joined(&allowance.crates),
                    joined(&crates)
                ),
            ));
        }
    }

    // The other direction: a name on the list that is no longer duplicated is a stale entry, and a
    // stale allowlist is how a list stops meaning anything. A line whose name is still defined in
    // two crates is never sent here, whatever crates those are: that one is corrected (`E145`),
    // because an order to delete a live record is how a concession that was argued for turns into
    // no record at all.
    for allowance in allowed.values() {
        let name = &allowance.name;
        let duplicated = inventory.types.get(name.as_str()).is_some_and(|places| {
            places
                .iter()
                .map(|place| place.crate_name.as_str())
                .collect::<BTreeSet<&str>>()
                .len()
                >= 2
        });
        if !duplicated {
            errors.push(validation_error(
                Path::new(DUPLICATE_TYPE_ALLOWLIST),
                allowance.line,
                "E138",
                format!("`{name}` is on the allowlist and is no longer defined twice"),
            ));
        }
    }
}

/// `E141`, `E142` and `E144`: one number, one place.
///
/// The check compares the name **and** the value. One name over two different values is a
/// different problem — two crates that mean two things by one word — and this rule says nothing
/// about it rather than pretending the two cases are one.
///
/// An allowlist line is scoped to the value and the crates it names, so agreeing that one number
/// may stand in two named crates is not agreeing that the name may hold anything anywhere.
fn validate_one_definition_per_constant(
    root: &Path,
    inventory: &SourceInventory,
    errors: &mut Vec<ValidationError>,
) {
    let allowlist_path = root.join(DUPLICATE_CONSTANT_ALLOWLIST);
    let allowed = match fs::read_to_string(&allowlist_path) {
        Ok(text) => parse_constant_allowlist(&text),
        Err(_) => {
            errors.push(validation_error(
                Path::new(DUPLICATE_CONSTANT_ALLOWLIST),
                1,
                "E141",
                "the duplicate-constant allowlist is missing, so nothing checks that a number has \
                 one definition"
                    .to_string(),
            ));
            return;
        }
    };

    for (name, places) in &inventory.constants {
        for (value, crates) in shared_constant_values(places) {
            let listed = places
                .iter()
                .filter(|place| place.value == value)
                .map(|place| format!("{}:{} ({})", place.relative_path, place.line, place.keyword))
                .collect::<Vec<_>>()
                .join(", ");
            let Some(allowance) = allowed
                .iter()
                .find(|allowance| allowance.name == *name && allowance.value == value)
            else {
                errors.push(validation_error(
                    Path::new(DUPLICATE_CONSTANT_ALLOWLIST),
                    1,
                    "E141",
                    format!(
                        "`{name}` is declared as `{value}` in {} crates and is not on the \
                         allowlist: {listed}. Give the number one definition, or add a line \
                         saying why two are right.",
                        crates.len()
                    ),
                ));
                continue;
            };
            if allowance.crates != crates {
                errors.push(validation_error(
                    Path::new(DUPLICATE_CONSTANT_ALLOWLIST),
                    allowance.line,
                    "E144",
                    format!(
                        "`{name}` is allowed to be `{value}` in {}, but the tree declares that \
                         value in {}: {listed}. Correct this line to name the crates that hold \
                         the copies — the duplicate is still there, so the line is a record to \
                         fix and not one to delete.",
                        joined(&allowance.crates),
                        joined(&crates)
                    ),
                ));
            }
        }
    }

    // The other direction: a line that no longer describes the tree. A line whose duplicate is
    // gone is rot and goes (`E142`); a line whose subject is still in the tree is corrected and
    // must not go (`E144`), because an order to delete a live record is how a concession that was
    // argued for turns into no record at all.
    for allowance in &allowed {
        let places = inventory
            .constants
            .get(allowance.name.as_str())
            .map(Vec::as_slice)
            .unwrap_or_default();
        if shared_constant_values(places)
            .iter()
            .any(|(value, _)| *value == allowance.value)
        {
            continue;
        }
        let name = &allowance.name;
        let value = &allowance.value;
        let live = declaring_crates(places);
        if live.len() >= 2 {
            errors.push(validation_error(
                Path::new(DUPLICATE_CONSTANT_ALLOWLIST),
                allowance.line,
                "E144",
                format!(
                    "`{name}` is on the constant allowlist for `{value}`, which no longer stands \
                     in two crates, but `{name}` is still declared in {} crates: {}. Correct this \
                     line; do not delete a record whose copies are still in the tree.",
                    live.len(),
                    list_places(places)
                ),
            ));
            continue;
        }
        let remains = if places.is_empty() {
            "; the name is gone from the tree".to_string()
        } else {
            format!("; it remains at {}", list_places(places))
        };
        errors.push(validation_error(
            Path::new(DUPLICATE_CONSTANT_ALLOWLIST),
            allowance.line,
            "E142",
            format!(
                "`{name}` is on the constant allowlist and is no longer declared as `{value}` in \
                 two crates{remains}"
            ),
        ));
    }
}

/// Every value of one constant name that two or more crates agree on, with the crates that agree.
fn shared_constant_values(places: &[ConstantDefinition]) -> Vec<(String, BTreeSet<String>)> {
    let mut by_value: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    for place in places {
        by_value
            .entry(place.value.as_str())
            .or_default()
            .insert(place.crate_name.clone());
    }
    by_value
        .into_iter()
        .filter(|(_, crates)| crates.len() >= 2)
        .map(|(value, crates)| (value.to_string(), crates))
        .collect()
}

/// The crates that declare one name, whatever value each of them gives it.
fn declaring_crates(places: &[ConstantDefinition]) -> BTreeSet<&str> {
    places
        .iter()
        .map(|place| place.crate_name.as_str())
        .collect()
}

/// Where a constant name is declared, as a finding lists it.
fn list_places(places: &[ConstantDefinition]) -> String {
    places
        .iter()
        .map(|place| {
            format!(
                "{}:{} ({} `{}`)",
                place.relative_path, place.line, place.keyword, place.value
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// One line of the constant allowlist.
///
/// A line pins the value and the crates, not just the name. Silencing by name alone made one
/// argued value buy silence for every value of that name in every crate: with `TILE = 16` argued
/// for two crates, a fresh `pub const TILE: usize = 32;` in two other crates produced no finding
/// at all.
#[derive(Clone, Debug)]
struct ConstantAllowance {
    name: String,
    value: String,
    crates: BTreeSet<String>,
    line: usize,
}

/// Reads `NAME | value | crate, crate = reason` lines, refusing anything less.
///
/// A bare name is a name nobody argued for. A name with a reason but no value and no crates is a
/// reason nobody can check: the crates a reason names and the crates the gate counts have to be
/// the same two places, and prose cannot be compared with a tree. A malformed line is not an
/// entry, so the duplicate it meant to excuse is reported.
fn parse_constant_allowlist(text: &str) -> Vec<ConstantAllowance> {
    let mut allowed = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((head, reason)) = trimmed.split_once(" = ") else {
            continue;
        };
        if reason.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = head.split(" | ").collect();
        let [name, value, crates] = fields[..] else {
            continue;
        };
        if !is_constant_name(name.trim()) {
            continue;
        }
        let crates: BTreeSet<String> = crates
            .split(',')
            .map(|crate_name| crate_name.trim().to_string())
            .filter(|crate_name| !crate_name.is_empty())
            .collect();
        // One crate is not a duplicate, so a line naming one crate excuses nothing.
        if crates.len() < 2 {
            continue;
        }
        allowed.push(ConstantAllowance {
            name: name.trim().to_string(),
            value: normalize_constant_value(value),
            crates,
            line: index + 1,
        });
    }
    allowed
}

/// One line of the type allowlist.
///
/// A line pins the crates, not just the name. Silencing by name alone made one argued pair buy
/// silence for that name in every crate: with `StateAbiVersion` argued for `tenta-kernels` and
/// `tenta-state`, a third definition of it in a crate the line never named produced no finding at
/// all. That is the same hole the constant list closed on 2026-08-24 by pinning the value and the
/// crate set; a type has no value, so the crate set is the whole of the pin.
#[derive(Clone, Debug)]
struct TypeAllowance {
    name: String,
    crates: BTreeSet<String>,
    line: usize,
}

/// Reads `Name | crate, crate = reason` lines, refusing anything less.
///
/// A bare name is a name nobody argued for. A name with a reason but no crates is a reason nobody
/// can check: the crates a reason names and the crates the gate counts have to be the same places,
/// and prose cannot be compared with a tree. A malformed line is not an entry, so the duplicate it
/// meant to excuse is reported.
///
/// A reason wraps onto further lines, which are not entries: a continuation carries no `Name |`
/// head, so it fails the same check a malformed line fails.
fn parse_type_allowlist(text: &str) -> BTreeMap<String, TypeAllowance> {
    let mut allowed: BTreeMap<String, TypeAllowance> = BTreeMap::new();
    for (index, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((head, reason)) = trimmed.split_once(" = ") else {
            continue;
        };
        if reason.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = head.split(" | ").collect();
        let [name, crates] = fields[..] else {
            continue;
        };
        let name = name.trim();
        if !is_type_name(name) {
            continue;
        }
        let crates: BTreeSet<String> = crates
            .split(',')
            .map(|crate_name| crate_name.trim().to_string())
            .filter(|crate_name| !crate_name.is_empty())
            .collect();
        // One crate is not a duplicate, so a line naming one crate excuses nothing.
        if crates.len() < 2 {
            continue;
        }
        allowed.insert(
            name.to_string(),
            TypeAllowance {
                name: name.to_string(),
                crates,
                line: index + 1,
            },
        );
    }
    allowed
}

/// A set of crate names as a finding prints them.
fn joined(crates: &BTreeSet<String>) -> String {
    crates.iter().cloned().collect::<Vec<_>>().join(", ")
}

/// A type name: `UpperCamel`, alphanumeric.
fn is_type_name(name: &str) -> bool {
    name.chars()
        .next()
        .is_some_and(|first| first.is_ascii_uppercase())
        && name.chars().all(|character| character.is_alphanumeric())
}

/// A constant name: `SCREAMING_SNAKE`, which is what this tree writes and what `rustc` warns for
/// when it is not written.
fn is_constant_name(name: &str) -> bool {
    name.chars()
        .next()
        .is_some_and(|first| first.is_ascii_uppercase())
        && name.chars().all(|character| {
            character.is_ascii_uppercase() || character.is_ascii_digit() || character == '_'
        })
}

/// Walks the workspace once and records every definition it holds.
fn collect_source_inventory(
    root: &Path,
    workspace: &Path,
) -> Result<SourceInventory, ValidatorError> {
    let mut paths = Vec::new();
    collect_rust_sources(workspace, &mut paths)?;

    let mut scans: Vec<(PathBuf, ScannedSource)> = Vec::with_capacity(paths.len());
    // Files and directories that exist only in a test build, derived from the `mod` declaration
    // that reaches them rather than from their name.
    let mut test_only_files: BTreeSet<PathBuf> = BTreeSet::new();
    let mut test_only_directories: Vec<PathBuf> = Vec::new();
    for path in paths {
        let scanned = scan_rust_source(&fs::read_to_string(&path)?);
        for submodule in &scanned.test_only_submodules {
            for candidate in submodule_paths(&path, submodule) {
                test_only_files.insert(candidate.join("mod.rs"));
                test_only_files.insert(candidate.with_extension("rs"));
                test_only_directories.push(candidate);
            }
        }
        scans.push((path, scanned));
    }

    let mut inventory = SourceInventory::default();
    let mut admitted: Vec<(String, String, ScannedSource)> = Vec::with_capacity(scans.len());
    for (path, scanned) in scans {
        let relative_path = slashed(&relative_to(root, &path));
        if !scanned.balanced {
            inventory.unreadable.push(relative_path);
            continue;
        }
        if test_only_files.contains(&path)
            || test_only_directories
                .iter()
                .any(|directory| path.starts_with(directory))
        {
            continue;
        }
        let Some(crate_name) = owning_crate(root, &path) else {
            continue;
        };
        // Identifiers of this file, for the "is this name ever spoken elsewhere" half of `E148`.
        // Read off the same admitted set as the definitions, so test-only code is out of both.
        let mut identifier = String::new();
        let words = inventory.words.entry(crate_name.clone()).or_default();
        for character in fs::read_to_string(root.join(&relative_path))?.chars() {
            if character.is_alphanumeric() || character == '_' {
                identifier.push(character);
            } else if !identifier.is_empty() {
                words.insert(std::mem::take(&mut identifier));
            }
        }
        if !identifier.is_empty() {
            words.insert(identifier);
        }
        admitted.push((relative_path, crate_name, scanned));
    }

    // A `macro_rules!` is in scope for the crate that writes it, and the tree exports none that
    // declares a type, so a template is looked up in the invoking crate and nowhere else. A macro
    // reaching another crate through `#[macro_export]` would define types this rule does not see;
    // measured 2026-08-25, the two exported macros in the tree declare no type.
    let mut templates: BTreeMap<(&str, &str), &MacroTypeTemplate> = BTreeMap::new();
    for (_, crate_name, scanned) in &admitted {
        for template in &scanned.macro_templates {
            templates.insert(
                (crate_name.as_str(), template.macro_name.as_str()),
                template,
            );
        }
    }

    for (relative_path, crate_name, scanned) in &admitted {
        for invocation in &scanned.macro_invocations {
            let Some(template) =
                templates.get(&(crate_name.as_str(), invocation.macro_name.as_str()))
            else {
                continue;
            };
            let Some(name) = invocation.identifiers.get(template.parameter_ordinal) else {
                continue;
            };
            inventory
                .types
                .entry(name.clone())
                .or_default()
                .push(TypeDefinition {
                    crate_name: crate_name.clone(),
                    relative_path: relative_path.clone(),
                    line: invocation.line,
                    keyword: format!("{} via {}!", template.keyword, template.macro_name),
                });
        }
    }

    for (relative_path, crate_name, scanned) in admitted {
        for definition in scanned.definitions {
            inventory
                .types
                .entry(definition.name)
                .or_default()
                .push(TypeDefinition {
                    crate_name: crate_name.clone(),
                    relative_path: relative_path.clone(),
                    line: definition.line,
                    keyword: definition.keyword,
                });
        }
        for constant in scanned.constants {
            inventory
                .constants
                .entry(constant.name)
                .or_default()
                .push(ConstantDefinition {
                    crate_name: crate_name.clone(),
                    relative_path: relative_path.clone(),
                    line: constant.line,
                    value: constant.value,
                    keyword: constant.keyword,
                });
        }
    }
    for places in inventory.types.values_mut() {
        places.sort();
    }
    for places in inventory.constants.values_mut() {
        places.sort();
    }
    Ok(inventory)
}

/// Every `.rs` file under `directory`, in a fixed order.
fn collect_rust_sources(directory: &Path, paths: &mut Vec<PathBuf>) -> Result<(), ValidatorError> {
    if !directory.is_dir() {
        return Ok(());
    }
    let mut entries = fs::read_dir(directory)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(std::fs::DirEntry::path);
    for entry in entries {
        let path = entry.path();
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_string();
        if path.is_dir() {
            // Build output is not source, and neither is a vendored checkout.
            if name == "target" || name == ".git" {
                continue;
            }
            collect_rust_sources(&path, paths)?;
            continue;
        }
        if name.ends_with(".rs") {
            paths.push(path);
        }
    }
    Ok(())
}

/// Where `mod name;` written in `declaring` can put the module's file.
///
/// Returns the extension-less bases: `<base>.rs` and `<base>/mod.rs` are both the module, and
/// everything under `<base>/` is inside it.
fn submodule_paths(declaring: &Path, name: &str) -> Vec<PathBuf> {
    let Some(directory) = declaring.parent() else {
        return Vec::new();
    };
    let stem = declaring
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or_default();
    if stem == "mod" || stem == "lib" || stem == "main" {
        vec![directory.join(name)]
    } else {
        // The 2018 layout: `foo.rs` holds `mod bar;`, and `bar` lives in `foo/`.
        vec![directory.join(stem).join(name)]
    }
}

/// Reads one Rust source file as data.
///
/// Line-by-line with a brace count, over a copy of the text in which every comment and every
/// literal has been replaced by spaces. The masking is what makes the brace count trustworthy: a
/// `b'{'` in a parser, a `}` in a format string and a `{` in a doc comment all used to move a
/// naive counter. The scan reports whether the braces returned to zero, so a file it could not
/// follow becomes `E143` rather than a silent undercount.
fn scan_rust_source(text: &str) -> ScannedSource {
    let masked = mask_rust_source(text, MaskedContent::CommentsAndLiterals);
    let masked_lines: Vec<&str> = masked.lines().collect();
    // The value of a constant is sliced out of this copy: a literal is part of the value, a
    // comment never is. Slicing it out of the raw text let `const TRIALS: usize =\n // …\n 10;`
    // read as a different constant from `const TRIALS: usize = 10;`.
    let uncommented = mask_rust_source(text, MaskedContent::CommentsOnly);
    let uncommented_lines: Vec<&str> = uncommented.lines().collect();
    let mut scanned = ScannedSource::default();

    let mut depth: i64 = 0;
    let mut modules: Vec<ModuleFrame> = Vec::new();
    // The depth the innermost `macro_rules!` body was opened at, while one is open.
    let mut macro_body: Option<i64> = None;
    // The name of that macro, and the `:ident` fragments its first arm's pattern binds, in order.
    let mut macro_name = String::new();
    let mut macro_parameters: Vec<String> = Vec::new();
    let mut attributes = String::new();
    let mut attribute_open: i64 = 0;

    for (index, line) in masked_lines.iter().enumerate() {
        // Attributes attach to the item that follows them, which `rustfmt` puts on the next line
        // but the grammar allows on this one. Both are read: an item is not hidden by writing
        // `#[repr(C)] pub struct Foo;`.
        let leading = line.trim_start();
        let mut column = line.chars().count() - leading.chars().count();
        let mut trimmed = leading.trim_end();
        if attribute_open > 0 {
            match attribute_end(trimmed, attribute_open) {
                Ok(end) => {
                    attributes.push_str(&trimmed[..end]);
                    attribute_open = 0;
                    (column, trimmed) = advance(column, trimmed, end);
                }
                Err(left) => {
                    attributes.push_str(trimmed);
                    attribute_open = left;
                    depth += brace_delta(line);
                    continue;
                }
            }
        }
        while trimmed.starts_with("#[") {
            match attribute_end(trimmed, 0) {
                Ok(end) => {
                    attributes.push_str(&trimmed[..end]);
                    (column, trimmed) = advance(column, trimmed, end);
                }
                Err(left) => {
                    attributes.push_str(trimmed);
                    attribute_open = left;
                    trimmed = "";
                }
            }
        }
        if !trimmed.is_empty() {
            let inside_test_module = modules.iter().any(|frame| frame.test_only);
            // An item sits directly in a module body, or in the body of a macro arm — one brace for
            // `macro_rules! name {`, one for `(pattern) => {`. A declaration inside an `impl` or a
            // function body is neither, which is how 3011 associated constants stay out of a rule
            // about free-standing ones.
            let at_item_level =
                depth == modules.len() as i64 || macro_body.is_some_and(|start| depth == start + 2);
            if let Some((name, has_body)) = declared_module(trimmed) {
                let test_only = attribute_is_test_only(&attributes) || inside_test_module;
                if has_body {
                    modules.push(ModuleFrame {
                        close_depth: depth,
                        test_only,
                    });
                } else if test_only {
                    scanned.test_only_submodules.push(name);
                }
            } else if macro_body.is_none() && trimmed.starts_with("macro_rules!") {
                macro_body = Some(depth);
                macro_name = trimmed
                    .strip_prefix("macro_rules!")
                    .map(str::trim_start)
                    .and_then(identifier)
                    .unwrap_or_default();
                macro_parameters = macro_arm_parameters(&masked_lines, index);
            } else if at_item_level && !inside_test_module {
                if let Some((keyword, name)) = declared_type(trimmed) {
                    scanned.definitions.push(ScannedDefinition {
                        name,
                        keyword: keyword.to_string(),
                        line: index + 1,
                    });
                } else if let Some((keyword, parameter)) =
                    macro_body.and_then(|_| declared_macro_type(trimmed))
                {
                    // A type named by a macro parameter is defined once per invocation, and this
                    // is the line that says which parameter names it. The definitions themselves
                    // are produced in `collect_source_inventory`, where the invocations are known.
                    if let Some(parameter_ordinal) = macro_parameters
                        .iter()
                        .position(|bound| *bound == parameter)
                    {
                        scanned.macro_templates.push(MacroTypeTemplate {
                            macro_name: macro_name.clone(),
                            keyword: keyword.to_string(),
                            parameter_ordinal,
                        });
                    }
                } else if macro_body.is_none() {
                    if let Some(invocation) =
                        declared_macro_invocation(&masked_lines, index, column, trimmed)
                    {
                        scanned.macro_invocations.push(invocation);
                    }
                    // A constant inside a macro body is written once and expanded wherever the
                    // macro is invoked; its value is only known at the invocation. Counting the
                    // definition site would be counting a template, so those are left out and
                    // `evidence/TF-P02-036/` records that they are.
                    else if let Some(constant) =
                        declared_constant(&masked_lines, &uncommented_lines, index, column, trimmed)
                    {
                        scanned.constants.push(constant);
                    }
                }
            }
            attributes.clear();
        }
        depth += brace_delta(line);
        if macro_body.is_some_and(|start| depth <= start) {
            macro_body = None;
        }
        while modules
            .last()
            .is_some_and(|frame| depth <= frame.close_depth)
        {
            modules.pop();
        }
    }
    scanned.balanced = depth == 0;
    scanned
}

/// What a mask takes out of a source file.
///
/// The brace count needs every literal out of the way: a `b'{'` in a parser and a `}` in a format
/// string both moved a naive counter. A constant's **value**, on the other hand, is sliced out of
/// the text after masking, and there the literal *is* the value — `*b"GGUF"` is exactly the thing
/// two crates must not hold twice. So the same scan runs in two modes over one file. A comment is
/// never part of a value and is taken out in both: reading the value out of the raw text let a
/// comment written inside the value change it, which silenced `E141` over a live duplicate and
/// then made `E142` order the deletion of the allowlist line that recorded it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MaskedContent {
    /// Comments and literals become spaces.
    CommentsAndLiterals,
    /// Comments become spaces; a literal keeps its characters.
    CommentsOnly,
}

/// Replaces the content of every comment — and, under `CommentsAndLiterals`, of every literal —
/// with spaces, keeping the character count and every newline so an offset in the masked text is
/// the same offset in the original.
fn mask_rust_source(source: &str, content: MaskedContent) -> String {
    let mask_literals = content == MaskedContent::CommentsAndLiterals;
    let characters: Vec<char> = source.chars().collect();
    let mut masked = String::with_capacity(source.len());
    let mut index = 0usize;
    // One character of a literal: a space when literals are masked, the character itself when they
    // are kept. A newline always survives, or every line after it would move.
    let literal = |character: char| {
        if mask_literals && character != '\n' {
            ' '
        } else {
            character
        }
    };
    while index < characters.len() {
        let character = characters[index];
        // A line comment runs to the newline.
        if character == '/' && characters.get(index + 1) == Some(&'/') {
            while index < characters.len() && characters[index] != '\n' {
                masked.push(' ');
                index += 1;
            }
            continue;
        }
        // A block comment, which Rust allows to nest.
        if character == '/' && characters.get(index + 1) == Some(&'*') {
            let mut nesting = 0usize;
            while index < characters.len() {
                if characters[index] == '/' && characters.get(index + 1) == Some(&'*') {
                    nesting += 1;
                    masked.push_str("  ");
                    index += 2;
                    continue;
                }
                if characters[index] == '*' && characters.get(index + 1) == Some(&'/') {
                    nesting -= 1;
                    masked.push_str("  ");
                    index += 2;
                    if nesting == 0 {
                        break;
                    }
                    continue;
                }
                masked.push(if characters[index] == '\n' { '\n' } else { ' ' });
                index += 1;
            }
            continue;
        }
        // A raw string: `r"…"`, `r#"…"#`, `r##"…"##`. The hash count is the terminator.
        if character == 'r' {
            let mut hashes = 0usize;
            while characters.get(index + 1 + hashes) == Some(&'#') {
                hashes += 1;
            }
            if characters.get(index + 1 + hashes) == Some(&'"') {
                for offset in 0..=(1 + hashes) {
                    masked.push(literal(characters[index + offset]));
                }
                index += hashes + 2;
                loop {
                    if index >= characters.len() {
                        break;
                    }
                    if characters[index] == '"'
                        && (0..hashes)
                            .all(|offset| characters.get(index + 1 + offset) == Some(&'#'))
                    {
                        for offset in 0..=hashes {
                            masked.push(literal(characters[index + offset]));
                        }
                        index += hashes + 1;
                        break;
                    }
                    masked.push(literal(characters[index]));
                    index += 1;
                }
                continue;
            }
        }
        // A byte string or byte character keeps its `b` prefix out of the way first.
        if character == 'b'
            && (characters.get(index + 1) == Some(&'"') || characters.get(index + 1) == Some(&'\''))
        {
            masked.push(literal(character));
            index += 1;
            continue;
        }
        if character == '"' {
            masked.push(literal(character));
            index += 1;
            while index < characters.len() {
                if characters[index] == '\\' {
                    masked.push(literal(characters[index]));
                    if index + 1 < characters.len() {
                        masked.push(literal(characters[index + 1]));
                    }
                    index += 2;
                    continue;
                }
                if characters[index] == '"' {
                    masked.push(literal(characters[index]));
                    index += 1;
                    break;
                }
                masked.push(literal(characters[index]));
                index += 1;
            }
            continue;
        }
        if character == '\'' {
            // A character literal, or a lifetime. `'\n'` and `'x'` are literals; `'a` is not.
            if characters.get(index + 1) == Some(&'\\') {
                let mut end = index + 2;
                while end < characters.len() && characters[end] != '\'' {
                    end += 1;
                }
                let stop = (end + 1).min(characters.len());
                for character in characters.iter().take(stop).skip(index) {
                    masked.push(literal(*character));
                }
                index = stop;
                continue;
            }
            if characters.get(index + 2) == Some(&'\'') {
                for character in characters.iter().skip(index).take(3) {
                    masked.push(literal(*character));
                }
                index += 3;
                continue;
            }
        }
        masked.push(character);
        index += 1;
    }
    masked
}

/// How much a line moves the brace depth.
fn brace_delta(line: &str) -> i64 {
    let opens = line.chars().filter(|character| *character == '{').count() as i64;
    let closes = line.chars().filter(|character| *character == '}').count() as i64;
    opens - closes
}

/// Where the attribute open at `nesting` ends: the byte offset just past the `]` that closes it, or
/// the nesting left over when it does not close on this line.
fn attribute_end(text: &str, nesting: i64) -> Result<usize, i64> {
    let mut nesting = nesting;
    for (index, character) in text.char_indices() {
        match character {
            '[' => nesting += 1,
            ']' => {
                nesting -= 1;
                if nesting <= 0 {
                    return Ok(index + character.len_utf8());
                }
            }
            _ => {}
        }
    }
    Err(nesting)
}

/// Steps `text` past its first `end` bytes and over the whitespace that follows, keeping the
/// character column in step so a constant's value can still be sliced out of the original line.
fn advance(column: usize, text: &str, end: usize) -> (usize, &str) {
    let consumed = text[..end].chars().count();
    let rest = &text[end..];
    let spaces = rest.chars().count() - rest.trim_start().chars().count();
    (column + consumed + spaces, rest.trim())
}

/// The visibility a declaration carries, and what follows it.
///
/// `None` where no visibility is written: a module-private type cannot be named from another crate
/// at all, so two of them are not one concept in two public places. `evidence/TF-P02-036/` records
/// how many of those the tree holds and which of them share a name, so the boundary is a measured
/// decision rather than a gap.
fn strip_visibility(line: &str) -> Option<&str> {
    if let Some(rest) = line.strip_prefix("pub(") {
        let close = rest.find(')')?;
        return Some(rest[(close + 1)..].trim_start());
    }
    line.strip_prefix("pub ").map(str::trim_start)
}

/// The module a line declares, and whether the module's body is written here.
fn declared_module(line: &str) -> Option<(String, bool)> {
    let rest = strip_visibility(line).unwrap_or(line);
    let rest = rest.strip_prefix("mod ")?;
    let name = identifier(rest)?;
    let tail = rest[name.len()..].trim_start();
    if tail.starts_with('{') {
        return Some((name, true));
    }
    if tail.starts_with(';') {
        return Some((name, false));
    }
    None
}

/// The type a line declares, if the line declares one with a visibility.
fn declared_type(line: &str) -> Option<(&'static str, String)> {
    let rest = strip_visibility(line)?;
    for keyword in DECLARED_TYPE_KEYWORDS {
        let Some(tail) = rest
            .strip_prefix(keyword)
            .filter(|tail| tail.starts_with(char::is_whitespace))
        else {
            continue;
        };
        // A name written `$name` is a macro parameter: the type is named where the macro is
        // invoked, not here, and this rule does not expand macros.
        let name = identifier(tail.trim_start())?;
        return Some((keyword, name));
    }
    None
}

/// The type a `macro_rules!` arm declares under a macro parameter, as `(keyword, parameter)`.
///
/// `pub struct $name(u32);` names no type here — it names one in every crate that invokes the
/// macro. [`declared_type`] returns `None` for the line, which is correct and is also why half of
/// `StateAbiVersion` was invisible to `E137` until 2026-08-25.
fn declared_macro_type(line: &str) -> Option<(&'static str, String)> {
    let rest = strip_visibility(line)?;
    for keyword in DECLARED_TYPE_KEYWORDS {
        let Some(tail) = rest
            .strip_prefix(keyword)
            .filter(|tail| tail.starts_with(char::is_whitespace))
        else {
            continue;
        };
        let parameter = tail.trim_start().strip_prefix('$')?;
        return Some((keyword, identifier(parameter)?));
    }
    None
}

/// The `:ident` fragments the first arm of the `macro_rules!` opened at `start` binds, in order.
///
/// The ordinal is the whole mechanism: a macro that declares its type as `$name` and binds `$name`
/// as its first `:ident` is named by the first identifier of every invocation. Only the **first**
/// arm is read. A macro whose later arms bind their parameters in another order would be resolved
/// against the first arm's order, and a macro that declares a type from a parameter the first arm
/// does not bind is dropped rather than guessed at — the tree holds neither shape, measured
/// 2026-08-25 over all 18 type-declaring macros.
fn macro_arm_parameters(masked_lines: &[&str], start: usize) -> Vec<String> {
    let mut parameters: Vec<String> = Vec::new();
    for line in masked_lines.iter().skip(start) {
        let pattern = match line.find("=>") {
            Some(arrow) => &line[..arrow],
            None => line,
        };
        let characters: Vec<char> = pattern.chars().collect();
        let mut index = 0usize;
        while index < characters.len() {
            if characters[index] != '$' {
                index += 1;
                continue;
            }
            let tail: String = characters[(index + 1)..].iter().collect();
            let Some(name) = identifier(&tail) else {
                index += 1;
                continue;
            };
            let after = tail[name.len()..].trim_start();
            if let Some(kind) = after.strip_prefix(':').map(str::trim_start)
                && identifier(kind).as_deref() == Some("ident")
                && !parameters.contains(&name)
            {
                parameters.push(name.clone());
            }
            index += 1 + name.chars().count();
        }
        if line.contains("=>") {
            break;
        }
    }
    parameters
}

/// The words a macro invocation can carry that are not the name of anything it defines.
///
/// `wire_layout!` writes `pub enum FrameField;` into its own argument list, so an invocation's
/// identifiers have to be read past the keywords or the first one would be `pub`.
const RUST_KEYWORDS: &[&str] = &[
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern",
    "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub",
    "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true", "type",
    "unsafe", "use", "where", "while",
];

/// The macro invocation a line begins, with every identifier its token stream carries.
///
/// Read from the masked copy, so a string literal and a doc comment contribute nothing. An
/// identifier that follows `::` is a path segment rather than an argument and is skipped, and so is
/// one that follows `$`.
fn declared_macro_invocation(
    masked_lines: &[&str],
    index: usize,
    column: usize,
    item: &str,
) -> Option<MacroInvocation> {
    let macro_name = identifier(item)?;
    let after = item[macro_name.len()..].trim_start();
    let rest = after.strip_prefix('!')?.trim_start();
    if !rest.starts_with(['(', '{', '[']) {
        return None;
    }
    let opening = column + item.chars().count() - rest.chars().count();

    let mut identifiers = Vec::new();
    let mut nesting: i64 = 0;
    let mut start = opening;
    for line in masked_lines.iter().skip(index) {
        let characters: Vec<char> = line.chars().collect();
        let mut position = start.min(characters.len());
        while position < characters.len() {
            let character = characters[position];
            match character {
                '(' | '[' | '{' => nesting += 1,
                ')' | ']' | '}' => {
                    nesting -= 1;
                    if nesting <= 0 {
                        return Some(MacroInvocation {
                            macro_name,
                            identifiers,
                            line: index + 1,
                        });
                    }
                }
                _ if character.is_alphabetic() || character == '_' => {
                    let tail: String = characters[position..].iter().collect();
                    let Some(name) = identifier(&tail) else {
                        position += 1;
                        continue;
                    };
                    let previous = position
                        .checked_sub(1)
                        .and_then(|before| characters.get(before));
                    let path_segment = previous == Some(&':') || previous == Some(&'$');
                    if !path_segment && !RUST_KEYWORDS.contains(&name.as_str()) {
                        identifiers.push(name.clone());
                    }
                    position += name.chars().count();
                    continue;
                }
                _ => {}
            }
            position += 1;
        }
        start = 0;
    }
    None
}

/// The constant a line declares, with its value read to the closing `;`.
///
/// `const` and `static` are both read, and into one namespace. A module-level `static NAME: T = v;`
/// is one number written in one place under a name exactly as a `const` is, so converting both
/// copies of a duplicated constant to `static` must not make the duplicate vanish — it did, and it
/// took the allowlist line that recorded the duplicate with it, because `E142` then reported the
/// entry as rot.
fn declared_constant(
    masked_lines: &[&str],
    uncommented_lines: &[&str],
    index: usize,
    column: usize,
    item: &str,
) -> Option<ScannedConstant> {
    let line = masked_lines[index];
    let rest = strip_visibility(item).unwrap_or(item);
    let (keyword, tail) = match rest.strip_prefix("const ") {
        Some(tail) => ("const", tail),
        // `static mut NAME` is still one name holding one value at one place.
        None => {
            let tail = rest.strip_prefix("static ")?;
            ("static", tail.strip_prefix("mut ").unwrap_or(tail))
        }
    };
    let head = tail.trim_start();
    let name = identifier(head)?;
    // `const fn` is a function, not a number.
    if name == "fn" {
        return None;
    }
    // `head` is a suffix of `item`, so the difference in character counts is where it starts, and
    // `column` is where `item` starts in the line.
    let name_end = column + item.chars().count() - head.chars().count() + name.chars().count();
    let equals = find_assignment(line, name_end)?;
    let (end_line, end_column) = find_statement_end(masked_lines, index, equals + 1)?;

    let mut value = String::new();
    if end_line == index {
        value.push_str(slice_by_characters(
            uncommented_lines[index],
            equals + 1,
            end_column,
        ));
    } else {
        value.push_str(slice_by_characters(
            uncommented_lines[index],
            equals + 1,
            uncommented_lines[index].chars().count(),
        ));
        for line in uncommented_lines.iter().take(end_line).skip(index + 1) {
            value.push(' ');
            value.push_str(line);
        }
        value.push(' ');
        value.push_str(slice_by_characters(
            uncommented_lines[end_line],
            0,
            end_column,
        ));
    }
    Some(ScannedConstant {
        name,
        value: normalize_constant_value(&value),
        line: index + 1,
        keyword: keyword.to_string(),
    })
}

/// The character offset of the `=` that opens a constant's value.
///
/// The type may hold a `;` — `[u8; 4]` — so the value starts at the assignment, not at the first
/// punctuation. `==`, `=>` and the comparison operators are not assignments.
fn find_assignment(line: &str, from: usize) -> Option<usize> {
    let characters: Vec<char> = line.chars().collect();
    let mut index = from.min(characters.len());
    while index < characters.len() {
        if characters[index] == '=' {
            let next = characters.get(index + 1);
            let previous = if index == 0 {
                None
            } else {
                characters.get(index - 1)
            };
            let compound = matches!(next, Some('=') | Some('>'))
                || matches!(
                    previous,
                    Some('=' | '!' | '<' | '>' | '+' | '-' | '*' | '/' | '%')
                );
            if !compound {
                return Some(index);
            }
        }
        index += 1;
    }
    None
}

/// Where the `;` that ends the statement is, counting brackets so an array literal's own `;` is not
/// mistaken for it.
fn find_statement_end(
    masked_lines: &[&str],
    start_line: usize,
    start_column: usize,
) -> Option<(usize, usize)> {
    let mut nesting: i64 = 0;
    let mut column = start_column;
    for (offset, line) in masked_lines.iter().enumerate().skip(start_line) {
        let characters: Vec<char> = line.chars().collect();
        let mut index = if offset == start_line { column } else { 0 };
        while index < characters.len() {
            match characters[index] {
                '(' | '[' | '{' => nesting += 1,
                ')' | ']' | '}' => nesting -= 1,
                ';' if nesting <= 0 => return Some((offset, index)),
                _ => {}
            }
            index += 1;
        }
        column = 0;
    }
    None
}

/// The characters of `line` from `start` up to `end`, counted in characters rather than bytes.
fn slice_by_characters(line: &str, start: usize, end: usize) -> &str {
    let from = line
        .char_indices()
        .nth(start)
        .map_or(line.len(), |(index, _)| index);
    let to = line
        .char_indices()
        .nth(end)
        .map_or(line.len(), |(index, _)| index);
    if to <= from { "" } else { &line[from..to] }
}

/// Collapses whitespace, and removes the digit separators of a plain decimal integer so `16_384`
/// and `16384` are one number rather than two.
fn normalize_constant_value(value: &str) -> String {
    let collapsed = value.split_whitespace().collect::<Vec<_>>().join(" ");
    let digits_and_separators = collapsed
        .chars()
        .all(|character| character.is_ascii_digit() || character == '_');
    if digits_and_separators
        && collapsed
            .chars()
            .next()
            .is_some_and(|first| first.is_ascii_digit())
    {
        return collapsed.replace('_', "");
    }
    collapsed
}

/// The identifier at the start of `text`, if there is one.
fn identifier(text: &str) -> Option<String> {
    let name: String = text
        .chars()
        .take_while(|character| character.is_alphanumeric() || *character == '_')
        .collect();
    if name.is_empty() { None } else { Some(name) }
}

/// Whether the attributes collected before an item put it in a test build only.
fn attribute_is_test_only(attributes: &str) -> bool {
    let mut rest = attributes;
    while let Some(start) = rest.find("#[cfg(") {
        let after = &rest[(start + "#[cfg".len())..];
        let Some(predicate) = balanced_parentheses(after) else {
            return false;
        };
        if cfg_predicate_is_test_only(predicate, 0) {
            return true;
        }
        rest = &after[(predicate.len() + 2)..];
    }
    false
}

/// The text inside the parentheses `text` opens with.
fn balanced_parentheses(text: &str) -> Option<&str> {
    if !text.starts_with('(') {
        return None;
    }
    let mut nesting = 0usize;
    for (index, character) in text.char_indices() {
        match character {
            '(' => nesting += 1,
            ')' => {
                nesting -= 1;
                if nesting == 0 {
                    return Some(&text[1..index]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Whether a `cfg` predicate can only be true in a test build.
///
/// `test` is one. `all(…)` is one as soon as any member is. `any(…)` is one only when every member
/// is — which is exactly why `#[cfg(any(test, feature = "fixture"))] pub mod fixture;` is **not**
/// test-only and is read: a consumer that turns the feature on gets that module. `TF-P02-012` found
/// a cipher pretending to be crypto-erase inside such a file, and a rule that skipped it by name
/// would have skipped it here too.
fn cfg_predicate_is_test_only(predicate: &str, depth: usize) -> bool {
    if depth > MAX_CFG_PREDICATE_DEPTH {
        return false;
    }
    let predicate = predicate.trim();
    if predicate == "test" {
        return true;
    }
    for keyword in ["all", "any"] {
        let Some(rest) = predicate.strip_prefix(keyword) else {
            continue;
        };
        let Some(inner) = balanced_parentheses(rest) else {
            continue;
        };
        if inner.chars().count() + 2 != rest.chars().count() {
            continue;
        }
        let arguments = split_top_level(inner, ',');
        if arguments.is_empty() {
            return false;
        }
        return if keyword == "all" {
            arguments
                .iter()
                .any(|argument| cfg_predicate_is_test_only(argument, depth + 1))
        } else {
            arguments
                .iter()
                .all(|argument| cfg_predicate_is_test_only(argument, depth + 1))
        };
    }
    false
}

/// Splits on `separator` at parenthesis depth zero.
fn split_top_level(text: &str, separator: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut nesting = 0i64;
    let mut start = 0usize;
    for (index, character) in text.char_indices() {
        match character {
            '(' | '[' => nesting += 1,
            ')' | ']' => nesting -= 1,
            _ if character == separator && nesting == 0 => {
                parts.push(text[start..index].trim());
                start = index + character.len_utf8();
            }
            _ => {}
        }
    }
    let last = text[start..].trim();
    if !last.is_empty() {
        parts.push(last);
    }
    parts.retain(|part| !part.is_empty());
    parts
}

/// Which crate a source file belongs to: the nearest ancestor holding a `Cargo.toml`.
fn owning_crate(root: &Path, path: &Path) -> Option<String> {
    let mut current = path.parent();
    while let Some(directory) = current {
        if !directory.starts_with(root) {
            return None;
        }
        let manifest = directory.join("Cargo.toml");
        if manifest.is_file() {
            let text = fs::read_to_string(&manifest).ok()?;
            for line in text.lines() {
                if let Some(name) = line.strip_prefix("name = ") {
                    return Some(name.trim().trim_matches('"').to_string());
                }
            }
            return None;
        }
        current = directory.parent();
    }
    None
}

#[cfg(test)]
mod one_definition_per_concept_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TREE_NUMBER: AtomicU64 = AtomicU64::new(0);

    /// A repository holding a Rust workspace, the two allowlists, and nothing else the validator
    /// looks at.
    ///
    /// The sources are written as files rather than described to the rule, because the whole point
    /// of the rule is that it reads sources. A fixture that handed it a parsed declaration list
    /// would be testing the part that cannot be wrong.
    struct Tree {
        root: PathBuf,
    }

    impl Tree {
        fn new() -> Self {
            let number = TREE_NUMBER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "tentaforge-one-definition-{}-{number}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(root.join("runtime/tools/task-validator/data"))
                .expect("cannot create fixture data directory");
            let tree = Self { root };
            tree.type_allowlist("# no entries\n");
            tree.constant_allowlist("# no entries\n");
            tree
        }

        /// Writes one source file into one crate, creating the crate's manifest the first time.
        fn source(&self, directory: &str, crate_name: &str, file: &str, body: &str) {
            let crate_root = self.root.join("runtime").join(directory);
            fs::create_dir_all(&crate_root).expect("cannot create fixture crate");
            let manifest = crate_root.join("Cargo.toml");
            if !manifest.is_file() {
                fs::write(
                    &manifest,
                    format!("[package]\nname = \"{crate_name}\"\nversion = \"0.1.0\"\n"),
                )
                .expect("cannot write fixture manifest");
            }
            let path = crate_root.join(file);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("cannot create fixture source directory");
            }
            fs::write(path, body).expect("cannot write fixture source");
        }

        fn type_allowlist(&self, text: &str) {
            fs::write(
                self.root
                    .join("runtime/tools/task-validator/data/duplicate-type-allowlist.md"),
                text,
            )
            .expect("cannot write fixture type allowlist");
        }

        fn constant_allowlist(&self, text: &str) {
            fs::write(
                self.root
                    .join("runtime/tools/task-validator/data/duplicate-constant-allowlist.md"),
                text,
            )
            .expect("cannot write fixture constant allowlist");
        }

        fn findings(&self) -> Vec<ValidationError> {
            let root = fs::canonicalize(&self.root).expect("cannot canonicalize fixture root");
            let mut errors = Vec::new();
            validate_one_definition_per_concept(&root, &mut errors).expect("the rule ran");
            errors
        }

        fn codes(&self) -> Vec<&'static str> {
            self.findings()
                .into_iter()
                .map(|error| error.code)
                .collect()
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    /// Writes one name twice, once in each of two crates, with the given declarations.
    fn duplicated(left: &str, right: &str) -> Tree {
        let tree = Tree::new();
        tree.source("crates/left", "left-crate", "src/lib.rs", left);
        tree.source("crates/right", "right-crate", "src/lib.rs", right);
        tree
    }

    fn reported(errors: &[ValidationError], code: &str, needle: &str) -> bool {
        errors
            .iter()
            .any(|error| error.code == code && error.message.contains(needle))
    }

    // ---- the kinds the tree writes ----------------------------------------------------------

    #[test]
    fn a_pub_struct_defined_in_two_crates_returns_e137() {
        let tree = duplicated(
            "pub struct Anchor {\n    pub id: u64,\n}\n",
            "pub struct Anchor;\n",
        );

        let errors = tree.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E137")
            .expect("the duplicated struct is reported");
        assert!(
            finding.message.contains("`Anchor` is defined in 2 crates"),
            "message: {}",
            finding.message
        );
        assert!(
            finding
                .message
                .contains("crates/left/src/lib.rs:1 (struct)"),
            "message: {}",
            finding.message
        );
        assert_eq!(
            finding.path,
            PathBuf::from("runtime/tools/task-validator/data/duplicate-type-allowlist.md")
        );
    }

    #[test]
    fn a_pub_enum_defined_in_two_crates_returns_e137() {
        let tree = duplicated(
            "pub enum Phase {\n    Prefill,\n}\n",
            "pub enum Phase {\n    Decode,\n}\n",
        );

        assert!(
            reported(&tree.findings(), "E137", "`Phase` is defined in 2 crates"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// The first kind the old detector could not see.
    #[test]
    fn a_pub_trait_defined_in_two_crates_returns_e137() {
        let tree = duplicated(
            "pub trait Reported {\n    fn grade(&self) -> u8;\n}\n",
            "pub trait Reported: Send {\n    fn grade(&self) -> u8;\n}\n",
        );

        let errors = tree.findings();

        assert!(
            reported(&errors, "E137", "`Reported` is defined in 2 crates"),
            "findings: {errors:#?}"
        );
        assert!(
            reported(&errors, "E137", "(trait)"),
            "the finding names the keyword: {errors:#?}"
        );
    }

    /// The second one.
    #[test]
    fn a_pub_type_alias_defined_in_two_crates_returns_e137() {
        let tree = duplicated(
            "pub type Verdict<T> = Result<T, ()>;\n",
            "pub type Verdict = u32;\n",
        );

        assert!(
            reported(&tree.findings(), "E137", "`Verdict` is defined in 2 crates"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// The third: a crate-private type is still one concept in two crates, and the critic panel
    /// named this one specifically.
    #[test]
    fn a_pub_crate_struct_defined_in_two_crates_returns_e137() {
        let tree = duplicated(
            "pub(crate) struct CanonicalWriter {\n    bytes: Vec<u8>,\n}\n",
            "pub struct CanonicalWriter;\n",
        );

        assert!(
            reported(
                &tree.findings(),
                "E137",
                "`CanonicalWriter` is defined in 2 crates"
            ),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// A type name is a type name: `struct` in one crate and `trait` in another is one name with
    /// two definitions, and the finding says which is which.
    #[test]
    fn a_struct_and_a_trait_of_one_name_return_e137() {
        let tree = duplicated(
            "pub struct Device {\n    id: u32,\n}\n",
            "pub trait Device {\n    fn id(&self) -> u32;\n}\n",
        );

        let errors = tree.findings();

        assert!(
            reported(&errors, "E137", "(struct)") && reported(&errors, "E137", "(trait)"),
            "the finding names both keywords: {errors:#?}"
        );
    }

    /// A type written inside a `macro_rules!` body is the crate's surface as much as any other.
    #[test]
    fn a_type_generated_inside_a_macro_body_returns_e137() {
        let tree = duplicated(
            "macro_rules! stages {\n    ($($name:ident),+) => {\n        pub enum PipelineStage {\n            $($name,)+\n        }\n    };\n}\n\nstages!(Admit, Plan);\n",
            "pub enum PipelineStage {\n    Admit,\n}\n",
        );

        assert!(
            reported(
                &tree.findings(),
                "E137",
                "`PipelineStage` is defined in 2 crates"
            ),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// A name written `$name` is chosen where the macro is invoked, so it is not a definition here
    /// and must not become a finding about a type called `$name`.
    #[test]
    fn a_macro_parameter_name_is_not_a_definition() {
        let tree = duplicated(
            "macro_rules! identity {\n    ($name:ident) => {\n        pub struct $name(u64);\n    };\n}\n",
            "macro_rules! identity {\n    ($name:ident) => {\n        pub struct $name(u32);\n    };\n}\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// The invocation of a type template **is** a definition, and it is the crate's public type.
    ///
    /// This is the shape `tenta_kernels::StateAbiVersion` is written in. Until 2026-08-25 the gate
    /// saw the `tenta-state` half alone, called the name unique, and reported success over a live
    /// duplicate — the blind spot the card that built the gate was itself carrying.
    #[test]
    fn a_type_named_by_a_macro_invocation_returns_e137() {
        let tree = duplicated(
            "macro_rules! identity {\n    ($name:ident, $doc:literal) => {\n        #[doc = $doc]\n        pub struct $name(u32);\n    };\n}\n\nidentity!(\n    StateAbiVersion,\n    \"The state binding surface.\"\n);\n",
            "pub struct StateAbiVersion(pub u32);\n",
        );

        let errors = tree.findings();

        assert!(
            reported(&errors, "E137", "`StateAbiVersion` is defined in 2 crates"),
            "findings: {errors:#?}"
        );
        assert!(
            reported(
                &errors,
                "E137",
                "crates/left/src/lib.rs:8 (struct via identity!)"
            ),
            "the finding names the invocation and the macro: {errors:#?}"
        );
    }

    /// The name comes from the ordinal of the naming parameter, not from the first token.
    ///
    /// `wire_layout!` writes `pub enum FrameField;` into its own argument list and binds two more
    /// `:ident` fragments after it, so an invocation's identifiers have to be read past the
    /// keywords and taken at the position the pattern binds.
    #[test]
    fn a_macro_invocation_is_read_past_its_keywords() {
        let tree = duplicated(
            "macro_rules! layout {\n    (\n        pub enum $field:ident;\n        pub const $table:ident;\n    ) => {\n        pub enum $field {\n            Only,\n        }\n    };\n}\n\nlayout! {\n    pub enum FrameField;\n    pub const FRAME_FIELDS;\n}\n",
            "pub enum FrameField {\n    Only,\n}\n",
        );

        let errors = tree.findings();

        assert!(
            reported(&errors, "E137", "`FrameField` is defined in 2 crates"),
            "findings: {errors:#?}"
        );
        assert!(
            !reported(&errors, "E137", "`FRAME_FIELDS`"),
            "the second ident is the table, not the type: {errors:#?}"
        );
    }

    /// A template nobody invokes defines nothing, so it must not manufacture a name.
    #[test]
    fn a_template_with_no_invocation_defines_nothing() {
        let tree = duplicated(
            "macro_rules! identity {\n    ($name:ident) => {\n        pub struct $name(u64);\n    };\n}\n",
            "pub struct Anchor;\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// A macro is in scope for the crate that writes it. Two crates with a same-named macro must not
    /// borrow each other's templates, or one crate's invocation would define a type in the other.
    #[test]
    fn a_macro_template_does_not_reach_another_crate() {
        let tree = duplicated(
            "macro_rules! identity {\n    ($name:ident) => {\n        pub struct $name(u64);\n    };\n}\n",
            "identity!(Anchor);\n\npub struct Other;\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// "Indented because it is in a nested module" is not "indented because it is in a macro body",
    /// and the old single condition dropped both.
    #[test]
    fn a_type_inside_a_nested_module_returns_e137() {
        let tree = duplicated(
            "mod sealed {\n    pub trait Sealed {}\n}\n",
            "pub trait Sealed {}\n",
        );

        assert!(
            reported(&tree.findings(), "E137", "`Sealed` is defined in 2 crates"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// A module that exists only in a test build is not the crate's surface.
    #[test]
    fn a_type_inside_an_inline_cfg_test_module_is_not_reported() {
        let tree = duplicated(
            "#[cfg(test)]\nmod tests {\n    pub struct Corpus;\n}\n",
            "pub struct Corpus;\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// The same, when the module is a separate file. The rule reads the `mod` line, not the file's
    /// name: `crates/kernels/src/p01.rs` is reached by `#[cfg(test)] mod p01;` and carries two
    /// names this allowlist used to hold entries for.
    #[test]
    fn a_type_in_a_file_reached_only_under_cfg_test_is_not_reported() {
        let tree = Tree::new();
        tree.source(
            "crates/left",
            "left-crate",
            "src/lib.rs",
            "#[cfg(test)]\nmod p01;\n",
        );
        tree.source(
            "crates/left",
            "left-crate",
            "src/p01.rs",
            "pub struct ShapeClass;\n",
        );
        tree.source(
            "crates/right",
            "right-crate",
            "src/lib.rs",
            "pub struct ShapeClass;\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// And the decision that separates the two: `#[cfg(any(test, feature = "fixture"))]` is not a
    /// test-only module. A consumer that turns the feature on gets it, so it is read. `TF-P02-012`
    /// found a cipher pretending to be crypto-erase inside exactly such a file.
    #[test]
    fn a_type_in_a_feature_gated_fixture_module_returns_e137() {
        let tree = Tree::new();
        tree.source(
            "crates/left",
            "left-crate",
            "src/lib.rs",
            "#[cfg(any(test, feature = \"fixture\"))]\npub mod fixture;\n",
        );
        tree.source(
            "crates/left",
            "left-crate",
            "src/fixture.rs",
            "pub struct Fixture {\n    pub registry: u32,\n}\n",
        );
        tree.source(
            "crates/right",
            "right-crate",
            "src/lib.rs",
            "pub struct Fixture;\n",
        );

        assert!(
            reported(&tree.findings(), "E137", "`Fixture` is defined in 2 crates"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// The boundary this card did not cross, held by a test so it stays a decision: a type with no
    /// declared visibility cannot be named from another crate at all.
    #[test]
    fn a_type_with_no_declared_visibility_is_not_reported() {
        let tree = duplicated("struct Reader {\n    at: usize,\n}\n", "struct Reader;\n");

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    #[test]
    fn two_definitions_inside_one_crate_are_not_reported() {
        let tree = Tree::new();
        tree.source(
            "crates/left",
            "left-crate",
            "src/lib.rs",
            "pub struct Key;\n",
        );
        tree.source(
            "crates/left",
            "left-crate",
            "src/other.rs",
            "pub struct Key;\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// An associated type belongs to the item that holds it, and is not a free-standing one.
    #[test]
    fn an_associated_type_in_an_impl_is_not_a_definition() {
        let tree = duplicated(
            "pub trait Source {\n    type Item;\n}\n\nimpl Source for u8 {\n    type Item = u8;\n}\n",
            "pub struct Item;\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    // ---- the allowlist, both directions -----------------------------------------------------

    #[test]
    fn a_reason_on_the_allowlist_silences_e137() {
        let tree = duplicated("pub struct Anchor;\n", "pub struct Anchor;\n");
        tree.type_allowlist(
            "Anchor | left-crate, right-crate = two crates, two anchors, and here is the argument\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// A bare name is a name nobody argued for.
    #[test]
    fn an_allowlist_entry_with_no_reason_is_not_an_entry() {
        let tree = duplicated("pub struct Anchor;\n", "pub struct Anchor;\n");
        tree.type_allowlist("Anchor\nAnchor | left-crate, right-crate = \n");

        assert!(
            reported(&tree.findings(), "E137", "`Anchor` is defined in 2 crates"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// The grammar the list carried until 2026-08-25. A reason with no crate list is a reason
    /// nobody can check against the tree, so it is not an entry and the duplicate is reported.
    #[test]
    fn an_allowlist_entry_with_no_crates_is_not_an_entry() {
        let tree = duplicated("pub struct Anchor;\n", "pub struct Anchor;\n");
        tree.type_allowlist("Anchor = the old grammar, which pinned nothing but the name\n");

        assert!(
            reported(&tree.findings(), "E137", "`Anchor` is defined in 2 crates"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// One crate is not a duplicate, so a line naming one crate excuses nothing.
    #[test]
    fn an_allowlist_entry_naming_one_crate_is_not_an_entry() {
        let tree = duplicated("pub struct Anchor;\n", "pub struct Anchor;\n");
        tree.type_allowlist("Anchor | left-crate = half a crate list is not a crate list\n");

        assert!(
            reported(&tree.findings(), "E137", "`Anchor` is defined in 2 crates"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// The finding names the crates, so the line it asks for can be written from what it printed.
    #[test]
    fn e137_names_the_crates_that_define_the_name() {
        let tree = duplicated("pub struct Anchor;\n", "pub struct Anchor;\n");

        assert!(
            reported(
                &tree.findings(),
                "E137",
                "is defined in 2 crates (left-crate, right-crate)"
            ) && reported(
                &tree.findings(),
                "E137",
                "`Anchor | left-crate, right-crate = reason`"
            ),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// The hole this pinning closes, at the size the tree had it: an argued pair silencing a third
    /// definition in a crate the line never named. `StateAbiVersion` was exactly this on
    /// 2026-08-25, and the gate said nothing.
    #[test]
    fn a_third_definition_in_an_unnamed_crate_returns_e145() {
        let tree = duplicated("pub struct Anchor;\n", "pub struct Anchor;\n");
        tree.source(
            "crates/third",
            "third-crate",
            "src/lib.rs",
            "pub struct Anchor;\n",
        );
        tree.type_allowlist(
            "Anchor | left-crate, right-crate = two crates were argued for, and only two\n",
        );

        let errors = tree.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E145")
            .expect("the line that stopped describing its duplicate is reported");
        assert!(
            finding.message.contains(
                "`Anchor` is allowed to be defined in left-crate, right-crate, but the tree \
                 defines it in left-crate, right-crate, third-crate"
            ),
            "message: {}",
            finding.message
        );
        assert_eq!(finding.line, 1, "the line the entry is written on");
        assert!(
            !errors.iter().any(|error| error.code == "E137"),
            "a line that is wrong about its crates is corrected, not treated as absent: {errors:#?}"
        );
    }

    /// The other direction of the same rot: a definition leaves a crate the line names while the
    /// duplicate stands. The line is to correct, and `E138` must not order its deletion.
    #[test]
    fn a_definition_leaving_a_named_crate_returns_e145_and_not_e138() {
        let tree = duplicated("pub struct Anchor;\n", "pub struct Anchor;\n");
        tree.type_allowlist(
            "Anchor | left-crate, right-crate, third-crate = three crates, one of which stopped \
             defining it\n",
        );

        let errors = tree.findings();

        assert!(
            reported(
                &errors,
                "E145",
                "but the tree defines it in left-crate, right-crate"
            ),
            "findings: {errors:#?}"
        );
        assert!(
            !errors.iter().any(|error| error.code == "E138"),
            "the duplicate is still in the tree, so the record is to fix and not to delete: \
             {errors:#?}"
        );
    }

    /// What the crate set does **not** pin, pinned as a test so it stays a decision. A definition
    /// that moves between files of a crate the line already names changes nothing the rule reads.
    #[test]
    fn a_definition_moving_between_files_of_a_named_crate_is_not_reported() {
        let tree = duplicated("// moved out of this file\n", "pub struct Anchor;\n");
        tree.source(
            "crates/left",
            "left-crate",
            "src/moved.rs",
            "pub struct Anchor;\n",
        );
        tree.type_allowlist(
            "Anchor | left-crate, right-crate = the crate set is unchanged by the move\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    #[test]
    fn an_allowlist_entry_that_is_no_longer_duplicated_returns_e138() {
        let tree = Tree::new();
        tree.source(
            "crates/left",
            "left-crate",
            "src/lib.rs",
            "pub struct Anchor;\n",
        );
        tree.type_allowlist(
            "# a list that outlived its tree\nAnchor | left-crate, right-crate = the second \
             definition went away\n",
        );

        let errors = tree.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E138")
            .expect("the rotted line is reported");
        assert_eq!(
            finding.message,
            "`Anchor` is on the allowlist and is no longer defined twice"
        );
        assert_eq!(finding.line, 2, "the line the entry is written on");
    }

    #[test]
    fn a_missing_type_allowlist_returns_e137() {
        let tree = duplicated("pub struct Anchor;\n", "pub struct Anchor;\n");
        fs::remove_file(
            tree.root
                .join("runtime/tools/task-validator/data/duplicate-type-allowlist.md"),
        )
        .expect("cannot remove fixture allowlist");

        assert!(
            reported(
                &tree.findings(),
                "E137",
                "the duplicate-type allowlist is missing"
            ),
            "findings: {:#?}",
            tree.findings()
        );
    }

    // ---- one number, one place --------------------------------------------------------------

    #[test]
    fn a_constant_with_one_name_and_one_value_in_two_crates_returns_e141() {
        let tree = duplicated(
            "pub const Q4_K_BLOCK_BYTES: usize = 144;\n",
            "pub const Q4_K_BLOCK_BYTES: usize = 144;\n",
        );

        let errors = tree.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E141")
            .expect("the duplicated constant is reported");
        assert!(
            finding
                .message
                .contains("`Q4_K_BLOCK_BYTES` is declared as `144` in 2 crates"),
            "message: {}",
            finding.message
        );
        assert!(
            finding.message.contains("crates/left/src/lib.rs:1"),
            "message: {}",
            finding.message
        );
        assert_eq!(
            finding.path,
            PathBuf::from("runtime/tools/task-validator/data/duplicate-constant-allowlist.md")
        );
    }

    /// One name over two values is a different problem, and this rule says nothing about it rather
    /// than pretending the two cases are one.
    #[test]
    fn a_constant_with_one_name_and_two_values_is_not_reported() {
        let tree = duplicated(
            "const BLOCK_BYTES: usize = 144;\n",
            "const BLOCK_BYTES: usize = 210;\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// `GGUF_MAGIC` was private in two crates. A rule that only read `pub` would have seen neither.
    #[test]
    fn a_private_constant_duplicated_across_crates_returns_e141() {
        let tree = duplicated(
            "const GGUF_MAGIC: [u8; 4] = *b\"GGUF\";\n",
            "const GGUF_MAGIC: [u8; 4] = *b\"GGUF\";\n",
        );

        assert!(
            reported(&tree.findings(), "E141", "`GGUF_MAGIC` is declared as"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// An associated constant is namespaced by the type that owns it. There are 3011 of them in
    /// this tree, and a rule that counted them would report nothing anybody could read.
    #[test]
    fn an_associated_constant_is_not_a_free_standing_one() {
        let tree = duplicated(
            "pub struct Left;\n\nimpl Left {\n    pub const LIMIT: usize = 8;\n}\n",
            "pub struct Right;\n\nimpl Right {\n    pub const LIMIT: usize = 8;\n}\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    #[test]
    fn a_function_local_constant_is_not_reported() {
        let tree = duplicated(
            "pub fn left() -> usize {\n    const LIMIT: usize = 8;\n    LIMIT\n}\n",
            "pub fn right() -> usize {\n    const LIMIT: usize = 8;\n    LIMIT\n}\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// Two crates holding one number written two ways is the same defect as two crates holding one
    /// number written one way.
    #[test]
    fn a_constant_written_with_digit_separators_matches_one_written_without() {
        let tree = duplicated(
            "pub const BIELIK_MAX_CONTEXT: u32 = 16_384;\n",
            "pub const BIELIK_MAX_CONTEXT: usize = 16384;\n",
        );

        assert!(
            reported(
                &tree.findings(),
                "E141",
                "`BIELIK_MAX_CONTEXT` is declared as `16384` in 2 crates"
            ),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// `[u8; 4]` holds a `;` in the type and `[0; 4]` holds one in the value. Neither ends the
    /// statement, and a rule that thought they did would compare the wrong text.
    #[test]
    fn an_array_valued_constant_is_read_past_the_semicolons_inside_it() {
        let tree = duplicated(
            "pub const ZEROS: [u8; 4] = [0; 4];\n",
            "pub const ZEROS: [u8; 4] = [0; 4];\n",
        );

        assert!(
            reported(&tree.findings(), "E141", "`ZEROS` is declared as `[0; 4]`"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    #[test]
    fn a_multi_line_constant_value_is_read_to_its_semicolon() {
        let tree = duplicated(
            "pub const CASES: &[usize] = &[\n    1,\n    4_096,\n];\n",
            "pub const CASES: &[usize] = &[ 1, 4_096, ];\n",
        );

        assert!(
            reported(
                &tree.findings(),
                "E141",
                "`CASES` is declared as `&[ 1, 4_096, ]`"
            ),
            "findings: {:#?}",
            tree.findings()
        );
    }

    #[test]
    fn a_const_fn_is_not_a_constant() {
        let tree = duplicated(
            "pub const fn limit() -> usize {\n    8\n}\n",
            "pub const fn limit() -> usize {\n    8\n}\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    #[test]
    fn a_reason_on_the_constant_allowlist_silences_e141() {
        let tree = duplicated(
            "pub const BACKEND_AVAILABLE: bool = true;\n",
            "pub const BACKEND_AVAILABLE: bool = true;\n",
        );
        tree.constant_allowlist(
            "BACKEND_AVAILABLE | true | left-crate, right-crate = each backend crate answers this \
             about itself\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// The line argues for one value in two named crates. It buys silence for that and for nothing
    /// else: with `TILE = 16` argued, two fresh `pub const TILE: usize = 32;` in two other crates
    /// produced no finding at all, because the exemption was granted one level coarser than the
    /// rule that needed it.
    #[test]
    fn an_allowlist_entry_does_not_silence_the_same_name_at_another_value() {
        let tree = Tree::new();
        tree.source(
            "crates/left",
            "left-crate",
            "src/lib.rs",
            "pub const TILE: usize = 16;\n",
        );
        tree.source(
            "crates/right",
            "right-crate",
            "src/lib.rs",
            "pub const TILE: usize = 16;\n",
        );
        tree.source(
            "crates/plan",
            "plan-crate",
            "src/lib.rs",
            "pub const TILE: usize = 32;\n",
        );
        tree.source(
            "crates/state",
            "state-crate",
            "src/lib.rs",
            "pub const TILE: usize = 32;\n",
        );
        tree.constant_allowlist(
            "TILE | 16 | left-crate, right-crate = the matrix instruction covers a 16×16 tile\n",
        );

        let errors = tree.findings();

        assert!(
            reported(&errors, "E141", "`TILE` is declared as `32` in 2 crates"),
            "findings: {errors:#?}"
        );
        assert!(
            !errors
                .iter()
                .any(|error| error.message.contains("is declared as `16`")),
            "the argued value stays silent: {errors:#?}"
        );
    }

    /// The crates a reason names and the crates the gate counts are two places that must agree.
    /// The shipped `AUTHORIZATION_HORIZON_SECONDS` line named two crates while the gate counted
    /// three, the third being the serving binary's own production copy, and nothing said so.
    #[test]
    fn an_allowlist_entry_that_names_the_wrong_crates_returns_e144() {
        let tree = Tree::new();
        for (directory, crate_name) in [
            ("crates/left", "left-crate"),
            ("crates/right", "right-crate"),
            ("tools/serve", "serve-crate"),
        ] {
            tree.source(
                directory,
                crate_name,
                "src/lib.rs",
                "const AUTHORIZATION_HORIZON_SECONDS: u64 = 3_600;\n",
            );
        }
        tree.constant_allowlist(
            "AUTHORIZATION_HORIZON_SECONDS | 3600 | left-crate, right-crate = two scaffolds of one \
             request flow\n",
        );

        let errors = tree.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E144")
            .expect("the entry that names the wrong crates is reported");
        assert!(
            finding
                .message
                .contains("is allowed to be `3600` in left-crate, right-crate"),
            "message: {}",
            finding.message
        );
        assert!(
            finding
                .message
                .contains("the tree declares that value in left-crate, right-crate, serve-crate")
                || finding
                    .message
                    .contains("left-crate, right-crate, serve-crate"),
            "message: {}",
            finding.message
        );
        assert!(
            !errors.iter().any(|error| error.code == "E142"),
            "a live duplicate is never reported as a line to delete: {errors:#?}"
        );
    }

    /// An entry with a reason but no pinned value and no crates is a reason nobody can check, so
    /// it is not an entry and the duplicate it meant to excuse is reported.
    #[test]
    fn a_constant_allowlist_entry_with_no_pinned_value_is_not_an_entry() {
        let tree = duplicated(
            "pub const TRIALS: usize = 10;\n",
            "pub const TRIALS: usize = 10;\n",
        );
        tree.constant_allowlist("TRIALS = ADR-0003 fixes the trial count at ten\n");

        assert!(
            reported(&tree.findings(), "E141", "`TRIALS` is declared as `10`"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    #[test]
    fn a_constant_allowlist_entry_that_is_no_longer_duplicated_returns_e142() {
        let tree = Tree::new();
        tree.source(
            "crates/left",
            "left-crate",
            "src/lib.rs",
            "pub const TRIALS: usize = 10;\n",
        );
        tree.constant_allowlist(
            "# a list that outlived its tree\nTRIALS | 10 | left-crate, right-crate = the second \
             copy went away\n",
        );

        let errors = tree.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E142")
            .expect("the rotted constant line is reported");
        assert_eq!(
            finding.message,
            "`TRIALS` is on the constant allowlist and is no longer declared as `10` in two \
             crates; it remains at runtime/crates/left/src/lib.rs:1 (const `10`)"
        );
        assert_eq!(finding.line, 2, "the line the entry is written on");
    }

    /// A comment written inside a constant's value used to change the constant's identity: the
    /// statement end was found in the masked text and the value sliced out of the raw one. `E141`
    /// went silent over a live duplicate and `E142` then ordered the deletion of the line that
    /// recorded it.
    #[test]
    fn a_comment_inside_a_constant_value_does_not_change_the_value() {
        let tree = duplicated(
            "pub const TRIALS: usize =\n    // ADR-0003 fixes the trial count at ten\n    10;\n",
            "pub const TRIALS: usize = 10;\n",
        );

        assert!(
            reported(
                &tree.findings(),
                "E141",
                "`TRIALS` is declared as `10` in 2 crates"
            ),
            "findings: {:#?}",
            tree.findings()
        );
    }

    #[test]
    fn a_comment_inside_an_allowlisted_constant_value_does_not_rot_its_entry() {
        let tree = duplicated(
            "pub const TRIALS: usize =\n    /* ten */ 10;\n",
            "pub const TRIALS: usize = 10;\n",
        );
        tree.constant_allowlist(
            "TRIALS | 10 | left-crate, right-crate = ADR-0003 fixes the trial count at ten\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// A `static` is one value written in one module body under a name, exactly as a `const` is.
    /// Converting both copies of a duplicate from `const` to `static` used to remove the duplicate
    /// from the gate and make `E142` order the deletion of its allowlist line.
    #[test]
    fn a_static_declared_in_two_crates_returns_e141() {
        let tree = duplicated(
            "pub static TRIALS: usize = 10;\n",
            "pub static TRIALS: usize = 10;\n",
        );

        let errors = tree.findings();

        assert!(
            reported(&errors, "E141", "`TRIALS` is declared as `10` in 2 crates"),
            "findings: {errors:#?}"
        );
        assert!(
            reported(&errors, "E141", "crates/left/src/lib.rs:1 (static)"),
            "the finding says which keyword the copy is written with: {errors:#?}"
        );
    }

    #[test]
    fn a_constant_converted_to_a_static_keeps_its_allowlist_entry_live() {
        let tree = duplicated(
            "pub static TRIALS: usize = 10;\n",
            "static mut TRIALS: usize = 10;\n",
        );
        tree.constant_allowlist(
            "TRIALS | 10 | left-crate, right-crate = ADR-0003 fixes the trial count at ten\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// The rot half of the mechanism must never order the deletion of a record whose subject is
    /// still in the tree. When the pinned value moves while the copies stand, that is a line to
    /// correct — `E144` — and not a line to delete.
    #[test]
    fn an_entry_whose_value_moved_is_corrected_and_not_deleted() {
        let tree = duplicated(
            "pub const TRIALS: usize = 12;\n",
            "pub const TRIALS: usize = 12;\n",
        );
        tree.constant_allowlist(
            "TRIALS | 10 | left-crate, right-crate = ADR-0003 fixed the trial count at ten\n",
        );

        let errors = tree.findings();

        assert!(
            !errors.iter().any(|error| error.code == "E142"),
            "the line records a duplicate that is still there: {errors:#?}"
        );
        assert!(
            reported(&errors, "E144", "is still declared in 2 crates"),
            "findings: {errors:#?}"
        );
        assert!(
            reported(&errors, "E141", "`TRIALS` is declared as `12` in 2 crates"),
            "the value that nobody argued for is reported: {errors:#?}"
        );
    }

    #[test]
    fn a_missing_constant_allowlist_returns_e141() {
        let tree = duplicated(
            "pub const TRIALS: usize = 10;\n",
            "pub const TRIALS: usize = 10;\n",
        );
        fs::remove_file(
            tree.root
                .join("runtime/tools/task-validator/data/duplicate-constant-allowlist.md"),
        )
        .expect("cannot remove fixture allowlist");

        assert!(
            reported(
                &tree.findings(),
                "E141",
                "the duplicate-constant allowlist is missing"
            ),
            "findings: {:#?}",
            tree.findings()
        );
    }

    // ---- the scanner keeps its place --------------------------------------------------------

    /// Each of these puts a brace somewhere a naive counter would follow it, and then writes a
    /// duplicate **after** it. The duplicate is the assertion: if the scanner lost its place, the
    /// declaration below would no longer look like a module-level one and the finding would go
    /// missing.
    #[test]
    fn a_brace_in_a_string_literal_does_not_move_the_scanner() {
        let tree = duplicated(
            "pub fn shape() -> &'static str {\n    \"{ unclosed\"\n}\n\npub struct Anchor;\n",
            "pub struct Anchor;\n",
        );

        assert!(
            reported(&tree.findings(), "E137", "`Anchor` is defined in 2 crates"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    #[test]
    fn a_brace_in_a_comment_does_not_move_the_scanner() {
        let tree = duplicated(
            "//! object = '{' value '}'\n\n/* a block comment with { and /* a nested one } */ */\n\npub struct Anchor;\n",
            "pub struct Anchor;\n",
        );

        assert!(
            reported(&tree.findings(), "E137", "`Anchor` is defined in 2 crates"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    #[test]
    fn a_raw_string_spanning_lines_does_not_move_the_scanner() {
        let tree = duplicated(
            "pub fn document() -> &'static str {\n    r#\"{\"type\":\"object\",\n        \"properties\":{\"name\":{}}\"#\n}\n\npub struct Anchor;\n",
            "pub struct Anchor;\n",
        );

        assert!(
            reported(&tree.findings(), "E137", "`Anchor` is defined in 2 crates"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    #[test]
    fn a_byte_character_brace_does_not_move_the_scanner() {
        let tree = duplicated(
            "pub fn opens(byte: u8) -> bool {\n    byte == b'{' || byte == b'}'\n}\n\npub struct Anchor;\n",
            "pub struct Anchor;\n",
        );

        assert!(
            reported(&tree.findings(), "E137", "`Anchor` is defined in 2 crates"),
            "findings: {:#?}",
            tree.findings()
        );
    }

    /// A gate that silently counts less than it thinks it counts is the defect this card exists
    /// for, so a file the scanner cannot follow is a finding rather than a quiet omission.
    #[test]
    fn a_file_whose_braces_do_not_balance_returns_e143() {
        let tree = Tree::new();
        tree.source(
            "crates/left",
            "left-crate",
            "src/lib.rs",
            "pub fn open() {\n    let _ = 1;\n",
        );

        let errors = tree.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E143")
            .expect("the unreadable file is reported");
        assert_eq!(
            finding.path,
            PathBuf::from("runtime/crates/left/src/lib.rs")
        );
        assert!(
            finding.message.contains("its braces do not balance"),
            "message: {}",
            finding.message
        );
    }

    /// `rustfmt` puts an attribute on its own line, but the grammar allows it beside the item and a
    /// duplicate must not be hideable behind one.
    #[test]
    fn an_attribute_written_beside_its_item_does_not_hide_it() {
        let tree = duplicated(
            "#[repr(C)] pub struct Anchor { pub id: u64 }\n#[allow(dead_code)] pub const LIMIT: usize = 8;\n",
            "pub struct Anchor;\n\npub const LIMIT: usize = 8;\n",
        );

        let errors = tree.findings();

        assert!(
            reported(&errors, "E137", "`Anchor` is defined in 2 crates"),
            "findings: {errors:#?}"
        );
        assert!(
            reported(&errors, "E141", "`LIMIT` is declared as `8` in 2 crates"),
            "findings: {errors:#?}"
        );
    }

    /// The same for a `mod` declaration: a one-line `#[cfg(test)] mod tests;` must still mark the
    /// file it names, or the rule would read a test corpus as surface.
    #[test]
    fn a_one_line_cfg_test_module_declaration_still_marks_its_file() {
        let tree = Tree::new();
        tree.source(
            "crates/left",
            "left-crate",
            "src/lib.rs",
            "#[cfg(test)] mod p01;\n",
        );
        tree.source(
            "crates/left",
            "left-crate",
            "src/p01.rs",
            "pub struct ShapeClass;\n",
        );
        tree.source(
            "crates/right",
            "right-crate",
            "src/lib.rs",
            "pub struct ShapeClass;\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// A multi-line `cfg` predicate, which is how every backend crate writes its availability, must
    /// still be read as one attribute.
    #[test]
    fn a_multi_line_attribute_is_read_as_one() {
        let tree = Tree::new();
        tree.source(
            "crates/left",
            "left-crate",
            "src/lib.rs",
            "#[cfg(all(\n    test,\n    feature = \"runtime\"\n))]\nmod tests;\n",
        );
        tree.source(
            "crates/left",
            "left-crate",
            "src/tests.rs",
            "pub struct Corpus;\n",
        );
        tree.source(
            "crates/right",
            "right-crate",
            "src/lib.rs",
            "pub struct Corpus;\n",
        );

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }

    /// A tree with no Rust workspace has no definitions, and the rule must stay silent there or
    /// every documentation-only fixture in this file would grow a finding.
    #[test]
    fn a_tree_with_no_workspace_reports_nothing() {
        let tree = Tree::new();
        fs::remove_dir_all(tree.root.join("runtime")).expect("cannot remove fixture runtime");

        assert!(tree.codes().is_empty(), "findings: {:#?}", tree.findings());
    }
}

// ---- one entry to the measured path ---------------------------------------------------------

/// The declaration of the measured path: which crate is the entry, which is the core, and which
/// direct edges of the entry are allowed to exist beside it.
const MEASURED_PATH_DECLARATION: &str = "runtime/tools/task-validator/data/measured-path.md";

/// The workspace manifest the member list is read from.
const WORKSPACE_MANIFEST: &str = "runtime/Cargo.toml";

/// What `data/measured-path.md` declares.
#[derive(Debug, Default)]
struct MeasuredPathDeclaration {
    /// The crate the path is entered through, and the line it was declared on.
    entry: Option<(String, usize)>,
    /// The crate the entry must go through, and the line it was declared on.
    core: Option<(String, usize)>,
    /// Whether the core exists yet. Declared, not inferred: before `TF-P02-024` the core was an
    /// eight-line stub and a rule about it would have been a rule about nothing.
    active: Option<(bool, usize)>,
    /// Crate name to the line of the `allow` that names it.
    allowed: BTreeMap<String, usize>,
    /// `(allowlisted crate, crate it reaches)` to the line of the `conduit` that argues it.
    ///
    /// Added 2026-08-22. The allowlist argues an *edge*; a crate on it also carries everything it
    /// reaches, and until this map existed nothing looked. `tenta-backend-amd` was allowlisted and
    /// reached `tenta-model-formats`, which the core also reaches — the exact crate the lead's
    /// ruling of 2026-08-21 said the binary must reach only through the core — and the gate
    /// reported success.
    conduits: BTreeMap<(String, String), usize>,
}

/// Which section of a manifest a dependency was declared in.
///
/// `[build-dependencies]` is still not read at all: a build script's edges are not the binary's.
/// `[dev-dependencies]` **is** read now, for the entry crate only — see the note on
/// [`validate_measured_path`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DependencySection {
    /// `[dependencies]`, including a `[target.'cfg(..)'.dependencies]` form of it.
    Normal,
    /// `[dev-dependencies]`, including a `[target.'cfg(..)'.dev-dependencies]` form of it.
    Development,
}

impl DependencySection {
    /// The name a message writes, so a reader is sent to the section the edge is actually in.
    const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "[dependencies]",
            Self::Development => "[dev-dependencies]",
        }
    }
}

/// The dependency section a manifest header names, or nothing for a header that is not one.
///
/// `[target.'cfg(unix)'.dev-dependencies]` used to satisfy the old test — `ends_with("dependencies]")`
/// and not starting with `[dev-` — and was read as a real dependency. It fails safe, but it sends
/// somebody to fix a defect that is not there, so the header is normalised instead of pattern-matched.
fn dependency_section(header: &str) -> Option<DependencySection> {
    let inner = header
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
    if inner.starts_with("workspace.") {
        return None;
    }
    let tail = match inner.strip_prefix("target.") {
        // `target.'cfg(unix)'.dev-dependencies` and `target.x86_64-…-gnu.dependencies` both end in
        // the section name, and a cfg predicate carries no dot of its own in this workspace.
        Some(rest) => rest.rsplit('.').next().unwrap_or_default(),
        None => inner,
    };
    match tail {
        "dependencies" => Some(DependencySection::Normal),
        "dev-dependencies" => Some(DependencySection::Development),
        // `[build-dependencies]`, `[features]`, `[lib]`, `[package]` and everything else. Not a
        // wildcard over a closed set: this is a header string, and the two names above are the two
        // this rule reads.
        _ => None,
    }
}

/// One direct dependency of a manifest, with the line it is written on.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ManifestDependency {
    name: String,
    line: usize,
    section: DependencySection,
}

/// Refuses a direct edge from the entry crate to a crate the core already reaches, and an allowlist
/// line that has stopped being true.
///
/// `ARCH-BENCHMARKING` forbids an entry point that bypasses admission, tokenization, the scheduler,
/// sampling and detokenization, and `ADR-0004` names the entry that must not be bypassed. The rule
/// is here, in `task-validator`, for the reason `ADR-0004` gives: this is the only tool in the tree
/// that reads files as data, compares them with each other, and stands **outside** both of the
/// things it compares. A test living inside `runtime/crates/serving/` could be deleted by the same
/// change that adds the illegal edge, and nothing anywhere else would notice.
///
/// `E139` is the forward direction: an edge that goes round the core. `E140` is the other one,
/// modelled on `E138`: a line of the allowlist that no longer describes the tree. Without the
/// second half the allowlist becomes the second place kept in agreement by hand, which is the
/// defect this whole rule exists to stop, one floor up.
fn validate_measured_path(
    root: &Path,
    errors: &mut Vec<ValidationError>,
) -> Result<(), ValidatorError> {
    // A tree with no Rust workspace has no measured path. The validator's own fixtures are such
    // trees, and so is a documentation-only checkout.
    let workspace_manifest = root.join(WORKSPACE_MANIFEST);
    if !workspace_manifest.is_file() {
        return Ok(());
    }
    let declaration_path = root.join(MEASURED_PATH_DECLARATION);
    let declaration = match fs::read_to_string(&declaration_path) {
        Ok(text) => parse_measured_path_declaration(&text),
        Err(_) => {
            errors.push(validation_error(
                Path::new(MEASURED_PATH_DECLARATION),
                1,
                "E139",
                "the measured-path declaration is missing, so nothing checks that the binary \
                 enters the serving core (TF-P02-001, ADR-0004)"
                    .to_string(),
            ));
            return Ok(());
        }
    };

    let Some((entry, _)) = declaration.entry.clone() else {
        errors.push(validation_error(
            Path::new(MEASURED_PATH_DECLARATION),
            1,
            "E139",
            "the measured-path declaration names no entry crate (TF-P02-001, ADR-0004)".to_string(),
        ));
        return Ok(());
    };
    let Some((core, core_line)) = declaration.core.clone() else {
        errors.push(validation_error(
            Path::new(MEASURED_PATH_DECLARATION),
            1,
            "E139",
            "the measured-path declaration names no core crate (TF-P02-001, ADR-0004)".to_string(),
        ));
        return Ok(());
    };
    let Some((active, _)) = declaration.active else {
        errors.push(validation_error(
            Path::new(MEASURED_PATH_DECLARATION),
            1,
            "E139",
            "the measured-path declaration does not say whether the core is active; a rule that \
             does not know is not a rule (TF-P02-001, ADR-0004)"
                .to_string(),
        ));
        return Ok(());
    };

    let members = workspace_members(root, &workspace_manifest)?;
    let entry_manifest = match members.get(&entry) {
        Some(manifest) => manifest.clone(),
        None => {
            errors.push(validation_error(
                Path::new(MEASURED_PATH_DECLARATION),
                declaration.entry.map_or(1, |(_, line)| line),
                "E139",
                format!("`{entry}` is declared as the measured path's entry and is not a member of the workspace"),
            ));
            return Ok(());
        }
    };
    let entry_dependencies = manifest_dependencies(&entry_manifest)?;
    let entry_relative = slashed(&relative_to(root, &entry_manifest));

    // The allowlist half runs whether or not the core is active: a line that stopped being true
    // stopped being true regardless.
    for (name, line) in &declaration.allowed {
        if !members.contains_key(name) {
            errors.push(validation_error(
                Path::new(MEASURED_PATH_DECLARATION),
                *line,
                "E140",
                format!("`{name}` is on the measured-path allowlist and is not a member of the workspace"),
            ));
            continue;
        }
        if !entry_dependencies
            .iter()
            .any(|dependency| dependency.name == *name)
        {
            errors.push(validation_error(
                Path::new(MEASURED_PATH_DECLARATION),
                *line,
                "E140",
                format!("`{name}` is on the measured-path allowlist and is no longer a direct dependency of `{entry}`"),
            ));
        }
    }

    if !active {
        return Ok(());
    }

    if !members.contains_key(&core) {
        errors.push(validation_error(
            Path::new(MEASURED_PATH_DECLARATION),
            core_line,
            "E139",
            format!("`{core}` is declared as the active measured-path core and is not a member of the workspace"),
        ));
        return Ok(());
    }
    // The terminal condition's first half, read from the manifests: with the core active, the entry
    // has to reach it. A measured path with no entry is not a measured path.
    if !entry_dependencies
        .iter()
        .any(|dependency| dependency.name == core)
    {
        errors.push(validation_error(
            Path::new(&entry_relative),
            1,
            "E139",
            format!(
                "`{entry}` does not depend on `{core}`, which is declared as the active core of \
                 the measured path; the measured path has one entry and this binary does not \
                 enter it (TF-P02-001, ADR-0004)"
            ),
        ));
    }

    let reachable = reachable_from(&core, &members)?;
    for dependency in &entry_dependencies {
        if dependency.name == core {
            continue;
        }
        // Empty for `[dependencies]`, so the message a reader has seen since `TF-P02-024` round 1
        // is unchanged, and explicit for the section that used not to be read at all.
        let where_declared = match dependency.section {
            DependencySection::Normal => String::new(),
            DependencySection::Development => format!(
                " in `{}`, which a bench or example target of the entry compiles against",
                dependency.section.as_str()
            ),
        };
        if reachable.contains(&dependency.name) {
            errors.push(validation_error(
                Path::new(&entry_relative),
                dependency.line,
                "E139",
                format!(
                    "`{entry}` depends directly on `{}`{where_declared}, which is reachable from \
                     `{core}`; the measured path has one entry and this edge bypasses it \
                     (TF-P02-001, ADR-0004)",
                    dependency.name
                ),
            ));
            continue;
        }
        if !declaration.allowed.contains_key(&dependency.name) {
            errors.push(validation_error(
                Path::new(&entry_relative),
                dependency.line,
                "E139",
                format!(
                    "`{entry}` depends directly on `{}`{where_declared}, which is neither `{core}` \
                     nor a line of the measured-path allowlist; give the edge a reason there or \
                     remove it (TF-P02-001, ADR-0004)",
                    dependency.name
                ),
            ));
        }
    }

    // ---- the conduit half, added 2026-08-22 ---------------------------------------------------
    //
    // An allowlist line argues one edge. It says nothing about what that crate *reaches*, and until
    // this loop existed nothing did: `tenta-backend-amd` is allowlisted and reaches
    // `tenta-model-formats`, which the core reaches too, so the binary reached the format crate
    // without going through the entry and the gate reported success. A conduit is not automatically
    // a bypass — a shared vocabulary crate is not a step of the request flow — but it has to be
    // argued in the file rather than assumed, which is what `conduit` lines are.
    let mut conduits_seen: BTreeSet<(String, String)> = BTreeSet::new();
    for (allowed, allow_line) in &declaration.allowed {
        if !members.contains_key(allowed) {
            continue;
        }
        let carried = reachable_from(allowed, &members)?;
        for crate_name in carried.intersection(&reachable) {
            if crate_name == &core {
                continue;
            }
            let pair = (allowed.clone(), crate_name.clone());
            conduits_seen.insert(pair.clone());
            if declaration.conduits.contains_key(&pair) {
                continue;
            }
            errors.push(validation_error(
                Path::new(MEASURED_PATH_DECLARATION),
                *allow_line,
                "E139",
                format!(
                    "`{entry}` reaches `{crate_name}` through the allowlisted `{allowed}`, and \
                     `{core}` reaches `{crate_name}` too; the allowlist argues an edge and this is \
                     a conduit round the entry. Argue it with `conduit {allowed} -> {crate_name} = \
                     <reason>` or remove the reach (TF-P02-001, ADR-0004)"
                ),
            ));
        }
    }
    // The other direction, so a conduit line cannot rot the way an allowlist line could.
    for ((allowed, reached), line) in &declaration.conduits {
        if !conduits_seen.contains(&(allowed.clone(), reached.clone())) {
            errors.push(validation_error(
                Path::new(MEASURED_PATH_DECLARATION),
                *line,
                "E140",
                format!(
                    "`{allowed} -> {reached}` is argued as a measured-path conduit and is not one: \
                     either `{allowed}` is no longer on the allowlist, or it no longer reaches \
                     `{reached}`, or `{core}` no longer does"
                ),
            ));
        }
    }
    Ok(())
}

/// Reads the `declare` and `allow` directives out of the declaration file.
///
/// A directive is the first word of a line; everything else is prose, so the file can explain
/// itself to a reader without the parser having to understand Markdown. An `allow` with no reason
/// is not an entry: a bare name is a name nobody argued for, which is the rule `E137`'s allowlist
/// already keeps.
fn parse_measured_path_declaration(text: &str) -> MeasuredPathDeclaration {
    let mut declaration = MeasuredPathDeclaration::default();
    for (index, source) in text.lines().enumerate() {
        let line = index + 1;
        let trimmed = source.trim();
        let Some((directive, rest)) = trimmed.split_once(char::is_whitespace) else {
            continue;
        };
        let Some((subject, value)) = rest.split_once('=') else {
            continue;
        };
        let subject = subject.trim();
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        match directive {
            "declare" => match subject {
                "entry" if declaration.entry.is_none() => {
                    declaration.entry = Some((value.to_owned(), line));
                }
                "core" if declaration.core.is_none() => {
                    declaration.core = Some((value.to_owned(), line));
                }
                "core-active" if declaration.active.is_none() => {
                    match value {
                        "yes" => declaration.active = Some((true, line)),
                        "no" => declaration.active = Some((false, line)),
                        // An unknown answer is not a default. Leaving it unset is what makes the
                        // rule report that the file does not say.
                        _ => {}
                    }
                }
                _ => {}
            },
            "allow" if is_crate_name(subject) => {
                declaration
                    .allowed
                    .entry(subject.to_owned())
                    .or_insert(line);
            }
            // `conduit <allowlisted crate> -> <crate it reaches> = <reason>`. Two names and an
            // arrow, so the line says which reach is argued rather than blessing a crate wholesale.
            "conduit" => {
                if let Some((from, to)) = subject.split_once("->") {
                    let from = from.trim();
                    let to = to.trim();
                    if is_crate_name(from) && is_crate_name(to) {
                        declaration
                            .conduits
                            .entry((from.to_owned(), to.to_owned()))
                            .or_insert(line);
                    }
                }
            }
            _ => {}
        }
    }
    declaration
}

/// Whether a word is spelled the way a Cargo package name is spelled.
///
/// Deliberately narrower than Cargo: lowercase, digits and hyphens, starting with a letter. Every
/// crate of this workspace is spelled that way, and the narrow form is what stops a sentence of
/// prose from being read as an allowlist line.
fn is_crate_name(word: &str) -> bool {
    !word.is_empty()
        && word
            .chars()
            .next()
            .is_some_and(|first| first.is_ascii_lowercase())
        && word.chars().all(|character| {
            character.is_ascii_lowercase() || character.is_ascii_digit() || character == '-'
        })
}

/// Every workspace member, by package name, with the path of its manifest.
///
/// The member list is read from `[workspace] members`, and each member's package name from its own
/// manifest — the list holds directories, not names.
/// Crates that ship nowhere on purpose, and the argument for each.
const UNSHIPPED_BY_DESIGN: &str = "runtime/tools/task-validator/data/unshipped-by-design.md";

/// The line a `contract` card must carry in its `## Outcome`.
const CONTRACT_MARKER: &str = "**The live path does not touch this.**";

/// **Which crates any workspace binary actually links, and which cards may claim to have shipped.**
///
/// `TF-P02-044` named the shape this checks: *"the type exists, is built field by field, has tests
/// in its own crate, and no production path touches it"*. The board could not tell that apart
/// from delivered work, because `review` meant both — measured against `llama.cpp` over HTTP, and
/// zero callers workspace-wide. `INVENTORY.md` counted the result: 93 965 lines of engine code that
/// no binary links.
///
/// So this is the mechanical half. A crate is **shipped** when some workspace binary reaches it
/// through `[dependencies]`; `[dev-dependencies]` are not a road, which is why the exact CPU
/// reference is unshipped and must be (`ADR-0002`: it stops being a reference the moment it shares
/// code with a backend). Those deliberate cases are argued one by one in
/// `data/unshipped-by-design.md` rather than inferred.
///
/// Two rules follow. **E146**: a card that claims to have delivered may not name a crate nothing
/// ships without saying so in its `## Outcome` — the disclosure is the point, not the status.
/// **E147**: a card whose status *is* `contract` must say the sentence out loud, so a reader of the
/// card knows in one line what a reader of the board already knows from the status.
fn validate_shipped_crates(
    root: &Path,
    tasks: &[Task],
    errors: &mut Vec<ValidationError>,
) -> Result<(), ValidatorError> {
    // A tree with no Rust workspace ships nothing and has no closure to compare against. The
    // validator's own fixtures are such trees, as is a documentation-only checkout.
    let workspace_manifest = root.join(WORKSPACE_MANIFEST);
    if !workspace_manifest.is_file() {
        return Ok(());
    }
    let members = workspace_members(root, &workspace_manifest)?;
    let mut shipped: BTreeSet<String> = BTreeSet::new();
    for (name, manifest) in &members {
        let Some(directory) = manifest.parent() else {
            continue;
        };
        if !directory.join("src").join("main.rs").exists() {
            continue;
        }
        shipped.insert(name.clone());
        shipped.extend(reachable_from(name, &members)?);
    }
    let by_design = unshipped_by_design(root)?;

    // Directory (relative to `runtime/`) to package name, longest first so `crates/cache` does not
    // swallow a scope that names a file inside it.
    let mut directories: Vec<(String, String)> = members
        .iter()
        .filter_map(|(name, manifest)| {
            let directory = manifest.parent()?.strip_prefix(root.join("runtime")).ok()?;
            Some((directory.to_string_lossy().replace('\\', "/"), name.clone()))
        })
        .collect();
    directories.sort_by_key(|(directory, _)| std::cmp::Reverse(directory.len()));

    for task in tasks {
        if !matches!(task.status(), "review" | "done" | "contract") {
            continue;
        }
        let outcome = task
            .sections
            .get("Outcome")
            .map(|section| {
                section
                    .body
                    .iter()
                    .map(|(_, line)| line.as_str())
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();
        let line = task.field("code_scope").map_or(1, |field| field.line);

        let mut named: BTreeSet<&str> = BTreeSet::new();
        for scope in task.list("code_scope") {
            let scope = scope.trim().trim_end_matches('/');
            let Some(rest) = scope.strip_prefix("runtime/") else {
                continue;
            };
            for (directory, name) in &directories {
                if rest == directory || rest.starts_with(&format!("{directory}/")) {
                    named.insert(name.as_str());
                    break;
                }
            }
        }
        for crate_name in named {
            if shipped.contains(crate_name) || by_design.contains(crate_name) {
                continue;
            }
            if outcome.contains(crate_name) {
                continue;
            }
            errors.push(validation_error(
                &task.relative_path,
                line,
                "E146",
                format!(
                    "`code_scope` names `{crate_name}`, which no workspace binary links, and the \
                     `## Outcome` does not name it. Say what ships of it, or move the card to \
                     `status: contract` (TF-P02-044)"
                ),
            ));
        }

        if task.status() == "contract" && !outcome.contains(CONTRACT_MARKER) {
            let line = task
                .sections
                .get("Outcome")
                .map_or(line, |section| section.line);
            errors.push(validation_error(
                &task.relative_path,
                line,
                "E147",
                format!(
                    "a `contract` card's `## Outcome` must carry the line `{CONTRACT_MARKER}` and \
                     say what the live path does not reach"
                ),
            ));
        }
    }
    Ok(())
}

/// The crates `data/unshipped-by-design.md` argues are unshipped on purpose.
fn unshipped_by_design(root: &Path) -> Result<BTreeSet<String>, ValidatorError> {
    let path = root.join(UNSHIPPED_BY_DESIGN);
    let Ok(text) = fs::read_to_string(&path) else {
        return Ok(BTreeSet::new());
    };
    Ok(text
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            let rest = line.strip_prefix("- `")?;
            let (name, _) = rest.split_once('`')?;
            Some(name.to_owned())
        })
        .collect())
}

/// The recorded size of the declared surface nothing outside its own crate names.
const UNUSED_PUBLIC_TYPES: &str = "runtime/tools/task-validator/data/unused-public-types.md";

/// **How much of the public vocabulary no other crate ever names, and a ratchet on it.**
///
/// `TF-P02-044` says it in words — *"a contract the live path does not touch is a declaration with
/// no cover"* — and `INVENTORY.md` counted it once: **1 153 of 1 938** public types in the library
/// crates, 59 %, had no user outside the crate that declares them. A number counted once is a
/// number that grows back. This counts it on every run and refuses an increase.
///
/// **Why per crate and not one total.** A total hides a swap: forty wired here, forty new ones
/// there, and the sum says nothing happened. Per crate, both halves are visible.
///
/// **Why an exact match and not a ceiling.** A ceiling rots downward — the budget stays at the day
/// it was written while the tree improves under it, and the next regression is free. Wiring a type
/// up is a deliberate act and lowering the number with it is one line. This is the same shape as
/// `E138` and `E142`, which refuse an allowlist entry that no longer describes the tree.
///
/// **What it does not see.** `pub(crate)` types, which cannot be named from another crate by
/// construction and are not surface. Types named only from a test, an example or a fixture: those
/// files are outside the admitted set, which is the point — an example is not a consumer.
fn validate_declared_surface(
    root: &Path,
    errors: &mut Vec<ValidationError>,
) -> Result<(), ValidatorError> {
    // A tree with no Rust workspace declares no surface. The validator's own fixtures are such
    // trees, and so is a documentation-only checkout.
    let workspace = root.join("runtime");
    if !workspace.is_dir() {
        return Ok(());
    }
    let inventory = collect_source_inventory(root, &workspace)?;
    validate_unused_public_surface(root, &inventory, errors);
    Ok(())
}

fn validate_unused_public_surface(
    root: &Path,
    inventory: &SourceInventory,
    errors: &mut Vec<ValidationError>,
) {
    let mut counted: BTreeMap<String, usize> = BTreeMap::new();
    let mut sources: BTreeMap<String, String> = BTreeMap::new();
    for (name, definitions) in &inventory.types {
        for definition in definitions {
            let text = match sources.entry(definition.relative_path.clone()) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let Ok(text) = fs::read_to_string(root.join(&definition.relative_path)) else {
                        continue;
                    };
                    entry.insert(text)
                }
            };
            // Unrestricted `pub` only. `pub(crate)` and `pub(super)` are not cross-crate surface,
            // so a crate being their only speaker is correct rather than a finding.
            let Some(line) = text.lines().nth(definition.line.saturating_sub(1)) else {
                continue;
            };
            if !line.trim_start().starts_with("pub ") {
                continue;
            }
            let spoken_elsewhere = inventory.words.iter().any(|(crate_name, words)| {
                crate_name != &definition.crate_name && words.contains(name)
            });
            if !spoken_elsewhere {
                *counted.entry(definition.crate_name.clone()).or_default() += 1;
            }
        }
    }

    let path = root.join(UNUSED_PUBLIC_TYPES);
    let Ok(text) = fs::read_to_string(&path) else {
        errors.push(validation_error(
            Path::new(UNUSED_PUBLIC_TYPES),
            1,
            "E148",
            "the unused-public-surface record is missing, so nothing counts the declared \
             vocabulary no other crate names (TF-P02-044)"
                .to_string(),
        ));
        return;
    };
    let mut recorded: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("- `") else {
            continue;
        };
        let Some((crate_name, tail)) = rest.split_once('`') else {
            continue;
        };
        let Some(count) = tail
            .split_whitespace()
            .find_map(|word| word.parse::<usize>().ok())
        else {
            continue;
        };
        recorded.insert(crate_name.to_owned(), (count, number + 1));
    }

    for (crate_name, count) in &counted {
        match recorded.get(crate_name) {
            Some((budget, line)) if budget == count => {}
            Some((budget, line)) => errors.push(validation_error(
                Path::new(UNUSED_PUBLIC_TYPES),
                *line,
                "E148",
                format!(
                    "`{crate_name}` declares {count} public types nothing outside it names; the \
                     record says {budget}. Wiring one up lowers the number, adding one raises it — \
                     either way this line is the deliberate step (TF-P02-044)"
                ),
            )),
            None => errors.push(validation_error(
                Path::new(UNUSED_PUBLIC_TYPES),
                1,
                "E148",
                format!(
                    "`{crate_name}` declares {count} public types nothing outside it names and is \
                     not in the record (TF-P02-044)"
                ),
            )),
        }
    }
    for (crate_name, (budget, line)) in &recorded {
        if !counted.contains_key(crate_name) && *budget != 0 {
            errors.push(validation_error(
                Path::new(UNUSED_PUBLIC_TYPES),
                *line,
                "E148",
                format!(
                    "`{crate_name}` is recorded at {budget} and now has none, or is no longer a \
                     crate. Take the line to 0 or remove it (TF-P02-044)"
                ),
            ));
        }
    }
}

fn workspace_members(
    root: &Path,
    workspace_manifest: &Path,
) -> Result<BTreeMap<String, PathBuf>, ValidatorError> {
    let text = fs::read_to_string(workspace_manifest)?;
    let mut members = BTreeMap::new();
    let mut inside = false;
    let mut section = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            section = trimmed.to_owned();
            inside = false;
            continue;
        }
        if section == "[workspace]" && trimmed.starts_with("members") {
            inside = true;
            continue;
        }
        if !inside {
            continue;
        }
        if trimmed.starts_with(']') {
            inside = false;
            continue;
        }
        let candidate = trimmed.trim_end_matches(',').trim_matches('"');
        if candidate.is_empty() {
            continue;
        }
        let manifest = root.join("runtime").join(candidate).join("Cargo.toml");
        if let Some(name) = manifest_package_name(&manifest) {
            members.insert(name, manifest);
        }
    }
    Ok(members)
}

/// The `[package] name` of one manifest.
fn manifest_package_name(manifest: &Path) -> Option<String> {
    let text = fs::read_to_string(manifest).ok()?;
    let mut section = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            section = trimmed.to_owned();
            continue;
        }
        if section == "[package]"
            && let Some(name) = trimmed.strip_prefix("name")
            && let Some((_, value)) = name.split_once('=')
        {
            return Some(value.trim().trim_matches('"').to_owned());
        }
    }
    None
}

/// The direct dependencies of one manifest, with their line numbers and their section.
///
/// `[build-dependencies]` is not an edge of the shipped binary and is not read. `[dev-dependencies]`
/// **is** read and carries its section with it, because a `bench` or `example` target of the entry
/// crate compiles against it and `ARCH-BENCHMARKING` requires every benchmark to travel the same
/// path as production traffic; the reachability walk drops it again. `[features]`, `[lib]` and the
/// rest hold `name = value` lines too, which is why the section is tracked rather than every `=`
/// being taken as a dependency.
fn manifest_dependencies(manifest: &Path) -> Result<Vec<ManifestDependency>, ValidatorError> {
    let text = fs::read_to_string(manifest)?;
    let mut dependencies = Vec::new();
    let mut section = None;
    for (index, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            section = dependency_section(trimmed);
            continue;
        }
        let Some(section) = section else {
            continue;
        };
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((key, _)) = trimmed.split_once('=') else {
            continue;
        };
        // `sha2.workspace = true` names `sha2`; the suffix after the dot is how the value is
        // written, not part of the crate's name.
        let name = key.trim().split('.').next().unwrap_or_default().trim();
        if !is_crate_name(name) {
            continue;
        }
        dependencies.push(ManifestDependency {
            name: name.to_owned(),
            line: index + 1,
            section,
        });
    }
    Ok(dependencies)
}

/// Every workspace crate the core reaches over direct dependency edges, excluding the core itself.
fn reachable_from(
    core: &str,
    members: &BTreeMap<String, PathBuf>,
) -> Result<BTreeSet<String>, ValidatorError> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut pending = vec![core.to_owned()];
    while let Some(current) = pending.pop() {
        let Some(manifest) = members.get(&current) else {
            continue;
        };
        for dependency in manifest_dependencies(manifest)? {
            // Reachability is the shipped graph: a crate's dev-dependencies are not compiled into
            // anything that depends on it, so they are not a road the entry can take.
            if dependency.section != DependencySection::Normal {
                continue;
            }
            if !members.contains_key(&dependency.name) {
                continue;
            }
            if seen.insert(dependency.name.clone()) {
                pending.push(dependency.name);
            }
        }
    }
    seen.remove(core);
    Ok(seen)
}

#[cfg(test)]
mod measured_path_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static WORKSPACE_NUMBER: AtomicU64 = AtomicU64::new(0);

    /// A repository holding a Rust workspace, a declaration file and nothing else the validator
    /// looks at.
    ///
    /// The manifests are written as files rather than described to the rule, because the whole
    /// point of the rule is that it reads manifests. A fixture that handed it a parsed dependency
    /// list would be testing the part that cannot be wrong.
    struct Workspace {
        root: PathBuf,
    }

    impl Workspace {
        fn new() -> Self {
            let number = WORKSPACE_NUMBER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "tentaforge-measured-path-{}-{number}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(root.join("runtime")).expect("cannot create fixture workspace");
            fs::create_dir_all(root.join("runtime/tools/task-validator/data"))
                .expect("cannot create fixture data directory");
            Self { root }
        }

        /// Writes one member crate with the dependencies it declares, in the order given.
        fn crate_with(&self, directory: &str, name: &str, dependencies: &[&str]) {
            let path = self.root.join("runtime").join(directory);
            fs::create_dir_all(&path).expect("cannot create fixture crate");
            let mut manifest =
                format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[dependencies]\n");
            for dependency in dependencies {
                manifest.push_str(&format!(
                    "{dependency} = {{ path = \"../{dependency}\" }}\n"
                ));
            }
            fs::write(path.join("Cargo.toml"), manifest).expect("cannot write fixture manifest");
        }

        /// Writes one member crate whose dependencies are split between the two sections.
        ///
        /// A separate helper rather than a flag, so a test that means "this is a development
        /// dependency" says so at the call site.
        fn crate_with_sections(
            &self,
            directory: &str,
            name: &str,
            dependencies: &[&str],
            development: &[(&str, &str)],
        ) {
            let path = self.root.join("runtime").join(directory);
            fs::create_dir_all(&path).expect("cannot create fixture crate");
            let mut manifest =
                format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[dependencies]\n");
            for dependency in dependencies {
                manifest.push_str(&format!(
                    "{dependency} = {{ path = \"../{dependency}\" }}\n"
                ));
            }
            for (section, dependency) in development {
                manifest.push_str(&format!(
                    "\n[{section}]\n{dependency} = {{ path = \"../{dependency}\" }}\n"
                ));
            }
            fs::write(path.join("Cargo.toml"), manifest).expect("cannot write fixture manifest");
        }

        fn workspace_manifest(&self, members: &[&str]) {
            let mut text = String::from("[workspace]\nmembers = [\n");
            for member in members {
                text.push_str(&format!("    \"{member}\",\n"));
            }
            text.push_str("]\nresolver = \"2\"\n");
            fs::write(self.root.join("runtime/Cargo.toml"), text)
                .expect("cannot write fixture workspace manifest");
        }

        fn declaration(&self, text: &str) {
            fs::write(
                self.root
                    .join("runtime/tools/task-validator/data/measured-path.md"),
                text,
            )
            .expect("cannot write fixture declaration");
        }

        fn findings(&self) -> Vec<ValidationError> {
            let root = fs::canonicalize(&self.root).expect("cannot canonicalize fixture root");
            let mut errors = Vec::new();
            validate_measured_path(&root, &mut errors).expect("the rule ran");
            errors
        }
    }

    impl Drop for Workspace {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    /// The shape every test starts from: an entry that goes through the core, one allowlisted edge
    /// the core does not reach, and nothing wrong.
    fn healthy() -> Workspace {
        let workspace = Workspace::new();
        workspace.workspace_manifest(&[
            "tools/entry",
            "crates/core",
            "crates/inner",
            "crates/apart",
        ]);
        workspace.crate_with("tools/entry", "entry-crate", &["core-crate", "apart-crate"]);
        workspace.crate_with("crates/core", "core-crate", &["inner-crate"]);
        workspace.crate_with("crates/inner", "inner-crate", &[]);
        workspace.crate_with("crates/apart", "apart-crate", &[]);
        workspace.declaration(
            "declare entry = entry-crate\n\
             declare core = core-crate\n\
             declare core-active = yes\n\
             allow apart-crate = the core does not reach it, and the entry needs it at startup\n",
        );
        workspace
    }

    #[test]
    fn a_measured_path_with_one_entry_reports_nothing() {
        let workspace = healthy();

        let errors = workspace.findings();

        assert!(errors.is_empty(), "unexpected errors: {errors:#?}");
    }

    /// The finding `ADR-0004` specifies, on an edge that really does go round the core.
    #[test]
    fn an_edge_to_a_crate_the_core_reaches_returns_e139() {
        let workspace = healthy();
        // The entry grows a second road to the crate the core already reaches.
        workspace.crate_with(
            "tools/entry",
            "entry-crate",
            &["core-crate", "apart-crate", "inner-crate"],
        );

        let errors = workspace.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E139")
            .expect("the bypassing edge is reported");
        assert!(
            finding
                .message
                .contains("`entry-crate` depends directly on `inner-crate`"),
            "message: {}",
            finding.message
        );
        assert!(
            finding
                .message
                .contains("which is reachable from `core-crate`"),
            "message: {}",
            finding.message
        );
        assert!(
            finding
                .message
                .contains("this edge bypasses it (TF-P02-001, ADR-0004)"),
            "message: {}",
            finding.message
        );
        // The finding points at the manifest and at the line the edge is written on, so the reader
        // is taken to the edge rather than to the rule.
        assert_eq!(
            finding.path,
            PathBuf::from("runtime/tools/entry/Cargo.toml")
        );
        assert_eq!(finding.line, 8, "the third dependency line");
    }

    /// An allowlist line cannot silence a bypass. If it could, the mechanism would be a note.
    #[test]
    fn allowlisting_a_reachable_crate_does_not_silence_e139() {
        let workspace = healthy();
        workspace.crate_with(
            "tools/entry",
            "entry-crate",
            &["core-crate", "apart-crate", "inner-crate"],
        );
        workspace.declaration(
            "declare entry = entry-crate\n\
             declare core = core-crate\n\
             declare core-active = yes\n\
             allow apart-crate = the core does not reach it\n\
             allow inner-crate = an attempt to write the bypass down instead of removing it\n",
        );

        let errors = workspace.findings();

        assert!(
            errors.iter().any(|error| error.code == "E139"
                && error.message.contains("`inner-crate`")
                && error.message.contains("reachable")),
            "an allowlist line must not turn a bypass into a permitted edge: {errors:#?}"
        );
    }

    /// A direct edge that is neither the core nor an allowlist line is still an edge nobody argued
    /// for.
    #[test]
    fn an_unlisted_edge_the_core_does_not_reach_returns_e139() {
        let workspace = healthy();
        workspace.crate_with("tools/entry", "entry-crate", &["core-crate", "apart-crate"]);
        workspace.declaration(
            "declare entry = entry-crate\n\
             declare core = core-crate\n\
             declare core-active = yes\n",
        );

        let errors = workspace.findings();

        assert!(
            errors.iter().any(|error| error.code == "E139"
                && error.message.contains("neither `core-crate` nor a line of")),
            "an unlisted edge must be reported: {errors:#?}"
        );
    }

    /// With the core active, an entry that does not enter it has no measured path at all.
    #[test]
    fn an_entry_that_does_not_reach_the_core_returns_e139() {
        let workspace = healthy();
        workspace.crate_with("tools/entry", "entry-crate", &["apart-crate"]);

        let errors = workspace.findings();

        assert!(
            errors.iter().any(|error| error.code == "E139"
                && error.message.contains(
                    "does not depend on `core-crate`, which is declared as the active core"
                )),
            "an entry outside the core must be reported: {errors:#?}"
        );
    }

    /// Before the core exists the rule is idle, exactly as `ADR-0004` point 7 requires — otherwise
    /// it would have had to be added after the crate it guards, which is the order that lets an
    /// edge slip in first.
    #[test]
    fn an_inactive_core_makes_the_forward_rule_idle() {
        let workspace = healthy();
        workspace.crate_with("tools/entry", "entry-crate", &["inner-crate"]);
        workspace.declaration(
            "declare entry = entry-crate\n\
             declare core = core-crate\n\
             declare core-active = no\n",
        );

        let errors = workspace.findings();

        assert!(
            !errors.iter().any(|error| error.code == "E139"),
            "an inactive core reports nothing forward: {errors:#?}"
        );
    }

    /// The allowlist's other half: a line that stopped being a direct dependency.
    #[test]
    fn an_allowlist_line_that_is_no_longer_a_dependency_returns_e140() {
        let workspace = healthy();
        // The edge goes; the line stays. That is the rot `E140` exists for.
        workspace.crate_with("tools/entry", "entry-crate", &["core-crate"]);

        let errors = workspace.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E140")
            .expect("the rotted allowlist line is reported");
        assert_eq!(
            finding.message,
            "`apart-crate` is on the measured-path allowlist and is no longer a direct dependency \
             of `entry-crate`"
        );
        assert_eq!(
            finding.path,
            PathBuf::from("runtime/tools/task-validator/data/measured-path.md")
        );
        assert_eq!(
            finding.line, 4,
            "the line the allowlist entry is written on"
        );
    }

    /// And a line naming a crate this workspace does not have.
    #[test]
    fn an_allowlist_line_naming_a_crate_outside_the_workspace_returns_e140() {
        let workspace = healthy();
        workspace.declaration(
            "declare entry = entry-crate\n\
             declare core = core-crate\n\
             declare core-active = yes\n\
             allow apart-crate = the core does not reach it\n\
             allow tokio = a crate this workspace does not have and will not have\n",
        );

        let errors = workspace.findings();

        assert!(
            errors.iter().any(|error| error.code == "E140"
                && error.message
                    == "`tokio` is on the measured-path allowlist and is not a member of the \
                        workspace"),
            "a foreign allowlist name must be reported: {errors:#?}"
        );
    }

    /// The rot check runs whether or not the core is active: a line that stopped being true stopped
    /// being true either way.
    #[test]
    fn the_allowlist_is_checked_even_with_an_inactive_core() {
        let workspace = healthy();
        workspace.crate_with("tools/entry", "entry-crate", &["core-crate"]);
        workspace.declaration(
            "declare entry = entry-crate\n\
             declare core = core-crate\n\
             declare core-active = no\n\
             allow apart-crate = an edge that no longer exists\n",
        );

        let errors = workspace.findings();

        assert!(
            errors.iter().any(|error| error.code == "E140"),
            "the allowlist half must not depend on the core being active: {errors:#?}"
        );
    }

    /// A missing declaration is not an absent rule. It is the rule reporting that nothing is
    /// checking.
    #[test]
    fn a_missing_declaration_returns_e139() {
        let workspace = healthy();
        fs::remove_file(
            workspace
                .root
                .join("runtime/tools/task-validator/data/measured-path.md"),
        )
        .expect("cannot remove fixture declaration");

        let errors = workspace.findings();

        assert!(
            errors.iter().any(|error| error.code == "E139"
                && error
                    .message
                    .contains("the measured-path declaration is missing")),
            "a missing declaration must be reported: {errors:#?}"
        );
    }

    /// A declaration that does not say whether the core is active is a declaration that decides
    /// nothing, and the rule says so rather than assuming either answer.
    #[test]
    fn a_declaration_with_no_activation_answer_returns_e139() {
        let workspace = healthy();
        workspace.declaration(
            "declare entry = entry-crate\n\
             declare core = core-crate\n\
             declare core-active = maybe\n",
        );

        let errors = workspace.findings();

        assert!(
            errors.iter().any(|error| error.code == "E139"
                && error
                    .message
                    .contains("does not say whether the core is active")),
            "an unanswered activation must be reported: {errors:#?}"
        );
    }

    /// A tree with no Rust workspace has no measured path, and the rule must stay silent there or
    /// every documentation-only fixture in this file would grow a finding.
    #[test]
    fn a_tree_with_no_workspace_reports_nothing() {
        let workspace = Workspace::new();
        fs::remove_dir_all(workspace.root.join("runtime")).expect("cannot remove fixture runtime");
        fs::create_dir_all(&workspace.root).expect("cannot recreate fixture root");

        let errors = workspace.findings();

        assert!(errors.is_empty(), "unexpected errors: {errors:#?}");
    }

    /// The declaration file is read as data, and prose around the directives is prose.
    #[test]
    fn prose_around_the_directives_is_not_read_as_one() {
        let workspace = healthy();
        workspace.declaration(
            "# The measured path\n\n\
             This paragraph says allow and declare and even entry = something, and none of it is a\n\
             directive because the first word of the line is not one.\n\n\
             declare entry = entry-crate\n\
             declare core = core-crate\n\
             declare core-active = yes\n\
             allow apart-crate = the core does not reach it\n",
        );

        let errors = workspace.findings();

        assert!(errors.is_empty(), "unexpected errors: {errors:#?}");
    }
    // ---- the three ways E139 was defeated, closed 2026-08-22 ---------------------------------

    /// A development dependency of the entry that goes round the core is a bypass too.
    ///
    /// `manifest_dependencies` used to skip `[dev-dependencies]` with the reason "not edges of the
    /// shipped binary". A `bench` or an `example` target of the entry compiles against them, and
    /// `ARCH-BENCHMARKING` requires every benchmark to travel the same path as production traffic,
    /// so the exclusion left one target's worth of bypass unguarded.
    #[test]
    fn a_dev_dependency_of_the_entry_that_goes_round_the_core_returns_e139() {
        let workspace = healthy();
        workspace.crate_with_sections(
            "tools/entry",
            "entry-crate",
            &["core-crate", "apart-crate"],
            &[("dev-dependencies", "inner-crate")],
        );

        let errors = workspace.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E139")
            .expect("the development edge is reported");
        assert!(
            finding.message.contains("`inner-crate`")
                && finding.message.contains("[dev-dependencies]")
                && finding.message.contains("bench or example target"),
            "message: {}",
            finding.message
        );
    }

    /// A development dependency written under a `[target.'cfg(..)']` is still a development one.
    ///
    /// The old section test was `ends_with("dependencies]") && !starts_with("[dev-")`, which
    /// `[target.'cfg(unix)'.dev-dependencies]` satisfied — so such an edge was reported as a
    /// *shipped* bypass. It fails safe and it still sends somebody to fix the wrong thing.
    #[test]
    fn a_target_scoped_dev_dependency_is_named_as_a_development_one() {
        let workspace = healthy();
        workspace.crate_with_sections(
            "tools/entry",
            "entry-crate",
            &["core-crate", "apart-crate"],
            &[("target.'cfg(unix)'.dev-dependencies", "inner-crate")],
        );

        let errors = workspace.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E139")
            .expect("the development edge is reported");
        assert!(
            finding.message.contains("[dev-dependencies]"),
            "a target-scoped development dependency must be named as one: {}",
            finding.message
        );
    }

    /// A crate the entry reaches **through** an allowlisted one, and the core reaches too.
    ///
    /// The allowlist argues an edge; this is what that edge carries. `tenta-backend-amd` was
    /// allowlisted and reached `tenta-model-formats` — the crate the lead ruled the binary must
    /// reach only through the core — and the gate reported success.
    #[test]
    fn a_conduit_through_an_allowlisted_crate_returns_e139() {
        let workspace = healthy();
        // The allowlisted crate grows a dependency on what the core already reaches.
        workspace.crate_with("crates/apart", "apart-crate", &["inner-crate"]);

        let errors = workspace.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E139")
            .expect("the conduit is reported");
        assert!(
            finding
                .message
                .contains("reaches `inner-crate` through the allowlisted `apart-crate`"),
            "message: {}",
            finding.message
        );
        assert!(
            finding
                .message
                .contains("conduit apart-crate -> inner-crate ="),
            "the finding names the line that would argue it: {}",
            finding.message
        );
        // Reported against the allowlist line, because that is the line whose argument fell short.
        assert_eq!(
            finding.path.to_string_lossy(),
            "runtime/tools/task-validator/data/measured-path.md"
        );
    }

    /// And an argued conduit is accepted — otherwise the rule would only be able to say no.
    #[test]
    fn an_argued_conduit_is_accepted() {
        let workspace = healthy();
        workspace.crate_with("crates/apart", "apart-crate", &["inner-crate"]);
        workspace.declaration(
            "declare entry = entry-crate\n\
             declare core = core-crate\n\
             declare core-active = yes\n\
             allow apart-crate = the core does not reach it, and the entry needs it at startup\n\
             conduit apart-crate -> inner-crate = shared vocabulary, no step of the request flow\n",
        );

        let errors = workspace.findings();

        assert!(errors.is_empty(), "unexpected errors: {errors:#?}");
    }

    /// A conduit line that stopped being true is `E140`, the same way an allowlist line is.
    #[test]
    fn a_conduit_line_that_stopped_being_true_returns_e140() {
        let workspace = healthy();
        workspace.declaration(
            "declare entry = entry-crate\n\
             declare core = core-crate\n\
             declare core-active = yes\n\
             allow apart-crate = the core does not reach it, and the entry needs it at startup\n\
             conduit apart-crate -> inner-crate = argued for a reach that is not there\n",
        );

        let errors = workspace.findings();

        let finding = errors
            .iter()
            .find(|error| error.code == "E140")
            .expect("the rotted conduit line is reported");
        assert!(
            finding
                .message
                .contains("`apart-crate -> inner-crate` is argued as a measured-path conduit"),
            "message: {}",
            finding.message
        );
    }

    /// The shipped declaration keeps the core active, and that is checked rather than trusted.
    ///
    /// `declare core-active = no` turned the whole rule off: one word in a prose file, no error,
    /// and nothing anywhere in the tree asserting otherwise. The critic panel reproduced it with a
    /// control — a real bypass edge added, `no` gives no `E139`, `yes` gives it. This test is the
    /// pin. Turning the core off again means editing this test and writing the reason here, which
    /// is the shape every allowlist in this tool already has.
    #[test]
    fn the_shipped_declaration_keeps_the_core_active() {
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/data/measured-path.md"
        ));
        let text = fs::read_to_string(path).expect("the shipped declaration is readable");
        let declaration = parse_measured_path_declaration(&text);
        assert_eq!(
            declaration.entry.as_ref().map(|(name, _)| name.as_str()),
            Some("tenta"),
            "the shipped declaration names another entry"
        );
        assert_eq!(
            declaration.core.as_ref().map(|(name, _)| name.as_str()),
            Some("tenta-serving"),
            "the shipped declaration names another core"
        );
        assert_eq!(
            declaration.active.map(|(active, _)| active),
            Some(true),
            "`core-active` is not `yes` in the shipped declaration, so E139 is switched off for \
             the whole tree"
        );
    }
}
