// =============================================================================
// File: models.rs
// Description: The model library: model files found on disk, described from their own metadata.
// Example: let library = Library::default(); let models = library.scan(&[PathBuf::from("/models")]);
// =============================================================================

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use serde_json::{Value, json};

use crate::gguf::{self, GgufInfo};

const MAX_DEPTH: usize = 5;
const MAX_FILES: usize = 2000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Chat,
    Encoder,
    Rerank,
    Vision,
}

impl Kind {
    pub fn parse(name: &str) -> Option<Kind> {
        Some(match name {
            "chat" => Kind::Chat,
            "encoder" | "embedding" => Kind::Encoder,
            "rerank" => Kind::Rerank,
            "vision" => Kind::Vision,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Chat => "chat",
            Kind::Encoder => "encoder",
            Kind::Rerank => "rerank",
            Kind::Vision => "vision",
        }
    }

    /// Models that share one engine process must agree on how prompts are framed, and that is a
    /// per-process setting: a chat model and an embedding model cannot share a process.
    pub fn profile(self) -> &'static str {
        match self {
            Kind::Chat => "chat",
            Kind::Encoder | Kind::Rerank => "encoder",
            Kind::Vision => "vision",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelFile {
    pub path: PathBuf,
    pub serve_name: String,
    pub size: u64,
    pub format: &'static str,
    pub kind: Kind,
    pub info: Option<GgufInfo>,
    pub error: Option<String>,
}

impl ModelFile {
    pub fn to_json(&self) -> Value {
        let info = self.info.as_ref();
        json!({
            "path": self.path.to_string_lossy(), "name": self.serve_name, "file": self.path.file_name().map(|n| n.to_string_lossy().into_owned()),
            "size": self.size, "format": self.format, "kind": self.kind.as_str(), "error": self.error,
            "arch": info.map(|i| i.architecture.as_str()), "title": info.map(|i| i.name.as_str()).filter(|n| !n.is_empty()),
            "size_label": info.map(|i| i.size_label.as_str()).filter(|n| !n.is_empty()), "quantization": info.map(|i| i.quantization.as_str()).filter(|n| !n.is_empty()),
            "context_length": info.and_then(|i| i.context_length), "layers": info.and_then(|i| i.block_count), "embedding": info.and_then(|i| i.embedding_length),
            "thinks": info.is_some_and(|i| i.template_thinks),
        })
    }
}

/// The name a model is served under and requested by: the file stem, reduced to characters that are
/// safe in a command line and in a JSON `model` field.
pub fn serve_name(path: &Path) -> String {
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
    let name: String = stem.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '-' }).collect();
    let name = name.trim_matches('-');
    if name.is_empty() { "model".to_owned() } else { name.to_owned() }
}

/// What was read from a model file, keyed by its modification time and size.
type Parsed = (SystemTime, u64, Result<GgufInfo, String>);

#[derive(Default)]
pub struct Library {
    cache: Mutex<HashMap<PathBuf, Parsed>>,
}

impl Library {
    pub fn scan(&self, dirs: &[PathBuf]) -> Vec<ModelFile> {
        let mut found = Vec::new();
        for dir in dirs {
            walk(dir, 0, &mut found);
            if found.len() >= MAX_FILES {
                break;
            }
        }
        found.sort();
        found.dedup();
        let mut out: Vec<ModelFile> = found.into_iter().filter_map(|path| self.describe(path)).collect();
        out.sort_by(|a, b| a.path.cmp(&b.path));
        out
    }

    pub fn describe(&self, path: PathBuf) -> Option<ModelFile> {
        let meta = fs::metadata(&path).ok()?;
        let ext = path.extension()?.to_string_lossy().to_ascii_lowercase();
        let name = serve_name(&path);
        match ext.as_str() {
            "onnx" => Some(ModelFile { path, serve_name: name, size: meta.len(), format: "onnx", kind: Kind::Vision, info: None, error: None }),
            "gguf" => {
                let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                let cached = self.cache.lock().ok().and_then(|c| c.get(&path).filter(|(m, s, _)| *m == mtime && *s == meta.len()).map(|(_, _, r)| r.clone()));
                let parsed = cached.unwrap_or_else(|| {
                    let r = gguf::read_info(&path).map_err(|e| e.to_string());
                    if let Ok(mut c) = self.cache.lock() {
                        c.insert(path.clone(), (mtime, meta.len(), r.clone()));
                    }
                    r
                });
                let (info, error) = match parsed {
                    Ok(i) => (Some(i), None),
                    Err(e) => (None, Some(e)),
                };
                let kind = classify(info.as_ref(), &name);
                Some(ModelFile { path, serve_name: name, size: meta.len(), format: "gguf", kind, info, error })
            }
            _ => None,
        }
    }
}

/// What a model file is, from what the file itself says: a classification head or a "rerank" name
/// makes a reranker; a pooling type, a non-causal mask or an embedding-style name makes an
/// embedding encoder; everything else generates text. The file's own `general.name` is read before
/// the file name, because file names are whatever someone typed.
pub fn classify(info: Option<&GgufInfo>, file_name: &str) -> Kind {
    let mut words = file_name.to_ascii_lowercase();
    if let Some(i) = info {
        words.push(' ');
        words.push_str(&i.name.to_ascii_lowercase());
        words.push(' ');
        words.push_str(&i.architecture.to_ascii_lowercase());
    }
    let mentions = |needles: &[&str]| needles.iter().any(|n| words.contains(n));
    let encoder_shape = info.is_some_and(|i| i.pooling || i.causal == Some(false));
    if info.is_some_and(|i| i.score_head) || mentions(&["rerank"]) {
        Kind::Rerank
    } else if encoder_shape || mentions(&["embed", "retrieval", "text-matching", "sentence-"]) {
        Kind::Encoder
    } else {
        Kind::Chat
    }
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > MAX_DEPTH || out.len() >= MAX_FILES {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let Ok(kind) = entry.file_type() else { continue };
        // Directory symlinks are never followed (no loops); a symlinked *file* is a normal model
        // (Hugging Face snapshots are made of them).
        if kind.is_dir() {
            walk(&path, depth + 1, out);
        } else if (kind.is_file() || (kind.is_symlink() && fs::metadata(&path).is_ok_and(|m| m.is_file()))) && !name.to_ascii_lowercase().contains("mmproj") {
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".gguf") || lower.ends_with(".onnx") {
                out.push(path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serve_names_are_safe_and_stable() {
        assert_eq!(serve_name(Path::new("/m/bielik-7b-Q4_K_M.gguf")), "bielik-7b-Q4_K_M");
        assert_eq!(serve_name(Path::new("/m/we ird;name$.gguf")), "we-ird-name");
        assert_eq!(serve_name(Path::new("/m/$$$.gguf")), "model");
    }

    #[test]
    fn scan_finds_models_skips_hidden_and_mmproj_and_reports_unreadable_files() {
        let root = std::env::temp_dir().join(format!("tenta-lib-{}", std::process::id()));
        fs::create_dir_all(root.join("a/b")).unwrap();
        fs::create_dir_all(root.join(".hidden")).unwrap();
        fs::write(root.join("a/b/broken.gguf"), b"not gguf").unwrap();
        fs::write(root.join("a/face.onnx"), b"x").unwrap();
        fs::write(root.join("a/mmproj-x.gguf"), b"x").unwrap();
        fs::write(root.join(".hidden/h.gguf"), b"x").unwrap();
        fs::write(root.join("notes.txt"), b"x").unwrap();
        let models = Library::default().scan(std::slice::from_ref(&root));
        let names: Vec<_> = models.iter().map(|m| m.serve_name.as_str()).collect();
        assert_eq!(names, ["broken", "face"]);
        assert!(models[0].error.is_some() && models[0].kind == Kind::Chat);
        assert_eq!((models[1].format, models[1].kind), ("onnx", Kind::Vision));
        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn the_files_own_declarations_decide_the_kind() {
        let base = GgufInfo { architecture: "qwen3".into(), name: "Qwen/Qwen3-Reranker-0.6B".into(), ..Default::default() };
        assert_eq!(classify(Some(&base), "model.gguf"), Kind::Rerank, "general.name says reranker");
        let head = GgufInfo { architecture: "llama".into(), score_head: true, ..Default::default() };
        assert_eq!(classify(Some(&head), "x.gguf"), Kind::Rerank, "a classification head is a reranker");
        let embed = GgufInfo { architecture: "qwen3".into(), name: "jinaai/jina-embeddings-v5-text-small-retrieval".into(), ..Default::default() };
        assert_eq!(classify(Some(&embed), "jina.gguf"), Kind::Encoder);
        let bidirectional = GgufInfo { architecture: "bert".into(), causal: Some(false), ..Default::default() };
        assert_eq!(classify(Some(&bidirectional), "a.gguf"), Kind::Encoder);
        let chat = GgufInfo { architecture: "llama".into(), name: "minitron-Bielik-7B-v3.0-Instruct".into(), lm_head: true, ..Default::default() };
        assert_eq!(classify(Some(&chat), "bielik-7b-Q4_K_M"), Kind::Chat);
        assert_eq!(classify(None, "x"), Kind::Chat);
    }

    #[test]
    fn profiles_group_encoders_and_rerankers_but_not_chat() {
        assert_eq!(Kind::Encoder.profile(), Kind::Rerank.profile());
        assert_ne!(Kind::Chat.profile(), Kind::Encoder.profile());
    }
}
