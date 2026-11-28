// =============================================================================
// File: store.rs
// Description: Conversations, messages, request log and settings in SQLite, with full-text search.
// Example: let store = Store::open(":memory:")?; let id = store.create_conversation("Hi", "qwen")?;
// =============================================================================

//! One writer connection behind a mutex. A write is a few microseconds on WAL, and the chat path
//! only touches the store before the engine call and after the last token, never between tokens.
//! `PRAGMA user_version` numbers the migrations.

use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};

pub type Result<T> = rusqlite::Result<T>;

const MIGRATIONS: &[&str] = &[r#"
CREATE TABLE conversations(
  id INTEGER PRIMARY KEY, title TEXT NOT NULL, model TEXT NOT NULL DEFAULT '', pinned INTEGER NOT NULL DEFAULT 0,
  system_prompt TEXT NOT NULL DEFAULT '', created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
CREATE TABLE messages(
  id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role TEXT NOT NULL, content TEXT NOT NULL, reasoning TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'ok',
  request_id TEXT, stats_json TEXT, created_at INTEGER NOT NULL);
CREATE INDEX msg_conv ON messages(conversation_id, id);
CREATE TABLE requests(
  id TEXT PRIMARY KEY, started_at INTEGER NOT NULL, conversation_id INTEGER, model TEXT NOT NULL, status TEXT NOT NULL,
  ttft_ms REAL, decode_ms REAL, total_ms REAL, prompt_tokens INTEGER, cached_tokens INTEGER, output_tokens INTEGER,
  input_json TEXT, output_text TEXT, error TEXT);
CREATE INDEX req_time ON requests(started_at DESC);
CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE VIRTUAL TABLE messages_fts USING fts5(content, reasoning, content='messages', content_rowid='id',
  tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER messages_ai AFTER INSERT ON messages BEGIN
  INSERT INTO messages_fts(rowid, content, reasoning) VALUES (new.id, new.content, new.reasoning); END;
CREATE TRIGGER messages_ad AFTER DELETE ON messages BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, content, reasoning) VALUES ('delete', old.id, old.content, old.reasoning); END;
CREATE TRIGGER messages_au AFTER UPDATE ON messages BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, content, reasoning) VALUES ('delete', old.id, old.content, old.reasoning);
  INSERT INTO messages_fts(rowid, content, reasoning) VALUES (new.id, new.content, new.reasoning); END;
"#, r#"
CREATE TABLE artifacts(
  id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE, kind TEXT NOT NULL, version INTEGER NOT NULL,
  content TEXT NOT NULL, created_at INTEGER NOT NULL);
CREATE INDEX art_conv ON artifacts(conversation_id, id);
CREATE INDEX art_msg ON artifacts(message_id);
"#];

pub fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or_default()
}

pub struct Store {
    conn: Mutex<Connection>,
}

/// What the chat handler records when a request ends, whatever way it ends.
pub struct RequestRecord<'a> {
    pub id: &'a str,
    pub started_at: i64,
    pub conversation_id: i64,
    pub model: &'a str,
    pub status: &'a str,
    pub ttft_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub prompt_tokens: u64,
    pub cached_tokens: Option<u64>,
    pub output_tokens: u64,
    pub input_json: &'a str,
    pub output_text: &'a str,
    pub error: Option<&'a str>,
}

impl Store {
    pub fn open(path: &str) -> Result<Self> {
        let mut conn = Connection::open(path)?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=3000;")?;
        // Conversations and request logs are this user's alone: the database and its journal files
        // are readable by nobody else. Best effort: a file system without modes keeps its own.
        if path != ":memory:" {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                for file in [path.to_owned(), format!("{path}-wal"), format!("{path}-shm")] {
                    let _ = std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600));
                }
            }
        }
        let version: usize = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        for (index, sql) in MIGRATIONS.iter().enumerate().skip(version) {
            let tx = conn.transaction()?;
            tx.execute_batch(sql)?;
            tx.execute_batch(&format!("PRAGMA user_version = {}", index + 1))?;
            tx.commit()?;
        }
        Ok(Self { conn: Mutex::new(conn) })
    }

    fn db(&self) -> MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn create_conversation(&self, title: &str, model: &str) -> Result<i64> {
        let now = now_ms();
        let db = self.db();
        db.execute("INSERT INTO conversations(title, model, created_at, updated_at) VALUES (?1, ?2, ?3, ?3)", params![title, model, now])?;
        Ok(db.last_insert_rowid())
    }

    pub fn conversation_exists(&self, id: i64) -> Result<bool> {
        Ok(self.db().query_row("SELECT 1 FROM conversations WHERE id=?1", [id], |_| Ok(())).optional()?.is_some())
    }

    pub fn conversation(&self, id: i64) -> Result<Option<Value>> {
        self.db()
            .query_row("SELECT id, title, model, pinned, system_prompt, updated_at FROM conversations WHERE id=?1", [id], |r| {
                Ok(json!({ "id": r.get::<_, i64>(0)?, "title": r.get::<_, String>(1)?, "model": r.get::<_, String>(2)?,
                           "pinned": r.get::<_, i64>(3)? != 0, "system_prompt": r.get::<_, String>(4)?, "updated_at": r.get::<_, i64>(5)? }))
            })
            .optional()
    }

    /// **One conversation's own figures**, from the numbers stored with each of its answers: the
    /// last turn's (`last`), and over every measured turn the tokens in and out and the rates
    /// (generation: tokens after the first over decode time; prompt: prompt tokens over time to
    /// first token). `context_tokens` is the last turn's prompt plus its output, the engine's own
    /// count of what the conversation holds. `None` for a conversation that does not exist.
    pub fn conversation_stats(&self, id: i64) -> Result<Option<Value>> {
        if self.conversation(id)?.is_none() {
            return Ok(None);
        }
        let db = self.db();
        let mut stmt = db.prepare("SELECT id, stats_json, status, created_at, request_id FROM messages WHERE conversation_id=?1 AND role='assistant' AND stats_json IS NOT NULL ORDER BY id")?;
        let rows = stmt
            .query_map([id], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, i64>(3)?, r.get::<_, Option<String>>(4)?)))?
            .collect::<Result<Vec<_>>>()?;
        let (mut turns, mut prompt, mut output, mut cached) = (0u64, 0u64, 0u64, 0u64);
        let (mut decode_tokens, mut decode_s, mut prefill_tokens, mut prefill_s) = (0u64, 0f64, 0u64, 0f64);
        let mut last = Value::Null;
        for (message_id, text, status, created_at, request_id) in rows {
            let Ok(stats) = serde_json::from_str::<Value>(&text) else { continue };
            turns += 1;
            let out = stats["output_tokens"].as_u64().unwrap_or(0);
            let ttft_ms = stats["ttft_ms"].as_f64().unwrap_or(0.0);
            // Answers stored before `decode_ms` was kept carry their rate; their time follows from it.
            let decode_ms = stats["decode_ms"].as_f64().or_else(|| stats["decode_tps"].as_f64().filter(|&t| t > 0.0 && out > 1).map(|t| (out - 1) as f64 / t * 1000.0)).unwrap_or(0.0);
            output += out;
            if let Some(p) = stats["prompt_tokens"].as_u64() {
                prompt += p;
                if ttft_ms > 0.0 && p > 0 {
                    prefill_tokens += p;
                    prefill_s += ttft_ms / 1000.0;
                }
            }
            cached += stats["cached_tokens"].as_u64().unwrap_or(0);
            if decode_ms > 0.0 && out > 1 {
                decode_tokens += out - 1;
                decode_s += decode_ms / 1000.0;
            }
            let mut turn = stats;
            turn["decode_ms"] = json!(decode_ms);
            turn["message_id"] = json!(message_id);
            turn["status"] = json!(status);
            turn["created_at"] = json!(created_at);
            // The turn's UI request id: a page that still sees the same turn live counts it once.
            turn["request_id"] = json!(request_id);
            last = turn;
        }
        let rate = |tokens: u64, seconds: f64| (seconds > 0.0).then(|| tokens as f64 / seconds);
        let context = last["prompt_tokens"].as_u64().map(|p| p + last["output_tokens"].as_u64().unwrap_or(0));
        Ok(Some(json!({
            "conversation_id": id, "turns": turns, "prompt_tokens": prompt, "output_tokens": output, "cached_tokens": cached,
            "decode_tps": rate(decode_tokens, decode_s), "prefill_tps": rate(prefill_tokens, prefill_s),
            "context_tokens": context, "last": last,
        })))
    }

    pub fn list_conversations(&self) -> Result<Vec<Value>> {
        let db = self.db();
        let mut stmt = db.prepare(
            "SELECT c.id, c.title, c.model, c.pinned, c.updated_at, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id=c.id)
             FROM conversations c ORDER BY c.pinned DESC, c.updated_at DESC, c.id DESC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(json!({ "id": r.get::<_, i64>(0)?, "title": r.get::<_, String>(1)?, "model": r.get::<_, String>(2)?,
                       "pinned": r.get::<_, i64>(3)? != 0, "updated_at": r.get::<_, i64>(4)?, "messages": r.get::<_, i64>(5)? }))
        })?;
        rows.collect()
    }

    pub fn update_conversation(&self, id: i64, title: Option<&str>, pinned: Option<bool>) -> Result<bool> {
        let db = self.db();
        let mut changed = 0;
        if let Some(title) = title {
            changed += db.execute("UPDATE conversations SET title=?2 WHERE id=?1", params![id, title])?;
        }
        if let Some(pinned) = pinned {
            changed += db.execute("UPDATE conversations SET pinned=?2 WHERE id=?1", params![id, pinned as i64])?;
        }
        Ok(changed > 0)
    }

    pub fn delete_conversation(&self, id: i64) -> Result<bool> {
        Ok(self.db().execute("DELETE FROM conversations WHERE id=?1", [id])? > 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_message(&self, conversation_id: i64, role: &str, content: &str, reasoning: &str, status: &str, request_id: Option<&str>, stats: Option<&Value>) -> Result<i64> {
        let now = now_ms();
        let db = self.db();
        db.execute(
            "INSERT INTO messages(conversation_id, role, content, reasoning, status, request_id, stats_json, created_at) VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![conversation_id, role, content, reasoning, status, request_id, stats.map(Value::to_string), now],
        )?;
        let id = db.last_insert_rowid();
        db.execute("UPDATE conversations SET updated_at=?2 WHERE id=?1", params![conversation_id, now])?;
        Ok(id)
    }

    /// Stores a previewable result; its version counts up per conversation and kind.
    pub fn add_artifact(&self, conversation_id: i64, message_id: i64, kind: &str, content: &str) -> Result<Value> {
        let db = self.db();
        let version: i64 = db.query_row("SELECT COALESCE(MAX(version), 0) + 1 FROM artifacts WHERE conversation_id=?1 AND kind=?2", params![conversation_id, kind], |r| r.get(0))?;
        db.execute("INSERT INTO artifacts(conversation_id, message_id, kind, version, content, created_at) VALUES (?1,?2,?3,?4,?5,?6)", params![conversation_id, message_id, kind, version, content, now_ms()])?;
        Ok(json!({ "id": db.last_insert_rowid(), "kind": kind, "version": version, "message_id": message_id }))
    }

    /// `(kind, content)` of one artifact.
    pub fn artifact(&self, id: i64) -> Result<Option<(String, String)>> {
        self.db().query_row("SELECT kind, content FROM artifacts WHERE id=?1", [id], |r| Ok((r.get(0)?, r.get(1)?))).optional()
    }

    /// Every artifact of a conversation, oldest first, with its content (for versions and diffs).
    pub fn conversation_artifacts(&self, conversation_id: i64) -> Result<Vec<Value>> {
        let db = self.db();
        let mut stmt = db.prepare("SELECT id, message_id, kind, version, content FROM artifacts WHERE conversation_id=?1 ORDER BY id")?;
        let rows = stmt.query_map([conversation_id], |r| Ok(json!({ "id": r.get::<_, i64>(0)?, "message_id": r.get::<_, i64>(1)?, "kind": r.get::<_, String>(2)?, "version": r.get::<_, i64>(3)?, "content": r.get::<_, String>(4)? })))?;
        rows.collect()
    }

    /// The last `limit` messages with id below `before`, oldest first.
    pub fn messages(&self, conversation_id: i64, before: Option<i64>, limit: i64) -> Result<Vec<Value>> {
        let db = self.db();
        let mut stmt = db.prepare(
            "SELECT id, role, content, reasoning, status, request_id, stats_json, created_at FROM messages
             WHERE conversation_id=?1 AND id < ?2 ORDER BY id DESC LIMIT ?3",
        )?;
        let rows = stmt.query_map(params![conversation_id, before.unwrap_or(i64::MAX), limit], |r| {
            let stats: Option<String> = r.get(6)?;
            Ok(json!({ "id": r.get::<_, i64>(0)?, "role": r.get::<_, String>(1)?, "content": r.get::<_, String>(2)?,
                       "reasoning": r.get::<_, String>(3)?, "status": r.get::<_, String>(4)?, "request_id": r.get::<_, Option<String>>(5)?,
                       "stats": stats.and_then(|s| serde_json::from_str::<Value>(&s).ok()), "created_at": r.get::<_, i64>(7)? }))
        })?;
        let mut all = rows.collect::<Result<Vec<_>>>()?;
        all.reverse();
        let mut stmt = db.prepare("SELECT id, kind, version FROM artifacts WHERE message_id=?1 ORDER BY id")?;
        for message in &mut all {
            let id = message["id"].as_i64().unwrap_or(0);
            let list = stmt.query_map([id], |r| Ok(json!({ "id": r.get::<_, i64>(0)?, "kind": r.get::<_, String>(1)?, "version": r.get::<_, i64>(2)? })))?.collect::<Result<Vec<_>>>()?;
            message["artifacts"] = json!(list);
        }
        Ok(all)
    }

    /// Full-text search. Matches are wrapped in U+0001 … U+0002 so the browser can escape the text
    /// first and highlight second, instead of trusting markup from a database.
    pub fn search(&self, query: &str, limit: i64) -> Result<Value> {
        let Some(fts) = fts_query(query) else { return Ok(json!({ "conversations": [], "messages": [] })) };
        let db = self.db();
        let like = format!("%{}%", query.replace('%', "\\%").replace('_', "\\_"));
        let mut stmt = db.prepare("SELECT id, title, model, updated_at FROM conversations WHERE title LIKE ?1 ESCAPE '\\' ORDER BY updated_at DESC LIMIT ?2")?;
        let conversations = stmt
            .query_map(params![like, limit], |r| Ok(json!({ "id": r.get::<_, i64>(0)?, "title": r.get::<_, String>(1)?, "model": r.get::<_, String>(2)?, "updated_at": r.get::<_, i64>(3)? })))?
            .collect::<Result<Vec<_>>>()?;
        let mut stmt = db.prepare(
            "SELECT m.id, m.conversation_id, c.title, m.role, snippet(messages_fts, -1, char(1), char(2), '…', 14), m.created_at
             FROM messages_fts JOIN messages m ON m.id = messages_fts.rowid JOIN conversations c ON c.id = m.conversation_id
             WHERE messages_fts MATCH ?1 ORDER BY rank LIMIT ?2",
        )?;
        let messages = stmt
            .query_map(params![fts, limit], |r| {
                Ok(json!({ "id": r.get::<_, i64>(0)?, "conversation_id": r.get::<_, i64>(1)?, "title": r.get::<_, String>(2)?,
                           "role": r.get::<_, String>(3)?, "snippet": r.get::<_, String>(4)?, "created_at": r.get::<_, i64>(5)? }))
            })?
            .collect::<Result<Vec<_>>>()?;
        Ok(json!({ "conversations": conversations, "messages": messages }))
    }

    pub fn record_request(&self, r: &RequestRecord) -> Result<()> {
        self.db().execute(
            "INSERT OR REPLACE INTO requests(id, started_at, conversation_id, model, status, ttft_ms, decode_ms, total_ms, prompt_tokens, cached_tokens, output_tokens, input_json, output_text, error)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
            params![r.id, r.started_at, r.conversation_id, r.model, r.status, r.ttft_ms, r.decode_ms, r.total_ms, r.prompt_tokens as i64,
                    r.cached_tokens.map(|c| c as i64), r.output_tokens as i64, r.input_json, r.output_text, r.error],
        )?;
        // Keep the log bounded: the newest 500 requests.
        self.db().execute("DELETE FROM requests WHERE id NOT IN (SELECT id FROM requests ORDER BY started_at DESC LIMIT 500)", [])?;
        Ok(())
    }

    pub fn list_requests(&self, limit: i64) -> Result<Vec<Value>> {
        let db = self.db();
        let mut stmt = db.prepare(
            "SELECT id, started_at, conversation_id, model, status, ttft_ms, decode_ms, total_ms, prompt_tokens, cached_tokens, output_tokens, error
             FROM requests ORDER BY started_at DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map([limit], request_row)?;
        rows.collect()
    }

    pub fn request(&self, id: &str) -> Result<Option<Value>> {
        let db = self.db();
        db.query_row(
            "SELECT id, started_at, conversation_id, model, status, ttft_ms, decode_ms, total_ms, prompt_tokens, cached_tokens, output_tokens, error, input_json, output_text
             FROM requests WHERE id=?1",
            [id],
            |r| {
                let mut row = request_row(r)?;
                row["input"] = r.get::<_, Option<String>>(12)?.and_then(|s| serde_json::from_str::<Value>(&s).ok()).unwrap_or(Value::Null);
                row["output"] = json!(r.get::<_, Option<String>>(13)?);
                Ok(row)
            },
        )
        .optional()
    }

    /// Deletes every conversation, message, artifact and logged request. Settings are kept.
    pub fn clear_history(&self) -> Result<()> {
        let db = self.db();
        db.execute_batch("DELETE FROM conversations; DELETE FROM requests; INSERT INTO messages_fts(messages_fts) VALUES ('rebuild');")?;
        Ok(())
    }

    pub fn setting(&self, key: &str) -> Result<Option<String>> {
        self.db().query_row("SELECT value FROM settings WHERE key=?1", [key], |r| r.get(0)).optional()
    }

    pub fn set_setting(&self, key: &str, value: &str) -> Result<()> {
        self.db().execute("INSERT INTO settings(key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value", params![key, value])?;
        Ok(())
    }

    pub fn settings(&self) -> Result<Value> {
        let db = self.db();
        let mut stmt = db.prepare("SELECT key, value FROM settings")?;
        let mut map = serde_json::Map::new();
        for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (key, value) = row?;
            map.insert(key, serde_json::from_str(&value).unwrap_or(Value::String(value)));
        }
        Ok(Value::Object(map))
    }
}

fn request_row(r: &rusqlite::Row) -> Result<Value> {
    Ok(json!({ "id": r.get::<_, String>(0)?, "started_at": r.get::<_, i64>(1)?, "conversation_id": r.get::<_, Option<i64>>(2)?,
               "model": r.get::<_, String>(3)?, "status": r.get::<_, String>(4)?, "ttft_ms": r.get::<_, Option<f64>>(5)?,
               "decode_ms": r.get::<_, Option<f64>>(6)?, "total_ms": r.get::<_, Option<f64>>(7)?, "prompt_tokens": r.get::<_, Option<i64>>(8)?,
               "cached_tokens": r.get::<_, Option<i64>>(9)?, "output_tokens": r.get::<_, Option<i64>>(10)?, "error": r.get::<_, Option<String>>(11)? }))
}

/// Turns what a person typed into an FTS5 query that cannot be a syntax error: every word is a
/// quoted phrase and the last one is a prefix, so "gguf pars" finds "parser GGUF" while typing.
pub fn fts_query(input: &str) -> Option<String> {
    let words: Vec<String> = input.split_whitespace().map(|w| w.replace('"', "")).filter(|w| !w.is_empty()).collect();
    let last = words.len().checked_sub(1)?;
    Some(words.iter().enumerate().map(|(i, w)| if i == last { format!("\"{w}\"*") } else { format!("\"{w}\"") }).collect::<Vec<_>>().join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> Store {
        Store::open(":memory:").unwrap()
    }

    #[test]
    fn search_folds_diacritics_and_matches_the_last_word_by_prefix() {
        let s = store();
        let c = s.create_conversation("Café notes", "m").unwrap();
        s.add_message(c, "user", "Describe the GGUF parser in the Rust café", "", "ok", None, None).unwrap();
        let hit = |q: &str| s.search(q, 10).unwrap()["messages"].as_array().unwrap().len();
        assert_eq!(hit("espresso"), 0, "body has no such word");
        assert_eq!(hit("cafe"), 1, "diacritics folded");
        assert_eq!(hit("gguf pars"), 1, "last word is a prefix");
        assert_eq!(s.search("cafe", 10).unwrap()["conversations"].as_array().unwrap().len(), 0, "LIKE does not fold; the title list is a plain substring match");
        assert_eq!(s.search("Café", 10).unwrap()["conversations"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn hostile_query_text_is_never_a_syntax_error() {
        let s = store();
        for q in ["\"", "AND OR NOT", "a*b", "(", "NEAR(", "col:x", "'; DROP TABLE messages;--"] {
            assert!(s.search(q, 5).is_ok(), "query {q:?} must not error");
        }
    }

    #[test]
    fn deleting_a_conversation_removes_its_messages_from_the_index() {
        let s = store();
        let c = s.create_conversation("t", "m").unwrap();
        s.add_message(c, "user", "uniqueword", "", "ok", None, None).unwrap();
        assert_eq!(s.search("uniqueword", 5).unwrap()["messages"].as_array().unwrap().len(), 1);
        assert!(s.delete_conversation(c).unwrap());
        assert_eq!(s.search("uniqueword", 5).unwrap()["messages"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn messages_page_backwards_in_order() {
        let s = store();
        let c = s.create_conversation("t", "m").unwrap();
        let ids: Vec<i64> = (0..5).map(|i| s.add_message(c, "user", &format!("m{i}"), "", "ok", None, None).unwrap()).collect();
        let page = s.messages(c, Some(ids[4]), 2).unwrap();
        let texts: Vec<_> = page.iter().map(|m| m["content"].as_str().unwrap().to_owned()).collect();
        assert_eq!(texts, ["m2", "m3"]);
    }

    #[test]
    fn pinned_conversations_come_first_and_migrations_are_idempotent() {
        let dir = std::env::temp_dir().join(format!("tenta-ui-test-{}.db", now_ms()));
        let path = dir.to_str().unwrap();
        {
            let s = Store::open(path).unwrap();
            let a = s.create_conversation("a", "m").unwrap();
            let _b = s.create_conversation("b", "m").unwrap();
            s.update_conversation(a, None, Some(true)).unwrap();
        }
        let s = Store::open(path).unwrap(); // second open runs no migration and loses nothing
        let titles: Vec<_> = s.list_conversations().unwrap().iter().map(|c| c["title"].as_str().unwrap().to_owned()).collect();
        assert_eq!(titles, ["a", "b"]);
        for ext in ["", "-wal", "-shm"] {
            std::fs::remove_file(format!("{path}{ext}")).ok();
        }
    }

    #[test]
    fn artifacts_version_per_conversation_and_follow_their_message() {
        let s = store();
        let c = s.create_conversation("t", "m").unwrap();
        let m1 = s.add_message(c, "assistant", "a", "", "ok", None, None).unwrap();
        let m2 = s.add_message(c, "assistant", "b", "", "ok", None, None).unwrap();
        let a1 = s.add_artifact(c, m1, "html", "<h1>one</h1>").unwrap();
        let a2 = s.add_artifact(c, m2, "html", "<h1>two</h1>").unwrap();
        assert_eq!((a1["version"].as_i64(), a2["version"].as_i64()), (Some(1), Some(2)));
        let msgs = s.messages(c, None, 10).unwrap();
        assert_eq!(msgs[1]["artifacts"][0]["version"], 2);
        assert_eq!(s.artifact(a1["id"].as_i64().unwrap()).unwrap().unwrap().1, "<h1>one</h1>");
        assert_eq!(s.conversation_artifacts(c).unwrap().len(), 2);
        s.delete_conversation(c).unwrap();
        assert!(s.artifact(a1["id"].as_i64().unwrap()).unwrap().is_none(), "artifacts go with their conversation");
    }

    #[test]
    fn a_conversations_figures_are_its_own_answers_and_nothing_else() {
        let s = store();
        let a = s.create_conversation("a", "m").unwrap();
        let b = s.create_conversation("b", "m").unwrap();
        s.add_message(a, "user", "q1", "", "ok", None, None).unwrap();
        s.add_message(a, "assistant", "r1", "", "ok", Some("req_1"), Some(&json!({ "prompt_tokens": 100, "output_tokens": 21, "ttft_ms": 50.0, "decode_ms": 1000.0, "decode_tps": 20.0, "cached_tokens": 0 }))).unwrap();
        s.add_message(a, "user", "q2", "", "ok", None, None).unwrap();
        // stored before decode_ms was kept: 11 tokens at 5 t/s is 2 s after the first
        s.add_message(a, "assistant", "r2", "", "ok", Some("req_2"), Some(&json!({ "prompt_tokens": 300, "output_tokens": 11, "ttft_ms": 150.0, "decode_tps": 5.0, "cached_tokens": 120 }))).unwrap();
        s.add_message(b, "assistant", "x", "", "ok", Some("req_3"), Some(&json!({ "prompt_tokens": 9999, "output_tokens": 999, "ttft_ms": 1.0, "decode_ms": 1.0 }))).unwrap();
        let st = s.conversation_stats(a).unwrap().unwrap();
        assert_eq!((st["turns"].as_u64(), st["prompt_tokens"].as_u64(), st["output_tokens"].as_u64(), st["cached_tokens"].as_u64()), (Some(2), Some(400), Some(32), Some(120)));
        assert_eq!(st["decode_tps"].as_f64(), Some(30.0 / 3.0), "(20 + 10) tokens after the first over 1 s + 2 s");
        assert_eq!(st["prefill_tps"].as_f64(), Some(400.0 / 0.2));
        assert_eq!(st["context_tokens"].as_u64(), Some(311), "the last turn's prompt and output");
        assert_eq!((st["last"]["decode_ms"].as_f64(), st["last"]["status"].as_str(), st["last"]["request_id"].as_str()), (Some(2000.0), Some("ok"), Some("req_2")));
        let empty = s.create_conversation("c", "m").unwrap();
        let st = s.conversation_stats(empty).unwrap().unwrap();
        assert_eq!((st["turns"].as_u64(), st["decode_tps"].is_null(), st["last"].is_null()), (Some(0), true, true));
        assert!(s.conversation_stats(9999).unwrap().is_none());
    }

    #[test]
    fn clearing_history_removes_content_but_keeps_settings() {
        let s = store();
        let c = s.create_conversation("t", "m").unwrap();
        s.add_message(c, "user", "secretword", "", "ok", None, None).unwrap();
        s.set_setting("k", "1").unwrap();
        s.clear_history().unwrap();
        assert!(s.list_conversations().unwrap().is_empty());
        assert_eq!(s.search("secretword", 5).unwrap()["messages"].as_array().unwrap().len(), 0);
        assert_eq!(s.setting("k").unwrap().as_deref(), Some("1"));
    }

    #[test]
    fn the_request_log_is_bounded() {
        let s = store();
        for i in 0..520 {
            s.record_request(&RequestRecord { id: &format!("r{i}"), started_at: i, conversation_id: 0, model: "m", status: "ok", ttft_ms: 1.0, decode_ms: 1.0, total_ms: 2.0,
                prompt_tokens: 1, cached_tokens: None, output_tokens: 1, input_json: "{}", output_text: "x", error: None }).unwrap();
        }
        assert_eq!(s.list_requests(1000).unwrap().len(), 500);
    }
}
