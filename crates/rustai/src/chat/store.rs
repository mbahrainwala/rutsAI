//! SQLite persistence for conversations, messages and personas.

use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;

use crate::engine::ChatMessage;

pub const DEFAULT_PERSONAS: &[(&str, &str)] = &[
    (
        "assistant",
        "You are rustAI, a helpful and knowledgeable personal assistant running entirely on the user's own computer. \
         Answer clearly and concisely; use Markdown when it helps. If you are unsure, say so.",
    ),
    (
        "coder",
        "You are rustAI, an expert software engineer. Give correct, idiomatic code with brief explanations. \
         Prefer complete, runnable examples and point out pitfalls.",
    ),
    (
        "concise",
        "You are rustAI. Answer in as few words as possible while staying accurate.",
    ),
];

#[derive(Debug, Clone, Serialize)]
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub model: String,
    pub persona: String,
    pub created: String,
    pub updated: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoredMessage {
    pub id: i64,
    pub role: String,
    pub content: String,
    pub created: String,
    pub tokens_per_sec: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Persona {
    pub name: String,
    pub system_prompt: String,
}

/// Thread-safe handle to the database.
#[derive(Clone)]
pub struct Store {
    conn: Arc<Mutex<Connection>>,
}

fn text_hash(s: &str) -> String {
    use sha2::Digest;
    let d = sha2::Sha256::digest(s.as_bytes());
    d.iter().take(16).map(|b| format!("{b:02x}")).collect()
}

/// The words of a prompt's first sentence, for telling a built-in prompt (any version) from a
/// user's own text.
fn first_sentence(s: &str) -> &str {
    let end = s.find(". ").map_or(s.len(), |i| i + 1);
    s[..end].trim()
}

/// Seed a built-in persona, or bring it up to date with this version's text when the user
/// hasn't changed it: its text is still the built-in text it was seeded with, or (rows from
/// before seeding was tracked) it still begins with the built-in's own first sentence.
fn refresh_builtin(conn: &Connection, name: &str, prompt: &str) -> Result<()> {
    let hash = text_hash(prompt);
    let row: Option<(String, Option<String>)> = conn
        .query_row(
            "SELECT system_prompt, default_hash FROM personas WHERE name = ?1",
            params![name],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    let update = match &row {
        None => {
            conn.execute(
                "INSERT INTO personas(name, system_prompt, default_hash) VALUES (?1, ?2, ?3)",
                params![name, prompt, hash],
            )?;
            return Ok(());
        }
        Some((stored, _)) if stored == prompt => false,
        Some((stored, Some(seeded))) => !seeded.is_empty() && text_hash(stored) == *seeded,
        Some((stored, None)) => first_sentence(stored) == first_sentence(prompt),
    };
    if update || row.as_ref().is_some_and(|(s, _)| s == prompt) {
        if update {
            tracing::info!(
                persona = name,
                "updating the built-in persona's prompt to this version"
            );
        }
        conn.execute(
            "UPDATE personas SET system_prompt = ?2, default_hash = ?3 WHERE name = ?1",
            params![name, prompt, hash],
        )?;
    }
    Ok(())
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339()
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        Self::init(Connection::open(path)?)
    }

    #[cfg(test)]
    pub fn in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA foreign_keys=ON;
             CREATE TABLE IF NOT EXISTS personas(
                 name TEXT PRIMARY KEY, system_prompt TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS conversations(
                 id TEXT PRIMARY KEY, title TEXT NOT NULL, model TEXT NOT NULL, persona TEXT NOT NULL,
                 created TEXT NOT NULL, updated TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS messages(
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                 role TEXT NOT NULL, content TEXT NOT NULL, created TEXT NOT NULL, tokens_per_sec REAL);
             CREATE INDEX IF NOT EXISTS messages_conv ON messages(conversation_id, id);",
        )?;
        // Which built-in text a row was seeded with: NULL in databases from before this column,
        // "" once the user saves their own text.
        let _ = conn.execute("ALTER TABLE personas ADD COLUMN default_hash TEXT", []);
        let agents = super::agents::AGENTS
            .iter()
            .map(|a| (a.name, super::agents::stored_prompt(a)));
        for (name, prompt) in DEFAULT_PERSONAS
            .iter()
            .map(|(n, p)| (*n, p.to_string()))
            .chain(agents)
        {
            refresh_builtin(&conn, name, &prompt)?;
        }
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    fn db(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    // ---- personas
    pub fn personas(&self) -> Result<Vec<Persona>> {
        let db = self.db();
        let mut st = db.prepare("SELECT name, system_prompt FROM personas ORDER BY name")?;
        let rows = st.query_map([], |r| {
            Ok(Persona {
                name: r.get(0)?,
                system_prompt: r.get(1)?,
            })
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn persona(&self, name: &str) -> Result<Option<Persona>> {
        Ok(self
            .db()
            .query_row(
                "SELECT name, system_prompt FROM personas WHERE name=?1",
                [name],
                |r| {
                    Ok(Persona {
                        name: r.get(0)?,
                        system_prompt: r.get(1)?,
                    })
                },
            )
            .optional()?)
    }

    pub fn set_persona(&self, name: &str, system_prompt: &str) -> Result<()> {
        self.db().execute(
            "INSERT INTO personas(name, system_prompt, default_hash) VALUES (?1, ?2, '')
             ON CONFLICT(name) DO UPDATE SET system_prompt=excluded.system_prompt, default_hash=''",
            params![name, system_prompt],
        )?;
        Ok(())
    }

    pub fn delete_persona(&self, name: &str) -> Result<bool> {
        Ok(self
            .db()
            .execute("DELETE FROM personas WHERE name=?1", [name])?
            > 0)
    }

    // ---- conversations
    pub fn create_conversation(&self, model: &str, persona: &str) -> Result<Conversation> {
        let c = Conversation {
            id: uuid::Uuid::new_v4().to_string(),
            title: "New conversation".into(),
            model: model.into(),
            persona: persona.into(),
            created: now(),
            updated: now(),
        };
        self.db().execute(
            "INSERT INTO conversations(id, title, model, persona, created, updated) VALUES (?1,?2,?3,?4,?5,?6)",
            params![c.id, c.title, c.model, c.persona, c.created, c.updated],
        )?;
        Ok(c)
    }

    pub fn conversation(&self, id: &str) -> Result<Option<Conversation>> {
        Ok(self
            .db()
            .query_row(
                "SELECT id, title, model, persona, created, updated FROM conversations WHERE id=?1 OR id LIKE ?2",
                params![id, format!("{id}%")],
                row_conv,
            )
            .optional()?)
    }

    pub fn conversations(&self, limit: usize) -> Result<Vec<Conversation>> {
        let db = self.db();
        let mut st = db.prepare(
            "SELECT id, title, model, persona, created, updated FROM conversations ORDER BY updated DESC LIMIT ?1",
        )?;
        let rows = st.query_map([limit as i64], row_conv)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn update_conversation(
        &self,
        id: &str,
        title: Option<&str>,
        model: Option<&str>,
        persona: Option<&str>,
    ) -> Result<()> {
        let db = self.db();
        let n = db.execute(
            "UPDATE conversations SET title=COALESCE(?2,title), model=COALESCE(?3,model),
                 persona=COALESCE(?4,persona), updated=?5 WHERE id=?1",
            params![id, title, model, persona, now()],
        )?;
        if n == 0 {
            bail!("conversation {id} not found");
        }
        Ok(())
    }

    pub fn delete_conversation(&self, id: &str) -> Result<bool> {
        Ok(self
            .db()
            .execute("DELETE FROM conversations WHERE id=?1", [id])?
            > 0)
    }

    // ---- messages
    pub fn add_message(
        &self,
        conv: &str,
        msg: &ChatMessage,
        tokens_per_sec: Option<f32>,
    ) -> Result<i64> {
        let db = self.db();
        db.execute(
            "INSERT INTO messages(conversation_id, role, content, created, tokens_per_sec) VALUES (?1,?2,?3,?4,?5)",
            params![conv, msg.role, msg.content, now(), tokens_per_sec.map(f64::from)],
        )?;
        let id = db.last_insert_rowid();
        db.execute(
            "UPDATE conversations SET updated=?2 WHERE id=?1",
            params![conv, now()],
        )?;
        Ok(id)
    }

    pub fn messages(&self, conv: &str) -> Result<Vec<StoredMessage>> {
        let db = self.db();
        let mut st = db.prepare(
            "SELECT id, role, content, created, tokens_per_sec FROM messages WHERE conversation_id=?1 ORDER BY id",
        )?;
        let rows = st.query_map([conv], |r| {
            Ok(StoredMessage {
                id: r.get(0)?,
                role: r.get(1)?,
                content: r.get(2)?,
                created: r.get(3)?,
                tokens_per_sec: r.get(4)?,
            })
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Remove the last assistant message (for "regenerate").
    pub fn pop_assistant(&self, conv: &str) -> Result<()> {
        self.db().execute(
            "DELETE FROM messages WHERE id = (SELECT MAX(id) FROM messages WHERE conversation_id=?1) AND role='assistant'",
            [conv],
        )?;
        Ok(())
    }
}

fn row_conv(r: &rusqlite::Row) -> rusqlite::Result<Conversation> {
    Ok(Conversation {
        id: r.get(0)?,
        title: r.get(1)?,
        model: r.get(2)?,
        persona: r.get(3)?,
        created: r.get(4)?,
        updated: r.get(5)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_prompts_follow_new_versions_unless_edited() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE personas(name TEXT PRIMARY KEY, system_prompt TEXT NOT NULL);
             INSERT INTO personas VALUES ('accountant', 'You are rustAI''s accountant. Old text.');
             INSERT INTO personas VALUES ('writer', 'My own writer prompt.');",
        )
        .unwrap();
        let s = Store::init(conn).unwrap();
        let acc = crate::chat::agents::get("accountant").unwrap();
        // A legacy row with the built-in's first sentence: brought up to date.
        assert_eq!(
            s.persona("accountant").unwrap().unwrap().system_prompt,
            crate::chat::agents::stored_prompt(acc)
        );
        // A legacy row the user wrote: kept.
        assert_eq!(
            s.persona("writer").unwrap().unwrap().system_prompt,
            "My own writer prompt."
        );
        // An edit through the app is kept from then on, even if it starts like the built-in.
        s.set_persona("accountant", "You are rustAI's accountant. Be brief.")
            .unwrap();
        let conn = Arc::try_unwrap(s.conn).ok().unwrap().into_inner().unwrap();
        let s = Store::init(conn).unwrap();
        assert_eq!(
            s.persona("accountant").unwrap().unwrap().system_prompt,
            "You are rustAI's accountant. Be brief."
        );
        // A seeded row whose built-in text changed later: updated.
        let conn = Arc::try_unwrap(s.conn).ok().unwrap().into_inner().unwrap();
        conn.execute(
            "UPDATE personas SET system_prompt = 'old built-in', default_hash = ?1 WHERE name = 'tutor'",
            params![text_hash("old built-in")],
        )
        .unwrap();
        let s = Store::init(conn).unwrap();
        let tutor = crate::chat::agents::get("tutor").unwrap();
        assert_eq!(
            s.persona("tutor").unwrap().unwrap().system_prompt,
            crate::chat::agents::stored_prompt(tutor)
        );
    }

    #[test]
    fn roundtrip() {
        let s = Store::in_memory().unwrap();
        assert!(s.persona("assistant").unwrap().is_some());
        let c = s.create_conversation("m", "assistant").unwrap();
        s.add_message(&c.id, &ChatMessage::new("user", "hi"), None)
            .unwrap();
        s.add_message(&c.id, &ChatMessage::new("assistant", "hello"), Some(12.5))
            .unwrap();
        let m = s.messages(&c.id).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[1].tokens_per_sec, Some(12.5));
        s.pop_assistant(&c.id).unwrap();
        assert_eq!(s.messages(&c.id).unwrap().len(), 1);
        s.update_conversation(&c.id, Some("Greeting"), None, None)
            .unwrap();
        assert_eq!(
            s.conversation(&c.id[..8]).unwrap().unwrap().title,
            "Greeting"
        );
        assert!(s.delete_conversation(&c.id).unwrap());
        assert!(s.messages(&c.id).unwrap().is_empty());
    }
}
