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
        let agents = super::agents::AGENTS
            .iter()
            .map(|a| (a.name, super::agents::stored_prompt(a)));
        for (name, prompt) in DEFAULT_PERSONAS
            .iter()
            .map(|(n, p)| (*n, p.to_string()))
            .chain(agents)
        {
            conn.execute(
                "INSERT OR IGNORE INTO personas(name, system_prompt) VALUES (?1, ?2)",
                params![name, prompt],
            )?;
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
            "INSERT INTO personas(name, system_prompt) VALUES (?1, ?2)
             ON CONFLICT(name) DO UPDATE SET system_prompt=excluded.system_prompt",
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
