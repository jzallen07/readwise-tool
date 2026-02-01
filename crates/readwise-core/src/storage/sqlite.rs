//! SQLite storage backend for highlights.
//!
//! Provides read access to the Python CLI's SQLite database.

use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension, Result as SqlResult};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Error, Debug)]
pub enum DatabaseError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("Database not found: {0}")]
    NotFound(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

/// A book/source in Readwise.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Book {
    pub id: i64,
    pub title: String,
    pub author: Option<String>,
    pub category: String,
    pub source: Option<String>,
    pub cover_image_url: Option<String>,
    pub source_url: Option<String>,
    pub num_highlights: i32,
    pub last_highlight_at: Option<String>,
}

/// A highlight with its associated book info.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HighlightWithBook {
    pub id: i64,
    pub text: String,
    pub note: Option<String>,
    pub location: Option<i32>,
    pub location_type: Option<String>,
    pub url: Option<String>,
    pub color: Option<String>,
    pub highlighted_at: Option<String>,
    pub updated_at: Option<String>,
    pub tags: Vec<String>,
    // Book info
    pub book_id: i64,
    pub book_title: String,
    pub book_author: Option<String>,
    pub category: String,
}

/// Sync state tracking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncState {
    pub last_sync_at: Option<String>,
    pub book_ids_hash: Option<String>,
}

/// Database connection for reading highlights.
pub struct Database {
    conn: Connection,
    path: PathBuf,
}

impl Database {
    /// Open a database at the given path.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, DatabaseError> {
        let path = path.as_ref().to_path_buf();

        if !path.exists() {
            return Err(DatabaseError::NotFound(path.display().to_string()));
        }

        let conn = Connection::open(&path)?;

        // Enable foreign keys and WAL mode for better performance
        conn.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA cache_size = -64000;", // 64MB cache
        )?;

        Ok(Self { conn, path })
    }

    /// Get the database path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Get total highlight count.
    pub fn highlight_count(&self) -> Result<i64, DatabaseError> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM highlights", [], |row| row.get(0))?;
        Ok(count)
    }

    /// Get total book count.
    pub fn book_count(&self) -> Result<i64, DatabaseError> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM books", [], |row| row.get(0))?;
        Ok(count)
    }

    /// Get sync state.
    pub fn sync_state(&self) -> Result<SyncState, DatabaseError> {
        let result = self
            .conn
            .query_row(
                "SELECT last_sync_at FROM sync_state WHERE id = 1",
                [],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()?
            .flatten();

        Ok(SyncState {
            last_sync_at: result,
            book_ids_hash: None,
        })
    }

    /// Get a highlight by ID.
    pub fn get_highlight(&self, id: i64) -> Result<Option<HighlightWithBook>, DatabaseError> {
        let result = self.conn.query_row(
            r#"
            SELECT
                h.id, h.text, h.note, h.location, h.location_type,
                h.url, h.color, h.highlighted_at, h.updated_at,
                b.id as book_id, b.title, b.author, b.category
            FROM highlights h
            JOIN books b ON h.book_id = b.id
            WHERE h.id = ?
            "#,
            [id],
            |row| {
                Ok(HighlightWithBook {
                    id: row.get(0)?,
                    text: row.get(1)?,
                    note: row.get(2)?,
                    location: row.get(3)?,
                    location_type: row.get(4)?,
                    url: row.get(5)?,
                    color: row.get(6)?,
                    highlighted_at: row.get(7)?,
                    updated_at: row.get(8)?,
                    tags: vec![], // TODO: Load tags
                    book_id: row.get(9)?,
                    book_title: row.get(10)?,
                    book_author: row.get(11)?,
                    category: row.get(12)?,
                })
            },
        );

        match result {
            Ok(h) => Ok(Some(h)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Get highlights by IDs, preserving order.
    pub fn get_highlights_by_ids(
        &self,
        ids: &[i64],
    ) -> Result<Vec<HighlightWithBook>, DatabaseError> {
        if ids.is_empty() {
            return Ok(vec![]);
        }

        // Build query with placeholders
        let placeholders: String = ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let query = format!(
            r#"
            SELECT
                h.id, h.text, h.note, h.location, h.location_type,
                h.url, h.color, h.highlighted_at, h.updated_at,
                b.id as book_id, b.title, b.author, b.category
            FROM highlights h
            JOIN books b ON h.book_id = b.id
            WHERE h.id IN ({})
            "#,
            placeholders
        );

        let mut stmt = self.conn.prepare(&query)?;
        let id_values: Vec<rusqlite::types::Value> = ids
            .iter()
            .map(|&id| rusqlite::types::Value::Integer(id))
            .collect();

        let highlights: Vec<HighlightWithBook> = stmt
            .query_map(rusqlite::params_from_iter(id_values), |row| {
                Ok(HighlightWithBook {
                    id: row.get(0)?,
                    text: row.get(1)?,
                    note: row.get(2)?,
                    location: row.get(3)?,
                    location_type: row.get(4)?,
                    url: row.get(5)?,
                    color: row.get(6)?,
                    highlighted_at: row.get(7)?,
                    updated_at: row.get(8)?,
                    tags: vec![],
                    book_id: row.get(9)?,
                    book_title: row.get(10)?,
                    book_author: row.get(11)?,
                    category: row.get(12)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        // Reorder to match input ID order
        let id_to_highlight: std::collections::HashMap<i64, HighlightWithBook> =
            highlights.into_iter().map(|h| (h.id, h)).collect();

        Ok(ids
            .iter()
            .filter_map(|id| id_to_highlight.get(id).cloned())
            .collect())
    }

    /// List highlights with optional filters.
    pub fn list_highlights(
        &self,
        category: Option<&str>,
        book_id: Option<i64>,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<HighlightWithBook>, DatabaseError> {
        let mut query = String::from(
            r#"
            SELECT
                h.id, h.text, h.note, h.location, h.location_type,
                h.url, h.color, h.highlighted_at, h.updated_at,
                b.id as book_id, b.title, b.author, b.category
            FROM highlights h
            JOIN books b ON h.book_id = b.id
            WHERE 1=1
            "#,
        );

        let mut params: Vec<Box<dyn rusqlite::ToSql>> = vec![];

        if let Some(cat) = category {
            query.push_str(" AND b.category = ?");
            params.push(Box::new(cat.to_string()));
        }

        if let Some(bid) = book_id {
            query.push_str(" AND h.book_id = ?");
            params.push(Box::new(bid));
        }

        query.push_str(" ORDER BY h.highlighted_at DESC LIMIT ? OFFSET ?");
        params.push(Box::new(limit as i64));
        params.push(Box::new(offset as i64));

        let mut stmt = self.conn.prepare(&query)?;

        let param_refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|p| p.as_ref()).collect();

        let highlights = stmt
            .query_map(param_refs.as_slice(), |row| {
                Ok(HighlightWithBook {
                    id: row.get(0)?,
                    text: row.get(1)?,
                    note: row.get(2)?,
                    location: row.get(3)?,
                    location_type: row.get(4)?,
                    url: row.get(5)?,
                    color: row.get(6)?,
                    highlighted_at: row.get(7)?,
                    updated_at: row.get(8)?,
                    tags: vec![],
                    book_id: row.get(9)?,
                    book_title: row.get(10)?,
                    book_author: row.get(11)?,
                    category: row.get(12)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        Ok(highlights)
    }

    /// List all books with optional category filter.
    pub fn list_books(&self, category: Option<&str>) -> Result<Vec<Book>, DatabaseError> {
        let mut books = Vec::new();

        if let Some(cat) = category {
            let mut stmt = self.conn.prepare(
                r#"
                SELECT id, title, author, category, source, cover_image_url,
                       source_url, num_highlights, last_highlight_at
                FROM books
                WHERE category = ?
                ORDER BY last_highlight_at DESC
                "#,
            )?;

            let rows = stmt.query_map([cat], |row| {
                Ok(Book {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    author: row.get(2)?,
                    category: row.get(3)?,
                    source: row.get(4)?,
                    cover_image_url: row.get(5)?,
                    source_url: row.get(6)?,
                    num_highlights: row.get(7)?,
                    last_highlight_at: row.get(8)?,
                })
            })?;

            for book in rows {
                books.push(book?);
            }
        } else {
            let mut stmt = self.conn.prepare(
                r#"
                SELECT id, title, author, category, source, cover_image_url,
                       source_url, num_highlights, last_highlight_at
                FROM books
                ORDER BY last_highlight_at DESC
                "#,
            )?;

            let rows = stmt.query_map([], |row| {
                Ok(Book {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    author: row.get(2)?,
                    category: row.get(3)?,
                    source: row.get(4)?,
                    cover_image_url: row.get(5)?,
                    source_url: row.get(6)?,
                    num_highlights: row.get(7)?,
                    last_highlight_at: row.get(8)?,
                })
            })?;

            for book in rows {
                books.push(book?);
            }
        }

        Ok(books)
    }

    /// Get all highlights for FTS indexing.
    pub fn get_all_highlights_for_indexing(
        &self,
    ) -> Result<Vec<(i64, i64, String, Option<String>, String)>, DatabaseError> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT h.id, h.book_id, h.text, h.note, b.category
            FROM highlights h
            JOIN books b ON h.book_id = b.id
            "#,
        )?;

        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, String>(4)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        Ok(rows)
    }

    /// Get highlights needing embeddings.
    pub fn get_highlights_for_embedding(
        &self,
    ) -> Result<Vec<(i64, String)>, DatabaseError> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT h.id, h.text || COALESCE(' ' || h.note, '') as combined
            FROM highlights h
            ORDER BY h.id
            "#,
        )?;

        let rows = stmt
            .query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)))?
            .collect::<Result<Vec<_>, _>>()?;

        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    // Tests would require a test database
}
