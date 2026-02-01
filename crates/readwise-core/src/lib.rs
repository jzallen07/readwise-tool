//! Core library for Readwise tool.
//!
//! Provides storage, search, and embedding functionality for offline-first
//! highlight management.
//!
//! # Features
//!
//! - **FTS Search**: Full-text search using tantivy with BM25 ranking
//! - **Semantic Search**: Vector similarity search with SIMD optimization
//! - **SQLite Storage**: Read-only access to Python CLI's database
//! - **Embeddings**: Local embedding generation (Candle/CoreML)
//!
//! # Example
//!
//! ```ignore
//! use readwise_core::{Database, FtsIndex, VectorStore};
//!
//! // Open database
//! let db = Database::open("~/.local/share/readwise/highlights.db")?;
//!
//! // FTS search
//! let fts = FtsIndex::open("~/.local/share/readwise/fts")?;
//! let results = fts.search("machine learning", 10)?;
//!
//! // Semantic search
//! let store = VectorStore::open("~/.local/share/readwise")?;
//! let query_embedding = /* embed query */;
//! let results = store.search(&query_embedding, 10)?;
//! ```

pub mod embeddings;
pub mod search;
pub mod storage;

// Re-export main types
pub use embeddings::{Backend, Embedder, EmbeddingError};
pub use search::fts::{FtsError, FtsIndex, FtsResult};
pub use search::vector::{VectorError, VectorStore, VectorStoreMeta};
pub use storage::sqlite::{Book, Database, DatabaseError, HighlightWithBook, SyncState};
pub use storage::parquet::ParquetStore;

/// Application data directory.
/// Uses ~/.local/share/readwise-tool to match Python CLI.
pub fn default_data_dir() -> std::path::PathBuf {
    directories::BaseDirs::new()
        .map(|b| b.home_dir().join(".local").join("share").join("readwise-tool"))
        .unwrap_or_else(|| std::path::PathBuf::from("."))
}

/// Default database path.
pub fn default_db_path() -> std::path::PathBuf {
    default_data_dir().join("readwise.db")
}

/// Default FTS index path.
pub fn default_fts_path() -> std::path::PathBuf {
    default_data_dir().join("fts")
}

/// Default vector store path.
pub fn default_vector_store_path() -> std::path::PathBuf {
    default_data_dir()
}
