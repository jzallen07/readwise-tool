//! Storage backends for highlights and embeddings.

pub mod parquet;
pub mod schema;
pub mod sqlite;

pub use sqlite::Database;
