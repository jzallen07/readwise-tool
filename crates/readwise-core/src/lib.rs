//! Core library for Readwise tool.
//!
//! Provides storage, search, and embedding functionality.

pub mod embeddings;
pub mod search;
pub mod storage;

pub use search::fts::FtsIndex;
pub use search::vector::VectorStore;
pub use storage::parquet::ParquetStore;
