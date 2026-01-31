//! Parquet storage for embeddings.

use std::path::Path;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum StorageError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
}

/// Parquet-based storage for embeddings.
pub struct ParquetStore {
    path: std::path::PathBuf,
}

impl ParquetStore {
    /// Create a new parquet store at the given path.
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
        }
    }

    /// Check if the store exists.
    pub fn exists(&self) -> bool {
        self.path.exists()
    }
}
