//! Embedding generation using CoreML and candle.

pub mod coreml;

use thiserror::Error;

#[derive(Error, Debug)]
pub enum EmbeddingError {
    #[error("Model not found: {0}")]
    ModelNotFound(String),
    #[error("Inference error: {0}")]
    Inference(String),
    #[error("Tokenization error: {0}")]
    Tokenization(String),
}

/// Trait for embedding backends.
pub trait Embedder: Send + Sync {
    /// Embed a single query.
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbeddingError>;

    /// Embed a batch of texts.
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError>;

    /// Get the embedding dimensions.
    fn dimensions(&self) -> usize;
}
