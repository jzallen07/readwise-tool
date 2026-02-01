//! Embedding generation using Candle (Metal on Apple Silicon).
//!
//! Provides local embedding generation using the nomic-embed-text-v1.5 model.

pub mod candle;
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
    #[error("Backend not available: {0}")]
    BackendNotAvailable(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

/// Hardware acceleration backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// CPU only
    Cpu,
    /// Metal Performance Shaders (Apple GPU)
    Metal,
    /// CUDA (NVIDIA GPU)
    Cuda,
}

impl Backend {
    /// Detect the best available backend for this system.
    pub fn detect() -> Self {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // Apple Silicon - Metal is available
            Backend::Metal
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            // For now, just use CPU on other platforms
            // CUDA detection would require checking nvml
            Backend::Cpu
        }
    }

    /// Get a human-readable name for this backend.
    pub fn name(&self) -> &'static str {
        match self {
            Backend::Cpu => "CPU",
            Backend::Metal => "Apple Metal GPU",
            Backend::Cuda => "NVIDIA CUDA GPU",
        }
    }
}

/// Trait for embedding backends.
pub trait Embedder: Send + Sync {
    /// Embed a single query (with "search_query: " prefix for nomic).
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbeddingError>;

    /// Embed a batch of documents (with "search_document: " prefix for nomic).
    fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError>;

    /// Get the embedding dimensions.
    fn dimensions(&self) -> usize;

    /// Get the model name.
    fn model_name(&self) -> &str;

    /// Get the backend being used.
    fn backend(&self) -> Backend;
}

/// Normalize a vector to unit length.
pub fn normalize(vec: &mut [f32]) {
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

/// Compute mean pooling over a batch of token embeddings.
pub fn mean_pool(embeddings: &[f32], seq_len: usize, hidden_size: usize) -> Vec<f32> {
    let mut pooled = vec![0.0f32; hidden_size];

    for i in 0..seq_len {
        let offset = i * hidden_size;
        for j in 0..hidden_size {
            pooled[j] += embeddings[offset + j];
        }
    }

    for x in pooled.iter_mut() {
        *x /= seq_len as f32;
    }

    pooled
}
