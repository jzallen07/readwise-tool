//! CoreML embedding backend for Apple Neural Engine.

use super::{Embedder, EmbeddingError};
use std::path::PathBuf;

/// CoreML-based embedder for Apple Silicon.
pub struct CoreMLEmbedder {
    model_path: PathBuf,
    dimensions: usize,
}

impl CoreMLEmbedder {
    /// Create a new CoreML embedder.
    ///
    /// The model should be a .mlpackage or .mlmodelc directory.
    pub fn new(model_path: PathBuf) -> Result<Self, EmbeddingError> {
        if !model_path.exists() {
            return Err(EmbeddingError::ModelNotFound(
                model_path.display().to_string(),
            ));
        }

        Ok(Self {
            model_path,
            dimensions: 768, // nomic-embed-text-v1.5
        })
    }
}

impl Embedder for CoreMLEmbedder {
    fn embed_query(&self, _text: &str) -> Result<Vec<f32>, EmbeddingError> {
        // TODO: Implement CoreML inference
        // This requires objc2 bindings to CoreML framework
        Err(EmbeddingError::Inference(
            "CoreML not yet implemented".to_string(),
        ))
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        texts.iter().map(|t| self.embed_query(t)).collect()
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }
}
