//! Candle-based embedding backend with Metal acceleration.
//!
//! Uses the nomic-embed-text-v1.5 model for embeddings.

use super::{mean_pool, normalize, Backend, Embedder, EmbeddingError};
use std::path::PathBuf;
use tokenizers::Tokenizer;

/// Model configuration for nomic-embed-text-v1.5.
const MODEL_ID: &str = "nomic-ai/nomic-embed-text-v1.5";
const HIDDEN_SIZE: usize = 768;
const MAX_SEQ_LEN: usize = 8192;

/// Candle-based embedder for local inference.
///
/// Supports Metal (Apple Silicon), CUDA, and CPU backends.
pub struct CandleEmbedder {
    tokenizer: Tokenizer,
    model_path: PathBuf,
    backend: Backend,
}

impl CandleEmbedder {
    /// Create a new Candle embedder.
    ///
    /// # Arguments
    /// * `cache_dir` - Directory to cache model weights
    /// * `backend` - Hardware backend to use (or None for auto-detect)
    pub fn new(
        cache_dir: PathBuf,
        backend: Option<Backend>,
    ) -> Result<Self, EmbeddingError> {
        let backend = backend.unwrap_or_else(Backend::detect);

        // The tokenizer would be loaded from the cache or downloaded
        // For now, we'll create a placeholder that returns an error
        // since the full model loading requires significant setup

        let tokenizer_path = cache_dir.join("tokenizer.json");
        let tokenizer = if tokenizer_path.exists() {
            Tokenizer::from_file(&tokenizer_path)
                .map_err(|e| EmbeddingError::Tokenization(e.to_string()))?
        } else {
            return Err(EmbeddingError::ModelNotFound(format!(
                "Tokenizer not found at {}. Run `readwise reindex --embeddings` with Python CLI first to download the model.",
                tokenizer_path.display()
            )));
        };

        Ok(Self {
            tokenizer,
            model_path: cache_dir,
            backend,
        })
    }

    /// Check if the model files exist in the cache.
    pub fn model_exists(cache_dir: &PathBuf) -> bool {
        cache_dir.join("tokenizer.json").exists()
            && cache_dir.join("model.safetensors").exists()
    }

    fn tokenize(&self, texts: &[String]) -> Result<(Vec<Vec<u32>>, Vec<usize>), EmbeddingError> {
        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| EmbeddingError::Tokenization(e.to_string()))?;

        let mut token_ids = Vec::with_capacity(encodings.len());
        let mut lengths = Vec::with_capacity(encodings.len());

        for encoding in encodings {
            let ids: Vec<u32> = encoding.get_ids().to_vec();
            lengths.push(ids.len().min(MAX_SEQ_LEN));
            token_ids.push(ids);
        }

        Ok((token_ids, lengths))
    }
}

impl Embedder for CandleEmbedder {
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbeddingError> {
        // Nomic requires "search_query: " prefix for queries
        let prefixed = format!("search_query: {}", text);
        let embeddings = self.embed_documents(&[prefixed])?;
        Ok(embeddings.into_iter().next().unwrap())
    }

    fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        // NOTE: Full Candle model inference is complex and requires:
        // 1. Loading safetensors weights
        // 2. Building the NomicBERT model architecture
        // 3. Running forward pass on Metal/CUDA/CPU device
        //
        // For the initial implementation, we return an error directing
        // users to use the Python implementation which handles this.
        //
        // In a production implementation, this would:
        // - Load the model with candle_transformers
        // - Run inference on the appropriate device
        // - Return the embeddings

        let _ = self.tokenize(
            &texts
                .iter()
                .map(|t| format!("search_document: {}", t))
                .collect::<Vec<_>>(),
        )?;

        Err(EmbeddingError::BackendNotAvailable(
            "Candle model inference not yet implemented. Use Python CLI with --embeddings flag for now.".to_string()
        ))
    }

    fn dimensions(&self) -> usize {
        HIDDEN_SIZE
    }

    fn model_name(&self) -> &str {
        MODEL_ID
    }

    fn backend(&self) -> Backend {
        self.backend
    }
}

/// Placeholder for a fully-loaded model.
///
/// In a complete implementation, this would hold:
/// - The model weights
/// - The Candle device (Metal, CUDA, CPU)
/// - Any model-specific configuration
#[allow(dead_code)]
struct LoadedModel {
    // Would contain candle_core::Tensor weights
    // and candle_nn::Module implementation
}

/// Future: Load model weights from safetensors.
#[allow(dead_code)]
fn load_model_weights(_path: &PathBuf, _backend: Backend) -> Result<LoadedModel, EmbeddingError> {
    // This would use candle_core to:
    // 1. Select the device (Metal, CUDA, CPU)
    // 2. Load safetensors weights
    // 3. Build the model architecture
    Err(EmbeddingError::BackendNotAvailable(
        "Model loading not implemented".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_detect() {
        let backend = Backend::detect();
        // Should return a valid backend
        assert!(matches!(
            backend,
            Backend::Cpu | Backend::Metal | Backend::Cuda
        ));
    }

    #[test]
    fn test_normalize() {
        let mut vec = vec![3.0, 4.0];
        normalize(&mut vec);
        assert!((vec[0] - 0.6).abs() < 0.001);
        assert!((vec[1] - 0.8).abs() < 0.001);
    }

    #[test]
    fn test_mean_pool() {
        let embeddings = vec![
            1.0, 2.0, 3.0, // token 1
            4.0, 5.0, 6.0, // token 2
        ];
        let pooled = mean_pool(&embeddings, 2, 3);
        assert_eq!(pooled, vec![2.5, 3.5, 4.5]);
    }
}
