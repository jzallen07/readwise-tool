//! Vector similarity search with SIMD optimization.
//!
//! Uses memory-mapped files for efficient vector storage and
//! rayon for parallel similarity computation.

use memmap2::{Mmap, MmapOptions};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

const VECTOR_STORE_VERSION: u32 = 1;

#[derive(Error, Debug)]
pub enum VectorError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid vector dimensions: expected {expected}, got {got}")]
    InvalidDimensions { expected: usize, got: usize },
    #[error("Index out of bounds: {index} >= {size}")]
    IndexOutOfBounds { index: usize, size: usize },
    #[error("Vector store not found")]
    NotFound,
    #[error("Corrupted metadata: {0}")]
    CorruptedMeta(String),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Quantization parameters for int8 vectors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationParams {
    /// Scale factor for dequantization
    pub scale: f32,
    /// Zero point (usually 0 for symmetric quantization)
    pub zero_point: i32,
}

/// Metadata for the vector store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorStoreMeta {
    pub version: u32,
    pub model_name: String,
    pub dimensions: usize,
    pub dtype: String, // "int8" or "float32"
    pub count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<QuantizationParams>,
    pub created_at: String,
}

impl VectorStoreMeta {
    fn load(path: &Path) -> Result<Self, VectorError> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let meta: VectorStoreMeta = serde_json::from_reader(reader)?;
        if meta.version != VECTOR_STORE_VERSION {
            return Err(VectorError::CorruptedMeta(format!(
                "unsupported version: {}",
                meta.version
            )));
        }
        Ok(meta)
    }

    fn save(&self, path: &Path) -> Result<(), VectorError> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, self)?;
        writer.flush()?;
        Ok(())
    }
}

/// Memory-mapped vector store for fast similarity search.
///
/// Supports both float32 and int8 (quantized) vectors.
/// Uses SIMD-friendly operations that auto-vectorize well.
pub struct VectorStore {
    vectors: Mmap,
    ids: Vec<i64>,
    meta: VectorStoreMeta,
    data_dir: PathBuf,
}

impl VectorStore {
    /// Load a vector store from disk.
    pub fn open(data_dir: impl AsRef<Path>) -> Result<Self, VectorError> {
        let data_dir = data_dir.as_ref().to_path_buf();
        let meta_path = data_dir.join("embeddings_meta.json");
        let vectors_path = data_dir.join("embeddings.bin");
        let ids_path = data_dir.join("embeddings_ids.bin");

        if !meta_path.exists() {
            return Err(VectorError::NotFound);
        }

        let meta = VectorStoreMeta::load(&meta_path)?;

        // Memory-map vectors
        let file = File::open(&vectors_path)?;
        let vectors = unsafe { MmapOptions::new().map(&file)? };

        // Load IDs
        let ids_bytes = std::fs::read(&ids_path)?;
        let ids: Vec<i64> = ids_bytes
            .chunks_exact(8)
            .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
            .collect();

        Ok(Self {
            vectors,
            ids,
            meta,
            data_dir,
        })
    }

    /// Check if a vector store exists at the given path.
    pub fn exists(data_dir: impl AsRef<Path>) -> bool {
        data_dir.as_ref().join("embeddings_meta.json").exists()
    }

    /// Search for similar vectors using cosine similarity.
    ///
    /// Returns (highlight_id, similarity_score) pairs sorted by descending similarity.
    pub fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<(i64, f32)>, VectorError> {
        if query.len() != self.meta.dimensions {
            return Err(VectorError::InvalidDimensions {
                expected: self.meta.dimensions,
                got: query.len(),
            });
        }

        if self.meta.count == 0 {
            return Ok(vec![]);
        }

        // Compute all similarity scores in parallel
        let scores: Vec<f32> = if self.meta.dtype == "int8" {
            self.compute_scores_int8_parallel(query)
        } else {
            self.compute_scores_f32_parallel(query)
        };

        // Get top-k using partial sort
        let k = top_k.min(scores.len());
        let mut indexed: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();

        // Partial sort: find kth largest element, partition around it
        if k > 0 && k < indexed.len() {
            indexed.select_nth_unstable_by(k - 1, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            indexed.truncate(k);
        }

        // Full sort the top-k
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        Ok(indexed
            .into_iter()
            .map(|(idx, score)| (self.ids[idx], score))
            .collect())
    }

    /// Compute similarity scores for int8 quantized vectors using parallel processing.
    fn compute_scores_int8_parallel(&self, query: &[f32]) -> Vec<f32> {
        let scale = self
            .meta
            .quantization
            .as_ref()
            .map(|q| q.scale)
            .unwrap_or(1.0);
        let dims = self.meta.dimensions;

        // Quantize query to int8
        let query_int8: Vec<i8> = query
            .iter()
            .map(|&v| (v / scale).clamp(-128.0, 127.0) as i8)
            .collect();

        // Process in parallel chunks for cache efficiency
        let chunk_size = 256; // Process 256 vectors at a time per thread
        let num_chunks = (self.meta.count + chunk_size - 1) / chunk_size;

        let all_scores: Vec<Vec<f32>> = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let start = chunk_idx * chunk_size;
                let end = (start + chunk_size).min(self.meta.count);
                let mut chunk_scores = Vec::with_capacity(end - start);

                for i in start..end {
                    let offset = i * dims;
                    let vec_bytes = &self.vectors[offset..offset + dims];

                    // SIMD-friendly dot product
                    // This pattern auto-vectorizes well with LLVM
                    let dot: i32 = dot_product_i8(vec_bytes, &query_int8);

                    let similarity = (dot as f32) * scale * scale;
                    chunk_scores.push(similarity);
                }

                chunk_scores
            })
            .collect();

        // Flatten results
        all_scores.into_iter().flatten().collect()
    }

    /// Compute similarity scores for float32 vectors using parallel processing.
    fn compute_scores_f32_parallel(&self, query: &[f32]) -> Vec<f32> {
        let dims = self.meta.dimensions;
        let bytes_per_vec = dims * 4;

        let chunk_size = 256;
        let num_chunks = (self.meta.count + chunk_size - 1) / chunk_size;

        let all_scores: Vec<Vec<f32>> = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let start = chunk_idx * chunk_size;
                let end = (start + chunk_size).min(self.meta.count);
                let mut chunk_scores = Vec::with_capacity(end - start);

                for i in start..end {
                    let offset = i * bytes_per_vec;
                    let vec_bytes = &self.vectors[offset..offset + bytes_per_vec];

                    // Safety: We know the bytes are aligned f32 values
                    let vec: &[f32] = unsafe {
                        std::slice::from_raw_parts(vec_bytes.as_ptr() as *const f32, dims)
                    };

                    // SIMD-friendly dot product
                    let dot: f32 = dot_product_f32(vec, query);
                    chunk_scores.push(dot);
                }

                chunk_scores
            })
            .collect();

        all_scores.into_iter().flatten().collect()
    }

    /// Rebuild the vector store from scratch.
    pub fn rebuild(
        data_dir: impl AsRef<Path>,
        ids: &[i64],
        vectors: &[f32], // Flat array: count * dimensions
        dimensions: usize,
        model_name: &str,
        quantize: bool,
    ) -> Result<Self, VectorError> {
        let data_dir = data_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&data_dir)?;

        let count = ids.len();
        let vectors_path = data_dir.join("embeddings.bin");
        let ids_path = data_dir.join("embeddings_ids.bin");
        let meta_path = data_dir.join("embeddings_meta.json");

        // Temp files for atomic writes
        let temp_vectors = data_dir.join("embeddings.bin.tmp");
        let temp_ids = data_dir.join("embeddings_ids.bin.tmp");
        let temp_meta = data_dir.join("embeddings_meta.json.tmp");

        let (dtype, quant_params) = if quantize {
            // Symmetric int8 quantization
            let max_abs = vectors
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, |a, b| a.max(b));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };

            // Quantize and write vectors
            let quantized: Vec<i8> = vectors
                .par_iter()
                .map(|&v| (v / scale).clamp(-128.0, 127.0) as i8)
                .collect();

            // Safety: i8 is always aligned
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(quantized.as_ptr() as *const u8, count * dimensions) };
            std::fs::write(&temp_vectors, bytes)?;

            (
                "int8".to_string(),
                Some(QuantizationParams {
                    scale,
                    zero_point: 0,
                }),
            )
        } else {
            // Write float32 vectors directly
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    vectors.as_ptr() as *const u8,
                    count * dimensions * 4,
                )
            };
            std::fs::write(&temp_vectors, bytes)?;

            ("float32".to_string(), None)
        };

        // Write IDs
        let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        std::fs::write(&temp_ids, &id_bytes)?;

        // Write metadata
        let meta = VectorStoreMeta {
            version: VECTOR_STORE_VERSION,
            model_name: model_name.to_string(),
            dimensions,
            dtype,
            count,
            quantization: quant_params,
            created_at: chrono::Utc::now().to_rfc3339(),
        };
        meta.save(&temp_meta)?;

        // Atomic rename
        std::fs::rename(&temp_vectors, &vectors_path)?;
        std::fs::rename(&temp_ids, &ids_path)?;
        std::fs::rename(&temp_meta, &meta_path)?;

        // Open the newly created store
        Self::open(&data_dir)
    }

    /// Number of vectors in the store.
    pub fn len(&self) -> usize {
        self.meta.count
    }

    /// Check if the store is empty.
    pub fn is_empty(&self) -> bool {
        self.meta.count == 0
    }

    /// Get the embedding dimensions.
    pub fn dimensions(&self) -> usize {
        self.meta.dimensions
    }

    /// Get storage size in bytes.
    pub fn storage_size(&self) -> usize {
        self.vectors.len() + self.ids.len() * 8
    }

    /// Get the model name.
    pub fn model_name(&self) -> &str {
        &self.meta.model_name
    }
}

/// SIMD-friendly i8 dot product.
///
/// This function is written to auto-vectorize well with LLVM.
/// The compiler will use SIMD instructions (SSE/AVX on x86, NEON on ARM).
#[inline]
fn dot_product_i8(a: &[u8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());

    // Process in chunks of 8 for better vectorization
    let chunks = a.len() / 8;
    let remainder = a.len() % 8;

    let mut sum: i32 = 0;

    // Main loop - this will be vectorized
    for i in 0..chunks {
        let offset = i * 8;
        let sum_chunk: i32 = (0..8)
            .map(|j| {
                let ai = a[offset + j] as i8 as i32;
                let bi = b[offset + j] as i32;
                ai * bi
            })
            .sum();
        sum += sum_chunk;
    }

    // Handle remainder
    let offset = chunks * 8;
    for j in 0..remainder {
        let ai = a[offset + j] as i8 as i32;
        let bi = b[offset + j] as i32;
        sum += ai * bi;
    }

    sum
}

/// SIMD-friendly f32 dot product.
#[inline]
fn dot_product_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());

    // Process in chunks of 8 for better vectorization
    let chunks = a.len() / 8;
    let remainder = a.len() % 8;

    let mut sum: f32 = 0.0;

    // Main loop - this will be vectorized
    for i in 0..chunks {
        let offset = i * 8;
        let sum_chunk: f32 = (0..8).map(|j| a[offset + j] * b[offset + j]).sum();
        sum += sum_chunk;
    }

    // Handle remainder
    let offset = chunks * 8;
    for j in 0..remainder {
        sum += a[offset + j] * b[offset + j];
    }

    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dot_product_i8() {
        let a: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let b: Vec<i8> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let result = dot_product_i8(&a, &b);
        assert_eq!(result, 1 + 4 + 9 + 16 + 25 + 36 + 49 + 64);
    }

    #[test]
    fn test_dot_product_f32() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let b: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let result = dot_product_f32(&a, &b);
        assert!((result - 30.0).abs() < 0.001);
    }

    #[test]
    fn test_vector_store_roundtrip() {
        let temp_dir = tempfile::tempdir().unwrap();

        let ids = vec![1i64, 2, 3];
        let dims = 4;
        let vectors: Vec<f32> = vec![
            0.5, 0.5, 0.5, 0.5, // vec 1
            0.0, 1.0, 0.0, 0.0, // vec 2
            0.0, 0.0, 1.0, 0.0, // vec 3
        ];

        // Build store
        let store =
            VectorStore::rebuild(temp_dir.path(), &ids, &vectors, dims, "test-model", true)
                .unwrap();

        assert_eq!(store.len(), 3);
        assert_eq!(store.dimensions(), 4);

        // Search
        let query = vec![0.5, 0.5, 0.5, 0.5];
        let results = store.search(&query, 2).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, 1); // First vector is most similar
    }
}
