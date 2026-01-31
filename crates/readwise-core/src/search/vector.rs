//! Vector similarity search with SIMD optimization.

use memmap2::Mmap;
use std::fs::File;
use std::path::Path;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum VectorError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid vector dimensions")]
    InvalidDimensions,
    #[error("Index out of bounds")]
    IndexOutOfBounds,
}

/// Memory-mapped vector store for fast similarity search.
pub struct VectorStore {
    vectors: Mmap,
    ids: Vec<i64>,
    dimensions: usize,
    count: usize,
    quantized: bool,
    scale: f32,
}

impl VectorStore {
    /// Load a vector store from disk.
    pub fn load(
        vectors_path: impl AsRef<Path>,
        ids: Vec<i64>,
        dimensions: usize,
        quantized: bool,
        scale: f32,
    ) -> Result<Self, VectorError> {
        let file = File::open(vectors_path)?;
        let vectors = unsafe { Mmap::map(&file)? };

        let bytes_per_vector = if quantized { dimensions } else { dimensions * 4 };
        let count = vectors.len() / bytes_per_vector;

        Ok(Self {
            vectors,
            ids,
            dimensions,
            count,
            quantized,
            scale,
        })
    }

    /// Search for similar vectors.
    ///
    /// Returns (highlight_id, similarity_score) pairs sorted by descending similarity.
    pub fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<(i64, f32)>, VectorError> {
        if query.len() != self.dimensions {
            return Err(VectorError::InvalidDimensions);
        }

        let mut scores: Vec<(usize, f32)> = if self.quantized {
            self.search_quantized(query)
        } else {
            self.search_float(query)
        };

        // Partial sort to get top-k
        let k = top_k.min(scores.len());
        scores.select_nth_unstable_by(k.saturating_sub(1), |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        scores.truncate(k);
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        Ok(scores
            .into_iter()
            .map(|(idx, score)| (self.ids[idx], score))
            .collect())
    }

    fn search_quantized(&self, query: &[f32]) -> Vec<(usize, f32)> {
        // Quantize query
        let query_int8: Vec<i8> = query
            .iter()
            .map(|&v| (v / self.scale).clamp(-128.0, 127.0) as i8)
            .collect();

        let mut scores = Vec::with_capacity(self.count);

        for i in 0..self.count {
            let offset = i * self.dimensions;
            let vec_bytes = &self.vectors[offset..offset + self.dimensions];

            // SIMD-friendly integer dot product
            let dot: i32 = vec_bytes
                .iter()
                .zip(query_int8.iter())
                .map(|(&a, &b)| (a as i8 as i32) * (b as i32))
                .sum();

            let similarity = (dot as f32) * self.scale * self.scale;
            scores.push((i, similarity));
        }

        scores
    }

    fn search_float(&self, query: &[f32]) -> Vec<(usize, f32)> {
        let mut scores = Vec::with_capacity(self.count);

        for i in 0..self.count {
            let offset = i * self.dimensions * 4;
            let vec_bytes = &self.vectors[offset..offset + self.dimensions * 4];

            // Reinterpret bytes as f32
            let vec: &[f32] = unsafe {
                std::slice::from_raw_parts(vec_bytes.as_ptr() as *const f32, self.dimensions)
            };

            // Dot product (vectors should be normalized)
            let dot: f32 = query.iter().zip(vec.iter()).map(|(a, b)| a * b).sum();
            scores.push((i, dot));
        }

        scores
    }

    /// Number of vectors in the store.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Check if the store is empty.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}
