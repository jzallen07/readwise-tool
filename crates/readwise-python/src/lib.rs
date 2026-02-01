//! Python bindings for readwise-core.
//!
//! Provides high-performance search functionality to the Python CLI.
//!
//! # Usage from Python
//!
//! ```python
//! import readwise_rust
//!
//! # FTS search
//! fts = readwise_rust.FtsIndex("/path/to/fts")
//! results = fts.search("machine learning", 10)
//!
//! # Vector search
//! store = readwise_rust.VectorStore("/path/to/data")
//! results = store.search(query_embedding, 20)
//! ```

use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

// Use absolute paths to avoid naming conflicts
use ::readwise_core::search::fts::FtsIndex as CoreFtsIndex;
use ::readwise_core::search::vector::VectorStore as CoreVectorStore;

/// Full-text search index using tantivy.
#[pyclass]
struct FtsIndex {
    inner: CoreFtsIndex,
}

#[pymethods]
impl FtsIndex {
    /// Open or create an FTS index at the given path.
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let inner = CoreFtsIndex::open(path).map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Search for highlights matching the query.
    ///
    /// Returns list of (highlight_id, score, snippet) tuples.
    fn search(&self, query: &str, limit: usize) -> PyResult<Vec<(i64, f32, Option<String>)>> {
        let results = self
            .inner
            .search(query, limit)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        Ok(results
            .into_iter()
            .map(|r| (r.id, r.score, r.snippet))
            .collect())
    }

    /// Search with category and book_id filters.
    #[pyo3(signature = (query, category=None, book_id=None, limit=50))]
    fn search_filtered(
        &self,
        query: &str,
        category: Option<&str>,
        book_id: Option<i64>,
        limit: usize,
    ) -> PyResult<Vec<(i64, f32, Option<String>)>> {
        let results = self
            .inner
            .search_filtered(query, category, book_id, limit)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        Ok(results
            .into_iter()
            .map(|r| (r.id, r.score, r.snippet))
            .collect())
    }

    /// Rebuild the index from highlights.
    ///
    /// highlights: list of (id, book_id, text, note, category) tuples
    fn rebuild(
        &self,
        highlights: Vec<(i64, i64, String, Option<String>, Option<String>)>,
    ) -> PyResult<usize> {
        let count = self
            .inner
            .rebuild(highlights.into_iter(), |_| {})
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(count)
    }

    /// Get the number of documents in the index.
    fn num_docs(&self) -> u64 {
        self.inner.num_docs()
    }

    /// Reload the reader to see latest changes.
    fn reload(&self) -> PyResult<()> {
        self.inner
            .reload()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Check if an FTS index exists at the given path.
    #[staticmethod]
    fn exists(path: &str) -> bool {
        CoreFtsIndex::exists(path)
    }
}

/// Memory-mapped vector store for semantic search.
#[pyclass]
struct VectorStore {
    inner: CoreVectorStore,
}

#[pymethods]
impl VectorStore {
    /// Open a vector store from the given directory.
    #[new]
    fn new(data_dir: &str) -> PyResult<Self> {
        let inner =
            CoreVectorStore::open(data_dir).map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Search for similar vectors.
    ///
    /// Returns list of (highlight_id, similarity_score) tuples.
    fn search(&self, query: PyReadonlyArray1<'_, f32>, top_k: usize) -> PyResult<Vec<(i64, f32)>> {
        let query_slice = query
            .as_slice()
            .map_err(|e| PyValueError::new_err(format!("Invalid query array: {}", e)))?;

        let results = self
            .inner
            .search(query_slice, top_k)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        Ok(results)
    }

    /// Get the number of vectors in the store.
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Check if the store is empty.
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Get the embedding dimensions.
    fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    /// Get storage size in bytes.
    fn storage_size(&self) -> usize {
        self.inner.storage_size()
    }

    /// Get the model name.
    fn model_name(&self) -> String {
        self.inner.model_name().to_string()
    }

    /// Check if a vector store exists at the given path.
    #[staticmethod]
    fn exists(data_dir: &str) -> bool {
        CoreVectorStore::exists(data_dir)
    }

    /// Rebuild the vector store from scratch.
    #[staticmethod]
    #[pyo3(signature = (data_dir, ids, vectors, dimensions, model_name, quantize=true))]
    fn rebuild(
        data_dir: &str,
        ids: Vec<i64>,
        vectors: PyReadonlyArray1<'_, f32>,
        dimensions: usize,
        model_name: &str,
        quantize: bool,
    ) -> PyResult<VectorStore> {
        let vectors_slice = vectors
            .as_slice()
            .map_err(|e| PyValueError::new_err(format!("Invalid vectors array: {}", e)))?;

        let inner = CoreVectorStore::rebuild(
            data_dir,
            &ids,
            vectors_slice,
            dimensions,
            model_name,
            quantize,
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        Ok(VectorStore { inner })
    }
}

/// Get the detected hardware backend.
#[pyfunction]
fn detect_backend() -> &'static str {
    ::readwise_core::Backend::detect().name()
}

/// Get the default data directory.
#[pyfunction]
fn default_data_dir() -> String {
    ::readwise_core::default_data_dir().display().to_string()
}

/// Python module definition.
#[pymodule]
fn readwise_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FtsIndex>()?;
    m.add_class::<VectorStore>()?;
    m.add_function(wrap_pyfunction!(detect_backend, m)?)?;
    m.add_function(wrap_pyfunction!(default_data_dir, m)?)?;
    Ok(())
}
