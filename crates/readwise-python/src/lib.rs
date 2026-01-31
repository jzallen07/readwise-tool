//! Python bindings for readwise-core.

use pyo3::prelude::*;

/// Search highlights using FTS.
#[pyfunction]
fn search_fts(query: &str, limit: usize) -> PyResult<Vec<i64>> {
    // TODO: Implement actual FTS search
    let _ = (query, limit);
    Ok(vec![])
}

/// Search highlights using vector similarity.
#[pyfunction]
fn search_semantic(query_embedding: Vec<f32>, top_k: usize) -> PyResult<Vec<(i64, f32)>> {
    // TODO: Implement actual vector search
    let _ = (query_embedding, top_k);
    Ok(vec![])
}

/// Rebuild the FTS index.
#[pyfunction]
fn rebuild_fts_index(highlights: Vec<(i64, String, Option<String>)>) -> PyResult<usize> {
    // TODO: Implement index rebuild
    Ok(highlights.len())
}

/// Python module definition.
#[pymodule]
fn readwise_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(search_fts, m)?)?;
    m.add_function(wrap_pyfunction!(search_semantic, m)?)?;
    m.add_function(wrap_pyfunction!(rebuild_fts_index, m)?)?;
    Ok(())
}
