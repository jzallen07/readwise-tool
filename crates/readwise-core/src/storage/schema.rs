//! Arrow schema definitions for highlights and embeddings.

use arrow::datatypes::{DataType, Field, Schema};
use std::sync::Arc;

/// Schema for embeddings parquet file.
pub fn embeddings_schema() -> Schema {
    Schema::new(vec![
        Field::new("highlight_id", DataType::Int64, false),
        Field::new(
            "embedding",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Int8, false)), 768),
            false,
        ),
        Field::new("model_name", DataType::Utf8, false),
        Field::new("created_at", DataType::Utf8, false),
    ])
}

/// Schema for highlight metadata.
pub fn highlights_schema() -> Schema {
    Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("book_id", DataType::Int64, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("note", DataType::Utf8, true),
        Field::new("highlighted_at", DataType::Utf8, true),
    ])
}
