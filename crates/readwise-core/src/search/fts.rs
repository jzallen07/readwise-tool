//! Full-text search using tantivy.

use std::path::Path;
use tantivy::schema::*;
use tantivy::{Index, IndexWriter};
use thiserror::Error;

#[derive(Error, Debug)]
pub enum FtsError {
    #[error("Tantivy error: {0}")]
    Tantivy(#[from] tantivy::TantivyError),
    #[error("Query parse error: {0}")]
    QueryParse(#[from] tantivy::query::QueryParserError),
}

/// Full-text search index using tantivy.
pub struct FtsIndex {
    index: Index,
    schema: Schema,
}

impl FtsIndex {
    /// Create or open an FTS index at the given path.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FtsError> {
        let mut schema_builder = Schema::builder();

        schema_builder.add_i64_field("highlight_id", STORED | INDEXED);
        schema_builder.add_text_field("text", TEXT | STORED);
        schema_builder.add_text_field("note", TEXT | STORED);

        let schema = schema_builder.build();

        let index = if path.as_ref().exists() {
            Index::open_in_dir(path)?
        } else {
            std::fs::create_dir_all(&path)?;
            Index::create_in_dir(path, schema.clone())?
        };

        Ok(Self { index, schema })
    }

    /// Get an index writer.
    pub fn writer(&self, heap_size: usize) -> Result<IndexWriter, FtsError> {
        Ok(self.index.writer(heap_size)?)
    }

    /// Search for highlights matching the query.
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<i64>, FtsError> {
        use tantivy::collector::TopDocs;
        use tantivy::query::QueryParser;

        let reader = self.index.reader()?;
        let searcher = reader.searcher();

        let text_field = self.schema.get_field("text").unwrap();
        let note_field = self.schema.get_field("note").unwrap();
        let id_field = self.schema.get_field("highlight_id").unwrap();

        let query_parser = QueryParser::for_index(&self.index, vec![text_field, note_field]);
        let query = query_parser.parse_query(query)?;

        let top_docs = searcher.search(&query, &TopDocs::with_limit(limit))?;

        let mut ids = Vec::new();
        for (_score, doc_address) in top_docs {
            let doc: tantivy::TantivyDocument = searcher.doc(doc_address)?;
            if let Some(id) = doc.get_first(id_field) {
                if let tantivy::schema::OwnedValue::I64(id) = id {
                    ids.push(*id);
                }
            }
        }

        Ok(ids)
    }
}
