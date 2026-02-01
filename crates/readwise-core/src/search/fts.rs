//! Full-text search using tantivy.
//!
//! Provides BM25-ranked search with porter stemming.

use std::path::Path;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::*;
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument};
use thiserror::Error;

/// Default heap size for the index writer (50MB).
const DEFAULT_HEAP_SIZE: usize = 50_000_000;

#[derive(Error, Debug)]
pub enum FtsError {
    #[error("Tantivy error: {0}")]
    Tantivy(#[from] tantivy::TantivyError),
    #[error("Query parse error: {0}")]
    QueryParse(#[from] tantivy::query::QueryParserError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

/// A search result with score.
#[derive(Debug, Clone)]
pub struct FtsResult {
    /// Highlight ID
    pub id: i64,
    /// BM25 relevance score
    pub score: f32,
    /// Matched text snippet (if available)
    pub snippet: Option<String>,
}

/// Full-text search index using tantivy.
///
/// Uses BM25 ranking with porter stemming for high-quality results.
pub struct FtsIndex {
    index: Index,
    schema: Schema,
    reader: IndexReader,
    // Field references for fast access
    id_field: Field,
    text_field: Field,
    note_field: Field,
    book_id_field: Field,
    category_field: Field,
}

impl FtsIndex {
    /// Create or open an FTS index at the given path.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FtsError> {
        let path = path.as_ref();

        let mut schema_builder = Schema::builder();

        // Stored fields for retrieval
        let id_field = schema_builder.add_i64_field("highlight_id", STORED | INDEXED);
        let book_id_field = schema_builder.add_i64_field("book_id", INDEXED);

        // Text fields with custom tokenization
        let text_options = TextOptions::default()
            .set_indexing_options(
                TextFieldIndexing::default()
                    .set_tokenizer("en_stem")
                    .set_index_option(IndexRecordOption::WithFreqsAndPositions),
            )
            .set_stored();

        let text_field = schema_builder.add_text_field("text", text_options.clone());
        let note_field = schema_builder.add_text_field("note", text_options);

        // Category field for filtering
        let category_field = schema_builder.add_text_field("category", STRING | STORED);

        let schema = schema_builder.build();

        let index = if path.exists() && path.join("meta.json").exists() {
            Index::open_in_dir(path)?
        } else {
            std::fs::create_dir_all(path)?;
            let index = Index::create_in_dir(path, schema.clone())?;
            // Register the English stemmer tokenizer
            index
                .tokenizers()
                .register("en_stem", tantivy::tokenizer::TextAnalyzer::builder(
                    tantivy::tokenizer::SimpleTokenizer::default())
                    .filter(tantivy::tokenizer::LowerCaser)
                    .filter(tantivy::tokenizer::Stemmer::new(tantivy::tokenizer::Language::English))
                    .build());
            index
        };

        // Register tokenizer for existing index too
        index
            .tokenizers()
            .register("en_stem", tantivy::tokenizer::TextAnalyzer::builder(
                tantivy::tokenizer::SimpleTokenizer::default())
                .filter(tantivy::tokenizer::LowerCaser)
                .filter(tantivy::tokenizer::Stemmer::new(tantivy::tokenizer::Language::English))
                .build());

        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::OnCommitWithDelay)
            .try_into()?;

        Ok(Self {
            index,
            schema,
            reader,
            id_field,
            text_field,
            note_field,
            book_id_field,
            category_field,
        })
    }

    /// Get an index writer with default heap size.
    pub fn writer(&self) -> Result<IndexWriter, FtsError> {
        Ok(self.index.writer(DEFAULT_HEAP_SIZE)?)
    }

    /// Get an index writer with custom heap size.
    pub fn writer_with_heap(&self, heap_size: usize) -> Result<IndexWriter, FtsError> {
        Ok(self.index.writer(heap_size)?)
    }

    /// Add a highlight to the index.
    pub fn add_document(
        &self,
        writer: &IndexWriter,
        highlight_id: i64,
        book_id: i64,
        text: &str,
        note: Option<&str>,
        category: Option<&str>,
    ) -> Result<(), FtsError> {
        let mut doc = TantivyDocument::default();
        doc.add_i64(self.id_field, highlight_id);
        doc.add_i64(self.book_id_field, book_id);
        doc.add_text(self.text_field, text);

        if let Some(n) = note {
            doc.add_text(self.note_field, n);
        }

        if let Some(c) = category {
            doc.add_text(self.category_field, c);
        }

        writer.add_document(doc)?;
        Ok(())
    }

    /// Rebuild the entire index from a list of highlights.
    ///
    /// This is more efficient than adding documents one by one.
    pub fn rebuild<F>(
        &self,
        highlights: impl IntoIterator<Item = (i64, i64, String, Option<String>, Option<String>)>,
        mut progress_callback: F,
    ) -> Result<usize, FtsError>
    where
        F: FnMut(usize),
    {
        let mut writer = self.writer()?;

        // Clear existing index
        writer.delete_all_documents()?;

        let mut count = 0;
        for (highlight_id, book_id, text, note, category) in highlights {
            self.add_document(
                &writer,
                highlight_id,
                book_id,
                &text,
                note.as_deref(),
                category.as_deref(),
            )?;
            count += 1;

            if count % 1000 == 0 {
                progress_callback(count);
            }
        }

        writer.commit()?;
        progress_callback(count);

        Ok(count)
    }

    /// Search for highlights matching the query.
    ///
    /// Returns results sorted by BM25 relevance score.
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<FtsResult>, FtsError> {
        self.search_filtered(query, None, None, limit)
    }

    /// Search with optional category and book_id filters.
    pub fn search_filtered(
        &self,
        query: &str,
        category: Option<&str>,
        book_id: Option<i64>,
        limit: usize,
    ) -> Result<Vec<FtsResult>, FtsError> {
        let searcher = self.reader.searcher();

        // Build query string with filters
        let mut query_parts = vec![query.to_string()];

        if let Some(cat) = category {
            query_parts.push(format!("category:{}", cat));
        }

        if let Some(bid) = book_id {
            query_parts.push(format!("book_id:{}", bid));
        }

        let combined_query = query_parts.join(" AND ");

        let query_parser =
            QueryParser::for_index(&self.index, vec![self.text_field, self.note_field]);
        let parsed_query = query_parser.parse_query(&combined_query)?;

        let top_docs = searcher.search(&parsed_query, &TopDocs::with_limit(limit))?;

        let mut results = Vec::with_capacity(top_docs.len());
        for (score, doc_address) in top_docs {
            let doc: TantivyDocument = searcher.doc(doc_address)?;

            if let Some(id_value) = doc.get_first(self.id_field) {
                if let OwnedValue::I64(id) = id_value {
                    // Get text snippet if available
                    let snippet = doc
                        .get_first(self.text_field)
                        .and_then(|v| match v {
                            OwnedValue::Str(s) => {
                                // Return first 200 chars as snippet
                                let s = s.to_string();
                                if s.len() > 200 {
                                    Some(format!("{}...", &s[..200]))
                                } else {
                                    Some(s)
                                }
                            }
                            _ => None,
                        });

                    results.push(FtsResult {
                        id: *id,
                        score,
                        snippet,
                    });
                }
            }
        }

        Ok(results)
    }

    /// Delete a document by highlight ID.
    pub fn delete(&self, writer: &IndexWriter, highlight_id: i64) -> Result<(), FtsError> {
        let term = tantivy::Term::from_field_i64(self.id_field, highlight_id);
        writer.delete_term(term);
        Ok(())
    }

    /// Get the number of documents in the index.
    pub fn num_docs(&self) -> u64 {
        self.reader.searcher().num_docs()
    }

    /// Force a reader reload to see latest changes.
    pub fn reload(&self) -> Result<(), FtsError> {
        self.reader.reload()?;
        Ok(())
    }

    /// Check if the index exists at the given path.
    pub fn exists(path: impl AsRef<Path>) -> bool {
        path.as_ref().join("meta.json").exists()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fts_search() {
        let temp_dir = tempfile::tempdir().unwrap();
        let fts = FtsIndex::open(temp_dir.path()).unwrap();

        // Add some documents
        let highlights = vec![
            (1i64, 100i64, "The quick brown fox jumps over the lazy dog".to_string(), None, Some("articles".to_string())),
            (2, 100, "Machine learning is transforming the world".to_string(), Some("AI note".to_string()), Some("articles".to_string())),
            (3, 101, "Rust is a systems programming language".to_string(), None, Some("books".to_string())),
        ];

        let count = fts.rebuild(highlights.into_iter(), |_| {}).unwrap();
        assert_eq!(count, 3);

        // Search
        fts.reload().unwrap();
        let results = fts.search("fox", 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, 1);

        // Search with stemming (should match "programming" with "program")
        let results = fts.search("program", 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, 3);
    }
}
