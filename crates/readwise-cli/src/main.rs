//! Readwise CLI - Fast, offline-first highlight management.
//!
//! A high-performance Rust implementation with SIMD-optimized search.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use colored::Colorize;
use comfy_table::{presets::UTF8_FULL, Table};
use indicatif::{ProgressBar, ProgressStyle};
use readwise_core::{
    default_data_dir, default_db_path, default_fts_path, default_vector_store_path,
    Database, FtsIndex, HighlightWithBook, VectorStore,
};
use serde::Serialize;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "readwise")]
#[command(about = "Fast, offline-first CLI for Readwise highlights")]
#[command(version)]
struct Cli {
    /// Data directory (default: ~/.local/share/readwise-tool)
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,

    /// Output format: json, table, or plain
    #[arg(short, long, global = true, default_value = "json")]
    format: OutputFormat,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum OutputFormat {
    Json,
    Table,
    Plain,
}

#[derive(Subcommand)]
enum Commands {
    /// List highlights with filtering and search
    List {
        /// Full-text search query
        #[arg(short, long)]
        search: Option<String>,

        /// Use semantic similarity search (requires embeddings)
        #[arg(short = 'S', long)]
        semantic: bool,

        /// Number of results for semantic search
        #[arg(long, default_value = "20")]
        top_k: usize,

        /// Filter by category (articles, books, podcasts, etc.)
        #[arg(short, long)]
        category: Option<String>,

        /// Filter by book ID
        #[arg(long)]
        book_id: Option<i64>,

        /// Maximum results
        #[arg(short, long, default_value = "50")]
        limit: usize,

        /// Skip first N results
        #[arg(long, default_value = "0")]
        offset: usize,
    },

    /// Get a single highlight by ID
    Get {
        /// Highlight ID
        id: i64,
    },

    /// List all books/sources
    Books {
        /// Filter by category
        #[arg(short, long)]
        category: Option<String>,
    },

    /// Rebuild search indexes
    Reindex {
        /// Rebuild FTS (full-text search) index
        #[arg(long)]
        fts: bool,

        /// Note: Embeddings must be generated via Python CLI
        #[arg(long)]
        embeddings: bool,
    },

    /// Show sync status and statistics
    Status,

    /// Show info about the Rust backend
    Info,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    // Initialize tracing
    tracing_subscriber::fmt::init();

    let data_dir = cli.data_dir.unwrap_or_else(default_data_dir);
    let db_path = data_dir.join("readwise.db");

    match cli.command {
        Commands::List {
            search,
            semantic,
            top_k,
            category,
            book_id,
            limit,
            offset,
        } => {
            let db = open_database(&db_path)?;

            let highlights = if let Some(query) = search {
                if semantic {
                    search_semantic(&data_dir, &db, &query, top_k)?
                } else {
                    search_fts(&data_dir, &db, &query, limit)?
                }
            } else {
                db.list_highlights(category.as_deref(), book_id, limit, offset)?
            };

            output_highlights(&highlights, cli.format, highlights.len());
        }

        Commands::Get { id } => {
            let db = open_database(&db_path)?;

            match db.get_highlight(id)? {
                Some(h) => output_highlight(&h, cli.format),
                None => {
                    let err = serde_json::json!({"error": format!("Highlight {} not found", id)});
                    println!("{}", serde_json::to_string_pretty(&err)?);
                    std::process::exit(1);
                }
            }
        }

        Commands::Books { category } => {
            let db = open_database(&db_path)?;
            let books = db.list_books(category.as_deref())?;

            match cli.format {
                OutputFormat::Json => {
                    let output = serde_json::json!({
                        "books": books,
                        "total": books.len()
                    });
                    println!("{}", serde_json::to_string_pretty(&output)?);
                }
                OutputFormat::Table | OutputFormat::Plain => {
                    let mut table = Table::new();
                    table.load_preset(UTF8_FULL);
                    table.set_header(vec!["ID", "Title", "Author", "Category", "Highlights"]);

                    for book in &books {
                        table.add_row(vec![
                            book.id.to_string(),
                            truncate(&book.title, 40),
                            book.author.as_deref().unwrap_or("-").to_string(),
                            book.category.clone(),
                            book.num_highlights.to_string(),
                        ]);
                    }

                    println!("{table}");
                    println!("\n{} books", books.len());
                }
            }
        }

        Commands::Reindex { fts, embeddings } => {
            if !fts && !embeddings {
                eprintln!("Specify --fts and/or --embeddings");
                std::process::exit(1);
            }

            let db = open_database(&db_path)?;

            if fts {
                rebuild_fts_index(&data_dir, &db)?;
            }

            if embeddings {
                eprintln!(
                    "{}",
                    "Note: Embeddings must be generated via Python CLI:".yellow()
                );
                eprintln!("  readwise-py reindex --embeddings");
                eprintln!("\nThe Rust CLI uses the pre-computed embeddings for search.");
            }
        }

        Commands::Status => {
            let db = open_database(&db_path)?;
            let sync_state = db.sync_state()?;
            let highlight_count = db.highlight_count()?;
            let book_count = db.book_count()?;

            let fts_path = data_dir.join("fts");
            let fts_exists = FtsIndex::exists(&fts_path);
            let fts_docs = if fts_exists {
                FtsIndex::open(&fts_path).ok().map(|f| f.num_docs())
            } else {
                None
            };

            let vector_exists = VectorStore::exists(&data_dir);
            let vector_count = if vector_exists {
                VectorStore::open(&data_dir).ok().map(|v| v.len())
            } else {
                None
            };

            let status = serde_json::json!({
                "database": {
                    "path": db_path.display().to_string(),
                    "highlights": highlight_count,
                    "books": book_count,
                },
                "sync": {
                    "last_sync_at": sync_state.last_sync_at,
                },
                "indexes": {
                    "fts": {
                        "exists": fts_exists,
                        "documents": fts_docs,
                    },
                    "embeddings": {
                        "exists": vector_exists,
                        "vectors": vector_count,
                    }
                }
            });

            match cli.format {
                OutputFormat::Json => {
                    println!("{}", serde_json::to_string_pretty(&status)?);
                }
                OutputFormat::Table | OutputFormat::Plain => {
                    println!("{}", "Readwise Status".bold());
                    println!();
                    println!(
                        "  {} {}",
                        "Last sync:".dimmed(),
                        sync_state
                            .last_sync_at
                            .as_deref()
                            .unwrap_or("Never")
                    );
                    println!("  {} {}", "Highlights:".dimmed(), highlight_count);
                    println!("  {} {}", "Books:".dimmed(), book_count);
                    println!();
                    println!("{}", "Indexes".bold());
                    println!(
                        "  {} {} ({})",
                        "FTS:".dimmed(),
                        if fts_exists { "✓" } else { "✗" },
                        fts_docs.map(|n| format!("{} docs", n)).unwrap_or_else(|| "not built".to_string())
                    );
                    println!(
                        "  {} {} ({})",
                        "Embeddings:".dimmed(),
                        if vector_exists { "✓" } else { "✗" },
                        vector_count.map(|n| format!("{} vectors", n)).unwrap_or_else(|| "not built".to_string())
                    );
                }
            }
        }

        Commands::Info => {
            let backend = readwise_core::Backend::detect();

            let info = serde_json::json!({
                "version": env!("CARGO_PKG_VERSION"),
                "backend": backend.name(),
                "data_dir": data_dir.display().to_string(),
                "features": {
                    "fts": "tantivy with BM25",
                    "vector_search": "SIMD-optimized dot product",
                    "embeddings": "Requires Python CLI for generation",
                }
            });

            match cli.format {
                OutputFormat::Json => {
                    println!("{}", serde_json::to_string_pretty(&info)?);
                }
                OutputFormat::Table | OutputFormat::Plain => {
                    println!("{} v{}", "Readwise CLI".bold(), env!("CARGO_PKG_VERSION"));
                    println!();
                    println!("  {} {}", "Backend:".dimmed(), backend.name());
                    println!("  {} {}", "Data dir:".dimmed(), data_dir.display());
                    println!();
                    println!("{}", "Features".bold());
                    println!("  {} tantivy with BM25 ranking", "FTS:".dimmed());
                    println!(
                        "  {} SIMD-optimized int8 dot product",
                        "Vector search:".dimmed()
                    );
                    println!(
                        "  {} Use Python CLI to generate",
                        "Embeddings:".dimmed()
                    );
                }
            }
        }
    }

    Ok(())
}

fn open_database(path: &PathBuf) -> Result<Database> {
    Database::open(path).with_context(|| {
        format!(
            "Failed to open database at {}. Run 'readwise-py sync' first.",
            path.display()
        )
    })
}

fn search_fts(
    data_dir: &PathBuf,
    db: &Database,
    query: &str,
    limit: usize,
) -> Result<Vec<HighlightWithBook>> {
    let fts_path = data_dir.join("fts");

    if !FtsIndex::exists(&fts_path) {
        anyhow::bail!("FTS index not found. Run 'readwise reindex --fts' first.");
    }

    let fts = FtsIndex::open(&fts_path)?;
    let results = fts.search(query, limit)?;

    let ids: Vec<i64> = results.iter().map(|r| r.id).collect();
    db.get_highlights_by_ids(&ids)
        .context("Failed to fetch highlights")
}

fn search_semantic(
    data_dir: &PathBuf,
    db: &Database,
    _query: &str,
    top_k: usize,
) -> Result<Vec<HighlightWithBook>> {
    if !VectorStore::exists(data_dir) {
        anyhow::bail!(
            "Vector store not found. Run 'readwise-py reindex --embeddings' first."
        );
    }

    // NOTE: Semantic search requires embedding the query, which needs the Python CLI
    // For now, we'll return an error directing users to use Python CLI
    anyhow::bail!(
        "Semantic search query embedding requires Python CLI.\n\
         Use: readwise-py list --search '{}' --semantic",
        _query
    );

    // Future implementation would:
    // 1. Load the embedding model
    // 2. Embed the query
    // 3. Search the vector store
    // 4. Return results
}

fn rebuild_fts_index(data_dir: &PathBuf, db: &Database) -> Result<()> {
    eprintln!("{}", "Rebuilding FTS index...".cyan());

    let fts_path = data_dir.join("fts");
    let fts = FtsIndex::open(&fts_path)?;

    let highlights = db.get_all_highlights_for_indexing()?;
    let total = highlights.len();

    let pb = ProgressBar::new(total as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("{spinner:.green} [{bar:40.cyan/blue}] {pos}/{len} ({eta})")?
            .progress_chars("#>-"),
    );

    let count = fts.rebuild(
        highlights
            .into_iter()
            .map(|(id, book_id, text, note, cat)| (id, book_id, text, note, Some(cat))),
        |n| pb.set_position(n as u64),
    )?;

    pb.finish_with_message("Done");

    eprintln!("{} Indexed {} highlights", "✓".green(), count);
    Ok(())
}

fn output_highlights(highlights: &[HighlightWithBook], format: OutputFormat, total: usize) {
    match format {
        OutputFormat::Json => {
            let output = serde_json::json!({
                "highlights": highlights,
                "count": highlights.len(),
                "total": total
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&output).unwrap_or_default()
            );
        }
        OutputFormat::Table => {
            let mut table = Table::new();
            table.load_preset(UTF8_FULL);
            table.set_header(vec!["ID", "Text", "Book", "Category"]);

            for h in highlights {
                table.add_row(vec![
                    h.id.to_string(),
                    truncate(&h.text, 60),
                    truncate(&h.book_title, 30),
                    h.category.clone(),
                ]);
            }

            println!("{table}");
            println!("\nShowing {} of {} highlights", highlights.len(), total);
        }
        OutputFormat::Plain => {
            for h in highlights {
                println!("{}", "─".repeat(60));
                println!("{} (ID: {})", h.book_title.bold(), h.id);
                println!("{}", h.text);
                if let Some(note) = &h.note {
                    println!("\n{} {}", "Note:".dimmed(), note);
                }
            }
            println!("{}", "─".repeat(60));
            println!("\n{} highlights", highlights.len());
        }
    }
}

fn output_highlight(h: &HighlightWithBook, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(h).unwrap_or_default()
            );
        }
        OutputFormat::Table | OutputFormat::Plain => {
            println!("{}", h.book_title.bold());
            if let Some(author) = &h.book_author {
                println!("by {}", author);
            }
            println!();
            println!("{}", h.text);
            if let Some(note) = &h.note {
                println!("\n{} {}", "Note:".dimmed(), note);
            }
            println!("\n{}: {} | {}: {}", "ID".dimmed(), h.id, "Category".dimmed(), h.category);
        }
    }
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len - 3])
    }
}
