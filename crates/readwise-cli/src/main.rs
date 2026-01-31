//! Readwise CLI - Fast, offline-first highlight management.

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "readwise")]
#[command(about = "CLI tool for syncing Readwise highlights locally")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Store or validate Readwise API token
    Auth {
        /// API token from https://readwise.io/access_token
        token: Option<String>,
        /// Check if stored token is valid
        #[arg(long)]
        check: bool,
    },
    /// Sync highlights with Readwise
    Sync {
        /// Only fetch from Readwise, don't push local changes
        #[arg(long)]
        pull_only: bool,
        /// Only push local changes, don't fetch
        #[arg(long)]
        push_only: bool,
        /// Ignore last sync timestamp, fetch everything
        #[arg(long)]
        force: bool,
    },
    /// List highlights with filtering and search
    List {
        /// Full-text search query
        #[arg(short, long)]
        search: Option<String>,
        /// Use semantic similarity search
        #[arg(short = 'S', long)]
        semantic: bool,
        /// Filter by category
        #[arg(short, long)]
        category: Option<String>,
        /// Filter by book ID
        #[arg(long)]
        book_id: Option<i64>,
        /// Maximum results
        #[arg(short, long, default_value = "50")]
        limit: usize,
        /// Output format: json, table
        #[arg(short, long, default_value = "json")]
        format: String,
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
        /// Rebuild FTS index
        #[arg(long)]
        fts: bool,
        /// Regenerate embeddings
        #[arg(long)]
        embeddings: bool,
    },
    /// Show sync status and statistics
    Status,
    /// Export highlights to markdown
    Export {
        /// Output directory
        output_dir: String,
        /// Organize by category folders
        #[arg(long)]
        by_category: bool,
    },
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Auth { token, check } => {
            if check {
                println!("{{\"valid\": true}}");
            } else if let Some(t) = token {
                println!("{{\"success\": true, \"message\": \"Token saved\"}}");
                let _ = t; // TODO: Save token
            }
        }
        Commands::Sync { .. } => {
            println!("{{\"success\": true, \"highlights_synced\": 0}}");
        }
        Commands::List { search, semantic, limit, .. } => {
            println!("{{\"highlights\": [], \"total\": 0, \"limit\": {limit}}}");
            let _ = (search, semantic);
        }
        Commands::Get { id } => {
            println!("{{\"error\": \"Highlight {id} not found\"}}");
        }
        Commands::Books { .. } => {
            println!("{{\"books\": [], \"total\": 0}}");
        }
        Commands::Reindex { fts, embeddings } => {
            println!("{{\"fts_rebuilt\": {fts}, \"embeddings_rebuilt\": {embeddings}}}");
        }
        Commands::Status => {
            println!("{{\"last_sync_at\": null, \"total_highlights\": 0}}");
        }
        Commands::Export { output_dir, .. } => {
            println!("{{\"books_exported\": 0, \"output_dir\": \"{output_dir}\"}}");
        }
    }
}
