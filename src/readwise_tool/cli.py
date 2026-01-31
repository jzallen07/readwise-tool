"""Typer CLI commands for Readwise tool."""

import json
import sys
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .client import ReadwiseAPIError, ReadwiseClient
from .db import Database
from .export import export_to_markdown
from .sync import SyncError, SyncInterruptedError, get_sync_status, sync

app = typer.Typer(
    name="readwise",
    help="""CLI tool for syncing Readwise highlights to a local SQLite database.

All commands output JSON by default for programmatic use. Use --format table for human-readable output.

Quick start:
  readwise auth <token>     Store your API token (get from https://readwise.io/access_token)
  readwise sync             Sync all highlights to local database
  readwise list             Query highlights locally
  readwise export ./dir/    Export to markdown files

Data is stored at ~/.local/share/readwise-tool/readwise.db""",
    no_args_is_help=True,
)

console = Console()
error_console = Console(stderr=True)

# Default paths
DEFAULT_CONFIG_DIR = Path.home() / ".config" / "readwise-tool"
DEFAULT_DATA_DIR = Path.home() / ".local" / "share" / "readwise-tool"
DEFAULT_CONFIG_FILE = DEFAULT_CONFIG_DIR / "config.toml"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "readwise.db"


class OutputFormat(str, Enum):
    json = "json"
    table = "table"
    markdown = "markdown"


def get_config() -> dict[str, Any]:
    """Load configuration from file."""
    if not DEFAULT_CONFIG_FILE.exists():
        return {}

    import tomllib

    with open(DEFAULT_CONFIG_FILE, "rb") as f:
        return tomllib.load(f)


def save_config(config: dict[str, Any]) -> None:
    """Save configuration to file."""
    DEFAULT_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    # Simple TOML writer (avoid extra dependency)
    lines = []
    for section, values in config.items():
        lines.append(f"[{section}]")
        for key, value in values.items():
            if isinstance(value, str):
                lines.append(f'{key} = "{value}"')
            elif isinstance(value, bool):
                lines.append(f"{key} = {str(value).lower()}")
            else:
                lines.append(f"{key} = {value}")
        lines.append("")

    DEFAULT_CONFIG_FILE.write_text("\n".join(lines))


def get_token() -> str | None:
    """Get API token from config."""
    config = get_config()
    return config.get("auth", {}).get("token")


def get_db_path() -> Path:
    """Get database path from config or default."""
    config = get_config()
    path = config.get("database", {}).get("path")
    if path:
        return Path(path).expanduser()
    return DEFAULT_DB_PATH


def get_db() -> Database:
    """Get database instance."""
    return Database(get_db_path())


def get_client() -> ReadwiseClient:
    """Get API client with token from config."""
    token = get_token()
    if not token:
        error_console.print(
            "[red]Error:[/red] No API token configured. Run 'readwise auth <token>' first."
        )
        raise typer.Exit(1)
    return ReadwiseClient(token)


def output_json(data: Any) -> None:
    """Output data as JSON."""

    def json_serial(obj: Any) -> str:
        if isinstance(obj, datetime):
            return obj.isoformat()
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        raise TypeError(f"Type {type(obj)} not serializable")

    # Use print() instead of console.print() to avoid Rich wrapping
    print(json.dumps(data, indent=2, default=json_serial))


def parse_since(since: str) -> datetime:
    """Parse a relative or absolute date string."""
    # Try relative formats: 7d, 1w, 2m
    import re

    match = re.match(r"^(\d+)([dwm])$", since.lower())
    if match:
        amount = int(match.group(1))
        unit = match.group(2)
        now = datetime.now(timezone.utc)
        if unit == "d":
            return now - timedelta(days=amount)
        elif unit == "w":
            return now - timedelta(weeks=amount)
        elif unit == "m":
            return now - timedelta(days=amount * 30)

    # Try ISO8601
    try:
        dt = datetime.fromisoformat(since.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        pass

    raise typer.BadParameter(
        f"Invalid date format: {since}. Use ISO8601 or relative (7d, 1w, 2m)."
    )


# =============================================================================
# AUTH COMMANDS
# =============================================================================


@app.command()
def auth(
    token: Annotated[str | None, typer.Argument(help="Readwise API token")] = None,
    check: Annotated[bool, typer.Option("--check", help="Check if token is valid")] = False,
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """Store or validate Readwise API token.

    Get your token from: https://readwise.io/access_token

    Examples:
      readwise auth abc123xyz        # Store new token
      readwise auth --check          # Validate stored token

    Output (success): {"success": true, "message": "Token saved"}
    Output (--check): {"valid": true} or {"valid": false, "error": "..."}
    """
    if check:
        existing_token = get_token()
        if not existing_token:
            result = {"valid": False, "error": "No token configured"}
            if format == OutputFormat.json:
                output_json(result)
            else:
                error_console.print("[red]No token configured[/red]")
            raise typer.Exit(1)

        try:
            client = ReadwiseClient(existing_token)
            client.check_auth()
            client.close()
            result = {"valid": True}
            if format == OutputFormat.json:
                output_json(result)
            else:
                console.print("[green]Token is valid[/green]")
        except ReadwiseAPIError as e:
            result = {"valid": False, "error": str(e)}
            if format == OutputFormat.json:
                output_json(result)
            else:
                error_console.print(f"[red]Token invalid:[/red] {e}")
            raise typer.Exit(1)
        return

    if not token:
        error_console.print("Error: Token argument required (or use --check)")
        raise typer.Exit(1)

    # Validate token before saving
    try:
        client = ReadwiseClient(token)
        client.check_auth()
        client.close()
    except ReadwiseAPIError as e:
        result = {"success": False, "error": str(e)}
        if format == OutputFormat.json:
            output_json(result)
        else:
            error_console.print(f"[red]Invalid token:[/red] {e}")
        raise typer.Exit(1)

    # Save token
    config = get_config()
    config["auth"] = {"token": token}
    save_config(config)

    result = {"success": True, "message": "Token saved"}
    if format == OutputFormat.json:
        output_json(result)
    else:
        console.print("[green]Token saved successfully[/green]")


# =============================================================================
# SYNC COMMANDS
# =============================================================================


def sync_cmd(
    pull_only: Annotated[bool, typer.Option("--pull-only", help="Only fetch from Readwise, don't push local changes")] = False,
    push_only: Annotated[bool, typer.Option("--push-only", help="Only push local changes, don't fetch from Readwise")] = False,
    force: Annotated[bool, typer.Option("--force", help="Ignore last sync timestamp, fetch all highlights")] = False,
    resume: Annotated[bool, typer.Option("--resume", help="Resume an interrupted sync from where it stopped")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Preview what would happen without making changes")] = False,
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """Sync highlights with Readwise (pull remote changes, push local edits).

    First sync fetches all highlights. Subsequent syncs are incremental.
    Local edits (via 'readwise edit') are pushed during sync.

    Examples:
      readwise sync                  # Normal sync (pull + push)
      readwise sync --pull-only      # Only fetch, don't push edits
      readwise sync --force          # Re-fetch everything
      readwise sync --resume         # Continue interrupted sync

    Output: {"success": true, "books_synced": N, "highlights_synced": N, ...}
    Exit code 2 means sync was interrupted (use --resume to continue).
    """
    db = get_db()
    client = get_client()

    messages: list[str] = []

    def progress(msg: str) -> None:
        messages.append(msg)
        if format != OutputFormat.json:
            console.print(msg)

    try:
        result = sync(
            db=db,
            client=client,
            resume=resume,
            pull_only=pull_only,
            push_only=push_only,
            force=force,
            dry_run=dry_run,
            progress_callback=progress,
        )

        output = {
            **result.to_dict(),
            "success": True,
            "messages": messages,
        }

        if format == OutputFormat.json:
            output_json(output)
        else:
            console.print(f"\n[green]Sync complete![/green]")
            console.print(f"  Books: {result.books_synced}")
            console.print(f"  Highlights: {result.highlights_synced}")
            console.print(f"  Changes pushed: {result.changes_pushed}")

    except SyncInterruptedError as e:
        output = {"success": False, "error": str(e), "interrupted": True}
        if format == OutputFormat.json:
            output_json(output)
        else:
            error_console.print(f"[yellow]{e}[/yellow]")
        raise typer.Exit(2)

    except SyncError as e:
        output = {"success": False, "error": str(e)}
        if format == OutputFormat.json:
            output_json(output)
        else:
            error_console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    finally:
        db.close()
        client.close()


# Register sync command with correct name
app.command(name="sync")(sync_cmd)


# =============================================================================
# QUERY COMMANDS
# =============================================================================


@app.command(name="list")
def list_highlights(
    book_id: Annotated[int | None, typer.Option("--book-id", help="Filter by book ID (integer)")] = None,
    category: Annotated[str | None, typer.Option("--category", "-c", help="Filter by category: books, articles, tweets, podcasts")] = None,
    since: Annotated[str | None, typer.Option("--since", help="Highlights after date. Relative: 7d, 2w, 1m. Or ISO8601: 2024-01-01")] = None,
    search: Annotated[str | None, typer.Option("--search", "-q", help="Search query (FTS5 by default, semantic with --semantic)")] = None,
    semantic: Annotated[bool, typer.Option("--semantic", "-s", help="Use semantic similarity search instead of keyword matching")] = False,
    top_k: Annotated[int, typer.Option("--top-k", "-k", help="Number of results for semantic search")] = 20,
    limit: Annotated[int, typer.Option("--limit", "-l", help="Maximum number of results to return")] = 50,
    offset: Annotated[int, typer.Option("--offset", "-o", help="Number of results to skip (for pagination)")] = 0,
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """List highlights from local database with filtering, search, and pagination.

    Queries the local SQLite database (no API calls). Run 'readwise sync' first.

    Search modes:
      --search "query"             FTS5 full-text search with BM25 ranking
      --search "query" --semantic  Semantic similarity using embeddings

    FTS5 supports:
      "exact phrase"              Phrase matching
      word1 AND word2             Boolean AND
      word1 OR word2              Boolean OR
      word*                       Prefix matching

    Examples:
      readwise list                              # List recent highlights (limit 50)
      readwise list --search "machine learning"  # FTS5 search
      readwise list -q "productivity" -s         # Semantic search
      readwise list --search '"deep work"'       # Exact phrase
      readwise list --category books --since 7d  # Books from last week

    Output: {"highlights": [...], "total": N, "limit": N, "offset": N}
    """
    db = get_db()

    since_dt = parse_since(since) if since else None

    if search:
        if semantic:
            # Semantic search using embeddings
            highlights = _search_semantic(
                db=db,
                query=search,
                top_k=top_k,
                category=category,
                book_id=book_id,
                since=since_dt,
            )
            total = len(highlights)
        else:
            # FTS5 search with BM25 ranking
            try:
                highlights, total = db.search_fts(
                    query=search,
                    category=category,
                    book_id=book_id,
                    since=since_dt,
                    limit=limit,
                    offset=offset,
                )
            except Exception as e:
                # Fall back to LIKE search if FTS5 fails (e.g., syntax error)
                if "fts5" in str(e).lower() or "syntax" in str(e).lower():
                    error_console.print(
                        f"[yellow]FTS5 query failed, falling back to simple search: {e}[/yellow]"
                    )
                    highlights, total = db.get_highlights(
                        book_id=book_id,
                        category=category,
                        since=since_dt,
                        search=search,
                        limit=limit,
                        offset=offset,
                    )
                else:
                    raise
    else:
        highlights, total = db.get_highlights(
            book_id=book_id,
            category=category,
            since=since_dt,
            limit=limit,
            offset=offset,
        )

    db.close()

    if format == OutputFormat.json:
        output_json(
            {
                "highlights": [
                    {
                        "id": h.id,
                        "text": h.text,
                        "note": h.note,
                        "book": h.book,
                        "location": h.location,
                        "highlighted_at": h.highlighted_at,
                        "tags": h.tags,
                        "pending_changes": h.pending_changes,
                    }
                    for h in highlights
                ],
                "total": total,
                "limit": limit,
                "offset": offset,
                "search_mode": "semantic" if (search and semantic) else ("fts5" if search else None),
            }
        )
    elif format == OutputFormat.table:
        mode = " (semantic)" if (search and semantic) else (" (FTS5)" if search else "")
        table = Table(title=f"Highlights ({total} total){mode}")
        table.add_column("ID", style="cyan")
        table.add_column("Text", max_width=50)
        table.add_column("Book", style="green")
        table.add_column("Date")

        for h in highlights:
            text = h.text[:47] + "..." if len(h.text) > 50 else h.text
            book_title = h.book["title"] if h.book else "Unknown"
            date = h.highlighted_at.strftime("%Y-%m-%d") if h.highlighted_at else ""
            table.add_row(str(h.id), text, book_title, date)

        console.print(table)
    else:
        for h in highlights:
            console.print(f"> {h.text}\n")
            if h.note:
                console.print(f"Note: {h.note}\n")
            console.print("---\n")


def _search_semantic(
    db: "Database",
    query: str,
    top_k: int = 20,
    category: str | None = None,
    book_id: int | None = None,
    since: datetime | None = None,
) -> list:
    """Perform semantic similarity search."""
    from .embeddings import EmbeddingService
    from .vector_store import VectorStore

    data_dir = get_db_path().parent
    vector_store = VectorStore(data_dir)

    if not vector_store.exists():
        error_console.print(
            "[yellow]No embeddings found. Run 'readwise reindex --embeddings' first.[/yellow]"
        )
        return []

    # Embed the query
    embedder = EmbeddingService()
    query_vec = embedder.embed_query(query)

    # Search vectors (over-fetch for filtering)
    results = vector_store.search(query_vec, top_k=top_k * 2)

    if not results:
        return []

    # Fetch highlights and apply filters
    candidate_ids = [hid for hid, _score in results]
    highlights = db.get_highlights_by_ids(candidate_ids)

    # Apply filters
    filtered = []
    for h in highlights:
        if category and h.book.get("category") != category:
            continue
        if book_id and h.book.get("id") != book_id:
            continue
        if since and h.highlighted_at and h.highlighted_at < since:
            continue
        filtered.append(h)
        if len(filtered) >= top_k:
            break

    return filtered


@app.command()
def get(
    highlight_id: Annotated[int, typer.Argument(help="The highlight ID to retrieve (integer)")],
    with_book: Annotated[bool, typer.Option("--with-book", help="Include full book metadata in response")] = False,
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """Get a single highlight by ID with full details.

    Examples:
      readwise get 978145104              # Get highlight
      readwise get 978145104 --with-book  # Include book info

    Output: {"id": N, "text": "...", "note": "...", "book": {...}, ...}
    Error:  {"error": "Highlight N not found"}
    """
    db = get_db()
    highlight = db.get_highlight(highlight_id)
    db.close()

    if not highlight:
        error = {"error": f"Highlight {highlight_id} not found"}
        if format == OutputFormat.json:
            output_json(error)
        else:
            error_console.print(f"[red]Highlight {highlight_id} not found[/red]")
        raise typer.Exit(1)

    data = {
        "id": highlight.id,
        "text": highlight.text,
        "note": highlight.note,
        "location": highlight.location,
        "highlighted_at": highlight.highlighted_at,
        "tags": highlight.tags,
        "pending_changes": highlight.pending_changes,
    }

    if with_book:
        data["book"] = highlight.book

    if format == OutputFormat.json:
        output_json(data)
    elif format == OutputFormat.table:
        table = Table(title=f"Highlight {highlight_id}")
        table.add_column("Field", style="cyan")
        table.add_column("Value")

        table.add_row("ID", str(highlight.id))
        table.add_row("Text", highlight.text)
        table.add_row("Note", highlight.note or "")
        table.add_row("Location", str(highlight.location) if highlight.location else "")
        table.add_row("Tags", ", ".join(highlight.tags))
        if with_book and highlight.book:
            table.add_row("Book", highlight.book["title"])
            table.add_row("Author", highlight.book.get("author") or "")

        console.print(table)
    else:
        console.print(f"> {highlight.text}\n")
        if highlight.note:
            console.print(f"Note: {highlight.note}\n")
        if highlight.tags:
            console.print(f"Tags: {' '.join('#' + t for t in highlight.tags)}\n")


@app.command()
def books(
    category: Annotated[str | None, typer.Option("--category", "-c", help="Filter by category: books, articles, tweets, podcasts")] = None,
    source: Annotated[str | None, typer.Option("--source", "-s", help="Filter by source: kindle, instapaper, pocket, twitter, snipd, etc.")] = None,
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """List all books/sources in the local database.

    Examples:
      readwise books                    # List all books
      readwise books --category books   # Only Kindle/ebook books
      readwise books --source kindle    # Only from Kindle
      readwise books --category podcasts --source snipd

    Output: {"books": [{"id": N, "title": "...", "author": "...", ...}], "total": N}
    """
    db = get_db()
    book_list = db.get_books(category=category, source=source)
    db.close()

    if format == OutputFormat.json:
        output_json(
            {
                "books": [
                    {
                        "id": b.id,
                        "title": b.title,
                        "author": b.author,
                        "category": b.category,
                        "source": b.source,
                        "num_highlights": b.num_highlights,
                    }
                    for b in book_list
                ],
                "total": len(book_list),
            }
        )
    elif format == OutputFormat.table:
        table = Table(title=f"Books ({len(book_list)} total)")
        table.add_column("ID", style="cyan")
        table.add_column("Title", max_width=40)
        table.add_column("Author", max_width=20)
        table.add_column("Category")
        table.add_column("Highlights", justify="right")

        for b in book_list:
            table.add_row(
                str(b.id),
                b.title,
                b.author or "",
                b.category or "",
                str(b.num_highlights or 0),
            )

        console.print(table)
    else:
        for b in book_list:
            console.print(f"**{b.title}**")
            if b.author:
                console.print(f"by {b.author}")
            console.print(f"{b.num_highlights or 0} highlights\n")


# =============================================================================
# MODIFY COMMANDS
# =============================================================================


@app.command()
def edit(
    highlight_id: Annotated[int, typer.Argument(help="The highlight ID to edit (integer)")],
    text: Annotated[str | None, typer.Option("--text", help="New highlight text")] = None,
    note: Annotated[str | None, typer.Option("--note", help="New note. Use empty string '' to clear the note")] = None,
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """Edit a highlight locally. Changes are queued and pushed on next sync.

    At least one of --text or --note is required.

    Examples:
      readwise edit 12345 --note "Important insight"
      readwise edit 12345 --text "Corrected text"
      readwise edit 12345 --note ""                    # Clear the note
      readwise edit 12345 --text "New" --note "Note"   # Update both

    Output: {"success": true, "highlight_id": N, "changes": [...], "message": "..."}

    Run 'readwise sync' to push changes to Readwise.
    Run 'readwise pending' to see queued changes.
    """
    if text is None and note is None:
        error_console.print("Error: Specify --text or --note to edit")
        raise typer.Exit(1)

    db = get_db()

    # Verify highlight exists
    highlight = db.get_highlight(highlight_id)
    if not highlight:
        error = {"error": f"Highlight {highlight_id} not found"}
        if format == OutputFormat.json:
            output_json(error)
        else:
            error_console.print(f"[red]Highlight {highlight_id} not found[/red]")
        db.close()
        raise typer.Exit(1)

    changes = []

    if text is not None:
        old_value = highlight.text
        db.update_highlight_locally(highlight_id, "text", text)
        db.add_pending_change(
            highlight_id, "update", "text", old_value, text
        )
        changes.append({"field": "text", "old": old_value, "new": text})

    if note is not None:
        old_value = highlight.note
        # Empty string means clear note
        new_note = note if note else None
        db.update_highlight_locally(highlight_id, "note", new_note)
        db.add_pending_change(
            highlight_id, "update", "note", old_value, new_note
        )
        changes.append({"field": "note", "old": old_value, "new": new_note})

    db.close()

    result = {
        "success": True,
        "highlight_id": highlight_id,
        "changes": changes,
        "message": "Changes queued for next sync",
    }

    if format == OutputFormat.json:
        output_json(result)
    else:
        console.print(f"[green]Highlight {highlight_id} updated locally[/green]")
        console.print("Run 'readwise sync' to push changes to Readwise")


@app.command()
def add(
    text: Annotated[str, typer.Option("--text", "-t", help="The highlight text (required)")],
    title: Annotated[str, typer.Option("--title", help="Book/article title (required)")],
    author: Annotated[str | None, typer.Option("--author", "-a", help="Author name")] = None,
    note: Annotated[str | None, typer.Option("--note", "-n", help="Note/annotation")] = None,
    source_url: Annotated[str | None, typer.Option("--source-url", help="Source URL")] = None,
    category: Annotated[str | None, typer.Option("--category", "-c", help="Category: books, articles, tweets, podcasts")] = None,
    location: Annotated[int | None, typer.Option("--location", help="Location/position number")] = None,
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """Create a new highlight locally. Will be pushed to Readwise on next sync.

    Both --text and --title are required.

    Examples:
      readwise add --text "Important quote" --title "Book Title"
      readwise add -t "Quote" --title "Book" --author "Author" --note "My thoughts"

    Output: {"success": true, "highlight_id": N, "book_id": N, "message": "..."}

    Note: Local highlights have negative IDs until synced to Readwise.
    """
    db = get_db()

    # Get or create local book
    book_id = db.get_or_create_book_by_title(title, author, category)

    # Create local highlight
    highlight_id = db.create_local_highlight(text, book_id, note, location)

    # Add pending change for creation
    db.add_pending_change(highlight_id, "create")

    db.close()

    result = {
        "success": True,
        "highlight_id": highlight_id,
        "book_id": book_id,
        "message": "Highlight created locally, will be pushed on next sync",
    }

    if format == OutputFormat.json:
        output_json(result)
    else:
        console.print(f"[green]Created highlight {highlight_id}[/green]")
        console.print("Run 'readwise sync' to push to Readwise")


@app.command()
def pending(
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """View all pending local changes that haven't been pushed to Readwise.

    Shows edits made with 'readwise edit' or highlights created with 'readwise add'.

    Examples:
      readwise pending

    Output: {"pending_changes": [...], "total": N}
    Empty:  {"pending_changes": [], "total": 0}

    Run 'readwise sync' to push changes to Readwise.
    Run 'readwise discard' to remove pending changes.
    """
    db = get_db()
    changes = db.get_pending_changes()
    db.close()

    if format == OutputFormat.json:
        output_json(
            {
                "pending_changes": [
                    {
                        "id": c.id,
                        "highlight_id": c.highlight_id,
                        "change_type": c.change_type,
                        "field_name": c.field_name,
                        "old_value": c.old_value,
                        "new_value": c.new_value,
                        "created_at": c.created_at,
                    }
                    for c in changes
                ],
                "total": len(changes),
            }
        )
    elif format == OutputFormat.table:
        table = Table(title=f"Pending Changes ({len(changes)} total)")
        table.add_column("ID", style="cyan")
        table.add_column("Highlight")
        table.add_column("Type")
        table.add_column("Field")
        table.add_column("New Value", max_width=30)

        for c in changes:
            table.add_row(
                str(c.id),
                str(c.highlight_id),
                c.change_type,
                c.field_name or "",
                (c.new_value or "")[:30],
            )

        console.print(table)
    else:
        if not changes:
            console.print("No pending changes")
        for c in changes:
            console.print(f"- {c.change_type} highlight {c.highlight_id}: {c.field_name}")


@app.command()
def discard(
    highlight_id: Annotated[int | None, typer.Argument(help="Highlight ID to discard changes for")] = None,
    all_changes: Annotated[bool, typer.Option("--all", help="Discard ALL pending changes")] = False,
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """Discard pending local changes without pushing to Readwise.

    Either provide a highlight_id or use --all to discard everything.

    Examples:
      readwise discard 12345    # Discard changes for one highlight
      readwise discard --all    # Discard all pending changes

    Output: {"success": true, "discarded_count": N}
    """
    if not highlight_id and not all_changes:
        error_console.print("Error: Specify highlight ID or --all")
        raise typer.Exit(1)

    db = get_db()
    count = db.discard_pending_changes(highlight_id if not all_changes else None)
    db.close()

    result = {"success": True, "discarded_count": count}

    if format == OutputFormat.json:
        output_json(result)
    else:
        console.print(f"[green]Discarded {count} pending changes[/green]")


# =============================================================================
# EXPORT COMMAND
# =============================================================================


@app.command()
def export(
    output_dir: Annotated[str, typer.Argument(help="Output directory path (will be created if needed)")],
    by_category: Annotated[bool, typer.Option("--by-category", help="Organize into category subfolders")] = False,
    since: Annotated[str | None, typer.Option("--since", help="Only export highlights after date. Relative: 7d, 2w, 1m. Or ISO8601")] = None,
    template: Annotated[str | None, typer.Option("--template", help="Path to custom Jinja2 template file")] = None,
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """Export highlights to markdown files (one file per book).

    Examples:
      readwise export ./highlights/                    # Export all
      readwise export ./highlights/ --by-category      # Organize by category folders
      readwise export ./highlights/ --since 7d         # Only last week
      readwise export ./highlights/ --template my.md   # Custom template

    Output: {"books_exported": N, "highlights_exported": N, "files_created": [...]}

    Template variables: book (title, author, category, source), highlights list
    """
    db = get_db()

    since_dt = parse_since(since) if since else None

    stats = export_to_markdown(
        db=db,
        output_dir=output_dir,
        by_category=by_category,
        since=since_dt,
        template_path=template,
    )

    db.close()

    if format == OutputFormat.json:
        output_json(stats)
    else:
        console.print(f"[green]Export complete![/green]")
        console.print(f"  Books: {stats['books_exported']}")
        console.print(f"  Highlights: {stats['highlights_exported']}")
        console.print(f"  Files: {len(stats['files_created'])}")


# =============================================================================
# STATUS & DEBUG COMMANDS
# =============================================================================


@app.command()
def status(
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """Show sync status and database statistics.

    Examples:
      readwise status

    Output: {
      "last_sync_at": "ISO8601 timestamp or null",
      "sync_in_progress": false,
      "pending_changes_count": 0,
      "total_highlights": 4008,
      "total_books": 425,
      "database_path": "/path/to/readwise.db"
    }
    """
    db = get_db()
    status_data = get_sync_status(db)
    status_data["database_path"] = str(get_db_path())
    db.close()

    if format == OutputFormat.json:
        output_json(status_data)
    else:
        console.print(f"[bold]Readwise Sync Status[/bold]")
        console.print(f"  Last sync: {status_data['last_sync_at'] or 'Never'}")
        console.print(f"  In progress: {status_data['sync_in_progress']}")
        console.print(f"  Pending changes: {status_data['pending_changes_count']}")
        console.print(f"  Total highlights: {status_data['total_highlights']}")
        console.print(f"  Total books: {status_data['total_books']}")
        console.print(f"  Database: {status_data['database_path']}")


@app.command()
def info(
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """Show configuration, database location, and statistics.

    Examples:
      readwise info

    Output: {
      "version": "0.1.0",
      "database_path": "/path/to/readwise.db",
      "database_exists": true,
      "config_path": "/path/to/config.toml",
      "config_exists": true,
      "token_configured": true,
      "stats": {"total_highlights": N, "total_books": N, "pending_changes": N}
    }
    """
    db_path = get_db_path()
    config_path = DEFAULT_CONFIG_FILE
    token = get_token()

    info_data = {
        "version": __version__,
        "database_path": str(db_path),
        "database_exists": db_path.exists(),
        "config_path": str(config_path),
        "config_exists": config_path.exists(),
        "token_configured": token is not None,
    }

    if db_path.exists():
        db = get_db()
        stats = db.get_stats()
        info_data["stats"] = stats
        db.close()

    if format == OutputFormat.json:
        output_json(info_data)
    else:
        console.print(f"[bold]Readwise Tool Info[/bold]")
        console.print(f"  Version: {__version__}")
        console.print(f"  Database: {db_path}")
        console.print(f"  Config: {config_path}")
        console.print(f"  Token: {'Configured' if token else 'Not configured'}")
        if "stats" in info_data:
            console.print(f"  Highlights: {info_data['stats']['total_highlights']}")
            console.print(f"  Books: {info_data['stats']['total_books']}")


@app.command()
def reindex(
    fts: Annotated[bool, typer.Option("--fts", help="Rebuild FTS5 full-text search index")] = False,
    embeddings: Annotated[bool, typer.Option("--embeddings", help="Regenerate all embeddings for semantic search")] = False,
    force: Annotated[bool, typer.Option("--force", help="Force regeneration even if up-to-date")] = False,
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """Rebuild search indexes (FTS5 and/or embeddings).

    Use this after initial sync to enable search, or to repair corrupted indexes.

    Examples:
      readwise reindex --fts                 # Rebuild FTS5 index only
      readwise reindex --embeddings          # Generate embeddings (slow, first time)
      readwise reindex --fts --embeddings    # Rebuild both
      readwise reindex --embeddings --force  # Regenerate all embeddings

    Output: {"fts_indexed": N, "embeddings_generated": N, ...}
    """
    if not fts and not embeddings:
        error_console.print("[yellow]Specify --fts and/or --embeddings[/yellow]")
        raise typer.Exit(1)

    db = get_db()
    result: dict[str, Any] = {"success": True}

    try:
        if fts:
            if format != OutputFormat.json:
                console.print("Rebuilding FTS5 index...")
            count = db.rebuild_fts_index(show_progress=(format != OutputFormat.json))
            result["fts_indexed"] = count
            if format != OutputFormat.json:
                console.print(f"[green]Indexed {count} highlights[/green]")

        if embeddings:
            if format != OutputFormat.json:
                console.print("Generating embeddings...")
            count = _generate_embeddings(db, force=force, show_progress=(format != OutputFormat.json))
            result["embeddings_generated"] = count
            if format != OutputFormat.json:
                console.print(f"[green]Generated {count} embeddings[/green]")

        if format == OutputFormat.json:
            output_json(result)

    finally:
        db.close()


def _generate_embeddings(db: "Database", force: bool = False, show_progress: bool = True) -> int:
    """Generate embeddings for highlights that need them."""
    from .embeddings import EmbeddingService
    from .vector_store import VectorStore

    data_dir = get_db_path().parent
    vector_store = VectorStore(data_dir)
    embedder = EmbeddingService()

    if show_progress:
        console.print(f"Using device: {embedder.device_name}")

    # Get highlights needing embeddings
    if force:
        # Get all highlights
        rows = db.conn.execute(
            "SELECT id, text || ' ' || COALESCE(note, '') as full_text FROM highlights WHERE deleted = 0"
        ).fetchall()
        pending = [(row["id"], row["full_text"]) for row in rows]
    else:
        pending = db.get_highlights_needing_embedding(embedder.MODEL_NAME)

    if not pending:
        if show_progress:
            console.print("[dim]All highlights already have embeddings[/dim]")
        return 0

    ids, texts = zip(*pending)

    # Generate embeddings
    vectors = embedder.embed_texts(list(texts), show_progress=show_progress)

    # Rebuild vector store
    vector_store.rebuild(
        ids=list(ids),
        vectors=vectors,
        model_name=embedder.MODEL_NAME,
        quantize=True,
        show_progress=show_progress,
    )

    # Record in database
    db.record_embeddings_batch(list(ids), embedder.MODEL_NAME)

    if show_progress:
        console.print(f"[dim]Storage: {vector_store.storage_size_mb():.1f} MB[/dim]")

    return len(ids)


@app.command()
def reset(
    confirm: Annotated[bool, typer.Option("--confirm", help="Required flag to confirm database reset")] = False,
    format: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
) -> None:
    """Reset the local database (delete all local data).

    This deletes all highlights, books, and pending changes from the local database.
    The database will be empty until you run 'readwise sync' again.
    Requires --confirm flag as a safety measure.

    Examples:
      readwise reset --confirm

    Output: {"success": true, "message": "Database reset"}
    Error (without --confirm): {"error": "Reset requires --confirm flag"}
    """
    if not confirm:
        error = {"error": "Reset requires --confirm flag"}
        if format == OutputFormat.json:
            output_json(error)
        else:
            error_console.print("[yellow]This will delete all local data.[/yellow]")
            error_console.print("Run with --confirm to proceed.")
        raise typer.Exit(1)

    db = get_db()
    db.reset()
    db.close()

    result = {"success": True, "message": "Database reset"}

    if format == OutputFormat.json:
        output_json(result)
    else:
        console.print("[green]Database reset successfully[/green]")


def version_callback(value: bool) -> None:
    """Show version and exit."""
    if value:
        print(f"readwise-tool {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[
        bool, typer.Option("--version", "-v", help="Show version", callback=version_callback, is_eager=True)
    ] = False,
) -> None:
    """Readwise CLI tool for syncing highlights locally."""
    if ctx.invoked_subcommand is None and not version:
        console.print(ctx.get_help())
        raise typer.Exit()


if __name__ == "__main__":
    app()
