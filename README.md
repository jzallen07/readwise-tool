# Readwise CLI Tool

A command-line tool for syncing Readwise highlights locally. Designed for both human use and programmatic/agent consumption.

## Overview

This tool syncs your Readwise highlights to a local SQLite database, enabling:
- **Offline access** to all highlights without API calls
- **Fast local queries** with filtering, search, and pagination
- **Bidirectional sync** - edit locally, push changes back to Readwise
- **Markdown export** for use in Obsidian, notes apps, etc.

**All commands output JSON by default**, making it ideal for agents and scripts.

## Data Model

### Highlights
Each highlight contains:
- `id` - Unique Readwise highlight ID (integer)
- `text` - The highlighted text content
- `note` - User's note/annotation (string or null)
- `location` - Position in source (integer or null)
- `location_type` - Type of location (e.g., "page", "time")
- `color` - Highlight color
- `highlighted_at` - ISO8601 timestamp when highlighted
- `url` - Source URL if applicable
- `tags` - List of tag names (strings)
- `book` - Associated book/source metadata
- `pending_changes` - Boolean indicating local unsaved edits

### Books/Sources
Each book contains:
- `id` - Unique Readwise book ID (integer)
- `title` - Book/article/source title
- `author` - Author name(s)
- `category` - One of: `books`, `articles`, `tweets`, `podcasts`, `supplementals`
- `source` - Origin: `kindle`, `instapaper`, `pocket`, `twitter`, `snipd`, etc.
- `source_url` - Original URL for articles
- `num_highlights` - Count of highlights in this source

## Installation

```bash
# Using uv (recommended)
uv venv && uv pip install -e .

# Or with pip
pip install -e .
```

## Quick Start

```bash
# 1. Get your token from https://readwise.io/access_token
readwise auth YOUR_TOKEN

# 2. Sync all highlights (first sync fetches everything)
readwise sync

# 3. Query highlights
readwise list --limit 10
readwise list --search "important"
readwise list --category books --since 7d

# 4. Export to markdown
readwise export ./highlights/
```

---

## Command Reference

### `readwise auth`

Store or validate Readwise API token.

```bash
# Store a new token (validates before saving)
readwise auth <token>

# Check if stored token is valid
readwise auth --check
```

**Options:**
| Option | Description |
|--------|-------------|
| `--check` | Validate the currently stored token |
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output (success):**
```json
{
  "success": true,
  "message": "Token saved"
}
```

**Output (--check, valid):**
```json
{
  "valid": true
}
```

**Output (--check, invalid):**
```json
{
  "valid": false,
  "error": "Invalid API token"
}
```

---

### `readwise sync`

Synchronize highlights with Readwise. Pulls remote changes and pushes local edits.

```bash
# Full sync (pull + push)
readwise sync

# Only pull from Readwise, don't push local changes
readwise sync --pull-only

# Only push local changes, don't pull
readwise sync --push-only

# Force full re-sync (ignore last sync timestamp, fetch everything)
readwise sync --force

# Resume an interrupted sync from where it left off
readwise sync --resume

# Preview what would happen without making changes
readwise sync --dry-run
```

**Options:**
| Option | Description |
|--------|-------------|
| `--pull-only` | Only fetch from Readwise, don't push local changes |
| `--push-only` | Only push local changes to Readwise |
| `--force` | Ignore last sync timestamp, fetch all highlights |
| `--resume` | Continue an interrupted sync from last cursor position |
| `--dry-run` | Show what would happen without making changes |
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output:**
```json
{
  "books_synced": 425,
  "highlights_synced": 4008,
  "changes_pushed": 0,
  "errors": null,
  "success": true,
  "messages": [
    "No pending changes to push",
    "Initial sync: fetching all highlights",
    "Processing page 1 (161 books)",
    "Processing page 2 (54 books)",
    "Pull complete: 425 books, 4008 highlights"
  ]
}
```

---

### `readwise list`

List highlights with filtering, search, and pagination. Queries the local database (no API calls).

```bash
# List all highlights (default limit 50)
readwise list

# Filter by book ID
readwise list --book-id 45142995

# Filter by category
readwise list --category books
readwise list --category articles
readwise list --category tweets
readwise list --category podcasts

# Filter by date (relative or ISO8601)
readwise list --since 7d          # Last 7 days
readwise list --since 2w          # Last 2 weeks
readwise list --since 1m          # Last ~30 days
readwise list --since 2024-01-01  # Since specific date

# Full-text search in highlight text and notes
readwise list --search "machine learning"
readwise list --search "TODO"

# Pagination
readwise list --limit 100
readwise list --limit 50 --offset 100

# Combine filters
readwise list --category books --since 30d --search "important" --limit 20
```

**Options:**
| Option | Description |
|--------|-------------|
| `--book-id` | Filter by specific book ID (integer) |
| `--category`, `-c` | Filter by category: `books`, `articles`, `tweets`, `podcasts` |
| `--since` | Only highlights after this date. Accepts relative (`7d`, `2w`, `1m`) or ISO8601 |
| `--search`, `-s` | Full-text search in highlight text and notes |
| `--limit`, `-l` | Maximum results to return (default: 50) |
| `--offset`, `-o` | Skip this many results for pagination (default: 0) |
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output:**
```json
{
  "highlights": [
    {
      "id": 978145104,
      "text": "The actual highlight text content...",
      "note": "My note about this highlight",
      "book": {
        "id": 57639586,
        "title": "Book Title",
        "author": "Author Name",
        "category": "books",
        "source": "kindle"
      },
      "location": 181,
      "highlighted_at": "2024-01-15T10:30:00+00:00",
      "tags": ["productivity", "important"],
      "pending_changes": false
    }
  ],
  "total": 4008,
  "limit": 50,
  "offset": 0
}
```

---

### `readwise get`

Get a single highlight by ID with full details.

```bash
# Get highlight by ID
readwise get 978145104

# Include full book metadata
readwise get 978145104 --with-book
```

**Arguments:**
| Argument | Description |
|----------|-------------|
| `highlight_id` | The highlight ID to retrieve (required) |

**Options:**
| Option | Description |
|--------|-------------|
| `--with-book` | Include full book metadata in response |
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output:**
```json
{
  "id": 978145104,
  "text": "The full highlight text...",
  "note": "My annotation",
  "location": 181,
  "location_type": "page",
  "color": "yellow",
  "highlighted_at": "2024-01-15T10:30:00+00:00",
  "url": null,
  "tags": ["important"],
  "pending_changes": false,
  "book": {
    "id": 57639586,
    "title": "On the Edge",
    "author": "Nate Silver",
    "category": "books",
    "source": "kindle"
  }
}
```

**Error (not found):**
```json
{
  "error": "Highlight 12345 not found"
}
```

---

### `readwise books`

List all books/sources in the local database.

```bash
# List all books
readwise books

# Filter by category
readwise books --category books
readwise books --category articles
readwise books --category podcasts

# Filter by source
readwise books --source kindle
readwise books --source instapaper
readwise books --source snipd
```

**Options:**
| Option | Description |
|--------|-------------|
| `--category`, `-c` | Filter by category: `books`, `articles`, `tweets`, `podcasts` |
| `--source`, `-s` | Filter by source: `kindle`, `instapaper`, `pocket`, `twitter`, `snipd`, etc. |
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output:**
```json
{
  "books": [
    {
      "id": 45142995,
      "title": "How to Fail at Almost Everything and Still Win Big",
      "author": "Scott Adams",
      "category": "books",
      "source": "kindle",
      "num_highlights": 75
    },
    {
      "id": 49340475,
      "title": "The Koe Cast",
      "author": "Dan Koe",
      "category": "podcasts",
      "source": "snipd",
      "num_highlights": 12
    }
  ],
  "total": 425
}
```

---

### `readwise edit`

Edit a highlight locally. Changes are queued and pushed on next `readwise sync`.

```bash
# Update the note on a highlight
readwise edit 978145104 --note "This is my new note"

# Update the highlight text itself
readwise edit 978145104 --text "Corrected highlight text"

# Clear a note (empty string)
readwise edit 978145104 --note ""

# Update both text and note
readwise edit 978145104 --text "New text" --note "New note"
```

**Arguments:**
| Argument | Description |
|----------|-------------|
| `highlight_id` | The highlight ID to edit (required) |

**Options:**
| Option | Description |
|--------|-------------|
| `--text` | New highlight text |
| `--note` | New note (use empty string `""` to clear) |
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output:**
```json
{
  "success": true,
  "highlight_id": 978145104,
  "changes": [
    {
      "field": "note",
      "old": "old note value",
      "new": "new note value"
    }
  ],
  "message": "Changes queued for next sync"
}
```

---

### `readwise add`

Create a new highlight locally. Will be pushed to Readwise on next sync.

```bash
# Minimal: text and title required
readwise add --text "Important quote here" --title "Book Title"

# With author and note
readwise add --text "Quote" --title "Book" --author "Author Name" --note "My thoughts"

# With all options
readwise add \
  --text "The highlight text" \
  --title "Source Title" \
  --author "Author" \
  --note "My note" \
  --category books \
  --source-url "https://example.com/article" \
  --location 42
```

**Options:**
| Option | Description |
|--------|-------------|
| `--text`, `-t` | The highlight text (required) |
| `--title` | Book/source title (required) |
| `--author`, `-a` | Author name |
| `--note`, `-n` | Note/annotation |
| `--source-url` | Source URL |
| `--category`, `-c` | Category: `books`, `articles`, etc. |
| `--location` | Location/position number |
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output:**
```json
{
  "success": true,
  "highlight_id": -1,
  "book_id": -1,
  "message": "Highlight created locally, will be pushed on next sync"
}
```

Note: Local-only highlights have negative IDs until synced.

---

### `readwise pending`

View all pending local changes that haven't been pushed to Readwise yet.

```bash
readwise pending
```

**Options:**
| Option | Description |
|--------|-------------|
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output:**
```json
{
  "pending_changes": [
    {
      "id": 1,
      "highlight_id": 978145104,
      "change_type": "update",
      "field_name": "note",
      "old_value": "old note",
      "new_value": "new note",
      "created_at": "2024-01-15T10:30:00+00:00"
    }
  ],
  "total": 1
}
```

**Output (no changes):**
```json
{
  "pending_changes": [],
  "total": 0
}
```

---

### `readwise discard`

Discard pending local changes without pushing to Readwise.

```bash
# Discard changes for a specific highlight
readwise discard 978145104

# Discard ALL pending changes
readwise discard --all
```

**Arguments:**
| Argument | Description |
|----------|-------------|
| `highlight_id` | The highlight ID to discard changes for (optional if using --all) |

**Options:**
| Option | Description |
|--------|-------------|
| `--all` | Discard all pending changes |
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output:**
```json
{
  "success": true,
  "discarded_count": 3
}
```

---

### `readwise export`

Export highlights to markdown files.

```bash
# Export all highlights (one file per book)
readwise export ./output/

# Organize by category folders
readwise export ./output/ --by-category

# Export only recent highlights
readwise export ./output/ --since 7d
readwise export ./output/ --since 2024-01-01

# Use custom Jinja2 template
readwise export ./output/ --template ./my-template.md
```

**Arguments:**
| Argument | Description |
|----------|-------------|
| `output_dir` | Directory to write markdown files (required) |

**Options:**
| Option | Description |
|--------|-------------|
| `--by-category` | Organize files into category subfolders |
| `--since` | Only export highlights after this date |
| `--template` | Path to custom Jinja2 template file |
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output:**
```json
{
  "books_exported": 25,
  "highlights_exported": 342,
  "files_created": [
    "/path/to/output/Book_Title.md",
    "/path/to/output/Another_Book.md"
  ]
}
```

**Default template structure:**
```markdown
# {Book Title}

**Author:** {Author}
**Category:** {Category}
**Source:** {Source}

---

## Highlight #1

> {Highlight text}

**Note:** {Note if present}
**Tags:** #tag1 #tag2

<small>Location: 123 | Highlighted: 2024-01-15</small>

---
```

---

### `readwise status`

Show current sync status and database statistics.

```bash
readwise status
```

**Options:**
| Option | Description |
|--------|-------------|
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output:**
```json
{
  "last_sync_at": "2024-01-15T10:30:00+00:00",
  "sync_in_progress": false,
  "pending_changes_count": 0,
  "total_highlights": 4008,
  "total_books": 425,
  "database_path": "/Users/you/.local/share/readwise-tool/readwise.db"
}
```

---

### `readwise info`

Show configuration and database information.

```bash
readwise info
```

**Options:**
| Option | Description |
|--------|-------------|
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output:**
```json
{
  "version": "0.1.0",
  "database_path": "/Users/you/.local/share/readwise-tool/readwise.db",
  "database_exists": true,
  "config_path": "/Users/you/.config/readwise-tool/config.toml",
  "config_exists": true,
  "token_configured": true,
  "stats": {
    "total_highlights": 4008,
    "total_books": 425,
    "pending_changes": 0
  }
}
```

---

### `readwise reset`

Reset the local database. Deletes all local data. Requires `--confirm` flag.

```bash
readwise reset --confirm
```

**Options:**
| Option | Description |
|--------|-------------|
| `--confirm` | Required flag to confirm reset |
| `--format`, `-f` | Output format: `json` (default), `table`, `markdown` |

**Output:**
```json
{
  "success": true,
  "message": "Database reset"
}
```

---

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Error (invalid input, API error, not found, etc.) |
| 2 | Partial/Interrupted (sync interrupted, can resume with `--resume`) |

---

## File Locations

| File | Path | Description |
|------|------|-------------|
| Config | `~/.config/readwise-tool/config.toml` | API token and settings |
| Database | `~/.local/share/readwise-tool/readwise.db` | SQLite database with all highlights |

---

## Common Workflows

### Initial Setup
```bash
readwise auth YOUR_TOKEN    # Get token from https://readwise.io/access_token
readwise sync               # Fetch all highlights
readwise status             # Verify sync completed
```

### Daily Sync
```bash
readwise sync               # Incremental sync (only new/updated)
```

### Search and Browse
```bash
readwise list --search "keyword"           # Search all highlights
readwise list --category books --limit 20  # Browse book highlights
readwise books --source kindle             # See Kindle books
readwise get 12345 --with-book            # Get specific highlight
```

### Edit and Sync Back
```bash
readwise edit 12345 --note "New annotation"  # Edit locally
readwise pending                              # Verify change queued
readwise sync                                 # Push to Readwise
```

### Export to Notes App
```bash
readwise export ~/notes/readwise/ --by-category --since 30d
```

### Resume Failed Sync
```bash
readwise sync --resume      # Continue from where it stopped
```

### Start Fresh
```bash
readwise reset --confirm    # Delete local database
readwise sync --force       # Re-fetch everything
```

---

## Direct Database Access

The SQLite database can be queried directly:

```bash
# Count highlights
sqlite3 ~/.local/share/readwise-tool/readwise.db "SELECT COUNT(*) FROM highlights"

# Find highlights by text
sqlite3 ~/.local/share/readwise-tool/readwise.db \
  "SELECT id, text FROM highlights WHERE text LIKE '%keyword%' LIMIT 10"

# List books with highlight counts
sqlite3 ~/.local/share/readwise-tool/readwise.db \
  "SELECT b.title, COUNT(h.id) as count FROM books b
   JOIN highlights h ON h.book_id = b.id
   GROUP BY b.id ORDER BY count DESC LIMIT 10"
```

### Database Schema

```sql
-- Books/sources
CREATE TABLE books (
    id INTEGER PRIMARY KEY,          -- Readwise book ID
    title TEXT NOT NULL,
    author TEXT,
    category TEXT,                   -- books, articles, tweets, podcasts
    source TEXT,                     -- kindle, instapaper, etc.
    source_url TEXT,
    num_highlights INTEGER,
    last_highlight_at TEXT,          -- ISO8601
    updated_at TEXT
);

-- Highlights
CREATE TABLE highlights (
    id INTEGER PRIMARY KEY,          -- Readwise highlight ID
    book_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    note TEXT,
    location INTEGER,
    location_type TEXT,
    color TEXT,
    highlighted_at TEXT,             -- ISO8601
    url TEXT,
    updated_at TEXT,
    FOREIGN KEY (book_id) REFERENCES books(id)
);

-- Tags
CREATE TABLE tags (
    highlight_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    FOREIGN KEY (highlight_id) REFERENCES highlights(id)
);

-- Pending changes for sync
CREATE TABLE pending_changes (
    id INTEGER PRIMARY KEY,
    highlight_id INTEGER NOT NULL,
    change_type TEXT NOT NULL,       -- 'update', 'create', 'delete'
    field_name TEXT,
    old_value TEXT,
    new_value TEXT,
    created_at TEXT NOT NULL
);
```

---

## API Token

Get your Readwise API token from: **https://readwise.io/access_token**

---

## License

MIT
