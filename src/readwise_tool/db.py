"""SQLite storage layer for Readwise data."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .models import (
    Book,
    Highlight,
    HighlightWithBook,
    PendingChange,
    SyncState,
    Tag,
)

SCHEMA = """
-- Sync state tracking
CREATE TABLE IF NOT EXISTS sync_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    last_sync_at TEXT,
    last_cursor TEXT,
    sync_in_progress INTEGER DEFAULT 0
);

-- Books/sources
CREATE TABLE IF NOT EXISTS books (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    author TEXT,
    category TEXT,
    source TEXT,
    source_url TEXT,
    cover_image_url TEXT,
    num_highlights INTEGER,
    last_highlight_at TEXT,
    updated_at TEXT,
    synced_at TEXT,
    deleted INTEGER DEFAULT 0
);

-- Highlights
CREATE TABLE IF NOT EXISTS highlights (
    id INTEGER PRIMARY KEY,
    book_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    note TEXT,
    location INTEGER,
    location_type TEXT,
    color TEXT,
    highlighted_at TEXT,
    url TEXT,
    updated_at TEXT,
    synced_at TEXT,
    local_modified_at TEXT,
    deleted INTEGER DEFAULT 0,
    FOREIGN KEY (book_id) REFERENCES books(id)
);

-- Tags
CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    highlight_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    FOREIGN KEY (highlight_id) REFERENCES highlights(id),
    UNIQUE(highlight_id, name)
);

-- Pending local changes (for push)
CREATE TABLE IF NOT EXISTS pending_changes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    highlight_id INTEGER NOT NULL,
    change_type TEXT NOT NULL,
    field_name TEXT,
    old_value TEXT,
    new_value TEXT,
    created_at TEXT NOT NULL,
    pushed_at TEXT,
    FOREIGN KEY (highlight_id) REFERENCES highlights(id)
);

CREATE INDEX IF NOT EXISTS idx_highlights_book ON highlights(book_id);
CREATE INDEX IF NOT EXISTS idx_highlights_updated ON highlights(updated_at);
CREATE INDEX IF NOT EXISTS idx_pending_unpushed ON pending_changes(pushed_at) WHERE pushed_at IS NULL;
"""


def _now_iso() -> str:
    """Return current UTC time as ISO8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _parse_datetime(s: str | None) -> datetime | None:
    """Parse ISO8601 string to datetime."""
    if s is None:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


class Database:
    """SQLite database for storing Readwise data."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        """Get or create database connection."""
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._init_schema()
        return self._conn

    def _init_schema(self) -> None:
        """Initialize database schema."""
        self.conn.executescript(SCHEMA)
        # Ensure sync_state singleton exists
        self.conn.execute(
            "INSERT OR IGNORE INTO sync_state (id, sync_in_progress) VALUES (1, 0)"
        )
        self.conn.commit()

    def close(self) -> None:
        """Close database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Context manager for database transactions."""
        try:
            yield
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def get_sync_state(self) -> SyncState:
        """Get current sync state."""
        row = self.conn.execute("SELECT * FROM sync_state WHERE id = 1").fetchone()
        if row is None:
            return SyncState()
        return SyncState(
            last_sync_at=_parse_datetime(row["last_sync_at"]),
            last_cursor=row["last_cursor"],
            sync_in_progress=bool(row["sync_in_progress"]),
        )

    def set_sync_in_progress(self, in_progress: bool) -> None:
        """Set sync_in_progress flag."""
        self.conn.execute(
            "UPDATE sync_state SET sync_in_progress = ? WHERE id = 1",
            (1 if in_progress else 0,),
        )
        self.conn.commit()

    def save_cursor(self, cursor: str | None) -> None:
        """Save pagination cursor for resumption."""
        self.conn.execute(
            "UPDATE sync_state SET last_cursor = ? WHERE id = 1", (cursor,)
        )
        self.conn.commit()

    def complete_sync(self) -> None:
        """Mark sync as complete."""
        self.conn.execute(
            """UPDATE sync_state SET
               last_sync_at = ?,
               last_cursor = NULL,
               sync_in_progress = 0
               WHERE id = 1""",
            (_now_iso(),),
        )
        self.conn.commit()

    def upsert_book(self, book: Book) -> None:
        """Insert or update a book."""
        self.conn.execute(
            """INSERT INTO books (id, title, author, category, source, source_url,
                                  cover_image_url, num_highlights, last_highlight_at,
                                  updated_at, synced_at, deleted)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
               ON CONFLICT(id) DO UPDATE SET
                   title = excluded.title,
                   author = excluded.author,
                   category = excluded.category,
                   source = excluded.source,
                   source_url = excluded.source_url,
                   cover_image_url = excluded.cover_image_url,
                   num_highlights = excluded.num_highlights,
                   last_highlight_at = excluded.last_highlight_at,
                   updated_at = excluded.updated_at,
                   synced_at = excluded.synced_at,
                   deleted = 0""",
            (
                book.id,
                book.title,
                book.author,
                book.category,
                book.source,
                book.source_url,
                book.cover_image_url,
                book.num_highlights,
                book.last_highlight_at.isoformat() if book.last_highlight_at else None,
                book.updated.isoformat() if book.updated else None,
                _now_iso(),
            ),
        )

    def upsert_highlight(self, highlight: Highlight, book_id: int) -> None:
        """Insert or update a highlight."""
        self.conn.execute(
            """INSERT INTO highlights (id, book_id, text, note, location, location_type,
                                       color, highlighted_at, url, updated_at, synced_at, deleted)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
               ON CONFLICT(id) DO UPDATE SET
                   book_id = excluded.book_id,
                   text = excluded.text,
                   note = excluded.note,
                   location = excluded.location,
                   location_type = excluded.location_type,
                   color = excluded.color,
                   highlighted_at = excluded.highlighted_at,
                   url = excluded.url,
                   updated_at = excluded.updated_at,
                   synced_at = excluded.synced_at,
                   deleted = 0""",
            (
                highlight.id,
                book_id,
                highlight.text,
                highlight.note,
                highlight.location,
                highlight.location_type,
                highlight.color,
                highlight.highlighted_at.isoformat()
                if highlight.highlighted_at
                else None,
                highlight.url,
                highlight.updated.isoformat() if highlight.updated else None,
                _now_iso(),
            ),
        )
        # Update tags
        self.conn.execute("DELETE FROM tags WHERE highlight_id = ?", (highlight.id,))
        for tag in highlight.tags:
            self.conn.execute(
                "INSERT INTO tags (highlight_id, name) VALUES (?, ?)",
                (highlight.id, tag.name),
            )

    def get_book(self, book_id: int) -> Book | None:
        """Get a book by ID."""
        row = self.conn.execute(
            "SELECT * FROM books WHERE id = ? AND deleted = 0", (book_id,)
        ).fetchone()
        if row is None:
            return None
        return Book(
            id=row["id"],
            title=row["title"],
            author=row["author"],
            category=row["category"],
            source=row["source"],
            source_url=row["source_url"],
            cover_image_url=row["cover_image_url"],
            num_highlights=row["num_highlights"],
            last_highlight_at=_parse_datetime(row["last_highlight_at"]),
            updated=_parse_datetime(row["updated_at"]),
        )

    def get_books(
        self,
        category: str | None = None,
        source: str | None = None,
    ) -> list[Book]:
        """Get all books with optional filters."""
        query = "SELECT * FROM books WHERE deleted = 0"
        params: list[str] = []

        if category:
            query += " AND category = ?"
            params.append(category)
        if source:
            query += " AND source = ?"
            params.append(source)

        query += " ORDER BY last_highlight_at DESC"

        rows = self.conn.execute(query, params).fetchall()
        return [
            Book(
                id=row["id"],
                title=row["title"],
                author=row["author"],
                category=row["category"],
                source=row["source"],
                source_url=row["source_url"],
                cover_image_url=row["cover_image_url"],
                num_highlights=row["num_highlights"],
                last_highlight_at=_parse_datetime(row["last_highlight_at"]),
                updated=_parse_datetime(row["updated_at"]),
            )
            for row in rows
        ]

    def get_highlight(self, highlight_id: int) -> HighlightWithBook | None:
        """Get a highlight by ID with book info."""
        row = self.conn.execute(
            """SELECT h.*, b.title as book_title, b.author as book_author,
                      b.category as book_category, b.source as book_source
               FROM highlights h
               JOIN books b ON h.book_id = b.id
               WHERE h.id = ? AND h.deleted = 0""",
            (highlight_id,),
        ).fetchone()
        if row is None:
            return None

        tags = self.conn.execute(
            "SELECT name FROM tags WHERE highlight_id = ?", (highlight_id,)
        ).fetchall()

        has_pending = self.conn.execute(
            "SELECT 1 FROM pending_changes WHERE highlight_id = ? AND pushed_at IS NULL",
            (highlight_id,),
        ).fetchone()

        return HighlightWithBook(
            id=row["id"],
            text=row["text"],
            note=row["note"],
            location=row["location"],
            location_type=row["location_type"],
            color=row["color"],
            highlighted_at=_parse_datetime(row["highlighted_at"]),
            url=row["url"],
            updated_at=_parse_datetime(row["updated_at"]),
            tags=[t["name"] for t in tags],
            pending_changes=has_pending is not None,
            book={
                "id": row["book_id"],
                "title": row["book_title"],
                "author": row["book_author"],
                "category": row["book_category"],
                "source": row["book_source"],
            },
        )

    def get_highlights(
        self,
        book_id: int | None = None,
        category: str | None = None,
        since: datetime | None = None,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[HighlightWithBook], int]:
        """Get highlights with filters. Returns (highlights, total_count)."""
        query = """SELECT h.*, b.title as book_title, b.author as book_author,
                          b.category as book_category, b.source as book_source
                   FROM highlights h
                   JOIN books b ON h.book_id = b.id
                   WHERE h.deleted = 0 AND b.deleted = 0"""
        count_query = """SELECT COUNT(*) FROM highlights h
                         JOIN books b ON h.book_id = b.id
                         WHERE h.deleted = 0 AND b.deleted = 0"""
        params: list = []

        if book_id:
            query += " AND h.book_id = ?"
            count_query += " AND h.book_id = ?"
            params.append(book_id)
        if category:
            query += " AND b.category = ?"
            count_query += " AND b.category = ?"
            params.append(category)
        if since:
            query += " AND h.highlighted_at >= ?"
            count_query += " AND h.highlighted_at >= ?"
            params.append(since.isoformat())
        if search:
            query += " AND (h.text LIKE ? OR h.note LIKE ?)"
            count_query += " AND (h.text LIKE ? OR h.note LIKE ?)"
            search_pattern = f"%{search}%"
            params.extend([search_pattern, search_pattern])

        total = self.conn.execute(count_query, params).fetchone()[0]

        query += " ORDER BY h.highlighted_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        rows = self.conn.execute(query, params).fetchall()

        highlights = []
        for row in rows:
            tags = self.conn.execute(
                "SELECT name FROM tags WHERE highlight_id = ?", (row["id"],)
            ).fetchall()

            has_pending = self.conn.execute(
                "SELECT 1 FROM pending_changes WHERE highlight_id = ? AND pushed_at IS NULL",
                (row["id"],),
            ).fetchone()

            highlights.append(
                HighlightWithBook(
                    id=row["id"],
                    text=row["text"],
                    note=row["note"],
                    location=row["location"],
                    location_type=row["location_type"],
                    color=row["color"],
                    highlighted_at=_parse_datetime(row["highlighted_at"]),
                    url=row["url"],
                    updated_at=_parse_datetime(row["updated_at"]),
                    tags=[t["name"] for t in tags],
                    pending_changes=has_pending is not None,
                    book={
                        "id": row["book_id"],
                        "title": row["book_title"],
                        "author": row["book_author"],
                        "category": row["book_category"],
                        "source": row["book_source"],
                    },
                )
            )

        return highlights, total

    def get_highlights_for_book(self, book_id: int) -> list[Highlight]:
        """Get all highlights for a book (for export)."""
        rows = self.conn.execute(
            """SELECT * FROM highlights
               WHERE book_id = ? AND deleted = 0
               ORDER BY location, highlighted_at""",
            (book_id,),
        ).fetchall()

        highlights = []
        for row in rows:
            tags = self.conn.execute(
                "SELECT name FROM tags WHERE highlight_id = ?", (row["id"],)
            ).fetchall()

            highlights.append(
                Highlight(
                    id=row["id"],
                    text=row["text"],
                    note=row["note"],
                    location=row["location"],
                    location_type=row["location_type"],
                    color=row["color"],
                    highlighted_at=_parse_datetime(row["highlighted_at"]),
                    url=row["url"],
                    updated=_parse_datetime(row["updated_at"]),
                    tags=[Tag(name=t["name"]) for t in tags],
                    book_id=book_id,
                )
            )

        return highlights

    def add_pending_change(
        self,
        highlight_id: int,
        change_type: str,
        field_name: str | None = None,
        old_value: str | None = None,
        new_value: str | None = None,
    ) -> int:
        """Record a pending local change."""
        cursor = self.conn.execute(
            """INSERT INTO pending_changes
               (highlight_id, change_type, field_name, old_value, new_value, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (highlight_id, change_type, field_name, old_value, new_value, _now_iso()),
        )
        self.conn.commit()
        return cursor.lastrowid  # type: ignore

    def get_pending_changes(self) -> list[PendingChange]:
        """Get all unpushed pending changes."""
        rows = self.conn.execute(
            "SELECT * FROM pending_changes WHERE pushed_at IS NULL ORDER BY created_at"
        ).fetchall()
        return [
            PendingChange(
                id=row["id"],
                highlight_id=row["highlight_id"],
                change_type=row["change_type"],
                field_name=row["field_name"],
                old_value=row["old_value"],
                new_value=row["new_value"],
                created_at=datetime.fromisoformat(row["created_at"]),
                pushed_at=_parse_datetime(row["pushed_at"]),
            )
            for row in rows
        ]

    def mark_change_pushed(self, change_id: int) -> None:
        """Mark a pending change as pushed."""
        self.conn.execute(
            "UPDATE pending_changes SET pushed_at = ? WHERE id = ?",
            (_now_iso(), change_id),
        )
        self.conn.commit()

    def discard_pending_changes(self, highlight_id: int | None = None) -> int:
        """Discard pending changes. Returns count of discarded changes."""
        if highlight_id:
            cursor = self.conn.execute(
                "DELETE FROM pending_changes WHERE highlight_id = ? AND pushed_at IS NULL",
                (highlight_id,),
            )
        else:
            cursor = self.conn.execute(
                "DELETE FROM pending_changes WHERE pushed_at IS NULL"
            )
        self.conn.commit()
        return cursor.rowcount

    def update_highlight_locally(
        self, highlight_id: int, field: str, value: str | None
    ) -> None:
        """Update a highlight field locally and mark as modified."""
        if field not in ("text", "note"):
            raise ValueError(f"Cannot locally edit field: {field}")

        self.conn.execute(
            f"UPDATE highlights SET {field} = ?, local_modified_at = ? WHERE id = ?",
            (value, _now_iso(), highlight_id),
        )
        self.conn.commit()

    def create_local_highlight(
        self,
        text: str,
        book_id: int,
        note: str | None = None,
        location: int | None = None,
    ) -> int:
        """Create a new highlight locally (negative ID until pushed)."""
        # Use negative IDs for local-only highlights
        min_id = self.conn.execute(
            "SELECT MIN(id) FROM highlights"
        ).fetchone()[0]
        new_id = min(-1, (min_id or 0) - 1)

        self.conn.execute(
            """INSERT INTO highlights
               (id, book_id, text, note, location, synced_at, local_modified_at)
               VALUES (?, ?, ?, ?, ?, NULL, ?)""",
            (new_id, book_id, text, note, location, _now_iso()),
        )
        self.conn.commit()
        return new_id

    def get_or_create_book_by_title(
        self, title: str, author: str | None = None, category: str | None = None
    ) -> int:
        """Get existing book by title or create a new local one."""
        row = self.conn.execute(
            "SELECT id FROM books WHERE title = ? AND deleted = 0", (title,)
        ).fetchone()
        if row:
            return row["id"]

        # Create local book with negative ID
        min_id = self.conn.execute("SELECT MIN(id) FROM books").fetchone()[0]
        new_id = min(-1, (min_id or 0) - 1)

        self.conn.execute(
            """INSERT INTO books (id, title, author, category, synced_at)
               VALUES (?, ?, ?, ?, NULL)""",
            (new_id, title, author, category),
        )
        self.conn.commit()
        return new_id

    def get_stats(self) -> dict:
        """Get database statistics."""
        highlights = self.conn.execute(
            "SELECT COUNT(*) FROM highlights WHERE deleted = 0"
        ).fetchone()[0]
        books = self.conn.execute(
            "SELECT COUNT(*) FROM books WHERE deleted = 0"
        ).fetchone()[0]
        pending = self.conn.execute(
            "SELECT COUNT(*) FROM pending_changes WHERE pushed_at IS NULL"
        ).fetchone()[0]
        return {
            "total_highlights": highlights,
            "total_books": books,
            "pending_changes": pending,
        }

    def reset(self) -> None:
        """Reset the database (delete all data)."""
        self.conn.executescript(
            """
            DELETE FROM tags;
            DELETE FROM pending_changes;
            DELETE FROM highlights;
            DELETE FROM books;
            UPDATE sync_state SET last_sync_at = NULL, last_cursor = NULL, sync_in_progress = 0;
        """
        )
        self.conn.commit()
