"""Tests for sync functionality."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from readwise_tool.db import Database
from readwise_tool.models import Book, ExportPage, Highlight, Tag
from readwise_tool.sync import (
    SyncError,
    SyncInterruptedError,
    SyncResult,
    get_sync_status,
    sync,
)


@pytest.fixture
def db(tmp_path):
    """Create a test database."""
    db_path = tmp_path / "test.db"
    database = Database(db_path)
    yield database
    database.close()


@pytest.fixture
def mock_client():
    """Create a mock Readwise client."""
    client = MagicMock()
    return client


class TestSyncPull:
    """Tests for pull sync functionality."""

    def test_initial_sync(self, db, mock_client):
        """Test initial sync with no previous data."""
        # Set up mock response
        book = Book(
            id=1,
            title="Test Book",
            author="Test Author",
            category="books",
            highlights=[
                Highlight(
                    id=100,
                    text="Test highlight",
                    note="Test note",
                    highlighted_at=datetime.now(timezone.utc),
                    tags=[Tag(name="test")],
                )
            ],
        )
        page = ExportPage(count=1, nextPageCursor=None, results=[book])
        mock_client.export_highlights.return_value = iter([page])

        # Run sync
        result = sync(db, mock_client, pull_only=True)

        assert result.books_synced == 1
        assert result.highlights_synced == 1
        assert db.get_stats()["total_books"] == 1
        assert db.get_stats()["total_highlights"] == 1

    def test_sync_multiple_pages(self, db, mock_client):
        """Test sync with multiple pages."""
        book1 = Book(
            id=1,
            title="Book 1",
            highlights=[Highlight(id=100, text="Highlight 1")],
        )
        book2 = Book(
            id=2,
            title="Book 2",
            highlights=[Highlight(id=200, text="Highlight 2")],
        )

        page1 = ExportPage(count=2, nextPageCursor="cursor1", results=[book1])
        page2 = ExportPage(count=2, nextPageCursor=None, results=[book2])
        mock_client.export_highlights.return_value = iter([page1, page2])

        result = sync(db, mock_client, pull_only=True)

        assert result.books_synced == 2
        assert result.highlights_synced == 2

    def test_sync_interrupted_error(self, db, mock_client):
        """Test that interrupted sync raises error without --resume."""
        # Mark sync as in progress
        db.set_sync_in_progress(True)

        with pytest.raises(SyncInterruptedError):
            sync(db, mock_client)

    def test_sync_resume(self, db, mock_client):
        """Test resuming interrupted sync."""
        # Mark sync as in progress with cursor
        db.set_sync_in_progress(True)
        db.save_cursor("test_cursor")

        book = Book(
            id=1,
            title="Test Book",
            highlights=[Highlight(id=100, text="Test")],
        )
        page = ExportPage(count=1, nextPageCursor=None, results=[book])
        mock_client.export_highlights.return_value = iter([page])

        # Should not raise with resume=True
        result = sync(db, mock_client, resume=True, pull_only=True)
        assert result.books_synced == 1


class TestSyncPush:
    """Tests for push sync functionality."""

    def test_push_pending_changes(self, db, mock_client):
        """Test pushing pending changes."""
        # Create a highlight and pending change
        book = Book(id=1, title="Test Book")
        db.upsert_book(book)
        highlight = Highlight(id=100, text="Test highlight")
        db.upsert_highlight(highlight, 1)
        db.add_pending_change(100, "update", "note", None, "new note")

        mock_client.export_highlights.return_value = iter([])
        mock_client.update_highlight.return_value = Highlight(
            id=100, text="Test highlight", note="new note"
        )

        result = sync(db, mock_client)

        assert result.changes_pushed == 1
        mock_client.update_highlight.assert_called_once_with(100, {"note": "new note"})

    def test_no_pending_changes(self, db, mock_client):
        """Test sync with no pending changes."""
        mock_client.export_highlights.return_value = iter([])

        result = sync(db, mock_client)

        assert result.changes_pushed == 0
        mock_client.update_highlight.assert_not_called()


class TestDryRun:
    """Tests for dry run functionality."""

    def test_dry_run_no_changes(self, db, mock_client):
        """Test dry run doesn't modify database."""
        messages = []

        result = sync(
            db,
            mock_client,
            dry_run=True,
            progress_callback=lambda m: messages.append(m),
        )

        assert "[DRY RUN]" in " ".join(messages)
        mock_client.export_highlights.assert_not_called()


class TestSyncStatus:
    """Tests for sync status."""

    def test_get_sync_status_empty(self, db):
        """Test status with no sync history."""
        status = get_sync_status(db)

        assert status["last_sync_at"] is None
        assert status["sync_in_progress"] is False
        assert status["total_highlights"] == 0
        assert status["total_books"] == 0

    def test_get_sync_status_after_sync(self, db, mock_client):
        """Test status after successful sync."""
        book = Book(
            id=1,
            title="Test Book",
            highlights=[Highlight(id=100, text="Test")],
        )
        page = ExportPage(count=1, nextPageCursor=None, results=[book])
        mock_client.export_highlights.return_value = iter([page])

        sync(db, mock_client, pull_only=True)
        status = get_sync_status(db)

        assert status["last_sync_at"] is not None
        assert status["sync_in_progress"] is False
        assert status["total_highlights"] == 1
        assert status["total_books"] == 1
