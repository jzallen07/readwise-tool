"""Sync engine for bidirectional Readwise synchronization."""

from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from .client import ReadwiseClient
from .db import Database


class SyncInterruptedError(Exception):
    """Raised when a previous sync was interrupted and needs resumption."""

    pass


class SyncError(Exception):
    """Raised when sync fails."""

    pass


@dataclass
class SyncResult:
    """Result of a sync operation."""

    books_synced: int = 0
    highlights_synced: int = 0
    changes_pushed: int = 0
    errors: list[str] | None = None

    def to_dict(self) -> dict:
        return {
            "books_synced": self.books_synced,
            "highlights_synced": self.highlights_synced,
            "changes_pushed": self.changes_pushed,
            "errors": self.errors,
        }


def sync(
    db: Database,
    client: ReadwiseClient,
    resume: bool = False,
    pull_only: bool = False,
    push_only: bool = False,
    force: bool = False,
    dry_run: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> SyncResult:
    """
    Perform bidirectional sync with Readwise.

    Sync algorithm:
    1. Check if previous sync was interrupted (sync_in_progress = 1)
    2. If interrupted and resume=True, continue from last_cursor
    3. Pull phase: fetch from Readwise export API with updatedAfter
    4. For each page: update DB, save cursor, commit transaction
    5. Push phase: send pending_changes to Readwise
    6. Mark sync complete, clear sync_in_progress

    Args:
        db: Database instance
        client: Readwise API client
        resume: Continue from interrupted sync
        pull_only: Only fetch from Readwise, don't push
        push_only: Only push local changes
        force: Ignore last sync timestamp, fetch everything
        dry_run: Show what would happen without making changes
        progress_callback: Optional callback for progress updates

    Returns:
        SyncResult with counts of synced items

    Raises:
        SyncInterruptedError: If previous sync was interrupted and resume=False
        SyncError: If sync fails
    """
    result = SyncResult(errors=[])

    def log(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)

    state = db.get_sync_state()

    # Check for interrupted sync
    if state.sync_in_progress and not resume:
        raise SyncInterruptedError(
            "Previous sync was interrupted. Use --resume to continue or 'readwise reset --confirm' to start fresh."
        )

    # PUSH phase (do first to avoid losing local changes)
    if not pull_only:
        result = _push_changes(db, client, dry_run, log, result)

    # PULL phase
    if not push_only:
        result = _pull_highlights(db, client, resume, force, dry_run, log, result)

    return result


def _pull_highlights(
    db: Database,
    client: ReadwiseClient,
    resume: bool,
    force: bool,
    dry_run: bool,
    log: Callable[[str], None],
    result: SyncResult,
) -> SyncResult:
    """Pull highlights from Readwise."""
    state = db.get_sync_state()

    # Determine starting point
    if resume and state.last_cursor:
        cursor = state.last_cursor
        updated_after = None
        log(f"Resuming from cursor: {cursor[:20]}...")
    elif force:
        cursor = None
        updated_after = None
        log("Force sync: fetching all highlights")
    else:
        cursor = None
        updated_after = state.last_sync_at.isoformat() if state.last_sync_at else None
        if updated_after:
            log(f"Fetching highlights updated after {updated_after}")
        else:
            log("Initial sync: fetching all highlights")

    if dry_run:
        log("[DRY RUN] Would fetch highlights from Readwise")
        return result

    # Mark sync in progress
    db.set_sync_in_progress(True)

    try:
        page_num = 0
        for page in client.export_highlights(updated_after, cursor):
            page_num += 1
            log(f"Processing page {page_num} ({len(page.results)} books)")

            with db.transaction():
                for book_data in page.results:
                    db.upsert_book(book_data)
                    result.books_synced += 1

                    for highlight in book_data.highlights:
                        db.upsert_highlight(highlight, book_data.id)
                        result.highlights_synced += 1

                # Save cursor for resumption
                db.save_cursor(page.next_page_cursor)

            if page.next_page_cursor is None:
                break

        # Mark sync complete
        db.complete_sync()
        log(
            f"Pull complete: {result.books_synced} books, {result.highlights_synced} highlights"
        )

    except Exception as e:
        # Cursor is saved, can resume later
        if result.errors is not None:
            result.errors.append(str(e))
        raise SyncError(
            f"Sync failed: {e}. Use 'readwise sync --resume' to continue."
        ) from e

    return result


def _push_changes(
    db: Database,
    client: ReadwiseClient,
    dry_run: bool,
    log: Callable[[str], None],
    result: SyncResult,
) -> SyncResult:
    """Push local changes to Readwise."""
    pending = db.get_pending_changes()

    if not pending:
        log("No pending changes to push")
        return result

    log(f"Pushing {len(pending)} pending changes")

    if dry_run:
        log("[DRY RUN] Would push changes to Readwise")
        for change in pending:
            log(
                f"  - {change.change_type} highlight {change.highlight_id}: "
                f"{change.field_name}={change.new_value}"
            )
        return result

    # Group changes by highlight
    changes_by_highlight: dict[int, dict] = {}
    for change in pending:
        if change.highlight_id not in changes_by_highlight:
            changes_by_highlight[change.highlight_id] = {
                "changes": [],
                "updates": {},
            }
        changes_by_highlight[change.highlight_id]["changes"].append(change)
        if change.field_name and change.change_type == "update":
            changes_by_highlight[change.highlight_id]["updates"][
                change.field_name
            ] = change.new_value

    for highlight_id, data in changes_by_highlight.items():
        try:
            # Skip local-only highlights (negative IDs) for regular updates
            if highlight_id < 0:
                # This is a new highlight to create
                # Get the highlight data from DB
                highlight = db.get_highlight(highlight_id)
                if highlight:
                    created = client.create_highlights(
                        [
                            {
                                "text": highlight.text,
                                "title": highlight.book["title"] if highlight.book else "Unknown",
                                "note": highlight.note,
                            }
                        ]
                    )
                    log(f"Created highlight (was local ID {highlight_id})")
                    # Mark changes as pushed
                    for change in data["changes"]:
                        db.mark_change_pushed(change.id)
                    result.changes_pushed += 1
            elif data["updates"]:
                # Regular update
                client.update_highlight(highlight_id, data["updates"])
                log(f"Updated highlight {highlight_id}")
                for change in data["changes"]:
                    db.mark_change_pushed(change.id)
                result.changes_pushed += 1

        except Exception as e:
            error_msg = f"Failed to push highlight {highlight_id}: {e}"
            log(error_msg)
            if result.errors is not None:
                result.errors.append(error_msg)

    log(f"Push complete: {result.changes_pushed} changes pushed")
    return result


def get_sync_status(db: Database) -> dict:
    """Get current sync status information."""
    state = db.get_sync_state()
    stats = db.get_stats()

    return {
        "last_sync_at": state.last_sync_at.isoformat() if state.last_sync_at else None,
        "sync_in_progress": state.sync_in_progress,
        "pending_changes_count": stats["pending_changes"],
        "total_highlights": stats["total_highlights"],
        "total_books": stats["total_books"],
    }
